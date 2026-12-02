"""Native Python/SQLite `gbrain` Living Memory Layer ("Above the Line" + "Below the Line").

Stored inside the same zero-VRAM WAL SQLite database (`rag.sqlite`) as `ConversationRagStore`:
- **Above the Line (`gbrain_entities`, `gbrain_facts`)**: Compiled living truth per `(entity, key)`,
  with provenance, trust tier (`user_stated` > `verified` > `agent_inferred`), and 384-d CPU ONNX
  semantic embeddings + FTS5 BM25 index.
- **Below the Line (`gbrain_fact_history`)**: Immutable append-only audit log of every superseded
  or soft-forgotten fact with `valid_from` / `valid_to` timestamps (nothing is ever lost).
- **Entity Graph (`gbrain_links`)**: Typed directed relationships across projects, repos, hardware,
  services, and preferences.
- **Unified `context_pack()`**: Packs Above-the-Line living facts FIRST + Below-the-Line RAG chunks
  under a strict token budget for coding agents and any OpenAI-compatible local LLM.
"""

from __future__ import annotations

import datetime as _dt
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from conv_rag.config import RagConfig
from conv_rag.embedder import OnnxMiniLMEmbedder, vec_sha
from conv_rag.security import assert_no_secrets
from conv_rag.store import ConversationRagStore, build_fts_queries, _STOPWORDS, _TOKEN_RE

_VALID_ENTITY_TYPES = frozenset(
    {"project", "hardware", "service", "architecture", "preference", "person", "repo", "topic"}
)
_VALID_CATEGORIES = frozenset(
    {"fact", "decision", "benchmark", "path", "preference", "pitfall", "architecture", "status", "command"}
)
_VALID_TRUST_TIERS = frozenset({"user_stated", "verified", "agent_inferred"})

_TRUST_BONUS: Dict[str, float] = {
    "user_stated": 0.0040,
    "verified": 0.0025,
    "agent_inferred": 0.0,
}

_GBRAIN_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS gbrain_entities (
    entity TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'project',
    summary TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gbrain_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    provenance TEXT NOT NULL DEFAULT 'agent',
    trust_tier TEXT NOT NULL DEFAULT 'verified',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    embedding BLOB,
    embedding_sha TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_gbrain_facts_ek ON gbrain_facts(entity, key, is_active);
CREATE INDEX IF NOT EXISTS idx_gbrain_facts_active ON gbrain_facts(is_active, updated_at);

CREATE TABLE IF NOT EXISTS gbrain_fact_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id INTEGER NOT NULL,
    entity TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    provenance TEXT NOT NULL DEFAULT '',
    trust_tier TEXT NOT NULL DEFAULT 'verified',
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT 'superseded'
);

CREATE INDEX IF NOT EXISTS idx_gbrain_hist_ent ON gbrain_fact_history(entity, valid_to);

CREATE TABLE IF NOT EXISTS gbrain_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_entity TEXT NOT NULL,
    target_entity TEXT NOT NULL,
    relationship TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(source_entity, target_entity, relationship)
);

CREATE INDEX IF NOT EXISTS idx_gbrain_links_src ON gbrain_links(source_entity);
CREATE INDEX IF NOT EXISTS idx_gbrain_links_tgt ON gbrain_links(target_entity);

CREATE VIRTUAL TABLE IF NOT EXISTS gbrain_facts_fts USING fts5(
    entity,
    key,
    category,
    content,
    content='gbrain_facts',
    content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS gbrain_facts_ai AFTER INSERT ON gbrain_facts BEGIN
    INSERT INTO gbrain_facts_fts(rowid, entity, key, category, content)
    VALUES (new.id, new.entity, new.key, new.category, new.content);
END;

CREATE TRIGGER IF NOT EXISTS gbrain_facts_ad AFTER DELETE ON gbrain_facts BEGIN
    INSERT INTO gbrain_facts_fts(gbrain_facts_fts, rowid, entity, key, category, content)
    VALUES ('delete', old.id, old.entity, old.key, old.category, old.content);
END;

CREATE TRIGGER IF NOT EXISTS gbrain_facts_au AFTER UPDATE ON gbrain_facts BEGIN
    INSERT INTO gbrain_facts_fts(gbrain_facts_fts, rowid, entity, key, category, content)
    VALUES ('delete', old.id, old.entity, old.key, old.category, old.content);
    INSERT INTO gbrain_facts_fts(rowid, entity, key, category, content)
    VALUES (new.id, new.entity, new.key, new.category, new.content);
END;
"""


def normalize_slug(raw: str) -> str:
    """Normalize an entity or key identifier to a stable lowercase slug."""
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (raw or "").strip().lower()).strip("-")
    return s[:96] or "general"


def normalize_key(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", (raw or "").strip().lower()).strip("_")
    return s[:96] or "note"


def _now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


@dataclass
class FactHit:
    fact_id: int
    entity: str
    display_name: str
    key: str
    content: str
    category: str
    provenance: str
    trust_tier: str
    is_active: bool
    updated_at: str
    score: float
    dense_score: Optional[float] = None
    bm25_rank: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.fact_id,
            "entity": self.entity,
            "display_name": self.display_name,
            "key": self.key,
            "content": self.content,
            "category": self.category,
            "provenance": self.provenance,
            "trust_tier": self.trust_tier,
            "is_active": self.is_active,
            "date": self.updated_at[:10] if self.updated_at else "",
            "updated_at": self.updated_at,
            "score": round(self.score, 6),
            "dense_score": round(self.dense_score, 4) if self.dense_score is not None else None,
            "bm25_rank": self.bm25_rank,
        }


class GBrainStore:
    """Zero-VRAM Above-the-Line living memory store sharing `rag.sqlite` and CPU ONNX embeddings."""

    def __init__(
        self,
        cfg: Optional[RagConfig] = None,
        embedder: Optional[OnnxMiniLMEmbedder] = None,
        rag_store: Optional[ConversationRagStore] = None,
    ) -> None:
        self.cfg = cfg or (rag_store.cfg if rag_store is not None else RagConfig())
        self.cfg.ensure_dirs()
        self.embedder = embedder or (rag_store.embedder if rag_store is not None else OnnxMiniLMEmbedder(self.cfg))
        self._rag_store = rag_store
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.cfg.db_path), timeout=20.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=15000")
        return con

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.executescript(_GBRAIN_SCHEMA_SQL)
            cols = {
                str(r["name"])
                for r in con.execute("PRAGMA table_info(gbrain_facts)").fetchall()
            }
            if "embedding_sha" not in cols:
                con.execute("ALTER TABLE gbrain_facts ADD COLUMN embedding_sha TEXT NOT NULL DEFAULT ''")
            con.commit()
        finally:
            con.close()

    def _embedder_model_id(self) -> str:
        return str(getattr(self.embedder, "model_id", self.cfg.embedding_model_id))

    @staticmethod
    def _fact_embed_text(entity: str, display_name: str, key: str, category: str, content: str) -> str:
        return f"[Entity: {display_name} ({entity}) | {category} | {key}]\n{content}"

    def _embed_fact(
        self, entity: str, display_name: str, key: str, category: str, content: str
    ) -> Tuple[Optional[bytes], str]:
        text = self._fact_embed_text(entity, display_name, key, category, content)
        sha = vec_sha(self._embedder_model_id(), text)
        if not self.embedder.is_available:
            return None, ""
        vec = self.embedder.encode([text], batch_size=1)[0].astype(np.float16)
        return vec.tobytes(), sha

    def _check_secrets(self, payload: Any, *, path: str, allow_secrets: bool) -> None:
        if allow_secrets or not self.cfg.enable_secret_guard:
            return
        assert_no_secrets(payload, path=path, deny_file=self.cfg.effective_secret_deny_file)

    # -----------------------------------------------------------------------
    # Write Verbs: remember, forget, link, upsert_entity
    # -----------------------------------------------------------------------

    def upsert_entity(
        self,
        entity: str,
        *,
        display_name: Optional[str] = None,
        entity_type: str = "project",
        summary: Optional[str] = None,
        status: Optional[str] = None,
        allow_secrets: bool = False,
    ) -> Dict[str, Any]:
        slug = normalize_slug(entity)
        self._check_secrets(
            {"entity": entity, "display_name": display_name or "", "summary": summary or ""},
            path=f"entity:{slug}",
            allow_secrets=allow_secrets,
        )
        etype = entity_type.strip().lower() if entity_type else "project"
        if etype not in _VALID_ENTITY_TYPES:
            etype = "project"
        now = _now_iso()

        con = self._connect()
        try:
            with con:
                row = con.execute("SELECT * FROM gbrain_entities WHERE entity = ?", (slug,)).fetchone()
                if row is None:
                    dname = (display_name or entity).strip()[:100] or slug
                    con.execute(
                        """
                        INSERT INTO gbrain_entities(entity, display_name, entity_type, summary, status, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (slug, dname, etype, (summary or "").strip(), (status or "active").strip(), now, now),
                    )
                    return {"status": "created", "entity": slug, "display_name": dname}
                new_dname = (display_name or row["display_name"]).strip()[:100]
                new_type = etype if entity_type else row["entity_type"]
                new_sum = summary.strip() if summary is not None else row["summary"]
                new_status = status.strip() if status is not None else row["status"]
                con.execute(
                    """
                    UPDATE gbrain_entities
                    SET display_name = ?, entity_type = ?, summary = ?, status = ?, updated_at = ?
                    WHERE entity = ?
                    """,
                    (new_dname, new_type, new_sum, new_status, now, slug),
                )
                return {"status": "updated", "entity": slug, "display_name": new_dname}
        finally:
            con.close()

    def remember(
        self,
        entity: str,
        key: str,
        content: str,
        *,
        category: str = "fact",
        provenance: str = "agent",
        trust_tier: str = "verified",
        entity_type: str = "project",
        display_name: Optional[str] = None,
        summary: Optional[str] = None,
        allow_secrets: bool = False,
    ) -> Dict[str, Any]:
        """Record or update an Above-the-Line truth; archive superseded truth Below the Line."""
        slug = normalize_slug(entity)
        k = normalize_key(key)
        body = (content or "").strip()
        if not body:
            raise ValueError("content must be non-empty")

        self._check_secrets(
            {
                "entity": entity,
                "key": key,
                "content": body,
                "provenance": provenance,
                "summary": summary or "",
            },
            path=f"fact:{slug}.{k}",
            allow_secrets=allow_secrets,
        )

        cat = (category or "fact").strip().lower()
        if cat not in _VALID_CATEGORIES:
            cat = "fact"
        tier = (trust_tier or "verified").strip().lower()
        if tier not in _VALID_TRUST_TIERS:
            tier = "verified"
        prov = (provenance or "agent").strip()[:200]
        now = _now_iso()

        ent_res = self.upsert_entity(
            slug,
            display_name=display_name or (entity.strip() if entity.strip() != slug else None),
            entity_type=entity_type,
            summary=summary,
            allow_secrets=allow_secrets,
        )
        dname = ent_res["display_name"]
        expected_sha = vec_sha(
            self._embedder_model_id(),
            self._fact_embed_text(slug, dname, k, cat, body),
        )

        con = self._connect()
        try:
            with con:
                row = con.execute(
                    """
                    SELECT id, content, category, provenance, trust_tier, updated_at, embedding, embedding_sha
                    FROM gbrain_facts
                    WHERE entity = ? AND key = ? AND is_active = 1
                    ORDER BY id DESC LIMIT 1
                    """,
                    (slug, k),
                ).fetchone()

                if row is not None:
                    if row["content"] == body and row["category"] == cat and row["trust_tier"] == tier:
                        # Only compute embedding if missing or stale (model swap / legacy row)
                        if self.embedder.is_available and (
                            row["embedding"] is None or str(row["embedding_sha"] or "") != expected_sha
                        ):
                            emb_blob, emb_sha = self._embed_fact(slug, dname, k, cat, body)
                            if emb_blob is not None:
                                con.execute(
                                    "UPDATE gbrain_facts SET embedding = ?, embedding_sha = ? WHERE id = ?",
                                    (emb_blob, emb_sha, row["id"]),
                                )
                        return {
                            "status": "unchanged",
                            "fact_id": int(row["id"]),
                            "entity": slug,
                            "key": k,
                        }
                    emb_blob, emb_sha = self._embed_fact(slug, dname, k, cat, body)
                    # Archive previous living truth Below the Line before superseding
                    con.execute(
                        """
                        INSERT INTO gbrain_fact_history(
                            fact_id, entity, key, content, category, provenance, trust_tier,
                            valid_from, valid_to, reason
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'superseded')
                        """,
                        (
                            row["id"],
                            slug,
                            k,
                            row["content"],
                            row["category"],
                            row["provenance"],
                            row["trust_tier"],
                            row["updated_at"],
                            now,
                        ),
                    )
                    con.execute(
                        """
                        UPDATE gbrain_facts
                        SET content = ?, category = ?, provenance = ?, trust_tier = ?,
                            updated_at = ?, embedding = ?, embedding_sha = ?
                        WHERE id = ?
                        """,
                        (body, cat, prov, tier, now, emb_blob, emb_sha, row["id"]),
                    )
                    con.execute("UPDATE gbrain_entities SET updated_at = ? WHERE entity = ?", (now, slug))
                    return {
                        "status": "superseded",
                        "fact_id": int(row["id"]),
                        "entity": slug,
                        "key": k,
                        "previous_content": row["content"][:220],
                    }

                emb_blob, emb_sha = self._embed_fact(slug, dname, k, cat, body)
                cur = con.execute(
                    """
                    INSERT INTO gbrain_facts(
                        entity, key, content, category, provenance, trust_tier,
                        is_active, created_at, updated_at, embedding, embedding_sha
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (slug, k, body, cat, prov, tier, now, now, emb_blob, emb_sha),
                )
                con.execute("UPDATE gbrain_entities SET updated_at = ? WHERE entity = ?", (now, slug))
                return {
                    "status": "recorded",
                    "fact_id": int(cur.lastrowid),
                    "entity": slug,
                    "key": k,
                }
        finally:
            con.close()

    def forget(
        self,
        entity: Optional[str] = None,
        key: Optional[str] = None,
        *,
        fact_id: Optional[int] = None,
        reason: str = "forgotten",
    ) -> Dict[str, Any]:
        """Soft-deprecate active fact(s) without destroying the Below-the-Line audit log."""
        now = _now_iso()
        why = (reason or "forgotten").strip()[:120]
        con = self._connect()
        try:
            with con:
                if fact_id is not None:
                    rows = con.execute(
                        "SELECT * FROM gbrain_facts WHERE id = ? AND is_active = 1",
                        (int(fact_id),),
                    ).fetchall()
                elif entity and key:
                    rows = con.execute(
                        "SELECT * FROM gbrain_facts WHERE entity = ? AND key = ? AND is_active = 1",
                        (normalize_slug(entity), normalize_key(key)),
                    ).fetchall()
                elif entity:
                    rows = con.execute(
                        "SELECT * FROM gbrain_facts WHERE entity = ? AND is_active = 1",
                        (normalize_slug(entity),),
                    ).fetchall()
                else:
                    raise ValueError("Specify fact_id, or entity (with optional key).")

                for r in rows:
                    con.execute(
                        """
                        INSERT INTO gbrain_fact_history(
                            fact_id, entity, key, content, category, provenance, trust_tier,
                            valid_from, valid_to, reason
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["id"],
                            r["entity"],
                            r["key"],
                            r["content"],
                            r["category"],
                            r["provenance"],
                            r["trust_tier"],
                            r["updated_at"],
                            now,
                            why,
                        ),
                    )
                    con.execute(
                        "UPDATE gbrain_facts SET is_active = 0, updated_at = ? WHERE id = ?",
                        (now, r["id"]),
                    )
                return {
                    "status": "forgotten",
                    "count": len(rows),
                    "reason": why,
                    "fact_ids": [int(r["id"]) for r in rows],
                }
        finally:
            con.close()

    def link(
        self,
        source_entity: str,
        target_entity: str,
        relationship: str,
        note: str = "",
        *,
        allow_secrets: bool = False,
    ) -> Dict[str, Any]:
        """Create or update a typed directional link between two entities."""
        src = normalize_slug(source_entity)
        tgt = normalize_slug(target_entity)
        rel = normalize_key(relationship)
        clean_note = (note or "").strip()[:240]
        self._check_secrets(
            {"source_entity": source_entity, "target_entity": target_entity, "relationship": relationship, "note": clean_note},
            path=f"link:{src}-{rel}->{tgt}",
            allow_secrets=allow_secrets,
        )
        now = _now_iso()
        # Ensure both entities exist
        self.upsert_entity(
            src,
            display_name=source_entity.strip() if source_entity.strip() != src else None,
            allow_secrets=allow_secrets,
        )
        self.upsert_entity(
            tgt,
            display_name=target_entity.strip() if target_entity.strip() != tgt else None,
            allow_secrets=allow_secrets,
        )

        con = self._connect()
        try:
            with con:
                con.execute(
                    """
                    INSERT INTO gbrain_links(source_entity, target_entity, relationship, note, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source_entity, target_entity, relationship)
                    DO UPDATE SET note = excluded.note
                    """,
                    (src, tgt, rel, clean_note, now),
                )
            return {
                "status": "linked",
                "source_entity": src,
                "relationship": rel,
                "target_entity": tgt,
                "note": clean_note,
            }
        finally:
            con.close()

    # -----------------------------------------------------------------------
    # Read / Recall Verbs: recall_facts, get_entity, list_entities, delta
    # -----------------------------------------------------------------------

    def recall_facts(
        self,
        query: str,
        *,
        entity: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 8,
        include_inactive: bool = False,
    ) -> List[FactHit]:
        """Hybrid ONNX semantic + SQLite FTS5 BM25 + trust/recency RRF over living facts."""
        q = (query or "").strip()
        if not q:
            return []

        ent_slug = normalize_slug(entity) if entity else None
        cat_filter = category.strip().lower() if category else None
        con = self._connect()
        try:
            clauses: List[str] = []
            params: List[Any] = []
            if not include_inactive:
                clauses.append("f.is_active = 1")
            if ent_slug:
                clauses.append("f.entity = ?")
                params.append(ent_slug)
            if cat_filter:
                clauses.append("f.category = ?")
                params.append(cat_filter)
            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

            rows = con.execute(
                f"""
                SELECT f.id, f.entity, COALESCE(e.display_name, f.entity) AS display_name,
                       f.key, f.content, f.category, f.provenance, f.trust_tier,
                       f.is_active, f.updated_at, f.embedding
                FROM gbrain_facts f
                LEFT JOIN gbrain_entities e ON e.entity = f.entity
                {where_sql}
                ORDER BY f.updated_at DESC
                """,
                params,
            ).fetchall()
            if not rows:
                return []

            by_id = {int(r["id"]): r for r in rows}

            # 1. Dense semantic ranking (CPU ONNX, 0 MB VRAM)
            dense_ranks: Dict[int, Tuple[int, float]] = {}
            if self.embedder.is_available:
                dim = self.cfg.embedding_dim
                valid_ids: List[int] = []
                vecs: List[np.ndarray] = []
                for r in rows:
                    blob = r["embedding"]
                    if blob:
                        v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                        if v.shape[0] == dim:
                            valid_ids.append(int(r["id"]))
                            vecs.append(v)
                if vecs:
                    mat = np.vstack(vecs)
                    q_vec = self.embedder.encode_query(q)
                    sims = mat @ q_vec
                    order = np.argsort(-sims)
                    for rank, idx in enumerate(order[: max(30, limit * 4)], start=1):
                        dense_ranks[valid_ids[int(idx)]] = (rank, float(sims[int(idx)]))

            # 2. Lexical FTS5 BM25 ranking
            bm25_ranks: Dict[int, int] = {}
            strict_q, relaxed_q = build_fts_queries(q)
            seen_bm: Set[int] = set()
            bm_order: List[int] = []
            for fts_q in (strict_q, relaxed_q):
                if not fts_q or len(bm_order) >= max(30, limit * 4):
                    continue
                extra = (" AND " + " AND ".join(clauses)) if clauses else ""
                sql = f"""
                    SELECT f.id
                    FROM gbrain_facts_fts
                    JOIN gbrain_facts f ON f.id = gbrain_facts_fts.rowid
                    WHERE gbrain_facts_fts MATCH ? {extra}
                    ORDER BY bm25(gbrain_facts_fts, 3.0, 2.5, 1.5, 1.0)
                    LIMIT ?
                """
                try:
                    frows = con.execute(sql, [fts_q, *params, max(30, limit * 4)]).fetchall()
                except sqlite3.OperationalError:
                    frows = []
                for fr in frows:
                    fid = int(fr["id"])
                    if fid in by_id and fid not in seen_bm:
                        seen_bm.add(fid)
                        bm_order.append(fid)
            for rank, fid in enumerate(bm_order, start=1):
                bm25_ranks[fid] = rank

            # 3. Fuse via RRF + entity-mention boost + trust-tier prior
            q_low = q.lower()
            q_terms = {t.lower() for t in _TOKEN_RE.findall(q) if len(t) >= 2 and t.lower() not in _STOPWORDS}
            cand_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
            if not cand_ids:
                # Fallback to substring match on entity/key
                for fid, r in by_id.items():
                    if r["entity"] in q_low or r["display_name"].lower() in q_low:
                        cand_ids.add(fid)

            rrf_k = 40.0
            scored: List[FactHit] = []
            for fid in cand_ids:
                r = by_id[fid]
                d_info = dense_ranks.get(fid)
                b_rank = bm25_ranks.get(fid)
                score = 0.0
                if d_info is not None:
                    score += 1.25 / (rrf_k + d_info[0])
                    if d_info[1] > 0.40:
                        score += 0.008 * (d_info[1] - 0.40)
                if b_rank is not None:
                    score += 1.05 / (rrf_k + b_rank)

                # Entity mention & key boost
                ent_s = str(r["entity"])
                disp_l = str(r["display_name"]).lower()
                if ent_s in q_low or disp_l in q_low or ent_s.replace("-", " ") in q_low:
                    score += 0.012
                elif q_terms and any(t in ent_s or t in str(r["key"]) for t in q_terms):
                    score += 0.004

                score += _TRUST_BONUS.get(str(r["trust_tier"]), 0.0)
                if not r["is_active"]:
                    score *= 0.45

                scored.append(
                    FactHit(
                        fact_id=fid,
                        entity=ent_s,
                        display_name=str(r["display_name"]),
                        key=str(r["key"]),
                        content=str(r["content"]),
                        category=str(r["category"]),
                        provenance=str(r["provenance"]),
                        trust_tier=str(r["trust_tier"]),
                        is_active=bool(r["is_active"]),
                        updated_at=str(r["updated_at"]),
                        score=score,
                        dense_score=d_info[1] if d_info else None,
                        bm25_rank=b_rank,
                    )
                )

            scored.sort(key=lambda x: x.score, reverse=True)
            return scored[: max(1, int(limit))]
        finally:
            con.close()

    def get_entity(self, name: str, *, include_history: bool = True, history_limit: int = 15) -> Dict[str, Any]:
        """Return a compiled Above-the-Line Entity Card + Links + Below-the-Line History."""
        slug = normalize_slug(name)
        con = self._connect()
        try:
            ent = con.execute("SELECT * FROM gbrain_entities WHERE entity = ?", (slug,)).fetchone()
            if ent is None:
                # Try fuzzy display_name/prefix lookup
                ent = con.execute(
                    "SELECT * FROM gbrain_entities WHERE LOWER(display_name) = ? OR entity LIKE ? LIMIT 1",
                    (name.strip().lower(), f"%{slug}%"),
                ).fetchone()
            if ent is None:
                return {"error": f"Entity not found: {name!r}", "available_entities": [e["entity"] for e in self.list_entities()]}

            eslug = ent["entity"]
            facts = [
                {
                    "id": int(r["id"]),
                    "key": r["key"],
                    "content": r["content"],
                    "category": r["category"],
                    "provenance": r["provenance"],
                    "trust_tier": r["trust_tier"],
                    "date": r["updated_at"][:10] if r["updated_at"] else "",
                    "updated_at": r["updated_at"],
                }
                for r in con.execute(
                    """
                    SELECT id, key, content, category, provenance, trust_tier, updated_at
                    FROM gbrain_facts
                    WHERE entity = ? AND is_active = 1
                    ORDER BY category ASC, key ASC
                    """,
                    (eslug,),
                ).fetchall()
            ]

            outgoing = [
                {
                    "relationship": r["relationship"],
                    "target": r["target_entity"],
                    "note": r["note"],
                }
                for r in con.execute(
                    "SELECT relationship, target_entity, note FROM gbrain_links WHERE source_entity = ? ORDER BY relationship, target_entity",
                    (eslug,),
                ).fetchall()
            ]
            incoming = [
                {
                    "source": r["source_entity"],
                    "relationship": r["relationship"],
                    "note": r["note"],
                }
                for r in con.execute(
                    "SELECT source_entity, relationship, note FROM gbrain_links WHERE target_entity = ? ORDER BY relationship, source_entity",
                    (eslug,),
                ).fetchall()
            ]

            out: Dict[str, Any] = {
                "entity": eslug,
                "display_name": ent["display_name"],
                "entity_type": ent["entity_type"],
                "status": ent["status"],
                "summary": ent["summary"],
                "updated_at": ent["updated_at"],
                "facts_above_the_line": facts,
                "links": {"outgoing": outgoing, "incoming": incoming},
            }

            if include_history:
                hist = [
                    {
                        "fact_id": int(r["fact_id"]),
                        "key": r["key"],
                        "content": r["content"],
                        "reason": r["reason"],
                        "provenance": r["provenance"],
                        "valid_from": r["valid_from"],
                        "valid_to": r["valid_to"],
                    }
                    for r in con.execute(
                        """
                        SELECT fact_id, key, content, reason, provenance, valid_from, valid_to
                        FROM gbrain_fact_history
                        WHERE entity = ?
                        ORDER BY valid_to DESC
                        LIMIT ?
                        """,
                        (eslug, history_limit),
                    ).fetchall()
                ]
                out["history_below_the_line"] = hist
            return out
        finally:
            con.close()

    def list_entities(self, entity_type: Optional[str] = None, status: Optional[str] = "active") -> List[Dict[str, Any]]:
        con = self._connect()
        try:
            clauses: List[str] = []
            params: List[Any] = []
            if entity_type:
                clauses.append("e.entity_type = ?")
                params.append(entity_type.strip().lower())
            if status:
                clauses.append("e.status = ?")
                params.append(status.strip().lower())
            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = con.execute(
                f"""
                SELECT e.entity, e.display_name, e.entity_type, e.status, e.summary, e.updated_at,
                       (SELECT COUNT(*) FROM gbrain_facts f WHERE f.entity = e.entity AND f.is_active = 1) AS active_facts,
                       (SELECT COUNT(*) FROM gbrain_fact_history h WHERE h.entity = e.entity) AS history_count,
                       (SELECT COUNT(*) FROM gbrain_links l WHERE l.source_entity = e.entity OR l.target_entity = e.entity) AS link_count
                FROM gbrain_entities e
                {where_sql}
                ORDER BY active_facts DESC, e.updated_at DESC
                """,
                params,
            ).fetchall()
            return [
                {
                    "entity": r["entity"],
                    "display_name": r["display_name"],
                    "entity_type": r["entity_type"],
                    "status": r["status"],
                    "summary": r["summary"],
                    "active_facts": int(r["active_facts"]),
                    "history_count": int(r["history_count"]),
                    "link_count": int(r["link_count"]),
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]
        finally:
            con.close()

    def delta(self, since_iso: str, limit: int = 50) -> Dict[str, Any]:
        """Return facts created/updated and history entries superseded/forgotten since `since_iso`."""
        con = self._connect()
        try:
            active_changes = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT id, entity, key, content, category, provenance, trust_tier, is_active, updated_at
                    FROM gbrain_facts
                    WHERE updated_at >= ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (since_iso, limit),
                ).fetchall()
            ]
            history_changes = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT fact_id, entity, key, content, reason, provenance, valid_from, valid_to
                    FROM gbrain_fact_history
                    WHERE valid_to >= ?
                    ORDER BY valid_to DESC
                    LIMIT ?
                    """,
                    (since_iso, limit),
                ).fetchall()
            ]
            return {
                "since": since_iso,
                "active_changes": active_changes,
                "history_changes": history_changes,
            }
        finally:
            con.close()

    def stats(self) -> Dict[str, Any]:
        con = self._connect()
        try:
            ents = con.execute("SELECT COUNT(*) FROM gbrain_entities").fetchone()[0]
            active_facts = con.execute("SELECT COUNT(*) FROM gbrain_facts WHERE is_active = 1").fetchone()[0]
            inactive_facts = con.execute("SELECT COUNT(*) FROM gbrain_facts WHERE is_active = 0").fetchone()[0]
            hist = con.execute("SELECT COUNT(*) FROM gbrain_fact_history").fetchone()[0]
            links = con.execute("SELECT COUNT(*) FROM gbrain_links").fetchone()[0]
            return {
                "entities": int(ents),
                "active_facts": int(active_facts),
                "deprecated_facts": int(inactive_facts),
                "history_entries": int(hist),
                "links": int(links),
                "embedding_model_id": self._embedder_model_id(),
                "secret_guard_enabled": bool(self.cfg.enable_secret_guard),
            }
        finally:
            con.close()

    def neighbors(
        self,
        name: str,
        *,
        depth: int = 1,
        max_nodes: int = 50,
    ) -> Dict[str, Any]:
        """Multi-hop BFS graph neighborhood traversal over SQLite ``gbrain_links`` (0 external daemons)."""
        slug = normalize_slug(name)
        max_depth = max(1, min(3, int(depth)))
        node_cap = max(2, min(200, int(max_nodes)))

        con = self._connect()
        try:
            center_row = con.execute(
                "SELECT entity, display_name, entity_type, summary, status FROM gbrain_entities WHERE entity = ?",
                (slug,),
            ).fetchone()
            if center_row is None:
                return {"found": False, "center": slug, "depth": max_depth, "nodes": [], "edges": []}

            hop_by_slug: Dict[str, int] = {slug: 0}
            frontier: List[str] = [slug]
            collected_edges: Dict[Tuple[str, str, str], Dict[str, str]] = {}

            for hop in range(1, max_depth + 1):
                if not frontier or len(hop_by_slug) >= node_cap:
                    break
                placeholders = ",".join("?" for _ in frontier)
                rows = con.execute(
                    f"""
                    SELECT source_entity, relationship, target_entity, note
                    FROM gbrain_links
                    WHERE source_entity IN ({placeholders}) OR target_entity IN ({placeholders})
                    ORDER BY source_entity ASC, relationship ASC, target_entity ASC
                    """,
                    (*frontier, *frontier),
                ).fetchall()

                next_frontier: List[str] = []
                for r in rows:
                    s = str(r["source_entity"])
                    rel = str(r["relationship"])
                    t = str(r["target_entity"])
                    collected_edges[(s, rel, t)] = {
                        "source_entity": s,
                        "relationship": rel,
                        "target_entity": t,
                        "note": str(r["note"]),
                    }
                    for cand in (s, t):
                        if cand not in hop_by_slug and len(hop_by_slug) < node_cap:
                            hop_by_slug[cand] = hop
                            next_frontier.append(cand)
                frontier = next_frontier

            # Fetch metadata for all discovered slugs
            slugs = list(hop_by_slug.keys())
            ph = ",".join("?" for _ in slugs)
            ent_rows = con.execute(
                f"""
                SELECT e.entity, e.display_name, e.entity_type, e.status, e.summary,
                       (SELECT COUNT(*) FROM gbrain_facts f WHERE f.entity = e.entity AND f.is_active = 1) AS active_facts
                FROM gbrain_entities e
                WHERE e.entity IN ({ph})
                """,
                slugs,
            ).fetchall()
            ent_map = {str(r["entity"]): r for r in ent_rows}

            nodes = []
            for s, h in sorted(hop_by_slug.items(), key=lambda kv: (kv[1], kv[0])):
                er = ent_map.get(s)
                nodes.append(
                    {
                        "entity": s,
                        "hop": h,
                        "display_name": str(er["display_name"]) if er else s,
                        "entity_type": str(er["entity_type"]) if er else "project",
                        "status": str(er["status"]) if er else "active",
                        "summary": str(er["summary"]) if er else "",
                        "active_facts": int(er["active_facts"]) if er else 0,
                    }
                )

            edges = [
                e
                for e in collected_edges.values()
                if e["source_entity"] in hop_by_slug and e["target_entity"] in hop_by_slug
            ]
            edges.sort(key=lambda e: (e["source_entity"], e["relationship"], e["target_entity"]))
            return {
                "found": True,
                "center": slug,
                "depth": max_depth,
                "nodes": nodes,
                "edges": edges,
            }
        finally:
            con.close()

    def full_graph(self, *, include_inactive: bool = False) -> Dict[str, Any]:
        """Return all gbrain entities and typed links for graph analysis or the local explorer UI."""
        con = self._connect()
        try:
            where = "" if include_inactive else "WHERE e.status = 'active'"
            ent_rows = con.execute(
                f"""
                SELECT e.entity, e.display_name, e.entity_type, e.status, e.summary,
                       (SELECT COUNT(*) FROM gbrain_facts f WHERE f.entity = e.entity AND f.is_active = 1) AS active_facts
                FROM gbrain_entities e
                {where}
                ORDER BY active_facts DESC, e.entity ASC
                """
            ).fetchall()
            nodes = [
                {
                    "entity": str(r["entity"]),
                    "display_name": str(r["display_name"]),
                    "entity_type": str(r["entity_type"]),
                    "status": str(r["status"]),
                    "summary": str(r["summary"]),
                    "active_facts": int(r["active_facts"]),
                }
                for r in ent_rows
            ]
            node_set = {n["entity"] for n in nodes}
            link_rows = con.execute(
                """
                SELECT source_entity, relationship, target_entity, note
                FROM gbrain_links
                ORDER BY source_entity ASC, relationship ASC, target_entity ASC
                """
            ).fetchall()
            edges = [
                {
                    "source_entity": str(r["source_entity"]),
                    "relationship": str(r["relationship"]),
                    "target_entity": str(r["target_entity"]),
                    "note": str(r["note"]),
                }
                for r in link_rows
                if str(r["source_entity"]) in node_set and str(r["target_entity"]) in node_set
            ]
            return {"nodes": nodes, "edges": edges}
        finally:
            con.close()

    def reembed_stale(self, batch_size: int = 64) -> Dict[str, Any]:
        """Delta-only re-embedding for facts missing vectors or whose model/text ``embedding_sha`` changed."""
        model_id = self._embedder_model_id()
        if not self.embedder.is_available:
            return {
                "status": "embedder_unavailable",
                "model_id": model_id,
                "checked": 0,
                "updated": 0,
                "skipped_fresh": 0,
            }

        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT f.id, f.entity, e.display_name, f.key, f.category, f.content,
                       f.embedding, f.embedding_sha
                FROM gbrain_facts f
                JOIN gbrain_entities e ON e.entity = f.entity
                WHERE f.is_active = 1
                ORDER BY f.id ASC
                """
            ).fetchall()

            stale: List[Tuple[int, str, str]] = []
            for r in rows:
                txt = self._fact_embed_text(
                    str(r["entity"]),
                    str(r["display_name"]),
                    str(r["key"]),
                    str(r["category"]),
                    str(r["content"]),
                )
                expected = vec_sha(model_id, txt)
                if r["embedding"] is None or str(r["embedding_sha"] or "") != expected:
                    stale.append((int(r["id"]), txt, expected))

            updated = 0
            if stale:
                bs = max(1, int(batch_size))
                with con:
                    for start in range(0, len(stale), bs):
                        chunk = stale[start : start + bs]
                        vecs = self.embedder.encode([t for _, t, _ in chunk], batch_size=bs)
                        for (fid, _, sha), vec in zip(chunk, vecs):
                            blob = vec.astype(np.float16).tobytes()
                            con.execute(
                                "UPDATE gbrain_facts SET embedding = ?, embedding_sha = ? WHERE id = ?",
                                (blob, sha, fid),
                            )
                            updated += 1

            return {
                "status": "ok",
                "model_id": model_id,
                "checked": len(rows),
                "updated": updated,
                "skipped_fresh": len(rows) - updated,
            }
        finally:
            con.close()

    # -----------------------------------------------------------------------
    # Unified Context Pack: Above the Line (gbrain) + Below the Line (RAG)
    # -----------------------------------------------------------------------

    def context_pack(
        self,
        query: str,
        *,
        token_budget: int = 600,
        entity: Optional[str] = None,
        include_rag: bool = True,
        rag_top_k: int = 4,
        min_fact_score: float = 0.0,
        auto_sync: bool = True,
    ) -> Dict[str, Any]:
        """Pack compact Above-the-Line living facts + Below-the-Line RAG chunks under token_budget."""
        char_budget = max(400, int(token_budget) * 4)
        facts_budget = int(char_budget * (0.55 if include_rag else 1.0))

        fact_hits = self.recall_facts(query, entity=entity, limit=10)
        if min_fact_score > 0.0:
            fact_hits = [f for f in fact_hits if (f.dense_score is None or f.dense_score >= min_fact_score or f.bm25_rank is not None)]

        above_lines: List[str] = []
        used_above = 0
        matched_entities: List[str] = []
        included_facts: List[Dict[str, Any]] = []

        # Include entity summary for top matched entity if space permits
        if fact_hits:
            top_ent = fact_hits[0].entity
            con = self._connect()
            try:
                erow = con.execute(
                    "SELECT display_name, summary FROM gbrain_entities WHERE entity = ?",
                    (top_ent,),
                ).fetchone()
                links = con.execute(
                    "SELECT relationship, target_entity FROM gbrain_links WHERE source_entity = ? LIMIT 4",
                    (top_ent,),
                ).fetchall()
            finally:
                con.close()
            if erow and erow["summary"]:
                s_line = f"**{erow['display_name']}**: {erow['summary']}"
                if links:
                    l_str = ", ".join(f"{l['relationship']}→{l['target_entity']}" for l in links)
                    s_line += f" (links: {l_str})"
                if len(s_line) + 2 < facts_budget:
                    above_lines.append(s_line)
                    used_above += len(s_line) + 1

        for fh in fact_hits:
            line = f"- [{fh.display_name}.{fh.key}] ({fh.category}, {fh.updated_at[:10]}): {fh.content}"
            if used_above + len(line) + 1 > facts_budget:
                continue
            above_lines.append(line)
            used_above += len(line) + 1
            included_facts.append(fh.to_dict())
            if fh.entity not in matched_entities:
                matched_entities.append(fh.entity)

        below_lines: List[str] = []
        included_rag: List[Dict[str, Any]] = []
        rag_budget = max(0, char_budget - used_above - 80)

        if include_rag and rag_budget >= 240:
            rstore = self._rag_store or ConversationRagStore(self.cfg, embedder=self.embedder)
            rhits = rstore.search(
                query,
                top_k=max(1, min(10, int(rag_top_k))),
                mode="hybrid",
                auto_sync=auto_sync,
            )
            used_below = 0
            for i, h in enumerate(rhits, start=1):
                date_s = h.created_at[:10] if h.created_at else "unknown"
                hdr = f"[E{i}] {h.title} ({h.conversation_id[:8]} | {date_s} | {h.source_ref}): "
                rem = rag_budget - used_below - len(hdr) - 4
                if rem < 100:
                    break
                snippet = " ".join(h.body_text.split())
                if len(snippet) > min(rem, 420):
                    snippet = snippet[: min(rem, 420)].rstrip() + " ..."
                line = hdr + snippet
                below_lines.append(line)
                used_below += len(line) + 1
                included_rag.append(h.to_dict())

        sections: List[str] = []
        if above_lines:
            sections.append("### Above the Line — Living Dev Memory (Current Truth)\n" + "\n".join(above_lines))
        if below_lines:
            sections.append("### Below the Line — Past Conversation Evidence\n" + "\n".join(below_lines))

        packed = "\n\n".join(sections).strip()
        return {
            "query": query,
            "token_budget": token_budget,
            "est_tokens": max(0, len(packed) // 4),
            "above_count": len(included_facts),
            "below_count": len(included_rag),
            "matched_entities": matched_entities,
            "facts": included_facts,
            "rag_hits": included_rag,
            "markdown": packed,
        }
