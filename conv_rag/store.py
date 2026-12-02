"""Atomic SQLite + FTS5 + Float16 Dense Vector Store & Hybrid RRF Search Engine.

- Single-file WAL SQLite storage (``rag.sqlite``) with external-content FTS5 triggers.
- Exact cosine similarity on CPU via cached float32 matrix (0 MB GPU VRAM, <5 ms query).
- Reciprocal Rank Fusion (RRF) combining dense ONNX semantic search + FTS5 BM25 lexical search.
- Fast stat-based incremental sync with cross-process ``flock`` locking.
"""

from __future__ import annotations

import datetime as _dt
import fcntl
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from conv_rag.config import RagConfig
from conv_rag.embedder import OnnxMiniLMEmbedder
from conv_rag.ingest import (
    ConversationMeta,
    RagChunk,
    clean_user_input,
    discover_conversations,
    extract_conversation_chunks,
    short_date,
)

# ---------------------------------------------------------------------------
# Constants & stopwords for relaxed FTS5 BM25 queries
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
        "can", "may", "might", "must", "shall", "it", "its", "this", "that", "these",
        "those", "we", "i", "you", "they", "he", "she", "us", "our", "my", "your",
        "what", "which", "who", "whom", "where", "when", "why", "how", "all", "any",
        "about", "into", "over", "after", "before", "between", "through", "during",
        "there", "here", "then", "than", "so", "if", "not", "no", "yes", "just",
        "also", "ever", "done", "across", "conversation", "conversations",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    preview TEXT NOT NULL DEFAULT '',
    step_count INTEGER NOT NULL DEFAULT 0,
    last_modified_time TEXT NOT NULL DEFAULT '',
    last_user_input_time TEXT NOT NULL DEFAULT '',
    workspace_uris TEXT NOT NULL DEFAULT '',
    parent_conversation_id TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT '',
    nesting_depth INTEGER NOT NULL DEFAULT 0,
    root_dir TEXT NOT NULL DEFAULT '',
    brain_dir TEXT NOT NULL DEFAULT '',
    has_transcript INTEGER NOT NULL DEFAULT 0,
    artifact_files_json TEXT NOT NULL DEFAULT '[]',
    fingerprint TEXT NOT NULL DEFAULT '',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_uid TEXT NOT NULL UNIQUE,
    conversation_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    step_start INTEGER NOT NULL DEFAULT 0,
    step_end INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    embed_text TEXT NOT NULL,
    body_text TEXT NOT NULL,
    char_len INTEGER NOT NULL DEFAULT 0,
    embedding BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_conv ON chunks(conversation_id);
CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(source_type);
CREATE INDEX IF NOT EXISTS idx_chunks_created ON chunks(created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    source_ref,
    embed_text,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, title, source_ref, embed_text)
    VALUES (new.id, new.title, new.source_ref, new.embed_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, source_ref, embed_text)
    VALUES ('delete', old.id, old.title, old.source_ref, old.embed_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, source_ref, embed_text)
    VALUES ('delete', old.id, old.title, old.source_ref, old.embed_text);
    INSERT INTO chunks_fts(rowid, title, source_ref, embed_text)
    VALUES (new.id, new.title, new.source_ref, new.embed_text);
END;
"""


# ---------------------------------------------------------------------------
# Search result & cache models
# ---------------------------------------------------------------------------


@dataclass
class SearchHit:
    chunk_id: int
    conversation_id: str
    title: str
    source_type: str
    source_ref: str
    step_start: int
    step_end: int
    created_at: str
    body_text: str
    score: float
    dense_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    parent_conversation_id: str = ""
    agent_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "conversation_id": self.conversation_id,
            "conversation_link": f"conversation://{self.conversation_id}",
            "title": self.title,
            "source_type": self.source_type,
            "source_ref": self.source_ref,
            "step_start": self.step_start,
            "step_end": self.step_end,
            "date": short_date(self.created_at),
            "created_at": self.created_at,
            "score": round(self.score, 6),
            "dense_score": round(self.dense_score, 4) if self.dense_score is not None else None,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "parent_conversation_id": self.parent_conversation_id,
            "agent_name": self.agent_name,
            "text": self.body_text,
        }


@dataclass
class _VectorCache:
    generation: int = -1
    chunk_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    conv_ids: List[str] = field(default_factory=list)
    source_types: List[str] = field(default_factory=list)
    created_dates: List[str] = field(default_factory=list)
    is_subagent: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 384), dtype=np.float32))


# ---------------------------------------------------------------------------
# FTS5 query sanitizer
# ---------------------------------------------------------------------------


def build_fts_queries(raw_query: str) -> Tuple[Optional[str], Optional[str]]:
    """Build ``(strict_and_query, relaxed_or_query)`` safe for SQLite FTS5 MATCH."""
    raw_tokens = _TOKEN_RE.findall(raw_query)
    if not raw_tokens:
        return None, None

    # Preserve unique tokens in order; keep short tokens if numeric or acronym (e.g. "3d", "os", "v3")
    seen: Set[str] = set()
    all_terms: List[str] = []
    content_terms: List[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        if len(low) == 1 and not low.isdigit():
            continue
        all_terms.append(low)
        if low not in _STOPWORDS:
            content_terms.append(low)

    terms = content_terms if content_terms else all_terms
    if not terms:
        return None, None

    terms = terms[:16]
    quoted = [f'"{t}"' for t in terms]
    strict_q = " AND ".join(quoted) if len(quoted) <= 8 else None
    relaxed_q = " OR ".join(quoted)
    return strict_q, relaxed_q


# ---------------------------------------------------------------------------
# Main Store Class
# ---------------------------------------------------------------------------


class ConversationRagStore:
    """Hybrid Cross-Conversation RAG storage, indexer, and retrieval engine."""

    def __init__(
        self,
        cfg: Optional[RagConfig] = None,
        embedder: Optional[OnnxMiniLMEmbedder] = None,
    ) -> None:
        self.cfg = cfg or RagConfig()
        self.cfg.ensure_dirs()
        self.embedder = embedder or OnnxMiniLMEmbedder(self.cfg)
        self._cache = _VectorCache()
        self._last_auto_sync_ts: float = 0.0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.cfg.db_path), timeout=20.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA temp_store=MEMORY")
        con.execute("PRAGMA busy_timeout=15000")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.executescript(_SCHEMA_SQL)
            con.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', '1')"
            )
            con.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('generation', '0')"
            )
            con.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('embedding_model', 'sentence-transformers/all-MiniLM-L6-v2 (onnx-cpu)')"
            )
            con.commit()
        finally:
            con.close()

    def _get_generation(self, con: sqlite3.Connection) -> int:
        row = con.execute("SELECT value FROM meta WHERE key='generation'").fetchone()
        return int(row[0]) if row else 0

    def _bump_generation(self, con: sqlite3.Connection) -> int:
        gen = self._get_generation(con) + 1
        now = _dt.datetime.now(tz=_dt.timezone.utc).isoformat()
        con.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('generation', ?)",
            (str(gen),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_sync_at', ?)",
            (now,),
        )
        return gen

    # -----------------------------------------------------------------------
    # Incremental / Full Sync
    # -----------------------------------------------------------------------

    def sync(
        self,
        force: bool = False,
        conversation_id: Optional[str] = None,
        non_blocking: bool = False,
        batch_size: int = 64,
        progress_cb: Any = None,
    ) -> Dict[str, Any]:
        """Incrementally index new or changed conversations under an exclusive file lock."""
        t0 = time.perf_counter()
        self.cfg.ensure_dirs()
        lock_file = open(self.cfg.lock_path, "a+")
        try:
            lock_flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
            try:
                fcntl.flock(lock_file.fileno(), lock_flags)
            except BlockingIOError:
                return {
                    "status": "skipped_locked",
                    "message": "Another sync is already running.",
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                }

            metas = discover_conversations(self.cfg)
            if conversation_id:
                cid_low = conversation_id.lower()
                metas = [
                    m
                    for m in metas
                    if m.conversation_id.lower() == cid_low
                    or m.conversation_id.lower().startswith(cid_low)
                ]

            con = self._connect()
            try:
                existing_fp: Dict[str, str] = {
                    row[0]: row[1]
                    for row in con.execute(
                        "SELECT conversation_id, fingerprint FROM conversations"
                    ).fetchall()
                }
            finally:
                con.close()

            to_index: List[ConversationMeta] = []
            unchanged = 0
            for m in metas:
                if not force and existing_fp.get(m.conversation_id) == m.fingerprint:
                    unchanged += 1
                else:
                    to_index.append(m)

            # Prune deleted conversations (only on full global sync)
            pruned = 0
            if not conversation_id:
                discovered_ids = {m.conversation_id for m in metas}
                stale_ids = [cid for cid in existing_fp if cid not in discovered_ids]
                if stale_ids:
                    con = self._connect()
                    try:
                        with con:
                            for cid in stale_ids:
                                con.execute("DELETE FROM chunks WHERE conversation_id = ?", (cid,))
                                con.execute("DELETE FROM conversations WHERE conversation_id = ?", (cid,))
                            self._bump_generation(con)
                        pruned = len(stale_ids)
                    finally:
                        con.close()

            indexed_convs = 0
            total_new_chunks = 0
            errors: List[str] = []

            for i, meta in enumerate(to_index, start=1):
                try:
                    chunks = extract_conversation_chunks(meta, self.cfg)
                    if chunks:
                        embed_inputs = [c.embed_text for c in chunks]
                        vecs_f32 = self.embedder.encode(embed_inputs, batch_size=batch_size)
                        vecs_f16 = vecs_f32.astype(np.float16)
                    else:
                        vecs_f16 = np.zeros((0, self.cfg.embedding_dim), dtype=np.float16)

                    now_iso = _dt.datetime.now(tz=_dt.timezone.utc).isoformat()
                    con = self._connect()
                    try:
                        with con:
                            con.execute(
                                "DELETE FROM chunks WHERE conversation_id = ?",
                                (meta.conversation_id,),
                            )
                            if chunks:
                                rows = [
                                    (
                                        c.chunk_uid,
                                        c.conversation_id,
                                        c.source_type,
                                        c.source_ref,
                                        c.step_start,
                                        c.step_end,
                                        c.created_at,
                                        c.title,
                                        c.embed_text,
                                        c.body_text,
                                        c.char_len,
                                        vecs_f16[j].tobytes(),
                                    )
                                    for j, c in enumerate(chunks)
                                ]
                                con.executemany(
                                    """
                                    INSERT INTO chunks(
                                        chunk_uid, conversation_id, source_type, source_ref,
                                        step_start, step_end, created_at, title,
                                        embed_text, body_text, char_len, embedding
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    rows,
                                )
                            con.execute(
                                """
                                INSERT OR REPLACE INTO conversations(
                                    conversation_id, title, preview, step_count,
                                    last_modified_time, last_user_input_time, workspace_uris,
                                    parent_conversation_id, agent_name, nesting_depth,
                                    root_dir, brain_dir, has_transcript, artifact_files_json,
                                    fingerprint, chunk_count, indexed_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    meta.conversation_id,
                                    meta.title,
                                    meta.preview,
                                    meta.step_count,
                                    meta.last_modified_time,
                                    meta.last_user_input_time,
                                    meta.workspace_uris,
                                    meta.parent_conversation_id,
                                    meta.agent_name,
                                    meta.nesting_depth,
                                    str(meta.root_dir),
                                    str(meta.brain_dir or ""),
                                    1 if meta.has_transcript else 0,
                                    json.dumps(meta.artifact_files),
                                    meta.fingerprint,
                                    len(chunks),
                                    now_iso,
                                ),
                            )
                            self._bump_generation(con)
                    finally:
                        con.close()

                    indexed_convs += 1
                    total_new_chunks += len(chunks)
                    if progress_cb is not None:
                        progress_cb(i, len(to_index), meta, len(chunks))
                except Exception as exc:
                    errors.append(f"{meta.conversation_id[:8]} ({meta.title}): {type(exc).__name__}: {exc}")

            self._last_auto_sync_ts = time.monotonic()
            elapsed = time.perf_counter() - t0
            return {
                "status": "ok" if not errors else "partial",
                "discovered": len(metas),
                "indexed_conversations": indexed_convs,
                "unchanged_conversations": unchanged,
                "pruned_conversations": pruned,
                "chunks_written": total_new_chunks,
                "errors": errors,
                "elapsed_sec": round(elapsed, 3),
            }
        finally:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            lock_file.close()

    def maybe_auto_sync(self) -> Optional[Dict[str, Any]]:
        """Run a fast non-blocking incremental sync if cooldown elapsed."""
        now = time.monotonic()
        if (now - self._last_auto_sync_ts) < self.cfg.auto_sync_cooldown_sec:
            return None
        self._last_auto_sync_ts = now
        return self.sync(force=False, non_blocking=True)

    # -----------------------------------------------------------------------
    # Vector Cache Loading
    # -----------------------------------------------------------------------

    def _ensure_vector_cache(self, con: sqlite3.Connection) -> _VectorCache:
        gen = self._get_generation(con)
        if self._cache.generation == gen:
            return self._cache

        rows = con.execute(
            """
            SELECT c.id, c.conversation_id, c.source_type, c.created_at,
                   COALESCE(v.parent_conversation_id, ''), c.embedding
            FROM chunks c
            LEFT JOIN conversations v ON v.conversation_id = c.conversation_id
            ORDER BY c.id ASC
            """
        ).fetchall()

        n = len(rows)
        dim = self.cfg.embedding_dim
        if n == 0:
            self._cache = _VectorCache(generation=gen)
            return self._cache

        chunk_ids = np.empty(n, dtype=np.int64)
        conv_ids: List[str] = []
        source_types: List[str] = []
        created_dates: List[str] = []
        is_subagent = np.empty(n, dtype=bool)
        mat = np.empty((n, dim), dtype=np.float32)

        for i, (cid_row, conv_id, stype, created, parent_id, blob) in enumerate(rows):
            chunk_ids[i] = cid_row
            conv_ids.append(conv_id)
            source_types.append(stype)
            created_dates.append(short_date(created))
            is_subagent[i] = bool(parent_id)
            vec = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            if vec.shape[0] == dim:
                mat[i] = vec
            else:
                mat[i] = 0.0

        self._cache = _VectorCache(
            generation=gen,
            chunk_ids=chunk_ids,
            conv_ids=conv_ids,
            source_types=source_types,
            created_dates=created_dates,
            is_subagent=is_subagent,
            matrix=mat,
        )
        return self._cache

    # -----------------------------------------------------------------------
    # Hybrid Search (Dense ONNX + SQLite FTS5 BM25 + RRF)
    # -----------------------------------------------------------------------

    def resolve_conversation_id(self, prefix_or_id: str) -> Optional[str]:
        """Resolve a full conversation UUID or unique short prefix."""
        con = self._connect()
        try:
            row = con.execute(
                "SELECT conversation_id FROM conversations WHERE conversation_id = ?",
                (prefix_or_id,),
            ).fetchone()
            if row:
                return row[0]
            rows = con.execute(
                "SELECT conversation_id FROM conversations WHERE conversation_id LIKE ? LIMIT 2",
                (f"{prefix_or_id}%",),
            ).fetchall()
            if len(rows) == 1:
                return rows[0][0]
            return None
        finally:
            con.close()

    def search(
        self,
        query: str,
        top_k: int = 8,
        mode: str = "hybrid",
        source_types: Optional[Sequence[str]] = None,
        conversation_id: Optional[str] = None,
        exclude_conversation_id: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        max_per_conversation: int = 3,
        include_subagents: bool = True,
        auto_sync: bool = True,
    ) -> List[SearchHit]:
        """Search across all indexed conversations using hybrid dense + BM25 RRF."""
        if not query or not query.strip():
            return []

        if auto_sync:
            self.maybe_auto_sync()

        resolved_conv_id: Optional[str] = None
        if conversation_id:
            resolved_conv_id = self.resolve_conversation_id(conversation_id) or conversation_id

        allowed_types: Optional[Set[str]] = set(source_types) if source_types else None
        cand_pool = max(40, top_k * 8)

        con = self._connect()
        try:
            dense_ranks: Dict[int, Tuple[int, float]] = {}  # chunk_id -> (rank_1based, cos_sim)
            bm25_ranks: Dict[int, int] = {}  # chunk_id -> rank_1based

            # 1. Dense semantic search (exact CPU cosine similarity)
            if mode in ("hybrid", "semantic") and self.embedder.is_available:
                cache = self._ensure_vector_cache(con)
                n = len(cache.chunk_ids)
                if n > 0:
                    q_vec = self.embedder.encode_query(query)
                    sims = cache.matrix @ q_vec

                    # Build boolean mask for metadata filters
                    mask = np.ones(n, dtype=bool)
                    if resolved_conv_id:
                        mask &= np.array([c == resolved_conv_id for c in cache.conv_ids], dtype=bool)
                    if exclude_conversation_id:
                        mask &= np.array([c != exclude_conversation_id for c in cache.conv_ids], dtype=bool)
                    if allowed_types is not None:
                        mask &= np.array([t in allowed_types for t in cache.source_types], dtype=bool)
                    if not include_subagents:
                        mask &= ~cache.is_subagent
                    if date_from:
                        mask &= np.array([d >= date_from for d in cache.created_dates], dtype=bool)
                    if date_to:
                        mask &= np.array([d <= date_to for d in cache.created_dates], dtype=bool)

                    valid_idx = np.flatnonzero(mask)
                    if len(valid_idx) > 0:
                        valid_sims = sims[valid_idx]
                        k_take = min(cand_pool, len(valid_idx))
                        if k_take < len(valid_idx):
                            part = np.argpartition(-valid_sims, k_take - 1)[:k_take]
                            top_local = part[np.argsort(-valid_sims[part])]
                        else:
                            top_local = np.argsort(-valid_sims)
                        for rank, loc in enumerate(top_local, start=1):
                            gidx = int(valid_idx[loc])
                            dense_ranks[int(cache.chunk_ids[gidx])] = (rank, float(valid_sims[loc]))

            # 2. Lexical FTS5 BM25 search (strict AND first, then relaxed OR)
            if mode in ("hybrid", "keyword"):
                strict_q, relaxed_q = build_fts_queries(query)
                where_clauses = []
                filter_params: List[Any] = []
                if resolved_conv_id:
                    where_clauses.append("c.conversation_id = ?")
                    filter_params.append(resolved_conv_id)
                if exclude_conversation_id:
                    where_clauses.append("c.conversation_id != ?")
                    filter_params.append(exclude_conversation_id)
                if allowed_types is not None:
                    placeholders = ",".join("?" for _ in allowed_types)
                    where_clauses.append(f"c.source_type IN ({placeholders})")
                    filter_params.extend(sorted(allowed_types))
                if not include_subagents:
                    where_clauses.append("COALESCE(v.parent_conversation_id, '') = ''")
                if date_from:
                    where_clauses.append("substr(c.created_at, 1, 10) >= ?")
                    filter_params.append(date_from)
                if date_to:
                    where_clauses.append("substr(c.created_at, 1, 10) <= ?")
                    filter_params.append(date_to)
                extra_where = (" AND " + " AND ".join(where_clauses)) if where_clauses else ""

                bm25_order: List[int] = []
                seen_bm25: Set[int] = set()
                for fts_q in (strict_q, relaxed_q):
                    if not fts_q or len(bm25_order) >= cand_pool:
                        continue
                    sql = f"""
                        SELECT c.id
                        FROM chunks_fts
                        JOIN chunks c ON c.id = chunks_fts.rowid
                        LEFT JOIN conversations v ON v.conversation_id = c.conversation_id
                        WHERE chunks_fts MATCH ? {extra_where}
                        ORDER BY bm25(chunks_fts, 3.0, 2.0, 1.0)
                        LIMIT ?
                    """
                    try:
                        rows = con.execute(sql, [fts_q, *filter_params, cand_pool]).fetchall()
                    except sqlite3.OperationalError:
                        rows = []
                    for (cid_row,) in rows:
                        if cid_row not in seen_bm25:
                            seen_bm25.add(cid_row)
                            bm25_order.append(int(cid_row))

                for rank, cid_row in enumerate(bm25_order, start=1):
                    bm25_ranks[cid_row] = rank

            # 3. Fuse candidates via Reciprocal Rank Fusion (RRF)
            all_cand_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
            if not all_cand_ids:
                return []

            placeholders = ",".join("?" for _ in all_cand_ids)
            meta_rows = con.execute(
                f"""
                SELECT c.id, c.conversation_id, c.title, c.source_type, c.source_ref,
                       c.step_start, c.step_end, c.created_at, c.body_text,
                       COALESCE(v.parent_conversation_id, ''), COALESCE(v.agent_name, '')
                FROM chunks c
                LEFT JOIN conversations v ON v.conversation_id = c.conversation_id
                WHERE c.id IN ({placeholders})
                """,
                list(all_cand_ids),
            ).fetchall()

            query_terms = {
                t.lower()
                for t in _TOKEN_RE.findall(query)
                if len(t) >= 2 and t.lower() not in _STOPWORDS
            }
            rrf_k = 60.0
            scored: List[SearchHit] = []
            for row in meta_rows:
                (
                    cid_row,
                    conv_id,
                    title,
                    stype,
                    sref,
                    s_start,
                    s_end,
                    created,
                    body,
                    parent_id,
                    agent_name,
                ) = row
                d_info = dense_ranks.get(cid_row)
                b_rank = bm25_ranks.get(cid_row)

                score = 0.0
                if mode == "semantic":
                    score = d_info[1] if d_info else 0.0
                elif mode == "keyword":
                    score = (1.0 / (rrf_k + b_rank)) if b_rank else 0.0
                else:
                    if d_info is not None:
                        score += 1.25 / (rrf_k + d_info[0])
                        # Slight reward for strong absolute semantic similarity
                        if d_info[1] > 0.45:
                            score += 0.004 * (d_info[1] - 0.45)
                    if b_rank is not None:
                        score += 1.00 / (rrf_k + b_rank)

                    # Mild structural priors: curated artifacts & checkpoints carry high density
                    if stype == "artifact":
                        score += 0.0018
                    elif stype == "checkpoint":
                        score += 0.0010

                    # Exact title match bonus
                    if query_terms and title:
                        t_low = title.lower()
                        title_hits = sum(1 for qt in query_terms if qt in t_low)
                        if title_hits:
                            score += min(0.004, 0.0012 * title_hits)

                scored.append(
                    SearchHit(
                        chunk_id=cid_row,
                        conversation_id=conv_id,
                        title=title,
                        source_type=stype,
                        source_ref=sref,
                        step_start=s_start,
                        step_end=s_end,
                        created_at=created,
                        body_text=body,
                        score=score,
                        dense_score=d_info[1] if d_info else None,
                        dense_rank=d_info[0] if d_info else None,
                        bm25_rank=b_rank,
                        parent_conversation_id=parent_id,
                        agent_name=agent_name,
                    )
                )

            scored.sort(key=lambda h: h.score, reverse=True)

            # 4. Enforce per-conversation diversity cap for cross-conversation search
            cap = 0 if resolved_conv_id else max(0, int(max_per_conversation))
            if cap <= 0:
                return scored[:top_k]

            final_hits: List[SearchHit] = []
            conv_counts: Dict[str, int] = {}
            for hit in scored:
                cnt = conv_counts.get(hit.conversation_id, 0)
                if cnt >= cap:
                    continue
                conv_counts[hit.conversation_id] = cnt + 1
                final_hits.append(hit)
                if len(final_hits) >= top_k:
                    break
            return final_hits
        finally:
            con.close()

    # -----------------------------------------------------------------------
    # Catalog, Drill-Down, and Stats
    # -----------------------------------------------------------------------

    def list_conversations(
        self,
        query: Optional[str] = None,
        limit: int = 30,
        include_subagents: bool = False,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        con = self._connect()
        try:
            clauses: List[str] = []
            params: List[Any] = []
            if not include_subagents:
                clauses.append("parent_conversation_id = ''")
            if date_from:
                clauses.append("substr(last_modified_time, 1, 10) >= ?")
                params.append(date_from)
            if date_to:
                clauses.append("substr(last_modified_time, 1, 10) <= ?")
                params.append(date_to)
            if query and query.strip():
                like = f"%{query.strip()}%"
                clauses.append("(title LIKE ? OR preview LIKE ? OR workspace_uris LIKE ? OR artifact_files_json LIKE ?)")
                params.extend([like, like, like, like])

            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = con.execute(
                f"""
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       workspace_uris, parent_conversation_id, agent_name,
                       has_transcript, artifact_files_json, chunk_count
                FROM conversations
                {where}
                ORDER BY last_modified_time DESC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()

            out = []
            for r in rows:
                try:
                    arts = json.loads(r[9]) if r[9] else []
                except Exception:
                    arts = []
                out.append(
                    {
                        "conversation_id": r[0],
                        "conversation_link": f"conversation://{r[0]}",
                        "title": r[1],
                        "preview": r[2][:180],
                        "step_count": r[3],
                        "date": short_date(r[4]),
                        "last_modified_time": r[4],
                        "workspace_uris": r[5],
                        "parent_conversation_id": r[6],
                        "agent_name": r[7],
                        "has_transcript": bool(r[8]),
                        "artifacts": arts,
                        "chunk_count": r[10],
                    }
                )
            return out
        finally:
            con.close()

    def get_conversation_detail(
        self,
        conversation_id: str,
        section: str = "overview",
        step_start: Optional[int] = None,
        step_end: Optional[int] = None,
        artifact_name: Optional[str] = None,
        max_chars: int = 12000,
    ) -> Dict[str, Any]:
        """Inspect a specific conversation's overview, step range, artifact, or chunks."""
        resolved = self.resolve_conversation_id(conversation_id)
        if not resolved:
            return {"error": f"Conversation not found or ambiguous prefix: {conversation_id!r}"}

        con = self._connect()
        try:
            row = con.execute(
                """
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       workspace_uris, parent_conversation_id, agent_name, brain_dir,
                       has_transcript, artifact_files_json, chunk_count
                FROM conversations
                WHERE conversation_id = ?
                """,
                (resolved,),
            ).fetchone()
            if not row:
                return {"error": f"Conversation not found: {resolved}"}

            (
                cid, title, preview, step_count, lmt, workspaces,
                parent_id, agent_name, brain_dir_str, has_t, arts_json, chunk_count,
            ) = row
            artifacts = json.loads(arts_json) if arts_json else []
            brain_dir = Path(brain_dir_str) if brain_dir_str else None

            base_info: Dict[str, Any] = {
                "conversation_id": cid,
                "conversation_link": f"conversation://{cid}",
                "title": title,
                "date": short_date(lmt),
                "last_modified_time": lmt,
                "step_count": step_count,
                "workspace_uris": workspaces,
                "parent_conversation_id": parent_id,
                "agent_name": agent_name,
                "artifacts": artifacts,
                "chunk_count": chunk_count,
            }

            if section == "artifact":
                if not artifact_name:
                    return {**base_info, "error": "Specify artifact_name.", "available_artifacts": artifacts}
                if not brain_dir or not brain_dir.is_dir():
                    return {**base_info, "error": "Brain directory not available on disk."}
                # Prevent path traversal; allow exact match or relative under brain_dir
                candidate = (brain_dir / artifact_name).resolve()
                if not str(candidate).startswith(str(brain_dir.resolve())) or not candidate.is_file():
                    return {**base_info, "error": f"Artifact not found: {artifact_name!r}", "available_artifacts": artifacts}
                txt = candidate.read_text(encoding="utf-8", errors="replace")
                truncated = len(txt) > max_chars
                return {
                    **base_info,
                    "section": "artifact",
                    "artifact_name": artifact_name,
                    "truncated": truncated,
                    "content": txt[:max_chars],
                }

            if section == "steps":
                s0 = int(step_start or 0)
                s1 = int(step_end if step_end is not None else s0 + 40)
                lines: List[str] = []
                if brain_dir:
                    tpath = brain_dir / ".system_generated" / "logs" / "transcript_full.jsonl"
                    if not tpath.is_file():
                        tpath = brain_dir / ".system_generated" / "logs" / "transcript.jsonl"
                    if tpath.is_file():
                        with open(tpath, "r", encoding="utf-8", errors="replace") as f:
                            for raw in f:
                                try:
                                    obj = json.loads(raw)
                                except Exception:
                                    continue
                                sidx = int(obj.get("step_index") or 0)
                                if sidx < s0 or sidx > s1:
                                    continue
                                stype = obj.get("type")
                                if stype == "USER_INPUT":
                                    lines.append(f"[step {sidx} USER] {clean_user_input(str(obj.get('content') or ''))}")
                                elif stype == "PLANNER_RESPONSE":
                                    c = str(obj.get("content") or "").strip()
                                    if c:
                                        lines.append(f"[step {sidx} ASSISTANT] {c}")
                                elif stype == "CHECKPOINT":
                                    lines.append(f"[step {sidx} CHECKPOINT] {str(obj.get('content') or '')[:1200]}")
                                elif stype == "ERROR_MESSAGE":
                                    lines.append(f"[step {sidx} ERROR] {str(obj.get('content') or '')[:400]}")
                if not lines:
                    # Fall back to stored chunks in step range
                    crows = con.execute(
                        """
                        SELECT source_type, source_ref, step_start, step_end, body_text
                        FROM chunks
                        WHERE conversation_id = ? AND step_end >= ? AND step_start <= ?
                        ORDER BY id ASC
                        LIMIT 20
                        """,
                        (cid, s0, s1),
                    ).fetchall()
                    for stype, sref, cs0, cs1, body in crows:
                        lines.append(f"[{stype} {sref} steps {cs0}-{cs1}]\n{body}")
                joined = "\n\n".join(lines)
                return {
                    **base_info,
                    "section": "steps",
                    "step_start": s0,
                    "step_end": s1,
                    "truncated": len(joined) > max_chars,
                    "content": joined[:max_chars],
                }

            if section == "chunks":
                crows = con.execute(
                    """
                    SELECT id, source_type, source_ref, step_start, step_end, created_at, body_text
                    FROM chunks
                    WHERE conversation_id = ?
                    ORDER BY id ASC
                    LIMIT 40
                    """,
                    (cid,),
                ).fetchall()
                items = []
                total_len = 0
                for r in crows:
                    body = r[6]
                    if total_len + len(body) > max_chars:
                        body = body[: max(200, max_chars - total_len)]
                    items.append(
                        {
                            "chunk_id": r[0],
                            "source_type": r[1],
                            "source_ref": r[2],
                            "step_start": r[3],
                            "step_end": r[4],
                            "date": short_date(r[5]),
                            "text": body,
                        }
                    )
                    total_len += len(body)
                    if total_len >= max_chars:
                        break
                return {**base_info, "section": "chunks", "chunks": items}

            # Default: "overview"
            by_type = dict(
                con.execute(
                    "SELECT source_type, COUNT(*) FROM chunks WHERE conversation_id = ? GROUP BY source_type",
                    (cid,),
                ).fetchall()
            )
            subagents = [
                {"conversation_id": r[0], "title": r[1], "agent_name": r[2], "step_count": r[3]}
                for r in con.execute(
                    "SELECT conversation_id, title, agent_name, step_count FROM conversations WHERE parent_conversation_id = ? ORDER BY last_modified_time ASC",
                    (cid,),
                ).fetchall()
            ]
            # Extract user prompts timeline from transcript or turn chunks
            user_prompts: List[str] = []
            if brain_dir:
                tpath = brain_dir / ".system_generated" / "logs" / "transcript.jsonl"
                if not tpath.is_file():
                    tpath = brain_dir / ".system_generated" / "logs" / "transcript_full.jsonl"
                if tpath.is_file():
                    with open(tpath, "r", encoding="utf-8", errors="replace") as f:
                        for raw in f:
                            if '"USER_INPUT"' not in raw:
                                continue
                            try:
                                obj = json.loads(raw)
                            except Exception:
                                continue
                            if obj.get("type") == "USER_INPUT":
                                txt = " ".join(clean_user_input(str(obj.get("content") or "")).split())
                                if txt:
                                    user_prompts.append(f"step {obj.get('step_index', 0)}: {txt[:200]}")
                                if len(user_prompts) >= 35:
                                    break

            ckpt_rows = con.execute(
                """
                SELECT source_ref, body_text
                FROM chunks
                WHERE conversation_id = ? AND source_type = 'checkpoint'
                ORDER BY id DESC
                LIMIT 4
                """,
                (cid,),
            ).fetchall()
            latest_checkpoints = [
                {"ref": r[0], "excerpt": r[1][:600]} for r in reversed(ckpt_rows)
            ]

            return {
                **base_info,
                "section": "overview",
                "preview": preview[:500],
                "chunks_by_type": by_type,
                "subagents": subagents,
                "user_prompts_timeline": user_prompts,
                "latest_checkpoints": latest_checkpoints,
            }
        finally:
            con.close()

    def stats(self) -> Dict[str, Any]:
        con = self._connect()
        try:
            total_convs = con.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            top_convs = con.execute(
                "SELECT COUNT(*) FROM conversations WHERE parent_conversation_id = ''"
            ).fetchone()[0]
            sub_convs = total_convs - top_convs
            total_chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            by_type = dict(
                con.execute(
                    "SELECT source_type, COUNT(*) FROM chunks GROUP BY source_type ORDER BY COUNT(*) DESC"
                ).fetchall()
            )
            date_bounds = con.execute(
                "SELECT MIN(substr(last_modified_time,1,10)), MAX(substr(last_modified_time,1,10)) FROM conversations WHERE last_modified_time != ''"
            ).fetchone()
            meta_map = dict(con.execute("SELECT key, value FROM meta").fetchall())
            db_bytes = self.cfg.db_path.stat().st_size if self.cfg.db_path.exists() else 0
            return {
                "db_path": str(self.cfg.db_path),
                "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                "conversations_total": total_convs,
                "top_level_conversations": top_convs,
                "subagent_conversations": sub_convs,
                "chunks_total": total_chunks,
                "chunks_by_source_type": by_type,
                "date_range": {
                    "earliest": date_bounds[0] if date_bounds else None,
                    "latest": date_bounds[1] if date_bounds else None,
                },
                "embedding_model": meta_map.get("embedding_model", ""),
                "onnx_embedder_ready": self.embedder.is_available,
                "generation": int(meta_map.get("generation", "0")),
                "last_sync_at": meta_map.get("last_sync_at", ""),
                "roots": [str(r) for r in self.cfg.roots],
            }
        finally:
            con.close()
