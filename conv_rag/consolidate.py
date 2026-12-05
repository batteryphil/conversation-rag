"""Offline gbrain fact consolidation, contradiction detection & trajectory exemplars."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from conv_rag.gbrain import GBrainStore, normalize_slug

_STOP = frozenset(
    {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "not", "use", "using"}
)


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())
        if t not in _STOP and not t.isdigit()
    }


def _extract_numbers(text: str) -> List[str]:
    return re.findall(r"\b\d+(?:\.\d+)?\b", text or "")


def _has_contradiction_signal(a: str, b: str) -> Tuple[bool, str]:
    na, nb = _extract_numbers(a), _extract_numbers(b)
    if na and nb and set(na) != set(nb):
        return True, f"numeric mismatch ({na[:3]} vs {nb[:3]})"
    al, bl = a.lower(), b.lower()
    opposites = [
        ("enabled", "disabled"),
        ("true", "false"),
        ("always", "never"),
        ("cpu", "gpu"),
        ("bf16", "int4"),
    ]
    for p, q in opposites:
        if (p in al and q in bl) or (q in al and p in bl):
            return True, f"polarity mismatch ({p!r} vs {q!r})"
    return False, ""


def _cosine_pair(va: Optional[np.ndarray], vb: Optional[np.ndarray], ta: set[str], tb: set[str]) -> Tuple[float, str]:
    if va is not None and vb is not None and va.shape == vb.shape:
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na > 1e-8 and nb > 1e-8:
            return float(np.dot(va, vb) / (na * nb)), "onnx_cosine"
    if not ta or not tb:
        return 0.0, "jaccard"
    inter = len(ta & tb)
    denom = max(1, min(len(ta), len(tb)))
    return float(inter) / float(denom), "token_overlap"


def consolidate_gbrain(
    gbrain: GBrainStore,
    *,
    entity: Optional[str] = None,
    sim_threshold: float = 0.80,
) -> Dict[str, Any]:
    """
    Scan active gbrain_facts (0 MB GPU VRAM) for near-duplicates and potential contradictions.
    Uses stored ONNX embeddings when present, falling back cleanly to token overlap offline.
    """
    ent_slug = normalize_slug(entity) if entity else None
    con = gbrain._connect()
    try:
        where_sql = "WHERE is_active = 1" + (" AND entity = ?" if ent_slug else "")
        params = [ent_slug] if ent_slug else []
        rows = con.execute(
            f"""
            SELECT id, entity, key, content, category, trust_tier, updated_at, embedding
            FROM gbrain_facts
            {where_sql}
            ORDER BY entity, updated_at DESC
            """,
            params,
        ).fetchall()
    finally:
        con.close()

    by_entity: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        vec: Optional[np.ndarray] = None
        blob = r["embedding"]
        if blob:
            arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            if arr.shape[0] == gbrain.cfg.embedding_dim:
                vec = arr
        item = {
            "id": int(r["id"]),
            "entity": str(r["entity"]),
            "key": str(r["key"]),
            "content": str(r["content"]),
            "category": str(r["category"]),
            "trust_tier": str(r["trust_tier"]),
            "updated_at": str(r["updated_at"]),
            "vec": vec,
            "tokens": _tokens(str(r["content"])),
        }
        by_entity.setdefault(item["entity"], []).append(item)

    contradictions: List[Dict[str, Any]] = []
    near_duplicates: List[Dict[str, Any]] = []

    for ent, facts in by_entity.items():
        n = len(facts)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = facts[i], facts[j]
                sim, method = _cosine_pair(a["vec"], b["vec"], a["tokens"], b["tokens"])
                key_same_prefix = a["key"].split("_")[0] == b["key"].split("_")[0]
                eff_thresh = sim_threshold - 0.12 if (key_same_prefix and method == "token_overlap") else sim_threshold
                if sim < eff_thresh:
                    continue
                is_contra, reason = _has_contradiction_signal(a["content"], b["content"])
                rec = {
                    "entity": ent,
                    "similarity": round(sim, 4),
                    "method": method,
                    "fact_a": {"key": a["key"], "updated_at": a["updated_at"], "preview": a["content"][:140]},
                    "fact_b": {"key": b["key"], "updated_at": b["updated_at"], "preview": b["content"][:140]},
                }
                if is_contra:
                    rec["reason"] = reason
                    contradictions.append(rec)
                else:
                    near_duplicates.append(rec)

    contradictions.sort(key=lambda x: -x["similarity"])
    near_duplicates.sort(key=lambda x: -x["similarity"])
    return {
        "status": "ok",
        "entities_scanned": len(by_entity),
        "active_facts_scanned": len(rows),
        "sim_threshold": sim_threshold,
        "contradictions_count": len(contradictions),
        "near_duplicates_count": len(near_duplicates),
        "contradictions": contradictions,
        "near_duplicates": near_duplicates,
    }


def record_trajectory_exemplar(
    gbrain: GBrainStore,
    *,
    task: str,
    tool_chain: Sequence[str],
    outcome: str,
    workspace: str = "",
) -> Dict[str, Any]:
    """Store a successful verified multi-step trajectory in gbrain (write-time secret-guarded)."""
    clean_task = re.sub(r"\s+", " ", (task or "").strip())
    if not clean_task:
        raise ValueError("task must be non-empty")
    digest = hashlib.sha256(clean_task.lower().encode("utf-8")).hexdigest()[:12]
    key = f"traj_{digest}"
    payload = {
        "task": clean_task[:260],
        "tools": [str(t)[:60] for t in list(tool_chain)[:10]],
        "outcome": re.sub(r"\s+", " ", (outcome or "").strip())[:240],
        "workspace": str(workspace)[:120],
    }
    return gbrain.remember(
        "trajectory-exemplars",
        key,
        json.dumps(payload, ensure_ascii=False),
        category="fact",
        provenance="verified_trajectory",
        trust_tier="verified",
        entity_type="topic",
        display_name="Verified Trajectory Exemplars",
        summary="Winning multi-step tool trajectories recalled for few-shot grounding.",
    )


def recall_trajectory_exemplars(
    gbrain: GBrainStore,
    query: str,
    *,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Retrieve matching verified trajectory exemplars (0 MB VRAM)."""
    hits = gbrain.recall_facts(query, entity="trajectory-exemplars", limit=max(1, top_k * 2))
    out: List[Dict[str, Any]] = []
    for h in hits[:top_k]:
        try:
            obj = json.loads(h.content)
            if isinstance(obj, dict) and obj.get("task"):
                obj["score"] = round(float(h.score), 4)
                obj["key"] = h.key
                out.append(obj)
        except Exception:
            out.append({"task": h.key, "tools": [], "outcome": h.content[:200], "score": round(float(h.score), 4)})
    return out
