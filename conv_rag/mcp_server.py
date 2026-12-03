#!/usr/bin/env python3
"""Stdio JSON-RPC 2.0 MCP Server for gbrain Living Memory + Cross-Conversation Hybrid RAG.

Exposes 12 zero-VRAM global tools:
  Above the Line (gbrain Living Memory):
    1. gbrain_remember       - Record/supersede living truth (write-time secret guard + history)
    2. gbrain_forget         - Soft-deprecate outdated truth (keeps Below-the-Line history)
    3. gbrain_entity         - Inspect compiled living entity card, links, and history
    4. gbrain_link           - Connect entities with typed directional relationships
    5. gbrain_neighbors      - Multi-hop BFS graph neighborhood traversal (1-3 hops in SQLite)
    6. gbrain_context_pack   - Strict token-budgeted Above + Below-the-Line memory pack
  Below the Line (Hybrid RAG):
    7. rag_search            - CPU hybrid (ONNX MiniLM + FTS5 BM25 + RRF) search
    8. rag_ask               - Grounded Q&A via any OpenAI-compatible local/remote LLM
    9. rag_conversation      - Drill into a session's overview, step range, artifact, or chunks
   10. rag_list_conversations - Chronological catalog & filter of indexed sessions
   11. rag_sync              - Incremental or full CPU index sync
   12. rag_stats             - Combined RAG + gbrain + optional LLM health telemetry
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Ensure package import works whether launched via script path or -m
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from conv_rag import __version__
from conv_rag.config import RagConfig
from conv_rag.gbrain import GBrainStore
from conv_rag.security import SecretLeakError
from conv_rag.store import ConversationRagStore, SearchHit
from conv_rag.synthesizer import check_local_llm, synthesize_answer

_CFG = RagConfig()
_STORE: Optional[ConversationRagStore] = None
_GBRAIN: Optional[GBrainStore] = None


def _get_store() -> ConversationRagStore:
    global _STORE
    if _STORE is None:
        _STORE = ConversationRagStore(_CFG)
    return _STORE


def _get_gbrain() -> GBrainStore:
    global _GBRAIN
    if _GBRAIN is None:
        _GBRAIN = GBrainStore(_CFG, rag_store=_get_store())
    return _GBRAIN


# =============================================================================
# TOOL SCHEMAS
# =============================================================================

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "rag_search",
        "description": (
            "Search everything done across ALL past Antigravity conversations (turns, artifacts, "
            "compaction checkpoints, scratch code/notes, and legacy conversations) using zero-VRAM "
            "CPU hybrid retrieval (ONNX all-MiniLM-L6-v2 semantic vectors + SQLite FTS5 BM25 + RRF). "
            "Automatically stays up to date via fast incremental sync. Returns ranked snippets with "
            "clickable conversation:// links, dates, and exact step/file references."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language question, topic, project name, file path, command, or error message.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 8,
                    "description": "Maximum number of ranked chunks to return (1-30).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["hybrid", "semantic", "keyword"],
                    "default": "hybrid",
                    "description": "Retrieval mode: hybrid (RRF semantic+BM25, default), semantic only, or keyword BM25 only.",
                },
                "source_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["turn", "artifact", "checkpoint", "scratch", "legacy_fts"],
                    },
                    "description": "Optional filter by source type.",
                },
                "conversation_id": {
                    "type": "string",
                    "description": "Optional full UUID or 8-char prefix to search within a single conversation.",
                },
                "date_from": {
                    "type": "string",
                    "description": "Optional inclusive start date filter (YYYY-MM-DD).",
                },
                "date_to": {
                    "type": "string",
                    "description": "Optional inclusive end date filter (YYYY-MM-DD).",
                },
                "max_per_conversation": {
                    "type": "integer",
                    "default": 3,
                    "description": "Max chunks returned per conversation during global search (0 = unlimited).",
                },
                "include_subagents": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to include subagent conversations.",
                },
                "auto_sync": {
                    "type": "boolean",
                    "default": True,
                    "description": "Automatically incrementally index any newly modified conversations before searching.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "rag_ask",
        "description": (
            "End-to-end cross-conversation RAG question answering powered by any configured "
            "OpenAI-compatible local or remote LLM (CONV_RAG_LLM_URL). Runs hybrid retrieval across "
            "Above-the-Line gbrain facts and Below-the-Line past sessions, then synthesizes a concise, "
            "grounded answer with citations. Gracefully falls back to structured excerpts if the LLM "
            "endpoint is unavailable."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Question about past work, decisions, experiments, architectures, bugs, or files.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 12,
                    "description": "Number of retrieved chunks fed to the local synthesizer (default 12).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["hybrid", "semantic", "keyword"],
                    "default": "hybrid",
                },
                "source_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["turn", "artifact", "checkpoint", "scratch", "legacy_fts"],
                    },
                },
                "conversation_id": {
                    "type": "string",
                    "description": "Optional full UUID or 8-char prefix to focus on one conversation.",
                },
                "date_from": {"type": "string"},
                "date_to": {"type": "string"},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["none", "minimal", "low", "medium"],
                    "default": "low",
                },
                "max_output_tokens": {
                    "type": "integer",
                    "default": 768,
                },
                "auto_sync": {
                    "type": "boolean",
                    "default": True,
                },
            },
            "required": ["question"],
        },
    },
    {
        "name": "rag_conversation",
        "description": (
            "Drill into a specific past conversation by full UUID or 8-char prefix. Supports: "
            "'overview' (metadata, artifacts list, user prompt timeline, latest checkpoints), "
            "'steps' (exact step_start..step_end range from transcript), "
            "'artifact' (read a specific artifact markdown/text file), or 'chunks'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conversation_id": {
                    "type": "string",
                    "description": "Full conversation UUID or unique short prefix (e.g. '1d85bd1c').",
                },
                "section": {
                    "type": "string",
                    "enum": ["overview", "steps", "artifact", "chunks"],
                    "default": "overview",
                },
                "step_start": {"type": "integer"},
                "step_end": {"type": "integer"},
                "artifact_name": {
                    "type": "string",
                    "description": "Artifact filename (required when section='artifact').",
                },
                "max_chars": {
                    "type": "integer",
                    "default": 12000,
                },
            },
            "required": ["conversation_id"],
        },
    },
    {
        "name": "rag_list_conversations",
        "description": (
            "List and filter all indexed Antigravity conversations chronologically with titles, dates, "
            "step counts, artifact lists, and indexed chunk counts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional substring filter matching title, preview, workspace, or artifact filenames.",
                },
                "limit": {"type": "integer", "default": 30},
                "include_subagents": {"type": "boolean", "default": False},
                "date_from": {"type": "string"},
                "date_to": {"type": "string"},
            },
        },
    },
    {
        "name": "rag_sync",
        "description": (
            "Incrementally index new or updated Antigravity conversations into the RAG database "
            "(CPU-only ONNX embeddings, 0 MB GPU VRAM). Pass force=true to rebuild all chunks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Force full re-index even if conversation fingerprints are unchanged.",
                },
                "conversation_id": {
                    "type": "string",
                    "description": "Optional specific conversation UUID or prefix to sync.",
                },
            },
        },
    },
    {
        "name": "rag_stats",
        "description": (
            "Return cross-conversation RAG + gbrain living memory statistics (conversations indexed, "
            "chunks by source type, gbrain entities/facts/history/links, DB size, ONNX embedder readiness, "
            "and optional LLM synthesizer status)."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "gbrain_remember",
        "description": (
            "Record or update an Above-the-Line living truth (decision, verified benchmark, repo path, "
            "architecture, preference, pitfall, or status) for an entity/project. Automatically blocks "
            "secrets/credentials at write time and archives superseded values Below the Line in "
            "fact_history with timestamps. Zero GPU VRAM."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {
                    "type": "string",
                    "description": "Project, hardware, service, repo, or person name (e.g. 'billing-api', 'workstation', 'search-index').",
                },
                "key": {
                    "type": "string",
                    "description": "Short attribute key (e.g. 'architecture', 'repo_path', 'latency_p99', 'pitfall_auth').",
                },
                "content": {
                    "type": "string",
                    "description": "The current verified truth or decision to store Above the Line (never include raw secrets).",
                },
                "category": {
                    "type": "string",
                    "enum": ["fact", "decision", "benchmark", "path", "preference", "pitfall", "architecture", "status", "command"],
                    "default": "fact",
                },
                "provenance": {
                    "type": "string",
                    "default": "agent",
                    "description": "Where/when this was established (e.g. 'conversation://1d85bd1c', 'verified 2026-12-01', 'user_stated').",
                },
                "trust_tier": {
                    "type": "string",
                    "enum": ["user_stated", "verified", "agent_inferred"],
                    "default": "verified",
                },
                "entity_type": {
                    "type": "string",
                    "enum": ["project", "hardware", "service", "architecture", "preference", "person", "repo", "topic"],
                    "default": "project",
                },
                "display_name": {"type": "string", "description": "Optional human-readable display name for the entity."},
                "summary": {"type": "string", "description": "Optional living 1-2 sentence summary for the entity card."},
            },
            "required": ["entity", "key", "content"],
        },
    },
    {
        "name": "gbrain_forget",
        "description": (
            "Soft-deprecate an outdated Above-the-Line fact/decision (sets is_active=0) while preserving "
            "the superseded entry in Below-the-Line fact_history with a reason."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Entity slug or name."},
                "key": {"type": "string", "description": "Specific key to deprecate (omit to deprecate all active facts for entity)."},
                "fact_id": {"type": "integer", "description": "Optional exact fact ID (alternative to entity/key)."},
                "reason": {"type": "string", "default": "deprecated", "description": "Why this fact was retired."},
            },
        },
    },
    {
        "name": "gbrain_entity",
        "description": (
            "Inspect a compiled Above-the-Line Entity Card (summary, grouped current facts, knowledge graph links, "
            "and Below-the-Line superseded history), OR omit 'name' to list all living entities."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Optional entity name/slug. Omit to list all active entities."},
                "include_history": {"type": "boolean", "default": True},
                "entity_type": {"type": "string", "description": "Optional filter when listing entities."},
            },
        },
    },
    {
        "name": "gbrain_link",
        "description": (
            "Connect two entities in the gbrain knowledge graph with a directional relationship "
            "(e.g. source='api-gateway', relationship='depends_on', target='redis-cache')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_entity": {"type": "string"},
                "target_entity": {"type": "string"},
                "relationship": {"type": "string"},
                "note": {"type": "string", "default": ""},
            },
            "required": ["source_entity", "target_entity", "relationship"],
        },
    },
    {
        "name": "gbrain_neighbors",
        "description": (
            "Traverse the gbrain entity knowledge graph up to depth 1-3 hops around an entity "
            "(incoming + outgoing links) directly in SQLite (0 external daemons, 0 MB VRAM)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Center entity slug or display name."},
                "depth": {"type": "integer", "default": 2, "description": "Traversal hops (1-3)."},
                "max_nodes": {"type": "integer", "default": 50, "description": "Max nodes returned (2-200)."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "gbrain_context_pack",
        "description": (
            "Build a compact, strict token-budgeted memory block combining Above-the-Line living truth "
            "(gbrain entities/facts) FIRST + Below-the-Line raw conversation evidence (hybrid RAG chunks) SECOND. "
            "Runs 100% on CPU (0 MB GPU VRAM, ~20 ms)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic, question, or task prompt to pack memory for."},
                "token_budget": {"type": "integer", "default": 600, "description": "Target max tokens (~150-2000)."},
                "entity": {"type": "string", "description": "Optional entity focus."},
                "include_rag": {"type": "boolean", "default": True, "description": "Include Below-the-Line RAG chunks after living facts."},
                "rag_top_k": {"type": "integer", "default": 4},
                "auto_sync": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
]


# =============================================================================
# TOOL HANDLERS
# =============================================================================


def _format_hits_markdown(query: str, hits: List[SearchHit], elapsed_ms: float) -> str:
    if not hits:
        return f"No matches found for query: {query!r} ({elapsed_ms:.1f} ms)."

    lines: List[str] = [
        f"Found {len(hits)} hits across {len({h.conversation_id for h in hits})} conversations ({elapsed_ms:.1f} ms):"
    ]
    for i, h in enumerate(hits, start=1):
        meta_bits = [
            f"date={h.created_at[:10] if h.created_at else 'unknown'}",
            f"type={h.source_type}",
            f"ref={h.source_ref}",
        ]
        if h.dense_score is not None:
            meta_bits.append(f"cos={h.dense_score:.3f}")
        if h.bm25_rank is not None:
            meta_bits.append(f"bm25=#{h.bm25_rank}")
        if h.parent_conversation_id:
            meta_bits.append(f"subagent({h.agent_name or 'child'}) of {h.parent_conversation_id[:8]}")

        snippet = h.body_text.strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200].rstrip() + " ..."
        lines.append(
            f"\n### [{i}] [{h.title}](conversation://{h.conversation_id}) (`{h.conversation_id[:8]}`)\n"
            f"*{' | '.join(meta_bits)}*\n\n"
            f"{snippet}"
        )
    return "\n".join(lines)


def _handle_rag_search(args: Dict[str, Any]) -> str:
    store = _get_store()
    query = str(args.get("query") or "").strip()
    if not query:
        return "Error: 'query' is required."
    top_k = max(1, min(30, int(args.get("top_k", 8))))
    mode = str(args.get("mode") or "hybrid")
    source_types = args.get("source_types")
    conversation_id = args.get("conversation_id")
    date_from = args.get("date_from")
    date_to = args.get("date_to")
    max_per_conv = int(args.get("max_per_conversation", 3))
    include_subagents = bool(args.get("include_subagents", True))
    auto_sync = bool(args.get("auto_sync", True))

    t0 = time.perf_counter()
    hits = store.search(
        query=query,
        top_k=top_k,
        mode=mode,
        source_types=source_types,
        conversation_id=conversation_id,
        date_from=date_from,
        date_to=date_to,
        max_per_conversation=max_per_conv,
        include_subagents=include_subagents,
        auto_sync=auto_sync,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _format_hits_markdown(query, hits, elapsed_ms)


def _handle_rag_ask(args: Dict[str, Any]) -> str:
    store = _get_store()
    gbrain = _get_gbrain()
    question = str(args.get("question") or "").strip()
    if not question:
        return "Error: 'question' is required."
    top_k = max(1, min(24, int(args.get("top_k", 12))))
    mode = str(args.get("mode") or "hybrid")
    source_types = args.get("source_types")
    conversation_id = args.get("conversation_id")
    date_from = args.get("date_from")
    date_to = args.get("date_to")
    reasoning_effort = str(args.get("reasoning_effort") or "low")
    max_output_tokens = max(128, min(2048, int(args.get("max_output_tokens", 768))))
    auto_sync = bool(args.get("auto_sync", True))

    t0 = time.perf_counter()
    gb_facts = gbrain.recall_facts(question, limit=6) if not conversation_id else []
    hits = store.search(
        query=question,
        top_k=top_k,
        mode=mode,
        source_types=source_types,
        conversation_id=conversation_id,
        date_from=date_from,
        date_to=date_to,
        max_per_conversation=3 if not conversation_id else 0,
        include_subagents=True,
        auto_sync=auto_sync,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    result = synthesize_answer(
        question=question,
        hits=hits,
        cfg=_CFG,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        gbrain_facts=gb_facts,
    )

    out_lines = [result["answer"].strip()]
    if gb_facts:
        out_lines.append("\n---\n**Living Memory (gbrain Above the Line):**")
        for i, f in enumerate(gb_facts[:6], start=1):
            out_lines.append(f"- [F{i}] `{f.display_name}.{f.key}` ({f.category} | {f.updated_at[:10]}): {f.content[:180]}")

    sources = result.get("sources") or []
    if sources:
        out_lines.append("\n---\n**Conversation Sources (Below the Line):**")
        for s in sources:
            out_lines.append(
                f"- [S{s['index']}] [{s['title']}]({s['link']}) "
                f"(`{s['conversation_id'][:8]}` | {s['date']} | {s['ref']})"
            )

    footer_bits = [
        f"mode={result.get('mode')}",
        f"retrieval={retrieval_ms:.1f}ms ({len(gb_facts)} facts + {len(hits)} chunks)",
    ]
    if result.get("elapsed_sec") is not None:
        footer_bits.append(f"synth={result['elapsed_sec']:.2f}s")
    if result.get("tokens_saved_est"):
        footer_bits.append(f"est. ~{result['tokens_saved_est']:,} cloud toks saved")
    if result.get("warning"):
        footer_bits.append(f"note: {result['warning']}")
    out_lines.append(f"\n[conversation-rag+gbrain | {' | '.join(footer_bits)}]")
    return "\n".join(out_lines)


def _handle_rag_conversation(args: Dict[str, Any]) -> str:
    store = _get_store()
    cid = str(args.get("conversation_id") or "").strip()
    if not cid:
        return "Error: 'conversation_id' is required."
    detail = store.get_conversation_detail(
        conversation_id=cid,
        section=str(args.get("section") or "overview"),
        step_start=args.get("step_start"),
        step_end=args.get("step_end"),
        artifact_name=args.get("artifact_name"),
        max_chars=max(500, min(40000, int(args.get("max_chars", 12000)))),
    )
    return json.dumps(detail, indent=2, ensure_ascii=False)


def _handle_rag_list_conversations(args: Dict[str, Any]) -> str:
    store = _get_store()
    rows = store.list_conversations(
        query=args.get("query"),
        limit=max(1, min(200, int(args.get("limit", 30)))),
        include_subagents=bool(args.get("include_subagents", False)),
        date_from=args.get("date_from"),
        date_to=args.get("date_to"),
    )
    if not rows:
        return "No matching conversations indexed."
    lines = [f"Indexed conversations ({len(rows)} shown):"]
    for r in rows:
        art_tag = f" | artifacts={len(r['artifacts'])}" if r["artifacts"] else ""
        sub_tag = f" | subagent({r['agent_name']})" if r["parent_conversation_id"] else ""
        lines.append(
            f"- [{r['title']}]({r['conversation_link']}) (`{r['conversation_id'][:8]}`) — "
            f"{r['date']} | steps={r['step_count']} | chunks={r['chunk_count']}{art_tag}{sub_tag}"
        )
    return "\n".join(lines)


def _handle_rag_sync(args: Dict[str, Any]) -> str:
    store = _get_store()
    res = store.sync(
        force=bool(args.get("force", False)),
        conversation_id=args.get("conversation_id"),
    )
    return json.dumps(res, indent=2, ensure_ascii=False)


def _handle_rag_stats(args: Dict[str, Any]) -> str:
    store = _get_store()
    gbrain = _get_gbrain()
    st = store.stats()
    st["gbrain"] = gbrain.stats()
    st["local_llm_synthesizer"] = check_local_llm(_CFG, timeout=1.5)
    return json.dumps(st, indent=2, ensure_ascii=False)


def _handle_gbrain_remember(args: Dict[str, Any]) -> str:
    gbrain = _get_gbrain()
    try:
        res = gbrain.remember(
            entity=str(args.get("entity") or "").strip(),
            key=str(args.get("key") or "").strip(),
            content=str(args.get("content") or "").strip(),
            category=str(args.get("category") or "fact"),
            provenance=str(args.get("provenance") or "agent"),
            trust_tier=str(args.get("trust_tier") or "verified"),
            entity_type=str(args.get("entity_type") or "project"),
            display_name=args.get("display_name"),
            summary=args.get("summary"),
        )
    except SecretLeakError as exc:
        return json.dumps(
            {
                "status": "rejected_secret",
                "error": str(exc),
                "findings": [f.to_dict() for f in exc.findings],
            },
            indent=2,
            ensure_ascii=False,
        )
    return json.dumps(res, indent=2, ensure_ascii=False)


def _handle_gbrain_forget(args: Dict[str, Any]) -> str:
    gbrain = _get_gbrain()
    res = gbrain.forget(
        entity=args.get("entity"),
        key=args.get("key"),
        fact_id=args.get("fact_id"),
        reason=str(args.get("reason") or "deprecated"),
    )
    return json.dumps(res, indent=2, ensure_ascii=False)


def _handle_gbrain_entity(args: Dict[str, Any]) -> str:
    gbrain = _get_gbrain()
    name = str(args.get("name") or "").strip()
    if not name:
        ents = gbrain.list_entities(entity_type=args.get("entity_type"))
        return json.dumps({"entities": ents, "count": len(ents)}, indent=2, ensure_ascii=False)
    detail = gbrain.get_entity(name, include_history=bool(args.get("include_history", True)))
    return json.dumps(detail, indent=2, ensure_ascii=False)


def _handle_gbrain_link(args: Dict[str, Any]) -> str:
    gbrain = _get_gbrain()
    try:
        res = gbrain.link(
            source_entity=str(args.get("source_entity") or "").strip(),
            target_entity=str(args.get("target_entity") or "").strip(),
            relationship=str(args.get("relationship") or "").strip(),
            note=str(args.get("note") or ""),
        )
    except SecretLeakError as exc:
        return json.dumps(
            {
                "status": "rejected_secret",
                "error": str(exc),
                "findings": [f.to_dict() for f in exc.findings],
            },
            indent=2,
            ensure_ascii=False,
        )
    return json.dumps(res, indent=2, ensure_ascii=False)


def _handle_gbrain_neighbors(args: Dict[str, Any]) -> str:
    gbrain = _get_gbrain()
    name = str(args.get("name") or "").strip()
    if not name:
        return "Error: 'name' is required."
    res = gbrain.neighbors(
        name=name,
        depth=max(1, min(3, int(args.get("depth", 2)))),
        max_nodes=max(2, min(200, int(args.get("max_nodes", 50)))),
    )
    return json.dumps(res, indent=2, ensure_ascii=False)


def _handle_gbrain_context_pack(args: Dict[str, Any]) -> str:
    gbrain = _get_gbrain()
    query = str(args.get("query") or "").strip()
    if not query:
        return "Error: 'query' is required."
    t0 = time.perf_counter()
    pack = gbrain.context_pack(
        query=query,
        token_budget=max(150, min(2500, int(args.get("token_budget", 600)))),
        entity=args.get("entity"),
        include_rag=bool(args.get("include_rag", True)),
        rag_top_k=max(1, min(10, int(args.get("rag_top_k", 4)))),
        auto_sync=bool(args.get("auto_sync", True)),
    )
    ms = (time.perf_counter() - t0) * 1000.0
    md = pack["markdown"] or f"No living facts or conversation excerpts matched: {query!r}"
    return (
        f"{md}\n\n"
        f"[gbrain_context_pack | {pack['above_count']} living facts + {pack['below_count']} RAG excerpts | "
        f"~{pack['est_tokens']} toks | {ms:.1f}ms]"
    )


TOOL_HANDLERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "rag_search": _handle_rag_search,
    "rag_ask": _handle_rag_ask,
    "rag_conversation": _handle_rag_conversation,
    "rag_list_conversations": _handle_rag_list_conversations,
    "rag_sync": _handle_rag_sync,
    "rag_stats": _handle_rag_stats,
    "gbrain_remember": _handle_gbrain_remember,
    "gbrain_forget": _handle_gbrain_forget,
    "gbrain_entity": _handle_gbrain_entity,
    "gbrain_link": _handle_gbrain_link,
    "gbrain_neighbors": _handle_gbrain_neighbors,
    "gbrain_context_pack": _handle_gbrain_context_pack,
}


OFFLOAD_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "local_distill_files",
        "description": (
            "Distill 1..N local source files via your configured OpenAI-compatible local LLM "
            "(CONV_RAG_LLM_URL) using AST + smart-window slicing before pulling large files into cloud context."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "files": {"type": "array", "items": {"type": "string"}, "description": "Absolute or workspace paths."},
                "question": {"type": "string", "description": "Targeted question to answer from the files."},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
                "full_file": {"type": "boolean", "default": False},
                "max_chars_per_file": {"type": "integer", "default": 16500},
                "max_output_tokens": {"type": "integer", "default": 1024},
            },
            "required": ["files", "question"],
        },
    },
    {
        "name": "local_codebase_qa",
        "description": (
            "Scan up to N source files in a directory locally (skipping vendor/node_modules/minified bundles) "
            "and return an architecture/symbol brief with exact file:line pointers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string"},
                "question": {"type": "string"},
                "glob": {"type": "string", "default": "*"},
                "max_files": {"type": "integer", "default": 16},
                "query_terms": {"type": "array", "items": {"type": "string"}},
                "max_output_tokens": {"type": "integer", "default": 1024},
            },
            "required": ["directory", "question"],
        },
    },
    {
        "name": "local_draft_code",
        "description": (
            "Draft unit tests, boilerplate, or refactors locally. Pass write_to_path to write directly to disk "
            "inside CONV_RAG_DRAFT_ROOTS (or cwd) with automatic secret scanning, zero-VRAM syntax checking, "
            "and a compact symbol-outline receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
                "target_file": {"type": "string"},
                "context_files": {"type": "array", "items": {"type": "string"}},
                "write_to_path": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
                "max_output_tokens": {"type": "integer", "default": 3072},
            },
            "required": ["instruction"],
        },
    },
    {
        "name": "local_triage_log",
        "description": "Condense noisy build, compiler, or test logs into root cause + line citations locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_text": {"type": "string"},
                "log_path": {"type": "string"},
                "focus": {"type": "string", "default": ""},
                "max_output_tokens": {"type": "integer", "default": 768},
            },
        },
    },
]


def _local_offload_enabled() -> bool:
    return os.environ.get("CONV_RAG_ENABLE_LOCAL_OFFLOAD", "0").strip().lower() in {"1", "true", "yes", "on"}


def _handle_local_distill_files(args: Dict[str, Any]) -> str:
    from conv_rag.local_offload import distill_files

    res = distill_files(
        RagConfig(),
        args.get("files") or [],
        str(args.get("question") or ""),
        max_chars_per_file=int(args.get("max_chars_per_file", 16500)),
        start_line=args.get("start_line"),
        end_line=args.get("end_line"),
        full_file=bool(args.get("full_file", False)),
        max_output_tokens=int(args.get("max_output_tokens", 1024)),
    )
    return f"{res['answer']}\n\n[local_distill_files | {res['files_read']} file(s) | {res['wall_sec']}s]"


def _handle_local_codebase_qa(args: Dict[str, Any]) -> str:
    from conv_rag.local_offload import codebase_qa

    res = codebase_qa(
        RagConfig(),
        str(args.get("directory") or "."),
        str(args.get("question") or ""),
        glob=str(args.get("glob") or "*"),
        max_files=int(args.get("max_files", 16)),
        query_terms=args.get("query_terms"),
        max_output_tokens=int(args.get("max_output_tokens", 1024)),
    )
    return f"{res['answer']}\n\n[local_codebase_qa | {res['files_read']} file(s) | {res['wall_sec']}s]"


def _handle_local_draft_code(args: Dict[str, Any]) -> str:
    from conv_rag.local_offload import draft_code

    res = draft_code(
        RagConfig(),
        str(args.get("instruction") or ""),
        target_file=args.get("target_file"),
        context_files=args.get("context_files"),
        write_to_path=args.get("write_to_path"),
        overwrite=bool(args.get("overwrite", False)),
        max_output_tokens=int(args.get("max_output_tokens", 3072)),
    )
    if res.get("written_path"):
        return f"{res['receipt_text']}\n\n[local_draft_code | direct_write | {res['wall_sec']}s]"
    return str(res.get("code") or "")


def _handle_local_triage_log(args: Dict[str, Any]) -> str:
    from conv_rag.local_offload import triage_log

    res = triage_log(
        RagConfig(),
        log_text=str(args.get("log_text") or ""),
        log_path=args.get("log_path"),
        focus=str(args.get("focus") or ""),
        max_output_tokens=int(args.get("max_output_tokens", 768)),
    )
    return f"{res['summary']}\n\n[local_triage_log | {res['total_lines']} lines | {res['wall_sec']}s]"


OFFLOAD_TOOL_HANDLERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "local_distill_files": _handle_local_distill_files,
    "local_codebase_qa": _handle_local_codebase_qa,
    "local_draft_code": _handle_local_draft_code,
    "local_triage_log": _handle_local_triage_log,
}


# =============================================================================
# STDIO JSON-RPC 2.0 MCP LOOP
# =============================================================================


def _write_msg(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_rpc_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    # JSON-RPC notifications have no id and expect no response
    if req_id is None:
        return None

    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "conversation-rag", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        active_tools = list(TOOLS) + (list(OFFLOAD_TOOLS) if _local_offload_enabled() else [])
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": active_tools}}

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = TOOL_HANDLERS.get(name)
        if handler is None and _local_offload_enabled():
            handler = OFFLOAD_TOOL_HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name!r}"},
            }
        try:
            text_out = handler(arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text_out}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error in {name}: {type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def main() -> None:
    if "--with-local-offload" in sys.argv[1:]:
        os.environ["CONV_RAG_ENABLE_LOCAL_OFFLOAD"] = "1"
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            )
            continue

        resp = handle_rpc_request(msg)
        if resp is not None:
            _write_msg(resp)


if __name__ == "__main__":
    main()
