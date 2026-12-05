#!/usr/bin/env python3
"""Command-line interface for Antigravity Cross-Conversation Hybrid RAG."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from conv_rag.config import RagConfig
from conv_rag.embedder import OnnxMiniLMEmbedder, TorchGpuMiniLMEmbedder
from conv_rag.store import ConversationRagStore
from conv_rag.synthesizer import check_local_llm, synthesize_answer


def _cmd_sync(args: argparse.Namespace, cfg: RagConfig) -> int:
    if args.device == "gpu":
        embedder = TorchGpuMiniLMEmbedder(cfg)
        bs = args.batch_size if args.batch_size is not None else 256
    else:
        os.environ["HIP_VISIBLE_DEVICES"] = ""
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        embedder = OnnxMiniLMEmbedder(cfg)
        bs = args.batch_size if args.batch_size is not None else 64
    store = ConversationRagStore(cfg, embedder=embedder)

    def _progress(i: int, total: int, meta: object, n_chunks: int) -> None:
        if not args.quiet:
            cid = getattr(meta, "conversation_id", "")[:8]
            title = getattr(meta, "title", "")[:52]
            print(f"[{i:2d}/{total:2d}] {cid} | {n_chunks:4d} chunks | {title}", flush=True)

    res = store.sync(
        force=args.force,
        conversation_id=args.conversation_id,
        non_blocking=args.non_blocking,
        batch_size=bs,
        progress_cb=None if args.quiet else _progress,
    )
    if not args.quiet:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("status") in ("ok", "skipped_locked") else 1


def _cmd_search(args: argparse.Namespace, cfg: RagConfig) -> int:
    store = ConversationRagStore(cfg)
    t0 = time.perf_counter()
    hits = store.search(
        query=args.query,
        top_k=args.top_k,
        mode=args.mode,
        source_types=args.source_type or None,
        conversation_id=args.conversation_id,
        date_from=args.date_from,
        date_to=args.date_to,
        max_per_conversation=args.max_per_conv,
        include_subagents=not args.no_subagents,
        auto_sync=not args.no_auto_sync,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if args.json:
        print(json.dumps({"query": args.query, "elapsed_ms": round(ms, 2), "hits": [h.to_dict() for h in hits]}, indent=2, ensure_ascii=False))
        return 0
    print(f"Found {len(hits)} hits ({ms:.1f} ms):\n")
    for i, h in enumerate(hits, start=1):
        cos = f"cos={h.dense_score:.3f}" if h.dense_score is not None else "cos=-"
        bm = f"bm25=#{h.bm25_rank}" if h.bm25_rank is not None else "bm25=-"
        print(f"[{i}] {h.title} ({h.conversation_id[:8]}) | {h.created_at[:10]} | {h.source_type} | {h.source_ref} | {cos} {bm}")
        snippet = h.body_text.strip()
        if len(snippet) > 500:
            snippet = snippet[:500].rstrip() + " ..."
        print(snippet)
        print("-" * 72)
    return 0


def _cmd_ask(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    store = ConversationRagStore(cfg)
    gb = GBrainStore(cfg, rag_store=store)
    t0 = time.perf_counter()
    gb_facts = gb.recall_facts(args.question, limit=6) if not args.conversation_id else []
    hits = store.search(
        query=args.question,
        top_k=args.top_k,
        mode=args.mode,
        source_types=args.source_type or None,
        conversation_id=args.conversation_id,
        date_from=args.date_from,
        date_to=args.date_to,
        max_per_conversation=3 if not args.conversation_id else 0,
        auto_sync=not args.no_auto_sync,
    )
    ret_ms = (time.perf_counter() - t0) * 1000.0
    res = synthesize_answer(
        question=args.question,
        hits=hits,
        cfg=cfg,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_tokens,
        gbrain_facts=gb_facts,
    )
    if args.json:
        res["retrieval_ms"] = round(ret_ms, 2)
        res["gbrain_facts"] = [f.to_dict() for f in gb_facts]
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    print(res["answer"])
    if gb_facts:
        print("\nLiving Memory (gbrain):")
        for i, f in enumerate(gb_facts[:6], start=1):
            print(f"  [F{i}] {f.display_name}.{f.key} ({f.category} | {f.updated_at[:10]}): {f.content[:140]}")
    print("\nConversation Sources:")
    for s in res.get("sources") or []:
        print(f"  [S{s['index']}] {s['title']} ({s['conversation_id'][:8]} | {s['date']} | {s['ref']})")
    print(
        f"\n[mode={res.get('mode')} | retrieval={ret_ms:.1f}ms ({len(gb_facts)} facts + {len(hits)} chunks) | "
        f"synth={res.get('elapsed_sec')}s | saved~{res.get('tokens_saved_est', 0)} toks]"
    )
    if res.get("warning"):
        print(f"Warning: {res['warning']}", file=sys.stderr)
    return 0


def _cmd_list(args: argparse.Namespace, cfg: RagConfig) -> int:
    store = ConversationRagStore(cfg)
    rows = store.list_conversations(
        query=args.query,
        limit=args.limit,
        include_subagents=args.include_subagents,
        date_from=args.date_from,
        date_to=args.date_to,
    )
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    for r in rows:
        art = f" art={len(r['artifacts'])}" if r["artifacts"] else ""
        print(f"{r['conversation_id'][:8]} | {r['date']} | steps={r['step_count']:5d} | chunks={r['chunk_count']:4d}{art} | {r['title']}")
    return 0


def _cmd_show(args: argparse.Namespace, cfg: RagConfig) -> int:
    store = ConversationRagStore(cfg)
    detail = store.get_conversation_detail(
        conversation_id=args.conversation_id,
        section=args.section,
        step_start=args.step_start,
        step_end=args.step_end,
        artifact_name=args.artifact_name,
        max_chars=args.max_chars,
    )
    print(json.dumps(detail, indent=2, ensure_ascii=False))
    return 0


def _cmd_stats(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    store = ConversationRagStore(cfg)
    gb = GBrainStore(cfg, rag_store=store)
    st = store.stats()
    st["gbrain"] = gb.stats()
    st["local_llm_synthesizer"] = check_local_llm(cfg, timeout=1.5)
    print(json.dumps(st, indent=2, ensure_ascii=False))
    return 0


def _cmd_remember(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    res = gb.remember(
        entity=args.entity,
        key=args.key,
        content=args.content,
        category=args.category,
        provenance=args.provenance,
        trust_tier=args.trust_tier,
        entity_type=args.entity_type,
        display_name=args.display_name,
        summary=args.summary,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_forget(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    res = gb.forget(entity=args.entity, key=args.key, fact_id=args.fact_id, reason=args.reason)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_entity(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    if not args.name:
        ents = gb.list_entities(entity_type=args.entity_type)
        if args.json:
            print(json.dumps(ents, indent=2, ensure_ascii=False))
        else:
            for e in ents:
                print(
                    f"{e['entity']:20s} | {e['entity_type']:10s} | facts={e['active_facts']:2d} | "
                    f"links={e['link_count']:2d} | {e['display_name']}: {e['summary'][:70]}"
                )
        return 0
    detail = gb.get_entity(args.name, include_history=not args.no_history)
    print(json.dumps(detail, indent=2, ensure_ascii=False))
    return 0


def _cmd_link(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    res = gb.link(args.source_entity, args.target_entity, args.relationship, note=args.note)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_pack(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    store = ConversationRagStore(cfg)
    gb = GBrainStore(cfg, rag_store=store)
    t0 = time.perf_counter()
    pack = gb.context_pack(
        query=args.query,
        token_budget=args.budget,
        entity=args.entity,
        include_rag=not args.facts_only,
        rag_top_k=args.rag_top_k,
        auto_sync=not args.no_auto_sync,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if args.json:
        pack["elapsed_ms"] = round(ms, 2)
        print(json.dumps(pack, indent=2, ensure_ascii=False))
    else:
        print(pack["markdown"])
        print(f"\n[{pack['above_count']} living facts + {pack['below_count']} RAG excerpts | ~{pack['est_tokens']} toks | {ms:.1f}ms]")
    return 0


def _cmd_delta(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    print(json.dumps(gb.delta(args.since, limit=args.limit), indent=2, ensure_ascii=False))
    return 0


def _cmd_neighbors(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    res = gb.neighbors(args.name, depth=args.depth, max_nodes=args.max_nodes)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("found") else 1
    if not res.get("found"):
        print(f"Entity not found: {args.name}")
        return 1
    print(f"Neighborhood of '{res['center']}' (depth={res['depth']}, nodes={len(res['nodes'])}, edges={len(res['edges'])})")
    for n in res["nodes"]:
        print(f"  [hop {n['hop']}] {n['entity']} ({n['display_name']} | {n['entity_type']} | {n['active_facts']} facts)")
    for e in res["edges"]:
        note = f" — {e['note']}" if e["note"] else ""
        print(f"  {e['source_entity']} --[{e['relationship']}]--> {e['target_entity']}{note}")
    return 0


def _cmd_export(args: argparse.Namespace, cfg: RagConfig) -> int:
    from pathlib import Path

    from conv_rag.canon import export_canon
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    res = export_canon(gb, Path(args.output_dir), include_history=args.include_history)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate(args: argparse.Namespace, cfg: RagConfig) -> int:
    from pathlib import Path

    from conv_rag.canon import validate_canon

    deny = Path(args.deny_file).expanduser() if args.deny_file else cfg.effective_secret_deny_file
    res = validate_canon(Path(args.canon_dir), deny_file=deny)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


def _cmd_import(args: argparse.Namespace, cfg: RagConfig) -> int:
    from pathlib import Path

    from conv_rag.canon import import_canon
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    deny = Path(args.deny_file).expanduser() if args.deny_file else cfg.effective_secret_deny_file
    res = import_canon(
        gb,
        Path(args.canon_dir),
        validate=not args.no_validate,
        dry_run=args.dry_run,
        deny_file=deny,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("status") != "validation_failed" else 1


def _cmd_reembed(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    res = gb.reembed_stale(batch_size=args.batch_size)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("status") == "ok" else 1


def _cmd_ui(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.ui_server import serve_ui

    return serve_ui(cfg, host=args.host, port=args.port)


def _cmd_consolidate(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.consolidate import consolidate_gbrain
    from conv_rag.gbrain import GBrainStore

    gb = GBrainStore(cfg)
    rep = consolidate_gbrain(gb, entity=args.entity, sim_threshold=float(args.threshold))
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(
            f"gbrain consolidate: scanned {rep['active_facts_scanned']} active facts across "
            f"{rep['entities_scanned']} entities (threshold={rep['sim_threshold']:.2f})"
        )
        print(
            f"  Potential contradictions: {rep['contradictions_count']} | "
            f"Near duplicates: {rep['near_duplicates_count']}"
        )
        for item in rep["contradictions"][:8]:
            print(
                f"  [CONFLICT {item['similarity']:.3f}] {item['entity']}: "
                f"{item['fact_a']['key']} vs {item['fact_b']['key']} ({item['reason']})"
            )
        for item in rep["near_duplicates"][:8]:
            print(
                f"  [DUP {item['similarity']:.3f}] {item['entity']}: "
                f"{item['fact_a']['key']} ~ {item['fact_b']['key']}"
            )
    return 0


def _cmd_distill(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.local_offload import distill_files

    res = distill_files(
        cfg,
        args.files,
        args.question,
        max_chars_per_file=args.max_chars,
        start_line=args.start_line,
        end_line=args.end_line,
        full_file=args.full_file,
        max_output_tokens=args.max_tokens,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(res["answer"])
    return 0


def _cmd_qa(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.local_offload import codebase_qa

    res = codebase_qa(
        cfg,
        args.directory,
        args.question,
        glob=args.glob,
        max_files=args.max_files,
        max_output_tokens=args.max_tokens,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(res["answer"])
    return 0


def _cmd_draft(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.local_offload import draft_code

    res = draft_code(
        cfg,
        args.instruction,
        target_file=args.target,
        context_files=args.context or (),
        write_to_path=args.write,
        overwrite=args.overwrite,
        max_output_tokens=args.max_tokens,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif res.get("written_path"):
        print(res["receipt_text"])
    else:
        print(res["code"])
    return 0


def _cmd_triage(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.local_offload import triage_log

    log_text = "" if args.file else sys.stdin.read()
    res = triage_log(
        cfg,
        log_text=log_text,
        log_path=args.file,
        focus=args.focus,
        max_output_tokens=args.max_tokens,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(res["summary"])
    return 0


def _cmd_research(args: argparse.Namespace, cfg: RagConfig) -> int:
    from conv_rag.idle_researcher import (
        load_state,
        render_systemd_units,
        run_research,
        save_state,
    )

    workspace = Path(args.workspace).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    topics_file = Path(args.topics).expanduser().resolve() if args.topics else None

    if args.print_systemd:
        print(render_systemd_units(workspace, output_dir, topics_file=topics_file))
        return 0

    if args.pause:
        st = load_state(output_dir)
        st["paused"] = True
        save_state(output_dir, st)
        print(json.dumps({"paused": True, "output_dir": str(output_dir)}, indent=2))
        return 0

    if args.resume:
        st = load_state(output_dir)
        st["paused"] = False
        save_state(output_dir, st)
        print(json.dumps({"paused": False, "output_dir": str(output_dir)}, indent=2))
        return 0

    if args.status:
        st = load_state(output_dir)
        print(
            json.dumps(
                {
                    "paused": bool(st.get("paused")),
                    "total_ideas": len(st.get("ideas") or []),
                    "runs_completed": int(st.get("runs_completed") or 0),
                    "last_run_at": st.get("last_run_at"),
                    "workspace": str(workspace),
                    "output_dir": str(output_dir),
                    "index_file": str(output_dir / "INDEX.md"),
                },
                indent=2,
            )
        )
        return 0

    if args.list:
        idx = output_dir / "INDEX.md"
        if idx.is_file():
            print(idx.read_text(encoding="utf-8"))
        else:
            print(f"No ideas dashboard yet at {idx}. Run `conv-rag research --now 2` to start.")
        return 0

    require_idle = not bool(args.now) and not bool(args.repo)
    max_topics = int(args.now) if args.now else int(args.max_topics)
    res = run_research(
        cfg,
        workspace_dir=workspace,
        output_dir=output_dir,
        topics_file=topics_file,
        max_topics=max(1, max_topics),
        require_idle=require_idle,
        repo_filter=args.repo,
        min_idle_sec=float(args.min_idle_sec),
        vram_guard_mb=float(args.vram_guard_mb),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="conv-rag", description="Zero-VRAM SQLite Dual-Tier Agent Memory: gbrain + Hybrid RAG")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_sync = sub.add_parser("sync", help="Incrementally index configured conversation roots")
    sp_sync.add_argument("--force", action="store_true", help="Re-index all conversations from scratch")
    sp_sync.add_argument("--conversation-id", default=None)
    sp_sync.add_argument("--non-blocking", action="store_true")
    sp_sync.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="cpu (ONNX, 0 MB VRAM, default) or gpu (optional fast backfill)")
    sp_sync.add_argument("--batch-size", type=int, default=None)
    sp_sync.add_argument("-q", "--quiet", action="store_true")

    sp_search = sub.add_parser("search", help="Hybrid semantic + BM25 search across all conversations")
    sp_search.add_argument("query")
    sp_search.add_argument("-k", "--top-k", type=int, default=8)
    sp_search.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    sp_search.add_argument("--source-type", action="append", choices=["turn", "artifact", "checkpoint", "scratch", "legacy_fts"])
    sp_search.add_argument("--conversation-id", default=None)
    sp_search.add_argument("--date-from", default=None)
    sp_search.add_argument("--date-to", default=None)
    sp_search.add_argument("--max-per-conv", type=int, default=3)
    sp_search.add_argument("--no-subagents", action="store_true")
    sp_search.add_argument("--no-auto-sync", action="store_true")
    sp_search.add_argument("--json", action="store_true")

    sp_ask = sub.add_parser("ask", help="Retrieve + synthesize answer via configured OpenAI-compatible LLM")
    sp_ask.add_argument("question")
    sp_ask.add_argument("-k", "--top-k", type=int, default=12)
    sp_ask.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    sp_ask.add_argument("--source-type", action="append", choices=["turn", "artifact", "checkpoint", "scratch", "legacy_fts"])
    sp_ask.add_argument("--conversation-id", default=None)
    sp_ask.add_argument("--date-from", default=None)
    sp_ask.add_argument("--date-to", default=None)
    sp_ask.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium"], default="low")
    sp_ask.add_argument("--max-tokens", type=int, default=768)
    sp_ask.add_argument("--no-auto-sync", action="store_true")
    sp_ask.add_argument("--json", action="store_true")

    sp_list = sub.add_parser("list", help="List indexed conversations")
    sp_list.add_argument("-q", "--query", default=None)
    sp_list.add_argument("-n", "--limit", type=int, default=50)
    sp_list.add_argument("--include-subagents", action="store_true")
    sp_list.add_argument("--date-from", default=None)
    sp_list.add_argument("--date-to", default=None)
    sp_list.add_argument("--json", action="store_true")

    sp_show = sub.add_parser("show", help="Inspect one conversation")
    sp_show.add_argument("conversation_id")
    sp_show.add_argument("--section", choices=["overview", "steps", "artifact", "chunks"], default="overview")
    sp_show.add_argument("--step-start", type=int, default=None)
    sp_show.add_argument("--step-end", type=int, default=None)
    sp_show.add_argument("--artifact-name", default=None)
    sp_show.add_argument("--max-chars", type=int, default=12000)

    sub.add_parser("stats", help="Show RAG + gbrain index & optional LLM synthesizer status")

    sp_rem = sub.add_parser("remember", help="Record or supersede an Above-the-Line gbrain truth")
    sp_rem.add_argument("entity")
    sp_rem.add_argument("key")
    sp_rem.add_argument("content")
    sp_rem.add_argument("--category", default="fact")
    sp_rem.add_argument("--provenance", default="cli")
    sp_rem.add_argument("--trust-tier", default="verified")
    sp_rem.add_argument("--entity-type", default="project")
    sp_rem.add_argument("--display-name", default=None)
    sp_rem.add_argument("--summary", default=None)

    sp_fgt = sub.add_parser("forget", help="Soft-deprecate an Above-the-Line fact (keeps history)")
    sp_fgt.add_argument("--entity", default=None)
    sp_fgt.add_argument("--key", default=None)
    sp_fgt.add_argument("--fact-id", type=int, default=None)
    sp_fgt.add_argument("--reason", default="deprecated")

    sp_ent = sub.add_parser("entity", help="Show one living entity card or list all entities")
    sp_ent.add_argument("name", nargs="?", default=None)
    sp_ent.add_argument("--entity-type", default=None)
    sp_ent.add_argument("--no-history", action="store_true")
    sp_ent.add_argument("--json", action="store_true")

    sp_lnk = sub.add_parser("link", help="Link two gbrain entities")
    sp_lnk.add_argument("source_entity")
    sp_lnk.add_argument("relationship")
    sp_lnk.add_argument("target_entity")
    sp_lnk.add_argument("--note", default="")

    sp_nbr = sub.add_parser("neighbors", help="Traverse multi-hop neighborhood of a gbrain entity")
    sp_nbr.add_argument("name")
    sp_nbr.add_argument("--depth", type=int, default=2)
    sp_nbr.add_argument("--max-nodes", type=int, default=50)
    sp_nbr.add_argument("--json", action="store_true")

    sp_pk = sub.add_parser("pack", help="Build an Above-the-Line + Below-the-Line context pack")
    sp_pk.add_argument("query")
    sp_pk.add_argument("--budget", type=int, default=600)
    sp_pk.add_argument("--entity", default=None)
    sp_pk.add_argument("--facts-only", action="store_true")
    sp_pk.add_argument("--rag-top-k", type=int, default=4)
    sp_pk.add_argument("--no-auto-sync", action="store_true")
    sp_pk.add_argument("--json", action="store_true")

    sp_del = sub.add_parser("delta", help="Show gbrain changes since an ISO timestamp/date")
    sp_del.add_argument("since")
    sp_del.add_argument("--limit", type=int, default=50)

    sp_exp = sub.add_parser("export", help="Export living gbrain entities/facts/links to git-diffable JSONL")
    sp_exp.add_argument("output_dir")
    sp_exp.add_argument("--include-history", action="store_true")

    sp_val = sub.add_parser("validate", help="Validate JSONL canon schema, references, and secret-leak rules")
    sp_val.add_argument("canon_dir")
    sp_val.add_argument("--deny-file", default=None)

    sp_imp = sub.add_parser("import", help="Validate and idempotently import a JSONL canon directory")
    sp_imp.add_argument("canon_dir")
    sp_imp.add_argument("--dry-run", action="store_true")
    sp_imp.add_argument("--no-validate", action="store_true")
    sp_imp.add_argument("--deny-file", default=None)

    sp_re = sub.add_parser("reembed", help="Delta-only re-embed of gbrain facts with missing or stale embedding_sha")
    sp_re.add_argument("--batch-size", type=int, default=64)

    sp_ui = sub.add_parser("ui", help="Start optional read-only localhost Graph & Memory Explorer (never auto-opens browser)")
    sp_ui.add_argument("--host", default="127.0.0.1")
    sp_ui.add_argument("--port", type=int, default=8321)

    sp_distill = sub.add_parser("distill", help="Distill 1..N files locally via AST + smart-window slicing")
    sp_distill.add_argument("files", nargs="+")
    sp_distill.add_argument("-q", "--question", required=True)
    sp_distill.add_argument("--max-chars", type=int, default=16500)
    sp_distill.add_argument("--start-line", type=int, default=None)
    sp_distill.add_argument("--end-line", type=int, default=None)
    sp_distill.add_argument("--full-file", action="store_true")
    sp_distill.add_argument("--max-tokens", type=int, default=1024)
    sp_distill.add_argument("--json", action="store_true")

    sp_qa = sub.add_parser("qa", help="Local codebase Q&A across a directory (skips vendor/node_modules/minified)")
    sp_qa.add_argument("directory")
    sp_qa.add_argument("-q", "--question", required=True)
    sp_qa.add_argument("--glob", default="*")
    sp_qa.add_argument("--max-files", type=int, default=16)
    sp_qa.add_argument("--max-tokens", type=int, default=1024)
    sp_qa.add_argument("--json", action="store_true")

    sp_draft = sub.add_parser("draft", help="Draft code/tests locally with optional direct-to-disk write + secret/syntax checks")
    sp_draft.add_argument("instruction")
    sp_draft.add_argument("--target", default=None)
    sp_draft.add_argument("--context", action="append", default=[])
    sp_draft.add_argument("--write", default=None, help="Write directly to disk inside CONV_RAG_DRAFT_ROOTS (or cwd)")
    sp_draft.add_argument("--overwrite", action="store_true")
    sp_draft.add_argument("--max-tokens", type=int, default=3072)
    sp_draft.add_argument("--json", action="store_true")

    sp_tri = sub.add_parser("triage", help="Triage noisy build/test logs locally (from --file or stdin)")
    sp_tri.add_argument("--file", default=None)
    sp_tri.add_argument("--focus", default="")
    sp_tri.add_argument("--max-tokens", type=int, default=768)
    sp_tri.add_argument("--json", action="store_true")

    sp_res = sub.add_parser("research", help="Idle-aware autonomous repo & ArXiv researcher (writes ideas/ + INDEX.md)")
    sp_res.add_argument("--workspace", default=os.environ.get("CONV_RAG_RESEARCH_WORKSPACE", "."))
    sp_res.add_argument("--output-dir", default=os.environ.get("CONV_RAG_RESEARCH_OUTPUT", "./research-ideas"))
    sp_res.add_argument("--topics", default=os.environ.get("CONV_RAG_RESEARCH_TOPICS", None))
    sp_res.add_argument("--idle-pass", action="store_true", help="Yield if local LLM or GPU is busy/recently active")
    sp_res.add_argument("--now", type=int, default=0, help="Run N tracks immediately (bypass idle cooldown)")
    sp_res.add_argument("--max-topics", type=int, default=1)
    sp_res.add_argument("--repo", default=None, help="Filter to a matching repo or track ID")
    sp_res.add_argument("--min-idle-sec", type=float, default=180.0)
    sp_res.add_argument("--vram-guard-mb", type=float, default=4500.0)
    sp_res.add_argument("--status", action="store_true")
    sp_res.add_argument("--list", action="store_true")
    sp_res.add_argument("--pause", action="store_true")
    sp_res.add_argument("--resume", action="store_true")
    sp_res.add_argument("--print-systemd", action="store_true", help="Print portable systemd --user service & timer units")

    sp_con = sub.add_parser("consolidate", help="Audit gbrain facts for near-duplicates and potential contradictions (0 MB VRAM)")
    sp_con.add_argument("--entity", default=None)
    sp_con.add_argument("--threshold", type=float, default=0.80)
    sp_con.add_argument("--json", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = RagConfig()
    dispatch = {
        "sync": _cmd_sync,
        "search": _cmd_search,
        "ask": _cmd_ask,
        "list": _cmd_list,
        "show": _cmd_show,
        "stats": _cmd_stats,
        "remember": _cmd_remember,
        "forget": _cmd_forget,
        "entity": _cmd_entity,
        "link": _cmd_link,
        "neighbors": _cmd_neighbors,
        "pack": _cmd_pack,
        "delta": _cmd_delta,
        "export": _cmd_export,
        "validate": _cmd_validate,
        "import": _cmd_import,
        "reembed": _cmd_reembed,
        "ui": _cmd_ui,
        "consolidate": _cmd_consolidate,
        "distill": _cmd_distill,
        "qa": _cmd_qa,
        "draft": _cmd_draft,
        "triage": _cmd_triage,
        "research": _cmd_research,
    }
    return dispatch[args.cmd](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
