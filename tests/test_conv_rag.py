"""Unit and integration tests for Antigravity Cross-Conversation Hybrid RAG."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest

from conv_rag.config import RagConfig
from conv_rag.embedder import OnnxMiniLMEmbedder
from conv_rag.ingest import (
    clean_checkpoint_text,
    clean_user_input,
    discover_conversations,
    extract_conversation_chunks,
    split_text_structured,
)
from conv_rag.mcp_server import handle_rpc_request
from conv_rag.store import ConversationRagStore, build_fts_queries
from conv_rag.synthesizer import format_context_block, synthesize_answer


class _DeterministicHashEmbedder:
    """Fast deterministic 384-d unit-norm embedder for isolated unit tests."""

    dim = 384
    is_available = True

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            tok = tok.strip(".,:;!?()[]{}\"'`#-*")
            if not tok:
                continue
            h = hash(tok)
            v[h % self.dim] += 1.0
            v[(h // 389) % self.dim] += 0.5
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
        return v

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts], axis=0)

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec(query)


def _create_synthetic_root(tmp_path: Path) -> Path:
    """Create a realistic mini Antigravity root with transcript, artifact, scratch, and legacy .pb conv."""
    root = tmp_path / "antigravity"
    brain = root / "brain"
    brain.mkdir(parents=True)

    # Create conversation_summaries.db
    sdb = root / "conversation_summaries.db"
    con = sqlite3.connect(str(sdb))
    con.executescript(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT DEFAULT '',
            preview TEXT DEFAULT '',
            step_count INTEGER DEFAULT 0,
            last_modified_time TEXT DEFAULT '',
            last_user_input_time TEXT DEFAULT '',
            workspace_uris TEXT DEFAULT '',
            parent_conversation_id TEXT DEFAULT '',
            agent_name TEXT DEFAULT '',
            nesting_depth INTEGER DEFAULT 0,
            project_id TEXT DEFAULT '',
            app_data_dir TEXT DEFAULT 'antigravity'
        );
        CREATE VIRTUAL TABLE conversations_fts USING fts5(
            conversation_id UNINDEXED,
            chunk_index UNINDEXED,
            chunk_first_step UNINDEXED,
            chunk_last_step UNINDEXED,
            title,
            user_body,
            agent_body
        );
        """
    )
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "aaaa1111-0000-0000-0000-000000000001",
            "RX 9060 XT Kernel Optimization",
            "Optimized RDNA4 v_sdot_i32_i8 dot-product kernel",
            120,
            "2026-11-25T10:00:00Z",
            "2026-11-25T09:50:00Z",
            "/workspace/PRIME-Quant",
            "",
            "",
            0,
            "prime-quant",
            "antigravity",
        ),
    )
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "bbbb2222-0000-0000-0000-000000000002",
            "",
            "",
            45,
            "2026-09-01T12:00:00Z",
            "2026-09-01T11:55:00Z",
            "",
            "",
            "",
            0,
            "outside",
            "antigravity",
        ),
    )
    con.execute(
        "INSERT INTO conversations_fts VALUES (?,?,?,?,?,?,?)",
        ("bbbb2222-0000-0000-0000-000000000002", -1, 0, 0, "Legacy ROCm Driver Install", "", ""),
    )
    con.execute(
        "INSERT INTO conversations_fts VALUES (?,?,?,?,?,?,?)",
        (
            "bbbb2222-0000-0000-0000-000000000002",
            0,
            0,
            45,
            "",
            "How do we install ROCm 7.2 drivers on Ubuntu for RX 9060 XT?",
            "Install amdgpu-install and rocm-hip-sdk, then add user dev to render and video groups.",
        ),
    )
    con.commit()
    con.close()

    # Populate conv 1 transcript, artifact, scratch
    c1 = brain / "aaaa1111-0000-0000-0000-000000000001"
    logs = c1 / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    steps = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-11-25T09:00:00Z",
            "content": "<USER_REQUEST>\nSpeed up Inkling-2-Mini W4A8 kernels on RX 9060 XT\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nTime\n</ADDITIONAL_METADATA>",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-11-25T09:01:00Z",
            "content": "",
            "tool_calls": [
                {
                    "name": "replace_file_content",
                    "args": {
                        "TargetFile": '"/workspace/PRIME-Quant/inkling2_kernels.py"',
                        "Description": '"Fuse W4A8 unpack and RDNA4 v_sdot_i32_i8 reduction"',
                    },
                },
                {
                    "name": "run_command",
                    "args": {"CommandLine": '"pytest tests/test_kernels.py -q"'},
                },
            ],
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-11-25T09:02:00Z",
            "content": "Fusing the W4A8 unpack with v_sdot_i32_i8 lifted decode throughput from 68 tok/s to 126 tok/s on RX 9060 XT.",
        },
        {
            "step_index": 3,
            "type": "CHECKPOINT",
            "created_at": "2026-11-25T09:30:00Z",
            "content": "# Resuming from a compaction\n\nYou are continuing work on the task described above.\n\n## Milestones\nAchieved 126 tok/s on maxcomp 8.83 GB checkpoint with automatic 300s idle VRAM unload.",
        },
    ]
    with open(logs / "transcript_full.jsonl", "w", encoding="utf-8") as f:
        for s in steps:
            f.write(json.dumps(s) + "\n")

    (c1 / "walkthrough.md").write_text(
        "# PRIME-Quant Walkthrough\n\n## Latency Benchmarks\nReached 126 tok/s with speculative decoding 3.17 tokens/verify and zero idle VRAM.\n",
        encoding="utf-8",
    )
    (c1 / "walkthrough.md.resolved.0").write_text("OLD SNAPSHOT SHOULD BE IGNORED", encoding="utf-8")
    sc = c1 / "scratch"
    sc.mkdir()
    (sc / "bench_helper.py").write_text(
        '"""Benchmark helper for measuring RX 9060 XT memory bandwidth."""\nBANDWIDTH_GBPS = 320\n',
        encoding="utf-8",
    )

    # Populate conv 2 dir (legacy .pb style, no transcript)
    c2 = brain / "bbbb2222-0000-0000-0000-000000000002"
    c2.mkdir()
    return root


def test_cleaners_and_chunking() -> None:
    raw = "<USER_REQUEST>\nHello world\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n2026\n</ADDITIONAL_METADATA>"
    assert clean_user_input(raw) == "Hello world"

    ck = "# Resuming from a compaction\n\nYou are continuing work on the task.\n\n# Real Summary\nDone."
    assert clean_checkpoint_text(ck).startswith("# Real Summary")

    doc = "# Part 1\n" + ("Alpha sentence. " * 90) + "\n\n## Part 2\n" + ("Beta sentence. " * 90)
    pieces = split_text_structured(doc, target_chars=500, overlap_chars=80, min_chars=40)
    assert len(pieces) >= 4
    headings = [h for h, _ in pieces]
    assert "Part 1" in headings
    assert "Part 2" in headings


def test_fts_query_sanitization() -> None:
    strict_q, relaxed_q = build_fts_queries('what broke in "live_runtime.py" --flag:v_sdot_i32_i8 (RX-9060)?')
    assert strict_q is not None and relaxed_q is not None
    assert '"live_runtime"' in relaxed_q
    assert '"v_sdot_i32_i8"' in relaxed_q
    # Ensure no raw FTS syntax errors for both strict AND and relaxed OR queries
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    con.execute("INSERT INTO t VALUES ('live_runtime v_sdot_i32_i8 rx 9060')")
    con.execute("INSERT INTO t VALUES ('broke live_runtime py flag v_sdot_i32_i8 rx 9060')")
    assert len(con.execute("SELECT rowid FROM t WHERE t MATCH ?", (strict_q,)).fetchall()) == 1
    assert len(con.execute("SELECT rowid FROM t WHERE t MATCH ?", (relaxed_q,)).fetchall()) == 2


def test_full_pipeline_sync_search_incremental_and_drilldown(tmp_path: Path) -> None:
    root = _create_synthetic_root(tmp_path)
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[root])
    store = ConversationRagStore(cfg, embedder=_DeterministicHashEmbedder())

    # 1. Initial sync discovers both transcript & legacy conversations
    res1 = store.sync(force=False)
    assert res1["status"] == "ok"
    assert res1["discovered"] == 2
    assert res1["indexed_conversations"] == 2
    assert res1["chunks_written"] >= 5

    # Verify .resolved.0 snapshot was NOT indexed
    hits_snap = store.search("OLD SNAPSHOT SHOULD BE IGNORED", mode="keyword", auto_sync=False)
    assert len(hits_snap) == 0

    # 2. Second sync with no changes skips everything
    res2 = store.sync(force=False)
    assert res2["indexed_conversations"] == 0
    assert res2["unchanged_conversations"] == 2

    # 3. Hybrid search finds both transcript turns/artifacts AND legacy FTS conversation
    hits_kernel = store.search("v_sdot_i32_i8 126 tok/s", top_k=5, auto_sync=False)
    assert hits_kernel
    assert hits_kernel[0].conversation_id == "aaaa1111-0000-0000-0000-000000000001"

    hits_legacy = store.search("amdgpu-install render video groups ROCm 7.2", top_k=5, auto_sync=False)
    assert hits_legacy
    assert hits_legacy[0].conversation_id == "bbbb2222-0000-0000-0000-000000000002"
    assert hits_legacy[0].source_type == "legacy_fts"

    # 4. Source type & date filters
    hits_art = store.search("speculative decoding", source_types=["artifact"], auto_sync=False)
    assert hits_art and all(h.source_type == "artifact" for h in hits_art)

    hits_date = store.search("RX 9060", date_from="2026-11-01", auto_sync=False)
    assert all(h.conversation_id == "aaaa1111-0000-0000-0000-000000000001" for h in hits_date)

    # 5. Drill-down by 8-char prefix
    ov = store.get_conversation_detail("aaaa1111", section="overview")
    assert ov["title"] == "RX 9060 XT Kernel Optimization"
    assert "walkthrough.md" in ov["artifacts"]
    assert ov["user_prompts_timeline"]

    art = store.get_conversation_detail("aaaa1111", section="artifact", artifact_name="walkthrough.md")
    assert "126 tok/s" in art["content"]

    steps = store.get_conversation_detail("aaaa1111", section="steps", step_start=0, step_end=2)
    assert "Fusing the W4A8 unpack" in steps["content"]

    # 6. Incremental update when a new artifact is added
    (root / "brain" / "aaaa1111-0000-0000-0000-000000000001" / "notes.md").write_text(
        "# Zorbax Calibration\nUnique keyword: hyperion_quant_magic_token.\n",
        encoding="utf-8",
    )
    res3 = store.sync(force=False)
    assert res3["indexed_conversations"] == 1
    assert res3["unchanged_conversations"] == 1
    hits_new = store.search("hyperion_quant_magic_token", auto_sync=False)
    assert hits_new and hits_new[0].source_ref.startswith("notes.md")

    # 7. Synthesizer graceful fallback when local LLM endpoint is unreachable
    bad_cfg = RagConfig(data_dir=cfg.data_dir, roots=[root], local_llm_url="http://127.0.0.1:19999")
    synth = synthesize_answer("What tok/s did we reach?", hits_kernel, bad_cfg, timeout=1.0)
    assert synth["mode"] == "retrieval_fallback"
    assert "warning" in synth
    assert len(synth["sources"]) == len(hits_kernel)


def test_real_onnx_embedder_semantic_ranking() -> None:
    cfg = RagConfig()
    embedder = OnnxMiniLMEmbedder(cfg)
    if not embedder.is_available:
        pytest.skip("ONNX MiniLM model not yet exported")
    vecs = embedder.encode(
        [
            "AMD Radeon RX 9060 XT GPU VRAM memory optimization",
            "Baking chocolate chip cookies in a preheated oven",
        ]
    )
    q = embedder.encode_query("graphics card video memory tuning on Radeon")
    sims = vecs @ q
    assert vecs.shape == (2, 384)
    assert sims[0] > sims[1] + 0.25


def test_mcp_stdio_protocol_roundtrip() -> None:
    resp_init = handle_rpc_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    )
    assert resp_init is not None
    assert resp_init["result"]["serverInfo"]["name"] == "conversation-rag"

    resp_list = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert resp_list is not None
    tool_names = {t["name"] for t in resp_list["result"]["tools"]}
    assert tool_names == {
        "rag_search",
        "rag_ask",
        "rag_conversation",
        "rag_list_conversations",
        "rag_sync",
        "rag_stats",
        "gbrain_remember",
        "gbrain_forget",
        "gbrain_entity",
        "gbrain_link",
        "gbrain_neighbors",
        "gbrain_context_pack",
    }

    # Notification (no id) returns None
    assert handle_rpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_mcp_server_subprocess_pipe(tmp_path: Path) -> None:
    """Spawn the real mcp_server.py binary over stdio and verify JSON-RPC roundtrips."""
    server_script = Path(__file__).resolve().parent.parent / "conv_rag" / "mcp_server.py"
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path.home()),
        "CONV_RAG_DATA_DIR": str(tmp_path / "mcp_data"),
        "CONV_RAG_ROOTS": str(tmp_path / "empty_root"),
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
    }
    requests_jsonl = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "rag_stats", "arguments": {}}}),
        ]
    ) + "\n"
    proc = subprocess.run(
        [sys.executable, str(server_script)],
        input=requests_jsonl,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["id"] == 1 and lines[0]["result"]["serverInfo"]["name"] == "conversation-rag"
    assert lines[1]["id"] == 2 and len(lines[1]["result"]["tools"]) == 12
    assert lines[2]["id"] == 3 and lines[2]["result"]["isError"] is False


def test_stop_hook_contract() -> None:
    """Verify the bundled portable Stop hook returns valid JSON immediately without blocking."""
    hook_path = Path(__file__).resolve().parent.parent / "plugin" / "hooks" / "stop_sync.py"
    assert hook_path.is_file()
    proc = subprocess.run(
        [sys.executable, str(hook_path)],
        input=json.dumps({"conversationId": "nonexistent-test-id"}),
        text=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "CONV_RAG_DISABLE_HOOK": "1"},
        timeout=5,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out == {"decision": "allow"}


def test_multi_root_dedup_prefers_summaries_db(tmp_path: Path) -> None:
    """Secondary roots without conversation_summaries.db must never clobber primary root metadata."""
    primary = _create_synthetic_root(tmp_path / "primary")
    secondary = tmp_path / "secondary" / "antigravity-ide"
    # Mirror the legacy conversation dir with a newer mtime and no summaries DB
    dup_dir = secondary / "brain" / "bbbb2222-0000-0000-0000-000000000002"
    dup_dir.mkdir(parents=True)

    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[primary, secondary])
    metas = {m.conversation_id: m for m in discover_conversations(cfg)}
    legacy = metas["bbbb2222-0000-0000-0000-000000000002"]
    assert legacy.root_dir == primary
    assert legacy.title == "Legacy ROCm Driver Install"


def test_gbrain_above_below_line_and_context_pack(tmp_path: Path) -> None:
    """Verify gbrain remember, supersede history, soft-forget, links, recall, delta, and context_pack."""
    from conv_rag.gbrain import GBrainStore

    root = _create_synthetic_root(tmp_path)
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[root])
    emb = _DeterministicHashEmbedder()
    rstore = ConversationRagStore(cfg, embedder=emb)
    rstore.sync(force=False)
    gb = GBrainStore(cfg, embedder=emb, rag_store=rstore)

    # 1. Remember initial truth
    r1 = gb.remember(
        "PRIME-Quant",
        "best_tok_s",
        "68 tok/s before kernel fusion on RX 9060 XT",
        category="benchmark",
        provenance="conversation://aaaa1111",
        trust_tier="verified",
        summary="2-bit/4-bit quantization stack on RX 9060 XT.",
    )
    assert r1["status"] == "recorded"

    # Idempotent re-write returns unchanged
    r1_dup = gb.remember(
        "PRIME-Quant",
        "best_tok_s",
        "68 tok/s before kernel fusion on RX 9060 XT",
        category="benchmark",
        provenance="conversation://aaaa1111",
        trust_tier="verified",
    )
    assert r1_dup["status"] == "unchanged"

    # 2. Supersede truth -> old value archived Below the Line
    r2 = gb.remember(
        "PRIME-Quant",
        "best_tok_s",
        "126 tok/s after W4A8 v_sdot_i32_i8 fusion on RX 9060 XT",
        category="benchmark",
        provenance="conversation://aaaa1111",
        trust_tier="verified",
    )
    assert r2["status"] == "superseded"
    assert "68 tok/s" in r2["previous_content"]

    # 3. Link entities & check compiled entity card
    gb.remember("workstation", "gpu", "16 GB AMD RX 9060 XT (RDNA4)", category="fact", entity_type="hardware")
    gb.link("prime-quant", "workstation", "runs_on", note="100% resident in 16 GB VRAM")

    card = gb.get_entity("PRIME-Quant")
    assert card["entity"] == "prime-quant"
    assert len(card["facts_above_the_line"]) == 1
    assert "126 tok/s" in card["facts_above_the_line"][0]["content"]
    assert len(card["history_below_the_line"]) == 1
    assert card["history_below_the_line"][0]["reason"] == "superseded"
    assert "68 tok/s" in card["history_below_the_line"][0]["content"]
    assert card["links"]["outgoing"][0]["target"] == "workstation"

    # 4. Soft-forget archives without deleting history
    gb.remember("PRIME-Quant", "old_flag", "legacy_mode=1", category="pitfall")
    fg = gb.forget(entity="PRIME-Quant", key="old_flag", reason="removed in v2")
    assert fg["count"] == 1
    card_after = gb.get_entity("prime-quant")
    assert all(f["key"] != "old_flag" for f in card_after["facts_above_the_line"])
    assert any(h["key"] == "old_flag" and h["reason"] == "removed in v2" for h in card_after["history_below_the_line"])

    # 5. Hybrid recall & unified context_pack (Above + Below the Line)
    recalled = gb.recall_facts("v_sdot_i32_i8 126 tok/s RX 9060", limit=5)
    assert recalled and recalled[0].entity == "prime-quant"

    pack = gb.context_pack("RX 9060 XT W4A8 v_sdot_i32_i8 tok/s", token_budget=500, auto_sync=False)
    assert pack["above_count"] >= 1
    assert pack["below_count"] >= 1
    assert "Above the Line" in pack["markdown"]
    assert "Below the Line" in pack["markdown"]
    assert pack["est_tokens"] <= 550

    # 6. Delta & stats
    d = gb.delta("2020-01-01")
    assert len(d["active_changes"]) >= 2
    assert len(d["history_changes"]) >= 2
    st = gb.stats()
    assert st["entities"] == 2 and st["active_facts"] == 2 and st["history_entries"] == 2 and st["links"] == 1



