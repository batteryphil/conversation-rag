"""Unit and integration tests for v1.1.0 security guard, JSONL canon, graph traversal,
model-aware embedding_sha re-embedding, read-only UI server, and portable hooks.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from conv_rag.canon import export_canon, import_canon, validate_canon
from conv_rag.config import RagConfig
from conv_rag.gbrain import GBrainStore
from conv_rag.mcp_server import handle_rpc_request
from conv_rag.security import SecretLeakError, load_deny_list, scan_text
from conv_rag.store import ConversationRagStore
from conv_rag.ui_server import create_ui_server


class _SwappableMockEmbedder:
    """Deterministic CPU embedder whose model_id can be swapped to test embedding_sha invalidation."""

    def __init__(self, model_id: str = "model-v1", dim: int = 384) -> None:
        self.model_id = model_id
        self.dim = dim
        self.is_available = True
        self.encode_calls = 0

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        self.encode_calls += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.sha256(f"{self.model_id}:{text}".encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            v = rng.standard_normal(self.dim).astype(np.float32)
            out[i] = v / np.linalg.norm(v)
        return out

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], batch_size=1)[0]


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_secret_scanner_detects_credentials_and_allows_clean_text(tmp_path: Path) -> None:
    gh_tok = "ghp_" + "aB3dE5fG7hI9jK1lM3nO5pQ7rS9t"
    aws_key = "AKIA" + "1234567890ABCDEF"
    pem = "-----BEGIN " + "PRIVATE KEY-----"
    pwd_assign = "password=SuperRealPass99!"
    url_auth = "https://admin:myPass99@db.internal/app"
    opaque = "Zx9Qv2Lm8Np4Rt6Yw1Kb5Jd7Hc3Mf0Gs9Ty"

    deny_file = tmp_path / "secret-deny.txt"
    deny_file.write_text("# comment\ncorp-literal-secret-991\n", encoding="utf-8")
    deny = load_deny_list(deny_file)

    assert scan_text(gh_tok)
    assert scan_text(aws_key)
    assert scan_text(pem)
    assert scan_text(pwd_assign)
    assert scan_text(url_auth)
    assert scan_text(opaque)
    assert scan_text("contains corp-literal-secret-991 inside note", deny_literals=deny)

    clean_samples = [
        "Code lives at /home/user/projects/orbital-cache/src/main.rs",
        "Verified commit 0123456789abcdef0123456789abcdef01234567 on main",
        "Session UUID 11111111-2222-3333-4444-555555555555 indexed cleanly",
        "Set api_key=<your_api_key> or api_key=${CONV_RAG_LLM_API_KEY} in local env",
        "Credentials live in ~/.ssh and local secret store (never stored here)",
        "SQLite WAL synchronous=NORMAL with busy_timeout=15000",
    ]
    for sample in clean_samples:
        assert scan_text(sample, deny_literals=deny) == [], f"False positive on: {sample!r}"

    # Verify SecretLeakError never exposes raw unmasked credential literals
    findings = scan_text(gh_tok)
    err = SecretLeakError(findings)
    assert gh_tok not in str(err)
    assert findings[0].preview != gh_tok


def test_gbrain_blocks_secrets_at_write_time(tmp_path: Path) -> None:
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[])
    gb = GBrainStore(cfg, embedder=_SwappableMockEmbedder())
    fake_tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"

    with pytest.raises(SecretLeakError):
        gb.remember("orbital-cache", "token", f"use {fake_tok} for deploys")

    with pytest.raises(SecretLeakError):
        gb.link("orbital-cache", "edge-gateway", "authenticates_with", note=f"password=RealProdPassword123")

    st = gb.stats()
    assert st["active_facts"] == 0
    assert st["links"] == 0


def test_canon_export_validate_import_roundtrip(tmp_path: Path) -> None:
    demo_dir = _repo_root() / "examples" / "demo_canon"
    val = validate_canon(demo_dir)
    assert val["ok"] is True, val["problems"]
    assert val["counts"] == {"entities": 4, "facts": 6, "links": 3}

    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[])
    gb = GBrainStore(cfg, embedder=_SwappableMockEmbedder())

    imp1 = import_canon(gb, demo_dir)
    assert imp1["status"] == "imported"
    assert imp1["stats"]["entities_created"] == 4
    assert imp1["stats"]["facts_recorded"] == 6
    assert imp1["stats"]["links_upserted"] == 3

    # Idempotent second import
    imp2 = import_canon(gb, demo_dir)
    assert imp2["status"] == "imported"
    assert imp2["stats"]["facts_recorded"] == 0
    assert imp2["stats"]["facts_unchanged"] == 6

    # Export back to JSONL and re-validate
    exported_dir = tmp_path / "exported_canon"
    exp = export_canon(gb, exported_dir, include_history=True)
    assert exp["status"] == "exported"
    assert exp["counts"]["entities"] == 4
    assert exp["counts"]["facts"] == 6
    assert exp["counts"]["links"] == 3

    val_exp = validate_canon(exported_dir)
    assert val_exp["ok"] is True, val_exp["problems"]

    # Corrupt copy with a secret + dangling link -> validation & import must reject without DB changes
    bad_dir = tmp_path / "bad_canon"
    shutil.copytree(demo_dir, bad_dir)
    with (bad_dir / "facts.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "entity": "orbital-cache",
                    "key": "leaked",
                    "content": "token=" + "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz",
                    "category": "fact",
                    "provenance": "test",
                    "trust_tier": "verified",
                }
            )
            + "\n"
        )
    with (bad_dir / "links.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "source_entity": "orbital-cache",
                    "relationship": "depends_on",
                    "target_entity": "ghost-entity",
                    "note": "dangling",
                }
            )
            + "\n"
        )

    bad_val = validate_canon(bad_dir)
    assert bad_val["ok"] is False
    assert any("SECRET" in p for p in bad_val["problems"])
    assert any("ghost-entity" in p for p in bad_val["problems"])

    bad_imp = import_canon(gb, bad_dir)
    assert bad_imp["status"] == "validation_failed"
    assert gb.stats()["active_facts"] == 6


def test_multihop_neighbors_and_full_graph(tmp_path: Path) -> None:
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[])
    gb = GBrainStore(cfg, embedder=_SwappableMockEmbedder())
    gb.link("node-a", "node-b", "calls")
    gb.link("node-b", "node-c", "writes_to")
    gb.link("node-c", "node-d", "replicates_to")

    hop1 = gb.neighbors("node-a", depth=1)
    assert hop1["found"] is True
    assert {n["entity"] for n in hop1["nodes"]} == {"node-a", "node-b"}

    hop2 = gb.neighbors("node-a", depth=2)
    assert {n["entity"] for n in hop2["nodes"]} == {"node-a", "node-b", "node-c"}
    assert {n["entity"]: n["hop"] for n in hop2["nodes"]} == {"node-a": 0, "node-b": 1, "node-c": 2}

    hop3 = gb.neighbors("node-a", depth=3)
    assert {n["entity"] for n in hop3["nodes"]} == {"node-a", "node-b", "node-c", "node-d"}

    fg = gb.full_graph()
    assert len(fg["nodes"]) == 4
    assert len(fg["edges"]) == 3


def test_model_aware_embedding_sha_and_reembed_stale(tmp_path: Path) -> None:
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[])
    emb = _SwappableMockEmbedder(model_id="embedder-v1")
    gb = GBrainStore(cfg, embedder=emb)

    gb.remember("orbital-cache", "k1", "first verified fact")
    gb.remember("orbital-cache", "k2", "second verified fact")

    r1 = gb.reembed_stale()
    assert r1["status"] == "ok"
    assert r1["updated"] == 0
    assert r1["skipped_fresh"] == 2

    # Swap model_id -> both stored embedding_sha values become stale
    emb.model_id = "embedder-v2"
    r2 = gb.reembed_stale()
    assert r2["status"] == "ok"
    assert r2["updated"] == 2
    assert r2["skipped_fresh"] == 0

    # Immediate rerun is a zero-work no-op
    r3 = gb.reembed_stale()
    assert r3["updated"] == 0
    assert r3["skipped_fresh"] == 2


def test_readonly_ui_server_endpoints(tmp_path: Path) -> None:
    cfg = RagConfig(data_dir=tmp_path / "ui_data", roots=[])
    emb = _SwappableMockEmbedder()
    rstore = ConversationRagStore(cfg, embedder=emb)
    gb = GBrainStore(cfg, embedder=emb, rag_store=rstore)
    import_canon(gb, _repo_root() / "examples" / "demo_canon")

    srv = create_ui_server(cfg, host="127.0.0.1", port=0, gbrain=gb, store=rstore)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "<canvas" in html_body

        graph = json.loads(urllib.request.urlopen(f"{base}/api/graph", timeout=5).read().decode("utf-8"))
        assert len(graph["nodes"]) == 4
        assert len(graph["edges"]) == 3

        ent = json.loads(
            urllib.request.urlopen(f"{base}/api/entity?name=orbital-cache", timeout=5).read().decode("utf-8")
        )
        assert ent["entity"] == "orbital-cache"
        assert len(ent["facts_above_the_line"]) == 3

        nbr = json.loads(
            urllib.request.urlopen(f"{base}/api/neighbors?name=edge-gateway&depth=2", timeout=5).read().decode("utf-8")
        )
        assert "sqlite-wal" in {n["entity"] for n in nbr["nodes"]}

        search = json.loads(
            urllib.request.urlopen(f"{base}/api/search?q=WAL", timeout=5).read().decode("utf-8")
        )
        assert len(search["facts"]) >= 1

        stats = json.loads(urllib.request.urlopen(f"{base}/api/stats", timeout=5).read().decode("utf-8"))
        assert stats["gbrain"]["entities"] == 4

        # Verify read-only contract: POST returns 405
        req = urllib.request.Request(f"{base}/api/graph", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 405
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_neighbors_and_secret_rejection_via_subprocess(tmp_path: Path) -> None:
    server_script = _repo_root() / "conv_rag" / "mcp_server.py"
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path.home()),
        "CONV_RAG_DATA_DIR": str(tmp_path / "mcp_sec"),
        "CONV_RAG_ROOTS": str(tmp_path / "empty_root"),
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
    }
    fake_tok = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6"
    reqs = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "gbrain_link", "arguments": {"source_entity": "svc-a", "target_entity": "svc-b", "relationship": "calls"}}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "gbrain_neighbors", "arguments": {"name": "svc-a", "depth": 2}}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "gbrain_remember", "arguments": {"entity": "svc-a", "key": "secret", "content": fake_tok}}}),
        ]
    ) + "\n"
    proc = subprocess.run(
        [sys.executable, str(server_script)],
        input=reqs,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )
    out = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(out) == 3

    nbr_payload = json.loads(out[1]["result"]["content"][0]["text"])
    assert nbr_payload["found"] is True
    assert {n["entity"] for n in nbr_payload["nodes"]} == {"svc-a", "svc-b"}

    sec_payload = json.loads(out[2]["result"]["content"][0]["text"])
    assert sec_payload["status"] == "rejected_secret"
    assert fake_tok not in json.dumps(sec_payload)


def test_pre_invocation_hook_portable(tmp_path: Path) -> None:
    data_dir = tmp_path / "hook_data"
    cfg = RagConfig(data_dir=data_dir, roots=[])
    gb = GBrainStore(cfg, embedder=_SwappableMockEmbedder())
    import_canon(gb, _repo_root() / "examples" / "demo_canon")

    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps({"type": "USER_INPUT", "content": "How should we tune orbital-cache WAL checkpoints?"}) + "\n",
        encoding="utf-8",
    )

    hook_path = _repo_root() / "plugin" / "hooks" / "pre_invocation_gbrain.py"
    proc = subprocess.run(
        [sys.executable, str(hook_path)],
        input=json.dumps({"invocationNum": 1, "transcriptPath": str(transcript), "workspacePaths": []}),
        text=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CONV_RAG_DATA_DIR": str(data_dir)},
        timeout=5,
        check=True,
    )
    res = json.loads(proc.stdout.strip())
    msg = res["injectSteps"][0]["ephemeralMessage"]
    assert "Orbital Cache" in msg
    assert "wal_checkpoint" in msg
