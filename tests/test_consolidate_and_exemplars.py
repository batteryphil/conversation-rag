"""Offline pytest suite for gbrain consolidation and trajectory exemplars."""

from __future__ import annotations

from pathlib import Path

import pytest

from conv_rag.cli import main as cli_main
from conv_rag.config import RagConfig
from conv_rag.consolidate import (
    consolidate_gbrain,
    recall_trajectory_exemplars,
    record_trajectory_exemplar,
)
from conv_rag.gbrain import GBrainStore
from conv_rag.security import SecretLeakError


def test_consolidate_detects_duplicates_and_contradictions(tmp_path: Path) -> None:
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[tmp_path / "empty"])
    gb = GBrainStore(cfg)

    gb.remember("quant-engine", "decode_speed_v1", "Measured decode throughput is 110 tok/s on 16GB GPU.")
    gb.remember("quant-engine", "decode_speed_v2", "Measured decode throughput is 128 tok/s on 16GB GPU.")
    gb.remember("quant-engine", "kernel_arch_a", "Uses Wave32 fused HIP kernels for 4-bit inference.")
    gb.remember("quant-engine", "kernel_arch_b", "Uses Wave32 fused HIP kernels for 4-bit inference cleanly.")

    rep = consolidate_gbrain(gb, entity="quant-engine", sim_threshold=0.75)
    assert rep["active_facts_scanned"] == 4
    assert rep["contradictions_count"] >= 1
    assert rep["near_duplicates_count"] >= 1
    assert "numeric mismatch" in rep["contradictions"][0]["reason"]


def test_trajectory_exemplar_record_recall_and_secret_guard(tmp_path: Path) -> None:
    cfg = RagConfig(data_dir=tmp_path / "rag_data", roots=[tmp_path / "empty"])
    gb = GBrainStore(cfg)

    record_trajectory_exemplar(
        gb,
        task="Fix HIP kernel compile error and rerun pytest suite",
        tool_chain=["read_file", "edit_file", "run_command:pytest"],
        outcome="Fixed brace typo and verified 8/8 tests passed",
        workspace="/workspace/demo",
    )
    hits = recall_trajectory_exemplars(gb, "HIP kernel pytest", top_k=3)
    assert hits and "HIP kernel" in hits[0]["task"]
    assert "run_command:pytest" in hits[0]["tools"]

    with pytest.raises(SecretLeakError):
        record_trajectory_exemplar(
            gb,
            task="Deploy service with key",
            tool_chain=["run_command"],
            outcome="Used sk-proj-1234567890abcdef1234567890abcdef",
        )


def test_cli_consolidate_smoke(tmp_path: Path, monkeypatch, capsys) -> None:
    data_dir = tmp_path / "rag_cli"
    cfg = RagConfig(data_dir=data_dir, roots=[tmp_path / "empty"])
    gb = GBrainStore(cfg)
    gb.remember("svc", "port_a", "Listening on port 8088")
    gb.remember("svc", "port_b", "Listening on port 8090")

    monkeypatch.setenv("CONV_RAG_DATA_DIR", str(data_dir))
    rc = cli_main(["consolidate", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"contradictions_count": 1' in out
