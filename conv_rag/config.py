"""Configuration and paths for the cross-conversation Antigravity RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _default_roots() -> List[Path]:
    env_roots = os.environ.get("CONV_RAG_ROOTS", "").strip()
    if env_roots:
        return [Path(p).expanduser() for p in env_roots.split(os.pathsep) if p.strip()]
    home = Path.home()
    candidates = [
        home / ".gemini" / "antigravity",
        home / ".gemini" / "antigravity-cli",
        home / ".gemini" / "antigravity-ide",
    ]
    return [p for p in candidates if p.exists()]


def _default_hf_minilm_snapshot() -> Path:
    explicit = os.environ.get("CONV_RAG_HF_MODEL_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    hub_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--sentence-transformers--all-MiniLM-L6-v2"
        / "snapshots"
    )
    if hub_dir.is_dir():
        snaps = sorted([p for p in hub_dir.iterdir() if p.is_dir()])
        if snaps:
            return snaps[-1]
    return hub_dir


def _default_llm_url() -> str:
    explicit = os.environ.get("CONV_RAG_LLM_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    host = os.environ.get("PRIME_QUANT_HOST", "127.0.0.1")
    port = os.environ.get("PRIME_QUANT_PORT", "8088")
    return f"http://{host}:{port}".rstrip("/")


def _default_llm_model() -> str:
    explicit = os.environ.get("CONV_RAG_LLM_MODEL", "").strip()
    if explicit:
        return explicit
    if os.environ.get("PRIME_QUANT_HOST") or os.environ.get("PRIME_QUANT_PORT"):
        return "prime-quant/inkling-2-mini"
    return "local-model"


def _default_secret_deny_file() -> Optional[Path]:
    explicit = os.environ.get("CONV_RAG_SECRET_DENY_FILE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return None


@dataclass(frozen=True)
class RagConfig:
    """Runtime paths and tuning knobs for Conversation RAG + gbrain."""

    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "CONV_RAG_DATA_DIR",
                str(Path.home() / ".gemini" / "antigravity" / "plugin_data" / "conversation-rag"),
            )
        ).expanduser()
    )
    roots: List[Path] = field(default_factory=_default_roots)
    hf_model_dir: Path = field(default_factory=_default_hf_minilm_snapshot)
    embedding_model_id: str = field(
        default_factory=lambda: os.environ.get(
            "CONV_RAG_EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
    )
    embedding_dim: int = 384
    max_seq_len: int = 256
    chunk_target_chars: int = 1050
    chunk_overlap_chars: int = 160
    chunk_min_chars: int = 60
    max_artifact_bytes: int = 512 * 1024
    max_scratch_bytes: int = 40 * 1024
    max_scratch_files_per_conv: int = 25
    max_checkpoints_per_conv: int = 12
    auto_sync_cooldown_sec: float = 30.0
    local_llm_url: str = field(default_factory=_default_llm_url)
    local_llm_model: str = field(default_factory=_default_llm_model)
    local_llm_api_key: str = field(
        default_factory=lambda: os.environ.get("CONV_RAG_LLM_API_KEY", "").strip()
    )
    onnx_threads: int = field(
        default_factory=lambda: int(os.environ.get("CONV_RAG_ONNX_THREADS", "8"))
    )
    enable_secret_guard: bool = field(
        default_factory=lambda: os.environ.get("CONV_RAG_SECRET_GUARD", "1").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    secret_deny_file: Optional[Path] = field(default_factory=_default_secret_deny_file)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.sqlite"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / "sync.lock"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models" / "all-MiniLM-L6-v2-onnx"

    @property
    def onnx_model_path(self) -> Path:
        return self.model_dir / "model.onnx"

    @property
    def tokenizer_json_path(self) -> Path:
        return self.model_dir / "tokenizer.json"

    @property
    def effective_secret_deny_file(self) -> Path:
        return self.secret_deny_file or (self.data_dir / "secret-deny.txt")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
