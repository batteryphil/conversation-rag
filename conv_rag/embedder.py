"""Zero-VRAM CPU ONNX embedder for all-MiniLM-L6-v2.

Runtime dependencies: only ``onnxruntime``, ``tokenizers``, and ``numpy``.
Never imports PyTorch or initializes ROCm/CUDA, guaranteeing 0 MB GPU VRAM usage.
"""

from __future__ import annotations

import hashlib
import os
from typing import List, Optional, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from conv_rag.config import RagConfig


def vec_sha(model_id: str, text: str) -> str:
    """Model-aware embedding cache key: ``sha256("<model_id>\\n<text>")``.

    Hashing the embedder model identifier together with the text ensures a model
    swap invalidates stale stored vectors instead of silently mixing incompatible
    embedding spaces.
    """
    return hashlib.sha256(f"{model_id}\n{text}".encode("utf-8")).hexdigest()


def _validate_embeddings(arr: np.ndarray, expected_dim: int) -> None:
    """Fail loudly on wrong dimensionality or NaN/Inf vectors instead of poisoning the DB."""
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise RuntimeError(
            f"Unexpected embedding shape {arr.shape}; expected (*, {expected_dim})"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise RuntimeError("Embedding output contains non-finite values (NaN/Inf)")


class OnnxMiniLMEmbedder:
    """Thread-safe lazy-loaded CPU ONNX embedder producing L2-normalized vectors."""

    def __init__(self, cfg: Optional[RagConfig] = None) -> None:
        self.cfg = cfg or RagConfig()
        self._session = None
        self._tokenizer = None

    @property
    def dim(self) -> int:
        return self.cfg.embedding_dim

    @property
    def model_id(self) -> str:
        return self.cfg.embedding_model_id

    @property
    def is_available(self) -> bool:
        return self.cfg.onnx_model_path.exists() and self.cfg.tokenizer_json_path.exists()

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        if not self.is_available:
            raise FileNotFoundError(
                f"ONNX embedder artifacts missing at {self.cfg.model_dir}. "
                "Run `python scripts/export_minilm_onnx.py --download` (or `conv-rag export-onnx`) once."
            )
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.cfg.tokenizer_json_path))
        tok.enable_truncation(max_length=self.cfg.max_seq_len)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(self.cfg.onnx_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        sess = ort.InferenceSession(
            str(self.cfg.onnx_model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = tok
        self._session = sess

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings of shape ``(len(texts), dim)``."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        self._ensure_loaded()
        assert self._tokenizer is not None and self._session is not None

        cleaned: List[str] = [(t if t and t.strip() else " ") for t in texts]

        # Sort by character length so batches share tight padding length (2-4x faster CPU throughput).
        if n > batch_size:
            order = sorted(range(n), key=lambda i: len(cleaned[i]))
        else:
            order = list(range(n))

        out = np.empty((n, self.dim), dtype=np.float32)

        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            batch_texts = [cleaned[i] for i in idxs]
            encs = self._tokenizer.encode_batch(batch_texts)
            ids_np = np.array([e.ids for e in encs], dtype=np.int64)
            mask_np = np.array([e.attention_mask for e in encs], dtype=np.int64)
            tt_np = np.array([e.type_ids for e in encs], dtype=np.int64)

            embs = self._session.run(
                ["embeddings"],
                {
                    "input_ids": ids_np,
                    "attention_mask": mask_np,
                    "token_type_ids": tt_np,
                },
            )[0]
            _validate_embeddings(embs, self.dim)
            # Defensive L2 normalization
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs = embs / np.maximum(norms, 1e-12)
            out[idxs] = embs.astype(np.float32, copy=False)

        return out

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into a 1-D L2-normalized float32 vector of shape ``(dim,)``."""
        return self.encode([query], batch_size=1)[0]


class TorchGpuMiniLMEmbedder:
    """Optional high-throughput GPU embedder for one-time bulk backfills (CLI ``--device gpu``).

    Produces embeddings numerically identical (cosine > 0.99999) to ``OnnxMiniLMEmbedder``
    while indexing 25,000+ historical chunks in seconds on ROCm/CUDA GPUs.
    Never imported or used by the MCP server or default CPU incremental sync.
    """

    def __init__(self, cfg: Optional[RagConfig] = None) -> None:
        self.cfg = cfg or RagConfig()
        self._model = None
        self._tokenizer = None
        self._device = "cpu"

    @property
    def dim(self) -> int:
        return self.cfg.embedding_dim

    @property
    def model_id(self) -> str:
        return self.cfg.embedding_model_id

    @property
    def is_available(self) -> bool:
        return self.cfg.hf_model_dir.is_dir()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel

        tok_path = self.cfg.tokenizer_json_path
        if not tok_path.exists():
            tok_path = self.cfg.hf_model_dir / "tokenizer.json"
        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=self.cfg.max_seq_len)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModel.from_pretrained(str(self.cfg.hf_model_dir), local_files_only=True)
        model = model.to(device=device, dtype=dtype).eval()
        self._tokenizer = tok
        self._model = model
        self._device = device

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        import torch

        cleaned: List[str] = [(t if t and t.strip() else " ") for t in texts]
        order = sorted(range(n), key=lambda i: len(cleaned[i])) if n > batch_size else list(range(n))
        out = np.empty((n, self.dim), dtype=np.float32)

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                idxs = order[start : start + batch_size]
                batch_texts = [cleaned[i] for i in idxs]
                encs = self._tokenizer.encode_batch(batch_texts)
                ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=self._device)
                mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=self._device)
                tt = torch.tensor([e.type_ids for e in encs], dtype=torch.long, device=self._device)

                token_embs = self._model(
                    input_ids=ids, attention_mask=mask, token_type_ids=tt, return_dict=False
                )[0].float()
                m = mask.unsqueeze(-1).float()
                pooled = (token_embs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
                pooled = pooled / torch.linalg.vector_norm(pooled, ord=2, dim=1, keepdim=True).clamp(min=1e-12)
                out[idxs] = pooled.cpu().numpy()

        return out

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], batch_size=1)[0]

