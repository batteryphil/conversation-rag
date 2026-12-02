#!/usr/bin/env python3
"""One-time CPU-only ONNX export of locally cached all-MiniLM-L6-v2 with parity verification.

Runs purely on CPU (0 MB GPU VRAM) and copies tokenizer.json alongside model.onnx so the
runtime MCP server and indexer never need to import torch or touch ROCm/HIP.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from conv_rag.config import RagConfig


class MeanPoolNormWrapper(nn.Module):
    """Wraps BERT/MiniLM backbone with masked mean pooling + L2 normalization."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=False,
        )
        token_embeddings = out[0]  # (B, T, 384)
        mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        mean_pooled = summed / counts
        norm = torch.linalg.vector_norm(mean_pooled, ord=2, dim=1, keepdim=True).clamp(min=1e-12)
        return mean_pooled / norm


def export_minilm(
    cfg: RagConfig | None = None,
    force: bool = False,
    download: bool = False,
    model_id: str | None = None,
) -> Path:
    cfg = cfg or RagConfig()
    cfg.ensure_dirs()

    target_model = model_id or cfg.embedding_model_id
    src_dir = cfg.hf_model_dir
    use_local = src_dir.is_dir() and (src_dir / "config.json").exists() and not model_id
    if not use_local and not download:
        raise FileNotFoundError(
            f"Local model snapshot not found at {src_dir}. "
            "Pass --download to fetch from HuggingFace Hub, or set CONV_RAG_HF_MODEL_DIR."
        )

    onnx_path = cfg.onnx_model_path
    tok_dst = cfg.tokenizer_json_path

    if onnx_path.exists() and tok_dst.exists() and not force:
        print(f"ONNX model already exists at {onnx_path} (use --force to re-export)")
        return onnx_path

    t0 = time.perf_counter()
    if use_local:
        print(f"Loading {target_model} on CPU from local snapshot {src_dir} ...")
        backbone = AutoModel.from_pretrained(str(src_dir), local_files_only=True)
        tok_src = src_dir / "tokenizer.json"
    else:
        from transformers import AutoTokenizer

        print(f"Downloading & loading {target_model} on CPU from HuggingFace Hub ...")
        backbone = AutoModel.from_pretrained(target_model)
        hf_tok = AutoTokenizer.from_pretrained(target_model)
        hf_tok.save_pretrained(str(cfg.model_dir))
        tok_src = tok_dst
    backbone.eval()
    wrapper = MeanPoolNormWrapper(backbone).eval()

    dummy_ids = torch.ones((2, 32), dtype=torch.long)
    dummy_mask = torch.ones((2, 32), dtype=torch.long)
    dummy_tt = torch.zeros((2, 32), dtype=torch.long)

    tmp_onnx = onnx_path.with_suffix(".onnx.tmp")
    print(f"Exporting ONNX graph to {onnx_path} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask, dummy_tt),
            str(tmp_onnx),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["embeddings"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "token_type_ids": {0: "batch", 1: "seq"},
                "embeddings": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    os.replace(tmp_onnx, onnx_path)
    if tok_src != tok_dst:
        shutil.copy2(tok_src, tok_dst)

    # Verify numerical parity between PyTorch CPU and ONNXRuntime CPU
    tokenizer = Tokenizer.from_file(str(tok_dst))
    tokenizer.enable_truncation(max_length=cfg.max_seq_len)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    samples = [
        "SQLite WAL hybrid BM25 and vector reciprocal rank fusion",
        "Zero-VRAM local memory engine for coding agents over stdio MCP",
        "Deterministic JSONL knowledge graph export with secret scanning",
    ]
    encs = tokenizer.encode_batch(samples)
    ids_np = np.array([e.ids for e in encs], dtype=np.int64)
    mask_np = np.array([e.attention_mask for e in encs], dtype=np.int64)
    tt_np = np.array([e.type_ids for e in encs], dtype=np.int64)

    with torch.no_grad():
        pt_emb = wrapper(
            torch.from_numpy(ids_np),
            torch.from_numpy(mask_np),
            torch.from_numpy(tt_np),
        ).numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = cfg.onnx_threads
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    t_q0 = time.perf_counter()
    ort_emb = sess.run(
        ["embeddings"],
        {"input_ids": ids_np, "attention_mask": mask_np, "token_type_ids": tt_np},
    )[0]
    t_q1 = time.perf_counter()

    cos_sims = np.sum(pt_emb * ort_emb, axis=1)
    max_abs_err = float(np.max(np.abs(pt_emb - ort_emb)))
    min_cos = float(np.min(cos_sims))
    elapsed = time.perf_counter() - t0
    size_mb = onnx_path.stat().st_size / (1024 * 1024)

    print(
        f"Exported OK in {elapsed:.2f}s | size={size_mb:.1f} MB | "
        f"min_cos_parity={min_cos:.7f} | max_abs_err={max_abs_err:.2e} | "
        f"3-query CPU latency={(t_q1 - t_q0)*1000:.2f} ms"
    )
    if min_cos < 0.9999:
        raise RuntimeError(f"ONNX parity check failed: min_cos={min_cos}")
    return onnx_path


if __name__ == "__main__":
    argv = sys.argv[1:]
    force_flag = "--force" in argv
    download_flag = "--download" in argv
    model_arg = None
    for idx, tok in enumerate(argv):
        if tok == "--model" and idx + 1 < len(argv):
            model_arg = argv[idx + 1]
    export_minilm(force=force_flag, download=download_flag, model_id=model_arg)
