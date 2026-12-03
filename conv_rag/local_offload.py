"""Provider-agnostic local LLM offload engine for conversation-rag.

Works with ANY OpenAI-compatible /v1/chat/completions server via RagConfig
(local_llm_url, local_llm_model, local_llm_api_key). Zero extra dependencies.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .config import RagConfig
from .security import assert_no_secrets

SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules", "vendor", "third_party", "3rdparty", "external", "deps", "dist", "build", "target", ".venv", "venv", "env", "assets"})
SKIP_EXTS = frozenset({".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".bin", ".o", ".a", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".tar", ".gz", ".xz", ".safetensors", ".pt", ".pth", ".onnx", ".gguf", ".sqlite", ".db", ".lock", ".map"})
MAX_DISCOVER_FILE_BYTES = 350_000
DEFAULT_FILE_CHAR_BUDGET = 16_500
BLOCKED_WRITE_NAMES = frozenset({".env", ".env.local", ".env.production", "id_rsa", "id_ed25519", "credentials", "stored_tokens", ".git-credentials"})
_FENCE = chr(96) * 3

_STOPWORDS = frozenset({"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "not", "but", "what", "how", "why", "where", "when", "does", "into", "about", "your", "have", "has", "can", "will", "all", "any", "use", "using", "file", "files", "code"})


def extract_question_terms(text: str) -> List[str]:
    """Extract unique lowercase `[a-z0-9_]{3,}` tokens excluding `_STOPWORDS`, preserving order."""
    seen: set = set()
    out: List[str] = []
    for tok in re.findall(r"[a-z0-9_]{3,}", text.lower()):
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def extract_symbol_outline(path: Path, lines: Sequence[str], max_items: int = 80) -> List[str]:
    """Return a compact symbol outline (`L<n>: ...`) for a source file."""
    ext = path.suffix.lower()
    items: List[str] = []
    if ext == ".py":
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    items.append(f"L{node.lineno}-L{getattr(node, 'end_lineno', node.lineno)}: def {node.name}({', '.join(a.arg for a in node.args.args)})")
                elif isinstance(node, ast.ClassDef):
                    items.append(f"L{node.lineno}-L{getattr(node, 'end_lineno', node.lineno)}: class {node.name}")
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            items.append(f"L{sub.lineno}-L{getattr(sub, 'end_lineno', sub.lineno)}: def {sub.name}({', '.join(a.arg for a in sub.args.args)})")
        else:
            for i, line in enumerate(lines, start=1):
                m = re.match(r"^\s*(?:class|def|async def)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
                if m:
                    kind = "class" if "class" in line else "def"
                    items.append(f"L{i}: {kind} {m.group(1)}")
    elif ext in {".js", ".jsx", ".ts", ".tsx", ".mjs", ".c", ".h", ".cpp", ".hpp", ".rs", ".go"}:
        rx = re.compile(
            r"^\s*(?:export\s+)?(?:async\s+)?(?:class|function|struct|impl|fn|func|const|let|type|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"
        )
        for i, line in enumerate(lines, start=1):
            m = rx.search(line)
            if m:
                items.append(f"L{i}: {line.strip()[:100]}")
    elif ext in {".md", ".markdown"}:
        for i, line in enumerate(lines, start=1):
            if re.match(r"^#{1,3}\s", line):
                items.append(f"L{i}: {line.strip()}")
    elif ext == ".html":
        for i, line in enumerate(lines, start=1):
            if re.search(r"<script|<style|<form|id=\"", line):
                items.append(f"L{i}: {line.strip()[:120]}")
    else:
        for i, line in enumerate(lines, start=1):
            if line.strip():
                items.append(f"L{i}: {line.strip()[:120]}")
    return items[:max_items]


def discover_source_files(root_dir: Union[str, Path], file_glob: str = "*", max_files: int = 16, query_terms: Optional[Sequence[str]] = None) -> List[Path]:
    """Walk root_dir and return up to max_files candidate source files."""
    root = Path(root_dir).expanduser()
    if not root.is_dir():
        return []
    candidates: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size > MAX_DISCOVER_FILE_BYTES:
                continue
            if p.suffix.lower() in SKIP_EXTS:
                continue
            name = p.name
            if name.lower().endswith((".min.js", ".min.css", ".bundle.js")) or name.lower().startswith("three."):
                continue
            rel = p.relative_to(root)
            if not (fnmatch.fnmatch(str(rel), file_glob) or fnmatch.fnmatch(name, file_glob)):
                continue
            candidates.append(p)
    if query_terms:
        terms = [t.lower() for t in query_terms if t]
        scored: List[Tuple[float, Path]] = []
        for p in candidates:
            score = 0.0
            rel_low = str(p.relative_to(root)).lower()
            try:
                head_low = p.read_text(encoding="utf-8", errors="replace")[:4096].lower()
            except OSError:
                head_low = ""
            for t in terms:
                if t in rel_low:
                    score += 2.0
                if t in head_low:
                    score += 1.0
            scored.append((score, p))
        scored.sort(key=lambda x: (-x[0], str(x[1])))
        return [p for _, p in scored[:max_files]]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[:max_files]


def build_smart_file_context(
    path: Union[str, Path],
    query: str = "",
    char_budget: int = DEFAULT_FILE_CHAR_BUDGET,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    full_file: bool = False,
) -> Tuple[str, int, int, str]:
    """Build a smart context slice of a file; returns (context_text, raw_chars, total_lines, mode)."""
    p = Path(path).expanduser()
    raw = p.read_text(encoding="utf-8", errors="replace")
    all_lines = raw.splitlines()
    total_lines = len(all_lines)
    if start_line is not None or end_line is not None:
        s = max(1, int(start_line or 1))
        e = min(total_lines, int(end_line or total_lines))
        slice_lines = all_lines[s - 1 : e] if s <= e else []
        line_offset = s
    else:
        slice_lines = all_lines
        line_offset = 1

    numbered = "\n".join(f"{i}|{ln}" for i, ln in enumerate(slice_lines, start=line_offset))
    header = f"# {p.name} ({total_lines} lines)\n"
    if full_file or len(header) + len(numbered) <= char_budget:
        return header + numbered, len(raw), total_lines, "exact_full"

    outline_items = extract_symbol_outline(p, all_lines)
    outline_block = "OUTLINE:\n" + "\n".join(outline_items[:60]) + "\n" if outline_items else ""
    head_n = min(25, len(slice_lines))
    first_block = "\n".join(f"{i}|{ln}" for i, ln in enumerate(slice_lines[:head_n], start=line_offset))

    terms = extract_question_terms(query)
    win_size = 24
    windows: List[Tuple[int, int, int]] = []
    for wstart in range(head_n, len(slice_lines), win_size):
        wend = min(len(slice_lines), wstart + win_size)
        block = slice_lines[wstart:wend]
        score = sum(1 for ln in block for t in terms if t in ln.lower()) if terms else 0
        windows.append((wstart, wend, score))
    windows.sort(key=lambda w: (-w[2], w[0]))

    chosen: List[Tuple[int, int]] = []
    used_chars = len(header) + len(outline_block) + len(first_block) + 64
    for wstart, wend, _ in windows:
        if any(wstart < u_end and wend > u_start for u_start, u_end in chosen):
            continue
        chunk = "\n".join(f"{i}|{ln}" for i, ln in enumerate(slice_lines[wstart:wend], start=line_offset + wstart))
        if chosen and used_chars + len(chunk) > char_budget:
            break
        chosen.append((wstart, wend))
        used_chars += len(chunk) + 12
        if len(chosen) >= 8 or used_chars >= char_budget:
            break
    chosen.sort(key=lambda x: x[0])

    win_parts = [
        "\n".join(f"{i}|{ln}" for i, ln in enumerate(slice_lines[ws:we], start=line_offset + ws))
        for ws, we in chosen
    ]
    body = f"{header}{outline_block}--- HEAD ---\n{first_block}"
    if win_parts:
        body += "\n--- RELEVANT WINDOWS ---\n" + "\n...\n".join(win_parts)
    return body, len(raw), total_lines, "smart_window"


def strip_code_fences(raw: str) -> str:
    """Strip an outer markdown code fence (including optional language tag)."""
    s = (raw or "").strip()
    if s.startswith(_FENCE):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1 :]
        if s.endswith(_FENCE):
            s = s[: -len(_FENCE)]
    return s.strip()


def extract_json_block(raw: str) -> Optional[Any]:
    """Extract a fenced or outermost {...}/[...] JSON payload and parse it."""
    text = (raw or "").strip()
    fence_pat = re.compile(_FENCE + r"(?:json)?\s*([\s\S]*?)\s*" + _FENCE, flags=re.IGNORECASE)
    m = fence_pat.search(text)
    if m:
        text = m.group(1).strip()
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        i0 = text.find(start_ch)
        i1 = text.rfind(end_ch)
        if i0 != -1 and i1 > i0:
            try:
                return json.loads(text[i0 : i1 + 1])
            except Exception:
                pass
    try:
        return json.loads(text)
    except Exception:
        return None


def verify_written_syntax(path: Path) -> Tuple[bool, str]:
    """Zero-VRAM syntax check based on file extension."""
    ext = path.suffix.lower()
    if ext == ".py":
        try:
            ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
            return True, "ok"
        except SyntaxError as e:
            return False, str(e)
    if ext == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return True, "ok"
        except Exception as e:
            return False, str(e)
    if ext in {".js", ".mjs"}:
        node = shutil.which("node")
        if not node:
            return True, "skipped (node not found)"
        r = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
        return (r.returncode == 0), (r.stderr.strip() or "ok")
    if ext in {".sh", ".bash"}:
        bash = shutil.which("bash")
        if not bash:
            return True, "skipped (bash not found)"
        r = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True)
        return (r.returncode == 0), (r.stderr.strip() or "ok")
    return True, "not applicable"


def call_local_chat(
    cfg: RagConfig,
    system: str,
    user: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """POST to an OpenAI-compatible /v1/chat/completions endpoint via stdlib urllib."""
    url = f"{cfg.local_llm_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": cfg.local_llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if cfg.local_llm_api_key:
        req.add_header("Authorization", f"Bearer {cfg.local_llm_api_key}")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Local LLM HTTP error {e.code}: {err_txt}") from e
    wall = round(time.monotonic() - t0, 3)
    content = ""
    usage: Dict[str, Any] = {}
    try:
        content = body["choices"][0]["message"].get("content") or ""
        usage = body.get("usage") or {}
    except Exception:
        content = str(body)
    return {"content": content, "usage": usage, "wall_sec": wall, "model": cfg.local_llm_model}


def _resolve_allowed_roots(allowed_roots: Optional[Sequence[Union[str, Path]]]) -> List[Path]:
    if allowed_roots:
        return [Path(r).expanduser().resolve() for r in allowed_roots]
    env = os.environ.get("CONV_RAG_DRAFT_ROOTS", "").strip()
    if env:
        return [Path(p).expanduser().resolve() for p in env.split(os.pathsep) if p.strip()]
    return [Path.cwd().resolve()]


def _validate_write_path(target: Path, allowed_roots: Sequence[Path]) -> Path:
    resolved = target.expanduser().resolve()
    name_low = resolved.name.lower()
    if name_low in BLOCKED_WRITE_NAMES or name_low.endswith((".pem", ".key")):
        raise ValueError(f"Refusing to write sensitive filename: {resolved.name}")
    parts_low = {p.lower() for p in resolved.parts}
    if ".git" in parts_low or ".ssh" in parts_low:
        raise ValueError(f"Refusing to write inside protected directory: {resolved}")
    in_root = False
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            in_root = True
            break
        except ValueError:
            continue
    if not in_root:
        raise ValueError(f"Refusing to write outside allowed roots ({[str(r) for r in allowed_roots]}): {resolved}")
    return resolved


def distill_files(
    cfg: RagConfig,
    files: Sequence[Union[str, Path]],
    question: str,
    *,
    max_chars_per_file: int = DEFAULT_FILE_CHAR_BUDGET,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    full_file: bool = False,
    max_output_tokens: int = 1024,
) -> Dict[str, Any]:
    """Read 1..N files with smart AST/window slicing and distill them locally."""
    blocks: List[str] = []
    modes: Dict[str, str] = {}
    total_raw_chars = 0
    for f in files:
        p = Path(f).expanduser()
        if not p.is_file():
            continue
        ctx, raw_chars, _nlines, mode = build_smart_file_context(
            p,
            query=question,
            char_budget=max_chars_per_file,
            start_line=start_line,
            end_line=end_line,
            full_file=full_file,
        )
        blocks.append(ctx)
        modes[str(p)] = mode
        total_raw_chars += raw_chars
    if not blocks:
        raise FileNotFoundError("No readable files provided to distill_files.")

    system = (
        "You are a concise, precise code analyst. Answer ONLY from the numbered source excerpts below. "
        "Always cite exact file:Lstart-Lend line ranges. Never invent symbols or line numbers not shown."
    )
    user = f"QUESTION:\n{question}\n\nFILES:\n" + "\n\n".join(blocks)
    res = call_local_chat(cfg, system, user, max_tokens=max_output_tokens, temperature=0.15)
    return {
        "answer": res["content"].strip(),
        "files_read": len(blocks),
        "total_raw_chars": total_raw_chars,
        "modes": modes,
        "usage": res["usage"],
        "wall_sec": res["wall_sec"],
    }


def codebase_qa(
    cfg: RagConfig,
    directory: Union[str, Path],
    question: str,
    *,
    glob: str = "*",
    max_files: int = 16,
    query_terms: Optional[Sequence[str]] = None,
    max_output_tokens: int = 1024,
) -> Dict[str, Any]:
    """Discover relevant source files in directory and answer architecture/symbol questions locally."""
    terms = list(query_terms) if query_terms else extract_question_terms(question)[:8]
    files = discover_source_files(directory, file_glob=glob, max_files=max_files, query_terms=terms)
    if not files:
        return {"answer": f"No matching source files found under {directory}.", "files_read": 0, "modes": {}, "usage": {}, "wall_sec": 0.0}
    per_file_cap = max(2500, min(DEFAULT_FILE_CHAR_BUDGET, 28_000 // max(1, len(files))))
    return distill_files(cfg, files, question, max_chars_per_file=per_file_cap, max_output_tokens=max_output_tokens)


def draft_code(
    cfg: RagConfig,
    instruction: str,
    *,
    target_file: Optional[Union[str, Path]] = None,
    context_files: Optional[Sequence[Union[str, Path]]] = None,
    output_format: str = "code",
    write_to_path: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
    allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
    max_output_tokens: int = 3072,
) -> Dict[str, Any]:
    """Draft code/tests locally; optionally write directly to disk with secret & syntax verification."""
    ctx_blocks: List[str] = []
    all_refs: List[Path] = []
    if target_file:
        all_refs.append(Path(target_file).expanduser())
    for cf in context_files or ():
        all_refs.append(Path(cf).expanduser())
    for p in all_refs:
        if p.is_file():
            txt, _raw, _nl, _m = build_smart_file_context(p, query=instruction, char_budget=DEFAULT_FILE_CHAR_BUDGET)
            ctx_blocks.append(txt)

    system = (
        "You are a direct code generator with NO tools. Do NOT ask to open files or emit commentary. "
        f"Output ONLY the requested complete {output_format} immediately."
    )
    user = f"INSTRUCTION:\n{instruction}"
    if ctx_blocks:
        user += "\n\nREFERENCE FILES:\n" + "\n\n".join(ctx_blocks)

    res = call_local_chat(cfg, system, user, max_tokens=max_output_tokens, temperature=0.2)
    code = strip_code_fences(res["content"])

    if not write_to_path:
        return {
            "code": code,
            "usage": res["usage"],
            "wall_sec": res["wall_sec"],
            "written_path": None,
        }

    roots = _resolve_allowed_roots(allowed_roots)
    target = _validate_write_path(Path(write_to_path), roots)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Target file already exists (pass overwrite=True to replace): {target}")
    if cfg.enable_secret_guard:
        assert_no_secrets(code, path=str(target), deny_file=cfg.effective_secret_deny_file)

    target.parent.mkdir(parents=True, exist_ok=True)
    text_out = code.rstrip() + "\n"
    target.write_text(text_out, encoding="utf-8")
    lines = text_out.splitlines()
    syn_ok, syn_msg = verify_written_syntax(target)
    outline = extract_symbol_outline(target, lines, max_items=40)
    receipt = (
        f"WRITTEN DIRECTLY TO DISK: {target} ({len(lines)} lines, {len(text_out.encode('utf-8'))} bytes)\n"
        f"SYNTAX_CHECK: {'PASS' if syn_ok else 'FAIL'} — {syn_msg}\n"
        + ("SYMBOL OUTLINE:\n  " + "\n  ".join(outline) if outline else "")
    )
    return {
        "written_path": str(target),
        "lines": len(lines),
        "bytes": len(text_out.encode("utf-8")),
        "syntax_ok": syn_ok,
        "syntax_message": syn_msg,
        "outline": outline,
        "receipt_text": receipt.strip(),
        "usage": res["usage"],
        "wall_sec": res["wall_sec"],
    }


def triage_log(
    cfg: RagConfig,
    *,
    log_text: str = "",
    log_path: Optional[Union[str, Path]] = None,
    focus: str = "",
    max_output_tokens: int = 768,
) -> Dict[str, Any]:
    """Condense verbose build/test/runtime logs into root-cause summary + exact line numbers."""
    raw = log_text
    if log_path:
        p = Path(log_path).expanduser()
        raw = p.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    if len(lines) > 400:
        kept = lines[:80] + ["... [middle truncated] ..."] + lines[-300:]
    else:
        kept = lines
    numbered = "\n".join(f"{i}|{ln}" for i, ln in enumerate(kept, start=1))[-24_000:]
    system = (
        "You are a terse build/test log triager. Identify the root cause, failing tests/commands, "
        "exact line citations, and the minimal fix. Never repeat the raw log."
    )
    user = (f"FOCUS: {focus}\n\n" if focus else "") + f"LOG ({len(lines)} total lines):\n{numbered}"
    res = call_local_chat(cfg, system, user, max_tokens=max_output_tokens, temperature=0.15)
    return {
        "summary": res["content"].strip(),
        "total_lines": len(lines),
        "usage": res["usage"],
        "wall_sec": res["wall_sec"],
    }

