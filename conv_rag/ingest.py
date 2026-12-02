"""Antigravity conversation discovery, parsing, deduplication, and structure-aware chunking.

Ingests 100% of conversation history across all Antigravity roots:
- ``transcript_full.jsonl`` / ``transcript.jsonl``: paired User -> Assistant turns + compact action breadcrumbs + substantive errors
- ``CHECKPOINT`` compaction progress summaries (deduplicated across rolling compactions)
- Root conversation artifacts (``brain/<cid>/*.md``, ``*.txt``, excluding ``.resolved*`` snapshots)
- Scratch code & notes (``brain/<cid>/scratch/*`` text/source files)
- Legacy ``.pb`` conversations lacking transcripts via ``conversation_summaries.db`` (``conversations_fts``) + ``overview.txt``
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from conv_rag.config import RagConfig

# ---------------------------------------------------------------------------
# Regexes & constants
# ---------------------------------------------------------------------------

_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_BOILERPLATE_BLOCK_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>.*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>",
    re.DOTALL,
)
_CKPT_PREAMBLE_RE = re.compile(
    r"^#\s*Resuming from a compaction\s+You are continuing work[^\n]*\n+",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)

_SCRATCH_TEXT_EXTS = frozenset(
    {
        ".md",
        ".txt",
        ".py",
        ".sh",
        ".bash",
        ".rs",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".yaml",
        ".yml",
        ".toml",
        ".sql",
        ".go",
        ".java",
        ".kt",
        ".dart",
    }
)
_SKIP_DIR_NAMES = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build", ".pytest_cache"}
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class ConversationMeta:
    conversation_id: str
    root_dir: Path
    brain_dir: Optional[Path]
    title: str = ""
    preview: str = ""
    step_count: int = 0
    last_modified_time: str = ""
    last_user_input_time: str = ""
    workspace_uris: str = ""
    parent_conversation_id: str = ""
    agent_name: str = ""
    nesting_depth: int = 0
    project_id: str = ""
    app_data_dir: str = "antigravity"
    fingerprint: str = ""
    has_transcript: bool = False
    artifact_files: List[str] = field(default_factory=list)


@dataclass
class RagChunk:
    chunk_uid: str
    conversation_id: str
    source_type: str  # turn | artifact | checkpoint | scratch | legacy_fts
    source_ref: str  # e.g. "steps 12-18" or "walkthrough.md#Architecture"
    step_start: int
    step_end: int
    created_at: str
    title: str
    embed_text: str  # Contextual header + body (fed to ONNX embedder & FTS5)
    body_text: str  # Clean body returned to callers
    char_len: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _unquote_arg(val: Any) -> str:
    """Antigravity transcripts often store proto string args JSON-quoted inside JSON."""
    if val is None:
        return ""
    if not isinstance(val, str):
        return str(val)
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except Exception:
            pass
    return s


def clean_user_input(raw: str) -> str:
    """Extract clean user prompt text from Antigravity USER_INPUT step content."""
    if not raw:
        return ""
    m = _USER_REQ_RE.search(raw)
    if m:
        return m.group(1).strip()
    cleaned = _BOILERPLATE_BLOCK_RE.sub("", raw).strip()
    return cleaned or raw.strip()


def clean_checkpoint_text(raw: str) -> str:
    """Remove boilerplate compaction header from CHECKPOINT steps."""
    if not raw:
        return ""
    return _CKPT_PREAMBLE_RE.sub("", raw.strip()).strip()


def short_date(ts: str) -> str:
    if not ts:
        return "unknown"
    return ts[:10]


def _safe_open_ro_sqlite(db_path: Path) -> Tuple[sqlite3.Connection, Optional[Path]]:
    """Open an Antigravity SQLite DB read-only without ever blocking or locking it."""
    uri = f"file:{db_path}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True, timeout=2.0)
        # Quick probe to verify readable
        con.execute("SELECT 1").fetchone()
        return con, None
    except sqlite3.OperationalError:
        # Fallback: copy snapshot to temp file if WAL/busy lock prevents direct ro open
        tmp_dir = Path(tempfile.mkdtemp(prefix="conv_rag_ro_"))
        tmp_db = tmp_dir / db_path.name
        shutil.copy2(db_path, tmp_db)
        for ext in ("-wal", "-shm"):
            side = Path(str(db_path) + ext)
            if side.exists():
                try:
                    shutil.copy2(side, Path(str(tmp_db) + ext))
                except OSError:
                    pass
        con = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
        return con, tmp_dir


def _read_summaries_db(root: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Read conversation_summaries and fallback titles from conversations_fts."""
    db_path = root / "conversation_summaries.db"
    if not db_path.exists():
        return {}, {}
    summaries: Dict[str, Dict[str, Any]] = {}
    fts_titles: Dict[str, str] = {}
    con, tmp_dir = _safe_open_ro_sqlite(db_path)
    try:
        cur = con.execute(
            """
            SELECT conversation_id, title, preview, step_count, last_modified_time,
                   last_user_input_time, workspace_uris, parent_conversation_id,
                   agent_name, nesting_depth, project_id, app_data_dir
            FROM conversation_summaries
            """
        )
        for row in cur.fetchall():
            cid = row[0]
            summaries[cid] = {
                "title": (row[1] or "").strip(),
                "preview": (row[2] or "").strip(),
                "step_count": int(row[3] or 0),
                "last_modified_time": str(row[4] or ""),
                "last_user_input_time": str(row[5] or ""),
                "workspace_uris": str(row[6] or ""),
                "parent_conversation_id": str(row[7] or ""),
                "agent_name": str(row[8] or ""),
                "nesting_depth": int(row[9] or 0),
                "project_id": str(row[10] or ""),
                "app_data_dir": str(row[11] or root.name),
            }
        try:
            for cid, title in con.execute(
                "SELECT conversation_id, title FROM conversations_fts WHERE chunk_index = -1 AND title != ''"
            ).fetchall():
                if cid and title and cid not in fts_titles:
                    fts_titles[cid] = str(title).strip()
        except sqlite3.OperationalError:
            pass
    finally:
        con.close()
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return summaries, fts_titles


def _list_artifact_files(brain_dir: Optional[Path], cfg: RagConfig) -> List[Path]:
    if brain_dir is None or not brain_dir.is_dir():
        return []
    out: List[Path] = []
    for p in sorted(brain_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if ".resolved" in name or name.endswith(".metadata.json"):
            continue
        if p.suffix.lower() not in (".md", ".txt"):
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if 0 < sz <= cfg.max_artifact_bytes:
            out.append(p)
    return out


def _list_scratch_files(brain_dir: Optional[Path], cfg: RagConfig) -> List[Path]:
    if brain_dir is None:
        return []
    sc = brain_dir / "scratch"
    if not sc.is_dir():
        return []
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(sc):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES and not d.startswith("."))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() not in _SCRATCH_TEXT_EXTS:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if 0 < sz <= cfg.max_scratch_bytes:
                out.append(p)
                if len(out) >= cfg.max_scratch_files_per_conv:
                    return out
    return out


def _find_transcript_path(brain_dir: Optional[Path]) -> Optional[Path]:
    if brain_dir is None:
        return None
    logs = brain_dir / ".system_generated" / "logs"
    full = logs / "transcript_full.jsonl"
    if full.is_file():
        return full
    compact = logs / "transcript.jsonl"
    if compact.is_file():
        return compact
    return None


def compute_fingerprint(meta: ConversationMeta, cfg: RagConfig) -> str:
    """Fast stat-only fingerprint (<0.5 ms per conversation) to detect incremental changes."""
    h = hashlib.sha1()
    h.update(f"v1|{meta.title}|{meta.step_count}|{meta.last_modified_time}|".encode("utf-8"))

    tpath = _find_transcript_path(meta.brain_dir)
    if tpath is not None:
        try:
            st = tpath.stat()
            h.update(f"T:{tpath.name}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            pass

    if meta.brain_dir is not None:
        ov = meta.brain_dir / ".system_generated" / "logs" / "overview.txt"
        if ov.is_file():
            try:
                st = ov.stat()
                h.update(f"O:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
            except OSError:
                pass

    for p in _list_artifact_files(meta.brain_dir, cfg):
        try:
            st = p.stat()
            h.update(f"A:{p.name}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            pass

    for p in _list_scratch_files(meta.brain_dir, cfg):
        try:
            st = p.stat()
            rel = p.relative_to(meta.brain_dir) if meta.brain_dir else p.name
            h.update(f"S:{rel}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            pass

    return h.hexdigest()


def discover_conversations(cfg: RagConfig) -> List[ConversationMeta]:
    """Discover all conversations across configured Antigravity roots."""
    by_id: Dict[str, ConversationMeta] = {}

    for root in cfg.roots:
        if not root.is_dir():
            continue
        summaries, fts_titles = _read_summaries_db(root)
        brain_root = root / "brain"
        brain_ids = set()
        if brain_root.is_dir():
            for d in brain_root.iterdir():
                if d.is_dir() and d.name != "tempmediaStorage":
                    brain_ids.add(d.name)

        all_ids = sorted(set(summaries.keys()) | brain_ids)
        for cid in all_ids:
            bdir = (brain_root / cid) if (brain_root / cid).is_dir() else None
            s = summaries.get(cid, {})
            title = s.get("title") or fts_titles.get(cid) or ""
            if not title and s.get("preview"):
                title = s["preview"].splitlines()[0][:80].strip()
            if not title and s.get("agent_name"):
                title = f"[{s['agent_name']} subagent]"
            if not title:
                title = f"Conversation {cid[:8]}"

            lmt = s.get("last_modified_time") or ""
            if not lmt and bdir is not None:
                try:
                    import datetime as _dt

                    mtime = bdir.stat().st_mtime
                    lmt = _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).isoformat()
                except OSError:
                    lmt = ""

            tpath = _find_transcript_path(bdir)
            art_names = [p.name for p in _list_artifact_files(bdir, cfg)]

            meta = ConversationMeta(
                conversation_id=cid,
                root_dir=root,
                brain_dir=bdir,
                title=title,
                preview=s.get("preview", ""),
                step_count=s.get("step_count", 0),
                last_modified_time=lmt,
                last_user_input_time=s.get("last_user_input_time", ""),
                workspace_uris=s.get("workspace_uris", ""),
                parent_conversation_id=s.get("parent_conversation_id", ""),
                agent_name=s.get("agent_name", ""),
                nesting_depth=s.get("nesting_depth", 0),
                project_id=s.get("project_id", ""),
                app_data_dir=s.get("app_data_dir", root.name),
                has_transcript=tpath is not None,
                artifact_files=art_names,
            )
            meta.fingerprint = compute_fingerprint(meta, cfg)

            prev = by_id.get(cid)
            if prev is None:
                by_id[cid] = meta
            else:
                prev_has_db = (prev.root_dir / "conversation_summaries.db").exists()
                curr_has_db = (meta.root_dir / "conversation_summaries.db").exists()
                better = False
                if meta.has_transcript and not prev.has_transcript:
                    better = True
                elif curr_has_db and not prev_has_db:
                    better = True
                elif curr_has_db == prev_has_db and meta.step_count > prev.step_count:
                    better = True
                if better:
                    by_id[cid] = meta

    # Sort newest first
    result = sorted(by_id.values(), key=lambda m: m.last_modified_time, reverse=True)
    return result


# ---------------------------------------------------------------------------
# Structure-aware chunking
# ---------------------------------------------------------------------------


def split_text_structured(
    text: str,
    target_chars: int = 1050,
    overlap_chars: int = 160,
    min_chars: int = 60,
) -> List[Tuple[str, str]]:
    """Split text into ``(section_heading, chunk_body)`` pairs along natural boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= target_chars:
        heading = _extract_first_heading(text)
        return [(heading, text)]

    # First partition by Markdown headings so each section stays semantically coherent.
    sections: List[Tuple[str, str]] = []
    matches = list(_MD_HEADING_RE.finditer(text))
    if matches:
        if matches[0].start() > 0:
            preamble = text[: matches[0].start()].strip()
            if preamble:
                sections.append(("", preamble))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            heading = m.group(2).strip()[:80]
            sec_body = text[m.start() : end].strip()
            if sec_body:
                sections.append((heading, sec_body))
    else:
        sections.append(("", text))

    chunks: List[Tuple[str, str]] = []
    for heading, sec in sections:
        if len(sec) <= target_chars:
            chunks.append((heading, sec))
            continue

        # Split large section by paragraphs, then lines, then character slices.
        paragraphs = re.split(r"\n{2,}", sec)
        buf: List[str] = []
        buf_len = 0

        def _flush() -> None:
            nonlocal buf, buf_len
            if not buf:
                return
            piece = "\n\n".join(buf).strip()
            if piece:
                chunks.append((heading, piece))
            # Retain tail overlap from last paragraph(s)
            if overlap_chars > 0 and piece:
                tail = piece[-overlap_chars:]
                nl = tail.find("\n")
                if nl != -1 and nl < len(tail) - 20:
                    tail = tail[nl + 1 :]
                else:
                    sp = tail.find(" ")
                    if sp != -1 and sp < len(tail) - 10:
                        tail = tail[sp + 1 :]
                tail = tail.strip()
                buf = [tail] if tail else []
                buf_len = len(tail)
            else:
                buf = []
                buf_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(para) > target_chars:
                # Flush current buffer first, then slice oversized paragraph on line/word boundaries
                if buf_len > overlap_chars:
                    _flush()
                for sub in _slice_large_block(para, target_chars, overlap_chars):
                    chunks.append((heading, sub))
                buf = []
                buf_len = 0
                continue

            if buf and buf_len + len(para) + 2 > target_chars:
                _flush()
            buf.append(para)
            buf_len += len(para) + 2

        if buf:
            piece = "\n\n".join(buf).strip()
            if piece and (not chunks or len(piece) >= min_chars or piece != chunks[-1][1]):
                chunks.append((heading, piece))

    # Merge tiny trailing fragments into preceding chunk of same heading
    merged: List[Tuple[str, str]] = []
    for heading, body in chunks:
        if (
            merged
            and len(body) < min_chars
            and merged[-1][0] == heading
            and len(merged[-1][1]) + len(body) + 2 <= int(target_chars * 1.35)
        ):
            merged[-1] = (heading, merged[-1][1] + "\n\n" + body)
        else:
            merged.append((heading, body))
    return merged


def _extract_first_heading(text: str) -> str:
    m = _MD_HEADING_RE.search(text)
    return m.group(2).strip()[:80] if m else ""


def _slice_large_block(block: str, target_chars: int, overlap_chars: int) -> List[str]:
    out: List[str] = []
    n = len(block)
    pos = 0
    step_min = max(120, target_chars - overlap_chars)
    while pos < n:
        end = min(n, pos + target_chars)
        if end < n:
            # Prefer breaking on newline, then sentence end, then whitespace
            cut = block.rfind("\n", pos + int(target_chars * 0.55), end)
            if cut == -1:
                cut = block.rfind(". ", pos + int(target_chars * 0.55), end)
                if cut != -1:
                    cut += 1
            if cut == -1:
                cut = block.rfind(" ", pos + int(target_chars * 0.65), end)
            if cut != -1 and cut > pos + 40:
                end = cut
        piece = block[pos:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        pos = max(pos + 1, end - overlap_chars)
        if end - pos < 0:
            pos = pos + step_min
    return out


# ---------------------------------------------------------------------------
# Tool action breadcrumbs
# ---------------------------------------------------------------------------


def _format_tool_actions(tool_calls: Sequence[Dict[str, Any]]) -> List[str]:
    actions: List[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        name = str(tc.get("name") or "").strip()
        args = tc.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        if name in ("write_to_file", "replace_file_content", "multi_replace_file_content"):
            target = _unquote_arg(args.get("TargetFile") or args.get("target_file") or "")
            desc = _unquote_arg(args.get("Description") or args.get("Instruction") or "")
            verb = "Created" if name == "write_to_file" else "Edited"
            if target:
                line = f"{verb} {target}"
                if desc:
                    line += f" — {desc[:120]}"
                actions.append(line)
        elif name == "run_command":
            cmd = _unquote_arg(args.get("CommandLine") or "")
            cmd_one = " ".join(cmd.split())[:150]
            if cmd_one:
                actions.append(f"Ran: {cmd_one}")
        elif name == "invoke_subagent":
            subs = args.get("Subagents")
            if isinstance(subs, list) and subs:
                roles = [str(s.get("Role") or s.get("TypeName") or "subagent") for s in subs if isinstance(s, dict)]
                actions.append(f"Invoked subagents: {', '.join(roles[:4])}")
            else:
                actions.append("Invoked subagent")
        elif name == "call_mcp_tool":
            srv = _unquote_arg(args.get("ServerName") or "")
            tool = _unquote_arg(args.get("ToolName") or "")
            if tool:
                actions.append(f"MCP {srv}:{tool}")
        elif name in ("search_web", "read_url_content"):
            q = _unquote_arg(args.get("query") or args.get("Url") or "")[:120]
            if q:
                actions.append(f"{name}: {q}")
    return actions


# ---------------------------------------------------------------------------
# Conversation -> RagChunks extraction
# ---------------------------------------------------------------------------


def _make_chunk(
    meta: ConversationMeta,
    source_type: str,
    source_ref: str,
    step_start: int,
    step_end: int,
    created_at: str,
    body_text: str,
    seq_idx: int,
) -> RagChunk:
    date_str = short_date(created_at or meta.last_modified_time)
    header = f"[Conv: {meta.title} | Date: {date_str} | Type: {source_type} | Ref: {source_ref}]"
    embed_text = f"{header}\n{body_text}"
    uid_raw = f"{meta.conversation_id}|{source_type}|{source_ref}|{step_start}|{step_end}|{seq_idx}"
    chunk_uid = hashlib.sha1(uid_raw.encode("utf-8")).hexdigest()[:24]
    return RagChunk(
        chunk_uid=chunk_uid,
        conversation_id=meta.conversation_id,
        source_type=source_type,
        source_ref=source_ref,
        step_start=step_start,
        step_end=step_end,
        created_at=created_at or meta.last_modified_time,
        title=meta.title,
        embed_text=embed_text,
        body_text=body_text,
        char_len=len(body_text),
    )


def _extract_transcript_chunks(meta: ConversationMeta, cfg: RagConfig) -> List[RagChunk]:
    tpath = _find_transcript_path(meta.brain_dir)
    if tpath is None:
        return []

    chunks: List[RagChunk] = []
    # State for current User -> Assistant turn
    turn_user_text: str = ""
    turn_asst_parts: List[str] = []
    turn_actions: List[str] = []
    turn_errors: List[str] = []
    turn_step_start: int = 0
    turn_step_end: int = 0
    turn_created_at: str = ""
    turn_idx: int = 0

    # Deduplicated checkpoint blocks across rolling compactions
    seen_ckpt_hashes: set[str] = set()
    ckpt_records: List[Tuple[int, str, str]] = []  # (step_idx, created_at, cleaned_text)

    def _flush_turn() -> None:
        nonlocal turn_user_text, turn_asst_parts, turn_actions, turn_errors
        nonlocal turn_step_start, turn_step_end, turn_created_at, turn_idx

        if not turn_user_text and not turn_asst_parts and not turn_actions:
            return

        sections: List[str] = []
        if turn_user_text:
            sections.append(f"User: {turn_user_text}")
        if turn_asst_parts:
            asst_combined = "\n\n".join(turn_asst_parts)
            sections.append(f"Assistant: {asst_combined}")
        if turn_actions:
            # Deduplicate actions preserving order, cap to 20 per turn
            dedup_actions = list(dict.fromkeys(turn_actions))[:20]
            sections.append("Actions:\n- " + "\n- ".join(dedup_actions))
        if turn_errors:
            dedup_err = list(dict.fromkeys(turn_errors))[:3]
            sections.append("Errors:\n- " + "\n- ".join(dedup_err))

        full_turn = "\n\n".join(sections).strip()
        if len(full_turn) >= 15:
            turn_idx += 1
            sub_chunks = split_text_structured(
                full_turn,
                target_chars=cfg.chunk_target_chars,
                overlap_chars=cfg.chunk_overlap_chars,
                min_chars=cfg.chunk_min_chars,
            )
            for j, (heading, body) in enumerate(sub_chunks):
                ref = f"steps {turn_step_start}-{turn_step_end}"
                if heading:
                    ref = f"{ref} ({heading[:45]})"
                chunks.append(
                    _make_chunk(
                        meta=meta,
                        source_type="turn",
                        source_ref=ref,
                        step_start=turn_step_start,
                        step_end=turn_step_end,
                        created_at=turn_created_at,
                        body_text=body,
                        seq_idx=turn_idx * 1000 + j,
                    )
                )

        turn_user_text = ""
        turn_asst_parts = []
        turn_actions = []
        turn_errors = []

    with open(tpath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            stype = obj.get("type")
            step_idx = int(obj.get("step_index") or 0)
            created_at = str(obj.get("created_at") or "")

            if stype == "USER_INPUT":
                _flush_turn()
                turn_user_text = clean_user_input(str(obj.get("content") or ""))
                turn_step_start = step_idx
                turn_step_end = step_idx
                turn_created_at = created_at
            elif stype == "PLANNER_RESPONSE":
                if not turn_user_text and not turn_asst_parts and not turn_actions:
                    turn_step_start = step_idx
                    turn_created_at = created_at
                turn_step_end = max(turn_step_end, step_idx)
                content = str(obj.get("content") or "").strip()
                if content:
                    turn_asst_parts.append(content)
                tcs = obj.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    turn_actions.extend(_format_tool_actions(tcs))
            elif stype == "ERROR_MESSAGE":
                err_txt = str(obj.get("content") or "").strip()
                if err_txt:
                    turn_step_end = max(turn_step_end, step_idx)
                    turn_errors.append(err_txt[:300])
            elif stype == "CHECKPOINT":
                ck = clean_checkpoint_text(str(obj.get("content") or ""))
                if len(ck) >= 80:
                    ckpt_records.append((step_idx, created_at, ck))

    _flush_turn()

    # Rolling compactions repeat earlier progress summaries dozens of times in 15k+ step sessions.
    # Keep evenly spaced milestone checkpoints PLUS always the latest/final checkpoint, then dedup.
    max_ckpts = max(1, int(cfg.max_checkpoints_per_conv))
    if len(ckpt_records) > max_ckpts:
        # Always retain the first and final checkpoint plus evenly spaced intermediate milestones
        idxs = sorted(
            {
                0,
                len(ckpt_records) - 1,
                *[int(round(i * (len(ckpt_records) - 1) / (max_ckpts - 1))) for i in range(max_ckpts)],
            }
        )
        selected_ckpts = [ckpt_records[i] for i in idxs]
    else:
        selected_ckpts = ckpt_records

    # Process in reverse (latest first) so the most complete version of repeated sections wins.
    ckpt_kept: List[Tuple[int, str, str, str]] = []  # (step_idx, created_at, heading, body)
    for step_idx, created_at, ck_text in reversed(selected_ckpts):
        for heading, body in split_text_structured(
            ck_text,
            target_chars=cfg.chunk_target_chars,
            overlap_chars=cfg.chunk_overlap_chars,
            min_chars=cfg.chunk_min_chars,
        ):
            norm = re.sub(r"\s+", " ", body.lower()).strip()
            if len(norm) < 50:
                continue
            sig = hashlib.sha1(norm[:400].encode("utf-8")).hexdigest()
            if sig in seen_ckpt_hashes:
                continue
            seen_ckpt_hashes.add(sig)
            ckpt_kept.append((step_idx, created_at, heading, body))

    # Restore chronological order for checkpoints
    for idx, (step_idx, created_at, heading, body) in enumerate(reversed(ckpt_kept)):
        ref = f"checkpoint step {step_idx}"
        if heading:
            ref = f"{ref} ({heading[:45]})"
        chunks.append(
            _make_chunk(
                meta=meta,
                source_type="checkpoint",
                source_ref=ref,
                step_start=step_idx,
                step_end=step_idx,
                created_at=created_at,
                body_text=body,
                seq_idx=idx,
            )
        )

    return chunks


def _extract_legacy_fts_chunks(meta: ConversationMeta, cfg: RagConfig) -> List[RagChunk]:
    """Fallback ingestion for older .pb conversations that have no transcript.jsonl."""
    db_path = meta.root_dir / "conversation_summaries.db"
    chunks: List[RagChunk] = []

    if db_path.exists():
        con, tmp_dir = _safe_open_ro_sqlite(db_path)
        try:
            rows = con.execute(
                """
                SELECT chunk_index, chunk_first_step, chunk_last_step, user_body, agent_body
                FROM conversations_fts
                WHERE conversation_id = ? AND chunk_index >= 0
                ORDER BY chunk_index ASC
                """,
                (meta.conversation_id,),
            ).fetchall()
            for r_idx, (cidx, first_s, last_s, ubody, abody) in enumerate(rows):
                parts = []
                ub = (ubody or "").strip()
                ab = (abody or "").strip()
                if ub:
                    parts.append(f"User:\n{ub}")
                if ab:
                    parts.append(f"Assistant:\n{ab}")
                combined = "\n\n".join(parts).strip()
                if len(combined) < 10:
                    continue
                for j, (heading, body) in enumerate(
                    split_text_structured(
                        combined,
                        target_chars=cfg.chunk_target_chars,
                        overlap_chars=cfg.chunk_overlap_chars,
                        min_chars=cfg.chunk_min_chars,
                    )
                ):
                    ref = f"legacy steps {first_s}-{last_s}"
                    if heading:
                        ref = f"{ref} ({heading[:45]})"
                    chunks.append(
                        _make_chunk(
                            meta=meta,
                            source_type="legacy_fts",
                            source_ref=ref,
                            step_start=int(first_s or 0),
                            step_end=int(last_s or 0),
                            created_at=meta.last_modified_time,
                            body_text=body,
                            seq_idx=r_idx * 1000 + j,
                        )
                    )
        except sqlite3.OperationalError:
            pass
        finally:
            con.close()
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    # Also ingest overview.txt if present
    if meta.brain_dir is not None:
        ov = meta.brain_dir / ".system_generated" / "logs" / "overview.txt"
        if ov.is_file() and ov.stat().st_size <= cfg.max_artifact_bytes:
            txt = ov.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                for j, (heading, body) in enumerate(
                    split_text_structured(
                        txt,
                        target_chars=cfg.chunk_target_chars,
                        overlap_chars=cfg.chunk_overlap_chars,
                        min_chars=cfg.chunk_min_chars,
                    )
                ):
                    ref = f"overview.txt#{heading[:45]}" if heading else "overview.txt"
                    chunks.append(
                        _make_chunk(
                            meta=meta,
                            source_type="legacy_fts",
                            source_ref=ref,
                            step_start=0,
                            step_end=0,
                            created_at=meta.last_modified_time,
                            body_text=body,
                            seq_idx=900000 + j,
                        )
                    )
    return chunks


def _extract_file_chunks(
    meta: ConversationMeta,
    files: Sequence[Path],
    source_type: str,
    cfg: RagConfig,
) -> List[RagChunk]:
    chunks: List[RagChunk] = []
    for f_idx, p in enumerate(files):
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if len(raw) < 20:
            continue
        rel = str(p.relative_to(meta.brain_dir)) if meta.brain_dir else p.name
        try:
            import datetime as _dt

            f_ts = _dt.datetime.fromtimestamp(p.stat().st_mtime, tz=_dt.timezone.utc).isoformat()
        except OSError:
            f_ts = meta.last_modified_time

        for j, (heading, body) in enumerate(
            split_text_structured(
                raw,
                target_chars=cfg.chunk_target_chars,
                overlap_chars=cfg.chunk_overlap_chars,
                min_chars=cfg.chunk_min_chars,
            )
        ):
            ref = f"{rel}#{heading[:45]}" if heading else rel
            chunks.append(
                _make_chunk(
                    meta=meta,
                    source_type=source_type,
                    source_ref=ref,
                    step_start=0,
                    step_end=0,
                    created_at=f_ts,
                    body_text=body,
                    seq_idx=f_idx * 1000 + j,
                )
            )
    return chunks


def extract_conversation_chunks(meta: ConversationMeta, cfg: RagConfig) -> List[RagChunk]:
    """Extract all chunks for a single conversation (transcript or legacy FTS + artifacts + scratch)."""
    chunks: List[RagChunk] = []
    if meta.has_transcript:
        chunks.extend(_extract_transcript_chunks(meta, cfg))
    else:
        chunks.extend(_extract_legacy_fts_chunks(meta, cfg))

    chunks.extend(_extract_file_chunks(meta, _list_artifact_files(meta.brain_dir, cfg), "artifact", cfg))
    chunks.extend(_extract_file_chunks(meta, _list_scratch_files(meta.brain_dir, cfg), "scratch", cfg))

    # Guarantee every conversation has at least 1 metadata chunk so even tiny conversations are discoverable
    if not chunks and (meta.title or meta.preview):
        body = f"Title: {meta.title}\nPreview: {meta.preview}\nWorkspace: {meta.workspace_uris}".strip()
        chunks.append(
            _make_chunk(
                meta=meta,
                source_type="legacy_fts",
                source_ref="metadata",
                step_start=0,
                step_end=meta.step_count,
                created_at=meta.last_modified_time,
                body_text=body,
                seq_idx=0,
            )
        )
    return chunks
