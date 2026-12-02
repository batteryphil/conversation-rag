#!/usr/bin/env python3
"""Portable fast (<15ms, 0 MB VRAM) PreInvocation hook for automatic gbrain living-truth recall.

Runs ONLY on invocationNum == 1 of a turn. Reads the latest USER_INPUT prompt from transcriptPath
and active workspace basename, queries Above-the-Line living facts in rag.sqlite via pure stdlib
sqlite3 FTS5 + entity slug matching (no ONNX/PyTorch import overhead), and injects a compact
ephemeralMessage when relevant facts match. Returns {} cleanly when unrelated.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

DB_PATH = Path(
    os.environ.get(
        "CONV_RAG_DATA_DIR",
        os.path.expanduser("~/.gemini/antigravity/plugin_data/conversation-rag"),
    )
) / "rag.sqlite"

_HOME_NAME = Path.home().name.lower()
_IGNORED_DIR_NAMES = {"", "scratch", "home", "users", "workspace", "projects", _HOME_NAME}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "what", "when", "where",
    "which", "will", "would", "could", "should", "about", "into", "your", "just", "make",
    "sure", "lets", "let", "please", "need", "want", "build", "fix", "all", "use", "using",
    "help", "can", "you", "our", "are", "how", "why", "now", "here", "there", "them",
    "they", "then", "than", "also", "more", "some", "very", "like", "good", "best", "done",
}


def _extract_latest_user_prompt(transcript_path: str) -> str:
    if not transcript_path or not os.path.isfile(transcript_path):
        return ""
    try:
        sz = os.path.getsize(transcript_path)
        with open(transcript_path, "rb") as f:
            if sz > 49152:
                f.seek(sz - 49152)
                f.readline()
            tail = f.read().decode("utf-8", errors="ignore")
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("type") == "USER_INPUT" and obj.get("content"):
                return str(obj["content"]).strip()[:600]
    except Exception:
        pass
    return ""


def _tokenize(text: str) -> List[str]:
    raw = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", text.lower())
    seen: List[str] = []
    for tok in raw:
        if tok in STOPWORDS or tok.isdigit():
            continue
        if tok not in seen:
            seen.append(tok)
    return seen[:12]


def _query_gbrain(prompt_text: str, workspace_paths: List[str]) -> str:
    if not DB_PATH.is_file():
        return ""

    ws_slugs = [
        Path(wp).name.lower().replace("_", "-")
        for wp in (workspace_paths or [])
        if wp and Path(wp).name.lower() not in _IGNORED_DIR_NAMES
    ]
    terms = _tokenize(prompt_text)
    if not terms and not ws_slugs:
        return ""

    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=0.5)
    con.row_factory = sqlite3.Row
    try:
        entities = con.execute(
            "SELECT entity, display_name, summary FROM gbrain_entities WHERE status = 'active'"
        ).fetchall()

        matched_entities: List[Tuple[str, str, str]] = []
        prompt_low = prompt_text.lower()
        for e in entities:
            slug = str(e["entity"]).lower()
            dname = str(e["display_name"]).lower()
            slug_space = slug.replace("-", " ")
            if (
                slug in ws_slugs
                or any(slug in ws or ws in slug for ws in ws_slugs if len(ws) >= 4)
                or re.search(rf"\b{re.escape(slug)}\b", prompt_low)
                or re.search(rf"\b{re.escape(slug_space)}\b", prompt_low)
                or (len(dname) >= 4 and re.search(rf"\b{re.escape(dname)}\b", prompt_low))
            ):
                matched_entities.append((e["entity"], e["display_name"], e["summary"]))

        lines: List[str] = []
        used_chars = 0
        max_chars = 1400
        seen_fact_ids = set()

        for ent, dname, summary in matched_entities[:2]:
            if summary and used_chars + len(summary) + 20 < max_chars:
                hdr = f"**{dname}**: {summary}"
                lines.append(hdr)
                used_chars += len(hdr) + 1
            frows = con.execute(
                """
                SELECT id, key, category, content, updated_at
                FROM gbrain_facts
                WHERE entity = ? AND is_active = 1
                ORDER BY updated_at DESC
                LIMIT 5
                """,
                (ent,),
            ).fetchall()
            for r in frows:
                line = f"- [{dname}.{r['key']}] ({r['category']}, {str(r['updated_at'])[:10]}): {r['content']}"
                if used_chars + len(line) + 1 <= max_chars:
                    lines.append(line)
                    used_chars += len(line) + 1
                    seen_fact_ids.add(r["id"])

        if terms and (matched_entities or len(terms) >= 2) and len(lines) < 5 and used_chars < max_chars - 160:
            fts_q = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in terms[:8])
            if fts_q:
                try:
                    frows = con.execute(
                        """
                        SELECT f.id, e.display_name, f.key, f.category, f.content, f.updated_at, bm25(gbrain_facts_fts) AS score
                        FROM gbrain_facts_fts
                        JOIN gbrain_facts f ON f.id = gbrain_facts_fts.rowid
                        JOIN gbrain_entities e ON e.entity = f.entity
                        WHERE gbrain_facts_fts MATCH ? AND f.is_active = 1 AND e.status = 'active'
                        ORDER BY score ASC
                        LIMIT 4
                        """,
                        (fts_q,),
                    ).fetchall()
                    for r in frows:
                        if r["id"] in seen_fact_ids:
                            continue
                        if float(r["score"]) > -2.6 and not matched_entities:
                            continue
                        line = f"- [{r['display_name']}.{r['key']}] ({r['category']}, {str(r['updated_at'])[:10]}): {r['content']}"
                        if used_chars + len(line) + 1 <= max_chars:
                            lines.append(line)
                            used_chars += len(line) + 1
                            seen_fact_ids.add(r["id"])
                except sqlite3.OperationalError:
                    pass

        if not lines:
            return ""
        return (
            "[gbrain Living Truth — Auto-Recalled at 0 MB VRAM]\n"
            + "\n".join(lines)
            + "\n(Use `gbrain_context_pack` / `rag_ask` for deeper history or `gbrain_remember` to update living facts.)"
        )
    finally:
        con.close()


def main() -> None:
    if os.environ.get("CONV_RAG_DISABLE_GBRAIN_HOOK") == "1":
        sys.stdout.write("{}\n")
        return
    try:
        raw = sys.stdin.read()
        payload: Dict[str, Any] = json.loads(raw) if raw.strip() else {}
        inv_num = int(payload.get("invocationNum", 0) or 0)
        if inv_num != 1:
            sys.stdout.write("{}\n")
            return
        prompt_text = _extract_latest_user_prompt(str(payload.get("transcriptPath") or ""))
        ws_paths = payload.get("workspacePaths") or []
        msg = _query_gbrain(prompt_text, ws_paths if isinstance(ws_paths, list) else [])
        out = {"injectSteps": [{"ephemeralMessage": msg}]} if msg else {}
        sys.stdout.write(json.dumps(out) + "\n")
    except Exception:
        sys.stdout.write("{}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
