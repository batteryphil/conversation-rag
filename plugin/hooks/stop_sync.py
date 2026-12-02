#!/usr/bin/env python3
"""Portable non-blocking Stop hook for incremental cross-conversation RAG sync.

Spawns a detached, flock-guarded CPU incremental sync for the active conversation
and returns {"decision": "allow"} in <20 ms so the agent loop is never delayed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List


def _resolve_sync_cmd(conv_id: str) -> List[str]:
    env_py = os.environ.get("CONV_RAG_PYTHON", "").strip()
    if env_py and os.path.isfile(env_py):
        cmd = [env_py, "-m", "conv_rag.cli", "sync", "--non-blocking", "--quiet"]
    else:
        exe = shutil.which("conv-rag")
        if exe:
            cmd = [exe, "sync", "--non-blocking", "--quiet"]
        else:
            repo_cli = Path(__file__).resolve().parent.parent.parent / "conv_rag" / "cli.py"
            if repo_cli.is_file():
                cmd = [sys.executable, str(repo_cli), "sync", "--non-blocking", "--quiet"]
            else:
                cmd = [sys.executable, "-m", "conv_rag.cli", "sync", "--non-blocking", "--quiet"]
    if conv_id:
        cmd.extend(["--conversation-id", conv_id])
    return cmd


def main() -> None:
    if os.environ.get("CONV_RAG_DISABLE_HOOK") == "1":
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
        return

    conv_id = ""
    try:
        raw = sys.stdin.read()
        if raw.strip():
            payload = json.loads(raw)
            conv_id = str(payload.get("conversationId") or "").strip()
    except Exception:
        pass

    try:
        cmd = _resolve_sync_cmd(conv_id)
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TOKENIZERS_PARALLELISM"] = "false"
        with open(os.devnull, "rb") as devnull_in, open(os.devnull, "wb") as devnull_out:
            subprocess.Popen(
                cmd,
                stdin=devnull_in,
                stdout=devnull_out,
                stderr=devnull_out,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
    except Exception:
        pass

    sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
