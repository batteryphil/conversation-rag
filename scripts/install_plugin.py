#!/usr/bin/env python3
"""Install the portable conversation-rag MCP plugin & hooks for Antigravity,
or print ready-to-paste stdio MCP config JSON for Claude Code / Cursor / generic clients.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def _build_mcp_config(python_exe: str, data_dir: str | None = None) -> dict:
    env = {
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
        "TOKENIZERS_PARALLELISM": "false",
        "CONV_RAG_ONNX_THREADS": "8",
    }
    if data_dir:
        env["CONV_RAG_DATA_DIR"] = data_dir
    return {
        "mcpServers": {
            "conversation-rag": {
                "command": python_exe,
                "args": ["-m", "conv_rag.mcp_server"],
                "env": env,
            }
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Install conversation-rag MCP plugin / print MCP config")
    parser.add_argument(
        "--target",
        default=str(Path.home() / ".gemini" / "config" / "plugins" / "conversation-rag"),
        help="Target Antigravity plugin directory",
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable with conversation-rag installed")
    parser.add_argument("--data-dir", default=None, help="Optional CONV_RAG_DATA_DIR override")
    parser.add_argument("--print-mcp-json", action="store_true", help="Only print portable mcpServers JSON snippet")
    args = parser.parse_args()

    cfg = _build_mcp_config(str(Path(args.python).resolve()), data_dir=args.data_dir)
    if args.print_mcp_json:
        print(json.dumps(cfg, indent=2))
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    src_plugin = repo_root / "plugin"
    dst = Path(args.target).expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    for rel in (
        "plugin.json",
        "hooks.json",
        "hooks/pre_invocation_gbrain.py",
        "hooks/stop_sync.py",
        "rules/AGENTS.md",
        "skills/conversation-rag/SKILL.md",
    ):
        src_file = src_plugin / rel
        dst_file = dst / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

    (dst / "mcp_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Installed conversation-rag plugin to: {dst}")
    print(f"Configured MCP Python executable:    {cfg['mcpServers']['conversation-rag']['command']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
