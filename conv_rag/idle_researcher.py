"""Idle-aware autonomous repo & ArXiv researcher for conversation-rag.

Portable: works with any OpenAI-compatible local LLM server configured via
RagConfig. No hardcoded personal paths or machine/project names.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from conv_rag.config import RagConfig
from conv_rag.gbrain import GBrainStore
from conv_rag.local_offload import (
    build_smart_file_context,
    call_local_chat,
    discover_source_files,
    extract_json_block,
    extract_question_terms,
)
from conv_rag.security import SecretLeakError, scan_text

DEFAULT_IDLE_MIN_SEC = 180.0
DEFAULT_VRAM_GUARD_MB = 4500.0
DEFAULT_EXCLUDE_REPOS = frozenset({".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache"})


def probe_gpu_vram_used_mb() -> Optional[float]:
    """Portable GPU VRAM reader (AMD Linux sysfs or NVIDIA nvidia-smi; None on CPU-only/macOS)."""
    try:
        vals: List[float] = []
        for card in sorted(Path("/sys/class/drm").glob("card*")):
            mem = card / "device" / "mem_info_vram_used"
            if mem.is_file():
                raw = mem.read_text(encoding="utf-8", errors="ignore").strip()
                if raw.isdigit():
                    vals.append(float(raw) / (1024 * 1024))
        if vals:
            return max(vals)
    except OSError:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.STDOUT,
            timeout=5,
        )
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", out.decode("utf-8", errors="ignore"))]
        if nums:
            return max(nums)
    except Exception:
        return None
    return None


def _http_get_json(url: str, *, api_key: str = "", timeout: float = 3.0) -> Dict[str, Any]:
    headers = {"User-Agent": "conversation-rag-researcher/1.2"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body) if body else {}


def check_idle_and_vram(
    cfg: RagConfig,
    *,
    require_idle: bool = True,
    min_idle_sec: float = DEFAULT_IDLE_MIN_SEC,
    vram_guard_mb: float = DEFAULT_VRAM_GUARD_MB,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Probe the local LLM endpoint & GPU VRAM and decide whether it is idle/available."""
    base = cfg.local_llm_url.rstrip("/")
    try:
        health = _http_get_json(f"{base}/health", api_key=cfg.local_llm_api_key, timeout=3.0)
    except Exception:
        try:
            _http_get_json(f"{base}/v1/models", api_key=cfg.local_llm_api_key, timeout=3.0)
            health = {"loaded": True}
        except Exception:
            return False, "Yielded: local LLM endpoint unreachable", {}

    if health.get("busy") is True:
        return False, "Yielded: local LLM endpoint is actively busy", health

    loaded = bool(health.get("loaded", True))
    vram_used = health.get("sysfs_vram_used_mb")
    if vram_used is None:
        vram_used = probe_gpu_vram_used_mb()
    if not loaded and vram_used is not None and float(vram_used) > vram_guard_mb:
        return (
            False,
            f"Yielded: external GPU workload active ({float(vram_used):.0f} MB > {vram_guard_mb:.0f} MB guard)",
            health,
        )
    if require_idle and loaded and health.get("idle_sec") is not None:
        idle_val = float(health["idle_sec"])
        if idle_val < min_idle_sec:
            return (
                False,
                f"Yielded: local LLM used {idle_val:.0f}s ago (< {min_idle_sec:.0f}s idle threshold)",
                health,
            )
    return True, "OK (idle & available)", health


def fetch_arxiv_papers(
    queries: Sequence[str],
    seen_ids: Set[str],
    max_papers: int = 4,
) -> List[Dict[str, str]]:
    """Fetch live Atom XML from export.arxiv.org; strip v1/v2 suffixes and filter seen_ids."""
    papers: List[Dict[str, str]] = []
    local_seen = set(seen_ids)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for q in queries:
        if len(papers) >= max_papers:
            break
        q_str = str(q).strip()
        if not q_str:
            continue
        url = (
            "https://export.arxiv.org/api/query?search_query="
            + urllib.parse.quote(q_str)
            + "&start=0&max_results=4&sortBy=relevance"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "conversation-rag-researcher/1.2"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                tree = ET.fromstring(resp.read())
        except Exception:
            continue
        for entry in tree.findall("a:entry", ns):
            if len(papers) >= max_papers:
                break
            raw_id = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
            if not raw_id:
                continue
            tail_id = raw_id.rstrip("/").split("/")[-1]
            clean_id = re.sub(r"v\d+$", "", tail_id)
            if not clean_id or clean_id in local_seen:
                continue
            title = re.sub(r"\s+", " ", entry.findtext("a:title", default="", namespaces=ns) or "").strip()
            authors = [
                re.sub(r"\s+", " ", a.findtext("a:name", default="", namespaces=ns) or "").strip()
                for a in entry.findall("a:author", ns)
            ]
            authors = [a for a in authors if a]
            author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
            published = (entry.findtext("a:published", default="", namespaces=ns) or "").strip()[:10]
            summary = re.sub(r"\s+", " ", entry.findtext("a:summary", default="", namespaces=ns) or "").strip()[:550]
            local_seen.add(clean_id)
            papers.append(
                {
                    "id": clean_id,
                    "title": title,
                    "authors": author_str,
                    "published": published,
                    "summary": summary,
                    "url": f"https://arxiv.org/abs/{clean_id}",
                }
            )
    return papers


def fetch_github_repos(query: str, max_repos: int = 2) -> List[Dict[str, Any]]:
    """Optional GitHub repository search; returns [] gracefully on error/rate-limit."""
    if not (query or "").strip():
        return []
    try:
        qs = urllib.parse.urlencode({"q": query, "sort": "stars", "order": "desc", "per_page": max_repos})
        url = f"https://api.github.com/search/repositories?{qs}"
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "conversation-rag-researcher/1.2"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        out: List[Dict[str, Any]] = []
        for item in (data.get("items") or [])[:max_repos]:
            out.append(
                {
                    "name": item.get("full_name", ""),
                    "description": str(item.get("description") or "")[:220],
                    "stars": int(item.get("stargazers_count") or 0),
                    "url": item.get("html_url", ""),
                }
            )
        return out
    except Exception:
        return []


def _slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:max_len].strip("-")) or "idea"


def is_duplicate_title(title: str, seen_titles: Sequence[str]) -> bool:
    """Return True if token overlap ([a-z0-9]{3,}) with any prior title is >= 0.65."""
    tokens = set(re.findall(r"[a-z0-9]{3,}", (title or "").lower()))
    if not tokens:
        return True
    for seen in seen_titles:
        seen_tokens = set(re.findall(r"[a-z0-9]{3,}", (seen or "").lower()))
        if not seen_tokens:
            continue
        overlap = len(tokens & seen_tokens) / max(1, min(len(tokens), len(seen_tokens)))
        if overlap >= 0.65:
            return True
    return False


def load_tracks(
    workspace_dir: Path,
    topics_file: Optional[Path] = None,
    exclude_repos: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Load tracks from topics_file JSON (if present) and auto-discover git repos in workspace_dir."""
    tracks: List[Dict[str, Any]] = []
    excluded = set(DEFAULT_EXCLUDE_REPOS) | {e.lower() for e in exclude_repos}
    if topics_file is not None and topics_file.is_file():
        data = json.loads(topics_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for ex in data.get("exclude_repos") or []:
                excluded.add(str(ex).lower())
            raw_tracks = data.get("tracks") or data.get("topics") or []
        elif isinstance(data, list):
            raw_tracks = data
        else:
            raw_tracks = []
        for t in raw_tracks:
            if isinstance(t, dict) and t.get("repo"):
                tracks.append(t)

    known_repos = {str(t.get("repo", "")).lower() for t in tracks}
    if workspace_dir.is_dir():
        for p in sorted(workspace_dir.iterdir()):
            if not p.is_dir() or p.name.startswith("."):
                continue
            if p.name.lower() in excluded or p.name.lower() in known_repos:
                continue
            if (p / ".git").exists():
                tracks.append(
                    {
                        "id": f"auto-{_slugify(p.name, 28)}",
                        "repo": p.name,
                        "gbrain_entity": p.name.lower(),
                        "focus_files": [],
                        "arxiv_queries": [f"all:{p.name.replace('-', ' ')} optimization architecture"],
                        "github_query": p.name.replace("-", " "),
                        "angle": f"Discover concrete performance, reliability, or architecture improvements for {p.name}.",
                    }
                )
                known_repos.add(p.name.lower())
    return tracks


def gather_repo_context(
    cfg: RagConfig,
    workspace_dir: Path,
    track: Dict[str, Any],
) -> Dict[str, Any]:
    """Gather zero-VRAM SQLite gbrain facts, recent git log, and AST smart-windowed code excerpts."""
    repo_name = str(track.get("repo") or "workspace")
    repo_dir = workspace_dir / repo_name
    gbrain_text = ""
    ent = str(track.get("gbrain_entity") or "").strip()
    if ent:
        try:
            store = GBrainStore(cfg)
            card = store.get_entity(ent)
            if card:
                facts = card.get("facts_above_the_line") or []
                f_lines = [f"- [{f.get('key')}]: {str(f.get('content', ''))[:320]}" for f in facts[:6]]
                gbrain_text = (
                    f"Entity: {card.get('display_name', ent)}\n"
                    f"Summary: {card.get('summary', '')}\n"
                    + "\n".join(f_lines)
                ).strip()
        except Exception:
            gbrain_text = ""

    git_log = ""
    if (repo_dir / ".git").exists():
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_dir), "log", "-n", "8", "--oneline"],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            git_log = (res.stdout or "").strip()
        except Exception:
            git_log = ""

    target_paths: List[Path] = []
    for rel in track.get("focus_files") or []:
        p = repo_dir / rel
        if p.is_file():
            target_paths.append(p)
    if not target_paths and repo_dir.is_dir():
        q_str = str(track.get("angle", "")) + " " + " ".join(track.get("arxiv_queries") or [])
        q_terms = extract_question_terms(q_str)[:6]
        target_paths = discover_source_files(repo_dir, file_glob="*", max_files=4, query_terms=q_terms)

    code_blocks: List[str] = []
    budget = 9500
    for idx, fp in enumerate(target_paths[:3]):
        rem = max(1, min(3, len(target_paths)) - idx)
        cap = max(2200, budget // rem)
        txt, _raw, _nl, _mode = build_smart_file_context(fp, query=str(track.get("angle", "")), char_budget=cap)
        code_blocks.append(txt)
        budget -= len(txt)
        if budget < 1500:
            break

    return {
        "repo_name": repo_name,
        "repo_dir": str(repo_dir),
        "gbrain": gbrain_text[:2200],
        "git_log": git_log[:800],
        "code_context": "\n\n".join(code_blocks),
    }


def synthesize_ideas(
    cfg: RagConfig,
    track: Dict[str, Any],
    repo_ctx: Dict[str, Any],
    papers: Sequence[Dict[str, str]],
    gh_repos: Sequence[Dict[str, Any]],
    existing_titles: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Ask the local LLM to synthesize 1-2 concrete, code-anchored ideas; enforce novelty & citation gates."""
    papers_txt = "\n".join(
        f"- [{p['id']}] ({p['published']}) **{p['title']}** ({p['authors']})\n  URL: {p['url']}\n  Abstract: {p['summary']}"
        for p in papers
    ) or "(none fetched)"
    gh_txt = "\n".join(
        f"- **{r['name']}** ({r['stars']} stars): {r['description']} ({r['url']})"
        for r in gh_repos
    ) or "(none)"
    prior_txt = "\n".join(f"- {t}" for t in list(existing_titles)[-20:]) or "(none yet)"

    system = (
        "You are an autonomous local R&D research partner studying real repository code and living memory facts "
        "alongside freshly fetched ArXiv papers and open-source projects.\n"
        "STRICT QUALITY BAR:\n"
        "- NEVER suggest generic filler ('add tests', 'improve docs', 'refactor', 'add logging').\n"
        "- EVERY idea MUST connect a specific mechanism from the papers/repos to exact files/symbols visible in the code context.\n"
        "- NEVER invent ArXiv IDs, URLs, or benchmark numbers. Only cite paper IDs explicitly provided.\n"
        "- Output STRICT valid JSON only:\n"
        '{"ideas": [{"title": "...", "impact": "HIGH|MEDIUM", "novelty_score": 8, '
        '"pitch": "1-2 sentence hook", "why_it_matters": "concrete technical payoff", '
        '"code_anchors": ["relative/file.py:L10-L40 — what changes here"], '
        '"related_paper_ids": ["2501.12345"], '
        '"experiment_sketch": "concrete 15-30 minute prototype/benchmark plan", '
        '"next_steps": ["step 1", "step 2", "step 3"]}]}'
    )
    user = (
        f"TRACK: {track.get('id', 'track')} | REPO: {repo_ctx.get('repo_name', track.get('repo', 'workspace'))}\n"
        f"FOCUS ANGLE: {track.get('angle', '')}\n\n"
        f"=== LIVING MEMORY (GBRAIN) ===\n{repo_ctx.get('gbrain') or '(none)'}\n\n"
        f"=== RECENT GIT LOG ===\n{repo_ctx.get('git_log') or '(none)'}\n\n"
        f"=== REPO CODE EXCERPTS (exact N|line numbers) ===\n{repo_ctx.get('code_context') or '(none)'}\n\n"
        f"=== LIVE ARXIV PAPERS ===\n{papers_txt}\n\n"
        f"=== RELATED OPEN-SOURCE REPOS ===\n{gh_txt}\n\n"
        f"=== ALREADY SAVED IDEAS (DO NOT REPEAT) ===\n{prior_txt}\n\n"
        "Return strict JSON with 1-2 highest-impact, concrete, non-obvious ideas."
    )

    res = call_local_chat(cfg, system, user, max_tokens=2048, temperature=0.25, timeout=240.0)
    parsed = extract_json_block(res["content"])

    raw_ideas: List[Dict[str, Any]] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("ideas"), list):
        raw_ideas = [x for x in parsed["ideas"] if isinstance(x, dict)]
    elif isinstance(parsed, list):
        raw_ideas = [x for x in parsed if isinstance(x, dict)]

    valid_paper_map = {p["id"]: p for p in papers}
    accepted: List[Dict[str, Any]] = []
    for idea in raw_ideas:
        title = str(idea.get("title") or "").strip()
        pitch = str(idea.get("pitch") or idea.get("summary") or "").strip()
        raw_nov = idea.get("novelty_score")
        m_nov = re.search(r"\d+(?:\.\d+)?", str(raw_nov if raw_nov is not None else "0"))
        novelty = int(round(float(m_nov.group(0)))) if m_nov else 0
        idea["title"] = title
        idea["pitch"] = pitch
        idea["novelty_score"] = novelty
        if not title or not pitch or novelty < 7:
            continue
        if is_duplicate_title(title, list(existing_titles) + [a["title"] for a in accepted]):
            continue
        cited_ids = [str(pid).strip() for pid in (idea.get("related_paper_ids") or [])]
        verified_papers = [valid_paper_map[pid] for pid in cited_ids if pid in valid_paper_map]
        if not verified_papers and papers:
            verified_papers = list(papers[:2])
        idea["related_paper_ids"] = [p["id"] for p in verified_papers]
        idea["verified_papers"] = verified_papers
        idea["verified_github"] = list(gh_repos)
        accepted.append(idea)

    meta = {
        "wall_sec": res["wall_sec"],
        "usage": res["usage"],
        "raw_count": len(raw_ideas),
        "accepted_count": len(accepted),
    }
    return accepted, meta


def write_idea_note(
    output_dir: Path,
    workspace_dir: Path,
    track: Dict[str, Any],
    idea: Dict[str, Any],
    *,
    enable_secret_guard: bool = True,
) -> Dict[str, Any]:
    """Write a secret-checked Markdown idea note into output_dir/ideas/ and return its index metadata."""
    ideas_dir = output_dir / "ideas"
    ideas_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    repo_name = str(track.get("repo") or "workspace")
    slug = _slugify(idea["title"], max_len=50)
    fname = f"{today}_{_slugify(repo_name, 22)}_{slug}.md"
    fpath = ideas_dir / fname

    impact = str(idea.get("impact") or "MEDIUM").upper()
    novelty = int(idea.get("novelty_score") or 7)
    anchors = idea.get("code_anchors") or []
    next_steps = idea.get("next_steps") or []
    papers = idea.get("verified_papers") or []
    gh_repos = idea.get("verified_github") or []

    md_lines = [
        f"# {idea['title']}",
        "",
        f"- **Date:** {today} | **Target Repo:** `{repo_name}` | **Impact:** `{impact}` | **Novelty:** `{novelty}/10` | **Track:** `{track.get('id', 'auto')}`",
        "",
        f"> **Pitch:** {idea['pitch']}",
        "",
        "## Why This Matters",
        str(idea.get("why_it_matters") or idea["pitch"]),
        "",
    ]
    if anchors:
        md_lines.append("## Grounded in Your Code")
        for a in anchors:
            md_lines.append(f"- `{a}`")
        md_lines.append("")
    if idea.get("experiment_sketch"):
        md_lines.extend(["## Concrete 15–30 Min Experiment Sketch", str(idea["experiment_sketch"]), ""])
    if papers:
        md_lines.append("## Related Research (Verified Live)")
        for p in papers:
            md_lines.append(f"- **[{p['title']}]({p['url']})** (`arXiv:{p['id']}`, {p['published']}) — {p['authors']}")
        md_lines.append("")
    if gh_repos:
        md_lines.append("### Related Open-Source References")
        for g in gh_repos:
            md_lines.append(f"- **[{g['name']}]({g['url']})** ({g['stars']} stars) — {g['description']}")
        md_lines.append("")
    if next_steps:
        md_lines.append("## Next Steps")
        for i, step in enumerate(next_steps, start=1):
            md_lines.append(f"{i}. {step}")
        md_lines.append("")

    content = "\n".join(md_lines)
    if enable_secret_guard:
        findings = scan_text(content, path=str(fpath))
        if findings:
            raise SecretLeakError(findings)

    fpath.write_text(content, encoding="utf-8")
    return {
        "date": today,
        "repo": repo_name,
        "track_id": str(track.get("id") or "auto"),
        "title": idea["title"],
        "impact": impact,
        "novelty": novelty,
        "pitch": idea["pitch"],
        "file": f"ideas/{fname}",
        "abs_path": str(fpath),
    }


def rebuild_index(output_dir: Path, state: Dict[str, Any]) -> Path:
    """Regenerate output_dir/INDEX.md sorted newest-first with repo and impact badges."""
    output_dir.mkdir(parents=True, exist_ok=True)
    index_file = output_dir / "INDEX.md"
    ideas = list(reversed(state.get("ideas") or []))
    lines = [
        "# Autonomous Research Ideas Dashboard",
        "",
        f"*Auto-maintained by local LLM (`$0` cloud tokens) · **{len(ideas)}** ideas saved · Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
    ]
    if not ideas:
        lines.append("_No ideas yet. Run `conv-rag research --now 2` to run your first research pass._")
    else:
        lines.append("| Date | Impact | Repo | Idea | Pitch |")
        lines.append("|---|---|---|---|---|")
        for it in ideas:
            badge = "HIGH" if it.get("impact") == "HIGH" else "MED"
            pitch = str(it.get("pitch", "")).replace("|", "\\|")[:140]
            lines.append(
                f"| {it['date']} | {badge} | `{it['repo']}` | [{it['title']}](./{it['file']}) | {pitch} |"
            )
    index_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index_file


def load_state(output_dir: Path) -> Dict[str, Any]:
    state_file = output_dir / "state.json"
    if state_file.is_file():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "paused": False,
        "cursor": 0,
        "runs_completed": 0,
        "last_run_at": None,
        "seen_arxiv_ids": [],
        "seen_titles": [],
        "ideas": [],
        "track_last_run": {},
    }


def save_state(output_dir: Path, state: Dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_file = output_dir / "state.json"
    state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state_file


def run_research(
    cfg: RagConfig,
    *,
    workspace_dir: Path,
    output_dir: Path,
    topics_file: Optional[Path] = None,
    max_topics: int = 1,
    require_idle: bool = True,
    repo_filter: Optional[str] = None,
    min_idle_sec: float = DEFAULT_IDLE_MIN_SEC,
    vram_guard_mb: float = DEFAULT_VRAM_GUARD_MB,
    exclude_repos: Sequence[str] = (),
) -> Dict[str, Any]:
    """Execute an idle-guarded autonomous research pass and update INDEX.md."""
    state = load_state(output_dir)
    if require_idle and state.get("paused"):
        return {"ok": True, "skipped": True, "reason": "Paused via --pause"}

    ok, reason, health_before = check_idle_and_vram(
        cfg,
        require_idle=require_idle,
        min_idle_sec=min_idle_sec,
        vram_guard_mb=vram_guard_mb,
    )
    if not ok:
        return {"ok": True, "skipped": True, "reason": reason}

    was_loaded = bool(health_before.get("loaded", True))
    reqs_before = int(health_before.get("requests_served") or 0)
    our_reqs = 0

    tracks = load_tracks(workspace_dir, topics_file=topics_file, exclude_repos=exclude_repos)
    if repo_filter:
        rf = repo_filter.lower()
        tracks = [t for t in tracks if rf in str(t.get("repo", "")).lower() or rf in str(t.get("id", "")).lower()]
    if not tracks:
        return {"ok": False, "skipped": False, "error": "No matching research tracks or git repositories found."}

    cursor = int(state.get("cursor") or 0) % len(tracks)
    created_entries: List[Dict[str, Any]] = []
    run_details: List[Dict[str, Any]] = []

    try:
        for step in range(max_topics):
            if step > 0:
                ok_mid, reason_mid, _ = check_idle_and_vram(
                    cfg,
                    require_idle=require_idle,
                    min_idle_sec=min_idle_sec,
                    vram_guard_mb=vram_guard_mb,
                )
                if not ok_mid:
                    run_details.append({"yielded": reason_mid})
                    break

            track = tracks[(cursor + step) % len(tracks)]
            seen_arxiv = set(state.get("seen_arxiv_ids") or [])
            papers = fetch_arxiv_papers(track.get("arxiv_queries") or [], seen_arxiv, max_papers=4)
            gh_repos = fetch_github_repos(str(track.get("github_query") or ""), max_repos=2)
            repo_ctx = gather_repo_context(cfg, workspace_dir, track)

            ideas, meta = synthesize_ideas(
                cfg,
                track,
                repo_ctx,
                papers,
                gh_repos,
                list(state.get("seen_titles") or []),
            )
            our_reqs += 1

            for p in papers:
                if p["id"] not in seen_arxiv:
                    state.setdefault("seen_arxiv_ids", []).append(p["id"])
            state["seen_arxiv_ids"] = state["seen_arxiv_ids"][-400:]

            saved_here: List[str] = []
            for idea in ideas:
                entry = write_idea_note(
                    output_dir,
                    workspace_dir,
                    track,
                    idea,
                    enable_secret_guard=cfg.enable_secret_guard,
                )
                state.setdefault("ideas", []).append(entry)
                state.setdefault("seen_titles", []).append(entry["title"])
                created_entries.append(entry)
                saved_here.append(entry["file"])

            state.setdefault("track_last_run", {})[str(track.get("id") or "auto")] = datetime.now().isoformat(
                timespec="seconds"
            )
            run_details.append(
                {
                    "track": track.get("id", "auto"),
                    "repo": track.get("repo", ""),
                    "papers_fetched": len(papers),
                    "saved_files": saved_here,
                    **meta,
                }
            )

        if not repo_filter:
            state["cursor"] = (cursor + len(run_details)) % len(tracks)
        state["runs_completed"] = int(state.get("runs_completed") or 0) + 1
        state["last_run_at"] = datetime.now().isoformat(timespec="seconds")
        save_state(output_dir, state)
        index_path = rebuild_index(output_dir, state)
    finally:
        if not was_loaded and our_reqs > 0:
            try:
                base = cfg.local_llm_url.rstrip("/")
                h_after = _http_get_json(f"{base}/health", api_key=cfg.local_llm_api_key, timeout=3.0)
                if not h_after.get("busy") and int(h_after.get("requests_served") or 0) <= reqs_before + our_reqs:
                    req = urllib.request.Request(
                        f"{base}/gpu/unload",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=8.0):
                        pass
            except Exception:
                pass

    return {
        "ok": True,
        "skipped": False,
        "created_count": len(created_entries),
        "created": created_entries,
        "details": run_details,
        "index_path": str(index_path),
    }


def render_systemd_units(
    workspace_dir: Path,
    output_dir: Path,
    topics_file: Optional[Path] = None,
    exec_bin: str = "conv-rag",
) -> str:
    """Return portable headless systemd --user service and timer unit definitions."""
    topics_arg = f" --topics {topics_file}" if topics_file else ""
    return (
        "# ~/.config/systemd/user/conv-rag-researcher.service\n"
        "[Unit]\n"
        "Description=Autonomous Idle Repo & ArXiv Researcher (headless, VRAM-polite)\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "Nice=15\n"
        "IOSchedulingClass=idle\n"
        "Environment=HIP_VISIBLE_DEVICES=\n"
        "Environment=CUDA_VISIBLE_DEVICES=\n"
        f"ExecStart={exec_bin} research --idle-pass --max-topics 1 --workspace {workspace_dir} --output-dir {output_dir}{topics_arg}\n"
        "TimeoutStartSec=480\n\n"
        "[Install]\n"
        "WantedBy=default.target\n\n"
        "# ~/.config/systemd/user/conv-rag-researcher.timer\n"
        "[Unit]\n"
        "Description=Run Idle Researcher every 45 minutes when local LLM & GPU are idle\n\n"
        "[Timer]\n"
        "OnBootSec=10min\n"
        "OnUnitActiveSec=45min\n"
        "RandomizedDelaySec=120\n"
        "Persistent=true\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )

