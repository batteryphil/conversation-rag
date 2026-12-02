"""Optional RAG answer synthesis backed by any OpenAI-compatible LLM endpoint.

Works out of the box with local servers (PRIME-Quant, Ollama, llama.cpp, vLLM,
LM Studio) or remote OpenAI-compatible APIs via ``CONV_RAG_LLM_URL``,
``CONV_RAG_LLM_MODEL``, and optional ``CONV_RAG_LLM_API_KEY``.

Uses only Python stdlib (``urllib.request``) so there are zero extra runtime
dependencies. If the LLM endpoint is offline or busy, gracefully falls back to
returning structured retrieved excerpts.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from conv_rag.config import RagConfig
from conv_rag.ingest import short_date
from conv_rag.store import SearchHit

_SYSTEM_PROMPT = """You are a precise research and engineering memory assistant answering questions strictly from retrieved living memory facts and excerpts of the user's past sessions.

Rules:
1. Base your answer ONLY on the retrieved living facts and excerpts below. Never fabricate metrics, file paths, commits, or decisions not present in the context.
2. Cite sources inline using [F1], [F2] for living facts and [S1], [S2] for session excerpts.
3. Preserve exact technical details when present: file paths, repo/model names, benchmark numbers, commands, and dates.
4. Keep the answer concise, well-structured (bullets or short paragraphs), and directly answer the user's question.
5. If the context only partially answers the question, answer what is supported and briefly state what is missing."""


def _auth_headers(cfg: RagConfig, *, json_body: bool = False) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    if json_body:
        headers["Content-Type"] = "application/json"
    if cfg.local_llm_api_key:
        headers["Authorization"] = f"Bearer {cfg.local_llm_api_key}"
    return headers


def check_local_llm(cfg: RagConfig, timeout: float = 2.0) -> Dict[str, Any]:
    """Probe ``{cfg.local_llm_url}/health`` (or ``/v1/models``) without triggering weight loads."""
    t0 = time.perf_counter()
    last_exc: Optional[Exception] = None
    for suffix in ("/health", "/v1/models"):
        url = f"{cfg.local_llm_url}{suffix}"
        try:
            req = urllib.request.Request(url, headers=_auth_headers(cfg), method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                try:
                    health = json.loads(raw)
                except Exception:
                    health = {"raw": raw[:300]}
                return {
                    "available": True,
                    "url": cfg.local_llm_url,
                    "model": cfg.local_llm_model,
                    "latency_ms": latency_ms,
                    "health": health,
                }
        except Exception as exc:
            last_exc = exc
            continue
    return {
        "available": False,
        "url": cfg.local_llm_url,
        "model": cfg.local_llm_model,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "error": f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unreachable",
    }


def format_context_block(hits: Sequence[SearchHit], max_context_chars: int = 24000) -> str:
    """Format retrieved SearchHits into numbered citation blocks within a char budget."""
    parts: List[str] = []
    used = 0
    for i, h in enumerate(hits, start=1):
        date = short_date(h.created_at)
        header = (
            f"[S{i}] Conversation: {h.title} | ID: {h.conversation_id[:8]} | "
            f"Date: {date} | Type: {h.source_type} | Ref: {h.source_ref}\n"
        )
        body = h.body_text.strip()
        block = f"{header}{body}\n"
        if used + len(block) > max_context_chars:
            remaining = max_context_chars - used - len(header) - 20
            if remaining < 120:
                break
            block = f"{header}{body[:remaining].rstrip()} ...\n"
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def _build_sources(hits: Sequence[SearchHit]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    for i, h in enumerate(hits, start=1):
        sources.append(
            {
                "index": i,
                "conversation_id": h.conversation_id,
                "title": h.title,
                "link": f"conversation://{h.conversation_id}",
                "date": short_date(h.created_at),
                "source_type": h.source_type,
                "ref": h.source_ref,
                "score": round(h.score, 6),
            }
        )
    return sources


def _fallback_answer(question: str, hits: Sequence[SearchHit]) -> str:
    lines = [
        f"Local LLM synthesis unavailable; returning top retrieved excerpts for: **{question}**\n"
    ]
    for i, h in enumerate(hits[:8], start=1):
        excerpt = h.body_text.strip()
        if len(excerpt) > 650:
            excerpt = excerpt[:650].rstrip() + " ..."
        lines.append(
            f"### [S{i}] [{h.title}](conversation://{h.conversation_id}) "
            f"({short_date(h.created_at)} | {h.source_type} | {h.source_ref})\n{excerpt}\n"
        )
    return "\n".join(lines)


def synthesize_answer(
    question: str,
    hits: Sequence[SearchHit],
    cfg: RagConfig,
    reasoning_effort: str = "low",
    max_output_tokens: int = 768,
    max_context_chars: int = 24000,
    timeout: float = 90.0,
    gbrain_facts: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Synthesize a cited answer via the configured OpenAI-compatible endpoint, with graceful fallback."""
    fact_list = list(gbrain_facts or [])
    if not hits and not fact_list:
        return {
            "mode": "no_hits",
            "answer": f"No matching conversation excerpts or living memory facts found for: {question!r}",
            "model": cfg.local_llm_model,
            "sources": [],
            "tokens_saved_est": 0,
            "elapsed_sec": 0.0,
        }

    sources = _build_sources(hits)
    above_block = ""
    if fact_list:
        f_lines = [
            f"[F{i}] ({f.display_name}.{f.key} | {f.category} | {f.updated_at[:10]} | {f.trust_tier}): {f.content}"
            for i, f in enumerate(fact_list[:8], start=1)
        ]
        above_block = (
            "Above-the-Line Living Memory (CURRENT VERIFIED TRUTH — supersedes older conflicting excerpts):\n"
            + "\n".join(f_lines)
            + "\n\n"
        )
    context_block = format_context_block(hits, max_context_chars=max(2000, max_context_chars - len(above_block)))

    payload: Dict[str, Any] = {
        "model": cfg.local_llm_model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"{above_block}"
                    f"Below-the-Line Retrieved Excerpts from Past Conversations:\n\n{context_block}\n\n"
                    f"Answer the question concisely with inline [F#] / [S#] citations:"
                ),
            },
        ],
        "max_tokens": int(max_output_tokens),
        "temperature": 0.1,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    url = f"{cfg.local_llm_url}/v1/chat/completions"
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=_auth_headers(cfg, json_body=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        elapsed = time.perf_counter() - t0
        choices = data.get("choices") or []
        answer = ""
        if choices:
            msg = choices[0].get("message") or {}
            answer = str(msg.get("content") or "").strip()
        if not answer:
            raise ValueError("Empty content returned by local LLM")

        usage = data.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or (len(context_block) // 4))
        comp_toks = int(usage.get("completion_tokens") or (len(answer) // 4))
        tokens_saved_est = max(0, prompt_toks - comp_toks)
        return {
            "mode": "local_llm",
            "answer": answer,
            "model": str(data.get("model") or cfg.local_llm_model),
            "sources": sources,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "tokens_saved_est": tokens_saved_est,
            "elapsed_sec": round(elapsed, 2),
        }
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        return {
            "mode": "retrieval_fallback",
            "answer": _fallback_answer(question, hits),
            "model": cfg.local_llm_model,
            "sources": sources,
            "tokens_saved_est": 0,
            "elapsed_sec": round(elapsed, 2),
            "warning": f"HTTP {exc.code} from {url}: {detail or exc.reason}",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "mode": "retrieval_fallback",
            "answer": _fallback_answer(question, hits),
            "model": cfg.local_llm_model,
            "sources": sources,
            "tokens_saved_est": 0,
            "elapsed_sec": round(elapsed, 2),
            "warning": f"{type(exc).__name__}: {exc}",
        }
