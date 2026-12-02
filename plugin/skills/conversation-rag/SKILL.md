---
name: conversation-rag
description: Search, traverse, curate, and synthesize project memory using unified gbrain Living Memory (Above-the-Line entity cards, versioned facts, secret guard, multi-hop graph links, token-budgeted context_pack) + Hybrid RAG (Below-the-Line CPU ONNX MiniLM + SQLite FTS5 BM25 + RRF).
---

# Unified Agent Memory (`gbrain` + Cross-Conversation Hybrid RAG)

Single WAL SQLite file (`rag.sqlite`), zero external database daemons, `0 MB` GPU VRAM.

## Quick Tool Guide

| Goal | Tool | VRAM |
|---|---|---|
| Compact conflict-free memory block for current task | `gbrain_context_pack(query="...", token_budget=600)` | `0 MB` |
| Inspect one living entity card + links + history (or list all) | `gbrain_entity(name="...")` | `0 MB` |
| Multi-hop graph neighborhood traversal (1–3 hops) | `gbrain_neighbors(name="...", depth=2)` | `0 MB` |
| Record / supersede a living truth (secret-guarded) | `gbrain_remember(entity=..., key=..., content=...)` | `0 MB` |
| Soft-retire an outdated fact (keeps history) | `gbrain_forget(entity=..., key=..., reason=...)` | `0 MB` |
| Connect two entities in the graph | `gbrain_link(source_entity=..., relationship=..., target_entity=...)` | `0 MB` |
| Raw hybrid search across past sessions & artifacts | `rag_search(query="...", mode="hybrid")` | `0 MB` |
| Synthesized Q&A via configured OpenAI-compatible LLM | `rag_ask(question="...")` | Local/API |
| Drill into a specific session's steps or artifact | `rag_conversation(conversation_id="...", section="...")` | `0 MB` |

## CLI Power Commands

```bash
conv-rag entity                         # List living entity cards
conv-rag neighbors orbital-cache        # Multi-hop SQLite neighborhood
conv-rag pack "WAL checkpoint pitfall"  # Token-budgeted Above + Below pack
conv-rag export ./canon                 # Git-diffable JSONL snapshot
conv-rag validate ./canon               # Schema + secret-leak gate
conv-rag import ./canon                 # Validated idempotent import
conv-rag reembed                        # Delta-only re-embed after model swap
conv-rag ui --port 8321                 # Optional read-only localhost graph UI
```
