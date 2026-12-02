# Cross-Conversation Memory (`conversation-rag` + `gbrain`)

You have a unified two-tier persistent memory engine inside a single SQLite database (`rag.sqlite`, `0 MB` GPU VRAM), exposed via the `conversation-rag` MCP server:

- **Above the Line (`gbrain`):** Compiled living truth per `(entity, key)` (current architectures, verified benchmarks, repo paths, decisions, preferences, pitfalls), typed entity graph links, write-time secret-leak scanning, and append-only Below-the-Line `fact_history` for superseded/forgotten entries.
- **Below the Line (Hybrid RAG):** Past agent conversations (turns, action breadcrumbs, compaction checkpoints, markdown artifacts, scratch scripts), indexed via CPU ONNX `all-MiniLM-L6-v2` + SQLite FTS5 BM25 + RRF and kept fresh automatically.

### Operating Rules
1. **Recall proactively before guessing:**
   - Use `gbrain_context_pack(query=..., token_budget=600)` for a compact, conflict-free **Above-the-Line current truth + Below-the-Line evidence** pack (`~20 ms`, `0 MB` VRAM).
   - Use `gbrain_entity(name=...)` to inspect a compiled entity card + history, and `gbrain_neighbors(name=..., depth=2)` to traverse related projects/services.
   - Use `rag_search(query=...)` for ranked excerpts, file paths, commands, or error strings, and `rag_ask(question=...)` when a local OpenAI-compatible LLM synthesizer is configured.
2. **Keep `gbrain` living truth clean & secret-free:**
   - Call `gbrain_remember(entity, key, content, category, provenance, trust_tier)` when establishing durable decisions, verified benchmarks, repo paths, or recurring pitfalls.
   - Never store raw passwords, API keys, or private keys — store pointers only (the write-time secret guard blocks credential literals automatically).
   - Call `gbrain_forget(entity, key, reason)` when retiring outdated approaches instead of leaving stale facts active.
3. **Cite clickable links:** Reference past conversations as `[Conversation Title](conversation://<conversation-id>)`.
