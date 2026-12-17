# Changelog

All notable changes to RAGLight are documented here. Versions follow
[Semantic Versioning](https://semver.org/).

## [4.0.0] - 2026-12-17

RAGLight 4 is a rewrite around a small, typed core. It is a breaking release:
there are no compatibility shims for v3. Follow the
[migration guide](https://github.com/Bessouat40/RAGLight/blob/main/docs/migration-v3-to-v4.md).

### Removed

- The v3 `Builder`, global `Settings`, `RAGConfig`/`VectorStoreConfig`,
  abstract base classes, and deep `raglight.rag.*` imports.
- The v3 CLI, REST API server, UI, and LangGraph-based agentic runtime. The
  new `raglight serve` replaces the CLI and API server.
- `GitHubSource` and adapter-level `ingest(...)` arguments.

### Added

- **One pipeline API.** `RAGPipeline` receives ready component instances
  (`llm`, `embeddings`, `vector_store`, optional `reranker` and `tracer`) and an
  immutable `PipelineConfig`. `from_config(...)` builds the same pipeline from
  serializable component names through explicit integration registries.
- **Structural contracts** in `raglight.contracts` (`LLM`, `EmbeddingModel`,
  `VectorStore`, `BrowsableVectorStore`, `IngestionVectorStore`, `Reranker`,
  `DocumentProcessor`, `Tracer`): custom components need no inheritance.
- **A lightweight core.** `pip install raglight` has no third-party runtime
  dependency; providers are extras (`openai`, `ollama`, `mistral`, `gemini`,
  `bedrock`, `huggingface`, `chroma`, `qdrant`, `documents`, `langfuse`,
  `agentic-mcp`) imported explicitly from `raglight.integrations.*`.
- **Structured responses.** `generate()` returns a `RAGResponse` with
  `answer`, `sources`, execution `events`, per-stage `timings`, `metadata`,
  and `trace_id`, all convertible with `to_dict()`.
- **Async entry points.** `RAGPipeline.agenerate`/`astream`,
  `ConversationSession.agenerate`/`astream`, `AgenticPipeline.agenerate`, and
  `AgenticSession.agenerate`.
- **Isolated sessions.** Pipelines are stateless; `create_session(...)` owns
  one conversation's history, commits only completed turns, and sends only
  the last `max_history_turns` turns (10 by default) to the LLM.
- **Provider-neutral scoped retrieval.** `Eq`, `In`, `And`, `Or`, and
  `MatchNone` filters, translated by Chroma and Qdrant in semantic, BM25, and
  hybrid modes, and preserved through query reformulation and reranking.
- **Directory ingestion.** `pipeline.ingest([FolderSource(...)])` with
  deterministic discovery and per-file failures, `replace_on` identities
  (insert, then delete the previous chunks), `skip_unchanged` content hashes,
  `prune=True` for files removed from a folder, and collision detection.
  Every chunk carries `source`, `chunk_index`, and `content_hash` metadata.
- **Document deletion.** `pipeline.delete(match=...)` and
  `IngestionVectorStore.delete_documents(...)`.
- **Agentic RAG.** `raglight.agentic.AgenticPipeline` runs a bounded loop
  (`max_steps`, 6 by default) with built-in `retrieve`,
  `describe_knowledge_base`, and `read_document` tools, custom `AgentTool`s,
  MCP tools, or a custom `Agent`. The caller's scope is enforced on every
  built-in tool. Citations are numbered across the whole run, and the default
  planner keeps a bounded working memory (`max_context_chars`, 24,000 by
  default): an action log plus each piece of evidence once.
- **Deployable HTTP server.** `raglight serve` (extras `server`,
  `server-redis`) exposes classic and agentic generation, server-sent-event
  streaming with sources, per-caller sessions (memory or Redis), and document
  upload with background ingestion jobs. API keys carry a metadata scope that
  is enforced on retrieval and stamped on uploaded chunks. Settings come from
  one YAML/TOML/JSON file with environment overrides; responses use stable
  error codes and request ids, with JSON logs. A Dockerfile and a compose
  stack (Ollama, Qdrant, Redis) are in `deploy/`. Generation deadlines
  (504 `generation_timeout`), SSE keepalives, and a per-worker concurrency
  cap (503 `overloaded`) bound slow or runaway answers. Uploads are moved into
  place only under their scope's ingestion lock, and deletions remove chunks
  before files so they can be retried. Lexical search modes require a single
  worker. See [`docs/server.md`](https://github.com/Bessouat40/RAGLight/blob/main/docs/server.md).
- `RAGPipeline.stream`/`astream(on_sources=...)` reports the retrieved
  sources before the first chunk, and `FolderSource(metadata=...)` stamps
  fixed values such as a tenant on every chunk of a folder.
- **Native Langfuse tracing** through the `Tracer` contract, and opt-in query
  reformulation for conversational retrieval.
- **Lazy BM25 indexes** that keep chunk metadata and rebuild once after a
  deletion instead of rescanning the store per file.
- An opt-in live-model smoke test, `make smoke-real-llm`.

### Changed

- **Dependencies are opt-in.** v3 installed every provider, the CLI, the API
  server, and the UI with `pip install raglight`; v4 installs none of them.
  Install the extras you use, for example
  `pip install "raglight[ollama,chroma,documents]"`.
- The `raglight` command now has one subcommand, `serve`; the v3 chat commands
  are gone.
- Custom vector stores implement `similarity_search(question, k=5, *,
  retrieval_filter=None)` and must apply or reject a non-`None` filter.
- Stores used for ingestion implement `get_documents`, `add_documents`,
  `replace_documents`, and `delete_documents`.

### Security

- Locked development and CI dependencies are upgraded to their fixed releases,
  and the `black` dev dependency requires 26.10.1 or later.
- `chromadb` 1.5.9, the latest release, has advisories against the Chroma HTTP
  server and its multi-tenant authorization. RAGLight does not run that server;
  if you run one yourself, upgrade it when a fixed release is available.

## [3.4.7] and earlier

See the [GitHub releases](https://github.com/Bessouat40/RAGLight/releases).
