# 0007: Ship a deployable HTTP server as an optional delivery layer

- Status: accepted
- Date: 2026-12-17

## Context

v4 removed the v3 REST API, CLI, and UI. Teams adopting RAGLight still want a
backend they can deploy without writing one: authenticated, multi-tenant,
horizontally scalable, observable, with document upload. Any such server must
not pull web dependencies into the core install, must not move RAG behavior
out of the pipelines, and must keep authorization out of the browser's hands.

## Decision

`raglight.server` is a FastAPI delivery layer, installed with the `server`
extra (`server-redis` for Redis) and started with `raglight serve`.

- It only translates: it calls the public `RAGPipeline` and `AgenticPipeline`
  API (`agenerate`, `astream`, `ingest`, `delete`) and adds nothing to them
  except `stream(on_sources=...)` and `FolderSource(metadata=...)`, which are
  useful outside the server too.
- Settings are one declarative file with environment interpolation and
  overrides. Components are built through the integration registries, so a
  third-party integration registered there is servable without code changes.
- The caller's identity and scope come from the server (hashed API keys or a
  pluggable authenticator), never from the request. The scope is a retrieval
  filter ANDed with any request filter, and the metadata stamped on uploaded
  chunks.
- Conversation state stays outside the pipelines (ADR 0004): the server keeps
  sessions per caller in a pluggable store (memory, Redis), commits only
  completed turns, and serializes turns per session with a lock.
- Ingestion runs in background jobs in the accepting process, with job state
  in the same store so any replica can report it.
- Core, pipeline, and agentic packages must not import `raglight.server`;
  importing the settings, auth, sessions, and CLI modules does not import
  FastAPI.

## Consequences

- `pip install raglight[server]` gives a working backend; the base wheel is
  unchanged.
- Multi-worker or multi-replica deployments need Redis, a vector store
  server, semantic search, and a data directory shared by every replica. The
  settings loader refuses several workers with memory sessions or with the
  per-process `bm25` and `hybrid` indexes. Sharing lexical indexes (native
  sparse vectors or distributed invalidation) and object storage for uploads
  are left for later.
- Jobs are not durable: a job running when its process stops is lost. A
  queue-backed runner can replace the in-process one behind `DocumentService`
  later without changing the HTTP contract.
- The HTTP contract (paths, bodies, error codes, SSE events) is public API
  and follows semantic versioning.

## Alternatives considered

- **Keep the server out of the repository.** Simpler release, but users
  would each write the same authentication, scoping, and session code, which
  is where security mistakes happen.
- **A task queue (Celery, RQ, Arq) for ingestion.** Durable, but adds a
  worker deployment and a broker for a first version whose ingestion volume
  fits in-process jobs.
- **LangServe-style auto-generated endpoints.** Exposes pipeline internals and
  offers no scoping or session model.
