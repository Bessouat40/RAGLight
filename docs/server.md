# Running the RAGLight server

`raglight serve` exposes classic and agentic RAG over HTTP: authenticated,
scoped per caller, with server-kept conversations, streaming, and document
upload. It is a thin delivery layer over the public `RAGPipeline` and
`AgenticPipeline` API. Interactive API docs are served at `/docs` and the
schema at `/openapi.json`.

```bash
pip install "raglight[server,ollama,qdrant,documents]"   # add server-redis for Redis
raglight serve --config raglight.yaml
```

## Quick start with Docker

`deploy/docker-compose.yml` runs the server with Ollama, Qdrant, and Redis,
configured by `deploy/raglight.yaml`:

```bash
export RAGLIGHT_ADMIN_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export RAGLIGHT_ACME_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
docker compose -f deploy/docker-compose.yml up --build -d
docker compose -f deploy/docker-compose.yml exec ollama ollama pull qwen3.5:4b
docker compose -f deploy/docker-compose.yml exec ollama ollama pull nomic-embed-text

curl -H "Authorization: Bearer $RAGLIGHT_ACME_KEY" -F files=@handbook.pdf \
  http://localhost:8000/v1/documents
curl -H "Authorization: Bearer $RAGLIGHT_ACME_KEY" -H "Content-Type: application/json" \
  -d '{"question": "What is the travel policy?"}' http://localhost:8000/v1/generate
```

The image runs as a non-root user, stores uploads in `/data`, and reads
`/config/raglight.yaml`. Build it with other integrations through
`--build-arg EXTRAS=server,openai,chroma,documents`.

## Settings

One YAML, TOML, or JSON file, given by `--config` or `$RAGLIGHT_CONFIG`.
`${VAR}` and `${VAR:-default}` read the environment, so secrets stay out of
the file. Any field can be overridden with `RAGLIGHT__SECTION__FIELD`, such
as `RAGLIGHT__HTTP__PORT=9000`; `--host`, `--port`, and `--workers` override
both. `raglight serve --check` validates the settings and exits. Unknown
fields are errors, reported with their location.

| Section | Fields (defaults) |
| --- | --- |
| `pipeline` | The `PipelineConfig` mapping: `llm`, `embeddings`, `vector_store`, optional `reranker`, each `{name, options}`; `top_k` (5); `reformulate_queries` (false). Required. |
| `agent` | `enabled` (true), `max_steps` (6), `max_context_chars` (24000). |
| `auth` | `api_keys` (list), `allow_anonymous` (false), `authenticator` (`"module:factory"`). |
| `sessions` | `backend` (`memory` or `redis`), `redis_url`, `ttl_seconds` (86400), `max_history_turns` (10), `max_sessions` (10000, memory only). |
| `ingestion` | `data_dir` (`raglight-data`), `max_upload_bytes` (50 MiB), `chunk_size`, `chunk_overlap`, `sync_folders` (none), `max_concurrent_jobs` (1). |
| `http` | `host` (127.0.0.1), `port` (8000), `workers` (1), `cors_origins` (none), `max_question_chars` (4000). |
| `tracing` | `langfuse` (false); the Langfuse SDK reads its usual `LANGFUSE_*` variables. |
| `limits` | `generation_timeout_seconds` (120), `first_token_timeout_seconds` (60), `stream_idle_timeout_seconds` (30), `keepalive_seconds` (15), `max_concurrent_generations` (8 per worker). See [Time and load limits](#time-and-load-limits). |

`deploy/raglight.yaml` is a complete example. Several `workers` require
`sessions.backend: redis`, because each process would otherwise keep its own
sessions and jobs.

## Authentication and scope

Each API key has a name, optional `scope`, and `roles`:

```yaml
auth:
  api_keys:
    - name: acme-app
      key: ${ACME_KEY}
      scope: {tenant: acme}
      roles: [query, ingest]     # default: [query]
    - name: operator
      key: ${OPS_KEY}
      roles: [admin]             # admin implies every role
```

Callers send `Authorization: Bearer <key>` or `X-API-Key: <key>`. Keys are
replaced by their SHA-256 digest when the settings load, and requests are
matched by digest, so raw keys are not kept in memory. Use long random keys.

The `scope` is enforced on every request: retrieval only returns chunks whose
metadata matches all its values, and uploaded documents receive those values
on every chunk. A request `filter` is combined with the scope using AND, so
it can narrow results but never widen them. A key without a scope sees every
chunk.

For JWT, OIDC, or a gateway header, point `auth.authenticator` at a factory
`module:function` that receives the settings and returns an object with
`authenticate(headers) -> Principal | None` (sync or async). Return
`Principal(name, scope, roles)` computed from verified claims, never from
values the client can choose.

A server without API keys, an authenticator, or `allow_anonymous: true`
refuses to start.

## Endpoints

| Method and path | Role | Purpose |
| --- | --- | --- |
| `GET /health` | none | Liveness. |
| `GET /ready` | none | Readiness: the vector store and session store answer (503 otherwise). |
| `POST /v1/generate` | query | Answer one question. |
| `POST /v1/generate/stream` | query | The same, as server-sent events. |
| `POST /v1/sessions` | query | Start a server-kept conversation. |
| `GET /v1/sessions/{id}` | query | Its messages. |
| `DELETE /v1/sessions/{id}` | query | Forget it. |
| `POST /v1/documents` | ingest | Upload files (multipart field `files`) and ingest them in a background job. |
| `GET /v1/documents` | ingest | List the caller's uploaded files. |
| `DELETE /v1/documents/{name}` | ingest | Delete a file and its chunks. |
| `GET /v1/jobs/{id}` | ingest | Ingestion job status and result. |
| `POST /v1/admin/sync` | admin | Ingest `ingestion.sync_folders`, pruning removed files. |

### Generation

```json
{
  "question": "When does Project Zephyr launch?",
  "mode": "classic",
  "session_id": null,
  "history": [{"role": "user", "content": "..."}],
  "filter": {"source": ["a.md", "b.md"], "lang": "en"}
}
```

`mode` is `classic` (default) or `agentic`. Send either `session_id` or
`history`, not both; history is cut to the last `max_history_turns` turns. A
`filter` maps metadata fields to one value or a list of accepted values.

The response is `RAGResponse.to_dict()` (`answer`, `sources`, `events`,
`timings`, `metadata`, `trace_id`) plus `session_id`.

### Streaming

`POST /v1/generate/stream` takes the same body and returns
`text/event-stream`:

```text
event: sources
data: {"sources": [{"page_content": "...", "metadata": {...}}]}

event: delta
data: {"text": "Project Zephyr launches"}

event: done
data: {"answer": "...", "session_id": "..."}
```

Sources arrive before the first token, as soon as retrieval ends; comments
(`: keepalive`) may appear between events and must be ignored. If generation fails midway, the stream
ends with `event: error` (`code`, `message`, `request_id`) instead of `done`.
Errors found before streaming starts are ordinary JSON responses. The agent
does not stream tokens: it sends its whole answer as one `delta`, and its
`done` event adds `trace_id` and `metadata`.

### Sessions

A session belongs to the key that created it; other keys get 404. A turn is
stored only when it completes, and one turn runs at a time per session
(409 `session_busy` otherwise, across replicas with Redis). Sessions expire
after `ttl_seconds` without use.

### Documents and jobs

Uploads are stored in `data_dir/uploads/<scope>/` and ingested with the
caller's scope stamped on every chunk. Re-uploading a file with the same name
replaces it; unchanged files are skipped and deleted files pruned. File names
must be plain names without folders that do not start with a dot.

`POST /v1/documents` answers 202 with the job and a `Location` header. Poll
`GET /v1/jobs/{id}` until `status` is `succeeded` (with the ingestion
`result`: counts, skipped files, per-file failures) or `failed` (with
`error`). Jobs run in the process that accepted them, at most
`max_concurrent_jobs` at a time, one per scope across replicas; a job running
when its process stops is lost and reported only if the store is reachable.
Jobs are visible to keys with the same scope and to admins.

Uploaded files wait in `data_dir/incoming/<job id>/` until their job holds
the scope's ingestion lock; only then are they moved into the scope's folder.
A running job therefore never sees its files change, and a file appears in
`GET /v1/documents` once its job starts.

`DELETE /v1/documents/{name}` deletes the file's chunks first, then the file.
If the vector store fails (503), the file stays and the call can be retried;
it also removes chunks left behind by a file that is already gone. It answers
404 only when there is neither a file nor a chunk.

## Time and load limits

Protection against slow or runaway generations works in layers; configure
all of them.

1. **Cap the model's output** in the LLM options. This is the only limit
   that stops the work itself. With Ollama:

   ```yaml
   llm:
     name: ollama
     options:
       model_name: qwen3.5:4b
       options: {num_predict: 1024, reasoning: false, client_kwargs: {timeout: 120}}
   ```

   The other built-in LLM adapters do not forward generation options, so
   cap their output on the provider side or register a custom LLM.
   Thinking models can reason for minutes before their first token: turn
   reasoning off or bound it.
2. **Server deadlines** (`limits`). A classic or agentic answer that takes
   longer than `generation_timeout_seconds` gets 504 `generation_timeout`
   with `stage: total`. A stream ends with an `error` event when the first
   token takes longer than `first_token_timeout_seconds` (`first_token`), when
   the model goes silent for `stream_idle_timeout_seconds` (`idle`), or at the
   total deadline. A turn that times out is not stored in its session.
3. **Concurrency cap.** Each worker runs at most `max_concurrent_generations`
   generations; more get 503 `overloaded` with `Retry-After: 1` at once
   instead of queuing. Model calls run in threads that cannot be killed, so a
   timed-out generation keeps its slot until the provider returns; that is
   why the output cap above matters. `GET /ready` reports
   `generations.active` and `generations.max`.
4. **Keepalives.** While the model is silent, the stream sends the sources as
   soon as retrieval ends, then an SSE comment (`: keepalive`) every
   `keepalive_seconds`, so proxies do not close idle connections.
5. **Stopping streams.** When a stream times out or its client disconnects,
   the server stops reading the model, and the worker closes the provider
   stream as soon as its next chunk arrives.
6. **Proxy timeouts** must exceed the server's: for example nginx
   `proxy_read_timeout 180s; proxy_buffering off;` for
   `/v1/generate/stream`, and a load balancer idle timeout above
   `keepalive_seconds`.

Generations are not retried by the server; clients may retry 503 responses
after `Retry-After`.

## Errors

Every error body has one shape, and every response carries `X-Request-ID`
(an incoming valid one is kept):

```json
{"error": {"code": "session_busy", "message": "...", "request_id": "..."}}
```

| Status | Code | Meaning |
| --- | --- | --- |
| 400 | `agent_disabled`, `nothing_to_sync` | The feature is off or has nothing to do. |
| 401 | `unauthenticated` | Missing or unknown key. |
| 403 | `forbidden` | The key lacks the role. |
| 404 | `session_not_found`, `job_not_found`, `document_not_found` | Not found for this key. |
| 409 | `session_busy` | Another turn of the session is running. |
| 413 | `upload_too_large` | A file exceeds `max_upload_bytes`. |
| 422 | `invalid_request`, `invalid_file_name` | Invalid body; `problems` lists each field. |
| 422 | `agent_step_limit` | The agent ran out of steps; includes `trace_id`. |
| 502 | `agent_failed` | The agent failed. |
| 503 | `upstream_unavailable`, `overloaded`, `ingestion_unavailable` | A provider is unreachable, every generation slot is busy (both with `Retry-After`), or ingestion is not configured. |
| 504 | `generation_timeout` | The answer missed a deadline; `stage` is `total`, `first_token`, or `idle`. |
| 500 | `internal_error` | Unexpected; details are only in the server log, under the same `request_id`. |

## Operations

- **Logs**: one JSON object per line on stderr, with `request_id`, `method`,
  `path`, `status`, `duration_ms`, and `caller` for each request. Use
  `--log-format text` and `--log-level debug` locally.
- **Probes**: `/health` for liveness, `/ready` for readiness.
- **Scaling**: several workers or replicas need:
  - Redis sessions (`sessions.backend: redis`), which also share jobs and
    ingestion locks;
  - a vector store server (Qdrant, Chroma server), not a local directory;
  - `search_type: semantic`. The `bm25` and `hybrid` modes keep their lexical
    index in each process, so after one worker ingests or deletes, the others
    would miss new documents or keep returning deleted ones. The server
    refuses to start with them and `http.workers > 1`; with several replicas
    of one worker each, you must choose `semantic` yourself;
  - one `ingestion.data_dir` that every replica sees, such as a shared
    (ReadWriteMany) volume. Uploads are files: a replica that does not see
    them cannot list, delete, or re-ingest them. Without a shared volume,
    send all `/v1/documents`, `/v1/jobs`, and `/v1/admin/sync` traffic to
    one replica. Object storage such as S3 is not supported yet.
- **Proxies**: uvicorn honors `X-Forwarded-*` headers. Put TLS and request
  size limits in the reverse proxy too: uploads are buffered before the size
  check.
- **Other ASGI servers**: `uvicorn raglight.server.asgi:create --factory` or
  `gunicorn -k uvicorn.workers.UvicornWorker 'raglight.server.asgi:create()'`
  read the same settings from `$RAGLIGHT_CONFIG` and `RAGLIGHT__*`.
- **Embedding the app**: `raglight.server.app.create_app(settings)` returns
  the FastAPI application to mount in your own service.
