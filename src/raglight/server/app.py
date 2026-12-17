"""HTTP delivery of RAGLight pipelines.

This layer only translates: it authenticates the caller, derives the
retrieval scope from that caller, loads and stores session history, calls
the public pipeline API, and maps errors to stable JSON responses. RAG
behavior stays in the pipelines.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
import inspect
import json
import logging
import re
from time import perf_counter
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from ..agentic.errors import AgenticExecutionError, AgentStepLimitError
from ..models import And, Eq, In, RAGResponse, RetrievalFilter
from ..models.history import recent_history
from .auth import Authenticator, Principal
from .limits import GenerationLimits, GenerationTimeout, Overloaded, Slot
from .sessions import SessionBusyError, SessionStore
from .settings import ServerSettings

logger = logging.getLogger("raglight.server")

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
Scalar = StrictStr | StrictInt | StrictFloat | StrictBool


@dataclass
class Services:
    """The components a running server uses; injected in tests."""

    classic: Any
    agentic: Any | None
    vector_store: Any
    sessions: SessionStore
    authenticator: Authenticator
    documents: Any | None = None

    async def close(self) -> None:
        if self.documents is not None:
            await self.documents.close()
        await self.sessions.close()


class ApiError(Exception):
    """An error with a stable code, rendered as ``{"error": {...}}``."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
        **details: Any,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}
        self.details = details


# ----------------------------------------------------------------------
# Request and response bodies


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: StrictStr = Field(min_length=1)
    content: StrictStr


class GenerateRequest(BaseModel):
    """Ask one question, optionally inside a session or with history."""

    model_config = ConfigDict(extra="forbid")

    question: StrictStr = Field(min_length=1)
    mode: Literal["classic", "agentic"] = "classic"
    session_id: StrictStr | None = None
    history: list[Message] | None = Field(
        default=None,
        description="Earlier turns, for callers that keep history themselves. "
        "Not allowed together with session_id.",
    )
    filter: dict[StrictStr, Scalar | list[Scalar]] | None = Field(
        default=None,
        description="Metadata values that retrieved chunks must match. It only "
        "narrows the caller's own scope.",
    )

    @model_validator(mode="after")
    def _history_or_session(self) -> GenerateRequest:
        if self.history is not None and self.session_id is not None:
            raise ValueError("send either history or session_id, not both")
        if not self.question.strip():
            raise ValueError("question must not be blank")
        return self


class Source(BaseModel):
    page_content: str
    metadata: dict[str, Any]


class GenerateResponse(BaseModel):
    answer: str
    sources: list[Source]
    events: list[dict[str, Any]]
    timings: dict[str, float]
    metadata: dict[str, Any]
    trace_id: str
    session_id: str | None = None


class SessionCreated(BaseModel):
    session_id: str


class SessionHistory(BaseModel):
    session_id: str
    messages: list[Message]


# ----------------------------------------------------------------------
# Application


def create_app(
    settings: ServerSettings,
    *,
    services: Services | None = None,
    build: Callable[[ServerSettings], Services] | None = None,
) -> Any:
    """Return the ASGI application.

    ``services`` are used as given (tests); otherwise ``build`` (by default
    :func:`raglight.server.services.build_services`) creates them at
    start-up and they are closed at shutdown.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        if services is not None:
            app.state.services = services
            yield
            return
        builder = build
        if builder is None:
            from .services import build_services

            builder = build_services
        app.state.services = await asyncio.to_thread(builder, settings)
        try:
            yield
        finally:
            await app.state.services.close()

    app = FastAPI(
        title="RAGLight",
        summary="Classic and agentic retrieval-augmented generation over HTTP.",
        version=_version(),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.limits = GenerationLimits(settings.limits)
    _install_error_handling(app)
    if settings.http.cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.http.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["x-request-id"],
        )
    _add_routes(app, settings)
    return app


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("raglight")
    except PackageNotFoundError:  # pragma: no cover - source checkouts
        return "4"


def _error_response(
    request: Request, status: int, code: str, message: str, **details: Any
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
                **details,
            }
        },
        headers={"x-request-id": request_id} if request_id else None,
    )


def _install_error_handling(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID.fullmatch(incoming) else uuid4().hex
        request.state.request_id = request_id
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "unhandled error while serving %s %s (request_id=%s)",
                request.method,
                request.url.path,
                request_id,
                extra={"request_id": request_id},
            )
            response = _error_response(
                request,
                500,
                "internal_error",
                "The server failed to process the request. Report the request_id "
                "to the operator.",
            )
        response.headers["x-request-id"] = request_id
        principal = getattr(request.state, "principal", None)
        logger.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((perf_counter() - started) * 1000, 1),
                "caller": principal.name if principal is not None else None,
            },
        )
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError) -> JSONResponse:
        response = _error_response(
            request, error.status, error.code, error.message, **error.details
        )
        response.headers.update(error.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        problems = [
            {
                "location": ".".join(str(part) for part in item.get("loc", ())),
                "message": item.get("msg", "invalid value"),
            }
            for item in error.errors()
        ]
        return _error_response(
            request,
            422,
            "invalid_request",
            "The request body or parameters are invalid.",
            problems=problems,
        )


def require(role: str) -> Any:
    """Dependency returning the authenticated caller if it holds ``role``."""

    async def dependency(request: Request) -> Principal:
        services: Services = request.app.state.services
        principal = services.authenticator.authenticate(request.headers)
        if inspect.isawaitable(principal):
            principal = await principal
        if principal is None:
            raise ApiError(
                401,
                "unauthenticated",
                "Send a valid API key as 'Authorization: Bearer <key>' or "
                "'X-API-Key: <key>'.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not principal.can(role):
            raise ApiError(403, "forbidden", f"This API key lacks the {role} role.")
        request.state.principal = principal
        return principal

    return Depends(dependency)


def caller_scope(
    principal: Principal, narrowing: dict[str, Any] | None
) -> RetrievalFilter | None:
    """AND the caller's scope with request-supplied metadata values."""

    terms: list[RetrievalFilter] = []
    base = principal.retrieval_filter()
    if isinstance(base, And):
        terms.extend(base.filters)
    elif base is not None:
        terms.append(base)
    try:
        for name, value in sorted((narrowing or {}).items()):
            terms.append(
                In(name, value) if isinstance(value, list) else Eq(name, value)
            )
    except (TypeError, ValueError) as error:
        raise ApiError(422, "invalid_request", f"invalid filter: {error}") from error
    if not terms:
        return None
    return terms[0] if len(terms) == 1 else And(*terms)


def pipeline_error(error: BaseException) -> ApiError | None:
    """Translate a generation failure into its HTTP error, if it has one."""

    if isinstance(error, ApiError):
        return error
    if isinstance(error, Overloaded):
        return ApiError(
            503,
            "overloaded",
            "The server is answering as many questions as it allows. Retry shortly.",
            headers={"Retry-After": "1"},
        )
    if isinstance(error, GenerationTimeout):
        return ApiError(
            504,
            "generation_timeout",
            "The answer took longer than the server allows.",
            stage=error.stage,
        )
    if isinstance(error, AgentStepLimitError):
        return ApiError(
            422,
            "agent_step_limit",
            "The agent did not reach an answer within its step budget. Rephrase "
            "the question or raise agent.max_steps.",
            trace_id=error.trace_id,
        )
    if isinstance(error, AgenticExecutionError):
        return ApiError(
            502, "agent_failed", "The agent failed to answer.", trace_id=error.trace_id
        )
    if isinstance(error, (ConnectionError, TimeoutError)):
        logger.warning("provider unavailable: %s", error)
        return ApiError(
            503,
            "upstream_unavailable",
            "A model or storage provider is unreachable. Retry later.",
            headers={"Retry-After": "5"},
        )
    return None


async def run_pipeline(
    limits: GenerationLimits,
    pipeline: Any,
    question: str,
    *,
    history: list[dict[str, str]],
    retrieval_filter: RetrievalFilter | None,
) -> RAGResponse:
    try:
        slot = limits.acquire()
        return await limits.run(
            slot,
            pipeline.agenerate(
                question, history=history, retrieval_filter=retrieval_filter
            ),
        )
    except Exception as error:
        mapped = pipeline_error(error)
        if mapped is None:
            raise
        raise mapped from error


def services_of(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(services_of)]


def _add_routes(app: FastAPI, settings: ServerSettings) -> None:
    max_turns = settings.sessions.max_history_turns
    limits: GenerationLimits = app.state.limits

    @app.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        """Liveness: the process is up."""

        return {"status": "ok"}

    @app.get("/ready", tags=["operations"])
    async def ready(services: ServicesDep) -> JSONResponse:
        """Readiness: the vector store and the session store answer."""

        checks: dict[str, str] = {}
        try:
            await services.sessions.ping()
            checks["sessions"] = "ok"
        except Exception:  # noqa: BLE001 - reported, not raised
            checks["sessions"] = "unavailable"
        get_documents = getattr(services.vector_store, "get_documents", None)
        try:
            if get_documents is not None:
                await asyncio.to_thread(get_documents, limit=1)
            checks["vector_store"] = "ok"
        except Exception:  # noqa: BLE001 - reported, not raised
            checks["vector_store"] = "unavailable"
        healthy = all(value == "ok" for value in checks.values())
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={
                "status": "ready" if healthy else "unavailable",
                "checks": checks,
                "generations": {
                    "active": limits.active,
                    "max": settings.limits.max_concurrent_generations,
                },
            },
        )

    @app.post("/v1/generate", response_model=GenerateResponse, tags=["generation"])
    async def generate(
        body: GenerateRequest,
        services: ServicesDep,
        principal: Principal = require("query"),
    ) -> dict[str, Any]:
        """Answer one question with classic RAG or the agent."""

        pipeline, scope, question = _prepare(settings, services, principal, body)

        if body.session_id is None:
            history = [message.model_dump() for message in body.history or []]
            response = await run_pipeline(
                limits,
                pipeline,
                question,
                history=recent_history(history, max_turns),
                retrieval_filter=scope,
            )
            return {**response.to_dict(), "session_id": None}

        async with _session_turn(services.sessions, principal, body.session_id):
            stored = await services.sessions.history(principal.name, body.session_id)
            response = await run_pipeline(
                limits,
                pipeline,
                question,
                history=recent_history(stored or [], max_turns),
                retrieval_filter=scope,
            )
            await services.sessions.append(
                principal.name,
                body.session_id,
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": response.answer},
                ],
            )
        return {**response.to_dict(), "session_id": body.session_id}

    @app.post(
        "/v1/generate/stream",
        tags=["generation"],
        response_class=StreamingResponse,
        responses={
            200: {
                "content": {"text/event-stream": {}},
                "description": "Server-sent events: sources, delta (repeated), "
                "then done, or error if generation fails midway.",
            }
        },
    )
    async def generate_stream(
        body: GenerateRequest,
        request: Request,
        services: ServicesDep,
        principal: Principal = require("query"),
    ) -> StreamingResponse:
        """Stream an answer as server-sent events.

        Errors found before streaming starts (authentication, validation, an
        unknown or busy session) are plain JSON responses.
        """

        pipeline, scope, question = _prepare(settings, services, principal, body)
        events = _stream_events(
            services,
            principal,
            body,
            pipeline,
            scope,
            question,
            request_id=request.state.request_id,
            max_turns=max_turns,
            limits=limits,
        )
        await events.__anext__()  # Takes the session's turn lock, or raises.
        return StreamingResponse(
            events,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/documents", status_code=202, tags=["documents"])
    async def upload_documents(
        services: ServicesDep,
        files: list[UploadFile] = File(..., description="Files to ingest."),
        principal: Principal = require("ingest"),
    ) -> JSONResponse:
        """Store files for the caller's scope and ingest them in the background.

        Returns the job to poll at ``/v1/jobs/{id}``. A file with the same name
        replaces the earlier one.
        """

        from .documents import InvalidFileName, Upload, UploadTooLarge

        documents = _documents(services)
        try:
            job = await documents.upload(
                principal,
                [Upload(file.filename or "", file.read) for file in files],
            )
        except InvalidFileName as error:
            raise ApiError(422, "invalid_file_name", str(error)) from error
        except UploadTooLarge as error:
            raise ApiError(413, "upload_too_large", str(error)) from error
        return JSONResponse(
            status_code=202,
            content=_job_view(job),
            headers={"Location": f"/v1/jobs/{job.id}"},
        )

    @app.get("/v1/jobs/{job_id}", tags=["documents"])
    async def get_job(
        job_id: str, services: ServicesDep, principal: Principal = require("ingest")
    ) -> dict[str, Any]:
        """Report an ingestion job: queued, running, succeeded, or failed."""

        job = await _documents(services).job(principal, job_id)
        if job is None:
            raise ApiError(404, "job_not_found", "No such job for this API key.")
        return _job_view(job)

    @app.get("/v1/documents", tags=["documents"])
    async def list_documents(
        services: ServicesDep, principal: Principal = require("ingest")
    ) -> dict[str, Any]:
        """List the files uploaded for the caller's scope."""

        return {"documents": _documents(services).list(principal)}

    @app.delete("/v1/documents/{name}", status_code=204, tags=["documents"])
    async def delete_document(
        name: str, services: ServicesDep, principal: Principal = require("ingest")
    ) -> Response:
        """Delete an uploaded file and its chunks from the caller's scope."""

        from .documents import InvalidFileName

        try:
            deleted = await _documents(services).delete(principal, name)
        except InvalidFileName as error:
            raise ApiError(422, "invalid_file_name", str(error)) from error
        except (ConnectionError, TimeoutError) as error:
            mapped = pipeline_error(error)
            assert mapped is not None
            raise mapped from error
        if deleted is None:
            raise ApiError(
                404, "document_not_found", "No such document for this API key."
            )
        return Response(status_code=204)

    @app.post("/v1/admin/sync", status_code=202, tags=["documents"])
    async def sync_folders(
        services: ServicesDep, principal: Principal = require("admin")
    ) -> JSONResponse:
        """Ingest ingestion.sync_folders, pruning files deleted from them."""

        from .documents import NothingToSync

        try:
            job = await _documents(services).sync(principal)
        except NothingToSync as error:
            raise ApiError(400, "nothing_to_sync", str(error)) from error
        return JSONResponse(
            status_code=202,
            content=_job_view(job),
            headers={"Location": f"/v1/jobs/{job.id}"},
        )

    @app.post(
        "/v1/sessions",
        status_code=201,
        response_model=SessionCreated,
        tags=["sessions"],
    )
    async def create_session(
        services: ServicesDep, principal: Principal = require("query")
    ) -> dict[str, str]:
        """Start a conversation kept by the server."""

        return {"session_id": await services.sessions.create(principal.name)}

    @app.get(
        "/v1/sessions/{session_id}", response_model=SessionHistory, tags=["sessions"]
    )
    async def get_session(
        session_id: str,
        services: ServicesDep,
        principal: Principal = require("query"),
    ) -> dict[str, Any]:
        """Return every message of a session."""

        messages = await services.sessions.history(principal.name, session_id)
        if messages is None:
            raise _session_not_found()
        return {"session_id": session_id, "messages": messages}

    @app.delete("/v1/sessions/{session_id}", status_code=204, tags=["sessions"])
    async def delete_session(
        session_id: str,
        services: ServicesDep,
        principal: Principal = require("query"),
    ) -> Response:
        """Forget a session."""

        if not await services.sessions.delete(principal.name, session_id):
            raise _session_not_found()
        return Response(status_code=204)


def _prepare(
    settings: ServerSettings,
    services: Services,
    principal: Principal,
    body: GenerateRequest,
) -> tuple[Any, RetrievalFilter | None, str]:
    if len(body.question) > settings.http.max_question_chars:
        raise ApiError(
            422,
            "invalid_request",
            f"question is longer than {settings.http.max_question_chars} characters",
        )
    pipeline = services.classic if body.mode == "classic" else services.agentic
    if pipeline is None:
        raise ApiError(400, "agent_disabled", "The agent is disabled on this server.")
    return pipeline, caller_scope(principal, body.filter), body.question.strip()


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _sources(documents: Any) -> dict[str, Any]:
    return {
        "sources": [
            {"page_content": doc.page_content, "metadata": dict(doc.metadata)}
            for doc in documents
        ]
    }


KEEPALIVE = ": keepalive\n\n"


async def _stream_events(
    services: Services,
    principal: Principal,
    body: GenerateRequest,
    pipeline: Any,
    scope: RetrievalFilter | None,
    question: str,
    *,
    request_id: str,
    max_turns: int | None,
    limits: GenerationLimits,
) -> AsyncIterator[str]:
    """Yield server-sent events.

    The first, empty item means the generation slot and the session's turn
    lock are held: errors before it are plain HTTP errors.
    """

    try:
        slot: Slot | None = limits.acquire()
    except Overloaded as error:
        overloaded = pipeline_error(error)
        assert overloaded is not None
        raise overloaded from error
    session_id = body.session_id
    turn = None
    history = [message.model_dump() for message in body.history or []]
    try:
        if session_id is not None:
            stored = await services.sessions.history(principal.name, session_id)
            if stored is None:
                raise _session_not_found()
            turn = services.sessions.turn(principal.name, session_id)
            try:
                await turn.__aenter__()
            except KeyError as error:
                turn = None
                raise _session_not_found() from error
            except SessionBusyError as error:
                turn = None
                raise _session_busy() from error
            history = await services.sessions.history(principal.name, session_id) or []
        yield ""
        recent = recent_history(history, max_turns)
        try:
            if body.mode == "classic":
                found: list[Any] = []
                sent: list[str] = []
                sources_sent = False
                assert slot is not None
                owned, slot = slot, None  # The stream releases it from now on.
                async with aclosing(
                    limits.stream(
                        owned,
                        pipeline.astream(
                            question,
                            history=recent,
                            retrieval_filter=scope,
                            on_sources=found.append,
                        ),
                    )
                ) as chunks:
                    async for chunk in chunks:
                        if chunk is None:
                            # Retrieval is done but the model is still silent:
                            # show the sources now.
                            if found and not sources_sent:
                                yield _sse("sources", _sources(found[0]))
                                sources_sent = True
                            yield KEEPALIVE
                            continue
                        if not sources_sent:
                            yield _sse("sources", _sources(found[0] if found else []))
                            sources_sent = True
                        sent.append(chunk)
                        yield _sse("delta", {"text": chunk})
                if not sources_sent:
                    yield _sse("sources", _sources(found[0] if found else []))
                answer = "".join(sent)
                done: dict[str, Any] = {"answer": answer, "session_id": session_id}
            else:
                assert slot is not None
                owned, slot = slot, None  # The task releases it when it ends.
                task = limits.track(
                    owned,
                    pipeline.agenerate(
                        question, history=recent, retrieval_filter=scope
                    ),
                )
                response: RAGResponse | None = None
                async with aclosing(
                    limits.stream(
                        None,
                        _result_of(task),
                        first_item_timeout=limits.settings.generation_timeout_seconds,
                    )
                ) as results:
                    async for result in results:
                        if result is None:
                            yield KEEPALIVE
                        else:
                            response = result
                assert response is not None
                answer = response.answer
                yield _sse("sources", _sources(response.sources))
                yield _sse("delta", {"text": answer})
                done = {
                    "answer": answer,
                    "session_id": session_id,
                    "trace_id": response.trace_id,
                    "metadata": dict(response.metadata),
                }
        except Exception as error:
            mapped = pipeline_error(error)
            if mapped is None:
                logger.exception(
                    "unhandled error while streaming (request_id=%s)",
                    request_id,
                    extra={"request_id": request_id},
                )
                mapped = ApiError(
                    500,
                    "internal_error",
                    "The server failed while streaming. Report the request_id "
                    "to the operator.",
                )
            yield _sse(
                "error",
                {
                    "code": mapped.code,
                    "message": mapped.message,
                    "request_id": request_id,
                    **mapped.details,
                },
            )
            return
        if session_id is not None:
            await services.sessions.append(
                principal.name,
                session_id,
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
            )
        yield _sse("done", done)
    finally:
        if slot is not None:
            slot.release()
        if turn is not None:
            await turn.__aexit__(None, None, None)


async def _result_of(task: asyncio.Future[RAGResponse]) -> AsyncIterator[RAGResponse]:
    """Yield the result of a tracked task without cancelling it when closed."""

    yield await asyncio.shield(task)


def _documents(services: Services) -> Any:
    if services.documents is None:
        raise ApiError(
            503,
            "ingestion_unavailable",
            "Document ingestion is not configured on this server.",
        )
    return services.documents


def _job_view(job: Any) -> dict[str, Any]:
    return dict(job.to_dict())


def _session_busy() -> ApiError:
    return ApiError(
        409,
        "session_busy",
        "Another turn of this session is still running; wait for it to finish.",
    )


def _session_not_found() -> ApiError:
    return ApiError(
        404,
        "session_not_found",
        "No such session for this API key; it may have expired.",
    )


@asynccontextmanager
async def _session_turn(
    sessions: SessionStore, principal: Principal, session_id: str
) -> AsyncGenerator[None, None]:
    """Hold the session's turn lock, mapping its failures to HTTP errors."""

    turn = sessions.turn(principal.name, session_id)
    try:
        await turn.__aenter__()
    except KeyError as error:
        raise _session_not_found() from error
    except SessionBusyError as error:
        raise _session_busy() from error
    try:
        yield
    except BaseException as error:
        await turn.__aexit__(type(error), error, error.__traceback__)
        raise
    await turn.__aexit__(None, None, None)
