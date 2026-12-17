"""Classic and agentic answers, whole or streamed as server-sent events."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
import json
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from ...models import RAGResponse, RetrievalFilter
from ...models.history import recent_history
from ..auth import Principal
from ..dependencies import (
    LimitsDep,
    Services,
    ServicesDep,
    SettingsDep,
    caller_scope,
    require,
)
from ..errors import ApiError, pipeline_error, session_busy, session_not_found
from ..limits import GenerationLimits, Overloaded, Slot
from ..schemas import GenerateRequest, GenerateResponse
from ..sessions import SessionBusyError, SessionStore
from ..settings import ServerSettings

logger = logging.getLogger("raglight.server")

router = APIRouter(prefix="/v1/generate", tags=["generation"])

KEEPALIVE = ": keepalive\n\n"


@router.post("", response_model=GenerateResponse)
async def generate(
    body: GenerateRequest,
    services: ServicesDep,
    settings: SettingsDep,
    limits: LimitsDep,
    principal: Principal = require("query"),
) -> dict[str, Any]:
    """Answer one question with classic RAG or the agent."""

    pipeline, scope, question = _prepare(settings, services, principal, body)
    max_turns = settings.sessions.max_history_turns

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


@router.post(
    "/stream",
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
    settings: SettingsDep,
    limits: LimitsDep,
    principal: Principal = require("query"),
) -> StreamingResponse:
    """Stream an answer as server-sent events.

    Errors found before streaming starts (authentication, validation, an
    unknown or busy session, overload) are plain JSON responses.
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
        max_turns=settings.sessions.max_history_turns,
        limits=limits,
    )
    await anext(events)  # Takes the slot and the session's turn lock, or raises.
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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


@asynccontextmanager
async def _session_turn(
    sessions: SessionStore, principal: Principal, session_id: str
) -> AsyncGenerator[None, None]:
    """Hold the session's turn lock, mapping its failures to HTTP errors."""

    turn = sessions.turn(principal.name, session_id)
    try:
        await turn.__aenter__()
    except KeyError as error:
        raise session_not_found() from error
    except SessionBusyError as error:
        raise session_busy() from error
    try:
        yield
    except BaseException as error:
        await turn.__aexit__(type(error), error, error.__traceback__)
        raise
    await turn.__aexit__(None, None, None)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _sources(documents: Any) -> dict[str, Any]:
    return {
        "sources": [
            {"page_content": doc.page_content, "metadata": dict(doc.metadata)}
            for doc in documents
        ]
    }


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
                raise session_not_found()
            turn = services.sessions.turn(principal.name, session_id)
            try:
                await turn.__aenter__()
            except KeyError as error:
                turn = None
                raise session_not_found() from error
            except SessionBusyError as error:
                turn = None
                raise session_busy() from error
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
