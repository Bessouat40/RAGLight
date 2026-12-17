"""Stable JSON errors, request ids, and access logs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import logging
import re
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..agentic.errors import AgenticExecutionError, AgentStepLimitError
from .limits import GenerationTimeout, Overloaded

logger = logging.getLogger("raglight.server")

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")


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


def pipeline_error(error: BaseException) -> ApiError | None:
    """Translate a generation or storage failure into its HTTP error, if any."""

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


def session_not_found() -> ApiError:
    return ApiError(
        404,
        "session_not_found",
        "No such session for this API key; it may have expired.",
    )


def session_busy() -> ApiError:
    return ApiError(
        409,
        "session_busy",
        "Another turn of this session is still running; wait for it to finish.",
    )


def error_response(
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


def install_error_handling(app: FastAPI) -> None:
    """Give every request an id and a log line, and every error one shape."""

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
            response = error_response(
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
        response = error_response(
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
        return error_response(
            request,
            422,
            "invalid_request",
            "The request body or parameters are invalid.",
            problems=problems,
        )
