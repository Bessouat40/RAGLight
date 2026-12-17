"""HTTP delivery of RAGLight pipelines.

This layer only translates: it authenticates the caller, derives the
retrieval scope from that caller, loads and stores session history, calls
the public pipeline API, and maps errors to stable JSON responses. RAG
behavior stays in the pipelines.

Routes live in :mod:`raglight.server.routers`, one module per area.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from .dependencies import Services
from .errors import ApiError, install_error_handling
from .limits import GenerationLimits
from .routers import documents, generation, operations, sessions
from .settings import ServerSettings

__all__ = ["ApiError", "Services", "create_app"]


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
    install_error_handling(app)
    if settings.http.cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.http.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["x-request-id"],
        )
    for module in (operations, generation, sessions, documents):
        app.include_router(module.router)
    return app


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("raglight")
    except PackageNotFoundError:  # pragma: no cover - source checkouts
        return "4"
