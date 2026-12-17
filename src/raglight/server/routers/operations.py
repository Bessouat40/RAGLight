"""Liveness and readiness probes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ..dependencies import LimitsDep, ServicesDep

router = APIRouter(tags=["operations"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness: the process is up."""

    return {"status": "ok"}


@router.get("/ready")
async def ready(services: ServicesDep, limits: LimitsDep) -> JSONResponse:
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
                "max": limits.settings.max_concurrent_generations,
            },
        },
    )
