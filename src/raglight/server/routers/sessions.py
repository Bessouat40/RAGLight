"""Conversations kept by the server, per caller."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from ..auth import Principal
from ..dependencies import ServicesDep, require
from ..errors import session_not_found
from ..schemas import SessionCreated, SessionHistory

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])


@router.post("", status_code=201, response_model=SessionCreated)
async def create_session(
    services: ServicesDep, principal: Principal = require("query")
) -> dict[str, str]:
    """Start a conversation kept by the server."""

    return {"session_id": await services.sessions.create(principal.name)}


@router.get("/{session_id}", response_model=SessionHistory)
async def get_session(
    session_id: str,
    services: ServicesDep,
    principal: Principal = require("query"),
) -> dict[str, Any]:
    """Return every message of a session."""

    messages = await services.sessions.history(principal.name, session_id)
    if messages is None:
        raise session_not_found()
    return {"session_id": session_id, "messages": messages}


@router.delete("/{session_id}", status_code=204)
async def delete_session(
    session_id: str,
    services: ServicesDep,
    principal: Principal = require("query"),
) -> Response:
    """Forget a session."""

    if not await services.sessions.delete(principal.name, session_id):
        raise session_not_found()
    return Response(status_code=204)
