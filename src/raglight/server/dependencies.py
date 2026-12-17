"""What every route needs: services, settings, limits, and the caller."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Annotated, Any

from fastapi import Depends, Request

from ..models import And, Eq, In, RetrievalFilter
from .auth import Authenticator, Principal
from .errors import ApiError
from .limits import GenerationLimits
from .sessions import SessionStore
from .settings import ServerSettings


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


def services_of(request: Request) -> Services:
    return request.app.state.services


def settings_of(request: Request) -> ServerSettings:
    return request.app.state.settings


def limits_of(request: Request) -> GenerationLimits:
    return request.app.state.limits


ServicesDep = Annotated[Services, Depends(services_of)]
SettingsDep = Annotated[ServerSettings, Depends(settings_of)]
LimitsDep = Annotated[GenerationLimits, Depends(limits_of)]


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
