"""Who is calling, which documents they may see, and what they may do.

The server derives every retrieval scope from the authenticated principal.
A request may narrow its own scope, never widen it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import importlib
import json
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from ..models import And, Eq, RetrievalFilter
from .settings import ServerSettings

Scalar = str | int | float | bool


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated caller.

    ``scope`` lists metadata values every document this caller sees must
    have; uploads are stamped with the same values. ``roles`` grant
    ``query``, ``ingest``, or ``admin`` (which implies the other two).
    """

    name: str
    scope: Mapping[str, Scalar] = field(default_factory=dict)
    roles: frozenset[str] = frozenset({"query"})

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", MappingProxyType(dict(self.scope)))

    def can(self, role: str) -> bool:
        return role in self.roles or "admin" in self.roles

    def retrieval_filter(self) -> RetrievalFilter | None:
        terms = [Eq(name, value) for name, value in sorted(self.scope.items())]
        if not terms:
            return None
        return terms[0] if len(terms) == 1 else And(*terms)

    @property
    def namespace(self) -> str:
        """A stable directory-safe name shared by callers with the same scope."""

        if not self.scope:
            return "shared"
        canonical = json.dumps(sorted(self.scope.items()), separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@runtime_checkable
class Authenticator(Protocol):
    """Return the caller for a request's headers, or ``None`` if unknown."""

    def authenticate(self, headers: Mapping[str, str]) -> Principal | None: ...


class ApiKeyAuthenticator:
    """Accept ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``."""

    def __init__(self, settings: ServerSettings) -> None:
        self._by_hash = {
            key.key_sha256: Principal(key.name, key.scope, key.roles)
            for key in settings.auth.api_keys
        }
        self._anonymous = (
            Principal("anonymous") if settings.auth.allow_anonymous else None
        )

    def authenticate(self, headers: Mapping[str, str]) -> Principal | None:
        key = _presented_key(headers)
        if key is None:
            return self._anonymous
        return self._by_hash.get(hashlib.sha256(key.encode("utf-8")).hexdigest())


def _presented_key(headers: Mapping[str, str]) -> str | None:
    authorization = headers.get("authorization", "")
    scheme, _, credentials = authorization.partition(" ")
    if scheme.lower() == "bearer" and credentials.strip():
        return credentials.strip()
    api_key = headers.get("x-api-key", "").strip()
    return api_key or None


def build_authenticator(settings: ServerSettings) -> Authenticator:
    """Use ``auth.authenticator`` if set, else the configured API keys."""

    reference = settings.auth.authenticator
    if reference is not None:
        module_name, _, attribute = reference.partition(":")
        factory: Callable[[ServerSettings], Any] = getattr(
            importlib.import_module(module_name), attribute
        )
        authenticator = factory(settings)
        if not isinstance(authenticator, Authenticator):
            raise TypeError(
                f"{reference} must return an object with authenticate(headers)"
            )
        return authenticator
    if not settings.auth.api_keys and not settings.auth.allow_anonymous:
        raise ValueError(
            "no caller can authenticate: configure auth.api_keys, an "
            "auth.authenticator, or set auth.allow_anonymous: true for local use"
        )
    return ApiKeyAuthenticator(settings)
