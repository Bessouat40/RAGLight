"""Conversation history kept by the server, per caller.

Sessions belong to the caller that created them: another caller gets "not
found", never someone else's history. One turn at a time runs per session;
a concurrent turn fails fast with ``SessionBusyError`` instead of waiting,
because a turn (an agent run) can last minutes.

``MemorySessionStore`` suits one server process. ``RedisSessionStore``
shares sessions and their locks across processes and replicas.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hashlib
import json
import secrets
import time
from typing import Any, Protocol, runtime_checkable

Message = dict[str, str]
DEFAULT_MAX_MESSAGES = 2_000
# A lock outlives any turn it guards; it expires only if its holder crashed.
TURN_LOCK_SECONDS = 900


class SessionBusyError(RuntimeError):
    """Another turn of this session is still running."""


@runtime_checkable
class SessionStore(Protocol):
    async def create(self, owner: str) -> str: ...

    async def history(self, owner: str, session_id: str) -> list[Message] | None: ...

    async def append(
        self, owner: str, session_id: str, messages: Sequence[Message]
    ) -> None: ...

    async def delete(self, owner: str, session_id: str) -> bool: ...

    def turn(self, owner: str, session_id: str) -> Any:
        """Async context manager held for the duration of one turn."""
        ...

    async def ping(self) -> None: ...

    async def close(self) -> None: ...


def _new_id() -> str:
    return secrets.token_urlsafe(16)


@dataclass
class _Entry:
    owner: str
    messages: list[Message] = field(default_factory=list)
    expires_at: float = 0.0
    busy: bool = False


class MemorySessionStore:
    """Sessions in this process, evicted when idle or least recently used."""

    def __init__(
        self,
        *,
        ttl_seconds: int,
        max_sessions: int,
        max_messages: int = DEFAULT_MAX_MESSAGES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self._max_messages = max_messages
        self._clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()

    def _get(self, owner: str, session_id: str) -> _Entry | None:
        entry = self._entries.get(session_id)
        now = self._clock()
        if entry is None or entry.owner != owner:
            return None
        if entry.expires_at <= now and not entry.busy:
            del self._entries[session_id]
            return None
        entry.expires_at = now + self._ttl
        self._entries.move_to_end(session_id)
        return entry

    async def create(self, owner: str) -> str:
        session_id = _new_id()
        self._entries[session_id] = _Entry(owner, expires_at=self._clock() + self._ttl)
        while len(self._entries) > self._max_sessions:
            oldest = next(
                (key for key, entry in self._entries.items() if not entry.busy), None
            )
            if oldest is None:
                break
            del self._entries[oldest]
        return session_id

    async def history(self, owner: str, session_id: str) -> list[Message] | None:
        entry = self._get(owner, session_id)
        return None if entry is None else [dict(m) for m in entry.messages]

    async def append(
        self, owner: str, session_id: str, messages: Sequence[Message]
    ) -> None:
        entry = self._get(owner, session_id)
        if entry is None:
            raise KeyError(session_id)
        entry.messages.extend(dict(m) for m in messages)
        del entry.messages[: -self._max_messages]

    async def delete(self, owner: str, session_id: str) -> bool:
        if self._get(owner, session_id) is None:
            return False
        del self._entries[session_id]
        return True

    @asynccontextmanager
    async def turn(self, owner: str, session_id: str) -> AsyncGenerator[None, None]:
        entry = self._get(owner, session_id)
        if entry is None:
            raise KeyError(session_id)
        if entry.busy:
            raise SessionBusyError(session_id)
        entry.busy = True
        try:
            yield
        finally:
            entry.busy = False

    async def ping(self) -> None:
        return None

    async def close(self) -> None:
        return None


class RedisSessionStore:
    """Sessions shared by every server process through Redis.

    Each session is one JSON value with a sliding expiry. Its turn lock is a
    separate key set with ``NX`` and a random token, released only by the
    holder (checked inside a ``WATCH`` transaction, so no Lua is needed).
    """

    def __init__(
        self,
        client: Any,
        *,
        ttl_seconds: int,
        max_messages: int = DEFAULT_MAX_MESSAGES,
        prefix: str = "raglight",
    ) -> None:
        self._redis = client
        self._ttl = ttl_seconds
        self._max_messages = max_messages
        self._prefix = prefix

    @classmethod
    def from_url(cls, url: str, *, ttl_seconds: int) -> RedisSessionStore:
        try:
            import redis.asyncio as redis
        except ModuleNotFoundError as error:  # pragma: no cover - extra
            raise ModuleNotFoundError(
                "the redis session backend requires raglight[server-redis]"
            ) from error
        return cls(redis.from_url(url, decode_responses=True), ttl_seconds=ttl_seconds)

    def _key(self, kind: str, owner: str, session_id: str) -> str:
        owner_id = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:24]
        return f"{self._prefix}:{kind}:{owner_id}:{session_id}"

    async def create(self, owner: str) -> str:
        session_id = _new_id()
        await self._redis.set(
            self._key("session", owner, session_id), "[]", ex=self._ttl, nx=True
        )
        return session_id

    async def history(self, owner: str, session_id: str) -> list[Message] | None:
        key = self._key("session", owner, session_id)
        value = await self._redis.get(key)
        if value is None:
            return None
        await self._redis.expire(key, self._ttl)
        return list(json.loads(value))

    async def append(
        self, owner: str, session_id: str, messages: Sequence[Message]
    ) -> None:
        current = await self.history(owner, session_id)
        if current is None:
            raise KeyError(session_id)
        updated = (current + [dict(m) for m in messages])[-self._max_messages :]
        await self._redis.set(
            self._key("session", owner, session_id),
            json.dumps(updated),
            ex=self._ttl,
            xx=True,
        )

    async def delete(self, owner: str, session_id: str) -> bool:
        return bool(await self._redis.delete(self._key("session", owner, session_id)))

    @asynccontextmanager
    async def turn(self, owner: str, session_id: str) -> AsyncGenerator[None, None]:
        if await self.history(owner, session_id) is None:
            raise KeyError(session_id)
        key = self._key("lock", owner, session_id)
        token = secrets.token_hex(16)
        if not await self._redis.set(key, token, nx=True, ex=TURN_LOCK_SECONDS):
            raise SessionBusyError(session_id)
        try:
            yield
        finally:
            await self._release(key, token)

    async def _release(self, key: str, token: str) -> None:
        async with self._redis.pipeline(transaction=True) as pipe:
            try:
                await pipe.watch(key)
                if await pipe.get(key) == token:
                    pipe.multi()
                    pipe.delete(key)
                    await pipe.execute()
                else:
                    await pipe.unwatch()
            except Exception:  # noqa: BLE001 - the lock then expires on its own
                return

    async def ping(self) -> None:
        await self._redis.ping()

    async def close(self) -> None:
        await self._redis.aclose()
