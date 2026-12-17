"""Background ingestion jobs and their visible state.

A job runs in the server process that accepted it; its state lives in a
``JobStore`` so any replica can report it. Ingestion of one namespace runs
one job at a time, across replicas when the store is Redis.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
import json
import secrets
import time
from typing import Any, Protocol, runtime_checkable

JOB_STATUSES = ("queued", "running", "succeeded", "failed")
NAMESPACE_LOCK_SECONDS = 3_600


@dataclass
class Job:
    id: str
    namespace: str
    kind: str
    files: list[str] = field(default_factory=list)
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    @classmethod
    def new(cls, namespace: str, kind: str, files: list[str]) -> Job:
        return cls(secrets.token_urlsafe(12), namespace, kind, list(files))

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("namespace")
        return value

    @property
    def finished(self) -> bool:
        return self.status in {"succeeded", "failed"}


@runtime_checkable
class JobStore(Protocol):
    async def save(self, job: Job) -> None: ...

    async def get(self, job_id: str) -> Job | None: ...

    def namespace_lock(self, namespace: str) -> Any:
        """Async context manager held while one namespace is being ingested."""
        ...

    async def close(self) -> None: ...


class MemoryJobStore:
    def __init__(self, *, max_jobs: int = 1_000) -> None:
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._max_jobs = max_jobs
        self._locks: dict[str, asyncio.Lock] = {}

    async def save(self, job: Job) -> None:
        self._jobs[job.id] = job
        self._jobs.move_to_end(job.id)
        while len(self._jobs) > self._max_jobs:
            oldest = next(
                (key for key, value in self._jobs.items() if value.finished), None
            )
            if oldest is None:
                break
            del self._jobs[oldest]

    async def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    @asynccontextmanager
    async def namespace_lock(self, namespace: str) -> AsyncGenerator[None, None]:
        lock = self._locks.setdefault(namespace, asyncio.Lock())
        async with lock:
            yield

    async def close(self) -> None:
        return None


class RedisJobStore:
    """Jobs as JSON values kept for ``ttl_seconds``; locks polled with NX."""

    def __init__(
        self,
        client: Any,
        *,
        ttl_seconds: int = 7 * 86_400,
        poll_seconds: float = 0.5,
        prefix: str = "raglight",
    ) -> None:
        self._redis = client
        self._ttl = ttl_seconds
        self._poll = poll_seconds
        self._prefix = prefix

    @classmethod
    def from_url(cls, url: str) -> RedisJobStore:
        import redis.asyncio as redis

        return cls(redis.from_url(url, decode_responses=True))

    async def save(self, job: Job) -> None:
        await self._redis.set(
            f"{self._prefix}:job:{job.id}", json.dumps(asdict(job)), ex=self._ttl
        )

    async def get(self, job_id: str) -> Job | None:
        value = await self._redis.get(f"{self._prefix}:job:{job_id}")
        return None if value is None else Job(**json.loads(value))

    @asynccontextmanager
    async def namespace_lock(self, namespace: str) -> AsyncGenerator[None, None]:
        key = f"{self._prefix}:ingest-lock:{namespace}"
        token = secrets.token_hex(16)
        while not await self._redis.set(key, token, nx=True, ex=NAMESPACE_LOCK_SECONDS):
            await asyncio.sleep(self._poll)
        try:
            yield
        finally:
            async with self._redis.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(key)
                    if await pipe.get(key) == token:
                        pipe.multi()
                        pipe.delete(key)
                        await pipe.execute()
                    else:
                        await pipe.unwatch()
                except Exception:  # noqa: BLE001 - the lock expires on its own
                    pass

    async def close(self) -> None:
        await self._redis.aclose()
