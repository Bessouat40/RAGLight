"""Deadlines and a concurrency cap for generation requests.

A timed-out request answers at once, but the model call behind it may still
be running in a worker thread that cannot be killed. The slot it holds is
released only when that work really ends, so timeouts never let more
generations run than ``max_concurrent_generations``. A stream that stops
early cancels its pending read, which makes the worker stop and close the
provider stream as soon as its current chunk arrives.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from typing import Any, Literal, TypeVar

from .settings import LimitSettings

T = TypeVar("T")
Stage = Literal["first_token", "idle", "total"]


class Overloaded(Exception):
    """Every generation slot of this process is busy."""


class GenerationTimeout(Exception):
    """A generation missed one of its deadlines."""

    def __init__(self, stage: Stage) -> None:
        super().__init__(f"generation exceeded its {stage} deadline")
        self.stage = stage


class Slot:
    """One running generation; releasing twice has no further effect."""

    def __init__(self, limits: GenerationLimits) -> None:
        self._limits = limits
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._limits._active -= 1


class GenerationLimits:
    def __init__(self, settings: LimitSettings) -> None:
        self.settings = settings
        self._active = 0
        self._background: set[asyncio.Future[Any]] = set()

    @property
    def active(self) -> int:
        return self._active

    def acquire(self) -> Slot:
        if self._active >= self.settings.max_concurrent_generations:
            raise Overloaded()
        self._active += 1
        return Slot(self)

    def track(self, slot: Slot, work: Awaitable[T]) -> asyncio.Future[T]:
        """Run ``work`` as a task that releases ``slot`` when it ends."""

        task = asyncio.ensure_future(work)
        self._background.add(task)

        def finished(done: asyncio.Future[Any]) -> None:
            self._background.discard(done)
            slot.release()
            if not done.cancelled():
                done.exception()  # Retrieved: a late failure is not "unhandled".

        task.add_done_callback(finished)
        return task

    async def run(self, slot: Slot, work: Awaitable[T]) -> T:
        """Return the result of ``work`` or raise ``GenerationTimeout``."""

        task = self.track(slot, work)
        done, _ = await asyncio.wait(
            {task}, timeout=self.settings.generation_timeout_seconds
        )
        if not done:
            raise GenerationTimeout("total")
        return task.result()

    async def stream(
        self,
        slot: Slot | None,
        items: AsyncIterator[T],
        *,
        first_item_timeout: float | None = None,
    ) -> AsyncGenerator[T | None, None]:
        """Yield the items of ``items``, and ``None`` as keepalive ticks.

        ``first_item_timeout`` replaces the first-token deadline, for work
        that produces its only item at the end. ``slot`` is released when
        ``items`` is fully closed; pass None if something else owns it.
        """

        settings = self.settings
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.generation_timeout_seconds
        first = True
        pending: asyncio.Future[T] | None = None
        try:
            while True:
                wait = (
                    (first_item_timeout or settings.first_token_timeout_seconds)
                    if first
                    else settings.stream_idle_timeout_seconds
                )
                item_deadline = loop.time() + wait
                limit = min(deadline, item_deadline)
                stage: Stage = (
                    "total"
                    if deadline <= item_deadline
                    else ("first_token" if first else "idle")
                )
                pending = asyncio.ensure_future(anext(items))
                while True:
                    remaining = limit - loop.time()
                    if remaining <= 0:
                        raise GenerationTimeout(stage)
                    done, _ = await asyncio.wait(
                        {pending}, timeout=min(remaining, settings.keepalive_seconds)
                    )
                    if done:
                        break
                    if limit - loop.time() > 0:
                        yield None
                finished, pending = pending, None
                try:
                    item = finished.result()
                except StopAsyncIteration:
                    return
                first = False
                yield item
        finally:
            self._close(slot, items, pending)

    def _close(
        self,
        slot: Slot | None,
        items: AsyncIterator[Any],
        pending: asyncio.Future[Any] | None,
    ) -> None:
        if pending is not None and not pending.done():
            # The source is suspended in a read: cancelling it closes the
            # source once that read returns.
            pending.cancel()
            closing: asyncio.Future[Any] = pending
        else:
            aclose = getattr(items, "aclose", None)
            if aclose is None:
                if slot is not None:
                    slot.release()
                return
            closing = asyncio.ensure_future(aclose())
        if slot is None:
            self._background.add(closing)
            closing.add_done_callback(self._forget)
        else:
            self._background.add(closing)

            def finished(done: asyncio.Future[Any]) -> None:
                self._forget(done)
                slot.release()

            closing.add_done_callback(finished)

    def _forget(self, done: asyncio.Future[Any]) -> None:
        self._background.discard(done)
        if not done.cancelled():
            done.exception()
