"""Bridge synchronous pipeline iterators to ``async for`` callers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable
import contextvars
import threading
from typing import Any, TypeVar

T = TypeVar("T")

_ITEM = "item"
_DONE = "done"
_ERROR = "error"


async def iterate_in_thread(factory: Callable[[], Iterable[T]]) -> AsyncIterator[T]:
    """Yield the items of a synchronous iterable produced in one worker thread.

    The whole iteration, including ``factory`` and the final close, runs in a
    single thread, so thread-bound state such as a session lock or a tracing
    span stays consistent. The worker pulls the next item only after the
    consumer asks for it: a consumer that stops early closes the iterator
    before it runs any code past the last item it delivered.
    """

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    demand = threading.Semaphore(0)
    stop = threading.Event()

    def post(kind: str, value: Any) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, value))
        except RuntimeError:
            pass  # The event loop is closed; nobody is waiting any more.

    def produce() -> None:
        iterator = None
        try:
            demand.acquire()
            if stop.is_set():
                return
            iterator = iter(factory())
            while True:
                try:
                    item = next(iterator)
                except StopIteration:
                    post(_DONE, None)
                    return
                post(_ITEM, item)
                demand.acquire()
                if stop.is_set():
                    return
        except BaseException as error:  # noqa: BLE001 - re-raised by the consumer
            post(_ERROR, error)
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    worker = loop.run_in_executor(None, contextvars.copy_context().run, produce)
    try:
        while True:
            demand.release()
            kind, value = await queue.get()
            if kind == _DONE:
                return
            if kind == _ERROR:
                raise value
            yield value
    finally:
        stop.set()
        demand.release()
        await worker
