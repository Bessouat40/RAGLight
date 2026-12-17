"""Deadlines, keepalives, cancellation, and the concurrency cap."""

from __future__ import annotations

import asyncio
import unittest

from raglight.server.limits import GenerationLimits, GenerationTimeout, Overloaded
from raglight.server.settings import LimitSettings


def limits(**overrides):
    values = {
        "generation_timeout_seconds": 1.0,
        "first_token_timeout_seconds": 1.0,
        "stream_idle_timeout_seconds": 1.0,
        "keepalive_seconds": 1.0,
        "max_concurrent_generations": 1,
    }
    values.update(overrides)
    return GenerationLimits(LimitSettings(**values))


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


class RunTests(unittest.TestCase):
    def test_a_result_within_the_deadline_is_returned_and_frees_the_slot(self):
        async def scenario():
            gate = limits()

            async def work():
                return "answer"

            result = await gate.run(gate.acquire(), work())
            await settle()
            return result, gate.active

        self.assertEqual(("answer", 0), asyncio.run(scenario()))

    def test_errors_of_the_work_propagate_even_timeouts_of_the_provider(self):
        async def scenario():
            gate = limits()

            async def work():
                raise TimeoutError("provider read timeout")

            await gate.run(gate.acquire(), work())

        with self.assertRaises(TimeoutError) as raised:
            asyncio.run(scenario())
        self.assertNotIsInstance(raised.exception, GenerationTimeout)

    def test_a_late_result_times_out_but_holds_the_slot_until_the_work_ends(self):
        async def scenario():
            gate = limits(generation_timeout_seconds=0.02)
            release = asyncio.Event()

            async def work():
                await release.wait()
                return "late"

            with self.assertRaises(GenerationTimeout) as raised:
                await gate.run(gate.acquire(), work())
            busy = gate.active
            with self.assertRaises(Overloaded):
                gate.acquire()
            release.set()
            await settle()
            return raised.exception.stage, busy, gate.active

        self.assertEqual(("total", 1, 0), asyncio.run(scenario()))


class StreamTests(unittest.TestCase):
    def collect(self, gate, iterator):
        async def scenario():
            items, error = [], None
            try:
                async for item in gate.stream(gate.acquire(), iterator):
                    items.append(item)
            except GenerationTimeout as timeout:
                error = timeout.stage
            await settle()
            return items, error, gate.active

        return asyncio.run(scenario())

    def test_items_pass_through_and_keepalives_fill_long_silences(self):
        async def chunks():
            yield "a"
            await asyncio.sleep(0.05)
            yield "b"

        items, error, active = self.collect(limits(keepalive_seconds=0.015), chunks())

        self.assertEqual("a", items[0])
        self.assertEqual("b", items[-1])
        self.assertGreaterEqual(items.count(None), 2)
        self.assertEqual((None, 0), (error, active))

    def test_each_deadline_is_reported_by_its_stage(self):
        async def silent_start():
            await asyncio.sleep(1)
            yield "never"

        async def stalls():
            yield "a"
            await asyncio.sleep(1)
            yield "never"

        async def endless():
            while True:
                await asyncio.sleep(0.01)
                yield "x"

        for iterator, settings, stage in (
            (silent_start(), {"first_token_timeout_seconds": 0.02}, "first_token"),
            (stalls(), {"stream_idle_timeout_seconds": 0.02}, "idle"),
            (endless(), {"generation_timeout_seconds": 0.05}, "total"),
        ):
            with self.subTest(stage=stage):
                _, error, active = self.collect(limits(**settings), iterator)
                self.assertEqual((stage, 0), (error, active))

    def test_a_consumer_that_stops_early_closes_the_source(self):
        closed = []

        async def chunks():
            try:
                yield "a"
                yield "b"
            finally:
                closed.append(True)

        async def scenario():
            gate = limits()
            stream = gate.stream(gate.acquire(), chunks())
            first = await anext(stream)
            await stream.aclose()
            await settle()
            return first, gate.active

        self.assertEqual(("a", 0), asyncio.run(scenario()))
        self.assertEqual([True], closed)

    def test_the_cap_refuses_extra_work_immediately(self):
        gate = limits(max_concurrent_generations=2)
        first, second = gate.acquire(), gate.acquire()

        with self.assertRaises(Overloaded):
            gate.acquire()
        first.release()
        first.release()  # Releasing twice frees one slot only.
        self.assertEqual(1, gate.active)
        second.release()


if __name__ == "__main__":
    unittest.main()
