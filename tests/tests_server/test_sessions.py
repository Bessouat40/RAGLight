"""Session stores: isolation per caller, expiry, serialized turns."""

from __future__ import annotations

import asyncio
import unittest

import fakeredis

from raglight.server.sessions import (
    MemorySessionStore,
    RedisSessionStore,
    SessionBusyError,
)

TURN = [
    {"role": "user", "content": "question"},
    {"role": "assistant", "content": "answer"},
]


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


class SessionStoreContract:
    """Behavior every session store must share; mixed into concrete tests."""

    def make_store(self, **options):  # pragma: no cover - overridden
        raise NotImplementedError

    def drive(self, coroutine):
        return asyncio.run(coroutine)

    def test_a_new_session_starts_empty_and_accumulates_turns(self):
        async def scenario():
            store = self.make_store()
            session_id = await store.create("alice")
            self.assertEqual([], await store.history("alice", session_id))
            await store.append("alice", session_id, TURN)
            await store.append("alice", session_id, TURN)
            return await store.history("alice", session_id)

        self.assertEqual(TURN + TURN, self.drive(scenario()))

    def test_sessions_are_invisible_to_other_callers(self):
        async def scenario():
            store = self.make_store()
            session_id = await store.create("alice")
            self.assertIsNone(await store.history("bob", session_id))
            self.assertFalse(await store.delete("bob", session_id))
            self.assertEqual([], await store.history("alice", session_id))

        self.drive(scenario())

    def test_unknown_and_deleted_sessions_are_not_found(self):
        async def scenario():
            store = self.make_store()
            self.assertIsNone(await store.history("alice", "missing"))
            session_id = await store.create("alice")
            self.assertTrue(await store.delete("alice", session_id))
            self.assertIsNone(await store.history("alice", session_id))

        self.drive(scenario())

    def test_a_session_that_is_in_use_is_reported_busy(self):
        async def scenario():
            store = self.make_store()
            session_id = await store.create("alice")
            async with store.turn("alice", session_id):
                with self.assertRaises(SessionBusyError):
                    async with store.turn("alice", session_id):
                        pass
            async with store.turn("alice", session_id):
                pass

        self.drive(scenario())

    def test_stored_history_is_capped(self):
        async def scenario():
            store = self.make_store(max_messages=4)
            session_id = await store.create("alice")
            for index in range(3):
                await store.append(
                    "alice",
                    session_id,
                    [
                        {"role": "user", "content": f"q{index}"},
                        {"role": "assistant", "content": f"a{index}"},
                    ],
                )
            return await store.history("alice", session_id)

        self.assertEqual(
            ["q1", "a1", "q2", "a2"], [m["content"] for m in self.drive(scenario())]
        )


class MemorySessionStoreTests(SessionStoreContract, unittest.TestCase):
    def make_store(self, **options):
        self.clock = Clock()
        options.setdefault("ttl_seconds", 60)
        options.setdefault("max_sessions", 100)
        return MemorySessionStore(clock=self.clock, **options)

    def test_idle_sessions_expire(self):
        async def scenario():
            store = self.make_store()
            session_id = await store.create("alice")
            self.clock.now += 59
            self.assertEqual([], await store.history("alice", session_id))
            self.clock.now += 59  # reading refreshed the expiry
            self.assertEqual([], await store.history("alice", session_id))
            self.clock.now += 61
            self.assertIsNone(await store.history("alice", session_id))

        self.drive(scenario())

    def test_the_least_recently_used_session_is_evicted_at_capacity(self):
        async def scenario():
            store = self.make_store(max_sessions=2)
            first = await store.create("alice")
            second = await store.create("alice")
            await store.history("alice", first)
            third = await store.create("alice")
            return [
                await store.history("alice", session_id) is not None
                for session_id in (first, second, third)
            ]

        self.assertEqual([True, False, True], self.drive(scenario()))


class RedisSessionStoreTests(SessionStoreContract, unittest.TestCase):
    def make_store(self, **options):
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        options.setdefault("ttl_seconds", 60)
        return RedisSessionStore(self.redis, **options)

    def test_sessions_expire_in_redis(self):
        async def scenario():
            store = self.make_store()
            session_id = await store.create("alice")
            keys = await self.redis.keys("raglight:session:*")
            self.assertEqual(1, len(keys))
            ttl = await self.redis.ttl(keys[0])
            self.assertTrue(0 < ttl <= 60)

        self.drive(scenario())

    def test_a_lock_held_by_another_replica_is_not_released_by_this_one(self):
        async def scenario():
            store = self.make_store()
            other_replica = RedisSessionStore(self.redis, ttl_seconds=60)
            session_id = await store.create("alice")
            async with store.turn("alice", session_id):
                with self.assertRaises(SessionBusyError):
                    async with other_replica.turn("alice", session_id):
                        pass
                self.assertTrue(await self.redis.keys("raglight:lock:*"))
            self.assertFalse(await self.redis.keys("raglight:lock:*"))

        self.drive(scenario())


if __name__ == "__main__":
    unittest.main()
