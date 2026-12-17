"""Generation deadlines and the concurrency cap over HTTP."""

from __future__ import annotations

import asyncio
import threading
import time
import unittest

from fastapi.testclient import TestClient

from raglight.models import Document, RAGResponse
from raglight.server.app import Services, create_app
from raglight.server.auth import ApiKeyAuthenticator
from raglight.server.sessions import MemorySessionStore

from .test_app import ACME, FakeStore, make_settings, parse_sse


class GatedPipeline:
    """Model work that runs in a thread until ``gate`` opens."""

    def __init__(self):
        self.gate = threading.Event()
        self.closed = []

    async def agenerate(self, question, *, history=(), retrieval_filter=None):
        await asyncio.to_thread(self.gate.wait, 5)
        return RAGResponse(answer="late", trace_id="t", sources=[], metadata={})

    async def astream(
        self, question, *, history=(), retrieval_filter=None, on_sources=None
    ):
        if on_sources is not None:
            on_sources([Document("chunk", {"source": "a.md"})])
        try:
            yield "Hel"
            await asyncio.to_thread(self.gate.wait, 5)
            yield "lo"
        finally:
            self.closed.append(True)


class LimitsHttpTests(unittest.TestCase):
    def setUp(self):
        self.settings = make_settings(
            limits={
                "generation_timeout_seconds": 0.3,
                "first_token_timeout_seconds": 0.3,
                "stream_idle_timeout_seconds": 0.15,
                "keepalive_seconds": 0.04,
                "max_concurrent_generations": 1,
            }
        )
        self.pipeline = GatedPipeline()
        services = Services(
            classic=self.pipeline,
            agentic=self.pipeline,
            vector_store=FakeStore(),
            sessions=MemorySessionStore(ttl_seconds=60, max_sessions=10),
            authenticator=ApiKeyAuthenticator(self.settings),
        )
        self.client = TestClient(
            create_app(self.settings, services=services), raise_server_exceptions=False
        )
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.addCleanup(self.pipeline.gate.set)  # Runs first: frees the threads.

    def generate(self, **body):
        return self.client.post(
            "/v1/generate", headers=ACME, json={"question": "q", **body}
        )

    def wait_until_free(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if (
                self.client.get("/ready").json().get("generations", {}).get("active")
                == 0
            ):
                return
            time.sleep(0.01)
        self.fail("the generation slot was never released")

    def test_a_late_answer_is_a_504_and_its_slot_stays_busy_until_the_work_ends(self):
        response = self.generate()

        self.assertEqual(504, response.status_code)
        error = response.json()["error"]
        self.assertEqual(
            ("generation_timeout", "total"), (error["code"], error["stage"])
        )

        busy = self.generate()
        self.assertEqual(503, busy.status_code)
        self.assertEqual("overloaded", busy.json()["error"]["code"])
        self.assertEqual("1", busy.headers["retry-after"])

        self.pipeline.gate.set()
        self.wait_until_free()
        self.assertEqual(200, self.generate().status_code)

    def test_a_timed_out_session_turn_is_not_committed(self):
        session_id = self.client.post("/v1/sessions", headers=ACME).json()["session_id"]

        self.assertEqual(504, self.generate(session_id=session_id).status_code)
        self.pipeline.gate.set()
        self.wait_until_free()

        messages = self.client.get(f"/v1/sessions/{session_id}", headers=ACME).json()
        self.assertEqual([], messages["messages"])

    def test_a_stalled_stream_sends_keepalives_then_an_error_and_closes_the_model(self):
        response = self.client.post(
            "/v1/generate/stream", headers=ACME, json={"question": "q"}
        )

        self.assertIn(": keepalive", response.text)
        events = parse_sse(response.text)
        self.assertEqual(["sources", "delta", "error"], [name for name, _ in events])
        self.assertEqual(
            ("generation_timeout", "idle"),
            (events[-1][1]["code"], events[-1][1]["stage"]),
        )
        self.wait_until_free()
        self.assertEqual([True], self.pipeline.closed)

    def test_sources_are_sent_while_the_model_is_still_silent(self):
        class SlowStart(GatedPipeline):
            async def astream(
                self, question, *, history=(), retrieval_filter=None, on_sources=None
            ):
                on_sources([Document("chunk", {"source": "a.md"})])
                await asyncio.to_thread(self.gate.wait, 5)
                yield "never"

        self.client.app.state.services.classic = SlowStart()
        self.addCleanup(self.client.app.state.services.classic.gate.set)

        response = self.client.post(
            "/v1/generate/stream", headers=ACME, json={"question": "q"}
        )

        events = parse_sse(response.text)
        self.assertEqual(["sources", "error"], [name for name, _ in events])
        self.assertEqual("generation_timeout", events[-1][1]["code"])
        self.assertLess(
            response.text.index("event: sources"), response.text.index(": keepalive")
        )

    def test_a_slow_agent_stream_is_cut_at_the_total_deadline(self):
        response = self.client.post(
            "/v1/generate/stream",
            headers=ACME,
            json={"question": "q", "mode": "agentic"},
        )

        events = parse_sse(response.text)
        self.assertEqual(["error"], [name for name, _ in events])
        self.assertEqual("total", events[0][1]["stage"])
        self.assertIn(": keepalive", response.text)

    def test_an_overloaded_stream_is_refused_before_it_starts(self):
        self.assertEqual(504, self.generate().status_code)

        response = self.client.post(
            "/v1/generate/stream", headers=ACME, json={"question": "q"}
        )

        self.assertEqual(503, response.status_code)
        self.assertEqual("overloaded", response.json()["error"]["code"])


if __name__ == "__main__":
    unittest.main()
