"""HTTP behavior of the RAGLight server with injected fake pipelines."""

from __future__ import annotations

import asyncio
import json
import logging
import unittest
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from raglight.agentic.errors import AgentStepLimitError
from raglight.models import And, Document, Eq, In, RAGResponse
from raglight.server.app import Services, create_app
from raglight.server.auth import ApiKeyAuthenticator
from raglight.server.sessions import MemorySessionStore
from raglight.server.settings import ServerSettings

ACME = {"x-api-key": "acme-key"}
OPS = {"x-api-key": "ops-key"}
INGEST_ONLY = {"x-api-key": "ingest-key"}


class FakePipeline:
    def __init__(self, label="classic", error=None):
        self.label = label
        self.error = error
        self.calls = []
        self.release = None

    async def astream(
        self, question, *, history=(), retrieval_filter=None, on_sources=None
    ):
        self.calls.append(
            {"question": question, "history": list(history), "filter": retrieval_filter}
        )
        if on_sources is not None:
            on_sources([Document("chunk", {"source": "a.md", "tenant": "acme"})])
        for index, chunk in enumerate(("Hel", "lo")):
            if self.error is not None and index == 1:
                raise self.error
            yield chunk

    async def agenerate(self, question, *, history=(), retrieval_filter=None):
        self.calls.append(
            {"question": question, "history": list(history), "filter": retrieval_filter}
        )
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return RAGResponse(
            answer=f"{self.label}: {question}",
            trace_id="8eb7ae39-5f19-4f57-b99a-362f7dc4155e",
            sources=[Document("chunk", {"source": "a.md", "tenant": "acme"})],
            metadata={"steps": 1},
        )


class FakeStore:
    def __init__(self, healthy=True):
        self.healthy = healthy

    def get_documents(self, *, match=None, limit):
        if not self.healthy:
            raise ConnectionError("store down")
        return []


def make_settings(**overrides):
    value = {
        "auth": {
            "api_keys": [
                {"name": "acme", "key": "acme-key", "scope": {"tenant": "acme"}},
                {"name": "ops", "key": "ops-key", "roles": ["admin"]},
                {"name": "loader", "key": "ingest-key", "roles": ["ingest"]},
            ]
        },
        "http": {"max_question_chars": 50},
        "sessions": {"max_history_turns": 1},
    }
    value.update(overrides)
    return ServerSettings.from_mapping(value, env={})


class ServerTestCase(unittest.TestCase):
    def setUp(self):
        self.settings = make_settings()
        self.classic = FakePipeline("classic")
        self.agentic = FakePipeline("agentic")
        self.store = FakeStore()
        self.sessions = MemorySessionStore(ttl_seconds=60, max_sessions=10)
        self.client = self.make_client()

    def make_client(self, **service_overrides):
        services = Services(
            classic=self.classic,
            agentic=self.agentic,
            vector_store=self.store,
            sessions=self.sessions,
            authenticator=ApiKeyAuthenticator(self.settings),
        )
        for name, value in service_overrides.items():
            setattr(services, name, value)
        client = TestClient(
            create_app(self.settings, services=services), raise_server_exceptions=False
        )
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client


class HealthTests(ServerTestCase):
    def test_liveness_needs_no_key(self):
        response = self.client.get("/health")
        self.assertEqual(
            (200, {"status": "ok"}), (response.status_code, response.json())
        )

    def test_readiness_reports_both_stores_as_healthy(self):
        response = self.client.get("/ready")

        self.assertEqual(200, response.status_code)
        self.assertEqual("ready", response.json()["status"])
        self.assertEqual(
            {"sessions": "ok", "vector_store": "ok"}, response.json()["checks"]
        )

    def test_readiness_reports_vector_store_failure(self):
        self.store.healthy = False
        response = self.client.get("/ready")

        self.assertEqual(503, response.status_code)
        self.assertEqual("unavailable", response.json()["status"])
        self.assertEqual("unavailable", response.json()["checks"]["vector_store"])
        self.assertEqual("ok", response.json()["checks"]["sessions"])

    def test_readiness_reports_session_store_failure(self):
        self.sessions.ping = AsyncMock(side_effect=ConnectionError("sessions down"))
        response = self.client.get("/ready")

        self.assertEqual(503, response.status_code)
        self.assertEqual("unavailable", response.json()["status"])
        self.assertEqual("unavailable", response.json()["checks"]["sessions"])
        self.assertEqual("ok", response.json()["checks"]["vector_store"])

    def test_liveness_stays_ok_when_both_stores_are_down(self):
        self.store.healthy = False
        self.sessions.ping = AsyncMock(side_effect=ConnectionError("sessions down"))

        response = self.client.get("/health")

        self.assertEqual(200, response.status_code)
        self.assertEqual({"status": "ok"}, response.json())

    def test_the_openapi_schema_is_published(self):
        paths = self.client.get("/openapi.json").json()["paths"]
        self.assertIn("/v1/generate", paths)


class AuthenticationTests(ServerTestCase):
    def test_requests_without_a_valid_key_are_rejected(self):
        for headers in ({}, {"x-api-key": "wrong"}):
            with self.subTest(headers=headers):
                response = self.client.post(
                    "/v1/generate", json={"question": "hi"}, headers=headers
                )
                self.assertEqual(401, response.status_code)
                self.assertEqual("unauthenticated", response.json()["error"]["code"])
                self.assertEqual("Bearer", response.headers["www-authenticate"])
        self.assertEqual([], self.classic.calls)

    def test_a_key_without_the_query_role_cannot_generate(self):
        response = self.client.post(
            "/v1/generate", json={"question": "hi"}, headers=INGEST_ONLY
        )

        self.assertEqual(403, response.status_code)
        self.assertEqual("forbidden", response.json()["error"]["code"])


class GenerateTests(ServerTestCase):
    def test_classic_generation_is_scoped_to_the_caller(self):
        response = self.client.post(
            "/v1/generate", json={"question": "What is RAG?"}, headers=ACME
        )

        self.assertEqual(200, response.status_code)
        body = response.json()
        self.assertEqual("classic: What is RAG?", body["answer"])
        self.assertEqual("a.md", body["sources"][0]["metadata"]["source"])
        self.assertIsNone(body["session_id"])
        self.assertEqual(Eq("tenant", "acme"), self.classic.calls[0]["filter"])

    def test_a_request_filter_narrows_but_never_widens_the_scope(self):
        self.client.post(
            "/v1/generate",
            json={
                "question": "q",
                "filter": {"tenant": "globex", "source": ["a.md", "b.md"]},
            },
            headers=ACME,
        )

        self.assertEqual(
            And(
                Eq("tenant", "acme"),
                In("source", ["a.md", "b.md"]),
                Eq("tenant", "globex"),
            ),
            self.classic.calls[0]["filter"],
        )

    def test_an_unscoped_key_sends_only_its_own_filter(self):
        self.client.post("/v1/generate", json={"question": "q"}, headers=OPS)
        self.client.post(
            "/v1/generate",
            json={"question": "q", "filter": {"source": "a.md"}},
            headers=OPS,
        )

        self.assertIsNone(self.classic.calls[0]["filter"])
        self.assertEqual(Eq("source", "a.md"), self.classic.calls[1]["filter"])

    def test_agentic_mode_uses_the_agent(self):
        response = self.client.post(
            "/v1/generate", json={"question": "q", "mode": "agentic"}, headers=ACME
        )

        self.assertEqual("agentic: q", response.json()["answer"])
        self.assertEqual(Eq("tenant", "acme"), self.agentic.calls[0]["filter"])
        self.assertEqual([], self.classic.calls)

    def test_agentic_mode_is_refused_when_the_agent_is_disabled(self):
        client = self.make_client(agentic=None)

        response = client.post(
            "/v1/generate", json={"question": "q", "mode": "agentic"}, headers=ACME
        )

        self.assertEqual(400, response.status_code)
        self.assertEqual("agent_disabled", response.json()["error"]["code"])

    def test_client_history_is_windowed(self):
        history = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "recent"},
            {"role": "assistant", "content": "recent answer"},
        ]
        self.client.post(
            "/v1/generate", json={"question": "q", "history": history}, headers=ACME
        )

        self.assertEqual(history[2:], self.classic.calls[0]["history"])

    def test_invalid_requests_are_described(self):
        cases = {
            "empty question": {"question": ""},
            "question too long": {"question": "x" * 51},
            "unknown field": {"question": "q", "temperature": 2},
            "bad mode": {"question": "q", "mode": "magic"},
            "nested filter": {"question": "q", "filter": {"a": {"b": 1}}},
            "history and session": {
                "question": "q",
                "history": [],
                "session_id": "abc",
            },
        }
        for name, body in cases.items():
            with self.subTest(name):
                response = self.client.post("/v1/generate", json=body, headers=ACME)
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual("invalid_request", response.json()["error"]["code"])
        self.assertEqual([], self.classic.calls)


class ErrorMappingTests(ServerTestCase):
    def generate(self, error, mode="classic"):
        pipeline = FakePipeline(error=error)
        client = self.make_client(**{mode: pipeline})
        return client.post(
            "/v1/generate", json={"question": "q", "mode": mode}, headers=ACME
        )

    def test_an_agent_that_runs_out_of_steps_reports_its_trace(self):
        error = AgentStepLimitError(
            max_steps=6, trace_id="8eb7ae39-5f19-4f57-b99a-362f7dc4155e", events=()
        )

        response = self.generate(error, mode="agentic")

        self.assertEqual(422, response.status_code)
        body = response.json()["error"]
        self.assertEqual("agent_step_limit", body["code"])
        self.assertEqual("8eb7ae39-5f19-4f57-b99a-362f7dc4155e", body["trace_id"])

    def test_an_unreachable_model_provider_is_a_503(self):
        response = self.generate(ConnectionError("ollama at 10.0.0.3 refused"))

        self.assertEqual(503, response.status_code)
        self.assertEqual("upstream_unavailable", response.json()["error"]["code"])
        self.assertNotIn("10.0.0.3", response.text)

    def test_unexpected_errors_hide_details_and_keep_the_request_id(self):
        with self.assertLogs("raglight.server", level=logging.ERROR) as logs:
            response = self.generate(RuntimeError("secret path /etc/keys"))

        self.assertEqual(500, response.status_code)
        body = response.json()["error"]
        self.assertEqual("internal_error", body["code"])
        self.assertNotIn("/etc/keys", response.text)
        self.assertEqual(response.headers["x-request-id"], body["request_id"])
        self.assertIn(body["request_id"], "\n".join(logs.output))

    def test_a_valid_incoming_request_id_is_echoed(self):
        response = self.client.get("/health", headers={"x-request-id": "abc-123"})
        self.assertEqual("abc-123", response.headers["x-request-id"])

        response = self.client.get("/health", headers={"x-request-id": "bad id\n"})
        self.assertNotEqual("bad id\n", response.headers["x-request-id"])


class SessionTests(ServerTestCase):
    def create(self, headers=ACME):
        response = self.client.post("/v1/sessions", headers=headers)
        self.assertEqual(201, response.status_code)
        return response.json()["session_id"]

    def test_a_session_keeps_the_conversation_and_sends_a_window(self):
        session_id = self.create()

        for question in ("first", "second"):
            response = self.client.post(
                "/v1/generate",
                json={"question": question, "session_id": session_id},
                headers=ACME,
            )
            self.assertEqual(session_id, response.json()["session_id"])

        self.assertEqual(
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "classic: first"},
            ],
            self.classic.calls[1]["history"],
        )
        messages = self.client.get(f"/v1/sessions/{session_id}", headers=ACME).json()
        self.assertEqual(4, len(messages["messages"]))

    def test_sessions_belong_to_their_caller(self):
        session_id = self.create()

        for method, path in (
            ("get", f"/v1/sessions/{session_id}"),
            ("delete", f"/v1/sessions/{session_id}"),
        ):
            response = self.client.request(method, path, headers=OPS)
            self.assertEqual(404, response.status_code)
            self.assertEqual("session_not_found", response.json()["error"]["code"])
        response = self.client.post(
            "/v1/generate",
            json={"question": "q", "session_id": session_id},
            headers=OPS,
        )
        self.assertEqual(404, response.status_code)

    def test_a_deleted_session_is_gone(self):
        session_id = self.create()

        self.assertEqual(
            204,
            self.client.delete(f"/v1/sessions/{session_id}", headers=ACME).status_code,
        )
        self.assertEqual(
            404, self.client.get(f"/v1/sessions/{session_id}", headers=ACME).status_code
        )

    def test_a_failed_turn_is_not_committed(self):
        session_id = self.create()
        client = self.make_client(classic=FakePipeline(error=ConnectionError("down")))

        client.post(
            "/v1/generate",
            json={"question": "q", "session_id": session_id},
            headers=ACME,
        )

        messages = self.client.get(f"/v1/sessions/{session_id}", headers=ACME).json()
        self.assertEqual([], messages["messages"])

    def test_a_concurrent_turn_on_the_same_session_is_rejected(self):
        session_id = self.create()

        async def scenario():
            import httpx

            app = self.client.app
            transport = httpx.ASGITransport(app=app)
            self.classic.release = asyncio.Event()
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                body = {"question": "q", "session_id": session_id}
                first = asyncio.create_task(
                    client.post("/v1/generate", json=body, headers=ACME)
                )
                while not self.classic.calls:
                    await asyncio.sleep(0.01)
                second = await client.post("/v1/generate", json=body, headers=ACME)
                self.classic.release.set()
                return (await first).status_code, second

        first_status, second = asyncio.run(scenario())

        self.assertEqual(200, first_status)
        self.assertEqual(409, second.status_code)
        self.assertEqual("session_busy", second.json()["error"]["code"])


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            continue  # A keepalive comment.
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class StreamTests(ServerTestCase):
    def stream(self, body, headers=ACME, client=None):
        response = (client or self.client).post(
            "/v1/generate/stream", json=body, headers=headers
        )
        return response

    def test_classic_answers_stream_sources_then_text_then_done(self):
        response = self.stream({"question": "q"})

        self.assertEqual(200, response.status_code)
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream")
        )
        self.assertEqual("no-cache", response.headers["cache-control"])
        events = parse_sse(response.text)
        self.assertEqual(
            ["sources", "delta", "delta", "done"], [name for name, _ in events]
        )
        self.assertEqual("a.md", events[0][1]["sources"][0]["metadata"]["source"])
        self.assertEqual(["Hel", "lo"], [data["text"] for name, data in events[1:3]])
        self.assertEqual({"answer": "Hello", "session_id": None}, events[3][1])
        self.assertEqual(Eq("tenant", "acme"), self.classic.calls[0]["filter"])

    def test_agentic_answers_use_the_same_events(self):
        events = parse_sse(self.stream({"question": "q", "mode": "agentic"}).text)

        self.assertEqual(["sources", "delta", "done"], [name for name, _ in events])
        self.assertEqual("agentic: q", events[1][1]["text"])
        self.assertEqual("agentic: q", events[2][1]["answer"])
        self.assertEqual(
            "8eb7ae39-5f19-4f57-b99a-362f7dc4155e", events[2][1]["trace_id"]
        )

    def test_a_streamed_turn_is_committed_to_its_session(self):
        session_id = self.client.post("/v1/sessions", headers=ACME).json()["session_id"]

        for question in ("first", "second"):
            events = parse_sse(
                self.stream({"question": question, "session_id": session_id}).text
            )
            self.assertEqual(session_id, events[-1][1]["session_id"])

        self.assertEqual(
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "Hello"},
            ],
            self.classic.calls[1]["history"],
        )

    def test_errors_before_the_stream_are_plain_http_errors(self):
        self.assertEqual(401, self.stream({"question": "q"}, headers={}).status_code)
        response = self.stream({"question": "q", "session_id": "missing"})
        self.assertEqual(404, response.status_code)
        self.assertEqual("session_not_found", response.json()["error"]["code"])

    def test_a_failure_mid_stream_ends_with_an_error_event_and_commits_nothing(self):
        session_id = self.client.post("/v1/sessions", headers=ACME).json()["session_id"]
        client = self.make_client(classic=FakePipeline(error=ConnectionError("down")))

        response = self.stream(
            {"question": "q", "session_id": session_id}, client=client
        )

        events = parse_sse(response.text)
        self.assertEqual(["sources", "delta", "error"], [name for name, _ in events])
        self.assertEqual("upstream_unavailable", events[-1][1]["code"])
        self.assertEqual(response.headers["x-request-id"], events[-1][1]["request_id"])
        history = self.client.get(f"/v1/sessions/{session_id}", headers=ACME).json()
        self.assertEqual([], history["messages"])
        # The session lock was released: the next turn is accepted.
        self.assertEqual(
            200,
            self.stream({"question": "q", "session_id": session_id}).status_code,
        )


if __name__ == "__main__":
    unittest.main()
