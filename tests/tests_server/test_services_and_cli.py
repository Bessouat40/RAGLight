"""Building services from settings, the ASGI factory, logs, and the CLI."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from raglight.cli import main
from raglight.integrations import IntegrationRegistry
from raglight.registry import IntegrationRegistries
from raglight.server.jobs import MemoryJobStore, RedisJobStore
from raglight.server.logs import JsonFormatter
from raglight.server.services import build_services
from raglight.server.sessions import MemorySessionStore, RedisSessionStore
from raglight.server.settings import ServerSettings


class LLM:
    def __init__(self, **options):
        self.options = options

    def generate(self, input):
        return "answer"

    def generate_streaming(self, input):
        yield "answer"


class Embeddings:
    def __init__(self, **options):
        self.options = options

    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


class Store:
    def __init__(self, *, embeddings_model, **options):
        self.embeddings_model = embeddings_model
        self.options = options

    def similarity_search(self, question, k=5, *, retrieval_filter=None):
        return []


def registries():
    def registry(category, name, factory):
        value = IntegrationRegistry(category)
        value.register(name, factory)
        return value

    return IntegrationRegistries(
        llms=registry("llm", "fake", LLM),
        embeddings=registry("embeddings", "fake", Embeddings),
        vector_stores=registry("vector store", "fake", Store),
        rerankers=IntegrationRegistry("reranker"),
        document_processors=IntegrationRegistry("document processor"),
    )


def settings(**overrides):
    value = {
        "pipeline": {
            "top_k": 3,
            "llm": {"name": "fake", "options": {"model_name": "m"}},
            "embeddings": {"name": "fake"},
            "vector_store": {"name": "fake", "options": {"collection_name": "c"}},
        },
        "auth": {"api_keys": [{"name": "a", "key": "k"}]},
    }
    for section, fields in overrides.items():
        value.setdefault(section, {}).update(fields)
    return ServerSettings.from_mapping(value, env={})


class BuildServicesTests(unittest.TestCase):
    def test_both_pipelines_share_one_set_of_components(self):
        services = build_services(settings(), registries=registries())

        self.assertEqual({"model_name": "m"}, services.classic._llm.options)
        self.assertIs(services.classic._llm, services.agentic._planner._llm)
        self.assertIs(services.vector_store, services.agentic._vector_store)
        self.assertIs(
            services.classic._embeddings, services.vector_store.embeddings_model
        )
        self.assertEqual({"collection_name": "c"}, services.vector_store.options)
        self.assertEqual(3, services.agentic._top_k)
        self.assertIsInstance(services.sessions, MemorySessionStore)
        self.assertIsInstance(services.documents.jobs, MemoryJobStore)

    def test_the_agent_can_be_disabled_and_sessions_moved_to_redis(self):
        services = build_services(
            settings(
                agent={"enabled": False},
                sessions={"backend": "redis", "redis_url": "redis://localhost:1/0"},
            ),
            registries=registries(),
        )

        self.assertIsNone(services.agentic)
        self.assertIsInstance(services.sessions, RedisSessionStore)
        self.assertIsInstance(services.documents.jobs, RedisJobStore)

    def test_missing_components_are_named(self):
        incomplete = ServerSettings.from_mapping(
            {"auth": {"allow_anonymous": True}, "pipeline": {"llm": {"name": "fake"}}},
            env={},
        )
        with self.assertRaisesRegex(
            ValueError, "pipeline.embeddings, pipeline.vector_store"
        ):
            build_services(incomplete, registries=registries())

    def test_several_workers_require_shared_sessions(self):
        with self.assertRaisesRegex(ValueError, "sessions.backend: redis"):
            settings(http={"workers": 2})
        settings(
            http={"workers": 2},
            sessions={"backend": "redis", "redis_url": "redis://cache/0"},
        )


class JsonLogTests(unittest.TestCase):
    def test_records_become_one_json_object_with_their_extra_fields(self):
        record = logging.makeLogRecord(
            {
                "name": "raglight.server",
                "levelname": "INFO",
                "msg": "GET %s -> %s",
                "args": ("/health", 200),
                "request_id": "abc",
                "status": 200,
            }
        )

        entry = json.loads(JsonFormatter().format(record))

        self.assertEqual("GET /health -> 200", entry["message"])
        self.assertEqual(("abc", 200), (entry["request_id"], entry["status"]))
        self.assertEqual("INFO", entry["level"])


class CliTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in list(os.environ):
            if name.startswith("RAGLIGHT"):
                del os.environ[name]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / "raglight.yaml"
        self.config.write_text(
            "auth:\n  api_keys:\n    - {name: a, key: k}\nhttp: {port: 8100}\n",
            encoding="utf-8",
        )

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_check_validates_settings_with_command_line_overrides(self):
        code, out, _ = self.run_cli(
            "serve", "--config", str(self.config), "--port", "9100", "--check"
        )

        self.assertEqual(0, code)
        self.assertIn("127.0.0.1:9100", out)

    def test_invalid_settings_exit_with_a_readable_message(self):
        self.config.write_text("http: {port: 0}\n", encoding="utf-8")

        code, _, err = self.run_cli("serve", "--config", str(self.config), "--check")

        self.assertEqual(2, code)
        self.assertIn("http.port", err)

    def test_a_server_that_nobody_can_call_does_not_start(self):
        self.config.write_text("http: {port: 8100}\n", encoding="utf-8")

        code, _, err = self.run_cli("serve", "--config", str(self.config))

        self.assertEqual(2, code)
        self.assertIn("allow_anonymous", err)

    def test_serve_runs_the_asgi_factory_under_uvicorn(self):
        with patch("uvicorn.run") as run:
            code, _, _ = self.run_cli(
                "serve", "-c", str(self.config), "--host", "0.0.0.0"
            )

        self.assertEqual(0, code)
        args, options = run.call_args
        self.assertEqual(("raglight.server.asgi:create",), args)
        self.assertTrue(options["factory"])
        self.assertEqual(
            ("0.0.0.0", 8100, 1), (options["host"], options["port"], options["workers"])
        )
        self.assertEqual(
            self.config.resolve(), Path(os.environ["RAGLIGHT_CONFIG"]).resolve()
        )


if __name__ == "__main__":
    unittest.main()
