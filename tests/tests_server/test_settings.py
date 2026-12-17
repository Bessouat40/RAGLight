"""Server configuration: files, environment overrides, secrets, validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import textwrap
import unittest

from raglight.server.settings import ServerSettings


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


YAML = textwrap.dedent("""
    pipeline:
      top_k: 4
      llm: {name: ollama, options: {model_name: "qwen3.5:4b"}}
      embeddings: {name: ollama, options: {model_name: nomic-embed-text}}
      vector_store:
        name: qdrant
        options: {collection_name: docs, persist_directory: ./store}
    agent:
      max_steps: 5
    auth:
      api_keys:
        - name: acme-app
          key: ${ACME_KEY}
          scope: {tenant: acme}
          roles: [query, ingest]
        - name: ops
          key_sha256: "%s"
          roles: [admin]
    sessions:
      backend: redis
      redis_url: redis://cache:6379/0
    http:
      port: 8080
    """ % sha256("ops-secret"))


class ServerSettingsTests(unittest.TestCase):
    def load(self, text, env=None, suffix=".yaml"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"raglight{suffix}"
            path.write_text(text, encoding="utf-8")
            return ServerSettings.from_file(path, env=env or {})

    def test_a_yaml_file_configures_every_section(self):
        settings = self.load(YAML, env={"ACME_KEY": "acme-secret"})

        self.assertEqual(4, settings.pipeline.top_k)
        self.assertEqual("qdrant", settings.pipeline.vector_store.name)
        self.assertEqual(5, settings.agent.max_steps)
        self.assertEqual("redis", settings.sessions.backend)
        self.assertEqual("redis://cache:6379/0", settings.sessions.redis_url)
        self.assertEqual(8080, settings.http.port)
        acme, ops = settings.auth.api_keys
        self.assertEqual(("acme-app", {"tenant": "acme"}), (acme.name, acme.scope))
        self.assertEqual(frozenset({"query", "ingest"}), acme.roles)
        self.assertEqual(sha256("acme-secret"), acme.key_sha256)
        self.assertEqual(sha256("ops-secret"), ops.key_sha256)
        self.assertEqual({}, ops.scope)

    def test_plaintext_keys_are_never_kept(self):
        settings = self.load(YAML, env={"ACME_KEY": "acme-secret"})

        self.assertNotIn("acme-secret", repr(settings))

    def test_environment_variables_override_nested_values(self):
        settings = self.load(
            YAML,
            env={
                "ACME_KEY": "k",
                "RAGLIGHT__HTTP__PORT": "9000",
                "RAGLIGHT__AGENT__ENABLED": "false",
                "RAGLIGHT__PIPELINE__LLM__OPTIONS__MODEL_NAME": "llama3.1:8b",
                "UNRELATED": "x",
            },
        )

        self.assertEqual(9000, settings.http.port)
        self.assertFalse(settings.agent.enabled)
        self.assertEqual("llama3.1:8b", settings.pipeline.llm.options["model_name"])

    def test_a_missing_secret_names_the_variable(self):
        with self.assertRaisesRegex(ValueError, "ACME_KEY"):
            self.load(YAML)

    def test_defaults_need_only_the_pipeline(self):
        settings = ServerSettings.from_mapping(
            {"pipeline": {"llm": {"name": "ollama"}}}, env={}
        )

        self.assertTrue(settings.agent.enabled)
        self.assertEqual("memory", settings.sessions.backend)
        self.assertEqual(10, settings.sessions.max_history_turns)
        self.assertEqual(("127.0.0.1", 8000), (settings.http.host, settings.http.port))
        self.assertEqual((), settings.auth.api_keys)
        self.assertFalse(settings.auth.allow_anonymous)
        self.assertEqual(Path("raglight-data"), settings.ingestion.data_dir)

    def test_toml_and_json_files_are_accepted(self):
        toml = "[pipeline]\ntop_k = 2\n[http]\nport = 7000\n"
        self.assertEqual(7000, self.load(toml, suffix=".toml").http.port)
        self.assertEqual(
            2, self.load('{"pipeline": {"top_k": 2}}', suffix=".json").pipeline.top_k
        )

    def test_invalid_values_are_reported_with_their_location(self):
        cases = {
            "unknown section": (
                {"cache": {}},
                "unknown server settings section: cache",
            ),
            "unknown field": ({"http": {"prot": 1}}, "http: unknown field prot"),
            "bad backend": ({"sessions": {"backend": "disk"}}, "sessions.backend"),
            "redis without url": ({"sessions": {"backend": "redis"}}, "redis_url"),
            "bad role": (
                {"auth": {"api_keys": [{"name": "a", "key": "k", "roles": ["root"]}]}},
                "unknown role root",
            ),
            "key and hash": (
                {
                    "auth": {
                        "api_keys": [
                            {"name": "a", "key": "k", "key_sha256": sha256("k")}
                        ]
                    }
                },
                "exactly one of key or key_sha256",
            ),
            "duplicate key": (
                {
                    "auth": {
                        "api_keys": [
                            {"name": "a", "key": "k"},
                            {"name": "b", "key": "k"},
                        ]
                    }
                },
                "same key",
            ),
            "scope value": (
                {"auth": {"api_keys": [{"name": "a", "key": "k", "scope": {"t": []}}]}},
                "scope",
            ),
            "port": ({"http": {"port": 0}}, "http.port"),
        }
        for name, (value, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                ServerSettings.from_mapping(value, env={})

    def test_the_config_path_can_come_from_the_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conf.yaml"
            path.write_text("http: {port: 6000}\n", encoding="utf-8")

            settings = ServerSettings.load(env={"RAGLIGHT_CONFIG": str(path)})

        self.assertEqual(6000, settings.http.port)

    def test_without_a_file_the_environment_alone_configures_the_server(self):
        settings = ServerSettings.load(
            env={
                "RAGLIGHT__PIPELINE__LLM__NAME": "openai",
                "RAGLIGHT__HTTP__HOST": "0.0.0.0",
            }
        )

        self.assertEqual("openai", settings.pipeline.llm.name)
        self.assertEqual("0.0.0.0", settings.http.host)


class LimitSettingsTests(unittest.TestCase):
    def test_generation_limits_have_production_defaults(self):
        limits = ServerSettings.from_mapping(
            {"auth": {"allow_anonymous": True}}, env={}
        ).limits

        self.assertEqual(
            (120.0, 60.0, 30.0, 15.0, 8),
            (
                limits.generation_timeout_seconds,
                limits.first_token_timeout_seconds,
                limits.stream_idle_timeout_seconds,
                limits.keepalive_seconds,
                limits.max_concurrent_generations,
            ),
        )

    def test_limits_accept_numbers_from_files_and_environment(self):
        limits = ServerSettings.from_mapping(
            {
                "auth": {"allow_anonymous": True},
                "limits": {"generation_timeout_seconds": 300},
            },
            env={"RAGLIGHT__LIMITS__STREAM_IDLE_TIMEOUT_SECONDS": "2.5"},
        ).limits

        self.assertEqual(
            (300.0, 2.5),
            (limits.generation_timeout_seconds, limits.stream_idle_timeout_seconds),
        )

    def test_invalid_limits_name_their_field(self):
        for raw, message in (
            ({"generation_timeout_seconds": 0}, "limits.generation_timeout_seconds"),
            ({"keepalive_seconds": "soon"}, "limits.keepalive_seconds"),
            ({"max_concurrent_generations": 0}, "limits.max_concurrent_generations"),
            ({"timeout": 1}, "limits: unknown field timeout"),
        ):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, message):
                    ServerSettings.from_mapping(
                        {"auth": {"allow_anonymous": True}, "limits": raw}, env={}
                    )


class LexicalSearchWorkersTests(unittest.TestCase):
    def settings(self, search_type, workers):
        return ServerSettings.from_mapping(
            {
                "auth": {"allow_anonymous": True},
                "pipeline": {
                    "vector_store": {
                        "name": "qdrant",
                        "options": {"collection_name": "c", "search_type": search_type},
                    }
                },
                "sessions": {"backend": "redis", "redis_url": "redis://cache/0"},
                "http": {"workers": workers},
            },
            env={},
        )

    def test_lexical_indexes_are_per_process_so_one_worker_is_required(self):
        for search_type in ("bm25", "hybrid"):
            with self.subTest(search_type=search_type):
                with self.assertRaisesRegex(ValueError, "search_type: semantic"):
                    self.settings(search_type, workers=2)
                self.settings(search_type, workers=1)
        self.settings("semantic", workers=4)


if __name__ == "__main__":
    unittest.main()
