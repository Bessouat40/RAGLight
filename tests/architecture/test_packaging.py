"""Packaging guardrails for the lightweight v4 core."""

from __future__ import annotations

from pathlib import Path
import tomllib
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as project_file:
            cls.configuration = tomllib.load(project_file)
            cls.project = cls.configuration["project"]

    def test_project_declares_its_build_backend(self):
        self.assertEqual(
            "setuptools.build_meta",
            self.configuration["build-system"]["build-backend"],
        )

    def test_development_group_does_not_depend_on_the_project_itself(self):
        development_dependencies = self.configuration["dependency-groups"]["dev"]

        self.assertNotIn("raglight", development_dependencies)

    def test_core_has_no_mandatory_third_party_dependencies(self):
        self.assertEqual([], self.project["dependencies"])

    def test_integrations_have_named_extras(self):
        extras = self.project["optional-dependencies"]

        self.assertEqual(
            {
                "agentic-mcp",
                "bedrock",
                "chroma",
                "documents",
                "gemini",
                "huggingface",
                "langfuse",
                "mistral",
                "ollama",
                "openai",
                "qdrant",
                "server",
                "server-redis",
            },
            set(extras),
        )

    def test_mcp_sdk_is_owned_only_by_the_agentic_mcp_extra(self):
        extras = self.project["optional-dependencies"]

        self.assertTrue(
            any(
                requirement.startswith("mcp>=") for requirement in extras["agentic-mcp"]
            )
        )
        for name, requirements in extras.items():
            if name == "agentic-mcp":
                continue
            with self.subTest(extra=name):
                self.assertFalse(
                    any(
                        requirement.split(">", 1)[0] == "mcp"
                        for requirement in requirements
                    )
                )

    def test_the_only_console_entry_point_is_the_v4_cli(self):
        self.assertEqual({"raglight": "raglight.cli:main"}, self.project["scripts"])

    def test_the_http_stack_is_owned_only_by_the_server_extras(self):
        extras = self.project["optional-dependencies"]
        owners = {
            name
            for name, requirements in extras.items()
            if any(
                requirement.startswith(("fastapi", "uvicorn", "redis"))
                for requirement in requirements
            )
        }

        self.assertEqual({"server", "server-redis"}, owners)

    def test_vector_store_extras_do_not_bundle_document_processing(self):
        extras = self.project["optional-dependencies"]
        document_dependencies = {
            "langchain-core",
            "langchain-text-splitters",
            "pymupdf",
            "sentence-transformers",
        }

        for extra in ("chroma", "qdrant"):
            with self.subTest(extra=extra):
                dependency_names = {
                    requirement.split(">", 1)[0].split("=", 1)[0]
                    for requirement in extras[extra]
                }
                self.assertTrue(document_dependencies.isdisjoint(dependency_names))


if __name__ == "__main__":
    unittest.main()
