"""Agent exploration tools over ingested Chroma and Qdrant collections."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest

from raglight import RAGPipeline
from raglight.agentic import AgentDecision, AgenticPipeline
from raglight.integrations import IntegrationRegistry
from raglight.integrations.chroma import ChromaVectorStore
from raglight.integrations.qdrant import QdrantVectorStore
from raglight.models import Document, FolderSource


class ConstantEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class LineProcessor:
    def process(self, file_path, chunk_size, chunk_overlap):
        path = Path(file_path)
        return {
            "chunks": [
                Document(line, {"topic": path.stem})
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
        }


class UnusedLLM:
    def generate(self, input):
        raise AssertionError("the scripted agent replaces the planner")

    def generate_streaming(self, input):
        raise AssertionError("the scripted agent replaces the planner")


class ScriptedAgent:
    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.contexts = []

    def decide(self, context):
        self.contexts.append(context)
        return self.decisions.pop(0)


class AgenticExplorationIntegrationTests(unittest.TestCase):
    def test_agent_describes_searches_and_reads_an_ingested_collection(self):
        registries = IntegrationRegistry("document processor")
        registries.register("txt", LineProcessor)
        for provider in (ChromaVectorStore, QdrantVectorStore):
            with (
                self.subTest(provider=provider.__name__),
                tempfile.TemporaryDirectory() as directory,
                ExitStack() as cleanup,
            ):
                root = Path(directory)
                store = provider(
                    collection_name="exploration",
                    embeddings_model=ConstantEmbeddings(),
                    persist_directory=str(root / "store"),
                )
                if isinstance(store, QdrantVectorStore):
                    cleanup.callback(store.client.close)
                files = root / "files"
                files.mkdir()
                billing = files / "billing.txt"
                billing.write_text(
                    "\n".join(f"billing line {i}" for i in range(6)), encoding="utf-8"
                )
                (files / "setup.txt").write_text("setup line 0", encoding="utf-8")
                RAGPipeline(
                    llm=UnusedLLM(),
                    embeddings=ConstantEmbeddings(),
                    vector_store=store,
                    document_processors=registries,
                ).ingest([FolderSource(path=files)])

                agent = ScriptedAgent(
                    AgentDecision.call_tool("describe_knowledge_base", {}),
                    AgentDecision.call_tool(
                        "retrieve",
                        {"query": "line", "filter": {"topic": "billing"}, "top_k": 3},
                    ),
                    AgentDecision.call_tool(
                        "read_document",
                        {"source": str(billing), "start": 2, "count": 3},
                    ),
                    AgentDecision.final("done"),
                )
                AgenticPipeline(
                    llm=UnusedLLM(),
                    embeddings=ConstantEmbeddings(),
                    vector_store=store,
                    agent=agent,
                    max_steps=4,
                ).generate("How does billing work?")

                described, retrieved, read = (
                    step.observation for step in agent.contexts[-1].steps
                )
                self.assertIn(f"{billing}: 6 chunks", described.content)
                self.assertIn("topic: ", described.content)
                self.assertEqual(
                    {"billing"}, {s.metadata["topic"] for s in retrieved.sources}
                )
                self.assertEqual(
                    ["billing line 2", "billing line 3", "billing line 4"],
                    [s.page_content for s in read.sources],
                )


if __name__ == "__main__":
    unittest.main()
