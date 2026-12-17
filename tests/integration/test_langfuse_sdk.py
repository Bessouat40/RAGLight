"""Trace real pipelines through the real Langfuse SDK into memory.

The unit tests use a fake client; this checks the SDK contract itself and
that async entry points, which run work in worker threads, keep every span
of one request in one trace under the right parent.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from uuid import uuid4

from raglight import RAGPipeline
from raglight.agentic import AgenticPipeline
from raglight.models import Document

try:
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
except ModuleNotFoundError:  # pragma: no cover - the langfuse extra is optional
    Langfuse = None


class Embeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


class Store:
    def similarity_search(self, question, k=5, *, retrieval_filter=None):
        return [Document("context", {"source": "guide.md"})]


class LLM:
    def generate(self, input):
        memory = input.get("memory")
        if memory is None:
            return "answer"
        if not memory["evidence"]:
            return json.dumps(
                {"type": "tool", "tool_name": "retrieve", "arguments": {"query": "x"}}
            )
        return json.dumps({"type": "final", "answer": "done [1]"})

    def generate_streaming(self, input):
        yield from ("an", "swer")


async def collect(stream):
    return [chunk async for chunk in stream]


@unittest.skipIf(Langfuse is None, "requires the langfuse extra")
class LangfuseSDKTracingTests(unittest.TestCase):
    def setUp(self):
        from raglight.integrations.langfuse import LangfuseTracer

        # The SDK caches its resources per public key, so each test uses its
        # own key and an explicit provider that exports nowhere but memory.
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.client = Langfuse(
            public_key=f"pk-lf-{uuid4()}",
            secret_key="sk-lf-test",
            base_url="http://127.0.0.1:9",
            tracer_provider=provider,
            span_exporter=InMemorySpanExporter(),
        )
        self.tracer = LangfuseTracer(client=self.client)

    def tree(self, run):
        self.exporter.clear()
        response = run()
        self.tracer.flush()
        spans = self.exporter.get_finished_spans()
        names = {span.context.span_id: span.name for span in spans}
        edges = sorted(
            (span.name, names.get(span.parent.span_id) if span.parent else None)
            for span in spans
        )
        return response, {span.context.trace_id for span in spans}, edges

    def test_classic_entry_points_nest_spans_in_one_trace(self):
        pipeline = RAGPipeline(
            llm=LLM(), embeddings=Embeddings(), vector_store=Store(), tracer=self.tracer
        )
        runs = {
            "raglight.rag": (
                lambda: pipeline.generate("q"),
                lambda: asyncio.run(pipeline.agenerate("q")),
            ),
            "raglight.rag.stream": (
                lambda: list(pipeline.stream("q")),
                lambda: asyncio.run(collect(pipeline.astream("q"))),
                lambda: asyncio.run(collect(pipeline.create_session().astream("q"))),
            ),
        }
        for root, entry_points in runs.items():
            for run in entry_points:
                with self.subTest(root=root):
                    response, traces, edges = self.tree(run)
                    self.assertEqual(1, len(traces))
                    self.assertEqual(
                        sorted(
                            [
                                (root, None),
                                ("raglight.generation", root),
                                ("raglight.retrieval", root),
                            ]
                        ),
                        edges,
                    )
                    if root == "raglight.rag":
                        self.assertEqual(
                            response.trace_id.replace("-", ""),
                            format(next(iter(traces)), "032x"),
                        )

    def test_agentic_entry_points_nest_decisions_and_tools_in_one_trace(self):
        pipeline = AgenticPipeline(
            llm=LLM(), embeddings=Embeddings(), vector_store=Store(), tracer=self.tracer
        )
        for run in (
            lambda: pipeline.generate("q"),
            lambda: asyncio.run(pipeline.agenerate("q")),
            lambda: asyncio.run(pipeline.create_session().agenerate("q")),
        ):
            with self.subTest():
                _, traces, edges = self.tree(run)
                self.assertEqual(1, len(traces))
                self.assertEqual(
                    [
                        ("raglight.agentic", None),
                        ("raglight.agentic.decision", "raglight.agentic"),
                        ("raglight.agentic.decision", "raglight.agentic"),
                        ("raglight.tool.retrieve", "raglight.agentic"),
                    ],
                    edges,
                )


if __name__ == "__main__":
    unittest.main()
