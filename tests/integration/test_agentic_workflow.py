"""Integration coverage for the built-in agent planner and retrieval tool."""

from __future__ import annotations

import unittest

from raglight.agentic import AgenticPipeline, AgentStepLimitError
from raglight.models import Document


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


class InMemoryStore:
    def similarity_search(self, question, k=5):
        return [Document("RAGLight has separate classic and agentic APIs.")]


class PlanningLLM:
    def __init__(self):
        self.calls = []

    def generate(self, input):
        self.calls.append(input)
        if len(self.calls) == 1:
            return '{"type":"tool","tool_name":"retrieve","arguments":{"query":"RAGLight APIs"}}'
        return '{"type":"final","answer":"The APIs are separate."}'

    def generate_streaming(self, input):
        yield self.generate(input)


class AgenticWorkflowIntegrationTests(unittest.TestCase):
    def test_default_planner_retrieves_context_and_finishes(self):
        llm = PlanningLLM()
        pipeline = AgenticPipeline(
            llm=llm,
            embeddings=FakeEmbeddings(),
            vector_store=InMemoryStore(),
            max_steps=3,
        )

        response = pipeline.generate("How are the APIs organized?")

        self.assertEqual("The APIs are separate.", response.answer)
        self.assertEqual(1, len(response.sources))
        self.assertIn(
            "RAGLight has separate", llm.calls[1]["steps"][0]["observation"]["content"]
        )
        self.assertEqual("final", response.metadata["termination"])

    def test_bad_decision_is_reported_and_final_step_uses_retrieved_evidence(self):
        class RecoveringLLM(PlanningLLM):
            def generate(self, input):
                self.calls.append(input)
                return (
                    '{"type":"final","answer":null}',
                    '{"type":"tool","tool_name":"retrieve","arguments":{"query":"RAGLight"}}',
                    '{"type":"final","answer":"The APIs are separate."}',
                )[len(self.calls) - 1]

        class SourcedStore:
            def similarity_search(self, question, k=5):
                return [Document("Evidence from the docs.", {"source": "guide.md"})]

        llm = RecoveringLLM()
        pipeline = AgenticPipeline(
            llm=llm,
            embeddings=FakeEmbeddings(),
            vector_store=SourcedStore(),
            max_steps=3,
        )

        response = pipeline.generate("How are the APIs organized?")

        self.assertEqual("The APIs are separate.", response.answer)
        self.assertEqual(3, response.metadata["steps"])
        self.assertEqual("failed", response.events[0].status)
        self.assertIn("answer", llm.calls[1]["question"])
        self.assertIn("Previous decision was invalid", llm.calls[1]["question"])
        final_prompt = llm.calls[2]["question"]
        self.assertIn("Do not call a tool", final_prompt)
        self.assertIn("guide.md", final_prompt)
        self.assertEqual(1, final_prompt.count("Evidence from the docs."))
        self.assertEqual("guide.md", response.sources[0].metadata["source"])

    def test_default_planner_cannot_execute_a_tool_on_the_final_step(self):
        llm = PlanningLLM()
        pipeline = AgenticPipeline(
            llm=llm,
            embeddings=FakeEmbeddings(),
            vector_store=InMemoryStore(),
            max_steps=1,
        )

        with self.assertRaises(AgentStepLimitError) as raised:
            pipeline.generate("Answer in one step")

        self.assertEqual(1, len(llm.calls))
        self.assertEqual(
            [("agent_decision", "failed")],
            [(event.stage, event.status) for event in raised.exception.events],
        )


if __name__ == "__main__":
    unittest.main()
