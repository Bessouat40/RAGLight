"""Unit tests for the default planner's bounded working memory."""

from __future__ import annotations

import unittest

from raglight.agentic import (
    AgentContext,
    AgentDecision,
    AgenticPipeline,
    AgentStep,
    LLMPlannerAgent,
    ToolObservation,
    ToolSpec,
)
from raglight.models import Document

GUIDE = "/kb/guide.md"


class RecordingLLM:
    def __init__(self, *responses):
        self.inputs = []
        self.responses = list(responses)

    def generate(self, input):
        self.inputs.append(input)
        if self.responses:
            return self.responses.pop(0)
        return '{"type":"final","answer":"done"}'

    def generate_streaming(self, input):
        yield self.generate(input)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


def chunk(text, index):
    return Document(
        text, {"source": GUIDE, "chunk_index": index, "content_hash": "hidden"}
    )


def step(number, tool, arguments, *, content="", sources=(), citations=(), **extra):
    return AgentStep(
        number,
        AgentDecision.call_tool(tool, arguments),
        ToolObservation(
            tool_name=tool,
            content=content,
            sources=sources,
            citations=citations,
            **extra,
        ),
    )


TOOLS = (
    ToolSpec("retrieve", "Search.", {}),
    ToolSpec("read_document", "Read.", {}),
    ToolSpec("describe_knowledge_base", "Describe.", {}),
)


def decide(steps, **planner_options):
    llm = RecordingLLM()
    LLMPlannerAgent(llm, **planner_options).decide(
        AgentContext(question="How are refunds approved?", tools=TOOLS, steps=steps)
    )
    return llm.inputs[0]


ONE = chunk("Refunds need a ticket.", 0)
TWO = chunk("Managers approve refunds above 500 euros.", 1)
THREE = chunk("Approvals are logged.", 2)


class ActionLogTests(unittest.TestCase):
    def test_each_step_is_one_line_with_its_arguments_and_outcome(self):
        payload = decide(
            [
                step(
                    1,
                    "retrieve",
                    {"query": "refund approval"},
                    content="[1] ...\n[2] ...",
                    sources=[ONE, TWO],
                    citations=[1, 2],
                ),
                step(
                    2,
                    "read_document",
                    {"source": GUIDE, "start": 1, "count": 2},
                    content="...",
                    sources=[TWO, THREE],
                    citations=[2, 3],
                ),
                step(3, "retrieve", {"query": "manager limit"}),
                step(
                    4,
                    "weather",
                    {"city": "Paris"},
                    content="TimeoutError: upstream timed out",
                    is_error=True,
                ),
                step(
                    5,
                    "read_document",
                    {"source": "/kb/missing.md"},
                    content="No accessible document has source '/kb/missing.md'.",
                ),
            ]
        )

        self.assertEqual(
            [
                '1. retrieve {"query": "refund approval"} -> [1] [2]',
                '2. read_document {"source": "/kb/guide.md", "start": 1, "count": 2}'
                " -> [2] [3] (1 already seen)",
                '3. retrieve {"query": "manager limit"} -> no results',
                '4. weather {"city": "Paris"} -> failed: TimeoutError: upstream timed out',
                '5. read_document {"source": "/kb/missing.md"} -> '
                "No accessible document has source '/kb/missing.md'.",
            ],
            payload["memory"]["actions"],
        )
        prompt = payload["question"]
        self.assertIn("Actions so far:\n1. retrieve", prompt)
        self.assertNotIn("steps", payload)

    def test_an_empty_run_says_so(self):
        self.assertIn("Actions so far:\n(none yet)", decide([])["question"])


class EvidenceTests(unittest.TestCase):
    def test_each_chunk_is_shown_once_with_metadata_but_no_hash(self):
        payload = decide(
            [
                step(
                    1,
                    "retrieve",
                    {"query": "a"},
                    content="x",
                    sources=[ONE, TWO],
                    citations=[1, 2],
                ),
                step(
                    2,
                    "retrieve",
                    {"query": "b"},
                    content="x",
                    sources=[TWO],
                    citations=[2],
                ),
            ]
        )

        prompt = payload["question"]
        self.assertEqual(1, prompt.count("Managers approve refunds above 500 euros."))
        self.assertIn(
            '[2] {"source": "/kb/guide.md", "chunk_index": 1}\n'
            "Managers approve refunds above 500 euros.",
            prompt,
        )
        self.assertNotIn("content_hash", prompt)
        self.assertEqual(
            [1, 2], [item["citation"] for item in payload["memory"]["evidence"]]
        )

    def test_builtin_source_listings_are_not_repeated_as_results(self):
        payload = decide(
            [
                step(
                    1,
                    "retrieve",
                    {"query": "a"},
                    content="[1] RETRIEVE LISTING",
                    sources=[ONE],
                    citations=[1],
                )
            ]
        )

        self.assertNotIn("RETRIEVE LISTING", payload["question"])
        self.assertEqual([], payload["memory"]["results"])


class OtherResultTests(unittest.TestCase):
    def test_sourceless_results_are_kept_and_repeated_calls_keep_the_latest(self):
        payload = decide(
            [
                step(1, "describe_knowledge_base", {}, content="OLD OVERVIEW " * 30),
                step(
                    2,
                    "lookup",
                    {"id": 7},
                    content="Record 7 is approved. " * 20,
                    sources=[Document("external record")],
                    citations=[1],
                ),
                step(3, "describe_knowledge_base", {}, content="NEW OVERVIEW " * 30),
            ]
        )

        prompt = payload["question"]
        self.assertNotIn("OLD OVERVIEW", prompt)
        self.assertIn("Step 3 (describe_knowledge_base):\nNEW OVERVIEW", prompt)
        self.assertIn("Step 2 (lookup):\nRecord 7 is approved.", prompt)
        self.assertIn("[1]\nexternal record", prompt)
        self.assertEqual(
            [2, 3], [item["step"] for item in payload["memory"]["results"]]
        )


class BudgetTests(unittest.TestCase):
    def test_oldest_items_are_shortened_first_and_actions_are_kept(self):
        old = chunk("old " * 400, 0)
        new = chunk("new " * 400, 1)
        payload = decide(
            [
                step(
                    1,
                    "retrieve",
                    {"query": "a"},
                    content="x",
                    sources=[old],
                    citations=[1],
                ),
                step(
                    2,
                    "retrieve",
                    {"query": "b"},
                    content="x",
                    sources=[new],
                    citations=[2],
                ),
            ],
            max_context_chars=2000,
        )

        evidence = {item["citation"]: item for item in payload["memory"]["evidence"]}
        self.assertTrue(evidence[1]["omitted"])
        self.assertFalse(evidence[2]["omitted"])
        self.assertIn("text omitted", payload["question"])
        self.assertIn("new " * 400, payload["question"])
        self.assertEqual(2, len(payload["memory"]["actions"]))

    def test_everything_is_shortened_when_even_the_newest_item_is_too_large(self):
        payload = decide(
            [
                step(
                    1,
                    "retrieve",
                    {"query": "a"},
                    content="x",
                    sources=[chunk("huge " * 5000, 0)],
                    citations=[1],
                )
            ],
            max_context_chars=2000,
        )

        self.assertTrue(payload["memory"]["evidence"][0]["omitted"])
        self.assertLess(len(payload["question"]), 6000)

    def test_budget_is_validated(self):
        with self.assertRaisesRegex(ValueError, "max_context_chars"):
            LLMPlannerAgent(RecordingLLM(), max_context_chars=0)

    def test_pipeline_passes_its_budget_to_the_default_planner(self):
        class Store:
            def similarity_search(self, question, k=5, *, retrieval_filter=None):
                return [chunk(f"{question} " * 400, 0)]

        llm = RecordingLLM(
            '{"type":"tool","tool_name":"retrieve","arguments":{"query":"one"}}',
            '{"type":"tool","tool_name":"retrieve","arguments":{"query":"two"}}',
        )
        AgenticPipeline(
            llm=llm,
            embeddings=FakeEmbeddings(),
            vector_store=Store(),
            max_context_chars=2500,
        ).generate("question")

        evidence = llm.inputs[2]["memory"]["evidence"]
        self.assertEqual([True, False], [item["omitted"] for item in evidence])

        with self.assertRaisesRegex(ValueError, "max_context_chars"):
            AgenticPipeline(
                llm=llm,
                embeddings=FakeEmbeddings(),
                vector_store=Store(),
                max_context_chars=0,
            )

    def test_shortening_never_expands_block_longer_than_original_text(self):
        # 220 chars exceeds _PREVIEW_CHARS (200), but adding the 62-char omission note
        # would produce a longer rendered block (~269 chars) instead of saving space.
        text = "a" * 220
        payload = decide(
            [
                step(
                    1,
                    "retrieve",
                    {"query": "a"},
                    content="x",
                    sources=[chunk(text, 0)],
                    citations=[1],
                )
            ],
            max_context_chars=100,
        )

        item = payload["memory"]["evidence"][0]
        self.assertFalse(item["omitted"])
        self.assertEqual(item["text"], text)


if __name__ == "__main__":
    unittest.main()
