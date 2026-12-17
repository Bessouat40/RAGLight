"""Unit tests for agent tools that explore the knowledge base."""

from __future__ import annotations

import json
import unittest

from raglight.agentic import AgentDecision, AgenticPipeline, FunctionTool, ToolResult
from raglight.models import And, Document, Eq, In, MatchNone, Or


class FakeLLM:
    def generate(self, input):
        return '{"type":"final","answer":"done"}'

    def generate_streaming(self, input):
        yield self.generate(input)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


def matches(metadata, match):
    if match is None:
        return True
    if isinstance(match, And):
        return all(matches(metadata, child) for child in match.filters)
    if isinstance(match, Or):
        return any(matches(metadata, child) for child in match.filters)
    if isinstance(match, In):
        return metadata.get(match.field) in match.values
    return metadata.get(match.field) == match.value


GUIDE = "/kb/guide.md"
NOTES = "/kb/notes.md"


def chunk(text, source, index, **metadata):
    return Document(
        text,
        {"source": source, "chunk_index": index, "content_hash": "h", **metadata},
    )


class BrowsableStore:
    def __init__(self, documents=None):
        # Stored out of order: stores do not guarantee a reading order.
        self.documents = documents or [
            chunk("guide part three", GUIDE, 2, version=4),
            chunk("notes only part", NOTES, 0, version=3),
            chunk("guide part one", GUIDE, 0, version=4),
            chunk("guide part two", GUIDE, 1, version=4),
        ]
        self.searches = []
        self.lookups = []

    def similarity_search(self, question, k=5, *, retrieval_filter=None):
        self.searches.append((question, k, retrieval_filter))
        return [d for d in self.documents if matches(d.metadata, retrieval_filter)][:k]

    def get_documents(self, *, match=None, limit):
        self.lookups.append((match, limit))
        return [d for d in self.documents if matches(d.metadata, match)][:limit]


class SearchOnlyStore:
    def similarity_search(self, question, k=5, *, retrieval_filter=None):
        return []


class ScriptedAgent:
    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.contexts = []

    def decide(self, context):
        self.contexts.append(context)
        return self.decisions.pop(0)


def run(store, *decisions, retrieval_filter=None):
    agent = ScriptedAgent(*decisions, AgentDecision.final("done"))
    pipeline = AgenticPipeline(
        llm=FakeLLM(),
        embeddings=FakeEmbeddings(),
        vector_store=store,
        agent=agent,
        max_steps=len(decisions) + 1,
    )
    response = pipeline.generate("question", retrieval_filter=retrieval_filter)
    observations = [step.observation for step in agent.contexts[-1].steps]
    return response, observations


def call(tool, **arguments):
    return AgentDecision.call_tool(tool, arguments)


class ExplorationToolRegistrationTests(unittest.TestCase):
    def test_browsable_stores_get_exploration_tools(self):
        agent = ScriptedAgent(AgentDecision.final("done"))
        AgenticPipeline(
            llm=FakeLLM(),
            embeddings=FakeEmbeddings(),
            vector_store=BrowsableStore(),
            agent=agent,
        ).generate("question")

        self.assertEqual(
            ["describe_knowledge_base", "read_document", "retrieve"],
            [spec.name for spec in agent.contexts[0].tools],
        )

    def test_search_only_stores_keep_only_retrieval(self):
        agent = ScriptedAgent(AgentDecision.final("done"))
        AgenticPipeline(
            llm=FakeLLM(),
            embeddings=FakeEmbeddings(),
            vector_store=SearchOnlyStore(),
            agent=agent,
        ).generate("question")

        self.assertEqual(["retrieve"], [spec.name for spec in agent.contexts[0].tools])


class RetrieveFilterTests(unittest.TestCase):
    def test_agent_filter_narrows_search_by_metadata(self):
        store = BrowsableStore()
        response, _ = run(
            store,
            call("retrieve", query="part", filter={"source": GUIDE, "version": [3, 4]}),
        )

        self.assertEqual(
            And(Eq("source", GUIDE), In("version", (3, 4))), store.searches[0][2]
        )
        self.assertEqual(
            {GUIDE}, {source.metadata["source"] for source in response.sources}
        )

    def test_agent_filter_is_combined_with_the_caller_scope(self):
        store = BrowsableStore()
        scope = Eq("version", 3)
        run(
            store,
            call("retrieve", query="part", filter={"source": GUIDE}),
            retrieval_filter=scope,
        )

        self.assertEqual(And(scope, Eq("source", GUIDE)), store.searches[0][2])

    def test_invalid_agent_filter_is_reported_to_the_agent(self):
        store = BrowsableStore()
        for bad_filter in ("source", {"source": {"nested": 1}}):
            with self.subTest(filter=bad_filter):
                _, observations = run(
                    store, call("retrieve", query="part", filter=bad_filter)
                )
                self.assertTrue(observations[0].is_error)
                self.assertIn("filter", observations[0].content)

    def test_retrieved_chunks_show_their_metadata_without_hashes(self):
        _, observations = run(BrowsableStore(), call("retrieve", query="part", top_k=1))

        content = observations[0].content
        self.assertIn("guide part three", content)
        self.assertIn('"source": "/kb/guide.md"', content)
        self.assertIn('"chunk_index": 2', content)
        self.assertIn('"version": 4', content)
        self.assertNotIn("content_hash", content)


class DescribeKnowledgeBaseTests(unittest.TestCase):
    def test_lists_documents_and_metadata_fields(self):
        _, observations = run(BrowsableStore(), call("describe_knowledge_base"))

        observation = observations[0]
        self.assertFalse(observation.is_error)
        self.assertIn(f"{GUIDE}: 3 chunks", observation.content)
        self.assertIn(f"{NOTES}: 1 chunk", observation.content)
        self.assertIn("version: 4, 3", observation.content)
        self.assertNotIn("content_hash", observation.content)
        self.assertNotIn("chunk_index:", observation.content)
        self.assertEqual(
            {
                "scanned_chunks": 4,
                "truncated": False,
                "document_count": 2,
                "fields": ["version"],
            },
            dict(observation.metadata),
        )

    def test_only_describes_the_caller_scope(self):
        store = BrowsableStore()
        scope = Eq("version", 3)
        _, observations = run(
            store, call("describe_knowledge_base"), retrieval_filter=scope
        )

        self.assertEqual(scope, store.lookups[0][0])
        self.assertNotIn(GUIDE, observations[0].content)

    def test_reports_a_truncated_scan(self):
        documents = [chunk(f"c{i}", f"/kb/{i}.md", 0) for i in range(2001)]
        _, observations = run(
            BrowsableStore(documents), call("describe_knowledge_base")
        )

        self.assertTrue(observations[0].metadata["truncated"])
        self.assertIn("incomplete", observations[0].content)

    def test_match_none_scope_does_not_query_the_store(self):
        store = BrowsableStore()
        _, observations = run(
            store, call("describe_knowledge_base"), retrieval_filter=MatchNone()
        )

        self.assertEqual([], store.lookups)
        self.assertIn("empty", observations[0].content)


class ReadDocumentTests(unittest.TestCase):
    def test_reads_a_window_of_chunks_in_document_order(self):
        response, observations = run(
            BrowsableStore(), call("read_document", source=GUIDE, start=1, count=2)
        )

        content = observations[0].content
        self.assertIn("chunks 1-2 of 3", content)
        self.assertLess(
            content.index("guide part two"), content.index("guide part three")
        )
        self.assertNotIn("guide part one", content)
        self.assertEqual(
            ["guide part two", "guide part three"],
            [source.page_content for source in response.sources],
        )
        self.assertEqual(3, observations[0].metadata["total_chunks"])

    def test_reading_is_limited_to_the_caller_scope(self):
        store = BrowsableStore()
        scope = Eq("version", 3)
        _, observations = run(
            store, call("read_document", source=GUIDE), retrieval_filter=scope
        )

        self.assertEqual(And(scope, Eq("source", GUIDE)), store.lookups[0][0])
        self.assertIn("No accessible document", observations[0].content)
        self.assertEqual(0, observations[0].metadata["total_chunks"])

    def test_count_is_capped_and_arguments_are_validated(self):
        documents = [chunk(f"c{i}", GUIDE, i) for i in range(30)]
        _, observations = run(
            BrowsableStore(documents),
            call("read_document", source=GUIDE, count=100),
            call("read_document", source=""),
            call("read_document", source=GUIDE, start=-1),
        )

        self.assertIn("chunks 0-19 of 30", observations[0].content)
        self.assertTrue(observations[1].is_error)
        self.assertTrue(observations[2].is_error)

    def test_start_beyond_the_end_reports_the_document_length(self):
        _, observations = run(
            BrowsableStore(), call("read_document", source=GUIDE, start=10)
        )

        self.assertFalse(observations[0].is_error)
        self.assertIn("3 chunks", observations[0].content)


class PlannerObservationTests(unittest.TestCase):
    def test_tool_sources_already_in_content_are_not_repeated_to_the_llm(self):
        class RecordingLLM(FakeLLM):
            def __init__(self):
                self.inputs = []

            def generate(self, input):
                self.inputs.append(input)
                if len(self.inputs) == 1:
                    return json.dumps(
                        {
                            "type": "tool",
                            "tool_name": "read_document",
                            "arguments": {"source": NOTES},
                        }
                    )
                return super().generate(input)

        llm = RecordingLLM()
        AgenticPipeline(
            llm=llm, embeddings=FakeEmbeddings(), vector_store=BrowsableStore()
        ).generate("question")

        self.assertEqual(1, llm.inputs[1]["question"].count("notes only part"))


class CitationTests(unittest.TestCase):
    def test_each_chunk_keeps_one_citation_number_for_the_whole_run(self):
        response, observations = run(
            BrowsableStore(),
            call("retrieve", query="part", filter={"source": GUIDE}, top_k=2),
            call("read_document", source=GUIDE, start=1, count=2),
            call("retrieve", query="part", top_k=2),
        )

        first, read, again = observations
        # Stored order: three (index 2), then one (index 0), then two (index 1).
        self.assertIn("[1] ", first.content)
        self.assertIn("[2] ", first.content)
        self.assertEqual((1, 2), first.citations)
        self.assertEqual((3, 1), read.citations)
        self.assertLess(read.content.index("[3] "), read.content.index("[1] "))
        self.assertEqual((1, 4), again.citations)
        self.assertEqual(
            [
                "guide part three",
                "guide part one",
                "guide part two",
                "notes only part",
            ],
            [source.page_content for source in response.sources],
        )

    def test_custom_tool_sources_are_numbered_and_shown_to_the_planner(self):
        class RecordingLLM(FakeLLM):
            def __init__(self):
                self.inputs = []

            def generate(self, input):
                self.inputs.append(input)
                if len(self.inputs) == 1:
                    return json.dumps(
                        {"type": "tool", "tool_name": "lookup", "arguments": {}}
                    )
                return super().generate(input)

        tool = FunctionTool(
            "lookup",
            "Looks something up.",
            lambda arguments: ToolResult(
                "Found one record.", sources=[Document("external record")]
            ),
        )
        llm = RecordingLLM()
        response = AgenticPipeline(
            llm=llm,
            embeddings=FakeEmbeddings(),
            vector_store=SearchOnlyStore(),
            tools=[tool],
        ).generate("question")

        evidence = llm.inputs[1]["memory"]["evidence"]
        self.assertEqual(
            [(1, "external record")],
            [(item["citation"], item["text"]) for item in evidence],
        )
        self.assertEqual("external record", response.sources[0].page_content)

    def test_citations_in_the_final_answer_are_reported(self):
        agent = ScriptedAgent(
            call("retrieve", query="part", top_k=3),
            AgentDecision.final("Parts [3] and [1] agree [1]; [9] does not exist."),
        )
        response = AgenticPipeline(
            llm=FakeLLM(),
            embeddings=FakeEmbeddings(),
            vector_store=BrowsableStore(),
            agent=agent,
        ).generate("question")

        self.assertEqual([1, 3], response.metadata["cited_sources"])

    def test_grouped_citations_are_reported(self):
        agent = ScriptedAgent(
            call("retrieve", query="part", top_k=3),
            AgentDecision.final("Both hold [1, 3]; see also [2;1] but not [x, 2]."),
        )
        response = AgenticPipeline(
            llm=FakeLLM(),
            embeddings=FakeEmbeddings(),
            vector_store=BrowsableStore(),
            agent=agent,
        ).generate("question")

        self.assertEqual([1, 2, 3], response.metadata["cited_sources"])

    def test_default_step_budget_leaves_room_to_explore(self):
        response = AgenticPipeline(
            llm=FakeLLM(), embeddings=FakeEmbeddings(), vector_store=BrowsableStore()
        ).generate("question")

        self.assertEqual(6, response.metadata["max_steps"])


class PlannerStrategyTests(unittest.TestCase):
    def prompt(self, store, *, max_steps=6):
        class RecordingLLM(FakeLLM):
            def __init__(self):
                self.inputs = []

            def generate(self, input):
                self.inputs.append(input)
                return super().generate(input)

        llm = RecordingLLM()
        AgenticPipeline(
            llm=llm,
            embeddings=FakeEmbeddings(),
            vector_store=store,
            max_steps=max_steps,
        ).generate("question")
        return llm.inputs[0]["question"]

    def test_prompt_teaches_a_search_strategy_for_the_registered_tools(self):
        prompt = self.prompt(BrowsableStore())

        self.assertIn("Search strategy", prompt)
        self.assertIn("describe_knowledge_base", prompt)
        self.assertIn("read_document", prompt)
        self.assertIn("rephrase", prompt)
        self.assertIn("Do not repeat", prompt)
        self.assertIn("[n]", prompt)
        self.assertIn("6 steps remain", prompt)

    def test_prompt_only_mentions_tools_that_exist(self):
        prompt = self.prompt(SearchOnlyStore())

        self.assertIn("Search strategy", prompt)
        self.assertNotIn("describe_knowledge_base", prompt)
        self.assertNotIn("read_document", prompt)

    def test_last_step_prompt_still_asks_for_citations(self):
        prompt = self.prompt(BrowsableStore(), max_steps=1)

        self.assertIn("This is the last step", prompt)
        self.assertIn("[n]", prompt)
        self.assertNotIn("Search strategy", prompt)


if __name__ == "__main__":
    unittest.main()
