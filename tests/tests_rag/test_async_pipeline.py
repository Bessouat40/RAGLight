"""Async entry points of the classic pipeline and of conversation sessions."""

from __future__ import annotations

import asyncio
import threading
import unittest

from raglight import RAGPipeline
from raglight.agentic.session import AgenticSession
from raglight.models import Document, Eq, RAGResponse


class Embeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


class Store:
    def __init__(self):
        self.filters = []

    def similarity_search(self, question, k=5, *, retrieval_filter=None):
        self.filters.append(retrieval_filter)
        return [Document("context", {"source": "guide.md"})]


class ThreadRecordingLLM:
    def __init__(self, chunks=("Hel", "lo"), fail_after=None):
        self.chunks = chunks
        self.fail_after = fail_after
        self.threads = []
        self.histories = []

    def generate(self, input):
        self.threads.append(threading.get_ident())
        self.histories.append(list(input["history"]))
        return "".join(self.chunks)

    def generate_streaming(self, input):
        self.threads.append(threading.get_ident())
        self.histories.append(list(input["history"]))
        for index, chunk in enumerate(self.chunks):
            if self.fail_after is not None and index == self.fail_after:
                raise RuntimeError("provider stream broke")
            yield chunk


def build(llm, store=None):
    return RAGPipeline(llm=llm, embeddings=Embeddings(), vector_store=store or Store())


async def collect(stream):
    return [chunk async for chunk in stream]


class PipelineAsyncTests(unittest.TestCase):
    def test_agenerate_matches_generate_and_runs_off_the_event_loop_thread(self):
        llm = ThreadRecordingLLM()
        store = Store()
        pipeline = build(llm, store)

        response = asyncio.run(
            pipeline.agenerate(
                "question",
                history=[{"role": "user", "content": "before"}],
                retrieval_filter=Eq("owner", "alice"),
            )
        )

        self.assertIsInstance(response, RAGResponse)
        self.assertEqual("Hello", response.answer)
        self.assertEqual([Eq("owner", "alice")], store.filters)
        self.assertEqual([[{"role": "user", "content": "before"}]], llm.histories)
        self.assertNotEqual(threading.get_ident(), llm.threads[0])

    def test_agenerate_does_not_block_other_coroutines(self):
        released = threading.Event()

        class BlockingLLM(ThreadRecordingLLM):
            def generate(self, input):
                if not released.wait(timeout=5):
                    raise AssertionError("the event loop was blocked")
                return "done"

        async def release_soon():
            await asyncio.sleep(0)
            released.set()

        async def scenario():
            response, _ = await asyncio.gather(
                build(BlockingLLM()).agenerate("question"), release_soon()
            )
            return response

        self.assertEqual("done", asyncio.run(scenario()).answer)

    def test_astream_yields_chunks_in_order_from_a_worker_thread(self):
        llm = ThreadRecordingLLM(chunks=("a", "b", "c"))

        chunks = asyncio.run(collect(build(llm).astream("question")))

        self.assertEqual(["a", "b", "c"], chunks)
        self.assertNotEqual(threading.get_ident(), llm.threads[0])

    def test_astream_raises_provider_errors_after_the_chunks_already_sent(self):
        llm = ThreadRecordingLLM(chunks=("a", "b", "c"), fail_after=2)
        received = []

        async def scenario():
            async for chunk in build(llm).astream("question"):
                received.append(chunk)

        with self.assertRaisesRegex(RuntimeError, "provider stream broke"):
            asyncio.run(scenario())
        self.assertEqual(["a", "b"], received)

    def test_astream_validates_the_question(self):
        with self.assertRaisesRegex(ValueError, "question"):
            asyncio.run(collect(build(ThreadRecordingLLM()).astream("  ")))


class StreamSourcesTests(unittest.TestCase):
    def test_stream_reports_the_retrieved_sources_before_the_first_chunk(self):
        events = []

        class OrderLLM(ThreadRecordingLLM):
            def generate_streaming(self, input):
                for chunk in super().generate_streaming(input):
                    events.append(("chunk", chunk))
                    yield chunk

        pipeline = build(OrderLLM(chunks=("a", "b")))
        chunks = list(
            pipeline.stream(
                "question", on_sources=lambda docs: events.append(("sources", docs))
            )
        )

        self.assertEqual(["a", "b"], chunks)
        self.assertEqual("sources", events[0][0])
        self.assertEqual(["context"], [doc.page_content for doc in events[0][1]])
        self.assertEqual([("chunk", "a"), ("chunk", "b")], events[1:])

    def test_astream_forwards_the_sources_callback(self):
        received = []

        asyncio.run(
            collect(
                build(ThreadRecordingLLM()).astream(
                    "question", on_sources=received.append
                )
            )
        )

        self.assertEqual(1, len(received))
        self.assertEqual("guide.md", received[0][0].metadata["source"])


class ConversationSessionAsyncTests(unittest.TestCase):
    def test_agenerate_commits_the_turn(self):
        llm = ThreadRecordingLLM()
        session = build(llm).create_session()

        asyncio.run(session.agenerate("first"))
        asyncio.run(session.agenerate("second"))

        self.assertEqual(
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "Hello"},
            ],
            llm.histories[1],
        )
        self.assertEqual(4, len(session.history))

    def test_astream_commits_only_a_fully_consumed_stream(self):
        llm = ThreadRecordingLLM(chunks=("a", "b", "c"))
        session = build(llm).create_session()

        async def stop_after_first_chunk():
            stream = session.astream("abandoned")
            async for _chunk in stream:
                break
            await stream.aclose()

        asyncio.run(stop_after_first_chunk())
        self.assertEqual((), session.history)

        chunks = asyncio.run(collect(session.astream("kept")))

        self.assertEqual(["a", "b", "c"], chunks)
        self.assertEqual(
            (
                {"role": "user", "content": "kept"},
                {"role": "assistant", "content": "abc"},
            ),
            session.history,
        )

    def test_astream_rejects_an_empty_question_when_called(self):
        session = build(ThreadRecordingLLM()).create_session()

        with self.assertRaisesRegex(ValueError, "question"):
            session.astream(" ")


class AgenticSessionAsyncTests(unittest.TestCase):
    def test_agenerate_awaits_the_pipeline_and_serializes_turns(self):
        class AsyncPipeline:
            def __init__(self):
                self.histories = []
                self.active = 0
                self.overlapped = False

            def generate(self, question, *, history=(), retrieval_filter=None):
                raise AssertionError("agenerate must not use the sync path")

            async def agenerate(self, question, *, history=(), retrieval_filter=None):
                self.active += 1
                self.overlapped |= self.active > 1
                self.histories.append(list(history))
                await asyncio.sleep(0.01)
                self.active -= 1
                return RAGResponse(answer=f"answer to {question}", trace_id="trace")

        pipeline = AsyncPipeline()
        session = AgenticSession(pipeline)

        async def scenario():
            await asyncio.gather(session.agenerate("one"), session.agenerate("two"))

        asyncio.run(scenario())

        self.assertFalse(pipeline.overlapped)
        self.assertEqual([], pipeline.histories[0])
        self.assertEqual(2, len(pipeline.histories[1]))
        self.assertEqual(4, len(session.history))


if __name__ == "__main__":
    unittest.main()
