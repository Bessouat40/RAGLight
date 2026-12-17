"""Unit tests for isolated conversation sessions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import unittest
from uuid import UUID

from raglight.models import Eq, RAGResponse
from raglight.pipeline import ConversationSession


class RecordingPipeline:
    def __init__(self) -> None:
        self.generate_calls = []
        self.stream_calls = []
        self.generate_error: Exception | None = None
        self.stream_error: Exception | None = None

    def generate(self, question, *, history=()):
        self.generate_calls.append((question, [dict(message) for message in history]))
        if self.generate_error is not None:
            raise self.generate_error
        return RAGResponse(answer=f"answer:{question}", trace_id="trace")

    def stream(self, question, *, history=()):
        self.stream_calls.append((question, [dict(message) for message in history]))
        yield "answer:"
        if self.stream_error is not None:
            raise self.stream_error
        yield question


class ConcurrentPipeline:
    def __init__(self) -> None:
        self.barrier = Barrier(2)
        self.histories = {}
        self.lock = Lock()

    def generate(self, question, *, history=()):
        self.barrier.wait(timeout=5)
        with self.lock:
            self.histories[question] = [dict(message) for message in history]
        return RAGResponse(answer=f"answer:{question}", trace_id=question)

    def stream(self, question, *, history=()):
        yield question


class ScopedRecordingPipeline(RecordingPipeline):
    def __init__(self) -> None:
        super().__init__()
        self.filters = []

    def generate(self, question, *, history=(), retrieval_filter=None):
        self.filters.append(retrieval_filter)
        return super().generate(question, history=history)

    def stream(self, question, *, history=(), retrieval_filter=None):
        self.filters.append(retrieval_filter)
        yield from super().stream(question, history=history)


class ConversationSessionTests(unittest.TestCase):
    def test_scope_is_supplied_per_turn_instead_of_stored_on_the_session(self):
        pipeline = ScopedRecordingPipeline()
        session = ConversationSession(pipeline, session_id="conversation-1")
        first_scope = Eq("file_id", "first")
        second_scope = Eq("file_id", "second")

        session.generate("First", retrieval_filter=first_scope)
        list(session.stream("Second", retrieval_filter=second_scope))

        self.assertEqual([first_scope, second_scope], pipeline.filters)

    def test_default_session_id_is_a_uuid(self):
        session = ConversationSession(RecordingPipeline())

        self.assertEqual(session.session_id, str(UUID(session.session_id)))

    def test_session_copies_initial_history_and_exposes_snapshots(self):
        pipeline = RecordingPipeline()
        initial_history = [{"role": "user", "content": "Earlier"}]
        session = ConversationSession(
            pipeline,
            session_id="conversation-1",
            history=initial_history,
        )

        initial_history[0]["content"] = "Changed outside"
        snapshot = session.history
        snapshot[0]["content"] = "Changed snapshot"

        self.assertEqual("conversation-1", session.session_id)
        self.assertEqual(
            ({"role": "user", "content": "Earlier"},),
            session.history,
        )

    def test_generate_forwards_history_and_commits_completed_turn(self):
        pipeline = RecordingPipeline()
        session = ConversationSession(pipeline, session_id="conversation-1")

        response = session.generate("First question")
        session.generate("Follow-up")

        self.assertEqual("answer:First question", response.answer)
        self.assertEqual(
            [
                ("First question", []),
                (
                    "Follow-up",
                    [
                        {"role": "user", "content": "First question"},
                        {
                            "role": "assistant",
                            "content": "answer:First question",
                        },
                    ],
                ),
            ],
            pipeline.generate_calls,
        )
        self.assertEqual(
            (
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "answer:First question"},
                {"role": "user", "content": "Follow-up"},
                {"role": "assistant", "content": "answer:Follow-up"},
            ),
            session.history,
        )

    def test_concurrent_sessions_do_not_share_history_or_locks(self):
        pipeline = ConcurrentPipeline()
        first = ConversationSession(
            pipeline,
            session_id="first",
            history=[{"role": "user", "content": "First earlier message"}],
        )
        second = ConversationSession(
            pipeline,
            session_id="second",
            history=[{"role": "user", "content": "Second earlier message"}],
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda item: item[0].generate(item[1]),
                    ((first, "First question"), (second, "Second question")),
                )
            )

        self.assertEqual(
            ["answer:First question", "answer:Second question"],
            [response.answer for response in results],
        )
        self.assertEqual(
            [{"role": "user", "content": "First earlier message"}],
            pipeline.histories["First question"],
        )
        self.assertEqual(
            [{"role": "user", "content": "Second earlier message"}],
            pipeline.histories["Second question"],
        )

    def test_failed_generation_does_not_change_history(self):
        pipeline = RecordingPipeline()
        pipeline.generate_error = RuntimeError("generation failed")
        session = ConversationSession(pipeline, session_id="conversation-1")

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            session.generate("Question")

        self.assertEqual((), session.history)

    def test_stream_commits_only_after_complete_consumption(self):
        pipeline = RecordingPipeline()
        session = ConversationSession(pipeline, session_id="conversation-1")

        stream = iter(session.stream("Question"))
        self.assertEqual("answer:", next(stream))
        self.assertEqual((), session.history)
        self.assertEqual("Question", next(stream))
        with self.assertRaises(StopIteration):
            next(stream)

        self.assertEqual(
            (
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "answer:Question"},
            ),
            session.history,
        )
        self.assertEqual([("Question", [])], pipeline.stream_calls)

    def test_abandoned_or_failed_stream_does_not_change_history(self):
        pipeline = RecordingPipeline()
        session = ConversationSession(pipeline, session_id="conversation-1")

        abandoned = iter(session.stream("Abandoned"))
        next(abandoned)
        abandoned.close()
        self.assertEqual((), session.history)

        pipeline.stream_error = RuntimeError("stream failed")
        with self.assertRaisesRegex(RuntimeError, "stream failed"):
            list(session.stream("Failed"))
        self.assertEqual((), session.history)

    def test_clear_removes_history_without_changing_identity(self):
        session = ConversationSession(
            RecordingPipeline(),
            session_id="conversation-1",
            history=[{"role": "user", "content": "Earlier"}],
        )

        session.clear()

        self.assertEqual("conversation-1", session.session_id)
        self.assertEqual((), session.history)

    def test_invalid_session_inputs_are_rejected(self):
        pipeline = RecordingPipeline()

        with self.assertRaisesRegex(ValueError, "session_id must not be empty"):
            ConversationSession(pipeline, session_id=" ")
        with self.assertRaisesRegex(ValueError, "role must not be empty"):
            ConversationSession(
                pipeline,
                history=[{"role": " ", "content": "message"}],
            )
        with self.assertRaisesRegex(ValueError, "content must be a string"):
            ConversationSession(
                pipeline,
                history=[{"role": "user", "content": 3}],
            )


class HistoryWindowTests(unittest.TestCase):
    def run_turns(self, session, count, *, stream=False):
        for number in range(count):
            if stream:
                list(session.stream(f"q{number}"))
            else:
                session.generate(f"q{number}")

    def test_only_recent_turns_are_sent_while_the_full_history_is_kept(self):
        pipeline = RecordingPipeline()
        session = ConversationSession(pipeline, max_history_turns=2)

        self.run_turns(session, 4)

        sent = pipeline.generate_calls[-1][1]
        self.assertEqual(
            ["q1", "answer:q1", "q2", "answer:q2"],
            [message["content"] for message in sent],
        )
        self.assertEqual(8, len(session.history))

    def test_streaming_uses_the_same_window(self):
        pipeline = RecordingPipeline()
        session = ConversationSession(pipeline, max_history_turns=1)

        self.run_turns(session, 3, stream=True)

        self.assertEqual(
            ["q1", "answer:q1"],
            [message["content"] for message in pipeline.stream_calls[-1][1]],
        )

    def test_default_window_is_ten_turns_and_none_disables_it(self):
        for limit, expected in ((10, 20), (None, 24)):
            with self.subTest(limit=limit):
                pipeline = RecordingPipeline()
                options = {} if limit == 10 else {"max_history_turns": None}
                session = ConversationSession(pipeline, **options)

                self.run_turns(session, 13)

                self.assertEqual(expected, len(pipeline.generate_calls[-1][1]))

    def test_initial_history_is_windowed_too(self):
        pipeline = RecordingPipeline()
        history = [{"role": "user", "content": f"m{number}"} for number in range(5)]
        session = ConversationSession(pipeline, history=history, max_history_turns=1)

        session.generate("next")

        self.assertEqual(
            ["m3", "m4"],
            [message["content"] for message in pipeline.generate_calls[0][1]],
        )

    def test_window_size_is_validated(self):
        for invalid in (0, -1, True, "3"):
            with (
                self.subTest(limit=invalid),
                self.assertRaisesRegex(ValueError, "max_history_turns"),
            ):
                ConversationSession(RecordingPipeline(), max_history_turns=invalid)

    def test_pipeline_sessions_accept_a_window(self):
        from raglight import RAGPipeline

        class LLM:
            def __init__(self):
                self.histories = []

            def generate(self, input):
                self.histories.append(list(input["history"]))
                return "answer"

            def generate_streaming(self, input):
                yield self.generate(input)

        class Embeddings:
            def embed_documents(self, texts):
                return [[1.0] for _ in texts]

            def embed_query(self, text):
                return [1.0]

        class Store:
            def similarity_search(self, question, k=5, *, retrieval_filter=None):
                return []

        llm = LLM()
        session = RAGPipeline(
            llm=llm, embeddings=Embeddings(), vector_store=Store()
        ).create_session(max_history_turns=1)
        self.run_turns(session, 3)

        self.assertEqual(2, len(llm.histories[-1]))
        self.assertEqual(6, len(session.history))


if __name__ == "__main__":
    unittest.main()
