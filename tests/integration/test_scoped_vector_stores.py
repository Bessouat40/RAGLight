"""Shared scoped-retrieval behavior for built-in semantic stores."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest

from raglight.integrations.chroma import ChromaVectorStore
from raglight.integrations.qdrant import QdrantVectorStore
from raglight import RAGPipeline
from raglight.integrations import IntegrationRegistry
from raglight.models import And, Document, Eq, FolderSource, In, MatchNone, Or


class ConstantEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class ScopedVectorStoreIntegrationTests(unittest.TestCase):
    def test_reingestion_replaces_all_chunks_with_the_same_composite_key(self):
        class Processor:
            def process(self, file_path, chunk_size, chunk_overlap):
                path = Path(file_path)
                return {
                    "chunks": [
                        Document(
                            text,
                            (
                                {"filename": path.name}
                                if text.startswith("unkeyed")
                                else {"id": 42.0, "filename": path.name}
                            ),
                        )
                        for text in path.read_text(encoding="utf-8").splitlines()
                    ]
                }

        class FailingEmbeddings(ConstantEmbeddings):
            def embed_documents(self, texts):
                if "fail" in texts:
                    raise ValueError("embedding failed")
                return super().embed_documents(texts)

        class UnusedLLM:
            def generate(self, input):
                raise AssertionError("ingestion must not call the LLM")

            def generate_streaming(self, input):
                raise AssertionError("ingestion must not call the LLM")

        registries = IntegrationRegistry("document processor")
        registries.register("txt", Processor)
        for provider in (ChromaVectorStore, QdrantVectorStore):
            with (
                self.subTest(provider=provider.__name__),
                tempfile.TemporaryDirectory() as directory,
                ExitStack() as cleanup,
            ):
                root = Path(directory)
                embeddings = FailingEmbeddings()
                store = provider(
                    collection_name="replacement_test",
                    embeddings_model=embeddings,
                    persist_directory=str(root / "store"),
                )
                if isinstance(store, QdrantVectorStore):
                    cleanup.callback(store.client.close)
                pipeline = RAGPipeline(
                    llm=UnusedLLM(),
                    embeddings=embeddings,
                    vector_store=store,
                    document_processors=registries,
                )
                files = root / "files"
                files.mkdir()
                path = files / "file.txt"
                path.write_text("old one\nold two\n", encoding="utf-8")
                source = FolderSource(path=files)
                store.add_documents(
                    [
                        Document("different id", {"id": 7.0, "filename": path.name}),
                        Document(
                            "different file", {"id": 42.0, "filename": "other.txt"}
                        ),
                        Document(
                            "different id type", {"id": 42, "filename": path.name}
                        ),
                        Document("unkeyed old", {"filename": path.name}),
                    ]
                )
                self.assertEqual(2, pipeline.ingest([source]).indexed_count)
                self.assertEqual(2, pipeline.ingest([source]).indexed_count)
                self.assertEqual(8, len(store.similarity_search("old", k=10)))

                keys = ["id", "filename"]
                path.write_text("", encoding="utf-8")
                self.assertEqual(
                    0, pipeline.ingest([source], replace_on=keys).indexed_count
                )
                self.assertEqual(8, len(store.similarity_search("old", k=10)))

                path.write_text("fail", encoding="utf-8")
                self.assertEqual(
                    1, pipeline.ingest([source], replace_on=keys).failed_count
                )
                self.assertEqual(8, len(store.similarity_search("old", k=10)))

                path.write_text("new one\nunkeyed new", encoding="utf-8")
                result = pipeline.ingest([source], replace_on=keys)

                self.assertEqual((), result.failures)
                self.assertEqual(2, result.indexed_count)
                expected = [
                    "different file",
                    "different id",
                    "different id type",
                    "new one",
                    "unkeyed new",
                    "unkeyed old",
                ]
                for mode in ("semantic", "bm25", "hybrid"):
                    store.search_type = mode
                    found = store.similarity_search("old", k=10)
                    self.assertEqual(
                        expected,
                        sorted(doc.page_content for doc in found),
                    )
                    self.assertEqual(
                        str(path),
                        next(
                            doc for doc in found if doc.page_content == "new one"
                        ).metadata["source"],
                    )

                cleanup.close()
                reopened = provider(
                    collection_name="replacement_test",
                    embeddings_model=embeddings,
                    persist_directory=str(root / "store"),
                    search_type="bm25",
                )
                if isinstance(reopened, QdrantVectorStore):
                    cleanup.callback(reopened.client.close)
                found = reopened.similarity_search("old", k=10)
                self.assertEqual(expected, sorted(doc.page_content for doc in found))
                new_chunk = next(doc for doc in found if doc.page_content == "new one")
                self.assertEqual(str(path), new_chunk.metadata["source"])

    def test_unchanged_files_are_skipped_and_lookups_match_exact_types(self):
        class Processor:
            def __init__(self):
                self.calls = 0

            def process(self, file_path, chunk_size, chunk_overlap):
                self.calls += 1
                text = Path(file_path).read_text(encoding="utf-8")
                return {"chunks": [Document(text, {"id": 1})]}

        class UnusedLLM:
            def generate(self, input):
                raise AssertionError("ingestion must not call the LLM")

            def generate_streaming(self, input):
                raise AssertionError("ingestion must not call the LLM")

        for provider in (ChromaVectorStore, QdrantVectorStore):
            with (
                self.subTest(provider=provider.__name__),
                tempfile.TemporaryDirectory() as directory,
                ExitStack() as cleanup,
            ):
                root = Path(directory)
                store = provider(
                    collection_name="unchanged_test",
                    embeddings_model=ConstantEmbeddings(),
                    persist_directory=str(root / "store"),
                )
                if isinstance(store, QdrantVectorStore):
                    cleanup.callback(store.client.close)
                processor = Processor()
                registries = IntegrationRegistry("document processor")
                registries.register("txt", lambda: processor)
                pipeline = RAGPipeline(
                    llm=UnusedLLM(),
                    embeddings=ConstantEmbeddings(),
                    vector_store=store,
                    document_processors=registries,
                )
                files = root / "files"
                files.mkdir()
                path = files / "file.txt"
                path.write_text("version one", encoding="utf-8")
                source = FolderSource(path=files)

                self.assertFalse(store.has_documents(match=Eq("source", str(path))))
                pipeline.ingest([source], replace_on=["source"], skip_unchanged=True)
                skipped = pipeline.ingest(
                    [source], replace_on=["source"], skip_unchanged=True
                )
                self.assertEqual(
                    ("unchanged",), tuple(s.reason for s in skipped.skipped)
                )
                self.assertEqual(1, processor.calls)

                self.assertTrue(store.has_documents(match=Eq("id", 1)))
                self.assertFalse(store.has_documents(match=Eq("id", 1.0)))
                self.assertFalse(store.has_documents(match=Eq("id", True)))
                self.assertFalse(store.has_documents(match=MatchNone()))

                path.write_text("version two", encoding="utf-8")
                pipeline.ingest([source], replace_on=["source"], skip_unchanged=True)
                self.assertEqual(
                    ["version two"],
                    [doc.page_content for doc in store.similarity_search("v", k=10)],
                )

    def test_qdrant_and_chroma_apply_the_same_filter_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stores = (
                ChromaVectorStore(
                    collection_name="scoped_chroma",
                    embeddings_model=ConstantEmbeddings(),
                    persist_directory=str(root / "chroma"),
                ),
                QdrantVectorStore(
                    collection_name="scoped_qdrant",
                    embeddings_model=ConstantEmbeddings(),
                    persist_directory=str(root / "qdrant"),
                ),
            )
            documents = [
                Document(
                    "Alice private",
                    {
                        "workspace_id": "one",
                        "owner": "alice",
                        "score": 1.5,
                        "shared": False,
                    },
                ),
                Document(
                    "Bob private",
                    {
                        "workspace_id": "one",
                        "owner": "bob",
                        "score": 2.0,
                        "shared": True,
                    },
                ),
                Document(
                    "Alice other",
                    {
                        "workspace_id": "two",
                        "owner": "alice",
                        "score": 3.0,
                        "shared": False,
                    },
                ),
            ]
            filters = (
                (Eq("owner", "bob"), {"Bob private"}),
                (In("owner", ["bob"]), {"Bob private"}),
                (
                    And(Eq("workspace_id", "one"), Eq("owner", "alice")),
                    {"Alice private"},
                ),
                (
                    Or(Eq("owner", "bob"), Eq("workspace_id", "two")),
                    {"Bob private", "Alice other"},
                ),
                (Eq("score", 1.5), {"Alice private"}),
                (In("score", [1.5, 3.0]), {"Alice private", "Alice other"}),
                (In("shared", [True]), {"Bob private"}),
                (MatchNone(), set()),
            )

            try:
                for store in stores:
                    store.add_documents(documents)
                    for retrieval_filter, expected in filters:
                        with self.subTest(
                            store=type(store).__name__,
                            retrieval_filter=retrieval_filter,
                        ):
                            results = store.similarity_search(
                                "private",
                                k=10,
                                retrieval_filter=retrieval_filter,
                            )
                            self.assertEqual(
                                expected,
                                {document.page_content for document in results},
                            )
            finally:
                stores[1].client.close()


if __name__ == "__main__":
    unittest.main()
