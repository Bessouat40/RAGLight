"""Unit tests for provider-independent directory ingestion."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from raglight import RAGPipeline
from raglight.integrations import IntegrationRegistry
from raglight.models import (
    And,
    Document,
    Eq,
    FolderSource,
    IngestionFailure,
    IngestionSkip,
    Or,
)


class StubLLM:
    def generate(self, input):
        return str(input["question"])

    def generate_streaming(self, input):
        yield self.generate(input)


class StubEmbeddings:
    def embed_documents(self, texts):
        return [[float(len(text))] for text in texts]

    def embed_query(self, text):
        return [float(len(text))]


class RecordingStore:
    def __init__(self, *, rejected_content: str | None = None) -> None:
        self.documents: list[Document] = []
        self.calls: list[list[Document]] = []
        self.rejected_content = rejected_content
        self.match = None
        self.lookups = []

    def add_documents(self, documents):
        copied = list(documents)
        self.calls.append(copied)
        if self.rejected_content and any(
            document.page_content == self.rejected_content for document in copied
        ):
            raise RuntimeError("store rejected document")
        self.documents.extend(copied)

    def replace_documents(self, documents, *, match):
        self.add_documents(documents)
        self.match = match

    def get_documents(self, *, match=None, limit):
        self.lookups.append(match)
        return [d for d in self.documents if matches(d.metadata, match)][:limit]

    def delete_documents(self, *, match):
        kept = [d for d in self.documents if not matches(d.metadata, match)]
        deleted = len(self.documents) - len(kept)
        self.documents = kept
        return deleted

    def similarity_search(self, question, k=5):
        return self.documents[:k]


def matches(metadata, match):
    if match is None:
        return True
    if isinstance(match, And):
        return all(matches(metadata, child) for child in match.filters)
    if isinstance(match, Or):
        return any(matches(metadata, child) for child in match.filters)
    return match.field in metadata and metadata[match.field] == match.value


class AlternateRecordingStore(RecordingStore):
    """A second structurally compatible store with no shared base requirement."""


class RecordingProcessor:
    def __init__(self, *, failing_names: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[str, int, int]] = []
        self.failing_names = failing_names

    def process(self, file_path, chunk_size, chunk_overlap):
        self.calls.append((file_path, chunk_size, chunk_overlap))
        path = Path(file_path)
        if path.name in self.failing_names:
            raise RuntimeError("processor could not parse file")
        return {
            "chunks": [
                Document(
                    page_content=path.read_text(encoding="utf-8"),
                    metadata={
                        "source": "processor-supplied",
                        "tags": ["custom", path.suffix],
                    },
                )
            ],
            "classes": [],
        }


def processor_registry(**processors):
    registry = IntegrationRegistry("document processor")
    for extension, processor in processors.items():
        registry.register(extension, lambda processor=processor: processor)
    return registry


def build_pipeline(store, processors=None):
    return RAGPipeline(
        llm=StubLLM(),
        embeddings=StubEmbeddings(),
        vector_store=store,
        document_processors=processors,
    )


class FolderSourceTests(unittest.TestCase):
    def test_defaults_and_paths_are_normalized(self):
        source = FolderSource(path="knowledge")

        self.assertEqual(Path("knowledge"), source.path)
        self.assertTrue(source.recursive)
        self.assertIn(".git", source.ignored_directories)
        self.assertEqual(2500, source.chunk_size)
        self.assertEqual(250, source.chunk_overlap)

    def test_chunk_configuration_is_validated(self):
        with self.assertRaisesRegex(ValueError, "chunk_size must be greater than zero"):
            FolderSource(path="knowledge", chunk_size=0)

        with self.assertRaisesRegex(ValueError, "chunk_overlap must be non-negative"):
            FolderSource(path="knowledge", chunk_overlap=-1)

        with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
            FolderSource(path="knowledge", chunk_size=10, chunk_overlap=10)


class DirectoryIngestionTests(unittest.TestCase):
    def test_replacement_preserves_distinct_composite_keys_without_cross_matching(self):
        class Processor:
            def process(self, file_path, chunk_size, chunk_overlap):
                return {
                    "chunks": [
                        Document("a1", {"id": "a", "version": 1}),
                        Document("a2", {"id": "a", "version": 1}),
                        Document("b1", {"id": "b", "version": 2}),
                        Document("unkeyed", {"version": 1}),
                    ]
                }

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "document.txt").touch()
            store = RecordingStore()
            pipeline = build_pipeline(store, processor_registry(txt=Processor()))
            result = pipeline.ingest(
                [FolderSource(path=directory)], replace_on=["id", "version"]
            )

        self.assertEqual(4, result.indexed_count)
        self.assertEqual(
            ["a1", "a2", "b1", "unkeyed"], [doc.page_content for doc in store.documents]
        )
        self.assertEqual(
            Or(
                And(Eq("id", "a"), Eq("version", 1)),
                And(Eq("id", "b"), Eq("version", 2)),
            ),
            store.match,
        )

    def test_unchanged_files_are_skipped_before_processing_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "document.txt"
            path.write_text("first", encoding="utf-8")
            store = RecordingStore()
            processor = RecordingProcessor()
            pipeline = build_pipeline(store, processor_registry(txt=processor))
            source = FolderSource(path=root)

            first = pipeline.ingest([source], skip_unchanged=True)
            second = pipeline.ingest([source], skip_unchanged=True)
            path.write_text("second", encoding="utf-8")
            third = pipeline.ingest([source], skip_unchanged=True)

        self.assertEqual(1, first.indexed_count)
        self.assertEqual(0, second.processed_count)
        self.assertEqual(
            (IngestionSkip(path=str(path), reason="unchanged"),), second.skipped
        )
        self.assertEqual(1, third.indexed_count)
        self.assertEqual(2, len(processor.calls))
        self.assertEqual(
            ["first", "second"], [doc.page_content for doc in store.documents]
        )
        self.assertEqual(
            And(
                Eq("source", str(path)),
                Eq("content_hash", store.documents[0].metadata["content_hash"]),
            ),
            store.lookups[0],
        )

    def test_changed_chunk_settings_reprocess_an_unchanged_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "document.txt").write_text("content", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            pipeline.ingest([FolderSource(path=root)], skip_unchanged=True)
            result = pipeline.ingest(
                [FolderSource(path=root, chunk_size=500, chunk_overlap=50)],
                skip_unchanged=True,
            )

        self.assertEqual(1, result.indexed_count)
        self.assertNotEqual(
            store.documents[0].metadata["content_hash"],
            store.documents[1].metadata["content_hash"],
        )

    def test_files_are_reprocessed_by_default_without_store_lookups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "document.txt").write_text("content", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            pipeline.ingest([FolderSource(path=root)])
            result = pipeline.ingest([FolderSource(path=root)])

        self.assertEqual(1, result.indexed_count)
        self.assertEqual(2, len(store.documents))
        self.assertEqual([], store.lookups)

    def test_store_lookup_failures_are_reported_per_file(self):
        class FailingLookupStore(RecordingStore):
            def get_documents(self, *, match=None, limit):
                raise RuntimeError("lookup unavailable")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "document.txt"
            path.write_text("content", encoding="utf-8")
            store = FailingLookupStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            result = pipeline.ingest([FolderSource(path=root)], skip_unchanged=True)

        self.assertEqual(
            (
                IngestionFailure(
                    path=str(path), stage="indexing", error="lookup unavailable"
                ),
            ),
            result.failures,
        )
        self.assertEqual([], store.documents)

    def test_a_replacement_identity_shared_by_two_files_is_reported(self):
        class Processor:
            def process(self, file_path, chunk_size, chunk_overlap):
                return {
                    "chunks": [Document(Path(file_path).name, {"filename": "guide.md"})]
                }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").touch()
            (root / "b.txt").touch()
            store = RecordingStore()
            pipeline = build_pipeline(store, processor_registry(txt=Processor()))

            result = pipeline.ingest([FolderSource(path=root)], replace_on=["filename"])

        self.assertEqual(1, result.processed_count)
        self.assertEqual(["a.txt"], [doc.page_content for doc in store.documents])
        self.assertEqual(1, result.failed_count)
        failure = result.failures[0]
        self.assertEqual(
            (str(root / "b.txt"), "processing"), (failure.path, failure.stage)
        )
        self.assertIn("filename", failure.error)
        self.assertIn(str(root / "a.txt"), failure.error)

    def test_one_file_may_reuse_its_own_replacement_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("content", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            result = pipeline.ingest(
                [FolderSource(path=root), FolderSource(path=root)],
                replace_on=["source"],
            )

        self.assertEqual((), result.failures)
        self.assertEqual(2, result.processed_count)

    def test_without_a_complete_identity_the_file_is_appended(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.txt"
            path.write_text("updated", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            result = pipeline.ingest(
                [FolderSource(path=directory)], replace_on=["source", "id"]
            )

        self.assertEqual((), result.failures)
        self.assertEqual(1, result.indexed_count)
        self.assertEqual(["updated"], [doc.page_content for doc in store.documents])
        self.assertIsNone(store.match)

    def test_invalid_replacement_keys_are_rejected_before_indexing(self):
        store = RecordingStore()
        pipeline = build_pipeline(store, processor_registry(txt=RecordingProcessor()))

        with tempfile.TemporaryDirectory() as directory:
            source = FolderSource(path=directory)
            for keys in ([], "", [" "]):
                with (
                    self.subTest(keys=keys),
                    self.assertRaisesRegex((TypeError, ValueError), "replace_on"),
                ):
                    pipeline.ingest([source], replace_on=keys)
        self.assertEqual([], store.calls)

    def test_ingestion_rejects_an_append_only_store_even_without_replacement(self):
        class AppendOnlyStore:
            def similarity_search(self, question, k=5):
                return []

            def add_documents(self, documents):
                raise AssertionError("an incomplete store must not be used")

        with tempfile.TemporaryDirectory() as directory:
            pipeline = build_pipeline(
                AppendOnlyStore(), processor_registry(txt=RecordingProcessor())
            )
            with self.assertRaisesRegex(TypeError, "replace_documents"):
                pipeline.ingest([FolderSource(path=directory)])

    def test_recursive_ingestion_is_deterministic_and_reports_skipped_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "knowledge"
            root.mkdir()
            (root / "b.txt").write_text("second", encoding="utf-8")
            (root / "a.txt").write_text("first", encoding="utf-8")
            nested = root / "nested"
            nested.mkdir()
            (nested / "c.md").write_text("third", encoding="utf-8")
            (nested / "unsupported.bin").write_bytes(b"ignored")
            ignored = root / "private"
            ignored.mkdir()
            (ignored / "secret.txt").write_text("secret", encoding="utf-8")

            processor = RecordingProcessor()
            store = RecordingStore()
            pipeline = build_pipeline(
                store,
                processor_registry(txt=processor, md=processor),
            )
            result = pipeline.ingest(
                [FolderSource(path=root, ignored_directories=("private",))]
            )

        self.assertEqual(4, result.discovered_count)
        self.assertEqual(3, result.processed_count)
        self.assertEqual(3, result.indexed_count)
        self.assertEqual(1, result.skipped_count)
        self.assertEqual(0, result.failed_count)
        self.assertEqual(
            ["a.txt", "b.txt", "c.md"],
            [Path(call[0]).name for call in processor.calls],
        )
        self.assertEqual(
            (str(nested / "unsupported.bin"),),
            result.skipped_files,
        )
        self.assertEqual(3, len(store.calls))

    def test_non_recursive_source_only_processes_root_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "root.txt").write_text("root", encoding="utf-8")
            nested = root / "nested"
            nested.mkdir()
            (nested / "nested.txt").write_text("nested", encoding="utf-8")
            processor = RecordingProcessor()
            pipeline = build_pipeline(
                RecordingStore(), processor_registry(txt=processor)
            )

            result = pipeline.ingest([FolderSource(path=root, recursive=False)])

        self.assertEqual(1, result.discovered_count)
        self.assertEqual(["root.txt"], [Path(call[0]).name for call in processor.calls])

    def test_symlinks_are_not_followed_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "knowledge"
            root.mkdir()
            outside = base / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            link = root / "outside-link.txt"
            try:
                link.symlink_to(outside)
            except OSError as error:
                self.skipTest(f"symlinks are unavailable: {error}")
            processor = RecordingProcessor()
            pipeline = build_pipeline(
                RecordingStore(), processor_registry(txt=processor)
            )

            result = pipeline.ingest([FolderSource(path=root)])

        self.assertEqual(1, result.discovered_count)
        self.assertEqual(0, result.processed_count)
        self.assertEqual((str(link),), result.skipped_files)
        self.assertEqual([], processor.calls)

    def test_validation_rejects_missing_and_non_directory_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file_path = root / "document.txt"
            file_path.write_text("content", encoding="utf-8")
            pipeline = build_pipeline(
                RecordingStore(), processor_registry(txt=RecordingProcessor())
            )

            with self.assertRaisesRegex(ValueError, "does not exist"):
                pipeline.ingest([FolderSource(path=root / "missing")])

            with self.assertRaisesRegex(ValueError, "not a directory"):
                pipeline.ingest([FolderSource(path=file_path)])

    def test_all_sources_are_validated_before_any_file_is_indexed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid"
            valid.mkdir()
            (valid / "document.txt").write_text("content", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store,
                processor_registry(txt=RecordingProcessor()),
            )

            with self.assertRaisesRegex(ValueError, "does not exist"):
                pipeline.ingest(
                    [
                        FolderSource(path=valid),
                        FolderSource(path=root / "missing"),
                    ]
                )

        self.assertEqual([], store.calls)

    def test_processing_and_indexing_failures_are_isolated_per_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.txt").write_text("broken", encoding="utf-8")
            (root / "good.txt").write_text("good", encoding="utf-8")
            (root / "rejected.txt").write_text("rejected", encoding="utf-8")
            processor = RecordingProcessor(failing_names=("broken.txt",))
            store = RecordingStore(rejected_content="rejected")
            pipeline = build_pipeline(store, processor_registry(txt=processor))

            result = pipeline.ingest([FolderSource(path=root)])

        self.assertEqual(3, result.discovered_count)
        self.assertEqual(1, result.processed_count)
        self.assertEqual(1, result.indexed_count)
        self.assertEqual(0, result.skipped_count)
        self.assertEqual(2, result.failed_count)
        self.assertEqual(
            (
                IngestionFailure(
                    path=str(root / "broken.txt"),
                    stage="processing",
                    error="processor could not parse file",
                ),
                IngestionFailure(
                    path=str(root / "rejected.txt"),
                    stage="indexing",
                    error="store rejected document",
                ),
            ),
            result.failures,
        )
        self.assertEqual(
            ["good"], [document.page_content for document in store.documents]
        )
        self.assertEqual(
            {
                "discovered_count": 3,
                "processed_count": 1,
                "indexed_count": 1,
                "skipped_count": 0,
                "failed_count": 2,
                "skipped": [],
                "failures": [failure.to_dict() for failure in result.failures],
                "pruned_count": 0,
                "pruned_sources": [],
            },
            result.to_dict(),
        )

    def test_source_metadata_is_added_and_non_scalar_values_are_flattened(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "document.txt"
            path.write_text("content", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            pipeline.ingest([FolderSource(path=root, chunk_size=100, chunk_overlap=10)])

        document = store.documents[0]
        self.assertEqual(str(path), document.metadata["source"])
        self.assertEqual("['custom', '.txt']", document.metadata["tags"])
        self.assertRegex(document.metadata["content_hash"], r"^[0-9a-f]{64}$")

    def test_chunks_are_numbered_in_processor_order(self):
        class Processor:
            def process(self, file_path, chunk_size, chunk_overlap):
                return {
                    "chunks": [
                        Document("first", {"chunk_index": 99}),
                        Document("second"),
                        Document("third"),
                    ]
                }

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "document.txt").touch()
            store = RecordingStore()
            build_pipeline(store, processor_registry(txt=Processor())).ingest(
                [FolderSource(path=directory)]
            )

        self.assertEqual(
            [0, 1, 2], [doc.metadata["chunk_index"] for doc in store.documents]
        )

    def test_same_orchestration_supports_distinct_store_implementations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "document.txt").write_text("content", encoding="utf-8")

            for store in (RecordingStore(), AlternateRecordingStore()):
                with self.subTest(store=type(store).__name__):
                    pipeline = build_pipeline(
                        store,
                        processor_registry(txt=RecordingProcessor()),
                    )
                    result = pipeline.ingest([FolderSource(path=root)])

                    self.assertEqual(1, result.indexed_count)

    def test_ingestion_requires_processors_and_a_write_capable_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "document.txt").write_text("content", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "document processor registry"):
                build_pipeline(RecordingStore()).ingest([FolderSource(path=root)])

            class ReadOnlyStore:
                def similarity_search(self, question, k=5):
                    return []

            with self.assertRaisesRegex(TypeError, "add_documents"):
                build_pipeline(
                    ReadOnlyStore(), processor_registry(txt=RecordingProcessor())
                ).ingest([FolderSource(path=root)])


class FolderMetadataTests(unittest.TestCase):
    def test_folder_metadata_is_stamped_on_every_chunk_and_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            pipeline.ingest(
                [
                    FolderSource(
                        path=root, metadata={"tenant": "acme", "tags": "override"}
                    )
                ]
            )

        metadata = store.documents[0].metadata
        self.assertEqual("acme", metadata["tenant"])
        self.assertEqual("override", metadata["tags"])
        self.assertEqual(str(root / "a.txt"), metadata["source"])

    def test_changing_folder_metadata_reprocesses_unchanged_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            pipeline.ingest([FolderSource(path=root, metadata={"tenant": "a"})])
            same = pipeline.ingest(
                [FolderSource(path=root, metadata={"tenant": "a"})],
                skip_unchanged=True,
            )
            moved = pipeline.ingest(
                [FolderSource(path=root, metadata={"tenant": "b"})],
                skip_unchanged=True,
            )

        self.assertEqual(0, same.processed_count)
        self.assertEqual(1, moved.processed_count)

    def test_folder_metadata_is_validated(self):
        for metadata, message in (
            ({"source": "x"}, "reserved"),
            ({"chunk_index": 1}, "reserved"),
            ({"": "x"}, "non-empty"),
            ({"tags": ["a"]}, "scalar"),
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(ValueError, message):
                    FolderSource(path=".", metadata=metadata)
        self.assertEqual({}, dict(FolderSource(path=".").metadata))


class DeletionAndPruneTests(unittest.TestCase):
    def ingest_two_files(self, root):
        root.mkdir()
        (root / "a.txt").write_text("alpha", encoding="utf-8")
        (root / "b.txt").write_text("beta", encoding="utf-8")
        store = RecordingStore()
        pipeline = build_pipeline(store, processor_registry(txt=RecordingProcessor()))
        pipeline.ingest([FolderSource(path=root)])
        return store, pipeline

    def test_delete_removes_matching_chunks_and_returns_their_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "docs"
            store, pipeline = self.ingest_two_files(root)

            deleted = pipeline.delete(match=Eq("source", str(root / "a.txt")))

        self.assertEqual(1, deleted)
        self.assertEqual(["beta"], [d.page_content for d in store.documents])

    def test_delete_requires_a_filter_and_a_store_that_can_delete(self):
        pipeline = build_pipeline(RecordingStore())
        with self.assertRaisesRegex(TypeError, "match"):
            pipeline.delete(match=None)

        class SearchOnlyStore:
            def similarity_search(self, question, k=5):
                return []

        with self.assertRaisesRegex(TypeError, "delete_documents"):
            build_pipeline(SearchOnlyStore()).delete(match=Eq("source", "x"))

    def test_prune_removes_chunks_of_files_deleted_from_the_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "docs"
            store, pipeline = self.ingest_two_files(root)
            outside = str(Path(directory) / "elsewhere" / "gone.txt")
            store.add_documents(
                [
                    Document("outside", {"source": outside, "chunk_index": 0}),
                    Document("manual", {"source": str(root / "manual.txt")}),
                ]
            )
            (root / "b.txt").unlink()

            result = pipeline.ingest([FolderSource(path=root)], prune=True)

        self.assertEqual((str(root / "b.txt"),), result.pruned_sources)
        self.assertEqual(1, result.pruned_count)
        self.assertEqual(
            {"alpha", "outside", "manual"},
            {d.page_content for d in store.documents},
        )
        self.assertEqual([str(root / "b.txt")], result.to_dict()["pruned_sources"])

    def test_without_prune_chunks_of_deleted_files_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "docs"
            store, pipeline = self.ingest_two_files(root)
            (root / "b.txt").unlink()

            result = pipeline.ingest([FolderSource(path=root)])

        self.assertEqual((), result.pruned_sources)
        self.assertIn("beta", [d.page_content for d in store.documents])

    def test_prune_keeps_files_that_exist_but_were_not_ingested_this_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "docs"
            root.mkdir()
            nested = root / "nested"
            nested.mkdir()
            (nested / "kept.txt").write_text("nested", encoding="utf-8")
            store = RecordingStore()
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )
            pipeline.ingest([FolderSource(path=root)])

            result = pipeline.ingest(
                [FolderSource(path=root, recursive=False)], prune=True
            )

        self.assertEqual((), result.pruned_sources)
        self.assertEqual(["nested"], [d.page_content for d in store.documents])

    def test_prune_finds_every_deleted_file_beyond_one_listing_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "docs"
            root.mkdir()
            store = RecordingStore()
            store.documents = [
                Document(
                    f"gone {i}", {"source": str(root / f"{i}.txt"), "chunk_index": c}
                )
                for i in range(150)
                for c in range(2)
            ]
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            result = pipeline.ingest([FolderSource(path=root)], prune=True)

        self.assertEqual(150, len(result.pruned_sources))
        self.assertEqual(300, result.pruned_count)
        self.assertEqual([], store.documents)

    def test_prune_failures_are_reported_without_losing_the_ingestion(self):
        class FailingDeleteStore(RecordingStore):
            def delete_documents(self, *, match):
                raise RuntimeError("delete refused")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "docs"
            root.mkdir()
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            store = FailingDeleteStore()
            store.documents = [
                Document("gone", {"source": str(root / "gone.txt"), "chunk_index": 0})
            ]
            pipeline = build_pipeline(
                store, processor_registry(txt=RecordingProcessor())
            )

            result = pipeline.ingest([FolderSource(path=root)], prune=True)

        self.assertEqual(1, result.indexed_count)
        self.assertEqual(
            (
                IngestionFailure(
                    path=str(root / "gone.txt"),
                    stage="pruning",
                    error="delete refused",
                ),
            ),
            result.failures,
        )
        self.assertEqual((), result.pruned_sources)


if __name__ == "__main__":
    unittest.main()
