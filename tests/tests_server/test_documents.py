"""Document upload, background ingestion jobs, listing, deletion, and sync."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient

from raglight.models import And, Eq, IngestionResult
from raglight.integrations.vectorstores._base import matches_metadata
from raglight.server.app import Services, create_app
from raglight.server.auth import ApiKeyAuthenticator
from raglight.server.documents import DocumentService
from raglight.server.jobs import Job, MemoryJobStore
from raglight.server.sessions import MemorySessionStore
from raglight.server.settings import ServerSettings

from .test_app import FakePipeline, FakeStore

ACME = {"x-api-key": "acme-loader"}
GLOBEX = {"x-api-key": "globex-loader"}
READER = {"x-api-key": "acme-reader"}
OPS = {"x-api-key": "ops"}


class IngestingPipeline(FakePipeline):
    def __init__(self):
        super().__init__()
        self.ingested = []
        self.deleted = []
        self.ingest_error = None
        self.delete_error = None
        self.chunks = []
        self.gate = threading.Event()
        self.gate.set()

    def ingest(self, sources, *, replace_on=None, skip_unchanged=False, prune=False):
        self.gate.wait(5)
        files = sorted(
            path for source in sources for path in Path(source.path).iterdir()
        )
        self.ingested.append(
            {
                "sources": list(sources),
                "files": [path.name for path in files],
                "contents": {path.name: path.read_text() for path in files},
                "replace_on": replace_on,
                "skip_unchanged": skip_unchanged,
                "prune": prune,
            }
        )
        if self.ingest_error is not None:
            raise self.ingest_error
        for source in sources:
            for path in files:
                if path.parent == Path(source.path):
                    self.chunks.append({**source.metadata, "source": str(path)})
        return IngestionResult(discovered_count=1, processed_count=1, indexed_count=3)

    def delete(self, *, match):
        self.deleted.append(match)
        if self.delete_error is not None:
            raise self.delete_error
        kept = [chunk for chunk in self.chunks if not matches_metadata(chunk, match)]
        removed = len(self.chunks) - len(kept)
        self.chunks = kept
        return removed


class DocumentTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "shared").mkdir()
        self.settings = ServerSettings.from_mapping(
            {
                "auth": {
                    "api_keys": [
                        {
                            "name": "acme-loader",
                            "key": "acme-loader",
                            "scope": {"tenant": "acme"},
                            "roles": ["query", "ingest"],
                        },
                        {
                            "name": "globex-loader",
                            "key": "globex-loader",
                            "scope": {"tenant": "globex"},
                            "roles": ["ingest"],
                        },
                        {
                            "name": "acme-reader",
                            "key": "acme-reader",
                            "scope": {"tenant": "acme"},
                        },
                        {"name": "ops", "key": "ops", "roles": ["admin"]},
                    ]
                },
                "ingestion": {
                    "data_dir": str(self.root / "data"),
                    "max_upload_bytes": 64,
                    "chunk_size": 400,
                    "chunk_overlap": 40,
                    "sync_folders": [str(self.root / "shared")],
                },
            },
            env={},
        )
        self.pipeline = IngestingPipeline()
        self.documents = DocumentService(
            self.settings.ingestion, self.pipeline, MemoryJobStore()
        )
        self.client = self.make_client(documents=self.documents)

    def make_client(self, documents):
        services = Services(
            classic=self.pipeline,
            agentic=None,
            vector_store=FakeStore(),
            sessions=MemorySessionStore(ttl_seconds=60, max_sessions=10),
            authenticator=ApiKeyAuthenticator(self.settings),
            documents=documents,
        )
        client = TestClient(
            create_app(self.settings, services=services), raise_server_exceptions=False
        )
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def upload(self, headers=ACME, files=(("guide.md", b"# Guide"),)):
        return self.client.post(
            "/v1/documents",
            headers=headers,
            files=[("files", (name, content)) for name, content in files],
        )

    def wait(self, job_id, headers=ACME):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = self.client.get(f"/v1/jobs/{job_id}", headers=headers).json()
            if job.get("status") in {"succeeded", "failed"}:
                return job
            time.sleep(0.01)
        self.fail(f"job {job_id} did not finish")

    def list_names(self, headers=ACME):
        response = self.client.get("/v1/documents", headers=headers)
        self.assertEqual(200, response.status_code)
        return [item["name"] for item in response.json()["documents"]]


class UploadTests(DocumentTestCase):
    def test_an_upload_is_stored_per_caller_and_ingested_with_its_scope(self):
        response = self.upload(files=(("guide.md", b"# Guide"), ("faq.txt", b"q")))

        self.assertEqual(202, response.status_code)
        accepted = response.json()
        self.assertEqual("queued", accepted["status"])
        self.assertEqual(["guide.md", "faq.txt"], accepted["files"])
        self.assertEqual(f"/v1/jobs/{accepted['id']}", response.headers["location"])
        job = self.wait(accepted["id"])
        self.assertEqual("succeeded", job["status"])
        self.assertEqual(3, job["result"]["indexed_count"])
        self.assertNotIn("namespace", job)

        call = self.pipeline.ingested[0]
        (source,) = call["sources"]
        self.assertEqual({"tenant": "acme"}, dict(source.metadata))
        self.assertEqual((400, 40), (source.chunk_size, source.chunk_overlap))
        self.assertTrue(source.path.is_relative_to(self.root / "data" / "uploads"))
        self.assertEqual(["faq.txt", "guide.md"], call["files"])
        self.assertEqual(
            (["source"], True, True),
            (call["replace_on"], call["skip_unchanged"], call["prune"]),
        )

    def test_callers_with_different_scopes_get_separate_folders(self):
        self.wait(self.upload().json()["id"])
        self.wait(self.upload(GLOBEX, files=(("other.md", b"x"),)).json()["id"], GLOBEX)

        first, second = (call["sources"][0].path for call in self.pipeline.ingested)
        self.assertNotEqual(first, second)
        self.assertEqual(["other.md"], self.pipeline.ingested[1]["files"])

    def test_uploading_needs_the_ingest_role(self):
        response = self.upload(READER)

        self.assertEqual(403, response.status_code)
        self.assertEqual([], self.pipeline.ingested)

    def test_unsafe_file_names_are_refused(self):
        for name in ("../evil.md", ".env", "a/b.md", "a\\b.md", ""):
            with self.subTest(name=name):
                response = self.upload(files=((name, b"x"),))
                self.assertIn(response.status_code, {400, 422})
        self.assertFalse((self.root / "data" / "uploads").exists())

    def test_oversized_files_are_refused_and_nothing_is_kept(self):
        response = self.upload(files=(("ok.md", b"x"), ("big.md", b"x" * 65)))

        self.assertEqual(413, response.status_code)
        self.assertEqual("upload_too_large", response.json()["error"]["code"])
        self.assertEqual([], self.list_names())

    def test_a_failed_ingestion_is_reported_on_the_job(self):
        self.pipeline.ingest_error = RuntimeError("embedding service refused")

        job = self.wait(self.upload().json()["id"])

        self.assertEqual("failed", job["status"])
        self.assertIn("embedding service refused", job["error"])

    def test_jobs_are_visible_only_to_their_scope_and_to_admins(self):
        job_id = self.upload().json()["id"]
        self.wait(job_id)

        response = self.client.get(f"/v1/jobs/{job_id}", headers=GLOBEX)
        self.assertEqual(404, response.status_code)
        self.assertEqual("job_not_found", response.json()["error"]["code"])
        self.assertEqual(
            200, self.client.get(f"/v1/jobs/{job_id}", headers=OPS).status_code
        )

    def test_without_a_document_service_ingestion_is_unavailable(self):
        self.client = self.make_client(documents=None)

        response = self.upload()

        self.assertEqual(503, response.status_code)
        self.assertEqual("ingestion_unavailable", response.json()["error"]["code"])


class ManageDocumentTests(DocumentTestCase):
    def test_listing_shows_only_the_callers_documents(self):
        self.wait(self.upload().json()["id"])

        acme = self.client.get("/v1/documents", headers=ACME).json()["documents"]
        globex = self.client.get("/v1/documents", headers=GLOBEX).json()["documents"]

        self.assertEqual(["guide.md"], [item["name"] for item in acme])
        self.assertEqual(7, acme[0]["size"])
        self.assertEqual([], globex)

    def test_deleting_removes_the_file_and_its_scoped_chunks(self):
        self.wait(self.upload().json()["id"])
        path = self.pipeline.ingested[0]["sources"][0].path / "guide.md"

        self.assertEqual(
            404,
            self.client.delete("/v1/documents/guide.md", headers=GLOBEX).status_code,
        )
        self.assertEqual(1, len(self.pipeline.chunks))  # Another scope: untouched.
        self.assertTrue(path.exists())
        response = self.client.delete("/v1/documents/guide.md", headers=ACME)

        self.assertEqual(204, response.status_code)
        self.assertFalse(path.exists())
        self.assertEqual(
            And(Eq("tenant", "acme"), Eq("source", str(path))),
            self.pipeline.deleted[-1],
        )
        self.assertEqual([], self.pipeline.chunks)
        response = self.client.delete("/v1/documents/guide.md", headers=ACME)
        self.assertEqual("document_not_found", response.json()["error"]["code"])

    def test_a_failed_chunk_deletion_keeps_the_file_so_the_call_can_be_retried(self):
        self.wait(self.upload().json()["id"])
        path = self.pipeline.ingested[0]["sources"][0].path / "guide.md"
        self.pipeline.delete_error = ConnectionError("qdrant down")

        response = self.client.delete("/v1/documents/guide.md", headers=ACME)

        self.assertEqual(503, response.status_code)
        self.assertEqual("upstream_unavailable", response.json()["error"]["code"])
        self.assertTrue(path.exists())
        self.pipeline.delete_error = None
        self.assertEqual(
            204, self.client.delete("/v1/documents/guide.md", headers=ACME).status_code
        )
        self.assertFalse(path.exists())
        self.assertEqual([], self.pipeline.chunks)

    def test_chunks_left_behind_by_a_missing_file_can_still_be_deleted(self):
        self.wait(self.upload().json()["id"])
        path = self.pipeline.ingested[0]["sources"][0].path / "guide.md"
        path.unlink()

        response = self.client.delete("/v1/documents/guide.md", headers=ACME)

        self.assertEqual(204, response.status_code)
        self.assertEqual([], self.pipeline.chunks)

    def test_an_upload_during_a_running_job_does_not_touch_the_files_it_reads(self):
        self.pipeline.gate.clear()
        first = self.upload(files=(("guide.md", b"version 1"),)).json()["id"]
        deadline = time.monotonic() + 5
        while (
            self.client.get(f"/v1/jobs/{first}", headers=ACME).json()["status"]
            != "running"
        ):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)

        second = self.upload(files=(("guide.md", b"version 2"),))
        self.assertEqual(202, second.status_code)
        self.pipeline.gate.set()
        self.wait(first)
        self.wait(second.json()["id"])

        self.assertEqual(
            ["version 1", "version 2"],
            [call["contents"]["guide.md"] for call in self.pipeline.ingested],
        )
        self.assertEqual([], list((self.root / "data" / "incoming").iterdir()))

    def test_admins_sync_the_configured_folders_with_pruning(self):
        self.assertEqual(
            403, self.client.post("/v1/admin/sync", headers=ACME).status_code
        )

        response = self.client.post("/v1/admin/sync", headers=OPS)

        self.assertEqual(202, response.status_code)
        job = self.wait(response.json()["id"], OPS)
        self.assertEqual(("succeeded", "sync"), (job["status"], job["kind"]))
        (source,) = self.pipeline.ingested[0]["sources"]
        self.assertEqual(self.root / "shared", source.path)
        self.assertEqual({}, dict(source.metadata))
        self.assertTrue(self.pipeline.ingested[0]["prune"])


class JobStoreTests(unittest.TestCase):
    def test_finished_jobs_are_evicted_first_when_the_store_is_full(self):
        async def scenario():
            store = MemoryJobStore(max_jobs=2)
            running = Job.new("n", "upload", [])
            running.status = "running"
            done = Job.new("n", "upload", [])
            done.status = "succeeded"
            newest = Job.new("n", "upload", [])
            for job in (running, done, newest):
                await store.save(job)
            return [await store.get(job.id) for job in (running, done, newest)]

        running, done, newest = asyncio.run(scenario())

        self.assertIsNotNone(running)
        self.assertIsNone(done)
        self.assertIsNotNone(newest)

    def test_redis_jobs_round_trip_and_namespace_locks_exclude_each_other(self):
        import fakeredis

        from raglight.server.jobs import RedisJobStore

        async def scenario():
            store = RedisJobStore(
                fakeredis.FakeAsyncRedis(decode_responses=True), poll_seconds=0.01
            )
            job = Job.new("n", "upload", ["a.md"])
            await store.save(job)
            loaded = await store.get(job.id)
            order = []

            async def hold(label):
                async with store.namespace_lock("n"):
                    order.append(f"{label}-in")
                    await asyncio.sleep(0.03)
                    order.append(f"{label}-out")

            await asyncio.gather(hold("a"), hold("b"))
            return job, loaded, order, await store.get("missing")

        job, loaded, order, missing = asyncio.run(scenario())

        self.assertEqual(job, loaded)
        self.assertIsNone(missing)
        self.assertEqual(order[1], order[0].replace("-in", "-out"))


if __name__ == "__main__":
    unittest.main()
