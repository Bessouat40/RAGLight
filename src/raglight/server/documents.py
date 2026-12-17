"""Uploaded documents: storage per caller scope and background ingestion.

Each caller scope (``Principal.namespace``) owns one folder under
``data_dir/uploads``. Uploading writes files there and starts a job that
ingests the whole folder with the caller's scope stamped on every chunk,
skipping unchanged files and pruning deleted ones.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
from uuid import uuid4

from ..models import And, Eq, FolderSource, RetrievalFilter
from .auth import Principal
from .jobs import Job, JobStore
from .settings import IngestionSettings

logger = logging.getLogger("raglight.server")

_SAFE_NAME = re.compile(r"[^/\\\x00-\x1f]{1,255}")
_READ_SIZE = 1024 * 1024


class InvalidFileName(ValueError):
    pass


class UploadTooLarge(ValueError):
    pass


class NothingToSync(ValueError):
    pass


@dataclass(frozen=True)
class Upload:
    """One incoming file: its name and an async ``read(size)``."""

    name: str
    read: Callable[[int], Awaitable[bytes]]


def check_file_name(name: str) -> str:
    if (
        not _SAFE_NAME.fullmatch(name)
        or name.startswith(".")
        or name != name.strip()
        or name in {".", ".."}
    ):
        raise InvalidFileName(
            f"invalid file name {name!r}: use a plain name without folders "
            "that does not start with a dot"
        )
    return name


class DocumentService:
    def __init__(
        self,
        settings: IngestionSettings,
        pipeline: Any,
        jobs: JobStore,
    ) -> None:
        self._settings = settings
        self._pipeline = pipeline
        self.jobs = jobs
        self._data_dir = Path(settings.data_dir).resolve()
        self._slots = asyncio.Semaphore(settings.max_concurrent_jobs)
        self._tasks: set[asyncio.Task[None]] = set()

    def folder(self, principal: Principal) -> Path:
        return self._data_dir / "uploads" / principal.namespace

    # ------------------------------------------------------------------
    # Upload and ingestion

    async def upload(self, principal: Principal, files: Sequence[Upload]) -> Job:
        names = [check_file_name(upload.name) for upload in files]
        if not names:
            raise InvalidFileName("send at least one file")
        if len(set(names)) != len(names):
            raise InvalidFileName("each file name may appear only once")
        incoming = self._data_dir / "incoming" / uuid4().hex
        incoming.mkdir(parents=True)
        try:
            for upload in files:
                await self._receive(upload, incoming / upload.name)
            folder = self.folder(principal)
            folder.mkdir(parents=True, exist_ok=True)
            for name in names:
                os.replace(incoming / name, folder / name)
        finally:
            shutil.rmtree(incoming, ignore_errors=True)
        source = FolderSource(
            path=self.folder(principal),
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            metadata=dict(principal.scope),
        )
        return await self._start(
            Job.new(principal.namespace, "upload", names),
            [source],
            lock=f"uploads:{principal.namespace}",
        )

    async def _receive(self, upload: Upload, target: Path) -> None:
        size = 0
        with target.open("wb") as handle:
            while chunk := await upload.read(_READ_SIZE):
                size += len(chunk)
                if size > self._settings.max_upload_bytes:
                    raise UploadTooLarge(
                        f"{upload.name} is larger than "
                        f"{self._settings.max_upload_bytes} bytes"
                    )
                handle.write(chunk)

    async def sync(self, principal: Principal) -> Job:
        folders = self._settings.sync_folders
        if not folders:
            raise NothingToSync("ingestion.sync_folders is empty")
        sources = [
            FolderSource(
                path=Path(folder).resolve(),
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            for folder in folders
        ]
        return await self._start(
            Job.new(principal.namespace, "sync", [str(folder) for folder in folders]),
            sources,
            lock="sync",
        )

    async def _start(self, job: Job, sources: list[FolderSource], *, lock: str) -> Job:
        await self.jobs.save(job)
        task = asyncio.create_task(self._run(job, sources, lock))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _run(self, job: Job, sources: list[FolderSource], lock: str) -> None:
        try:
            async with self.jobs.namespace_lock(lock), self._slots:
                job.status, job.started_at = "running", time.time()
                await self.jobs.save(job)
                result = await asyncio.to_thread(
                    self._pipeline.ingest,
                    sources,
                    replace_on=["source"],
                    skip_unchanged=True,
                    prune=True,
                )
            job.status, job.result = "succeeded", result.to_dict()
        except asyncio.CancelledError:
            job.status, job.error = "failed", "the server stopped during ingestion"
            raise
        except Exception as error:  # noqa: BLE001 - reported on the job
            logger.exception("ingestion job %s failed", job.id, extra={"job": job.id})
            job.status = "failed"
            job.error = f"{type(error).__name__}: {error}"[:1000]
        finally:
            job.finished_at = time.time()
            try:
                await asyncio.shield(self.jobs.save(job))
            except Exception:  # noqa: BLE001 - nothing else to report to
                logger.exception("could not record the end of job %s", job.id)

    async def job(self, principal: Principal, job_id: str) -> Job | None:
        job = await self.jobs.get(job_id)
        if job is None:
            return None
        if job.namespace != principal.namespace and not principal.can("admin"):
            return None
        return job

    # ------------------------------------------------------------------
    # Listing and deletion

    def list(self, principal: Principal) -> list[dict[str, Any]]:
        folder = self.folder(principal)
        if not folder.is_dir():
            return []
        return [
            {
                "name": path.name,
                "size": path.stat().st_size,
                "modified_at": path.stat().st_mtime,
            }
            for path in sorted(folder.iterdir())
            if path.is_file()
        ]

    async def delete(self, principal: Principal, name: str) -> int | None:
        """Delete one uploaded file and its chunks; None if there is no such file."""

        path = self.folder(principal) / check_file_name(name)
        async with self.jobs.namespace_lock(f"uploads:{principal.namespace}"):
            if not path.is_file():
                return None
            path.unlink()
            match: RetrievalFilter = Eq("source", str(path))
            scope = principal.retrieval_filter()
            if isinstance(scope, And):
                match = And(*scope.filters, match)
            elif scope is not None:
                match = And(scope, match)
            return int(await asyncio.to_thread(self._pipeline.delete, match=match))

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.jobs.close()
