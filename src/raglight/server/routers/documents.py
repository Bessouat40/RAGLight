"""Document upload, ingestion jobs, listing, deletion, and folder sync."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Response, UploadFile
from fastapi.responses import JSONResponse

from ..auth import Principal
from ..dependencies import Services, ServicesDep, require
from ..documents import (
    DocumentService,
    InvalidFileName,
    NothingToSync,
    Upload,
    UploadTooLarge,
)
from ..errors import ApiError, pipeline_error

router = APIRouter(tags=["documents"])


def _documents(services: Services) -> DocumentService:
    if services.documents is None:
        raise ApiError(
            503,
            "ingestion_unavailable",
            "Document ingestion is not configured on this server.",
        )
    return services.documents


def _accepted(job: Any) -> JSONResponse:
    return JSONResponse(
        status_code=202,
        content=job.to_dict(),
        headers={"Location": f"/v1/jobs/{job.id}"},
    )


@router.post("/v1/documents", status_code=202)
async def upload_documents(
    services: ServicesDep,
    files: list[UploadFile] = File(..., description="Files to ingest."),
    principal: Principal = require("ingest"),
) -> JSONResponse:
    """Store files for the caller's scope and ingest them in the background.

    Returns the job to poll at ``/v1/jobs/{id}``. A file with the same name
    replaces the earlier one.
    """

    documents = _documents(services)
    try:
        job = await documents.upload(
            principal,
            [Upload(file.filename or "", file.read) for file in files],
        )
    except InvalidFileName as error:
        raise ApiError(422, "invalid_file_name", str(error)) from error
    except UploadTooLarge as error:
        raise ApiError(413, "upload_too_large", str(error)) from error
    return _accepted(job)


@router.get("/v1/jobs/{job_id}")
async def get_job(
    job_id: str, services: ServicesDep, principal: Principal = require("ingest")
) -> dict[str, Any]:
    """Report an ingestion job: queued, running, succeeded, or failed."""

    job = await _documents(services).job(principal, job_id)
    if job is None:
        raise ApiError(404, "job_not_found", "No such job for this API key.")
    return job.to_dict()


@router.get("/v1/documents")
async def list_documents(
    services: ServicesDep, principal: Principal = require("ingest")
) -> dict[str, Any]:
    """List the files uploaded for the caller's scope."""

    return {"documents": _documents(services).list(principal)}


@router.delete("/v1/documents/{name}", status_code=204)
async def delete_document(
    name: str, services: ServicesDep, principal: Principal = require("ingest")
) -> Response:
    """Delete an uploaded file and its chunks from the caller's scope."""

    try:
        deleted = await _documents(services).delete(principal, name)
    except InvalidFileName as error:
        raise ApiError(422, "invalid_file_name", str(error)) from error
    except (ConnectionError, TimeoutError) as error:
        mapped = pipeline_error(error)
        assert mapped is not None
        raise mapped from error
    if deleted is None:
        raise ApiError(404, "document_not_found", "No such document for this API key.")
    return Response(status_code=204)


@router.post("/v1/admin/sync", status_code=202)
async def sync_folders(
    services: ServicesDep, principal: Principal = require("admin")
) -> JSONResponse:
    """Ingest ingestion.sync_folders, pruning files deleted from them."""

    try:
        job = await _documents(services).sync(principal)
    except NothingToSync as error:
        raise ApiError(400, "nothing_to_sync", str(error)) from error
    return _accepted(job)
