"""Provider-independent filesystem ingestion orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

from ..contracts import DocumentProcessor, IngestionVectorStore
from ..models import (
    And,
    Document,
    Eq,
    FolderSource,
    IngestionFailure,
    IngestionResult,
    IngestionSkip,
    Or,
    RetrievalFilter,
)


class DocumentProcessorRegistry(Protocol):
    """Resolve document processor factories by normalized file extension."""

    @property
    def names(self) -> tuple[str, ...]: ...

    def create(self, name: str, /, **options: Any) -> DocumentProcessor: ...


def ingest_folders(
    sources: Sequence[FolderSource],
    *,
    vector_store: object,
    processors: DocumentProcessorRegistry | None,
    replace_on: Sequence[str] | None = None,
    skip_unchanged: bool = False,
    prune: bool = False,
) -> IngestionResult:
    """Discover, process, and persist files in deterministic order."""

    if not sources:
        raise ValueError("at least one folder source is required")
    if processors is None:
        raise RuntimeError("directory ingestion requires a document processor registry")
    if not isinstance(vector_store, IngestionVectorStore):
        raise TypeError(
            "directory ingestion requires a vector store with add_documents, "
            "replace_documents, get_documents, and delete_documents"
        )

    replace_fields: tuple[str, ...] = ()
    if replace_on is not None:
        if isinstance(replace_on, (str, bytes)) or not isinstance(replace_on, Sequence):
            raise TypeError("replace_on must be a sequence of metadata field names")
        replace_fields = tuple(replace_on)
        if not replace_fields or any(
            not isinstance(field, str) or not field or field.strip() != field
            for field in replace_fields
        ):
            raise ValueError("replace_on must contain non-empty metadata field names")
        replace_fields = tuple(dict.fromkeys(replace_fields))

    validated_sources = [(source, _validated_root(source.path)) for source in sources]
    available_extensions = set(processors.names)
    discovered_count = 0
    processed_count = 0
    indexed_count = 0
    skipped: list[IngestionSkip] = []
    failures: list[IngestionFailure] = []
    claimed_identities: dict[Identity, str] = {}
    pruned_sources: list[str] = []
    pruned_count = 0

    for source, root in validated_sources:
        discovered, discovery_failures = _discover_files(root, source)
        discovered_count += len(discovered) + len(discovery_failures)
        failures.extend(discovery_failures)

        for path in discovered:
            if path.is_symlink():
                skipped.append(IngestionSkip(path=str(path), reason="symlink"))
                continue

            extension = path.suffix.lower().removeprefix(".")
            if not extension or extension not in available_extensions:
                skipped.append(
                    IngestionSkip(path=str(path), reason="unsupported_file_type")
                )
                continue

            try:
                content_hash = _content_hash(path, source)
            except OSError as error:
                failures.append(
                    IngestionFailure(
                        path=str(path),
                        stage="processing",
                        error=_error_message(error),
                    )
                )
                continue

            if skip_unchanged:
                try:
                    unchanged = bool(
                        vector_store.get_documents(
                            match=And(
                                Eq("source", str(path)),
                                Eq("content_hash", content_hash),
                            ),
                            limit=1,
                        )
                    )
                except Exception as error:
                    failures.append(
                        IngestionFailure(
                            path=str(path),
                            stage="indexing",
                            error=_error_message(error),
                        )
                    )
                    continue
                if unchanged:
                    skipped.append(IngestionSkip(path=str(path), reason="unchanged"))
                    continue

            try:
                processor = processors.create(extension)
                processed = processor.process(
                    str(path),
                    chunk_size=source.chunk_size,
                    chunk_overlap=source.chunk_overlap,
                )
                chunks, match, identities = _prepare_chunks(
                    processed, path, replace_fields, content_hash, source.metadata
                )
                _claim_identities(
                    identities, str(path), replace_fields, claimed_identities
                )
            except Exception as error:
                failures.append(
                    IngestionFailure(
                        path=str(path),
                        stage="processing",
                        error=_error_message(error),
                    )
                )
                continue

            try:
                if match is not None:
                    vector_store.replace_documents(chunks, match=match)
                elif chunks or not replace_fields:
                    vector_store.add_documents(chunks)
            except Exception as error:
                failures.append(
                    IngestionFailure(
                        path=str(path),
                        stage="indexing",
                        error=_error_message(error),
                    )
                )
                continue

            processed_count += 1
            indexed_count += len(chunks)

        if prune:
            sources_removed, chunks_removed, prune_failures = _prune_deleted_files(
                root, vector_store
            )
            pruned_sources.extend(sources_removed)
            pruned_count += chunks_removed
            failures.extend(prune_failures)

    return IngestionResult(
        discovered_count=discovered_count,
        processed_count=processed_count,
        indexed_count=indexed_count,
        skipped=tuple(skipped),
        failures=tuple(failures),
        pruned_sources=tuple(pruned_sources),
        pruned_count=pruned_count,
    )


_PRUNE_PAGE_SIZE = 64


def _prune_deleted_files(
    root: Path, vector_store: IngestionVectorStore
) -> tuple[list[str], int, list[IngestionFailure]]:
    """Delete chunks of ingested files under ``root`` that no longer exist.

    Every ingested file has exactly one ``chunk_index`` 0 chunk per version,
    so listing those enumerates stored files without scanning every chunk.
    The listing has no offset: deleted files drop out of the next page, and
    the page grows only when a full page holds nothing new to prune.
    """

    removed: list[str] = []
    removed_count = 0
    failures: list[IngestionFailure] = []
    attempted: set[str] = set()
    limit = _PRUNE_PAGE_SIZE
    while True:
        try:
            heads = vector_store.get_documents(match=Eq("chunk_index", 0), limit=limit)
        except Exception as error:
            failures.append(
                IngestionFailure(
                    path=str(root), stage="pruning", error=_error_message(error)
                )
            )
            break
        stale = sorted(
            {
                source
                for head in heads
                if isinstance(source := head.metadata.get("source"), str)
                and source not in attempted
                and Path(source).is_relative_to(root)
                and not Path(source).exists()
            }
        )
        for source in stale:
            attempted.add(source)
            try:
                removed_count += vector_store.delete_documents(
                    match=Eq("source", source)
                )
            except Exception as error:
                failures.append(
                    IngestionFailure(
                        path=source, stage="pruning", error=_error_message(error)
                    )
                )
                continue
            removed.append(source)
        if len(heads) < limit:
            break
        if not stale:
            limit *= 2
    return removed, removed_count, failures


def _validated_root(path: Path | str) -> Path:
    root = Path(path)
    if not root.exists():
        raise ValueError(f"folder source does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"folder source is not a directory: {root}")
    return root


def _discover_files(
    root: Path,
    source: FolderSource,
) -> tuple[list[Path], list[IngestionFailure]]:
    discovered: list[Path] = []
    failures: list[IngestionFailure] = []

    def visit(directory: Path) -> None:
        try:
            entries = sorted(
                directory.iterdir(),
                key=lambda entry: (entry.name.casefold(), entry.name),
            )
        except OSError as error:
            failures.append(
                IngestionFailure(
                    path=str(directory),
                    stage="discovery",
                    error=_error_message(error),
                )
            )
            return

        for entry in entries:
            if entry.is_symlink():
                discovered.append(entry)
            elif entry.is_file():
                discovered.append(entry)
            elif (
                source.recursive
                and entry.is_dir()
                and entry.name not in source.ignored_directories
            ):
                visit(entry)

    visit(root)
    return discovered, failures


Identity = tuple[tuple[type, object], ...]


def _content_hash(path: Path, source: FolderSource) -> str:
    """Fingerprint file bytes and the chunk settings that shape its chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    digest.update(f"\0{source.chunk_size}\0{source.chunk_overlap}".encode())
    if source.metadata:
        digest.update(json.dumps(sorted(source.metadata.items())).encode())
    return digest.hexdigest()


def _claim_identities(
    identities: Sequence[Identity],
    path: str,
    fields: tuple[str, ...],
    claimed: dict[Identity, str],
) -> None:
    """Reject identities that another file already used in this ingestion."""

    for identity in identities:
        owner = claimed.get(identity)
        if owner is not None and owner != path:
            values = {field: value for field, (_, value) in zip(fields, identity)}
            raise ValueError(
                f"replace_on identity {values!r} is already used by {owner} "
                "in this ingestion"
            )
    for identity in identities:
        claimed.setdefault(identity, path)


def _prepare_chunks(
    processed: dict[str, list[Document]],
    path: Path,
    replace_fields: tuple[str, ...],
    content_hash: str,
    folder_metadata: Mapping[str, Any],
) -> tuple[list[Document], RetrievalFilter | None, list[Identity]]:
    if not isinstance(processed, dict):
        raise TypeError("document processor must return a dictionary")
    chunks = processed.get("chunks")
    if not isinstance(chunks, list):
        raise TypeError("document processor result must contain a 'chunks' list")

    normalized: list[Document] = []
    matches: dict[Identity, RetrievalFilter] = {}
    for chunk_index, chunk in enumerate(chunks):
        if not isinstance(chunk, Document):
            raise TypeError("document processor chunks must be Document values")
        metadata = {
            **chunk.metadata,
            **folder_metadata,
            "source": str(path),
            "content_hash": content_hash,
            "chunk_index": chunk_index,
        }
        if replace_fields and all(field in metadata for field in replace_fields):
            terms = _replacement_terms(metadata, replace_fields)
            identity = tuple((type(term.value), term.value) for term in terms)
            if identity not in matches:
                matches[identity] = terms[0] if len(terms) == 1 else And(*terms)
        metadata = {
            key: value if isinstance(value, (str, int, float, bool)) else str(value)
            for key, value in metadata.items()
        }
        normalized.append(Document(page_content=chunk.page_content, metadata=metadata))

    match = (
        Or(*matches.values())
        if len(matches) > 1
        else next(iter(matches.values()), None)
    )
    return normalized, match, list(matches)


def _replacement_terms(metadata: dict[str, Any], fields: tuple[str, ...]) -> list[Eq]:
    terms: list[Eq] = []
    for field in fields:
        try:
            terms.append(Eq(field, metadata[field]))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"invalid replace_on metadata {field!r}: {error}"
            ) from error
    return terms


def _error_message(error: Exception) -> str:
    message = str(error).strip()
    return message or type(error).__name__
