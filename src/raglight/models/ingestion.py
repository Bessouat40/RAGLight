"""Provider-independent models for filesystem ingestion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

RESERVED_METADATA = frozenset({"source", "content_hash", "chunk_index"})

DEFAULT_IGNORED_DIRECTORIES = (
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
)


@dataclass(frozen=True, slots=True)
class FolderSource:
    """Describe one directory tree to discover and process."""

    path: Path | str
    recursive: bool = True
    ignored_directories: tuple[str, ...] = DEFAULT_IGNORED_DIRECTORIES
    chunk_size: int = 2500
    chunk_overlap: int = 250
    metadata: Mapping[str, str | int | float | bool] = field(default_factory=dict)
    """Values stamped on every chunk of this folder, over the processor's own."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        for key, value in dict(self.metadata).items():
            if not isinstance(key, str) or not key:
                raise ValueError("folder metadata keys must be non-empty strings")
            if key in RESERVED_METADATA:
                raise ValueError(f"folder metadata key {key!r} is reserved")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"folder metadata {key!r} must be a scalar value")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        object.__setattr__(self, "ignored_directories", tuple(self.ignored_directories))
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if any(
            not name or Path(name).name != name for name in self.ignored_directories
        ):
            raise ValueError("ignored directories must be non-empty directory names")


@dataclass(frozen=True, slots=True)
class IngestionSkip:
    """Explain why one discovered filesystem entry was not processed."""

    path: str
    reason: Literal["unsupported_file_type", "symlink", "unchanged"]

    def to_dict(self) -> dict[str, str]:
        """Return a transport-friendly representation."""

        return {"path": self.path, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class IngestionFailure:
    """Describe a per-file failure without discarding successful files."""

    path: str
    stage: Literal["discovery", "processing", "indexing", "pruning"]
    error: str

    def to_dict(self) -> dict[str, str]:
        """Return a transport-friendly representation."""

        return {"path": self.path, "stage": self.stage, "error": self.error}


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summarize a completed ingestion operation."""

    discovered_count: int
    processed_count: int
    indexed_count: int
    skipped: tuple[IngestionSkip, ...] = field(default_factory=tuple)
    failures: tuple[IngestionFailure, ...] = field(default_factory=tuple)
    pruned_sources: tuple[str, ...] = field(default_factory=tuple)
    pruned_count: int = 0

    def __post_init__(self) -> None:
        counts = (
            self.discovered_count,
            self.processed_count,
            self.indexed_count,
            self.pruned_count,
        )
        if any(count < 0 for count in counts):
            raise ValueError("ingestion counts must be non-negative")
        # Pruning failures concern stored sources, not discovered entries.
        discovered_failures = sum(
            failure.stage != "pruning" for failure in self.failures
        )
        classified_count = (
            self.processed_count + self.skipped_count + discovered_failures
        )
        if self.discovered_count != classified_count:
            raise ValueError(
                "discovered_count must equal processed, skipped, and failed entries"
            )

    @property
    def skipped_count(self) -> int:
        """Return the number of explicitly skipped entries."""

        return len(self.skipped)

    @property
    def failed_count(self) -> int:
        """Return the number of failed entries."""

        return len(self.failures)

    @property
    def skipped_files(self) -> tuple[str, ...]:
        """Return skipped paths in deterministic discovery order."""

        return tuple(skipped.path for skipped in self.skipped)

    def to_dict(self) -> dict[str, object]:
        """Return a transport-friendly representation for delivery layers."""

        return {
            "discovered_count": self.discovered_count,
            "processed_count": self.processed_count,
            "indexed_count": self.indexed_count,
            "skipped_count": self.skipped_count,
            "failed_count": self.failed_count,
            "skipped": [entry.to_dict() for entry in self.skipped],
            "failures": [failure.to_dict() for failure in self.failures],
            "pruned_count": self.pruned_count,
            "pruned_sources": list(self.pruned_sources),
        }
