"""Tool adapters, registry, and the built-in retrieval capability."""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
import inspect
import json
from typing import Any

from ..contracts import BrowsableVectorStore, Reranker, VectorStore
from ..models import And, Document, Eq, In, MatchNone, RetrievalFilter
from ..models.retrieval_filter import normalize_retrieval_filter
from .contracts import AgentTool
from .models import ToolResult, ToolSpec

ToolHandlerResult = str | ToolResult
Citer = Callable[[Document], int]
"""Return the run-wide citation number of a document, assigning it if new."""
ToolHandler = Callable[
    [Mapping[str, Any]], ToolHandlerResult | Awaitable[ToolHandlerResult]
]


class FunctionTool:
    """Expose a Python callable through the stable agent-tool contract."""

    def __init__(
        self,
        name: str,
        description: str,
        handler: ToolHandler,
        input_schema: Mapping[str, Any] | None = None,
    ) -> None:
        spec = ToolSpec(name, description, input_schema or {})
        if not callable(handler):
            raise TypeError("tool handler must be callable")
        self.name = spec.name
        self.description = spec.description
        self.input_schema = spec.input_schema
        self._handler = handler

    def run(self, arguments: Mapping[str, Any]) -> ToolResult | Awaitable[ToolResult]:
        value = self._handler(arguments)
        if inspect.isawaitable(value):

            async def normalized() -> ToolResult:
                return self._normalize(await value)

            return normalized()
        return self._normalize(value)

    @staticmethod
    def _normalize(value: ToolHandlerResult) -> ToolResult:
        if isinstance(value, ToolResult):
            return value
        if isinstance(value, str):
            return ToolResult(value)
        raise TypeError("tool handlers must return str or ToolResult")


class ToolRegistry:
    """Hold ready tool instances under deterministic normalized names."""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(
            ToolSpec(tool.name, tool.description, tool.input_schema)
            for tool in (self._tools[name] for name in self.names)
        )

    def register(self, tool: AgentTool) -> None:
        if not isinstance(tool, AgentTool):
            raise TypeError("agent tools must implement the AgentTool protocol")
        spec = ToolSpec(tool.name, tool.description, tool.input_schema)
        if spec.name in self._tools:
            raise ValueError(f"agent tool '{spec.name}' is already registered")
        self._tools[spec.name] = tool

    def get(self, name: str) -> AgentTool:
        normalized = name.strip().lower()
        try:
            return self._tools[normalized]
        except KeyError as error:
            available = ", ".join(self.names) or "none"
            raise LookupError(
                f"Unknown agent tool '{normalized}'. Available tools: {available}"
            ) from error


class RetrievalTool:
    """Expose vector retrieval and optional reranking as one agent tool."""

    name = "retrieve"
    description = (
        "Search the knowledge base for chunks relevant to a query. Each result "
        "shows its metadata, including 'source' and 'chunk_index'. Optionally "
        "narrow the search with 'filter', an object of exact metadata values, "
        'for example {"source": "/docs/guide.md"} to search one document; a '
        "list value matches any of its items."
    )
    input_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1},
            "filter": {
                "type": "object",
                "additionalProperties": {
                    "anyOf": [
                        {"type": ["string", "number", "boolean"]},
                        {
                            "type": "array",
                            "items": {"type": ["string", "number", "boolean"]},
                        },
                    ]
                },
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        vector_store: VectorStore,
        *,
        top_k: int,
        reranker: Reranker | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._top_k = top_k
        self._reranker = reranker

    def run(self, arguments: Mapping[str, Any]) -> ToolResult:
        return self.run_scoped(arguments)

    def run_scoped(
        self,
        arguments: Mapping[str, Any],
        *,
        retrieval_filter: RetrievalFilter | None = None,
        cite: Citer | None = None,
    ) -> ToolResult:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("retrieve requires a non-empty string 'query'")
        requested_top_k = arguments.get("top_k", self._top_k)
        if not isinstance(requested_top_k, int) or isinstance(requested_top_k, bool):
            raise ValueError("retrieve 'top_k' must be an integer")
        if requested_top_k < 1:
            raise ValueError("retrieve 'top_k' must be greater than zero")
        effective_top_k = min(requested_top_k, self._top_k)
        normalized_query = query.strip()
        normalized_filter = _within_scope(
            retrieval_filter, _agent_filter(arguments.get("filter"))
        )
        if isinstance(normalized_filter, MatchNone):
            documents = []
        elif normalized_filter is None:
            documents = self._vector_store.similarity_search(
                normalized_query,
                k=effective_top_k,
            )
        else:
            documents = self._vector_store.similarity_search(
                normalized_query,
                k=effective_top_k,
                retrieval_filter=normalized_filter,
            )
        retrieved_count = len(documents)
        if self._reranker is not None:
            documents = self._reranker.rerank(
                normalized_query,
                documents,
                effective_top_k,
            )
        content = "\n\n".join(
            _format_chunk(f"[{number}]", document)
            for number, document in zip(
                _citation_numbers(documents, cite), documents, strict=True
            )
        )
        return ToolResult(
            content=content,
            sources=documents,
            metadata={
                "query": normalized_query,
                "requested_top_k": effective_top_k,
                "retrieved_count": retrieved_count,
                "result_count": len(documents),
                "reranked": self._reranker is not None,
            },
        )


class KnowledgeBaseDescriptionTool:
    """Summarize which documents and metadata fields the agent can access."""

    name = "describe_knowledge_base"
    description = (
        "List the documents in the knowledge base with their chunk counts, and "
        "the metadata fields with example values. Use it to learn what exists "
        "before searching, and to find exact values for the retrieve 'filter' "
        "and read_document 'source' arguments."
    )
    input_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def __init__(
        self,
        vector_store: BrowsableVectorStore,
        *,
        scan_limit: int = 2000,
        max_documents: int = 50,
        max_values: int = 5,
    ) -> None:
        self._vector_store = vector_store
        self._scan_limit = scan_limit
        self._max_documents = max_documents
        self._max_values = max_values

    def run(self, arguments: Mapping[str, Any]) -> ToolResult:
        return self.run_scoped(arguments)

    def run_scoped(
        self,
        arguments: Mapping[str, Any],
        *,
        retrieval_filter: RetrievalFilter | None = None,
        cite: Citer | None = None,
    ) -> ToolResult:
        del cite  # The description returns no citable sources.
        scope = _within_scope(retrieval_filter, None)
        documents = (
            []
            if isinstance(scope, MatchNone)
            else self._vector_store.get_documents(match=scope, limit=self._scan_limit)
        )
        truncated = len(documents) >= self._scan_limit
        chunk_counts = Counter(
            str(document.metadata.get("source", "(no source)"))
            for document in documents
        )
        examples: dict[str, list[str]] = {}
        for document in documents:
            for field, value in document.metadata.items():
                if field in _UNDESCRIBED_FIELDS:
                    continue
                values = examples.setdefault(field, [])
                rendered = json.dumps(value, ensure_ascii=False, default=str)
                if rendered not in values and len(values) < self._max_values:
                    values.append(rendered)

        if not documents:
            content = "The accessible knowledge base is empty."
        else:
            scanned = (
                f"Scanned the first {len(documents)} chunks only; counts and "
                "values may be incomplete."
                if truncated
                else f"Scanned all {len(documents)} accessible chunks."
            )
            lines = [scanned, "Documents (source: chunks):"]
            for source, count in sorted(chunk_counts.items())[: self._max_documents]:
                lines.append(f"- {source}: {count} chunk{'s' if count != 1 else ''}")
            if len(chunk_counts) > self._max_documents:
                lines.append(
                    f"- ... {len(chunk_counts) - self._max_documents} more documents"
                )
            if examples:
                lines.append("Metadata fields (example values):")
                lines.extend(
                    f"- {field}: {', '.join(values)}"
                    for field, values in sorted(examples.items())
                )
            content = "\n".join(lines)
        return ToolResult(
            content=content,
            metadata={
                "scanned_chunks": len(documents),
                "truncated": truncated,
                "document_count": len(chunk_counts),
                "fields": sorted(examples),
            },
        )


class ReadDocumentTool:
    """Read consecutive chunks of one document in their original order."""

    name = "read_document"

    def __init__(
        self,
        vector_store: BrowsableVectorStore,
        *,
        default_count: int = 5,
        max_count: int = 20,
        max_document_chunks: int = 1000,
    ) -> None:
        self._vector_store = vector_store
        self._default_count = default_count
        self._max_count = max_count
        self._max_document_chunks = max_document_chunks
        self.description = (
            "Read consecutive chunks of one document, in order, by its exact "
            "'source'. Use it to see the text around an interesting retrieve "
            "result, for example start=chunk_index - 1, or to read a document "
            f"from the beginning. Returns up to {max_count} chunks per call."
        )
        self.input_schema: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "start": {"type": "integer", "minimum": 0},
                "count": {"type": "integer", "minimum": 1, "maximum": max_count},
            },
            "required": ["source"],
            "additionalProperties": False,
        }

    def run(self, arguments: Mapping[str, Any]) -> ToolResult:
        return self.run_scoped(arguments)

    def run_scoped(
        self,
        arguments: Mapping[str, Any],
        *,
        retrieval_filter: RetrievalFilter | None = None,
        cite: Citer | None = None,
    ) -> ToolResult:
        source = arguments.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError("read_document requires a non-empty string 'source'")
        start = _integer_argument(arguments, "start", 0, minimum=0)
        count = min(
            _integer_argument(arguments, "count", self._default_count, minimum=1),
            self._max_count,
        )
        scope = _within_scope(retrieval_filter, Eq("source", source))
        documents = (
            []
            if isinstance(scope, MatchNone)
            else self._vector_store.get_documents(
                match=scope, limit=self._max_document_chunks
            )
        )
        metadata: dict[str, Any] = {"source": source, "total_chunks": len(documents)}
        if not documents:
            return ToolResult(
                content=(
                    f"No accessible document has source {source!r}. Use "
                    "describe_knowledge_base or retrieve to find exact sources."
                ),
                metadata=metadata,
            )
        ordered = sorted(documents, key=_chunk_position)
        window = ordered[start : start + count]
        total = len(ordered)
        if not window:
            content = f"{source} has {total} chunks; start must be below {total}."
        else:
            header = f"{source}: chunks {start}-{start + len(window) - 1} of {total}"
            content = "\n\n".join(
                [header]
                + [
                    _format_chunk(f"[{number}]", document)
                    for number, document in zip(
                        _citation_numbers(window, cite), window, strict=True
                    )
                ]
            )
        metadata["start"] = start
        metadata["returned_chunks"] = len(window)
        return ToolResult(content=content, sources=window, metadata=metadata)


SCOPED_TOOLS = (RetrievalTool, KnowledgeBaseDescriptionTool, ReadDocumentTool)
"""Built-in tools that receive the caller's retrieval scope on every run."""

_HIDDEN_METADATA = frozenset({"content_hash"})
_UNDESCRIBED_FIELDS = _HIDDEN_METADATA | {"source", "chunk_index"}


def _citation_numbers(documents: list[Document], cite: Citer | None) -> list[int]:
    if cite is None:
        return list(range(1, len(documents) + 1))
    return [cite(document) for document in documents]


def _format_chunk(label: str, document: Document) -> str:
    shown = {
        key: value
        for key, value in document.metadata.items()
        if key not in _HIDDEN_METADATA
    }
    if not shown:
        return f"{label}\n{document.page_content}"
    rendered = json.dumps(shown, ensure_ascii=False, default=str)
    return f"{label} {rendered}\n{document.page_content}"


def _chunk_position(document: Document) -> tuple[int, int]:
    index = document.metadata.get("chunk_index")
    if isinstance(index, int) and not isinstance(index, bool):
        return (0, index)
    return (1, 0)


def _integer_argument(
    arguments: Mapping[str, Any], name: str, default: int, *, minimum: int
) -> int:
    value = arguments.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"'{name}' must be an integer of at least {minimum}")
    return value


def _agent_filter(value: object) -> RetrievalFilter | None:
    """Translate an agent's metadata equality object into a retrieval filter."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("'filter' must be an object mapping metadata fields to values")
    terms: list[RetrievalFilter] = []
    for field, expected in value.items():
        try:
            if isinstance(expected, list):
                terms.append(In(field, expected))
            else:
                terms.append(Eq(field, expected))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"invalid 'filter' value for {field!r}: {error}"
            ) from error
    if not terms:
        return None
    return terms[0] if len(terms) == 1 else And(*terms)


def _within_scope(
    scope: RetrievalFilter | None, narrowing: RetrievalFilter | None
) -> RetrievalFilter | None:
    """Combine the caller's scope with an agent filter that can only narrow it."""

    if scope is None and narrowing is None:
        return None
    if scope is None:
        combined = narrowing
    elif narrowing is None:
        combined = scope
    else:
        combined = And(scope, narrowing)
    assert combined is not None
    return normalize_retrieval_filter(combined)
