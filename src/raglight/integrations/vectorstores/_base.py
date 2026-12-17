from __future__ import annotations

from pathlib import Path
from typing import Any, List, Dict, Optional
import logging

from ...contracts import EmbeddingModel
from ...models import And, Document, Eq, In, MatchNone, Or, RetrievalFilter
from ...models.retrieval_filter import normalize_retrieval_filter
from .bm25_index import BM25Index


class VectorStoreAdapter:
    """
    Abstract base class for vector store implementations.

    This class provides shared BM25/hybrid search logic and defines the
    storage methods that concrete implementations must provide.
    """

    def __init__(
        self,
        persist_directory: str,
        embeddings_model: EmbeddingModel,
        search_type: str = "semantic",
        alpha: float = 0.5,
    ) -> None:
        self.embeddings_model = embeddings_model
        self.persist_directory: str = persist_directory
        self.vector_store: Any = None
        self.vector_store_classes: Any = None
        self.search_type = search_type
        self.alpha = alpha
        self._bm25 = BM25Index()
        self._bm25_stale = False

    # ------------------------------------------------------------------
    # BM25 / hybrid helpers (shared across all backends)
    # ------------------------------------------------------------------

    def _bm25_path(self) -> Optional[Path]:
        collection_name = getattr(self, "collection_name", None)
        if not self.persist_directory or not collection_name:
            return None
        return Path(self.persist_directory) / f"bm25_{collection_name}.json"

    def _update_bm25(self, documents: List[Document]) -> None:
        if self._bm25_stale:
            return
        self._bm25.add_documents(documents)
        self._save_bm25()

    def _load_or_defer_bm25(self) -> None:
        """Load the saved lexical index, or rebuild it from the store on first use."""

        bm25_path = self._bm25_path()
        if bm25_path and bm25_path.exists():
            self._bm25.load(bm25_path)
        else:
            self._bm25_stale = True

    def _invalidate_bm25(self) -> None:
        """Drop the lexical index after a deletion; the next search rebuilds it."""

        self._bm25 = BM25Index()
        self._bm25_stale = True
        bm25_path = self._bm25_path()
        if bm25_path:
            bm25_path.unlink(missing_ok=True)

    def _read_bm25_documents(self) -> List[Document]:
        raise NotImplementedError

    def _reset_bm25(self, documents: List[Document]) -> None:
        index = BM25Index()
        index.add_documents(documents)
        self._bm25 = index
        self._save_bm25()

    def _save_bm25(self) -> None:
        bm25_path = self._bm25_path()
        if bm25_path:
            self._bm25.save(bm25_path)

    def _bm25_search(
        self,
        question: str,
        k: int,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> List[Document]:
        if self._bm25_stale:
            self._reset_bm25(self._read_bm25_documents())
            self._bm25_stale = False
        if retrieval_filter is None:
            return [
                self._bm25.documents[idx]
                for idx, _score in self._bm25.search(question, k)
            ]
        # The scope is applied to the whole ranking, not to an unscoped top k,
        # so in-scope chunks are never crowded out by out-of-scope ones.
        ranking = self._bm25.search(question, len(self._bm25.documents))
        scoped = (
            self._bm25.documents[idx]
            for idx, _score in ranking
            if matches_metadata(self._bm25.documents[idx].metadata, retrieval_filter)
        )
        return [document for _, document in zip(range(k), scoped)]

    def _rrf(
        self, ranked_lists: List[List[Document]], k_rrf: int = 60
    ) -> List[Document]:
        scores: Dict[tuple[str, int], float] = {}
        by_text: Dict[str, List[Document]] = {}
        for ranked in ranked_lists:
            seen = set()
            for rank, doc in enumerate(ranked):
                variants = by_text.setdefault(doc.page_content, [])
                if doc not in variants:
                    variants.append(doc)
                key = (doc.page_content, variants.index(doc))
                if key in seen:
                    continue
                seen.add(key)
                scores[key] = scores.get(key, 0) + 1 / (k_rrf + rank + 1)
        sorted_keys = sorted(scores, key=scores.__getitem__, reverse=True)
        return [by_text[text][variant] for text, variant in sorted_keys]

    def _hybrid_search(
        self,
        question: str,
        k: int,
        retrieval_filter: RetrievalFilter | None,
    ) -> List[Document]:
        fetch_k = k * 2
        semantic_docs = self._semantic_search(question, fetch_k, retrieval_filter)
        bm25_docs = self._bm25_search(question, fetch_k, retrieval_filter)
        return self._rrf([semantic_docs, bm25_docs])[:k]

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    def _semantic_search(
        self,
        question: str,
        k: int,
        retrieval_filter: RetrievalFilter | None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        """Backend-specific dense vector search."""
        raise NotImplementedError

    def add_documents(self, documents: List[Document]) -> None:
        raise NotImplementedError

    def add_class_documents(self, documents: List[Document]) -> None:
        raise NotImplementedError

    def similarity_search_class(
        self,
        question: str,
        k: int = 5,
        *,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> List[Document]:
        raise NotImplementedError

    def get_available_collections(self) -> List[str]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Shared similarity_search with search_type routing
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        question: str,
        k: int = 5,
        *,
        retrieval_filter: RetrievalFilter | None = None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        if retrieval_filter is not None:
            retrieval_filter = normalize_retrieval_filter(retrieval_filter)
            if isinstance(retrieval_filter, MatchNone):
                return []
        if self.search_type == "bm25":
            return self._bm25_search(question, k, retrieval_filter)
        elif self.search_type == "hybrid":
            return self._hybrid_search(question, k, retrieval_filter)
        return self._semantic_search(question, k, retrieval_filter, collection_name)


def matches_metadata(metadata: Dict[str, Any], match: RetrievalFilter) -> bool:
    """Compare scalar metadata exactly, without provider array or numeric coercion.

    Used wherever RAGLight evaluates a filter itself (replacement and lexical
    search): a value of another type never matches, so the check fails closed.
    """
    if isinstance(match, And):
        return all(matches_metadata(metadata, child) for child in match.filters)
    if isinstance(match, Or):
        return any(matches_metadata(metadata, child) for child in match.filters)
    if isinstance(match, (Eq, In)):
        value = metadata.get(match.field)
        candidates = (match.value,) if isinstance(match, Eq) else match.values
        return any(
            type(value) is type(other) and value == other for other in candidates
        )
    return False
