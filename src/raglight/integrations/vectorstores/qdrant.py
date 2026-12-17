from __future__ import annotations
import logging
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, List, Optional, Any
from typing_extensions import override

from ...contracts import EmbeddingModel
from ...models import And, Document, Eq, In, MatchNone, Or, RetrievalFilter
from ...models.retrieval_filter import normalize_retrieval_filter
from ._base import VectorStoreAdapter, matches_metadata

if TYPE_CHECKING:
    from qdrant_client.models import Filter, Record


class QdrantVectorStore(VectorStoreAdapter):
    """
    Concrete implementation for Qdrant using the qdrant-client library.

    Supports local (on-disk) and remote (HTTP) modes.
    Supports search_type: "semantic" (default), "bm25", "hybrid".
    """

    def __init__(
        self,
        collection_name: str,
        embeddings_model: EmbeddingModel,
        persist_directory: str = None,
        host: str = None,
        port: int = 6333,
        search_type: str = "semantic",
        alpha: float = 0.5,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ModuleNotFoundError as error:
            from ..._optional import optional_import_error

            optional_import_error(
                error,
                dependency="qdrant_client",
                extra="qdrant",
                feature="Qdrant vector store support",
            )

        super().__init__(persist_directory, embeddings_model, search_type, alpha)

        self.collection_name = collection_name
        self._classes_collection_name = f"{collection_name}_classes"

        if host:
            self.client = QdrantClient(host=host, port=port)
        elif persist_directory:
            self.client = QdrantClient(path=persist_directory)
        else:
            raise ValueError(
                "Invalid configuration: provide host OR persist_directory."
            )

        # Probe vector dimension using a dummy embedding
        sample = embeddings_model.embed_query("probe")
        self._vector_size = len(sample)

        self._ensure_collection(self.collection_name)
        self._ensure_collection(self._classes_collection_name)

        self._load_or_defer_bm25()

    def _read_bm25_documents(self) -> List[Document]:
        return [
            self._document_from_payload(record.payload)
            for record in self._scroll()
            if record.payload and "page_content" in record.payload
        ]

    def _ensure_collection(self, name: str) -> None:
        from qdrant_client.models import Distance, VectorParams

        existing = [c.name for c in self.client.get_collections().collections]
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=self._vector_size, distance=Distance.COSINE
                ),
            )

    def _add_to_collection(
        self, collection_name: str, documents: List[Document]
    ) -> None:
        from qdrant_client.models import PointStruct

        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings_model.embed_documents(texts)
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "page_content": text,
                    **(doc.metadata if isinstance(doc.metadata, dict) else {}),
                },
            )
            for text, vector, doc in zip(texts, vectors, documents, strict=True)
        ]
        self.client.upsert(collection_name=collection_name, points=points, wait=True)

    @override
    def _semantic_search(
        self,
        question: str,
        k: int,
        retrieval_filter: RetrievalFilter | None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        target = collection_name or self.collection_name
        query_vector = self.embeddings_model.embed_query(question)

        results = self.client.query_points(
            collection_name=target,
            query=query_vector,
            limit=k,
            query_filter=_to_qdrant_filter(retrieval_filter),
        ).points

        return [self._document_from_payload(hit.payload) for hit in results]

    @staticmethod
    def _document_from_payload(payload: dict | None) -> Document:
        metadata = dict(payload or {})
        return Document(metadata.pop("page_content", ""), metadata)

    @override
    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            return
        logging.info(
            f"⏳ Adding {len(documents)} document chunks to Qdrant collection '{self.collection_name}'..."
        )
        self._add_to_collection(self.collection_name, documents)
        self._update_bm25(documents)
        logging.info("✅ Documents successfully added.")

    def replace_documents(
        self, documents: List[Document], *, match: RetrievalFilter
    ) -> None:
        if not documents:
            return
        match = normalize_retrieval_filter(match)
        if isinstance(match, MatchNone):
            self.add_documents(documents)
            return

        previous_ids = self._matching_ids(match)
        if not previous_ids:
            self.add_documents(documents)
            return

        self._add_to_collection(self.collection_name, documents)
        self._delete_ids(previous_ids)

    def delete_documents(self, *, match: RetrievalFilter) -> int:
        match = normalize_retrieval_filter(match)
        if isinstance(match, MatchNone):
            return 0
        previous_ids = self._matching_ids(match)
        if previous_ids:
            self._delete_ids(previous_ids)
        return len(previous_ids)

    def _matching_ids(self, match: RetrievalFilter) -> List[Any]:
        return [
            record.id
            for record in self._scroll(_to_qdrant_filter(match, literal_fields=True))
            if matches_metadata(record.payload or {}, match)
        ]

    def _delete_ids(self, ids: List[Any]) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=ids,
            wait=True,
        )
        self._invalidate_bm25()

    def get_documents(
        self, *, match: RetrievalFilter | None = None, limit: int
    ) -> List[Document]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if match is not None:
            match = normalize_retrieval_filter(match)
            if isinstance(match, MatchNone):
                return []
        documents: List[Document] = []
        for record in self._scroll(_to_qdrant_filter(match), page_size=limit):
            if record.payload and "page_content" in record.payload:
                documents.append(self._document_from_payload(record.payload))
                if len(documents) == limit:
                    break
        return documents

    def _scroll(
        self, match: Filter | None = None, *, page_size: int = 1000
    ) -> Iterator[Record]:
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=match,
                offset=offset,
                limit=min(page_size, 1000),
                with_payload=True,
                with_vectors=False,
            )
            yield from records
            if offset is None:
                return

    @override
    def add_class_documents(self, documents: List[Document]) -> None:
        if not documents:
            return
        logging.info(
            f"⏳ Adding {len(documents)} class documents to Qdrant collection '{self._classes_collection_name}'..."
        )
        self._add_to_collection(self._classes_collection_name, documents)
        logging.info("✅ Class documents successfully added.")

    @override
    def similarity_search_class(
        self,
        question: str,
        k: int = 5,
        *,
        retrieval_filter: RetrievalFilter | None = None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        if collection_name:
            target = f"{collection_name}_classes"
        else:
            target = self._classes_collection_name
        return self._semantic_search(question, k, retrieval_filter, target)

    @override
    def get_available_collections(self) -> List[str]:
        try:
            return [c.name for c in self.client.get_collections().collections]
        except Exception as e:
            logging.error(f"Error listing Qdrant collections: {e}")
            return []


def _to_qdrant_filter(
    retrieval_filter: RetrievalFilter | None, *, literal_fields: bool = False
) -> Any:
    if retrieval_filter is None:
        return None
    from qdrant_client.models import Filter

    if isinstance(retrieval_filter, (And, Or)):
        return _to_qdrant_condition(retrieval_filter, literal_fields=literal_fields)
    return Filter(
        must=[_to_qdrant_condition(retrieval_filter, literal_fields=literal_fields)]
    )


def _to_qdrant_condition(
    retrieval_filter: RetrievalFilter, *, literal_fields: bool = False
) -> Any:
    from qdrant_client.models import (
        FieldCondition,
        Filter,
        MatchAny,
        MatchValue,
        Range,
    )

    if isinstance(retrieval_filter, (Eq, In)):
        field = retrieval_filter.field
        if literal_fields:
            if '"' in field or field == "page_content":
                raise ValueError(
                    f"unsupported Qdrant replacement metadata field {field!r}"
                )
            field = f'"{field}"'

    if isinstance(retrieval_filter, Eq):
        if isinstance(retrieval_filter.value, float):
            return FieldCondition(
                key=field,
                range=Range(
                    gte=retrieval_filter.value,
                    lte=retrieval_filter.value,
                ),
            )
        return FieldCondition(
            key=field,
            match=MatchValue(value=retrieval_filter.value),
        )
    if isinstance(retrieval_filter, In):
        values = retrieval_filter.values
        match_any_supported = all(type(value) is str for value in values) or all(
            type(value) is int for value in values
        )
        if not match_any_supported:
            return Filter(
                should=[
                    _to_qdrant_condition(
                        Eq(retrieval_filter.field, value), literal_fields=literal_fields
                    )
                    for value in values
                ]
            )
        return FieldCondition(
            key=field,
            match=MatchAny(any=list(values)),
        )
    if isinstance(retrieval_filter, And):
        return Filter(
            must=[
                _to_qdrant_condition(child, literal_fields=literal_fields)
                for child in retrieval_filter.filters
            ]
        )
    if isinstance(retrieval_filter, Or):
        return Filter(
            should=[
                _to_qdrant_condition(child, literal_fields=literal_fields)
                for child in retrieval_filter.filters
            ]
        )
    raise ValueError("MatchNone must be handled before Qdrant filter translation")
