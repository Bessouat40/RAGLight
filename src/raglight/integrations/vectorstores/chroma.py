from __future__ import annotations
import logging
import uuid
from typing import List, Dict, Optional, Any, cast

from ...contracts import EmbeddingModel
from ...models import And, Document, Eq, In, MatchNone, Or, RetrievalFilter
from ...models.retrieval_filter import normalize_retrieval_filter

try:
    from typing_extensions import override
    import chromadb
    from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
except ModuleNotFoundError as error:
    from ..._optional import optional_import_error

    optional_import_error(
        error,
        dependency=("typing_extensions", "chromadb"),
        extra="chroma",
        feature="Chroma vector store support",
    )

from ._base import VectorStoreAdapter, matches_metadata


class ChromaEmbeddingAdapter(EmbeddingFunction):
    """
    Adapter to make an embedding model compatible with ChromaDB's interface.
    """

    def __init__(self, embeddings_model: EmbeddingModel):
        self.embeddings_model = embeddings_model

    def __call__(self, input: Documents) -> Embeddings:
        if hasattr(self.embeddings_model, "embed_documents"):
            return self.embeddings_model.embed_documents(cast(List[str], input))
        else:
            raise TypeError(
                f"Object {type(self.embeddings_model)} does not implement 'embed_documents'."
            )


class ChromaVectorStore(VectorStoreAdapter):
    """
    Concrete implementation for ChromaDB using the official chromadb library.
    """

    def __init__(
        self,
        collection_name: str,
        embeddings_model: EmbeddingModel,
        persist_directory: str = None,
        host: str = None,
        port: int = None,
        search_type: str = "semantic",
        alpha: float = 0.5,
    ) -> None:
        super().__init__(persist_directory, embeddings_model, search_type, alpha)

        self.persist_directory = persist_directory
        self.host = host
        self.port = port
        self.collection_name = collection_name

        self.embedding_function = ChromaEmbeddingAdapter(self.embeddings_model)

        if host and port:
            self.client = chromadb.HttpClient(host=host, port=port, ssl=False)
        elif persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            raise ValueError(
                "Invalid configuration: provide host/port OR persist_directory."
            )

        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embedding_function
        )

        self.collection_classes = self.client.get_or_create_collection(
            name=f"{collection_name}_classes",
            embedding_function=self.embedding_function,
        )

        self._load_or_defer_bm25()

    def _read_bm25_documents(self) -> List[Document]:
        result = self.collection.get(include=["documents", "metadatas"])
        return [
            Document(text, metadata or {})
            for text, metadata in zip(
                result.get("documents") or [],
                result.get("metadatas") or [],
                strict=True,
            )
        ]

    @override
    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            return

        logging.info(
            f"⏳ Adding {len(documents)} document chunks to ChromaDB collection '{self.collection.name}'..."
        )

        self._add_docs_to_collection(self.collection, documents)
        self._update_bm25(documents)

        logging.info("✅ Documents successfully added to the main collection.")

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

        self._add_docs_to_collection(self.collection, documents)
        self._delete_ids(previous_ids)

    def delete_documents(self, *, match: RetrievalFilter) -> int:
        match = normalize_retrieval_filter(match)
        if isinstance(match, MatchNone):
            return 0
        previous_ids = self._matching_ids(match)
        if previous_ids:
            self._delete_ids(previous_ids)
        return len(previous_ids)

    def _matching_ids(self, match: RetrievalFilter) -> List[str]:
        candidates = self.collection.get(
            where=_required_chroma_filter(match), include=["metadatas"]
        )
        return [
            chunk_id
            for chunk_id, metadata in zip(
                candidates["ids"], candidates["metadatas"] or [], strict=True
            )
            if matches_metadata(metadata or {}, match)
        ]

    def _delete_ids(self, ids: List[str]) -> None:
        batch_size = self.client.get_max_batch_size()
        for start in range(0, len(ids), batch_size):
            self.collection.delete(ids=ids[start : start + batch_size])
        self._invalidate_bm25()

    def get_documents(
        self, *, match: RetrievalFilter | None = None, limit: int
    ) -> List[Document]:
        _validate_limit(limit)
        if match is not None:
            match = normalize_retrieval_filter(match)
            if isinstance(match, MatchNone):
                return []
        result = self.collection.get(
            where=_to_chroma_filter(match),
            limit=limit,
            include=["documents", "metadatas"],
        )
        return [
            Document(text or "", metadata or {})
            for text, metadata in zip(
                result.get("documents") or [],
                result.get("metadatas") or [],
                strict=True,
            )
        ]

    @override
    def add_class_documents(self, documents: List[Document]) -> None:
        if not documents:
            return

        logging.info(
            f"⏳ Adding {len(documents)} class documents to ChromaDB collection '{self.collection_classes.name}'..."
        )

        self._add_docs_to_collection(self.collection_classes, documents)

        logging.info("✅ Class documents successfully added to the class collection.")

    def _add_docs_to_collection(
        self, collection: Any, documents: List[Document]
    ) -> None:
        ids = [str(uuid.uuid4()) for _ in documents]
        texts = [doc.page_content for doc in documents]
        metadatas = [
            doc.metadata if isinstance(doc.metadata, dict) else {} for doc in documents
        ]

        collection.add(ids=ids, documents=texts, metadatas=metadatas)

    @override
    def _semantic_search(
        self,
        question: str,
        k: int,
        retrieval_filter: RetrievalFilter | None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        target_collection = self.collection
        if collection_name and collection_name != self.collection.name:
            target_collection = self.client.get_or_create_collection(
                name=collection_name, embedding_function=self.embedding_function
            )
        return self._query_collection(
            target_collection,
            question,
            k,
            _to_chroma_filter(retrieval_filter),
        )

    @override
    def similarity_search_class(
        self,
        question: str,
        k: int = 5,
        *,
        retrieval_filter: RetrievalFilter | None = None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        target_collection = self.collection_classes

        if collection_name:
            class_col_name = f"{collection_name}_classes"
            if class_col_name != self.collection_classes.name:
                target_collection = self.client.get_or_create_collection(
                    name=class_col_name, embedding_function=self.embedding_function
                )

        return self._query_collection(
            target_collection,
            question,
            k,
            _to_chroma_filter(retrieval_filter),
        )

    def _query_collection(
        self,
        collection: Any,
        question: str,
        k: int,
        provider_filter: Optional[Dict[str, Any]],
    ) -> List[Document]:
        results = collection.query(
            query_texts=[question],
            n_results=k,
            where=provider_filter,
        )

        found_docs: List[Document] = []
        if results["documents"] and results["documents"][0]:
            docs_list = results["documents"][0]
            metas_list = (
                results["metadatas"][0]
                if results["metadatas"]
                else [{}] * len(docs_list)
            )
            for text, meta in zip(docs_list, metas_list):
                safe_meta = meta if isinstance(meta, dict) else {}
                found_docs.append(Document(page_content=text, metadata=safe_meta))

        return found_docs

    @override
    def get_available_collections(self) -> List[str]:
        try:
            collections = self.client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            logging.error(f"Error listing collections: {e}")
            return []


def _to_chroma_filter(
    retrieval_filter: RetrievalFilter | None,
) -> Dict[str, Any] | None:
    if retrieval_filter is None:
        return None
    if isinstance(retrieval_filter, Eq):
        return {retrieval_filter.field: {"$eq": retrieval_filter.value}}
    if isinstance(retrieval_filter, In):
        return {retrieval_filter.field: {"$in": list(retrieval_filter.values)}}
    if isinstance(retrieval_filter, And):
        return {
            "$and": [
                _required_chroma_filter(child) for child in retrieval_filter.filters
            ]
        }
    if isinstance(retrieval_filter, Or):
        return {
            "$or": [
                _required_chroma_filter(child) for child in retrieval_filter.filters
            ]
        }
    raise ValueError("MatchNone must be handled before Chroma filter translation")


def _validate_limit(limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")


def _required_chroma_filter(retrieval_filter: RetrievalFilter) -> Dict[str, Any]:
    translated = _to_chroma_filter(retrieval_filter)
    if translated is None:
        raise TypeError("a concrete retrieval filter is required")
    return translated
