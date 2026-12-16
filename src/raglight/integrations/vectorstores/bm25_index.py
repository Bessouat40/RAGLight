from __future__ import annotations
import json
import re
from pathlib import Path
from typing import List, Tuple, Optional

from rank_bm25 import BM25Okapi

from ...models import Document


class BM25Index:
    """Lightweight BM25 index over a list of text documents."""

    def __init__(self) -> None:
        self.documents: List[Document] = []
        self._bm25: Optional[BM25Okapi] = None

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _rebuild(self) -> None:
        tokenized = [self._tokenize(doc.page_content) for doc in self.documents]
        if any(tokenized):
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def add_documents(self, documents: List[Document]) -> None:
        self.documents.extend(documents)
        self._rebuild()

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        if self._bm25 is None:
            return []
        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, score) for idx, score in indexed[:k]]

    def save(self, path: Path) -> None:
        entries = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in self.documents
        ]
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path) -> None:
        entries = json.loads(path.read_text(encoding="utf-8"))
        self.documents = [
            Document(entry) if isinstance(entry, str) else Document(**entry)
            for entry in entries
        ]
        self._rebuild()
