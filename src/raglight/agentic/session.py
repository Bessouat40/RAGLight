"""Conversation state isolated to one caller of an agentic pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from threading import RLock
from typing import Protocol
from uuid import uuid4

from ..models import RAGResponse, RetrievalFilter
from ..models.history import (
    DEFAULT_MAX_HISTORY_TURNS,
    recent_history,
    validate_max_history_turns,
)


class _AgenticSessionPipeline(Protocol):
    def generate(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, str]] = (),
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResponse: ...

    async def agenerate(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, str]] = (),
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResponse: ...


class AgenticSession:
    """Own completed conversation turns for one agentic caller."""

    def __init__(
        self,
        pipeline: _AgenticSessionPipeline,
        *,
        session_id: str | None = None,
        history: Sequence[Mapping[str, str]] = (),
        max_history_turns: int | None = DEFAULT_MAX_HISTORY_TURNS,
    ) -> None:
        normalized_id = str(uuid4()) if session_id is None else session_id.strip()
        if not normalized_id:
            raise ValueError("session_id must not be empty")
        self._pipeline = pipeline
        self._session_id = normalized_id
        self._history = [self._normalize_message(message) for message in history]
        self._max_history_turns = validate_max_history_turns(max_history_turns)
        self._lock = RLock()
        self._async_lock = asyncio.Lock()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def history(self) -> tuple[dict[str, str], ...]:
        with self._lock:
            return tuple(dict(message) for message in self._history)

    def clear(self) -> None:
        with self._lock:
            self._history.clear()

    def generate(
        self,
        question: str,
        *,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResponse:
        normalized = question.strip()
        if not normalized:
            raise ValueError("question must not be empty")
        with self._lock:
            if retrieval_filter is None:
                response = self._pipeline.generate(
                    normalized,
                    history=self._sent_history(),
                )
            else:
                response = self._pipeline.generate(
                    normalized,
                    history=self._sent_history(),
                    retrieval_filter=retrieval_filter,
                )
            self._history.extend(
                (
                    {"role": "user", "content": normalized},
                    {"role": "assistant", "content": response.answer},
                )
            )
            return response

    async def agenerate(
        self,
        question: str,
        *,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResponse:
        """Await the pipeline on the running loop and commit the completed turn.

        Concurrent ``agenerate`` calls on one session run one after another.
        Do not interleave them with ``generate`` from another thread.
        """

        normalized = question.strip()
        if not normalized:
            raise ValueError("question must not be empty")
        async with self._async_lock:
            with self._lock:
                history = self._sent_history()
            if retrieval_filter is None:
                response = await self._pipeline.agenerate(normalized, history=history)
            else:
                response = await self._pipeline.agenerate(
                    normalized, history=history, retrieval_filter=retrieval_filter
                )
            with self._lock:
                self._history.extend(
                    (
                        {"role": "user", "content": normalized},
                        {"role": "assistant", "content": response.answer},
                    )
                )
            return response

    def _sent_history(self) -> list[dict[str, str]]:
        """Return the recent turns sent to the pipeline; all turns stay stored."""

        return recent_history(self._history, self._max_history_turns)

    @staticmethod
    def _normalize_message(message: Mapping[str, str]) -> dict[str, str]:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("history message role must not be empty")
        if not isinstance(content, str):
            raise ValueError("history message content must be a string")
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in message.items()
        ):
            raise ValueError("history message keys and values must be strings")
        value = dict(message)
        value["role"] = role.strip()
        return value
