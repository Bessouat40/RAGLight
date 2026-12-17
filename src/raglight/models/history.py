"""Conversation history windowing shared by classic and agentic sessions."""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_MAX_HISTORY_TURNS = 10
"""Recent question-and-answer turns a session sends to the LLM by default."""


def validate_max_history_turns(value: object) -> int | None:
    """Return a valid window size: a positive integer, or ``None`` for no limit."""

    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("max_history_turns must be a positive integer or None")
    return value


def recent_history(
    history: Sequence[dict[str, str]], max_turns: int | None
) -> list[dict[str, str]]:
    """Return the messages of the last ``max_turns`` turns, two messages each."""

    if max_turns is None:
        return list(history)
    return list(history[-2 * max_turns :])
