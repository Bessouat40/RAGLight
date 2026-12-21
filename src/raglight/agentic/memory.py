"""Bounded working memory that the default planner shows its LLM.

The memory keeps two sides apart. The action log records what was done, one
line per step, and is never shortened. The results side holds what was found:
each cited chunk once, keyed by its run-wide citation number, plus the output
of tools that return no sources. Only the results side counts toward the
character budget, and its oldest entries are shortened first.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from typing import Any

from ..models import Document
from .models import AgentStep

SOURCE_LISTING_TOOLS = frozenset({"retrieve", "read_document"})
"""Built-in tools whose text only lists their sources, which evidence shows."""

_HIDDEN_METADATA = frozenset({"content_hash"})
_INLINE_LIMIT = 300
_PREVIEW_CHARS = 200


@dataclass(slots=True)
class _Block:
    step: int
    header: str
    text: str
    omission_note: str
    fields: dict[str, Any] = field(default_factory=dict)
    omitted: bool = False

    @property
    def body(self) -> str:
        if not self.omitted:
            return self.text
        preview = self.text[:_PREVIEW_CHARS].rstrip()
        return f"{preview} ... ({self.omission_note})"

    def render(self) -> str:
        return f"{self.header}\n{self.body}"

    def shorten(self) -> int:
        """Shorten this block and return how many characters it saved."""

        if self.omitted or len(self.text) <= _PREVIEW_CHARS:
            return 0
        before = len(self.render())
        self.omitted = True
        saved = before - len(self.render())
        if saved <= 0:
            self.omitted = False
            return 0
        return saved


@dataclass(frozen=True, slots=True)
class WorkingMemory:
    """What the agent did, and what it found, within a character budget."""

    actions: tuple[str, ...]
    evidence: tuple[_Block, ...]
    results: tuple[_Block, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "actions": list(self.actions),
            "evidence": [
                {**block.fields, "text": block.body, "omitted": block.omitted}
                for block in self.evidence
            ],
            "results": [
                {**block.fields, "content": block.body, "truncated": block.omitted}
                for block in self.results
            ],
        }

    def render(self) -> str:
        sections = [
            "Actions so far:\n" + ("\n".join(self.actions) or "(none yet)"),
            "Evidence (each chunk once; cite as [n]):\n"
            + ("\n\n".join(block.render() for block in self.evidence) or "(none yet)"),
        ]
        if self.results:
            sections.append(
                "Other tool results:\n"
                + "\n\n".join(block.render() for block in self.results)
            )
        return "\n\n".join(sections)


def build_working_memory(
    steps: Sequence[AgentStep], *, max_chars: int
) -> WorkingMemory:
    """Split completed steps into an action log and budgeted results."""

    actions: list[str] = []
    evidence: dict[int, _Block] = {}
    results: dict[str, _Block] = {}

    for step in steps:
        decision = step.decision
        call = _truncate(
            f"{decision.tool_name} "
            f"{json.dumps(dict(decision.arguments), ensure_ascii=False, default=str)}"
        )
        observation = step.observation
        if observation is None:
            actions.append(f"{step.number}. {call}")
            continue
        if observation.is_error:
            outcome = f"failed: {_truncate(_one_line(observation.content))}"
            actions.append(f"{step.number}. {call} -> {outcome}")
            continue

        parts: list[str] = []
        citations = list(observation.citations)
        if citations:
            distinct = list(dict.fromkeys(citations))
            seen = sum(1 for number in distinct if number in evidence)
            listed = " ".join(f"[{number}]" for number in citations)
            parts.append(f"{listed} ({seen} already seen)" if seen else listed)
            for source, number in zip(observation.sources, citations, strict=True):
                if number not in evidence:
                    evidence[number] = _evidence_block(step.number, number, source)

        content = observation.content.strip()
        if not content and observation.sources and not citations:
            content = "\n\n".join(source.page_content for source in observation.sources)
        lists_sources = (
            observation.tool_name in SOURCE_LISTING_TOOLS and observation.sources
        )
        if content and not lists_sources:
            if not citations and "\n" not in content and len(content) <= _INLINE_LIMIT:
                parts.append(content)
            else:
                results.pop(call, None)
                results[call] = _Block(
                    step=step.number,
                    header=f"Step {step.number} ({observation.tool_name}):",
                    text=content,
                    omission_note="truncated to save space",
                    fields={"step": step.number, "tool_name": observation.tool_name},
                )
                parts.append("result below")
        if not parts:
            parts.append("no results")
        actions.append(f"{step.number}. {call} -> {'; '.join(parts)}")

    blocks = sorted([*evidence.values(), *results.values()], key=lambda b: b.step)
    total = sum(len(block.render()) for block in blocks)
    for block in blocks:
        if total <= max_chars:
            break
        total -= block.shorten()

    return WorkingMemory(
        actions=tuple(actions),
        evidence=tuple(evidence.values()),
        results=tuple(results.values()),
    )


def _evidence_block(step: int, citation: int, document: Document) -> _Block:
    metadata = {
        key: value
        for key, value in document.metadata.items()
        if key not in _HIDDEN_METADATA
    }
    header = f"[{citation}]"
    if metadata:
        header += f" {json.dumps(metadata, ensure_ascii=False, default=str)}"
    return _Block(
        step=step,
        header=header,
        text=document.page_content,
        omission_note="text omitted to save space; cite it as before or read it again",
        fields={"citation": citation, "metadata": _plain(metadata)},
    )


def _plain(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(metadata), ensure_ascii=False, default=str))


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _truncate(text: str) -> str:
    if len(text) <= _INLINE_LIMIT:
        return text
    return text[: _INLINE_LIMIT - 3].rstrip() + "..."
