"""Request and response bodies of the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

Scalar = StrictStr | StrictInt | StrictFloat | StrictBool


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: StrictStr = Field(min_length=1)
    content: StrictStr


class GenerateRequest(BaseModel):
    """Ask one question, optionally inside a session or with history."""

    model_config = ConfigDict(extra="forbid")

    question: StrictStr = Field(min_length=1)
    mode: Literal["classic", "agentic"] = "classic"
    session_id: StrictStr | None = None
    history: list[Message] | None = Field(
        default=None,
        description="Earlier turns, for callers that keep history themselves. "
        "Not allowed together with session_id.",
    )
    filter: dict[StrictStr, Scalar | list[Scalar]] | None = Field(
        default=None,
        description="Metadata values that retrieved chunks must match. It only "
        "narrows the caller's own scope.",
    )

    @model_validator(mode="after")
    def _history_or_session(self) -> GenerateRequest:
        if self.history is not None and self.session_id is not None:
            raise ValueError("send either history or session_id, not both")
        if not self.question.strip():
            raise ValueError("question must not be blank")
        return self


class Source(BaseModel):
    page_content: str
    metadata: dict[str, Any]


class GenerateResponse(BaseModel):
    answer: str
    sources: list[Source]
    events: list[dict[str, Any]]
    timings: dict[str, float]
    metadata: dict[str, Any]
    trace_id: str
    session_id: str | None = None


class SessionCreated(BaseModel):
    session_id: str


class SessionHistory(BaseModel):
    session_id: str
    messages: list[Message]
