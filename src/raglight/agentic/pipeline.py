"""Bounded orchestration for the separate public agentic API."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
import inspect
import re
from time import perf_counter
from typing import Any, ParamSpec, TypeVar
from uuid import uuid4

from ..models.history import DEFAULT_MAX_HISTORY_TURNS
from ..contracts import (
    BrowsableVectorStore,
    EmbeddingModel,
    LLM,
    Reranker,
    Tracer,
    VectorStore,
)
from ..models import (
    Document,
    ExecutionEvent,
    ExecutionStatus,
    RAGResponse,
    RetrievalFilter,
)
from .contracts import Agent, AgentTool
from .errors import AgentStepLimitError
from .models import (
    AgentContext,
    AgentDecision,
    AgentStep,
    ToolObservation,
    ToolResult,
)
from .planner import DEFAULT_MAX_CONTEXT_CHARS, AgentDecisionError, LLMPlannerAgent
from .session import AgenticSession
from .tools import (
    SCOPED_TOOLS,
    KnowledgeBaseDescriptionTool,
    ReadDocumentTool,
    RetrievalTool,
    ToolRegistry,
)

ResultT = TypeVar("ResultT")
Params = ParamSpec("Params")


class AgenticPipeline:
    """Execute agent-selected tools within an explicit step budget."""

    def __init__(
        self,
        *,
        llm: LLM,
        embeddings: EmbeddingModel,
        vector_store: VectorStore,
        tools: Sequence[AgentTool] = (),
        agent: Agent | None = None,
        reranker: Reranker | None = None,
        max_steps: int = 6,
        top_k: int = 5,
        tracer: Tracer | None = None,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be greater than zero")
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._reranker = reranker
        self._agent = agent
        self._planner = LLMPlannerAgent(llm, max_context_chars=max_context_chars)
        self._max_steps = max_steps
        self._top_k = top_k
        self._tracer = tracer
        self._tools = ToolRegistry()
        self._tools.register(
            RetrievalTool(vector_store, top_k=top_k, reranker=reranker)
        )
        if isinstance(vector_store, BrowsableVectorStore):
            self._tools.register(KnowledgeBaseDescriptionTool(vector_store))
            self._tools.register(ReadDocumentTool(vector_store))
        for tool in tools:
            self._tools.register(tool)

    def create_session(
        self,
        *,
        session_id: str | None = None,
        history: Sequence[Mapping[str, str]] = (),
        max_history_turns: int | None = DEFAULT_MAX_HISTORY_TURNS,
    ) -> AgenticSession:
        return AgenticSession(
            self,
            session_id=session_id,
            history=history,
            max_history_turns=max_history_turns,
        )

    def generate(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, str]] = (),
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResponse:
        """Run the bounded loop from synchronous application code."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self._agenerate(
                    question,
                    history=history,
                    retrieval_filter=retrieval_filter,
                    offload=False,
                )
            )
        raise RuntimeError(
            "AgenticPipeline.generate() cannot run inside an active event loop; "
            "use 'await pipeline.agenerate(...)' instead."
        )

    async def agenerate(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, str]] = (),
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResponse:
        """Run the bounded loop and await asynchronous agents or tools."""

        return await self._agenerate(
            question, history=history, retrieval_filter=retrieval_filter, offload=True
        )

    async def _agenerate(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, str]],
        retrieval_filter: RetrievalFilter | None,
        offload: bool,
    ) -> RAGResponse:
        trace_id = str(uuid4())
        with self._observe(
            name="raglight.agentic",
            as_type="agent",
            input={"question": question, "history": list(history)},
            metadata={"max_steps": self._max_steps, "top_k": self._top_k},
            trace_id=trace_id,
        ) as trace:
            response = await self._execute(
                question,
                history=history,
                retrieval_filter=retrieval_filter,
                trace_id=trace_id,
                offload=offload,
            )
            trace.update(
                output={"answer": response.answer},
                metadata={"steps": response.metadata["steps"]},
            )
            return response

    async def _execute(
        self,
        question: str,
        *,
        history: Sequence[Mapping[str, str]],
        retrieval_filter: RetrievalFilter | None,
        trace_id: str,
        offload: bool,
    ) -> RAGResponse:
        """Execute one agent loop inside an optional active trace."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question must not be empty")
        total_started = perf_counter()
        steps: list[AgentStep] = []
        events: list[ExecutionEvent] = []
        timings: dict[str, float] = {}
        sources: list[Document] = []
        decision_error: AgentDecisionError | None = None

        def cite(document: Document) -> int:
            for number, known in enumerate(sources, start=1):
                if known == document:
                    return number
            sources.append(document)
            return len(sources)

        for step_number in range(1, self._max_steps + 1):
            context = AgentContext(
                question=normalized_question,
                history=history,
                tools=self._tools.specs,
                steps=steps,
            )
            decision_started = perf_counter()
            with self._observe(
                name="raglight.agentic.decision",
                as_type="agent",
                input={"question": normalized_question, "step": step_number},
            ) as decision_observation:
                try:
                    if self._agent is not None:
                        decision = await self._resolve(self._agent.decide(context))
                    else:
                        decision = await self._call_builtin(
                            offload,
                            self._planner._decide,
                            context,
                            final_only=step_number == self._max_steps,
                            remaining_steps=self._max_steps - step_number + 1,
                            previous_error=(
                                str(decision_error)
                                if decision_error is not None
                                else None
                            ),
                        )
                except AgentDecisionError as error:
                    if self._agent is not None:
                        raise
                    decision_error = error
                    duration = self._elapsed_ms(decision_started)
                    timings[f"decision_{step_number}"] = duration
                    events.append(
                        ExecutionEvent(
                            stage="agent_decision",
                            status="failed",
                            duration_ms=duration,
                            message=str(error),
                            metrics={"step": step_number},
                            metadata={"step": step_number},
                        )
                    )
                    decision_observation.update(
                        level="ERROR", status_message=str(error)
                    )
                    continue
                decision_error = None
                decision_observation.update(
                    output={
                        "type": getattr(decision, "type", None),
                        "tool_name": getattr(decision, "tool_name", None),
                    }
                )
            if not isinstance(decision, AgentDecision):
                raise TypeError("agents must return AgentDecision")
            decision_duration = self._elapsed_ms(decision_started)
            timings[f"decision_{step_number}"] = decision_duration
            events.append(
                ExecutionEvent(
                    stage="agent_decision",
                    status="completed",
                    duration_ms=decision_duration,
                    metrics={"step": step_number},
                    metadata={
                        "step": step_number,
                        "decision": decision.type,
                        **(
                            {"tool_name": decision.tool_name}
                            if decision.tool_name is not None
                            else {}
                        ),
                    },
                )
            )
            if decision.type == "final":
                steps.append(AgentStep(step_number, decision))
                timings["total"] = self._elapsed_ms(total_started)
                assert decision.answer is not None
                return RAGResponse(
                    answer=decision.answer,
                    sources=sources,
                    events=events,
                    timings=timings,
                    metadata={
                        "steps": step_number,
                        "max_steps": self._max_steps,
                        "termination": "final",
                        "cited_sources": _cited_numbers(decision.answer, len(sources)),
                        "tools_used": [
                            step.decision.tool_name
                            for step in steps
                            if step.decision.tool_name is not None
                        ],
                    },
                    trace_id=trace_id,
                )

            assert decision.tool_name is not None
            tool_started = perf_counter()
            with self._observe(
                name=f"raglight.tool.{decision.tool_name}",
                as_type="tool",
                input=dict(decision.arguments),
            ) as tool_observation:
                try:
                    tool = self._tools.get(decision.tool_name)
                    tool_result: ToolResult | Awaitable[ToolResult]
                    if isinstance(tool, SCOPED_TOOLS):
                        tool_result = await self._call_builtin(
                            offload,
                            tool.run_scoped,
                            decision.arguments,
                            retrieval_filter=retrieval_filter,
                            cite=cite,
                        )
                    else:
                        tool_result = tool.run(decision.arguments)
                    result = await self._resolve(tool_result)
                    if not isinstance(result, ToolResult):
                        raise TypeError("agent tools must return ToolResult")
                    observation = ToolObservation(
                        tool_name=decision.tool_name,
                        content=result.content,
                        sources=result.sources,
                        metadata=result.metadata,
                        citations=[cite(source) for source in result.sources],
                    )
                    status: ExecutionStatus = "completed"
                    message = f"Tool '{decision.tool_name}' completed."
                    metrics = {"source_count": len(result.sources)}
                    tool_observation.update(output=result.content)
                except Exception as error:
                    observation = ToolObservation(
                        tool_name=decision.tool_name,
                        content=f"{type(error).__name__}: {error}",
                        metadata={"error_type": type(error).__name__},
                        is_error=True,
                    )
                    status = "failed"
                    message = f"Tool '{decision.tool_name}' failed."
                    metrics = {"source_count": 0}
                    tool_observation.update(
                        level="ERROR",
                        status_message=str(error),
                    )
            tool_duration = self._elapsed_ms(tool_started)
            timings[f"tool_{step_number}"] = tool_duration
            events.append(
                ExecutionEvent(
                    stage="tool",
                    status=status,
                    duration_ms=tool_duration,
                    metrics=metrics,
                    message=message,
                    metadata={
                        "step": step_number,
                        "tool_name": decision.tool_name,
                    },
                )
            )
            steps.append(AgentStep(step_number, decision, observation))

        raise AgentStepLimitError(
            max_steps=self._max_steps,
            trace_id=trace_id,
            events=events,
        ) from decision_error

    @staticmethod
    async def _call_builtin(
        offload: bool,
        fn: Callable[Params, ResultT],
        /,
        *args: Params.args,
        **kwargs: Params.kwargs,
    ) -> ResultT:
        if offload:
            return await asyncio.to_thread(fn, *args, **kwargs)
        return fn(*args, **kwargs)

    @staticmethod
    async def _resolve(value: ResultT | Awaitable[ResultT]) -> ResultT:
        if inspect.isawaitable(value):
            return await value
        return value

    def _observe(self, **values: Any) -> AbstractContextManager[Any]:
        if self._tracer is None:
            return nullcontext(_NullObservation())
        return self._tracer.observe(**values)

    @staticmethod
    def _elapsed_ms(started: float) -> float:
        return max(0.0, (perf_counter() - started) * 1000)


def _cited_numbers(answer: str, source_count: int) -> list[int]:
    """Return the distinct valid ``[n]`` citations in an answer, ascending.

    Grouped citations such as ``[1, 3]`` or ``[2;1]`` count too: small models
    often cite several sources at once instead of ``[1][3]``.
    """

    numbers = {
        int(number)
        for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", answer)
        for number in re.split(r"\s*[,;]\s*", group)
    }
    return sorted(number for number in numbers if 1 <= number <= source_count)


class _NullObservation:
    def update(self, **values: Any) -> None:
        del values
