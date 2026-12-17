"""Build a running server's components from its settings."""

from __future__ import annotations

from typing import Any

from ..agentic import AgenticPipeline
from ..pipeline import RAGPipeline
from ..registry import IntegrationRegistries
from .dependencies import Services
from .auth import build_authenticator
from .documents import DocumentService
from .jobs import JobStore, MemoryJobStore, RedisJobStore
from .sessions import MemorySessionStore, RedisSessionStore, SessionStore
from .settings import ServerSettings


def build_services(
    settings: ServerSettings, *, registries: IntegrationRegistries | None = None
) -> Services:
    """Construct the components once and share them between both pipelines."""

    if registries is None:
        from ..integrations import default_registries

        registries = default_registries
    config = settings.pipeline
    missing = [
        name
        for name in ("llm", "embeddings", "vector_store")
        if getattr(config, name) is None
    ]
    if missing:
        raise ValueError(
            "the server needs pipeline." + ", pipeline.".join(missing) + " settings"
        )
    assert config.llm and config.embeddings and config.vector_store
    authenticator = build_authenticator(settings)

    embeddings = registries.embeddings.create(
        config.embeddings.name, **config.embeddings.options
    )
    vector_store = registries.vector_stores.create(
        config.vector_store.name,
        embeddings_model=embeddings,
        **config.vector_store.options,
    )
    llm = registries.llms.create(config.llm.name, **config.llm.options)
    reranker = (
        registries.rerankers.create(config.reranker.name, **config.reranker.options)
        if config.reranker is not None
        else None
    )
    tracer: Any = None
    if settings.tracing.langfuse:
        from ..integrations.langfuse import LangfuseTracer

        tracer = LangfuseTracer()

    classic = RAGPipeline(
        llm=llm,
        embeddings=embeddings,
        vector_store=vector_store,
        reranker=reranker,
        config=config,
        document_processors=registries.document_processors,
        tracer=tracer,
    )
    agentic = (
        AgenticPipeline(
            llm=llm,
            embeddings=embeddings,
            vector_store=vector_store,
            reranker=reranker,
            max_steps=settings.agent.max_steps,
            top_k=config.top_k,
            tracer=tracer,
            max_context_chars=settings.agent.max_context_chars,
        )
        if settings.agent.enabled
        else None
    )
    return Services(
        classic=classic,
        agentic=agentic,
        vector_store=vector_store,
        sessions=build_session_store(settings),
        authenticator=authenticator,
        documents=DocumentService(
            settings.ingestion, classic, build_job_store(settings)
        ),
    )


def build_job_store(settings: ServerSettings) -> JobStore:
    """Jobs live where sessions live, so every replica can report them."""

    if settings.sessions.backend == "redis":
        assert settings.sessions.redis_url is not None
        return RedisJobStore.from_url(settings.sessions.redis_url)
    return MemoryJobStore()


def build_session_store(settings: ServerSettings) -> SessionStore:
    sessions = settings.sessions
    if sessions.backend == "redis":
        assert sessions.redis_url is not None
        return RedisSessionStore.from_url(
            sessions.redis_url, ttl_seconds=sessions.ttl_seconds
        )
    return MemorySessionStore(
        ttl_seconds=sessions.ttl_seconds, max_sessions=sessions.max_sessions
    )
