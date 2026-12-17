"""Configuration of ``raglight serve``: one file, overridable by environment.

A YAML, TOML, or JSON file holds every section. Strings may reference
environment variables as ``${NAME}`` or ``${NAME:-default}``, which keeps
secrets out of the file. Variables named ``RAGLIGHT__SECTION__FIELD`` then
override any value, nested as deep as needed, for example
``RAGLIGHT__PIPELINE__LLM__OPTIONS__MODEL_NAME``. ``RAGLIGHT_CONFIG`` names
the file when ``raglight serve`` is not given one.

API keys are hashed as soon as they are read: settings never hold a key.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib
from types import MappingProxyType
from typing import Any

from ..models import FolderSource
from ..pipeline import PipelineConfig

ROLES = frozenset({"query", "ingest", "admin"})
ENV_PREFIX = "RAGLIGHT__"
CONFIG_ENV = "RAGLIGHT_CONFIG"
_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DEFAULT_FOLDER = FolderSource(path=".")

Scalar = str | int | float | bool


@dataclass(frozen=True, slots=True)
class ApiKey:
    """One caller: a hashed key, the documents it may see, and what it may do."""

    name: str
    key_sha256: str = field(repr=False)
    scope: Mapping[str, Scalar] = field(default_factory=dict)
    roles: frozenset[str] = frozenset({"query"})


@dataclass(frozen=True, slots=True)
class AuthSettings:
    api_keys: tuple[ApiKey, ...] = ()
    allow_anonymous: bool = False
    authenticator: str | None = None


@dataclass(frozen=True, slots=True)
class AgentSettings:
    enabled: bool = True
    max_steps: int = 6
    max_context_chars: int = 24_000


@dataclass(frozen=True, slots=True)
class SessionSettings:
    backend: str = "memory"
    redis_url: str | None = None
    ttl_seconds: int = 86_400
    max_history_turns: int | None = 10
    max_sessions: int = 10_000


@dataclass(frozen=True, slots=True)
class IngestionSettings:
    data_dir: Path = Path("raglight-data")
    max_upload_bytes: int = 50 * 1024 * 1024
    chunk_size: int = _DEFAULT_FOLDER.chunk_size
    chunk_overlap: int = _DEFAULT_FOLDER.chunk_overlap
    sync_folders: tuple[Path, ...] = ()
    max_concurrent_jobs: int = 1


@dataclass(frozen=True, slots=True)
class HttpSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    workers: int = 1
    cors_origins: tuple[str, ...] = ()
    max_question_chars: int = 4_000


@dataclass(frozen=True, slots=True)
class LimitSettings:
    """Deadlines and concurrency for generation requests."""

    generation_timeout_seconds: float = 120.0
    first_token_timeout_seconds: float = 60.0
    stream_idle_timeout_seconds: float = 30.0
    keepalive_seconds: float = 15.0
    max_concurrent_generations: int = 8


@dataclass(frozen=True, slots=True)
class TracingSettings:
    langfuse: bool = False


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """Everything ``raglight serve`` needs, validated."""

    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    agent: AgentSettings = field(default_factory=AgentSettings)
    auth: AuthSettings = field(default_factory=AuthSettings)
    sessions: SessionSettings = field(default_factory=SessionSettings)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    http: HttpSettings = field(default_factory=HttpSettings)
    tracing: TracingSettings = field(default_factory=TracingSettings)
    limits: LimitSettings = field(default_factory=LimitSettings)

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> ServerSettings:
        """Read ``path``, else ``$RAGLIGHT_CONFIG``, else the environment alone."""

        environment = os.environ if env is None else env
        selected = path if path is not None else environment.get(CONFIG_ENV)
        if selected:
            return cls.from_file(selected, env=environment)
        return cls.from_mapping({}, env=environment)

    @classmethod
    def from_file(
        cls, path: str | Path, *, env: Mapping[str, str] | None = None
    ) -> ServerSettings:
        config_path = Path(path)
        suffix = config_path.suffix.lower()
        text = config_path.read_text(encoding="utf-8")
        if suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore[import-untyped]
            except ModuleNotFoundError as error:  # pragma: no cover - extra
                raise ModuleNotFoundError(
                    "YAML configuration requires PyYAML; install raglight[server]"
                ) from error
            value = yaml.safe_load(text) or {}
        elif suffix == ".toml":
            value = tomllib.loads(text)
        elif suffix == ".json":
            value = json.loads(text)
        else:
            raise ValueError("server configuration must be .yaml, .yml, .toml or .json")
        if not isinstance(value, Mapping):
            raise ValueError("server configuration must be a mapping")
        return cls.from_mapping(value, env=env)

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], *, env: Mapping[str, str] | None = None
    ) -> ServerSettings:
        environment = os.environ if env is None else env
        raw = _interpolate(copy.deepcopy(dict(value)), environment)
        _apply_overrides(raw, environment)
        unknown = set(raw) - _SECTIONS
        if unknown:
            raise ValueError(
                "unknown server settings section: " + ", ".join(sorted(unknown))
            )

        def section(name: str) -> dict[str, Any]:
            return _mapping(raw.get(name, {}), name)

        settings = cls(
            pipeline=_pipeline(section("pipeline")),
            agent=_agent(section("agent")),
            auth=_auth(section("auth")),
            sessions=_sessions(section("sessions")),
            ingestion=_ingestion(section("ingestion")),
            http=_http(section("http")),
            tracing=_tracing(section("tracing")),
            limits=_limits(section("limits")),
        )
        if settings.http.workers > 1 and settings.sessions.backend == "memory":
            raise ValueError(
                "http.workers > 1 needs sessions.backend: redis, or each worker "
                "process would keep its own sessions"
            )
        store = settings.pipeline.vector_store
        search_type = store.options.get("search_type") if store else None
        if settings.http.workers > 1 and search_type in {"bm25", "hybrid"}:
            raise ValueError(
                f"pipeline.vector_store search_type {search_type} keeps its "
                "lexical index in each process, so workers would return stale or "
                "missing documents after another worker ingests or deletes; use "
                "search_type: semantic with http.workers > 1, or one worker"
            )
        return settings


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# Environment handling


def _interpolate(value: Any, env: Mapping[str, str]) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise ValueError(
                f"environment variable {name} is not set; the configuration "
                f"references it as ${{{name}}}"
            )

        return _REFERENCE.sub(replace, value)
    if isinstance(value, Mapping):
        return {key: _interpolate(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, env) for item in value]
    return value


def _apply_overrides(raw: dict[str, Any], env: Mapping[str, str]) -> None:
    for name in sorted(env):
        if not name.startswith(ENV_PREFIX):
            continue
        path = [part.lower() for part in name[len(ENV_PREFIX) :].split("__")]
        if not all(path):
            raise ValueError(f"invalid override variable {name}")
        target = raw
        for part in path[:-1]:
            child = target.get(part)
            if not isinstance(child, dict):
                child = {}
                target[part] = child
            target = child
        target[path[-1]] = _parse_scalar(env[name])


def _parse_scalar(text: str) -> Any:
    lowered = text.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", ""}:
        return None
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


# ----------------------------------------------------------------------
# Section parsing


def _mapping(value: Any, location: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be a mapping")
    return dict(value)


class _Fields:
    """Read typed fields of one section and report unknown or invalid ones."""

    def __init__(self, section: str, raw: dict[str, Any], known: set[str]) -> None:
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{section}: unknown field {', '.join(sorted(unknown))}")
        self.section = section
        self.raw = raw

    def _where(self, name: str) -> str:
        return f"{self.section}.{name}"

    def boolean(self, name: str, default: bool) -> bool:
        value = self.raw.get(name, default)
        if not isinstance(value, bool):
            raise ValueError(f"{self._where(name)} must be true or false")
        return value

    def integer(
        self, name: str, default: int | None, *, minimum: int = 1, optional=False
    ) -> Any:
        value = self.raw.get(name, default)
        if value is None and optional:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{self._where(name)} must be an integer >= {minimum}")
        return value

    def seconds(self, name: str, default: float) -> float:
        value = self.raw.get(name, default)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{self._where(name)} must be a number of seconds > 0")
        return float(value)

    def text(self, name: str, default: str | None) -> Any:
        value = self.raw.get(name, default)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{self._where(name)} must be a non-empty string")
        return value

    def strings(self, name: str) -> tuple[str, ...]:
        value = self.raw.get(name, [])
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item for item in value
        ):
            raise ValueError(f"{self._where(name)} must be a list of strings")
        return tuple(value)


def _pipeline(raw: dict[str, Any]) -> PipelineConfig:
    try:
        return PipelineConfig.from_dict(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"pipeline: {error}") from error


def _agent(raw: dict[str, Any]) -> AgentSettings:
    fields = _Fields("agent", raw, {"enabled", "max_steps", "max_context_chars"})
    defaults = AgentSettings()
    return AgentSettings(
        enabled=fields.boolean("enabled", defaults.enabled),
        max_steps=fields.integer("max_steps", defaults.max_steps),
        max_context_chars=fields.integer(
            "max_context_chars", defaults.max_context_chars
        ),
    )


def _auth(raw: dict[str, Any]) -> AuthSettings:
    fields = _Fields("auth", raw, {"api_keys", "allow_anonymous", "authenticator"})
    entries = raw.get("api_keys", []) or []
    if not isinstance(entries, list):
        raise ValueError("auth.api_keys must be a list")
    keys = tuple(_api_key(entry, index) for index, entry in enumerate(entries))
    seen_hashes: set[str] = set()
    seen_names: set[str] = set()
    for key in keys:
        if key.key_sha256 in seen_hashes:
            raise ValueError(
                f"auth.api_keys: two API keys use the same key ({key.name})"
            )
        if key.name in seen_names:
            raise ValueError(f"auth.api_keys: duplicate name {key.name}")
        seen_hashes.add(key.key_sha256)
        seen_names.add(key.name)
    authenticator = fields.text("authenticator", None)
    if authenticator is not None and ":" not in authenticator:
        raise ValueError("auth.authenticator must look like 'package.module:factory'")
    return AuthSettings(
        api_keys=keys,
        allow_anonymous=fields.boolean("allow_anonymous", False),
        authenticator=authenticator,
    )


def _api_key(entry: Any, index: int) -> ApiKey:
    location = f"auth.api_keys[{index}]"
    raw = _mapping(entry, location)
    fields = _Fields(location, raw, {"name", "key", "key_sha256", "scope", "roles"})
    name = fields.text("name", None)
    if name is None:
        raise ValueError(f"{location}.name is required")
    key = raw.get("key")
    digest = raw.get("key_sha256")
    if (key is None) == (digest is None):
        raise ValueError(f"{location} needs exactly one of key or key_sha256")
    if key is not None:
        if not isinstance(key, str) or not key:
            raise ValueError(f"{location}.key must be a non-empty string")
        digest = hash_key(key)
    elif not isinstance(digest, str) or not _SHA256.fullmatch(digest.lower()):
        raise ValueError(f"{location}.key_sha256 must be 64 hexadecimal characters")
    scope = _mapping(raw.get("scope"), f"{location}.scope")
    for field_name, value in scope.items():
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(
                f"{location}.scope.{field_name} must be a single string, number, "
                "or boolean"
            )
    roles = raw.get("roles", ["query"])
    if not isinstance(roles, list) or not roles:
        raise ValueError(f"{location}.roles must be a non-empty list")
    for role in roles:
        if role not in ROLES:
            raise ValueError(
                f"{location}.roles: unknown role {role}; use "
                + ", ".join(sorted(ROLES))
            )
    return ApiKey(
        name=name,
        key_sha256=digest.lower(),
        scope=MappingProxyType(dict(scope)),
        roles=frozenset(roles),
    )


def _sessions(raw: dict[str, Any]) -> SessionSettings:
    fields = _Fields(
        "sessions",
        raw,
        {"backend", "redis_url", "ttl_seconds", "max_history_turns", "max_sessions"},
    )
    defaults = SessionSettings()
    backend = fields.text("backend", defaults.backend)
    if backend not in {"memory", "redis"}:
        raise ValueError("sessions.backend must be 'memory' or 'redis'")
    redis_url = fields.text("redis_url", None)
    if backend == "redis" and redis_url is None:
        raise ValueError("sessions.redis_url is required when the backend is redis")
    return SessionSettings(
        backend=backend,
        redis_url=redis_url,
        ttl_seconds=fields.integer("ttl_seconds", defaults.ttl_seconds),
        max_history_turns=fields.integer(
            "max_history_turns", defaults.max_history_turns, optional=True
        ),
        max_sessions=fields.integer("max_sessions", defaults.max_sessions),
    )


def _ingestion(raw: dict[str, Any]) -> IngestionSettings:
    fields = _Fields(
        "ingestion",
        raw,
        {
            "data_dir",
            "max_upload_bytes",
            "chunk_size",
            "chunk_overlap",
            "sync_folders",
            "max_concurrent_jobs",
        },
    )
    defaults = IngestionSettings()
    chunk_size = fields.integer("chunk_size", defaults.chunk_size)
    chunk_overlap = fields.integer("chunk_overlap", defaults.chunk_overlap, minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError("ingestion.chunk_overlap must be smaller than chunk_size")
    return IngestionSettings(
        data_dir=Path(fields.text("data_dir", str(defaults.data_dir))),
        max_upload_bytes=fields.integer("max_upload_bytes", defaults.max_upload_bytes),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        sync_folders=tuple(Path(item) for item in fields.strings("sync_folders")),
        max_concurrent_jobs=fields.integer(
            "max_concurrent_jobs", defaults.max_concurrent_jobs
        ),
    )


def _http(raw: dict[str, Any]) -> HttpSettings:
    fields = _Fields(
        "http",
        raw,
        {"host", "port", "workers", "cors_origins", "max_question_chars"},
    )
    defaults = HttpSettings()
    port = fields.integer("port", defaults.port)
    if port > 65_535:
        raise ValueError("http.port must be an integer between 1 and 65535")
    return HttpSettings(
        host=fields.text("host", defaults.host),
        port=port,
        workers=fields.integer("workers", defaults.workers),
        cors_origins=fields.strings("cors_origins"),
        max_question_chars=fields.integer(
            "max_question_chars", defaults.max_question_chars
        ),
    )


def _limits(raw: dict[str, Any]) -> LimitSettings:
    names = {
        "generation_timeout_seconds",
        "first_token_timeout_seconds",
        "stream_idle_timeout_seconds",
        "keepalive_seconds",
    }
    fields = _Fields("limits", raw, names | {"max_concurrent_generations"})
    defaults = LimitSettings()
    seconds = {name: fields.seconds(name, getattr(defaults, name)) for name in names}
    return LimitSettings(
        generation_timeout_seconds=seconds["generation_timeout_seconds"],
        first_token_timeout_seconds=seconds["first_token_timeout_seconds"],
        stream_idle_timeout_seconds=seconds["stream_idle_timeout_seconds"],
        keepalive_seconds=seconds["keepalive_seconds"],
        max_concurrent_generations=fields.integer(
            "max_concurrent_generations", defaults.max_concurrent_generations
        ),
    )


def _tracing(raw: dict[str, Any]) -> TracingSettings:
    fields = _Fields("tracing", raw, {"langfuse"})
    return TracingSettings(langfuse=fields.boolean("langfuse", False))


_SECTIONS = frozenset(
    {"pipeline", "agent", "auth", "sessions", "ingestion", "http", "tracing", "limits"}
)
