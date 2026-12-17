"""The ``raglight`` command."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="raglight")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser(
        "serve",
        help="Run the RAGLight HTTP API.",
        description="Run the RAGLight HTTP API. Settings come from the config "
        "file (or $RAGLIGHT_CONFIG) and RAGLIGHT__SECTION__FIELD variables; "
        "the options below override them.",
    )
    serve.add_argument("--config", "-c", help="YAML, TOML, or JSON settings file.")
    serve.add_argument("--host", help="Interface to bind (http.host).")
    serve.add_argument("--port", type=int, help="Port to bind (http.port).")
    serve.add_argument("--workers", type=int, help="Worker processes (http.workers).")
    serve.add_argument(
        "--log-level", default=None, choices=("debug", "info", "warning", "error")
    )
    serve.add_argument("--log-format", default=None, choices=("json", "text"))
    serve.add_argument(
        "--check",
        action="store_true",
        help="Validate the settings and exit without serving.",
    )
    arguments = parser.parse_args(argv)
    return serve_command(arguments)


def serve_command(arguments: argparse.Namespace) -> int:
    try:
        from .server.settings import ServerSettings
    except ModuleNotFoundError as error:  # pragma: no cover - extra
        print(f"raglight serve needs raglight[server]: {error}", file=sys.stderr)
        return 2

    environment = os.environ
    if arguments.config:
        environment["RAGLIGHT_CONFIG"] = os.path.abspath(arguments.config)
    for option, variable in (
        ("host", "RAGLIGHT__HTTP__HOST"),
        ("port", "RAGLIGHT__HTTP__PORT"),
        ("workers", "RAGLIGHT__HTTP__WORKERS"),
    ):
        value = getattr(arguments, option)
        if value is not None:
            environment[variable] = str(value)
    if arguments.log_level:
        environment["RAGLIGHT_LOG_LEVEL"] = arguments.log_level
    if arguments.log_format:
        environment["RAGLIGHT_LOG_FORMAT"] = arguments.log_format

    try:
        settings = ServerSettings.load()
        from .server.auth import build_authenticator

        build_authenticator(settings)
    except (OSError, ValueError, TypeError) as error:
        print(f"raglight serve: invalid settings: {error}", file=sys.stderr)
        return 2
    if arguments.check:
        print(
            f"Settings are valid: {settings.http.host}:{settings.http.port}, "
            f"{settings.http.workers} worker(s), sessions in "
            f"{settings.sessions.backend}."
        )
        return 0

    try:
        import uvicorn
    except ModuleNotFoundError:  # pragma: no cover - extra
        print("raglight serve needs raglight[server]", file=sys.stderr)
        return 2
    uvicorn.run(
        "raglight.server.asgi:create",
        factory=True,
        host=settings.http.host,
        port=settings.http.port,
        workers=settings.http.workers,
        log_config=None,
        access_log=False,
        proxy_headers=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
