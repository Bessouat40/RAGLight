"""ASGI entry point: ``uvicorn raglight.server.asgi:create --factory``.

Settings come from ``$RAGLIGHT_CONFIG`` and ``RAGLIGHT__*`` variables, so the
same factory serves ``raglight serve``, plain uvicorn, gunicorn, or several
worker processes.
"""

from __future__ import annotations

import os
from typing import Any

from .app import create_app
from .logs import configure_logging
from .settings import ServerSettings


def create() -> Any:
    configure_logging(
        os.environ.get("RAGLIGHT_LOG_LEVEL", "info"),
        os.environ.get("RAGLIGHT_LOG_FORMAT", "json"),
    )
    return create_app(ServerSettings.load())
