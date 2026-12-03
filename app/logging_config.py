"""Minimal JSON logging that attaches the active request ID."""

from __future__ import annotations

import contextvars
import json
import logging
from datetime import UTC, datetime
from typing import Any

request_id_context: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "request_id": request_id_context.get(),
            "message": record.getMessage(),
        }
        for key in (
            "event",
            "cache_hit",
            "latency_ms",
            "method",
            "route",
            "status_code",
            "error_type",
            "failure_stage",
            "schema_errors",
            "provider_status_code",
            "provider_error_code",
            "input_tokens",
            "output_tokens",
            "embedding_tokens",
            "cost_usd",
            "retrieval_backend",
            "missing_settings",
            "attempt",
            "decision_reason",
            "retrieval_scores",
            "language",
        ):
            if hasattr(record, key):
                event[key] = getattr(record, key)
        return json.dumps(event, ensure_ascii=False, separators=(",", ":"))


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)

    for name in ("uvicorn", "uvicorn.error"):
        server_logger = logging.getLogger(name)
        server_logger.handlers.clear()
        server_logger.propagate = True

    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False
    access_logger.disabled = True

    # The service emits its own request summary; suppress per-call transport noise.
    logging.getLogger("httpx").setLevel(logging.WARNING)
