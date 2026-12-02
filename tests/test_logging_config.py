"""Structured logging field coverage."""

from __future__ import annotations

import json
import logging

from app.logging_config import JsonFormatter


def test_json_formatter_includes_selected_retrieval_backend() -> None:
    record = logging.LogRecord(
        name="app.main",
        level=logging.INFO,
        pathname="app/main.py",
        lineno=1,
        msg="service_started",
        args=(),
        exc_info=None,
    )
    record.retrieval_backend = "ReciprocalRankFusionRetriever"

    event = json.loads(JsonFormatter().format(record))

    assert event["retrieval_backend"] == "ReciprocalRankFusionRetriever"
