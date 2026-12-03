"""Structured logging field coverage."""

from __future__ import annotations

import json
import logging

from app.logging_config import JsonFormatter


def test_json_formatter_includes_safe_retry_and_retrieval_diagnostics() -> None:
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
    record.attempt = 2
    record.decision_reason = "low_raw_cosine"
    record.retrieval_scores = [0.09, 0.11]

    event = json.loads(JsonFormatter().format(record))

    assert event["retrieval_backend"] == "ReciprocalRankFusionRetriever"
    assert event["attempt"] == 2
    assert event["decision_reason"] == "low_raw_cosine"
    assert event["retrieval_scores"] == [0.09, 0.11]


def test_json_formatter_emits_reply_validation_errors_as_readable_json() -> None:
    record = logging.LogRecord(
        name="app.service",
        level=logging.WARNING,
        pathname="app/service.py",
        lineno=1,
        msg="reply_validation_fallback",
        args=(),
        exc_info=None,
    )
    record.event = "reply_fallback"
    record.failure_stage = "schema_validation"
    record.attempt = 2
    record.validation_errors = [
        {
            "code": "missing",
            "path": "claims[0].text",
            "message": "Required field is missing.",
        }
    ]

    formatted = JsonFormatter().format(record)
    event = json.loads(formatted)

    assert "\n  \"validation_errors\"" in formatted
    assert event["validation_errors"] == record.validation_errors
