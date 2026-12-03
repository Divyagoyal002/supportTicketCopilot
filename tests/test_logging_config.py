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
