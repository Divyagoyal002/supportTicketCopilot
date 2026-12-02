"""Shared bounded retry timing helpers for remote providers."""

from __future__ import annotations

import email.utils
import random
from datetime import UTC, datetime


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


def retry_delay(attempt: int, retry_after: str | None) -> float:
    requested = retry_after_seconds(retry_after)
    if requested is not None:
        return requested
    ceiling = min(1.0, 0.1 * (2**attempt))
    return random.uniform(ceiling / 2, ceiling)
