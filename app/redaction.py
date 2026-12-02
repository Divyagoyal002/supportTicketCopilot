"""PII redaction with request-local placeholder restoration."""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d(). -]{6,}\d(?!\w)")


@dataclass(frozen=True)
class RedactedText:
    text: str
    replacements: dict[str, str]

    def restore(self, value: str) -> str:
        for placeholder, original in self.replacements.items():
            value = value.replace(placeholder, original)
        return value


def redact_pii(value: str) -> RedactedText:
    replacements: dict[str, str] = {}
    counters = {"EMAIL": 0, "PHONE": 0, "CARD": 0}
    redacted = value

    def replace_match(match: re.Match[str], kind: str) -> str:
        counters[kind] += 1
        placeholder = f"[{kind}_{counters[kind]}]"
        replacements[placeholder] = match.group(0)
        return placeholder

    def replace_cards(match: re.Match[str]) -> str:
        return replace_match(match, "CARD")

    redacted = CARD_RE.sub(replace_cards, redacted)
    redacted = EMAIL_RE.sub(lambda match: replace_match(match, "EMAIL"), redacted)

    def replace_phone(match: re.Match[str]) -> str:
        digits = sum(char.isdigit() for char in match.group(0))
        if not 8 <= digits <= 15:
            return match.group(0)
        return replace_match(match, "PHONE")

    redacted = PHONE_RE.sub(replace_phone, redacted)
    return RedactedText(text=redacted, replacements=replacements)
