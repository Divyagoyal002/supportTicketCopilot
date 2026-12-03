"""PII redaction with request-local placeholder restoration."""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d(). -]{6,}\d(?!\w)")
PLACEHOLDER_RE = re.compile(r"<[A-Z]+_\d+>")
DATE_RE = re.compile(
    r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
)
NON_PII_PREFIX_RE = re.compile(
    r"(?i)(?:\b(?:order|ord|invoice|inv|ticket|error|err|code|version|ver)\s*[-#:]?\s*"
    r"|\bUSD\s*|[$€£]\s*)$"
)


@dataclass(frozen=True)
class RedactedText:
    text: str
    replacements: dict[str, str]

    def restore(self, value: str) -> str:
        return restore_pii(value, self.replacements)


def _safe_restore_value(placeholder: str, original: str) -> str:
    if placeholder.startswith("<CARD_"):
        digits = "".join(character for character in original if character.isdigit())
        return f"**** {digits[-4:]}"
    return original


def restore_pii(value: str, replacements: dict[str, str]) -> str:
    placeholders = PLACEHOLDER_RE.findall(value)
    unknown = [placeholder for placeholder in placeholders if placeholder not in replacements]
    if unknown:
        raise ValueError("unknown PII placeholder")
    for placeholder in dict.fromkeys(placeholders):
        value = value.replace(
            placeholder,
            _safe_restore_value(placeholder, replacements[placeholder]),
        )
    return value


def redact_pii(value: str, existing: dict[str, str] | None = None) -> RedactedText:
    replacements = dict(existing or {})
    counters = {"EMAIL": 0, "PHONE": 0, "CARD": 0}
    for placeholder in replacements:
        match = PLACEHOLDER_RE.fullmatch(placeholder)
        if match:
            kind, number = match.group()[1:-1].rsplit("_", 1)
            if kind in counters:
                counters[kind] = max(counters[kind], int(number))
    reverse = {original: placeholder for placeholder, original in replacements.items()}
    redacted = value

    def replace_match(match: re.Match[str], kind: str) -> str:
        original = match.group(0)
        if original in reverse:
            return reverse[original]
        counters[kind] += 1
        placeholder = f"<{kind}_{counters[kind]}>"
        replacements[placeholder] = original
        reverse[original] = placeholder
        return placeholder

    def replace_cards(match: re.Match[str]) -> str:
        prefix = redacted[max(0, match.start() - 24) : match.start()]
        if NON_PII_PREFIX_RE.search(prefix):
            return match.group(0)
        return replace_match(match, "CARD")

    redacted = CARD_RE.sub(replace_cards, redacted)
    redacted = EMAIL_RE.sub(lambda match: replace_match(match, "EMAIL"), redacted)

    def replace_phone(match: re.Match[str]) -> str:
        original = match.group(0)
        prefix = redacted[max(0, match.start() - 24) : match.start()]
        if DATE_RE.fullmatch(original) or NON_PII_PREFIX_RE.search(prefix):
            return original
        pieces = original.split(".")
        if len(pieces) == 4 and all(
            piece.isascii() and piece.isdecimal() and 0 <= int(piece) <= 255
            for piece in pieces
        ):
            return original
        digits = sum(char.isdigit() for char in original)
        if not 8 <= digits <= 15:
            return original
        return replace_match(match, "PHONE")

    redacted = PHONE_RE.sub(replace_phone, redacted)
    return RedactedText(text=redacted, replacements=replacements)
