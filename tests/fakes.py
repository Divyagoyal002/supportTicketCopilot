"""Test-only fake model clients."""

from __future__ import annotations

import json
from typing import cast

from app.language import detect_language, escalation_for_language
from app.models import ModelClient, ModelResult, Task


class GroundedFakeModel:
    """Return simple structured outputs for orchestration tests without classifying by keywords."""

    async def complete(
        self,
        task: Task,
        payload: dict[str, object],
        validation_error: str | None = None,
    ) -> ModelResult:
        del validation_error
        ticket_text = f"{payload.get('subject', '')} {payload.get('body', '')}"
        language = detect_language(ticket_text)
        if task == "triage":
            return ModelResult(
                content=json.dumps(
                    {
                        "category": "other",
                        "secondary_categories": [],
                        "urgency": "low",
                        "sentiment": "neutral",
                        "language": language,
                        "summary": "Test model response",
                        "needs_human": False,
                    }
                )
            )
        if task == "escalation":
            return ModelResult(
                content=json.dumps({"reply": escalation_for_language(language)}, ensure_ascii=False)
            )

        raw_chunks = payload.get("chunks", [])
        chunks = cast(list[dict[str, object]], raw_chunks) if isinstance(raw_chunks, list) else []
        claims = [
            {
                "text": (
                    "La guía de soporte incluye instrucciones relacionadas con esta consulta."
                    if language == "es"
                    else str(chunk.get("evidence", ""))
                ),
                "article_ids": [str(chunk.get("article_id", ""))],
            }
            for chunk in chunks[:2]
            if chunk.get("article_id") and chunk.get("evidence")
        ]
        return ModelResult(
            content=json.dumps(
                {"answerable": bool(claims), "claims": claims, "follow_up_question": ""},
                ensure_ascii=False,
            )
        )


def fake_client() -> ModelClient:
    return GroundedFakeModel()
