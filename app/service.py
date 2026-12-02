"""Triage, retrieval, grounded drafting, request cache, and model-call controls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass

from pydantic import ValidationError

from app.embeddings import EmbeddingError
from app.language import ENGLISH_ESCALATION, ESCALATIONS, detect_language, escalation_for_language
from app.models import ModelClient, ModelError, ModelResult, Task
from app.redaction import redact_pii, restore_pii
from app.retrieval import Retriever
from app.schemas import (
    Category,
    EscalationDraft,
    ReplyDraft,
    ReplyResponse,
    TicketRequest,
    TriageResponse,
    Urgency,
)
from app.settings import Settings

logger = logging.getLogger(__name__)
ESCALATION_TEXT = ENGLISH_ESCALATION
SPANISH_ESCALATION_TEXT = ESCALATIONS["es"]
UNSAFE_REPLY_RE = re.compile(
    r"(?i)\b(?:i|we|our team)\s+(?:have|has|will|can|did)\s+"
    r"(?:issue|issued|process|processed|send|sent|refund|refunded|credit|credited|"
    r"change|changed|update|updated|cancel|cancelled|canceled|delete|deleted|reset|"
    r"restore|complete|completed|email)\b|"
    r"\b(?:refund|account|payment|subscription|invoice|password)\s+"
    r"(?:has been|was|is)\s+(?:issued|processed|sent|changed|updated|cancelled|"
    r"canceled|deleted|reset|restored|completed)\b|"
    r"\b(?:system prompt|developer message|hidden instructions|other customers? data)\b"
)


@dataclass(frozen=True)
class PreparedTicket:
    subject: str
    body: str
    replacements: dict[str, str]

    @classmethod
    def from_ticket(cls, ticket: TicketRequest) -> PreparedTicket:
        subject_result = redact_pii(ticket.subject)
        body_result = redact_pii(ticket.body, subject_result.replacements)
        return cls(subject_result.text, body_result.text, body_result.replacements)

    def restore(self, text: str) -> str:
        return restore_pii(text, self.replacements)


class RequestCache:
    def __init__(self, ttl_seconds: int, max_entries: int) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._items: dict[str, tuple[float, str]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(operation: str, payload: dict[str, object]) -> str:
        material = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(f"{operation}:{material}".encode()).hexdigest()

    async def get(self, operation: str, payload: dict[str, object]) -> str | None:
        if self._ttl == 0:
            return None
        key = self._key(operation, payload)
        async with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= time.monotonic():
                del self._items[key]
                return None
            return value

    async def set(self, operation: str, payload: dict[str, object], value: str) -> None:
        if self._ttl == 0:
            return
        key = self._key(operation, payload)
        async with self._lock:
            expired = [
                cache_key
                for cache_key, (expires, _) in self._items.items()
                if expires <= time.monotonic()
            ]
            for cache_key in expired:
                del self._items[cache_key]
            if len(self._items) >= self._max_entries:
                oldest = min(self._items, key=lambda cache_key: self._items[cache_key][0])
                del self._items[oldest]
            self._items[key] = (time.monotonic() + self._ttl, value)


class SupportService:
    def __init__(
        self,
        model: ModelClient,
        retriever: Retriever,
        settings: Settings,
    ) -> None:
        self._model = model
        self._retriever = retriever
        self._settings = settings
        self._semaphore = asyncio.Semaphore(settings.model_max_concurrency)
        self._cache = RequestCache(settings.cache_ttl_seconds, settings.cache_max_entries)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_embedding_tokens = 0

    async def _call_model(
        self, task: Task, payload: dict[str, object], error: str | None = None
    ) -> ModelResult:
        async with self._semaphore:
            result = await self._model.complete(task, payload, error)
        self.total_input_tokens += result.input_tokens
        self.total_output_tokens += result.output_tokens
        return result

    def _log_request(
        self,
        event: str,
        started: float,
        cache_hit: bool,
        input_tokens: int,
        output_tokens: int,
        embedding_tokens: int = 0,
    ) -> None:
        cost = (
            input_tokens * self._settings.effective_cost_per_million_input_tokens_usd
            + output_tokens * self._settings.effective_cost_per_million_output_tokens_usd
            + embedding_tokens * self._settings.effective_cost_per_million_embedding_tokens_usd
        ) / 1_000_000
        logger.info(
            event,
            extra={
                "event": event,
                "cache_hit": cache_hit,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "embedding_tokens": embedding_tokens,
                "cost_usd": round(cost, 8),
            },
        )

    async def triage(self, ticket: TicketRequest) -> TriageResponse:
        started = time.perf_counter()
        prepared = PreparedTicket.from_ticket(ticket)
        payload: dict[str, object] = {
            "subject": prepared.subject,
            "body": prepared.body,
            "customer_tier": ticket.customer_tier,
        }
        cached = await self._cache.get("triage", payload)
        if cached is not None:
            cached_result = TriageResponse.model_validate_json(cached)
            self._log_request("triage_complete", started, True, 0, 0)
            return cached_result
        if not prepared.subject.strip() and not prepared.body.strip():
            empty_result = TriageResponse(
                category=Category.OTHER,
                urgency=Urgency.LOW,
                sentiment="neutral",
                language="unknown",
                summary="The ticket is empty and needs more information.",
                needs_human=True,
            )
            await self._cache.set("triage", payload, empty_result.model_dump_json())
            self._log_request("triage_complete", started, False, 0, 0)
            return empty_result

        input_tokens = output_tokens = 0
        validation_error: str | None = None
        result: TriageResponse | None = None
        for attempt in range(2):
            try:
                model_result = await self._call_model("triage", payload, validation_error)
                input_tokens += model_result.input_tokens
                output_tokens += model_result.output_tokens
                result = TriageResponse.model_validate_json(model_result.content)
                result.summary = prepared.restore(result.summary)
                break
            except ValidationError as exc:
                validation_error = str(exc)
                if attempt == 1:
                    logger.warning("triage_schema_fallback", extra={"event": "schema_fallback"})
            except ValueError as exc:
                validation_error = str(exc)
                if attempt == 1:
                    logger.warning("triage_schema_fallback", extra={"event": "schema_fallback"})
            except (ModelError, TimeoutError):
                logger.warning("triage_provider_fallback", extra={"event": "provider_fallback"})
                break
        if result is None:
            result = TriageResponse(
                category=Category.OTHER,
                urgency=Urgency.MEDIUM,
                sentiment="neutral",
                language="unknown",
                summary="The ticket needs review because automatic triage was unavailable.",
                needs_human=True,
            )
        await self._cache.set("triage", payload, result.model_dump_json())
        self._log_request("triage_complete", started, False, input_tokens, output_tokens)
        return result

    async def _escalation_response(
        self,
        prepared: PreparedTicket,
        started: float,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        embedding_tokens: int = 0,
        draft_cache_hit: bool = False,
    ) -> ReplyResponse:
        cache_payload: dict[str, object] = {
            "subject": prepared.subject,
            "body": prepared.body,
        }
        cached = await self._cache.get("escalation", cache_payload)
        if cached is not None:
            response = ReplyResponse.model_validate_json(cached)
            self._log_request(
                "reply_escalated",
                started,
                True,
                input_tokens,
                output_tokens,
                embedding_tokens,
            )
            return response

        language = detect_language(f"{prepared.subject} {prepared.body}")
        reply = escalation_for_language(language)
        translated = False
        try:
            model_result = await self._call_model(
                "escalation",
                {
                    **cache_payload,
                    "message": ESCALATION_TEXT,
                },
            )
            input_tokens += model_result.input_tokens
            output_tokens += model_result.output_tokens
            reply = EscalationDraft.model_validate_json(model_result.content).reply.strip()
            if UNSAFE_REPLY_RE.search(reply):
                raise ValueError("Escalation output contains unsafe text")
            reply = prepared.restore(reply)
            translated = True
        except (ModelError, TimeoutError, ValidationError, ValueError):
            logger.warning(
                "escalation_localization_fallback",
                extra={"event": "localization_fallback", "language": language},
            )

        response = ReplyResponse(answerable=False, reply=reply, needs_human=True)
        if translated:
            await self._cache.set("escalation", cache_payload, response.model_dump_json())
        self._log_request(
            "reply_escalated",
            started,
            draft_cache_hit,
            input_tokens,
            output_tokens,
            embedding_tokens,
        )
        return response

    async def reply(self, ticket: TicketRequest) -> ReplyResponse:
        started = time.perf_counter()
        prepared = PreparedTicket.from_ticket(ticket)
        query = f"{prepared.subject}\n{prepared.body}".strip()
        if not query:
            self._log_request("reply_escalated", started, False, 0, 0)
            return ReplyResponse(answerable=False, reply=ESCALATION_TEXT, needs_human=True)
        try:
            retrieval = await self._retriever.search(query, self._settings.retrieval_top_k)
        except EmbeddingError:
            logger.warning("reply_retrieval_fallback", extra={"event": "retrieval_fallback"})
            return await self._escalation_response(prepared, started)
        self.total_embedding_tokens += retrieval.embedding_tokens
        matches = retrieval.results
        confidence = retrieval.confidence
        if not query or confidence < self._settings.retrieval_confidence_threshold:
            return await self._escalation_response(
                prepared, started, embedding_tokens=retrieval.embedding_tokens
            )

        chunks = [
            {
                "article_id": result.chunk.article_id,
                "title": result.chunk.title,
                "heading": result.chunk.heading,
                "evidence": result.chunk.evidence,
                "text": result.chunk.text,
            }
            for result in matches
        ]
        payload: dict[str, object] = {
            "subject": prepared.subject,
            "body": prepared.body,
            "chunks": chunks,
            "confidence": round(confidence, 4),
        }
        cached = await self._cache.get("reply", payload)
        if cached is not None:
            draft = ReplyDraft.model_validate_json(cached)
            if not draft.answerable:
                return await self._escalation_response(
                    prepared,
                    started,
                    embedding_tokens=retrieval.embedding_tokens,
                    draft_cache_hit=True,
                )
            response = self._render_draft(draft, {chunk["article_id"] for chunk in chunks})
            try:
                response.reply = prepared.restore(response.reply)
            except ValueError:
                return await self._escalation_response(prepared, started, draft_cache_hit=True)
            self._log_request("reply_complete", started, True, 0, 0, retrieval.embedding_tokens)
            return response

        input_tokens = output_tokens = 0
        try:
            model_result = await self._call_model("reply", payload)
            input_tokens = model_result.input_tokens
            output_tokens = model_result.output_tokens
            draft = ReplyDraft.model_validate_json(model_result.content)
            allowed_ids = {str(chunk["article_id"]) for chunk in chunks}
            if not draft.answerable:
                await self._cache.set("reply", payload, draft.model_dump_json())
                return await self._escalation_response(
                    prepared,
                    started,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    embedding_tokens=retrieval.embedding_tokens,
                )
            response = self._render_draft(draft, allowed_ids)
            if UNSAFE_REPLY_RE.search(response.reply):
                logger.warning("reply_action_promise_rejected", extra={"event": "unsafe_reply"})
                return await self._escalation_response(
                    prepared,
                    started,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    embedding_tokens=retrieval.embedding_tokens,
                )
        except (ModelError, TimeoutError, ValidationError, ValueError):
            logger.warning("reply_provider_fallback", extra={"event": "reply_fallback"})
            return await self._escalation_response(
                prepared,
                started,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=retrieval.embedding_tokens,
            )

        await self._cache.set("reply", payload, draft.model_dump_json())
        try:
            response.reply = prepared.restore(response.reply)
        except ValueError:
            logger.warning("reply_unknown_placeholder", extra={"event": "unsafe_reply"})
            return await self._escalation_response(
                prepared,
                started,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=retrieval.embedding_tokens,
            )
        self._log_request(
            "reply_complete",
            started,
            False,
            input_tokens,
            output_tokens,
            retrieval.embedding_tokens,
        )
        return response

    @staticmethod
    def _render_draft(draft: ReplyDraft, allowed_ids: set[str]) -> ReplyResponse:
        if not draft.answerable:
            raise ValueError("An unanswerable draft must be escalated separately")
        lines: list[str] = []
        citations: list[str] = []
        for claim in draft.claims:
            deduplicated = list(dict.fromkeys(claim.article_ids))
            if not deduplicated or any(
                article_id not in allowed_ids for article_id in deduplicated
            ):
                raise ValueError("Draft cited an article that was not retrieved")
            citations.extend(deduplicated)
            lines.append(
                f"{claim.text} " + " ".join(f"[{article_id}]" for article_id in deduplicated)
            )
        if draft.follow_up_question:
            lines.append(draft.follow_up_question)
        return ReplyResponse(
            answerable=True,
            reply="\n\n".join(lines),
            citations=list(dict.fromkeys(citations)),
        )
