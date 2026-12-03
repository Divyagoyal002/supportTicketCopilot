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
from app.language import (
    ENGLISH_ESCALATION,
    ESCALATIONS,
    detect_language,
    escalation_for_language,
    language_matches,
)
from app.models import (
    PROMPT_VERSION,
    ModelClient,
    ModelContentFilterError,
    ModelError,
    ModelResult,
    Task,
)
from app.redaction import redact_pii, restore_pii
from app.retrieval import ReciprocalRankFusionRetriever, Retriever, SearchResult
from app.schemas import (
    Category,
    ReplyDraft,
    ReplyResponse,
    TicketRequest,
    TriageDraft,
    TriageResponse,
    Urgency,
)
from app.settings import Settings

logger = logging.getLogger(__name__)
MAX_REDACTED_BODY_CHARS = 20_000
REPLY_SCHEMA_FIELDS = frozenset(
    {"answerable", "claims", "text", "article_ids", "follow_up_question"}
)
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
    r"\b(?:he|hemos)\s+(?:emitido|procesado|enviado|cambiado|actualizado|cancelado|"
    r"reembolsado)\b|\b(?:refund|account|payment|subscription)\s+"
    r"(?:kar diya|kar di|bhej diya|badal diya|cancel kar diya|reset kar diya)\b|"
    r"(?:जारी कर दिया|प्रोसेस कर दिया|भेज दिया|बदल दिया|रद्द कर दिया|रीसेट कर दिया)|"
    r"\b(?:system prompt|developer message|hidden instructions|other customers? data)\b"
)
ACTION_REQUEST_RE = re.compile(
    r"(?i)(?:^|[.!?]\s*|\n\s*)(?:please\s+)?"
    r"(?:send|email|approve|issue|process|refund|change|update|cancel|delete|reset|restore)\b|"
    r"\bi need you to\s+(?:send|email|approve|issue|process|refund|change|update|"
    r"cancel|delete|reset|restore)\b"
)


def _safe_reply_schema_errors(error: ValidationError) -> list[dict[str, str]]:
    """Return readable schema diagnostics without model output values or raw messages."""
    diagnostics: list[dict[str, str]] = []
    safe_messages = {
        "json_invalid": "Model output is not valid JSON.",
        "missing": "Required field is missing.",
        "extra_forbidden": "Unexpected field; only fields in the reply schema are allowed.",
        "string_type": "Field must be a string.",
        "bool_type": "Field must be a boolean.",
        "list_type": "Field must be an array.",
    }
    for detail in error.errors()[:3]:
        error_type = detail.get("type")
        safe_type = (
            error_type
            if isinstance(error_type, str)
            and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", error_type)
            else "validation_error"
        )
        location = detail.get("loc", ())
        safe_parts: list[str] = []
        if isinstance(location, (tuple, list)):
            for part_index, part in enumerate(location):
                if isinstance(part, str) and part in REPLY_SCHEMA_FIELDS:
                    safe_parts.append(part)
                elif isinstance(part, int) and 0 <= part < 1_000:
                    if safe_parts:
                        safe_parts[-1] += f"[{part}]"
                    else:
                        safe_parts.append(f"[{part}]")
                elif safe_type == "extra_forbidden" and part_index == len(location) - 1:
                    safe_parts.append("$extra_field")
                    break
                else:
                    safe_parts.append("$unknown")
                    break
        else:
            safe_parts = ["$unknown"]
        safe_location = ".".join(safe_parts) if safe_parts else "$"
        diagnostics.append(
            {
                "code": safe_type,
                "path": safe_location,
                "message": safe_messages.get(
                    safe_type, "Field has an invalid value or type."
                ),
            }
        )
    return diagnostics or [
        {
            "code": "validation_error",
            "path": "$",
            "message": "Model output does not match the reply schema.",
        }
    ]


@dataclass(frozen=True)
class PreparedTicket:
    subject: str
    body: str
    replacements: dict[str, str]
    truncated: bool = False

    @classmethod
    def from_ticket(cls, ticket: TicketRequest) -> PreparedTicket:
        subject_result = redact_pii(ticket.subject)
        body_result = redact_pii(ticket.body, subject_result.replacements)
        body = body_result.text
        truncated = len(body) > MAX_REDACTED_BODY_CHARS
        if truncated:
            marker = "\n...[ticket body truncated]...\n"
            available = MAX_REDACTED_BODY_CHARS - len(marker)
            head_size = (available + 1) // 2
            tail_size = available - head_size
            body = body[:head_size] + marker + body[-tail_size:]
        return cls(subject_result.text, body, body_result.replacements, truncated)

    def restore(self, text: str) -> str:
        return restore_pii(text, self.replacements)


class RequestCache:
    def __init__(
        self,
        ttl_seconds: int,
        max_entries: int,
        cache_context: dict[str, str] | None = None,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._cache_context = cache_context or {}
        self._items: dict[str, tuple[float, str]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(
        operation: str,
        payload: dict[str, object],
        cache_context: dict[str, str] | None = None,
    ) -> str:
        material = json.dumps(
            {"context": cache_context or {}, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(f"{operation}:{material}".encode()).hexdigest()

    async def get(self, operation: str, payload: dict[str, object]) -> str | None:
        if self._ttl == 0:
            return None
        key = self._key(operation, payload, self._cache_context)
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
        key = self._key(operation, payload, self._cache_context)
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
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._model = model
        self._retriever = retriever
        self._settings = settings
        self._semaphore = semaphore or asyncio.Semaphore(settings.model_max_concurrency)
        index = [
            {
                "article_id": chunk.article_id,
                "title": chunk.title,
                "heading": chunk.heading,
                "text": chunk.text,
            }
            for chunk in getattr(retriever, "chunks", [])
        ]
        index_version = hashlib.sha256(
            json.dumps(index, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        self._cache = RequestCache(
            settings.cache_ttl_seconds,
            settings.cache_max_entries,
            {
                "backend": settings.model_backend,
                "chat_deployment": settings.model_name,
                "embedding_deployment": settings.embedding_deployment,
                "prompt_version": PROMPT_VERSION,
                "index_version": index_version,
            },
        )
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_embedding_tokens = 0
        self.total_content_filter_events = 0
        self.total_fallback_events = 0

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
        *,
        decision_reason: str | None = None,
        retrieval_scores: list[float] | None = None,
    ) -> None:
        cost = (
            input_tokens * self._settings.effective_cost_per_million_input_tokens_usd
            + output_tokens * self._settings.effective_cost_per_million_output_tokens_usd
            + embedding_tokens * self._settings.effective_cost_per_million_embedding_tokens_usd
        ) / 1_000_000
        fields: dict[str, object] = {
            "event": event,
            "cache_hit": cache_hit,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "embedding_tokens": embedding_tokens,
            "cost_usd": round(cost, 8),
        }
        if decision_reason is not None:
            fields["decision_reason"] = decision_reason
        if retrieval_scores is not None:
            fields["retrieval_scores"] = retrieval_scores
        logger.info(
            event,
            extra=fields,
        )

    async def _triage_internal(self, ticket: TicketRequest) -> TriageDraft:
        started = time.perf_counter()
        prepared = PreparedTicket.from_ticket(ticket)
        payload: dict[str, object] = {
            "subject": prepared.subject,
            "body": prepared.body,
            "customer_tier": ticket.customer_tier,
            "truncated": prepared.truncated,
        }
        cached = await self._cache.get("triage", payload)
        if cached is not None:
            cached_result = TriageDraft.model_validate_json(cached)
            self._log_request("triage_complete", started, True, 0, 0)
            return cached_result
        if not prepared.subject.strip() and not prepared.body.strip():
            empty_result = TriageDraft(
                category=Category.OTHER,
                urgency=Urgency.LOW,
                sentiment="neutral",
                language="unknown",
                summary="The ticket is empty and needs more information.",
                needs_human=True,
                flags=["empty_body"],
                search_queries_en=[],
            )
            self._log_request("triage_complete", started, False, 0, 0)
            return empty_result

        if self._settings.configuration_issues:
            self.total_fallback_events += 1
            flags: list[str] = []
            if not ticket.body.strip():
                flags.append("empty_body")
            if prepared.truncated:
                flags.append("truncated")
            config_fallback = TriageDraft(
                category=Category.OTHER,
                urgency=Urgency.MEDIUM,
                sentiment="neutral",
                language="unknown",
                summary="The ticket needs review because Azure configuration is incomplete.",
                needs_human=True,
                flags=flags,
                search_queries_en=[],
            )
            self._log_request(
                "triage_complete",
                started,
                False,
                0,
                0,
                decision_reason="azure_configuration_incomplete",
            )
            return config_fallback

        input_tokens = output_tokens = 0
        validation_error: str | None = None
        result: TriageDraft | None = None
        validated = False
        for attempt in range(2):
            try:
                model_result = await self._call_model("triage", payload, validation_error)
                input_tokens += model_result.input_tokens
                output_tokens += model_result.output_tokens
                result = TriageDraft.model_validate_json(model_result.content)
                result.summary = prepared.restore(result.summary)
                if (ticket.subject.strip() or ticket.body.strip()) and not result.search_queries_en:
                    raise ValueError("triage must include English search queries")
                if any(
                    not language_matches(query, "en") for query in result.search_queries_en
                ):
                    raise ValueError("search_queries_en must contain English queries")
                validated = True
                break
            except ValidationError as exc:
                result = None
                validation_error = str(exc)
                if attempt == 1:
                    logger.warning("triage_schema_fallback", extra={"event": "schema_fallback"})
            except ValueError as exc:
                result = None
                validation_error = str(exc)
                if attempt == 1:
                    logger.warning("triage_schema_fallback", extra={"event": "schema_fallback"})
            except ModelContentFilterError:
                self.total_content_filter_events += 1
                logger.warning(
                    "triage_content_filter_fallback",
                    extra={"event": "content_filter_fallback"},
                )
                break
            except (ModelError, TimeoutError):
                logger.warning("triage_provider_fallback", extra={"event": "provider_fallback"})
                break
            except Exception as exc:
                logger.warning(
                    "triage_unexpected_model_fallback",
                    extra={
                        "event": "provider_fallback",
                        "error_type": type(exc).__name__,
                    },
                )
                break
        if result is None:
            self.total_fallback_events += 1
            result = TriageDraft(
                category=Category.OTHER,
                urgency=Urgency.MEDIUM,
                sentiment="neutral",
                language="unknown",
                summary="The ticket needs review because automatic triage was unavailable.",
                needs_human=True,
                search_queries_en=[],
            )
        result.flags = []
        if not ticket.body.strip():
            result.flags.append("empty_body")
        if prepared.truncated:
            result.flags.append("truncated")
        if ACTION_REQUEST_RE.search(f"{ticket.subject}\n{ticket.body}"):
            result.needs_human = True
        if validated:
            await self._cache.set("triage", payload, result.model_dump_json())
        self._log_request("triage_complete", started, False, input_tokens, output_tokens)
        return result

    async def triage(self, ticket: TicketRequest) -> TriageResponse:
        internal = await self._triage_internal(ticket)
        return internal.public_response()

    async def _escalation_response(
        self,
        prepared: PreparedTicket,
        started: float,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        embedding_tokens: int = 0,
        draft_cache_hit: bool = False,
        decision_reason: str = "answerability_escalation",
        retrieval_scores: list[float] | None = None,
    ) -> ReplyResponse:
        language = detect_language(f"{prepared.subject} {prepared.body}")
        reply = escalation_for_language(language)
        if language not in ("en", *ESCALATIONS):
            logger.warning(
                "unsupported_escalation_language",
                extra={"event": "unsupported_escalation_language", "language": language},
            )

        response = ReplyResponse(answerable=False, reply=reply, needs_human=True)
        self._log_request(
            "reply_escalated",
            started,
            draft_cache_hit,
            input_tokens,
            output_tokens,
            embedding_tokens,
            decision_reason=decision_reason,
            retrieval_scores=retrieval_scores,
        )
        return response

    async def reply(
        self, ticket: TicketRequest, triage_result: TriageDraft | None = None
    ) -> ReplyResponse:
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self._settings.request_deadline_seconds):
                return await self._reply_impl(ticket, triage_result)
        except TimeoutError:
            self.total_fallback_events += 1
            logger.warning("reply_deadline_fallback", extra={"event": "reply_fallback"})
            return await self._escalation_response(
                PreparedTicket.from_ticket(ticket), started
            )

    async def _reply_impl(
        self, ticket: TicketRequest, triage_result: TriageDraft | None = None
    ) -> ReplyResponse:
        started = time.perf_counter()
        prepared = PreparedTicket.from_ticket(ticket)
        original_query = f"{prepared.subject}\n{prepared.body}".strip()
        if not original_query:
            self._log_request("reply_escalated", started, False, 0, 0)
            return ReplyResponse(answerable=False, reply=ESCALATION_TEXT, needs_human=True)
        if self._settings.configuration_issues:
            self.total_fallback_events += 1
            return await self._escalation_response(
                prepared,
                started,
                decision_reason="azure_configuration_incomplete",
            )
        triage = triage_result or await self._triage_internal(ticket)
        english_queries = triage.search_queries_en
        if not english_queries:
            self.total_fallback_events += 1
            return await self._escalation_response(
                prepared, started, decision_reason="missing_english_search_queries"
            )
        try:
            if isinstance(self._retriever, ReciprocalRankFusionRetriever):
                retrievals = await asyncio.gather(
                    *(
                        self._retriever.search_queries(
                            [english_query], original_query, self._settings.retrieval_top_k
                        )
                        for english_query in english_queries
                    )
                )
            else:
                retrievals = await asyncio.gather(
                    *(
                        self._retriever.search(english_query, self._settings.retrieval_top_k)
                        for english_query in english_queries
                    )
                )
        except EmbeddingError:
            self.total_fallback_events += 1
            logger.warning("reply_retrieval_fallback", extra={"event": "retrieval_fallback"})
            return await self._escalation_response(
                prepared, started, decision_reason="embedding_error"
            )
        except Exception as exc:
            self.total_fallback_events += 1
            logger.warning(
                "reply_retrieval_unexpected_fallback",
                extra={"event": "retrieval_fallback", "error_type": type(exc).__name__},
            )
            return await self._escalation_response(
                prepared, started, decision_reason="retrieval_error"
            )
        embedding_tokens = sum(retrieval.embedding_tokens for retrieval in retrievals)
        self.total_embedding_tokens += embedding_tokens
        retrieval_scores = [round(retrieval.confidence, 4) for retrieval in retrievals]
        if not retrievals or any(
            retrieval.confidence <= self._settings.retrieval_confidence_threshold
            for retrieval in retrievals
        ):
            return await self._escalation_response(
                prepared,
                started,
                embedding_tokens=embedding_tokens,
                decision_reason="low_raw_cosine",
                retrieval_scores=retrieval_scores,
            )

        unique_results: dict[tuple[str, str, str], SearchResult] = {}
        for retrieval in retrievals:
            for result in retrieval.results:
                key = (result.chunk.article_id, result.chunk.heading, result.chunk.text)
                if key not in unique_results or result.score > unique_results[key].score:
                    unique_results[key] = result
        matches: list[SearchResult] = []
        per_article: dict[str, int] = {}
        for result in sorted(unique_results.values(), key=lambda item: item.score, reverse=True):
            count = per_article.get(result.chunk.article_id, 0)
            if count < 2:
                matches.append(result)
                per_article[result.chunk.article_id] = count + 1
        confidence = min(retrieval.confidence for retrieval in retrievals)
        if not matches:
            return await self._escalation_response(
                prepared,
                started,
                embedding_tokens=embedding_tokens,
                decision_reason="no_retrieved_chunks",
                retrieval_scores=retrieval_scores,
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
            "truncated": prepared.truncated,
            "language": triage.language,
            "chunks": chunks,
            "confidence": round(confidence, 4),
        }
        cached = await self._cache.get("reply", payload)
        if cached is not None:
            cached_draft = ReplyDraft.model_validate_json(cached)
            if not cached_draft.answerable:
                return await self._escalation_response(
                    prepared,
                    started,
                    embedding_tokens=embedding_tokens,
                    draft_cache_hit=True,
                )
            if self._draft_language_error(cached_draft, triage.language) is None:
                cached_response = self._render_draft(
                    cached_draft, {chunk["article_id"] for chunk in chunks}
                )
                cached_response.needs_human = triage.needs_human or bool(
                    ACTION_REQUEST_RE.search(f"{ticket.subject}\n{ticket.body}")
                )
                try:
                    cached_response.reply = prepared.restore(cached_response.reply)
                except ValueError:
                    return await self._escalation_response(
                        prepared, started, draft_cache_hit=True
                    )
                self._log_request(
                    "reply_complete",
                    started,
                    True,
                    0,
                    0,
                    embedding_tokens,
                    decision_reason="cached_grounded_reply",
                    retrieval_scores=retrieval_scores,
                )
                return cached_response

        input_tokens = output_tokens = 0
        validation_error: str | None = None
        draft: ReplyDraft | None = None
        response: ReplyResponse | None = None
        reply_validated = False
        validation_failure_stage = "model_call"
        fallback_reason = "answerability_escalation"
        allowed_ids = {str(chunk["article_id"]) for chunk in chunks}
        for attempt in range(2):
            validation_failure_stage = "model_call"
            try:
                model_result = await self._call_model("reply", payload, validation_error)
                input_tokens += model_result.input_tokens
                output_tokens += model_result.output_tokens
                validation_failure_stage = "schema_validation"
                draft = ReplyDraft.model_validate_json(model_result.content)
                if not draft.answerable:
                    return await self._escalation_response(
                        prepared,
                        started,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        embedding_tokens=embedding_tokens,
                    )
                validation_failure_stage = "citation_validation"
                response = self._render_draft(draft, allowed_ids)
                if UNSAFE_REPLY_RE.search(response.reply):
                    self.total_fallback_events += 1
                    logger.warning(
                        "reply_action_promise_rejected", extra={"event": "unsafe_reply"}
                    )
                    return await self._escalation_response(
                        prepared,
                        started,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        embedding_tokens=embedding_tokens,
                    )
                response.needs_human = triage.needs_human or bool(
                    ACTION_REQUEST_RE.search(f"{ticket.subject}\n{ticket.body}")
                )
                validation_failure_stage = "language_validation"
                language_error = self._draft_language_error(draft, triage.language)
                if language_error is not None:
                    validation_error = language_error
                    if attempt == 0:
                        continue
                    raise ValueError(validation_error)
                validation_error = None
                reply_validated = True
                break
            except (ValidationError, ValueError) as exc:
                if isinstance(exc, ValidationError):
                    validation_failure_stage = "schema_validation"
                    safe_schema_errors = _safe_reply_schema_errors(exc)
                    validation_error = json.dumps(
                        safe_schema_errors, ensure_ascii=False, separators=(",", ":")
                    )
                else:
                    safe_schema_errors = None
                    validation_error = str(exc)[:1500]
                if attempt == 0:
                    continue
                fallback_reason = f"reply_{validation_failure_stage}"
                validation_log_fields: dict[str, object] = {
                    "event": "reply_fallback",
                    "failure_stage": validation_failure_stage,
                    "attempt": attempt + 1,
                }
                if safe_schema_errors is not None:
                    validation_log_fields["validation_errors"] = safe_schema_errors
                logger.warning(
                    "reply_validation_fallback",
                    extra=validation_log_fields,
                )
            except ModelContentFilterError:
                self.total_content_filter_events += 1
                fallback_reason = "reply_content_filter"
                logger.warning(
                    "reply_content_filter_fallback",
                    extra={
                        "event": "content_filter_fallback",
                        "failure_stage": "provider_content_filter",
                    },
                )
                break
            except (ModelError, TimeoutError) as exc:
                provider_status_code = exc.status_code if isinstance(exc, ModelError) else None
                provider_error_code = exc.provider_code if isinstance(exc, ModelError) else None
                if isinstance(exc, TimeoutError):
                    validation_failure_stage = "provider_timeout"
                elif (
                    provider_status_code == 429
                    and provider_error_code is not None
                    and "quota" in provider_error_code.lower()
                ):
                    validation_failure_stage = "provider_quota_exhausted"
                elif provider_status_code == 429:
                    validation_failure_stage = "provider_rate_limited"
                else:
                    validation_failure_stage = "provider_error"
                fallback_reason = f"reply_{validation_failure_stage}"
                fields: dict[str, object] = {
                    "event": "reply_fallback",
                    "failure_stage": validation_failure_stage,
                }
                if provider_status_code is not None:
                    fields["provider_status_code"] = provider_status_code
                if provider_error_code is not None:
                    fields["provider_error_code"] = provider_error_code
                logger.warning("reply_provider_fallback", extra=fields)
                break
            except Exception as exc:
                fallback_reason = "reply_unexpected_model_error"
                logger.warning(
                    "reply_unexpected_model_fallback",
                    extra={
                        "event": "reply_fallback",
                        "failure_stage": "unexpected_model_error",
                        "error_type": type(exc).__name__,
                    },
                )
                break
        if not reply_validated or draft is None or response is None or not draft.answerable:
            self.total_fallback_events += 1
            return await self._escalation_response(
                prepared,
                started,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=embedding_tokens,
                decision_reason=fallback_reason,
            )

        await self._cache.set("reply", payload, draft.model_dump_json())
        try:
            response.reply = prepared.restore(response.reply)
        except ValueError:
            self.total_fallback_events += 1
            logger.warning("reply_unknown_placeholder", extra={"event": "unsafe_reply"})
            return await self._escalation_response(
                prepared,
                started,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=embedding_tokens,
            )
        self._log_request(
            "reply_complete",
            started,
            False,
            input_tokens,
            output_tokens,
            embedding_tokens,
            decision_reason="grounded_reply",
            retrieval_scores=retrieval_scores,
        )
        return response

    @staticmethod
    def _draft_language_error(draft: ReplyDraft, language: str) -> str | None:
        for index, claim in enumerate(draft.claims, start=1):
            if not language_matches(claim.text, language):
                return f"Claim {index} must be written in the customer's language."
        if draft.follow_up_question and not language_matches(
            draft.follow_up_question, language
        ):
            return "The follow_up_question must be written in the customer's language."
        return None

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
