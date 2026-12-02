from __future__ import annotations

import json

import pytest

from app.language import language_matches
from app.models import ModelResult, Task
from app.retrieval import Chunk, ReciprocalRankFusionRetriever, SearchResponse, SearchResult
from app.schemas import TicketRequest
from app.service import SupportService
from app.settings import Settings


class QueryRecorder:
    def __init__(self, score: float) -> None:
        self.chunks = [
            Chunk("KB-001", "Invoices", "Download", "Download invoice PDF from Billing.")
        ]
        self.queries: list[str] = []
        self.score = score

    async def search(self, query: str, top_k: int = 4) -> SearchResponse:
        del top_k
        self.queries.append(query)
        return SearchResponse(
            results=[SearchResult(self.chunks[0], self.score)], confidence=self.score
        )


class QueryRecorderVector(QueryRecorder):
    async def search_many(self, queries: list[str], top_k: int = 4) -> list[SearchResponse]:
        del top_k
        self.queries.extend(queries)
        return [
            SearchResponse(
                results=[SearchResult(self.chunks[0], self.score)], confidence=self.score
            )
            for _ in queries
        ]


@pytest.mark.asyncio
async def test_hybrid_group_search_uses_english_for_bm25_and_original_for_dense() -> None:
    lexical = QueryRecorder(0.4)
    vector = QueryRecorderVector(0.08)
    retriever = ReciprocalRankFusionRetriever(lexical, vector)  # type: ignore[arg-type]

    result = await retriever.search_queries(
        ["download invoice PDF"], "No puedo descargar mi factura", top_k=4
    )

    assert lexical.queries == ["download invoice PDF"]
    assert vector.queries == ["download invoice PDF", "No puedo descargar mi factura"]
    assert result.confidence == pytest.approx(0.08)
    assert result.results[0].score == pytest.approx(3 / 61)
    assert result.results[0].score != result.confidence


@pytest.mark.asyncio
async def test_reply_retries_once_when_generated_language_does_not_match() -> None:
    class SpanishReplyModel:
        reply_attempts = 0

        async def complete(
            self,
            task: Task,
            payload: dict[str, object],
            validation_error: str | None = None,
        ) -> ModelResult:
            if task == "triage":
                return ModelResult(
                    content=json.dumps(
                        {
                            "category": "billing",
                            "secondary_categories": [],
                            "urgency": "low",
                            "sentiment": "neutral",
                            "language": "es",
                            "summary": "Factura no disponible",
                            "needs_human": False,
                            "search_queries_en": ["download invoice PDF"],
                        }
                    )
                )
            if task == "reply":
                self.reply_attempts += 1
                if self.reply_attempts == 1:
                    return ModelResult(
                        content=json.dumps(
                            {
                                "answerable": True,
                                "claims": [
                                    {
                                        "text": "Download the invoice PDF from Billing.",
                                        "article_ids": ["KB-001"],
                                    }
                                ],
                                "follow_up_question": "",
                            }
                        )
                    )
                assert validation_error is not None
                return ModelResult(
                    content=json.dumps(
                        {
                            "answerable": True,
                            "claims": [
                                {
                                    "text": (
                                        "La factura se descarga desde la sección de facturación."
                                    ),
                                    "article_ids": ["KB-001"],
                                }
                            ],
                            "follow_up_question": "",
                        },
                        ensure_ascii=False,
                    )
                )
            return ModelResult(content=json.dumps({"reply": "Contacta con soporte."}))

    from app.retrieval import HybridRetriever, load_markdown_chunks

    model = SpanishReplyModel()
    service = SupportService(
        model,
        HybridRetriever(load_markdown_chunks(__import__("pathlib").Path("kb"))),
        Settings(
            _env_file=None,
            model_backend="openai_compatible",
            model_api_key="test-key",
            retrieval_confidence_threshold=0.0,
        ),
    )

    result = await service.reply(
        TicketRequest(subject="Factura PDF", body="No puedo descargar mi factura")
    )

    assert model.reply_attempts == 2
    assert "La factura" in result.reply
    assert result.citations == ["KB-001"]


@pytest.mark.asyncio
async def test_spanish_claims_are_checked_separately_from_follow_up() -> None:
    class MixedLanguageReplyModel:
        def __init__(self, always_english: bool = False) -> None:
            self.always_english = always_english
            self.reply_attempts = 0
            self.reply_validation_errors: list[str | None] = []
            self.reply_languages: list[str] = []

        async def complete(
            self,
            task: Task,
            payload: dict[str, object],
            validation_error: str | None = None,
        ) -> ModelResult:
            if task == "triage":
                return ModelResult(
                    content=json.dumps(
                        {
                            "category": "billing",
                            "secondary_categories": [],
                            "urgency": "low",
                            "sentiment": "neutral",
                            "language": "spanish",
                            "summary": "Factura no disponible",
                            "needs_human": False,
                            "search_queries_en": ["download invoice PDF"],
                        }
                    )
                )
            if task == "reply":
                self.reply_attempts += 1
                self.reply_validation_errors.append(validation_error)
                self.reply_languages.append(str(payload["language"]))
                claim = (
                    "Download the invoice PDF from Billing."
                    if self.always_english or self.reply_attempts == 1
                    else "Puedes descargar la factura PDF desde Billing."
                )
                return ModelResult(
                    content=json.dumps(
                        {
                            "answerable": True,
                            "claims": [{"text": claim, "article_ids": ["KB-001"]}],
                            "follow_up_question": "¿Necesitas más ayuda con esto?",
                        },
                        ensure_ascii=False,
                    )
                )
            return ModelResult(content=json.dumps({"reply": "Contacta con soporte."}))

    from app.retrieval import HybridRetriever, load_markdown_chunks

    def make_spanish_service(
        model: MixedLanguageReplyModel,
    ) -> SupportService:
        return SupportService(
            model,
            HybridRetriever(load_markdown_chunks(__import__("pathlib").Path("kb"))),
            Settings(
                _env_file=None,
                model_backend="openai_compatible",
                model_api_key="test-key",
                retrieval_confidence_threshold=0.0,
            ),
        )

    ticket = TicketRequest(
        subject="La factura no aparece",
        body="No encuentro el PDF de mi última factura. ¿Dónde puedo descargarlo?",
    )
    model = MixedLanguageReplyModel()
    result = await make_spanish_service(model).reply(ticket)

    assert model.reply_attempts == 2
    assert model.reply_languages == ["es", "es"]
    assert model.reply_validation_errors[0] is None
    assert model.reply_validation_errors[1] is not None
    assert "Puedes descargar" in result.reply
    assert "Download the invoice" not in result.reply
    assert "Billing" in result.reply
    assert "[KB-001]" in result.reply
    assert result.answerable is True

    always_english_model = MixedLanguageReplyModel(always_english=True)
    escalated = await make_spanish_service(always_english_model).reply(ticket)
    assert always_english_model.reply_attempts == 2
    assert escalated.answerable is False
    assert escalated.needs_human is True


def test_language_check_recognizes_supported_non_english_and_hinglish() -> None:
    assert language_matches("La factura está disponible en Billing.", "es")
    assert language_matches("Mujhe invoice download karna hai.", "hi-Latn")
    assert not language_matches("Download your invoice from Billing.", "es")
    assert language_matches("La factura está disponible en Billing.", "spanish")
