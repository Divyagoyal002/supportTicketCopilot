"""Offline tests for Azure's embedding adapter and vector ranking."""

from __future__ import annotations

import json

import httpx
import pytest

from app.embeddings import AzureOpenAIEmbeddingClient, EmbeddingBatch
from app.evaluation import run_retrieval_comparison
from app.main import make_retriever
from app.retrieval import (
    Chunk,
    ReciprocalRankFusionRetriever,
    SearchResult,
    VectorRetriever,
    fuse_rankings,
)
from app.settings import Settings


async def test_azure_embedding_adapter_posts_batch_to_v1_and_restores_order() -> None:
    seen: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 9},
            },
        )

    settings = Settings(
        _env_file=None,
        model_backend="openai_compatible",
        model_api_key="test-key",
        retrieval_backend="azure_vector",
        azure_embedding_endpoint="https://example.openai.azure.com",
        azure_embedding_api_key="embedding-test-key",
        embedding_deployment="embedding-small",
    )
    client = AzureOpenAIEmbeddingClient(settings, transport=httpx.MockTransport(handler))

    result = await client.embed(["invoice help", "password reset"])

    assert seen["url"] == "https://example.openai.azure.com/openai/v1/embeddings"
    assert seen["key"] == "embedding-test-key"
    assert seen["body"] == {
        "input": ["invoice help", "password reset"],
        "model": "embedding-small",
    }
    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.input_tokens == 9


async def test_embedding_adapter_retries_429_within_deadline() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        del request
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [1.0, 0.0]}], "usage": {}},
        )

    settings = Settings(
        _env_file=None,
        model_backend="openai_compatible",
        model_api_key="test-key",
        azure_embedding_endpoint="https://example.openai.azure.com",
        azure_embedding_api_key="embedding-test-key",
        embedding_deployment="embedding-small",
        request_deadline_seconds=2,
    )
    result = await AzureOpenAIEmbeddingClient(
        settings, transport=httpx.MockTransport(handler)
    ).embed(["invoice help"])

    assert result.vectors == [[1.0, 0.0]]
    assert calls == 2


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> EmbeddingBatch:
        self.calls.append(texts)
        vectors = [
            [1.0, 0.0] if "billing" in text.lower() or "invoice" in text.lower()
            else [0.0, 1.0]
            for text in texts
        ]
        return EmbeddingBatch(vectors=vectors, input_tokens=4 * len(texts))


def test_auto_backend_selects_rrf_when_azure_embeddings_are_configured() -> None:
    settings = Settings(
        _env_file=None,
        model_backend="azure_openai",
        model_name="gpt-4.1-mini",
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="test-key",
        retrieval_backend="auto",
    )

    retriever = make_retriever(
        settings,
        [Chunk("KB-001", "Billing", "Invoices", "Invoice help.")],
        FakeEmbeddingClient(),
    )

    assert isinstance(retriever, ReciprocalRankFusionRetriever)


@pytest.mark.asyncio
async def test_vector_retriever_ranks_by_cosine_and_caches_identical_queries() -> None:
    chunks = [
        Chunk("KB-001", "Billing", "Invoices", "Invoice downloads are in billing settings."),
        Chunk("KB-002", "Account", "Password", "Reset access credentials from account settings."),
    ]
    client = FakeEmbeddingClient()
    retriever = VectorRetriever(chunks, client)

    first = await retriever.search("invoice help", top_k=2)
    second = await retriever.search("invoice help", top_k=2)

    assert [item.chunk.article_id for item in first.results] == ["KB-001"]
    assert first.confidence == pytest.approx(1.0)
    assert first.embedding_tokens == 4
    assert second.embedding_tokens == 0
    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_rrf_prioritizes_chunks_ranked_by_both_retrievers() -> None:
    chunks = [
        Chunk("KB-001", "A", "A", "first"),
        Chunk("KB-002", "B", "B", "second"),
        Chunk("KB-003", "C", "C", "third"),
    ]
    lexical = SearchResult(chunks[0], 0.9), SearchResult(chunks[1], 0.8)
    vector = SearchResult(chunks[2], 0.95), SearchResult(chunks[1], 0.9)

    result = fuse_rankings(lexical, vector, top_k=3)

    assert result.results[0].chunk.article_id == "KB-002"


@pytest.mark.asyncio
async def test_retrieval_comparison_reports_all_three_methods_offline() -> None:
    report = await run_retrieval_comparison(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        FakeEmbeddingClient(),
    )

    assert "BM25 + TF-IDF" in report
    assert "Azure embedding cosine" in report
    assert "Reciprocal Rank Fusion (RRF)" in report
    assert "Baseline tickets: 60 (synthetic)" in report
    assert "Challenging tickets: 30 (synthetic paraphrases)" in report
    assert "Hit@1" in report
    assert "MRR" in report
    assert "Challenging-set top-1 ranking disagreements" in report
