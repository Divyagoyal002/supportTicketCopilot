from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.embeddings import AzureOpenAIEmbeddingClient
from app.main import create_app, make_model_client, make_retriever
from app.models import AzureOpenAIClient
from app.retrieval import ReciprocalRankFusionRetriever, load_markdown_chunks
from app.settings import Settings


def test_default_runtime_uses_azure_chat_and_embedding_clients() -> None:
    settings = Settings(_env_file=None)
    chunks = load_markdown_chunks(Path("kb"))

    assert settings.model_backend == "azure_openai"
    assert isinstance(make_model_client(settings), AzureOpenAIClient)
    assert isinstance(make_retriever(settings, chunks), ReciprocalRankFusionRetriever)


def test_application_shares_one_concurrency_limit_with_embeddings() -> None:
    app = create_app(Settings(_env_file=None))
    service = app.state.support_service
    retriever = app.state.retriever

    assert service._semaphore is app.state.model_semaphore
    assert retriever._vector._embedding_client._semaphore is app.state.model_semaphore


def test_compose_defaults_to_azure_and_forwards_deployment_names() -> None:
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")

    assert "MODEL_BACKEND: ${MODEL_BACKEND:-azure_openai}" in compose
    assert "AZURE_CHAT_DEPLOYMENT:" in compose
    assert "AZURE_EMBEDDING_DEPLOYMENT:" in compose
    assert "MODEL_BACKEND:-local" not in compose


def test_missing_azure_config_is_reported_without_preventing_health_startup() -> None:
    settings = Settings(_env_file=None)

    assert {"AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_CHAT_DEPLOYMENT"} <= set(
        settings.configuration_issues
    )
    assert "AZURE_EMBEDDING_DEPLOYMENT" in settings.configuration_issues


@pytest.mark.asyncio
async def test_missing_azure_config_is_visible_and_triage_escalates() -> None:
    app = create_app(Settings(_env_file=None))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        response = await client.post(
            "/triage",
            json={"subject": "Invoice question", "body": "Where is the PDF?"},
        )

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert "AZURE_OPENAI_API_KEY" in health.json()["missing_configuration"]
    assert response.status_code == 200
    assert response.json()["needs_human"] is True
    assert response.json()["category"] == "other"


@pytest.mark.asyncio
async def test_incomplete_azure_configuration_skips_embedding_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(Settings(_env_file=None))
    called = False

    async def unexpected_embed(
        self: AzureOpenAIEmbeddingClient, texts: object
    ) -> object:
        nonlocal called
        del self, texts
        called = True
        raise AssertionError("embedding call must be skipped")

    monkeypatch.setattr(AzureOpenAIEmbeddingClient, "embed", unexpected_embed)
    async with app.router.lifespan_context(app):
        pass

    assert called is False
