"""Offline provider adapter contract tests."""

from __future__ import annotations

import json

import httpx

from app.models import AzureOpenAIClient, OpenAICompatibleClient
from app.settings import Settings


async def test_openrouter_sends_free_fallback_chain_without_network() -> None:
    seen: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 5},
            },
        )

    settings = Settings(
        _env_file=None,
        model_backend="openrouter",
        model_api_key="test-key",
        model_fallback_models=(
            "google/gemma-4-26b-a4b-it:free,liquid/lfm-3-1.7b:free"
        ),
    )
    client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))

    result = await client.complete("triage", {"subject": "test", "body": "ticket"})

    request_body = seen["body"]
    assert isinstance(request_body, dict)
    assert "model" not in request_body
    assert request_body["models"] == [
        "openrouter/free",
        "google/gemma-4-26b-a4b-it:free",
        "liquid/lfm-3-1.7b:free",
    ]
    assert request_body["response_format"] == {"type": "json_object"}
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen["authorization"] == "Bearer test-key"
    assert result.content == '{"ok":true}'
    assert (result.input_tokens, result.output_tokens) == (17, 5)


async def test_azure_openai_uses_resource_endpoint_api_key_and_deployment() -> None:
    seen: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key"] = request.headers.get("api-key")
        seen["authorization"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok":true}'}}], "usage": {}},
        )

    settings = Settings(
        _env_file=None,
        model_backend="azure_openai",
        azure_openai_endpoint="https://example-resource.openai.azure.com/",
        model_name="support-gpt-mini",
        model_api_key="not-the-azure-key",
        azure_openai_api_key="test-azure-key",
    )
    client = AzureOpenAIClient(settings, transport=httpx.MockTransport(handler))

    result = await client.complete("triage", {"subject": "test", "body": "ticket"})

    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "support-gpt-mini"
    assert "models" not in body
    assert seen["url"] == (
        "https://example-resource.openai.azure.com/openai/v1/chat/completions"
    )
    assert seen["api_key"] == "test-azure-key"
    assert seen["authorization"] is None
    assert result.content == '{"ok":true}'


def test_azure_openai_accepts_endpoint_with_v1_path() -> None:
    settings = Settings(
        _env_file=None,
        model_backend="azure_openai",
        azure_openai_endpoint="https://example-resource.openai.azure.com/openai/v1/",
        model_name="support-gpt-mini",
        azure_openai_api_key="test-azure-key",
    )
    client = AzureOpenAIClient(settings)

    assert client._request_url() == (
        "https://example-resource.openai.azure.com/openai/v1/chat/completions"
    )
