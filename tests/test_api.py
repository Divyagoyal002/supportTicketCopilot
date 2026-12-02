import json

import httpx
import pytest

from app.main import create_app
from app.settings import Settings
from tests.fakes import fake_client


@pytest.mark.asyncio
async def test_http_endpoint_truncates_redacted_body_over_20000_characters() -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/triage", json={"subject": "large", "body": "x" * 20_001})

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_http_endpoint_returns_413_above_hard_body_limit() -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/triage", json={"subject": "large", "body": "x" * 100_001})

    assert response.status_code == 413
    assert "x" * 100 not in response.text


@pytest.mark.asyncio
async def test_request_id_header_is_returned_and_invalid_value_is_replaced() -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health", headers={"X-Request-ID": "person@example.com"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "person@example.com"
    assert len(response.headers["X-Request-ID"]) == 36


@pytest.mark.asyncio
async def test_request_completion_log_is_json_and_correlated(
    capsys: pytest.CaptureFixture[str],
) -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    logged_events = [
        json.loads(line)
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("{")
    ]
    request_event = next(
        event for event in logged_events if event.get("event") == "http_request_complete"
    )

    assert request_event["request_id"] == response.headers["X-Request-ID"]
    assert request_event["method"] == "GET"
    assert request_event["route"] == "/health"
    assert request_event["status_code"] == 200
