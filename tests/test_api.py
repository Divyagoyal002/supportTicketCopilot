import json

import httpx
import pytest

from app.main import create_app
from app.settings import Settings
from tests.fakes import fake_client


def parse_json_log_events(output: str) -> list[dict[str, object]]:
    decoder = json.JSONDecoder()
    events: list[dict[str, object]] = []
    position = 0
    while position < len(output):
        start = output.find("{", position)
        if start == -1:
            break
        try:
            value, position = decoder.raw_decode(output, start)
        except json.JSONDecodeError:
            position = start + 1
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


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
    assert "truncated" in response.json()["flags"]


@pytest.mark.asyncio
async def test_empty_body_with_subject_is_triaged_and_flagged() -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/triage", json={"subject": "Invoice question", "body": ""}
        )

    assert response.status_code == 200
    assert "empty_body" in response.json()["flags"]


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
        response = await client.get("/")

    logged_events = parse_json_log_events(capsys.readouterr().err)
    request_event = next(
        event for event in logged_events if event.get("event") == "http_request_complete"
    )

    assert request_event["request_id"] == response.headers["X-Request-ID"]
    assert request_event["method"] == "GET"
    assert request_event["route"] == "/"
    assert request_event["status_code"] == 200


@pytest.mark.asyncio
async def test_successful_health_probe_is_not_logged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert not parse_json_log_events(capsys.readouterr().err)


@pytest.mark.asyncio
async def test_request_id_is_present_on_server_error_log_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    app = create_app(
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="test-key"),
        fake_client(),
    )

    async def fail() -> None:
        raise RuntimeError("do not include exception text in logs")

    app.add_api_route("/test-error", fail, methods=["GET"])
    request_id = "68f54ab3-6ddd-4a56-8de8-1cd939f5cfe2"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/test-error", headers={"X-Request-ID": request_id})

    assert response.status_code == 500
    events = parse_json_log_events(capsys.readouterr().err)
    error_event = next(event for event in events if event.get("event") == "http_request_failed")
    assert error_event["request_id"] == request_id
    assert "do not include exception text" not in str(events)
