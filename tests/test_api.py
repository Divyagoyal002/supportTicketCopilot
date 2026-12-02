import httpx
import pytest

from app.main import create_app
from app.models import LocalModelClient
from app.settings import Settings


@pytest.mark.asyncio
async def test_http_endpoint_rejects_body_over_20000_characters() -> None:
    app = create_app(Settings(model_backend="local"), LocalModelClient())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/triage", json={"subject": "large", "body": "x" * 20_001})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_request_id_header_is_returned_and_invalid_value_is_replaced() -> None:
    app = create_app(Settings(model_backend="local"), LocalModelClient())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health", headers={"X-Request-ID": "person@example.com"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "person@example.com"
    assert len(response.headers["X-Request-ID"]) == 36
