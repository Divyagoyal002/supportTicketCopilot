"""FastAPI application entry point."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from app.logging_config import configure_logging, request_id_context
from app.models import AzureOpenAIClient, LocalModelClient, ModelClient, OpenAICompatibleClient
from app.retrieval import HybridRetriever, load_markdown_chunks
from app.schemas import ReplyResponse, TicketRequest, TriageResponse
from app.service import SupportService
from app.settings import Settings

logger = logging.getLogger(__name__)
KB_DIR = Path(__file__).resolve().parent.parent / "kb"


def make_model_client(settings: Settings) -> ModelClient:
    if settings.model_backend == "azure_openai":
        return AzureOpenAIClient(settings)
    if settings.model_backend in ("openai_compatible", "openrouter"):
        return OpenAICompatibleClient(settings)
    return LocalModelClient()


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "")
        request_id = (
            incoming_id if re.fullmatch(r"[0-9a-fA-F-]{36}", incoming_id) else str(uuid.uuid4())
        )
        token = request_id_context.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request_complete",
                extra={
                    "event": "request_complete",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            return response
        except Exception:
            logger.exception("request_failed", extra={"event": "request_failed"})
            raise
        finally:
            request_id_context.reset(token)


def create_app(
    settings: Settings | None = None,
    model_client: ModelClient | None = None,
    kb_dir: Path = KB_DIR,
) -> FastAPI:
    configure_logging()
    app_settings = settings or Settings()
    chunks = load_markdown_chunks(kb_dir)
    retriever = HybridRetriever(chunks)
    client = model_client or make_model_client(app_settings)
    service = SupportService(client, retriever, app_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("service_started", extra={"event": "service_started"})
        yield
        logger.info("service_stopped", extra={"event": "service_stopped"})

    app = FastAPI(
        title="Support Ticket Copilot",
        version="0.1.0",
        description="Ticket triage and help-centre-grounded reply drafting.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestIdMiddleware)
    app.state.support_service = service
    app.state.retriever = retriever
    app.state.settings = app_settings

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/triage", response_model=TriageResponse)
    async def triage(ticket: TicketRequest) -> TriageResponse:
        return await service.triage(ticket)

    @app.post("/reply", response_model=ReplyResponse)
    async def reply(ticket: TicketRequest) -> ReplyResponse:
        return await service.reply(ticket)

    return app


app = create_app()
