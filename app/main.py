"""FastAPI application entry point."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import FileResponse, JSONResponse, Response

from app.embeddings import AzureOpenAIEmbeddingClient, EmbeddingClient, EmbeddingError
from app.logging_config import configure_logging, request_id_context
from app.models import AzureOpenAIClient, ModelClient, OpenAICompatibleClient
from app.retrieval import (
    Chunk,
    HybridRetriever,
    ReciprocalRankFusionRetriever,
    Retriever,
    VectorRetriever,
    load_markdown_chunks,
)
from app.schemas import ReplyResponse, TicketRequest, TriageResponse
from app.service import SupportService
from app.settings import Settings

logger = logging.getLogger(__name__)
KB_DIR = Path(__file__).resolve().parent.parent / "kb"
UI_FILE = Path(__file__).resolve().parent / "templates" / "index.html"


def make_model_client(settings: Settings) -> ModelClient:
    if settings.model_backend == "azure_openai":
        return AzureOpenAIClient(settings)
    if settings.model_backend in ("openai_compatible", "openrouter"):
        return OpenAICompatibleClient(settings)
    raise ValueError("No configured LLM client for the selected backend")


def make_retriever(
    settings: Settings,
    chunks: list[Chunk],
    embedding_client: EmbeddingClient | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> Retriever:
    lexical = HybridRetriever(chunks)
    backend = settings.retrieval_backend
    if backend == "auto":
        backend = (
            "hybrid_rrf"
            if settings.model_backend == "azure_openai"
            else "lexical"
        )
    if backend == "lexical":
        return lexical

    client = embedding_client or AzureOpenAIEmbeddingClient(settings, semaphore=semaphore)
    vector = VectorRetriever(chunks, client)
    if backend == "hybrid_rrf":
        return ReciprocalRankFusionRetriever(lexical, vector)
    return vector


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "")
        is_uuid = re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            incoming_id,
        )
        request_id = incoming_id if is_uuid else str(uuid.uuid4())
        token = request_id_context.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            route = request.scope.get("route")
            route_path = getattr(route, "path", "unmatched")
            is_successful_health_probe = (
                request.method == "GET"
                and route_path == "/health"
                and 200 <= response.status_code < 400
            )
            if not is_successful_health_probe:
                logger.log(
                    logging.ERROR if response.status_code >= 500 else logging.INFO,
                    "http_request_complete",
                    extra={
                        "event": "http_request_complete",
                        "method": request.method,
                        "route": route_path,
                        "status_code": response.status_code,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    },
                )
            return response
        except Exception as exc:
            # Provider exception text can contain ticket content, so log only its type.
            route = request.scope.get("route")
            logger.error(
                "http_request_failed",
                extra={
                    "event": "http_request_failed",
                    "method": request.method,
                    "route": getattr(route, "path", "unmatched"),
                    "status_code": 500,
                    "error_type": type(exc).__name__,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            response = Response(
                content='{"detail":"Internal Server Error"}',
                status_code=500,
                media_type="application/json",
                headers={"X-Request-ID": request_id},
            )
            return response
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
    model_semaphore = asyncio.Semaphore(app_settings.model_max_concurrency)
    retriever = make_retriever(app_settings, chunks, semaphore=model_semaphore)
    client = model_client or make_model_client(app_settings)
    service = SupportService(client, retriever, app_settings, semaphore=model_semaphore)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if app_settings.configuration_issues:
            logger.error(
                "runtime_configuration_incomplete",
                extra={
                    "event": "runtime_configuration_incomplete",
                    "missing_settings": list(app_settings.configuration_issues),
                },
            )
        logger.info(
            "service_started",
            extra={
                "event": "service_started",
                "retrieval_backend": type(retriever).__name__,
            },
        )
        if not app_settings.configuration_issues:
            try:
                await retriever.initialize()
                index_tokens = getattr(retriever, "index_embedding_tokens", 0)
                if index_tokens:
                    logger.info(
                        "embedding_index_ready",
                        extra={
                            "event": "embedding_index_ready",
                            "embedding_tokens": index_tokens,
                        },
                    )
            except EmbeddingError:
                logger.warning(
                    "embedding_index_unavailable",
                    extra={"event": "embedding_index_unavailable"},
                )
        else:
            logger.warning(
                "embedding_index_unavailable",
                extra={"event": "embedding_index_unavailable"},
            )
        yield
        logger.info("service_stopped", extra={"event": "service_stopped"})

    app = FastAPI(
        title="Support Ticket Copilot",
        version="0.1.0",
        description="Ticket triage and help-centre-grounded reply drafting.",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        oversized_body = any(
            error.get("type") == "string_too_long"
            and tuple(error.get("loc", ())) == ("body", "body")
            for error in exc.errors()
        )
        if oversized_body:
            return JSONResponse({"detail": "Request body exceeds the hard size limit"}, 413)
        return JSONResponse({"detail": "Request validation failed"}, 422)

    app.add_middleware(RequestIdMiddleware)
    app.state.support_service = service
    app.state.retriever = retriever
    app.state.settings = app_settings
    app.state.model_semaphore = model_semaphore

    @app.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        return FileResponse(UI_FILE, media_type="text/html")

    @app.get("/health")
    async def health() -> dict[str, object]:
        missing = list(app_settings.configuration_issues)
        return {
            "status": "degraded" if missing else "ok",
            "model_backend": app_settings.model_backend,
            "missing_configuration": missing,
        }

    @app.post("/triage", response_model=TriageResponse)
    async def triage(ticket: TicketRequest) -> TriageResponse:
        return await service.triage(ticket)

    @app.post("/reply", response_model=ReplyResponse)
    async def reply(ticket: TicketRequest) -> ReplyResponse:
        return await service.reply(ticket)

    return app


app = create_app()
