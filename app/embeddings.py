"""Embedding provider interface and Azure OpenAI adapter."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.retries import retry_delay
from app.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: list[list[float]]
    input_tokens: int = 0


class EmbeddingError(RuntimeError):
    """A safe-to-handle failure from an embedding provider."""


class EmbeddingClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch: ...


class AzureOpenAIEmbeddingClient:
    """Create Azure OpenAI embeddings through its v1 REST endpoint."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._semaphore = semaphore or asyncio.Semaphore(settings.model_max_concurrency)

    def _request_url(self) -> str:
        endpoint = self._settings.embedding_endpoint.rstrip("/")
        if ".services.ai.azure.com" in endpoint:
            return f"{endpoint}/models/embeddings?api-version=2024-05-01-preview"
        if endpoint.endswith("/openai/v1"):
            return f"{endpoint}/embeddings"
        return f"{endpoint}/openai/v1/embeddings"

    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        if not texts:
            return EmbeddingBatch(vectors=[])
        if any(not text.strip() for text in texts):
            raise EmbeddingError("Embedding input cannot contain empty text")

        secret = self._settings.embedding_api_key
        if secret is None:
            raise EmbeddingError("Azure embedding API key is not configured")

        all_vectors: list[list[float]] = []
        input_tokens = 0
        batch_size = self._settings.embedding_batch_size
        try:
            async with asyncio.timeout(self._settings.request_deadline_seconds):
                for offset in range(0, len(texts), batch_size):
                    batch = list(texts[offset : offset + batch_size])
                    for attempt in range(3):
                        try:
                            async with self._semaphore, httpx.AsyncClient(
                                timeout=self._settings.model_timeout_seconds,
                                transport=self._transport,
                            ) as client:
                                response = await client.post(
                                    self._request_url(),
                                    headers={
                                        "api-key": secret.get_secret_value(),
                                        "Content-Type": "application/json",
                                    },
                                    json={
                                        "input": batch,
                                        "model": self._settings.embedding_deployment,
                                    },
                                )
                            if response.status_code == 429 or response.status_code >= 500:
                                if attempt == 2:
                                    raise EmbeddingError(
                                        f"Azure embeddings returned HTTP {response.status_code}"
                                    )
                                delay = retry_delay(
                                    attempt, response.headers.get("Retry-After")
                                )
                                logger.warning(
                                    "embedding_provider_retry",
                                    extra={
                                        "event": "embedding_provider_retry",
                                        "attempt": attempt + 1,
                                        "status_code": response.status_code,
                                    },
                                )
                                await asyncio.sleep(delay)
                                continue
                            response.raise_for_status()
                            payload = response.json()
                            data = payload["data"]
                            if not isinstance(data, list) or len(data) != len(batch):
                                raise EmbeddingError(
                                    "Azure returned an incomplete embedding batch"
                                )
                            ordered = sorted(data, key=lambda item: int(item["index"]))
                            vectors = [
                                [float(value) for value in item["embedding"]]
                                for item in ordered
                            ]
                            if not vectors or any(not vector for vector in vectors):
                                raise EmbeddingError("Azure returned an empty embedding vector")
                            dimensions = len(vectors[0])
                            if any(len(vector) != dimensions for vector in vectors):
                                raise EmbeddingError(
                                    "Azure returned vectors with inconsistent dimensions"
                                )
                            all_vectors.extend(vectors)
                            usage = payload.get("usage", {})
                            input_tokens += int(usage.get("prompt_tokens", 0))
                            break
                        except httpx.TimeoutException as exc:
                            if attempt == 2:
                                raise EmbeddingError(
                                    "Azure embedding request timed out"
                                ) from exc
                            logger.warning(
                                "embedding_provider_retry",
                                extra={"event": "embedding_provider_retry", "attempt": attempt + 1},
                            )
                            await asyncio.sleep(retry_delay(attempt, None))
                        except httpx.RequestError as exc:
                            raise EmbeddingError("Could not reach Azure embeddings") from exc
                        except httpx.HTTPStatusError as exc:
                            logger.warning(
                                "embedding_provider_http_error",
                                extra={"event": "embedding_provider_http_error"},
                            )
                            raise EmbeddingError(
                                f"Azure embeddings returned HTTP {exc.response.status_code}"
                            ) from exc
                        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
                            raise EmbeddingError(
                                "Azure returned an invalid embedding response"
                            ) from exc
                    else:
                        raise EmbeddingError("Azure embedding retry attempts exhausted")
        except TimeoutError as exc:
            raise EmbeddingError("Azure embedding request deadline exceeded") from exc

        return EmbeddingBatch(vectors=all_vectors, input_tokens=input_tokens)
