"""Environment-backed application settings."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    model_backend: Literal["local", "openai_compatible", "openrouter", "azure_openai"] = "local"
    model_base_url: str = "https://openrouter.ai/api/v1"
    model_name: str = "openrouter/free"
    model_fallback_models: str = ""
    model_api_key: SecretStr | None = None
    azure_openai_endpoint: str = ""
    azure_openai_api_key: SecretStr | None = None
    azure_embedding_endpoint: str = ""
    azure_embedding_api_key: SecretStr | None = None
    embedding_deployment: str = Field(
        default="text-embedding-3-small",
        validation_alias=AliasChoices(
            "EMBEDDING_DEPLOYMENT", "AZURE_EMBEDDING_DEPLOYMENT", "embedding_deployment"
        ),
    )
    retrieval_backend: Literal["auto", "lexical", "azure_vector", "hybrid_rrf"] = "auto"
    embedding_batch_size: int = Field(default=64, ge=1, le=256)
    model_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    model_max_concurrency: int = Field(default=8, ge=1, le=100)
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    retrieval_confidence_threshold: float = Field(default=0.12, ge=0, le=1)
    cache_ttl_seconds: int = Field(default=300, ge=0, le=86_400)
    cache_max_entries: int = Field(default=512, ge=1, le=10_000)
    cost_per_million_input_tokens_usd: float = Field(default=0.0, ge=0)
    cost_per_million_output_tokens_usd: float = Field(default=0.0, ge=0)
    cost_per_million_embedding_tokens_usd: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def require_key_for_remote_backend(self) -> Settings:
        if self.model_backend in ("openai_compatible", "openrouter") and (
            self.model_api_key is None or not self.model_api_key.get_secret_value().strip()
        ):
            raise ValueError(f"MODEL_API_KEY is required when MODEL_BACKEND={self.model_backend}")
        if self.model_backend == "azure_openai" and (
            self.azure_openai_api_key is None
            or not self.azure_openai_api_key.get_secret_value().strip()
        ):
            raise ValueError("AZURE_OPENAI_API_KEY is required when MODEL_BACKEND=azure_openai")
        if self.model_backend == "azure_openai" and not self.azure_openai_endpoint.strip():
            raise ValueError("AZURE_OPENAI_ENDPOINT is required when MODEL_BACKEND=azure_openai")
        if self.model_backend == "azure_openai" and self.model_name in (
            "",
            "openrouter/free",
            "your-deployment-name",
        ):
            raise ValueError("MODEL_NAME must be your Azure model deployment name")
        embedding_secret = self.embedding_api_key
        has_embedding_key = bool(
            embedding_secret and embedding_secret.get_secret_value().strip()
        )
        if self.retrieval_backend in ("azure_vector", "hybrid_rrf") and not (
            self.embedding_endpoint and has_embedding_key
        ):
            raise ValueError(
                "Azure vector retrieval requires an embedding endpoint and API key"
            )
        if self.retrieval_backend in ("azure_vector", "hybrid_rrf") and not (
            self.embedding_deployment.strip()
        ):
            raise ValueError("EMBEDDING_DEPLOYMENT must be your Azure embedding deployment name")
        if self.model_backend == "openrouter":
            model_ids = [self.model_name, *self.fallback_model_ids]
            has_paid_fallback = any(
                model != "openrouter/free" and not model.endswith(":free")
                for model in model_ids
            )
            if has_paid_fallback:
                raise ValueError("OpenRouter model IDs must be openrouter/free or end in :free")
        return self

    @property
    def embedding_endpoint(self) -> str:
        return self.azure_embedding_endpoint.strip() or self.azure_openai_endpoint.strip()

    @property
    def embedding_api_key(self) -> SecretStr | None:
        separate_secret = self.azure_embedding_api_key
        if separate_secret and separate_secret.get_secret_value().strip():
            return separate_secret
        return self.azure_openai_api_key

    @property
    def azure_embeddings_available(self) -> bool:
        secret = self.embedding_api_key
        return bool(self.embedding_endpoint and secret and secret.get_secret_value().strip())

    @property
    def effective_cost_per_million_input_tokens_usd(self) -> float:
        if self.cost_per_million_input_tokens_usd > 0:
            return self.cost_per_million_input_tokens_usd
        if self.model_backend == "azure_openai" and self.model_name.lower().startswith(
            "gpt-4.1-mini"
        ):
            return 0.40
        return 0.0

    @property
    def effective_cost_per_million_output_tokens_usd(self) -> float:
        if self.cost_per_million_output_tokens_usd > 0:
            return self.cost_per_million_output_tokens_usd
        if self.model_backend == "azure_openai" and self.model_name.lower().startswith(
            "gpt-4.1-mini"
        ):
            return 1.60
        return 0.0

    @property
    def effective_cost_per_million_embedding_tokens_usd(self) -> float:
        if self.cost_per_million_embedding_tokens_usd > 0:
            return self.cost_per_million_embedding_tokens_usd
        if self.embedding_deployment.lower().startswith("text-embedding-3-small"):
            return 0.02
        return 0.0

    @property
    def fallback_model_ids(self) -> tuple[str, ...]:
        """Return a clean, de-duplicated fallback list from the comma-separated setting."""
        return tuple(
            dict.fromkeys(
                model.strip()
                for model in self.model_fallback_models.split(",")
                if model.strip() and model.strip() != self.model_name
            )
        )
