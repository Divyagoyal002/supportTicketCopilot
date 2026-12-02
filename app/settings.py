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

    model_backend: Literal[
        "local", "openai_compatible", "openrouter", "azure_openai"
    ] = "azure_openai"
    model_base_url: str = "https://openrouter.ai/api/v1"
    model_name: str = Field(
        default="openrouter/free",
        validation_alias=AliasChoices(
            "AZURE_CHAT_DEPLOYMENT", "MODEL_NAME", "model_name"
        ),
    )
    model_fallback_models: str = ""
    model_api_key: SecretStr | None = None
    azure_openai_endpoint: str = ""
    azure_openai_api_key: SecretStr | None = None
    azure_embedding_endpoint: str = ""
    azure_embedding_api_key: SecretStr | None = None
    embedding_deployment: str = Field(
        default="",
        validation_alias=AliasChoices(
            "EMBEDDING_DEPLOYMENT", "AZURE_EMBEDDING_DEPLOYMENT", "embedding_deployment"
        ),
    )
    azure_judge_deployment: str = Field(
        default="",
        validation_alias=AliasChoices(
            "AZURE_JUDGE_DEPLOYMENT", "azure_judge_deployment"
        ),
    )
    retrieval_backend: Literal["auto", "lexical", "azure_vector", "hybrid_rrf"] = "auto"
    embedding_batch_size: int = Field(default=64, ge=1, le=256)
    model_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    request_deadline_seconds: float = Field(default=45.0, gt=0, le=300)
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
        return bool(
            self.embedding_endpoint
            and secret
            and secret.get_secret_value().strip()
            and self.embedding_deployment.strip()
        )

    @property
    def configuration_issues(self) -> tuple[str, ...]:
        """Return missing setting names without exposing configuration values."""
        missing: list[str] = []
        if self.model_backend == "local":
            missing.append("MODEL_BACKEND=azure_openai (local keyword triage is disabled)")
        if self.model_backend in ("azure_openai", "local"):
            if not self.azure_openai_endpoint.strip():
                missing.append("AZURE_OPENAI_ENDPOINT")
            if (
                not self.azure_openai_api_key
                or not self.azure_openai_api_key.get_secret_value().strip()
            ):
                missing.append("AZURE_OPENAI_API_KEY")
            if self.model_name.strip() in ("", "openrouter/free", "your-deployment-name"):
                missing.append("AZURE_CHAT_DEPLOYMENT")
        if self.model_backend in ("azure_openai", "local") or self.retrieval_backend in (
            "azure_vector",
            "hybrid_rrf",
        ):
            if not self.embedding_endpoint.strip():
                missing.append("AZURE_EMBEDDING_ENDPOINT or AZURE_OPENAI_ENDPOINT")
            if not self.embedding_api_key or not self.embedding_api_key.get_secret_value().strip():
                missing.append("AZURE_EMBEDDING_API_KEY or AZURE_OPENAI_API_KEY")
            if not self.embedding_deployment.strip():
                missing.append("AZURE_EMBEDDING_DEPLOYMENT")
        return tuple(missing)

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
