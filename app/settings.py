"""Environment-backed application settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    model_backend: Literal["local", "openai_compatible", "openrouter", "azure_openai"] = "local"
    model_base_url: str = "https://openrouter.ai/api/v1"
    model_name: str = "openrouter/free"
    model_fallback_models: str = ""
    model_api_key: SecretStr | None = None
    azure_openai_endpoint: str = ""
    azure_openai_api_key: SecretStr | None = None
    model_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    model_max_concurrency: int = Field(default=8, ge=1, le=100)
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    retrieval_confidence_threshold: float = Field(default=0.12, ge=0, le=1)
    cache_ttl_seconds: int = Field(default=300, ge=0, le=86_400)
    cache_max_entries: int = Field(default=512, ge=1, le=10_000)
    cost_per_million_input_tokens_usd: float = Field(default=0.0, ge=0)
    cost_per_million_output_tokens_usd: float = Field(default=0.0, ge=0)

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
    def fallback_model_ids(self) -> tuple[str, ...]:
        """Return a clean, de-duplicated fallback list from the comma-separated setting."""
        return tuple(
            dict.fromkeys(
                model.strip()
                for model in self.model_fallback_models.split(",")
                if model.strip() and model.strip() != self.model_name
            )
        )
