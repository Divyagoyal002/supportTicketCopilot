"""Environment-backed application settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    model_backend: Literal["local", "openai_compatible"] = "local"
    model_base_url: str = "https://api.openai.com/v1"
    model_name: str = "gpt-4.1-mini"
    model_api_key: SecretStr | None = None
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
        if self.model_backend == "openai_compatible" and self.model_api_key is None:
            raise ValueError("MODEL_API_KEY is required when MODEL_BACKEND=openai_compatible")
        return self
