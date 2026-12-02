import pytest
from pydantic import ValidationError

from app.settings import Settings


def test_remote_backend_requires_nonempty_api_key() -> None:
    with pytest.raises(ValidationError, match="MODEL_API_KEY is required"):
        Settings(model_backend="openai_compatible", model_api_key="  ")


def test_openrouter_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="MODEL_API_KEY is required"):
        Settings(model_backend="openrouter")


def test_openrouter_fallback_chain_is_deduplicated_and_free_only() -> None:
    settings = Settings(
        model_backend="openrouter",
        model_api_key="test-key",
        model_fallback_models=(
            "google/gemma-4-26b-a4b-it:free, liquid/lfm-3-1.7b:free, "
            "google/gemma-4-26b-a4b-it:free"
        ),
    )

    assert settings.fallback_model_ids == (
        "google/gemma-4-26b-a4b-it:free",
        "liquid/lfm-3-1.7b:free",
    )
    with pytest.raises(ValidationError, match="must be openrouter/free or end in :free"):
        Settings(
            model_backend="openrouter",
            model_api_key="test-key",
            model_fallback_models="openai/gpt-4o",
        )


def test_local_backend_does_not_require_api_key() -> None:
    settings = Settings(model_backend="local")

    assert settings.model_api_key is None
