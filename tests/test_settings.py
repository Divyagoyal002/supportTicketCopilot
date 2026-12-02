import pytest
from pydantic import ValidationError

from app.settings import Settings


def test_remote_backend_requires_nonempty_api_key() -> None:
    with pytest.raises(ValidationError, match="MODEL_API_KEY is required"):
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="  ")


def test_openrouter_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="MODEL_API_KEY is required"):
        Settings(_env_file=None, model_backend="openrouter")


def test_azure_openai_requires_endpoint_and_azure_key() -> None:
    with pytest.raises(ValidationError, match="AZURE_OPENAI_API_KEY is required"):
        Settings(
            _env_file=None,
            model_backend="azure_openai",
            azure_openai_endpoint="https://example.azure.com",
        )
    with pytest.raises(ValidationError, match="AZURE_OPENAI_ENDPOINT is required"):
        Settings(
            _env_file=None,
            model_backend="azure_openai",
            azure_openai_api_key="test-key",
        )
    with pytest.raises(
        ValidationError, match="MODEL_NAME must be your Azure model deployment name"
    ):
        Settings(
            _env_file=None,
            model_backend="azure_openai",
            azure_openai_endpoint="https://example.azure.com",
            azure_openai_api_key="test-key",
        )


def test_openrouter_fallback_chain_is_deduplicated_and_free_only() -> None:
    settings = Settings(
        _env_file=None,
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
            _env_file=None,
            model_backend="openrouter",
            model_api_key="test-key",
            model_fallback_models="openai/gpt-4o",
        )


def test_local_backend_does_not_require_api_key() -> None:
    settings = Settings(_env_file=None, model_backend="local")

    assert settings.model_api_key is None


def test_azure_vector_backend_requires_embedding_credentials() -> None:
    with pytest.raises(ValidationError, match="requires an embedding endpoint and API key"):
        Settings(_env_file=None, model_backend="local", retrieval_backend="azure_vector")


def test_azure_embedding_settings_can_reuse_chat_resource_credentials() -> None:
    settings = Settings(
        _env_file=None,
        model_backend="azure_openai",
        model_name="gpt-4.1-mini",
        retrieval_backend="azure_vector",
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="test-key",
        embedding_deployment="text-embedding-3-small",
    )

    assert settings.embedding_endpoint == "https://example.openai.azure.com"
    assert settings.embedding_api_key is not None
    assert settings.embedding_api_key.get_secret_value() == "test-key"


def test_azure_default_reference_rates_are_used_when_rates_are_zero() -> None:
    settings = Settings(
        _env_file=None,
        model_backend="azure_openai",
        model_name="gpt-4.1-mini",
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="test-key",
        embedding_deployment="text-embedding-3-small",
    )

    assert settings.effective_cost_per_million_input_tokens_usd == 0.40
    assert settings.effective_cost_per_million_output_tokens_usd == 1.60
    assert settings.effective_cost_per_million_embedding_tokens_usd == 0.02
