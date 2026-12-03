import pytest
from pydantic import ValidationError

from app.settings import Settings


def test_remote_backend_requires_nonempty_api_key() -> None:
    with pytest.raises(ValidationError, match="MODEL_API_KEY is required"):
        Settings(_env_file=None, model_backend="openai_compatible", model_api_key="  ")


def test_openrouter_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="MODEL_API_KEY is required"):
        Settings(_env_file=None, model_backend="openrouter")


def test_keyword_local_backend_is_not_a_runtime_option() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, model_backend="local")


def test_azure_configuration_issues_are_reported_without_blocking_startup() -> None:
    settings = Settings(_env_file=None, model_backend="azure_openai")

    assert "AZURE_OPENAI_API_KEY" in settings.configuration_issues
    assert "AZURE_OPENAI_ENDPOINT" in settings.configuration_issues
    assert "AZURE_CHAT_DEPLOYMENT" in settings.configuration_issues
    assert "AZURE_EMBEDDING_DEPLOYMENT" in settings.configuration_issues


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


def test_configured_compatible_backend_requires_key_but_can_be_injected_in_tests() -> None:
    settings = Settings(
        _env_file=None,
        model_backend="openai_compatible",
        model_api_key="test-key",
    )

    assert settings.model_api_key is not None


def test_azure_vector_backend_reports_missing_embedding_credentials() -> None:
    settings = Settings(
        _env_file=None,
        model_backend="openai_compatible",
        model_api_key="test-key",
        retrieval_backend="azure_vector",
    )

    assert "AZURE_EMBEDDING_DEPLOYMENT" in settings.configuration_issues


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
