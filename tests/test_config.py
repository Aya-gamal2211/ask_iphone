"""Tests for settings loading and validation."""

from __future__ import annotations

import os

import pytest

from ask_iphone.config import ConfigError, Settings, get_settings

REQUIRED = {
    "OPENAI_API_KEY": "sk-test",
    "QDRANT_API_KEY": "qd-test",
    "QDRANT_URL": "https://example.cloud.qdrant.io:6333",
}
OPTIONAL_TOUCHED = (
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "CHUNK_MAX_TOKENS",
    "QDRANT_COLLECTION",
)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Run each test with no real .env file and a clean settings cache."""
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in (*REQUIRED, *OPTIONAL_TOUCHED):
        # setenv first so monkeypatch restores the original value afterwards,
        # including variables that export_tracing_env() writes to os.environ.
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _set_required(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in REQUIRED.items():
        monkeypatch.setenv(name, value)


def test_loads_required_values_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required(monkeypatch)
    settings = get_settings()
    assert settings.qdrant_url == "https://example.cloud.qdrant.io:6333"
    assert settings.qdrant_collection == "iphone-user-guide"
    assert settings.openai_api_key.get_secret_value() == "sk-test"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.chat_model == "gpt-4.1-mini-2025-04-14"
    assert settings.rewrite_model == "gpt-4.1-mini-2025-04-14"
    assert settings.embedding_dim == 1536
    assert settings.rerank_model == "ms-marco-MiniLM-L-12-v2"
    assert settings.rerank_max_tokens == 256
    assert settings.min_rerank_score == 0.5
    assert settings.embedding_batch_size == 100
    assert settings.chat_max_tokens == 500
    assert settings.answer_max_tokens == 1000


def test_answer_model_gets_its_own_token_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from ask_iphone.graph import make_chat_model

    _set_required(monkeypatch)
    settings = get_settings()
    assert make_chat_model(settings).max_tokens == settings.chat_max_tokens
    answerer = make_chat_model(settings, max_tokens=settings.answer_max_tokens)
    assert answerer.max_tokens == settings.answer_max_tokens


def test_missing_keys_raise_config_error_naming_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "https://example.cloud.qdrant.io:6333")
    with pytest.raises(ConfigError) as exc_info:
        get_settings()
    message = str(exc_info.value)
    assert "OPENAI_API_KEY" in message
    assert "QDRANT_API_KEY" in message


def test_secrets_are_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required(monkeypatch)
    shown = repr(get_settings())
    assert "sk-test" not in shown
    assert "qd-test" not in shown


def test_invalid_number_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required(monkeypatch)
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "0")
    with pytest.raises(ConfigError, match="CHUNK_MAX_TOKENS"):
        get_settings()


@pytest.mark.parametrize(
    ("tracing", "key", "expected"),
    [("true", "ls-test", "true"), ("true", None, "false"), ("false", "ls-test", "false")],
)
def test_tracing_only_enabled_with_a_key(
    monkeypatch: pytest.MonkeyPatch, tracing: str, key: str | None, expected: str
) -> None:
    _set_required(monkeypatch)
    monkeypatch.setenv("LANGSMITH_TRACING", tracing)
    if key:
        monkeypatch.setenv("LANGSMITH_API_KEY", key)
    Settings().export_tracing_env()  # type: ignore[call-arg]
    assert os.environ["LANGSMITH_TRACING"] == expected


def test_tracing_exports_project_and_endpoint_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_required(monkeypatch)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    Settings().export_tracing_env()  # type: ignore[call-arg]
    assert "LANGSMITH_API_KEY" not in os.environ and "LANGSMITH_ENDPOINT" in os.environ
    monkeypatch.delenv("LANGSMITH_ENDPOINT")  # only the user's own value was there

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test")
    monkeypatch.setenv("LANGSMITH_PROJECT", "demo")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    Settings().export_tracing_env()  # type: ignore[call-arg]
    assert os.environ["LANGSMITH_PROJECT"] == "demo"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"
