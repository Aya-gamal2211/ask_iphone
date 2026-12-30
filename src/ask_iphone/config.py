"""Application settings, loaded once from environment variables.

Every tunable value lives here, so the rest of the code has no magic strings or
numbers. Secrets come from the environment only: from ``docker run --env-file``
in the container, or from a local ``.env`` file during development.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when required settings are missing or invalid."""


class Settings(BaseSettings):
    """Runtime configuration for the ingestion script and the chatbot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Secrets (required) ---
    openai_api_key: SecretStr
    qdrant_api_key: SecretStr

    # --- Vector store (Qdrant Cloud) ---
    qdrant_url: str  # the cluster endpoint, e.g. https://xxxx.<region>.cloud.qdrant.io:6333
    qdrant_collection: str = "iphone-user-guide"
    qdrant_timeout_seconds: int = Field(default=10, gt=0)

    # --- Models ---
    # Provisional default; the final snapshot is chosen from the evaluation run.
    chat_model: str = "gpt-4.1-mini-2025-04-14"
    # Model for the question rewrite only (the answer uses chat_model). Same model by
    # default: in tests gpt-5.4-nano and gpt-4o-mini were no faster for this short call.
    rewrite_model: str = "gpt-4.1-mini-2025-04-14"
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Output cap for the rewrite step, whose JSON is short; keeps it fast.
    chat_max_tokens: int = Field(default=500, gt=0)
    # Output cap for the answer step. Its JSON holds evidence, the answer and the
    # cited labels, so a step-by-step answer needs more room than 500 tokens.
    answer_max_tokens: int = Field(default=1000, gt=0)
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=1536, gt=0)
    embedding_batch_size: int = Field(default=100, gt=0)

    # --- Chunking (ingestion only) ---
    chunk_max_tokens: int = Field(default=600, gt=0)
    chunk_overlap_tokens: int = Field(default=80, ge=0)
    intro_merge_max_tokens: int = Field(default=60, ge=0)

    # --- Retrieval ---
    # Chunks per search query. With the question + 2 rephrasings this gives
    # about 10 distinct candidates to rerank; in the probe the right chunk was
    # always in the top 3 by vector score, and reranking time grows with each one.
    retrieval_top_k: int = Field(default=5, gt=0)
    query_expansions: int = Field(default=2, ge=0)
    rerank_enabled: bool = True
    # FlashRank cross-encoder, run locally on the CPU. Chosen with the retrieval
    # probe: MiniLM-L-12 scored the right chunk 0.91+ on all 10 answerable
    # questions in about 0.9 s per 8 chunks; TinyBERT-L-2 was 6x faster but
    # scored one right chunk 0.11, which would have declined a real question.
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    # Longest input the reranker reads (question + passage). 256 instead of the
    # model's 512 makes it about 3x faster; most chunks fit, and the opening of
    # a chunk (breadcrumb + first paragraphs) is what decides relevance.
    rerank_max_tokens: int = Field(default=256, gt=0, le=512)
    # Decline without calling the model when the best chunk scores below this.
    # Probe: answerable questions scored 0.91 to 1.00, unrelated ones 0.00 to 0.08.
    # Near-topic questions (Android apps: 0.83) pass and are judged by the LLM.
    min_rerank_score: float = Field(default=0.5, ge=0.0, le=1.0)
    # The same gate when reranking is off or failed, on cosine similarity.
    min_vector_score: float = Field(default=0.3, ge=-1.0, le=1.0)
    # Where the model files live; the Docker build downloads them here, so the
    # container never downloads at startup.
    rerank_model_dir: str = "models"
    rerank_top_n: int = Field(default=4, gt=0)
    max_retrieval_retries: int = Field(default=1, ge=0)

    # --- Conversation ---
    memory_window_turns: int = Field(default=6, gt=0)
    max_question_chars: int = Field(default=2000, gt=0)

    # --- Reliability ---
    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # --- Observability ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "ask-iphone"
    # Only for LangSmith accounts outside the US region,
    # e.g. https://eu.api.smith.langchain.com
    langsmith_endpoint: str | None = None

    def export_tracing_env(self) -> None:
        """Expose LangSmith settings to the LangChain runtime.

        LangChain reads tracing settings from ``os.environ``. In Docker,
        ``--env-file`` already sets them; when running locally from a ``.env``
        file, pydantic loads them into this object only, so copy them across.
        """
        enabled = self.langsmith_tracing and self.langsmith_api_key is not None
        os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
        if enabled and self.langsmith_api_key is not None:
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key.get_secret_value()
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
            if self.langsmith_endpoint:
                os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once.

    Raises:
        ConfigError: if a required variable is missing or a value is invalid.
            The message names the variables, never their values.
    """
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        problems = ", ".join(
            f"{str(err['loc'][0]).upper()} ({err['msg'].lower()})" for err in exc.errors()
        )
        raise ConfigError(
            f"Invalid configuration: {problems}. "
            "Copy .env.example to .env and fill in the required values."
        ) from None
