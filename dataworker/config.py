from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql+psycopg://dataworker:dataworker@localhost:5433/dataworker"
    )
    llm_base_url: str | None = None  # empty: api.openai.com; else an OpenAI-compatible endpoint
    llm_model: str | None = None
    # Model tiers (OpenAI model ids). Unset: the caller uses LLM_MODEL, so nothing changes.
    llm_model_orchestrator: str | None = None
    llm_model_verifier: str | None = None
    llm_model_investigator: str | None = None
    llm_model_planner: str | None = None
    llm_model_synthesizer: str | None = None  # unset: the orchestrator tier, then LLM_MODEL
    # JSON `{"model": [usd_per_1m_input, usd_per_1m_output]}`; overrides the built-in price table.
    llm_prices: str | None = None
    llm_api_key: SecretStr | None = None
    llm_temperature: float | None = None  # None = provider default (some models reject 0)
    llm_timeout_s: float = 60.0
    llm_max_attempts: int = Field(default=5, ge=1)
    llm_backoff_base_s: float = 1.0
    llm_backoff_max_s: float = 30.0
    # Process-wide LLM call queue (only used when get_chat_model(..., queue=...) is given one).
    llm_max_concurrency: int = Field(default=4, ge=1)
    llm_requests_per_minute: float | None = Field(default=None, gt=0)  # None: unlimited
    llm_tokens_per_minute: float | None = Field(default=None, gt=0)
    llm_queue_max_wait_s: float = Field(default=120.0, gt=0)
    demo_mode: bool = False
    # Hybrid retrieval (PIPELINE_RETRIEVAL_MODE=hybrid). The key falls back to LLM_API_KEY.
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: SecretStr | None = None
    embedding_base_url: str | None = None
    embedding_dim: int = Field(default=1536, ge=1)
    embedding_batch_size: int = Field(default=96, ge=1)
    vector_store: Literal["memory", "pgvector"] = "memory"


@lru_cache
def get_settings() -> Settings:
    return Settings()
