from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql+psycopg://dataworker:dataworker@localhost:5433/dataworker"
    )
    llm_base_url: str | None = None  # empty: api.openai.com; else an OpenAI-compatible endpoint
    llm_model: str | None = None
    llm_api_key: SecretStr | None = None
    llm_temperature: float | None = None  # None = provider default (some models reject 0)
    llm_timeout_s: float = 60.0
    llm_max_attempts: int = Field(default=5, ge=1)
    llm_backoff_base_s: float = 1.0
    llm_backoff_max_s: float = 30.0
    demo_mode: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
