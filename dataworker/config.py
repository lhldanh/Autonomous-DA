from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql+psycopg://dataworker:dataworker@localhost:5432/dataworker"
    )
    llm_provider: str = "ollama"
    demo_mode: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
