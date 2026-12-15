"""Chat model factory. Provider packages are imported lazily (optional `llm` extra)."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from dataworker.config import Settings
from dataworker.llm.errors import LLMConfigError
from dataworker.llm.retry import RetryPolicy
from dataworker.llm.usage import InMemoryUsageRecorder, UsageRecorder
from dataworker.llm.wrapper import ManagedChatModel

PROVIDERS = ("hosted", "ollama")


def _missing_extra(package: str) -> LLMConfigError:
    return LLMConfigError(
        f"{package} is not installed; install the optional extra: uv sync --extra llm"
    )


def build_hosted(settings: Settings) -> tuple[BaseChatModel, str]:
    """OpenAI-compatible endpoint (OpenRouter, Groq, Gemini's OpenAI-compatible API, ...)."""
    missing = [
        name
        for name, value in (
            ("LLM_BASE_URL", settings.llm_base_url),
            ("LLM_MODEL", settings.llm_model),
            ("LLM_API_KEY", settings.llm_api_key),
        )
        if not value
    ]
    if missing:
        raise LLMConfigError(f"hosted provider needs {', '.join(missing)}")
    assert settings.llm_api_key is not None and settings.llm_model is not None
    try:
        from langchain_openai import ChatOpenAI  # pyright: ignore[reportMissingImports]
    except ImportError as err:
        raise _missing_extra("langchain-openai") from err
    model = ChatOpenAI(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_s,
        max_retries=0,  # retries are owned by ManagedChatModel
    )
    return model, settings.llm_model


def build_ollama(settings: Settings) -> tuple[BaseChatModel, str]:
    if not settings.llm_model:
        raise LLMConfigError("ollama provider needs LLM_MODEL")
    try:
        from langchain_ollama import ChatOllama  # pyright: ignore[reportMissingImports]
    except ImportError as err:
        raise _missing_extra("langchain-ollama") from err
    model = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )
    return model, settings.llm_model


def get_chat_model(
    settings: Settings,
    *,
    recorder: UsageRecorder | None = None,
    run_id: str = "unattributed",
    caller: str = "unlabeled",
) -> ManagedChatModel:
    """Build the provider model chosen by `settings.llm_provider`, wrapped with retry + usage."""
    provider = settings.llm_provider.lower()
    if provider == "hosted":
        inner, name = build_hosted(settings)
    elif provider == "ollama":
        inner, name = build_ollama(settings)
    else:
        raise LLMConfigError(f"unknown LLM_PROVIDER {provider!r}; expected one of {PROVIDERS}")
    return ManagedChatModel(
        inner=inner,
        recorder=recorder if recorder is not None else InMemoryUsageRecorder(),
        model_name=name,
        run_id=run_id,
        caller=caller,
        policy=RetryPolicy(
            max_attempts=settings.llm_max_attempts,
            base_delay_s=settings.llm_backoff_base_s,
            max_delay_s=settings.llm_backoff_max_s,
        ),
    )
