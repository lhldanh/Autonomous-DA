"""Chat model factory (OpenAI). langchain-openai is imported lazily (optional `llm` extra)."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from dataworker.config import Settings
from dataworker.llm.errors import LLMConfigError
from dataworker.llm.queue import LlmCallQueue
from dataworker.llm.retry import RetryPolicy
from dataworker.llm.usage import InMemoryUsageRecorder, UsageRecorder
from dataworker.llm.wrapper import ManagedChatModel


def _missing_extra(package: str) -> LLMConfigError:
    return LLMConfigError(
        f"{package} is not installed; install the optional extra: uv sync --extra llm"
    )


def build_openai(settings: Settings) -> tuple[BaseChatModel, str]:
    """ChatOpenAI; LLM_BASE_URL optionally points at an OpenAI-compatible endpoint."""
    missing = [
        name
        for name, value in (
            ("LLM_MODEL", settings.llm_model),
            ("LLM_API_KEY", settings.llm_api_key),
        )
        if not value
    ]
    if missing:
        raise LLMConfigError(f"OpenAI needs {', '.join(missing)}")
    assert settings.llm_api_key is not None and settings.llm_model is not None
    try:
        from langchain_openai import ChatOpenAI  # pyright: ignore[reportMissingImports]
    except ImportError as err:
        raise _missing_extra("langchain-openai") from err
    model = ChatOpenAI(
        base_url=settings.llm_base_url or None,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,  # None: provider default, not sent
        timeout=settings.llm_timeout_s,
        max_retries=0,  # retries are owned by ManagedChatModel
    )
    return model, settings.llm_model


def get_chat_model(
    settings: Settings,
    *,
    recorder: UsageRecorder | None = None,
    run_id: str = "unattributed",
    caller: str = "unlabeled",
    queue: LlmCallQueue | None = None,
) -> ManagedChatModel:
    """Build the OpenAI chat model wrapped with retry + usage accounting.

    ``queue`` (default off) routes every attempt through a shared :class:`LlmCallQueue`.
    """
    inner, name = build_openai(settings)
    return ManagedChatModel(
        inner=inner,
        recorder=recorder if recorder is not None else InMemoryUsageRecorder(),
        model_name=name,
        run_id=run_id,
        caller=caller,
        queue=queue,
        policy=RetryPolicy(
            max_attempts=settings.llm_max_attempts,
            base_delay_s=settings.llm_backoff_base_s,
            max_delay_s=settings.llm_backoff_max_s,
        ),
    )
