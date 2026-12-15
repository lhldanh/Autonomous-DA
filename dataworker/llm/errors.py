"""Typed errors for the LLM layer."""


class LLMError(Exception):
    """Base class for LLM layer errors."""


class LLMConfigError(LLMError):
    """Provider misconfigured or its optional dependency is missing."""


class LLMRetryExhausted(LLMError):
    """A transient failure persisted through every allowed attempt."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"LLM call failed after {attempts} attempts: {last_error!r}")
        self.attempts = attempts
        self.last_error = last_error
