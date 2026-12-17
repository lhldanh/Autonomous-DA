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


class CostBudgetExceeded(LLMError):
    """The dollar budget (run or one investigator's share) is used up; the call was not sent."""

    def __init__(self, spent_usd: float, limit_usd: float, *, scope: str = "run") -> None:
        super().__init__(
            f"cost budget exhausted ({scope}): ${spent_usd:.4f} spent of ${limit_usd:.4f}"
        )
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        self.scope = scope
