"""Provider-neutral LLM errors (contract section 4). A refusal is NOT an error; see LLMResponse.stop_reason."""
from __future__ import annotations


class LLMError(Exception):
    """Base class for every error raised by an LLM client."""


class RetryableLLMError(LLMError):
    """A transient failure that is safe to retry; may carry the server's requested wait."""

    retry_after_s: float | None = None

    def __init__(self, message: str = "", *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LLMTimeoutError(RetryableLLMError):
    """The call exceeded its timeout."""


class LLMRateLimitError(RetryableLLMError):
    """The provider rate-limited the call (HTTP 429)."""


class LLMServerError(RetryableLLMError):
    """The provider failed on its side (HTTP 5xx)."""


class LLMConnectionError(RetryableLLMError):
    """The network failed before a response arrived."""


class LLMBadRequestError(LLMError):
    """The request was rejected as invalid (HTTP 4xx other than auth/rate limit); never retried."""


class LLMAuthError(LLMError):
    """The credentials were missing, invalid or not permitted; never retried."""
