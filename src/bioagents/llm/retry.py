"""Retry wrapper with exponential backoff and jitter (contract section 4, project rule 3)."""
from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from bioagents.llm.errors import RetryableLLMError
from bioagents.llm.types import LLMClient, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    """How many attempts to make and how long to wait between them."""

    max_attempts: int = 4  # total attempts, including the first
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    jitter: float = 0.2

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")


def compute_delay(
    policy: RetryPolicy, retry_number: int, rng_value: float, retry_after_s: float | None = None
) -> float:
    """Seconds to wait before retry `retry_number` (1-based): capped exponential, jittered, at least retry_after_s."""
    delay = min(policy.max_delay_s, policy.base_delay_s * 2 ** (retry_number - 1))
    delay *= 1 + policy.jitter * (2 * rng_value - 1)
    if _usable(retry_after_s):
        delay = max(delay, retry_after_s)
    return delay


def _usable(retry_after_s: float | None) -> bool:
    """True for a finite, non-negative server-requested wait."""
    return retry_after_s is not None and math.isfinite(retry_after_s) and retry_after_s >= 0


def retry_wait(
    policy: RetryPolicy, retry_number: int, rng_value: float, retry_after_s: float | None = None
) -> float | None:
    """Seconds to wait before a retry, or None if the server asks for longer than policy.max_delay_s (give up)."""
    if _usable(retry_after_s) and retry_after_s > policy.max_delay_s:
        return None
    return compute_delay(policy, retry_number, rng_value, retry_after_s)


class RetryingClient:
    """Wraps an LLMClient and retries RetryableLLMError with backoff; other errors pass straight through."""

    def __init__(
        self,
        inner: LLMClient,
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        on_retry: Callable[[int, RetryableLLMError, float], None] | None = None,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self._rng = rng
        self._on_retry = on_retry

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Call the inner client, retrying transient failures up to policy.max_attempts attempts in total."""
        attempt = 1
        while True:
            try:
                return self._inner.complete(request)
            except RetryableLLMError as exc:
                if attempt >= self._policy.max_attempts:
                    raise
                delay = retry_wait(self._policy, attempt, self._rng(), exc.retry_after_s)
                if delay is None:
                    logger.warning(
                        "LLM call failed (%s); server asked for %.0fs, longer than the %.0fs limit; not retrying",
                        type(exc).__name__, exc.retry_after_s, self._policy.max_delay_s,
                    )
                    raise
                logger.warning(
                    "LLM call failed (%s); retry %d/%d in %.2fs",
                    type(exc).__name__, attempt, self._policy.max_attempts - 1, delay,
                )
                if self._on_retry is not None:
                    self._on_retry(attempt, exc, delay)
                self._sleep(delay)
                attempt += 1
