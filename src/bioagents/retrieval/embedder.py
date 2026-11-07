"""Text embedders: the Embedder interface, the OpenAI implementation and a deterministic fake for tests."""
from __future__ import annotations

import hashlib
import logging
import math
import random
import time
from collections.abc import Callable
from typing import Any, Protocol

import openai

from bioagents.config import EMBEDDING_DIM, Settings, load_settings
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.retry import RetryPolicy, retry_wait

logger = logging.getLogger(__name__)

# 429 error codes that mean the account is out of credit, not rate-limited: retrying cannot help.
_QUOTA_CODES = {"insufficient_quota", "credit_balance_exhausted"}


class Embedder(Protocol):
    """Turns texts into vectors of a fixed length `dim`."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in input order, each of length `dim`."""
        ...


class QueryEmbedder(Protocol):
    """An `Embedder` that also has a separate *query* path, as bge-style retrieval models need (18.12).

    Deliberately a second protocol rather than an optional member of `Embedder`: a Protocol has no optional
    members, so declaring `embed_query` on `Embedder` would mean `OpenAIEmbedder` and `FakeEmbedder` (both
    symmetric, both with no query path) stopped satisfying the interface every call site is typed against.
    Callers therefore ask for the query path and fall back to `embed` when the embedder has none.
    """

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in input order, each of length `dim` (the document path)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Return one vector for a search query, with whatever instruction prefix the model expects."""
        ...


def _check_texts(texts: list[str]) -> None:
    """Reject an empty list, non-string items and empty (or whitespace-only) strings."""
    if not isinstance(texts, list) or not texts:
        raise ValueError("texts must be a non-empty list")
    for i, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"texts[{i}] must be a non-empty string")


def _retry_after(exc: openai.APIStatusError) -> float | None:
    """Read a numeric retry-after header (seconds); ignore missing or non-numeric values."""
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _translate_error(exc: Exception) -> LLMError | None:
    """Map an OpenAI SDK exception to our error types (most specific first); None if it is not one."""
    msg = str(exc)
    # APITimeoutError subclasses APIConnectionError, so it must be checked first.
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        return LLMTimeoutError(msg)
    if isinstance(exc, (openai.APIConnectionError, ConnectionError)):
        return LLMConnectionError(msg)
    if isinstance(exc, openai.RateLimitError) and (
        getattr(exc, "code", None) in _QUOTA_CODES or getattr(exc, "type", None) in _QUOTA_CODES
    ):
        # Out of credit is a 429 too, but waiting never fixes it: fail now, with fixed text (no provider message).
        return LLMAuthError("OpenAI credits are exhausted (insufficient_quota); add credit before retrying")
    if isinstance(exc, openai.RateLimitError):
        return LLMRateLimitError(msg, retry_after_s=_retry_after(exc))
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        # Fixed text: the provider's message can echo part of the API key.
        return LLMAuthError("OpenAI authentication failed")
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return LLMServerError(msg, retry_after_s=_retry_after(exc))
        return LLMBadRequestError(msg)  # 400, 404, 422 and other 4xx: the request itself is the problem
    if isinstance(exc, openai.APIError):
        return LLMError(msg)
    return None


class OpenAIEmbedder:
    """Embeds texts with OpenAI (text-embedding-3-large shortened to `dim`), with timeout and backoff retries."""

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
        model: str = "text-embedding-3-large",
        dim: int = EMBEDDING_DIM,
        batch_size: int = 64,
        timeout_s: float = 60.0,
        retry: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        if dim < 1 or batch_size < 1 or not timeout_s > 0:
            raise ValueError("dim and batch_size must be >= 1 and timeout_s must be > 0")
        self.dim = dim
        self._model = model
        self._batch_size = batch_size
        self._timeout_s = timeout_s
        self._retry = retry
        self._sleep = sleep
        self._rng = rng
        self._client = client if client is not None else self._build_client(api_key)

    @staticmethod
    def _build_client(api_key: str | None) -> Any:
        """Create the SDK client with SDK retries off (we own retries so waits do not multiply)."""
        key = api_key
        if key is None:
            secret = load_settings().openai_api_key
            key = secret.get_secret_value() if secret is not None else None
        if not key:
            raise LLMAuthError("no OpenAI API key configured (set OPENAI_API_KEY in .env)")
        return openai.OpenAI(api_key=key, max_retries=0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed `texts` in batches; each batch is retried on timeouts, 429 and 5xx, never on 400/401."""
        _check_texts(texts)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch_with_retry(texts[start : start + self._batch_size]))
        return vectors

    def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        """Call the API for one batch, sleeping with exponential backoff between retryable failures."""
        attempt = 1
        while True:
            try:
                return self._embed_batch(batch)
            except RetryableLLMError as exc:
                if attempt >= self._retry.max_attempts:
                    raise
                delay = retry_wait(self._retry, attempt, self._rng(), exc.retry_after_s)
                if delay is None:  # the server asked for longer than policy.max_delay_s: give up, do not wait
                    logger.warning(
                        "embedding call failed (%s); server asked for %.0fs, longer than the %.0fs limit; not retrying",
                        type(exc).__name__, exc.retry_after_s, self._retry.max_delay_s,
                    )
                    raise
                logger.warning(
                    "embedding call failed (%s); retry %d/%d in %.2fs",
                    type(exc).__name__, attempt, self._retry.max_attempts - 1, delay,
                )
                self._sleep(delay)
                attempt += 1

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """One API call; SDK errors become LLMError subclasses and the response shape is checked."""
        try:
            response = self._client.embeddings.create(
                model=self._model,
                input=batch,
                dimensions=self.dim,
                encoding_format="float",
                timeout=self._timeout_s,
            )
        except Exception as exc:
            translated = _translate_error(exc)
            if translated is None:
                raise
            logger.warning("embedding API call failed: %s", type(translated).__name__)
            # Auth errors are raised without the original attached: its text may contain part of the key.
            if isinstance(translated, LLMAuthError):
                raise translated from None
            raise translated from exc
        return self._parse(response, expected=len(batch))

    def _parse(self, response: Any, expected: int) -> list[list[float]]:
        """Return vectors in input order; a wrong count or length is an error, never silently accepted."""
        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(expected)):
            raise LLMServerError(f"embedding response has {len(items)} items, expected {expected}")
        vectors = [[float(x) for x in item.embedding] for item in items]
        for vector in vectors:
            if len(vector) != self.dim:
                raise LLMBadRequestError(f"embedding has {len(vector)} dimensions, expected {self.dim}")
        return vectors


def make_embedder(settings: Settings | None = None) -> Embedder:
    """Build the embedder `Settings.embedder` selects: `local` (bge-large-en-v1.5, the default) or `openai`.

    The single place that choice is made, so no call site can quietly go back to hard-coding a provider. The
    local embedder loads its model here, which takes seconds and needs the warmed HuggingFace cache: a missing
    model must fail at start-up, not inside an agent run.
    """
    settings = load_settings() if settings is None else settings
    choice = settings.embedder
    if choice == "local":
        # Imported inside the function on purpose: the local embedder's backend pulls in torch (slow, ~1 GB of
        # imports) and most code that imports this module never embeds anything. It also keeps the import
        # one-directional -- local_embedder imports _check_texts from here.
        from bioagents.retrieval.local_embedder import LocalEmbedder

        logger.info("using the local embedder (%d dims)", settings.embedding_dim)
        return LocalEmbedder(dim=settings.embedding_dim)
    if choice == "openai":
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        logger.info("using the OpenAI embedder %s (%d dims)", settings.embedding_model, settings.embedding_dim)
        return OpenAIEmbedder(api_key=key, model=settings.embedding_model, dim=settings.embedding_dim)
    raise ValueError(f"unknown embedder setting {choice!r}: use 'local' or 'openai'")


class FakeEmbedder:
    """Deterministic embedder for tests: same text gives the same unit vector, no network."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one pseudo-random unit vector per text, seeded by a hash of the text."""
        _check_texts(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")
        rng = random.Random(seed)
        values = [rng.gauss(0.0, 1.0) for _ in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in values))
        if norm == 0.0:  # only possible for dim == 1 with a zero draw
            return [1.0] + [0.0] * (self.dim - 1)
        return [v / norm for v in values]
