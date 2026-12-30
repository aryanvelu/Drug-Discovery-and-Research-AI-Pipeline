"""`_SharedEmbedder` serialises every call that reaches the model, the tokenizer included (T21 finding 4).

One embedder object is shared by every run in the API process. Its three `embed*` methods were locked;
`count_tokens` was not, and `count_tokens` is exactly how the model's tokenizer is reached
(`retrieval/local_embedder.py:114` calls `self._model.tokenizer(...)`). So two request threads -- one
embedding, one asking the chunker to size a document -- could be inside the same model object at once,
with the lock protecting only one of them.

What these tests assert, and the direction each asserts it in:

* the tokenizer is never entered twice at once, and never while an embedding call is running (the fix);
* the lock is **not** over-wide: plain attributes (`dim`, `max_tokens`, `query_prefix`) are still
  forwarded untouched rather than wrapped, a missing attribute still raises `AttributeError` so
  `hasattr(embedder, "embed_query")` keeps telling the truth, and every concurrent caller still gets the
  right answer back rather than a serialised-but-wrong one.

No dimension literal: the fake's dimension comes from `bioagents.config.EMBEDDING_DIM`
(`tests/test_embedding_dim_not_hardcoded.py` fails any test file that spells one out).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from bioagents.api.runner import _EMBED_METHODS, _SharedEmbedder
from bioagents.config import EMBEDDING_DIM

THREADS = 8
CALLS_PER_THREAD = 6
#: How long one call stays inside the fake model. Long enough to yield the GIL (so an unlocked method
#: really does get entered twice), short enough that the whole file stays well under a second.
IN_MODEL_SECONDS = 0.004


class RecordingEmbedder:
    """A stand-in embedder whose `count_tokens` and `embed*` all enter one shared "model".

    `max_concurrent` is the most callers seen inside that model at once. It is 1 if and only if every
    entry point is serialised against every other, which is what one lock covering all of them means.
    `overlaps` names the pairs that were seen together, so a failure says *which* methods raced.
    """

    def __init__(self) -> None:
        self.dim = EMBEDDING_DIM
        self.max_tokens = 512
        self.query_prefix = "Represent this sentence for searching relevant passages: "
        self._guard = threading.Lock()  # protects the bookkeeping below, not the "model"
        self._inside: list[str] = []
        self.max_concurrent = 0
        self.overlaps: set[frozenset[str]] = set()
        self.calls: list[str] = []

    def _enter(self, who: str) -> None:
        with self._guard:
            self._inside.append(who)
            self.calls.append(who)
            if len(self._inside) > self.max_concurrent:
                self.max_concurrent = len(self._inside)
            if len(self._inside) > 1:
                self.overlaps.add(frozenset(self._inside))

    def _leave(self, who: str) -> None:
        with self._guard:
            self._inside.remove(who)

    def _in_model(self, who: str, result: Any) -> Any:
        """Stay inside the model long enough that an *unserialised* second caller really arrives.

        The sleep is what makes the test able to fail: it yields the GIL, so without the lock a second
        thread enters while this one is still in. A busy loop would not reliably hand the GIL over, and
        the test would pass whether or not the lock covered this method.
        """
        self._enter(who)
        try:
            time.sleep(IN_MODEL_SECONDS)
            return result
        finally:
            self._leave(who)

    # ------------------------------------------------------------------ the embedder's surface

    def count_tokens(self, text: str) -> int:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        return self._in_model("count_tokens", len(text.split()))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._in_model("embed_documents", [[0.1] * self.dim for _ in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._in_model("embed_query", [0.2] * self.dim)


def run_concurrently(jobs: list[Any]) -> list[Any]:
    """Run every callable at once on its own thread and return the results in order."""
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return [future.result(timeout=30) for future in [pool.submit(job) for job in jobs]]


# --------------------------------------------------------------------------- the fix


def test_count_tokens_is_in_the_locked_set() -> None:
    """The tokenizer entry point is named alongside the embedding methods, not left out of them."""
    assert "count_tokens" in _EMBED_METHODS
    assert {"embed", "embed_query", "embed_documents"} <= _EMBED_METHODS


def test_concurrent_tokenizer_calls_never_overlap() -> None:
    """Eight threads hammering `count_tokens` are never inside the tokenizer at the same time."""
    inner = RecordingEmbedder()
    shared = _SharedEmbedder(inner)

    def worker() -> list[int]:
        return [shared.count_tokens("APOE is expressed in astrocytes") for _ in range(CALLS_PER_THREAD)]

    results = run_concurrently([worker] * THREADS)

    assert inner.max_concurrent == 1, f"tokenizer entered concurrently: {sorted(map(sorted, inner.overlaps))}"
    assert len(inner.calls) == THREADS * CALLS_PER_THREAD
    # Accepted twin for the serialisation: every caller still gets the tokenizer's real answer, so the
    # lock made the calls orderly rather than wrong.
    assert results == [[5] * CALLS_PER_THREAD] * THREADS


def test_tokenizer_does_not_run_while_an_embedding_call_does() -> None:
    """One lock, not two: `count_tokens` and `embed_query` are serialised against *each other*.

    This is the failure the finding describes. Two separate locks would let the pair overlap while each
    method on its own never overlapped itself, so asserting only the single-method case would pass on a
    broken fix.
    """
    inner = RecordingEmbedder()
    shared = _SharedEmbedder(inner)

    jobs: list[Any] = []
    for _ in range(THREADS // 2):
        jobs.append(lambda: shared.count_tokens("tau aggregation in the entorhinal cortex"))
        jobs.append(lambda: shared.embed_query("tau aggregation in the entorhinal cortex"))
    run_concurrently(jobs)

    assert inner.max_concurrent == 1, f"model entered concurrently by {sorted(map(sorted, inner.overlaps))}"
    assert not inner.overlaps
    assert {"count_tokens", "embed_query"} <= set(inner.calls)  # both paths really ran


def test_embed_documents_and_count_tokens_are_serialised() -> None:
    """The chunker's sizing call and a storage embed are the real-world pair, and they share the lock."""
    inner = RecordingEmbedder()
    shared = _SharedEmbedder(inner)

    run_concurrently([
        lambda: shared.embed_documents(["one passage", "another passage"]),
        lambda: shared.count_tokens("one passage"),
        lambda: shared.embed(["a third passage"]),
        lambda: shared.count_tokens("another passage"),
    ])

    assert inner.max_concurrent == 1
    assert not inner.overlaps


# --------------------------------------------- accepted twins: the lock is not over-wide


def test_plain_attributes_are_forwarded_untouched() -> None:
    """Data, not calls: `dim`, `max_tokens` and `query_prefix` come back as themselves, not as closures."""
    inner = RecordingEmbedder()
    shared = _SharedEmbedder(inner)

    assert shared.dim == inner.dim
    assert shared.max_tokens == inner.max_tokens
    assert shared.query_prefix == inner.query_prefix
    assert not callable(shared.dim)
    assert inner.max_concurrent == 0  # reading a value never entered the model at all


def test_a_missing_attribute_still_raises_attribute_error() -> None:
    """`hasattr(embedder, "embed_query")` must keep telling the truth: retrieval branches on it."""
    shared = _SharedEmbedder(RecordingEmbedder())

    assert hasattr(shared, "embed_query")
    assert hasattr(shared, "count_tokens")
    assert not hasattr(shared, "embed_images")
    with pytest.raises(AttributeError):
        shared.no_such_method  # noqa: B018 - the access is the assertion


def test_an_embedder_without_count_tokens_is_still_usable() -> None:
    """Locking a name the embedder does not have must not invent it (the OpenAI embedder has none).

    The accepted twin for "`count_tokens` is now locked": an embedder that never had the method still
    reports that it does not have it, and its embedding calls keep working.
    """

    class NoTokenizer:
        dim = EMBEDDING_DIM

        def embed_query(self, text: str) -> list[float]:
            return [0.3] * self.dim

    shared = _SharedEmbedder(NoTokenizer())

    assert not hasattr(shared, "count_tokens")
    assert len(shared.embed_query("APOE")) == EMBEDDING_DIM


def test_the_tokenizers_own_errors_still_reach_the_caller() -> None:
    """Serialising a call does not swallow what it raises, and does not leave the lock held."""
    inner = RecordingEmbedder()
    shared = _SharedEmbedder(inner)

    with pytest.raises(ValueError, match="text must be a string"):
        shared.count_tokens(None)  # type: ignore[arg-type]

    # The lock was released on the way out: a later call still works, and from another thread too.
    assert shared.count_tokens("APOE TREM2") == 2
    assert run_concurrently([lambda: shared.count_tokens("APOE TREM2")] * 4) == [2, 2, 2, 2]
    assert inner.max_concurrent == 1
