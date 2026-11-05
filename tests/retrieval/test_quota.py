"""OpenAIEmbedder on an exhausted account: a quota 429 fails at once, an ordinary 429 is still retried.

The SDK exceptions are REAL `openai.RateLimitError` objects built offline (the same construction as
test_embedder.py), with the error body's `code` / `type` set the way OpenAI reports an empty balance. The provider
text deliberately contains a planted key, which must never reach our message, cause chain or logs.
No network, no real key, no real sleeping.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from bioagents.llm.errors import LLMAuthError, LLMRateLimitError, RetryableLLMError
from bioagents.llm.retry import RetryPolicy
from bioagents.retrieval.embedder import OpenAIEmbedder

_REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
PLANTED_KEY = "sk-proj-PLANTEDQUOTAKEY0123456789abcdef"
PROVIDER_TEXT = f"You exceeded your current quota, please check your plan and billing details. key={PLANTED_KEY}"


def rate_limit_error(*, code: str | None, type_: str | None, message: str = PROVIDER_TEXT,
                     headers: dict[str, str] | None = None) -> openai.RateLimitError:
    body = {"message": message, "type": type_, "code": code, "param": None}
    response = httpx2.Response(429, headers=headers or {}, json={"error": body}, request=_REQUEST)
    return openai.RateLimitError(message, response=response, body=body)


class FakeEmbeddings:
    def __init__(self, script: list[Any], dim: int) -> None:
        self.script = list(script)
        self.dim = dim
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0) if self.script else None
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0] + [0.0] * (self.dim - 1))
                                     for i in range(len(kwargs["input"]))])


class FakeClient:
    def __init__(self, script: list[Any], dim: int = 4) -> None:
        self.embeddings = FakeEmbeddings(script, dim)


def make(script: list[Any], *, attempts: int = 4) -> tuple[OpenAIEmbedder, FakeClient, list[float]]:
    client = FakeClient(script)
    sleeps: list[float] = []
    embedder = OpenAIEmbedder(client=client, dim=4, sleep=sleeps.append, rng=lambda: 0.5,
                              retry=RetryPolicy(max_attempts=attempts))
    return embedder, client, sleeps


QUOTA_CASES = {
    "code_insufficient_quota": dict(code="insufficient_quota", type_="insufficient_quota"),
    "type_only_insufficient_quota": dict(code=None, type_="insufficient_quota"),
    "code_only_insufficient_quota": dict(code="insufficient_quota", type_="requests"),
    "credit_balance_exhausted": dict(code="credit_balance_exhausted", type_="invalid_request_error"),
    "credit_balance_exhausted_as_type": dict(code=None, type_="credit_balance_exhausted"),
}


@pytest.fixture(params=sorted(QUOTA_CASES))
def quota_error(request: pytest.FixtureRequest) -> openai.RateLimitError:
    return rate_limit_error(**QUOTA_CASES[request.param])


def test_the_planted_error_really_carries_the_quota_code(quota_error):
    """Guard on the fixture itself: the SDK object exposes the body's code/type the way the embedder reads them."""
    assert isinstance(quota_error, openai.RateLimitError) and quota_error.status_code == 429
    assert {quota_error.code, quota_error.type} & {"insufficient_quota", "credit_balance_exhausted"}


def test_a_quota_429_makes_exactly_one_call_and_never_sleeps(quota_error):
    embedder, client, sleeps = make([quota_error, quota_error, quota_error])
    with pytest.raises(LLMAuthError):
        embedder.embed(["a text"])
    assert len(client.embeddings.calls) == 1
    assert sleeps == []


def test_a_quota_429_is_an_auth_error_not_a_retryable_rate_limit(quota_error):
    embedder, _, _ = make([quota_error])
    with pytest.raises(LLMAuthError) as info:
        embedder.embed(["a text"])
    assert not isinstance(info.value, (LLMRateLimitError, RetryableLLMError))


def test_the_quota_message_says_credits_are_exhausted_and_carries_no_provider_text(quota_error):
    embedder, _, _ = make([quota_error])
    with pytest.raises(LLMAuthError) as info:
        embedder.embed(["a text"])
    message = str(info.value)
    assert "credits are exhausted" in message
    assert PLANTED_KEY not in message and "sk-" not in message
    assert "You exceeded your current quota" not in message and "billing" not in message


def test_the_quota_error_has_no_cause_and_suppresses_the_sdk_context(quota_error):
    embedder, _, _ = make([quota_error])
    with pytest.raises(LLMAuthError) as info:
        embedder.embed(["a text"])
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True  # `raise ... from None`: the SDK text is not chained in


def test_the_planted_key_never_reaches_the_logs(quota_error, caplog):
    caplog.set_level(logging.DEBUG)
    embedder, _, _ = make([quota_error])
    with pytest.raises(LLMAuthError):
        embedder.embed(["a text"])
    assert PLANTED_KEY not in caplog.text and "You exceeded" not in caplog.text


def test_a_quota_429_in_a_later_batch_stops_at_once(quota_error):
    client = FakeClient([None, quota_error, None])
    sleeps: list[float] = []
    embedder = OpenAIEmbedder(client=client, dim=4, batch_size=1, sleep=sleeps.append, rng=lambda: 0.5)
    with pytest.raises(LLMAuthError):
        embedder.embed(["one", "two", "three"])
    assert len(client.embeddings.calls) == 2 and sleeps == []


def test_a_quota_429_ignores_a_retry_after_header():
    error = rate_limit_error(code="insufficient_quota", type_="insufficient_quota", headers={"retry-after": "1"})
    embedder, client, sleeps = make([error, None])
    with pytest.raises(LLMAuthError):
        embedder.embed(["a text"])
    assert len(client.embeddings.calls) == 1 and sleeps == []


# --------------------------------------------------------------------------- ordinary 429s are unchanged


@pytest.mark.parametrize(
    "code,type_",
    [("rate_limit_exceeded", "requests"), (None, None), ("rate_limit_exceeded", "tokens"), ("quota", "insufficient")],
)
def test_an_ordinary_429_is_still_retried_with_backoff_and_then_succeeds(code, type_):
    error = rate_limit_error(code=code, type_=type_, message="Rate limit reached for requests")
    embedder, client, sleeps = make([error, error, None])
    vectors = embedder.embed(["a text"])
    assert len(vectors) == 1 and len(vectors[0]) == 4
    assert len(client.embeddings.calls) == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] > 0  # exponential backoff


def test_an_ordinary_429_that_never_clears_raises_rate_limit_after_max_attempts():
    error = rate_limit_error(code="rate_limit_exceeded", type_="requests", message="Rate limit reached")
    embedder, client, sleeps = make([error] * 5, attempts=3)
    with pytest.raises(LLMRateLimitError) as info:
        embedder.embed(["a text"])
    assert isinstance(info.value, RetryableLLMError)
    assert len(client.embeddings.calls) == 3 and len(sleeps) == 2
    assert "credits are exhausted" not in str(info.value)
