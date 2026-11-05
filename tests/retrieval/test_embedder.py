"""Embedders: FakeEmbedder and OpenAIEmbedder (with an injected fake client; no network, no key).

SDK exceptions are REAL `openai` exception objects built offline (openai 3.x, httpx2 requests/responses), so
the mapping onto `bioagents.llm.errors` is tested against the genuine class hierarchy.
"""
from __future__ import annotations

import logging
import math
import time
import traceback
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from bioagents.config import EMBEDDING_DIM, Settings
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
from bioagents.llm.retry import RetryPolicy, compute_delay
from bioagents.retrieval import embedder as embedder_module
from bioagents.retrieval.embedder import FakeEmbedder, OpenAIEmbedder

_REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
SECRET = "sk-proj-SECRETKEYTEXT0123456789abcdef"


# ----------------------------------------------------------------------------------------------- fakes

def make_response(inputs: list[str], dim: int, order: list[int] | None = None) -> SimpleNamespace:
    """A response shaped like the SDK's: `.data` items with `.index` and `.embedding`.

    The vector of a text is [len(text), 0, 0, ...], so tests can tell which text a vector came from.
    """
    items = [SimpleNamespace(index=i, embedding=[float(len(text))] + [0.0] * (dim - 1)) for i, text in enumerate(inputs)]
    if order is not None:
        items = [items[i] for i in order]
    return SimpleNamespace(data=items)


def ok_response(kwargs: dict[str, Any]) -> SimpleNamespace:
    """A scripted item that answers normally (8-dimensional vectors)."""
    return make_response(kwargs["input"], 8)


class FakeEmbeddings:
    """Stands in for `client.embeddings`: records the kwargs of every create() call and plays a script."""

    def __init__(self, script: list[Any], dim: int) -> None:
        self.script = list(script)
        self.dim = dim
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.script:
            return make_response(kwargs["input"], self.dim)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(kwargs)
        return item


class FakeOpenAI:
    def __init__(self, script: list[Any] | None = None, dim: int = 8) -> None:
        self.embeddings = FakeEmbeddings(script or [], dim)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.embeddings.calls


def status_error(status: int, headers: dict[str, str] | None = None, message: str = "provider said no") -> openai.APIStatusError:
    classes: dict[int, type[openai.APIStatusError]] = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        403: openai.PermissionDeniedError,
        404: openai.NotFoundError,
        409: openai.ConflictError,
        422: openai.UnprocessableEntityError,
        429: openai.RateLimitError,
        500: openai.InternalServerError,
    }
    body = {"message": message, "type": "api_error", "code": None, "param": None}
    response = httpx2.Response(status, headers=headers or {}, json={"error": body}, request=_REQUEST)
    return classes.get(status, openai.APIStatusError)(message, response=response, body=body)


def timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=_REQUEST)


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(message="Connection error.", request=_REQUEST)


def make_embedder(
    script: list[Any] | None = None,
    *,
    dim: int = 8,
    sleeps: list[float] | None = None,
    rng: Callable[[], float] = lambda: 0.5,  # 0.5 means "no jitter": the delay is exactly base * 2**(n-1)
    **kwargs: Any,
) -> tuple[OpenAIEmbedder, FakeOpenAI]:
    client = FakeOpenAI(script, dim)
    sink = sleeps if sleeps is not None else []
    embedder = OpenAIEmbedder(client=client, dim=dim, sleep=sink.append, rng=rng, **kwargs)
    return embedder, client


def texts_of(n: int) -> list[str]:
    """n texts of distinct lengths 1..n, so vector[0] == len(text) identifies the text."""
    return ["x" * (i + 1) for i in range(n)]


# =================================================================================== FakeEmbedder

class TestFakeEmbedder:
    def test_default_dimension_is_the_schema_dimension(self) -> None:
        # The number comes from config (1024 since contract 18.12), never from a literal here: the schema
        # column and this default have to move together.
        fake = FakeEmbedder()
        assert fake.dim == EMBEDDING_DIM
        assert len(fake.embed(["TREM2 R47H"])[0]) == EMBEDDING_DIM

    def test_custom_dimension(self) -> None:
        fake = FakeEmbedder(dim=16)
        assert fake.dim == 16
        assert all(len(v) == 16 for v in fake.embed(["a", "b"]))

    @pytest.mark.parametrize("dim", [0, -1, -1536])
    def test_dimension_below_one_is_rejected(self, dim: int) -> None:
        with pytest.raises(ValueError):
            FakeEmbedder(dim=dim)

    def test_vectors_have_unit_length(self) -> None:
        for vec in FakeEmbedder().embed(["tau P301L", "Aβ42", "5′ UTR", "x" * 100_000]):
            assert math.sqrt(sum(x * x for x in vec)) == pytest.approx(1.0, abs=1e-9)

    def test_dimension_one_gives_a_unit_vector_too(self) -> None:
        vec = FakeEmbedder(dim=1).embed(["anything"])[0]
        assert len(vec) == 1 and abs(vec[0]) == pytest.approx(1.0)

    def test_same_text_gives_the_same_vector(self) -> None:
        fake = FakeEmbedder()
        assert fake.embed(["TREM2 R47H"]) == fake.embed(["TREM2 R47H"])

    def test_same_text_gives_the_same_vector_across_instances_and_batches(self) -> None:
        a = FakeEmbedder().embed(["alpha", "beta"])
        b = FakeEmbedder().embed(["beta"])
        assert a[1] == b[0]

    def test_duplicates_in_one_call_get_identical_vectors(self) -> None:
        vecs = FakeEmbedder().embed(["same", "other", "same"])
        assert vecs[0] == vecs[2] and vecs[0] != vecs[1]

    def test_different_texts_give_different_vectors(self) -> None:
        vecs = FakeEmbedder().embed(["TREM2", "MAPT", "APOE", "SNCA", "LRRK2"])
        assert len({tuple(v) for v in vecs}) == 5

    def test_near_identical_texts_still_differ(self) -> None:
        a, b, c, d = FakeEmbedder().embed(["abc", "abc.", "abc ", "Abc"])
        assert len({tuple(a), tuple(b), tuple(c), tuple(d)}) == 4  # no normalisation of the input

    def test_different_texts_are_nearly_orthogonal(self) -> None:
        a, b = FakeEmbedder().embed(["first text", "second text"])
        assert abs(sum(x * y for x, y in zip(a, b, strict=True))) < 0.2

    def test_order_follows_the_input(self) -> None:
        fake = FakeEmbedder()
        forward = fake.embed(["one", "two", "three"])
        backward = fake.embed(["three", "two", "one"])
        assert forward == backward[::-1]

    def test_output_is_plain_lists_of_finite_floats(self) -> None:
        vecs = FakeEmbedder().embed(["x"])
        assert isinstance(vecs, list) and isinstance(vecs[0], list)
        assert all(type(x) is float and math.isfinite(x) for x in vecs[0])

    def test_unicode_and_huge_inputs(self) -> None:
        fake = FakeEmbedder()
        assert len(fake.embed(["α-synuclein → \U0001f9ec", "x" * 1_000_000])) == 2

    def test_one_thousand_texts(self) -> None:
        assert len(FakeEmbedder(dim=8).embed([f"text {i}" for i in range(1000)])) == 1000

    @pytest.mark.parametrize("bad", [[], "just a string", None, ("a", "b"), {"a"}])
    def test_input_must_be_a_non_empty_list(self, bad: Any) -> None:
        with pytest.raises(ValueError):
            FakeEmbedder().embed(bad)

    @pytest.mark.parametrize("bad", [[None], [123], [b"bytes"], ["ok", None], [["nested"]], ["ok", 1.5]])
    def test_items_must_be_strings(self, bad: list[Any]) -> None:
        with pytest.raises(ValueError):
            FakeEmbedder().embed(bad)

    @pytest.mark.parametrize("blank", ["", " ", "\n", "\t  ", "   \r\n  "])
    def test_blank_strings_are_rejected(self, blank: str) -> None:
        with pytest.raises(ValueError):
            FakeEmbedder().embed([blank])
        with pytest.raises(ValueError):
            FakeEmbedder().embed(["fine", blank])

    def test_error_names_the_bad_index(self) -> None:
        with pytest.raises(ValueError, match=r"texts\[2\]"):
            FakeEmbedder().embed(["a", "b", ""])


# ================================================================================ OpenAIEmbedder: calls

class TestOpenAIEmbedderRequest:
    def test_sends_exactly_the_documented_parameters(self) -> None:
        embedder, client = make_embedder(model="text-embedding-3-large", timeout_s=12.5)
        embedder.embed(["TREM2 R47H"])
        assert len(client.calls) == 1
        assert client.calls[0] == {
            "model": "text-embedding-3-large",
            "input": ["TREM2 R47H"],
            "dimensions": 8,
            "encoding_format": "float",
            "timeout": 12.5,
        }

    def test_defaults(self) -> None:
        client = FakeOpenAI(dim=EMBEDDING_DIM)
        embedder = OpenAIEmbedder(client=client)
        embedder.embed(["x"])
        call = client.calls[0]
        assert embedder.dim == EMBEDDING_DIM
        assert call["model"] == "text-embedding-3-large"
        assert call["dimensions"] == EMBEDDING_DIM
        assert call["timeout"] == 60.0
        assert call["encoding_format"] == "float"

    def test_custom_model_and_dimension_are_passed_through(self) -> None:
        embedder, client = make_embedder(dim=32, model="some-other-model")
        embedder.embed(["x"])
        assert client.calls[0]["model"] == "some-other-model"
        assert client.calls[0]["dimensions"] == 32
        assert embedder.dim == 32

    def test_every_call_has_the_timeout(self) -> None:
        embedder, client = make_embedder([timeout_error(), timeout_error()], timeout_s=7.0, batch_size=1)
        embedder.embed(["a", "bb"])
        assert len(client.calls) == 4
        assert all(call["timeout"] == 7.0 for call in client.calls)

    def test_no_other_sdk_parameters_are_sent(self) -> None:
        embedder, client = make_embedder()
        embedder.embed(["x"])
        assert set(client.calls[0]) == {"model", "input", "dimensions", "encoding_format", "timeout"}

    def test_output_is_one_float_vector_per_text(self) -> None:
        embedder, _ = make_embedder()
        out = embedder.embed(texts_of(3))
        assert [v[0] for v in out] == [1.0, 2.0, 3.0]
        assert all(len(v) == 8 and all(type(x) is float for x in v) for v in out)

    def test_integer_components_are_converted_to_floats(self) -> None:
        resp = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1, 2, 3])])
        embedder, _ = make_embedder([resp], dim=3)
        out = embedder.embed(["x"])
        assert out == [[1.0, 2.0, 3.0]] and all(type(x) is float for x in out[0])

    def test_text_is_sent_unchanged_even_when_huge(self) -> None:
        big = "TREM2 " * 200_000  # 1.2 MB
        embedder, client = make_embedder()
        embedder.embed([big])
        assert client.calls[0]["input"] == [big]


class TestOpenAIEmbedderBatching:
    def test_batches_by_batch_size_and_keeps_order(self) -> None:
        embedder, client = make_embedder(batch_size=64)
        out = embedder.embed(texts_of(150))
        assert [len(c["input"]) for c in client.calls] == [64, 64, 22]
        assert [v[0] for v in out] == [float(i + 1) for i in range(150)]

    def test_exact_multiple_of_batch_size(self) -> None:
        embedder, client = make_embedder(batch_size=5)
        embedder.embed(texts_of(10))
        assert [len(c["input"]) for c in client.calls] == [5, 5]

    def test_fewer_texts_than_batch_size_is_one_call(self) -> None:
        embedder, client = make_embedder(batch_size=64)
        embedder.embed(texts_of(3))
        assert len(client.calls) == 1

    def test_batch_size_one(self) -> None:
        embedder, client = make_embedder(batch_size=1)
        out = embedder.embed(texts_of(4))
        assert len(client.calls) == 4 and [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0]

    def test_one_thousand_texts(self) -> None:
        embedder, client = make_embedder(batch_size=64)
        out = embedder.embed(texts_of(1000))
        assert len(client.calls) == 16
        assert [v[0] for v in out] == [float(i + 1) for i in range(1000)]

    def test_batches_are_contiguous_slices_of_the_input(self) -> None:
        texts = texts_of(7)
        embedder, client = make_embedder(batch_size=3)
        embedder.embed(texts)
        assert [c["input"] for c in client.calls] == [texts[0:3], texts[3:6], texts[6:7]]

    def test_results_are_put_back_in_input_order_by_index(self) -> None:
        texts = texts_of(4)
        reversed_response = lambda kwargs: make_response(kwargs["input"], 8, order=[3, 1, 0, 2])  # noqa: E731
        embedder, _ = make_embedder([reversed_response])
        out = embedder.embed(texts)
        assert [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0]

    def test_reordering_applies_within_each_batch(self) -> None:
        shuffle = lambda kwargs: make_response(kwargs["input"], 8, order=list(reversed(range(len(kwargs["input"])))))  # noqa: E731
        embedder, _ = make_embedder([shuffle, shuffle], batch_size=3)
        out = embedder.embed(texts_of(6))
        assert [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    def test_a_failure_in_the_second_batch_retries_only_that_batch(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([ok_response, timeout_error()], sleeps=sleeps, batch_size=2)
        out = embedder.embed(texts_of(4))
        assert [len(c["input"]) for c in client.calls] == [2, 2, 2]
        assert client.calls[1]["input"] == client.calls[2]["input"] == texts_of(4)[2:]
        assert sleeps == [1.0]
        assert [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0]


# ============================================================================ OpenAIEmbedder: validation

class TestOpenAIEmbedderInputValidation:
    @pytest.mark.parametrize("bad", [[], "text", None, ("a",), 5])
    def test_input_must_be_a_non_empty_list(self, bad: Any) -> None:
        embedder, client = make_embedder()
        with pytest.raises(ValueError):
            embedder.embed(bad)
        assert client.calls == []

    @pytest.mark.parametrize("bad", [[None], [123], ["ok", None], [b"x"]])
    def test_items_must_be_strings(self, bad: list[Any]) -> None:
        embedder, client = make_embedder()
        with pytest.raises(ValueError):
            embedder.embed(bad)
        assert client.calls == []

    @pytest.mark.parametrize("blank", ["", "  ", "\n\t", " "])
    def test_blank_strings_are_rejected(self, blank: str) -> None:
        embedder, client = make_embedder()
        with pytest.raises(ValueError):
            embedder.embed([blank])
        assert client.calls == []

    def test_a_bad_item_in_a_later_batch_stops_everything_before_any_call(self) -> None:
        embedder, client = make_embedder(batch_size=2)
        with pytest.raises(ValueError, match=r"texts\[4\]"):
            embedder.embed(["a", "b", "c", "d", "  ", "f"])
        assert client.calls == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": 0},
            {"dim": -1},
            {"batch_size": 0},
            {"batch_size": -3},
            {"timeout_s": 0},
            {"timeout_s": -1.0},
            {"timeout_s": float("nan")},
        ],
    )
    def test_constructor_rejects_nonsense(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            OpenAIEmbedder(client=FakeOpenAI(), **kwargs)


# ============================================================================== OpenAIEmbedder: responses

class TestOpenAIEmbedderResponseChecks:
    def test_too_few_items_is_a_retryable_server_error(self) -> None:
        short = lambda kwargs: make_response(kwargs["input"][:1], 8)  # noqa: E731
        embedder, client = make_embedder([short, short, short, short])
        with pytest.raises(LLMServerError) as info:
            embedder.embed(texts_of(2))
        assert isinstance(info.value, RetryableLLMError)
        assert "expected 2" in str(info.value)
        assert len(client.calls) == 4  # retried up to max_attempts

    def test_wrong_count_then_a_good_answer_succeeds_after_one_backoff(self) -> None:
        sleeps: list[float] = []
        short = lambda kwargs: make_response(kwargs["input"][:1], 8)  # noqa: E731
        embedder, client = make_embedder([short], sleeps=sleeps)
        out = embedder.embed(texts_of(3))
        assert len(client.calls) == 2 and sleeps == [1.0]
        assert [v[0] for v in out] == [1.0, 2.0, 3.0]

    def test_too_many_items_is_an_error(self) -> None:
        extra = lambda kwargs: make_response(kwargs["input"] + ["extra"], 8)  # noqa: E731
        embedder, _ = make_embedder([extra], retry=RetryPolicy(max_attempts=1))
        with pytest.raises(LLMServerError):
            embedder.embed(texts_of(2))

    def test_empty_data_is_an_error(self) -> None:
        embedder, _ = make_embedder([SimpleNamespace(data=[])], retry=RetryPolicy(max_attempts=1))
        with pytest.raises(LLMServerError):
            embedder.embed(["x"])

    @pytest.mark.parametrize("indices", [[0, 0], [1, 2], [0, 2], [-1, 0]])
    def test_wrong_or_duplicate_indices_are_an_error(self, indices: list[int]) -> None:
        items = [SimpleNamespace(index=i, embedding=[0.0] * 8) for i in indices]
        embedder, _ = make_embedder([SimpleNamespace(data=items)], retry=RetryPolicy(max_attempts=1))
        with pytest.raises(LLMServerError):
            embedder.embed(["a", "b"])

    def test_wrong_vector_length_is_a_bad_request_and_is_not_retried(self) -> None:
        sleeps: list[float] = []
        wrong = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.0] * 7)])
        embedder, client = make_embedder([wrong, wrong], sleeps=sleeps)
        with pytest.raises(LLMBadRequestError) as info:
            embedder.embed(["x"])
        assert not isinstance(info.value, RetryableLLMError)
        assert "7" in str(info.value) and "8" in str(info.value)
        assert len(client.calls) == 1 and sleeps == []

    def test_one_wrong_vector_among_good_ones_fails_the_whole_call(self) -> None:
        items = [
            SimpleNamespace(index=0, embedding=[0.0] * 8),
            SimpleNamespace(index=1, embedding=[0.0] * 9),
        ]
        embedder, _ = make_embedder([SimpleNamespace(data=items)])
        with pytest.raises(LLMBadRequestError):
            embedder.embed(["a", "b"])

    def test_a_malformed_response_object_is_not_swallowed(self) -> None:
        embedder, _ = make_embedder([object()])
        with pytest.raises(AttributeError):
            embedder.embed(["x"])


# ================================================================================== OpenAIEmbedder: retries

class TestRetrySchedule:
    def test_backoff_doubles_each_time(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([timeout_error(), timeout_error(), timeout_error()], sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [1.0, 2.0, 4.0]
        assert len(client.calls) == 4

    def test_gives_up_after_max_attempts_and_raises_the_last_error(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([timeout_error() for _ in range(10)], sleeps=sleeps)
        with pytest.raises(LLMTimeoutError):
            embedder.embed(["x"])
        assert len(client.calls) == 4  # default policy: 4 attempts in total
        assert sleeps == [1.0, 2.0, 4.0]  # no sleep after the final failure

    def test_custom_policy_base_cap_and_attempt_count(self) -> None:
        sleeps: list[float] = []
        policy = RetryPolicy(max_attempts=6, base_delay_s=0.5, max_delay_s=3.0, jitter=0.2)
        embedder, client = make_embedder([connection_error() for _ in range(10)], sleeps=sleeps, retry=policy)
        with pytest.raises(LLMConnectionError):
            embedder.embed(["x"])
        assert len(client.calls) == 6
        assert sleeps == [0.5, 1.0, 2.0, 3.0, 3.0]  # capped at max_delay_s

    def test_single_attempt_policy_never_retries(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([timeout_error(), timeout_error()], sleeps=sleeps, retry=RetryPolicy(max_attempts=1))
        with pytest.raises(LLMTimeoutError):
            embedder.embed(["x"])
        assert len(client.calls) == 1 and sleeps == []

    @pytest.mark.parametrize("rng_value, factor", [(0.0, 0.8), (0.5, 1.0), (1.0, 1.2)])
    def test_jitter_uses_the_injected_rng(self, rng_value: float, factor: float) -> None:
        sleeps: list[float] = []
        embedder, _ = make_embedder([timeout_error(), timeout_error()], sleeps=sleeps, rng=lambda: rng_value)
        embedder.embed(["x"])
        assert sleeps == [pytest.approx(1.0 * factor), pytest.approx(2.0 * factor)]

    def test_delays_match_the_shared_compute_delay(self) -> None:
        policy = RetryPolicy()
        values = iter([0.1, 0.9, 0.3])
        sleeps: list[float] = []
        errors = [timeout_error(), status_error(500), connection_error()]
        embedder, _ = make_embedder(errors, sleeps=sleeps, rng=lambda: next(values))
        embedder.embed(["x"])
        assert sleeps == [
            pytest.approx(compute_delay(policy, 1, 0.1)),
            pytest.approx(compute_delay(policy, 2, 0.9)),
            pytest.approx(compute_delay(policy, 3, 0.3)),
        ]

    def test_the_real_clock_is_not_used_when_sleep_is_injected(self) -> None:
        embedder, _ = make_embedder([timeout_error(), timeout_error(), timeout_error()], rng=lambda: 1.0)
        start = time.perf_counter()
        embedder.embed(["x"])
        assert time.perf_counter() - start < 1.0  # would take >= 7 s with the real time.sleep

    def test_the_default_sleep_is_time_sleep(self) -> None:
        assert OpenAIEmbedder(client=FakeOpenAI())._sleep is time.sleep

    def test_every_retry_resends_the_same_batch(self) -> None:
        embedder, client = make_embedder([status_error(503), status_error(503)])
        embedder.embed(["alpha", "beta"])
        assert [c["input"] for c in client.calls] == [["alpha", "beta"]] * 3

    def test_each_batch_gets_a_fresh_retry_budget(self) -> None:
        sleeps: list[float] = []
        script = [timeout_error(), timeout_error(), ok_response, timeout_error(), timeout_error()]
        embedder, _ = make_embedder(script, sleeps=sleeps, batch_size=1)
        embedder.embed(["a", "bb"])
        # batch 1: fail, fail, ok (sleeps 1, 2); batch 2: fail, fail, then default ok (sleeps 1, 2 again)
        assert sleeps == [1.0, 2.0, 1.0, 2.0]


class TestRetryableFailures:
    def test_timeout(self) -> None:
        embedder, client = make_embedder([timeout_error()])
        embedder.embed(["x"])
        assert len(client.calls) == 2

    def test_timeout_is_mapped_to_timeout_error_not_connection_error(self) -> None:
        embedder, _ = make_embedder([timeout_error()] * 4)
        with pytest.raises(LLMTimeoutError) as info:
            embedder.embed(["x"])
        assert type(info.value) is LLMTimeoutError

    def test_connection_error(self) -> None:
        embedder, client = make_embedder([connection_error()] * 4)
        with pytest.raises(LLMConnectionError) as info:
            embedder.embed(["x"])
        assert type(info.value) is LLMConnectionError and len(client.calls) == 4

    def test_builtin_timeout_and_connection_errors_are_retried_too(self) -> None:
        embedder, client = make_embedder([TimeoutError("slow"), ConnectionResetError("reset")])
        embedder.embed(["x"])
        assert len(client.calls) == 3

    def test_rate_limit_without_retry_after_uses_normal_backoff(self) -> None:
        sleeps: list[float] = []
        embedder, _ = make_embedder([status_error(429)], sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [1.0]

    def test_rate_limit_error_type(self) -> None:
        embedder, _ = make_embedder([status_error(429)] * 4)
        with pytest.raises(LLMRateLimitError) as info:
            embedder.embed(["x"])
        assert info.value.retry_after_s is None

    @pytest.mark.parametrize("header, expected_sleep", [("7", 7.0), ("2.5", 2.5), ("30", 30.0), ("0.1", 1.0), ("0", 1.0)])
    def test_retry_after_is_honoured_but_never_shortens_the_backoff(self, header: str, expected_sleep: float) -> None:
        sleeps: list[float] = []
        embedder, _ = make_embedder([status_error(429, headers={"retry-after": header})], sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [expected_sleep]

    def test_retry_after_is_stored_on_the_final_error(self) -> None:
        embedder, _ = make_embedder([status_error(429, headers={"retry-after": "9"})] * 4)
        with pytest.raises(LLMRateLimitError) as info:
            embedder.embed(["x"])
        assert info.value.retry_after_s == 9.0

    @pytest.mark.parametrize("header", ["Wed, 21 Oct 2026 07:28:00 GMT", "soon", ""])
    def test_non_numeric_retry_after_is_ignored(self, header: str) -> None:
        sleeps: list[float] = []
        embedder, _ = make_embedder([status_error(429, headers={"retry-after": header})], sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [1.0]

    def test_retry_after_on_a_later_attempt_overrides_that_attempt_only(self) -> None:
        sleeps: list[float] = []
        errors = [timeout_error(), status_error(429, headers={"retry-after": "10"}), timeout_error()]
        embedder, _ = make_embedder(errors, sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [1.0, 10.0, 4.0]

    def test_retry_after_above_the_cap_is_not_waited_for(self) -> None:
        # The server asks for longer than policy.max_delay_s (30 s): the error is raised at once, without sleeping.
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(429, headers={"retry-after": "100"})], sleeps=sleeps)
        with pytest.raises(LLMRateLimitError) as info:
            embedder.embed(["x"])
        assert info.value.retry_after_s == 100.0
        assert sleeps == [] and len(client.calls) == 1

    @pytest.mark.parametrize("status", [500, 502, 503, 504, 529, 599])
    def test_server_errors(self, status: int) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(status)] * 4, sleeps=sleeps)
        with pytest.raises(LLMServerError) as info:
            embedder.embed(["x"])
        assert isinstance(info.value, RetryableLLMError)
        assert len(client.calls) == 4 and sleeps == [1.0, 2.0, 4.0]

    def test_a_server_error_that_clears_up(self) -> None:
        embedder, client = make_embedder([status_error(502), status_error(500)])
        assert embedder.embed(["x"]) == [[1.0] + [0.0] * 7]
        assert len(client.calls) == 3

    def test_the_original_sdk_exception_is_chained(self) -> None:
        original = status_error(503)
        embedder, _ = make_embedder([original] * 4)
        with pytest.raises(LLMServerError) as info:
            embedder.embed(["x"])
        assert info.value.__cause__ is original

    def test_retries_are_logged_without_texts(self, caplog: pytest.LogCaptureFixture) -> None:
        embedder, _ = make_embedder([timeout_error()])
        with caplog.at_level(logging.DEBUG):
            embedder.embed(["a-private-unpublished-sentence"])
        assert "retry 1/3" in caplog.text
        assert "a-private-unpublished-sentence" not in caplog.text


class TestNonRetryableFailures:
    @pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
    def test_client_errors_are_bad_requests_and_never_retried(self, status: int) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(status), status_error(status)], sleeps=sleeps)
        with pytest.raises(LLMBadRequestError) as info:
            embedder.embed(["x"])
        assert not isinstance(info.value, RetryableLLMError)
        assert len(client.calls) == 1 and sleeps == []

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_errors_are_never_retried(self, status: int) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(status), status_error(status)], sleeps=sleeps)
        with pytest.raises(LLMAuthError) as info:
            embedder.embed(["x"])
        assert not isinstance(info.value, RetryableLLMError)
        assert len(client.calls) == 1 and sleeps == []

    def test_a_bad_request_in_a_later_batch_stops_the_run(self) -> None:
        embedder, client = make_embedder([ok_response, status_error(400)], batch_size=1)
        with pytest.raises(LLMBadRequestError):
            embedder.embed(["a", "bb", "ccc"])
        assert len(client.calls) == 2  # the third batch was never sent

    def test_other_sdk_errors_become_a_plain_llm_error_and_are_not_retried(self) -> None:
        weird = openai.APIError("weird sdk failure", _REQUEST, body=None)
        embedder, client = make_embedder([weird, weird])
        with pytest.raises(LLMError) as info:
            embedder.embed(["x"])
        assert type(info.value) is LLMError
        assert len(client.calls) == 1

    @pytest.mark.parametrize("exc", [RuntimeError("bug"), KeyError("k"), TypeError("t")])
    def test_non_sdk_exceptions_pass_through_unchanged_and_are_not_retried(self, exc: Exception) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([exc], sleeps=sleeps)
        with pytest.raises(type(exc)) as info:
            embedder.embed(["x"])
        assert info.value is exc
        assert len(client.calls) == 1 and sleeps == []

    def test_auth_error_has_a_fixed_message_without_any_key_text(self) -> None:
        leaky = status_error(401, message=f"Incorrect API key provided: {SECRET}. You can find your key at ...")
        embedder, _ = make_embedder([leaky])
        with pytest.raises(LLMAuthError) as info:
            embedder.embed(["x"])
        assert str(info.value) == "OpenAI authentication failed"
        assert SECRET not in str(info.value) and "sk-" not in str(info.value)
        assert info.value.__cause__ is None  # the original (which holds the key text) is not attached

    def test_auth_error_traceback_and_logs_do_not_show_the_key(self, caplog: pytest.LogCaptureFixture) -> None:
        for status in (401, 403):
            leaky = status_error(status, message=f"bad key {SECRET}")
            embedder, _ = make_embedder([leaky])
            with caplog.at_level(logging.DEBUG), pytest.raises(LLMAuthError) as info:
                embedder.embed(["x"])
            rendered = "".join(traceback.format_exception(info.value))
            assert SECRET not in rendered
        assert SECRET not in caplog.text

    def test_other_errors_keep_the_provider_message(self) -> None:
        embedder, _ = make_embedder([status_error(400, message="input too long for model")])
        with pytest.raises(LLMBadRequestError, match="input too long for model"):
            embedder.embed(["x"])


# ================================================================================ OpenAIEmbedder: the client

class TestClientConstruction:
    def test_real_sdk_client_is_built_with_retries_disabled(self) -> None:
        embedder = OpenAIEmbedder(api_key="sk-dummy-key-not-real")
        assert isinstance(embedder._client, openai.OpenAI)
        assert embedder._client.max_retries == 0

    def test_builds_the_sdk_client_with_the_given_key_and_max_retries_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, Any] = {}

        class Spy:
            def __init__(self, **kwargs: Any) -> None:
                seen.update(kwargs)

        monkeypatch.setattr(openai, "OpenAI", Spy)
        OpenAIEmbedder(api_key="sk-dummy-key-not-real")
        assert seen == {"api_key": "sk-dummy-key-not-real", "max_retries": 0}

    def test_key_defaults_to_the_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, Any] = {}

        class Spy:
            def __init__(self, **kwargs: Any) -> None:
                seen.update(kwargs)

        monkeypatch.setattr(openai, "OpenAI", Spy)
        monkeypatch.setattr(embedder_module, "load_settings", lambda *a, **k: Settings(openai_api_key="sk-from-settings"))
        OpenAIEmbedder()
        assert seen["api_key"] == "sk-from-settings" and seen["max_retries"] == 0

    def test_no_key_anywhere_raises_auth_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(embedder_module, "load_settings", lambda *a, **k: Settings())
        with pytest.raises(LLMAuthError, match="OPENAI_API_KEY"):
            OpenAIEmbedder()

    def test_empty_key_raises_auth_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(embedder_module, "load_settings", lambda *a, **k: Settings(openai_api_key="sk-unused"))
        with pytest.raises(LLMAuthError):
            OpenAIEmbedder(api_key="")

    def test_an_injected_client_is_used_and_no_sdk_client_is_built(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(**kwargs: Any) -> None:
            raise AssertionError("must not build a real SDK client")

        monkeypatch.setattr(openai, "OpenAI", boom)
        monkeypatch.setattr(embedder_module, "load_settings", boom)
        embedder, client = make_embedder()
        embedder.embed(["x"])
        assert len(client.calls) == 1

    def test_the_key_is_not_in_repr_or_str_of_the_embedder(self) -> None:
        embedder = OpenAIEmbedder(api_key=SECRET)
        assert SECRET not in repr(embedder) and SECRET not in str(embedder)

    def test_the_key_is_not_sent_as_a_request_parameter(self) -> None:
        embedder, client = make_embedder()
        embedder.embed(["x"])
        assert "api_key" not in client.calls[0]
