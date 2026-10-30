"""Backoff schedule and RetryingClient behaviour (project rule 3; contract section 4)."""
from __future__ import annotations

import dataclasses
import logging

import pytest

from bioagents.llm import (
    FakeLLMClient,
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
    RetryingClient,
    RetryPolicy,
    text_response,
)
from bioagents.llm.retry import compute_delay, retry_wait

HALF = lambda: 0.5  # noqa: E731  (rng that adds no jitter)

RETRYABLE = [LLMTimeoutError, LLMRateLimitError, LLMServerError, LLMConnectionError]


class TestRetryPolicy:
    def test_defaults(self):
        p = RetryPolicy()
        assert (p.max_attempts, p.base_delay_s, p.max_delay_s, p.jitter) == (4, 1.0, 30.0, 0.2)

    @pytest.mark.parametrize("n", [0, -1, -100])
    def test_max_attempts_below_one_is_rejected(self, n):
        with pytest.raises(ValueError):
            RetryPolicy(max_attempts=n)

    def test_one_attempt_is_allowed(self):
        assert RetryPolicy(max_attempts=1).max_attempts == 1

    def test_policy_is_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            RetryPolicy().max_attempts = 9  # type: ignore[misc]


class TestComputeDelay:
    def test_schedule_doubles_then_caps(self):
        p = RetryPolicy()
        assert [compute_delay(p, n, 0.5) for n in range(1, 9)] == [1, 2, 4, 8, 16, 30, 30, 30]

    def test_each_wait_is_at_least_the_previous_one(self):
        p = RetryPolicy()
        delays = [compute_delay(p, n, 0.5) for n in range(1, 15)]
        assert delays == sorted(delays)

    def test_jitter_lower_bound(self):
        assert compute_delay(RetryPolicy(), 1, 0.0) == pytest.approx(0.8)

    def test_jitter_upper_bound(self):
        assert compute_delay(RetryPolicy(), 1, 1.0) == pytest.approx(1.2)

    def test_jitter_is_applied_after_the_cap(self):
        # contract: min(max_delay, base*2**(n-1)) multiplied by the jitter factor
        assert compute_delay(RetryPolicy(), 10, 1.0) == pytest.approx(36.0)
        assert compute_delay(RetryPolicy(), 10, 0.0) == pytest.approx(24.0)

    def test_zero_jitter_ignores_rng(self):
        p = RetryPolicy(jitter=0.0)
        assert {compute_delay(p, 3, r) for r in (0.0, 0.3, 1.0)} == {4.0}

    def test_custom_base_and_cap(self):
        p = RetryPolicy(base_delay_s=0.5, max_delay_s=3.0)
        assert [compute_delay(p, n, 0.5) for n in range(1, 6)] == [0.5, 1.0, 2.0, 3.0, 3.0]

    def test_retry_after_larger_than_backoff_wins(self):
        assert compute_delay(RetryPolicy(), 1, 0.5, retry_after_s=12.0) == 12.0

    def test_retry_after_smaller_than_backoff_is_ignored(self):
        assert compute_delay(RetryPolicy(), 3, 0.5, retry_after_s=1.0) == 4.0

    def test_retry_after_can_exceed_the_cap(self):
        assert compute_delay(RetryPolicy(), 1, 0.5, retry_after_s=90.0) == 90.0

    def test_retry_after_none_and_zero(self):
        assert compute_delay(RetryPolicy(), 2, 0.5, retry_after_s=None) == 2.0
        assert compute_delay(RetryPolicy(), 2, 0.5, retry_after_s=0.0) == 2.0


class TestRetryingClientSuccessAndExhaustion:
    def test_success_on_first_try_never_sleeps(self, make_request, sleeps):
        inner = FakeLLMClient([text_response("ok")])
        client = RetryingClient(inner, sleep=sleeps.append, rng=HALF)
        assert client.complete(make_request()).text == "ok"
        assert sleeps == []
        assert len(inner.requests) == 1

    def test_recovers_after_transient_failures_with_exponential_waits(self, make_request, sleeps):
        ok = text_response("finally")
        inner = FakeLLMClient([LLMTimeoutError("t1"), LLMServerError("t2"), ok])
        client = RetryingClient(inner, sleep=sleeps.append, rng=HALF)
        assert client.complete(make_request()) is ok
        assert sleeps == [1.0, 2.0]
        assert len(inner.requests) == 3

    def test_every_attempt_gets_the_same_request(self, make_request, sleeps):
        inner = FakeLLMClient([LLMTimeoutError("x"), text_response("ok")])
        req = make_request()
        RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(req)
        assert inner.requests[0] is req and inner.requests[1] is req

    def test_default_policy_makes_four_attempts_then_reraises_the_last_error(self, make_request, sleeps):
        errors = [LLMTimeoutError(f"e{i}") for i in range(4)]
        inner = FakeLLMClient(list(errors))
        client = RetryingClient(inner, sleep=sleeps.append, rng=HALF)
        with pytest.raises(LLMTimeoutError) as info:
            client.complete(make_request())
        assert info.value is errors[-1]
        assert len(inner.requests) == 4
        assert sleeps == [1.0, 2.0, 4.0]  # 3 retries, no sleep after the last failure

    def test_waits_grow_exponentially_and_cap(self, make_request, sleeps):
        policy = RetryPolicy(max_attempts=10)
        inner = FakeLLMClient([LLMServerError("x")] * 10)
        with pytest.raises(LLMServerError):
            RetryingClient(inner, policy, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert sleeps == [1, 2, 4, 8, 16, 30, 30, 30, 30]
        assert len(inner.requests) == 10

    def test_max_attempts_one_means_no_retry(self, make_request, sleeps):
        inner = FakeLLMClient([LLMTimeoutError("a"), text_response("never reached")])
        client = RetryingClient(inner, RetryPolicy(max_attempts=1), sleep=sleeps.append, rng=HALF)
        with pytest.raises(LLMTimeoutError):
            client.complete(make_request())
        assert len(inner.requests) == 1
        assert sleeps == []

    def test_jitter_comes_from_rng_once_per_retry(self, make_request, sleeps):
        draws = iter([0.0, 1.0])
        inner = FakeLLMClient([LLMTimeoutError("a"), LLMTimeoutError("b"), text_response("ok")])
        RetryingClient(inner, sleep=sleeps.append, rng=lambda: next(draws)).complete(make_request())
        assert sleeps == [pytest.approx(0.8), pytest.approx(2.4)]

    def test_custom_policy_is_used(self, make_request, sleeps):
        policy = RetryPolicy(max_attempts=3, base_delay_s=5.0, max_delay_s=7.0, jitter=0.0)
        inner = FakeLLMClient([LLMTimeoutError("a"), LLMTimeoutError("b"), LLMTimeoutError("c")])
        with pytest.raises(LLMTimeoutError):
            RetryingClient(inner, policy, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert sleeps == [5.0, 7.0]

    @pytest.mark.parametrize("error_cls", RETRYABLE)
    def test_every_retryable_type_is_retried(self, error_cls, make_request, sleeps):
        inner = FakeLLMClient([error_cls("transient"), text_response("ok")])
        resp = RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert resp.text == "ok"
        assert len(inner.requests) == 2

    def test_a_subclass_of_retryable_is_retried(self, make_request, sleeps):
        class Custom(RetryableLLMError):
            pass

        inner = FakeLLMClient([Custom("x"), text_response("ok")])
        assert RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(make_request()).text == "ok"


class TestRetryingClientNoRetry:
    @pytest.mark.parametrize(
        "error",
        [
            LLMBadRequestError("400"),
            LLMAuthError("401"),
            LLMError("generic"),
            ValueError("bug"),
            RuntimeError("bug"),
            AssertionError("fake LLM script exhausted"),
            KeyError("k"),
        ],
    )
    def test_non_retryable_errors_are_raised_after_exactly_one_call(self, error, make_request, sleeps):
        inner = FakeLLMClient([error, text_response("should not be reached")])
        client = RetryingClient(inner, sleep=sleeps.append, rng=HALF)
        with pytest.raises(type(error)) as info:
            client.complete(make_request())
        assert info.value is error
        assert len(inner.requests) == 1
        assert sleeps == []

    def test_non_retryable_error_after_a_retry_stops_immediately(self, make_request, sleeps):
        bad = LLMBadRequestError("now it is a 400")
        inner = FakeLLMClient([LLMTimeoutError("t"), bad, text_response("unreached")])
        with pytest.raises(LLMBadRequestError) as info:
            RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert info.value is bad
        assert len(inner.requests) == 2
        assert sleeps == [1.0]


class TestRetryAfter:
    def test_retry_after_longer_than_backoff_is_honoured(self, make_request, sleeps):
        inner = FakeLLMClient([LLMRateLimitError("429", retry_after_s=10.0), text_response("ok")])
        RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert sleeps == [10.0]

    def test_retry_after_shorter_than_backoff_does_not_shorten_it(self, make_request, sleeps):
        inner = FakeLLMClient([LLMRateLimitError("429", retry_after_s=0.1), text_response("ok")])
        RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert sleeps == [1.0]

    def test_retry_after_applies_per_error(self, make_request, sleeps):
        inner = FakeLLMClient(
            [LLMRateLimitError("a", retry_after_s=20.0), LLMTimeoutError("b"), text_response("ok")]
        )
        RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(make_request())
        assert sleeps == [20.0, 2.0]


class TestOnRetryHook:
    def test_hook_receives_attempt_error_and_delay_before_each_sleep(self, make_request):
        events: list[tuple] = []
        e1, e2 = LLMTimeoutError("a"), LLMServerError("b")
        inner = FakeLLMClient([e1, e2, text_response("ok")])
        client = RetryingClient(
            inner,
            sleep=lambda d: events.append(("sleep", d)),
            rng=HALF,
            on_retry=lambda attempt, err, delay: events.append(("retry", attempt, err, delay)),
        )
        client.complete(make_request())
        assert events == [
            ("retry", 1, e1, 1.0),
            ("sleep", 1.0),
            ("retry", 2, e2, 2.0),
            ("sleep", 2.0),
        ]

    def test_hook_is_not_called_when_the_last_attempt_fails(self, make_request, sleeps):
        calls: list[int] = []
        inner = FakeLLMClient([LLMTimeoutError("x")] * 4)
        client = RetryingClient(
            inner, sleep=sleeps.append, rng=HALF, on_retry=lambda a, e, d: calls.append(a)
        )
        with pytest.raises(LLMTimeoutError):
            client.complete(make_request())
        assert calls == [1, 2, 3]

    def test_hook_is_not_called_for_non_retryable_errors(self, make_request, sleeps):
        calls: list[int] = []
        inner = FakeLLMClient([LLMAuthError("no")])
        client = RetryingClient(
            inner, sleep=sleeps.append, rng=HALF, on_retry=lambda a, e, d: calls.append(a)
        )
        with pytest.raises(LLMAuthError):
            client.complete(make_request())
        assert calls == []

    def test_each_retry_logs_a_warning_without_the_request_body(self, make_request, sleeps, caplog):
        inner = FakeLLMClient([LLMTimeoutError("t"), text_response("ok")])
        req = make_request(system="PRIVATE-SYSTEM-PROMPT")
        with caplog.at_level(logging.WARNING, logger="bioagents.llm.retry"):
            RetryingClient(inner, sleep=sleeps.append, rng=HALF).complete(req)
        assert any("LLMTimeoutError" in r.getMessage() for r in caplog.records)
        assert "PRIVATE-SYSTEM-PROMPT" not in caplog.text


class TestRetryWait:
    """retry_wait: give up at once when the server asks for longer than max_delay_s; ignore junk values."""

    POLICY = RetryPolicy(max_delay_s=30.0)

    def test_returns_compute_delay_when_within_limit(self):
        assert retry_wait(self.POLICY, 2, 0.5, 10.0) == compute_delay(self.POLICY, 2, 0.5, 10.0) == 10.0
        assert retry_wait(self.POLICY, 2, 0.5, None) == 2.0

    def test_exactly_at_the_limit_is_still_waited(self):
        assert retry_wait(self.POLICY, 1, 0.5, 30.0) == 30.0

    def test_longer_than_limit_returns_none(self):
        assert retry_wait(self.POLICY, 1, 0.5, 3600.0) is None

    @pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), -5.0])
    def test_junk_values_are_ignored(self, bad):
        assert retry_wait(self.POLICY, 2, 0.5, bad) == 2.0
        assert compute_delay(self.POLICY, 2, 0.5, bad) == 2.0

    def test_compute_delay_still_allows_a_finite_wait_above_the_cap(self):
        assert compute_delay(self.POLICY, 1, 0.5, 100.0) == 100.0


class TestRetryingClientLongRetryAfter:
    def test_retry_after_of_an_hour_is_reraised_immediately(self, make_request, sleeps):
        err = LLMRateLimitError("429", retry_after_s=3600.0)
        inner = FakeLLMClient([err, text_response("never reached")])
        client = RetryingClient(inner, policy=RetryPolicy(max_delay_s=30.0), sleep=sleeps.append, rng=HALF)
        with pytest.raises(LLMRateLimitError) as info:
            client.complete(make_request())
        assert info.value is err
        assert sleeps == []
        assert len(inner.requests) == 1

    def test_on_retry_hook_is_not_called_when_giving_up(self, make_request, sleeps):
        calls = []
        inner = FakeLLMClient([LLMRateLimitError("429", retry_after_s=3600.0)])
        client = RetryingClient(
            inner, policy=RetryPolicy(max_delay_s=30.0), sleep=sleeps.append, rng=HALF,
            on_retry=lambda *a: calls.append(a),
        )
        with pytest.raises(LLMRateLimitError):
            client.complete(make_request())
        assert calls == []

    @pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1.0])
    def test_junk_retry_after_is_ignored_and_backoff_is_used(self, bad, make_request, sleeps):
        inner = FakeLLMClient([LLMRateLimitError("429", retry_after_s=bad), text_response("ok")])
        client = RetryingClient(inner, policy=RetryPolicy(max_delay_s=30.0), sleep=sleeps.append, rng=HALF)
        assert client.complete(make_request()).text == "ok"
        assert sleeps == [1.0]
