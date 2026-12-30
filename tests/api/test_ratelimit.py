"""Inbound rate limiting: the two counters that stand between a loop in a UI and the model bill.

The clock is injected everywhere and **no test sleeps**: every refill is produced by moving a
`ManualClock`, so these tests assert chosen durations instead of racing a real one.

The property worth the most here is the concurrency slot. A slot released when the *HTTP request*
gives up -- rather than when the run ends -- would let one key start an unbounded number of paid runs
by timing out on purpose, so that is pinned through the app, with a run deliberately still in flight
after the request has returned 504.

Accepted twins throughout: a caller inside its limits is served, a second caller is unaffected by the
first one's refusals, and a slot that comes back is usable again. A limiter that refuses everything
costs nothing and serves nobody.
"""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from bioagents.api.ratelimit import (
    CONCURRENCY_RETRY_AFTER_S,
    DEFAULT_MAX_CONCURRENT_RUNS,
    DEFAULT_RATE_PER_MINUTE,
    ENV_MAX_CONCURRENT_RUNS,
    ENV_RATE_PER_MINUTE,
    RateLimitConfigError,
    RateLimitExceeded,
    RateLimiter,
    RateLimits,
)
from tests.api.helpers import (
    AUTH,
    CALLER,
    OTHER_AUTH,
    OTHER_CALLER,
    RUN_PATH,
    FakeRunner,
    ManualClock,
    RecordingLimiter,
    build_app,
    payload_for,
)

A = "caller-a"
B = "caller-b"


def limiter_for(*, per_minute: int = 6, concurrent: int = 2) -> tuple[RateLimiter, ManualClock]:
    clock = ManualClock()
    return RateLimiter(RateLimits(per_minute, concurrent), clock=clock), clock


# ------------------------------------------------------------------------- configured limits


def test_the_defaults_are_the_documented_ones() -> None:
    limits = RateLimits()
    assert limits.requests_per_minute == DEFAULT_RATE_PER_MINUTE
    assert limits.max_concurrent_runs == DEFAULT_MAX_CONCURRENT_RUNS


@pytest.mark.parametrize("value", [0, -1, -100])
def test_a_non_positive_limit_is_refused(value: int) -> None:
    with pytest.raises(RateLimitConfigError):
        RateLimits(requests_per_minute=value)
    with pytest.raises(RateLimitConfigError):
        RateLimits(max_concurrent_runs=value)


@pytest.mark.parametrize("value", [2.5, "5", None, True, False], ids=["float", "str", "none", "true", "false"])
def test_a_limit_that_is_not_a_whole_number_is_refused(value: object) -> None:
    """`True` is an `int` in Python, so a flag passed by mistake would otherwise mean "1 a minute"."""
    with pytest.raises(RateLimitConfigError):
        RateLimits(requests_per_minute=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "2.5", "20 requests", "ten", " "], ids=lambda raw: raw.strip() or "blank")
def test_an_unparseable_or_non_positive_configured_value_raises_instead_of_defaulting(raw: str) -> None:
    """The one failure worth preventing is a deployment that believes it is limited and is not.

    `" "` is the exception: a blank value is "unset", which is a stated default, not a typo.
    """
    if raw.strip():
        with pytest.raises(RateLimitConfigError) as raised:
            RateLimits.from_env({ENV_RATE_PER_MINUTE: raw})
        # An unparseable value is reported against the variable; a parseable but non-positive one is
        # caught in `RateLimits.__post_init__` and reported against the field, which is the name the
        # operator has to translate back into the variable. Either is accepted here.
        assert ENV_RATE_PER_MINUTE in str(raised.value) or "requests_per_minute" in str(raised.value)
        with pytest.raises(RateLimitConfigError):
            RateLimits.from_env({ENV_MAX_CONCURRENT_RUNS: raw})
    else:
        assert RateLimits.from_env({ENV_RATE_PER_MINUTE: raw}) == RateLimits()


def test_an_unset_or_blank_variable_uses_the_documented_default() -> None:
    """The accepted twin for the configuration check: absent means default, and that is fine."""
    assert RateLimits.from_env({}) == RateLimits()
    assert RateLimits.from_env({ENV_RATE_PER_MINUTE: "", ENV_MAX_CONCURRENT_RUNS: "  "}) == RateLimits()
    assert RateLimits.from_env({ENV_RATE_PER_MINUTE: " 7 ", ENV_MAX_CONCURRENT_RUNS: "3"}) == RateLimits(7, 3)


def test_the_app_refuses_to_start_on_a_broken_limit() -> None:
    """Start-up, not per request: a process that cannot be limited must not accept traffic at all."""
    with pytest.raises(RateLimitConfigError):
        build_app(environ={ENV_RATE_PER_MINUTE: "0"})
    with pytest.raises(RateLimitConfigError):
        build_app(environ={ENV_MAX_CONCURRENT_RUNS: "not-a-number"})


def test_the_app_starts_on_well_formed_limits() -> None:
    """The accepted twin at start-up: sane numbers build an app that serves."""
    app = build_app(environ={ENV_RATE_PER_MINUTE: "30", ENV_MAX_CONCURRENT_RUNS: "4"})
    assert app.state.rate_limiter.limits == RateLimits(30, 4)


# ------------------------------------------------------------------------------ the token bucket


def test_requests_up_to_the_limit_pass_and_the_next_one_is_refused() -> None:
    limiter, _ = limiter_for(per_minute=6)
    for _ in range(6):
        limiter.check_request(A)
    with pytest.raises(RateLimitExceeded) as raised:
        limiter.check_request(A)
    assert raised.value.limit == "requests_per_minute"
    assert raised.value.retry_after_s >= 1
    assert "6 requests a minute" in raised.value.detail


def test_the_refusal_says_how_long_to_wait_for_one_token() -> None:
    """6 a minute is one token per 10 s, so an empty bucket is 10 s from its next request."""
    limiter, _ = limiter_for(per_minute=6)
    for _ in range(6):
        limiter.check_request(A)
    with pytest.raises(RateLimitExceeded) as raised:
        limiter.check_request(A)
    assert raised.value.retry_after_s == 10


def test_tokens_refill_over_time() -> None:
    limiter, clock = limiter_for(per_minute=6)
    for _ in range(6):
        limiter.check_request(A)
    with pytest.raises(RateLimitExceeded):
        limiter.check_request(A)

    clock.advance(9.0)          # 0.9 of a token: not enough
    with pytest.raises(RateLimitExceeded):
        limiter.check_request(A)
    clock.advance(2.0)          # 11 s in total, so more than one token
    limiter.check_request(A)
    with pytest.raises(RateLimitExceeded):
        limiter.check_request(A)


def test_the_bucket_never_refills_past_its_capacity() -> None:
    """An idle week does not buy a burst of a thousand: the bucket holds one minute's worth."""
    limiter, clock = limiter_for(per_minute=6)
    limiter.check_request(A)
    clock.advance(7 * 24 * 3600.0)
    for _ in range(6):
        limiter.check_request(A)
    with pytest.raises(RateLimitExceeded):
        limiter.check_request(A)


def test_a_refused_request_does_not_throw_away_the_fraction_already_earned() -> None:
    """Half a token plus half a token is a token: a refusal must not reset the caller's progress."""
    limiter, clock = limiter_for(per_minute=6)
    for _ in range(6):
        limiter.check_request(A)
    clock.advance(5.0)          # half a token
    with pytest.raises(RateLimitExceeded) as raised:
        limiter.check_request(A)
    assert raised.value.retry_after_s == 5, "five more seconds buys the other half"
    clock.advance(6.0)          # the rest of it, kept rather than discarded
    limiter.check_request(A)


def test_the_bucket_is_per_caller_so_one_caller_cannot_exhaust_another() -> None:
    limiter, _ = limiter_for(per_minute=3)
    for _ in range(3):
        limiter.check_request(A)
    with pytest.raises(RateLimitExceeded):
        limiter.check_request(A)
    # The accepted twin: B has its own bucket and is served in full.
    for _ in range(3):
        limiter.check_request(B)
    with pytest.raises(RateLimitExceeded):
        limiter.check_request(B)


def test_a_fresh_caller_starts_with_a_full_bucket() -> None:
    limiter, clock = limiter_for(per_minute=4)
    clock.advance(10_000.0)
    for _ in range(4):
        limiter.check_request("never-seen-before")
    with pytest.raises(RateLimitExceeded):
        limiter.check_request("never-seen-before")


def test_a_rate_limited_request_answers_429_with_a_retry_after_header() -> None:
    runner = FakeRunner()
    clock = ManualClock()
    app = build_app(runner=runner, limits=RateLimits(1, 2), clock=clock)
    with TestClient(app) as client:
        assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 200
        refused = client.post(RUN_PATH, headers=AUTH, json=payload_for())
        # The accepted twin, in the same breath: the other caller's bucket is untouched.
        other = client.post(RUN_PATH, headers=OTHER_AUTH, json=payload_for())
    assert refused.status_code == 429
    body = refused.json()
    assert body["type"] == "rate_limited"
    assert body["status"] == 429
    assert refused.headers["Retry-After"] == "60"
    assert other.status_code == 200, other.text
    assert [caller for _, caller in runner.calls] == [CALLER, OTHER_CALLER]


def test_a_request_refused_by_the_bucket_never_reaches_the_runner() -> None:
    runner = FakeRunner()
    app = build_app(runner=runner, limits=RateLimits(1, 2), clock=ManualClock())
    with TestClient(app) as client:
        client.post(RUN_PATH, headers=AUTH, json=payload_for())
        for _ in range(5):
            assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 429
    assert len(runner.calls) == 1, "a refused request must cost nothing"


# ------------------------------------------------------------------------- the concurrency cap


def test_runs_up_to_the_cap_start_and_the_next_one_is_refused() -> None:
    limiter, _ = limiter_for(concurrent=2)
    limiter.start_run(A)
    limiter.start_run(A)
    assert limiter.running(A) == 2
    with pytest.raises(RateLimitExceeded) as raised:
        limiter.start_run(A)
    assert raised.value.limit == "concurrent_runs"
    assert raised.value.retry_after_s == CONCURRENCY_RETRY_AFTER_S
    assert limiter.running(A) == 2, "a refusal must not count as a start"


def test_a_released_slot_can_be_used_again() -> None:
    """The accepted twin: the cap is a cap, not a quota."""
    limiter, _ = limiter_for(concurrent=1)
    for _ in range(5):
        limiter.start_run(A)
        with pytest.raises(RateLimitExceeded):
            limiter.start_run(A)
        limiter.finish_run(A)
        assert limiter.running(A) == 0


def test_the_cap_is_per_caller() -> None:
    limiter, _ = limiter_for(concurrent=1)
    limiter.start_run(A)
    with pytest.raises(RateLimitExceeded):
        limiter.start_run(A)
    limiter.start_run(B)        # B's own slot, unaffected by A filling its own
    assert limiter.running(A) == 1
    assert limiter.running(B) == 1


def test_finish_run_releases_exactly_one_slot_the_current_invariant() -> None:
    """INVARIANT, not an endorsement. `finish_run` is written `running <= 1 -> pop`, so it absorbs
    an unpaired release instead of raising: the limiter cannot detect a double release, and pairing
    is left to `app._execute_run` (one `start_run`, one done-callback). This pins today's behaviour
    -- one call frees exactly one slot and the count never goes negative -- so a future change that
    frees two slots at once, or that lets an extra release hand a free slot to the next request, is
    caught by this test instead of by a surprise bill.
    """
    limiter, _ = limiter_for(concurrent=3)
    for _ in range(3):
        limiter.start_run(A)

    limiter.finish_run(A)
    assert limiter.running(A) == 2, "one release must free one slot, not the whole caller"
    limiter.finish_run(A)
    assert limiter.running(A) == 1
    limiter.finish_run(A)
    assert limiter.running(A) == 0

    # The tolerated extra release: absorbed, never negative, and it does not buy an extra slot.
    limiter.finish_run(A)
    limiter.finish_run(A)
    assert limiter.running(A) == 0
    for _ in range(3):
        limiter.start_run(A)
    with pytest.raises(RateLimitExceeded):
        limiter.start_run(A)


def test_finishing_an_unknown_caller_is_a_no_op_and_touches_nobody_else() -> None:
    limiter, _ = limiter_for(concurrent=2)
    limiter.start_run(A)
    limiter.finish_run("a-caller-that-never-ran")
    limiter.finish_run(B)
    assert limiter.running(A) == 1
    assert limiter.running(B) == 0


def test_eight_threads_starting_at_once_cannot_exceed_the_cap() -> None:
    """The counter is shared mutable state, so the check and the increment must be one step."""
    limiter, _ = limiter_for(per_minute=1_000, concurrent=3)
    barrier = threading.Barrier(8)
    lock = threading.Lock()
    outcomes: list[bool] = []

    def attempt() -> None:
        barrier.wait(timeout=10)
        try:
            limiter.start_run(A)
            started = True
        except RateLimitExceeded:
            started = False
        with lock:
            outcomes.append(started)

    threads = [threading.Thread(target=attempt, name=f"start-{index}") for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert sum(outcomes) == 3, f"exactly the cap may start, not {sum(outcomes)}"
    assert limiter.running(A) == 3


def test_a_second_concurrent_run_is_refused_through_the_app_with_a_retry_after() -> None:
    gate = threading.Event()
    limiter = RecordingLimiter(RateLimits(60, 1), clock=ManualClock())
    runner = FakeRunner(gate=gate)
    app = build_app(runner=runner, limiter=limiter, run_timeout_s=0.05)
    with TestClient(app) as client:
        timed_out = client.post(RUN_PATH, headers=AUTH, json=payload_for())
        assert timed_out.status_code == 504, timed_out.text
        assert runner.started.is_set()
        refused = client.post(RUN_PATH, headers=AUTH, json=payload_for())
        gate.set()
        assert limiter.released.wait(timeout=10)
    assert refused.status_code == 429
    assert refused.headers["Retry-After"] == str(CONCURRENCY_RETRY_AFTER_S)
    assert "in flight" in refused.json()["detail"]
    assert len(runner.calls) == 1, "the refused request must not have started a second run"


def test_the_slot_is_held_until_the_run_really_ends_not_when_the_client_gives_up() -> None:
    """The property that stops a caller buying unlimited paid runs by timing out on purpose.

    The request gives up at 0.05 s and answers 504 while the run is still going; the slot must stay
    taken until the run itself finishes, and only then become usable again.
    """
    gate = threading.Event()
    limiter = RecordingLimiter(RateLimits(60, 1), clock=ManualClock())
    runner = FakeRunner(gate=gate)
    app = build_app(runner=runner, limiter=limiter, run_timeout_s=0.05)
    with TestClient(app) as client:
        timed_out = client.post(RUN_PATH, headers=AUTH, json=payload_for())
        assert timed_out.status_code == 504
        assert "poll /v1/runs/" in timed_out.json()["detail"], "the caller is told which run to poll"
        assert limiter.running(CALLER) == 1, "the abandoned run still holds its slot"
        assert limiter.finished == [], "nothing was released while the run was still going"

        gate.set()
        assert limiter.released.wait(timeout=10), "the finished run never released its slot"
        assert limiter.running(CALLER) == 0
        assert limiter.finished == [CALLER]

        # The accepted twin: with the slot back, the next request is served rather than refused.
        assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 200


def test_a_run_that_raises_still_gives_its_slot_back() -> None:
    limiter = RecordingLimiter(RateLimits(60, 1), clock=ManualClock())
    runner = FakeRunner(fail_with=RuntimeError("the data layer gave up"))
    app = build_app(runner=runner, limiter=limiter, run_timeout_s=5.0)
    with TestClient(app, raise_server_exceptions=False) as client:
        failed = client.post(RUN_PATH, headers=AUTH, json=payload_for())
        assert failed.status_code == 500
        assert limiter.released.wait(timeout=10)
        assert limiter.running(CALLER) == 0
        assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 500
    assert len(runner.calls) == 2, "a failed run must not leave the caller locked out"


def test_one_callers_held_run_does_not_block_another_caller() -> None:
    """Accepted twin for the concurrency cap: it is per key, so one stuck UI cannot stop the owner."""
    gate = threading.Event()
    limiter = RecordingLimiter(RateLimits(60, 1), clock=ManualClock())
    runner = FakeRunner(gate=gate)
    app = build_app(runner=runner, limiter=limiter, run_timeout_s=0.05)
    with TestClient(app) as client:
        assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 504
        assert limiter.running(CALLER) == 1
        # B's slot is its own, so it is served while A's abandoned run is still holding A's.
        served = client.post(RUN_PATH, headers=OTHER_AUTH, json=payload_for())
        gate.set()
        assert limiter.released.wait(timeout=10)
    # 504, not 429: B's run started (and then hit the same held gate), so it was never rate limited.
    assert served.status_code == 504, served.text
    assert served.json()["type"] == "run_timeout"
    assert [caller for _, caller in runner.calls] == [CALLER, OTHER_CALLER]
