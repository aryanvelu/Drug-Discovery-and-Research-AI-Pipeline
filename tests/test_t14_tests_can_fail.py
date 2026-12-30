"""Proof that ticket T14's tests can fail: each mutation below must break a named test.

docs/BENCHMARKS.md section 6 records a green suite that "proved" a concurrency change safe while
five agents' tests never executed the changed path at all. A test that cannot fail is worse than no
test, because it is filed as evidence. So each of the four areas T14 covers gets a mutation here, and
the assertion is that the real test **fails** under it.

The mutations are applied with `monkeypatch` rather than by editing the file, because the test-writer
may not edit `src/` (a hook enforces it) -- `monkeypatch.setattr` replaces the very function or
method the production code calls, so the effect is the same as editing the line and the original is
restored when the test ends. Each mutation is written out in full with the changed line marked, so
the diff being tested is readable here.

Every test in this file is also a reading guide: it names the one test that is load-bearing for a
property, so a future change that removes that test is visible as a failure here.
"""
from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest

from bioagents.api import auth as auth_module
from bioagents.api.ratelimit import RateLimitExceeded, RateLimiter
from bioagents.http.pool import HttpClientPool
from bioagents.orchestrator import adapters as adapters_module
from bioagents.orchestrator import models as orchestrator_models
from bioagents.viz import data as viz_data
from bioagents.viz import render as viz_render
from tests.api import test_auth as auth_tests
from tests.api import test_ratelimit as ratelimit_tests
from tests.api.helpers import FakeRunner
from tests.http import test_pool as pool_tests
from tests.orchestrator import test_per_call_tier_t14 as pricing_tests
from tests.viz import test_data_honesty as viz_data_tests
from tests.viz import test_render as viz_render_tests

# The tests under test are reached through their modules, never imported by name: an imported
# `test_*` function is collected a second time in this module, and would run twice in the suite.

#: A failing pytest test raises either an `AssertionError` or, from `pytest.raises`, `Failed`.
FAILURES = (AssertionError, pytest.fail.Exception)


def must_fail(call: Callable[[], Any]) -> str:
    """Run a test that is expected to fail under the current mutation; return its message."""
    with pytest.raises(FAILURES) as raised:
        call()
    return str(raised.value)


def failures_in(module: ModuleType) -> tuple[list[str], int]:
    """Run every argument-free, unmarked test in a module; return (names that failed, number run).

    Only the tests that need no fixture and no parameter are callable this way, which is enough for a
    count of what a mutation breaks. Tests taking `monkeypatch`, `caplog` or a parameter are left to
    pytest itself; the named assertions above cover those.
    """
    failed: list[str] = []
    ran = 0
    for name in sorted(vars(module)):
        if not name.startswith("test_"):
            continue
        function = getattr(module, name)
        if not callable(function) or getattr(function, "pytestmark", None):
            continue
        if inspect.signature(function).parameters:
            continue
        ran += 1
        try:
            function()
        except BaseException:  # noqa: BLE001 - any failure of the test counts, however it is raised
            failed.append(name)
    return failed, ran


# ------------------------------------------------------------------- 1. api/auth.py


def test_an_early_exit_in_caller_for_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: return on the first match, i.e. add the `break` auth.py:112 forbids.

        for name, digest in self._digests.items():
            if hmac.compare_digest(candidate, digest):
    -           match = name
    +           return name              # <-- the mutation
        return match

    The mutated code returns exactly the right caller name for every key, so only a test that counts
    comparisons can see it. That is why `caller_for` is pinned by comparison count and not by value.
    """

    def mutated_caller_for(self: Any, presented: str) -> str | None:
        candidate = auth_module._digest(presented)
        for name, digest in self._digests.items():
            if auth_module.hmac.compare_digest(candidate, digest):
                return name
        return None

    monkeypatch.setattr(auth_module.ApiKeyStore, "caller_for", mutated_caller_for)
    message = must_fail(
        lambda: auth_tests.test_caller_for_compares_every_entry_even_when_the_first_one_matches(
            monkeypatch
        )
    )
    assert "must not exit early" in message


# -------------------------------------------------------------- 2. api/ratelimit.py


def test_an_off_by_one_in_the_concurrency_cap_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: `running > cap` instead of `running >= cap`, so cap+1 runs may start at once.

    -   if running >= self._limits.max_concurrent_runs:
    +   if running > self._limits.max_concurrent_runs:
    """

    def mutated_start_run(self: Any, caller: str) -> None:
        with self._lock:
            running = self._running.get(caller, 0)
            if running > self._limits.max_concurrent_runs:
                raise RateLimitExceeded(60, "too many runs", "concurrent_runs")
            self._running[caller] = running + 1

    monkeypatch.setattr(RateLimiter, "start_run", mutated_start_run)
    message = must_fail(ratelimit_tests.test_eight_threads_starting_at_once_cannot_exceed_the_cap)
    assert "exactly the cap may start" in message


def test_a_finish_run_that_frees_every_slot_at_once_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: one release empties the caller's whole count instead of decrementing it.

    -   if running <= 1: self._running.pop(caller, None)
    -   else: self._running[caller] = running - 1
    +   self._running.pop(caller, None)          # <-- the mutation

    This is the shape a "simplification" of `finish_run` would take, and it hands a caller's other
    in-flight runs' slots away for free.
    """

    def mutated_finish_run(self: Any, caller: str) -> None:
        with self._lock:
            self._running.pop(caller, None)

    monkeypatch.setattr(RateLimiter, "finish_run", mutated_finish_run)
    message = must_fail(
        ratelimit_tests.test_finish_run_releases_exactly_one_slot_the_current_invariant
    )
    assert "one release must free one slot" in message


def test_a_slot_that_is_never_taken_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: `start_run` counts nothing, so no run ever holds a slot.

    +   return                                   # <-- the mutation: the cap is not enforced

    Pins the other half of the concurrency property: the test asserts a *held* slot while the run is
    still going after the request gave up, so a limiter that stopped counting would be caught rather
    than looking like a passing suite.
    """

    def mutated_start_run(self: Any, caller: str) -> None:
        return None

    monkeypatch.setattr(RateLimiter, "start_run", mutated_start_run)
    try:
        message = must_fail(
            ratelimit_tests.test_the_slot_is_held_until_the_run_really_ends_not_when_the_client_gives_up
        )
    finally:
        # The inner test stops before releasing its held run, so release it here.
        FakeRunner.release_every_held_run()
    assert "the abandoned run still holds its slot" in message


# ----------------------------------------------------------------- 3. http/pool.py


def test_building_a_client_outside_the_lock_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: look up and build without holding the lock, so two threads can both build.

    -   with self._lock:
    -       ...
    -       client = factory()
    +   client = self._clients.get(name)         # <-- the mutation: no lock around check-then-build
    +   if client is None:
    +       client = factory()

    The 1 ms pause stands in for the work a real factory does (it constructs an `httpx.Client` and
    `mkdir`s a cache directory), which is the window a missing lock leaves open.
    """

    def mutated_get(self: Any, name: str, factory: Callable[[], Any]) -> Any:
        if not name:
            raise ValueError("a pool slot needs a name")
        client = self._clients.get(name)
        if client is None:
            time.sleep(0.001)
            client = factory()
            self._clients[name] = client
        return client

    monkeypatch.setattr(HttpClientPool, "get", mutated_get)
    message = must_fail(pool_tests.test_eight_threads_asking_at_once_build_exactly_one_client)
    assert "the factory ran" in message

    # The blast radius, measured rather than asserted by name: this mutation drops the lock, so the
    # two "a closed pool hands out nothing" tests go with it. Anything less would mean the mutation
    # was not really applied; anything that broke every test would mean the mutation was too blunt.
    failed, ran = failures_in(pool_tests)
    assert 2 <= len(failed) < ran, f"{len(failed)} of {ran} failed: {failed}"
    assert "test_a_pool_that_is_closing_hands_out_nothing_either" in failed


# -------------------------------------------------------------------- 4. viz/


def test_a_caption_that_drops_the_evidence_tier_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: `build_caption` names the source and stops, leaving the tier out of every chart.

    -   parts = [f"Source: {source}.", f"Evidence tier: {tier_wording(tier)}."]
    +   parts = [f"Source: {source}."]            # <-- the mutation
    """

    def mutated_build_caption(source: str, tier: str, extra: Any = ()) -> str:
        parts = [f"Source: {source or 'not stated by the source'}."]
        parts.extend(part.strip() for part in extra if part and part.strip())
        return " ".join(parts)

    monkeypatch.setattr(viz_data, "build_caption", mutated_build_caption)
    must_fail(
        lambda: viz_data_tests.test_every_caption_names_the_source_and_the_evidence_tier("volcano_spec")
    )


def test_an_empty_axis_drawn_instead_of_the_no_data_panel_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MUTATION: `_draw_no_data` draws nothing, so an empty result renders as a bare axis.

    -   axes.text(0.5, 0.5, "No data to plot. ...")
    +   return                                   # <-- the mutation

    This is the failure the panel exists to prevent: an empty axis reads as "measured, and zero".
    """

    def mutated_draw_no_data(spec: Any, axes: Any) -> None:
        return None

    monkeypatch.setattr(viz_render, "_draw_no_data", mutated_draw_no_data)
    must_fail(viz_render_tests.test_a_spec_with_no_points_renders_the_no_data_panel)


# ------------------------------------------------- 5. the cost of a run (orchestrator/models.py)


def test_an_unknown_price_counted_as_free_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """MUTATION: a model with no price on file contributes $0.00 instead of making the cost unknown.

    -   if cost is None:
    -       return None
    +   total += cost or 0.0                     # <-- the mutation: unknown reads as free

    Agent 19 treats an unknown cost as the budget exceeded (fail closed). This mutation is the
    fail-open direction, and it is invisible in any test that only uses priced models.
    """

    real_call_cost = orchestrator_models.call_cost_usd

    def mutated_call_cost(model: Any, usage: Any, prices: Any) -> float:
        # The mutation proper: an unknown price reads as free instead of poisoning the total.
        cost = real_call_cost(model, usage, prices)
        return 0.0 if cost is None else cost

    # Since T15 both callers price through the one helper, `orchestrator.models.step_usage`, which
    # reads `call_cost_usd` from its own module globals -- so patching that one name mutates the
    # cost path of the API and the specialist adapter together. (Before T15 this patched
    # `estimate_cost` in two module namespaces; `adapters` no longer imports it at all.)
    monkeypatch.setattr(orchestrator_models, "call_cost_usd", mutated_call_cost)

    must_fail(pricing_tests.test_one_unpriced_model_makes_the_whole_cost_unknown)
    must_fail(pricing_tests.test_a_price_table_with_no_entry_at_all_gives_an_unknown_cost)


def test_the_mutation_harness_restores_everything_it_patched() -> None:
    """After the mutations above, the real behaviour must be back -- or this file poisons the suite."""
    store = auth_module.ApiKeyStore.parse(f"vercel-ui:{'k' * 40}")
    assert store.caller_for("k" * 40) == "vercel-ui"

    limiter = RateLimiter()
    limiter.start_run("a")
    assert limiter.running("a") == 1
    limiter.finish_run("a")
    assert limiter.running("a") == 0

    pool = HttpClientPool()
    sentinel = object()
    assert pool.get("genomics", lambda: sentinel) is sentinel
    pool.close()

    assert "Evidence tier:" in viz_data.build_caption("a source", "database")
    assert orchestrator_models.estimate_cost({"no-such-model": {"input_tokens": 1}}, {}) is None
    assert orchestrator_models.call_cost_usd("no-such-model", {"input_tokens": 1}, {}) is None
    assert FakeRunner.live_gates == [] or all(
        isinstance(gate, threading.Event) for gate in FakeRunner.live_gates
    )
