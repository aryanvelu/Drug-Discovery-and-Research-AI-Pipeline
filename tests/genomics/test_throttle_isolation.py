"""The autouse fixture that keeps one test's requests out of the next test's clock.

`shared_throttle()` is one object for the whole process, so without a reset a test that uses the real
clock waits out an interval a request from an earlier test started. `tests/throttle_isolation.py`
holds the fixture; these tests are its evidence, because a fixture nothing checks is a fixture that
can quietly stop working (docs/BENCHMARKS.md section 6).

The accepted twin is in here too: resetting must not stop the throttle spacing requests *within* a
test, which is the behaviour the project promises NCBI and the EBI.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.throttle import (
    HostThrottle,
    reset_shared_throttle,
    shared_throttle,
    throttle_for_clock,
)

HOST = "eutils.ncbi.nlm.nih.gov"
OTHER_HOST = "rest.uniprot.org"


def _no_sleep(_seconds: float) -> None:
    """Take the slot without waiting: these tests are about the bookkeeping, not the waiting."""


def test_the_fixture_has_already_cleared_the_shared_clock_before_this_test_runs() -> None:
    """Whichever test ran first, this one starts with no host holding a slot."""
    assert shared_throttle().last_request_at(HOST) is None
    assert shared_throttle().last_request_at(OTHER_HOST) is None
    shared_throttle().wait_for_slot(HOST, 0.0, sleep=_no_sleep)
    assert shared_throttle().last_request_at(HOST) is not None


def test_the_shared_clock_is_clear_again_in_the_next_test() -> None:
    """The twin of the test above: it took a slot on HOST, and this test does not see it."""
    assert shared_throttle().last_request_at(HOST) is None
    shared_throttle().wait_for_slot(OTHER_HOST, 0.0, sleep=_no_sleep)
    assert shared_throttle().last_request_at(OTHER_HOST) is not None


def test_a_reset_is_visible_through_a_reference_taken_before_it() -> None:
    """Clients hold the singleton itself, not a copy, so a reset reaches a client built earlier."""
    held_by_a_client = shared_throttle()
    held_by_a_client.wait_for_slot(HOST, 0.0, sleep=_no_sleep)
    assert held_by_a_client.last_request_at(HOST) is not None

    reset_shared_throttle()

    assert held_by_a_client.last_request_at(HOST) is None
    assert shared_throttle() is held_by_a_client


def test_a_client_on_an_injected_clock_keeps_its_own_throttle() -> None:
    """A fake clock and `time.monotonic` measure different things, so they must not share a table."""
    private = throttle_for_clock(lambda: 1_000.0)
    assert private is not shared_throttle()
    private.wait_for_slot(HOST, 0.0, sleep=_no_sleep)
    assert private.last_request_at(HOST) is not None
    assert shared_throttle().last_request_at(HOST) is None, "the shared clock stays untouched"
    reset_shared_throttle()
    assert private.last_request_at(HOST) is not None, "a reset of the shared clock is not a reset of this one"


def test_resetting_does_not_stop_the_throttle_spacing_requests_within_a_test() -> None:
    """The accepted twin: isolation between tests must not cost the spacing we promise third parties."""
    slept: list[float] = []
    now = [1_000.0]
    throttle = HostThrottle(lambda: now[0])

    throttle.wait_for_slot(HOST, 0.34, sleep=slept.append)
    assert slept == [], "the first request to a host waits for nothing"
    throttle.wait_for_slot(HOST, 0.34, sleep=slept.append)
    # approx: the wait is `last + interval - now` on a clock reading about 1000, so the subtraction
    # loses the last bits (0.34000000000003183 here). Comparing it exactly is what the repo has been
    # bitten by twice.
    assert slept == [pytest.approx(0.34)], "the second is spaced by the full interval"
    throttle.wait_for_slot(OTHER_HOST, 0.34, sleep=slept.append)
    assert slept == [pytest.approx(0.34)], "another host has its own clock and is not made to wait"
