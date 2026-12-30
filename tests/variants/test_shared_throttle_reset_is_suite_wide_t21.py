"""The process-wide throttle is reset between tests **here too**, in a package that had no reset (T21 f3).

`reset_shared_throttle()` was autouse in three per-package conftests -- genomics, literature and
structure. The state it resets is process-wide, so every other package (this one included) could leave a
host marked on the shared clock and inherit one from an earlier test. Two ways that bites: a test using
the real clock and a real `time.sleep` waits out an interval it never started, and a test asserting that
a request was spaced passes because of someone else's request rather than its own.

This file lives in `tests/variants/` on purpose: it is one of the packages that had no reset, and its
clients (`GnomadHTTPClient` and the rest, all `GenomicsHTTPClient` subclasses) are on the shared clock
whenever they are built without an injected one. The reset now comes from the root `tests/conftest.py`,
so the proof is that these tests pass *where they are*, with nothing imported into this package.

Order matters: the first test marks a host, the second asserts the mark is gone. Pytest runs a file's
tests in definition order, and the second test skips rather than lies if a `-k` selection runs it alone.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.throttle import HostThrottle, shared_throttle

#: A host no client in this repo can reach, so nothing but this file can mark it.
HOST = "t21-throttle-leak-check.invalid"
OTHER_HOST = "t21-throttle-spacing-check.invalid"

#: Set by the marking test, so the checking test can tell "reset worked" from "never ran".
_MARKED: list[str] = []


def test_a_request_marks_the_host_on_the_shared_throttle() -> None:
    """Take a slot on the process-wide clock, exactly as a real client's request would."""
    shared_throttle().wait_for_slot(HOST, 0.0, sleep=lambda _seconds: None)
    _MARKED.append(HOST)

    assert shared_throttle().last_request_at(HOST) is not None


def test_the_next_test_in_this_package_does_not_inherit_that_mark() -> None:
    """The leak the finding describes: without a suite-wide reset this host is still marked here."""
    if not _MARKED:
        pytest.skip("ordering: the test that marks the host did not run in this selection")

    assert shared_throttle().last_request_at(HOST) is None, (
        "the shared throttle still holds a host marked by an earlier test in this package: the autouse "
        "reset of tests/throttle_isolation.py is not reaching tests/variants/"
    )


def test_this_package_leaves_no_mark_for_the_next_one() -> None:
    """The same leak in the other direction: what this file marks must not escape the file either."""
    shared_throttle().wait_for_slot(OTHER_HOST, 0.0, sleep=lambda _seconds: None)

    assert shared_throttle().last_request_at(OTHER_HOST) is not None


def test_the_mark_from_the_previous_test_is_gone_too() -> None:
    """Teardown and setup both reset, so neither order of fixture teardown can leave it behind."""
    assert shared_throttle().last_request_at(OTHER_HOST) is None


# --------------------------------------- accepted twin: a clean clock is not a disabled one


def test_the_reset_does_not_stop_the_throttle_spacing_requests() -> None:
    """The over-wide direction: a reset per test must not turn request spacing off.

    Same shape as the leak tests -- two `wait_for_slot` calls on the shared throttle -- but **inside one
    test**, where the spacing this project promises NCBI and the EBI is exactly what must still happen.
    The second call has to wait out nearly the whole interval.
    """
    slept: list[float] = []
    throttle = shared_throttle()

    throttle.wait_for_slot(OTHER_HOST, 5.0, sleep=slept.append)  # first request to this host: free
    throttle.wait_for_slot(OTHER_HOST, 5.0, sleep=slept.append)  # second: must wait

    assert len(slept) == 1
    assert 4.0 < slept[0] <= 5.0


def test_a_client_on_its_own_clock_is_unaffected_by_the_reset() -> None:
    """An injected clock means a private throttle, which the suite-wide reset never touches."""
    private = HostThrottle(clock=lambda: 1000.0)
    private.wait_for_slot(HOST, 0.0, sleep=lambda _seconds: None)

    assert private.last_request_at(HOST) == 1000.0
    assert shared_throttle().last_request_at(HOST) is None  # the shared one was not marked
