"""One host's wait must not delay another host's request.

`HostThrottle` held its single process-wide lock across `time.sleep()` until 2026-12-30, so a thread
waiting out gnomAD's 6.5 s interval (`Settings.gnomad_min_interval_s`) blocked *every* other host's
request for the whole sleep, including hosts entitled to proceed immediately. With agent 19
dispatching specialists concurrently, one specialist doing k gnomAD lookups stalled every other
specialist's HTTP for roughly 6.5 s x k.

`docs/BENCHMARKS.md` section 2.2 recorded this as measured and fine. It was not: that experiment
used seven hosts on an *identical* 0.30 s interval asked *simultaneously*, and a host's first call
has no previous request to wait for -- so nothing in it ever slept. It measured a code path that
never waits and concluded waiting was harmless. These tests use the configuration that can actually
tell the difference: two hosts, **different** intervals, **staggered** arrivals, both primed so the
sleep really happens.

Both directions are asserted, because a throttle that never blocks anyone would pass the first test
and be worse than the bug:

* `test_a_slow_host_does_not_delay_a_fast_one` -- the fix.
* `test_two_requests_to_one_host_are_still_spaced` -- the accepted twin (CLAUDE.md: every guard
  needs a legitimate case asserted to pass). Deleting the throttling entirely fails this one.
"""

from __future__ import annotations

import threading
import time

from bioagents.genomics.throttle import HostThrottle

SLOW_HOST = "slow.example.org"
FAST_HOST = "fast.example.org"

#: Long enough that a cross-host block is unmistakable, short enough to keep the suite quick.
SLOW_INTERVAL_S = 0.80
FAST_INTERVAL_S = 0.05

#: Generous slack: these assertions are about a ~0.8 s difference, not about timer precision, so a
#: loaded CI box must not be able to turn a pass into a failure.
TOLERANCE_S = 0.35


def _primed() -> HostThrottle:
    """A throttle where both hosts have already been requested, so the next call really sleeps.

    This is the step BENCHMARKS 2.2 omitted. Without it `last` is None for every host and
    `wait_for_slot` returns immediately, which is why the original experiment saw no contention.
    """
    throttle = HostThrottle()
    throttle.wait_for_slot(SLOW_HOST, SLOW_INTERVAL_S)
    throttle.wait_for_slot(FAST_HOST, FAST_INTERVAL_S)
    return throttle


def test_a_slow_host_does_not_delay_a_fast_one() -> None:
    """A request to a host on a short interval proceeds on its own schedule, not the slow host's."""
    throttle = _primed()
    started = time.monotonic()
    finished_at: dict[str, float] = {}

    def request(host: str, interval_s: float, arrive_after_s: float) -> None:
        time.sleep(arrive_after_s)
        throttle.wait_for_slot(host, interval_s)
        finished_at[host] = time.monotonic() - started

    threads = [
        threading.Thread(target=request, args=(SLOW_HOST, SLOW_INTERVAL_S, 0.0)),
        threading.Thread(target=request, args=(FAST_HOST, FAST_INTERVAL_S, 0.02)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads), "a thread never returned"

    # The fast host was entitled to go at ~FAST_INTERVAL_S. Before the fix it went at ~SLOW_INTERVAL_S.
    assert finished_at[FAST_HOST] < SLOW_INTERVAL_S - TOLERANCE_S, (
        f"the fast host proceeded at {finished_at[FAST_HOST]:.2f}s; it was entitled to proceed at "
        f"~{FAST_INTERVAL_S:.2f}s and was evidently waiting behind {SLOW_HOST}, which it never touched"
    )
    # ...and the slow host still served its own full interval: the fix must not have sped it up.
    assert finished_at[SLOW_HOST] >= SLOW_INTERVAL_S - TOLERANCE_S, (
        f"the slow host proceeded at {finished_at[SLOW_HOST]:.2f}s, sooner than its own "
        f"{SLOW_INTERVAL_S:.2f}s interval allows"
    )


def test_two_requests_to_one_host_are_still_spaced() -> None:
    """The accepted twin: per-host spacing is unchanged, so the fix is not "stop throttling"."""
    throttle = HostThrottle()
    started = time.monotonic()
    throttle.wait_for_slot(SLOW_HOST, SLOW_INTERVAL_S)  # first call: nothing to wait for
    throttle.wait_for_slot(SLOW_HOST, SLOW_INTERVAL_S)  # second call: must wait the interval
    elapsed = time.monotonic() - started

    assert elapsed >= SLOW_INTERVAL_S - 0.02, (
        f"two requests to one host completed in {elapsed:.2f}s, closer together than the promised "
        f"{SLOW_INTERVAL_S:.2f}s interval -- the throttle is not throttling"
    )


def test_concurrent_requests_to_one_host_queue_rather_than_collide() -> None:
    """Two threads asking for the same host get different slots, spaced by the interval.

    This is what reserving under the lock buys. If the reservation were written after the sleep
    instead of before it, both threads would read the same `last`, both compute the same wait, and
    both proceed at once -- the exact race the original lock-across-sleep was protecting against.
    """
    throttle = HostThrottle()
    throttle.wait_for_slot(SLOW_HOST, SLOW_INTERVAL_S)  # prime
    started = time.monotonic()
    proceeded: list[float] = []
    guard = threading.Lock()

    def request() -> None:
        throttle.wait_for_slot(SLOW_HOST, SLOW_INTERVAL_S)
        with guard:
            proceeded.append(time.monotonic() - started)

    threads = [threading.Thread(target=request) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads), "a thread never returned"

    assert len(proceeded) == 2
    first, second = sorted(proceeded)
    assert second - first >= SLOW_INTERVAL_S - 0.02, (
        f"two concurrent requests to one host proceeded {second - first:.2f}s apart, closer than the "
        f"{SLOW_INTERVAL_S:.2f}s interval: they read the same slot instead of queueing"
    )
