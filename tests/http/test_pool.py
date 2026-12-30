"""The shared HTTP client pool: one client per named source, closed exactly once.

The pool exists because every CLI command and every agent-19 specialist used to build its own client
and never close it (finding F3 in docs/BENCHMARKS.md). Three properties carry that:

* **exactly one client per name, however many threads ask at once** -- asserted by counting factory
  calls with eight threads released from a `threading.Barrier`, not by calling `get` twice in a row,
  which would pass even with no lock at all (BENCHMARKS.md section 6: a test that cannot fail is
  worse than none);
* **the pool builds nothing itself** -- what comes back is the factory's own object, by identity, so
  the clients keep the cache, allow-list, throttle and retry policy they always had;
* **a close happens once, after the last lease** -- one run can never close a client another run is
  still using, and one client that refuses to close cannot keep the others open.

No sockets: the "clients" here are plain objects that record being closed. `httpx.Client` is not
needed to test lifetime, and using one would open real connection pools in a unit test.
"""
from __future__ import annotations

import threading
from typing import Any

import pytest

from bioagents.http.pool import HttpClientPool, PoolClosedError


class FakeClient:
    """Stands in for an `httpx.Client`: it records being closed, and can refuse to close."""

    def __init__(self, name: str, *, close_raises: bool = False) -> None:
        self.name = name
        self.closes = 0
        self._close_raises = close_raises

    def close(self) -> None:
        self.closes += 1
        if self._close_raises:
            raise RuntimeError(f"the {self.name!r} socket would not close")

    def __repr__(self) -> str:  # pragma: no cover - only for a failure message
        return f"FakeClient({self.name!r}, closes={self.closes})"


class CountingFactory:
    """A factory that counts its calls and hands back a new client each time it is called."""

    def __init__(self, name: str = "genomics", *, close_raises: bool = False) -> None:
        self.name = name
        self.calls = 0
        self.built: list[FakeClient] = []
        self._close_raises = close_raises
        self._lock = threading.Lock()

    def __call__(self) -> FakeClient:
        with self._lock:
            self.calls += 1
        client = FakeClient(f"{self.name}-{self.calls}", close_raises=self._close_raises)
        self.built.append(client)
        return client


# ------------------------------------------------------------------------------ one per name


def test_a_client_is_built_once_and_the_same_object_comes_back_afterwards() -> None:
    pool = HttpClientPool()
    factory = CountingFactory()
    first = pool.get("genomics", factory)
    for _ in range(10):
        assert pool.get("genomics", factory) is first
    assert factory.calls == 1
    assert pool.names == ("genomics",)


def test_the_pool_returns_the_factorys_own_object_and_constructs_nothing_itself() -> None:
    """Identity, not equality: the client must be the one the agent's own wiring built."""
    pool = HttpClientPool()
    sentinel = object()
    assert pool.get("structure", lambda: sentinel) is sentinel


def test_two_names_get_two_clients() -> None:
    pool = HttpClientPool()
    factory = CountingFactory()
    genomics = pool.get("genomics", factory)
    variants = pool.get("variants", factory)
    assert genomics is not variants
    assert factory.calls == 2
    assert pool.names == ("genomics", "variants"), "names come back in build order"


def test_a_slot_needs_a_name() -> None:
    pool = HttpClientPool()
    with pytest.raises(ValueError):
        pool.get("", CountingFactory())


def test_eight_threads_asking_at_once_build_exactly_one_client() -> None:
    """The factory runs under the pool's lock, so this must hold however the threads interleave.

    The barrier is what makes the test able to fail: all eight threads are inside `get` at the same
    moment, which is the only arrangement in which a missing lock produces two clients.
    """
    pool = HttpClientPool()
    factory = CountingFactory()
    threads_count = 8
    barrier = threading.Barrier(threads_count)
    lock = threading.Lock()
    handed_out: list[Any] = []

    def ask() -> None:
        barrier.wait(timeout=10)
        client = pool.get("genomics", factory)
        with lock:
            handed_out.append(client)

    threads = [threading.Thread(target=ask, name=f"ask-{index}") for index in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert factory.calls == 1, f"the factory ran {factory.calls} times, so the pool built {factory.calls} clients"
    assert len(handed_out) == threads_count
    assert len({id(client) for client in handed_out}) == 1, "every thread must hold the same client"
    assert pool.names == ("genomics",)


def test_eight_threads_asking_for_eight_names_build_one_client_each() -> None:
    """The accepted twin for the lock: it must not serialise different names into one client."""
    pool = HttpClientPool()
    factory = CountingFactory()
    barrier = threading.Barrier(8)

    def ask(name: str) -> None:
        barrier.wait(timeout=10)
        pool.get(name, factory)

    threads = [threading.Thread(target=ask, args=(f"source-{index}",)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert factory.calls == 8
    assert sorted(pool.names) == [f"source-{index}" for index in range(8)]


# --------------------------------------------------------------------------------- lifetime


def test_closing_closes_every_client_once() -> None:
    pool = HttpClientPool()
    factory = CountingFactory()
    clients = [pool.get(f"source-{index}", factory) for index in range(3)]
    assert not pool.is_closed

    pool.close()

    assert pool.is_closed
    assert [client.closes for client in clients] == [1, 1, 1]
    assert pool.names == (), "a closed pool holds no clients"


def test_closing_twice_is_a_no_op() -> None:
    pool = HttpClientPool()
    client = pool.get("genomics", CountingFactory())
    pool.close()
    pool.close()
    pool.close()
    assert client.closes == 1


def test_a_lease_defers_the_close_until_it_is_released() -> None:
    pool = HttpClientPool()
    client = pool.get("genomics", CountingFactory())
    with pool.lease():
        assert pool.leases == 1
        pool.close()
        assert client.closes == 0, "a lease holder is still using this client"
        assert not pool.is_closed
    assert pool.leases == 0
    assert pool.is_closed
    assert client.closes == 1


def test_a_lease_that_ends_with_no_close_leaves_the_pool_open() -> None:
    """The accepted twin: taking and releasing a lease is not itself a close."""
    pool = HttpClientPool()
    client = pool.get("genomics", CountingFactory())
    with pool.lease():
        pass
    assert pool.leases == 0
    assert not pool.is_closed
    assert client.closes == 0
    assert pool.get("genomics", CountingFactory()) is client


def test_the_last_lease_released_is_the_one_that_closes() -> None:
    pool = HttpClientPool()
    client = pool.get("genomics", CountingFactory())
    with pool.lease():
        with pool.lease():
            assert pool.leases == 2
            pool.close()
            assert client.closes == 0
        assert client.closes == 0, "one specialist finishing must not close another's client"
    assert client.closes == 1


def test_a_lease_on_a_closed_pool_raises_before_the_block_runs() -> None:
    pool = HttpClientPool()
    client = pool.get("genomics", CountingFactory())
    pool.close()
    entered = False
    with pytest.raises(PoolClosedError):
        with pool.lease():
            entered = True
    assert not entered, "the block must not run against a closed pool"
    assert client.closes == 1


def test_a_lease_released_by_an_exception_still_closes_the_pool() -> None:
    pool = HttpClientPool()
    client = pool.get("genomics", CountingFactory())
    boom = RuntimeError("the specialist failed")
    with pytest.raises(RuntimeError) as raised:
        with pool.lease():
            pool.close()
            raise boom
    assert raised.value is boom
    assert pool.is_closed
    assert client.closes == 1


def test_after_close_nothing_new_is_handed_out() -> None:
    pool = HttpClientPool()
    pool.get("genomics", CountingFactory())
    pool.close()
    factory = CountingFactory()
    with pytest.raises(PoolClosedError):
        pool.get("genomics", factory)
    with pytest.raises(PoolClosedError):
        pool.get("a-new-source", factory)
    with pytest.raises(PoolClosedError):
        with pool.lease():
            pass
    assert factory.calls == 0, "a closed pool must not build anything"


def test_a_pool_that_is_closing_hands_out_nothing_either() -> None:
    """Between `close()` and the last lease being released nothing new may be taken out.

    Otherwise a client could be handed to a caller that outlives the pool, which is the lifetime bug
    this module exists to prevent.
    """
    pool = HttpClientPool()
    factory = CountingFactory()
    pool.get("genomics", factory)
    with pool.lease():
        pool.close()
        with pytest.raises(PoolClosedError):
            pool.get("genomics", factory)
        with pytest.raises(PoolClosedError):
            with pool.lease():
                pass
    assert factory.calls == 1


def test_a_client_that_will_not_close_does_not_stop_the_others_closing() -> None:
    pool = HttpClientPool()
    good_before = pool.get("first", CountingFactory("first"))
    stubborn = pool.get("stubborn", CountingFactory("stubborn", close_raises=True))
    good_after = pool.get("last", CountingFactory("last"))

    pool.close()        # never raises: shutting down, one stuck socket must not hide the others

    assert stubborn.closes == 1
    assert good_before.closes == 1
    assert good_after.closes == 1, "a client built after the stubborn one must still be closed"
    assert pool.is_closed
    assert pool.names == ()


def test_a_client_with_no_close_method_is_skipped_rather_than_crashing() -> None:
    pool = HttpClientPool()
    pool.get("plain", object)
    good = pool.get("real", CountingFactory())
    pool.close()
    assert pool.is_closed
    assert good.closes == 1


def test_the_pool_is_a_context_manager_that_closes_on_exit() -> None:
    factory = CountingFactory()
    with HttpClientPool() as pool:
        client = pool.get("genomics", factory)
        assert not pool.is_closed
    assert pool.is_closed
    assert client.closes == 1


def test_the_context_manager_closes_even_when_the_block_raises() -> None:
    factory = CountingFactory()
    pool = HttpClientPool()
    with pytest.raises(RuntimeError):
        with pool as entered:
            client = entered.get("genomics", factory)
            raise RuntimeError("the command failed")
    assert pool.is_closed
    assert client.closes == 1


def test_an_empty_pool_closes_cleanly() -> None:
    pool = HttpClientPool()
    pool.close()
    assert pool.is_closed
    assert pool.names == ()


# --------------------------------------------------------------------------------------------
# What the pool does NOT own: per-host request spacing (ticket T21 finding 2).
#
# The module docstring used to say each client kept its own per-host last-request timestamp and that
# two clients for different sources were independent. Both became false when the shared throttle
# landed, and a docstring is only worth correcting if something pins the fact it now states -- so
# these two tests are the pin. They are about `genomics.throttle`, deliberately asserted from the
# pool's own test file, because the pool's docstring is what makes the claim.


def test_two_pool_slots_share_one_per_host_clock() -> None:
    """Different sources, one process-wide throttle: the spacing is per host, not per client object."""
    from bioagents.genomics.cache import GenomicsHTTPClient
    from bioagents.genomics.throttle import shared_throttle

    host = "t21-pool-doc-check.invalid"
    with HttpClientPool() as pool:
        genomics = pool.get("genomics", GenomicsHTTPClient)
        variants = pool.get("variants", GenomicsHTTPClient)

        assert genomics is not variants  # two clients, as the pool promises
        assert genomics._throttle is variants._throttle is shared_throttle()

        # A slot taken through one client is visible to the other: that is the whole point.
        genomics._throttle.wait_for_slot(host, 0.0, sleep=lambda _seconds: None)
        assert variants._throttle.last_request_at(host) is not None


def test_a_client_with_an_injected_clock_keeps_a_private_clock() -> None:
    """The accepted twin: the shared clock is for the default clock only, so tests stay isolated.

    Same shape as the test above -- two clients, one host -- but one of them injects a clock, which
    must keep it off the shared throttle entirely. An over-wide reading of "spacing is process-wide"
    would put a fake clock's timestamps in the same dictionary as `time.monotonic`'s and compute
    nonsense waits from the mixture.
    """
    from bioagents.genomics.cache import GenomicsHTTPClient
    from bioagents.genomics.throttle import shared_throttle

    host = "t21-pool-doc-twin.invalid"
    with HttpClientPool() as pool:
        pooled = pool.get("genomics", GenomicsHTTPClient)
        injected = pool.get("fake-clock", lambda: GenomicsHTTPClient(clock=lambda: 1000.0))

        assert pooled._throttle is shared_throttle()
        assert injected._throttle is not shared_throttle()

        injected._throttle.wait_for_slot(host, 0.0, sleep=lambda _seconds: None)
        assert injected._throttle.last_request_at(host) == 1000.0
        assert pooled._throttle.last_request_at(host) is None
