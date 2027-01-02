"""Fixtures that apply to the whole suite, not to one package.

Two things live here. The first is the autouse reset of the **process-wide** request throttle
(`src/bioagents/genomics/throttle.py` holds one `HostThrottle` for the process, shared by every client
built on the default clock). It used to be imported by three per-package conftests -- genomics,
literature and structure -- which left every other package able to inherit a host's last-request time
from an earlier test and then either wait it out with a real `time.sleep` or pass for the wrong reason.
Process-wide state needs a process-wide reset, so the fixture is registered here, at the root of
`testpaths`, where pytest applies it to every test in the suite.

Defined once in `tests/throttle_isolation.py` and imported, rather than written out again: a fixture
copied into several conftests gets fixed in one copy and left wrong in the others (CLAUDE.md
18.19 / 18.27 / 18.34).

The second is the autouse refusal to build the gene prefetch's real HTTP clients, for the same reason:
whether a report prefetches is decided by whether its run owns a shared client pool, which is the
production configuration, so a test that builds one would really ask five sources about whatever gene its
question names. The condition lives in one place here rather than in each report test.
"""
from __future__ import annotations

import pytest

from bioagents.sources import prefetch as _prefetch
from tests.throttle_isolation import fresh_shared_throttle  # noqa: F401


@pytest.fixture(autouse=True)
def no_real_prefetch_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test builds the prefetch's pooled source clients, so no test can prefetch a gene for real.

    `GenePrefetch` takes its clients as an argument, so the prefetch's own tests pass fakes and are not
    affected. A report test that reaches here gets no prefetch and one logged warning, which is the safe
    direction: the specialists fetch for themselves, exactly as they did before the prefetch existed.
    """
    def refuse(_deps: object) -> None:
        raise AssertionError("a test must not build the prefetch's real source clients (pass clients=)")

    monkeypatch.setattr(_prefetch, "_build_clients", refuse)
