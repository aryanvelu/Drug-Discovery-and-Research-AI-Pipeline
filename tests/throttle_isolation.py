"""One autouse fixture that gives each test a clean process-wide request throttle.

`src/bioagents/genomics/throttle.py` holds **one** `HostThrottle` for the process, shared by every
client built on the default clock (the genomics, literature and structure clients among them). That
is deliberate -- the polite interval this project promises NCBI and the EBI is per host, not per
client object -- but it makes the shared last-request times outlive a test: a test using the real
clock and a real `time.sleep` then waits out an interval another test's request started, and the
suite's duration depends on the order its files happen to run in.

`reset_shared_throttle()` is what the module documents as the fix, so it is called before and after
**every test in the suite**. Clients hold a reference to the singleton rather than a copy, so one
reset is visible to clients built before it as well as after, and a client that injected its own
clock is on a private throttle and is unaffected either way.

Scope, and why it is the whole suite. This fixture was imported by three per-package conftests --
genomics, literature and structure -- on the reasoning that only those packages build clients on the
default clock. That reasoning does not hold: the state being reset is *process-wide*, so a test
anywhere (an API test that wires a real client, a CLI test, a new package added later) can both
leave a host marked and inherit one, and the only package-scoped reset is one that silently does not
cover the test that needs it. It is therefore registered once at the root of `testpaths`, in
`tests/conftest.py`, where pytest applies it to every test collected.

Defined here and imported there, rather than written out in the conftest: a guard or a fixture
duplicated across files gets fixed in one copy and left wrong in the others (CLAUDE.md
18.19 / 18.27 / 18.34). The one import is::

    from tests.throttle_isolation import fresh_shared_throttle  # noqa: F401
"""
from __future__ import annotations

from collections.abc import Iterator

import pytest

from bioagents.genomics.throttle import reset_shared_throttle


@pytest.fixture(autouse=True)
def fresh_shared_throttle() -> Iterator[None]:
    """Start and end every test with no host holding a slot on the process-wide throttle."""
    reset_shared_throttle()
    yield
    reset_shared_throttle()
