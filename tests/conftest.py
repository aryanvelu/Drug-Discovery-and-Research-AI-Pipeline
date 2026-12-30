"""Fixtures that apply to the whole suite, not to one package.

Only one thing lives here so far: the autouse reset of the **process-wide** request throttle
(`src/bioagents/genomics/throttle.py` holds one `HostThrottle` for the process, shared by every client
built on the default clock). It used to be imported by three per-package conftests -- genomics,
literature and structure -- which left every other package able to inherit a host's last-request time
from an earlier test and then either wait it out with a real `time.sleep` or pass for the wrong reason.
Process-wide state needs a process-wide reset, so the fixture is registered here, at the root of
`testpaths`, where pytest applies it to every test in the suite.

Defined once in `tests/throttle_isolation.py` and imported, rather than written out again: a fixture
copied into several conftests gets fixed in one copy and left wrong in the others (CLAUDE.md
18.19 / 18.27 / 18.34).
"""
from __future__ import annotations

from tests.throttle_isolation import fresh_shared_throttle  # noqa: F401
