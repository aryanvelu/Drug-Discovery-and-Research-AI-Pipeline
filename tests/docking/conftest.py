"""Fixtures for the bioagents.docking tests: no network, no API key, no database, no real Vina.

* Every HTTP call (UniProt for the numbering guard, PDBe for the SIFTS mapping) goes through
  `httpx.MockTransport` with the seeded `Api` of `tests/structure/conftest.py`, and a socket guard makes a
  real connection fail loudly.
* The AutoDock Vina binary does not exist on this machine, so `FakeVina` is injected through the `runner`
  parameter that `vina.py` exposes for exactly this purpose. The "binary" is an executable file in
  `tmp_path` that is never run: `check_binary` only stats it and checks the executable bit.
* `_VERSION_CACHE` in `bioagents.docking.vina` is module-level and keyed by (path, size, mtime), so it is
  cleared between tests: a cached version string would hide a missing `--version` call.
* Coordinates come only from a file a test wrote, handed over by `FakeStore`, which is how the real
  `StructureFileStore` hands them over. No test ever gives the code under test a path of its own choosing.
"""
from __future__ import annotations

import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.docking import vina as vina_module
from bioagents.docking.models import is_overclaim
from bioagents.docking.vina import DockingWorkspace
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.sinks import MemorySink
from bioagents.structure.sources import StructureHttp
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry

from tests.docking import helpers as h
from tests.structure.conftest import Api, seed_geometry

CONTACT = "tester@example.org"


class FakeTime:
    """Injectable clock and sleep: sleeping advances the clock instantly and is recorded."""

    def __init__(self, start: float = 1000.0, step: float = 0.0) -> None:
        self.now = start
        self.step = step
        self.sleeps: list[float] = []

    def clock(self) -> float:
        value = self.now
        self.now += self.step
        return value

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket in a docking test fails instead of reaching UniProt, PDBe or RCSB."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a docking test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture(autouse=True)
def _clear_version_cache() -> Iterator[None]:
    """The engine version is cached per binary file; a stale entry would hide a missing --version call."""
    vina_module._VERSION_CACHE.clear()
    yield
    vina_module._VERSION_CACHE.clear()


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def api() -> Api:
    """UniProt, PDBe, AFDB and RCSB, seeded with the GBA1 numbering and SIFTS fixtures of 14.1/14.2."""
    return seed_geometry(Api().seed_proteins().seed_gba_structures())


@pytest.fixture
def http(api: Api, fake_time: FakeTime) -> Iterator[StructureHttp]:
    """A StructureHttp talking only to the seeded in-memory API."""
    client = StructureHttp(
        CONTACT,
        transport=httpx.MockTransport(api),
        min_interval_s=0.0,
        sleep=fake_time.sleep,
        clock=fake_time.clock,
        rng=lambda: 0.5,
    )
    yield client
    client.close()


@pytest.fixture
def binary(tmp_path: Path) -> Path:
    """An executable file standing in for the Vina binary. It is stat-ed, never executed."""
    path = tmp_path / "vina_1.2.7_fake"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    path.chmod(0o755)
    return path


@pytest.fixture
def receptor_file(tmp_path: Path) -> Path:
    """The 1OGS-like coordinate file: protein, a co-crystallised ligand, waters, an ion and additives."""
    return h.write_experimental(tmp_path / "fetched")


@pytest.fixture
def predicted_file(tmp_path: Path) -> Path:
    """The AlphaFold-like coordinate file, numbered on the UniProt canonical sequence."""
    return h.write_predicted(tmp_path / "fetched")


@pytest.fixture
def store(receptor_file: Path) -> h.FakeStore:
    """A store holding the experimental receptor, resolved by kind + identifier as the real one is."""
    return h.FakeStore(h.experimental_hit(), receptor_file)


@pytest.fixture
def predicted_store(predicted_file: Path) -> h.FakeStore:
    """A store holding the predicted receptor."""
    return h.FakeStore(h.predicted_hit(), predicted_file)


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def step_logger(sink: MemorySink) -> StepLogger:
    """One logger for one run, with a clock that advances 0.25 s per reading so durations are assertable."""
    ticks = FakeTime(start=0.0, step=0.25)
    return StepLogger("run-docking-1", [sink], clock=ticks.clock)


@pytest.fixture
def make_workspace(
    tmp_path: Path, http: StructureHttp, binary: Path
) -> Callable[..., DockingWorkspace]:
    """Factory: make_workspace(store, runner=..., **kwargs) -> DockingWorkspace rooted in tmp_path."""
    counter = {"n": 0}

    def _make(store: Any, *, runner: Any, settings: Settings | None = None, **kwargs: Any) -> DockingWorkspace:
        counter["n"] += 1
        root = tmp_path / f"work{counter['n']}"
        chosen = settings or Settings()
        return DockingWorkspace(
            http,
            store,
            root,
            binary=kwargs.pop("binary", binary),
            exhaustiveness=kwargs.pop("exhaustiveness", chosen.vina_exhaustiveness),
            seed=kwargs.pop("seed", chosen.vina_seed),
            timeout_s=kwargs.pop("timeout_s", chosen.vina_timeout_s),
            padding_a=kwargs.pop("padding_a", chosen.vina_box_padding_a),
            redock_rmsd_max_a=kwargs.pop("redock_rmsd_max_a", chosen.redock_rmsd_max_a),
            runner=runner,
            **kwargs,
        )

    return _make


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-docking-1", settings=Settings())


def registry_of(tools: Any) -> ToolRegistry:
    """A registry holding these tools, so arguments go through the same validation the agent loop uses."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def content_of(result: Any) -> Any:
    """The parsed JSON a tool put in front of the model."""
    return json.loads(result.content)


def overclaims_in(value: Any, *, path: str = "") -> list[str]:
    """Every forbidden word found in the strings of a nested structure, with where it was found."""
    found: list[str] = []
    if isinstance(value, str):
        word = is_overclaim(value)
        if word is not None:
            found.append(f"{path or '<root>'}: {word!r} in {value[:120]!r}")
    elif isinstance(value, dict):
        for key, item in value.items():
            found.extend(overclaims_in(item, path=f"{path}.{key}" if path else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(overclaims_in(item, path=f"{path}[{index}]"))
    return found
