"""Fixtures for the bioagents.singlecell tests (contract 15.5, 15.7, 15.8).

No network, no API key, no real sleeping: CELLxGENE, the asset host, HGNC and GTEx are all answered by
`httpx.MockTransport`, H5AD files are tiny synthetic files written into `tmp_path`, and time is a fake clock.
"""
from __future__ import annotations

import socket
from typing import Any

import pytest

from bioagents.config import Settings


class FakeTime:
    """Injectable clock and sleep: sleeping advances the clock instantly and is recorded."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Stamp:
    """A wall clock for LRU stamps that ticks by one on every read."""

    def __init__(self, start: float = 1_000_000.0) -> None:
        self.value = start

    def __call__(self) -> float:
        self.value += 1.0
        return self.value


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: opening a real socket fails loudly."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a single-cell test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def stamp() -> Stamp:
    return Stamp()


@pytest.fixture
def settings() -> Settings:
    return Settings()
