"""Fixtures for the bioagents.transcripts tests (docs/CONTRACT.md 15.0, 15.3, 15.7, 15.8).

No network, no API key, no LLM and no real sleeping: Ensembl, NCBI MANE and HGNC are served by
`httpx.MockTransport`, and the clients get a fake clock whose sleep only advances the clock. A real socket
raises immediately.
"""
from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.transcripts.background import CACHE_FILE, background_from_texts
from bioagents.transcripts.ensembl import make_transcripts_client
from bioagents.transcripts.mane import GTF_FILE, RNA_FASTA_FILE, SUMMARY_FILE
from bioagents.transcripts.models import Background
from tests.transcripts.helpers import MANE_ENSEMBL_RELEASE, Router, standard_texts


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


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: opening a real socket fails loudly."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a transcripts test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def make_client(fake_time: FakeTime) -> Iterator[Callable[..., tuple[GenomicsHTTPClient, Router]]]:
    """Factory: make_client(routes) -> (transcripts client limited to this piece's hosts, router)."""
    created: list[GenomicsHTTPClient] = []

    def _make(routes: Any = None, *, cache_dir: Path | None = None) -> tuple[GenomicsHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        client = make_transcripts_client(
            cache_dir,
            transport=httpx.MockTransport(router),
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,
        )
        created.append(client)
        return client, router

    yield _make
    for client in created:
        client.close()


@pytest.fixture
def make_identity_client(fake_time: FakeTime) -> Iterator[Callable[..., tuple[GenomicsHTTPClient, Router]]]:
    """Factory: an HGNC-capable client (the genomics allow-list), as the tools' `identity_http`."""
    created: list[GenomicsHTTPClient] = []

    def _make(routes: Any = None) -> tuple[GenomicsHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        client = GenomicsHTTPClient(
            None,
            transport=httpx.MockTransport(router),
            min_interval_s=0.0,
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,
        )
        created.append(client)
        return client, router

    yield _make
    for client in created:
        client.close()


def standard_background() -> Background:
    summary, fasta, gtf = standard_texts()
    return background_from_texts(
        summary, fasta, gtf,
        source_files={SUMMARY_FILE: "a" * 64, RNA_FASTA_FILE: "b" * 64, GTF_FILE: "c" * 64},
        mane_ensembl_release=MANE_ENSEMBL_RELEASE,
    )


@pytest.fixture
def background() -> Background:
    """The background built from the standard synthetic MANE set (T1 and T2 kept, eight excluded)."""
    return standard_background()


@pytest.fixture
def background_dir(tmp_path: Path, background: Background) -> Path:
    """A background directory with a valid cached background already in it (no MANE download needed)."""
    directory = tmp_path / "transcripts-background"
    directory.mkdir()
    (directory / CACHE_FILE).write_text(background.model_dump_json(), encoding="utf-8")
    return directory
