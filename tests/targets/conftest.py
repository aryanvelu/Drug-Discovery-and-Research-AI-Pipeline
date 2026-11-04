"""Fixtures for the bioagents.targets tests: no network, no API key, no database, no real sleeping.

Both HTTP clients go through `httpx.MockTransport` and a socket guard makes a real connection fail loudly.
Time is a fake clock that only moves when the code under test sleeps, so the retry schedule can be
asserted exactly and a 500 does not cost the suite thirty seconds.

Two clients, because the code needs two: `ot_http` is the Open Targets client, whose host allow-list holds
that one host, and `identity_http` is the shared genomics client that reaches HGNC for gene identity.
`make_target_tools` refuses to mix them up, which is itself asserted.
"""
from __future__ import annotations

import json
import socket
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.genomics.cache import ALLOWED_HOSTS, GenomicsHTTPClient
from bioagents.llm.retry import RetryPolicy
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.sinks import MemorySink
from bioagents.targets.opentargets import OpenTargetsHTTPClient, opentargets_http_client
from bioagents.targets.tools import make_target_tools
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry

from tests.genomics.helpers import Router, hgnc_docs, hgnc_gene, json_response
from tests.targets import payloads as p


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
    """Safety net: a real socket in a targets test fails instead of reaching Open Targets or HGNC."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a targets test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def api() -> p.OpenTargetsApi:
    """The Open Targets endpoint, seeded with the live-verified APOE and Alzheimer fixtures."""
    return p.OpenTargetsApi()


@pytest.fixture
def make_ot_http(fake_time: FakeTime) -> Iterator[Callable[..., OpenTargetsHTTPClient]]:
    """Factory: make_ot_http(api, **kwargs) -> OpenTargetsHTTPClient talking only to that in-memory API."""
    created: list[OpenTargetsHTTPClient] = []

    def _make(handler: Any, **kwargs: Any) -> OpenTargetsHTTPClient:
        kwargs.setdefault("min_interval_s", 0.0)
        kwargs.setdefault("retry", RetryPolicy(max_attempts=2, base_delay_s=1.0))
        client = opentargets_http_client(
            kwargs.pop("cache", None),
            transport=httpx.MockTransport(handler),
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,
            **kwargs,
        )
        created.append(client)
        return client

    yield _make
    for client in created:
        client.close()


@pytest.fixture
def ot_http(make_ot_http: Callable[..., OpenTargetsHTTPClient], api: p.OpenTargetsApi) -> OpenTargetsHTTPClient:
    """An Open Targets client wired to the seeded endpoint."""
    return make_ot_http(api)


APOE_HGNC_ROUTES: dict[str, Any] = {
    "rest.genenames.org/fetch/symbol": json_response(
        hgnc_docs(
            hgnc_gene(
                symbol=p.APOE_SYMBOL,
                hgnc_id=p.APOE_HGNC,
                ensembl_id=p.APOE_ENSEMBL,
                prev_symbol=None,
                alias_symbol=("AD2",),
            )
        )
    ),
}


@pytest.fixture
def make_identity_http(fake_time: FakeTime) -> Iterator[Callable[..., tuple[GenomicsHTTPClient, Router]]]:
    """Factory: make_identity_http(routes) -> (shared genomics client, router) for HGNC lookups."""
    created: list[GenomicsHTTPClient] = []

    def _make(routes: Any = None, **kwargs: Any) -> tuple[GenomicsHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(dict(routes or APOE_HGNC_ROUTES))
        client = GenomicsHTTPClient(
            None,
            transport=httpx.MockTransport(router),
            retry=kwargs.pop("retry", RetryPolicy(max_attempts=2, base_delay_s=1.0)),
            min_interval_s=kwargs.pop("min_interval_s", 0.0),
            allowed_hosts=kwargs.pop("allowed_hosts", ALLOWED_HOSTS),
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,
            **kwargs,
        )
        created.append(client)
        return client, router

    yield _make
    for client in created:
        client.close()


@pytest.fixture
def identity_http(
    make_identity_http: Callable[..., tuple[GenomicsHTTPClient, Router]]
) -> GenomicsHTTPClient:
    """A genomics client that resolves APOE through HGNC and nothing else."""
    client, _router = make_identity_http()
    return client


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def make_registry(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient
) -> Callable[..., ToolRegistry]:
    """Factory: make_registry(settings=..., logger_factory=...) -> a registry over the three tools."""

    def _make(**kwargs: Any) -> ToolRegistry:
        registry = ToolRegistry()
        for tool in make_target_tools(ot_http, identity_http, **kwargs):
            registry.register(tool)
        return registry

    return _make


@pytest.fixture
def registry(make_registry: Callable[..., ToolRegistry]) -> ToolRegistry:
    return make_registry()


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-targets-1", settings=Settings())


def logger_factory_for(sink: MemorySink) -> Callable[[str], StepLogger]:
    """A factory that builds one StepLogger per run id, as contract 15.10 requires."""
    built: dict[str, StepLogger] = {}

    def _factory(run_id: str) -> StepLogger:
        return built.setdefault(run_id, StepLogger(run_id, [sink]))

    return _factory


def content_of(result: Any) -> Any:
    """The parsed JSON a tool put in front of the model."""
    return json.loads(result.content)
