"""Fixtures for the agent loop tests: toy tools, a real registry, in-memory step logging. No network, no keys."""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from bioagents.agent import LoopConfig
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import Tool, ToolContext, ToolRegistry


class AddArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: int = Field(ge=0, le=100)
    b: int = Field(ge=0, le=100)


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=50)
    mode: Literal["exact", "fuzzy"] = "exact"


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SecretArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str
    note: str


class BigArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: int = Field(ge=1, le=1_000_000)


class Calls:
    """Records what each toy tool function actually received (so tests can prove a tool did or did not run)."""

    def __init__(self) -> None:
        self.add: list[AddArgs] = []
        self.lookup: list[LookupArgs] = []
        self.boom: int = 0
        self.secret: list[SecretArgs] = []
        self.order: list[str] = []
        self.ctxs: list[ToolContext] = []
        self.release_slow = threading.Event()

    @property
    def total(self) -> int:
        return len(self.order)


@pytest.fixture
def calls() -> Iterator[Calls]:
    record = Calls()
    yield record
    record.release_slow.set()  # never leave the abandoned slow-tool thread blocked


def build_registry(calls: Calls, clock: Callable[[], float] | None = None) -> ToolRegistry:
    registry = ToolRegistry(clock=clock) if clock is not None else ToolRegistry()

    def add(args: AddArgs, ctx: ToolContext) -> dict[str, int]:
        calls.add.append(args)
        calls.order.append("add")
        calls.ctxs.append(ctx)
        return {"sum": args.a + args.b}

    def lookup(args: LookupArgs, ctx: ToolContext) -> dict[str, str]:
        calls.lookup.append(args)
        calls.order.append("lookup")
        return {"query": args.query, "mode": args.mode}

    def boom(args: NoArgs, ctx: ToolContext) -> Any:
        calls.boom += 1
        calls.order.append("boom")
        raise ValueError("kaboom")

    def secret(args: SecretArgs, ctx: ToolContext) -> dict[str, str]:
        calls.secret.append(args)
        calls.order.append("secret")
        return {"seen": args.note}

    def slow(args: NoArgs, ctx: ToolContext) -> str:
        calls.order.append("slow")
        calls.release_slow.wait(5)
        return "late"

    def big(args: BigArgs, ctx: ToolContext) -> str:
        calls.order.append("big")
        return "x" * args.n

    for name, model, fn, timeout in [
        ("add", AddArgs, add, 5.0),
        ("lookup", LookupArgs, lookup, 5.0),
        ("boom", NoArgs, boom, 5.0),
        ("secret", SecretArgs, secret, 5.0),
        ("slow", NoArgs, slow, 0.05),
        ("big", BigArgs, big, 5.0),
    ]:
        registry.register(
            Tool(name=name, description=f"Toy tool {name}.", input_model=model, fn=fn, timeout_s=timeout)
        )
    return registry


@pytest.fixture
def registry(calls: Calls) -> ToolRegistry:
    return build_registry(calls)


@pytest.fixture
def make_registry(calls: Calls) -> Callable[..., ToolRegistry]:
    """Factory so a test can give the registry its own clock (for tool duration checks)."""

    def _make(clock: Callable[[], float] | None = None) -> ToolRegistry:
        return build_registry(calls, clock)

    return _make


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="test-run")


@pytest.fixture
def make_config() -> Callable[..., LoopConfig]:
    def _make(**overrides: Any) -> LoopConfig:
        fields: dict[str, Any] = {"model": "fake-model", "system": "You are a test agent.", "max_steps": 6}
        fields.update(overrides)
        return LoopConfig(**fields)

    return _make


@pytest.fixture
def config(make_config: Callable[..., LoopConfig]) -> LoopConfig:
    return make_config()


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def logger(sink: MemorySink) -> StepLogger:
    return StepLogger("test-run", [sink])


class SequenceClock:
    """Fake clock returning the given values one by one."""

    def __init__(self, *values: float) -> None:
        self._values = iter(values)

    def __call__(self) -> float:
        return next(self._values)


@pytest.fixture
def sequence_clock() -> type[SequenceClock]:
    return SequenceClock
