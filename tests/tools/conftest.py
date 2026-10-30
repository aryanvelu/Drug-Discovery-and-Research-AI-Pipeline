"""Fixtures for the tool registry tests. No network, no keys, no real LLM."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from bioagents.tools import Tool, ToolContext, ToolRegistry


class EchoArgs(BaseModel):
    """Default argument model for tools built with `make_tool`."""

    model_config = ConfigDict(extra="forbid")

    text: str


class Recorder:
    """A tool function that records every call and returns a fixed value."""

    def __init__(self, result: Any = "ok") -> None:
        self.calls: list[tuple[BaseModel, ToolContext | None]] = []
        self._result = result

    def __call__(self, args: BaseModel, ctx: ToolContext | None) -> Any:
        self.calls.append((args, ctx))
        return self._result


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="test-run")


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def make_tool() -> Callable[..., Tool]:
    """Factory for Tool objects with sensible defaults."""

    def _make(
        name: str = "echo",
        input_model: type[BaseModel] = EchoArgs,
        fn: Callable[..., Any] | None = None,
        timeout_s: float = 5.0,
        description: str = "A test tool.",
    ) -> Tool:
        return Tool(
            name=name,
            description=description,
            input_model=input_model,
            fn=fn if fn is not None else (lambda args, ctx: args.model_dump()),
            timeout_s=timeout_s,
        )

    return _make


class SequenceClock:
    """Fake clock returning the given values one by one (registry reads it twice per execute)."""

    def __init__(self, *values: float) -> None:
        self._values = iter(values)

    def __call__(self) -> float:
        return next(self._values)


@pytest.fixture
def sequence_clock() -> type[SequenceClock]:
    return SequenceClock
