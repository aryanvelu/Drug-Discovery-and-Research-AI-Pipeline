"""Tests for bioagents.tools.types and the package re-exports (contract section 5)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from bioagents.tools import Tool, ToolContext, ToolRegistry, ToolResult
from bioagents.tools import types as tool_types
from bioagents.tools.registry import ToolRegistry as RegistryFromModule


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int = 0


def test_package_reexports_public_names():
    assert tool_types.Tool is Tool
    assert tool_types.ToolContext is ToolContext
    assert tool_types.ToolResult is ToolResult
    assert RegistryFromModule is ToolRegistry


class TestToolContext:
    def test_defaults(self):
        ctx = ToolContext(run_id="r1")
        assert ctx.run_id == "r1"
        assert ctx.settings is None
        assert ctx.extra == {}

    def test_run_id_is_required(self):
        with pytest.raises(ValidationError):
            ToolContext()  # type: ignore[call-arg]

    def test_extra_default_is_not_shared_between_instances(self):
        a = ToolContext(run_id="a")
        b = ToolContext(run_id="b")
        a.extra["k"] = "v"
        assert b.extra == {}

    def test_extra_accepts_arbitrary_objects(self):
        sentinel = object()
        ctx = ToolContext(run_id="r", extra={"obj": sentinel})
        assert ctx.extra["obj"] is sentinel


class TestTool:
    def test_default_timeout_is_30_seconds(self):
        tool = Tool(name="t", description="d", input_model=_Args, fn=lambda a, c: None)
        assert tool.timeout_s == 30.0

    def test_stores_fields(self):
        def fn(args, ctx):
            return 1

        tool = Tool(name="t", description="d", input_model=_Args, fn=fn, timeout_s=2.5)
        assert tool.fn is fn
        assert tool.input_model is _Args
        assert tool.timeout_s == 2.5

    def test_pydantic_rejects_non_callable_fn_at_construction(self):
        with pytest.raises(ValidationError):
            Tool(name="t", description="d", input_model=_Args, fn=5)  # type: ignore[arg-type]

    def test_pydantic_rejects_non_model_input_model_at_construction(self):
        with pytest.raises(ValidationError):
            Tool(name="t", description="d", input_model=dict, fn=lambda a, c: None)  # type: ignore[arg-type]


class TestToolResult:
    def test_defaults(self):
        r = ToolResult(tool_name="t", ok=True, content="{}")
        assert r.data is None
        assert r.error_kind is None
        assert r.duration_ms == 0

    @pytest.mark.parametrize("kind", ["unknown_tool", "invalid_arguments", "timeout", "exception"])
    def test_accepts_contract_error_kinds(self, kind):
        assert ToolResult(tool_name="t", ok=False, content="x", error_kind=kind).error_kind == kind

    def test_rejects_unknown_error_kind(self):
        with pytest.raises(ValidationError):
            ToolResult(tool_name="t", ok=False, content="x", error_kind="boom")  # type: ignore[arg-type]
