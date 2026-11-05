"""Tests for bioagents.tools.registry: register, get, specs and execute (contract section 5, rule 4)."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

from bioagents.llm.types import ToolSpec
from bioagents.tools import Tool, ToolContext, ToolRegistry, ToolResult
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER, strict_budget

from .conftest import EchoArgs, Recorder, SequenceClock

# ---------------------------------------------------------------------------
# Models used by several tests (module level so pydantic can resolve annotations)
# ---------------------------------------------------------------------------


class Inner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gene: str
    score: float = Field(ge=0, le=1)


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=50)
    k: int = Field(default=5, ge=1, le=10)
    mode: Literal["fast", "deep"] = "fast"
    gene_id: str | None = None
    filters: list[Inner] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list, max_length=3)


class Color(str, Enum):
    RED = "red"
    BLUE = "blue"


class Cat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["cat"] = "cat"
    lives: int = Field(ge=1, le=9)


class Dog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["dog"] = "dog"
    good: bool = True


class RichArgs(BaseModel):
    """Exercises every schema keyword the registry has to rewrite."""

    model_config = ConfigDict(extra="forbid")
    count: int = Field(default=3, ge=1, le=10, description="How many")
    ratio: float = Field(gt=0, lt=1)
    step: int = Field(multiple_of=5)
    name: str = Field(min_length=2, max_length=20, pattern=r"^[A-Z]+$")
    ids: list[int] = Field(min_length=1, max_length=5)
    many: list[int] = Field(min_length=3)
    uniq: set[int]
    when: datetime
    day: date
    path: Path
    color: Color
    pet: Cat | Dog = Field(discriminator="kind")
    opt: str | None = None
    nested: Inner


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidatorBoom(BaseModel):
    """A custom validator raising something pydantic does not convert to a ValidationError."""

    model_config = ConfigDict(extra="forbid")
    x: int

    @field_validator("x")
    @classmethod
    def _boom(cls, v: int) -> int:
        raise RuntimeError("validator exploded with secret detail")


def _register(registry: ToolRegistry, make_tool: Callable[..., Tool], **kw: Any) -> Tool:
    tool = make_tool(**kw)
    registry.register(tool)
    return tool


def _nodes(schema: Any):
    """Yield every dict found anywhere inside a JSON schema."""
    if isinstance(schema, dict):
        yield schema
        for value in schema.values():
            yield from _nodes(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from _nodes(item)


def _assert_error(result: ToolResult, kind: str) -> None:
    assert isinstance(result, ToolResult)
    assert result.ok is False
    assert result.error_kind == kind
    assert result.data is None
    assert isinstance(result.content, str) and result.content
    assert isinstance(result.duration_ms, int) and result.duration_ms >= 0


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


class TestRegister:
    @pytest.mark.parametrize("name", ["a", "search_pubmed", "tool2", "a" * 64, "x_1_y"])
    def test_accepts_valid_names(self, registry, make_tool, name):
        registry.register(make_tool(name=name))
        assert registry.get(name) is not None

    @pytest.mark.parametrize(
        "name",
        ["", "A", "Upper", "1abc", "_a", "a-b", "a b", "a.b", "a" * 65, "a" * 5000, "café", "a\n", "\na", "tool\x00"],
    )
    def test_rejects_invalid_names(self, registry, make_tool, name):
        with pytest.raises(ValueError, match="invalid tool name"):
            registry.register(make_tool(name=name))
        assert registry.specs() == []

    def test_huge_invalid_name_is_not_echoed_in_full(self, registry, make_tool):
        with pytest.raises(ValueError) as exc_info:
            registry.register(make_tool(name="A" * 5000))
        assert len(str(exc_info.value)) < 500

    def test_rejects_non_string_name(self, registry, make_tool):
        tool = Tool.model_construct(name=123, description="d", input_model=EchoArgs, fn=lambda a, c: 1, timeout_s=1.0)
        with pytest.raises(ValueError, match="invalid tool name"):
            registry.register(tool)

    @pytest.mark.parametrize("description", ["", " ", "   ", "\n\t "])
    def test_rejects_empty_or_whitespace_description(self, registry, make_tool, description):
        with pytest.raises(ValueError, match="description"):
            registry.register(make_tool(description=description))

    def test_rejects_non_string_description(self, registry):
        tool = Tool.model_construct(name="t", description=None, input_model=EchoArgs, fn=lambda a, c: 1, timeout_s=1.0)
        with pytest.raises(ValueError, match="description"):
            registry.register(tool)

    def test_rejects_input_model_without_extra_forbid(self, registry, make_tool):
        class Lax(BaseModel):
            x: int

        with pytest.raises(ValueError, match="extra='forbid'"):
            registry.register(make_tool(input_model=Lax))

    def test_rejects_input_model_with_extra_allow(self, registry, make_tool):
        class Allow(BaseModel):
            model_config = ConfigDict(extra="allow")
            x: int

        with pytest.raises(ValueError, match="extra='forbid'"):
            registry.register(make_tool(input_model=Allow))

    def test_rejects_input_model_with_extra_ignore_explicit(self, registry, make_tool):
        class Ignore(BaseModel):
            model_config = ConfigDict(extra="ignore")
            x: int

        with pytest.raises(ValueError, match="extra='forbid'"):
            registry.register(make_tool(input_model=Ignore))

    @pytest.mark.parametrize("bad", [dict, int, str, object, "EchoArgs", None, 5, EchoArgs(text="x")])
    def test_rejects_input_model_that_is_not_a_basemodel_subclass(self, registry, bad):
        tool = Tool.model_construct(name="t", description="d", input_model=bad, fn=lambda a, c: 1, timeout_s=1.0)
        with pytest.raises(ValueError, match="BaseModel"):
            registry.register(tool)

    @pytest.mark.parametrize("fn", [None, 5, "fn", [], {}])
    def test_rejects_non_callable_fn(self, registry, fn):
        tool = Tool.model_construct(name="t", description="d", input_model=EchoArgs, fn=fn, timeout_s=1.0)
        with pytest.raises(ValueError, match="callable"):
            registry.register(tool)

    @pytest.mark.parametrize("timeout", [0, 0.0, -1, -0.5, float("inf"), float("-inf"), float("nan"), True, False, "5", None])
    def test_rejects_bad_timeout(self, registry, timeout):
        tool = Tool.model_construct(name="t", description="d", input_model=EchoArgs, fn=lambda a, c: 1, timeout_s=timeout)
        with pytest.raises(ValueError, match="timeout_s"):
            registry.register(tool)

    @pytest.mark.parametrize("timeout", [0.001, 1, 30, 3600.5])
    def test_accepts_positive_finite_timeout(self, registry, make_tool, timeout):
        registry.register(make_tool(timeout_s=timeout))
        assert registry.get("echo") is not None

    def test_duplicate_name_rejected_and_original_kept(self, registry, make_tool):
        first = _register(registry, make_tool, name="dup", description="first")
        with pytest.raises(ValueError, match="already registered"):
            registry.register(make_tool(name="dup", description="second"))
        assert registry.get("dup") is first
        assert [s.description for s in registry.specs()] == ["first"]

    def test_schema_that_cannot_be_built_is_rejected(self, registry, make_tool):
        class NoSchema(BaseModel):
            model_config = ConfigDict(extra="forbid")
            callback: Callable[[], int]

        with pytest.raises(ValueError, match="cannot build JSON schema"):
            registry.register(make_tool(name="noschema", input_model=NoSchema))
        assert registry.get("noschema") is None
        assert registry.specs() == []

    def test_rejected_tool_leaves_registry_unchanged(self, registry, make_tool):
        _register(registry, make_tool, name="good")
        with pytest.raises(ValueError):
            registry.register(make_tool(name="Bad"))
        assert [s.name for s in registry.specs()] == ["good"]


# ---------------------------------------------------------------------------
# get
# ---------------------------------------------------------------------------


class TestGet:
    def test_returns_registered_tool(self, registry, make_tool):
        tool = _register(registry, make_tool)
        assert registry.get("echo") is tool

    def test_unknown_name_returns_none(self, registry):
        assert registry.get("missing") is None

    @pytest.mark.parametrize("name", [[], {}, {"a": 1}, set(), ["echo"]])
    def test_unhashable_name_returns_none(self, registry, name):
        assert registry.get(name) is None

    @pytest.mark.parametrize("name", [None, 5, 1.5, b"echo", ("echo",), "", "x" * 5000, "ECHO", "echo "])
    def test_odd_names_return_none(self, registry, make_tool, name):
        _register(registry, make_tool)
        assert registry.get(name) is None


# ---------------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------------


class TestSpecs:
    def test_empty_registry_has_no_specs(self, registry):
        assert registry.specs() == []

    def test_spec_basics(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs, description="Search things.")
        (spec,) = registry.specs()
        assert isinstance(spec, ToolSpec)
        assert spec.name == "search"
        assert spec.description == "Search things."
        # Contract 15.13: one small tool fits the strict-tool limits, so it is sent strict.
        assert strict_budget([spec]).fits
        assert spec.strict is True
        assert spec.input_schema["type"] == "object"
        assert set(spec.input_schema["properties"]) == set(SearchArgs.model_fields)

    def test_specs_keep_registration_order(self, registry, make_tool):
        for name in ["zeta", "alpha", "mid"]:
            _register(registry, make_tool, name=name)
        assert [s.name for s in registry.specs()] == ["zeta", "alpha", "mid"]

    def test_schema_is_json_serialisable(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        json.dumps(registry.specs()[0].input_schema)

    def test_empty_model_is_a_closed_object(self, registry, make_tool):
        _register(registry, make_tool, name="noargs", input_model=Empty)
        schema = registry.specs()[0].input_schema
        assert schema["type"] == "object"
        assert schema["properties"] == {}
        assert schema["additionalProperties"] is False

    def test_every_object_has_additional_properties_false(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        schema = registry.specs()[0].input_schema
        objects = [n for n in _nodes(schema) if n.get("type") == "object" and "properties" in n]
        # top level + Inner + Cat + Dog
        assert len(objects) >= 4
        for node in objects:
            assert node["additionalProperties"] is False

    def test_defs_and_refs_are_kept(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        schema = registry.specs()[0].input_schema
        assert "Inner" in schema["$defs"]
        assert schema["$defs"]["Inner"]["additionalProperties"] is False
        assert schema["properties"]["filters"]["items"] == {"$ref": "#/$defs/Inner"}

    def test_required_and_enum_kept(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        schema = registry.specs()[0].input_schema
        assert schema["required"] == ["query"]
        assert schema["properties"]["mode"]["enum"] == ["fast", "deep"]

    def test_optional_field_keeps_anyof_with_null(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        gene = registry.specs()[0].input_schema["properties"]["gene_id"]
        assert {"type": "string"} in gene["anyOf"]
        assert {"type": "null"} in gene["anyOf"]

    def test_unsupported_keywords_removed_everywhere(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        banned = {
            "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
            "minLength", "maxLength", "pattern", "maxItems", "uniqueItems",
            "default", "examples", "discriminator", "oneOf",
        }
        for node in _nodes(registry.specs()[0].input_schema):
            assert not banned & set(node), f"banned keys left in {node}"

    def test_numeric_range_becomes_a_description_hint(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        count = registry.specs()[0].input_schema["properties"]["count"]
        assert count["type"] == "integer"
        assert count["description"].startswith("How many\n\nConstraints: ")
        assert "minimum=1" in count["description"]
        assert "maximum=10" in count["description"]

    def test_hint_without_existing_description_is_the_whole_description(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        k = registry.specs()[0].input_schema["properties"]["k"]
        assert k["description"].startswith("Constraints: ")
        assert "minimum=1" in k["description"] and "maximum=10" in k["description"]

    def test_hint_added_inside_defs_too(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        score = registry.specs()[0].input_schema["$defs"]["Inner"]["properties"]["score"]
        assert "minimum=0" in score["description"] and "maximum=1" in score["description"]

    def test_exclusive_bounds_and_multiple_of_hinted(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        props = registry.specs()[0].input_schema["properties"]
        assert "exclusiveMinimum=0" in props["ratio"]["description"]
        assert "exclusiveMaximum=1" in props["ratio"]["description"]
        assert "multipleOf=5" in props["step"]["description"]

    def test_string_constraints_hinted(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        name = registry.specs()[0].input_schema["properties"]["name"]
        assert name["type"] == "string"
        for piece in ("minLength=2", "maxLength=20", "pattern=^[A-Z]+$"):
            assert piece in name["description"]

    def test_min_items_one_kept_and_max_items_hinted(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        ids = registry.specs()[0].input_schema["properties"]["ids"]
        assert ids["minItems"] == 1
        assert "maxItems" not in ids
        assert "maxItems=5" in ids["description"]
        assert ids["items"] == {"type": "integer"}

    def test_min_items_above_one_removed_and_hinted(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        many = registry.specs()[0].input_schema["properties"]["many"]
        assert "minItems" not in many
        assert "minItems=3" in many["description"]

    def test_unique_items_removed_and_hinted(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        uniq = registry.specs()[0].input_schema["properties"]["uniq"]
        assert uniq["type"] == "array"
        assert "uniqueItems" not in uniq
        assert "uniqueItems=True" in uniq["description"]

    def test_supported_formats_kept(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        props = registry.specs()[0].input_schema["properties"]
        assert props["when"]["format"] == "date-time"
        assert props["day"]["format"] == "date"

    def test_unsupported_format_removed_and_hinted(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        path = registry.specs()[0].input_schema["properties"]["path"]
        assert "format" not in path
        assert "format=path" in path["description"]

    def test_defaults_removed(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        props = registry.specs()[0].input_schema["properties"]
        assert all("default" not in p for p in props.values())

    def test_one_of_becomes_any_of_and_discriminator_dropped(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        pet = registry.specs()[0].input_schema["properties"]["pet"]
        assert "oneOf" not in pet
        assert "discriminator" not in pet
        assert len(pet["anyOf"]) == 2
        assert all("$ref" in branch for branch in pet["anyOf"])

    def test_python_enum_goes_to_defs(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        schema = registry.specs()[0].input_schema
        assert schema["$defs"]["Color"]["enum"] == ["red", "blue"]

    def test_specs_are_deep_copies(self, registry, make_tool):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        first = registry.specs()[0]
        first.input_schema["properties"].clear()
        first.input_schema["$defs"]["Inner"]["properties"].clear()
        first.input_schema["injected"] = True
        second = registry.specs()[0]
        assert "injected" not in second.input_schema
        assert "query" in second.input_schema["properties"]
        assert "gene" in second.input_schema["$defs"]["Inner"]["properties"]

    def test_specs_called_twice_is_equal(self, registry, make_tool):
        _register(registry, make_tool, name="rich", input_model=RichArgs)
        assert registry.specs() == registry.specs()

    def test_model_schema_itself_not_mutated_and_still_enforced(self, registry, make_tool, ctx):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        registry.specs()
        assert SearchArgs.model_json_schema()["properties"]["k"]["maximum"] == 10
        result = registry.execute("search", {"query": "q", "k": 11}, ctx)
        _assert_error(result, "invalid_arguments")


# ---------------------------------------------------------------------------
# execute: unknown tool
# ---------------------------------------------------------------------------


class TestExecuteUnknownTool:
    def test_unknown_tool(self, registry, make_tool, ctx):
        _register(registry, make_tool, name="alpha")
        _register(registry, make_tool, name="beta")
        result = registry.execute("nope", {}, ctx)
        _assert_error(result, "unknown_tool")
        assert result.tool_name == "nope"
        assert "alpha" in result.content and "beta" in result.content

    def test_unknown_tool_on_empty_registry(self, registry, ctx):
        result = registry.execute("nope", {}, ctx)
        _assert_error(result, "unknown_tool")
        assert "(none)" in result.content

    def test_huge_tool_name(self, registry, make_tool, ctx):
        _register(registry, make_tool)
        name = "x" * 5000
        result = registry.execute(name, {}, ctx)
        _assert_error(result, "unknown_tool")
        assert len(result.tool_name) < 200
        assert len(result.content) < 1000
        assert name not in result.content

    @pytest.mark.parametrize("name", ["", None, 42, 1.5, [], ["echo"], {"a": 1}, ("echo",), b"echo", {"echo"}, "ECHO", " echo"])
    def test_non_matching_or_non_string_names(self, registry, make_tool, ctx, recorder, name):
        _register(registry, make_tool, fn=recorder)
        result = registry.execute(name, {"text": "hi"}, ctx)
        _assert_error(result, "unknown_tool")
        assert recorder.calls == []

    def test_huge_non_string_name(self, registry, ctx):
        result = registry.execute(["y" * 5000], {}, ctx)
        _assert_error(result, "unknown_tool")
        assert len(result.tool_name) < 200


# ---------------------------------------------------------------------------
# execute: argument validation (rule 4)
# ---------------------------------------------------------------------------


@pytest.fixture
def search_registry(registry, make_tool, recorder):
    registry.register(make_tool(name="search", input_model=SearchArgs, fn=recorder))
    return registry


class TestExecuteNonDictInput:
    @pytest.mark.parametrize(
        "raw",
        [None, [], [1, 2, 3], [{"query": "q"}], "text", '{"query": "q"}', "", 5, 5.5, True, (), ("query", "q"), b"{}", {1, 2}],
        ids=repr,
    )
    def test_non_dict_rejected_without_running_tool(self, search_registry, recorder, ctx, raw):
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert "JSON object" in result.content
        assert recorder.calls == []

    def test_type_name_reported(self, search_registry, ctx):
        assert "got list" in search_registry.execute("search", [], ctx).content
        assert "got NoneType" in search_registry.execute("search", None, ctx).content

    def test_huge_list_input(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", [0] * 1_000_000, ctx)
        _assert_error(result, "invalid_arguments")
        assert len(result.content) < 1000
        assert recorder.calls == []

    def test_huge_string_input(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", "x" * 1_000_000, ctx)
        _assert_error(result, "invalid_arguments")
        assert len(result.content) < 1000
        assert recorder.calls == []


class TestExecuteValidation:
    def test_valid_minimal_input_runs_and_fills_defaults(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", {"query": "tau"}, ctx)
        assert result.ok is True
        (args, seen_ctx), = recorder.calls
        assert isinstance(args, SearchArgs)
        assert args.query == "tau"
        assert args.k == 5 and args.mode == "fast" and args.gene_id is None
        assert args.filters == [] and args.tags == []
        assert seen_ctx is ctx

    def test_valid_full_input(self, search_registry, recorder, ctx):
        raw = {
            "query": "tau", "k": 10, "mode": "deep", "gene_id": "HGNC:6893",
            "filters": [{"gene": "MAPT", "score": 0.5}], "tags": ["a", "b", "c"],
        }
        assert search_registry.execute("search", raw, ctx).ok is True
        (args, _), = recorder.calls
        assert args.filters[0].gene == "MAPT"

    @pytest.mark.parametrize("k", [1, 10])
    def test_range_boundaries_accepted(self, search_registry, recorder, ctx, k):
        assert search_registry.execute("search", {"query": "q", "k": k}, ctx).ok is True
        assert len(recorder.calls) == 1

    @pytest.mark.parametrize("k", [0, -1, 11, 100, 10**30, -(10**30)])
    def test_out_of_range_int_rejected(self, search_registry, recorder, ctx, k):
        result = search_registry.execute("search", {"query": "q", "k": k}, ctx)
        _assert_error(result, "invalid_arguments")
        assert result.content.splitlines()[1].startswith("k: ")
        assert recorder.calls == []

    @pytest.mark.parametrize("score", [-0.1, 1.1, 2, -1e9, float("inf"), float("-inf"), float("nan")])
    def test_out_of_range_float_in_nested_model_rejected(self, search_registry, recorder, ctx, score):
        raw = {"query": "q", "filters": [{"gene": "G", "score": score}]}
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert "filters.0.score: " in result.content
        assert recorder.calls == []

    @pytest.mark.parametrize("score", [0, 0.0, 1, 1.0, 0.5])
    def test_nested_float_boundaries_accepted(self, search_registry, recorder, ctx, score):
        raw = {"query": "q", "filters": [{"gene": "G", "score": score}]}
        assert search_registry.execute("search", raw, ctx).ok is True

    @pytest.mark.parametrize(
        "field,value",
        [
            ("k", "abc"), ("k", "five"), ("k", [5]), ("k", {"v": 5}), ("k", None), ("k", 5.5), ("k", ""),
            ("query", 123), ("query", ["q"]), ("query", {"q": 1}), ("query", None), ("query", 1.5),
            ("mode", 1), ("mode", None), ("mode", ["fast"]),
            ("gene_id", 7), ("gene_id", ["x"]), ("gene_id", {"x": 1}),
            ("filters", "notalist"), ("filters", {"gene": "G", "score": 0.1}), ("filters", None), ("filters", 5),
            ("tags", "a,b"), ("tags", [1, 2]), ("tags", [None]), ("tags", None), ("tags", {"a": 1}),
        ],
    )
    def test_wrong_types_rejected(self, search_registry, recorder, ctx, field, value):
        raw = {"query": "q", field: value}
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        # the error path may point at an element, e.g. "tags.0: ..."
        assert any(re.match(rf"^{field}(\.\d+)?: ", line) for line in result.content.splitlines()[1:])
        assert recorder.calls == []

    @pytest.mark.parametrize("mode",["turbo", "FAST", "fast ", "", "Deep", "fast\n"])
    def test_disallowed_enum_value_rejected(self, search_registry, recorder, ctx, mode):
        result = search_registry.execute("search", {"query": "q", "mode": mode}, ctx)
        _assert_error(result, "invalid_arguments")
        assert "mode: " in result.content
        assert recorder.calls == []

    def test_query_length_limits(self, search_registry, recorder, ctx):
        assert search_registry.execute("search", {"query": ""}, ctx).error_kind == "invalid_arguments"
        assert search_registry.execute("search", {"query": "x" * 51}, ctx).error_kind == "invalid_arguments"
        assert search_registry.execute("search", {"query": "x" * 50}, ctx).ok is True
        assert len(recorder.calls) == 1

    def test_huge_string_value_rejected_with_short_message(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", {"query": "x" * 1_000_000}, ctx)
        _assert_error(result, "invalid_arguments")
        assert len(result.content) < 500
        assert recorder.calls == []

    def test_huge_list_value_rejected_with_short_message(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", {"query": "q", "tags": ["x"] * 100_000}, ctx)
        _assert_error(result, "invalid_arguments")
        assert "tags: " in result.content
        assert len(result.content) < 500
        assert recorder.calls == []

    def test_huge_list_of_nested_models_message_is_capped(self, search_registry, recorder, ctx):
        raw = {"query": "q", "filters": [{"gene": "G", "score": 5}] * 5000}
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert len(result.content.splitlines()) <= 12
        assert len(result.content) < 2000
        assert recorder.calls == []

    @pytest.mark.parametrize("raw", [{"query": "q", "evil": 1}, {"query": "q", "K": 5}, {"query": "q", "__class__": "x"}])
    def test_extra_fields_rejected(self, search_registry, recorder, ctx, raw):
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert "Extra inputs are not permitted" in result.content
        assert recorder.calls == []

    def test_extra_field_in_nested_model_rejected(self, search_registry, recorder, ctx):
        raw = {"query": "q", "filters": [{"gene": "G", "score": 0.1, "sneaky": True}]}
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert "filters.0.sneaky: " in result.content
        assert recorder.calls == []

    def test_non_string_key_rejected(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", {"query": "q", 1: "x"}, ctx)
        _assert_error(result, "invalid_arguments")
        assert recorder.calls == []

    def test_missing_required_field(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", {}, ctx)
        _assert_error(result, "invalid_arguments")
        assert "query: Field required" in result.content
        assert recorder.calls == []

    def test_missing_required_field_in_nested_model(self, search_registry, recorder, ctx):
        result = search_registry.execute("search", {"query": "q", "filters": [{"score": 0.5}]}, ctx)
        _assert_error(result, "invalid_arguments")
        assert "filters.0.gene: Field required" in result.content
        assert recorder.calls == []

    def test_second_nested_item_error_has_its_index(self, search_registry, recorder, ctx):
        raw = {"query": "q", "filters": [{"gene": "G", "score": 0.1}, {"gene": "H", "score": 3}]}
        result = search_registry.execute("search", raw, ctx)
        assert "filters.1.score: " in result.content
        assert "filters.0" not in result.content

    def test_empty_dict_for_model_without_required_fields_runs(self, registry, make_tool, ctx):
        _register(registry, make_tool, name="noargs", input_model=Empty, fn=lambda a, c: "done")
        result = registry.execute("noargs", {}, ctx)
        assert result.ok is True and result.data == "done"

    def test_extra_field_rejected_for_model_without_fields(self, registry, make_tool, ctx, recorder):
        _register(registry, make_tool, name="noargs", input_model=Empty, fn=recorder)
        _assert_error(registry.execute("noargs", {"x": 1}, ctx), "invalid_arguments")
        assert recorder.calls == []

    def test_message_format_one_field_problem_line_per_error(self, search_registry, ctx):
        raw = {"query": 5, "k": 99, "mode": "turbo", "evil": 1}
        result = search_registry.execute("search", raw, ctx)
        header, *lines = result.content.splitlines()
        assert header == "Invalid arguments for search:"
        assert len(lines) == 4
        assert {line.split(":")[0] for line in lines} == {"query", "k", "mode", "evil"}
        assert all(": " in line for line in lines)

    def test_no_stack_trace_in_message(self, search_registry, ctx):
        result = search_registry.execute("search", {"query": 5}, ctx)
        assert "Traceback" not in result.content
        assert "File \"" not in result.content
        assert "errors.pydantic.dev" not in result.content

    def test_input_values_are_not_echoed(self, search_registry, recorder, ctx):
        raw = {
            "query": ["SECRET_QUERY_VALUE"],
            "k": "SECRET_K_VALUE",
            "mode": "SECRET_MODE_VALUE",
            "gene_id": {"nested": "SECRET_GENE_VALUE"},
            "filters": [{"gene": 123, "score": "SECRET_SCORE_VALUE"}],
            "tags": ["ok", "ok", "ok", "SECRET_TAG_VALUE"],
        }
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert "SECRET" not in result.content
        assert recorder.calls == []

    def test_out_of_range_value_is_not_echoed(self, search_registry, ctx):
        result = search_registry.execute("search", {"query": "q", "k": 987654321}, ctx)
        assert "987654321" not in result.content

    def test_at_most_ten_error_lines(self, registry, make_tool, recorder, ctx):
        many = create_model(
            "ManyFields",
            __config__=ConfigDict(extra="forbid"),
            **{f"f{i}": (int, ...) for i in range(15)},
        )
        _register(registry, make_tool, name="many", input_model=many, fn=recorder)
        result = registry.execute("many", {}, ctx)
        _assert_error(result, "invalid_arguments")
        lines = result.content.splitlines()
        assert len(lines) == 1 + 10 + 1  # header + 10 errors + summary
        assert lines[-1] == "... and 5 more problem(s)"
        assert recorder.calls == []

    @pytest.mark.parametrize("n_errors,expect_summary", [(9, False), (10, False), (11, True)])
    def test_summary_line_only_when_more_than_ten(self, registry, make_tool, ctx, n_errors, expect_summary):
        model = create_model(
            "Fields",
            __config__=ConfigDict(extra="forbid"),
            **{f"f{i}": (int, ...) for i in range(n_errors)},
        )
        _register(registry, make_tool, name="fields", input_model=model)
        content = registry.execute("fields", {}, ctx).content
        assert ("more problem(s)" in content) is expect_summary
        assert len(content.splitlines()) == 1 + min(n_errors, 10) + (1 if expect_summary else 0)

    def test_huge_unknown_key_does_not_blow_up_the_message(self, search_registry, recorder, ctx):
        # A model-supplied key can be arbitrarily long; the error text goes back to the model.
        raw = {"query": "q", **{("k" * 5000) + str(i): 1 for i in range(10)}}
        result = search_registry.execute("search", raw, ctx)
        _assert_error(result, "invalid_arguments")
        assert len(result.content) <= MAX_CONTENT_CHARS
        assert recorder.calls == []

    def test_validator_raising_non_value_error_is_invalid_arguments(self, registry, make_tool, recorder, ctx):
        _register(registry, make_tool, name="boom", input_model=ValidatorBoom, fn=recorder)
        result = registry.execute("boom", {"x": 1}, ctx)
        _assert_error(result, "invalid_arguments")
        assert "RuntimeError" in result.content
        assert "secret detail" not in result.content
        assert recorder.calls == []

    def test_validation_happens_before_tool_runs_even_if_tool_would_fail(self, registry, make_tool, ctx):
        def never(args, ctx):
            raise AssertionError("must not be called")

        _register(registry, make_tool, name="search", input_model=SearchArgs, fn=never)
        assert registry.execute("search", {"query": "q", "k": 0}, ctx).error_kind == "invalid_arguments"


# ---------------------------------------------------------------------------
# execute: success path, serialisation, truncation
# ---------------------------------------------------------------------------


class _Out(BaseModel):
    a: int
    b: list[str]


class TestExecuteSuccess:
    def test_dict_result(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: {"echo": a.text, "n": 1})
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert result.error_kind is None
        assert result.tool_name == "echo"
        assert result.data == {"echo": "hi", "n": 1}
        assert json.loads(result.content) == {"echo": "hi", "n": 1}
        assert isinstance(result.duration_ms, int)

    def test_pydantic_model_result_is_serialised(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: _Out(a=1, b=["x", "y"]))
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert json.loads(result.content) == {"a": 1, "b": ["x", "y"]}
        assert isinstance(result.data, _Out)

    def test_list_of_models_result(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: [_Out(a=i, b=[]) for i in range(3)])
        content = registry.execute("echo", {"text": "hi"}, ctx).content
        assert [item["a"] for item in json.loads(content)] == [0, 1, 2]

    def test_none_result(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: None)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert result.content == "null"
        assert result.data is None

    @pytest.mark.parametrize("value,expected", [("text", '"text"'), (5, "5"), (True, "true"), ([], "[]"), ({}, "{}")])
    def test_scalar_and_empty_results(self, registry, make_tool, ctx, value, expected):
        _register(registry, make_tool, fn=lambda a, c: value)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True and result.content == expected

    def test_unicode_result_not_escaped_into_garbage(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: {"gene": "α-synuclein"})
        content = registry.execute("echo", {"text": "hi"}, ctx).content
        assert json.loads(content) == {"gene": "α-synuclein"}

    def test_nan_and_inf_become_null_not_invalid_json(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: {"x": float("nan"), "y": float("inf")})
        content = registry.execute("echo", {"text": "hi"}, ctx).content
        assert json.loads(content) == {"x": None, "y": None}

    def test_non_json_native_value_falls_back_to_str(self, registry, make_tool, ctx):
        class Weird:
            def __str__(self) -> str:
                return "weird-object"

        _register(registry, make_tool, fn=lambda a, c: {"w": Weird()})
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert json.loads(result.content) == {"w": "weird-object"}

    def test_unserialisable_result_is_an_exception_result_not_a_raise(self, registry, make_tool, ctx):
        circular: dict[str, Any] = {}
        circular["self"] = circular
        _register(registry, make_tool, fn=lambda a, c: circular)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        _assert_error(result, "exception")
        assert "could not be serialised" in result.content
        assert len(result.content) <= 600

    def test_content_exactly_at_limit_is_not_truncated(self, registry, make_tool, ctx):
        payload = "a" * (MAX_CONTENT_CHARS - 2)  # two quote characters make 20,000
        _register(registry, make_tool, fn=lambda a, c: payload)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert len(result.content) == MAX_CONTENT_CHARS
        assert TRUNCATION_MARKER not in result.content
        assert json.loads(result.content) == payload

    def test_content_one_over_limit_is_truncated(self, registry, make_tool, ctx):
        payload = "a" * (MAX_CONTENT_CHARS - 1)
        _register(registry, make_tool, fn=lambda a, c: payload)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert len(result.content) == MAX_CONTENT_CHARS
        assert result.content.endswith(TRUNCATION_MARKER)

    def test_huge_result_truncated_with_visible_marker_within_limit(self, registry, make_tool, ctx):
        payload = ["item-%d" % i for i in range(200_000)]
        _register(registry, make_tool, fn=lambda a, c: payload)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert len(result.content) <= MAX_CONTENT_CHARS
        assert result.content.endswith("...[truncated]")
        assert result.content.startswith('["item-0","item-1"')
        assert result.data is payload  # python value is untouched

    def test_marker_is_literal_contract_text(self):
        assert TRUNCATION_MARKER == "...[truncated]"
        assert MAX_CONTENT_CHARS == 20_000

    def test_huge_list_of_models_truncated(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: [_Out(a=i, b=["x" * 50]) for i in range(2000)])
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert len(result.content) <= MAX_CONTENT_CHARS
        assert result.content.endswith(TRUNCATION_MARKER)

    def test_ctx_none_is_passed_through_and_does_not_break_registry(self, registry, make_tool):
        seen: list[Any] = []

        def fn(args, ctx):
            seen.append(ctx)
            return "fine"

        _register(registry, make_tool, fn=fn)
        result = registry.execute("echo", {"text": "hi"}, None)  # type: ignore[arg-type]
        assert result.ok is True and result.data == "fine"
        assert seen == [None]

    def test_ctx_none_with_tool_that_uses_ctx_gives_exception_result(self, registry, make_tool):
        _register(registry, make_tool, fn=lambda a, c: c.run_id)
        result = registry.execute("echo", {"text": "hi"}, None)  # type: ignore[arg-type]
        _assert_error(result, "exception")
        assert result.content.startswith("AttributeError: ")

    @pytest.mark.parametrize("bad", [{}, [], "x", 5, None])
    def test_ctx_none_never_raises_for_any_error_path(self, registry, make_tool, bad):
        _register(registry, make_tool)
        assert registry.execute("nope", bad, None).error_kind == "unknown_tool"  # type: ignore[arg-type]
        assert registry.execute("echo", bad, None).error_kind == "invalid_arguments"  # type: ignore[arg-type]

    def test_tool_receives_validated_model_instance_and_same_ctx(self, registry, make_tool, ctx, recorder):
        _register(registry, make_tool, fn=recorder)
        registry.execute("echo", {"text": "hi"}, ctx)
        (args, seen_ctx), = recorder.calls
        assert isinstance(args, EchoArgs) and args.text == "hi"
        assert seen_ctx is ctx

    def test_input_dict_is_not_mutated(self, search_registry, ctx):
        raw = {"query": "q", "filters": [{"gene": "G", "score": 0.5}]}
        snapshot = json.loads(json.dumps(raw))
        search_registry.execute("search", raw, ctx)
        assert raw == snapshot


# ---------------------------------------------------------------------------
# execute: exceptions from the tool
# ---------------------------------------------------------------------------


class _ExplodingStr(Exception):
    def __str__(self) -> str:
        raise RuntimeError("cannot stringify")


class TestExecuteExceptions:
    @pytest.mark.parametrize(
        "exc,expected",
        [
            (ValueError("boom"), "ValueError: boom"),
            (RuntimeError("bad thing"), "RuntimeError: bad thing"),
            (KeyError("k"), "KeyError: 'k'"),
            (SystemExit("bye"), "SystemExit: bye"),
            (KeyboardInterrupt("stop"), "KeyboardInterrupt: stop"),
            (ZeroDivisionError("division by zero"), "ZeroDivisionError: division by zero"),
        ],
        ids=lambda v: type(v).__name__ if isinstance(v, BaseException) else None,
    )
    def test_exception_becomes_result(self, registry, make_tool, ctx, exc, expected):
        def fn(args, ctx):
            raise exc

        _register(registry, make_tool, fn=fn)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        _assert_error(result, "exception")
        assert result.content == expected

    def test_system_exit_with_no_message(self, registry, make_tool, ctx):
        def fn(args, ctx):
            raise SystemExit

        _register(registry, make_tool, fn=fn)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        _assert_error(result, "exception")
        assert result.content.startswith("SystemExit")

    def test_long_message_cut_to_500_chars(self, registry, make_tool, ctx):
        def fn(args, ctx):
            raise ValueError("x" * 5000)

        _register(registry, make_tool, fn=fn)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        _assert_error(result, "exception")
        assert result.content.startswith("ValueError: ")
        assert len(result.content[len("ValueError: "):]) <= 500
        assert "x" * 600 not in result.content

    def test_short_message_not_marked_as_truncated(self, registry, make_tool, ctx):
        def fn(args, ctx):
            raise ValueError("short")

        _register(registry, make_tool, fn=fn)
        assert TRUNCATION_MARKER not in registry.execute("echo", {"text": "hi"}, ctx).content

    def test_no_traceback_in_content(self, registry, make_tool, ctx):
        def fn(args, ctx):
            raise ValueError("boom")

        _register(registry, make_tool, fn=fn)
        content = registry.execute("echo", {"text": "hi"}, ctx).content
        assert "Traceback" not in content and "File \"" not in content

    def test_exception_whose_str_fails_still_does_not_raise(self, registry, make_tool, ctx):
        def fn(args, ctx):
            raise _ExplodingStr()

        _register(registry, make_tool, fn=fn)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        _assert_error(result, "exception")

    def test_registry_usable_after_exception(self, registry, make_tool, ctx):
        def bad(args, ctx):
            raise ValueError("boom")

        _register(registry, make_tool, name="bad", fn=bad)
        _register(registry, make_tool, name="good", fn=lambda a, c: "fine")
        assert registry.execute("bad", {"text": "x"}, ctx).error_kind == "exception"
        assert registry.execute("good", {"text": "x"}, ctx).ok is True

    def test_exception_in_tool_logged_at_warning(self, registry, make_tool, ctx, caplog):
        def fn(args, ctx):
            raise ValueError("boom")

        _register(registry, make_tool, fn=fn)
        with caplog.at_level(logging.WARNING, logger="bioagents.tools.registry"):
            registry.execute("echo", {"text": "hi"}, ctx)
        assert any("ValueError" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# execute: timeouts (daemon worker thread)
# ---------------------------------------------------------------------------


class TestExecuteTimeout:
    def test_slow_tool_times_out_and_caller_is_not_blocked(self, registry, make_tool, ctx):
        release = threading.Event()

        def slow(args, ctx):
            release.wait(10)
            return "late"

        _register(registry, make_tool, name="slow", fn=slow, timeout_s=0.2)
        try:
            start = time.perf_counter()
            result = registry.execute("slow", {"text": "hi"}, ctx)
            elapsed = time.perf_counter() - start
        finally:
            release.set()
        _assert_error(result, "timeout")
        assert "timed out" in result.content
        assert "slow" in result.content
        assert 0.15 <= elapsed < 3.0
        assert result.duration_ms >= 150

    def test_timed_out_worker_is_a_daemon_thread(self, registry, make_tool, ctx):
        release = threading.Event()

        def slow(args, ctx):
            release.wait(10)

        _register(registry, make_tool, name="sleepy", fn=slow, timeout_s=0.1)
        try:
            registry.execute("sleepy", {"text": "hi"}, ctx)
            workers = [t for t in threading.enumerate() if t.name == "tool-sleepy"]
            assert workers and all(t.daemon for t in workers)
        finally:
            release.set()

    def test_late_result_of_timed_out_tool_is_ignored(self, registry, make_tool, ctx):
        release = threading.Event()
        finished = threading.Event()

        def slow(args, ctx):
            release.wait(10)
            finished.set()
            return "late"

        _register(registry, make_tool, name="slow", fn=slow, timeout_s=0.1)
        result = registry.execute("slow", {"text": "hi"}, ctx)
        release.set()
        assert finished.wait(2)
        assert result.error_kind == "timeout"
        assert result.data is None

    def test_registry_usable_after_timeout(self, registry, make_tool, ctx):
        release = threading.Event()

        def slow(args, ctx):
            release.wait(10)

        _register(registry, make_tool, name="slow", fn=slow, timeout_s=0.1)
        _register(registry, make_tool, name="fast", fn=lambda a, c: "quick")
        try:
            assert registry.execute("slow", {"text": "x"}, ctx).error_kind == "timeout"
            assert registry.execute("fast", {"text": "x"}, ctx).ok is True
        finally:
            release.set()

    def test_tool_finishing_within_timeout_succeeds(self, registry, make_tool, ctx):
        def quick(args, ctx):
            time.sleep(0.05)
            return "done"

        _register(registry, make_tool, name="quick", fn=quick, timeout_s=2.0)
        result = registry.execute("quick", {"text": "x"}, ctx)
        assert result.ok is True and result.data == "done"

    def test_each_tool_uses_its_own_timeout(self, registry, make_tool, ctx):
        release = threading.Event()

        def wait_a_bit(args, ctx):
            release.wait(0.3)
            return "ok"

        _register(registry, make_tool, name="short", fn=wait_a_bit, timeout_s=0.1)
        _register(registry, make_tool, name="long", fn=wait_a_bit, timeout_s=3.0)
        assert registry.execute("short", {"text": "x"}, ctx).error_kind == "timeout"
        assert registry.execute("long", {"text": "x"}, ctx).ok is True

    def test_timeout_is_logged_as_warning(self, registry, make_tool, ctx, caplog):
        release = threading.Event()
        _register(registry, make_tool, name="slow", fn=lambda a, c: release.wait(10), timeout_s=0.1)
        try:
            with caplog.at_level(logging.WARNING, logger="bioagents.tools.registry"):
                registry.execute("slow", {"text": "x"}, ctx)
        finally:
            release.set()
        assert any("timed out" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# execute: duration, clock, logging, concurrency
# ---------------------------------------------------------------------------


class TestExecuteDuration:
    def test_duration_comes_from_injected_clock(self, make_tool, ctx):
        registry = ToolRegistry(clock=SequenceClock(10.0, 11.234))
        _register(registry, make_tool)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.duration_ms == 1234

    def test_duration_set_on_every_error_kind(self, make_tool, ctx):
        def boom(args, ctx):
            raise ValueError("x")

        clock_values = iter(range(0, 1000, 2))  # each execute reads the clock twice: 2 s apart
        registry = ToolRegistry(clock=lambda: next(clock_values))
        _register(registry, make_tool, name="echo")
        _register(registry, make_tool, name="boom", fn=boom)
        results = [
            registry.execute("missing", {}, ctx),
            registry.execute("echo", None, ctx),
            registry.execute("echo", {"text": 1}, ctx),
            registry.execute("boom", {"text": "x"}, ctx),
            registry.execute("echo", {"text": "x"}, ctx),
        ]
        assert [r.error_kind for r in results] == ["unknown_tool", "invalid_arguments", "invalid_arguments", "exception", None]
        assert [r.duration_ms for r in results] == [2000] * 5

    def test_backwards_clock_gives_zero_not_negative(self, make_tool, ctx):
        registry = ToolRegistry(clock=SequenceClock(5.0, 4.0))
        _register(registry, make_tool)
        assert registry.execute("echo", {"text": "hi"}, ctx).duration_ms == 0

    def test_failing_clock_does_not_make_execute_raise(self, make_tool, ctx):
        def broken() -> float:
            raise RuntimeError("clock broke")

        registry = ToolRegistry(clock=broken)
        _register(registry, make_tool)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert result.ok is True
        assert result.duration_ms == 0

    def test_real_clock_measures_a_slow_tool(self, registry, make_tool, ctx):
        _register(registry, make_tool, fn=lambda a, c: time.sleep(0.06))
        assert registry.execute("echo", {"text": "hi"}, ctx).duration_ms >= 50

    def test_default_clock_gives_non_negative_int(self, registry, make_tool, ctx):
        _register(registry, make_tool)
        result = registry.execute("echo", {"text": "hi"}, ctx)
        assert isinstance(result.duration_ms, int) and result.duration_ms >= 0


class TestExecuteLoggingAndConcurrency:
    def test_each_call_is_logged_with_tool_outcome_and_duration(self, registry, make_tool, ctx, caplog):
        _register(registry, make_tool)
        with caplog.at_level(logging.INFO, logger="bioagents.tools.registry"):
            registry.execute("echo", {"text": "hi"}, ctx)
            registry.execute("echo", {"text": 5}, ctx)
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any("tool=echo" in m and "ok=True" in m and "duration_ms=" in m for m in messages)
        assert any("tool=echo" in m and "ok=False" in m and "error_kind=invalid_arguments" in m for m in messages)

    def test_log_does_not_contain_input_values(self, registry, make_tool, ctx, caplog):
        _register(registry, make_tool)
        with caplog.at_level(logging.DEBUG, logger="bioagents.tools.registry"):
            registry.execute("echo", {"text": "SECRET_TEXT_VALUE"}, ctx)
            registry.execute("echo", {"text": ["SECRET_TEXT_VALUE"]}, ctx)
        assert "SECRET_TEXT_VALUE" not in caplog.text

    def test_parallel_executes_are_independent(self, registry, make_tool, ctx):
        def square(args, ctx):
            time.sleep(0.01)
            return args.n**2

        model = create_model("N", __config__=ConfigDict(extra="forbid"), n=(int, ...))
        _register(registry, make_tool, name="square", input_model=model, fn=square)
        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(lambda i: registry.execute("square", {"n": i}, ctx), range(40)))
        assert all(r.ok for r in results)
        assert [r.data for r in results] == [i * i for i in range(40)]

    def test_never_raises_for_a_grab_bag_of_bad_calls(self, registry, make_tool, ctx):
        _register(registry, make_tool, name="search", input_model=SearchArgs)
        names = [None, "", "search", "x" * 5000, [], {}, 5]
        inputs = [None, [], {}, "x", 5, {"query": 1}, {"query": "q", "k": 99}, {1: 2}, {"query": "q", "tags": [object()]}]
        for name in names:
            for raw in inputs:
                result = registry.execute(name, raw, ctx)
                assert isinstance(result, ToolResult)
                assert result.ok is False
                assert result.error_kind in {"unknown_tool", "invalid_arguments"}


class _LaxArgs(BaseModel):
    """A model that is NOT strict on its own: pydantic would happily coerce "5" to 5 and True to 1."""

    model_config = ConfigDict(extra="forbid")

    n: int
    flag: bool = False


class TestStrictValidation:
    def test_string_for_int_field_is_rejected_even_if_model_is_not_strict(self, registry, ctx, make_tool):
        # sanity: this model really does coerce in lax mode
        assert _LaxArgs.model_validate({"n": "5"}).n == 5
        rec = Recorder()
        registry.register(make_tool(name="lax", input_model=_LaxArgs, fn=rec))
        result = registry.execute("lax", {"n": "5"}, ctx)
        assert result.ok is False
        assert result.error_kind == "invalid_arguments"
        assert result.content.startswith("Invalid arguments for lax:\n")
        assert "n:" in result.content
        assert rec.calls == []

    def test_bool_for_int_field_is_rejected(self, registry, ctx, make_tool):
        rec = Recorder()
        registry.register(make_tool(name="lax", input_model=_LaxArgs, fn=rec))
        result = registry.execute("lax", {"n": True}, ctx)
        assert result.error_kind == "invalid_arguments"
        assert rec.calls == []

    def test_int_for_bool_field_is_rejected(self, registry, ctx, make_tool):
        registry.register(make_tool(name="lax", input_model=_LaxArgs, fn=Recorder()))
        result = registry.execute("lax", {"n": 1, "flag": 1}, ctx)
        assert result.error_kind == "invalid_arguments"

    def test_correctly_typed_input_still_runs(self, registry, ctx, make_tool):
        rec = Recorder()
        registry.register(make_tool(name="lax", input_model=_LaxArgs, fn=rec))
        result = registry.execute("lax", {"n": 5, "flag": True}, ctx)
        assert result.ok is True
        assert rec.calls[0][0] == _LaxArgs(n=5, flag=True)
