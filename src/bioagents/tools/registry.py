"""Tool registry: registration checks, strict-mode schemas, validated and time-limited execution."""
from __future__ import annotations

import copy
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from bioagents.llm.types import ToolSpec
from bioagents.tools.types import Tool, ToolContext, ToolResult

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
MAX_CONTENT_CHARS = 20_000
TRUNCATION_MARKER = "...[truncated]"
_MAX_ERROR_CHARS = 500
_MAX_VALIDATION_LINES = 10

# --- strict-mode schema rules (see shared/tool-use-concepts.md, "JSON Schema Limitations") ---
_STRICT_FORMATS = {"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"}
# Kept as they are (values are copied untouched).
_KEEP = {"type", "enum", "const", "description", "title", "required", "$ref"}
# Unsupported constraints: removed from the advertised schema, but mentioned in the description
# so the model can still respect them. Pydantic keeps enforcing all of them in execute().
_HINT = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "pattern", "maxItems", "uniqueItems",
}


def _strict_schema(node: Any) -> Any:
    """Return a copy of a JSON schema node reduced to what strict tool use accepts."""
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    hints: list[str] = []
    for key, value in node.items():
        if key in _KEEP:
            out[key] = copy.deepcopy(value)
        elif key == "$defs" and isinstance(value, dict):
            out[key] = {name: _strict_schema(sub) for name, sub in value.items()}
        elif key == "properties" and isinstance(value, dict):
            out[key] = {name: _strict_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = _strict_schema(value)
        elif key in ("anyOf", "allOf") and isinstance(value, list):
            out[key] = [_strict_schema(sub) for sub in value]
        elif key == "oneOf" and isinstance(value, list):
            out.setdefault("anyOf", [_strict_schema(sub) for sub in value])  # oneOf is not supported
        elif key == "minItems":
            if value in (0, 1):
                out[key] = value
            else:
                hints.append(f"{key}={value}")
        elif key == "format":
            if value in _STRICT_FORMATS:
                out[key] = value
            else:
                hints.append(f"{key}={value}")
        elif key in _HINT:
            hints.append(f"{key}={value}")
        # anything else (default, additionalProperties, discriminator, examples, ...) is dropped
    if out.get("type") == "object" or "properties" in out:
        out.setdefault("properties", {})
        out["additionalProperties"] = False  # required on every object in strict mode
    if hints:
        note = "Constraints: " + ", ".join(hints)
        out["description"] = f"{out['description']}\n\n{note}" if out.get("description") else note
    return out


# --- strict-tool limits per request (contract 15.13): the API allows 20 tools / 24 optional / 16 union parameters,
# combined across every strict tool; these margins leave room for the unpublished grammar-size limit.
STRICT_MAX_TOOLS = 20
STRICT_MAX_OPTIONAL = 22
STRICT_MAX_UNION = 14
# The grammar-size limit, which the counts above do NOT capture. Agent 6 passed every count and was
# still refused: HTTP 400 "The compiled grammar is too large, which would cause performance issues.
# Simplify your tool schemas or reduce the number of strict tools." The limit is unpublished, so this
# is an empirical bound from three agents measured on 2026-11-05, as serialized strict-schema bytes:
#   agent 12  6,616 -> accepted
#   agent 7   9,151 -> accepted
#   agent 6  15,969 -> REFUSED
# 10,000 sits just above the largest accepted set and far below the refused one. It is a ceiling we
# chose, not one the API documents: if a request is ever refused for grammar size while `fits` is true,
# lower this rather than widening it.
STRICT_MAX_SCHEMA_CHARS = 10_000


@dataclass(frozen=True)
class ToolCost:
    """One advertised tool's share of the strict-tool limits."""

    name: str
    optional: int  # properties not in `required`, every object level, $refs expanded
    union: int  # nodes using anyOf or a type array (e.g. a pydantic `X | None` field)
    strict: bool
    schema_chars: int = 0  # serialized schema size, the proxy for the compiled grammar


@dataclass(frozen=True)
class StrictBudget:
    """Per-tool costs and the totals over the tools sent strict, against the margins above."""

    tools: list[ToolCost]
    strict_tools: int
    optional: int
    union: int
    schema_chars: int = 0

    @property
    def fits(self) -> bool:
        return (
            self.strict_tools <= STRICT_MAX_TOOLS
            and self.optional <= STRICT_MAX_OPTIONAL
            and self.union <= STRICT_MAX_UNION
            and self.schema_chars <= STRICT_MAX_SCHEMA_CHARS
        )

    @property
    def non_strict(self) -> list[str]:
        return [cost.name for cost in self.tools if not cost.strict]


def schema_cost(schema: dict[str, Any]) -> tuple[int, int]:
    """(optional, union) parameter counts of one input schema, counted the documented way: $refs expanded per use."""
    defs = schema.get("$defs") if isinstance(schema.get("$defs"), dict) else {}
    counts = [0, 0]

    def walk(node: Any, stack: tuple[str, ...]) -> None:
        if not isinstance(node, dict):
            return
        ref = node.get("$ref")
        if isinstance(ref, str):
            name = ref.rsplit("/", 1)[-1]
            if name not in stack:  # a recursive model is counted once along each path
                walk(defs.get(name), (*stack, name))
            return
        if "anyOf" in node or isinstance(node.get("type"), list):
            counts[1] += 1
        props = node.get("properties")
        if isinstance(props, dict):
            required = set(node.get("required") or [])
            counts[0] += sum(1 for key in props if key not in required)
            for sub in props.values():
                walk(sub, stack)
        walk(node.get("items"), stack)
        for sub in node.get("anyOf") or []:
            walk(sub, stack)

    walk({key: value for key, value in schema.items() if key != "$defs"}, ())
    return counts[0], counts[1]


def grammar_cost(schema: dict[str, Any]) -> int:
    """Serialized size of one input schema: the proxy for its share of the compiled grammar."""
    return len(json.dumps(schema, separators=(",", ":"), sort_keys=True, default=str))


def strict_budget(specs: list[ToolSpec]) -> StrictBudget:
    """Report each spec's cost and the totals over the specs marked strict (pure; no side effects)."""
    costs = [
        ToolCost(spec.name, *schema_cost(spec.input_schema), strict=spec.strict,
                 schema_chars=grammar_cost(spec.input_schema))
        for spec in specs
    ]
    strict = [cost for cost in costs if cost.strict]
    return StrictBudget(
        tools=costs,
        strict_tools=len(strict),
        optional=sum(cost.optional for cost in strict),
        union=sum(cost.union for cost in strict),
        schema_chars=sum(cost.schema_chars for cost in strict),
    )


def _truncate(text: str, limit: int) -> str:
    """Cut text to at most `limit` characters, ending in a visible marker when cut."""
    if len(text) <= limit:
        return text
    return text[: limit - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _short(value: Any, limit: int = 100) -> str:
    """Safe short text for a name that came from the model (may be any type or very long)."""
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _format_validation_error(exc: ValidationError) -> str:
    """One 'field: problem' line per error; no input values, no stack trace."""
    lines = []
    for err in exc.errors(include_url=False, include_input=False, include_context=False)[:_MAX_VALIDATION_LINES]:
        field = _short(".".join(str(part) for part in err["loc"]) or "(arguments)")
        lines.append(f"{field}: {err['msg']}")
    extra = exc.error_count() - len(lines)
    if extra > 0:
        lines.append(f"... and {extra} more problem(s)")
    return "\n".join(lines)


class ToolRegistry:
    """Holds tools, advertises them to the model, and runs them safely."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._tools: dict[str, Tool] = {}
        self._schemas: dict[str, dict[str, Any]] = {}  # advertised (strict) schema per tool
        self._clock = clock

    def register(self, tool: Tool) -> None:
        """Add a tool after checking its name, description, timeout and argument model."""
        name = tool.name
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError(f"invalid tool name {_short(name)!r}: must match {_NAME_RE.pattern}")
        if not isinstance(tool.description, str) or not tool.description.strip():
            raise ValueError(f"tool {name!r}: description must be non-empty")
        model = tool.input_model
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise ValueError(f"tool {name!r}: input_model must be a pydantic BaseModel subclass")
        if model.model_config.get("extra") != "forbid":
            raise ValueError(f"tool {name!r}: input_model must set model_config extra='forbid'")
        if not callable(tool.fn):
            raise ValueError(f"tool {name!r}: fn must be callable")
        timeout = tool.timeout_s
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"tool {name!r}: timeout_s must be a positive finite number")
        if name in self._tools:
            raise ValueError(f"tool {name!r} is already registered")
        try:
            schema = _strict_schema(model.model_json_schema())
        except Exception as exc:  # e.g. a field type with no JSON schema
            raise ValueError(f"tool {name!r}: cannot build JSON schema: {exc}") from exc
        self._tools[name] = tool
        self._schemas[name] = schema

    def get(self, name: str) -> Tool | None:
        """Return the tool registered under `name`, or None."""
        try:
            return self._tools.get(name)
        except TypeError:  # unhashable name
            return None

    def specs(self) -> list[ToolSpec]:
        """Advertise all tools (unsupported schema keywords removed), strict while the API's limits allow.

        Critical tools are considered first, then the rest in registration order; a tool that would push the
        strict totals past the margins is sent non-strict (contract 15.13). Arguments are validated in
        `execute` either way (rule 4). Specs come back in registration order.
        """
        order = sorted(self._tools, key=lambda name: not self._tools[name].critical)  # stable: keeps registration order
        strict: set[str] = set()
        tools = optional = union = chars = 0
        for name in order:
            cost_optional, cost_union = schema_cost(self._schemas[name])
            cost_chars = grammar_cost(self._schemas[name])
            if (
                tools + 1 <= STRICT_MAX_TOOLS
                and optional + cost_optional <= STRICT_MAX_OPTIONAL
                and union + cost_union <= STRICT_MAX_UNION
                # The grammar-size ceiling. Without it a registry could pass every count and still be
                # refused with "the compiled grammar is too large" -- which is what happened to agent 6.
                and chars + cost_chars <= STRICT_MAX_SCHEMA_CHARS
            ):
                strict.add(name)
                tools, optional, union = tools + 1, optional + cost_optional, union + cost_union
                chars += cost_chars
            elif self._tools[name].critical:
                logger.warning("critical tool %s does not fit the strict-tool limits; sent non-strict", name)
        left_out = [name for name in self._tools if name not in strict]
        if left_out:
            logger.info("tools sent non-strict to stay within the strict-tool limits: %s", ", ".join(left_out))
        return [
            ToolSpec(
                name=name,
                description=tool.description,
                input_schema=copy.deepcopy(self._schemas[name]),
                strict=name in strict,
            )
            for name, tool in self._tools.items()
        ]

    def execute(self, name: str, raw_input: Any, ctx: ToolContext) -> ToolResult:
        """Validate the arguments and run the tool with a timeout; never raises."""
        start = self._safe_clock()
        try:
            result = self._execute(name, raw_input, ctx)
        except Exception as exc:  # last-resort guard: execute() must not raise (Ctrl-C still passes)
            logger.exception("tool registry internal error for %s", _short(name))
            result = ToolResult(
                tool_name=_short(name), ok=False, error_kind="exception",
                content=_truncate(f"{type(exc).__name__}: {exc}", _MAX_ERROR_CHARS + 50),
            )
        result.duration_ms = max(0, int((self._safe_clock() - start) * 1000))
        logger.info(
            "tool=%s ok=%s error_kind=%s duration_ms=%d",
            result.tool_name, result.ok, result.error_kind, result.duration_ms,
        )
        return result

    def _safe_clock(self) -> float:
        try:
            return float(self._clock())
        except Exception:
            return 0.0

    def _fail(self, name: str, kind: str, message: str) -> ToolResult:
        return ToolResult(tool_name=name, ok=False, content=message, error_kind=kind)  # type: ignore[arg-type]

    def _execute(self, name: Any, raw_input: Any, ctx: ToolContext) -> ToolResult:
        label = _short(name)
        tool = self.get(name) if isinstance(name, str) else None
        if tool is None:
            available = ", ".join(sorted(self._tools)) or "(none)"
            return self._fail(label, "unknown_tool", f"Unknown tool {label!r}. Available tools: {available}")

        if not isinstance(raw_input, dict):
            return self._fail(
                label, "invalid_arguments",
                f"Invalid arguments for {label}: expected a JSON object, got {type(raw_input).__name__}",
            )
        try:
            args = tool.input_model.model_validate(raw_input, strict=True)
        except ValidationError as exc:
            return self._fail(label, "invalid_arguments", f"Invalid arguments for {label}:\n{_format_validation_error(exc)}")
        except Exception as exc:  # a custom validator raised something that is not a ValueError
            return self._fail(label, "invalid_arguments", f"Invalid arguments for {label}: {type(exc).__name__}")

        outcome: dict[str, Any] = {}

        def work() -> None:
            try:
                outcome["value"] = tool.fn(args, ctx)
            except BaseException as exc:  # includes SystemExit etc.; must not escape the thread
                outcome["error"] = exc

        # A plain daemon thread, not a ThreadPoolExecutor: an executor joins its workers on exit, so a
        # stuck tool would block the caller (and interpreter shutdown). A timed-out thread cannot be
        # killed in Python; it is abandoned and keeps running in the background until fn returns.
        thread = threading.Thread(target=work, name=f"tool-{label}", daemon=True)
        thread.start()
        thread.join(tool.timeout_s)
        if thread.is_alive():
            logger.warning("tool %s timed out after %ss; worker thread abandoned", label, tool.timeout_s)
            return self._fail(label, "timeout", f"Tool {label} timed out after {tool.timeout_s:g} seconds")

        if "error" in outcome:
            exc = outcome["error"]
            logger.warning("tool %s raised %s", label, type(exc).__name__, exc_info=exc)
            message = _truncate(f"{type(exc).__name__}: {exc}", _MAX_ERROR_CHARS)
            return self._fail(label, "exception", message)

        value = outcome.get("value")
        try:
            text = to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8")
        except Exception as exc:
            return self._fail(
                label, "exception", _truncate(f"Result of {label} could not be serialised: {type(exc).__name__}: {exc}", _MAX_ERROR_CHARS)
            )
        return ToolResult(tool_name=label, ok=True, content=_truncate(text, MAX_CONTENT_CHARS), data=value)
