"""Tool registry: registration checks, strict-mode schemas, validated and time-limited execution."""
from __future__ import annotations

import copy
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Collection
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
# is an empirical bound from the sets measured on 2026-11-05, as serialized strict-schema bytes:
#   agent 12  6,616 over  7 tools -> accepted
#   probe     5,240 over 10 tools -> accepted
#   agent 7   9,151 over  9 tools -> accepted
#   probe     9,436 over 14 tools -> REFUSED
#   agent 6  15,969 over 11 tools -> REFUSED
#
# ADVISORY, NOT A GUARANTEE (contract 18.25). The real limit is not a byte count: 9,151 bytes over 9
# tools is accepted while 9,436 over 14 is refused, so tool count and schema shape feed the compiled
# grammar too and no metric computable here predicts the boundary. This ceiling is only a cheap
# pre-filter so the common case never pays a refused call. The guarantee comes from the runtime
# fallback in bioagents.agent.loop, which catches the refusal, drops the largest non-critical strict
# tool (see `ToolRegistry.next_downgrade`) and retries. Do not tune this number and trust it.
STRICT_MAX_SCHEMA_CHARS = 10_000
# The predictor that actually works. Measured against the live API on 2026-11-05 with synthetic tools
# (all properties required, plain strings, no descriptions) plus the real agents:
#   1 tool x 20 props  =  20 total -> accepted      8 tools x  8 props =  64 total -> REFUSED
#  20 tools x  1 prop  =  20 total -> accepted      9 tools x  8 props =  72 total -> REFUSED
#  11 tools x  2 props =  22 total -> accepted     10 tools x  8 props =  80 total -> REFUSED
#  10 tools x  6 props =  60 total -> accepted     12 tools x  7 props =  84 total -> REFUSED
#   agent 7             =  34 total -> accepted     20 tools x  6 props = 120 total -> REFUSED
#   agent 12            =  35 total -> accepted      9 tools x 12 props = 108 total -> REFUSED
# So it is neither tool count nor serialized size: 20 tools at 2,040 bytes are accepted while 9 tools
# at 3,726 bytes are refused, and one tool with 20 properties is fine. What tracks the boundary is the
# TOTAL number of properties over every strict tool, every object level, $refs expanded per use -- the
# grammar's branching surface. The boundary sits between 60 (accepted) and 64 (refused); 60 is the
# largest value observed to work, so it is the ceiling, with no margin invented on top of it.
STRICT_MAX_PROPERTIES = 60


@dataclass(frozen=True)
class StrictDowngrade:
    """One tool the grammar-size fallback may stop sending strict, with the schema size that costs."""

    name: str
    grammar_cost: int


@dataclass(frozen=True)
class ToolCost:
    """One advertised tool's share of the strict-tool limits."""

    name: str
    optional: int  # properties not in `required`, every object level, $refs expanded
    union: int  # nodes using anyOf or a type array (e.g. a pydantic `X | None` field)
    strict: bool
    schema_chars: int = 0  # serialized schema size (weak predictor; kept for diagnostics)
    properties: int = 0    # total properties, the count that tracks the grammar limit


@dataclass(frozen=True)
class StrictBudget:
    """Per-tool costs and the totals over the tools sent strict, against the margins above."""

    tools: list[ToolCost]
    strict_tools: int
    optional: int
    union: int
    schema_chars: int = 0
    properties: int = 0

    @property
    def fits(self) -> bool:
        return (
            self.strict_tools <= STRICT_MAX_TOOLS
            and self.optional <= STRICT_MAX_OPTIONAL
            and self.union <= STRICT_MAX_UNION
            and self.schema_chars <= STRICT_MAX_SCHEMA_CHARS
            and self.properties <= STRICT_MAX_PROPERTIES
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


def property_cost(schema: dict[str, Any]) -> int:
    """Every property at every object level, $refs expanded per use: the grammar's branching surface.

    This is the count that tracks the API's compiled-grammar limit (see STRICT_MAX_PROPERTIES). It
    differs from `schema_cost`'s `optional`, which counts only properties NOT in `required` -- a tool
    whose fields are all required costs 0 there and its full property count here.
    """
    defs = schema.get("$defs") if isinstance(schema.get("$defs"), dict) else {}
    total = 0

    def walk(node: Any, stack: tuple[str, ...]) -> None:
        nonlocal total
        if not isinstance(node, dict):
            return
        ref = node.get("$ref")
        if isinstance(ref, str):
            name = ref.rsplit("/", 1)[-1]
            if name not in stack:  # a recursive model is counted once along each path
                walk(defs.get(name), (*stack, name))
            return
        props = node.get("properties")
        if isinstance(props, dict):
            total += len(props)
            for sub in props.values():
                walk(sub, stack)
        walk(node.get("items"), stack)
        for sub in node.get("anyOf") or []:
            walk(sub, stack)

    walk({key: value for key, value in schema.items() if key != "$defs"}, ())
    return total


def grammar_cost(schema: dict[str, Any]) -> int:
    """Serialized size of one input schema: the proxy for its share of the compiled grammar."""
    return len(json.dumps(schema, separators=(",", ":"), sort_keys=True, default=str))


def strict_budget(specs: list[ToolSpec]) -> StrictBudget:
    """Report each spec's cost and the totals over the specs marked strict (pure; no side effects)."""
    costs = [
        ToolCost(spec.name, *schema_cost(spec.input_schema), strict=spec.strict,
                 schema_chars=grammar_cost(spec.input_schema),
                 properties=property_cost(spec.input_schema))
        for spec in specs
    ]
    strict = [cost for cost in costs if cost.strict]
    return StrictBudget(
        tools=costs,
        strict_tools=len(strict),
        optional=sum(cost.optional for cost in strict),
        union=sum(cost.union for cost in strict),
        schema_chars=sum(cost.schema_chars for cost in strict),
        properties=sum(cost.properties for cost in strict),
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
        # execute() may be called from several threads at once (the loop can fan a turn's tool calls out over
        # a thread pool; see LoopConfig.max_parallel_tools). It only reads _tools and _schemas, which are
        # written during registration, so the one piece of shared state left is the clock: this serializes the
        # two reads that time a call, since an injected test clock need not be thread-safe. Registration
        # itself is not concurrent -- register all tools before the loop starts.
        self._clock_lock = threading.Lock()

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

    def _forced_names(self, force_non_strict: Collection[str]) -> frozenset[str]:
        """The subset of `force_non_strict` that may actually be downgraded: known, non-critical tools."""
        names: set[str] = set()
        for name in force_non_strict or ():
            if not isinstance(name, str) or name not in self._tools:
                continue
            if self._tools[name].critical:
                # Defence in depth: the grammar fallback never asks for this, and must not get it if it does.
                logger.warning("refusing to send critical tool %s non-strict", name)
                continue
            names.add(name)
        return frozenset(names)

    def _strict_names(self, force_non_strict: Collection[str] = ()) -> set[str]:
        """Which tools are sent strict: critical first, then registration order, within the margins."""
        forced = self._forced_names(force_non_strict)
        order = sorted(self._tools, key=lambda name: not self._tools[name].critical)  # stable: keeps registration order
        strict: set[str] = set()
        tools = optional = union = chars = props = 0
        for name in order:
            cost_optional, cost_union = schema_cost(self._schemas[name])
            cost_chars = grammar_cost(self._schemas[name])
            cost_props = property_cost(self._schemas[name])
            if (
                tools + 1 <= STRICT_MAX_TOOLS
                and optional + cost_optional <= STRICT_MAX_OPTIONAL
                and union + cost_union <= STRICT_MAX_UNION
                # The grammar-size ceilings: a cheap pre-filter only (see STRICT_MAX_SCHEMA_CHARS and
                # STRICT_MAX_PROPERTIES). The runtime fallback in the loop is what makes the guarantee.
                and chars + cost_chars <= STRICT_MAX_SCHEMA_CHARS
                and props + cost_props <= STRICT_MAX_PROPERTIES
            ):
                # A forced tool still spends its allowance even though it is not sent strict. Without that,
                # dropping the largest tool would free room for one the margins had excluded, and the retried
                # request need not be any smaller than the refused one. Charging it keeps the strict set equal
                # to "what the margins allow, minus what was dropped", so every drop strictly shrinks it.
                if name not in forced:
                    strict.add(name)
                tools, optional, union = tools + 1, optional + cost_optional, union + cost_union
                chars += cost_chars
                props += cost_props
            elif self._tools[name].critical:
                logger.warning("critical tool %s does not fit the strict-tool limits; sent non-strict", name)
        return strict

    def next_downgrade(self, force_non_strict: Collection[str] = ()) -> StrictDowngrade | None:
        """The largest non-critical tool still sent strict, by `grammar_cost`, or None if only critical ones are.

        This is what the loop's grammar-size fallback drops next (contract 18.25). None means there is nothing
        safe left to give up: the caller must fail loudly rather than downgrade a critical tool.
        """
        strict = self._strict_names(force_non_strict)
        candidates = [name for name in strict if not self._tools[name].critical]
        if not candidates:
            return None
        costs = {name: grammar_cost(self._schemas[name]) for name in candidates}
        name = max(candidates, key=lambda candidate: (costs[candidate], candidate))  # ties: by name, deterministic
        return StrictDowngrade(name=name, grammar_cost=costs[name])

    def specs(self, force_non_strict: Collection[str] = ()) -> list[ToolSpec]:
        """Advertise all tools (unsupported schema keywords removed), strict while the API's limits allow.

        Critical tools are considered first, then the rest in registration order; a tool that would push the
        strict totals past the margins is sent non-strict (contract 15.13). `force_non_strict` names tools
        that must be sent non-strict whatever the budget says -- the loop's recovery from a compiled-grammar
        refusal (contract 18.25); critical names in it are ignored with a warning. With no argument the
        behaviour is unchanged.

        Strictness only buys API-side schema enforcement. Every tool's arguments are still validated against
        its pydantic model in `execute` before the body runs, strict or not (rule 4): a downgrade here must
        never be read as permission to skip that validation. Specs come back in registration order.
        """
        strict = self._strict_names(force_non_strict)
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
        """Validate the arguments and run the tool with a timeout; never raises.

        Validation here is unconditional and does not depend on how the tool was advertised (rule 4). A tool
        sent non-strict -- by the budget of contract 15.13 or by the grammar-size fallback of 18.25 -- loses
        only the API's own schema enforcement; its pydantic model is still checked before the body runs.
        """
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
            with self._clock_lock:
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
        # This holds when execute() is itself called from a pool worker: the abandoned thread is this
        # watchdog's, not the pool's, so the worker is released after at most timeout_s and the pool's
        # own shutdown join stays bounded by the slowest tool's timeout.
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
