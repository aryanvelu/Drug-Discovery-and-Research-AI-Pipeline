"""Tool registry: registration checks, strict-mode schemas, validated and time-limited execution."""
from __future__ import annotations

import copy
import logging
import math
import re
import threading
import time
from collections.abc import Callable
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
        """Advertise all tools as strict ToolSpecs (unsupported schema keywords removed)."""
        return [
            ToolSpec(
                name=name,
                description=tool.description,
                input_schema=copy.deepcopy(self._schemas[name]),
                strict=True,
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
