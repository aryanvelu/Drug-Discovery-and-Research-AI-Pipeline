"""Data types for the tool registry (contract section 5)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.config import Settings


class ToolContext(BaseModel):
    """Run-level context passed to every tool function."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id: str
    settings: Settings | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Tool(BaseModel):
    """A tool: name, description, argument model and the function that runs it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str  # ^[a-z][a-z0-9_]{0,63}$ (checked by ToolRegistry.register)
    description: str  # non-empty (checked by ToolRegistry.register)
    input_model: type[BaseModel]  # must set extra="forbid" (checked by ToolRegistry.register)
    fn: Callable[[BaseModel, ToolContext], Any]
    timeout_s: float = 30.0
    # Kept strict first when the API's strict-tool limits force some tools to be sent non-strict (contract 15.13).
    critical: bool = False


class ToolResult(BaseModel):
    """Outcome of one tool call; `content` is what the model sees."""

    tool_name: str
    ok: bool
    content: str  # JSON string on success, plain error text on failure
    data: Any = None  # python value on success
    error_kind: Literal["unknown_tool", "invalid_arguments", "timeout", "exception"] | None = None
    duration_ms: int = 0
