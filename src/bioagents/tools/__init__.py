"""Tool registry with argument validation (contract section 5)."""
from __future__ import annotations

from bioagents.tools.evidence import (
    QUOTED_SPAN_RE,
    blank_verified_quotes,
    evidence_values,
    span_is_evidence,
)
from bioagents.tools.registry import ToolRegistry
from bioagents.tools.types import Tool, ToolContext, ToolResult

__all__ = [
    "QUOTED_SPAN_RE",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "blank_verified_quotes",
    "evidence_values",
    "span_is_evidence",
]
