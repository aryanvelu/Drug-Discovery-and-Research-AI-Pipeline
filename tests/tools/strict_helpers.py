"""Shared assertions for contract 15.13: tools are strict only within the API's strict-tool limits."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from bioagents.llm.types import ToolSpec
from bioagents.tools.registry import strict_budget


def assert_strict_within_budget(specs: Sequence[ToolSpec], critical: Iterable[str] = ()) -> None:
    """The strict tools fit the margins; each named critical tool is strict; and when every tool would fit
    (a small registry), every tool is strict - nothing is sent non-strict without need."""
    specs = list(specs)
    assert strict_budget(specs).fits, strict_budget(specs)
    by_name = {spec.name: spec.strict for spec in specs}
    for name in critical:
        assert by_name[name] is True, f"critical tool {name} must be strict"
    if strict_budget([spec.model_copy(update={"strict": True}) for spec in specs]).fits:
        assert all(by_name.values()), {name for name, strict in by_name.items() if not strict}
