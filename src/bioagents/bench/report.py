"""Comparing two profiles and printing them as plain text (ticket T1).

`compare` turns a before and an after `RunProfile` into one mapping of metric -> before / after /
delta / pct_change, and the two `format_*` functions render a profile or a comparison as text that can
be pasted into a report.

The one thing to be careful about here is division: a baseline of zero is normal (a run that made no
HTTP request, a cache-hit ratio that started at 0.0), so `pct_change` is **None** whenever the before
value is 0 rather than infinity, a ZeroDivisionError or a misleading "+100%". An unknown cost (None,
when a model has no price) propagates as None through `delta` and `pct_change` too, so an
unmeasurable run never looks like an improvement.

`delta` is always after - before, so a negative delta means the metric went down. Whether down is good
depends on the metric, which is the reader's judgement, not this module's: no "improvement" column is
printed and no metric is labelled better or worse.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .record import RunProfile

Number = float | int | None
Comparison = dict[str, dict[str, Any]]

_RATIO_METRICS = frozenset({"cache_hit_ratio", "http_cache_hit_ratio"})
_COST_METRICS = frozenset({"total_cost_usd"})


def compare(before: RunProfile, after: RunProfile) -> dict:
    """Compare two runs metric by metric: before, after, delta and percentage change.

    The result maps each metric name to `{"before", "after", "delta", "pct_change"}`, plus a `"runs"`
    entry naming the two profiles (agent and label) so a rendered table says what was compared. A
    metric missing from one of the runs is treated as missing on that side: its delta and percentage
    change are None.
    """
    before_metrics = before.metrics()
    after_metrics = after.metrics()
    names = list(before_metrics) + [name for name in after_metrics if name not in before_metrics]
    result: Comparison = {
        "runs": {
            "before": {"agent": before.agent, "label": before.label},
            "after": {"agent": after.agent, "label": after.label},
        }
    }
    for name in names:
        before_value = before_metrics.get(name)
        after_value = after_metrics.get(name)
        result[name] = {
            "before": before_value,
            "after": after_value,
            "delta": _delta(before_value, after_value),
            "pct_change": _pct_change(before_value, after_value),
        }
    return result


def _delta(before: Number, after: Number) -> float | int | None:
    """after - before, or None when either side is unknown."""
    if before is None or after is None:
        return None
    return after - before


def _pct_change(before: Number, after: Number) -> float | None:
    """Percentage change from `before` to `after`; None when either side is unknown or before is 0."""
    if before is None or after is None or before == 0:
        return None
    return (after - before) / abs(before) * 100.0


def format_profile(profile: RunProfile) -> str:
    """A one-run summary: headline numbers, then per-phase and per-host breakdowns."""
    header = f"run: {profile.agent}" + (f" [{profile.label}]" if profile.label else "")
    lines = [
        header,
        f"started: {profile.started_at.isoformat()}",
        "",
    ]
    width = max((len(name) for name in profile.metrics()), default=0)
    for name, value in profile.metrics().items():
        lines.append(f"{name:<{width}}  {_format_value(name, value)}")
    if profile.phases:
        lines += ["", "phases (name, wall ms, count):"]
        for phase in profile.phases:
            lines.append(f"  {phase.name}: {phase.wall_ms:.1f} ms over {phase.count}")
    by_host = profile.http_by_host
    if by_host:
        lines += ["", "http by host (count, wall ms):"]
        for host in sorted(by_host):
            count, total_ms = by_host[host]
            lines.append(f"  {host}: {count} request(s), {total_ms:.1f} ms")
    return "\n".join(lines)


def format_table(comparison: Mapping[str, Any]) -> str:
    """A plain-text before/after table of a `compare` result, ready to paste into a report."""
    runs = comparison.get("runs") or {}
    before_label = _run_name(runs.get("before"), "before")
    after_label = _run_name(runs.get("after"), "after")
    rows = [
        (
            name,
            _format_value(name, entry.get("before")),
            _format_value(name, entry.get("after")),
            _format_value(name, entry.get("delta"), signed=True),
            _format_pct(entry.get("pct_change")),
        )
        for name, entry in comparison.items()
        if name != "runs" and isinstance(entry, Mapping)
    ]
    headings = ("metric", before_label, after_label, "delta", "change")
    widths = [
        max(len(headings[column]), max((len(row[column]) for row in rows), default=0))
        for column in range(len(headings))
    ]
    lines = [_row(headings, widths), _row(tuple("-" * width for width in widths), widths)]
    lines += [_row(row, widths) for row in rows]
    return "\n".join(lines)


def _row(cells: tuple[str, ...], widths: list[int]) -> str:
    """One table row: the metric name left-aligned, every number right-aligned under its heading."""
    first = cells[0].ljust(widths[0])
    rest = "  ".join(cell.rjust(width) for cell, width in zip(cells[1:], widths[1:], strict=True))
    return f"{first}  {rest}".rstrip()


def _run_name(run: Any, fallback: str) -> str:
    """The column heading for one side of a comparison: its label, else its agent, else the fallback."""
    if not isinstance(run, Mapping):
        return fallback
    label = str(run.get("label") or "").strip()
    agent = str(run.get("agent") or "").strip()
    return label or agent or fallback


def _format_value(name: str, value: Any, *, signed: bool = False) -> str:
    """Render one metric value: ratios to 3 decimals, costs to 4, times to 1, counts as integers."""
    if value is None:
        return "n/a"
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return str(value)
    if name in _RATIO_METRICS:
        text = f"{value:.3f}"
    elif name in _COST_METRICS:
        text = f"{value:.4f}"
    elif name.endswith("_ms"):
        text = f"{value:.1f}"
    elif isinstance(value, int):
        text = str(value)
    else:
        text = f"{value:.2f}"
    if signed and value > 0:
        text = f"+{text}"
    return text


def _format_pct(value: Any) -> str:
    """A percentage change with a sign, or `n/a` when it could not be computed (a zero baseline)."""
    if value is None:
        return "n/a"
    return f"{value:+.1f}%"
