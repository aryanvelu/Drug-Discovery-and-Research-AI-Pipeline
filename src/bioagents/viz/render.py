"""Draw a `ChartSpec` and hand back the bytes; nothing is written to disk.

matplotlib is imported *inside* the render functions, so importing `bioagents.viz` costs nothing and
no backend is chosen at import time. Drawing uses the object-oriented `Figure` API with a canvas
attached by hand: there is no `pyplot`, so there is no global figure registry to leak or to collide
with another thread in a web server.

Two things are deliberate here:

* **The bytes are deterministic.** Figure size, DPI and every style parameter are pinned, series and
  points are already sorted by `data.py`, the SVG's Dublin Core `Date` and the PNG's `Software` tag
  are removed, and `svg.hashsalt` is fixed so element ids are not random per run. The same spec
  therefore renders byte-identical output, which is how it can be tested.
* **Colour never carries meaning on its own.** A series is told apart by its marker shape and its
  hatch as well as its colour, the palette is colourblind-safe (Okabe-Ito) and uses no red/green
  pair as a signal, and a threshold is a labelled dashed line rather than a change of colour.

The caption, the notes and the count of excluded rows are drawn under the axes, so an image that
leaves this module always carries its data source and evidence tier with it.
"""
from __future__ import annotations

import io
import logging
import textwrap
import threading
from typing import TYPE_CHECKING, Any, Final

from bioagents.viz.data import ChartSeries, ChartSpec

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

#: Fixed geometry: two renders of one spec must agree byte for byte.
DEFAULT_WIDTH_IN: Final = 8.0
DEFAULT_HEIGHT_IN: Final = 5.0
DEFAULT_DPI: Final = 100

#: Okabe-Ito, a colourblind-safe qualitative palette. Order is fixed so colours are stable.
PALETTE: Final[tuple[str, ...]] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#000000",  # black
)
_MARKERS: Final[dict[str, str]] = {
    "circle": "o", "square": "s", "triangle": "^", "diamond": "D", "cross": "X",
}

#: rcParams pinned for every render. `svg.hashsalt` is the one that matters most for determinism:
#: without it matplotlib salts SVG element ids with a fresh uuid4 on each save.
_RC: Final[dict[str, Any]] = {
    "svg.hashsalt": "bioagents-viz",
    "svg.fonttype": "none",       # keep text as text: selectable, searchable and screen-readable
    "font.family": "sans-serif",
    "font.size": 9.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 9.0,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "hatch.linewidth": 0.6,
    "path.simplify": False,       # no size-dependent vertex pruning, so geometry is reproducible
}

#: matplotlib's rcParams are process-global, so one render at a time. Drawing is quick and this is
#: what makes the pinned style and the fixed hash salt safe when a web server renders on threads.
_RENDER_LOCK: Final = threading.Lock()

_CAPTION_WRAP: Final = 128
_NOTE_WRAP: Final = 118
_MAX_TICK_LABEL: Final = 20
_MAX_X_LABEL: Final = 110
_MAX_Y_LABEL: Final = 44
#: Where the x-axis label sits (axes fraction) once the tick labels are rotated out of its way.
_ROTATED_LABEL_Y: Final = -0.34
#: Above this many drawn points, the legend takes a fixed corner instead of the computed best one.
_LEGEND_BEST_LIMIT: Final = 200


def render_svg(
    spec: ChartSpec,
    *,
    width_in: float = DEFAULT_WIDTH_IN,
    height_in: float = DEFAULT_HEIGHT_IN,
    dpi: int = DEFAULT_DPI,
) -> bytes:
    """The chart as SVG bytes: vector, text kept as text, and no timestamp inside it."""
    return _render(spec, fmt="svg", width_in=width_in, height_in=height_in, dpi=dpi)


def render_png(
    spec: ChartSpec,
    *,
    width_in: float = DEFAULT_WIDTH_IN,
    height_in: float = DEFAULT_HEIGHT_IN,
    dpi: int = DEFAULT_DPI,
) -> bytes:
    """The chart as PNG bytes, for a markdown report or a terminal that cannot show SVG."""
    return _render(spec, fmt="png", width_in=width_in, height_in=height_in, dpi=dpi)


def _render(spec: ChartSpec, *, fmt: str, width_in: float, height_in: float, dpi: int) -> bytes:
    """Draw the spec into an in-memory buffer and return its bytes; nothing touches the filesystem."""
    if width_in <= 0 or height_in <= 0 or dpi <= 0:
        raise ValueError("width_in, height_in and dpi must all be positive")
    import matplotlib
    import matplotlib.style

    with _RENDER_LOCK, matplotlib.style.context(_RC, after_reset=True):
        from matplotlib.figure import Figure

        figure = Figure(figsize=(width_in, height_in), dpi=dpi)
        buffer = io.BytesIO()
        try:
            _draw(spec, figure)
            _attach_canvas(figure, fmt)
            metadata = {"Date": None} if fmt == "svg" else {"Software": None}
            figure.savefig(buffer, format=fmt, dpi=dpi, metadata=metadata)
        finally:
            figure.clear()
        drawn = buffer.getvalue()
    logger.debug(
        "rendered a %s chart as %s: %d point(s), %d excluded, %d bytes",
        spec.kind, fmt, sum(len(series.points) for series in spec.series), len(spec.excluded), len(drawn),
    )
    return drawn


def _attach_canvas(figure: Figure, fmt: str) -> None:
    """Give the figure the backend canvas for this format, without going through pyplot."""
    if fmt == "svg":
        from matplotlib.backends.backend_svg import FigureCanvasSVG

        FigureCanvasSVG(figure)
        return
    if fmt == "png":
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        FigureCanvasAgg(figure)
        return
    raise ValueError(f"unsupported format {fmt!r}: this module renders 'svg' and 'png'")


# ------------------------------------------------------------------------------------- drawing


def _safe(text: str, limit: int | None = None) -> str:
    r"""Text matplotlib will not try to parse: a bare `$` would start mathtext and raise.

    Tool results carry gene symbols, cell-type labels and compound ids from outside this codebase, so
    every string that reaches matplotlib goes through here.
    """
    cleaned = " ".join(str(text or "").split()).replace("$", r"\$")
    if limit is not None and len(cleaned) > limit:
        cleaned = cleaned[: limit - 1] + "\u2026"
    return cleaned


def _footer_lines(spec: ChartSpec) -> list[str]:
    """The caption, the excluded count and the notes, wrapped to fixed widths."""
    lines = textwrap.wrap(_safe(spec.caption), _CAPTION_WRAP) or [""]
    if spec.size_legend:  # the size channel has no colourbar of its own, so it is spelled out here
        lines += textwrap.wrap(_safe(spec.size_legend), _NOTE_WRAP)
    if spec.excluded:
        reason = _safe(spec.excluded[0].reason, 90) or "no reason given"
        lines += textwrap.wrap(
            f"{len(spec.excluded)} row(s) excluded and not plotted (first reason: {reason}).", _NOTE_WRAP
        )
    for note in spec.notes:
        lines += textwrap.wrap(_safe(note), _NOTE_WRAP)
    return lines


def _draw(spec: ChartSpec, figure: Figure) -> None:
    """Lay the figure out and draw the spec, or the "no data" panel when there is nothing to plot."""
    footer = _footer_lines(spec)
    # Margins are computed from the text, not measured from a rendered layout: identical input gives
    # identical margins, and nothing depends on the fonts installed on the machine. Charts with
    # rotated category labels reserve a band for them and for the axis label beneath.
    rotated = spec.kind in {"bar", "stacked_bar"} and spec.has_data
    bottom = min(0.46, 0.14 + 0.028 * len(footer)) + (0.13 if rotated else 0.0)
    left = 0.30 if spec.kind in {"barh", "dot", "structure"} else 0.11
    axes = figure.add_subplot(1, 1, 1)
    figure.subplots_adjust(left=left, right=0.97, top=0.90, bottom=bottom)
    axes.set_title(_safe(spec.title, 120))

    if spec.empty_reason or not spec.has_data:
        _draw_no_data(spec, axes)
    else:
        drawer = {
            "bar": _draw_bar,
            "barh": _draw_barh,
            "stacked_bar": _draw_stacked_bar,
            "scatter": _draw_scatter,
            "dot": _draw_dot,
            "lollipop": _draw_lollipop,
            "structure": _draw_structure,
            "none": _draw_no_data,
        }[spec.kind]
        drawer(spec, axes)
        _draw_thresholds(spec, axes)
        _label_axes(spec, axes)
        _draw_legend(spec, axes)

    for index, line in enumerate(footer):
        figure.text(0.01, 0.012 + 0.026 * (len(footer) - 1 - index), line, fontsize=7, va="bottom")


def _label_axes(spec: ChartSpec, axes: Axes) -> None:
    """Axis labels, with the unit appended only when it fits and the label does not already say it."""
    axes.set_xlabel(_safe(_with_unit(spec.x_label, spec.x_unit, _MAX_X_LABEL), _MAX_X_LABEL))
    # The y label is drawn sideways, so a long one runs past the top of a short figure.
    axes.set_ylabel(_safe(_with_unit(spec.y_label, spec.y_unit, _MAX_Y_LABEL), _MAX_Y_LABEL))


def _with_unit(label: str, unit: str, limit: int) -> str:
    """`label [unit]`, unless the unit is already spelled out in the label or would not fit."""
    if not unit or unit.lower() in label.lower() or len(label) + len(unit) + 3 > limit:
        return label
    return f"{label} [{unit}]"


def _draw_no_data(spec: ChartSpec, axes: Axes) -> None:
    """An empty panel that says it is empty: never a bare axis that could read as zero."""
    axes.set_xticks([])
    axes.set_yticks([])
    axes.grid(False)
    for side in axes.spines.values():
        side.set_visible(False)
    reason = spec.empty_reason or "no data"
    axes.text(
        0.5, 0.5, "\n".join(["No data to plot.", *textwrap.wrap(_safe(reason, 240), 56)]),
        ha="center", va="center", fontsize=10, transform=axes.transAxes,
    )


def _populated(spec: ChartSpec) -> list[tuple[int, ChartSeries]]:
    """The series that have points, keeping each one's index so its colour never shifts."""
    return [(index, series) for index, series in enumerate(spec.series) if series.points]


def _colour(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def _draw_bar(spec: ChartSpec, axes: Axes) -> None:
    """Vertical bars, grouped side by side when the spec carries more than one series."""
    groups = _populated(spec)
    labels = _category_labels(groups)
    width = 0.8 / max(len(groups), 1)
    for slot, (index, series) in enumerate(groups):
        values = {point.label: point for point in series.points}
        positions = [
            position + (slot - (len(groups) - 1) / 2) * width for position, _ in enumerate(labels)
        ]
        heights = [values[label].value if label in values else 0.0 for label in labels]
        errors = [values[label].error or 0.0 if label in values else 0.0 for label in labels]
        axes.bar(
            positions, heights, width=width * 0.9, label=_safe(series.name, 60),
            color=_colour(index) if series.filled else "white",
            # A hatch takes the edge colour, so it is invisible on a bar of the same colour.
            edgecolor="black" if series.hatch else _colour(index), hatch=series.hatch or None,
            yerr=errors if any(errors) else None, capsize=2.5, linewidth=0.8,
        )
    _rotated_xticks(axes, labels)


def _rotated_xticks(axes: Axes, labels: list[str]) -> None:
    """Category labels along x, rotated, with the axis label pushed clear of them."""
    axes.set_xticks(list(range(len(labels))))
    axes.set_xticklabels([_safe(label, _MAX_TICK_LABEL) for label in labels], rotation=30, ha="right")
    axes.xaxis.set_label_coords(0.5, _ROTATED_LABEL_Y)


def _draw_barh(spec: ChartSpec, axes: Axes) -> None:
    """Horizontal bars in the order the spec gives them: the best value sits at the top.

    Several series are grouped around each category rather than drawn on top of one another, so a
    second series can never hide the first.
    """
    groups = _populated(spec)
    labels = _category_labels(groups)
    height = 0.8 / max(len(groups), 1)
    for slot, (index, series) in enumerate(groups):
        points = {point.label: point for point in series.points}
        positions = [
            -position + (slot - (len(groups) - 1) / 2) * height for position, _ in enumerate(labels)
        ]
        values = [points[label].value if label in points else 0.0 for label in labels]
        errors = [(points[label].error or 0.0) if label in points else 0.0 for label in labels]
        axes.barh(
            positions, values, height=height * 0.9, label=_safe(series.name, 60),
            color=_colour(index) if series.filled else "white",
            edgecolor="black" if series.hatch else _colour(index), hatch=series.hatch or None,
            xerr=errors if any(errors) else None, capsize=2.5, linewidth=0.8,
        )
    axes.set_yticks([-position for position, _ in enumerate(labels)])
    axes.set_yticklabels([_safe(label, _MAX_TICK_LABEL) for label in labels])


def _category_labels(groups: list[tuple[int, ChartSeries]]) -> list[str]:
    """Every point label across the series, in first-seen order and without repeats."""
    labels: list[str] = []
    for _, series in groups:
        for point in series.points:
            if point.label not in labels:
                labels.append(point.label)
    return labels


def _draw_stacked_bar(spec: ChartSpec, axes: Axes) -> None:
    """One bar per label, stacked by series, so each evidence datatype stays its own segment."""
    groups = _populated(spec)
    labels = _category_labels(groups)
    bottoms = [0.0] * len(labels)
    positions = list(range(len(labels)))
    for index, series in groups:
        values = {point.label: (point.value or 0.0) for point in series.points}
        heights = [values.get(label, 0.0) for label in labels]
        axes.bar(
            positions, heights, bottom=bottoms, width=0.7, label=_safe(series.name, 60),
            color=_colour(index), edgecolor="black", hatch=series.hatch or None, linewidth=0.5,
        )
        bottoms = [base + height for base, height in zip(bottoms, heights, strict=True)]
    _rotated_xticks(axes, labels)


def _draw_scatter(spec: ChartSpec, axes: Axes) -> None:
    """Points in x/y space (the volcano plot), each series with its own colour and marker shape."""
    for index, series in _populated(spec):
        axes.scatter(
            [point.x for point in series.points], [point.y for point in series.points],
            label=_safe(series.name, 60), s=22,
            marker=_MARKERS.get(series.marker, "o"),
            facecolors=_colour(index) if series.filled else "none",
            edgecolors=_colour(index), linewidths=0.8,
        )


def _draw_dot(spec: ChartSpec, axes: Axes) -> None:
    """A categorical dot plot: category down the y axis, value on x, size and colour as extra channels."""
    # One y slot per point, in series order, worked out once so no row can be matched to another's slot.
    slots: list[tuple[int, ChartSeries, Any]] = []
    for _, series in _populated(spec):
        for point in series.points:
            slots.append((len(slots), series, point))
    sizes = [point.size for _, _, point in slots if point.size is not None]
    largest = max(sizes) if sizes else 0.0
    mappable = None
    for index, series in _populated(spec):
        rows = [(slot, point) for slot, owner, point in slots if owner is series]
        scaled = [
            24.0 + 200.0 * (point.size / largest) if point.size is not None and largest > 0 else 48.0
            for _, point in rows
        ]
        colours = [point.colour_value for _, point in rows]
        kwargs: dict[str, Any] = (
            {"c": colours, "cmap": "viridis"} if all(value is not None for value in colours)
            else {"facecolors": _colour(index) if series.filled else "none"}
        )
        drawn = axes.scatter(
            [point.x for _, point in rows], [-slot for slot, _ in rows],
            s=scaled, label=_safe(series.name, 60),
            marker=_MARKERS.get(series.marker, "o"),
            edgecolors="black", linewidths=0.6, **kwargs,
        )
        if mappable is None and "c" in kwargs:
            mappable = drawn
    axes.set_yticks([-slot for slot, _, _ in slots])
    axes.set_yticklabels([_safe(point.label, _MAX_TICK_LABEL) for _, _, point in slots])
    if mappable is not None:
        bar = axes.figure.colorbar(mappable, ax=axes, pad=0.02)
        bar.set_label(_safe(spec.colour_legend, 60) or "colour", fontsize=8)


def _draw_lollipop(spec: ChartSpec, axes: Axes) -> None:
    """A stem and a marker per point, at the point's own coordinate on x.

    The stem is drawn from zero to the point's value, so its height is read against the axis rather
    than against its neighbours, and the marker carries the series' shape as well as its colour.
    """
    for index, series in _populated(spec):
        xs = [point.x for point in series.points]
        ys = [point.value for point in series.points]
        axes.vlines(xs, 0.0, ys, colors=_colour(index), linewidth=1.0, alpha=0.8)
        axes.scatter(
            xs, ys, label=_safe(series.name, 60), s=40, zorder=3,
            marker=_MARKERS.get(series.marker, "o"),
            facecolors=_colour(index) if series.filled else "none",
            edgecolors=_colour(index), linewidths=0.8,
        )
    axes.set_ylim(bottom=0.0)


def _draw_structure(spec: ChartSpec, axes: Axes) -> None:
    """The distances measured on one structure, as horizontal bars.

    A static image cannot show a molecule that can be turned, so the image shows the measurements:
    the three-dimensional view is `ChartSpec.structure`, which an interactive client loads. The
    confidence of each measurement is in its point note and in the footer, beside every distance.

    One or two distances is the usual case here, and matplotlib fits the category axis to whatever it
    is given, which turns a single distance into a bar the height of the panel. The axis is widened
    instead, so one measurement looks like one measurement.
    """
    _draw_barh(spec, axes)
    categories = len({point.label for _, series in _populated(spec) for point in series.points})
    if categories < 3:
        axes.set_ylim(-(categories - 1) - 2.0, 2.0)


def _draw_thresholds(spec: ChartSpec, axes: Axes) -> None:
    """Reference lines, dashed and labelled, so a threshold is not carried by colour."""
    for line in spec.thresholds:
        if line.axis == "x":
            axes.axvline(line.value, linestyle="--", linewidth=0.9, color="#444444")
            # Along the bottom of the axes: at the top it runs through the legend.
            axes.annotate(
                _safe(line.label, 40), xy=(line.value, 0.01), xycoords=("data", "axes fraction"),
                xytext=(2, 0), textcoords="offset points", rotation=90.0,
                ha="left", va="bottom", fontsize=7, color="#444444",
            )
        else:
            axes.axhline(line.value, linestyle="--", linewidth=0.9, color="#444444")
            axes.annotate(
                _safe(line.label, 40), xy=(1.0, line.value), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=7, color="#444444",
            )


def _draw_legend(spec: ChartSpec, axes: Axes) -> None:
    """A legend only when there is more than one populated series.

    `loc="best"` picks the emptiest corner from the artists already drawn, which is reproducible for
    identical data; matplotlib warns that it is slow with many points, so a big volcano plot gets a
    fixed corner instead.
    """
    if len(_populated(spec)) < 2:
        return
    points = sum(len(series.points) for _, series in _populated(spec))
    axes.legend(loc="best" if points <= _LEGEND_BEST_LIMIT else "upper right")
