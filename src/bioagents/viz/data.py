"""Turn an agent's numeric output into a neutral chart spec, with nothing drawn.

A `ChartSpec` is plain data: chart kind, title, axis labels, series of points, units, notes and a
caption that always names the data source and the evidence tier. It is JSON-serialisable, so the
HTTP API and the web UI can hand it to a browser and draw an interactive, accessible chart, while
the markdown report and the CLI hand the same object to `bioagents.viz.render` for a static image.
Nothing here imports matplotlib, reads a file or opens a socket.

Two rules shape every builder in this module:

* **The evidence tier comes from the data, never from the chart kind.** Each agent's result carries
  its own `evidence_tier` (and often `derived_from`, a licence and mandatory caveats); the caption
  repeats what the source says. When a source states no tier the caption says *that*, rather than
  guessing a tier that would present a prediction as an established fact.
* **A number that was not measured is never drawn as if it were.** A gene whose FDR DESeq2 withheld,
  a cell type with no donors, a screen whose redock control did not pass: these go into
  `ChartSpec.excluded` with the reason, which the renderer prints as a count and never plots. A
  withheld gene drawn at y=0 would read as "measured and not significant", which is a lie.

The builders take either a pydantic model or the mapping an agent's report already carries (most
reports hold `list[dict[str, Any]]` views built in code). They read documented field names only and
tolerate missing or malformed fields by excluding the row, never by inventing one.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------------- vocabulary

#: What the renderer should draw. `none` is an explicitly empty chart (see `no_data_spec`).
ChartKind = Literal["bar", "barh", "stacked_bar", "scatter", "dot", "none"]

#: Shapes, so a series is distinguishable without colour (accessibility).
MarkerShape = Literal["circle", "square", "triangle", "diamond", "cross"]

#: How each evidence tier is written out in a caption. Keys are the tiers this project uses.
TIER_WORDING: Final[dict[str, str]] = {
    "literature": "literature (published and cited)",
    "database": "database (a curated external record)",
    "computational_prediction": (
        "computational prediction (computed by this pipeline or a model, not an established fact)"
    ),
}
#: Used when the source states no tier at all. Saying so is honest; guessing a tier is not.
UNKNOWN_TIER_WORDING: Final = "evidence tier not stated by the source"

#: Captions and notes are repeated in the image, so they are clipped to stay readable.
MAX_LABEL_CHARS: Final = 36
MAX_NOTES: Final = 6
MAX_NOTE_CHARS: Final = 240
MAX_EXCLUDED: Final = 200

#: A ceiling for notes a source *requires* to be displayed (its `caveats`, its licence wording). They
#: are never cut to `MAX_NOTES` -- see `_capped_notes` -- but an unbounded list from a tool result
#: would still be unbounded text, so a generous hard ceiling stands in place of the readability cap.
MAX_MANDATORY_NOTES: Final = 20

#: p-values and FDRs reported as exactly 0 are below double precision; -log10(0) is infinite, so the
#: point is drawn at this cap and a note says so rather than the point vanishing or the axis blowing up.
MIN_PROBABILITY: Final = 1e-300

_UNCALIBRATED_NOTE: Final = (
    "The weights behind this ranking are UNCALIBRATED placeholders: nobody with the domain judgement "
    "has set them, so the order of targets is not a validated priority list."
)


# ------------------------------------------------------------------------------------- the spec


class ChartPoint(BaseModel):
    """One datum. Which numeric fields are used depends on the chart kind.

    `value` carries a bar's length; `x`/`y` carry a scatter point; a dot plot puts the category in
    `label`, the enrichment in `x`, and uses `size` and `colour_value` for its two extra channels.
    `error` is set only when the source itself carries a dispersion -- never computed to decorate a
    bar -- and `reason` says why a point is in `ChartSpec.excluded`.
    """

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=200)
    value: float | None = None
    x: float | None = None
    y: float | None = None
    error: float | None = Field(default=None, ge=0.0)
    size: float | None = Field(default=None, ge=0.0)
    colour_value: float | None = None
    note: str = Field(default="", max_length=MAX_NOTE_CHARS)
    reason: str = Field(default="", max_length=MAX_NOTE_CHARS)


class ChartSeries(BaseModel):
    """A named group of points. Colour, marker and hatch all follow the series, so no meaning is
    carried by colour alone."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    points: list[ChartPoint] = Field(default_factory=list)
    marker: MarkerShape = "circle"
    hatch: str = Field(default="", max_length=4)
    filled: bool = True


class ThresholdLine(BaseModel):
    """A reference line, such as the significance threshold on a volcano plot."""

    model_config = ConfigDict(extra="forbid")

    axis: Literal["x", "y"]
    value: float
    label: str = Field(default="", max_length=120)


class ChartSpec(BaseModel):
    """Everything needed to draw one chart, and nothing about how it is drawn.

    `caption` is mandatory and always names the data source and the evidence tier, because a chart
    that drops the tier presents a prediction as a fact more quietly than any sentence could.
    `excluded` holds data that exists but must not be plotted (withheld, unmeasured, or an ordering
    the source itself calls meaningless), each with its reason.
    """

    model_config = ConfigDict(extra="forbid")

    kind: ChartKind
    title: str = Field(min_length=1, max_length=300)
    caption: str = Field(min_length=1, max_length=2000)
    x_label: str = Field(default="", max_length=200)
    y_label: str = Field(default="", max_length=200)
    series: list[ChartSeries] = Field(default_factory=list)
    thresholds: list[ThresholdLine] = Field(default_factory=list)
    excluded: list[ChartPoint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    data_source: str = Field(default="", max_length=400)
    evidence_tier: str = Field(default="", max_length=64)
    x_unit: str = Field(default="", max_length=64)
    y_unit: str = Field(default="", max_length=64)
    size_legend: str = Field(default="", max_length=200)
    colour_legend: str = Field(default="", max_length=200)
    #: The verified claims this chart is evidence for, by `VerifiedClaim.citation_ids` entry. Empty means
    #: no claim in the answer rests on these numbers.
    supports_claim_ids: list[int] = Field(default_factory=list)
    #: Non-empty means there is nothing to draw and this text says why.
    empty_reason: str = Field(default="", max_length=400)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_data(self) -> bool:
        """True when at least one point can be drawn; the renderer draws a "no data" panel otherwise."""
        return any(series.points for series in self.series)

    @model_validator(mode="after")
    def _points_match_the_kind(self) -> ChartSpec:
        """Refuse a spec whose points lack the numbers its kind needs, so the renderer can trust it."""
        needed: dict[str, tuple[str, ...]] = {
            "bar": ("value",),
            "barh": ("value",),
            "stacked_bar": ("value",),
            "scatter": ("x", "y"),
            "dot": ("x",),
            "none": (),
        }[self.kind]
        for series in self.series:
            for point in series.points:
                missing = [field for field in needed if getattr(point, field) is None]
                if missing:
                    raise ValueError(
                        f"a {self.kind} point ({point.label!r}) is missing {', '.join(missing)}"
                    )
        return self


# ------------------------------------------------------------------------------------- helpers


def _as_mapping(value: Any) -> Mapping[str, Any]:
    """A report model or one of its dict views as a plain mapping; anything else is a TypeError."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"expected a mapping or a pydantic model, got {type(value).__name__}")


def _number(value: Any) -> float | None:
    """A finite float, or None for anything that is not a usable number (booleans included)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _text(value: Any, limit: int = MAX_LABEL_CHARS) -> str:
    """One line of text from a tool result, whitespace-collapsed and clipped."""
    cleaned = " ".join(str(value if value is not None else "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "\u2026"


def _rows(value: Any) -> list[Mapping[str, Any]]:
    """The mappings in a list-valued field; anything that is not a mapping is dropped."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [row for row in value if isinstance(row, Mapping)]


def tier_wording(tier: str) -> str:
    """How one evidence tier is written in a caption; an unknown or missing tier says so."""
    return TIER_WORDING.get((tier or "").strip(), UNKNOWN_TIER_WORDING)


def build_caption(source: str, tier: str, extra: Iterable[str] = ()) -> str:
    """The caption every chart carries: where the numbers came from, and what tier they are.

    `extra` holds the source's own caveats (an uncalibrated weight set, a licence, a composition
    note). They are appended verbatim so a mandatory caveat travels with the picture.
    """
    parts = [f"Source: {source or 'not stated by the source'}.", f"Evidence tier: {tier_wording(tier)}."]
    parts.extend(part.strip() for part in extra if part and part.strip())
    return " ".join(parts)


def _notes_from(data: Mapping[str, Any], *keys: str, limit: int = MAX_NOTES) -> list[str]:
    """The source's own notes and caveats, clipped, de-duplicated and capped.

    `limit` is `MAX_NOTES` for text that goes into a caption (a caption has a length budget), and
    `MAX_MANDATORY_NOTES` for a source's mandatory caveats, which must not be thinned to fit a
    readability cap: a caveat the source requires beside its numbers is not decoration.
    """
    found: list[str] = []
    for key in keys:
        value = data.get(key)
        items = [value] if isinstance(value, str) else (value if isinstance(value, Sequence) else [])
        for item in items:
            if isinstance(item, str) and item.strip():
                note = _text(item, MAX_NOTE_CHARS)
                if note not in found:
                    found.append(note)
    return found[:limit]


def _capped_notes(notes: Sequence[str], *, optional: Sequence[str] = ()) -> list[str]:
    """At most `MAX_NOTES` notes, cutting only the ones named as `optional`.

    Notes are capped because the renderer repeats them under the chart and a wall of text is not
    read. But `notes[:MAX_NOTES]` cut whichever note happened to come last, and in this module that
    is usually a mandatory caveat: a source's own `caveats` list, the count of rows that are excluded
    and not drawn, or a sentence saying that a drawn number is not what it looks like. Dropping one
    of those silently is exactly the failure this module exists to prevent, so **everything not named
    in `optional` is mandatory and is kept even when that takes the list past `MAX_NOTES`**. A note
    added to a builder later is therefore protected by default, rather than quietly truncatable.

    Order is the caller's; only optional notes are removed, from the end of the list backwards.
    """
    droppable = list(optional)
    if len(notes) <= MAX_NOTES:
        return list(notes)
    room = max(MAX_NOTES - sum(1 for note in notes if note not in droppable), 0)
    kept: list[str] = []
    for note in notes:
        if note not in droppable:
            kept.append(note)
        elif room > 0:
            kept.append(note)
            room -= 1
    return kept


def no_data_spec(
    kind: ChartKind,
    title: str,
    reason: str,
    *,
    source: str = "",
    tier: str = "",
    x_label: str = "",
    y_label: str = "",
    notes: Sequence[str] = (),
    excluded: Sequence[ChartPoint] = (),
) -> ChartSpec:
    """A spec that says plainly that there is nothing to draw, and why.

    Every agent can legitimately return no result, so this is a normal outcome rather than an error:
    the caller still gets a titled, captioned chart, and never an empty axis that reads as zero.

    Every note here is mandatory (see `_capped_notes`): an empty chart's notes are the source's own
    caveats and the account of the rows it did not draw, which are the last text that should be
    dropped to save a line.
    """
    return ChartSpec(
        kind=kind,
        title=title,
        caption=build_caption(source, tier),
        x_label=x_label,
        y_label=y_label,
        empty_reason=_text(reason, 400) or "no data",
        data_source=_text(source, 400),
        evidence_tier=(tier or "").strip(),
        notes=_capped_notes([_text(note, MAX_NOTE_CHARS) for note in notes]),
        excluded=list(excluded),
    )


def _deduplicate_labels(points: Sequence[ChartPoint]) -> list[ChartPoint]:
    """The same points with repeated labels numbered, so no bar can be lost to a clipped twin.

    Labels are clipped for readability, which can turn two long cell-type names or two InChIKeys that
    share a prefix into one string. A bar chart keys its categories by label, so without this the
    second row would silently replace the first.
    """
    seen: dict[str, int] = {}
    out: list[ChartPoint] = []
    for point in points:
        seen[point.label] = seen.get(point.label, 0) + 1
        count = seen[point.label]
        out.append(point if count == 1 else point.model_copy(update={"label": f"{point.label} #{count}"}))
    return out


def _clip_excluded(points: list[ChartPoint]) -> tuple[list[ChartPoint], list[str]]:
    """At most `MAX_EXCLUDED` excluded points, plus a note when the list was cut."""
    if len(points) <= MAX_EXCLUDED:
        return points, []
    kept = points[:MAX_EXCLUDED]
    return kept, [f"{len(points) - MAX_EXCLUDED} further excluded row(s) are not listed in this spec."]


# ------------------------------------------------------------------- 1. volcano (agent 5, agent 9)


def volcano_spec(
    de_result: Any,
    *,
    y_metric: Literal["fdr", "p_value"] = "fdr",
    title: str | None = None,
) -> ChartSpec:
    """A volcano plot of one differential-expression result: log2 fold change against -log10(FDR).

    Takes a `bioagents.genomics.stats.DEResult`, the dict a `de_rnaseq_counts` / `de_microarray`
    tool returns, or agent 9's `sc_pseudobulk_de` result -- all three carry a `genes` list whose rows
    hold `symbol`, `log2_fold_change`, `p_value`, `fdr`, `significant`, `measured` and `flags`.

    Honesty rules, both read off the data:

    * a row with `measured` false is excluded ("the dataset does not carry this gene");
    * a row whose FDR is missing is excluded as *withheld* even when `y_metric` is `p_value`,
      because without an FDR the row's significance cannot be read, and plotting it beside the
      others would present it as measured and not significant.

    `GenomicReport` itself carries no per-gene numbers -- it holds checked statements and findings --
    so the DE result is what this builder needs; see the module docstring of `bioagents.viz`.
    """
    data = _as_mapping(de_result)
    tier = str(data.get("evidence_tier") or "")
    dataset = _text(data.get("dataset_id"), 64)
    method = _text(data.get("method") or data.get("test"), 48)
    contrast = _text(data.get("contrast"), 80)
    alpha = _number(data.get("alpha"))
    source = " ".join(
        part for part in (f"{dataset or 'dataset not stated'}", f"({method})" if method else "") if part
    )
    extra = [f"Contrast: {contrast}."] if contrast else []
    if data.get("derived_from"):
        extra.append(f"Derived from {_text(data.get('derived_from'), 40)} sources.")
    extra.extend(_notes_from(data, "note", "wording", "composition_note"))
    heading = title or f"Differential expression in {dataset or 'this dataset'}"

    rows = _rows(data.get("genes")) or _rows(data.get("top_genes"))
    if not rows:
        status = _text(data.get("status"), 80)
        return no_data_spec(
            "scatter", heading,
            f"this result carries no gene rows (status {status})" if status else "this result carries no gene rows",
            source=source, tier=tier, x_label="log2 fold change", y_label="-log10(FDR)",
        )

    significant: list[ChartPoint] = []
    other: list[ChartPoint] = []
    excluded: list[ChartPoint] = []
    clamped = 0
    for row in rows:
        label = _text(row.get("symbol") or row.get("row_id") or row.get("ensembl_id"), 40) or "unnamed"
        lfc = _number(row.get("log2_fold_change"))
        fdr = _number(row.get("fdr"))
        chosen = _number(row.get(y_metric))
        flags = [item for item in (row.get("flags") or []) if isinstance(item, str)]
        if row.get("measured") is False:
            excluded.append(ChartPoint(label=label, reason="not measured: the dataset does not carry this gene"))
            continue
        if lfc is None:
            excluded.append(ChartPoint(label=label, reason="no log2 fold change was reported for this gene"))
            continue
        if fdr is None:
            reason = _text(flags[0], MAX_NOTE_CHARS) if flags else "no FDR was reported for this gene"
            excluded.append(ChartPoint(label=label, x=lfc, reason=f"FDR withheld: {reason}"))
            continue
        if chosen is None:
            excluded.append(ChartPoint(label=label, x=lfc, reason=f"no {y_metric} was reported for this gene"))
            continue
        if chosen <= 0.0:
            clamped += 1
        y = -math.log10(max(chosen, MIN_PROBABILITY))
        point = ChartPoint(label=label, x=lfc, y=y, note=_text(flags[0], MAX_NOTE_CHARS) if flags else "")
        (significant if row.get("significant") else other).append(point)

    series = [
        ChartSeries(
            name=f"significant at FDR <= {alpha}" if alpha is not None else "significant",
            points=sorted(significant, key=lambda p: (p.label, p.x or 0.0)),
            marker="circle",
        ),
        ChartSeries(
            name=f"not significant at FDR <= {alpha}" if alpha is not None else "not significant",
            points=sorted(other, key=lambda p: (p.label, p.x or 0.0)),
            marker="cross",
            filled=False,
        ),
    ]
    thresholds = [ThresholdLine(axis="x", value=0.0, label="no change")]
    if alpha is not None and 0.0 < alpha <= 1.0:
        thresholds.append(
            ThresholdLine(axis="y", value=-math.log10(alpha), label=f"FDR {alpha}")
        )
    kept_excluded, cut_notes = _clip_excluded(excluded)
    notes: list[str] = []  # the source's own caveats sit in the caption, not twice in the notes
    withheld = [point for point in excluded if point.reason.startswith("FDR withheld")]
    if withheld:
        notes.append(
            f"{len(withheld)} gene(s) are not plotted because their FDR was withheld; they are listed as "
            "excluded and are NOT shown as non-significant."
        )
    unmeasured = len(excluded) - len(withheld)
    if unmeasured:
        notes.append(f"{unmeasured} further gene row(s) carried no usable numbers and are not plotted.")
    if clamped:
        metric_name = "FDR" if y_metric == "fdr" else "p-value"
        notes.append(
            f"{clamped} gene(s) reported {metric_name} 0 (below double precision) and are drawn at the "
            f"-log10 cap of {-math.log10(MIN_PROBABILITY):.0f}."
        )
    notes.extend(cut_notes)
    # The source's own `warnings` are the only notes here that may be dropped to fit the cap: every
    # other note above accounts for rows this chart does not draw, or for a point drawn at a cap.
    source_warnings = _notes_from(data, "warnings")
    notes.extend(source_warnings)
    return ChartSpec(
        kind="scatter",
        title=heading,
        caption=build_caption(source, tier, extra),
        x_label="log2 fold change (positive = higher in cases)",
        y_label=f"-log10({'FDR' if y_metric == 'fdr' else 'p-value'})",
        series=series,
        thresholds=thresholds,
        excluded=kept_excluded,
        notes=_capped_notes(notes, optional=source_warnings),
        data_source=_text(source, 400),
        evidence_tier=tier,
    )


# ------------------------------------------------------------------ 2. expression by cell type (9)


def cell_type_expression_spec(
    result: Any,
    *,
    gene: str | None = None,
    metric: Literal["mean_log_norm", "frac_expressing"] = "mean_log_norm",
    title: str | None = None,
) -> ChartSpec:
    """A bar per author cell type for one gene, from agent 9's `gene_by_celltype` result.

    Takes an entry of `SingleCellReport.results` (which carries `evidence_tier`, `dataset_id`,
    `title` and `summary.rows`), the `summary` itself, or a bare `{"rows": [...]}`. Each row is a
    `CellTypeExpression`: `gene`, `cell_type`, `n_cells`, `n_donors`, `frac_expressing`,
    `mean_log_norm` and the per-donor values behind them.

    An error bar is drawn only where the data really carries a spread: the standard deviation of
    `per_donor_mean_log_norm` across donors, and only from two donors up. A cell type with one donor
    gets a bar with no error bar and a note, never a fabricated one.
    """
    data = _as_mapping(result)
    nested = data.get("summary")
    summary: Mapping[str, Any] = nested if isinstance(nested, Mapping) else data
    tier = str(data.get("evidence_tier") or "")
    dataset = _text(data.get("dataset_id") or data.get("dataset_version_id"), 64)
    study = _text(data.get("title"), 120)
    source = ", ".join(part for part in (dataset, study) if part) or "single-cell dataset not stated"
    extra = _notes_from(data, "licence")
    if data.get("primary_note"):
        extra.append(_text(data.get("primary_note"), MAX_NOTE_CHARS))
    rows = _rows(summary.get("rows"))
    if gene:
        wanted = gene.strip().upper()
        rows = [row for row in rows if str(row.get("gene", "")).strip().upper() == wanted]
    genes = sorted({_text(row.get("gene"), 40) for row in rows if row.get("gene")})
    subject = gene or (genes[0] if len(genes) == 1 else "")
    heading = title or (
        f"{subject} expression by author cell type" if subject else "Expression by author cell type"
    )
    if not rows:
        return no_data_spec(
            "bar", heading,
            f"no cell-type row for {gene}" if gene else "this result carries no cell-type rows",
            source=source, tier=tier, x_label="author cell type",
            y_label="mean log-normalised expression" if metric == "mean_log_norm" else "fraction expressing",
        )

    points: list[ChartPoint] = []
    excluded: list[ChartPoint] = []
    single_donor = 0
    for row in rows:
        label = _text(row.get("cell_type"), 40) or "unnamed cell type"
        value = _number(row.get(metric))
        donors = _number(row.get("n_donors"))
        cells = _number(row.get("n_cells"))
        if value is None:
            excluded.append(ChartPoint(label=label, reason=f"no {metric} was reported for this cell type"))
            continue
        spread = _donor_spread(row.get("per_donor_mean_log_norm")) if metric == "mean_log_norm" else None
        if spread is None and (donors or 0) < 2:
            single_donor += 1
        note = " ".join(
            part for part in (
                f"{int(donors)} donor(s)" if donors is not None else "",
                f"{int(cells)} cell(s)" if cells is not None else "",
            ) if part
        )
        points.append(ChartPoint(label=label, value=value, error=spread, note=note))
    # How the bars are ordered is presentation, so it is the one note here that may be dropped to fit
    # the cap; the error-bar, donor-count, downsampling and licence notes are all mandatory.
    ordering_note = "Bars are ordered by cell-type label. Cell-type labels are the dataset authors' own."
    notes = [ordering_note]
    if metric == "mean_log_norm":
        notes.append(
            "Error bars are the standard deviation of the per-donor means where the result carries "
            "per-donor values; a cell type with fewer than two donors has none."
        )
    if single_donor:
        notes.append(f"{single_donor} cell type(s) have no per-donor spread, so no error bar is shown for them.")
    if summary.get("downsampled"):
        notes.append("This slice was downsampled, so cell counts are not the dataset's full counts.")
    notes.extend(_notes_from(data, "primary_note", limit=MAX_MANDATORY_NOTES))
    kept_excluded, cut_notes = _clip_excluded(excluded)
    notes.extend(cut_notes)
    return ChartSpec(
        kind="bar",
        title=heading,
        caption=build_caption(source, tier, extra),
        x_label="author cell type",
        y_label="mean log-normalised expression" if metric == "mean_log_norm" else "fraction of cells expressing",
        series=[
            ChartSeries(
                name=subject or "expression",
                points=_deduplicate_labels(sorted(points, key=lambda p: p.label)),
            )
        ],
        excluded=kept_excluded,
        notes=_capped_notes(notes, optional=[ordering_note]),
        data_source=_text(source, 400),
        evidence_tier=tier,
        y_unit="log-normalised counts" if metric == "mean_log_norm" else "fraction",
    )


def _donor_spread(per_donor: Any) -> float | None:
    """The standard deviation of the per-donor values, or None below two donors.

    This is measured from values the result carries, not modelled: with fewer than two donors there
    is no spread to report and the bar is drawn without one.
    """
    if not isinstance(per_donor, Mapping):
        return None
    values = [number for number in (_number(value) for value in per_donor.values()) if number is not None]
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


# ---------------------------------------------------------------------- 3. docking scores (agent 10)


def docking_score_spec(report: Any, *, top_n: int = 20, title: str | None = None) -> ChartSpec:
    """A horizontal bar per compound, best (most negative) Vina score first.

    Takes a `DockingReport` or its mapping. `scores` holds the single docks (each with `inchikey`,
    `receptor`, `score_kcal_mol`, `evidence_tier` and the engine's note); when there are none, the
    first screen in `screens` supplies its `ranked` rows.

    A screen whose `rankings_meaningful` is false is *not* plotted: that flag exists because an
    ordering whose redock control did not pass means nothing, so its rows are excluded with that
    reason instead of being drawn as a ranking.

    One chart shows **one** screen. A report can hold several, and a compound is usually in all of
    them, so the rows of the screens this chart does not draw are not listed as excluded either: a
    compound that is excluded *and* plotted makes the footer ("N row(s) excluded and not plotted")
    describe a bar the reader can see, and there is no way to tell which claim is the true one. When
    a usable screen is drawn, a note says how many other screens were left out and why; when no screen
    in the report has a usable ranking, every row that was read is excluded with the flag's reason.
    """
    data = _as_mapping(report)
    rows = _rows(data.get("scores"))
    screens = _rows(data.get("screens"))
    excluded: list[ChartPoint] = []
    receptor = ""
    tier = ""
    notes: list[str] = []
    extra: list[str] = []
    if not rows:
        # First find the screen this chart will draw, and only then decide what to say about the
        # others: a row of a screen that is not drawn must not be excluded beside a bar of the same
        # compound from the screen that is.
        unusable: list[Mapping[str, Any]] = []
        for screen in screens:
            ranked = _rows(screen.get("ranked"))
            if not ranked:
                continue
            if not screen.get("rankings_meaningful"):
                unusable.append(screen)
                continue
            rows = ranked
            receptor = _text(screen.get("receptor"), 48)
            tier = str(screen.get("evidence_tier") or "")
            extra.extend(_notes_from(screen, "wording"))
            notes.extend(_notes_from(screen, "caveats", limit=MAX_MANDATORY_NOTES))
            break
        if rows and unusable:
            notes.append(
                f"{len(unusable)} other screen(s) in this report have an ordering the source itself calls "
                "not meaningful; this chart draws one screen, so their rows are neither plotted nor "
                "listed as excluded here."
            )
        if not rows:
            for screen in unusable:
                # The tier is still the screen's own, even when its ordering may not be shown.
                tier = tier or str(screen.get("evidence_tier") or "")
                receptor = receptor or _text(screen.get("receptor"), 48)
                notes.extend(_notes_from(screen, "caveats", limit=MAX_MANDATORY_NOTES))
                excluded.extend(
                    ChartPoint(
                        label=_text(row.get("inchikey"), 40) or "unnamed compound",
                        reason="this screen's ranking is not meaningful (its redock control did not pass)",
                    )
                    for row in _rows(screen.get("ranked"))
                )
    if rows and not tier:
        tier = str(rows[0].get("evidence_tier") or data.get("evidence_tier") or "")
    if rows and not receptor:
        receptor = _text(rows[0].get("receptor"), 48)
    engine = _text(next((row.get("vina_version") for row in rows if row.get("vina_version")), ""), 48)
    source = ", ".join(part for part in (f"receptor {receptor}" if receptor else "", engine) if part)
    engine_note = next((row.get("note") for row in rows if isinstance(row.get("note"), str)), "")
    if engine_note:
        extra.append(_text(engine_note, MAX_NOTE_CHARS))
    heading = title or (f"Docking scores against {receptor}" if receptor else "Docking scores")
    if not rows:
        kept_excluded, cut_notes = _clip_excluded(excluded)
        reason = (
            "this run's screen ranking is not meaningful, so its order is not shown" if excluded
            else _text(data.get("message"), 200) or "nothing was docked in this run"
        )
        return no_data_spec(
            "barh", heading, f"no usable score: {reason}",
            # The tier of a docking score is stated by the result; with no result at all, the tier of what
            # this agent produces is still what the report says, so nothing is invented when both are absent.
            source=source or "AutoDock Vina", tier=tier or str(data.get("evidence_tier") or ""),
            x_label="Vina score (kcal/mol, lower is better)", y_label="compound",
            notes=notes + cut_notes, excluded=kept_excluded,
        )

    points: list[ChartPoint] = []
    for row in rows:
        label = _text(row.get("inchikey"), 40) or "unnamed compound"
        score = _number(row.get("score_kcal_mol"))
        if score is None:
            excluded.append(ChartPoint(label=label, reason="no score was reported for this compound"))
            continue
        role = _text(row.get("role"), 24)
        points.append(ChartPoint(label=label, value=score, note=f"role {role}" if role else ""))
    ordered = sorted(points, key=lambda point: (point.value or 0.0, point.label))[:top_n]
    if len(points) > len(ordered):
        notes.append(f"{len(points) - len(ordered)} further scored compound(s) are not shown; the best {top_n} are.")
    notes.append("A Vina score is not a measured affinity and ranks compounds only against this receptor and box.")
    kept_excluded, cut_notes = _clip_excluded(excluded)
    notes.extend(cut_notes)
    # Nothing here is presentation: the screen's own caveats, the count of compounds not shown, the
    # screens not drawn and the "not a measured affinity" sentence are all mandatory.
    return ChartSpec(
        kind="barh",
        title=heading,
        caption=build_caption(source or "AutoDock Vina", tier, extra),
        x_label="Vina score (kcal/mol, lower is better)",
        y_label="compound (InChIKey)",
        series=[ChartSeries(name="best score", points=_deduplicate_labels(ordered), hatch="//")],
        excluded=kept_excluded,
        notes=_capped_notes(notes),
        data_source=_text(source, 400),
        evidence_tier=tier,
        x_unit="kcal/mol",
    )


# ------------------------------------------------------------------ 4. target evidence (agent 12)


def target_evidence_spec(ranking: Any, *, top_n: int = 10, title: str | None = None) -> ChartSpec:
    """A stacked bar per target, split by the evidence datatype each component came from.

    Takes a `bioagents.targets.rank.TargetRanking` or its mapping: `rows` are `RankedTarget`s with
    `rank`, `target_symbol`, `target_id`, `priority_score` and `components` (each with `name`,
    `weighted`, `present` and `text_mined`). One series per component name, so genetic and
    text-mined evidence stay visibly apart rather than summing into one opaque number.

    The caption carries the uncalibrated-weights warning whenever `weights_calibrated` is not true,
    which is the field agent 12 sets to `False` by construction.
    """
    data = _as_mapping(ranking)
    tier = str(data.get("evidence_tier") or "")
    disease = _text(data.get("disease_name") or data.get("disease_id"), 80)
    release = _text(data.get("release"), 40)
    source = ", ".join(part for part in (f"Open Targets {release}" if release else "Open Targets", disease) if part)
    extra: list[str] = []
    if not data.get("weights_calibrated", False):
        extra.append(_UNCALIBRATED_NOTE)
    if data.get("derived_from"):
        extra.append(f"Derived from {_text(data.get('derived_from'), 40)} sources.")
    heading = title or (f"Target evidence for {disease}" if disease else "Target evidence breakdown")

    rows = sorted(
        _rows(data.get("rows")),
        key=lambda row: (_number(row.get("rank")) or math.inf, _text(row.get("target_symbol"), 40)),
    )
    if not rows:
        return no_data_spec(
            "stacked_bar", heading, "this ranking carries no targets",
            source=source, tier=tier, x_label="target", y_label="weighted contribution to the priority score",
            notes=extra,
        )
    shown = rows[:top_n]
    names: list[str] = []
    for row in shown:
        for component in _rows(row.get("components")):
            name = _text(component.get("name"), 40)
            if name and name not in names:
                names.append(name)
    names.sort()

    # One label per row, de-duplicated once across the rows rather than per series: a series that
    # leaves an excluded component out is shorter than the others, so numbering clipped twins inside
    # each series would put two rows' segments on one bar.
    row_labels = [
        point.label
        for point in _deduplicate_labels([
            ChartPoint(label=_text(row.get("target_symbol") or row.get("target_id"), 40) or "unnamed target")
            for row in shown
        ])
    ]

    excluded: list[ChartPoint] = []
    series: list[ChartSeries] = []
    hatches = ("", "//", "..", "xx", "\\\\", "++")
    markers: tuple[MarkerShape, ...] = ("circle", "square", "triangle", "diamond", "cross")
    for index, name in enumerate(names):
        points: list[ChartPoint] = []
        for row, label in zip(shown, row_labels, strict=True):
            component = next(
                (item for item in _rows(row.get("components")) if _text(item.get("name"), 40) == name), None
            )
            if component is not None and not component.get("present", True):
                # Excluded means not plotted: the row keeps its reason and its place in the excluded
                # count, and contributes no segment (the stacked drawer reads a missing label as 0.0).
                excluded.append(
                    ChartPoint(label=f"{label} / {name}", reason="Open Targets lists no evidence of these datatypes")
                )
                continue
            if component is None:
                # The row carries no component of this datatype at all: a true zero, and exactly what the
                # note below describes to the reader.
                weighted = 0.0
            else:
                weighted = _number(component.get("weighted"))
                if weighted is None:
                    # The datatype is there but its contribution is unreadable (null, a string, NaN, inf).
                    # Drawn at 0.0 it would assert the note's meaning -- "Open Targets lists no evidence of
                    # that datatype" -- which is a claim this row does not make (ticket T20 finding 4).
                    excluded.append(ChartPoint(
                        label=f"{label} / {name}",
                        reason="the weighted contribution for this datatype could not be read",
                    ))
                    continue
            note = "text-mined co-mention" if component is not None and component.get("text_mined") else ""
            points.append(ChartPoint(label=label, value=weighted, note=note))
        series.append(
            ChartSeries(
                name=name, points=points, hatch=hatches[index % len(hatches)],
                marker=markers[index % len(markers)],
            )
        )
    notes = [
        "Bars are stacked by evidence datatype and ordered by this run's rank; a segment of zero means "
        "Open Targets lists no evidence of that datatype for the pair, which is not a negative result.",
    ]
    if len(rows) > len(shown):
        notes.append(f"{len(rows) - len(shown)} further ranked target(s) are not shown; the top {top_n} are.")
    if data.get("without_genetic_evidence"):
        notes.append(
            f"{len(_rows_or_strings(data.get('without_genetic_evidence')))} target(s) in this ranking have no "
            "genetic_association evidence on record."
        )
    if data.get("text_mined_only_targets"):
        notes.append(
            f"{len(_rows_or_strings(data.get('text_mined_only_targets')))} target(s) rest on text-mined "
            "co-mention only."
        )
    kept_excluded, cut_notes = _clip_excluded(excluded)
    notes.extend(cut_notes)
    return ChartSpec(
        kind="stacked_bar",
        title=heading,
        caption=build_caption(source, tier, extra),
        x_label="target",
        y_label="weighted contribution to the priority score",
        series=series,
        excluded=kept_excluded,
        notes=_capped_notes(notes),
        data_source=_text(source, 400),
        evidence_tier=tier,
    )


def _rows_or_strings(value: Any) -> list[Any]:
    """The items of a list field, whatever they are; used only to count them."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return list(value)


# ----------------------------------------------------------------- 5. pathway enrichment (agent 13)


def pathway_enrichment_spec(enrichment: Any, *, top_n: int = 15, title: str | None = None) -> ChartSpec:
    """A dot plot of over-represented terms: enrichment on x, FDR by colour, genes found by size.

    Takes a `bioagents.pathways.enrich.Enrichment`, one entry of `PathwayAnalysisReport.enrichments`,
    or any mapping with `terms` rows holding `term_id`, `name`, `p_value`, `fdr`, `genes_found` and
    `genes_in_term`. x is `genes_found / genes_in_term`, the share of the term this gene list covers,
    computed from those two fields and named as such on the axis.

    Terms above the result's own `fdr_threshold` are kept in a separate series with its own marker,
    so a term that is *not* enriched at that threshold can never be read as one that is.
    """
    data = _as_mapping(enrichment)
    tier = str(data.get("evidence_tier") or "")
    service = _text(data.get("source"), 40)
    version = _text(data.get("source_version"), 32)
    source = " ".join(part for part in (service or "enrichment service", f"v{version}" if version else "") if part)
    threshold = _number(data.get("fdr_threshold"))
    extra = _notes_from(data, "licence")
    heading = title or f"Pathway enrichment ({source})"
    terms = _rows(data.get("terms"))
    if not terms:
        return no_data_spec(
            "dot", heading,
            f"the analysis ran and reported no term in an allowed category (status {data.get('status')})"
            if data.get("status") == "not_found" else "this result carries no terms",
            source=source, tier=tier, x_label="share of the term's genes in the submitted list",
            y_label="term", notes=_notes_from(data, "caveats", limit=MAX_MANDATORY_NOTES),
        )

    below: list[ChartPoint] = []
    above: list[ChartPoint] = []
    excluded: list[ChartPoint] = []
    clamped = 0
    for term in terms:
        label = _text(term.get("name") or term.get("term_id"), 40) or "unnamed term"
        fdr = _number(term.get("fdr"))
        found = _number(term.get("genes_found"))
        in_term = _number(term.get("genes_in_term"))
        if fdr is None:
            excluded.append(ChartPoint(label=label, reason="no FDR was reported for this term"))
            continue
        if not found or not in_term or in_term <= 0:
            excluded.append(ChartPoint(label=label, reason="the term's gene counts are missing or zero"))
            continue
        if fdr <= 0.0:
            clamped += 1
        point = ChartPoint(
            label=label,
            x=found / in_term,
            size=found,
            colour_value=-math.log10(max(fdr, MIN_PROBABILITY)),
            note=f"{int(found)} of {int(in_term)} gene(s), FDR {fdr:.3g}",
        )
        if threshold is not None and fdr > threshold:
            above.append(point)
        else:
            below.append(point)
    ranked_below = sorted(below, key=lambda p: (-(p.colour_value or 0.0), p.label))[:top_n]
    remaining = max(top_n - len(ranked_below), 0)
    ranked_above = sorted(above, key=lambda p: (-(p.colour_value or 0.0), p.label))[:remaining]
    series = [
        ChartSeries(
            name=f"FDR <= {threshold}" if threshold is not None else "reported term",
            points=ranked_below, marker="circle",
        ),
        ChartSeries(
            name=f"above the FDR threshold of {threshold} (not enriched at it)" if threshold is not None
            else "above the FDR threshold",
            points=ranked_above, marker="square", filled=False,
        ),
    ]
    notes = []
    hidden = (len(below) - len(ranked_below)) + (len(above) - len(ranked_above))
    if hidden:
        notes.append(f"{hidden} further term(s) are not shown; the {top_n} with the lowest FDR are.")
    if clamped:
        notes.append(f"{clamped} term(s) reported FDR 0 (below double precision) and are drawn at the colour cap.")
    notes.extend(_notes_from(data, "caveats", limit=MAX_MANDATORY_NOTES))
    kept_excluded, cut_notes = _clip_excluded(excluded)
    notes.extend(cut_notes)
    return ChartSpec(
        kind="dot",
        title=heading,
        caption=build_caption(source, tier, extra),
        x_label="share of the term's genes that are in the submitted list (genes found / genes in term)",
        y_label="term",
        series=series,
        excluded=kept_excluded,
        notes=_capped_notes(notes),
        data_source=_text(source, 400),
        evidence_tier=tier,
        size_legend="dot size: genes of the submitted list found in the term",
        colour_legend="colour: -log10(FDR)",
    )


# ------------------------------------------------------------------ 6. trials landscape (agent 14)


def trials_landscape_spec(
    landscape: Any,
    *,
    by: Literal["phase", "status", "sponsor_class"] = "phase",
    title: str | None = None,
) -> ChartSpec:
    """Counts of registry records by declared phase, overall status or sponsor class.

    Takes a `bioagents.trials.landscape.Landscape` or its mapping: `by_phase`, `by_status` and
    `by_sponsor_class` are `Count` rows (`key`, `n`), with `n_trials` as the denominator and the
    registry's own caveats in `caveats`.

    For the phase chart the two records the registry treats specially -- the `NA` placeholder and a
    record declaring no phase -- are drawn as a second, differently hatched series, because they are
    not declared phases and `by_phase` excludes them.
    """
    data = _as_mapping(landscape)
    tier = str(data.get("evidence_tier") or "")
    timestamp = _text(data.get("data_timestamp"), 40)
    api = _text(data.get("api_version"), 24)
    source = ", ".join(
        part for part in ("ClinicalTrials.gov", f"snapshot {timestamp}" if timestamp else "",
                          f"API {api}" if api else "") if part
    )
    trials = _number(data.get("n_trials"))
    denominator = f"Denominator: {int(trials)} distinct trial(s) after de-duplication." if trials else ""
    extra = [denominator] if denominator else []
    field = {"phase": "by_phase", "status": "by_status", "sponsor_class": "by_sponsor_class"}[by]
    heading = title or f"Clinical trials by {by.replace('_', ' ')}"
    rows = _rows(data.get(field))
    points: list[ChartPoint] = []
    excluded: list[ChartPoint] = []
    for row in rows:
        label = _text(row.get("key"), 40) or "not stated"
        count = _number(row.get("n"))
        if count is None:
            # A count that vanished with no trace is the failure this module exists to prevent.
            excluded.append(
                ChartPoint(label=label, reason="the registry's count for this row could not be read")
            )
            continue
        points.append(ChartPoint(label=label, value=count))
    extra_points: list[ChartPoint] = []
    if by == "phase":
        for label, key in (
            ("NOT APPLICABLE (registry placeholder)", "n_phase_not_applicable"),
            ("no phase declared", "n_phase_not_stated"),
        ):
            count = _number(data.get(key))
            if count:
                extra_points.append(ChartPoint(label=label, value=count))
    kept_excluded, cut_notes = _clip_excluded(excluded)
    if not points and not extra_points:
        return no_data_spec(
            "bar", heading, f"this landscape carries no {by.replace('_', ' ')} counts",
            source=source, tier=tier, x_label=by.replace("_", " "), y_label="trials",
            notes=_notes_from(data, "caveats", limit=MAX_MANDATORY_NOTES) + cut_notes, excluded=kept_excluded,
        )
    series = [
        ChartSeries(
            name=f"declared {by.replace('_', ' ')}",
            points=_deduplicate_labels(sorted(points, key=lambda p: (-(p.value or 0.0), p.label))),
            hatch="",
        )
    ]
    if extra_points:
        series.append(ChartSeries(name="not a declared phase", points=extra_points, hatch="//", filled=False))
    notes = []
    if by == "phase":
        notes.append(
            "A record may declare more than one phase, so these counts can add up to more than the number "
            "of trials."
        )
    if data.get("truncated"):
        notes.append("The registry returned more records than were read, so these counts are a lower bound.")
    registry_total = _number(data.get("registry_total_count"))
    if registry_total and trials:
        notes.append(f"{int(trials)} of the registry's own {int(registry_total)} matching record(s) were read.")
    notes.extend(_notes_from(data, "caveats", limit=MAX_MANDATORY_NOTES))
    notes.extend(cut_notes)
    return ChartSpec(
        kind="bar",
        title=heading,
        caption=build_caption(source, tier, extra),
        x_label=by.replace("_", " "),
        y_label="number of trials",
        series=series,
        excluded=kept_excluded,
        notes=_capped_notes(notes),
        data_source=_text(source, 400),
        evidence_tier=tier,
        y_unit="trials",
    )
