"""Charts for the numbers the agents produce: a neutral spec, and a renderer for it.

`data.py` turns an agent's report model (or one of the dict views a report already carries) into a
`ChartSpec`: chart kind, title, axis labels, series of points, units, notes, and a caption that
always names the data source and the evidence tier. It is plain JSON-serialisable data, so the HTTP
API and the web UI can draw an interactive, accessible chart from it, and it can be tested without
rendering anything.

`render.py` turns one `ChartSpec` into SVG or PNG **bytes** for the markdown report and the CLI. It
imports matplotlib lazily, uses the object-oriented `Figure` API (no pyplot, no global state), never
writes a file, and produces byte-identical output for identical input.

Nothing here changes a report model or an agent: this package reads what the agents already return.

    from bioagents.viz import volcano_spec, render_svg

    spec = volcano_spec(de_result)      # a DEResult, or the dict a DE tool returned
    svg = render_svg(spec)              # bytes; the caller decides where they go
"""
from __future__ import annotations

from bioagents.viz.data import (
    MAX_EXCLUDED,
    MAX_NOTES,
    MIN_PROBABILITY,
    TIER_WORDING,
    UNKNOWN_TIER_WORDING,
    ChartKind,
    ChartPoint,
    ChartSeries,
    ChartSpec,
    MarkerShape,
    StructureView,
    ThresholdLine,
    build_caption,
    cell_type_expression_spec,
    claim_support_ids,
    docking_score_spec,
    gtex_tissue_expression_spec,
    no_data_spec,
    pathway_enrichment_spec,
    publication_year_spec,
    structure_view_spec,
    target_evidence_spec,
    tier_wording,
    trials_landscape_spec,
    variant_lollipop_spec,
    volcano_spec,
    with_supported_claims,
)
from bioagents.viz.render import (
    DEFAULT_DPI,
    DEFAULT_HEIGHT_IN,
    DEFAULT_WIDTH_IN,
    PALETTE,
    render_png,
    render_svg,
)

__all__ = [
    "DEFAULT_DPI",
    "DEFAULT_HEIGHT_IN",
    "DEFAULT_WIDTH_IN",
    "MAX_EXCLUDED",
    "MAX_NOTES",
    "MIN_PROBABILITY",
    "PALETTE",
    "TIER_WORDING",
    "UNKNOWN_TIER_WORDING",
    "ChartKind",
    "ChartPoint",
    "ChartSeries",
    "ChartSpec",
    "MarkerShape",
    "StructureView",
    "ThresholdLine",
    "build_caption",
    "cell_type_expression_spec",
    "claim_support_ids",
    "docking_score_spec",
    "gtex_tissue_expression_spec",
    "no_data_spec",
    "pathway_enrichment_spec",
    "publication_year_spec",
    "render_png",
    "render_svg",
    "structure_view_spec",
    "target_evidence_spec",
    "tier_wording",
    "trials_landscape_spec",
    "variant_lollipop_spec",
    "volcano_spec",
    "with_supported_claims",
]
