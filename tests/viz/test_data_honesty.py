"""The chart specs: a number that was not measured must never be drawn as if it were.

These tests are about honesty, not pixels. Three rules are checked for **every** builder, enumerated
from `bioagents.viz.__all__` rather than from a hand-written list:

1. a row in `excluded[]` is never also plotted;
2. the caption always names the data source and the evidence tier, and an absent tier is *said* to be
   absent rather than guessed;
3. a result with nothing to draw says so, instead of producing an empty axis that reads as zero.

Each rule has its accepted twin: a measured gene with a real FDR *is* plotted, a meaningful screen
*does* produce bars, and a calibrated ranking does *not* carry the uncalibrated sentence. A builder
that excluded everything would satisfy rule 1 perfectly and be useless.

One defect is pinned as a strict xfail rather than asserted as intended behaviour: see
`test_a_component_with_no_evidence_is_excluded_or_plotted_but_not_both`.
"""
from __future__ import annotations

import math
import statistics
from typing import Any

import pytest

from bioagents.viz import (
    MAX_EXCLUDED,
    MAX_NOTES,
    MIN_PROBABILITY,
    TIER_WORDING,
    UNKNOWN_TIER_WORDING,
    ChartPoint,
    ChartSeries,
    ChartSpec,
    build_caption,
    cell_type_expression_spec,
    docking_score_spec,
    no_data_spec,
    pathway_enrichment_spec,
    target_evidence_spec,
    tier_wording,
    trials_landscape_spec,
    volcano_spec,
)
from tests.viz.samples import (
    ABSENT_GENE,
    ASPIRIN_INCHIKEY,
    BUILDERS,
    DONEPEZIL_INCHIKEY,
    NO_COUNTS_TERM,
    NO_FDR_TERM,
    SAMPLES,
    UNSCORED_COMPOUND,
    WITHHELD_GENE,
    cell_type_result,
    de_result,
    docking_report,
    enrichment,
    excluded_labels,
    landscape,
    plotted_labels,
    plotted_pairs,
    screen_report,
    target_ranking,
)

#: Builders known to break rule 1 today. Kept as a set so the enumerated test still covers them and
#: fails loudly (strict xfail) the day the defect is fixed, instead of silently skipping them.
KNOWN_EXCLUDED_AND_PLOTTED = {"target_evidence_spec"}
DEFECT_692 = (
    "DEFECT src/bioagents/viz/data.py:692-711 (target_evidence_spec): a component with "
    "`present: false` is appended to `excluded` and then, with no `continue`, also appended to its "
    "series at `value=weighted`, so one row is both excluded and plotted. The renderer's footer then "
    "says 'N row(s) excluded and not plotted' about a row it just drew. Correct behaviour: a row that "
    "is excluded contributes no point (the stacked drawer already treats a missing label as 0.0), or "
    "it is plotted and not listed as excluded -- never both."
)


def _builder_params() -> list[Any]:
    return [
        pytest.param(
            name,
            id=name,
            marks=[pytest.mark.xfail(strict=True, reason=DEFECT_692)]
            if name in KNOWN_EXCLUDED_AND_PLOTTED else [],
        )
        for name in sorted(BUILDERS)
    ]


# ------------------------------------------------------------------------- the enumeration itself


def test_every_builder_in_the_package_has_a_sample() -> None:
    """A builder with no sample is a builder no honesty test covers; that must fail here."""
    assert set(SAMPLES) == set(BUILDERS), (
        f"builders without a sample: {sorted(set(BUILDERS) - set(SAMPLES))}; "
        f"samples for nothing: {sorted(set(SAMPLES) - set(BUILDERS))}"
    )
    assert len(BUILDERS) >= 6, "the six agent chart builders should all be found"


def test_every_sample_names_a_row_that_must_not_be_plotted_and_one_that_must() -> None:
    """The samples themselves must be able to fail: each needs both directions in it."""
    for name, sample in SAMPLES.items():
        assert sample.forbidden, f"{name}'s sample has no row that must stay out of the chart"
        assert sample.plotted, f"{name}'s sample has no row that must be drawn (no accepted twin)"


# --------------------------------------------------------- rule 1: excluded is never plotted


@pytest.mark.parametrize("name", _builder_params())
def test_no_row_a_builder_excluded_is_also_plotted(name: str) -> None:
    """A withheld or unmeasured row drawn beside the others reads as "measured and unremarkable"."""
    sample = SAMPLES[name]
    spec = sample.spec(name)
    drawn = plotted_labels(spec)
    pairs = plotted_pairs(spec)

    for label in excluded_labels(spec):
        assert label not in drawn, f"{name} both excluded and plotted {label!r}"

    for series_name, label in sample.forbidden:
        if series_name is None:
            assert label not in drawn, f"{name} plotted {label!r}, which it must not"
        else:
            assert (series_name, label) not in pairs, (
                f"{name} plotted {label!r} in series {series_name!r}, which it must not"
            )


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_builder_plots_the_rows_that_were_measured(name: str) -> None:
    """The accepted twin for rule 1: real numbers reach the chart."""
    sample = SAMPLES[name]
    spec = sample.spec(name)
    assert spec.has_data, f"{name} drew nothing from a result that carries usable numbers"
    assert not spec.empty_reason
    drawn = plotted_labels(spec)
    for label in sample.plotted:
        assert label in drawn, f"{name} failed to plot {label!r}"


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_excluded_row_says_why_it_was_excluded(name: str) -> None:
    spec = SAMPLES[name].spec(name)
    for point in spec.excluded:
        assert point.reason.strip(), f"{name} excluded {point.label!r} with no reason"


@pytest.mark.xfail(strict=True, reason=DEFECT_692)
def test_a_component_with_no_evidence_is_excluded_or_plotted_but_not_both() -> None:
    """Agent 12 reports a datatype Open Targets lists no evidence for as `present: false`.

    The builder excludes that row ("Open Targets lists no evidence of these datatypes") **and** keeps
    a point for it in that datatype's series, so the same row is counted in both places.
    """
    spec = SAMPLES["target_evidence_spec"].spec("target_evidence_spec")
    assert spec.excluded, "the sample should produce at least one excluded component"
    pairs = plotted_pairs(spec)
    for point in spec.excluded:
        target, separator, component = point.label.partition(" / ")
        assert separator, f"an excluded component should be labelled 'target / component': {point.label!r}"
        assert (component, target) not in pairs, (
            f"{point.label!r} is listed as excluded and also plotted in series {component!r}"
        )


# ------------------------------------------------------------- rule 2: source and evidence tier


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_caption_names_the_source_and_the_evidence_tier(name: str) -> None:
    sample = SAMPLES[name]
    spec = sample.spec(name)
    assert spec.caption.startswith("Source: ")
    assert sample.source_fragment in spec.caption, spec.caption
    assert f"Evidence tier: {tier_wording(sample.tier)}." in spec.caption, spec.caption
    assert spec.evidence_tier == sample.tier
    assert sample.source_fragment in spec.data_source


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_a_result_that_states_no_tier_says_so_rather_than_guessing_one(name: str) -> None:
    """Guessing a tier is how a computational prediction gets presented as an established fact."""
    payload = dict(SAMPLES[name].payload)
    payload["evidence_tier"] = ""
    for row_key in ("scores", "screens", "rows", "terms"):      # per-row tiers too, where there are any
        rows = payload.get(row_key)
        if isinstance(rows, list):
            payload[row_key] = [{**row, "evidence_tier": ""} for row in rows]
    spec = BUILDERS[name](payload, **SAMPLES[name].kwargs)
    assert UNKNOWN_TIER_WORDING in spec.caption, spec.caption
    for wording in TIER_WORDING.values():
        assert wording not in spec.caption, spec.caption


def test_the_tier_in_the_caption_is_the_one_the_data_carries() -> None:
    """The same chart kind with a different stated tier says the different thing."""
    for tier, wording in TIER_WORDING.items():
        spec = volcano_spec(de_result(evidence_tier=tier))
        assert f"Evidence tier: {wording}." in spec.caption
        assert spec.evidence_tier == tier


def test_tier_wording_covers_this_projects_three_tiers_and_nothing_else() -> None:
    assert set(TIER_WORDING) == {"literature", "database", "computational_prediction"}
    assert tier_wording("literature") == TIER_WORDING["literature"]
    assert tier_wording("  database  ") == TIER_WORDING["database"]
    for unknown in ("", "   ", "opinion", "LITERATURE", None):
        assert tier_wording(unknown) == UNKNOWN_TIER_WORDING  # type: ignore[arg-type]


def test_build_caption_keeps_the_sources_own_caveats_verbatim() -> None:
    caption = build_caption("Open Targets 26.09", "computational_prediction",
                            ["A mandatory caveat.", "  ", "", "Another one."])
    assert caption.startswith("Source: Open Targets 26.09.")
    assert "A mandatory caveat." in caption
    assert "Another one." in caption


def test_a_caption_with_no_source_says_the_source_was_not_stated() -> None:
    assert "not stated by the source" in build_caption("", "database")


# --------------------------------------------------------------- rule 3: nothing to draw says so


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_an_empty_result_gives_a_titled_captioned_empty_chart(name: str) -> None:
    spec = BUILDERS[name]({}, **SAMPLES[name].kwargs)
    assert spec.has_data is False
    assert spec.empty_reason, f"{name} produced an empty chart with no reason"
    assert spec.title
    assert spec.caption.startswith("Source: ")
    assert UNKNOWN_TIER_WORDING in spec.caption


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_something_that_is_not_a_mapping_is_refused_rather_than_charted(name: str) -> None:
    for wrong in (None, 7, "a report", [1, 2, 3]):
        with pytest.raises(TypeError):
            BUILDERS[name](wrong, **SAMPLES[name].kwargs)


def test_no_data_spec_carries_its_reason_source_and_tier() -> None:
    spec = no_data_spec("bar", "Expression by cell type", "no cell-type row for APOE",
                        source="SEA-AD", tier="database", notes=["a note"],
                        excluded=[ChartPoint(label="APOE", reason="no donors")])
    assert spec.kind == "bar"
    assert spec.has_data is False
    assert spec.empty_reason == "no cell-type row for APOE"
    assert spec.data_source == "SEA-AD"
    assert spec.evidence_tier == "database"
    assert TIER_WORDING["database"] in spec.caption
    assert spec.notes == ["a note"]
    assert excluded_labels(spec) == {"APOE"}


def test_no_data_spec_still_says_something_when_given_no_reason() -> None:
    assert no_data_spec("bar", "A title", "").empty_reason == "no data"


# ----------------------------------------------------------------- the volcano plot (agents 5, 9)


def test_a_gene_whose_fdr_was_withheld_is_excluded_with_its_reason() -> None:
    spec = volcano_spec(de_result())
    withheld = {point.label: point for point in spec.excluded}
    assert WITHHELD_GENE in withheld
    assert withheld[WITHHELD_GENE].reason.startswith("FDR withheld")
    assert "independent filtering" in withheld[WITHHELD_GENE].reason, "the source's own flag is kept"
    assert withheld[WITHHELD_GENE].y is None, "an excluded point carries no y to be drawn at"
    assert WITHHELD_GENE not in plotted_labels(spec)
    assert any("NOT shown as non-significant" in note for note in spec.notes), spec.notes


def test_a_gene_the_dataset_does_not_carry_is_excluded_as_unmeasured() -> None:
    spec = volcano_spec(de_result())
    reasons = {point.label: point.reason for point in spec.excluded}
    assert "not measured" in reasons[ABSENT_GENE]
    assert ABSENT_GENE not in plotted_labels(spec)


def test_a_measured_gene_with_a_real_fdr_is_plotted_in_its_own_series() -> None:
    """The accepted twin: significance is a series, so a non-significant gene is still drawn."""
    spec = volcano_spec(de_result())
    by_series = {series.name: {point.label for point in series.points} for series in spec.series}
    assert by_series["significant at FDR <= 0.05"] == {"APOE"}
    assert by_series["not significant at FDR <= 0.05"] == {"TREM2"}
    apoe = next(point for series in spec.series for point in series.points if point.label == "APOE")
    assert apoe.x == pytest.approx(1.42)
    assert apoe.y == pytest.approx(-math.log10(1.1e-5))


def test_the_withheld_gene_is_excluded_even_when_the_y_axis_is_the_p_value() -> None:
    """Without an FDR the row's significance cannot be read, whatever is on the y axis."""
    spec = volcano_spec(de_result(), y_metric="p_value")
    assert WITHHELD_GENE in excluded_labels(spec)
    assert WITHHELD_GENE not in plotted_labels(spec)
    assert spec.y_label == "-log10(p-value)"


def test_an_fdr_of_zero_is_drawn_at_the_cap_and_the_note_says_so() -> None:
    spec = volcano_spec(de_result(genes=[
        {"symbol": "APOE", "log2_fold_change": 2.0, "p_value": 0.0, "fdr": 0.0,
         "significant": True, "measured": True},
    ]))
    point = spec.series[0].points[0]
    assert point.y == pytest.approx(-math.log10(MIN_PROBABILITY))
    assert any("below double precision" in note for note in spec.notes), spec.notes


def test_the_significance_threshold_is_a_labelled_line_not_a_colour() -> None:
    spec = volcano_spec(de_result())
    lines = {(line.axis, line.label): line.value for line in spec.thresholds}
    assert lines[("x", "no change")] == pytest.approx(0.0)
    assert lines[("y", "FDR 0.05")] == pytest.approx(-math.log10(0.05))


def test_a_result_with_no_gene_rows_says_so_and_quotes_its_status() -> None:
    spec = volcano_spec({"dataset_id": "GSE5281", "status": "not_found", "genes": []})
    assert spec.has_data is False
    assert "no gene rows" in spec.empty_reason
    assert "not_found" in spec.empty_reason


def test_a_huge_number_of_excluded_genes_is_clipped_and_counted() -> None:
    """A 250-gene exclusion list is cut to the cap, and the spec says how many were left out."""
    genes = [{"symbol": f"ABSENT{index}", "measured": False} for index in range(250)]
    genes.append({"symbol": "APOE", "log2_fold_change": 1.0, "p_value": 0.001, "fdr": 0.01,
                  "significant": True, "measured": True})
    spec = volcano_spec(de_result(genes=genes))
    assert len(spec.excluded) == MAX_EXCLUDED
    assert any("50 further excluded row(s)" in note for note in spec.notes), spec.notes
    assert len(spec.notes) <= MAX_NOTES
    assert plotted_labels(spec) == {"APOE"}, "the measured gene survives the clipping"


# ------------------------------------------------------------------- cell-type expression (agent 9)


def test_an_error_bar_is_only_drawn_where_the_data_carries_a_spread() -> None:
    spec = cell_type_expression_spec(cell_type_result(), gene="APOE")
    points = {point.label: point for point in spec.series[0].points}
    donors = [2.4, 2.6, 2.5, 2.5]
    assert points["Astrocyte"].error == pytest.approx(statistics.stdev(donors))
    assert points["Microglia"].error is None, "one donor is no spread; none may be invented"
    assert any("fewer than two donors has none" in note for note in spec.notes), spec.notes


def test_a_cell_type_with_no_measurement_is_excluded_not_drawn_at_zero() -> None:
    spec = cell_type_expression_spec(cell_type_result(), gene="APOE")
    reasons = {point.label: point.reason for point in spec.excluded}
    assert any("no mean_log_norm" in reason for reason in reasons.values()), reasons


def test_asking_for_a_gene_with_no_rows_says_so_rather_than_drawing_the_others() -> None:
    spec = cell_type_expression_spec(cell_type_result(), gene="SNCA")
    assert spec.has_data is False
    assert "SNCA" in spec.empty_reason


def test_two_cell_types_whose_labels_clip_to_the_same_text_keep_both_bars() -> None:
    """Bars are keyed by label, so a clipped twin would otherwise replace the first silently."""
    long_a = "Excitatory neuron layer 2 and 3 intratelencephalic A"
    long_b = "Excitatory neuron layer 2 and 3 intratelencephalic B"
    result = cell_type_result(summary={"rows": [
        {"gene": "APOE", "cell_type": long_a, "n_cells": 10, "n_donors": 2, "mean_log_norm": 1.0},
        {"gene": "APOE", "cell_type": long_b, "n_cells": 20, "n_donors": 2, "mean_log_norm": 2.0},
    ]})
    spec = cell_type_expression_spec(result, gene="APOE")
    labels = [point.label for point in spec.series[0].points]
    assert len(labels) == 2 and len(set(labels)) == 2, labels
    assert labels[1].endswith("#2")


def test_the_cell_type_labels_are_named_as_the_authors_own() -> None:
    spec = cell_type_expression_spec(cell_type_result(), gene="APOE")
    assert any("authors' own" in note for note in spec.notes), spec.notes


# ------------------------------------------------------------------------ docking scores (agent 10)


def test_a_compound_with_no_score_is_excluded() -> None:
    spec = docking_score_spec(docking_report())
    assert UNSCORED_COMPOUND in excluded_labels(spec)
    assert UNSCORED_COMPOUND not in plotted_labels(spec)
    assert plotted_labels(spec) == {ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY}


def test_the_best_score_comes_first_and_the_units_are_named() -> None:
    spec = docking_score_spec(docking_report())
    values = [point.value for point in spec.series[0].points]
    assert values == [pytest.approx(-9.2), pytest.approx(-7.4)]
    assert spec.x_unit == "kcal/mol"
    assert "lower is better" in spec.x_label
    assert any("not a measured affinity" in note for note in spec.notes), spec.notes


def test_a_screen_whose_ranking_is_not_meaningful_contributes_no_bars() -> None:
    spec = docking_score_spec(screen_report(meaningful=False))
    assert spec.has_data is False, "an ordering whose redock control failed is not a ranking"
    assert spec.series == [] or all(not series.points for series in spec.series)
    assert excluded_labels(spec) == {ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY}
    assert all("redock control did not pass" in point.reason for point in spec.excluded)
    assert "not meaningful" in spec.empty_reason


def test_a_meaningful_screen_does_produce_bars() -> None:
    """The accepted twin: the flag gates the ranking, it does not forbid every screen."""
    spec = docking_score_spec(screen_report(meaningful=True))
    assert spec.has_data is True
    assert plotted_labels(spec) == {ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY}
    assert spec.excluded == []


def test_a_run_that_docked_nothing_says_that_rather_than_drawing_an_axis() -> None:
    spec = docking_score_spec({"message": "no receptor was prepared", "scores": [], "screens": []})
    assert spec.has_data is False
    assert "no receptor was prepared" in spec.empty_reason
    assert spec.caption.startswith("Source: AutoDock Vina")


def test_only_the_best_n_compounds_are_shown_and_the_rest_are_counted() -> None:
    scores = [
        {"inchikey": f"COMPOUND{index:019d}", "receptor": "7XYZ", "score_kcal_mol": -5.0 - index,
         "vina_version": "AutoDock Vina 1.2.5"}
        for index in range(30)
    ]
    spec = docking_score_spec(docking_report(scores=scores), top_n=5)
    assert len(spec.series[0].points) == 5
    assert any("25 further scored compound(s)" in note for note in spec.notes), spec.notes


# --------------------------------------------------------------------- target evidence (agent 12)


def test_an_uncalibrated_ranking_carries_the_uncalibrated_sentence() -> None:
    spec = target_evidence_spec(target_ranking())
    assert "UNCALIBRATED" in spec.caption
    assert "not a validated priority list" in spec.caption


def test_a_ranking_that_does_not_say_whether_it_is_calibrated_is_treated_as_uncalibrated() -> None:
    payload = target_ranking()
    payload.pop("weights_calibrated")
    assert "UNCALIBRATED" in target_evidence_spec(payload).caption


def test_a_calibrated_ranking_does_not_carry_the_uncalibrated_sentence() -> None:
    """The accepted twin: the warning is read off the data, so calibrated weights say nothing."""
    spec = target_evidence_spec(target_ranking(weights_calibrated=True))
    assert "UNCALIBRATED" not in spec.caption
    assert all("UNCALIBRATED" not in note for note in spec.notes)
    assert spec.has_data is True


def test_each_evidence_datatype_stays_its_own_series() -> None:
    spec = target_evidence_spec(target_ranking())
    assert [series.name for series in spec.series] == ["genetic_association", "literature"]
    text_mined = next(series for series in spec.series if series.name == "literature")
    assert all(point.note == "text-mined co-mention" for point in text_mined.points)
    assert {series.hatch for series in spec.series} != {""}, "a datatype is told apart without colour"


def test_a_zero_segment_is_explained_as_an_absent_record_not_a_negative_result() -> None:
    spec = target_evidence_spec(target_ranking())
    assert any("not a negative result" in note for note in spec.notes), spec.notes


def test_a_ranking_with_no_targets_says_so_and_keeps_the_uncalibrated_warning() -> None:
    spec = target_evidence_spec(target_ranking(rows=[]))
    assert spec.has_data is False
    assert "no targets" in spec.empty_reason
    assert any("UNCALIBRATED" in note for note in spec.notes), spec.notes


# ------------------------------------------------------------------ pathway enrichment (agent 13)


def test_a_term_with_no_fdr_or_no_gene_counts_is_excluded() -> None:
    spec = pathway_enrichment_spec(enrichment())
    reasons = {point.label: point.reason for point in spec.excluded}
    assert NO_FDR_TERM in reasons and "no FDR" in reasons[NO_FDR_TERM]
    assert NO_COUNTS_TERM in reasons and "missing or zero" in reasons[NO_COUNTS_TERM]
    assert not {NO_FDR_TERM, NO_COUNTS_TERM} & plotted_labels(spec)


def test_a_term_above_the_threshold_is_kept_in_its_own_marked_series() -> None:
    """Not enriched at the stated threshold must never be readable as enriched."""
    spec = pathway_enrichment_spec(enrichment())
    by_series = {series.name: {point.label for point in series.points} for series in spec.series}
    assert by_series["FDR <= 0.05"] == {"Amyloid fiber formation"}
    above = next(name for name in by_series if name.startswith("above the FDR threshold"))
    assert by_series[above] == {"Haemostasis"}
    assert "not enriched at it" in above
    markers = {series.marker for series in spec.series if series.points}
    assert len(markers) == 2, "the two series are told apart by marker shape, not colour alone"


def test_the_x_axis_is_the_share_it_says_it_is() -> None:
    spec = pathway_enrichment_spec(enrichment())
    point = next(p for p in spec.series[0].points if p.label == "Amyloid fiber formation")
    assert point.x == pytest.approx(5 / 20)
    assert point.size == pytest.approx(5)
    assert point.colour_value == pytest.approx(-math.log10(0.0012))
    assert "genes found / genes in term" in spec.x_label
    assert spec.size_legend and spec.colour_legend


def test_an_enrichment_that_found_nothing_says_the_analysis_ran(
) -> None:
    spec = pathway_enrichment_spec(enrichment(terms=[], status="not_found"))
    assert spec.has_data is False
    assert "no term in an allowed category" in spec.empty_reason


# ------------------------------------------------------------------- trials landscape (agent 14)


def test_a_record_that_is_not_a_declared_phase_is_its_own_series() -> None:
    spec = trials_landscape_spec(landscape())
    by_series = {series.name: {point.label for point in series.points} for series in spec.series}
    assert by_series["declared phase"] == {"PHASE2", "PHASE3"}
    extra = by_series["not a declared phase"]
    assert extra == {"NOT APPLICABLE (registry placeholder)", "no phase declared"}
    assert any("more than one phase" in note for note in spec.notes), spec.notes


def test_the_caption_states_the_denominator_and_the_snapshot() -> None:
    spec = trials_landscape_spec(landscape())
    assert "42 distinct trial(s) after de-duplication" in spec.caption
    assert "snapshot 2026-11-06T09:12:00Z" in spec.caption
    assert any("42 of the registry's own 57" in note for note in spec.notes), spec.notes


@pytest.mark.parametrize("by", ["phase", "status", "sponsor_class"])
def test_each_breakdown_counts_what_its_axis_says(by: str) -> None:
    spec = trials_landscape_spec(landscape(), by=by)
    assert spec.x_label == by.replace("_", " ")
    assert spec.y_unit == "trials"
    assert spec.has_data


def test_a_truncated_read_is_called_a_lower_bound() -> None:
    spec = trials_landscape_spec(landscape(truncated=True))
    assert any("lower bound" in note for note in spec.notes), spec.notes


def test_a_landscape_with_no_counts_says_so() -> None:
    spec = trials_landscape_spec(landscape(by_status=[]), by="status")
    assert spec.has_data is False
    assert "no status counts" in spec.empty_reason


# ----------------------------------------------------------------------- the spec model itself


def test_a_spec_refuses_points_that_lack_what_its_kind_needs() -> None:
    """The renderer trusts the spec, so the spec checks itself."""
    with pytest.raises(ValueError):
        ChartSpec(kind="scatter", title="t", caption="c",
                  series=[ChartSeries(name="s", points=[ChartPoint(label="APOE", x=1.0)])])
    with pytest.raises(ValueError):
        ChartSpec(kind="bar", title="t", caption="c",
                  series=[ChartSeries(name="s", points=[ChartPoint(label="APOE", x=1.0)])])


def test_a_spec_knows_whether_it_has_anything_to_draw() -> None:
    empty = ChartSpec(kind="bar", title="t", caption="c", series=[ChartSeries(name="s")])
    assert empty.has_data is False
    filled = ChartSpec(kind="bar", title="t", caption="c",
                       series=[ChartSeries(name="s", points=[ChartPoint(label="APOE", value=1.0)])])
    assert filled.has_data is True


def test_an_unknown_field_on_a_spec_is_an_error_not_a_silent_drop() -> None:
    with pytest.raises(ValueError):
        ChartSpec(kind="bar", title="t", caption="c", legend="somewhere")  # type: ignore[call-arg]
