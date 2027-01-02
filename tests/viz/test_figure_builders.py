"""The four figure builders, and the field that names the claims a figure supports.

The enumerated honesty tests in `test_data_honesty.py` and `test_render.py` already cover these
builders for the rules every builder obeys (an excluded row is never plotted, the caption names the
source and the tier, an empty result says why, a non-mapping is refused). What is here is what is
particular to these four: the order and readability of the GTEx panel, ClinVar's own label as the
only thing a lollipop's colour means, the coordinate file a structure viewer is given, and counting
documents rather than chunks.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.viz import (
    ChartPoint,
    ChartSeries,
    ChartSpec,
    claim_support_ids,
    gtex_tissue_expression_spec,
    publication_year_spec,
    structure_view_spec,
    variant_lollipop_spec,
    with_supported_claims,
)
from tests.viz.samples import (
    NO_CLINVAR_VARIANT,
    NO_POSITION_VARIANT,
    NO_YEAR_DOCUMENT,
    UNCOUNTED_MEASUREMENT,
    excluded_labels,
    gtex_expression,
    plotted_labels,
    retrieved_documents,
    structure_evaluation,
    variant_evidence_report,
)


def _points(spec: ChartSpec) -> list[ChartPoint]:
    return [point for series in spec.series for point in series.points]


def _reason(spec: ChartSpec, label: str) -> str:
    return next(point.reason for point in spec.excluded if point.label == label)


# ------------------------------------------------------------------ 1. GTEx tissue expression


def test_tissues_are_drawn_highest_median_first() -> None:
    """A tissue panel is read down the axis, so the order has to be the one the reader expects."""
    spec = gtex_tissue_expression_spec(gtex_expression())
    assert [point.label for point in _points(spec)] == ["Liver", "Brain Cortex"]
    assert [point.value for point in _points(spec)] == [2118.0, 312.4]


def test_a_tissue_id_is_drawn_with_its_underscores_as_spaces_and_nothing_dropped() -> None:
    spec = gtex_tissue_expression_spec(
        gtex_expression(tissues=[
            {"tissue_site_detail_id": "Brain_Anterior_cingulate_cortex_BA24", "median": 9.5,
             "unit": "TPM"},
        ])
    )
    label = _points(spec)[0].label
    assert label == "Brain Anterior cingulate cortex BA24"
    assert "_" not in label


def test_the_healthy_donor_sentence_and_the_attribution_travel_in_the_caption() -> None:
    """GTEx describes healthy donors: a tissue median read as a disease result is the failure here."""
    spec = gtex_tissue_expression_spec(gtex_expression())
    assert "healthy post-mortem donors" in spec.caption
    assert "never evidence about a disease" in spec.caption
    assert "GTEx Portal (https://gtexportal.org)" in spec.caption


def test_a_gene_this_dataset_does_not_list_reports_the_sources_own_sentence() -> None:
    not_found = (
        "This gene id is not listed by that GTEx dataset: not found in this source, which does NOT "
        "mean the gene is not expressed."
    )
    spec = gtex_tissue_expression_spec(gtex_expression(found=False, tissues=[], note=not_found))
    assert spec.has_data is False
    assert "not listed by that GTEx dataset" in spec.empty_reason
    assert "does NOT" in spec.empty_reason


def test_tissues_past_the_cap_are_counted_in_a_note_rather_than_dropped_in_silence() -> None:
    many = [
        {"tissue_site_detail_id": f"Tissue{index}", "median": float(index), "unit": "TPM"}
        for index in range(30)
    ]
    spec = gtex_tissue_expression_spec(gtex_expression(tissues=many), top_n=5)
    assert len(_points(spec)) == 5
    assert any("25 further tissue(s) were measured and are not drawn" in note for note in spec.notes)


def test_a_panel_inside_the_cap_claims_nothing_was_left_out() -> None:
    """The accepted twin: the sentence above appears only when something really was left out."""
    spec = gtex_tissue_expression_spec(gtex_expression(), top_n=25)
    assert not any("not drawn" in note for note in spec.notes)


# --------------------------------------------------------------------- 2. the variant lollipop


def test_each_series_is_one_of_clinvars_own_labels_quoted() -> None:
    """Agent 7's rule is this figure's: the colour means what ClinVar said, and nothing else."""
    payload = variant_evidence_report()
    published = {
        record["classification"]
        for entry in payload["evidence"]
        for record in entry["clinvar"]
    }
    spec = variant_lollipop_spec(payload)
    assert {series.name for series in spec.series} <= published
    assert {series.name for series in spec.series} == {"Pathogenic", "Benign"}


def test_a_lollipop_stands_at_the_residue_number_read_from_the_hgvs_protein_name() -> None:
    spec = variant_lollipop_spec(variant_evidence_report())
    positions = {point.label: point.x for point in _points(spec)}
    assert positions == {"p.Arg176Cys": 176.0, "p.Cys130Arg": 130.0}


def test_the_stem_height_is_clinvars_review_status_star_count() -> None:
    spec = variant_lollipop_spec(variant_evidence_report())
    heights = {point.label: point.value for point in _points(spec)}
    assert heights == {"p.Arg176Cys": 2.0, "p.Cys130Arg": 1.0}
    assert any("star count" in note for note in spec.notes)


def test_an_allele_clinvar_lists_nothing_for_is_a_gap_and_never_a_benign_call() -> None:
    spec = variant_lollipop_spec(variant_evidence_report())
    reason = _reason(spec, NO_CLINVAR_VARIANT)
    assert "gap in the evidence" in reason
    assert "benign" not in reason.lower()
    assert NO_CLINVAR_VARIANT not in plotted_labels(spec)


def test_an_allele_with_no_residue_number_is_excluded_rather_than_placed_at_a_guess() -> None:
    spec = variant_lollipop_spec(variant_evidence_report())
    assert "no residue number could be read" in _reason(spec, NO_POSITION_VARIANT)
    assert NO_POSITION_VARIANT not in plotted_labels(spec)


def test_clinvars_own_conflicting_flag_is_counted_in_a_note() -> None:
    spec = variant_lollipop_spec(variant_evidence_report())
    assert any("conflicting interpretations" in note for note in spec.notes)


def test_a_result_with_no_conflicting_record_says_nothing_about_conflicts() -> None:
    """The accepted twin for the note above."""
    payload = variant_evidence_report()
    for entry in payload["evidence"]:
        for record in entry["clinvar"]:
            record["conflicting"] = False
    spec = variant_lollipop_spec(payload)
    assert not any("conflicting interpretations" in note for note in spec.notes)


def test_one_evidence_record_on_its_own_is_read_as_well_as_a_list() -> None:
    """Agent 7's report carries one `VariantEvidence`; its run state carries the list."""
    payload = variant_evidence_report()
    single = dict(payload, evidence=payload["evidence"][0])
    spec = variant_lollipop_spec(single)
    assert plotted_labels(spec) == {"p.Arg176Cys"}


# ---------------------------------------------------------------------- 3. the structure view


def test_the_viewer_is_given_the_sources_own_url_and_format() -> None:
    spec = structure_view_spec(structure_evaluation())
    assert spec.structure is not None
    assert spec.structure.url == "https://alphafold.ebi.ac.uk/files/AF-P02649-F1-model_v4.cif"
    assert spec.structure.file_format == "mmcif"
    assert spec.structure.kind == "predicted"
    assert spec.structure.identifier == "AF-P02649-F1"


def test_a_url_that_is_not_https_gets_no_viewer_and_the_figure_says_so() -> None:
    payload = structure_evaluation()
    payload["structure"] = dict(payload["structure"], url="http://alphafold.ebi.ac.uk/files/x.cif")
    spec = structure_view_spec(payload)
    assert spec.structure is None
    assert any("No coordinate file URL" in note for note in spec.notes)


def test_the_structures_confidence_reaches_the_spec_and_every_drawn_distance() -> None:
    spec = structure_view_spec(structure_evaluation())
    assert spec.structure is not None
    assert (spec.structure.plddt_min, spec.structure.plddt_max) == (78.4, 94.1)
    assert spec.structure.pae_a == 3.2
    assert any("pLDDT over the residues measured" in note for note in spec.notes)
    for point in _points(spec):
        assert "pLDDT" in point.note, point


def test_a_measurement_the_geometry_step_did_not_count_is_excluded_with_its_own_reason() -> None:
    spec = structure_view_spec(structure_evaluation())
    assert UNCOUNTED_MEASUREMENT in excluded_labels(spec)
    assert "below the confidence gate" in _reason(spec, UNCOUNTED_MEASUREMENT)
    assert UNCOUNTED_MEASUREMENT not in plotted_labels(spec)
    assert 9.1 not in [point.value for point in _points(spec)]


def test_a_structure_with_no_counted_measurement_still_carries_the_viewer() -> None:
    """The molecule is the figure; an empty distance list is not a reason to hide it."""
    payload = structure_evaluation()
    payload["measurements"] = []
    spec = structure_view_spec(payload)
    assert spec.has_data is False
    assert spec.empty_reason
    assert spec.structure is not None


# ----------------------------------------------------------------- 4. publications per year


def test_a_document_that_contributed_several_chunks_is_counted_once() -> None:
    spec = publication_year_spec(retrieved_documents())
    counts = {point.label: point.value for point in _points(spec)}
    assert counts["2021"] == 1.0
    assert counts["2023"] == 1.0


def test_a_year_with_no_retrieved_document_is_drawn_at_zero_and_the_note_says_what_that_means() -> None:
    spec = publication_year_spec(retrieved_documents())
    counts = {point.label: point.value for point in _points(spec)}
    assert counts["2022"] == 0.0
    assert any("not a year in which nothing was published" in note for note in spec.notes)


def test_a_run_with_no_gap_year_claims_no_zero() -> None:
    """The accepted twin: the sentence appears only when a zero was actually drawn."""
    spec = publication_year_spec(retrieved_documents(chunks=[
        {"document_id": 11, "pub_year": 2021, "title": "one"},
        {"document_id": 12, "pub_year": 2022, "title": "two"},
    ]))
    assert [point.label for point in _points(spec)] == ["2021", "2022"]
    assert not any("drawn at zero" in note for note in spec.notes)


def test_a_record_with_no_year_is_excluded_rather_than_counted_into_a_neighbouring_year() -> None:
    spec = publication_year_spec(retrieved_documents())
    assert "no four-digit publication year" in _reason(spec, NO_YEAR_DOCUMENT)
    assert sum(point.value or 0.0 for point in _points(spec)) == 2.0


@pytest.mark.parametrize("year", [0, 99, 3100, 2021.5, "2021", True])
def test_a_year_that_is_not_a_four_digit_number_is_not_plotted(year: Any) -> None:
    spec = publication_year_spec(retrieved_documents(chunks=[
        {"document_id": 1, "pub_year": 2021, "title": "kept"},
        {"document_id": 2, "pub_year": year, "title": NO_YEAR_DOCUMENT},
    ]))
    assert NO_YEAR_DOCUMENT in excluded_labels(spec)
    assert [point.label for point in _points(spec)] == ["2021"]


# ------------------------------------------------------- the claims a figure is evidence for


def _verified_claim(*citation_ids: int) -> dict[str, Any]:
    return {"statement": "A claim.", "ref_numbers": [1], "citation_ids": list(citation_ids)}


def test_claim_support_ids_reads_the_database_ids_off_verified_claims() -> None:
    ids = claim_support_ids([_verified_claim(41, 42), _verified_claim(42, 7)])
    assert ids == [41, 42, 7], "de-duplicated, and in the order the claims name them"


def test_a_figure_is_given_the_claims_ids_and_the_spec_it_was_built_from_is_untouched() -> None:
    built = gtex_tissue_expression_spec(gtex_expression())
    named = with_supported_claims(built, [_verified_claim(9)])
    assert named.supports_claim_ids == [9]
    assert built.supports_claim_ids == []
    assert named.series == built.series


def test_a_builder_names_no_claim_because_it_is_handed_none() -> None:
    """The documented reading of an empty list: nobody named a claim, not "no claim rests on these"."""
    for spec in (
        gtex_tissue_expression_spec(gtex_expression()),
        variant_lollipop_spec(variant_evidence_report()),
        structure_view_spec(structure_evaluation()),
        publication_year_spec(retrieved_documents()),
    ):
        assert spec.supports_claim_ids == []


@pytest.mark.parametrize("bad", [0, -1, 1.5, "7", True, None])
def test_an_id_that_is_not_a_positive_database_id_is_refused_rather_than_dropped(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        claim_support_ids([_verified_claim(1), {"citation_ids": [bad]}])


def test_claims_that_are_not_records_are_refused() -> None:
    with pytest.raises(TypeError):
        claim_support_ids(["not a claim"])
    with pytest.raises(TypeError):
        claim_support_ids([{"citation_ids": "41"}])


def test_the_named_claims_and_the_structure_are_in_the_json_a_browser_is_served() -> None:
    """Both new fields have to survive `model_dump`, which is all the HTTP API sends."""
    named = with_supported_claims(structure_view_spec(structure_evaluation()), [_verified_claim(3, 4)])
    dumped = named.model_dump(mode="json")
    assert dumped["supports_claim_ids"] == [3, 4]
    assert dumped["structure"]["file_format"] == "mmcif"
    assert dumped["structure"]["url"].startswith("https://")


def test_a_lollipop_point_needs_both_its_coordinate_and_its_stem_height() -> None:
    """The spec refuses a point its kind cannot draw, so the renderers can trust what they get."""
    with pytest.raises(ValueError, match="missing value"):
        ChartSpec(
            kind="lollipop", title="A figure", caption="Source: a source. Evidence tier: none.",
            series=[ChartSeries(name="Pathogenic", points=[ChartPoint(label="p.Arg176Cys", x=176.0)])],
        )
