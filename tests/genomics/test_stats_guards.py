"""The statistical guards of agent 5 (contract 13.2): every one attacked, not confirmed.

Each guard here exists because getting it wrong produces a confident, wrong biological conclusion, so each
test tries to get past it and asserts the safe failure instead:

* the hard floor of 3 per group, and the rank test's own floor of 8;
* `de_rnaseq_counts` must refuse anything that is not raw integer counts (floats, negatives, log2, TPM, NaN);
* the contrast is always case versus control and no metadata label can flip it or reach the design formula;
* genomic inflation above 1.2 is flagged;
* outlier samples are flagged and KEPT;
* batch centring is display only - its numbers must never reach a test;
* reported sex is checked against XIST and the Y genes and reported, never corrected;
* a brain result carries the marker ratios and the words "may reflect cell composition";
* a gene with no row is `not_measured`, never "not expressed".
"""
from __future__ import annotations

import json
import re
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats

from bioagents.genomics import stats as stats_module
from bioagents.genomics.groups import MIN_SAMPLES_PER_GROUP, UNDERPOWERED_BELOW
from bioagents.genomics.stats import (
    BRAIN_MARKERS,
    COMPOSITION_NOTE,
    LAMBDA_FLAG,
    MIN_GENES_FOR_LAMBDA,
    NOT_MEASURED_NOTE,
    RANK_ALONGSIDE_FROM,
    RANK_TEST_MIN_PER_GROUP,
    TIER_NOTE,
    XIST_SYMBOL,
    Y_GENE_SYMBOLS,
    BatchDisplay,
    StatisticsRefused,
    _design_frame,
    batch_centred_for_display,
    correlate,
    de_rank_test,
    de_rnaseq_counts,
    detect_scale,
    direction_of,
    genomic_inflation,
    is_integer_counts,
    matrix_from_frame,
    run_qc,
)
from tests.genomics.stats_fixtures import (
    ACCESSION,
    BRAIN_TITLE,
    FILLER_GENES,
    MARKER_GENES,
    NAMED_GENES,
    SEX_GENES,
    assignment,
    case_gsm,
    counts_matrix,
    expression_frame,
    linear_matrix,
    reported_sex_covariate,
    sex_map_for,
)

PLAIN_TISSUE = "whole blood leukocytes"


# --------------------------------------------------------------------------- helpers


def split(n_case: int = 8, n_control: int = 8, **kwargs: Any):
    """A GroupAssignment plus the integer-counts matrix for exactly its samples."""
    assigned = assignment(n_case=n_case, n_control=n_control, covariates=kwargs.pop("covariates", None))
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        **kwargs,
    )
    return matrix, assigned


def sexed_split(n_case: int = 8, n_control: int = 8, *, biological=None, reported=None, **kwargs: Any):
    """The same split with the reported `sex` covariate and a chosen biological sex per sample."""
    assigned = assignment(
        n_case=n_case,
        n_control=n_control,
        covariates={"sex": reported_sex_covariate(
            [*[case_gsm(i) for i in range(n_case)], *[f"GSM40{i:04d}" for i in range(n_control)]], reported
        )},
    )
    matrix = counts_matrix(
        assigned.samples, sexes=sex_map_for(assigned.samples, biological), **kwargs
    )
    return matrix, assigned


def serialise(model) -> str:
    return json.dumps(model.model_dump(), default=str)


# --------------------------------------------------------------------------- the thresholds themselves


def test_the_thresholds_are_the_ones_the_contract_names():
    assert MIN_SAMPLES_PER_GROUP == 3
    assert UNDERPOWERED_BELOW == 6
    assert RANK_TEST_MIN_PER_GROUP == 8
    assert RANK_ALONGSIDE_FROM == 20
    assert LAMBDA_FLAG == 1.2
    assert tuple(BRAIN_MARKERS) == ("RBFOX3", "GFAP", "MBP", "AIF1")


# --------------------------------------------------------------------------- the hard floor of three


@pytest.mark.parametrize("n_case, n_control", [(2, 8), (1, 8), (0, 8), (8, 2)])
def test_the_rank_test_computes_nothing_below_three_per_group(n_case, n_control):
    matrix, assigned = split(n_case=max(n_case, 1), n_control=n_control)
    assigned = assigned.model_copy(update={"n_case": n_case, "samples": assigned.samples})
    if n_control == 2:
        assigned = assignment(n_case=8, n_control=2)
        matrix = counts_matrix(assigned.samples, sexes=sex_map_for(assigned.samples))
    with pytest.raises(StatisticsRefused) as caught:
        de_rank_test(matrix, assigned, genes=["APOE"])
    reason = "; ".join(caught.value.reasons)
    assert f"the hard floor is {MIN_SAMPLES_PER_GROUP}" in reason
    assert "Nothing is computed below the floor" in caught.value.what_to_do


def test_deseq2_computes_nothing_below_three_per_group():
    assigned = assignment(n_case=2, n_control=8)
    matrix = counts_matrix(assigned.samples, sexes=sex_map_for(assigned.samples))
    with pytest.raises(StatisticsRefused) as caught:
        de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    assert f"the case group has 2 sample(s); the hard floor is {MIN_SAMPLES_PER_GROUP}" in caught.value.reasons


@pytest.mark.parametrize("n_case, n_control", [(3, 3), (4, 4), (7, 8), (8, 7), (5, 20)])
def test_the_rank_test_refuses_below_eight_per_group(n_case, n_control):
    matrix, assigned = split(n_case=n_case, n_control=n_control)
    with pytest.raises(StatisticsRefused) as caught:
        de_rank_test(matrix, assigned, genes=["APOE"])
    assert f"needs at least {RANK_TEST_MIN_PER_GROUP} samples per group" in caught.value.reasons[0]
    assert "cannot reach a meaningful p-value" in caught.value.what_to_do


def test_eight_per_group_is_the_first_size_the_rank_test_accepts():
    matrix, assigned = split(n_case=8, n_control=8, signal_genes=["APOE"], signal_log2=2.0)
    result = de_rank_test(matrix, assigned, genes=["APOE"])
    assert result.genes_tested > 0
    assert result.n_case == 8 and result.n_control == 8


# ------------------------------------------------------- de_rnaseq_counts models raw counts and nothing else


def counts_frame_for(samples):
    return expression_frame(samples, sexes=sex_map_for(samples))


def variant_matrix(kind: str, samples):
    """The same data mangled the way a normalised matrix would be, as a non-counts ExpressionMatrix."""
    frame = counts_frame_for(samples).astype(float)
    if kind == "floats":
        frame = frame + 0.5
    elif kind == "negatives":
        frame = frame - 1000.0
    elif kind == "log2":
        frame = np.log2(frame + 1.0)
    elif kind == "tpm":
        frame = frame.div(frame.sum(axis=0), axis=1) * 1e6
    elif kind == "nan":
        frame.iloc[0, 0] = float("nan")
    elif kind == "infinite":
        frame.iloc[0, 0] = float("inf")
    else:  # pragma: no cover - a typo in a parametrize list must fail loudly
        raise AssertionError(kind)
    return matrix_from_frame(frame, dataset_id=ACCESSION, source="normalised values (test fixture)")


@pytest.mark.parametrize("kind", ["floats", "negatives", "log2", "tpm", "nan", "infinite"])
def test_deseq2_refuses_anything_that_is_not_integer_counts(kind):
    assigned = assignment(n_case=8, n_control=8)
    matrix = variant_matrix(kind, assigned.samples)
    with pytest.raises(StatisticsRefused) as caught:
        de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    assert "not integer counts" in caught.value.reasons[0]
    assert "PyDESeq2 models raw counts only" in caught.value.reasons[0]
    assert "de_rank_test" in caught.value.what_to_do


@pytest.mark.parametrize(
    "kind, expected_scale",
    [("floats", "linear"), ("negatives", "log"), ("log2", "log"), ("tpm", "linear")],
)
def test_the_detected_scale_names_what_the_matrix_actually_is(kind, expected_scale):
    assigned = assignment(n_case=8, n_control=8)
    assert variant_matrix(kind, assigned.samples).scale == expected_scale


def test_is_integer_counts_rejects_negative_nan_and_fractional_values():
    assert is_integer_counts(pd.DataFrame({"a": [0.0, 1.0, 2.0]})) is True
    assert is_integer_counts(pd.DataFrame({"a": [0.0, -1.0]})) is False
    assert is_integer_counts(pd.DataFrame({"a": [0.0, 1.5]})) is False
    assert is_integer_counts(pd.DataFrame({"a": [0.0, float("nan")]})) is False
    assert is_integer_counts(pd.DataFrame({"a": [0.0, float("inf")]})) is False


def test_an_all_missing_matrix_has_an_unknown_scale_not_a_guessed_one():
    frame = pd.DataFrame({"a": [float("nan")], "b": [float("nan")]})
    assert detect_scale(frame) == "unknown"


def test_a_counts_matrix_with_nothing_testable_is_refused_not_reported_as_no_change():
    assigned = assignment(n_case=8, n_control=8)
    frame = pd.DataFrame(
        {sample: [0] * 12 for sample in assigned.samples}, index=[f"G{i}" for i in range(12)]
    )
    matrix = matrix_from_frame(frame, dataset_id=ACCESSION, source="all-zero counts (test fixture)")
    with pytest.raises(StatisticsRefused) as caught:
        de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    assert "there is nothing to test" in caught.value.reasons[0]


# --------------------------------------------------------------------------- the contrast order is fixed


def test_a_positive_effect_always_means_higher_in_the_case_group():
    matrix, assigned = split(signal_genes=["APOE"], signal_log2=2.0)
    result = de_rank_test(matrix, assigned, genes=["APOE"])
    apoe = next(gene for gene in result.genes if gene.symbol == "APOE")
    assert apoe.log2_fold_change is not None and apoe.log2_fold_change > 1.0
    assert apoe.case_median > apoe.control_median
    assert "(case) versus" in result.contrast
    assert "a positive effect means higher in the case group" in result.contrast


def test_a_label_with_a_quote_a_space_or_a_formula_character_cannot_flip_the_contrast():
    assigned = assignment(
        n_case=8, n_control=8, case_label='control" ~ 1 +', control_label="case; drop table"
    )
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        signal_genes=["APOE"],
        signal_log2=2.0,
    )
    result = de_rank_test(matrix, assigned, genes=["APOE"])
    apoe = next(gene for gene in result.genes if gene.symbol == "APOE")
    # The misleading labels are echoed, but the tokens and the sign still follow the confirmed roles.
    assert assigned.conditions == ["case"] * 8 + ["control"] * 8
    assert apoe.log2_fold_change > 1.0
    assert result.case_label == 'control" ~ 1 +'
    assert "(case) versus" in result.contrast


@pytest.mark.parametrize(
    "field, values",
    [
        ('sex"); import os', ["a", "b"] * 8),
        ("batch ~ condition", ["x'", 'y"'] * 8),
        ("1st batch", ["0", "1"] * 8),
        ("C(condition)", ["l0", "l1"] * 8),
    ],
)
def test_no_metadata_name_or_value_reaches_the_design_formula(field, values):
    """Condition is recoded to case/control and every covariate to `cov_<safe>` with `l<n>` levels."""
    assigned = assignment(n_case=8, n_control=8, covariates={field: values})
    design, used, skipped = _design_frame(assigned)
    assert list(design["condition"]) == ["case"] * 8 + ["control"] * 8
    for column in design.columns:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", column), column
    for column in used:
        assert set(design[column]) <= {"l0", "l1", "l2", "l3", "l4"}
    formula = "~" + " + ".join(["condition", *used])
    assert re.fullmatch(r"~[a-z0-9_ +]+", formula), formula
    assert all(isinstance(reason, str) for reason in skipped)


def test_a_covariate_with_one_value_or_one_value_per_sample_is_skipped_not_modelled():
    assigned = assignment(
        n_case=8,
        n_control=8,
        covariates={"constant": ["same"] * 16, "age": [str(60 + i) for i in range(16)]},
    )
    _, used, skipped = _design_frame(assigned)
    assert used == []
    assert any("one value for every sample" in reason for reason in skipped)
    assert any("continuous or an identifier" in reason for reason in skipped)


def test_a_covariate_that_is_missing_on_one_sample_is_never_imputed():
    values = ["F", "M"] * 8
    values[3] = ""
    assigned = assignment(n_case=8, n_control=8, covariates={"sex": values})
    _, used, skipped = _design_frame(assigned)
    assert used == []
    assert any("not reported for every sample (never imputed)" in reason for reason in skipped)


def test_a_covariate_confounded_with_the_groups_is_skipped_so_the_design_still_fits():
    confounded = ["batch_a"] * 8 + ["batch_b"] * 8
    assigned = assignment(n_case=8, n_control=8, covariates={"batch": confounded})
    _, used, skipped = _design_frame(assigned)
    assert used == []
    assert any("sits in only one group" in reason for reason in skipped)


def test_direction_is_none_unless_the_change_is_significant_and_signed():
    assert direction_of(2.0, 0.01) == "up"
    assert direction_of(-2.0, 0.01) == "down"
    assert direction_of(2.0, 0.5) == "none"
    assert direction_of(2.0, None) == "none"
    assert direction_of(None, 0.01) == "none"
    assert direction_of(0.0, 0.001) == "none"


# --------------------------------------------------------------------------- genomic inflation


def test_inflated_p_values_are_flagged_with_their_lambda():
    assigned = assignment(n_case=8, n_control=8)
    matrix = linear_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        all_genes_up_in_cases=2.0,
    )
    result = de_rank_test(matrix, assigned, genes=["APOE"])
    assert result.lambda_inflation is not None and result.lambda_inflation > LAMBDA_FLAG
    assert result.lambda_flagged is True
    assert any("genomic inflation lambda" in warning for warning in result.warnings)
    assert any("unmodelled batch" in warning for warning in result.warnings)


def test_lambda_is_not_computed_from_a_handful_of_genes():
    assert genomic_inflation([0.5] * (MIN_GENES_FOR_LAMBDA - 1)) is None
    assert genomic_inflation([]) is None
    assert genomic_inflation([0.5] * MIN_GENES_FOR_LAMBDA) == pytest.approx(1.0, abs=1e-9)


def test_lambda_ignores_impossible_p_values_rather_than_averaging_them_in():
    assert genomic_inflation([0.0, 1.5, -1.0, None] * 40) is None  # nothing usable is left
    mixed = [0.5] * MIN_GENES_FOR_LAMBDA + [0.0, 2.0, float("nan"), None]
    assert genomic_inflation(mixed) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- outliers are flagged, not dropped


def test_an_outlier_sample_is_flagged_and_kept():
    assigned = assignment(n_case=8, n_control=8)
    matrix = counts_matrix(
        assigned.samples, sexes=sex_map_for(assigned.samples), library_scale={case_gsm(0): 10.0}
    )
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert case_gsm(0) in report.outliers
    assert [row.sample for row in report.samples] == assigned.samples  # nothing was removed
    assert report.n_case == 8 and report.n_control == 8
    flagged = next(row for row in report.samples if row.sample == case_gsm(0))
    assert any("library size" in flag for flag in flagged.flags)
    assert any("were KEPT in the analysis" in warning for warning in report.warnings)
    assert any("Nothing is dropped silently" in warning for warning in report.warnings)


def test_a_test_run_after_qc_still_uses_the_flagged_sample():
    assigned = assignment(n_case=8, n_control=8)
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        library_scale={case_gsm(0): 10.0},
        signal_genes=["APOE"],
        signal_log2=2.0,
        case_samples=assigned.case_samples,
    )
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    result = de_rank_test(matrix, assigned, genes=["APOE"], qc=report)
    assert result.outliers_flagged == report.outliers
    assert case_gsm(0) in result.outliers_flagged
    assert result.n_case == 8 and result.n_control == 8
    # The rank test saw all eight cases: the statistic is the full-sample one.
    assert result.genes[0].statistic == pytest.approx(64.0)


def test_a_group_below_six_is_called_exploratory_and_underpowered():
    assigned = assignment(n_case=4, n_control=8)
    matrix = counts_matrix(assigned.samples, sexes=sex_map_for(assigned.samples))
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert any("exploratory and underpowered" in warning for warning in report.warnings)
    assert any("absence of a difference means nothing" in warning for warning in report.warnings)


# --------------------------------------------------------------------------- batch correction is display only


def test_batch_centring_says_it_is_display_only_and_carries_no_matrix():
    assigned = assignment(n_case=8, n_control=8)
    matrix = counts_matrix(assigned.samples, sexes=sex_map_for(assigned.samples))
    batches = ["b1", "b2"] * 8
    centred, display = batch_centred_for_display(matrix, assigned.samples, batches, "batch")
    assert isinstance(display, BatchDisplay)
    assert display.display_only is True
    assert "never feeds a test" in display.note
    assert display.levels == {"b1": 8, "b2": 8}
    # The frame really is changed, so a test fed with it would give different numbers.
    raw = np.log2(matrix.frame.loc[:, assigned.samples].div(
        matrix.frame.loc[:, assigned.samples].sum(axis=0), axis=1) * 1e6 + 1.0)
    assert not np.allclose(centred.to_numpy(), raw.to_numpy())
    assert "frame" not in BatchDisplay.model_fields
    assert set(BatchDisplay.model_fields) == {
        "field", "levels", "pc1_variance_before", "pc1_variance_after", "display_only", "note"
    }


def test_the_rank_test_numbers_come_from_the_raw_matrix_not_a_batch_corrected_one():
    """Recomputed independently with scipy on the raw CPM values: nothing was centred on the way in."""
    assigned = assignment(n_case=8, n_control=8, covariates={"batch": ["b1"] * 8 + ["b2"] * 8})
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        signal_genes=["APOE"],
        signal_log2=1.0,
    )
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE, batch_field="batch")
    assert report.batch_display is not None and report.batch_display.display_only is True

    result = de_rank_test(matrix, assigned, genes=["APOE"], qc=report)
    apoe = next(gene for gene in result.genes if gene.symbol == "APOE")

    frame = matrix.frame.loc[:, assigned.samples].astype(float)
    cpm = frame.div(frame.sum(axis=0), axis=1) * 1e6
    expected = sp_stats.mannwhitneyu(
        cpm.loc["APOE", assigned.case_samples].to_numpy(),
        cpm.loc["APOE", assigned.control_samples].to_numpy(),
        alternative="two-sided",
    )
    assert apoe.p_value == pytest.approx(float(expected.pvalue))
    assert apoe.statistic == pytest.approx(float(expected.statistic))


def test_a_batch_display_never_changes_a_test_result():
    assigned = assignment(n_case=8, n_control=8, covariates={"batch": ["b1", "b2"] * 8})
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        signal_genes=["APOE"],
        signal_log2=1.0,
    )
    with_display = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE, batch_field="batch")
    without = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert with_display.batch_display is not None and without.batch_display is None
    first = de_rank_test(matrix, assigned, genes=["APOE"], qc=with_display)
    second = de_rank_test(matrix, assigned, genes=["APOE"], qc=without)
    assert [gene.p_value for gene in first.genes] == [gene.p_value for gene in second.genes]
    assert first.lambda_inflation == second.lambda_inflation


def test_no_statistical_function_can_reach_the_batch_centring_helper():
    """This test fails if anyone ever wires the display-only matrix into a test."""
    names: set[str] = set()

    def walk(code: Any) -> None:
        names.update(code.co_names)
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                walk(const)

    for function in (
        stats_module.de_rnaseq_counts,
        stats_module.de_rank_test,
        stats_module.correlate,
        stats_module._rank_alongside,
        stats_module._mann_whitney_table,
        stats_module.combine_results,
    ):
        walk(function.__code__)
    assert "batch_centred_for_display" not in names
    assert "_pc1_variance" not in names


def test_a_batch_field_that_is_not_a_confirmed_covariate_produces_no_display():
    assigned = assignment(n_case=8, n_control=8, covariates={"sex": ["F", "M"] * 8})
    matrix = counts_matrix(assigned.samples, sexes=sex_map_for(assigned.samples))
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE, batch_field="scan_date")
    assert report.batch_display is None


# --------------------------------------------------------------------------- sex labels: reported, never fixed


def test_a_reported_sex_the_markers_disagree_with_is_reported_and_left_alone():
    matrix, assigned = sexed_split(biological={case_gsm(0): "male"})
    before = list(assigned.covariates["sex"])
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)

    mismatch = next(check for check in report.sex_checks if check.sample == case_gsm(0))
    assert mismatch.reported == "female"  # what the metadata said
    assert mismatch.inferred == "male"  # what XIST and the Y genes say
    assert mismatch.agrees is False
    assert any(case_gsm(0) in entry for entry in report.sex_mismatches)
    assert any("Reported labels are never corrected here" in w for w in report.warnings)
    # Nothing was rewritten: the confirmed covariate still holds the human-supplied label.
    assert assigned.covariates["sex"] == before
    assert before[0] == "F"


def test_samples_whose_markers_agree_are_not_reported_as_mismatches():
    matrix, assigned = sexed_split()
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert report.sex_mismatches == []
    assert {check.inferred for check in report.sex_checks} == {"female", "male"}
    assert all(check.agrees is True for check in report.sex_checks)


def test_markers_too_low_to_call_say_uncertain_rather_than_guessing():
    assigned = assignment(n_case=8, n_control=8, covariates={"sex": ["F", "M"] * 8})
    frame = expression_frame(assigned.samples, sexes=sex_map_for(assigned.samples))
    frame.loc[list(SEX_GENES)] = 0
    matrix = matrix_from_frame(frame, dataset_id=ACCESSION, source="counts (test fixture)")
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert {check.inferred for check in report.sex_checks} == {"uncertain"}
    assert all(check.agrees is None for check in report.sex_checks)
    assert report.sex_mismatches == []


def test_a_matrix_without_xist_or_y_rows_makes_no_sex_claim_at_all():
    assigned = assignment(n_case=8, n_control=8, covariates={"sex": ["F", "M"] * 8})
    rows = [*FILLER_GENES, *MARKER_GENES, *NAMED_GENES]
    frame = expression_frame(assigned.samples, sexes=sex_map_for(assigned.samples), rows=rows)
    matrix = matrix_from_frame(frame, dataset_id=ACCESSION, source="counts (test fixture)")
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert report.sex_checks == []
    assert report.sex_mismatches == []


def test_an_unreported_sex_is_never_filled_in_from_the_markers():
    matrix, assigned = sexed_split(reported={case_gsm(0): ""})
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    check = next(entry for entry in report.sex_checks if entry.sample == case_gsm(0))
    assert check.reported == "unknown"
    assert check.inferred == "female"
    assert check.agrees is None  # no claim either way
    assert report.sex_mismatches == []


# --------------------------------------------------------------------------- brain results and composition


def test_a_brain_result_carries_the_four_marker_ratios_and_the_composition_wording():
    matrix, assigned = split()
    report = run_qc(matrix, assigned, tissue_text=BRAIN_TITLE)
    assert report.brain_tissue is True
    assert report.markers_available is True
    assert [marker.symbol for marker in report.markers] == list(BRAIN_MARKERS)
    assert report.composition_note == COMPOSITION_NOTE
    assert "may reflect cell composition" in report.composition_note
    for marker in report.markers:
        assert marker.cell_type
        assert marker.log2_ratio is not None
        assert marker.case_share is not None and marker.control_share is not None


def test_a_marker_that_really_moved_is_reported_with_its_ratio():
    assigned = assignment(n_case=8, n_control=8)
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        marker_log2_shift={"RBFOX3": -1.0},
    )
    report = run_qc(matrix, assigned, tissue_text="entorhinal cortex")
    neurons = next(marker for marker in report.markers if marker.symbol == "RBFOX3")
    assert neurons.log2_ratio == pytest.approx(-1.0, abs=0.2)
    assert neurons.case_median < neurons.control_median


def test_a_brain_dataset_with_no_marker_rows_still_states_the_caveat():
    assigned = assignment(n_case=8, n_control=8)
    rows = [*FILLER_GENES, *SEX_GENES, *NAMED_GENES]
    frame = expression_frame(assigned.samples, sexes=sex_map_for(assigned.samples), rows=rows)
    matrix = matrix_from_frame(frame, dataset_id=ACCESSION, source="counts (test fixture)")
    report = run_qc(matrix, assigned, tissue_text="substantia nigra")
    assert report.brain_tissue is True
    assert report.markers == [] and report.markers_available is False
    assert any("may reflect cell composition" in warning for warning in report.warnings)
    assert any("are not in this matrix" in warning for warning in report.warnings)


def test_a_non_brain_dataset_makes_no_composition_claim():
    matrix, assigned = split()
    report = run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE)
    assert report.brain_tissue is False
    assert report.composition_note == ""


@pytest.mark.parametrize(
    "text", ["hippocampus", "Brain - Cortex", "substantia nigra", "spinal cord", "prefrontal", "CNS tissue"]
)
def test_every_brain_wording_we_expect_is_recognised(text):
    assert stats_module.is_brain_tissue(text) is True


@pytest.mark.parametrize("text", ["whole blood", "liver", "", "fibroblast"])
def test_non_brain_tissue_text_is_not_treated_as_brain(text):
    assert stats_module.is_brain_tissue(text) is False


# --------------------------------------------------------------------------- not_measured, never "not expressed"


def test_a_gene_with_no_row_is_not_measured_and_never_called_unexpressed():
    matrix, assigned = split()
    result = de_rank_test(matrix, assigned, genes=["APOE", "NOTAGENE"])
    missing = next(gene for gene in result.genes if gene.symbol == "NOTAGENE")
    assert missing.measured is False
    assert missing.flags == ["not_measured in this dataset"]
    assert missing.p_value is None and missing.fdr is None and missing.log2_fold_change is None
    assert NOT_MEASURED_NOTE in result.notes
    assert "never evidence that the gene is unexpressed or unchanged" in NOT_MEASURED_NOTE
    text = serialise(result)
    assert "not expressed" not in text
    assert "no effect" not in text


def test_every_computed_result_states_its_tier_and_what_it_was_derived_from():
    matrix, assigned = split()
    for result in (run_qc(matrix, assigned, tissue_text=PLAIN_TISSUE), de_rank_test(matrix, assigned)):
        assert result.evidence_tier == "computational_prediction"
        assert result.derived_from == "database"
        assert result.source_datasets == [ACCESSION]
        assert result.tier_note == TIER_NOTE
        assert "never present it as an established fact" in result.tier_note


def test_a_correlation_on_a_gene_the_dataset_lacks_is_refused_as_not_measured():
    matrix, assigned = split()
    with pytest.raises(StatisticsRefused) as caught:
        correlate(matrix, assigned, gene_a="NOTAGENE", gene_b="APOE")
    assert "NOTAGENE is not in this dataset (not_measured)" in caught.value.reasons[0]
    assert caught.value.what_to_do == NOT_MEASURED_NOTE


# --------------------------------------------------------------------------- correlation guards


def test_a_correlation_needs_at_least_eight_usable_samples():
    assigned = assignment(n_case=3, n_control=3)
    matrix = counts_matrix(assigned.samples, sexes=sex_map_for(assigned.samples))
    with pytest.raises(StatisticsRefused) as caught:
        correlate(matrix, assigned, gene_a="APOE", gene_b="MAPT")
    assert "only 6 sample(s) have both values" in caught.value.reasons[0]
    assert "A correlation on a handful of samples is noise" in caught.value.what_to_do


def test_a_field_the_human_never_confirmed_cannot_be_correlated():
    matrix, assigned = split(covariates={"age": [str(60 + i) for i in range(16)]})
    with pytest.raises(StatisticsRefused) as caught:
        correlate(matrix, assigned, gene_a="APOE", sample_field="pmi")
    assert "'pmi' is not a covariate of the confirmed split" in caught.value.reasons[0]
    assert "have the split confirmed again" in caught.value.what_to_do


def test_a_non_numeric_covariate_is_refused_rather_than_coerced():
    matrix, assigned = split(covariates={"sex": ["F", "M"] * 8})
    with pytest.raises(StatisticsRefused) as caught:
        correlate(matrix, assigned, gene_a="APOE", sample_field="sex")
    assert "holds no numeric values" in caught.value.reasons[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gene_a": "APOE", "gene_b": "MAPT", "sample_field": "age"},
        {"gene_a": "APOE"},
    ],
)
def test_a_correlation_needs_exactly_one_right_hand_side(kwargs):
    matrix, assigned = split(covariates={"age": [str(60 + i) for i in range(16)]})
    with pytest.raises(ValueError, match="either gene_b or sample_field"):
        correlate(matrix, assigned, **kwargs)


def test_a_correlation_states_it_adjusts_for_nothing_and_is_not_a_mechanism():
    matrix, assigned = split(covariates={"age": [str(60 + i) for i in range(16)]})
    result = correlate(matrix, assigned, gene_a="APOE", sample_field="age")
    assert result.n == 16
    assert result.method == "spearman"
    assert "not a causal or mechanistic claim" in result.note
    assert "pooled" in result.group_scope
    assert result.evidence_tier == "computational_prediction"


def test_an_unknown_correlation_method_is_rejected():
    matrix, assigned = split()
    with pytest.raises(ValueError, match="spearman"):
        correlate(matrix, assigned, gene_a="APOE", gene_b="MAPT", method="kendall")


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 2.0])
def test_an_alpha_outside_zero_to_one_is_rejected_by_the_functions(alpha):
    matrix, assigned = split()
    with pytest.raises(ValueError, match="alpha"):
        de_rank_test(matrix, assigned, alpha=alpha)
    with pytest.raises(ValueError, match="alpha"):
        de_rnaseq_counts(matrix, assigned, alpha=alpha)
