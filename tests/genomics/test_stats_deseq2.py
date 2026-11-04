"""The PyDESeq2 Wald path of agent 5 (contract 13.2), run for real on a tiny synthetic counts matrix.

The library is exercised rather than mocked here for one reason: the contract fixes the contrast order
(`["condition", "case", "control"]`), and only a real fit proves that a positive log2 fold change really
means "higher in the case group" after the labels, the covariates and the recoded tokens have been through
the design formula. Everything else about this path - the refusals, the floors, the non-integer guard - is
tested without PyDESeq2 in test_stats_guards.py.

The matrices are 135 rows by 16 or 40 columns, so a fit takes a second or two.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.stats import (
    MIN_GENE_TOTAL_COUNT,
    RANK_ALONGSIDE_FROM,
    TIER_NOTE,
    StatisticsRefused,
    de_rnaseq_counts,
    matrix_from_frame,
)
from tests.genomics.stats_fixtures import (
    ACCESSION,
    assignment,
    counts_matrix,
    expression_frame,
    sex_map_for,
)


def signal_split(n_case: int = 8, n_control: int = 8, **labels):
    """A confirmed-shaped split whose APOE row is four times higher in the case group."""
    assigned = assignment(n_case=n_case, n_control=n_control, **labels)
    matrix = counts_matrix(
        assigned.samples,
        sexes=sex_map_for(assigned.samples),
        case_samples=assigned.case_samples,
        signal_genes=["APOE"],
        signal_log2=2.0,
    )
    return matrix, assigned


def test_a_positive_log2_fold_change_means_higher_in_the_case_group():
    matrix, assigned = signal_split()
    result = de_rnaseq_counts(matrix, assigned, genes=["APOE", "MAPT"])
    assert result.method == "pydeseq2_wald"
    apoe = next(gene for gene in result.genes if gene.symbol == "APOE")
    assert apoe.log2_fold_change is not None and apoe.log2_fold_change > 1.5
    assert apoe.fdr is not None and apoe.fdr < 0.05 and apoe.significant is True
    assert apoe.case_median > apoe.control_median
    assert "a positive log2 fold change means higher in the case group" in result.contrast
    assert result.genes_tested >= 100
    assert TIER_NOTE in result.notes


def test_a_misleading_group_label_cannot_invert_the_fitted_contrast():
    """The case group is labelled "control" on purpose: the roles come from the split, not from the text."""
    matrix, assigned = signal_split(case_label='control" ~ 1 +', control_label="case; drop")
    result = de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    apoe = next(gene for gene in result.genes if gene.symbol == "APOE")
    assert apoe.log2_fold_change > 1.5  # still higher in the confirmed CASE group
    assert result.case_label == 'control" ~ 1 +'
    assert "(case) versus" in result.contrast


def test_a_nasty_covariate_is_modelled_as_a_token_or_skipped_with_a_reason():
    matrix, assigned = signal_split()
    assigned = assigned.model_copy(
        update={"covariates": {'batch"); import os': ["a'", 'b"'] * 8}}
    )
    result = de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    assert result.covariates_used == ["cov_batch_import_os"]
    assert result.covariates_skipped == []
    apoe = next(gene for gene in result.genes if gene.symbol == "APOE")
    assert apoe.log2_fold_change > 1.5


def test_a_low_count_gene_is_reported_as_not_tested_not_as_unchanged():
    assigned = assignment(n_case=8, n_control=8)
    frame = expression_frame(assigned.samples, sexes=sex_map_for(assigned.samples))
    frame.loc["MAPT"] = 0
    matrix = matrix_from_frame(frame, dataset_id=ACCESSION, source="counts (test fixture)")
    result = de_rnaseq_counts(matrix, assigned, genes=["MAPT"])
    mapt = next(gene for gene in result.genes if gene.symbol == "MAPT")
    assert mapt.measured is True  # the row exists; it was simply not testable
    assert mapt.flags == ["not tested: filtered as low-count"]
    assert mapt.fdr is None and mapt.p_value is None
    assert any(f"fewer than {MIN_GENE_TOTAL_COUNT} total reads" in note for note in result.notes)


def test_the_rank_test_is_not_run_beside_deseq2_below_twenty_per_group():
    matrix, assigned = signal_split(n_case=8, n_control=8)
    assert de_rnaseq_counts(matrix, assigned, genes=["APOE"]).rank_test is None


def test_the_rank_test_runs_beside_deseq2_from_twenty_per_group():
    """PMID 35292087: in large cohorts DESeq2 can report more false positives than a rank test."""
    matrix, assigned = signal_split(n_case=RANK_ALONGSIDE_FROM, n_control=RANK_ALONGSIDE_FROM)
    result = de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    assert result.rank_test is not None
    assert result.rank_test.method == "mann_whitney"
    assert result.rank_test.genes_tested >= 100
    assert "APOE" in result.rank_test.agreement
    assert "PMID 35292087" in result.rank_test.note
    assert "not to pick the smaller p-value" in result.rank_test.note


def test_a_fit_that_fails_is_a_refusal_not_a_half_result(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("singular design matrix")

    monkeypatch.setattr("pydeseq2.dds.DeseqDataSet", boom)
    matrix, assigned = signal_split()
    with pytest.raises(StatisticsRefused) as caught:
        de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    assert "DESeq2 could not fit this dataset" in caught.value.reasons[0]
    assert "RuntimeError" in caught.value.reasons[0]
    assert "de_rank_test" in caught.value.what_to_do


def test_genes_without_an_fdr_are_reported_as_withheld_not_as_not_different():
    matrix, assigned = signal_split()
    result = de_rnaseq_counts(matrix, assigned, genes=["APOE"])
    withheld = [gene for gene in result.top_genes if gene.fdr is None]
    for gene in withheld:
        assert gene.flags == ["no FDR: DESeq2 withheld it for this gene"]
        assert gene.significant is False
    assert any("Cook's-distance outlier counts are refitted" in note for note in result.notes)
