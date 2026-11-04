"""QC flags (contract 15.5 "QC", 15.7 thresholds).

Attacks: thresholds that ignore Settings; a scaled (normal-consistent) MAD where the scverse default is
unscaled; the mito rule applied as OR instead of "above both 3 MADs AND 8%"; cells dropped instead of
flagged; counts in/kept that do not add up; no-mito-genes files flagged on a fraction that is always 0.
"""
from __future__ import annotations

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy.stats import median_abs_deviation

from bioagents.config import Settings
from bioagents.singlecell import qc_report
from bioagents.singlecell.qc import QC_PASS_COLUMN, mad_bounds
from tests.singlecell.helpers import donors_of, write_h5ad


def qc_adata(*, pct_mt, log_counts=None, log_genes=None, donors=None, n_mito: int = 2) -> anndata.AnnData:
    """An AnnData carrying only the obs QC metrics qc_report reads."""
    n = len(pct_mt)
    log_counts = np.full(n, 7.0) if log_counts is None else np.asarray(log_counts, dtype=float)
    log_genes = np.full(n, 6.0) if log_genes is None else np.asarray(log_genes, dtype=float)
    obs = pd.DataFrame(
        {
            "donor_id": donors if donors is not None else [f"D{i % 3}" for i in range(n)],
            "total_counts": np.expm1(log_counts),
            "n_genes_by_counts": np.expm1(log_genes),
            "pct_counts_mt": np.asarray(pct_mt, dtype=float),
            "log1p_total_counts": log_counts,
            "log1p_n_genes_by_counts": log_genes,
        },
        index=[f"c{i}" for i in range(n)],
    )
    adata = anndata.AnnData(obs=obs)
    adata.uns["singlecell"] = {"n_mito_genes": n_mito}
    return adata


def flagged(adata) -> list[str]:
    return [name for name, ok in zip(adata.obs_names, adata.obs[QC_PASS_COLUMN]) if not ok]


# --------------------------------------------------------------------------- mitochondrial rule: AND, not OR


def test_above_8_percent_but_within_3_mads_is_not_flagged():
    pct = list(np.linspace(0.0, 20.0, 41))  # median 10, MAD 5: the 3-MAD bound is 25
    adata = qc_adata(pct_mt=pct)
    report = qc_report(adata, settings=Settings())
    assert report.thresholds["pct_counts_mt_mad_high"] == pytest.approx(25.0)
    assert flagged(adata) == []  # half the cells are above 8% and none is flagged
    assert report.n_cells_kept == 41


def test_above_3_mads_but_below_8_percent_is_not_flagged():
    pct = [0.9, 1.0, 1.1] * 10 + [5.0]  # median 1, MAD 0.1: 5% is 40 MADs out, but under 8%
    adata = qc_adata(pct_mt=pct)
    qc_report(adata, settings=Settings())
    assert flagged(adata) == []


def test_above_both_3_mads_and_8_percent_is_flagged():
    pct = [0.9, 1.0, 1.1] * 10 + [5.0, 20.0]
    adata = qc_adata(pct_mt=pct)
    report = qc_report(adata, settings=Settings())
    assert flagged(adata) == ["c31"]
    assert report.n_cells_kept == 31


def test_mito_thresholds_come_from_settings():
    pct = [0.9, 1.0, 1.1] * 10 + [20.0]
    adata = qc_adata(pct_mt=pct)
    report = qc_report(adata, settings=Settings(sc_mito_pct_max=30.0))
    assert flagged(adata) == []  # 20% is under the configured 30%
    assert report.thresholds["pct_counts_mt_max"] == 30.0

    adata2 = qc_adata(pct_mt=pct)
    report2 = qc_report(adata2, settings=Settings(sc_mito_nmads=500.0))
    assert flagged(adata2) == []  # 20% is within 500 MADs of 1%
    assert report2.thresholds["mito_nmads"] == 500.0


def test_no_mito_genes_means_the_mito_rule_is_not_applied_and_said_so():
    pct = [0.0] * 10 + [50.0]  # impossible without MT- genes; must not be used
    adata = qc_adata(pct_mt=pct, n_mito=0)
    report = qc_report(adata, settings=Settings())
    assert flagged(adata) == []
    assert any("MT-" in flag and "not applied" in flag for flag in report.flags)


# --------------------------------------------------------------------------- MAD rule on counts and genes


def test_count_and_gene_bounds_are_unscaled_mad_times_settings_nmads():
    rng = np.random.default_rng(0)
    log_counts = rng.normal(8.0, 0.4, 200)
    log_genes = rng.normal(7.0, 0.3, 200)
    settings = Settings(sc_qc_nmads=5.0)
    adata = qc_adata(pct_mt=np.zeros(200), log_counts=log_counts, log_genes=log_genes)
    report = qc_report(adata, settings=settings)
    med, mad = np.median(log_counts), median_abs_deviation(log_counts)  # scipy default scale=1.0 (unscaled)
    assert report.thresholds["log1p_total_counts_low"] == pytest.approx(med - 5 * mad)
    assert report.thresholds["log1p_total_counts_high"] == pytest.approx(med + 5 * mad)
    gmed, gmad = np.median(log_genes), median_abs_deviation(log_genes)
    assert report.thresholds["log1p_n_genes_low"] == pytest.approx(gmed - 5 * gmad)
    assert report.thresholds["log1p_n_genes_high"] == pytest.approx(gmed + 5 * gmad)
    assert report.thresholds["qc_nmads"] == 5.0


def test_outliers_on_counts_or_genes_are_flagged_and_nmads_is_respected():
    base = [7.0 + 0.1 * k for k in range(-10, 11)]  # 21 cells
    log_counts = base + [7.0, 12.0]  # c22: far high on counts
    log_genes = [6.0] * 21 + [1.0, 6.0]  # c21: far low on genes
    adata = qc_adata(pct_mt=np.zeros(23), log_counts=log_counts, log_genes=log_genes)
    qc_report(adata, settings=Settings())
    assert flagged(adata) == ["c21", "c22"]

    lo, hi = mad_bounds(np.asarray(log_counts), 100.0)
    assert lo < 12.0 < hi
    adata2 = qc_adata(pct_mt=np.zeros(23), log_counts=log_counts, log_genes=[6.0] * 23)
    qc_report(adata2, settings=Settings(sc_qc_nmads=100.0))
    assert flagged(adata2) == []


def test_mad_bounds_ignore_non_finite_values_and_handle_empty():
    lo, hi = mad_bounds(np.array([1.0, 2.0, 3.0, np.nan, np.inf]), 1.0)
    assert (lo, hi) == (pytest.approx(1.0), pytest.approx(3.0))
    lo, hi = mad_bounds(np.array([]), 3.0)
    assert np.isnan(lo) and np.isnan(hi)


# --------------------------------------------------------------------------- nothing silently dropped


def test_qc_flags_but_never_drops_and_counts_add_up():
    pct = [0.9, 1.0, 1.1] * 10 + [20.0, 25.0]
    donors = [f"D{i % 4}" for i in range(32)]
    adata = qc_adata(pct_mt=pct, donors=donors)
    report = qc_report(adata, settings=Settings())
    assert adata.n_obs == 32
    assert report.n_cells_in == 32
    assert report.n_cells_kept == int(adata.obs[QC_PASS_COLUMN].sum()) == 30
    assert sum(row["n_cells_in"] for row in report.per_donor.values()) == 32
    assert sum(row["n_kept"] for row in report.per_donor.values()) == 30
    assert sum(row["n_flagged"] for row in report.per_donor.values()) == 2
    assert "2 of 32 cells flagged" in report.flags[0]


def test_a_donor_with_every_cell_flagged_is_named():
    pct = [1.0, 1.1, 0.9] * 10 + [40.0, 45.0]
    donors = ["D1", "D2", "D3"] * 10 + ["BAD", "BAD"]
    adata = qc_adata(pct_mt=pct, donors=donors)
    report = qc_report(adata, settings=Settings())
    assert report.per_donor["BAD"]["n_kept"] == 0
    assert any("BAD" in flag for flag in report.flags)


def test_empty_slice_does_not_crash_and_says_so():
    adata = qc_adata(pct_mt=[])
    report = qc_report(adata, settings=Settings())
    assert report.n_cells_in == 0 and report.n_cells_kept == 0
    assert report.per_donor == {}
    assert any("no cells" in flag for flag in report.flags)


def test_missing_qc_metrics_are_refused():
    adata = qc_adata(pct_mt=[1.0, 2.0])
    del adata.obs["pct_counts_mt"]
    with pytest.raises(ValueError):
        qc_report(adata, settings=Settings())


def test_qc_on_a_real_loaded_slice_flags_the_high_mito_cell(tmp_path):
    from bioagents.singlecell import load_slice
    from tests.singlecell.helpers import APOE_ENSEMBL, DEFAULT_GENES

    n = 40
    rng = np.random.default_rng(5)
    counts = rng.poisson(20, size=(n, len(DEFAULT_GENES))).astype(np.float32)
    counts[:, 8:] = rng.poisson(1, size=(n, 2))  # MT genes: ~1/8 of... small fraction
    counts[-1, 8:] = 400  # one cell dominated by mitochondrial reads
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 20, "D2": 20}), counts=counts)
    sliced = load_slice(path, genes=[APOE_ENSEMBL], cell_types=None, max_cells=1000, seed=0)
    report = qc_report(sliced, settings=Settings())
    assert sliced.n_obs == n
    assert bool(sliced.obs[QC_PASS_COLUMN].iloc[-1]) is False
    assert report.n_cells_in == n and report.n_cells_kept <= n - 1
