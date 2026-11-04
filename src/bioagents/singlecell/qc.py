"""Cell QC flags following the scverse best-practice defaults (contract 15.5).

Source: https://www.sc-best-practices.org/preprocessing-visualization/quality-control/ (research 02, verified):
outliers are cells more than N median absolute deviations (MAD, unscaled, as in `scipy.stats.median_abs_deviation`
with its default scale) from the median of log1p total counts or log1p genes detected. For mitochondrial
fraction the contract asks for "above both 3 MADs and 8%" (scverse's own example uses "either"); the contract's
stricter-to-flag reading is the one implemented. All thresholds come from `Settings`.

Nothing is dropped here. Cells are flagged in `obs["qc_pass"]`, and the report gives the counts in and kept,
overall and per donor, so any later exclusion is visible.
"""
from __future__ import annotations

import logging

import anndata
import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.stats import median_abs_deviation

from bioagents.config import Settings
from bioagents.singlecell.load import QC_COLUMNS

logger = logging.getLogger(__name__)

QC_PASS_COLUMN = "qc_pass"


class QCReport(BaseModel):
    """Cells in and kept, the thresholds used, a per-donor table and plain-language flags."""

    n_cells_in: int
    n_cells_kept: int
    per_donor: dict[str, dict[str, float]]
    thresholds: dict[str, float]
    flags: list[str]


def mad_bounds(values: np.ndarray, nmads: float) -> tuple[float, float]:
    """(median - nmads*MAD, median + nmads*MAD) of the finite values; (nan, nan) when there are none."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    median = float(np.median(finite))
    mad = float(median_abs_deviation(finite))
    return median - nmads * mad, median + nmads * mad


def _outside(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """True where a value is outside [low, high]; nothing is flagged when the bounds are undefined."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return np.zeros(values.shape, dtype=bool)
    return (values < low) | (values > high)


def _per_donor(obs: pd.DataFrame, flagged: np.ndarray) -> dict[str, dict[str, float]]:
    """Per donor: cells in, flagged, kept, fraction flagged and median QC metrics."""
    table: dict[str, dict[str, float]] = {}
    donors = obs["donor_id"].astype(str).to_numpy()
    for donor in sorted(set(donors)):
        rows = donors == donor
        n_in = int(rows.sum())
        n_flagged = int(flagged[rows].sum())
        table[donor] = {
            "n_cells_in": float(n_in),
            "n_flagged": float(n_flagged),
            "n_kept": float(n_in - n_flagged),
            "frac_flagged": n_flagged / n_in if n_in else 0.0,
            "median_total_counts": float(np.median(obs["total_counts"].to_numpy()[rows])),
            "median_n_genes": float(np.median(obs["n_genes_by_counts"].to_numpy()[rows])),
            "median_pct_counts_mt": float(np.median(obs["pct_counts_mt"].to_numpy()[rows])),
        }
    return table


def qc_report(adata: anndata.AnnData, *, settings: Settings) -> QCReport:
    """Flag outlier cells (scverse MAD rules), store `obs['qc_pass']`, and report counts overall and per donor."""
    missing = [c for c in (*QC_COLUMNS, "donor_id") if c not in adata.obs.columns]
    if missing:
        raise ValueError(f"QC metrics missing from obs: {', '.join(missing)} (load the data with load_slice)")
    obs = adata.obs
    log_counts = obs["log1p_total_counts"].to_numpy(dtype=float)
    log_genes = obs["log1p_n_genes_by_counts"].to_numpy(dtype=float)
    pct_mt = obs["pct_counts_mt"].to_numpy(dtype=float)
    c_low, c_high = mad_bounds(log_counts, settings.sc_qc_nmads)
    g_low, g_high = mad_bounds(log_genes, settings.sc_qc_nmads)
    _, mt_high = mad_bounds(pct_mt, settings.sc_mito_nmads)
    count_flag = _outside(log_counts, c_low, c_high)
    gene_flag = _outside(log_genes, g_low, g_high)
    n_mito_genes = int(adata.uns.get("singlecell", {}).get("n_mito_genes", 0))
    mito_flag = (pct_mt > mt_high) & (pct_mt > settings.sc_mito_pct_max) if n_mito_genes else np.zeros_like(count_flag)
    flagged = count_flag | gene_flag | mito_flag
    adata.obs[QC_PASS_COLUMN] = ~flagged
    n_in = int(adata.n_obs)
    n_kept = int((~flagged).sum())
    flags = [
        f"{n_in - n_kept} of {n_in} cells flagged ({int(count_flag.sum())} on log total counts, "
        f"{int(gene_flag.sum())} on log genes detected, {int(mito_flag.sum())} on mitochondrial fraction). "
        "Flagged cells are excluded from later summaries and counted there; none are deleted."
    ]
    if not n_mito_genes:
        flags.append("No MT- genes were found in this file, so the mitochondrial-fraction rule was not applied.")
    if n_in == 0:
        flags.append("The slice holds no cells, so no threshold could be computed.")
    per_donor = _per_donor(obs, flagged) if n_in else {}
    fully_flagged = [d for d, row in per_donor.items() if row["n_cells_in"] and row["n_kept"] == 0]
    if fully_flagged:
        flags.append(f"{len(fully_flagged)} donor(s) have every cell flagged: {', '.join(fully_flagged[:10])}")
    thresholds = {
        "qc_nmads": float(settings.sc_qc_nmads),
        "log1p_total_counts_low": c_low,
        "log1p_total_counts_high": c_high,
        "log1p_n_genes_low": g_low,
        "log1p_n_genes_high": g_high,
        "mito_nmads": float(settings.sc_mito_nmads),
        "pct_counts_mt_mad_high": mt_high,
        "pct_counts_mt_max": float(settings.sc_mito_pct_max),
    }
    logger.info("QC: %d of %d cells kept", n_kept, n_in)
    return QCReport(n_cells_in=n_in, n_cells_kept=n_kept, per_donor=per_donor, thresholds=thresholds, flags=flags)
