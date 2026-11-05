"""Load a bounded, labelled slice of one H5AD file (contract 15.5).

Facts checked on a real SEA-AD file (Endothelial MTG, 2026-11-03, CELLxGENE schema 7.1.0):

* `X` holds the authors' normalised values and `raw.X` the integer UMI counts; both are CSR and readable
  row-by-row in backed mode (`anndata.read_h5ad(path, backed="r")`), so a whole file is never in memory.
* The var index is the unversioned Ensembl gene id (`ENSG00000130203` for APOE) and `feature_name` holds the
  symbol; mitochondrial genes are named `MT-...`. Genes are looked up by Ensembl id only, never by symbol.
* obs carries `donor_id`, `cell_type` (the authors' labels), `disease` (CELLxGENE ontology labels, here
  "dementia" and "normal"), `is_primary_data`, `sex`, `tissue`, `assay`.

What this module guarantees:

* Primary cells (`is_primary_data == True`) are used whenever the file has any. A file with no primary cells
  at all (every per-cell-type SEA-AD file) may still be analysed ON ITS OWN (owner's decision, contract 15.9):
  its cells are then used, the slice is marked `primary_data: False` with `NON_PRIMARY_NOTE`, and any analysis
  that combines it with another dataset is refused (`combination_refusal`).
* Down-sampling to `max_cells` is proportional per donor (largest-remainder quotas) and seeded.
* Counts come from `raw.X` when present, else `X`, and are checked to be non-negative integers before use.
* Normalisation is computed here, on all genes of each cell (so library size is right), with scanpy's
  `normalize_total(target_sum=1e4)` then `log1p`, and labelled. Per-cell QC metrics are computed from the
  same full rows before the requested genes are cut out.
"""
from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

logger = logging.getLogger(__name__)

NON_PRIMARY_NOTE = "cells are a subset of a larger primary dataset; not combinable with other datasets"
PRIMARY_NOTE = "primary cells only (is_primary_data == True), so no cell is counted twice"

REQUIRED_OBS = ("donor_id", "cell_type", "disease", "is_primary_data")
OPTIONAL_OBS = ("sex", "tissue", "assay", "development_stage")
TARGET_SUM = 1e4
ROW_CHUNK = 4_000
MAX_GENES = 50
MITO_PREFIX = "MT-"
_ENSEMBL_GENE_RE = re.compile(r"^ENSG[0-9]{11}(\.[0-9]+)?$")

NORMALISATION_LABEL = (
    "log1p(normalize_total(target_sum=10000)): computed by this code with scanpy from the raw counts over all "
    "genes of each cell; not the authors' normalised values"
)
QC_COLUMNS = ("total_counts", "n_genes_by_counts", "pct_counts_mt", "log1p_total_counts", "log1p_n_genes_by_counts")


class LoadRefused(ValueError):
    """The file cannot be used as asked (no primary cells, unknown labels, missing fields, bad arguments)."""


class NotIntegerCounts(LoadRefused):
    """The count matrix holds non-integer or negative values, so it is not raw counts."""


def normalise_gene_ids(genes: Sequence[str]) -> list[str]:
    """Unversioned Ensembl gene ids, de-duplicated in order; raises LoadRefused on anything else."""
    if isinstance(genes, str):
        raise LoadRefused("genes must be a list of Ensembl gene ids, not one string")
    out: list[str] = []
    for gene in genes:
        if not isinstance(gene, str) or not _ENSEMBL_GENE_RE.fullmatch(gene.strip()):
            raise LoadRefused("genes must be Ensembl gene ids such as ENSG00000130203 (resolve symbols via HGNC)")
        unversioned = gene.strip().split(".", 1)[0]
        if unversioned not in out:
            out.append(unversioned)
    if len(out) > MAX_GENES:
        raise LoadRefused(f"at most {MAX_GENES} genes per slice")
    return out


def downsample_per_donor(donors: Sequence[str], max_cells: int, seed: int) -> np.ndarray:
    """Positions to keep: all when they fit, else each donor's share of `max_cells`, sampled with a seeded RNG."""
    labels = np.asarray([str(d) for d in donors], dtype=object)
    total = len(labels)
    if isinstance(max_cells, bool) or not isinstance(max_cells, int) or max_cells < 1:
        raise LoadRefused("max_cells must be a positive integer")
    if total <= max_cells:
        return np.arange(total)
    names, counts = np.unique(labels, return_counts=True)  # sorted names: a fixed order for the RNG
    exact = counts * (max_cells / total)
    quotas = np.floor(exact).astype(int)
    shortfall = max_cells - int(quotas.sum())
    # Largest remainder first; ties broken by donor order, so the allocation never depends on the RNG.
    order = sorted(range(len(names)), key=lambda i: (-(exact[i] - quotas[i]), i))
    for i in order[:shortfall]:
        quotas[i] += 1
    rng = np.random.default_rng(seed)
    kept: list[np.ndarray] = []
    for name, quota in zip(names, quotas, strict=True):
        positions = np.flatnonzero(labels == name)
        kept.append(rng.choice(positions, size=int(quota), replace=False))
    return np.sort(np.concatenate(kept))


def _column_as_str(obs: pd.DataFrame, column: str) -> np.ndarray:
    """An obs column as plain strings; missing values become ''."""
    values = obs[column]
    return np.asarray(["" if pd.isna(v) else str(v) for v in values], dtype=object)


def _check_obs(obs: pd.DataFrame) -> None:
    """Refuse a file that lacks the fields every downstream number depends on."""
    missing = [c for c in REQUIRED_OBS if c not in obs.columns]
    if missing:
        raise LoadRefused(f"Refused: the file has no obs field(s) {', '.join(missing)}")
    if not pd.api.types.is_bool_dtype(obs["is_primary_data"]):
        raise LoadRefused("Refused: is_primary_data is not a boolean field, so primary cells cannot be told apart")


def primary_cell_mask(obs: pd.DataFrame) -> tuple[np.ndarray, bool]:
    """Cells to use and whether they are primary: primary cells when the file has any, else every cell.

    Contract 15.9: a single dataset analysed on its own may use non-primary cells (the result then carries
    `primary_data: False`); primary cells are still preferred when a file holds both.
    """
    primary = obs["is_primary_data"].to_numpy(dtype=bool)
    if primary.any():
        return primary, True
    return np.ones(len(obs), dtype=bool), False


def primary_note(primary_data: bool) -> str:
    """The note every result carries about which cells were used."""
    return PRIMARY_NOTE if primary_data else NON_PRIMARY_NOTE


def combination_refusal(datasets: Sequence[tuple[str, bool]]) -> str | None:
    """Why an analysis combining these (dataset id, primary_data) pairs is refused; None when it may proceed.

    Contract 15.9: combining two or more datasets is refused unless every cell used is primary, because a
    non-primary cell is a copy of a cell published elsewhere and could be counted twice. Contract 17.1 adds one
    exception, checked only in `combine.py` (tool `compare_cell_types`): non-primary per-cell-type files of ONE
    approved collection with disjoint cell identifiers and one donor namespace. Handles never take that path.
    """
    distinct = {dataset_id for dataset_id, _ in datasets}
    if len(distinct) < 2:
        return None
    non_primary = sorted({dataset_id for dataset_id, primary in datasets if not primary})
    if non_primary:
        return (
            f"Refused: this analysis would combine {len(distinct)} datasets, and {len(non_primary)} of them "
            f"({_clip_list(non_primary, 4)}) hold no primary cells: their {NON_PRIMARY_NOTE}. A combined "
            "analysis needs every cell to be primary; the one exception is non-primary per-cell-type files of a "
            "single approved collection, combined by compare_cell_types after its own checks (contract 17.1)."
        )
    return None


def _clip_list(values: Sequence[str], limit: int = 15) -> str:
    """The first `limit` values, then a count of the rest."""
    shown = list(values)[:limit]
    rest = len(values) - len(shown)
    return ", ".join(shown) + (f" ... and {rest} more" if rest > 0 else "")


def select_rows(
    obs: pd.DataFrame, cell_types: Sequence[str] | None
) -> tuple[np.ndarray, dict[str, int], bool]:
    """Row positions of usable cells of the requested cell types that have a donor id, counts, and primary_data.

    Usable means primary when the file has primary cells, else every cell (contract 15.9, single dataset).
    """
    primary, primary_data = primary_cell_mask(obs)
    which = "primary cells" if primary_data else "cells"
    labels = _column_as_str(obs, "cell_type")
    mask = primary.copy()
    if cell_types is not None:
        wanted = list(dict.fromkeys(cell_types))
        present = set(labels[primary])
        unknown = [c for c in wanted if c not in present]
        if unknown:
            raise LoadRefused(
                f"Refused: cell type label(s) not in this dataset's {which}: {_clip_list(unknown, 5)}. "
                f"Labels present: {_clip_list(sorted(present))}"
            )
        mask &= np.isin(labels, wanted)
    donors = _column_as_str(obs, "donor_id")
    no_donor = mask & (donors == "")
    mask &= donors != ""
    counts = {
        "n_cells_in_file": int(len(obs)),
        "n_primary_cells": int(obs["is_primary_data"].to_numpy(dtype=bool).sum()),
        "n_cells_without_donor_excluded": int(no_donor.sum()),
        "n_cells_matching": int(mask.sum()),
    }
    if not mask.any():
        raise LoadRefused(f"Refused: no {which} with a donor id match the requested cell types")
    return np.flatnonzero(mask), counts, primary_data


def _gene_positions(var_index: pd.Index, genes: list[str]) -> tuple[list[int], list[str], list[str]]:
    """Column positions of the requested Ensembl ids, which were found, and which this file does not list."""
    lookup: dict[str, int] = {}
    for pos, value in enumerate(var_index):
        lookup.setdefault(str(value).split(".", 1)[0], pos)
    found = [g for g in genes if g in lookup]
    return [lookup[g] for g in found], found, [g for g in genes if g not in lookup]


def _mito_positions(var: pd.DataFrame) -> list[int]:
    """Columns of mitochondrial genes (symbol starts with MT-); empty when the file has no symbols."""
    if "feature_name" not in var.columns:
        return []
    names = var["feature_name"].astype(str).str.upper()
    return list(np.flatnonzero(names.str.startswith(MITO_PREFIX).to_numpy()))


def _assert_integer_counts(block: sp.csr_matrix) -> None:
    """Raise NotIntegerCounts unless every stored value is a non-negative whole number."""
    data = block.data
    if data.size and (np.any(data < 0) or np.any(data != np.round(data)) or not np.all(np.isfinite(data))):
        raise NotIntegerCounts(
            "Refused: the count matrix holds non-integer or negative values, so it is not raw counts"
        )


def _normalise_block(block: sp.csr_matrix) -> sp.csr_matrix:
    """normalize_total(target_sum=1e4) then log1p over all genes of these cells (scanpy, computed here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # anndata's index-type notices and scanpy's zero-count notice
        chunk = anndata.AnnData(X=block.astype(np.float32))
        sc.pp.normalize_total(chunk, target_sum=TARGET_SUM)
        sc.pp.log1p(chunk)
    return sp.csr_matrix(chunk.X)


def count_source(adata: anndata.AnnData) -> tuple[Any, pd.DataFrame, str, pd.DataFrame]:
    """(count matrix, its var, its name, a var frame with symbols aligned to it): raw.X when present, else X."""
    if adata.raw is not None:
        source, source_var, label = adata.raw.X, adata.raw.var, "raw.X"
    else:
        source, source_var, label = adata.X, adata.var, "X"
    if "feature_name" in source_var.columns or "feature_name" not in adata.var.columns:
        symbols_var = source_var
    else:
        # raw.var has no symbols: take them from var by gene id, never by position, because raw.var can list
        # the genes in another order or hold genes var does not (those get no symbol, so are not MT-).
        symbols_var = pd.DataFrame(
            {"feature_name": adata.var["feature_name"].reindex(source_var.index).astype(str).to_numpy()},
            index=source_var.index,
        )
    return source, source_var, label, symbols_var


def _read_rows(
    source: Any, rows: np.ndarray, gene_pos: list[int], mito_pos: list[int]
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, np.ndarray]]:
    """Counts and normalised values of the requested genes, plus per-cell QC metrics, read chunk by chunk."""
    counts_parts: list[sp.csr_matrix] = []
    norm_parts: list[sp.csr_matrix] = []
    totals: list[np.ndarray] = []
    n_genes: list[np.ndarray] = []
    mito: list[np.ndarray] = []
    for start in range(0, len(rows), ROW_CHUNK):
        block = sp.csr_matrix(source[rows[start : start + ROW_CHUNK]])
        _assert_integer_counts(block)
        totals.append(np.asarray(block.sum(axis=1)).ravel())
        n_genes.append(block.getnnz(axis=1))
        mito.append(np.asarray(block[:, mito_pos].sum(axis=1)).ravel() if mito_pos else np.zeros(block.shape[0]))
        counts_parts.append(block[:, gene_pos])
        norm_parts.append(_normalise_block(block)[:, gene_pos])
    total = np.concatenate(totals).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_mt = np.where(total > 0, 100.0 * np.concatenate(mito) / total, 0.0)
    ngen = np.concatenate(n_genes).astype(float)
    metrics = {
        "total_counts": total,
        "n_genes_by_counts": ngen,
        "pct_counts_mt": pct_mt,
        "log1p_total_counts": np.log1p(total),
        "log1p_n_genes_by_counts": np.log1p(ngen),
    }
    counts = sp.vstack(counts_parts).tocsr().astype(np.int64) if counts_parts else sp.csr_matrix((0, len(gene_pos)))
    norm = sp.vstack(norm_parts).tocsr().astype(np.float32) if norm_parts else sp.csr_matrix((0, len(gene_pos)))
    return counts, norm, metrics


def _slice_obs(obs: pd.DataFrame, rows: np.ndarray, metrics: dict[str, np.ndarray]) -> pd.DataFrame:
    """The kept obs fields for the selected rows (labels as stated in the file) plus QC metrics."""
    keep = [c for c in (*REQUIRED_OBS, *OPTIONAL_OBS) if c in obs.columns]
    out = obs.iloc[rows][keep].copy()
    for column in keep:
        if isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].cat.remove_unused_categories()
    for name, values in metrics.items():
        out[name] = values
    out.index = out.index.astype(str)
    return out


def load_slice(
    path: Path, *, genes: Sequence[str], cell_types: Sequence[str] | None, max_cells: int, seed: int
) -> anndata.AnnData:
    """An in-memory AnnData of usable cells (primary when any), requested genes and cell types, down-sampled per donor."""
    gene_ids = normalise_gene_ids(genes)
    if cell_types is not None and (isinstance(cell_types, str) or not all(isinstance(c, str) for c in cell_types)):
        raise LoadRefused("cell_types must be a list of cell type labels or None")
    adata = anndata.read_h5ad(Path(path), backed="r")
    try:
        obs = adata.obs
        _check_obs(obs)
        candidates, counts, primary_data = select_rows(obs, cell_types)
        picked = downsample_per_donor(_column_as_str(obs, "donor_id")[candidates], max_cells, seed)
        rows = candidates[picked]
        source, source_var, counts_source, symbols_var = count_source(adata)
        gene_pos, found, not_found = _gene_positions(source_var.index, gene_ids)
        mito_pos = _mito_positions(symbols_var)
        counts_matrix, norm_matrix, metrics = _read_rows(source, rows, gene_pos, mito_pos)
        var = source_var.iloc[gene_pos].copy()
        if "feature_name" not in var.columns and "feature_name" in adata.var.columns:
            var["feature_name"] = adata.var["feature_name"].reindex(var.index).astype(str).to_numpy()
        var.index = pd.Index(found, dtype=str)
        sliced = anndata.AnnData(X=norm_matrix, obs=_slice_obs(obs, rows, metrics), var=var)
        sliced.layers["counts"] = counts_matrix
        uns = adata.uns
        sliced.uns["singlecell"] = {
            **counts,
            "n_cells_loaded": int(len(rows)),
            "primary_data": bool(primary_data),
            "primary_note": primary_note(primary_data),
            "downsampled": bool(len(rows) < counts["n_cells_matching"]),
            "max_cells": int(max_cells),
            "seed": int(seed),
            "cell_types_requested": list(cell_types) if cell_types is not None else [],
            "genes_requested": gene_ids,
            "genes_found": found,
            "genes_not_found_in_this_source": not_found,
            "counts_source": counts_source,
            "normalisation": NORMALISATION_LABEL,
            "n_mito_genes": len(mito_pos),
            "schema_version": str(uns.get("schema_version", "")),
            "title": str(uns.get("title", "")),
        }
    finally:
        adata.file.close()
    logger.info("loaded %d cells x %d genes (%s)", sliced.n_obs, sliced.n_vars, counts_source)
    return sliced
