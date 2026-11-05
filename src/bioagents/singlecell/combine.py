"""Combining SEA-AD per-cell-type datasets into one analysis (contract 17.1, amending 15.9).

SEA-AD publishes one CELLxGENE dataset per cell type (`is_primary_data = False`, copies of cells from the 50+ GB
"Whole Taxonomy" files). Contract 15.9 refused combining non-primary datasets because a copied cell could be counted
twice. 17.1 allows it when ALL of these hold, each checked in code here:

1. every dataset is in the same `collection_id` (from the curation API record);
2. that collection's licence is on the owner's allow-list (`licences.py`);
3. every dataset is a non-primary subset: the catalogue says `primary_cell_count == 0` and the file's own
   `is_primary_data` column is False for every cell;
4. cell identifiers (the `obs` index) are unique within each file and disjoint across files: any overlap refuses;
5. donor identifiers come from one namespace: every file shares at least `DONOR_NAMESPACE_MIN_SHARED` of its donors
   with the other files (a file whose donors are mostly unseen elsewhere is not the same cohort's ids);
6. (stricter than 17.1, reported) every dataset carries the same tissue labels, so cells from different brain
   regions are never pooled into one composition.

Files are processed ONE AT A TIME (download, read, summarise, close), so the 4 GB cache budget holds: the
downloader evicts least-recently-used files as the next one arrives. Composition reads only `obs` (per-donor cell
counts per author cell type); expression streams the raw counts row-chunk by row-chunk in backed mode and keeps only
per-cell totals and the requested genes. A dataset whose file exceeds `Settings.sc_max_file_gb` is NOT COVERED: it is
listed with its cell types, and every fraction is "of the covered cell types". A covered label that a not-covered
dataset also lists is reported as partially covered.

Cross-cell-type expression (database tier, read against the authors' labels, like gene_by_celltype): per donor and
covered cell type, the fraction of QC-passing cells with a raw count above zero and the mean ln(1 + counts per
10,000); a donor contributes to a cell type only with at least `Settings.sc_min_cells_per_pseudobulk` QC-passing
cells of it. Cell types are ranked by the MEDIAN ACROSS DONORS of the fraction expressing (then of the mean), with the
number of donors shown: cells are not replicates. The composition test of 15.6 (`composition_test`) then runs on the
combined per-donor counts; it is our statistic (`computational_prediction`).
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

from bioagents.config import Settings
from bioagents.genomics.ids import GeneIdentity
from bioagents.genomics.stats import DERIVED_FROM, EVIDENCE_TIER
from bioagents.singlecell.catalogue import ScDataset
from bioagents.singlecell.composition import SAMPLED_FRACTION_WARNING, CompositionRefused, composition_test
from bioagents.singlecell.download import BYTES_PER_GB, gb_to_bytes
from bioagents.singlecell.licences import is_approved, refusal_message
from bioagents.singlecell.load import (
    NORMALISATION_LABEL,
    ROW_CHUNK,
    TARGET_SUM,
    _assert_integer_counts,
    _check_obs,
    _column_as_str,
    _gene_positions,
    _mito_positions,
    count_source,
)
from bioagents.singlecell.qc import QC_PASS_COLUMN, qc_report

logger = logging.getLogger(__name__)

# Thresholds (module constants for the coordinator to move into Settings).
MAX_COMBINE_DATASETS = 8
MAX_COMBINE_GENES = 5
DONOR_NAMESPACE_MIN_SHARED = 0.5  # share of a file's donors that must also appear in the other files

COVERED_LABEL = "of the covered cell types"
COMBINED_NOTE = (
    "cells are non-primary subsets of one collection's primary data, combined under contract 17.1 after code checks "
    "(same collection, approved licence, every file non-primary, cell identifiers disjoint across files, donors "
    "from one namespace, same tissue labels)"
)
COVERAGE_NOTE = (
    f"Every fraction and ranking is {COVERED_LABEL}: cells of cell types whose file was not covered are not in any "
    "denominator, so these are not shares of all cells of a donor."
)
EXPRESSION_METHOD = (
    "Per donor and covered author cell type: fraction of QC-passing cells with a raw count above zero, and mean of "
    "ln(1 + counts per 10,000) computed here over all genes of each cell; a donor counts only with at least "
    "{min_cells} QC-passing cells of that type. Cell types are ranked by the median across donors of the fraction "
    "expressing, then of the mean; n_donors is shown beside every median (cells are not replicates)."
)
MEAN_UNIT = "ln(1 + counts per 10,000)"


class CombineRefused(ValueError):
    """The datasets may not be combined (a 17.1 check failed) or the combination cannot be computed."""


class NotCovered(BaseModel):
    """A dataset left out because its file is above the per-file size cap; its cell types are not covered."""

    dataset_id: str
    title: str
    cell_types: list[str]
    size_gb: float
    reason: str


class CombinePlan(BaseModel):
    """The datasets that passed the catalogue-level checks, split into covered and not covered."""

    collection_id: str
    licence: str
    commercial_use_ok: bool
    tissues: list[str]
    covered: list[ScDataset]
    not_covered: list[NotCovered]
    checks: list[str]


class FileSummary(BaseModel):
    """What one file contributes: per-donor counts per cell type, disease labels, and per-gene accumulators."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_id: str
    dataset_version_id: str
    title: str
    n_cells: int
    n_cells_without_donor: int
    cell_types: list[str]
    donors: list[str]
    composition: dict[str, dict[str, int]]  # donor -> cell type -> cells (every cell with a donor id)
    donor_labels: dict[str, list[str]]  # donor -> disease labels as stated
    # gene ensembl id -> cell type -> donor -> [QC-passing cells, cells with count > 0, sum of ln(1+CP10K)]
    expression: dict[str, dict[str, dict[str, list[float]]]]
    genes_not_found: list[str]
    n_cells_qc_flagged: int
    counts_source: str
    cell_id_hashes: Any = Field(default=None, repr=False, exclude=True)  # sorted uint64 numpy array


class DonorMedian(BaseModel):
    """Medians across donors for one gene in one cell type (overall or within one disease label)."""

    n_donors: int
    median_frac_expressing: float | None
    median_mean_log_norm: float | None


class CellTypeRank(BaseModel):
    """One covered cell type for one gene, ranked by donor-level medians."""

    rank: int | None
    cell_type: str
    overall: DonorMedian
    by_disease_label: dict[str, DonorMedian]
    n_cells_qc_passing: int
    n_donors_below_min_cells: int
    partially_covered: bool


class GeneAcrossCellTypes(BaseModel):
    """One gene's ranking across the covered cell types."""

    symbol: str
    hgnc_id: str
    ensembl_id: str
    found_in_files: int
    cell_types: list[CellTypeRank]


class CombinedResult(BaseModel):
    """A combined SEA-AD analysis: coverage, checks, cross-cell-type expression and the composition test."""

    status: str = "ok"
    reasons: list[str] = Field(default_factory=list)
    evidence_tier: str = "database"
    licence: str
    commercial_use_ok: bool
    primary_data: bool = False
    primary_note: str = COMBINED_NOTE
    collection_id: str
    checks: list[str]
    covered: list[dict[str, Any]]
    not_covered: list[NotCovered]
    partially_covered_cell_types: list[str]
    n_donors: int
    expression_method: str
    expression: list[GeneAcrossCellTypes]
    genes_not_found_in_this_source: list[str]
    composition: dict[str, Any]
    notes: list[str]


# ------------------------------------------------------------------------------------------ catalogue checks


def _same(values: list[Any]) -> bool:
    """True when every value equals the first."""
    return all(value == values[0] for value in values)


def catalogue_refusal(datasets: Sequence[ScDataset]) -> str | None:
    """Why these datasets may not be combined, from their catalogue records alone; None when checks 1-3 and 6 pass."""
    distinct = list({d.dataset_id: d for d in datasets}.values())
    if len(distinct) < 2:
        return "Refused: combining needs at least two different datasets; analyse one dataset with load_sc_dataset."
    if len(distinct) > MAX_COMBINE_DATASETS:
        return f"Refused: at most {MAX_COMBINE_DATASETS} datasets may be combined in one analysis."
    collections = sorted({d.collection_id for d in distinct})
    if len(collections) > 1:
        return (f"Refused: the datasets come from {len(collections)} collections ({', '.join(collections[:4])}). "
                "Only per-cell-type files of ONE collection may be combined (contract 17.1).")
    if not is_approved(collections[0]):
        return refusal_message(collections[0])
    primary = [d.dataset_id for d in distinct if d.primary_cell_count != 0]
    if primary:
        return (f"Refused: {len(primary)} dataset(s) ({', '.join(primary[:4])}) hold primary cells or do not say how "
                "many. Contract 17.1 combines only non-primary per-cell-type subsets of the same primary data; "
                "mixing primary and non-primary datasets is refused.")
    if not _same([sorted(d.tissues) for d in distinct]):
        return ("Refused: the datasets carry different tissue labels, so their cells would pool different regions "
                "into one composition. Choose datasets of one tissue.")
    return None


def plan_combination(datasets: Sequence[ScDataset], settings: Settings) -> CombinePlan:
    """Run the catalogue checks and split covered datasets from those above `sc_max_file_gb` (not covered)."""
    reason = catalogue_refusal(datasets)
    if reason is not None:
        raise CombineRefused(reason)
    distinct = list({d.dataset_id: d for d in datasets}.values())
    cap = gb_to_bytes(settings.sc_max_file_gb)
    covered = [d for d in distinct if d.h5ad_bytes <= cap]
    not_covered = [
        NotCovered(dataset_id=d.dataset_id, title=d.title[:160], cell_types=d.cell_types[:20],
                   size_gb=round(d.h5ad_bytes / BYTES_PER_GB, 3),
                   reason=f"file is above the {settings.sc_max_file_gb:g} GB per-file limit (Settings.sc_max_file_gb)")
        for d in distinct if d.h5ad_bytes > cap
    ]
    if len(covered) < 2:
        raise CombineRefused(
            f"Refused: only {len(covered)} of the {len(distinct)} datasets fit the {settings.sc_max_file_gb:g} GB "
            "per-file limit, so there is nothing to combine."
        )
    first = distinct[0]
    return CombinePlan(
        collection_id=first.collection_id, licence=first.licence, commercial_use_ok=first.commercial_use_ok,
        tissues=list(first.tissues), covered=covered, not_covered=not_covered,
        checks=[
            f"same collection_id ({first.collection_id})",
            f"licence approved for that collection ({first.licence})",
            "every dataset is a non-primary subset in the catalogue (primary_cell_count 0)",
            f"same tissue labels ({', '.join(first.tissues[:4])})",
        ],
    )


# ------------------------------------------------------------------------------------------ one file


def cell_id_hashes(index: pd.Index) -> np.ndarray:
    """Sorted 64-bit hashes of cell identifiers; refuses when an identifier repeats within the file.

    A hash collision can only make two different cells look the same, which refuses (fails closed).
    """
    hashes = pd.util.hash_array(np.asarray([str(v) for v in index], dtype=object))
    ordered = np.sort(hashes)
    if ordered.size and np.any(ordered[1:] == ordered[:-1]):
        raise CombineRefused("Refused: a file repeats a cell identifier, so cells cannot be shown disjoint across files")
    return ordered


def _check_non_primary(obs: pd.DataFrame, dataset_id: str) -> None:
    """Refuse a file that holds any primary cell (17.1 combines non-primary subsets only)."""
    if obs["is_primary_data"].to_numpy(dtype=bool).any():
        raise CombineRefused(
            f"Refused: dataset {dataset_id} holds primary cells in its file, so it is not a per-cell-type subset; "
            "mixing primary and non-primary data is refused."
        )


def _check_disjoint(hashes: np.ndarray, seen: np.ndarray, dataset_id: str) -> None:
    """Refuse when any cell identifier of this file was already seen in an earlier file."""
    overlap = np.intersect1d(hashes, seen, assume_unique=True)
    if overlap.size:
        raise CombineRefused(
            f"Refused: {overlap.size} cell identifier(s) of dataset {dataset_id} also appear in another file, so the "
            "same cell could be counted twice. Nothing was combined."
        )


def _read_gene_columns(source: Any, rows: np.ndarray, gene_pos: list[int], mito_pos: list[int]) -> dict[str, np.ndarray]:
    """Per-cell totals, genes detected, mitochondrial % and the requested genes' raw counts, chunk by chunk."""
    totals, n_genes, mito, genes = [], [], [], []
    for start in range(0, len(rows), ROW_CHUNK):
        block = sp.csr_matrix(source[rows[start : start + ROW_CHUNK]])
        _assert_integer_counts(block)
        totals.append(np.asarray(block.sum(axis=1)).ravel())
        n_genes.append(block.getnnz(axis=1))
        mito.append(np.asarray(block[:, mito_pos].sum(axis=1)).ravel() if mito_pos else np.zeros(block.shape[0]))
        genes.append(block[:, gene_pos].toarray() if gene_pos else np.zeros((block.shape[0], 0)))
    total = np.concatenate(totals).astype(float) if totals else np.zeros(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_mt = np.where(total > 0, 100.0 * np.concatenate(mito) / total, 0.0) if mito else np.zeros(0)
    return {
        "total": total,
        "n_genes": np.concatenate(n_genes).astype(float) if n_genes else np.zeros(0),
        "pct_mt": pct_mt,
        "genes": np.vstack(genes).astype(float) if genes else np.zeros((0, len(gene_pos))),
    }


def _qc_mask(donors: np.ndarray, columns: dict[str, np.ndarray], n_mito: int, settings: Settings) -> np.ndarray:
    """The scverse MAD flags of `qc.qc_report`, applied to this file's cells; True = passes."""
    metrics = pd.DataFrame(
        {
            "donor_id": donors,
            "total_counts": columns["total"],
            "n_genes_by_counts": columns["n_genes"],
            "pct_counts_mt": columns["pct_mt"],
            "log1p_total_counts": np.log1p(columns["total"]),
            "log1p_n_genes_by_counts": np.log1p(columns["n_genes"]),
        },
        index=pd.Index([str(i) for i in range(len(donors))]),
    )
    holder = anndata.AnnData(obs=metrics)
    holder.uns["singlecell"] = {"n_mito_genes": n_mito}
    qc_report(holder, settings=settings)
    return holder.obs[QC_PASS_COLUMN].to_numpy(dtype=bool)


def _accumulate(
    genes: list[str], counts: np.ndarray, total: np.ndarray, labels: np.ndarray, donors: np.ndarray, keep: np.ndarray
) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Per gene, cell type and donor: [QC-passing cells, cells with count > 0, sum of ln(1 + CP10K)]."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {g: {} for g in genes}
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(total > 0, TARGET_SUM / total, 0.0)
    frame = pd.DataFrame({"cell_type": labels[keep], "donor": donors[keep]})
    for j, gene in enumerate(genes):
        column = counts[keep, j]
        frame["n"] = 1.0
        frame["expr"] = (column > 0).astype(float)
        frame["norm"] = np.log1p(column * scale[keep])
        grouped = frame.groupby(["cell_type", "donor"], sort=True)[["n", "expr", "norm"]].sum()
        for (cell_type, donor), row in grouped.iterrows():
            out[gene].setdefault(str(cell_type), {})[str(donor)] = [float(row["n"]), float(row["expr"]), float(row["norm"])]
    return out


def summarise_file(
    path: Path, dataset: ScDataset, genes: Sequence[GeneIdentity], settings: Settings, *, seen: np.ndarray
) -> FileSummary:
    """Read one file (backed): checks 3-4 against the cells already seen, composition counts, gene accumulators."""
    adata = anndata.read_h5ad(Path(path), backed="r")
    try:
        obs = adata.obs
        _check_obs(obs)
        _check_non_primary(obs, dataset.dataset_id)
        hashes = cell_id_hashes(obs.index)
        _check_disjoint(hashes, seen, dataset.dataset_id)  # before the matrix is read
        donors_all = _column_as_str(obs, "donor_id")
        labels_all = _column_as_str(obs, "cell_type")
        diseases_all = _column_as_str(obs, "disease")
        has_donor = donors_all != ""
        rows = np.flatnonzero(has_donor)
        donors, labels = donors_all[rows], labels_all[rows]
        table = pd.crosstab(pd.Series(donors, name="donor"), pd.Series(labels, name="cell_type"))
        composition = {str(d): {str(c): int(v) for c, v in row.items() if v} for d, row in table.iterrows()}
        donor_labels: dict[str, set[str]] = {}
        for donor, disease in zip(donors, diseases_all[rows], strict=True):
            donor_labels.setdefault(str(donor), set()).add(disease)
        source, source_var, counts_label, symbols_var = count_source(adata)
        wanted = [g.ensembl_id.split(".", 1)[0] for g in genes]
        gene_pos, found, not_found = _gene_positions(source_var.index, wanted)
        mito_pos = _mito_positions(symbols_var)
        columns = _read_gene_columns(source, rows, gene_pos, mito_pos)
    finally:
        adata.file.close()
    passed = _qc_mask(donors, columns, len(mito_pos), settings)
    expression = _accumulate(found, columns["genes"], columns["total"], labels, donors, passed)
    logger.info("combined file %s: %d cells, %d donors, %d QC-flagged", dataset.dataset_id, len(rows),
                len(composition), int((~passed).sum()))
    return FileSummary(
        dataset_id=dataset.dataset_id, dataset_version_id=dataset.dataset_version_id, title=dataset.title[:160],
        n_cells=int(len(obs)), n_cells_without_donor=int((~has_donor).sum()),
        cell_types=sorted(set(labels)), donors=sorted(composition),
        composition=composition, donor_labels={d: sorted(v) for d, v in donor_labels.items()},
        expression=expression, genes_not_found=not_found, n_cells_qc_flagged=int((~passed).sum()),
        counts_source=counts_label, cell_id_hashes=hashes,
    )


# ------------------------------------------------------------------------------------------ combining


def donor_namespace_refusal(summaries: Sequence[FileSummary]) -> str | None:
    """Check 5: every file shares at least DONOR_NAMESPACE_MIN_SHARED of its donors with the other files."""
    for summary in summaries:
        others = {d for s in summaries if s is not summary for d in s.donors}
        reason = _shared_donor_refusal(summary, others)
        if reason is not None:
            return reason
    return None


def _shared_donor_refusal(summary: FileSummary, others: set[str]) -> str | None:
    """Why one file's donors do not look like the same namespace as `others`; None when enough are shared."""
    mine = set(summary.donors)
    shared = len(mine & others) / len(mine) if mine else 0.0
    if shared >= DONOR_NAMESPACE_MIN_SHARED:
        return None
    return (
        f"Refused: only {100.0 * shared:.0f}% of the donors of dataset {summary.dataset_id} appear in the other "
        f"files (at least {100.0 * DONOR_NAMESPACE_MIN_SHARED:.0f}% needed), so the donor identifiers may not "
        "come from one namespace. Nothing was combined."
    )


def merged_composition(summaries: Sequence[FileSummary]) -> pd.DataFrame:
    """Donors x covered cell types: cells summed across files (cells are disjoint, so a sum never double counts)."""
    frames = [pd.DataFrame.from_dict(s.composition, orient="index") for s in summaries]
    table = pd.concat(frames).fillna(0).groupby(level=0).sum()
    return table.astype(int).sort_index().reindex(sorted(table.columns), axis=1)


def merged_labels(summaries: Sequence[FileSummary]) -> tuple[dict[str, str], list[str]]:
    """Each donor's single disease label across every file, and the donors with more than one."""
    seen: dict[str, set[str]] = {}
    for summary in summaries:
        for donor, labels in summary.donor_labels.items():
            seen.setdefault(donor, set()).update(labels)
    single = {d: next(iter(v)) for d, v in seen.items() if len(v) == 1}
    return single, sorted(d for d, v in seen.items() if len(v) > 1)


def _median(values: list[float]) -> float | None:
    """The median, or None for no values."""
    return float(np.median(values)) if values else None


def _donor_median(per_donor: dict[str, list[float]], donors: Sequence[str]) -> DonorMedian:
    """Medians across these donors of fraction expressing and mean ln(1+CP10K)."""
    rows = [per_donor[d] for d in donors]
    return DonorMedian(
        n_donors=len(rows),
        median_frac_expressing=_median([r[1] / r[0] for r in rows]),
        median_mean_log_norm=_median([r[2] / r[0] for r in rows]),
    )


def rank_cell_types(
    per_type: dict[str, dict[str, list[float]]], labels: dict[str, str], min_cells: int, partial: set[str]
) -> list[CellTypeRank]:
    """Cell types ranked by the median across donors of fraction expressing, then of the mean; n donors kept."""
    ranked: list[CellTypeRank] = []
    for cell_type, per_donor in per_type.items():
        eligible = sorted(d for d, r in per_donor.items() if r[0] >= min_cells)
        by_label: dict[str, DonorMedian] = {}
        for label in sorted({labels[d] for d in eligible if d in labels}):
            by_label[label] = _donor_median(per_donor, [d for d in eligible if labels.get(d) == label])
        ranked.append(CellTypeRank(
            rank=None, cell_type=cell_type, overall=_donor_median(per_donor, eligible), by_disease_label=by_label,
            n_cells_qc_passing=int(sum(r[0] for r in per_donor.values())),
            n_donors_below_min_cells=len(per_donor) - len(eligible), partially_covered=cell_type in partial,
        ))

    def key(item: CellTypeRank) -> tuple[int, float, float, str]:
        frac, mean = item.overall.median_frac_expressing, item.overall.median_mean_log_norm
        return (0 if frac is not None else 1, -(frac or 0.0), -(mean or 0.0), item.cell_type)

    ranked.sort(key=key)
    for position, item in enumerate(r for r in ranked if r.overall.median_frac_expressing is not None):
        item.rank = position + 1
    return ranked


def merged_expression(summaries: Sequence[FileSummary], gene: str) -> dict[str, dict[str, list[float]]]:
    """One gene's per cell type, per donor accumulators across files (summed; cells are disjoint)."""
    out: dict[str, dict[str, list[float]]] = {}
    for summary in summaries:
        for cell_type, per_donor in summary.expression.get(gene, {}).items():
            target = out.setdefault(cell_type, {})
            for donor, values in per_donor.items():
                current = target.setdefault(donor, [0.0, 0.0, 0.0])
                for i in range(3):
                    current[i] += values[i]
    return out


def partially_covered(plan: CombinePlan, covered_types: set[str]) -> set[str]:
    """Covered cell-type labels that a not-covered dataset also lists (their share is incomplete)."""
    missing = {label for nc in plan.not_covered for label in nc.cell_types}
    return covered_types & missing


def _composition_block(
    summaries: Sequence[FileSummary], case_label: str, control_label: str, dataset_id: str, settings: Settings
) -> dict[str, Any]:
    """The 15.6 composition test on the combined counts, as its own block (our statistic)."""
    counts = merged_composition(summaries)
    groups, mixed = merged_labels(summaries)
    head = {"evidence_tier": EVIDENCE_TIER, "derived_from": DERIVED_FROM}
    if counts.shape[1] < 2:
        return {"status": "refused", **head, "reasons": [
            "Refused: the covered files hold one author cell type, so every fraction is 1 and no composition test "
            "is possible."]}
    try:
        result = composition_test(counts, groups, case_label=case_label, control_label=control_label,
                                  dataset_id=dataset_id, primary_data=False, settings=settings, excluded=mixed)
    except CompositionRefused as exc:
        return {"status": "refused", **head, "reasons": [str(exc)]}
    dump = result.model_dump()
    dump["primary_note"] = COMBINED_NOTE
    dump["warnings"] = [COVERAGE_NOTE, *dump["warnings"]]
    dump["fractions_are"] = COVERED_LABEL
    return {**dump, **head, "status": "ok", "reasons": []}


def combine_datasets(
    plan: CombinePlan,
    genes: Sequence[GeneIdentity],
    *,
    case_label: str,
    control_label: str,
    settings: Settings,
    fetch_path: Callable[[ScDataset], Path],
) -> CombinedResult:
    """Process the covered files one at a time, run checks 3-5, and build expression ranks and the composition test.

    `fetch_path` returns a local H5AD path for a dataset (in the tool: the size-capped, LRU-evicting downloader); it
    is called once per file, after the previous file has been summarised and closed.
    """
    if not genes or len(genes) > MAX_COMBINE_GENES:
        raise CombineRefused(f"Refused: name 1 to {MAX_COMBINE_GENES} genes")
    summaries: list[FileSummary] = []
    seen = np.zeros(0, dtype=np.uint64)
    for dataset in plan.covered:
        summary = summarise_file(fetch_path(dataset), dataset, genes, settings, seen=seen)
        if summaries:  # early refusal for file k against files 1..k-1 (every file is checked again at the end)
            previous = {d for s in summaries for d in s.donors}
            reason = _shared_donor_refusal(summary, previous)
            if reason is not None:
                raise CombineRefused(reason)
        seen = np.union1d(seen, summary.cell_id_hashes)
        summaries.append(summary)
    reason = donor_namespace_refusal(summaries)
    if reason is not None:
        raise CombineRefused(reason)
    covered_types = {c for s in summaries for c in s.cell_types}
    partial = partially_covered(plan, covered_types)
    groups, _ = merged_labels(summaries)
    min_cells = settings.sc_min_cells_per_pseudobulk
    expression = []
    for gene in genes:
        ensembl = gene.ensembl_id.split(".", 1)[0]
        found_in = sum(1 for s in summaries if ensembl in s.expression)
        if not found_in:
            continue
        expression.append(GeneAcrossCellTypes(
            symbol=gene.symbol, hgnc_id=gene.hgnc_id, ensembl_id=ensembl, found_in_files=found_in,
            cell_types=rank_cell_types(merged_expression(summaries, ensembl), groups, min_cells, partial),
        ))
    not_found = [f"{g.symbol} ({g.ensembl_id})" for g in genes
                 if all(g.ensembl_id.split(".", 1)[0] not in s.expression for s in summaries)]
    combined_id = "combined:" + "+".join(s.dataset_version_id for s in summaries)
    notes = [COVERAGE_NOTE, SAMPLED_FRACTION_WARNING, f"Normalisation: {NORMALISATION_LABEL}.",
             "Cells are not replicates: every median is across donors, with n_donors beside it."]
    return CombinedResult(
        licence=plan.licence, commercial_use_ok=plan.commercial_use_ok, collection_id=plan.collection_id,
        checks=[*plan.checks, "every file's is_primary_data is False for every cell",
                "cell identifiers unique within each file and disjoint across files",
                f"each file shares at least {100.0 * DONOR_NAMESPACE_MIN_SHARED:.0f}% of its donors with the others"],
        covered=[{"dataset_id": s.dataset_id, "dataset_version_id": s.dataset_version_id, "title": s.title,
                  "n_cells": s.n_cells, "n_cells_without_donor_excluded": s.n_cells_without_donor,
                  "n_cells_qc_flagged": s.n_cells_qc_flagged, "cell_types": s.cell_types[:20],
                  "n_donors": len(s.donors), "counts_source": s.counts_source} for s in summaries],
        not_covered=plan.not_covered, partially_covered_cell_types=sorted(partial),
        n_donors=len({d for s in summaries for d in s.donors}),
        expression_method=EXPRESSION_METHOD.format(min_cells=min_cells), expression=expression,
        genes_not_found_in_this_source=not_found,
        composition=_composition_block(summaries, case_label, control_label, combined_id, settings),
        notes=notes,
    )
