"""Donor-level pseudobulk differential expression for one author cell type (contract 15.6).

Cells are not replicates (Squair 2021): the test unit is the donor. For one cell type this module

1. selects every usable cell of that type with a donor id from the WHOLE file (primary cells when the file has
   any, else every cell: contract 15.9, single dataset only). The down-sampled slice that `load_slice` keeps
   for display is never used here, so no donor's sum depends on a sampling seed. If the cell type has more
   cells than `Settings.sc_max_cells`, it refuses rather than sample.
2. reads the raw integer counts (`raw.X`, else `X`) row-chunk by row-chunk in backed mode, computes the same
   per-cell QC metrics and scverse MAD flags as `qc.qc_report`, and then sums the counts of the QC-passing cells
   per donor over ALL genes. All genes are kept because DESeq2's size factors are estimated from the whole
   matrix: a matrix of only the requested genes would give wrong size factors. Genes x donors is small.
3. keeps donors with at least `Settings.sc_min_cells_per_pseudobulk` QC-passing cells, takes each donor's
   CELLxGENE `disease` label verbatim (a donor with more than one label is left out and listed), adds `sex`
   and `development_stage` (age) as covariates when present, and calls `genomics.stats.de_rnaseq_counts`
   unchanged: its floor of 3, rank test alongside at 20 per group, low-count filter and refusals all apply.
   Only the requested genes are reported, plus its top genes.

No human confirmation step: the groups come from CELLxGENE's curated disease ontology field, not free text
(coordinator's decision in contract 15.6). The result is our statistic: `computational_prediction` with
`derived_from = "database"`, never written to the dossier.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

from bioagents.config import Settings
from bioagents.genomics.stats import DEResult, ExpressionMatrix, GroupAssignment, de_rnaseq_counts
from bioagents.singlecell.composition import CompositionResult, donor_labels
from bioagents.singlecell.load import (
    ROW_CHUNK,
    LoadRefused,
    _assert_integer_counts,
    _check_obs,
    _column_as_str,
    _mito_positions,
    count_source,
    normalise_gene_ids,
    primary_cell_mask,
    primary_note,
)
from bioagents.singlecell.qc import QC_PASS_COLUMN, qc_report

logger = logging.getLogger(__name__)

ALPHA = 0.05  # genomics.stats.de_rnaseq_counts' default FDR level, stated beside every result
COVARIATE_FIELDS: dict[str, str] = {"sex": "sex", "development_stage": "age (development_stage)"}
GROUP_ORIGIN = (
    "CELLxGENE curated disease ontology field, labels used verbatim; no human confirmation step is needed for a "
    "curated field (contract 15.6)"
)
GUARD_BOTH_MOVE = "may reflect composition or cell-state shift"
GUARD_NO_COMPOSITION = (
    "Composition could not be tested for this cell type in this file, so a difference here cannot be separated "
    "from a change in how many of these cells were sampled."
)
PSEUDOBULK_METHOD = (
    "Raw integer counts of QC-passing cells summed per donor over all genes (pseudobulk), for one author cell "
    "type, using every cell of each donor before any down-sampling; PyDESeq2 Wald test case versus control with "
    "sex and age as covariates when usable."
)
REPLICATE_NOTE = "The replicate is the donor: n_case and n_control count donors, never cells."


class PseudobulkRefused(ValueError):
    """Pseudobulk cannot be built as asked (cell type absent, too many cells, too few donors...)."""


class PseudobulkCounts(BaseModel):
    """Genes x donors summed raw counts for one cell type, with what went in and what was left out."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_id: str
    cell_type: str
    frame: Any = Field(repr=False, exclude=True)  # pandas DataFrame, rows = unversioned Ensembl ids, cols = donors
    row_symbols: dict[str, str] = Field(default_factory=dict, repr=False, exclude=True)
    donor_cells: dict[str, int]  # QC-passing cells summed per kept donor
    donor_disease: dict[str, str]  # verbatim CELLxGENE label per kept donor
    covariates: dict[str, dict[str, str]] = Field(default_factory=dict)  # field -> donor -> value
    excluded_too_few_cells: dict[str, int] = Field(default_factory=dict)
    excluded_mixed_labels: list[str] = Field(default_factory=list)
    n_cells_selected: int
    n_cells_qc_flagged: int
    qc_thresholds: dict[str, float] = Field(default_factory=dict)
    qc_flags: list[str] = Field(default_factory=list)
    primary_data: bool
    primary_note: str
    counts_source: str
    notes: list[str] = Field(default_factory=list)


def _selected_rows(obs: pd.DataFrame, cell_type: str, settings: Settings) -> tuple[np.ndarray, bool]:
    """Every usable cell of one author cell type with a donor id; refuses above the cell cap."""
    _check_obs(obs)
    if not isinstance(cell_type, str) or not cell_type:
        raise PseudobulkRefused("Refused: name one author cell type label")
    usable, primary_data = primary_cell_mask(obs)
    labels = _column_as_str(obs, "cell_type")
    donors = _column_as_str(obs, "donor_id")
    if cell_type not in set(labels[usable]):
        present = sorted(set(labels[usable]))
        raise PseudobulkRefused(
            f"Refused: cell type {cell_type!r} is not in this file's usable cells (labels present: "
            f"{', '.join(present[:15])})"
        )
    rows = np.flatnonzero(usable & (labels == cell_type) & (donors != ""))
    if len(rows) > settings.sc_max_cells:
        raise PseudobulkRefused(
            f"Refused: {cell_type!r} has {len(rows)} cells in this file, above the {settings.sc_max_cells} cell cap "
            "(Settings.sc_max_cells). Pseudobulk must use every cell of each donor, so it is not computed on a "
            "sample."
        )
    return rows, primary_data


def _qc_pass(source: Any, rows: np.ndarray, obs: pd.DataFrame, mito_pos: list[int], settings: Settings) -> tuple[np.ndarray, Any]:
    """Per-cell QC metrics over all genes (first pass) and the scverse MAD flags from qc.qc_report."""
    totals: list[np.ndarray] = []
    n_genes: list[np.ndarray] = []
    mito: list[np.ndarray] = []
    for start in range(0, len(rows), ROW_CHUNK):
        block = sp.csr_matrix(source[rows[start : start + ROW_CHUNK]])
        _assert_integer_counts(block)
        totals.append(np.asarray(block.sum(axis=1)).ravel())
        n_genes.append(block.getnnz(axis=1))
        mito.append(np.asarray(block[:, mito_pos].sum(axis=1)).ravel() if mito_pos else np.zeros(block.shape[0]))
    total = np.concatenate(totals).astype(float)
    ngen = np.concatenate(n_genes).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_mt = np.where(total > 0, 100.0 * np.concatenate(mito) / total, 0.0)
    metrics = pd.DataFrame(
        {
            "donor_id": _column_as_str(obs, "donor_id")[rows],
            "total_counts": total,
            "n_genes_by_counts": ngen,
            "pct_counts_mt": pct_mt,
            "log1p_total_counts": np.log1p(total),
            "log1p_n_genes_by_counts": np.log1p(ngen),
        },
        index=pd.Index([str(i) for i in range(len(rows))]),
    )
    holder = anndata.AnnData(obs=metrics)
    holder.uns["singlecell"] = {"n_mito_genes": len(mito_pos)}
    report = qc_report(holder, settings=settings)
    return holder.obs[QC_PASS_COLUMN].to_numpy(dtype=bool), report


def _sum_per_donor(source: Any, rows: np.ndarray, donor_index: np.ndarray, n_donors: int, n_genes: int) -> np.ndarray:
    """Donors x genes sums of the raw counts of these rows (second pass), read chunk by chunk."""
    total = np.zeros((n_donors, n_genes), dtype=np.float64)
    for start in range(0, len(rows), ROW_CHUNK):
        block = sp.csr_matrix(source[rows[start : start + ROW_CHUNK]])
        _assert_integer_counts(block)
        idx = donor_index[start : start + ROW_CHUNK]
        indicator = sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(n_donors, len(idx)))
        total += (indicator @ block.astype(np.float64)).toarray()
    return np.rint(total).astype(np.int64)


def _donor_value(values: np.ndarray, donors: np.ndarray, donor: str) -> str:
    """A donor's single value of a field, or '' when its cells disagree or it is missing (never imputed)."""
    found = set(values[donors == donor]) - {""}
    return next(iter(found)) if len(found) == 1 else ""


def pseudobulk_counts(path: Path, *, cell_type: str, dataset_id: str, settings: Settings) -> PseudobulkCounts:
    """Sum raw counts of QC-passing cells per donor for one cell type, over all genes, from the whole file."""
    adata = anndata.read_h5ad(Path(path), backed="r")
    try:
        obs = adata.obs
        rows, primary_data = _selected_rows(obs, cell_type, settings)
        source, source_var, label, symbols_var = count_source(adata)
        passed, report = _qc_pass(source, rows, obs, _mito_positions(symbols_var), settings)
        donors_all = _column_as_str(obs, "donor_id")[rows]
        cell_mask = np.zeros(len(obs), dtype=bool)
        cell_mask[rows] = True
        groups, mixed = donor_labels(obs, cell_mask)
        kept_counts = pd.Series(donors_all[passed]).value_counts()
        small = {str(d): int(n) for d, n in kept_counts.items() if n < settings.sc_min_cells_per_pseudobulk}
        lost_to_qc = sorted(set(donors_all) - set(kept_counts.index))
        small.update({d: 0 for d in lost_to_qc})
        donors = sorted(d for d in kept_counts.index if str(d) not in small and str(d) in groups)
        if not donors:
            raise PseudobulkRefused(
                f"Refused: no donor has at least {settings.sc_min_cells_per_pseudobulk} QC-passing {cell_type!r} "
                "cells with a single disease label"
            )
        position = {d: i for i, d in enumerate(donors)}
        use = passed & np.isin(donors_all, donors)
        donor_index = np.asarray([position[d] for d in donors_all[use]], dtype=np.int64)
        sums = _sum_per_donor(source, rows[use], donor_index, len(donors), source_var.shape[0])
        gene_ids = [str(g).split(".", 1)[0] for g in source_var.index]
        symbols = symbols_var["feature_name"].astype(str).tolist() if "feature_name" in symbols_var.columns else []
        covariates: dict[str, dict[str, str]] = {}
        for field, name in COVARIATE_FIELDS.items():
            if field in obs.columns:
                values = _column_as_str(obs, field)[rows]
                covariates[name] = {d: _donor_value(values, donors_all, d) for d in donors}
    finally:
        adata.file.close()
    frame = pd.DataFrame(sums.T, index=pd.Index(gene_ids, name="row_id"), columns=donors)
    notes: list[str] = []
    duplicated = int(frame.index.duplicated().sum())
    if duplicated:
        frame = frame[~frame.index.duplicated(keep="first")]
        notes.append(f"{duplicated} duplicated gene id(s) after removing versions were kept once (first)")
    return PseudobulkCounts(
        dataset_id=dataset_id,
        cell_type=cell_type,
        frame=frame,
        row_symbols=dict(zip(gene_ids, symbols, strict=True)) if symbols else {},
        donor_cells={d: int(kept_counts[d]) for d in donors},
        donor_disease={d: groups[d] for d in donors},
        covariates=covariates,
        excluded_too_few_cells=small,
        excluded_mixed_labels=mixed,
        n_cells_selected=int(len(rows)),
        n_cells_qc_flagged=int((~passed).sum()),
        qc_thresholds=report.thresholds,
        qc_flags=report.flags,
        primary_data=primary_data,
        primary_note=primary_note(primary_data),
        counts_source=label,
        notes=notes,
    )


def build_assignment(pb: PseudobulkCounts, *, case_label: str, control_label: str, settings: Settings) -> GroupAssignment:
    """Case and control donors from the verbatim disease labels, with sex and age covariates aligned to them."""
    if case_label == control_label:
        raise PseudobulkRefused("Refused: case and control labels must differ")
    present = sorted(set(pb.donor_disease.values()))
    for label in (case_label, control_label):
        if label not in present:
            raise PseudobulkRefused(
                f"Refused: disease label {label!r} is not present among the kept donors (labels as stated: "
                f"{', '.join(present[:10])})"
            )
    case = sorted(d for d, label in pb.donor_disease.items() if label == case_label)
    control = sorted(d for d, label in pb.donor_disease.items() if label == control_label)
    for role, members in (("case", case), ("control", control)):
        if len(members) < settings.sc_min_donors_per_group:
            raise PseudobulkRefused(
                f"Refused: the {role} group has {len(members)} donor(s) with at least "
                f"{settings.sc_min_cells_per_pseudobulk} cells; the floor is {settings.sc_min_donors_per_group} donors "
                "(Settings.sc_min_donors_per_group)"
            )
    samples = [*case, *control]
    return GroupAssignment(
        case_label=case_label,
        control_label=control_label,
        samples=samples,
        n_case=len(case),
        covariates={name: [values.get(d, "") for d in samples] for name, values in pb.covariates.items()},
        origin=GROUP_ORIGIN,
        dataset_id=pb.dataset_id,
    )


def pseudobulk_de(
    pb: PseudobulkCounts,
    *,
    case_label: str,
    control_label: str,
    genes: Sequence[str],
    settings: Settings,
    top_n: int = 10,
) -> tuple[DEResult, GroupAssignment]:
    """DESeq2 on the pseudobulk matrix (all genes), reporting the requested Ensembl ids; refusals propagate."""
    try:
        gene_ids = normalise_gene_ids(list(genes))
    except LoadRefused as exc:
        raise PseudobulkRefused(str(exc)) from None
    assignment = build_assignment(pb, case_label=case_label, control_label=control_label, settings=settings)
    matrix = ExpressionMatrix(
        dataset_id=pb.dataset_id,
        source=f"pseudobulk of author cell type {pb.cell_type!r} ({pb.counts_source})",
        frame=pb.frame,
        row_id_type="ensembl",
        scale="counts",
        row_symbols=pb.row_symbols,
        notes=list(pb.notes),
    )
    result = de_rnaseq_counts(matrix, assignment, genes=gene_ids, alpha=ALPHA, top_n=top_n)
    return result, assignment


def composition_guard(
    de: DEResult, cell_type: str, composition: CompositionResult | None, unavailable_reason: str = ""
) -> dict[str, Any]:
    """The biology guard: the composition row for this cell type beside the DE result, and the wording when both move."""
    row = composition.row_for(cell_type) if composition is not None else None
    if row is None:
        reason = unavailable_reason or "this cell type has no composition row"
        return {"composition_available": False, "reason": reason, "note": GUARD_NO_COMPOSITION, "genes": {}}
    genes = {
        gene.row_id or gene.symbol: (GUARD_BOTH_MOVE if gene.significant and row.moved else "")
        for gene in de.genes if gene.measured
    }
    return {
        "composition_available": True,
        "cell_type": cell_type,
        "composition_row": row.model_dump(),
        "composition_moved": row.moved,
        "composition_exploratory": row.exploratory,
        "genes": {k: v for k, v in genes.items() if v},
        "note": (
            f"A gene that differs while this cell type's donor fraction also differs {GUARD_BOTH_MOVE}."
            if row.moved else "This cell type's donor fraction did not differ at the FDR level used, or was not tested."
        ),
    }
