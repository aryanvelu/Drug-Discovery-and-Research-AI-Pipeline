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
   CELLxGENE `disease` label verbatim, read over all of the donor's usable cells (`primary_cell_mask`), so the
   same donors are left out here and in the composition test (a donor with more than one label is left out and
   listed), adds `sex` and an age band parsed from `development_stage` (`AGE_BANDS`; an unparseable stage stays
   blank, never imputed, and is reported) as covariates when present, and calls `genomics.stats.de_rnaseq_counts`
   unchanged: its floor of 3, rank test alongside at 20 per group, low-count filter and refusals all apply.
   Only the requested genes are reported, plus its top genes.

No human confirmation step: the groups come from CELLxGENE's curated disease ontology field, not free text
(coordinator's decision in contract 15.6). The result is our statistic: `computational_prediction` with
`derived_from = "database"`, never written to the dossier.
"""
from __future__ import annotations

import logging
import math
import re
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
COVARIATE_FIELDS: dict[str, str] = {"sex": "sex", "development_stage": "age band (development_stage)"}
# Ordered age bands (lower bound inclusive, upper exclusive; None = open). Raw ages are one level per donor, which
# genomics.stats cannot model (it skips a field with more than 5 levels), so ages are banded. The top band starts
# at 80 because HsapDv's "80 year-old and over stage" cannot be split further.
AGE_BANDS: tuple[tuple[int, int | None, str], ...] = (
    (0, 60, "age band 1: under 60"),
    (60, 70, "age band 2: 60-69"),
    (70, 80, "age band 3: 70-79"),
    (80, None, "age band 4: 80 and over"),
)
AGE_BAND_NOTE = (
    "Age is modelled as a band parsed from CELLxGENE development_stage: under 60, 60-69, 70-79, 80 and over. A "
    "stage that cannot be read as an age, or that spans two bands, is left blank (never imputed); a blank donor "
    "means the age covariate is not used."
)
_DECADES = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}
_STAGE_SINGLE = re.compile(r"^(\d{1,3})[-\s]year[-\s]old(?:\s+human)?\s+stage$")
_STAGE_RANGE = re.compile(r"^(\d{1,3})\s*-\s*(\d{1,3})[-\s]year[-\s]old(?:\s+human)?\s+stage$")
_STAGE_OVER = re.compile(r"^(\d{1,3})[-\s]year[-\s]old\s+and\s+over(?:\s+human)?\s+stage$")
_STAGE_DECADE = re.compile(r"^(" + "|".join(_DECADES) + r")\s+decade(?:\s+human)?\s+stage$")
GROUP_ORIGIN = (
    "CELLxGENE curated disease ontology field, labels used verbatim; no human confirmation step is needed for a "
    "curated field (contract 15.6)"
)
GUARD_BOTH_MOVE = "may reflect composition or cell-state shift"
GUARD_NO_COMPOSITION = (
    "Composition could not be tested for this cell type in this file, so a difference here cannot be separated "
    "from a change in how many of these cells were sampled."
)
# The word a DE claim must contain whenever composition did not clear it (contract 17.8 item 2). Every suggested
# wording below contains it, so following the suggestion is always accepted.
COMPOSITION_CAVEAT_WORD = "composition"
CAVEAT_ABSENT = "composition was not tested for this cell type in this file"
CAVEAT_EXPLORATORY = "the composition test was exploratory (too few donors per group for a p-value)"
CAVEAT_NO_P_VALUE = "the composition test gave no p-value for this cell type"
CAVEAT_MOVED = "this cell type's donor fraction (composition) also differs between the groups"
COMPUTED_WORDING = (
    "These are our own computed statistics (a re-analysis of the deposited counts; evidence tier "
    "computational_prediction): call them computed, never predicted, and never established fact."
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
    # Each kept donor's development_stage exactly as stated ("" when missing or inconsistent across its cells), so a
    # dropped age covariate can say which labels could not be read (contract 17.8 item 5).
    stage_labels: dict[str, str] = Field(default_factory=dict)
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


def _stage_years(stage: str) -> tuple[int, int | None] | None:
    """The age range in years (inclusive; None = open upper end) a development_stage term states, or None."""
    text = " ".join(stage.strip().lower().split())
    if match := _STAGE_SINGLE.match(text):
        return int(match.group(1)), int(match.group(1))
    if match := _STAGE_RANGE.match(text):
        low, high = int(match.group(1)), int(match.group(2))
        return (low, high) if low <= high else None
    if match := _STAGE_OVER.match(text):
        return int(match.group(1)), None
    if match := _STAGE_DECADE.match(text):
        decade = _DECADES[match.group(1)]
        return 10 * (decade - 1), 10 * decade - 1
    return None


def _age_bands(stages: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Each donor's development_stage turned into its age band, with the banding note and any unread stages."""
    banded = {donor: age_band(stage) if stage else "" for donor, stage in stages.items()}
    notes = [AGE_BAND_NOTE]
    unread = sorted({stages[d] for d, band in banded.items() if not band and stages[d]})
    blank = sum(1 for band in banded.values() if not band)
    if blank:
        shown = "; ".join(repr(s[:60]) for s in unread[:5]) or "none (missing or inconsistent across cells)"
        notes.append(f"development_stage gave no age band for {blank} donor(s), left blank and never imputed; "
                     f"unread values: {shown}")
    return banded, notes


def age_band(stage: str) -> str:
    """The AGE_BANDS label holding the whole age range of a development_stage term, or '' (never imputed)."""
    years = _stage_years(stage) if isinstance(stage, str) else None
    if years is None:
        return ""
    low, high = years
    for band_low, band_high, label in AGE_BANDS:
        if low >= band_low and (band_high is None or (high is not None and high < band_high)):
            return label
    return ""  # the range spans two bands (or is open below the top band)


def pseudobulk_counts(path: Path, *, cell_type: str, dataset_id: str, settings: Settings) -> PseudobulkCounts:
    """Sum raw counts of QC-passing cells per donor for one cell type, over all genes, from the whole file."""
    adata = anndata.read_h5ad(Path(path), backed="r")
    try:
        obs = adata.obs
        rows, primary_data = _selected_rows(obs, cell_type, settings)
        source, source_var, label, symbols_var = count_source(adata)
        passed, report = _qc_pass(source, rows, obs, _mito_positions(symbols_var), settings)
        donors_all = _column_as_str(obs, "donor_id")[rows]
        # Disease labels over each donor's WHOLE set of usable cells, as the composition test reads them, so a
        # donor with mixed labels is left out of both (not only when the mix falls inside this cell type).
        usable, _ = primary_cell_mask(obs)
        groups, mixed_all = donor_labels(obs, usable)
        present_donors = set(donors_all)
        mixed = [d for d in mixed_all if d in present_donors]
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
        stage_labels: dict[str, str] = {}
        notes: list[str] = []
        for field, name in COVARIATE_FIELDS.items():
            if field in obs.columns:
                values = _column_as_str(obs, field)[rows]
                per_donor = {d: _donor_value(values, donors_all, d) for d in donors}
                if field == "development_stage":
                    stage_labels = dict(per_donor)
                    per_donor, age_notes = _age_bands(per_donor)
                    notes.extend(age_notes)
                covariates[name] = per_donor
    finally:
        adata.file.close()
    frame = pd.DataFrame(sums.T, index=pd.Index(gene_ids, name="row_id"), columns=donors)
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
        stage_labels=stage_labels,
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
    skipped = [_explained_skip(item, pb, assignment.samples) for item in result.covariates_skipped]
    if skipped != result.covariates_skipped:
        result = result.model_copy(update={"covariates_skipped": skipped})
    return result, assignment


_AGE_COVARIATE = COVARIATE_FIELDS["development_stage"]
_MAX_STAGE_LABELS_SHOWN = 5


def _explained_skip(item: str, pb: PseudobulkCounts, samples: Sequence[str]) -> str:
    """A dropped age covariate's reason, extended with how many donors had no age band and which labels they had.

    genomics.stats only knows that a value was blank; the labels behind the blanks live here. Nothing is imputed.
    """
    if not item.startswith(f"{_AGE_COVARIATE}:"):
        return item
    bands = pb.covariates.get(_AGE_COVARIATE, {})
    blank = [d for d in samples if not bands.get(d, "")]
    if not blank:
        return item
    by_label: dict[str, int] = {}
    for donor in blank:
        label = pb.stage_labels.get(donor, "")
        by_label[label] = by_label.get(label, 0) + 1
    parts: list[str] = []
    for label, count in sorted(by_label.items(), key=lambda kv: (-kv[1], kv[0]))[:_MAX_STAGE_LABELS_SHOWN]:
        shown = repr(label[:60]) if label else "no single stage (missing or inconsistent across its cells)"
        parts.append(f"{count} donor(s) with {shown}")
    more = len(by_label) - _MAX_STAGE_LABELS_SHOWN
    tail = f"; and {more} more label(s)" if more > 0 else ""
    return (f"{item}: {len(blank)} of {len(samples)} donors had a development_stage that gives no age band, "
            f"so age was not used rather than imputed: {'; '.join(parts)}{tail}")


def composition_caveat_reason(*, available: bool, exploratory: bool, moved: bool, tested: bool) -> str:
    """Why a DE claim about this cell type must carry a composition caveat, or '' when composition cleared it.

    Only a non-exploratory composition test that gave a p-value and found no shift lifts the caveat (contract 17.8
    item 2): absent (for example a single-cell-type file), exploratory (below the composition donor floor, which is
    higher than pseudobulk's), no p-value, or moved all require it.
    """
    if not available:
        return CAVEAT_ABSENT
    if exploratory:
        return CAVEAT_EXPLORATORY
    if not tested:
        return CAVEAT_NO_P_VALUE
    if moved:
        return CAVEAT_MOVED
    return ""


def caveat_example(reason: str) -> str:
    """An accepted wording for a composition caveat with this reason (always contains 'composition')."""
    return f"{reason}, so the difference {GUARD_BOTH_MOVE}"


def composition_guard(
    de: DEResult, cell_type: str, composition: CompositionResult | None, unavailable_reason: str = ""
) -> dict[str, Any]:
    """The biology guard: the composition row for this cell type beside the DE result, and the caveat it demands.

    `genes` names the genes that differ while composition also moved (they need the exact GUARD_BOTH_MOVE wording);
    `caveat_required` says whether every DE claim about this cell type needs a composition caveat at all.
    """
    row = composition.row_for(cell_type) if composition is not None else None
    if row is None:
        reason = unavailable_reason or "this cell type has no composition row"
        caveat = composition_caveat_reason(available=False, exploratory=False, moved=False, tested=False)
        return {"composition_available": False, "reason": reason, "note": GUARD_NO_COMPOSITION, "genes": {},
                "composition_exploratory": False, "composition_tested": False, "composition_moved": False,
                "caveat_required": True, "caveat_reason": caveat, "caveat_wording": caveat_example(caveat)}
    tested = (not row.exploratory) and row.fdr is not None and math.isfinite(row.fdr)  # a NaN FDR is no p-value
    caveat = composition_caveat_reason(available=True, exploratory=row.exploratory, moved=row.moved, tested=tested)
    genes = {
        gene.row_id or gene.symbol: (GUARD_BOTH_MOVE if gene.significant and row.moved else "")
        for gene in de.genes if gene.measured
    }
    if row.moved:
        note = f"A gene that differs while this cell type's donor fraction also differs {GUARD_BOTH_MOVE}."
    elif caveat:
        note = f"Composition did not clear this cell type: {caveat}. A DE claim must carry a composition caveat."
    else:
        note = "This cell type's donor fraction was tested and did not differ at the FDR level used."
    return {
        "composition_available": True,
        "cell_type": cell_type,
        "composition_row": row.model_dump(),
        "composition_moved": row.moved,
        "composition_exploratory": row.exploratory,
        "composition_tested": tested,
        "genes": {k: v for k, v in genes.items() if v},
        "caveat_required": bool(caveat),
        "caveat_reason": caveat,
        "caveat_wording": caveat_example(caveat) if caveat else "",
        "note": note,
    }
