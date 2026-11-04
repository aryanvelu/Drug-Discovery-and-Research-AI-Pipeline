"""Cell-type composition per donor, and a donor-level case versus control test (contract 15.6).

What is computed, and why it is done this way:

* Fractions come from the obs table of the WHOLE file (every usable cell of every donor), never from the
  down-sampled slice: down-sampling is proportional per donor, not per cell type, but a donor's fractions must
  not depend on a sampling seed. Usable cells are primary cells when the file has any, else every cell
  (contract 15.9, single dataset only).
* A donor's fraction of a cell type is its cells of that author `cell_type` label divided by all its usable
  cells in THIS file. These are sampled fractions, not tissue fractions: dissection, nuclei isolation, sorting
  and the authors' selection of which cells went into this file all shape them.
* The test is two-sided Mann-Whitney on donor fractions (donors are the replicates, never cells), one test per
  cell type, Benjamini-Hochberg across cell types (statsmodels). Fewer than `RANK_TEST_MIN_PER_GROUP` (8)
  donors in a group makes the result "exploratory": medians are shown, no p-value is reported. Below
  `Settings.sc_min_donors_per_group` donors nothing is computed.
* A file holding a single author cell type cannot support any composition test (every fraction is 1). Each
  SEA-AD per-cell-type file is such a file, or close to one; combining several per-cell-type files of the same
  donors would be combining datasets, which contract 15.9 refuses unless every cell is primary, and which v1
  does not do at all because only one file can hold every cell of a donor.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests

from bioagents.config import Settings
from bioagents.genomics.stats import DERIVED_FROM, EVIDENCE_TIER, RANK_TEST_MIN_PER_GROUP, TIER_NOTE
from bioagents.singlecell.load import _check_obs, _column_as_str, primary_cell_mask, primary_note

logger = logging.getLogger(__name__)

ALPHA = 0.05  # the same FDR level genomics.stats.de_rnaseq_counts uses by default
MAX_DONORS_REPORTED = 200

SAMPLED_FRACTION_WARNING = (
    "These are sampled fractions, not tissue fractions: they are shares of the cells deposited in this file, "
    "shaped by dissection, nuclei isolation, sorting and the authors' choice of which cells this file holds."
)
COMPOSITION_METHOD = (
    "Per donor: cells of each author cell_type label / all usable cells of that donor in this file, counted "
    "over every cell before any down-sampling. Two-sided Mann-Whitney on donor fractions per cell type "
    "(donors are the replicates, never cells), Benjamini-Hochberg across cell types."
)
SEPARATE_NOTE = "Composition is reported separately from expression and is never folded into a DE result."


class CompositionRefused(ValueError):
    """The loaded data cannot support a composition test (one cell type, too few donors, mixed labels...)."""


class CompositionRow(BaseModel):
    """One author cell type: donor fractions in each group and the donor-level test."""

    cell_type: str
    n_case_donors: int
    n_control_donors: int
    case_median_fraction: float
    control_median_fraction: float
    case_mean_fraction: float
    control_mean_fraction: float
    statistic: float | None = None
    p_value: float | None = None
    fdr: float | None = None
    exploratory: bool = False
    moved: bool = False  # FDR at or below ALPHA in a non-exploratory test


class CompositionResult(BaseModel):
    """A composition result for one dataset: our statistic, so computational_prediction derived from database."""

    status: str = "ok"
    evidence_tier: str = EVIDENCE_TIER
    derived_from: str = DERIVED_FROM
    dataset_id: str
    case_label: str
    control_label: str
    n_case: int
    n_control: int
    method: str = COMPOSITION_METHOD
    alpha: float = ALPHA
    exploratory: bool = False
    primary_data: bool
    primary_note: str
    rows: list[CompositionRow] = Field(default_factory=list)
    per_donor: list[dict[str, Any]] = Field(default_factory=list)
    excluded_donors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def row_for(self, cell_type: str) -> CompositionRow | None:
        """The row for one cell type label, or None when it is not in this result."""
        return next((row for row in self.rows if row.cell_type == cell_type), None)


def donor_labels(obs: pd.DataFrame, mask: np.ndarray) -> tuple[dict[str, str], list[str]]:
    """Each donor's single disease label (verbatim), and the donors whose cells carry more than one label."""
    donors = _column_as_str(obs, "donor_id")[mask]
    diseases = _column_as_str(obs, "disease")[mask]
    seen: dict[str, set[str]] = {}
    for donor, disease in zip(donors, diseases, strict=True):
        if donor:
            seen.setdefault(donor, set()).add(disease)
    single = {d: next(iter(v)) for d, v in seen.items() if len(v) == 1}
    mixed = sorted(d for d, v in seen.items() if len(v) > 1)
    return single, mixed


def cell_type_counts(obs: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Donors x author cell types: cell counts over every usable cell with a donor id, and primary_data."""
    _check_obs(obs)
    mask, primary_data = primary_cell_mask(obs)
    donors = _column_as_str(obs, "donor_id")
    mask = mask & (donors != "")
    labels = _column_as_str(obs, "cell_type")
    table = pd.crosstab(pd.Series(donors[mask], name="donor_id"), pd.Series(labels[mask], name="cell_type"))
    return table, primary_data


def _check_groups(
    groups: dict[str, str], case_label: str, control_label: str, floor: int
) -> tuple[list[str], list[str]]:
    """Case and control donors; refuses when a label is absent or a group is below the floor."""
    if case_label == control_label:
        raise CompositionRefused("Refused: case and control labels must differ")
    present = sorted(set(groups.values()))
    for label in (case_label, control_label):
        if label not in present:
            raise CompositionRefused(
                f"Refused: disease label {label!r} is not present (labels as stated: {', '.join(present[:10])})"
            )
    case = sorted(d for d, label in groups.items() if label == case_label)
    control = sorted(d for d, label in groups.items() if label == control_label)
    for role, members in (("case", case), ("control", control)):
        if len(members) < floor:
            raise CompositionRefused(
                f"Refused: the {role} group has {len(members)} donor(s) after exclusions; the floor is {floor} "
                "donors per group (Settings.sc_min_donors_per_group)"
            )
    return case, control


def _finite(value: float) -> float | None:
    """A JSON-safe float (NaN and infinity become None)."""
    return float(value) if math.isfinite(value) else None


def composition_test(
    counts: pd.DataFrame,
    groups: dict[str, str],
    *,
    case_label: str,
    control_label: str,
    dataset_id: str,
    primary_data: bool,
    settings: Settings,
    excluded: Sequence[str] = (),
) -> CompositionResult:
    """Mann-Whitney on donor fractions per cell type, BH across cell types; exploratory below 8 donors a group."""
    if counts.shape[1] < 2:
        only = ", ".join(str(c) for c in counts.columns) or "(none)"
        raise CompositionRefused(
            f"Refused: this file holds one author cell type ({only}), so every donor's fraction is 1 and no "
            "composition test is possible. A composition test needs one file that holds several cell types for "
            "the same donors. Combining several per-cell-type files is combining datasets, which is refused "
            "unless every cell is primary (contract 15.9), and v1 never does it because only a single file can "
            "hold every cell of a donor."
        )
    min_cells = settings.sc_min_cells_per_pseudobulk
    totals = counts.sum(axis=1)
    small = sorted(str(d) for d in totals.index[totals < min_cells])
    usable = counts.loc[(totals >= min_cells) & counts.index.isin(list(groups))]
    kept_groups = {str(d): groups[str(d)] for d in usable.index}
    case, control = _check_groups(kept_groups, case_label, control_label, settings.sc_min_donors_per_group)
    fractions = usable.div(usable.sum(axis=1), axis=0)
    exploratory = min(len(case), len(control)) < RANK_TEST_MIN_PER_GROUP
    rows = [_row(fractions, str(cell_type), case, control, exploratory) for cell_type in fractions.columns]
    tested = [i for i, row in enumerate(rows) if row.p_value is not None]
    if tested:
        adjusted = multipletests([rows[i].p_value for i in tested], method="fdr_bh")[1]
        for i, q in zip(tested, adjusted, strict=True):
            rows[i].fdr = _finite(float(q))
            rows[i].moved = bool(rows[i].fdr is not None and rows[i].fdr <= ALPHA)
    warnings_out = [SAMPLED_FRACTION_WARNING]
    if exploratory:
        warnings_out.append(
            f"exploratory: a group has fewer than {RANK_TEST_MIN_PER_GROUP} donors ({len(case)} case, "
            f"{len(control)} control), so no p-value is reported; the medians are descriptive only"
        )
    if small:
        warnings_out.append(f"{len(small)} donor(s) with fewer than {min_cells} cells in this file were left out")
    if excluded:
        warnings_out.append(f"{len(excluded)} donor(s) carry more than one disease label and were left out")
    per_donor = [
        {"donor_id": str(d), "group": kept_groups[str(d)], "n_cells": int(usable.loc[d].sum()),
         "fractions": {str(c): round(float(fractions.loc[d, c]), 6) for c in fractions.columns}}
        for d in [*case, *control]
    ][:MAX_DONORS_REPORTED]
    return CompositionResult(
        dataset_id=dataset_id,
        case_label=case_label,
        control_label=control_label,
        n_case=len(case),
        n_control=len(control),
        exploratory=exploratory,
        primary_data=primary_data,
        primary_note=primary_note(primary_data),
        rows=rows,
        per_donor=per_donor,
        excluded_donors=sorted({*small, *excluded}),
        warnings=warnings_out,
        notes=[SEPARATE_NOTE, TIER_NOTE],
    )


def _row(fractions: pd.DataFrame, cell_type: str, case: list[str], control: list[str], exploratory: bool) -> CompositionRow:
    """Donor fractions of one cell type in each group, with the Mann-Whitney test unless exploratory."""
    left = fractions.loc[case, cell_type].to_numpy(dtype=float)
    right = fractions.loc[control, cell_type].to_numpy(dtype=float)
    statistic = p_value = None
    constant = bool(np.all(left == left[0]) and np.all(right == right[0]) and left[0] == right[0])
    if not exploratory and not constant:
        result = sp_stats.mannwhitneyu(left, right, alternative="two-sided")
        statistic, p_value = _finite(float(result.statistic)), _finite(float(result.pvalue))
    return CompositionRow(
        cell_type=cell_type,
        n_case_donors=len(case),
        n_control_donors=len(control),
        case_median_fraction=float(np.median(left)),
        control_median_fraction=float(np.median(right)),
        case_mean_fraction=float(np.mean(left)),
        control_mean_fraction=float(np.mean(right)),
        statistic=statistic,
        p_value=p_value,
        exploratory=exploratory,
    )


def composition_from_obs(
    obs: pd.DataFrame, *, case_label: str, control_label: str, dataset_id: str, settings: Settings
) -> CompositionResult:
    """Composition test from a whole file's obs table (every usable cell, before any down-sampling)."""
    counts, primary_data = cell_type_counts(obs)
    mask, _ = primary_cell_mask(obs)
    groups, mixed = donor_labels(obs, mask)
    return composition_test(
        counts, groups, case_label=case_label, control_label=control_label, dataset_id=dataset_id,
        primary_data=primary_data, settings=settings, excluded=mixed,
    )


def composition_from_file(
    path: Path, *, case_label: str, control_label: str, dataset_id: str, settings: Settings
) -> CompositionResult:
    """Read only the obs table of an H5AD file (backed, no matrix) and run the composition test."""
    adata = anndata.read_h5ad(Path(path), backed="r")
    try:
        obs = adata.obs.copy()
    finally:
        adata.file.close()
    result = composition_from_obs(
        obs, case_label=case_label, control_label=control_label, dataset_id=dataset_id, settings=settings
    )
    logger.info("composition: %d cell types, %d case and %d control donors", len(result.rows), result.n_case,
                result.n_control)
    return result
