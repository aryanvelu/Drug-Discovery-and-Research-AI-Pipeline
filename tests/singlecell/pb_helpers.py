"""Builders for the donor-level (piece 5.6) single-cell tests: synthetic H5AD files with known donor structure.

Each file is written into `tmp_path` with anndata, shaped like a CELLxGENE file (contract 15.5): integer counts in
`raw.X`, a float "authors' normalisation" in `X`, var index = unversioned Ensembl ids, `feature_name` = symbol, and
obs `donor_id`, `cell_type`, `disease`, `is_primary_data`, `sex`, `development_stage`.

Nothing here touches the network.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from tests.singlecell.helpers import APOE_ENSEMBL, MAPT_ENSEMBL, TREM2_ENSEMBL

NON_PRIMARY_NOTE = "cells are a subset of a larger primary dataset; not combinable with other datasets"

N_FILLER = 37
FILLER_IDS = [f"ENSG00000{300000 + i:06d}" for i in range(N_FILLER)]
GENE_IDS = [APOE_ENSEMBL, TREM2_ENSEMBL, MAPT_ENSEMBL, *FILLER_IDS]
GENE_SYMBOLS = ["APOE", "TREM2", "MAPT", *[f"FILL{i}" for i in range(N_FILLER)]]


@dataclass
class Donor:
    """One donor: its disease label, how many cells of each author cell type, and optional per-donor fields."""

    donor_id: str
    disease: str
    cells: Mapping[str, int]
    sex: str = "female"
    stage: str = "80-year-old stage"
    primary: bool = True
    # Optional per-cell overrides (length = total cells of this donor), for mixed-label and covariate attacks.
    cell_diseases: Sequence[str] | None = None
    cell_sexes: Sequence[str] | None = None
    cell_primary: Sequence[bool] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def poisson_counts(
    donors: Sequence[Donor],
    *,
    seed: int = 7,
    case_label: str = "dementia",
    effects: Mapping[str, float] | None = None,
    donor_sd: float = 0.15,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """(cells x genes integer counts, per-cell obs rows) with a multiplicative effect on case donors' genes."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(2.0, 9.0, size=len(GENE_IDS))
    effect_vec = np.ones(len(GENE_IDS))
    for gene, fold in (effects or {}).items():
        effect_vec[GENE_IDS.index(gene)] = fold
    rows: list[np.ndarray] = []
    obs: list[dict[str, Any]] = []
    for donor in donors:
        donor_factor = np.exp(rng.normal(0.0, donor_sd, size=len(GENE_IDS)))
        mu = base * donor_factor * (effect_vec if donor.disease == case_label else 1.0)
        index = 0
        for cell_type, n in donor.cells.items():
            for _ in range(n):
                rows.append(rng.poisson(mu))
                obs.append(_obs_row(donor, cell_type, index))
                index += 1
    return np.asarray(rows, dtype=np.float32), obs


def _obs_row(donor: Donor, cell_type: str, index: int) -> dict[str, Any]:
    return {
        "donor_id": donor.donor_id,
        "cell_type": cell_type,
        "disease": donor.cell_diseases[index] if donor.cell_diseases is not None else donor.disease,
        "is_primary_data": bool(donor.cell_primary[index]) if donor.cell_primary is not None else donor.primary,
        "sex": donor.cell_sexes[index] if donor.cell_sexes is not None else donor.sex,
        "development_stage": donor.stage,
    }


def obs_rows(donors: Sequence[Donor]) -> list[dict[str, Any]]:
    """Per-cell obs rows for these donors, in the same order `poisson_counts` lays cells out."""
    out: list[dict[str, Any]] = []
    for donor in donors:
        index = 0
        for cell_type, n in donor.cells.items():
            for _ in range(n):
                out.append(_obs_row(donor, cell_type, index))
                index += 1
    return out


def build(
    counts: np.ndarray,
    obs_list: Sequence[Mapping[str, Any]],
    *,
    gene_ids: Sequence[str] = GENE_IDS,
    symbols: Sequence[str] = GENE_SYMBOLS,
) -> anndata.AnnData:
    """An AnnData with integer counts in raw.X and a float normalisation in X."""
    frame = pd.DataFrame(list(obs_list))
    obs = pd.DataFrame(
        {
            "donor_id": pd.Categorical(frame["donor_id"].astype(str)),
            "cell_type": pd.Categorical(frame["cell_type"].astype(str)),
            "disease": pd.Categorical(frame["disease"].astype(str)),
            "is_primary_data": frame["is_primary_data"].to_numpy(dtype=bool),
            "sex": pd.Categorical(frame["sex"].astype(str)),
            "development_stage": pd.Categorical(frame["development_stage"].astype(str)),
        },
        index=[f"cell{i:06d}" for i in range(len(frame))],
    )
    var = pd.DataFrame({"feature_name": list(symbols)}, index=pd.Index(list(gene_ids), dtype=str))
    raw = sp.csr_matrix(np.asarray(counts, dtype=np.float32))
    adata = anndata.AnnData(X=sp.csr_matrix(raw.multiply(0.37).astype(np.float32)), obs=obs, var=var)
    adata.raw = anndata.AnnData(X=raw, obs=obs, var=var)
    adata.uns["schema_version"] = "7.1.0"
    adata.uns["title"] = "Synthetic donor-level slice"
    return adata


def write(path: Path, adata: anndata.AnnData) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return path


def write_donor_file(path: Path, donors: Sequence[Donor], **kwargs: Any) -> Path:
    """Poisson counts for these donors, written to `path`."""
    counts, obs = poisson_counts(donors, **kwargs)
    return write(path, build(counts, obs))


def standard_donors(
    n_case: int = 6,
    n_control: int = 6,
    *,
    cells: Mapping[str, int] | None = None,
    case_label: str = "dementia",
    control_label: str = "normal",
) -> list[Donor]:
    """n_case + n_control donors with alternating sex, each with `cells` of each author cell type."""
    per = dict(cells or {"microglial cell": 20, "astrocyte": 15})
    donors = [Donor(f"C{i:02d}", case_label, per, sex="female" if i % 2 else "male",
                    stage=f"{70 + i}-year-old stage") for i in range(n_case)]
    donors += [Donor(f"N{i:02d}", control_label, per, sex="male" if i % 2 else "female",
                     stage=f"{71 + i}-year-old stage") for i in range(n_control)]
    return donors


def permuted_counts(donors: Sequence[Donor], *, seed: int = 3) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Every cell is a random permutation of one fixed all-positive vector.

    So every cell has the same total count and the same number of detected genes: the MAD of both QC metrics is
    0 and no cell is flagged, which makes the expected per-donor sums exactly computable here. Cells still differ
    gene by gene, so a sum over a down-sampled subset of a donor's cells differs from the sum over all of them.
    """
    rng = np.random.default_rng(seed)
    vector = rng.integers(1, 30, size=len(GENE_IDS)).astype(np.float32)
    obs = obs_rows(donors)
    counts = np.asarray([rng.permutation(vector) for _ in obs], dtype=np.float32)
    return counts, obs
