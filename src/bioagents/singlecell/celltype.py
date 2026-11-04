"""Gene expression per author cell type, and GTEx single-nucleus summaries (contract 15.5).

Cells are not replicates (Squair 2021, via scverse): every per-cell-type number here carries `n_donors` and the
per-donor values it summarises. Cell types are the dataset authors' `cell_type` labels, used as stated.

GTEx single-nucleus, verified live 2026-11-03 against the GTEx OpenAPI and real calls:

* `GET /api/v2/expression/singleNucleusGeneExpression?gencodeId=<id>&datasetId=gtex_snrnaseq_pilot&
  excludeDataArray=true` returns `data[]` per tissue with `cellTypes[]` of `{cellType, count, numZeros,
  meanWithZeros, meanWithoutZeros, medianWithZeros, medianWithoutZeros}` and `unit` "log(CP10K)". `count` is the
  number of nuclei with a non-zero value: count + numZeros equals `numCells` from the summary endpoint.
* The pilot covers 8 tissues (breast, oesophagus mucosa and muscularis, heart left ventricle, lung, skeletal
  muscle, prostate, skin) and NO brain tissue.
* Its gene ids are GENCODE v26, the same as `gtex_v8`: APOE answers as `ENSG00000130203.9` and returns nothing
  as `.10` (the v39 id). So the id is looked up with `genomics.ids.gtex_gencode_id(..., "gtex_v8")`.
* `singleNucleusGeneExpressionSummary` has no gene parameter (it lists cells per type), so it is not used here.
"""
from __future__ import annotations

import logging
from typing import Any

import anndata
import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GTEX_API_BASE, GeneIdentity, gtex_response_data
from bioagents.singlecell.qc import QC_PASS_COLUMN

logger = logging.getLogger(__name__)

GTEX_SN_URL = f"{GTEX_API_BASE}/expression/singleNucleusGeneExpression"
GTEX_SN_DATASET = "gtex_snrnaseq_pilot"
GTEX_SN_GENCODE_DATASET = "gtex_v8"  # the pilot's gene ids are GENCODE v26, as in gtex_v8 (verified)
GTEX_SN_TISSUES = (
    "Breast_Mammary_Tissue",
    "Esophagus_Mucosa",
    "Esophagus_Muscularis",
    "Heart_Left_Ventricle",
    "Lung",
    "Muscle_Skeletal",
    "Prostate",
    "Skin_Sun_Exposed_Lower_leg",
)


class CellTypeExpression(BaseModel):
    """One gene in one author cell type: cells, donors, fraction expressing, mean, and the per-donor values."""

    gene: str
    cell_type: str
    n_cells: int
    n_donors: int
    frac_expressing: float
    mean_log_norm: float
    per_donor_frac: dict[str, float]
    # Additions beyond the contract's field list (reported): the per-donor values behind every number.
    per_donor_mean_log_norm: dict[str, float] = {}
    per_donor_n_cells: dict[str, int] = {}


def find_gene_column(adata: anndata.AnnData, ensembl_id: str) -> int | None:
    """Column of a gene by its Ensembl id (version ignored); None when the slice does not list it."""
    wanted = (ensembl_id or "").strip().split(".", 1)[0].upper()
    if not wanted.startswith("ENSG"):
        return None
    for pos, value in enumerate(adata.var_names):
        if str(value).split(".", 1)[0].upper() == wanted:
            return pos
    return None


def _column(matrix: Any, pos: int) -> np.ndarray:
    """One column of a sparse or dense matrix as a 1-D float array."""
    col = matrix[:, pos]
    if sp.issparse(col):
        return np.asarray(col.toarray()).ravel().astype(float)
    return np.asarray(col).ravel().astype(float)


def gene_by_celltype(
    adata: anndata.AnnData, gene_identity: GeneIdentity, *, label_field: str = "cell_type"
) -> list[CellTypeExpression]:
    """Per author cell type: fraction of cells with counts > 0 and mean log-normalised value, with per-donor values.

    Uses QC-passing cells when QC has been run (the caller reports how many were excluded). Returns [] when
    the gene's Ensembl id is not in the slice: "not found in this source", which says nothing about expression.
    """
    if label_field not in adata.obs.columns:
        raise ValueError(f"obs has no field {label_field!r}")
    if "counts" not in adata.layers:
        raise ValueError("the slice has no 'counts' layer (load it with load_slice)")
    pos = find_gene_column(adata, gene_identity.ensembl_id)
    if pos is None:
        return []
    keep = np.ones(adata.n_obs, dtype=bool)
    if QC_PASS_COLUMN in adata.obs.columns:
        keep = adata.obs[QC_PASS_COLUMN].to_numpy(dtype=bool)
    counts = _column(adata.layers["counts"], pos)[keep]
    values = _column(adata.X, pos)[keep]
    labels = adata.obs[label_field].astype(str).to_numpy()[keep]
    donors = adata.obs["donor_id"].astype(str).to_numpy()[keep]
    expressing = counts > 0
    results: list[CellTypeExpression] = []
    for cell_type in sorted(set(labels)):
        rows = labels == cell_type
        donor_ids = sorted(set(donors[rows]))
        per_frac: dict[str, float] = {}
        per_mean: dict[str, float] = {}
        per_n: dict[str, int] = {}
        for donor in donor_ids:
            d_rows = rows & (donors == donor)
            per_n[donor] = int(d_rows.sum())
            per_frac[donor] = float(expressing[d_rows].mean())
            per_mean[donor] = float(values[d_rows].mean())
        results.append(
            CellTypeExpression(
                gene=gene_identity.symbol,
                cell_type=cell_type,
                n_cells=int(rows.sum()),
                n_donors=len(donor_ids),
                frac_expressing=float(expressing[rows].mean()),
                mean_log_norm=float(values[rows].mean()),
                per_donor_frac=per_frac,
                per_donor_mean_log_norm=per_mean,
                per_donor_n_cells=per_n,
            )
        )
    return results


class GtexNucleusCellType(BaseModel):
    """One GTEx single-nucleus cell type in one tissue, as GTEx reports it."""

    tissue_site_detail_id: str
    cell_type: str
    n_nuclei: int
    n_nuclei_nonzero: int
    frac_nonzero: float
    mean_with_zeros: float
    median_without_zeros: float
    unit: str


def gtex_single_nucleus_expression(http: GenomicsHTTPClient, gencode_id: str) -> list[GtexNucleusCellType]:
    """GTEx snRNA-seq pilot values for one versioned GENCODE v26 gene id; [] means not found in this source."""
    gene_id = (gencode_id or "").strip()
    if "." not in gene_id or not gene_id.upper().startswith("ENSG"):
        raise ValueError("gencode_id must be a versioned GENCODE id such as ENSG00000130203.9")
    payload = http.get_json(
        GTEX_SN_URL,
        {"gencodeId": gene_id, "datasetId": GTEX_SN_DATASET, "excludeDataArray": "true", "itemsPerPage": 250},
    )
    out: list[GtexNucleusCellType] = []
    for tissue in gtex_response_data(payload):
        site = tissue.get("tissueSiteDetailId")
        cell_types = tissue.get("cellTypes")
        if not isinstance(site, str) or not isinstance(cell_types, list):
            continue
        for entry in cell_types:
            row = _gtex_row(site, entry, str(tissue.get("unit") or ""))
            if row is not None:
                out.append(row)
    out.sort(key=lambda r: (r.tissue_site_detail_id, r.cell_type))
    return out


def _number(value: Any) -> float | None:
    """A JSON number as float, or None (booleans are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _gtex_row(site: str, entry: Any, unit: str) -> GtexNucleusCellType | None:
    """One cell-type entry, or None when a needed field is missing (never filled in)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("cellType"), str):
        return None
    nonzero, zeros = _number(entry.get("count")), _number(entry.get("numZeros"))
    mean, median = _number(entry.get("meanWithZeros")), _number(entry.get("medianWithoutZeros"))
    if nonzero is None or zeros is None or mean is None or median is None:
        return None
    total = int(nonzero + zeros)
    return GtexNucleusCellType(
        tissue_site_detail_id=site,
        cell_type=entry["cellType"],
        n_nuclei=total,
        n_nuclei_nonzero=int(nonzero),
        frac_nonzero=nonzero / total if total else 0.0,
        mean_with_zeros=mean,
        median_without_zeros=median,
        unit=unit,
    )
