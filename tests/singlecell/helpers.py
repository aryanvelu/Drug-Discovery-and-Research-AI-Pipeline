"""Builders for the single-cell tests: CELLxGENE curation records, synthetic H5AD files, HGNC/GTEx answers.

Nothing here touches the network. H5AD files are tiny, written with anndata into `tmp_path`, and shaped like
the real SEA-AD files described in contract 15.5 and `singlecell/load.py`: var index = unversioned (or
versioned) Ensembl id, `feature_name` = symbol, MT- genes for the mitochondrial fraction, integer counts in
`raw.X` (or `X`), obs fields `donor_id`, `cell_type`, `disease`, `is_primary_data`.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import anndata
import httpx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from bioagents.singlecell.catalogue import ScDataset
from bioagents.singlecell.licences import SEA_AD_COLLECTION_ID

ASSET_HOST = "datasets.cellxgene.cziscience.com"
API_HOST = "api.cellxgene.cziscience.com"

UNLISTED_COLLECTION_ID = "0b9d8a04-bb9d-44da-aa27-705bb65b54eb"
DATASET_ID = "11111111-2222-4333-8444-555555555555"
VERSION_ID = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
OTHER_VERSION_ID = "99999999-8888-4777-8666-555555555555"

APOE_ENSEMBL = "ENSG00000130203"
TREM2_ENSEMBL = "ENSG00000095970"
MAPT_ENSEMBL = "ENSG00000186868"
DECOY_ENSEMBL = "ENSG00000999999"  # carries feature_name "APOE" in the decoy files: never matched by symbol
MT_CO1_ENSEMBL = "ENSG00000198804"
MT_CO3_ENSEMBL = "ENSG00000198938"

HGNC_GENES: dict[str, tuple[str, str]] = {
    "APOE": ("HGNC:613", APOE_ENSEMBL),
    "TREM2": ("HGNC:17761", TREM2_ENSEMBL),
    "MAPT": ("HGNC:6893", MAPT_ENSEMBL),
}

# 12.7 word check plus the 15.0 additions, case-insensitive.
BANNED_RE = (
    r"\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*"
    r"|pathogenic|benign|causal|causes|regulates|damaging)\b"
)


def asset_url(version_id: str = VERSION_ID) -> str:
    return f"https://{ASSET_HOST}/{version_id}.h5ad"


def make_dataset(
    *,
    collection_id: str = SEA_AD_COLLECTION_ID,
    dataset_id: str = DATASET_ID,
    version_id: str = VERSION_ID,
    url: str | None = None,
    h5ad_bytes: int = 1000,
    licence: str | None = None,
    commercial_use_ok: bool = False,
    primary_cell_count: int | None = None,
    title: str = "Microglia-PVM - MTG: SEA-AD",
) -> ScDataset:
    """A ScDataset built directly (bypassing the catalogue), so a test can lie about any field."""
    from bioagents.singlecell.licences import licence_for

    text, ok = licence_for(collection_id)
    return ScDataset(
        dataset_id=dataset_id,
        dataset_version_id=version_id,
        collection_id=collection_id,
        title=title,
        cell_count=100,
        donor_count=3,
        tissues=["middle temporal gyrus"],
        diseases=["dementia", "normal"],
        assays=["10x 3' v3"],
        h5ad_url=url if url is not None else asset_url(version_id),
        h5ad_bytes=h5ad_bytes,
        licence=licence if licence is not None else text,
        commercial_use_ok=commercial_use_ok if licence is not None else ok,
        citation="Publication: https://doi.org/10.0000/example",
        schema_version="7.1.0",
        primary_cell_count=primary_cell_count,
        cell_types=["microglial cell"],
    )


def _terms(labels: Sequence[str]) -> list[dict[str, str]]:
    return [{"label": label, "ontology_term_id": f"X:{i:07d}"} for i, label in enumerate(labels)]


def cxg_record(
    *,
    dataset_id: str = DATASET_ID,
    version_id: str = VERSION_ID,
    collection_id: str = SEA_AD_COLLECTION_ID,
    title: str = "Microglia-PVM - MTG: SEA-AD",
    filesize: int = 1000,
    url: str | None = None,
    cell_count: int = 100,
    primary_cell_count: int | None = 100,
    donors: Sequence[str] = ("D1", "D2", "D3"),
    diseases: Sequence[str] = ("dementia", "normal"),
    tissues: Sequence[str] = ("middle temporal gyrus",),
    cell_types: Sequence[str] = ("microglial cell",),
    organism: str = "Homo sapiens",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One record of `GET /curation/v1/datasets`, with the fields the catalogue reads (contract 15.5)."""
    record: dict[str, Any] = {
        "collection_id": collection_id,
        "dataset_id": dataset_id,
        "dataset_version_id": version_id,
        "title": title,
        "cell_count": cell_count,
        "primary_cell_count": primary_cell_count,
        "is_primary_data": [bool(primary_cell_count)],
        "donor_id": list(donors),
        "disease": _terms(diseases),
        "tissue": _terms(tissues),
        "assay": _terms(["10x 3' v3"]),
        "cell_type": _terms(cell_types),
        "organism": _terms([organism]),
        "schema_version": "7.1.0",
        "citation": "Publication: https://doi.org/10.0000/example",
        "tombstone": False,
        "assets": [
            {"filetype": "RDS", "filesize": 5, "url": f"https://{ASSET_HOST}/{version_id}.rds"},
            {"filetype": "H5AD", "filesize": filesize, "url": url if url is not None else asset_url(version_id)},
        ],
    }
    record.update(extra or {})
    return record


def json_response(payload: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(payload).encode("utf-8"),
                          headers={"content-type": "application/json"})


# --------------------------------------------------------------------------- HGNC / GTEx


def hgnc_doc(symbol: str) -> dict[str, Any]:
    hgnc_id, ensembl = HGNC_GENES[symbol]
    return {"hgnc_id": hgnc_id, "symbol": symbol, "ensembl_gene_id": ensembl, "prev_symbol": [], "alias_symbol": []}


def hgnc_handler(request: httpx.Request) -> httpx.Response:
    """Answer HGNC fetch/search calls for the genes in HGNC_GENES; anything else is 'not found' (empty docs)."""
    parts = [unquote(p) for p in request.url.path.strip("/").split("/")]
    docs: list[dict[str, Any]] = []
    if len(parts) == 3 and parts[0] == "fetch":
        field, value = parts[1], parts[2]
        for symbol, (hgnc_id, ensembl) in HGNC_GENES.items():
            if (field == "symbol" and value == symbol) or (field == "hgnc_id" and value == hgnc_id) or (
                field == "ensembl_gene_id" and value == ensembl
            ):
                docs.append(hgnc_doc(symbol))
    return json_response({"responseHeader": {"status": 0}, "response": {"numFound": len(docs), "docs": docs}})


def gtex_sn_payload(rows: Sequence[tuple[str, str, int, int]] = ()) -> dict[str, Any]:
    """singleNucleusGeneExpression answer: (tissue, cellType, nonzero count, numZeros) rows."""
    by_tissue: dict[str, list[dict[str, Any]]] = {}
    for tissue, cell_type, nonzero, zeros in rows:
        by_tissue.setdefault(tissue, []).append({
            "cellType": cell_type, "count": nonzero, "numZeros": zeros,
            "meanWithZeros": 0.5, "meanWithoutZeros": 1.2, "medianWithZeros": 0.0, "medianWithoutZeros": 1.0,
        })
    return {"data": [{"tissueSiteDetailId": t, "unit": "log(CP10K)", "cellTypes": c} for t, c in by_tissue.items()]}


# --------------------------------------------------------------------------- synthetic H5AD


FILLER = [f"ENSG00000{100000 + i:06d}" for i in range(6)]
DEFAULT_GENES = [APOE_ENSEMBL, TREM2_ENSEMBL, *FILLER, MT_CO1_ENSEMBL, MT_CO3_ENSEMBL]
DEFAULT_SYMBOLS = ["APOE", "TREM2", *[f"FILL{i}" for i in range(6)], "MT-CO1", "MT-CO3"]


def build_adata(
    *,
    donors: Sequence[Any],
    cell_types: Sequence[str] | None = None,
    diseases: Sequence[str] | None = None,
    primary: Sequence[bool] | None = None,
    counts: np.ndarray | None = None,
    var_ids: Sequence[str] = DEFAULT_GENES,
    symbols: Sequence[str] | None = DEFAULT_SYMBOLS,
    raw_counts: np.ndarray | None = None,
    x_values: np.ndarray | None = None,
    use_raw: bool = True,
    seed: int = 1,
    uns: Mapping[str, Any] | None = None,
) -> anndata.AnnData:
    """An AnnData shaped like a CELLxGENE H5AD.

    By default: integer Poisson counts in `raw.X`, and `X` holding a float "authors' normalisation" (so a
    test can tell which matrix was read). With `use_raw=False` the counts are in `X` and there is no raw.
    """
    n = len(donors)
    rng = np.random.default_rng(seed)
    if counts is None:
        counts = rng.poisson(3.0, size=(n, len(var_ids))).astype(np.float32)
        counts[:, 0] = np.where(np.arange(n) % 2 == 0, counts[:, 0], 0)  # APOE zero in half the cells
    obs = pd.DataFrame(
        {
            "donor_id": pd.Categorical(list(donors)),
            "cell_type": pd.Categorical(list(cell_types) if cell_types is not None else ["microglial cell"] * n),
            "disease": pd.Categorical(list(diseases) if diseases is not None else
                                      ["dementia" if i % 2 == 0 else "normal" for i in range(n)]),
            "is_primary_data": np.asarray(list(primary) if primary is not None else [True] * n, dtype=bool),
            "sex": pd.Categorical(["female"] * n),
        },
        index=[f"cell{i:05d}" for i in range(n)],
    )
    var = pd.DataFrame(index=pd.Index(list(var_ids), dtype=str))
    if symbols is not None:
        var["feature_name"] = list(symbols)
    if use_raw:
        raw_matrix = counts if raw_counts is None else raw_counts
        x = x_values if x_values is not None else (np.asarray(raw_matrix, dtype=np.float32) * 0.37 + 0.11)
        adata = anndata.AnnData(X=sp.csr_matrix(x.astype(np.float32)), obs=obs, var=var)
        adata.raw = anndata.AnnData(X=sp.csr_matrix(np.asarray(raw_matrix, dtype=np.float32)), obs=obs, var=var)
    else:
        matrix = counts if x_values is None else x_values
        adata = anndata.AnnData(X=sp.csr_matrix(np.asarray(matrix, dtype=np.float32)), obs=obs, var=var)
    adata.uns["schema_version"] = "7.1.0"
    adata.uns["title"] = "Synthetic test slice"
    for key, value in (uns or {}).items():
        adata.uns[key] = value
    return adata


def write_h5ad(path: Path, **kwargs: Any) -> Path:
    """Write `build_adata(**kwargs)` to `path` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    build_adata(**kwargs).write_h5ad(path)
    return path


def donors_of(sizes: Mapping[str, int]) -> list[str]:
    """['D1', 'D1', ..., 'D2', ...] from {'D1': n1, 'D2': n2}."""
    out: list[str] = []
    for donor, size in sizes.items():
        out.extend([donor] * size)
    return out
