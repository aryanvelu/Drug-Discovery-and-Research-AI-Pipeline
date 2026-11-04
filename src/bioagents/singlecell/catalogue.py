"""CELLxGENE Discover dataset discovery (contract 15.5).

Verified live 2026-11-03 (not from memory):

* `GET https://api.cellxgene.cziscience.com/curation/v1/datasets` answers 200 with a JSON list of every public
  dataset (2,269 records, 9.9 MB, under the shared client's 32 MB cap). Each record carries `collection_id`,
  `dataset_id`, `dataset_version_id`, `title`, `cell_count`, `primary_cell_count`, `is_primary_data`,
  `donor_id` (list), `disease`/`tissue`/`assay`/`cell_type`/`organism` (lists of `{label, ontology_term_id}`),
  `schema_version`, `citation`, `tombstone` and `assets` (list of `{filetype, filesize, url}`). The endpoint
  takes no filter parameters, so filtering is done here, on exact labels.
* `GET /curation/v1/collections/{collection_id}` returns the same dataset fields under `datasets[]`.
* There is NO licence field on either: the licence comes from `licences.py`.
* Every H5AD asset URL in the index is on `datasets.cellxgene.cziscience.com` (2,313 of 2,313 assets); a
  HEAD on one answers 200 directly from S3/CloudFront with `content-length` equal to the declared `filesize`.
* Disease labels can be compound, for example "dementia || Alzheimer disease". They are reported exactly as
  CELLxGENE states them; a filter matches a label or one of its " || " parts, never a reworded term.
* SEA-AD's per-cell-type datasets all have `is_primary_data = [False]` and `primary_cell_count = 0`: their
  cells are copies of the 50+ GB "Whole Taxonomy" files. `primary_cell_count` is therefore carried on
  `ScDataset` so a caller can see, before any download, that such a dataset may only be analysed on its own
  and never combined with another (contract 15.9).
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell.licences import is_approved, licence_for

logger = logging.getLogger(__name__)

CXG_API_HOST = "api.cellxgene.cziscience.com"
CXG_ASSET_HOST = "datasets.cellxgene.cziscience.com"
CXG_API_HOSTS: frozenset[str] = frozenset({CXG_API_HOST})
# Download hosts: only the asset host the API was seen to return (verified 2026-11-03).
CXG_ASSET_HOSTS: frozenset[str] = frozenset({CXG_ASSET_HOST})
DATASETS_URL = f"https://{CXG_API_HOST}/curation/v1/datasets"

MAX_RESULTS = 50
LABEL_SEPARATOR = " || "
HUMAN = "Homo sapiens"
INDEX_TTL_S = 7 * 24 * 3600.0  # the dataset index is re-read weekly; a dataset version itself never changes


class ScDataset(BaseModel):
    """One CELLxGENE dataset as discovery sees it, with the licence from our allow-list."""

    dataset_id: str
    dataset_version_id: str
    collection_id: str
    title: str
    cell_count: int
    donor_count: int
    tissues: list[str]
    diseases: list[str]
    assays: list[str]
    h5ad_url: str
    h5ad_bytes: int
    licence: str
    commercial_use_ok: bool
    citation: str
    # Additions beyond the contract's field list (reported): needed for provenance and for refusing early.
    schema_version: str = ""
    primary_cell_count: int | None = None
    cell_types: list[str] = []


def make_cellxgene_client(
    cache_dir: Path,
    *,
    transport: Any = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    ttl_s: float | None = INDEX_TTL_S,
    sleep: Callable[[float], None] | None = None,
) -> GenomicsHTTPClient:
    """A cached, retrying client that can reach the CELLxGENE curation API and nothing else."""
    kwargs: dict[str, Any] = {}
    if sleep is not None:
        kwargs["sleep"] = sleep
    return GenomicsHTTPClient(
        HttpCache(Path(cache_dir), ttl_s=ttl_s),
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        allowed_hosts=CXG_API_HOSTS,
        **kwargs,
    )


def _labels(value: Any) -> list[str]:
    """The `label` strings of a list of ontology terms, in order, without duplicates."""
    out: list[str] = []
    if not isinstance(value, list):
        return out
    for item in value:
        label = item.get("label") if isinstance(item, dict) else None
        if isinstance(label, str) and label and label not in out:
            out.append(label)
    return out


def _int(value: Any) -> int | None:
    """A JSON integer, or None for anything else (booleans included)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _h5ad_asset(record: dict[str, Any]) -> tuple[str, int] | None:
    """The H5AD asset's URL and declared size, taken from the API; None when missing or off the allowed host."""
    assets = record.get("assets")
    if not isinstance(assets, list):
        return None
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("filetype") != "H5AD":
            continue
        url, size = asset.get("url"), _int(asset.get("filesize"))
        if not isinstance(url, str) or size is None or size <= 0:
            return None
        parts = urlsplit(url)
        if parts.scheme != "https" or (parts.hostname or "").lower() not in CXG_ASSET_HOSTS:
            logger.warning("dataset %s has an H5AD asset on an unexpected host; skipped", record.get("dataset_id"))
            return None
        return url, size
    return None


def dataset_from_record(record: Any) -> ScDataset | None:
    """Build a ScDataset from one curation-API record; None for anything unusable (never guessed)."""
    if not isinstance(record, dict) or record.get("tombstone") is True:
        return None
    if HUMAN not in _labels(record.get("organism")):
        return None  # scope: human biology only
    ids = [record.get(key) for key in ("dataset_id", "dataset_version_id", "collection_id")]
    if not all(isinstance(value, str) and value for value in ids):
        return None
    cell_count = _int(record.get("cell_count"))
    asset = _h5ad_asset(record)
    if cell_count is None or asset is None:
        return None
    donors = record.get("donor_id")
    donor_count = len({d for d in donors if isinstance(d, str)}) if isinstance(donors, list) else 0
    licence, commercial_ok = licence_for(ids[2])
    schema = record.get("schema_version")
    return ScDataset(
        dataset_id=ids[0],
        dataset_version_id=ids[1],
        collection_id=ids[2],
        title=str(record.get("title") or ""),
        cell_count=cell_count,
        donor_count=donor_count,
        tissues=_labels(record.get("tissue")),
        diseases=_labels(record.get("disease")),
        assays=_labels(record.get("assay")),
        h5ad_url=asset[0],
        h5ad_bytes=asset[1],
        licence=licence,
        commercial_use_ok=commercial_ok,
        citation=str(record.get("citation") or ""),
        schema_version=schema if isinstance(schema, str) else "",
        primary_cell_count=_int(record.get("primary_cell_count")),
        cell_types=_labels(record.get("cell_type")),
    )


def catalogue_records(http: GenomicsHTTPClient) -> list[ScDataset]:
    """Every usable public human dataset from the curation API's dataset index (served from the cache)."""
    payload = http.get_json(DATASETS_URL)
    if not isinstance(payload, list):
        raise ValueError(f"{CXG_API_HOST} returned a dataset index that is not a list")
    datasets = [d for d in (dataset_from_record(r) for r in payload) if d is not None]
    logger.info("CELLxGENE index: %d records, %d usable human datasets", len(payload), len(datasets))
    return datasets


def label_matches(labels: list[str], wanted: str | None) -> bool:
    """True when `wanted` equals a label or one of its ' || ' parts (case-insensitive); None matches all."""
    if wanted is None:
        return True
    target = wanted.strip().casefold()
    for label in labels:
        parts = [label, *label.split(LABEL_SEPARATOR)]
        if any(part.strip().casefold() == target for part in parts):
            return True
    return False


def _sort_key(dataset: ScDataset) -> tuple[int, str, str]:
    """Approved licences first, then by title, then id: stable and explainable."""
    return (0 if is_approved(dataset.collection_id) else 1, dataset.title.casefold(), dataset.dataset_id)


def filter_datasets(
    datasets: list[ScDataset], *, tissue: str | None, disease: str | None, cell_type: str | None
) -> list[ScDataset]:
    """Datasets whose labels match every given filter exactly, sorted with approved licences first."""
    found = [
        d
        for d in datasets
        if label_matches(d.tissues, tissue) and label_matches(d.diseases, disease)
        and label_matches(d.cell_types, cell_type)
    ]
    return sorted(found, key=_sort_key)


def find_datasets(
    http: GenomicsHTTPClient,
    *,
    tissue: str | None,
    disease: str | None,
    cell_type: str | None,
    max_results: int = 20,
) -> list[ScDataset]:
    """Public human CELLxGENE datasets matching exact tissue, disease and cell-type labels."""
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results must be an integer from 1 to {MAX_RESULTS}")
    found = filter_datasets(catalogue_records(http), tissue=tissue, disease=disease, cell_type=cell_type)
    return found[:max_results]


def get_dataset(http: GenomicsHTTPClient, dataset_id: str) -> ScDataset | None:
    """One dataset by its dataset_id (or dataset_version_id); None when the index does not list it."""
    for dataset in catalogue_records(http):
        if dataset_id in (dataset.dataset_id, dataset.dataset_version_id):
            return dataset
    return None
