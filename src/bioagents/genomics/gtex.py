"""GTEx Portal API v2 reads: tissue list and median gene expression (contract 13.1).

From `research/02-genomics-mrna-singlecell.md` (verified live 2026-10-29/30):

* Base `https://gtexportal.org/api/v2`; verified endpoints include `/expression/medianGeneExpression`
  and `/dataset/tissueSiteDetail`; datasets gtex_v8 (GENCODE v26), gtex_v10 (v39), gtex_v11 (v47).
* A gene lookup needs the versioned GENCODE id of that dataset; the wrong version silently returns an
  empty `data` list (see `ids.gtex_gencode_id`).
* GTEx donors are healthy post-mortem donors, so GTEx can describe baseline expression but can never
  answer "differentially expressed in disease Y". Every result here says so.
* Attribution required: "GTEx Portal" with the access date; no endorsement implied
  (https://gtexportal.org/home/license).

Tissue IDs are read from the API, never hard-coded, because only the display names were verified.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import (
    DEFAULT_GTEX_DATASET,
    GTEX_API_BASE,
    gtex_response_data,
    gtex_dataset_gencode_version,
)

logger = logging.getLogger(__name__)

MEDIAN_EXPRESSION_URL = f"{GTEX_API_BASE}/expression/medianGeneExpression"
TISSUE_SITE_URL = f"{GTEX_API_BASE}/dataset/tissueSiteDetail"

DONOR_NOTE = (
    "GTEx samples come from healthy post-mortem donors: this is baseline expression and is never "
    "evidence about a disease."
)
ATTRIBUTION = "Data source: GTEx Portal (https://gtexportal.org). No endorsement implied."
NOT_FOUND_NOTE = (
    "This gene id is not listed by that GTEx dataset: not found in this source, which does NOT mean "
    "the gene is not expressed."
)
MAX_TISSUE_FILTERS = 20


class TissueSite(BaseModel):
    """One GTEx tissue, with how many RNA-seq samples it has."""

    tissue_site_detail_id: str
    name: str
    rnaseq_samples: int | None = None


class TissueMedian(BaseModel):
    """Median expression of one gene in one tissue."""

    tissue_site_detail_id: str
    median: float
    unit: str = "TPM"


class GtexExpression(BaseModel):
    """Median expression of one gene across tissues, with the healthy-donor label attached."""

    dataset_id: str
    gencode_version: str
    gencode_id: str
    gtex_symbol: str = ""
    found: bool
    tissues: list[TissueMedian]
    donors: str = DONOR_NOTE
    attribution: str = ATTRIBUTION
    evidence_tier: Literal["database"] = "database"
    note: str = ""


def check_dataset_id(dataset_id: str) -> str:
    """One of the GTEx datasets we know the GENCODE release of; raises ValueError otherwise."""
    gtex_dataset_gencode_version(dataset_id)  # raises for anything not in the table
    return dataset_id


def tissue_sites(http: GenomicsHTTPClient, *, dataset_id: str = DEFAULT_GTEX_DATASET) -> list[TissueSite]:
    """All tissues of a GTEx dataset, as the API names them."""
    check_dataset_id(dataset_id)
    payload = http.get_json(TISSUE_SITE_URL, {"datasetId": dataset_id, "itemsPerPage": 200})
    sites: list[TissueSite] = []
    for entry in gtex_response_data(payload):
        site_id = entry.get("tissueSiteDetailId")
        if not isinstance(site_id, str) or not site_id:
            continue
        name = entry.get("tissueSiteDetail") or entry.get("tissueSiteDetailAbbr") or site_id
        sites.append(
            TissueSite(
                tissue_site_detail_id=site_id,
                name=str(name),
                rnaseq_samples=_sample_count(entry),
            )
        )
    return sites


def _sample_count(entry: dict[str, Any]) -> int | None:
    """RNA-seq sample count of a tissue entry, under whichever key the API used."""
    for key in ("rnaSeqSampleSummary", "rnaSeqSampleCount", "rnaSeqAndGenotypeSampleCount", "samplesCount"):
        value = entry.get(key)
        if isinstance(value, dict):
            value = value.get("totalCount")
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return None


def brain_tissue_ids(http: GenomicsHTTPClient, *, dataset_id: str = DEFAULT_GTEX_DATASET) -> list[str]:
    """The dataset's brain tissue IDs, read from the API so no ID is guessed."""
    return [site.tissue_site_detail_id for site in tissue_sites(http, dataset_id=dataset_id)
            if site.tissue_site_detail_id.lower().startswith("brain")]


def median_gene_expression(
    http: GenomicsHTTPClient,
    gencode_id: str,
    *,
    dataset_id: str = DEFAULT_GTEX_DATASET,
    tissue_site_detail_ids: Sequence[str] = (),
) -> GtexExpression:
    """Median TPM per tissue for one versioned GENCODE gene id; `found=False` means "not in this source"."""
    check_dataset_id(dataset_id)
    version = gtex_dataset_gencode_version(dataset_id)
    gene_id = (gencode_id or "").strip()
    if "." not in gene_id or not gene_id.upper().startswith("ENSG"):
        # Unversioned ids return nothing at all, which would read as "no expression": refuse instead.
        raise ValueError("gencode_id must be the versioned GENCODE id of this dataset, e.g. ENSG00000177628.16")
    tissues = [t.strip() for t in tissue_site_detail_ids if isinstance(t, str) and t.strip()]
    if len(tissues) > MAX_TISSUE_FILTERS:
        raise ValueError(f"at most {MAX_TISSUE_FILTERS} tissues per call")
    params: dict[str, Any] = {"gencodeId": gene_id, "datasetId": dataset_id, "itemsPerPage": 200}
    if tissues:
        # GTEx validates this parameter one value at a time and rejects the comma-joined form with
        # HTTP 422 (verified live 2026-11-06), so it is sent repeated: a tuple value becomes
        # `tissueSiteDetailId=A&tissueSiteDetailId=B`. Sorted and deduplicated because the filter is a
        # set: the same set of tissues then always makes the same request and reuses one cache entry.
        params["tissueSiteDetailId"] = tuple(sorted(set(tissues)))
    payload = http.get_json(MEDIAN_EXPRESSION_URL, params)
    medians: list[TissueMedian] = []
    symbol = ""
    for entry in gtex_response_data(payload):
        value = entry.get("median")
        site_id = entry.get("tissueSiteDetailId")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isinstance(site_id, str):
            continue
        if not symbol and isinstance(entry.get("geneSymbol"), str):
            symbol = entry["geneSymbol"]
        medians.append(
            TissueMedian(
                tissue_site_detail_id=site_id,
                median=float(value),
                unit=str(entry.get("unit") or "TPM"),
            )
        )
    medians.sort(key=lambda item: item.tissue_site_detail_id)
    if not medians:
        logger.info("GTEx %s has no median for %s", dataset_id, gene_id)
    return GtexExpression(
        dataset_id=dataset_id,
        gencode_version=version,
        gencode_id=gene_id,
        gtex_symbol=symbol,
        found=bool(medians),
        tissues=medians,
        note="" if medians else NOT_FOUND_NOTE,
    )
