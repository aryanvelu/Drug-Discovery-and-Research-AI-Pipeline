"""GDC (TCGA) cohort reads: what open data a project actually has (contract 13.1).

From `research/02-genomics-mrna-singlecell.md` (verified live 2026-10-29/30):

* Base `https://api.gdc.cancer.gov`; `/status` reports the data release (46.0, 2026-08-10). Open-access
  data needs no authentication and this module never sends a token.
* Expression files: `/files` filtered on `cases.project.project_id`, `data_type="Gene Expression
  Quantification"`, `analysis.workflow_type="STAR - Counts"`, `access="open"`. One file is a TSV whose
  header says `# gene-model: GENCODE v36`, and its gene symbol for GBA1 is still `GBA`.
* Clinical field names must be validated against `/cases/_mapping`: `demographic.gender` is rejected
  while `sex_at_birth` exists.
* A case can carry several `diagnoses` entries, so case counts are not diagnosis counts.

This module reads counts and facets only; no file is downloaded and no statistics are computed (13.2).
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient

logger = logging.getLogger(__name__)

GDC_BASE = "https://api.gdc.cancer.gov"
STATUS_URL = f"{GDC_BASE}/status"
CASES_URL = f"{GDC_BASE}/cases"
FILES_URL = f"{GDC_BASE}/files"
CASES_MAPPING_URL = f"{GDC_BASE}/cases/_mapping"

PROJECT_ID_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+){1,3}$")
STAR_COUNTS_GENE_MODEL = "GENCODE v36 (STAR - Counts files, verified 2026-10-29)"
DEFAULT_FACET_FIELDS = ("samples.sample_type", "disease_type", "primary_site")
MAX_FACET_FIELDS = 6


class CohortFacet(BaseModel):
    """How many cases fall into each value of one GDC field."""

    field: str
    counts: dict[str, int]


class GdcCohortSummary(BaseModel):
    """What open data a GDC project holds: case count, open STAR-count files, and case facets."""

    project_id: str
    data_release: str
    cases: int
    open_star_counts_files: int
    gene_model: str = STAR_COUNTS_GENE_MODEL
    facets: list[CohortFacet] = []
    gdc_symbol: str = ""  # the symbol the GDC itself uses for the gene of interest, when one was given
    evidence_tier: Literal["database"] = "database"
    warnings: list[str] = []


def check_project_id(project_id: str) -> str:
    """A GDC project id such as TCGA-GBM; raises ValueError otherwise."""
    if not isinstance(project_id, str):
        raise ValueError("project_id must be a string")
    upper = project_id.strip().upper()
    if not PROJECT_ID_RE.fullmatch(upper):
        raise ValueError("project_id must look like TCGA-GBM")
    return upper


def _filter_in(field: str, values: Sequence[str]) -> dict[str, Any]:
    """A GDC `in` filter clause."""
    return {"op": "in", "content": {"field": field, "value": list(values)}}


def _filters(*clauses: dict[str, Any]) -> str:
    """Several clauses as the JSON string the GDC API expects in the `filters` parameter."""
    return json.dumps({"op": "and", "content": list(clauses)}, separators=(",", ":"))


def gdc_status(http: GenomicsHTTPClient) -> dict[str, Any]:
    """The GDC status document (its `data_release` goes into provenance)."""
    payload = http.get_json(STATUS_URL)
    return payload if isinstance(payload, dict) else {}


def _total(payload: Any) -> int | None:
    """`data.pagination.total` of a GDC response, or None when the shape is unexpected."""
    data = payload.get("data") if isinstance(payload, dict) else None
    pagination = data.get("pagination") if isinstance(data, dict) else None
    total = pagination.get("total") if isinstance(pagination, dict) else None
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return None
    return int(total)


def _buckets(payload: Any, field: str) -> dict[str, int]:
    """One facet's buckets as value -> count."""
    data = payload.get("data") if isinstance(payload, dict) else None
    aggregations = data.get("aggregations") if isinstance(data, dict) else None
    entry = aggregations.get(field) if isinstance(aggregations, dict) else None
    buckets = entry.get("buckets") if isinstance(entry, dict) else None
    counts: dict[str, int] = {}
    if isinstance(buckets, list):
        for bucket in buckets:
            if not isinstance(bucket, dict):
                continue
            key = bucket.get("key")
            count = bucket.get("doc_count")
            if isinstance(key, str) and not isinstance(count, bool) and isinstance(count, (int, float)):
                counts[key] = int(count)
    return counts


def clinical_field_names(http: GenomicsHTTPClient) -> list[str]:
    """Field names `/cases` accepts, read from `/cases/_mapping` (never guessed)."""
    payload = http.get_json(CASES_MAPPING_URL)
    fields = payload.get("fields") if isinstance(payload, dict) else None
    return [field for field in fields if isinstance(field, str)] if isinstance(fields, list) else []


def cohort_summary(
    http: GenomicsHTTPClient,
    project_id: str,
    *,
    facet_fields: Sequence[str] = DEFAULT_FACET_FIELDS,
    gdc_symbol: str = "",
) -> GdcCohortSummary:
    """Case count, open STAR-count file count and case facets for one GDC project."""
    project = check_project_id(project_id)
    requested = [field for field in facet_fields if isinstance(field, str) and field.strip()]
    if len(requested) > MAX_FACET_FIELDS:
        raise ValueError(f"at most {MAX_FACET_FIELDS} facet fields per call")
    warnings: list[str] = []

    status = gdc_status(http)
    release = str(status.get("data_release") or "")
    if not release:
        warnings.append("the GDC did not report a data release; provenance is incomplete")

    case_filter = _filters(_filter_in("project.project_id", [project]))
    cases_payload = http.get_json(CASES_URL, {"filters": case_filter, "size": 0})
    cases = _total(cases_payload)
    if cases is None:
        raise ValueError("the GDC case count could not be read from the response")
    if cases == 0:
        warnings.append(
            f"{project} has no cases in this GDC release: not found in this source, which says nothing "
            "about the biology"
        )

    files_payload = http.get_json(
        FILES_URL,
        {
            "filters": _filters(
                _filter_in("cases.project.project_id", [project]),
                _filter_in("data_type", ["Gene Expression Quantification"]),
                _filter_in("analysis.workflow_type", ["STAR - Counts"]),
                _filter_in("access", ["open"]),
            ),
            "size": 0,
        },
    )
    files = _total(files_payload)
    if files is None:
        warnings.append("the open STAR-count file count could not be read from the response")

    facets = _case_facets(http, case_filter, requested, warnings)
    if not any(facet.field == "samples.sample_type" for facet in facets):
        warnings.append("sample types are unknown, so it is unclear whether this project has normal samples")
    warnings.append(
        "a GDC case can carry several diagnoses entries, so case counts are not diagnosis counts"
    )
    return GdcCohortSummary(
        project_id=project,
        data_release=release,
        cases=cases,
        open_star_counts_files=files or 0,
        facets=facets,
        gdc_symbol=gdc_symbol,
        warnings=warnings,
    )


def _case_facets(
    http: GenomicsHTTPClient, case_filter: str, requested: Sequence[str], warnings: list[str]
) -> list[CohortFacet]:
    """Facet counts for the fields the GDC mapping actually knows; unknown fields are dropped with a warning."""
    if not requested:
        return []
    try:
        known = set(clinical_field_names(http))
    except Exception as exc:  # the mapping is a guard, not the answer: carry on without it
        logger.info("could not read the GDC case mapping (%s)", type(exc).__name__)
        warnings.append("the GDC field mapping could not be read, so facet field names were not validated")
        known = set()
    usable: list[str] = []
    for field in requested:
        if known and field not in known:
            warnings.append(f"the GDC does not expose a case field named {field!r}; it was skipped")
            continue
        usable.append(field)
    facets: list[CohortFacet] = []
    for field in usable:
        payload = http.get_json(CASES_URL, {"filters": case_filter, "facets": field, "size": 0})
        counts = _buckets(payload, field)
        if counts:
            facets.append(CohortFacet(field=field, counts=counts))
        else:
            warnings.append(f"facet {field!r} returned no buckets")
    return facets
