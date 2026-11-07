"""CELLxGENE Gene Expression across the body: where a gene is detected, by tissue and cell type (contract 17.2).

Verified live on 2026-11-05 (not from memory), against the API, its source code and its documentation:

* `POST https://api.cellxgene.cziscience.com/wmg/v2/query` with
  `{"filter": {"gene_ontology_term_ids": ["ENSG..."], "organism_ontology_term_id": "NCBITaxon:9606"},
  "is_rollup": true}` answers 200 with `snapshot_id`, `expression_summary[gene][tissue][cell_type]["aggregated"]`
  = `{me, n, pc, tpc}`, a per-tissue `expression_summary[gene][tissue]["tissue_stats"]["aggregated"]` =
  `{me, n, tpc}`, and `term_id_labels` = `{"genes": [{ensembl: symbol}], "cell_types": {tissue: {cell_type:
  {"aggregated": {name, total_count, order, ...}}, "tissue_stats": {"aggregated": {name, total_count}}}}}`.
  Tissue labels therefore come from `term_id_labels.cell_types[tissue].tissue_stats.aggregated.name`.
* `"is_rollup": false` answers HTTP 500 every time (4 tries). The service's source
  (single-cell-data-portal `backend/wmg/api/v2.py`, main branch, read 2026-11-05) assigns the rolled-up frame only
  inside `if is_rollup:` and uses it unconditionally, so the non-rollup query cannot work. Omitting the field gives
  the same body as `true`. So rollup duplication is removed here, in code, in two steps:
  1. The expression is rolled up WITHOUT the redundant-node filter but `term_id_labels.cell_types` WITH it, so a
     cell type in a linear chain with identical numbers (TREM2 in brain: 'CL:1001603' beside 'alveolar macrophage')
     has no label. Unlabelled rows are dropped.
  2. Ancestor terms that exist only because of the rollup (TREM2 in brain: 'hematopoietic cell', 'mononuclear
     phagocyte', 'professional antigen presenting cell') are dropped by asking `POST /wmg/v2/filters` with the gene
     and ONE tissue: its `cell_type_terms` are the cell types the datasets actually annotate in that tissue (the
     filter dimensions come from the un-rolled cell-count cube). Only annotated cell types are listed.
  A broad term that some dataset annotates directly (for example 'leukocyte' in brain) is still listed, and its
  numbers include cells labelled with its more specific descendants: every result says so.
* Meaning of the numbers, from the source (`fill_out_structured_dict_aggregated`) and the live documentation page
  "Gene Expression Data Processing" (cellxgene.cziscience.com/docs, fetched 2026-11-05):
  `n` = number of cells with a non-zero value (cells expressing the gene, `nnz`), NOT the total;
  `pc` = n / cells of that cell type in that tissue ("percentage of cells of the cell type expressing the gene");
  BUT for many rolled-up parent terms the API divides by the cells of only those descendants that appear in its
  expression table (the source's own comment: cell types "do not express a particular gene and are thus missing
  from the gene expression dataframe"), so `pc` is inflated: TREM2 in skin, 'neuron' pc 0.5016 = 624/1,244 while
  `total_count` says 1,897 cells. Live, 1,163 of 2,501 labelled TREM2 rows had pc above n / total_count, none
  below. So `frac_expressing` here is n / total_count (cells of the type from `term_id_labels`), `api_pc` is shown
  beside it with `denominator_mismatch`, and ranking uses the lower of the two;
  `tpc` = n / all cells of that tissue; `me` = sum / n, the mean of ln(CPTT+1)-normalised values among expressing
  cells only ("log transformation of pseudocounts per 10,000 reads, ln(CPTT+1)"); `total_count` in
  `term_id_labels` = cells of that cell type (or tissue). The documentation also states: only primary cells are
  used, cells with fewer than 500 genes expressed are removed, and gene/cell values with counts of 3 or less are set
  to missing before these numbers are computed.
* Licence: the CELLxGENE Terms of Use (effective 2026-01-01, read 2026-11-05) state no licence for the aggregated
  Gene Expression values; each underlying dataset keeps its own terms. Recorded as found, `commercial_use_ok=False`.

Tissue ranking (contract 19.7, piece 9.7). Tissues were once ranked by raw fraction expressing, which let small or
unusual datasets float up (MAPT, live: 'chest' first). Tissues are now ranked by the Wilson 95% lower bound of
n_expressing / n_cells (the API's tissue `tpc` equals n / total_count exactly, checked live 2026-11-07 on all 61 MAPT
tissues), which penalises small denominators, and a tissue needs at least `Settings.atlas_min_tissue_cells` cells in
total (default 5,000) to be ranked; tissues below that floor, or with no cell count, are counted and stated, never
silently dropped. No gene or tissue is named in code.

Development stage (checked live 2026-11-07, not assumed): the WMG v2 schema accepts
`filter.development_stage_ontology_term_ids` (an unknown filter key answers HTTP 400 "Additional properties are not
allowed"), but every non-empty value tried (HsapDv:0000087 adult stage twice, HsapDv:0000258, HsapDv:0000155,
HsapDv:0000204) answered HTTP 500 on `/wmg/v2/query`, with or without `is_rollup`, and on `/wmg/v2/filters`; an empty
list answers 200 with all stages. The filters answer's `development_stage_terms` is an empty list, while
`sex_ontology_term_ids` filtering works (200). So there is NO adult-only option: every ranking covers all
development stages pooled (fetal and child datasets included), and each result says so.

Disease state (contract 19.7 amendment). Seen live the same day: the tissues that outranked brain were disease
samples (MAPT/APP 'chest' = one high-risk neuroblastoma tumour dataset; APP 'chest wall' = two cancer datasets), and
`filter.disease_ontology_term_ids: ["PATO:0000461"]` (normal) answers HTTP 200. So the view defaults to healthy donors
only, with that filter on BOTH the expression query and the annotation lookups (so the within-tissue view matches);
`expression_across_body(..., include_disease=True)` pools all disease states. `AtlasResult.disease_filter` records
the mode ("normal" or "all") and every tissue statement says "healthy donors only" or "all disease states pooled".

Cell-type ranking is by fraction expressing, never by mean alone (single-cell means are noisy), with a floor on `n`,
the number of expressing cells (`ATLAS_MIN_CELLS`). Besides the body-wide (tissue, cell type) list, the result carries a
within-tissue view (contract 17.8, piece 5.14): for each of the top `ATLAS_WITHIN_TISSUES` tissues, its top
`ATLAS_WITHIN_CELL_TYPES` cell types ranked inside that tissue, with the same floor and the same annotated-cell-type
check, so niche cell types with a high fraction no longer crowd the main tissues out. Annotation answers are fetched
once per tissue and shared by both views, inside the one `ATLAS_MAX_FILTER_CALLS` budget. Everything here is `database` tier and worded descriptively ("detected in
X% of cells labelled ..."), never as function or regulation.
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from bioagents.config import Settings
from bioagents.genomics.cache import MAX_BODY_BYTES, GenomicsHTTPClient, HttpCache, cache_key, sha256_hex
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.retry import RetryPolicy

logger = logging.getLogger(__name__)

WMG_HOST = "api.cellxgene.cziscience.com"
WMG_HOSTS: frozenset[str] = frozenset({WMG_HOST})
WMG_QUERY_URL = f"https://{WMG_HOST}/wmg/v2/query"
WMG_FILTERS_URL = f"https://{WMG_HOST}/wmg/v2/filters"
HUMAN_TAXON = "NCBITaxon:9606"
TISSUE_STATS_KEY = "tissue_stats"
HEALTHY_DISEASE_TERM = "PATO:0000461"  # 'normal' in CELLxGENE's disease field (contract 19.7 amendment)
DISEASE_SCOPE_TEXT: dict[str, str] = {"normal": "healthy donors only", "all": "all disease states pooled"}

# Thresholds (module constants for the coordinator to move into Settings; contract 17.2 names atlas_min_cells).
ATLAS_MIN_CELLS = 200  # floor on n, the number of cells EXPRESSING the gene (not the total) in a row
ATLAS_MAX_TOP_N = 25
ATLAS_MAX_FILTER_CALLS = 15  # tissues whose annotated cell types are checked, in rank order (both views together)
ATLAS_WITHIN_TISSUES = 5  # top tissues given a within-tissue cell-type ranking
ATLAS_WITHIN_CELL_TYPES = 3  # cell types listed per tissue in that ranking
ATLAS_MIN_TISSUE_CELLS: int = Settings.model_fields["atlas_min_tissue_cells"].default  # tissue total-cell floor
WILSON_Z_95 = 1.959963984540054  # two-sided 95% normal quantile
MISMATCH_REL_TOL = 0.01  # api_pc vs n / n_cells, relative
ATLAS_CACHE_TTL_S = 7 * 24 * 3600.0  # a snapshot changes rarely; the snapshot id is checked on every answer

ATLAS_SOURCE = "CZ CELLxGENE Discover Gene Expression (api.cellxgene.cziscience.com/wmg/v2)"
ATLAS_LICENCE = (
    "CZ CELLxGENE Discover Gene Expression: values aggregated by CZI from public datasets, each under its own "
    "terms; the CELLxGENE Terms of Use (effective 2026-01-01, read 2026-11-05) state no licence for the aggregated "
    "values. Commercial use not verified."
)
ATLAS_COMMERCIAL_USE_OK = False
UNITS_NOTE = (
    "frac_expressing = n_expressing / n_cells, computed here from the API's counts; n_expressing (API 'n') counts "
    "cells with a non-zero value, not all cells; n_cells is the number of cells of that type (or tissue) from "
    "term_id_labels. api_pc is the API's own fraction, which for rolled-up terms can divide by fewer cells "
    "(denominator_mismatch true); ranking uses the lower of the two. Tissue frac_expressing is the API's 'tpc' "
    "(expressing cells / all cells of the tissue). mean_ln_cptt_expressing (API 'me') is the mean of ln(CPTT+1) (counts per ten thousand) among "
    "expressing cells only. Per CELLxGENE's documentation, only primary cells are used, cells with fewer than 500 "
    "genes expressed are removed, and gene/cell values with counts of 3 or less are set to missing first."
)
ROLLUP_NOTE = (
    "CELLxGENE sums each cell type with its Cell Ontology descendants. Rows that duplicate a more specific term, "
    "and ancestor terms no dataset annotates in that tissue, were removed in code; a broad term that a dataset "
    "annotates directly (for example 'leukocyte') still includes cells labelled with more specific terms."
)
RANKING_NOTE = (
    "Ranked by fraction of cells expressing, never by mean alone; rows with fewer than {floor} expressing cells "
    "(n_expressing) are left out of the ranking and counted. Tissue fractions depend on which cells the datasets "
    "sampled, so they are not tissue-level expression."
)
TISSUE_RANKING_NOTE = (
    "Tissues are ranked by wilson_lower_95, the Wilson 95% lower bound of n_expressing / n_cells (it lowers small "
    "tissues more than large ones), then by n_expressing. A tissue needs at least {tissue_floor:,} cells in total "
    "(n_cells; Settings.atlas_min_tissue_cells) and at least {floor} expressing cells to be ranked: {below_tissue} "
    "tissue(s) had fewer than {tissue_floor:,} cells, {no_count} had no cell count, and {below_expressing} had "
    "fewer than {floor} expressing cells; none of these are ranked."
)
DEVELOPMENT_STAGE_NOTE = (
    "Development stage: all stages pooled (fetal, child and adult datasets together). The CELLxGENE Gene Expression "
    "API could not be filtered to adult stages when checked live on 2026-11-07 (HTTP 500 for every stage tried), so "
    "a tissue's numbers can come mainly from developmental samples."
)
DISEASE_FILTER_NOTES: dict[str, str] = {
    "normal": (
        "Disease state: healthy donors only (CELLxGENE disease 'normal', PATO:0000461), for every number here and for "
        "the cell-type annotation check. Disease samples (for example tumour datasets) are left out; comparing "
        "disease with healthy tissue is not what this view does."
    ),
    "all": (
        "Disease state: all disease states pooled (healthy and disease donors together, tumour datasets included), "
        "so a tissue's numbers can come mainly from disease samples."
    ),
}
WITHIN_TISSUE_NOTE = (
    "within_tissue: for each of the top {tissues} tissues (tissue ranking above), its top {cell_types} cell types "
    "ranked inside that tissue by the same rule (fraction of cells expressing, the lower of frac_expressing and "
    "api_pc; at least {floor} expressing cells; annotated in that tissue). n_not_shown counts ranked rows of the "
    "tissue that are not listed; a cell type not listed is not found in this view, never 'not expressed'."
)
WORDING_NOTE = (
    "Descriptive only: 'detected in X% of cells labelled ...'. This says where transcripts were detected, not what "
    "the gene does there. A tissue or cell type that is not listed is not found in this source, never 'not expressed'."
)


class AtlasRefused(ValueError):
    """The Gene Expression answer cannot be used as asked (wrong gene, snapshot mismatch, malformed body)."""


class AtlasSnapshotMismatch(AtlasRefused):
    """The filters answer names a different snapshot than the expression values it would be matched against."""


class AtlasTissue(BaseModel):
    """One tissue, from CELLxGENE's un-rolled tissue statistics."""

    tissue_id: str
    tissue_label: str
    label_resolved: bool
    frac_expressing: float  # API 'tpc': expressing cells / all cells of the tissue
    n_expressing: int  # API 'n'
    n_cells: int | None  # tissue total_count from term_id_labels
    mean_ln_cptt_expressing: float  # API 'me'
    wilson_lower_95: float | None = None  # Wilson 95% lower bound of n_expressing / n_cells; None without n_cells


class AtlasCellType(BaseModel):
    """One cell type in one tissue (rolled up over its Cell Ontology descendants by CELLxGENE)."""

    tissue_id: str
    tissue_label: str
    cell_type_id: str
    cell_type_label: str
    label_resolved: bool  # False when CELLxGENE returned the ontology id as its own label
    frac_expressing: float  # n_expressing / n_cells, computed here
    api_pc: float  # the API's 'pc' (can divide by fewer cells for rolled-up terms)
    denominator_mismatch: bool  # api_pc and frac_expressing differ by more than 1% (relative)
    n_expressing: int  # API 'n'
    n_cells: int  # total_count from term_id_labels
    mean_ln_cptt_expressing: float  # API 'me'
    frac_of_tissue_cells: float  # API 'tpc'

    @property
    def rank_fraction(self) -> float:
        """The lower of our fraction and the API's, so an inflated denominator never lifts a row."""
        return min(self.frac_expressing, self.api_pc)


class AtlasWithinTissueRow(BaseModel):
    """One cell type ranked inside its tissue (the tissue is named by the enclosing AtlasTissueCellTypes)."""

    cell_type_id: str
    cell_type_label: str
    label_resolved: bool
    frac_expressing: float  # n_expressing / n_cells, computed here
    api_pc: float
    denominator_mismatch: bool
    n_expressing: int
    n_cells: int


class AtlasTissueCellTypes(BaseModel):
    """The top cell types of one top tissue, ranked within that tissue (same floor, same annotation check)."""

    tissue_id: str
    tissue_label: str
    tissue_rank: int  # 1-based position in the tissue ranking
    status: Literal["ok", "none_above_floor", "not_checked"]
    cell_types: list[AtlasWithinTissueRow] = Field(default_factory=list)
    n_ranked_in_tissue: int  # rows of this tissue at or above the floor, before the annotation check
    n_rollup_only_dropped: int = 0  # rows walked past because the tissue's datasets do not annotate them
    n_not_shown: int = 0  # ranked rows of this tissue not listed (beyond the limit, or never checked)
    note: str = ""


class AtlasResult(BaseModel):
    """Where one gene is detected across the body, ranked; database tier, aggregated public data."""

    status: str = "ok"
    reasons: list[str] = Field(default_factory=list)
    evidence_tier: str = "database"
    licence: str = ATLAS_LICENCE
    commercial_use_ok: bool = ATLAS_COMMERCIAL_USE_OK
    snapshot_id: str = ""
    gene_ensembl_id: str
    gene_symbol: str
    source_symbol: str = ""
    min_expressing_cells: int = ATLAS_MIN_CELLS
    min_tissue_cells: int = ATLAS_MIN_TISSUE_CELLS
    development_stage: str = "all stages pooled (adult-only filtering not available from the API)"
    disease_filter: Literal["normal", "all"] = "normal"  # normal = healthy donors only (PATO:0000461)
    top_tissues: list[AtlasTissue] = Field(default_factory=list)
    top_cell_types: list[AtlasCellType] = Field(default_factory=list)
    within_tissue: list[AtlasTissueCellTypes] = Field(default_factory=list)
    statements: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    tissues_checked_for_annotation: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------------------------------ HTTP


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None (same rule as the GET client)."""
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


class AtlasHTTPClient(GenomicsHTTPClient):
    """The shared genomics client plus one JSON POST, for CELLxGENE's Gene Expression API only.

    `genomics/cache.py` belongs to another piece, so this follows `variants/gnomad.py`: the POST reuses the parent's
    host allow-list, per-host spacing and lock, retry policy with Retry-After, error mapping, body cap and disk cache.
    """

    def post_json(self, url: str, payload: Any, *, use_cache: bool = True, refresh: bool = False) -> Any:
        """POST a JSON body to an allow-listed URL and parse the JSON answer (cached by URL + body hash).

        `refresh=True` skips the cached copy but writes the fresh answer over it.
        """
        host = self._check_url(url)
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        key = cache_key(url, {"post_body_sha256": sha256_hex(body)})
        if use_cache and not refresh and self._cache is not None:
            cached = self._cache.read(key)
            if cached is not None:
                try:
                    return json.loads(cached)
                except ValueError:
                    logger.warning("cached body for %s is not valid JSON; fetching again", host)
        attempt = 1
        while True:
            try:
                raw = self._post_once(host, url, body)
                break
            except RetryableLLMError as exc:
                attempt = self._sleep_before_retry(host, exc, attempt)
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise ValueError(f"{host} returned a body that is not valid JSON") from None
        # Only an answer that names its snapshot is cached; anything else is asked again next time.
        if use_cache and self._cache is not None and isinstance(parsed, dict) and parsed.get("snapshot_id"):
            self._cache.write(key, raw)
        return parsed

    def _post_once(self, host: str, url: str, body: bytes) -> bytes:
        """One spaced POST; failures mapped exactly as the parent maps a GET."""
        self._wait_for_slot(host)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        try:
            response = self._http.post(url, content=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{host} request timed out ({type(exc).__name__})") from None
        except httpx.TransportError as exc:
            raise LLMConnectionError(f"{host} connection failed ({type(exc).__name__})") from None
        status = response.status_code
        logger.debug("POST %s -> %d", host, status)
        if status == 429:
            raise LLMRateLimitError(f"{host} rate limit (HTTP 429)", retry_after_s=_retry_after_seconds(response))
        if status >= 500:
            raise LLMServerError(f"{host} server error (HTTP {status})", retry_after_s=_retry_after_seconds(response))
        if status in (401, 403):
            raise LLMAuthError(f"{host} refused the request (HTTP {status})")
        if status >= 400:
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")
        if len(response.content) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(response.content)} bytes, more than this client accepts")
        return response.content


def make_atlas_client(
    cache_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 120.0,
    retry: RetryPolicy = RetryPolicy(),
    ttl_s: float | None = ATLAS_CACHE_TTL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> AtlasHTTPClient:
    """A cached, retrying client that can reach the CELLxGENE Gene Expression API host and nothing else."""
    return AtlasHTTPClient(
        HttpCache(Path(cache_dir), ttl_s=ttl_s),
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        allowed_hosts=WMG_HOSTS,
        sleep=sleep,
    )


def _disease_filter(include_disease: bool) -> dict[str, list[str]]:
    """The disease part of a filter: healthy donors only (PATO normal) unless disease states are included."""
    return {} if include_disease else {"disease_ontology_term_ids": [HEALTHY_DISEASE_TERM]}


def query_body(ensembl_id: str, *, include_disease: bool = False) -> dict[str, Any]:
    """The /wmg/v2/query body for one human gene, healthy donors only by default (rollup is the only working mode)."""
    return {
        "filter": {"gene_ontology_term_ids": [ensembl_id], "organism_ontology_term_id": HUMAN_TAXON,
                   **_disease_filter(include_disease)},
        "is_rollup": True,
    }


def filters_body(ensembl_id: str, tissue_id: str, *, include_disease: bool = False) -> dict[str, Any]:
    """The /wmg/v2/filters body asking which cell types the datasets annotate in one tissue for one gene.

    Uses the same disease filter as the expression query, so annotations match the rows they are checked against.
    """
    return {
        "filter": {
            "gene_ontology_term_ids": [ensembl_id],
            "organism_ontology_term_id": HUMAN_TAXON,
            "tissue_ontology_term_ids": [tissue_id],
            **_disease_filter(include_disease),
        }
    }


def _unversioned(ensembl_id: str) -> str:
    """An Ensembl gene id without its version; raises AtlasRefused for anything that is not one."""
    value = (ensembl_id or "").strip().split(".", 1)[0]
    if not (value.startswith("ENSG") and value[4:].isdigit() and len(value) == 15):
        raise AtlasRefused("Refused: the gene has no human Ensembl gene id (ENSG + 11 digits)")
    return value


def fetch_expression(http: AtlasHTTPClient, ensembl_id: str, *, refresh: bool = False,
                     include_disease: bool = False) -> dict[str, Any]:
    """The raw /wmg/v2/query answer for one gene; raises ValueError when it is not the documented shape.

    `refresh=True` asks the API again, bypassing (and then overwriting) the cached answer. Healthy donors only
    unless `include_disease`.
    """
    payload = http.post_json(WMG_QUERY_URL, query_body(ensembl_id, include_disease=include_disease),
                             refresh=refresh)
    if not isinstance(payload, dict) or not isinstance(payload.get("snapshot_id"), str):
        raise ValueError(f"{WMG_HOST} returned a Gene Expression answer without a snapshot_id")
    return payload


def fetch_annotated_cell_types(http: AtlasHTTPClient, ensembl_id: str, tissue_id: str, snapshot_id: str, *,
                               include_disease: bool = False) -> set[str]:
    """Cell type ids the datasets annotate in one tissue; asked again uncached if the snapshot differs."""
    body = filters_body(ensembl_id, tissue_id, include_disease=include_disease)
    # The retry bypasses the cached copy and writes the fresh answer over it, so a stale answer does not stay.
    for refresh in (False, True):
        payload = http.post_json(WMG_FILTERS_URL, body, refresh=refresh)
        if not isinstance(payload, dict):
            raise ValueError(f"{WMG_HOST} returned a filters answer that is not an object")
        if payload.get("snapshot_id") != snapshot_id:
            continue
        dims = payload.get("filter_dims")
        terms = dims.get("cell_type_terms") if isinstance(dims, dict) else None
        if not isinstance(terms, list):
            raise ValueError(f"{WMG_HOST} returned a filters answer without cell_type_terms")
        return {key for item in terms if isinstance(item, dict) for key in item if isinstance(key, str)}
    raise AtlasSnapshotMismatch(
        "Refused: the cell-type annotation check came from a different CELLxGENE snapshot than the expression "
        "values, even after asking for both again without the cache, so rows cannot be matched safely. "
        "Try again later."
    )


# ------------------------------------------------------------------------------------------ parsing


def _number(value: Any) -> float | None:
    """A finite JSON number as float, or None (booleans are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    """A non-negative JSON integer, or None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _aggregated(node: Any) -> dict[str, Any] | None:
    """The `aggregated` object of a node, or None."""
    if not isinstance(node, dict):
        return None
    agg = node.get("aggregated")
    return agg if isinstance(agg, dict) else None


def gene_section(payload: dict[str, Any], ensembl_id: str) -> tuple[dict[str, Any], str]:
    """(tissue -> cell type map, the API's own symbol) for the gene; ({}, '') when the source lists nothing."""
    summary = payload.get("expression_summary")
    if not isinstance(summary, dict) or not summary:
        return {}, ""
    unknown = [key for key in summary if key != ensembl_id]
    if unknown:
        raise AtlasRefused(f"Refused: the answer is about {', '.join(unknown[:3])}, not the gene asked for")
    section = summary.get(ensembl_id)
    labels = payload.get("term_id_labels")
    symbol = ""
    genes = labels.get("genes") if isinstance(labels, dict) else None
    for item in genes if isinstance(genes, list) else []:
        if isinstance(item, dict) and isinstance(item.get(ensembl_id), str):
            symbol = item[ensembl_id]
    return (section if isinstance(section, dict) else {}), symbol


def _cell_type_labels(payload: dict[str, Any]) -> dict[str, Any]:
    """term_id_labels.cell_types (tissue -> cell type -> label node), or {}."""
    labels = payload.get("term_id_labels")
    cell_types = labels.get("cell_types") if isinstance(labels, dict) else None
    return cell_types if isinstance(cell_types, dict) else {}


def tissue_label(labels: dict[str, Any], tissue_id: str) -> tuple[str, bool, int | None]:
    """(label, resolved, total cells) for a tissue from term_id_labels; the id itself when unresolved."""
    node = labels.get(tissue_id)
    agg = _aggregated(node.get(TISSUE_STATS_KEY)) if isinstance(node, dict) else None
    name = agg.get("name") if agg else None
    total = _count(agg.get("total_count")) if agg else None
    if isinstance(name, str) and name.strip():
        return name.strip(), True, total
    return tissue_id, False, total


def parse_tissues(section: dict[str, Any], labels: dict[str, Any]) -> tuple[list[AtlasTissue], int]:
    """Every tissue with un-rolled tissue statistics, and how many inconsistent rows were dropped.

    Rows with a missing number are skipped, never filled in. A row with more expressing cells than the tissue's
    total, or a fraction outside [0, 1], is inconsistent: it is counted and never ranked or stated.
    """
    out: list[AtlasTissue] = []
    inconsistent = 0
    for tissue_id, node in section.items():
        agg = _aggregated(node.get(TISSUE_STATS_KEY)) if isinstance(node, dict) else None
        if agg is None:
            continue
        n, tpc, me = _count(agg.get("n")), _number(agg.get("tpc")), _number(agg.get("me"))
        if n is None or tpc is None or me is None:
            continue
        label, resolved, total = tissue_label(labels, tissue_id)
        if not 0.0 <= tpc <= 1.0 or (total is not None and n > total):
            inconsistent += 1
            continue
        wilson = wilson_lower_bound(n, total) if total else None
        out.append(AtlasTissue(tissue_id=tissue_id, tissue_label=label, label_resolved=resolved, frac_expressing=tpc,
                               n_expressing=n, n_cells=total, mean_ln_cptt_expressing=me, wilson_lower_95=wilson))
    return out, inconsistent


def parse_cell_types(section: dict[str, Any],
                     labels: dict[str, Any]) -> tuple[list[AtlasCellType], int, int]:
    """Labelled (tissue, cell type) rows, how many unlabelled redundant-chain rows were dropped, and how many
    inconsistent rows were dropped (more expressing cells than cells, or a pc / tpc outside [0, 1])."""
    rows: list[AtlasCellType] = []
    unlabelled = 0
    inconsistent = 0
    for tissue_id, node in section.items():
        if not isinstance(node, dict):
            continue
        tissue_name, _, _ = tissue_label(labels, tissue_id)
        tissue_labels = labels.get(tissue_id) if isinstance(labels.get(tissue_id), dict) else {}
        for cell_type_id, cell_node in node.items():
            if cell_type_id == TISSUE_STATS_KEY:
                continue
            agg = _aggregated(cell_node)
            label_agg = _aggregated(tissue_labels.get(cell_type_id))
            name = label_agg.get("name") if label_agg else None
            total = _count(label_agg.get("total_count")) if label_agg else None
            if not isinstance(name, str) or not name.strip() or not total:
                unlabelled += 1  # removed by CELLxGENE's own redundant-node filter on the labels
                continue
            if agg is None:
                continue
            n, pc, me, tpc = _count(agg.get("n")), _number(agg.get("pc")), _number(agg.get("me")), _number(agg.get("tpc"))
            if n is None or pc is None or me is None or tpc is None:
                continue
            if n > total or not 0.0 <= pc <= 1.0 or not 0.0 <= tpc <= 1.0:
                inconsistent += 1  # an inconsistent row is never ranked or stated
                continue
            frac = n / total
            rows.append(AtlasCellType(
                tissue_id=tissue_id, tissue_label=tissue_name, cell_type_id=cell_type_id,
                cell_type_label=name.strip(), label_resolved=name.strip() != cell_type_id, frac_expressing=frac,
                api_pc=pc, denominator_mismatch=abs(pc - frac) > MISMATCH_REL_TOL * max(pc, frac), n_expressing=n,
                n_cells=total, mean_ln_cptt_expressing=me, frac_of_tissue_cells=tpc,
            ))
    return rows, unlabelled, inconsistent


def rank_key(frac: float, n: int, label: str) -> tuple[float, int, str]:
    """Fraction expressing first, then expressing cells, then label: never the mean."""
    return (-frac, -n, label)


def wilson_lower_bound(successes: int, trials: int, z: float = WILSON_Z_95) -> float:
    """The Wilson score interval's lower bound for successes / trials (95% by default); raises on bad counts."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Wilson bound needs 0 <= successes <= trials and trials > 0")
    p = successes / trials
    z2 = z * z
    centre = p + z2 / (2 * trials)
    margin = z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials))
    return max(0.0, (centre - margin) / (1 + z2 / trials))


def apply_tissue_cell_floor(tissues: list[AtlasTissue],
                            min_tissue_cells: int) -> tuple[list[AtlasTissue], int, int]:
    """Tissues with at least `min_tissue_cells` cells in total; and counts below the floor and without a cell count.

    A tissue with no cell count cannot be shown to clear the floor, so it is not ranked (fail closed).
    """
    no_count = [t for t in tissues if t.n_cells is None or t.wilson_lower_95 is None]
    sized = [t for t in tissues if t.n_cells is not None and t.wilson_lower_95 is not None]
    kept = [t for t in sized if t.n_cells is not None and t.n_cells >= min_tissue_cells]
    return kept, len(sized) - len(kept), len(no_count)


def rank_tissues(tissues: list[AtlasTissue], min_cells: int) -> tuple[list[AtlasTissue], int]:
    """Tissues at or above the expressing-cell floor, ranked by Wilson lower bound; and how many fell below it.

    A tissue without a Wilson bound (no cell count) sorts last; `apply_tissue_cell_floor`, applied first by
    `expression_across_body`, removes such tissues anyway. Never the raw fraction: that is what let small samples lead.
    """
    kept = [t for t in tissues if t.n_expressing >= min_cells]
    kept.sort(key=lambda t: rank_key(t.wilson_lower_95 if t.wilson_lower_95 is not None else -1.0,
                                     t.n_expressing, t.tissue_label))
    return kept, len(tissues) - len(kept)


def rank_cell_types(rows: list[AtlasCellType], min_cells: int) -> tuple[list[AtlasCellType], int]:
    """(tissue, cell type) rows at or above the expressing-cell floor, ranked; and how many fell below it."""
    kept = [r for r in rows if r.n_expressing >= min_cells]
    kept.sort(key=lambda r: rank_key(r.rank_fraction, r.n_expressing, f"{r.tissue_label}|{r.cell_type_label}"))
    return kept, len(rows) - len(kept)


def keep_annotated(
    ranked: list[AtlasCellType],
    top_n: int,
    annotated_in: Callable[[str], set[str]],
    max_tissues: int,
) -> tuple[list[AtlasCellType], list[str], int, bool]:
    """Walk the ranking, keeping rows whose cell type is annotated in their tissue, until top_n are kept.

    Returns (kept rows, tissues checked, rollup-only rows dropped, stopped early because the check budget ran out).
    A row whose tissue cannot be checked is never listed (fail closed).
    """
    kept: list[AtlasCellType] = []
    checked: dict[str, set[str]] = {}
    dropped = 0
    for row in ranked:
        if len(kept) >= top_n:
            return kept, list(checked), dropped, False
        if row.tissue_id not in checked:
            if len(checked) >= max_tissues:
                return kept, list(checked), dropped, True
            checked[row.tissue_id] = annotated_in(row.tissue_id)
        if row.cell_type_id in checked[row.tissue_id]:
            kept.append(row)
        else:
            dropped += 1
    return kept, list(checked), dropped, False


def _within_row(row: AtlasCellType) -> AtlasWithinTissueRow:
    """The within-tissue view of a ranked row (the tissue fields live on the enclosing entry)."""
    return AtlasWithinTissueRow(
        cell_type_id=row.cell_type_id, cell_type_label=row.cell_type_label, label_resolved=row.label_resolved,
        frac_expressing=row.frac_expressing, api_pc=row.api_pc, denominator_mismatch=row.denominator_mismatch,
        n_expressing=row.n_expressing, n_cells=row.n_cells,
    )


def _top_annotated(entry: AtlasTissueCellTypes, rows: list[AtlasCellType], annotated: set[str], limit: int) -> None:
    """Fill `entry` with the first `limit` annotated rows, counting rollup-only rows passed and rows never reached."""
    walked = 0
    for row in rows:
        if len(entry.cell_types) >= limit:
            break
        walked += 1
        if row.cell_type_id in annotated:
            entry.cell_types.append(_within_row(row))
        else:
            entry.n_rollup_only_dropped += 1
    entry.n_not_shown = len(rows) - walked
    if entry.n_not_shown:
        entry.note = f"{entry.n_not_shown} more ranked cell type row(s) of this tissue not shown (limit {limit})"
    elif not entry.cell_types:
        entry.note = "no ranked cell type of this tissue is annotated by its datasets (rollup-only terms only)"


def rank_within_tissues(
    ranked: list[AtlasCellType],
    tissues: list[AtlasTissue],
    per_tissue: int,
    annotations: dict[str, set[str]],
    annotated_in: Callable[[str], set[str]],
    max_tissues: int,
) -> list[AtlasTissueCellTypes]:
    """For each given tissue (in rank order), its top `per_tissue` annotated cell types ranked within that tissue.

    `ranked` is already floored and sorted, so filtering it by tissue ranks the rows inside the tissue by the same
    key. `annotations` holds the answers already fetched (tissue -> annotated cell type ids); `annotated_in` fetches
    and records a new one. A tissue not yet fetched is fetched only while fewer than `max_tissues` tissues have
    been; otherwise it is "not_checked" and lists nothing (fail closed, and said so on the entry).
    """
    out: list[AtlasTissueCellTypes] = []
    for rank, tissue in enumerate(tissues, start=1):
        rows = [r for r in ranked if r.tissue_id == tissue.tissue_id]
        entry = AtlasTissueCellTypes(tissue_id=tissue.tissue_id, tissue_label=tissue.tissue_label, tissue_rank=rank,
                                     status="ok", n_ranked_in_tissue=len(rows))
        if not rows:
            entry.status = "none_above_floor"
            entry.note = "no cell type of this tissue has enough expressing cells to be ranked"
        elif tissue.tissue_id not in annotations and len(annotations) >= max_tissues:
            entry.status = "not_checked"
            entry.n_not_shown = len(rows)
            entry.note = (f"not listed: the annotation check is limited to {max_tissues} tissues per call and this "
                          "tissue was not reached; unchecked rows are never listed")
        else:
            _top_annotated(entry, rows, annotated_in(tissue.tissue_id), per_tissue)
        out.append(entry)
    return out


def _pct(fraction: float) -> str:
    """A fraction as a percentage with one decimal."""
    return f"{100.0 * fraction:.1f}%"


def _within_statement(symbol: str, entry: AtlasTissueCellTypes, snapshot: str) -> str:
    """One sentence listing a tissue's top cell types, ranked within that tissue."""
    listed = "; ".join(
        f"'{r.cell_type_label}'{'' if r.label_resolved else ' (an ontology id; CELLxGENE gave no name)'} "
        f"{_pct(r.frac_expressing)} ({r.n_expressing:,} of {r.n_cells:,} cells)"
        for r in entry.cell_types
    )
    more = f"; {entry.n_not_shown} more ranked row(s) not shown" if entry.n_not_shown else ""
    return (f"{symbol} is detected in these cell types of {entry.tissue_label} (tissue rank {entry.tissue_rank}), "
            f"ranked within that tissue by fraction of cells expressing: {listed}{more} (CELLxGENE Gene Expression "
            f"snapshot {snapshot}).")


def _tissue_statement(symbol: str, tissue: AtlasTissue, snapshot: str,
                      disease_filter: Literal["normal", "all"] = "normal") -> str:
    """One sentence for a ranked tissue: fraction, cell counts, Wilson bound, disease scope, stages, snapshot."""
    counts = (f"{tissue.n_expressing:,} of {tissue.n_cells:,} cells" if tissue.n_cells is not None
              else f"{tissue.n_expressing:,} expressing cells")
    bound = (f"; Wilson 95% lower bound {_pct(tissue.wilson_lower_95)}" if tissue.wilson_lower_95 is not None
             else "")
    return (f"{symbol} is detected in {_pct(tissue.frac_expressing)} of all sampled cells in {tissue.tissue_label} "
            f"({counts}{bound}; {DISEASE_SCOPE_TEXT[disease_filter]}; all development stages pooled; "
            f"CELLxGENE Gene Expression snapshot {snapshot}).")


def statements_for(
    symbol: str,
    tissues: list[AtlasTissue],
    cell_types: list[AtlasCellType],
    snapshot: str,
    within_tissue: list[AtlasTissueCellTypes] | None = None,
    disease_filter: Literal["normal", "all"] = "normal",
) -> list[str]:
    """Fixed descriptive sentences built from the numbers (never 'functions in' or 'regulates').

    Body-wide cell types first, then tissues, then one sentence per within-tissue entry that lists a cell type.
    """
    out = [
        f"{symbol} is detected in {_pct(r.frac_expressing)} of cells labelled '{r.cell_type_label}'"
        f"{'' if r.label_resolved else ' (an ontology id; CELLxGENE gave no name)'} in {r.tissue_label} "
        f"({r.n_expressing:,} of {r.n_cells:,} cells; CELLxGENE Gene Expression snapshot {snapshot})."
        for r in cell_types
    ]
    out.extend(_tissue_statement(symbol, t, snapshot, disease_filter) for t in tissues)
    out.extend(_within_statement(symbol, e, snapshot) for e in within_tissue or [] if e.cell_types)
    return out


def expression_across_body(
    http: AtlasHTTPClient,
    gene: GeneIdentity,
    *,
    top_n: int = 10,
    min_cells: int = ATLAS_MIN_CELLS,
    max_filter_calls: int = ATLAS_MAX_FILTER_CALLS,
    min_tissue_cells: int = ATLAS_MIN_TISSUE_CELLS,
    include_disease: bool = False,
) -> AtlasResult:
    """Top tissues (by Wilson lower bound, above a total-cell floor) and top (tissue, cell type) rows (by fraction of
    cells expressing) where a human gene is detected. Pass `Settings.atlas_min_tissue_cells` as `min_tissue_cells`.

    Healthy donors only by default (contract 19.7 amendment); `include_disease=True` pools all disease states, for
    code callers only (the model's tool has no such argument).

    Raises LLMError subclasses for network failures (after retries), ValueError / AtlasRefused for unusable answers.
    An empty answer is status "not_found_in_source", which says nothing about expression.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or not 1 <= top_n <= ATLAS_MAX_TOP_N:
        raise ValueError(f"top_n must be an integer from 1 to {ATLAS_MAX_TOP_N}")
    if isinstance(min_cells, bool) or not isinstance(min_cells, int) or min_cells < 1:
        raise ValueError("min_cells must be a positive integer")
    if isinstance(min_tissue_cells, bool) or not isinstance(min_tissue_cells, int) or min_tissue_cells < 1:
        raise ValueError("min_tissue_cells must be a positive integer")
    if not isinstance(include_disease, bool):
        raise ValueError("include_disease must be a boolean")
    floors = (min_cells, min_tissue_cells)
    ensembl_id = _unversioned(gene.ensembl_id)
    payload = fetch_expression(http, ensembl_id, include_disease=include_disease)
    try:
        return _expression_from(http, gene, ensembl_id, payload, top_n, floors, max_filter_calls, include_disease)
    except AtlasSnapshotMismatch:
        # The cached query may predate a new snapshot: ask once more uncached (overwriting the cache) before refusing.
        fresh = fetch_expression(http, ensembl_id, refresh=True, include_disease=include_disease)
        if fresh["snapshot_id"] == payload["snapshot_id"]:
            raise
        logger.info("cached Gene Expression answer was from snapshot %s; using fresh snapshot %s",
                    payload["snapshot_id"], fresh["snapshot_id"])
        return _expression_from(http, gene, ensembl_id, fresh, top_n, floors, max_filter_calls, include_disease)


def _expression_from(
    http: AtlasHTTPClient,
    gene: GeneIdentity,
    ensembl_id: str,
    payload: dict[str, Any],
    top_n: int,
    floors: tuple[int, int],
    max_filter_calls: int,
    include_disease: bool = False,
) -> AtlasResult:
    """The ranked result for one query answer; raises AtlasSnapshotMismatch when the filters snapshot differs.

    `floors` is (minimum expressing cells per row, minimum total cells per tissue).
    """
    min_cells, min_tissue_cells = floors
    disease_filter: Literal["normal", "all"] = "all" if include_disease else "normal"
    snapshot = payload["snapshot_id"]
    section, source_symbol = gene_section(payload, ensembl_id)
    notes = [UNITS_NOTE, ROLLUP_NOTE, RANKING_NOTE.format(floor=min_cells), DISEASE_FILTER_NOTES[disease_filter],
             DEVELOPMENT_STAGE_NOTE, WORDING_NOTE]
    result = AtlasResult(snapshot_id=snapshot, gene_ensembl_id=ensembl_id, gene_symbol=gene.symbol,
                         source_symbol=source_symbol, min_expressing_cells=min_cells,
                         min_tissue_cells=min_tissue_cells, disease_filter=disease_filter, notes=notes)
    if not section:
        result.status = "not_found_in_source"
        result.reasons = [f"CELLxGENE Gene Expression lists no human data for {gene.symbol} ({ensembl_id}). This "
                          "source does not list it; that says nothing about whether the gene is expressed."]
        return result
    labels = _cell_type_labels(payload)
    parsed_tissues, tissues_inconsistent = parse_tissues(section, labels)
    sized_tissues, tissues_small, tissues_no_count = apply_tissue_cell_floor(parsed_tissues, min_tissue_cells)
    tissues, tissues_below = rank_tissues(sized_tissues, min_cells)
    result.notes.insert(3, TISSUE_RANKING_NOTE.format(
        tissue_floor=min_tissue_cells, floor=min_cells, below_tissue=tissues_small, no_count=tissues_no_count,
        below_expressing=tissues_below))
    rows, unlabelled, cell_types_inconsistent = parse_cell_types(section, labels)
    ranked, rows_below = rank_cell_types(rows, min_cells)
    annotations: dict[str, set[str]] = {}  # fetched once per tissue, shared by both views (one call budget)

    def annotated_in(tissue: str) -> set[str]:
        if tissue not in annotations:
            annotations[tissue] = fetch_annotated_cell_types(http, ensembl_id, tissue, snapshot,
                                                             include_disease=include_disease)
        return annotations[tissue]

    kept, _, rollup_only, stopped = keep_annotated(ranked, top_n, annotated_in, max_filter_calls)
    result.top_tissues = tissues[:top_n]
    result.top_cell_types = kept
    within_tissues = result.top_tissues[:ATLAS_WITHIN_TISSUES]
    result.within_tissue = rank_within_tissues(ranked, within_tissues, ATLAS_WITHIN_CELL_TYPES, annotations,
                                               annotated_in, max_filter_calls)
    result.tissues_checked_for_annotation = list(annotations)
    result.notes.append(WITHIN_TISSUE_NOTE.format(tissues=ATLAS_WITHIN_TISSUES, cell_types=ATLAS_WITHIN_CELL_TYPES,
                                                  floor=min_cells))
    if len(tissues) > len(within_tissues):
        result.notes.append(f"The within-tissue view covers the top {len(within_tissues)} of {len(tissues)} ranked "
                            "tissues only; the other tissues are not broken down by cell type there.")
    unchecked = [e.tissue_label for e in result.within_tissue if e.status == "not_checked"]
    if unchecked:
        result.reasons.append(f"The within-tissue view lists no cell types for {', '.join(unchecked)}: the annotation "
                              f"check is limited to {max_filter_calls} tissues per call and unchecked rows are never "
                              "listed.")
    result.counts = {
        "tissues_listed": len(section),
        "tissues_ranked": len(tissues),
        "tissues_below_floor": tissues_below,
        "tissues_below_tissue_cell_floor": tissues_small,
        "tissues_without_cell_count": tissues_no_count,
        "min_tissue_cells": min_tissue_cells,
        "tissue_rows_inconsistent_dropped": tissues_inconsistent,
        "cell_type_rows_labelled": len(rows),
        "cell_type_rows_unlabelled_duplicates_dropped": unlabelled,
        "cell_type_rows_inconsistent_dropped": cell_types_inconsistent,
        "cell_type_rows_below_floor": rows_below,
        "cell_type_rows_rollup_only_dropped": rollup_only,
    }
    if stopped:
        result.reasons.append(f"The cell-type list stops at {len(kept)} rows: the annotation check is limited to "
                              f"{max_filter_calls} tissues per call and unchecked rows are never listed.")
    if source_symbol and source_symbol != gene.symbol:
        result.notes.append(f"CELLxGENE names this gene '{source_symbol}'; HGNC's approved symbol is '{gene.symbol}'.")
    result.statements = statements_for(gene.symbol, result.top_tissues, kept, snapshot, result.within_tissue,
                                       disease_filter=disease_filter)
    logger.info("Gene Expression for %s: %d tissues ranked, %d cell-type rows kept, %d tissues broken down "
                "(snapshot %s)", gene.symbol, len(tissues), len(kept), len(result.within_tissue), snapshot)
    return result
