"""Open Targets Platform GraphQL client for agent 12 (contract 16.4).

One endpoint: `POST https://api.platform.opentargets.org/api/v4/graphql`. **Every query in this module is
a fixed string with typed variables.** The model never supplies a query, a fragment, a field list or an
id that is not validated here first: a GraphQL endpoint that accepted a model-written query would let the
model ask for anything the schema exposes, which is this piece's whole injection surface.

`GenomicsHTTPClient` only GETs and `genomics/cache.py` belongs to another piece, so `OpenTargetsHTTPClient`
subclasses it and adds one JSON POST that reuses the parent's host allow-list (`_check_url`), per-host
spacing and lock (`_wait_for_slot`), retry policy and Retry-After handling (`_sleep_before_retry`), the
same mapping onto `bioagents.llm.errors`, the same body cap and the same disk cache. (`bioagents.variants.
gnomad` does the same for gnomAD's GraphQL endpoint.)

Verified live on 2026-11-03 against the running API, not from memory:

* `meta { dataVersion { year month iteration } apiVersion { x y z } }` -> year "26", month "09",
  iteration null; API 26.9.0. So the data release is reported as `26.09`.
* `target(ensemblId: "ENSG00000130203")` -> APOE, biotype `protein_coding`;
  `associatedDiseases(page: {index: 0, size: 2})` -> `hyperlipoproteinemia type 3` (MONDO_0018473),
  overall score 0.803482924412336, datatypeScores genetic_association 0.936, genetic_literature 0.847,
  animal_model 0.553, literature 0.350.
* The two directions have **different defaults**, which is why both of our queries pass `enableIndirect`
  explicitly, from `Settings.ot_enable_indirect` (True, owner's decision 16.10) rather than from the
  schema: `Target.associatedDiseases` defaults to direct (APOE 2,836 with `false`, 15,610 with `true`),
  while `Disease.associatedTargets` defaults to indirect (Alzheimer disease 13,006 with no argument and
  with `true`, 12,918 with `false`; APP scores 0.874 indirect and 0.815 direct). Indirect aggregation
  pulls in evidence attached to descendant diseases, so with it on a score belongs to the parent term plus
  its subtypes and is **not** the direct score. The mode is never the model's to choose, and every result
  names the one it used (`rollup_note`, `rollup_phrase`).
* Fields that exist: `Target.tractability { label modality value }`, `Target.safetyLiabilities { event
  eventId datasource literature url effects { direction dosing } biosamples { tissueLabel tissueId
  cellLabel cellFormat } studies { name description type } }`, `Disease.associatedTargets`,
  `AssociatedDisease/AssociatedTarget { score datatypeScores { id score } }`.
* There is **no** `Target.knownDrugs` in this schema version: known drugs and clinical candidates live on
  `Target.drugAndClinicalCandidates { count rows { id maxClinicalStage drug { ... } diseases { ... } } }`,
  which takes no pagination arguments (EGFR returns all 82 rows), so the row count is capped in code.
  `Drug` has `maximumClinicalStage`, not `isApproved`/`maximumClinicalTrialPhase`.
* A target that does not exist answers HTTP 200 with `data.target: null` (ENSG00000000000). A query with an
  unknown field answers HTTP 400, which the client maps to `LLMBadRequestError`; because our queries are
  fixed, that can only mean the schema moved under us, and failing is correct.
* GET on the endpoint answers HTTP 500, so POST is the only option.

An empty or null answer means "Open Targets does not list it", never "not a target" and never "no
evidence" (contract 16.0).
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from bioagents.genomics.cache import (
    MAX_BODY_BYTES,
    GenomicsHTTPClient,
    HttpCache,
    cache_key,
    sha256_hex,
)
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
from bioagents.targets.models import (
    Association,
    DatatypeScore,
    DiseaseTargetsPage,
    KnownDrugsPage,
    TargetProfile,
)

logger = logging.getLogger(__name__)

OPENTARGETS_HOST = "api.platform.opentargets.org"
OPENTARGETS_API_URL = f"https://{OPENTARGETS_HOST}/api/v4/graphql"
OPENTARGETS_HOSTS: frozenset[str] = frozenset({OPENTARGETS_HOST})

# Open Targets documents no rate limit; the shared polite spacing of the genomics client is used.
DEFAULT_MIN_INTERVAL_S = 0.34
# Defaults for callers of this module that pass no `Settings` (the tools in `targets/tools.py` always
# do, reading `Settings.ot_enable_indirect` and `Settings.ot_max_associations`, which exist: 16.8, 16.10).
# Owner's decision 2026-11-03: roll up evidence from descendant diseases, matching the Open Targets
# website's default. The model never supplies either value.
DEFAULT_ENABLE_INDIRECT = True
DEFAULT_MAX_ASSOCIATIONS = 25
DEFAULT_MAX_TARGETS = 25
DEFAULT_MAX_DRUG_ROWS = 50
MAX_PAGE_SIZE = 100  # our own cap: one page per call, never a crawl of 2,836 rows

_ENSEMBL_GENE_RE = re.compile(r"^ENSG[0-9]{6,15}$")
# EFO_0000249, MONDO_0004975, HP_0002511, Orphanet_801: a prefix and a numeric-ish local id.
_DISEASE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{1,19}_[A-Za-z0-9]{1,24}$")

# --------------------------------------------------------------------------------------- fixed queries
# Variables only. No part of these strings is ever built from a model argument.

_META_FIELDS = "meta { dataVersion { year month iteration } }"

TARGET_PROFILE_QUERY = """
query BioagentsTargetProfile($ensemblId: String!, $size: Int!, $indirect: Boolean!) {
  meta { dataVersion { year month iteration } }
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    biotype
    tractability { label modality value }
    safetyLiabilities {
      event
      eventId
      datasource
      literature
      url
      effects { direction dosing }
      biosamples { tissueLabel tissueId cellLabel cellFormat }
      studies { name description type }
    }
    drugAndClinicalCandidates { count }
    associatedDiseases(enableIndirect: $indirect, page: { index: 0, size: $size }) {
      count
      rows {
        score
        disease { id name }
        datatypeScores { id score }
      }
    }
  }
}
"""

DISEASE_TARGETS_QUERY = """
query BioagentsDiseaseTargets($efoId: String!, $size: Int!, $indirect: Boolean!) {
  meta { dataVersion { year month iteration } }
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(enableIndirect: $indirect, page: { index: 0, size: $size }) {
      count
      rows {
        score
        target { id approvedSymbol }
        datatypeScores { id score }
      }
    }
  }
}
"""

KNOWN_DRUGS_QUERY = """
query BioagentsKnownDrugs($ensemblId: String!) {
  meta { dataVersion { year month iteration } }
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    drugAndClinicalCandidates {
      count
      rows {
        id
        maxClinicalStage
        drug {
          id
          name
          drugType
          maximumClinicalStage
          mechanismsOfAction { rows { mechanismOfAction actionType } }
        }
        diseases { diseaseFromSource disease { id name } }
      }
    }
  }
}
"""

RELEASE_QUERY = f"query BioagentsRelease {{ {_META_FIELDS} }}"


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None (the same rule as the shared GET client)."""
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


class OpenTargetsHTTPClient(GenomicsHTTPClient):
    """The shared genomics client plus one GraphQL POST, for the Open Targets host only."""

    def post_json(self, url: str, payload: Any, *, use_cache: bool = True) -> Any:
        """POST a JSON body to an allow-listed URL and parse the JSON answer (cached by URL + body hash)."""
        host = self._check_url(url)
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        key = cache_key(url, {"post_body_sha256": sha256_hex(body)})
        if use_cache and self._cache is not None:
            cached = self._cache.read(key)
            if cached is not None:
                return json.loads(cached)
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
        # Only clean answers are cached: an error body is asked again next time.
        if use_cache and self._cache is not None and isinstance(parsed, dict) and not parsed.get("errors"):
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
            # Our queries are fixed, so a 4xx means the schema moved: fail rather than return less data.
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")
        if len(response.content) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(response.content)} bytes, more than this client accepts")
        return response.content


def opentargets_http_client(
    cache: HttpCache | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> OpenTargetsHTTPClient:
    """Open Targets' own client: that host only, polite spacing, retries and the shared disk cache."""
    return OpenTargetsHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=min_interval_s,
        allowed_hosts=OPENTARGETS_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


# ------------------------------------------------------------------------------------- argument checks


def check_ensembl_gene_id(value: str) -> str:
    """An Ensembl gene id without its version (ENSG00000130203); raises ValueError for anything else."""
    cleaned = (value or "").strip().split(".", 1)[0].upper()
    if not _ENSEMBL_GENE_RE.fullmatch(cleaned):
        raise ValueError(f"not an Ensembl gene id: {value!r} (expected e.g. ENSG00000130203)")
    return cleaned


def check_disease_id(value: str) -> str:
    """A disease id in Open Targets' form (EFO_0000249, MONDO_0004975); raises ValueError otherwise."""
    cleaned = (value or "").strip().replace(":", "_")
    if not _DISEASE_ID_RE.fullmatch(cleaned):
        raise ValueError(f"not a disease id: {value!r} (expected e.g. EFO_0000249 or MONDO_0004975)")
    return cleaned


def _page_size(value: int, *, default: int) -> int:
    """A page size inside our own cap; a nonsensical value falls back to the default rather than guessing."""
    try:
        size = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(size, MAX_PAGE_SIZE))


# -------------------------------------------------------------------------------------------- parsing


def _graphql(http: OpenTargetsHTTPClient, query: str, variables: dict[str, Any]) -> dict[str, Any]:
    """Run one fixed query and return its `data` block; a GraphQL error list raises ValueError."""
    if not isinstance(http, OpenTargetsHTTPClient):
        raise TypeError("Open Targets needs an OpenTargetsHTTPClient (see opentargets_http_client)")
    payload = http.post_json(OPENTARGETS_API_URL, {"query": query, "variables": variables})
    if not isinstance(payload, dict):
        raise ValueError("Open Targets returned a body that is not a JSON object")
    errors = [str(e.get("message", "")) for e in payload.get("errors") or [] if isinstance(e, dict)]
    data = payload.get("data")
    if errors:
        # Partial data with errors is not trusted: a dropped field would silently become "not found".
        raise ValueError(f"Open Targets query failed: {'; '.join(errors)[:300]}")
    if not isinstance(data, dict):
        raise ValueError("Open Targets returned no data block")
    return data


def _release_from_data(data: dict[str, Any]) -> str:
    """The data release (e.g. 26.09) from a response's `meta` block; raises if it is missing.

    Every result must record the release (contract 16.4), so a response without it is an error rather
    than a result with an unknown provenance.
    """
    meta = data.get("meta")
    version = meta.get("dataVersion") if isinstance(meta, dict) else None
    if not isinstance(version, dict):
        raise ValueError("Open Targets did not report its data release")
    year = str(version.get("year") or "").strip()
    month = str(version.get("month") or "").strip()
    iteration = version.get("iteration")
    if not year or not month:
        raise ValueError("Open Targets did not report its data release")
    release = f"{year}.{month.zfill(2)}"
    if iteration not in (None, ""):
        release = f"{release}.{iteration}"
    return release


def data_release(http: OpenTargetsHTTPClient) -> str:
    """The Open Targets data release this client is talking to, e.g. "26.09"."""
    return _release_from_data(_graphql(http, RELEASE_QUERY, {}))


def _float_or_none(value: Any) -> float | None:
    """A JSON number as a float, or None when the field is absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _datatype_scores(rows: Any) -> list[DatatypeScore]:
    """The datatype breakdown of one association; an empty or unusable breakdown raises ValueError.

    A score without its breakdown is a bug (contract 16.4), so there is deliberately no path here that
    returns an association with the overall number alone.
    """
    scores: list[DatatypeScore] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        name = row.get("id")
        value = _float_or_none(row.get("score"))
        if isinstance(name, str) and name and value is not None:
            scores.append(DatatypeScore(id=name, score=value))
    if not scores:
        raise ValueError("Open Targets returned an association score with no datatype breakdown")
    return scores


def _disease_association(row: Any) -> Association | None:
    """One row of a target's associated diseases, or None when the row is unusable."""
    if not isinstance(row, dict):
        return None
    score = _float_or_none(row.get("score"))
    disease = row.get("disease")
    if score is None or not isinstance(disease, dict):
        return None
    disease_id = disease.get("id")
    if not isinstance(disease_id, str) or not disease_id:
        return None
    return Association(
        disease_id=disease_id,
        disease_name=str(disease.get("name") or disease_id)[:400],
        score=score,
        datatype_scores=_datatype_scores(row.get("datatypeScores")),
    )


def _target_association(row: Any, *, disease_id: str, disease_name: str) -> Association | None:
    """One row of a disease's associated targets, carrying the disease that was asked about.

    The target never goes into a field named `disease_id`: the disease fields hold the queried disease and
    `target_id`/`target_symbol` hold this row's target.
    """
    if not isinstance(row, dict):
        return None
    score = _float_or_none(row.get("score"))
    target = row.get("target")
    if score is None or not isinstance(target, dict):
        return None
    target_id = target.get("id")
    if not isinstance(target_id, str) or not target_id:
        return None
    return Association(
        disease_id=disease_id,
        disease_name=disease_name or disease_id,
        score=score,
        datatype_scores=_datatype_scores(row.get("datatypeScores")),
        target_id=target_id,
        target_symbol=str(target.get("approvedSymbol") or "")[:64] or None,
    )


def _int_or_zero(value: Any) -> int:
    """A count field as a non-negative int (Open Targets types counts as Long, i.e. JSON number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _dict_rows(value: Any, limit: int) -> list[dict[str, Any]]:
    """At most `limit` dict rows from a JSON list, other entries skipped."""
    rows = [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []
    return rows[:limit]


# ---------------------------------------------------------------------------------------- public reads


def target_profile(
    http: OpenTargetsHTTPClient,
    ensembl_id: str,
    *,
    max_associations: int = DEFAULT_MAX_ASSOCIATIONS,
    enable_indirect: bool = DEFAULT_ENABLE_INDIRECT,
) -> TargetProfile | None:
    """One target's Open Targets profile, or None when Open Targets does not list that Ensembl gene id.

    None means "not in this source": it is not "not a target" and not "no evidence" (contract 16.0).
    Every association in the profile carries its datatype breakdown, which cannot be dropped here.
    """
    gene_id = check_ensembl_gene_id(ensembl_id)
    size = _page_size(max_associations, default=DEFAULT_MAX_ASSOCIATIONS)
    data = _graphql(
        http, TARGET_PROFILE_QUERY, {"ensemblId": gene_id, "size": size, "indirect": enable_indirect}
    )
    release = _release_from_data(data)
    target = data.get("target")
    if not isinstance(target, dict):
        logger.info("Open Targets %s does not list %s", release, gene_id)
        return None
    associated = target.get("associatedDiseases")
    rows = associated.get("rows") if isinstance(associated, dict) else None
    associations = [
        association
        for association in (_disease_association(row) for row in rows or [])
        if association is not None
    ]
    drugs = target.get("drugAndClinicalCandidates")
    return TargetProfile(
        ensembl_id=str(target.get("id") or gene_id),
        symbol=str(target.get("approvedSymbol") or gene_id)[:64],
        biotype=str(target.get("biotype") or "")[:64],
        tractability=_dict_rows(target.get("tractability"), 200),
        safety_liabilities=_dict_rows(target.get("safetyLiabilities"), 100),
        known_drugs_count=_int_or_zero(drugs.get("count") if isinstance(drugs, dict) else 0),
        associations=associations,
        release=release,
        associations_total=_int_or_zero(associated.get("count") if isinstance(associated, dict) else 0),
    )


def disease_targets(
    http: OpenTargetsHTTPClient,
    efo_id: str,
    *,
    max_targets: int = DEFAULT_MAX_TARGETS,
    enable_indirect: bool = DEFAULT_ENABLE_INDIRECT,
) -> list[Association]:
    """The highest-scoring targets Open Targets associates with one disease, each with its breakdown.

    Each row's `disease_id`/`disease_name` hold the disease that was asked about and `target_id`/
    `target_symbol` hold that row's target. An empty list means Open Targets lists no association, or
    does not know the disease id: never "no targets". `disease_targets_page` adds the total and the
    release, so a shown list always has its denominator.
    """
    return disease_targets_page(
        http, efo_id, max_targets=max_targets, enable_indirect=enable_indirect
    ).associations


def disease_targets_page(
    http: OpenTargetsHTTPClient,
    efo_id: str,
    *,
    max_targets: int = DEFAULT_MAX_TARGETS,
    enable_indirect: bool = DEFAULT_ENABLE_INDIRECT,
) -> DiseaseTargetsPage:
    """One page of a disease's associated targets, with the disease name, the total and the release."""
    disease_id = check_disease_id(efo_id)
    size = _page_size(max_targets, default=DEFAULT_MAX_TARGETS)
    data = _graphql(
        http, DISEASE_TARGETS_QUERY, {"efoId": disease_id, "size": size, "indirect": enable_indirect}
    )
    release = _release_from_data(data)
    disease = data.get("disease")
    if not isinstance(disease, dict):
        logger.info("Open Targets %s does not list disease %s", release, disease_id)
        return DiseaseTargetsPage(disease_id=disease_id, release=release)
    name = str(disease.get("name") or disease_id)[:400]
    associated = disease.get("associatedTargets")
    rows = associated.get("rows") if isinstance(associated, dict) else None
    out: list[Association] = []
    for row in rows or []:
        association = _target_association(row, disease_id=disease_id, disease_name=name)
        if association is not None:
            out.append(association)
    return DiseaseTargetsPage(
        disease_id=disease_id,
        disease_name=name,
        targets_total=_int_or_zero(associated.get("count") if isinstance(associated, dict) else 0),
        release=release,
        associations=out,
    )


def _mechanisms(drug: dict[str, Any], limit: int = 5) -> list[dict[str, str]]:
    """A drug's mechanisms of action as Open Targets lists them, capped."""
    block = drug.get("mechanismsOfAction")
    rows = block.get("rows") if isinstance(block, dict) else None
    out: list[dict[str, str]] = []
    for row in _dict_rows(rows, limit):
        mechanism = str(row.get("mechanismOfAction") or "")[:200]
        if mechanism:
            out.append({"mechanism": mechanism, "action_type": str(row.get("actionType") or "")[:40]})
    return out


def _drug_diseases(row: dict[str, Any], limit: int = 5) -> tuple[list[dict[str, str]], int]:
    """The diseases a drug row is linked to (first `limit`) and how many there are in total."""
    rows = row.get("diseases") if isinstance(row.get("diseases"), list) else []
    shown: list[dict[str, str]] = []
    for entry in _dict_rows(rows, limit):
        disease = entry.get("disease")
        shown.append(
            {
                "label_from_source": str(entry.get("diseaseFromSource") or "")[:200],
                "disease_id": str(disease.get("id") or "") if isinstance(disease, dict) else "",
                "disease_name": str(disease.get("name") or "")[:200] if isinstance(disease, dict) else "",
            }
        )
    return shown, len([entry for entry in rows if isinstance(entry, dict)])


def known_drugs(
    http: OpenTargetsHTTPClient, ensembl_id: str, *, max_rows: int = DEFAULT_MAX_DRUG_ROWS
) -> list[dict[str, Any]]:
    """Drugs and clinical candidates Open Targets lists against a target, highest clinical stage first.

    The rows come from `Target.drugAndClinicalCandidates`, which Open Targets aggregates from ChEMBL, so
    callers attach the ChEMBL share-alike note. An empty list means Open Targets lists none; it is not
    evidence that the target is undrugged. The total count is carried on each row as `rows_total` so a
    capped list can never look complete, and `known_drugs_page` keeps the release even for an empty list.
    """
    return known_drugs_page(http, ensembl_id, max_rows=max_rows).drugs


def known_drugs_page(
    http: OpenTargetsHTTPClient, ensembl_id: str, *, max_rows: int = DEFAULT_MAX_DRUG_ROWS
) -> KnownDrugsPage:
    """The drug rows for one target plus the total and the data release, in one call."""
    gene_id = check_ensembl_gene_id(ensembl_id)
    limit = max(1, min(int(max_rows), 200))
    data = _graphql(http, KNOWN_DRUGS_QUERY, {"ensemblId": gene_id})
    release = _release_from_data(data)
    target = data.get("target")
    if not isinstance(target, dict):
        logger.info("Open Targets %s does not list %s", release, gene_id)
        return KnownDrugsPage(ensembl_id=gene_id, release=release, found=False)
    block = target.get("drugAndClinicalCandidates")
    total = _int_or_zero(block.get("count") if isinstance(block, dict) else 0)
    rows = block.get("rows") if isinstance(block, dict) else None
    out: list[dict[str, Any]] = []
    for row in _dict_rows(rows, limit):
        drug = row.get("drug")
        if not isinstance(drug, dict):
            continue
        diseases, diseases_total = _drug_diseases(row)
        out.append(
            {
                "drug_chembl_id": str(drug.get("id") or "")[:32],
                "drug_name": str(drug.get("name") or "")[:200],
                "drug_type": str(drug.get("drugType") or "")[:64],
                "max_clinical_stage_for_this_target": str(row.get("maxClinicalStage") or "")[:32],
                "drug_maximum_clinical_stage": str(drug.get("maximumClinicalStage") or "")[:32],
                "mechanisms_of_action": _mechanisms(drug),
                "diseases": diseases,
                "diseases_total": diseases_total,
                "rows_total": total,
                "release": release,
            }
        )
    return KnownDrugsPage(
        ensembl_id=str(target.get("id") or gene_id),
        symbol=str(target.get("approvedSymbol") or "")[:64],
        rows_total=total,
        release=release,
        drugs=out,
    )
