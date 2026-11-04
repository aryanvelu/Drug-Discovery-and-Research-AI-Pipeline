"""gnomAD r4 population frequencies over GraphQL (contract 15.1).

`POST https://gnomad.broadinstitute.org/api`, dataset `gnomad_r4`. gnomAD allows 10 requests per IP per
60 s, so it gets its own client spaced `Settings.gnomad_min_interval_s` (6.5 s) apart; the spacing lock is
shared by every thread using that client, so concurrent tool calls queue rather than burst.

`GenomicsHTTPClient` only GETs, and `genomics/cache.py` belongs to another piece, so `GnomadHTTPClient`
subclasses it and adds one JSON POST that reuses the parent's host allow-list (`_check_url`), per-host
spacing and lock (`_wait_for_slot`), retry policy and Retry-After handling (`_sleep_before_retry`), the same
error mapping onto `bioagents.llm.errors`, the same body cap, and the same disk cache.

Verified live 2026-11-03: `variant(variantId: "21-25891796-C-T", dataset: gnomad_r4)` -> rsids
["rs63750066"], exome {ac 63, an 1461846, homozygote_count 0, filters [], faf95 {popmax 0.00029574,
popmax_population "amr"}, populations[{id, ac, an, homozygote_count}]} and genome {ac 10, an 152300}.
An absent variant answers HTTP 200 with `errors [{"message": "Variant not found"}]` and `variant: null`.

gnomAD is not a disease-free control set: frequency is context, never grounds for exclusion, and absence is
"not observed in gnomAD r4", never "benign".
"""
from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from bioagents.config import Settings
from bioagents.genomics.cache import MAX_BODY_BYTES, GenomicsHTTPClient, HttpCache, cache_key, sha256_hex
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
from bioagents.variants.models import (
    AlleleCounts,
    AncestryAF,
    NormalisedVariant,
    NotQueryable,
    PopulationFrequency,
    require_agreement,
)
from bioagents.variants.normalise import GNOMAD_HOST

logger = logging.getLogger(__name__)

GNOMAD_API_URL = f"https://{GNOMAD_HOST}/api"
GNOMAD_DATASET = "gnomad_r4"
GNOMAD_RELEASE = "gnomAD v4 (API dataset gnomad_r4; the API does not state the minor release)"
Z_95 = 1.959963984540054  # two-sided 95% normal quantile, for the Wilson interval
_VARIANT_ID_RE = re.compile(r"^([1-9]|1[0-9]|2[0-2]|X|Y)-[1-9][0-9]{0,8}-[ACGT]{1,200}-[ACGT]{1,200}$")
_NOT_FOUND_MESSAGES = ("variant not found",)

_SEQUENCING_FIELDS = "ac an af homozygote_count filters faf95 { popmax popmax_population } populations { id ac an homozygote_count }"
VARIANT_QUERY = (
    "query VariantFrequency($variantId: String!) { "
    f"variant(variantId: $variantId, dataset: {GNOMAD_DATASET}) {{ "
    f"variant_id rsids exome {{ {_SEQUENCING_FIELDS} }} genome {{ {_SEQUENCING_FIELDS} }} }} }}"
)


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None (same rule as the GET client)."""
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


class GnomadHTTPClient(GenomicsHTTPClient):
    """The shared genomics client plus one GraphQL POST, for gnomAD only."""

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
        # Only clean answers are cached: an error or "not found" is asked again next time.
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
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")
        if len(response.content) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(response.content)} bytes, more than this client accepts")
        return response.content


def gnomad_http_client(
    settings: Settings,
    cache: HttpCache | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GnomadHTTPClient:
    """gnomAD's own client: gnomAD host only, spaced by `settings.gnomad_min_interval_s`."""
    return GnomadHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=settings.gnomad_min_interval_s,
        allowed_hosts=frozenset({GNOMAD_HOST}),
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def wilson_interval(ac: int, an: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for ac successes out of an trials (95% by default), clamped to [0, 1]."""
    if an <= 0 or ac < 0 or ac > an:
        raise ValueError("Wilson interval needs 0 <= ac <= an and an > 0")
    p = ac / an
    z2 = z * z
    denominator = 1 + z2 / an
    centre = (p + z2 / (2 * an)) / denominator
    half = z * math.sqrt(p * (1 - p) / an + z2 / (4 * an * an)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _int_or_none(value: Any) -> int | None:
    """An integer field, or None if absent or not an integer."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _allele_counts(block: Any) -> AlleleCounts | None:
    """Counts for one sequencing set; None when it is absent or has no called alleles."""
    if not isinstance(block, dict):
        return None
    ac, an = _int_or_none(block.get("ac")), _int_or_none(block.get("an"))
    if ac is None or an is None or an <= 0 or ac > an:
        return None
    return AlleleCounts(
        ac=ac, an=an, af=ac / an, af_ci95=wilson_interval(ac, an), homozygotes=_int_or_none(block.get("homozygote_count"))
    )


def _ancestry(block: Any, data_type: str) -> list[AncestryAF]:
    """Per-ancestry counts, leaving out the XX/XY splits (sex is not an ancestry group)."""
    rows: list[AncestryAF] = []
    for population in block.get("populations") or [] if isinstance(block, dict) else []:
        if not isinstance(population, dict):
            continue
        group = str(population.get("id") or "")
        if not group or group in {"XX", "XY"} or group.endswith(("_XX", "_XY")):
            continue
        ac, an = _int_or_none(population.get("ac")), _int_or_none(population.get("an"))
        if ac is None or an is None:
            continue
        rows.append(
            AncestryAF(
                group=group, data_type=data_type, ac=ac, an=an,  # type: ignore[arg-type]
                af=(ac / an) if an > 0 else None, homozygotes=_int_or_none(population.get("homozygote_count")),
            )
        )
    return rows


def _faf95(block: Any) -> float | None:
    """The filtering allele frequency (95%) maximum across groups for one sequencing set."""
    faf = block.get("faf95") if isinstance(block, dict) else None
    value = faf.get("popmax") if isinstance(faf, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def population_frequency(gnomad_http: GnomadHTTPClient, variant: NormalisedVariant) -> PopulationFrequency | None:
    """gnomAD r4 frequencies for a normalised variant; None means "not observed in gnomAD r4", nothing more."""
    require_agreement(variant)
    if not isinstance(gnomad_http, GnomadHTTPClient):
        raise TypeError("gnomAD needs its own GnomadHTTPClient (6.5 s spacing), not the shared client")
    gnomad_id = variant.gnomad_id
    if not gnomad_id or not _VARIANT_ID_RE.fullmatch(gnomad_id):
        raise NotQueryable(
            "This variant has no gnomAD-style id (chromosome-position-reference-alternate on GRCh38), so its "
            "frequency was not looked up. That is not the same as not observed."
        )
    payload = gnomad_http.post_json(GNOMAD_API_URL, {"query": VARIANT_QUERY, "variables": {"variantId": gnomad_id}})
    if not isinstance(payload, dict):
        raise ValueError("gnomAD returned an unexpected body")
    errors = [str(e.get("message", "")) for e in payload.get("errors") or [] if isinstance(e, dict)]
    data = (payload.get("data") or {}).get("variant") if isinstance(payload.get("data"), dict) else None
    if data is None:
        if errors and all(m.strip().lower() in _NOT_FOUND_MESSAGES for m in errors):
            return None
        raise ValueError(f"gnomAD query failed: {'; '.join(errors)[:300] or 'no data returned'}")
    if not isinstance(data, dict):
        raise ValueError("gnomAD returned an unexpected variant block")
    returned_id = data.get("variant_id")
    if returned_id != gnomad_id:
        raise NotQueryable(
            f"gnomAD answered for {str(returned_id)[:80]!r}, not the requested {gnomad_id}; nothing from that "
            "answer is used."
        )
    exome, genome = data.get("exome"), data.get("genome")
    faf_values = [v for v in (_faf95(exome), _faf95(genome)) if v is not None]
    filters = [
        f"{name}:{f}" for name, block in (("exome", exome), ("genome", genome)) if isinstance(block, dict)
        for f in block.get("filters") or [] if isinstance(f, str)
    ]
    return PopulationFrequency(
        gnomad_id=gnomad_id,
        dataset=GNOMAD_DATASET,
        exome=_allele_counts(exome),
        genome=_allele_counts(genome),
        faf95_max=max(faf_values) if faf_values else None,
        ancestry=_ancestry(exome, "exome") + _ancestry(genome, "genome"),
        filters=filters,
        release=GNOMAD_RELEASE,
        # Errors returned alongside data mean part of the answer may be missing: never dropped silently.
        warnings=[f"gnomAD GraphQL error: {m[:200]}" for m in errors[:5]],
    )
