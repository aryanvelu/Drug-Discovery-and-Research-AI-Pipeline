"""Ensembl REST reads for agent 8: release, gene and transcript lookups, sequences (contract 15.3).

Verified live on 2026-11-03 (rule 10), not taken from memory:

* `GET /info/software` with `Accept: application/json` returns `{"release": 116}`.
* `GET /lookup/id/{ENSG}?expand=1` returns the gene with a `Transcript` list. Each transcript has `id`,
  `version`, `biotype`, `is_canonical` (0/1), `length` (cDNA nt), `Exon` (genomic `start`/`end`) and, for
  coding transcripts, `Translation` (`id`, `length` in aa, genomic `start`/`end` that INCLUDE the stop codon:
  GBA1 ENST00000368373 gives 1611 nt = (536 + 1) x 3). There is no MANE flag (the research saw the same with
  `mane=1`), so MANE status comes from the MANE summary file instead. A GBA1 lookup took 34 s.
* `GET /sequence/id/{ENST}?type=cdna|cds|protein` returns `{"id", "seq", "version", "molecule", ...}`. A
  versioned id (`ENST00000368373.8`) is answered with HTTP 400 "not found", so requests always use the
  stable id and the version is compared afterwards. For `type=protein` the `id` is the ENSP id.
* An unknown id is HTTP 400 with a JSON error; the service also answered 503/500 intermittently, which the
  client retries.

Rate limit: 55,000 requests per hour (about 15/s) per the research; the default 0.34 s spacing is far
below.
"""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.llm.errors import LLMBadRequestError
from bioagents.llm.retry import RetryPolicy

logger = logging.getLogger(__name__)

ENSEMBL_HOST = "rest.ensembl.org"
NCBI_FTP_HOST = "ftp.ncbi.nlm.nih.gov"
GTEX_HOST = "gtexportal.org"
# This piece's own allow-list (contract 15.0): the model never supplies a URL, and only these hosts exist.
TRANSCRIPT_HOSTS: frozenset[str] = frozenset({ENSEMBL_HOST, NCBI_FTP_HOST, GTEX_HOST})

ENSEMBL_BASE = f"https://{ENSEMBL_HOST}"
JSON_ACCEPT = "application/json"
# A gene lookup with expand=1 took 34 s live; anything shorter would time out on large genes.
DEFAULT_TIMEOUT_S = 120.0

SequenceType = Literal["cdna", "cds", "protein"]


class ReleaseKeyedCache(HttpCache):
    """An HttpCache that keeps bodies under `<root>/ensembl_<release>`, the release last read live from Ensembl.

    Ensembl data is fixed within a release, so it may be cached without a TTL only if the cache is keyed by
    the release: once Ensembl moves on, a new directory is used, so release-116 bodies are never served under
    a release-117 label. Until the live release is known, nothing is read from or written to the cache.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(Path(root))
        self.root = Path(root)
        self.release: int | None = None

    def use_release(self, release: int) -> None:
        """Switch to the directory of `release` (directory first, so a reader never sees the bare root)."""
        self.directory = self.root / f"ensembl_{release}"
        self.release = release

    def read(self, key: str) -> bytes | None:
        """Cached body for the current release; None while the release is unknown."""
        return None if self.release is None else super().read(key)

    def write(self, key: str, body: bytes) -> None:
        """Store a body for the current release; skipped while the release is unknown."""
        if self.release is not None:
            super().write(key, body)


class TranscriptsHTTPClient(GenomicsHTTPClient):
    """The genomics client with a release-keyed cache that `ensembl_release` keeps pointed at the live release."""

    def __init__(self, cache: ReleaseKeyedCache | None, **kwargs: Any) -> None:
        super().__init__(cache, **kwargs)
        self.release_cache = cache


def make_transcripts_client(
    cache_dir: Path | None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """An HTTP client limited to Ensembl REST, NCBI FTP and GTEx, caching under `cache_dir/ensembl_<release>`."""
    cache = ReleaseKeyedCache(Path(cache_dir)) if cache_dir is not None else None
    return TranscriptsHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        allowed_hosts=TRANSCRIPT_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def ensembl_release(http: GenomicsHTTPClient) -> int:
    """The Ensembl release the REST service is serving now (never cached: it changes between releases).

    It also points a `TranscriptsHTTPClient`'s cache at this release, so later cached reads match it.
    """
    payload = http.get_json(f"{ENSEMBL_BASE}/info/software", accept=JSON_ACCEPT, use_cache=False)
    release = payload.get("release") if isinstance(payload, dict) else None
    if isinstance(release, bool) or not isinstance(release, int) or release <= 0:
        raise ValueError("Ensembl /info/software did not report a release number")
    if isinstance(http, TranscriptsHTTPClient) and http.release_cache is not None:
        http.release_cache.use_release(release)
    return release


def _lookup(http: GenomicsHTTPClient, stable_id: str) -> dict[str, Any] | None:
    """`/lookup/id/{id}?expand=1`; None when Ensembl does not know the id (HTTP 400), never an empty dict."""
    try:
        payload = http.get_json(f"{ENSEMBL_BASE}/lookup/id/{stable_id}", {"expand": 1}, accept=JSON_ACCEPT)
    except LLMBadRequestError:
        logger.info("Ensembl lookup does not list %s", stable_id)
        return None
    return payload if isinstance(payload, dict) else None


def lookup_gene(http: GenomicsHTTPClient, ensembl_gene_id: str) -> dict[str, Any] | None:
    """The Ensembl gene record with its transcripts, or None if Ensembl does not list this gene id."""
    stable = (ensembl_gene_id or "").strip().split(".", 1)[0].upper()
    if not stable.startswith("ENSG") or not stable[4:].isdigit():
        raise ValueError("ensembl_gene_id must look like ENSG00000177628")
    record = _lookup(http, stable)
    if record is not None and record.get("object_type") not in (None, "Gene"):
        raise ValueError(f"Ensembl returned a {record.get('object_type')!r} for a gene id")
    return record


def lookup_transcript(http: GenomicsHTTPClient, stable_transcript_id: str) -> dict[str, Any] | None:
    """The Ensembl transcript record (version, biotype, exons, translation), or None if not listed."""
    record = _lookup(http, stable_transcript_id)
    if record is not None and record.get("object_type") not in (None, "Transcript"):
        raise ValueError(f"Ensembl returned a {record.get('object_type')!r} for a transcript id")
    return record


def fetch_sequence(
    http: GenomicsHTTPClient, stable_transcript_id: str, seq_type: SequenceType
) -> dict[str, Any] | None:
    """`/sequence/id/{ENST}?type=...` as a dict with `seq` (upper case), or None if Ensembl has no such sequence."""
    if seq_type not in ("cdna", "cds", "protein"):
        raise ValueError(f"unknown sequence type: {seq_type!r}")
    try:
        payload = http.get_json(
            f"{ENSEMBL_BASE}/sequence/id/{stable_transcript_id}", {"type": seq_type}, accept=JSON_ACCEPT
        )
    except LLMBadRequestError:
        logger.info("Ensembl has no %s sequence for %s", seq_type, stable_transcript_id)
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("seq"), str):
        raise ValueError(f"Ensembl returned no {seq_type} sequence string for {stable_transcript_id}")
    return {**payload, "seq": payload["seq"].strip().upper()}


def cds_length_from_record(record: dict[str, Any]) -> int | None:
    """Coding length in nt from the exons and the translation span (stop codon included); None if non-coding."""
    translation = record.get("Translation")
    exons = record.get("Exon")
    if not isinstance(translation, dict) or not isinstance(exons, list):
        return None
    start, end = translation.get("start"), translation.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    total = 0
    for exon in exons:
        if not isinstance(exon, dict):
            continue
        ex_start, ex_end = exon.get("start"), exon.get("end")
        if isinstance(ex_start, int) and isinstance(ex_end, int):
            total += max(0, min(ex_end, end) - max(ex_start, start) + 1)
    return total or None
