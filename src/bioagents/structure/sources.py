"""Sequence and structure sources for agent 6 (contract section 14.1).

Everything here reads API *metadata*. No coordinates are parsed and no geometry is computed: that is
piece 4.4, which is blocked on a geometry dependency. `submit_prediction` and `predict_mutation_effect`
do not exist, by contract section 14.3.

Endpoints, field names and traps come from `research/01-structure-and-variants.md`, whose entries marked
`[V]` were confirmed with live calls on 2026-10-29 (rule 10). The ones that matter here:

* UniProt REST, sequence of record: `https://rest.uniprot.org/uniprotkb/{acc}.json`, isoform sequences as
  `{acc}-N.fasta`; the entry release travels in the `x-uniprot-release` response header [V].
* PDBe REST v2, SIFTS: `https://www.ebi.ac.uk/pdbe/api/v2/mappings/uniprot/{pdb_id}` returns per-chain
  segments with `unp_start`, `unp_end`, `residue_number` and `author_residue_number` [V]. Residue
  numbering is NEVER guessed: it comes from these segments, and a segment whose UniProt span and
  structure span disagree in length is dropped rather than interpolated.
* AlphaFold DB: `https://alphafold.ebi.ac.uk/api/prediction/{accession}` returns `cifUrl`, `pdbUrl`,
  `latestVersion` [V]. **File URLs are used only as returned**: a constructed `..._model_v4.pdb` URL
  answered 404 [V]. **Every AFDB request carries a descriptive User-Agent with a contact address**,
  because the file host answers 403 to a default agent [V]. A 404 on a file means the version moved.
* RCSB: Search API POST `https://search.rcsb.org/rcsbsearch/v2/query` finds entries for a UniProt
  accession; Data API `https://data.rcsb.org/rest/v1/core/entry/{id}` gives method, resolution and title
  [V]; coordinate files come from `https://files.rcsb.org/download/{id}.cif` (documented static file
  service, not rate limited) [V].

Source priority is experimental PDB first, then AlphaFold DB (contract section 14).

The polite spacing between requests is not implemented here: the interval for a host is enforced against
the process-wide clock of `bioagents.genomics.throttle`, the project's only implementation of request
spacing. The rate a host sees is per IP, not per client object, so a per-instance clock would give every
newly constructed client a free, unspaced request to UniProt, PDBe, AFDB or RCSB.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

from bioagents.genomics.throttle import HostThrottle, throttle_for_clock
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.retry import RetryPolicy, retry_wait
from bioagents.structure.cache import ResponseCache
from bioagents.config import is_usable_contact_email

logger = logging.getLogger(__name__)

PROJECT_NAME = "Drug-Discovery-and-Research-AI-Pipeline"
TOOL_VERSION = "bioagents.structure/0.1"

UNIPROT_BASE = "https://rest.uniprot.org"
PDBE_BASE = "https://www.ebi.ac.uk/pdbe/api/v2"
AFDB_BASE = "https://alphafold.ebi.ac.uk/api"
RCSB_DATA_BASE = "https://data.rcsb.org/rest/v1"
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_FILES_BASE = "https://files.rcsb.org/download"

# Only these hosts may serve us a file. The AFDB response decides the path, but not the host, so a
# poisoned or changed API response cannot make us download from somewhere else.
ALLOWED_FILE_HOSTS = frozenset({"files.rcsb.org", "alphafold.ebi.ac.uk", "www.ebi.ac.uk"})

MAX_FILE_BYTES = 200_000_000  # mmCIF entries are far smaller; this only stops a runaway download
MAX_METADATA_BYTES = 40_000_000

# RCSB documents "a handful of requests per second" and asks for backoff on HTTP 429; PDBe, AFDB and
# UniProt publish no number, so one request per 200 ms per host is the default for all of them.
DEFAULT_MIN_INTERVAL_S = 0.2

# UniProt accession, optionally with an isoform suffix (P10636, P10636-8, A0A023GPI8).
_ACCESSION_RE = re.compile(r"^(?P<acc>[A-NR-Z][0-9][A-Z0-9]{3}[0-9]([A-Z][A-Z0-9]{2}[0-9])?|[OPQ][0-9][A-Z0-9]{3}[0-9])(?:-(?P<iso>[0-9]{1,3}))?$")
# 4-character PDB id or the 12-character form (pdb_00001tup), both accepted by the Data API [V].
_PDB_ID_RE = re.compile(r"^(?:[0-9][A-Za-z0-9]{3}|pdb_[A-Za-z0-9]{8})$")
_FASTA_SEQUENCE_RE = re.compile(r"^[A-Z]+$")

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",  # selenomethionine: modelled in place of methionine
}


class ResourceNotFound(LLMBadRequestError):
    """HTTP 404: no such entry, or (for an AlphaFold DB file) the version moved."""


class Protein(BaseModel):
    """A UniProt sequence of record, with the version and release that identify it in provenance."""

    uniprot_id: str
    sequence: str
    sequence_version: int
    release: str
    isoforms: list[str] = []
    signal_peptide_end: int | None = None


class StructureHit(BaseModel):
    """One structure we could use: an experimental PDB entry or an AlphaFold DB model."""

    kind: Literal["experimental", "predicted"]
    identifier: str
    method: str | None = None
    resolution_a: float | None = None
    chains: list[str] = []
    title: str
    url: str
    file_format: str
    version: str | None = None
    mutated_residues: list[str] = []


class ResidueMapping(BaseModel):
    """One SIFTS mapping of a UniProt position onto a chain of a PDB entry."""

    pdb_id: str
    chain: str
    author_residue_number: int
    pdb_sequence_index: int
    uniprot_position: int
    residue_one_letter: str
    observed: bool


@dataclass(frozen=True)
class Fetched:
    """One HTTP response body plus the headers we keep (header names are lower-case)."""

    url: str
    status_code: int
    headers: Mapping[str, str] = field(default_factory=dict)
    text: str = ""
    from_cache: bool = False

    def json(self) -> Any:
        """Parse the body as JSON; a non-JSON body is a bad response, not a retryable one."""
        try:
            return json.loads(self.text)
        except ValueError:
            raise LLMBadRequestError(f"{_host(self.url)} did not return JSON") from None


def _host(url: str) -> str:
    """Host part of a URL, for messages that must not repeat a full query string."""
    return urlsplit(url).hostname or "the server"


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None if the header is absent or not a number."""
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


class StructureHttp:
    """HTTP access to UniProt, PDBe, AlphaFold DB and RCSB: descriptive User-Agent, spacing, retries, cache.

    The User-Agent names the project and a contact address on *every* request, because the AlphaFold DB
    file host answers 403 to a default agent (research 01, verified live).
    """

    def __init__(
        self,
        contact_email: str,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        cache: ResponseCache | None = None,
        timeout_s: float = 30.0,
        retry: RetryPolicy = RetryPolicy(),
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        max_file_bytes: int = MAX_FILE_BYTES,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        throttle: HostThrottle | None = None,
    ) -> None:
        contact = (contact_email or "").strip()
        if not is_usable_contact_email(contact):
            raise ValueError("StructureHttp needs a contact email: AlphaFold DB refuses anonymous agents")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be >= 0")
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be > 0")
        self.contact_email = contact
        self.user_agent = f"bioagents-structure/0.1 ({PROJECT_NAME}; mailto:{contact})"
        self.min_interval_s = min_interval_s
        self.max_file_bytes = max_file_bytes
        self._cache = cache
        self._retry = retry
        self._sleep = sleep
        self._clock = clock  # kept for subclasses; the spacing clock itself lives on the throttle
        self._rng = rng
        # The clock for each host is process-wide, not per client: the rate a host sees is per IP, so a
        # second client must not start with a free, unspaced request to it (throttle.py).
        self._throttle = throttle if throttle is not None else throttle_for_clock(clock)
        self._http = client or httpx.Client(
            transport=transport,
            timeout=timeout_s,
            follow_redirects=True,
            # Let httpx send its own Accept-Encoding: UniProt double-gzips a bare "gzip" (seen 2026-11-03).
            headers={"User-Agent": self.user_agent},
        )
        self._http.headers["User-Agent"] = self.user_agent  # also set on an injected client

    def close(self) -> None:
        """Close the underlying connection pool."""
        self._http.close()

    def __enter__(self) -> StructureHttp:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def get_json(self, url: str, *, params: Mapping[str, str] | None = None) -> Fetched:
        """GET a JSON metadata document (cached, retried); 404 raises ResourceNotFound."""
        return self._request("GET", url, params=params, accept="application/json")

    def get_text(self, url: str) -> Fetched:
        """GET a text document such as a FASTA sequence (cached, retried)."""
        return self._request("GET", url, accept="text/plain")

    def post_json(self, url: str, *, json_body: Any) -> Fetched:
        """POST a JSON query (the RCSB Search API only takes POST) and return the JSON body."""
        body = json.dumps(json_body, sort_keys=True).encode("utf-8")
        return self._request("POST", url, body=body, accept="application/json")

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        body: bytes | None = None,
        accept: str,
    ) -> Fetched:
        full_url = str(httpx.URL(url, params=dict(params) if params else None))
        if self._cache is not None:
            hit = self._cache.get(method, full_url, body)
            if hit is not None:
                logger.debug("%s %s served from cache", method, _host(full_url))
                return Fetched(full_url, hit.status_code, dict(hit.headers), hit.text, from_cache=True)
        attempt = 1
        while True:
            try:
                fetched = self._attempt(method, full_url, body, accept)
                break
            except RetryableLLMError as exc:
                if attempt >= self._retry.max_attempts:
                    raise
                delay = retry_wait(self._retry, attempt, self._rng(), exc.retry_after_s)
                if delay is None:  # asked for longer than the policy allows: give up without waiting
                    logger.warning(
                        "%s %s failed (%s); server asked for %.0fs, longer than the %.0fs limit; not retrying",
                        method, _host(full_url), type(exc).__name__, exc.retry_after_s, self._retry.max_delay_s,
                    )
                    raise
                logger.warning(
                    "%s %s failed (%s); retry %d/%d in %.2fs",
                    method, _host(full_url), type(exc).__name__, attempt, self._retry.max_attempts - 1, delay,
                )
                self._sleep(delay)
                attempt += 1
        if self._cache is not None:
            self._cache.put(
                method, full_url, body,
                status_code=fetched.status_code, headers=fetched.headers, text=fetched.text,
            )
        return fetched

    def _attempt(self, method: str, url: str, body: bytes | None, accept: str) -> Fetched:
        """One spaced request; maps transport and status failures onto the shared error types."""
        self._wait_for_slot(_host(url))
        headers = {"Accept": accept}
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            response = self._http.request(method, url, content=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{_host(url)} timed out ({type(exc).__name__})") from None
        except httpx.TransportError as exc:
            raise LLMConnectionError(f"connection to {_host(url)} failed ({type(exc).__name__})") from None
        self._raise_for_status(response, url, method)
        text = response.text
        if len(text.encode("utf-8", "ignore")) > MAX_METADATA_BYTES:
            raise LLMBadRequestError(f"{_host(url)} returned an unexpectedly large metadata document")
        return Fetched(url, response.status_code, {k.lower(): v for k, v in response.headers.items()}, text)

    def _raise_for_status(self, response: httpx.Response, url: str, method: str) -> None:
        """Turn an error status into the right error type (404 is its own, so callers can act on it)."""
        status = response.status_code
        host = _host(url)
        logger.debug("%s %s -> %d", method, host, status)
        if status == 429:
            raise LLMRateLimitError(f"{host} rate limit (HTTP 429)", retry_after_s=_retry_after_seconds(response))
        if status >= 500:
            raise LLMServerError(f"{host} server error (HTTP {status})", retry_after_s=_retry_after_seconds(response))
        if status in (401, 403):
            # AFDB's file host answers 403 to a default User-Agent; ours is descriptive, so say what to check.
            raise LLMAuthError(f"{host} refused the request (HTTP {status}); check the User-Agent and contact address")
        if status == 404:
            raise ResourceNotFound(f"{host} has no such record (HTTP 404)")
        if status >= 400:
            raise LLMBadRequestError(f"{host} rejected the request (HTTP {status})")

    def _wait_for_slot(self, host: str) -> None:
        """Sleep so that consecutive requests to one host are at least `min_interval_s` apart.

        The interval is this client's (unchanged); the clock it is measured against is shared with every
        other client in the process, so a second client cannot hand itself a free request to the host.
        """
        self._throttle.wait_for_slot(host, self.min_interval_s, self._sleep)

    def download(self, url: str, destination: Path) -> int:
        """Stream a file to `destination` (atomically, size-capped, retried) and return the bytes written."""
        host = _host(url)
        if urlsplit(url).scheme != "https" or host not in ALLOWED_FILE_HOSTS:
            raise ValueError(f"refusing to download from {host!r}: not an allowed structure file host")
        attempt = 1
        while True:
            try:
                return self._download_once(url, destination, host)
            except RetryableLLMError as exc:
                if attempt >= self._retry.max_attempts:
                    raise
                delay = retry_wait(self._retry, attempt, self._rng(), exc.retry_after_s)
                if delay is None:
                    logger.warning("download from %s failed (%s); not retrying", host, type(exc).__name__)
                    raise
                logger.warning(
                    "download from %s failed (%s); retry %d/%d in %.2fs",
                    host, type(exc).__name__, attempt, self._retry.max_attempts - 1, delay,
                )
                self._sleep(delay)
                attempt += 1

    def _download_once(self, url: str, destination: Path, host: str) -> int:
        """One streamed download attempt; a partial file is never left behind."""
        self._wait_for_slot(host)
        temporary = destination.with_name(destination.name + ".part")
        written = 0
        try:
            with self._http.stream("GET", url, headers={"Accept": "*/*"}) as response:
                self._raise_for_status(response, url, "GET")
                with temporary.open("wb") as handle:
                    for block in response.iter_bytes():
                        written += len(block)
                        if written > self.max_file_bytes:
                            raise LLMBadRequestError(
                                f"{host} sent more than the {self.max_file_bytes}-byte limit; download abandoned"
                            )
                        handle.write(block)
        except httpx.TimeoutException as exc:
            temporary.unlink(missing_ok=True)
            raise LLMTimeoutError(f"{host} timed out ({type(exc).__name__})") from None
        except httpx.TransportError as exc:
            temporary.unlink(missing_ok=True)
            raise LLMConnectionError(f"connection to {host} failed ({type(exc).__name__})") from None
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        os.replace(temporary, destination)
        return written


# --------------------------------------------------------------------------------------------------
# UniProt: the sequence of record
# --------------------------------------------------------------------------------------------------


def split_accession(uniprot_id: str) -> tuple[str, str | None]:
    """Split "P10636-8" into ("P10636", "8"); raises ValueError on anything that is not an accession."""
    candidate = (uniprot_id or "").strip().upper()
    match = _ACCESSION_RE.fullmatch(candidate)
    if match is None:
        raise ValueError(f"not a UniProt accession: {uniprot_id!r}")
    return match.group("acc"), match.group("iso")


def _sequence_from_entry(data: Any) -> str:
    """The canonical sequence of a UniProt entry JSON document."""
    if not isinstance(data, dict):
        raise LLMBadRequestError("UniProt returned an unexpected document")
    sequence = (data.get("sequence") or {}).get("value") if isinstance(data.get("sequence"), dict) else None
    if not isinstance(sequence, str) or not sequence:
        raise LLMBadRequestError("UniProt entry carries no sequence")
    sequence = sequence.strip().upper()
    if not _FASTA_SEQUENCE_RE.fullmatch(sequence):
        raise LLMBadRequestError("UniProt sequence contains characters that are not amino-acid codes")
    return sequence


def _sequence_version(data: Any) -> int:
    """`entryAudit.sequenceVersion` (or the version on the sequence block); 0 means "not stated"."""
    for holder, key in (("entryAudit", "sequenceVersion"), ("sequence", "version")):
        block = data.get(holder) if isinstance(data, dict) else None
        if isinstance(block, dict) and isinstance(block.get(key), int):
            return int(block[key])
    logger.warning("UniProt entry states no sequence version; recording 0 in provenance")
    return 0


def _signal_peptide_end(data: Any) -> int | None:
    """Last residue of the signal peptide, which is the offset between mature and UniProt numbering."""
    features = data.get("features") if isinstance(data, dict) else None
    if not isinstance(features, list):
        return None
    for feature in features:
        if not isinstance(feature, dict):
            continue
        if str(feature.get("type", "")).strip().lower() not in ("signal", "signal peptide"):
            continue
        end = (feature.get("location") or {}).get("end") if isinstance(feature.get("location"), dict) else None
        value = end.get("value") if isinstance(end, dict) else None
        if isinstance(value, int) and value > 0:
            return value
    return None


def _isoform_ids(data: Any, accession: str) -> list[str]:
    """Named isoform accessions from the ALTERNATIVE PRODUCTS comment, minus the displayed (canonical) one."""
    found: set[str] = set()
    comments = data.get("comments") if isinstance(data, dict) else None
    for comment in comments if isinstance(comments, list) else []:
        if not isinstance(comment, dict) or str(comment.get("commentType", "")).upper() != "ALTERNATIVE PRODUCTS":
            continue
        for isoform in comment.get("isoforms") or []:
            if not isinstance(isoform, dict):
                continue
            # The "Displayed" isoform is the canonical sequence we already hold.
            if str(isoform.get("isoformSequenceStatus", "")).lower() == "displayed":
                continue
            for identifier in isoform.get("isoformIds") or []:
                if isinstance(identifier, str) and identifier.upper().startswith(accession):
                    found.add(identifier.upper())
    return sorted(found)


def parse_fasta_sequence(text: str) -> str:
    """The sequence from a single-record FASTA document, upper-cased and without whitespace."""
    letters = "".join(line.strip() for line in text.splitlines() if line and not line.startswith(">"))
    sequence = letters.upper()
    if not sequence or not _FASTA_SEQUENCE_RE.fullmatch(sequence):
        raise LLMBadRequestError("UniProt did not return a usable FASTA sequence")
    return sequence


def fetch_protein(http: StructureHttp, uniprot_id: str) -> Protein:
    """Fetch the UniProt sequence of record for an accession or isoform (e.g. "P10636" or "P10636-8").

    The canonical entry always supplies the version, release and isoform list. For an isoform id the
    sequence comes from `{acc}-N.fasta`, and `signal_peptide_end` is left unset because the canonical
    feature positions do not necessarily apply to a different isoform.
    """
    accession, isoform = split_accession(uniprot_id)
    entry = http.get_json(f"{UNIPROT_BASE}/uniprotkb/{accession}.json")
    data = entry.json()
    release = entry.headers.get("x-uniprot-release") or entry.headers.get("x-uniprot-release-date") or "unknown"
    canonical_sequence = _sequence_from_entry(data)  # also rejects an entry we could not parse
    isoform_ids = _isoform_ids(data, accession)
    if isoform is None:
        sequence = canonical_sequence
        signal_end = _signal_peptide_end(data)
    else:
        fasta = http.get_text(f"{UNIPROT_BASE}/uniprotkb/{accession}-{isoform}.fasta")
        sequence = parse_fasta_sequence(fasta.text)
        signal_end = None
        logger.debug("isoform %s-%s fetched; signal-peptide offset not applied to an isoform", accession, isoform)
    return Protein(
        uniprot_id=f"{accession}-{isoform}" if isoform else accession,
        sequence=sequence,
        sequence_version=_sequence_version(data),
        release=release,
        isoforms=isoform_ids,
        signal_peptide_end=signal_end,
    )


# --------------------------------------------------------------------------------------------------
# Structures: experimental PDB entries first, then AlphaFold DB
# --------------------------------------------------------------------------------------------------


def _rcsb_uniprot_query(accession: str, rows: int) -> dict[str, Any]:
    """RCSB Search API body for "experimental entries whose polymer entity references this UniProt accession"."""
    return {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": (
                            "rcsb_polymer_entity_container_identifiers."
                            "reference_sequence_identifiers.database_accession"
                        ),
                        "operator": "exact_match",
                        "value": accession,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": (
                            "rcsb_polymer_entity_container_identifiers."
                            "reference_sequence_identifiers.database_name"
                        ),
                        "operator": "exact_match",
                        "value": "UniProt",
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": rows},
            "results_content_type": ["experimental"],
        },
    }


def _rcsb_result_ids(payload: Any) -> list[str]:
    """Entry ids from a Search API response; an empty result set is not an error."""
    if not isinstance(payload, dict):
        return []
    identifiers: list[str] = []
    for item in payload.get("result_set") or []:
        if isinstance(item, str):
            identifiers.append(item)
        elif isinstance(item, dict) and isinstance(item.get("identifier"), str):
            identifiers.append(item["identifier"])
    return identifiers


def _first_number(value: Any) -> float | None:
    """A float from a number or from the first element of a list of numbers."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        for item in value:
            number = _first_number(item)
            if number is not None:
                return number
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _entry_metadata(payload: Any, pdb_id: str) -> dict[str, Any]:
    """Title, experimental method, resolution and revision from an RCSB core-entry document."""
    data = payload if isinstance(payload, dict) else {}
    struct = data.get("struct") if isinstance(data.get("struct"), dict) else {}
    title = struct.get("title") if isinstance(struct.get("title"), str) else None
    method = None
    experiments = data.get("exptl")
    if isinstance(experiments, list):
        for experiment in experiments:
            if isinstance(experiment, dict) and isinstance(experiment.get("method"), str):
                method = experiment["method"]
                break
    info = data.get("rcsb_entry_info") if isinstance(data.get("rcsb_entry_info"), dict) else {}
    resolution = _first_number(info.get("resolution_combined"))
    if resolution is None:
        refine = data.get("refine")
        if isinstance(refine, list):
            for block in refine:
                if isinstance(block, dict):
                    resolution = _first_number(block.get("ls_d_res_high"))
                    if resolution is not None:
                        break
    version = None
    accession_info = data.get("rcsb_accession_info")
    if isinstance(accession_info, dict):
        major, minor = accession_info.get("major_revision"), accession_info.get("minor_revision")
        if isinstance(major, int):
            version = f"{major}.{minor}" if isinstance(minor, int) else str(major)
    return {
        "title": title or f"PDB entry {pdb_id.upper()}",
        "method": method,
        "resolution_a": resolution,
        "version": version,
    }


def _mapping_blocks(payload: Any, accession: str) -> list[dict[str, Any]]:
    """Every SIFTS mapping dict for `accession` in a PDBe mappings document, whatever the nesting.

    PDBe nests these as {pdb_id: {"UniProt": {accession: {"mappings": [...]}}}}; walking the document
    instead of hard-coding that path keeps us working if a wrapper level changes.
    """
    wanted = accession.upper()
    found: list[dict[str, Any]] = []
    stack: list[tuple[Any, str | None]] = [(payload, None)]
    while stack:
        node, key = stack.pop()
        if isinstance(node, dict):
            mappings = node.get("mappings")
            own = node.get("accession") or node.get("unp_acc")
            matches = (key or "").upper() == wanted or (isinstance(own, str) and own.upper() == wanted)
            if matches and isinstance(mappings, list):
                found.extend(item for item in mappings if isinstance(item, dict))
                continue
            for child_key, child in node.items():
                stack.append((child, str(child_key)))
        elif isinstance(node, list):
            for child in node:
                stack.append((child, key))
    return found


def _segment_numbers(segment: Mapping[str, Any]) -> dict[str, int] | None:
    """The four anchor numbers of one SIFTS segment, or None if the segment is not usable as an offset."""
    unp_start, unp_end = segment.get("unp_start"), segment.get("unp_end")
    start = segment.get("start") if isinstance(segment.get("start"), dict) else {}
    end = segment.get("end") if isinstance(segment.get("end"), dict) else {}
    values = {
        "unp_start": unp_start,
        "unp_end": unp_end,
        "pdb_start": start.get("residue_number"),
        "pdb_end": end.get("residue_number"),
        "author_start": start.get("author_residue_number"),
        "author_end": end.get("author_residue_number"),
    }
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values.values()):
        return None
    numbers = {key: int(value) for key, value in values.items()}  # type: ignore[arg-type]
    span = numbers["unp_end"] - numbers["unp_start"]
    if span < 0:
        return None
    # A SIFTS segment is a gap-free alignment, so all three spans must have the same length. If they do
    # not, the numbering inside the segment is not a constant offset and we refuse to interpolate it.
    if numbers["pdb_end"] - numbers["pdb_start"] != span or numbers["author_end"] - numbers["author_start"] != span:
        return None
    return numbers


def _pdbe_mappings(http: StructureHttp, pdb_id: str, accession: str) -> list[dict[str, Any]]:
    """SIFTS mapping segments for one PDB entry and UniProt accession (PDBe REST v2)."""
    payload = http.get_json(f"{PDBE_BASE}/mappings/uniprot/{pdb_id.lower()}").json()
    return _mapping_blocks(payload, accession)


def _chains_from_mappings(segments: list[dict[str, Any]]) -> list[str]:
    """Chain identifiers (author chain ids) that carry the protein, in sorted order."""
    chains = {
        str(segment[key])
        for segment in segments
        for key in ("chain_id", "struct_asym_id")
        if isinstance(segment.get(key), str)
    }
    # Prefer author chain ids when both are present; fall back to struct_asym ids.
    authored = {str(s["chain_id"]) for s in segments if isinstance(s.get("chain_id"), str)}
    return sorted(authored or chains)


def pdb_entry_hit(http: StructureHttp, pdb_id: str, uniprot_id: str | None = None) -> StructureHit:
    """One experimental PDB entry as a StructureHit; with a UniProt id it also lists the matching chains."""
    entry_id = (pdb_id or "").strip()
    if not _PDB_ID_RE.fullmatch(entry_id):
        raise ValueError(f"not a PDB identifier: {pdb_id!r}")
    entry = http.get_json(f"{RCSB_DATA_BASE}/core/entry/{entry_id}").json()
    meta = _entry_metadata(entry, entry_id)
    chains: list[str] = []
    if uniprot_id is not None:
        accession, _isoform = split_accession(uniprot_id)
        try:
            chains = _chains_from_mappings(_pdbe_mappings(http, entry_id, accession))
        except (ResourceNotFound, LLMBadRequestError) as exc:
            logger.warning("no PDBe chain mapping for %s (%s); chains left empty", entry_id, type(exc).__name__)
    return StructureHit(
        kind="experimental",
        identifier=entry_id.upper(),
        method=meta["method"],
        resolution_a=meta["resolution_a"],
        chains=chains,
        title=meta["title"],
        # RCSB's static file service is documented; only AlphaFold URLs must come from an API response.
        url=f"{RCSB_FILES_BASE}/{entry_id.lower()}.cif",
        file_format="mmcif",
        version=meta["version"],
    )


def _experimental_structures(http: StructureHttp, accession: str, limit: int) -> list[StructureHit]:
    """Experimental PDB entries for a UniProt accession, best resolution first."""
    if limit <= 0:
        return []
    search = http.post_json(RCSB_SEARCH_URL, json_body=_rcsb_uniprot_query(accession, limit))
    hits: list[StructureHit] = []
    for pdb_id in _rcsb_result_ids(search.json())[:limit]:
        try:
            hits.append(pdb_entry_hit(http, pdb_id, accession))
        except ValueError:
            logger.warning("RCSB returned an identifier we do not recognise; skipping it")
    hits.sort(key=lambda hit: (hit.resolution_a is None, hit.resolution_a or 0.0, hit.identifier))
    return hits


def _afdb_hit(item: Mapping[str, Any]) -> StructureHit | None:
    """One AlphaFold DB prediction as a StructureHit, using only the file URLs the API returned."""
    identifier = item.get("entryId") or item.get("modelEntityId") or item.get("uniprotAccession")
    if not isinstance(identifier, str) or not identifier:
        return None
    url, file_format = None, None
    for key, fmt in (("cifUrl", "mmcif"), ("pdbUrl", "pdb"), ("bcifUrl", "bcif")):
        candidate = item.get(key)
        if isinstance(candidate, str) and candidate.startswith("https://"):
            url, file_format = candidate, fmt
            break
    if url is None or file_format is None:
        # Never build an AFDB URL: a constructed one answered 404 in the research (verified live).
        logger.warning("AlphaFold DB entry %s carried no file URL; skipping it", identifier)
        return None
    version = item.get("latestVersion")
    description = item.get("uniprotDescription") or item.get("uniprotAccession") or identifier
    return StructureHit(
        kind="predicted",
        identifier=identifier,
        method="AlphaFold prediction",
        resolution_a=None,
        chains=[],
        title=f"AlphaFold DB predicted model of {description}",
        url=url,
        file_format=file_format,
        version=str(version) if version is not None else None,
    )


def afdb_predictions(http: StructureHttp, uniprot_or_model_id: str) -> list[StructureHit]:
    """AlphaFold DB models for a UniProt accession or model id ([] when there is none, 404 included)."""
    identifier = (uniprot_or_model_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", identifier):
        raise ValueError(f"not an AlphaFold DB identifier: {uniprot_or_model_id!r}")
    try:
        payload = http.get_json(f"{AFDB_BASE}/prediction/{identifier}").json()
    except ResourceNotFound:
        # 404 means "no model under that id, or the version moved": re-resolve, never construct a URL.
        logger.info("AlphaFold DB has no model for %s (HTTP 404)", identifier)
        return []
    items = payload if isinstance(payload, list) else [payload]
    hits = [hit for item in items if isinstance(item, Mapping) and (hit := _afdb_hit(item)) is not None]
    return hits


# An AlphaFold DB entry id names the exact sequence the model was built on, isoform included, and the
# API answers per isoform: verified live 2026-11-07, `/api/prediction/P10636-8` returns the single entry
# AF-P10636-8-F1 (441 aa, uniprotAccession "P10636-8") while `/api/prediction/P10636` returns nine
# entries (the 758-aa canonical plus AF-P10636-2-F1 ... AF-P10636-9-F1). An isoform with no model 404s
# (P10636-99, P04062-9, P02649-2, Q9NZC2-7 all 404 with `{}`), which `afdb_predictions` turns into [].
_AFDB_ENTRY_RE = re.compile(r"AF-(?P<accession>[A-Z0-9]+(?:-\d+)?)-F\d+", re.IGNORECASE)


def afdb_entry_accession(identifier: str) -> str | None:
    """The accession an AlphaFold DB entry id is numbered on ("AF-P10636-8-F1" -> "P10636-8"), or None.

    None means the identifier is not an AFDB entry id, so it says nothing about a numbering frame. This
    is the one place that reads a frame out of an entry id; `geometry._frame_mismatch` uses it too.
    """
    match = _AFDB_ENTRY_RE.fullmatch((identifier or "").strip())
    return match.group("accession").upper() if match is not None else None


def _other_frame_note(requested: str, modelled: str | None, *, experimental: bool) -> str:
    """The label put on a structure that is not numbered in the frame that was asked for."""
    if experimental:
        canonical, _isoform = split_accession(requested)
        return (
            f"[OTHER NUMBERING FRAME: SIFTS maps this entry to canonical {canonical}, not to the "
            f"requested isoform {requested}, so an isoform position cannot be placed in it in this "
            f"version]"
        )
    return (
        f"[OTHER NUMBERING FRAME: this model is numbered on {modelled or 'another sequence'}, not on the "
        f"requested {requested}, so a position checked in {requested} cannot be measured in it]"
    )


def _frame_labelled(hit: StructureHit, requested: str) -> StructureHit:
    """The hit, with its title labelled when its numbering frame is not the one that was asked for.

    The label goes at the FRONT of the title, where a truncated title cannot hide it, and it is the only
    thing that keeps the frame refusal in `measure_geometry` actionable: without it the caller is told to
    name a model it was never shown. The structure is still offered, never silently dropped.
    """
    if hit.kind == "experimental":
        _canonical, isoform = split_accession(requested)
        if isoform is None:
            return hit
        note = _other_frame_note(requested, None, experimental=True)
    else:
        modelled = afdb_entry_accession(hit.identifier)
        if modelled is None or modelled == requested.upper():
            return hit
        note = _other_frame_note(requested, modelled, experimental=False)
    return hit.model_copy(update={"title": f"{note} {hit.title}"})


def find_structures(
    http: StructureHttp, uniprot_id: str, *, include_predicted: bool = True, max_results: int = 10
) -> list[StructureHit]:
    """Structures for a protein: experimental PDB entries first (best resolution first), then AlphaFold DB.

    `max_results` caps the whole list (validated 1..50). When a predicted model exists it keeps the last
    slot, so the AlphaFold fallback stays visible even if many experimental entries were found.

    An isoform accession ("P10636-8") is answered with that isoform's **own** AlphaFold DB model, because
    that is the only structure numbered in the frame the residue guard checked. If AFDB has no model for
    the isoform, the canonical models are offered instead and labelled as a different numbering frame, so
    the caller can see why a measurement on them will be refused rather than finding a dead end.
    """
    accession, isoform = split_accession(uniprot_id)
    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50")
    requested = f"{accession}-{isoform}" if isoform else accession
    predicted: list[StructureHit] = []
    if include_predicted:
        if isoform is not None:
            predicted = afdb_predictions(http, requested)
            if not predicted:
                logger.info(
                    "AlphaFold DB has no model for isoform %s; offering the canonical models, labelled "
                    "as another numbering frame", requested,
                )
        if not predicted:
            predicted = afdb_predictions(http, accession)
        # A plain accession returns every isoform model too (nine for P10636), and only one predicted
        # slot survives the cap below, so the entry numbered in the requested frame goes first. The sort
        # is stable, so the rest keep the order the API gave them.
        predicted.sort(key=lambda hit: afdb_entry_accession(hit.identifier) != requested.upper())
    experimental_limit = max_results - 1 if predicted and max_results > 1 else max_results
    experimental = _experimental_structures(http, accession, experimental_limit)
    hits = [*experimental, *predicted][:max_results]
    return [_frame_labelled(hit, requested) for hit in hits]


# --------------------------------------------------------------------------------------------------
# SIFTS residue mapping
# --------------------------------------------------------------------------------------------------

# PDBe REST v2 lists a residue_listing endpoint (observed vs unobserved residues); the research
# confirmed the capability but not this exact path, which follows the v1 convention. If it is wrong the
# call 404s and map_residue degrades to residue "X" with observed=False, which forces an "inconclusive"
# verdict downstream rather than a wrong one. VERIFY against https://www.ebi.ac.uk/pdbe/api/v2/doc/
PDBE_RESIDUE_LISTING_PATH = "{base}/pdb/entry/residue_listing/{pdb_id}/chain/{chain}"


def _residue_records(payload: Any) -> list[dict[str, Any]]:
    """Every residue dict in a PDBe residue-listing document, whatever the nesting."""
    records: list[dict[str, Any]] = []
    stack: list[Any] = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "residue_name" in node and ("author_residue_number" in node or "residue_number" in node):
                records.append(node)
                continue
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return records


def _is_observed(record: Mapping[str, Any]) -> bool:
    """Whether PDBe reports this residue as observed; anything unclear counts as unobserved."""
    ratio = record.get("observed_ratio")
    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        return float(ratio) > 0
    observed = record.get("observed")
    if isinstance(observed, bool):
        return observed
    if isinstance(observed, str):
        return observed.strip().lower() in ("y", "yes", "true")
    return False


def _residue_detail(http: StructureHttp, pdb_id: str, chain: str) -> dict[int, tuple[str, bool]]:
    """Author residue number -> (one-letter code, observed) for one chain; empty when PDBe cannot tell us."""
    url = PDBE_RESIDUE_LISTING_PATH.format(base=PDBE_BASE, pdb_id=pdb_id.lower(), chain=chain)
    try:
        payload = http.get_json(url).json()
    except (ResourceNotFound, LLMBadRequestError) as exc:
        logger.warning(
            "PDBe residue listing unavailable for %s chain %s (%s); residue identity unconfirmed",
            pdb_id, chain, type(exc).__name__,
        )
        return {}
    detail: dict[int, tuple[str, bool]] = {}
    for record in _residue_records(payload):
        number = record.get("author_residue_number")
        if not isinstance(number, int) or isinstance(number, bool):
            number = record.get("residue_number")
        if not isinstance(number, int) or isinstance(number, bool):
            continue
        name = str(record.get("residue_name", "")).strip().upper()
        detail[int(number)] = (THREE_TO_ONE.get(name, "X"), _is_observed(record))
    return detail


def map_residue(
    http: StructureHttp, pdb_id: str, uniprot_id: str, uniprot_position: int
) -> list[ResidueMapping]:
    """Map a UniProt position onto every chain of a PDB entry, using the SIFTS mapping from PDBe REST v2.

    The author residue number comes from the SIFTS segment that covers the position, never from a guess:
    a segment whose UniProt and structure spans differ in length is dropped instead of interpolated. When
    PDBe cannot give residue-level detail, `residue_one_letter` is "X" and `observed` is False, so a
    caller fails closed (inconclusive) rather than trusting an unconfirmed residue.
    """
    entry_id = (pdb_id or "").strip()
    if not _PDB_ID_RE.fullmatch(entry_id):
        raise ValueError(f"not a PDB identifier: {pdb_id!r}")
    accession, _isoform = split_accession(uniprot_id)
    if not isinstance(uniprot_position, int) or isinstance(uniprot_position, bool) or uniprot_position < 1:
        raise ValueError("uniprot_position must be an integer >= 1")
    mappings: list[ResidueMapping] = []
    detail_by_chain: dict[str, dict[int, tuple[str, bool]]] = {}
    for segment in _pdbe_mappings(http, entry_id, accession):
        chain = segment.get("chain_id") or segment.get("struct_asym_id")
        if not isinstance(chain, str) or not chain:
            continue
        numbers = _segment_numbers(segment)
        if numbers is None:
            logger.warning(
                "SIFTS segment of %s chain %s is not a constant offset; skipping it instead of interpolating",
                entry_id, chain,
            )
            continue
        if not numbers["unp_start"] <= uniprot_position <= numbers["unp_end"]:
            continue
        delta = uniprot_position - numbers["unp_start"]
        author_number = numbers["author_start"] + delta
        if chain not in detail_by_chain:
            detail_by_chain[chain] = _residue_detail(http, entry_id, chain)
        letter, observed = detail_by_chain[chain].get(author_number, ("X", False))
        mappings.append(
            ResidueMapping(
                pdb_id=entry_id.upper(),
                chain=chain,
                author_residue_number=author_number,
                pdb_sequence_index=numbers["pdb_start"] + delta,
                uniprot_position=uniprot_position,
                residue_one_letter=letter,
                observed=observed,
            )
        )
    mappings.sort(key=lambda m: (m.chain, m.author_residue_number))
    return mappings


# --------------------------------------------------------------------------------------------------
# Structure files
# --------------------------------------------------------------------------------------------------

_SUFFIX_BY_FORMAT = {"mmcif": ".cif", "cif": ".cif", "pdb": ".pdb", "bcif": ".bcif"}
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _file_name(hit: StructureHit) -> str:
    """A safe file name built from the hit's identifier and version, never from the URL path."""
    stem = _UNSAFE_NAME.sub("_", hit.identifier).strip("._-")[:64] or "structure"
    if hit.version:
        stem = f"{stem}_v{_UNSAFE_NAME.sub('_', hit.version).strip('._-')[:16]}"
    return f"{stem}{_SUFFIX_BY_FORMAT.get(hit.file_format.lower(), '.dat')}"


def fetch_structure_file(http: StructureHttp, hit: StructureHit, dest_dir: Path) -> Path:
    """Download the hit's coordinate file into `dest_dir` and return its path (no parsing happens here).

    The URL is the one the hit carries: for AlphaFold DB that is the URL the API returned, never a
    constructed one. A 404 on an AlphaFold file means the model version moved, so the caller must
    re-fetch the metadata.
    """
    directory = Path(dest_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = (directory / _file_name(hit)).resolve()
    if directory.resolve() not in destination.parents:
        raise ValueError("refusing to write outside the destination directory")
    try:
        written = http.download(hit.url, destination)
    except ResourceNotFound:
        raise ResourceNotFound(
            f"{_host(hit.url)} no longer serves {hit.identifier} (HTTP 404); "
            "the version moved, so fetch the metadata again"
        ) from None
    logger.info("downloaded %s (%d bytes) to %s", hit.identifier, written, destination.name)
    return destination
