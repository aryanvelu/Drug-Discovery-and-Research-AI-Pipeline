"""Gene identity: HGNC first, each source's own symbol recorded, GTEx's versioned GENCODE id (contract 13.1).

Why this exists (from `research/02-genomics-mrna-singlecell.md`, verified live 2026-10-29/30):

* Gene renames are a live trap. GTEx (all versions) and the GDC STAR-count files still carry the pre-2019
  symbol `GBA`; HGNC `fetch/symbol/GBA` finds nothing while `search/prev_symbol/GBA` finds `GBA1`
  (HGNC:4177). So resolution always goes HGNC ID + Ensembl ID first, then out to each source's own symbol.
* A GTEx gene lookup needs the versioned GENCODE id of THAT dataset (`ENSG00000177628.15` in v8,
  `.16` in GENCODE v39): the wrong version returns an empty `data` list with no error.
* MyGene.info is a cross-check only, never primary: `symbol:GBA1` returns two Ensembl IDs and a bare
  `q=GBA` returns `LOC106627981` first.

An empty lookup means "not found in this source", never "not expressed" (contract 13.1).

The HGNC `fetch` response also carries `uniprot_ids` and `entrez_id` (verified live 2026-11-04: MYH7 ->
HGNC:7577 / ['P12883'] / 4625, APOE -> HGNC:613 / ['P02649'] / 348, GBA1 -> HGNC:4177 / ['P04062'] / 2629,
TREM2 -> HGNC:17761 / ['Q9NZC2'] / 54209). Both are kept, from the one request this module already makes:

* `entrez_id` is what GEO's uniform counts matrices are keyed by (contract 13.5: the header column is
  `GeneID` and the first rows are `100287102`, `653635`), so without it no gene, brain marker or sex gene
  could be mapped on agent 5's main public-data route.
* `uniprot_ids` is the HGNC side of `verify_gene_protein_pair`, which checks an (HGNC id, UniProt accession)
  pair in both directions so a mis-paired argument cannot file one gene's data under another (contract 16.14).
"""
from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field

from bioagents.config import Settings
from bioagents.genomics.cache import ALLOWED_HOSTS, GenomicsHTTPClient, HttpCache
from bioagents.llm.errors import LLMBadRequestError, LLMError
from bioagents.llm.retry import RetryPolicy

logger = logging.getLogger(__name__)

HGNC_BASE = "https://rest.genenames.org"
MYGENE_QUERY_URL = "https://mygene.info/v3/query"
GTEX_API_BASE = "https://gtexportal.org/api/v2"

UNIPROT_HOST = "rest.uniprot.org"
UNIPROT_BASE = f"https://{UNIPROT_HOST}"
# The shared genomics allow-list plus UniProt: the client that checks a gene/protein pair needs both
# services and nothing else. The model never supplies a URL (contract 13.1).
IDENTITY_HOSTS: frozenset[str] = frozenset({*ALLOWED_HOSTS, UNIPROT_HOST})
# Only the fields the check reads, so the request stays small (verified live 2026-11-04).
UNIPROT_FIELDS = "accession,id,protein_name,gene_names,xref_hgnc,organism_name"
HUMAN_ORGANISM = "Homo sapiens"

SourceName = Literal["gtex", "gdc", "geo"]
PairReason = Literal[
    "verified",
    "not_in_hgnc",
    "not_in_uniprot",
    "hgnc_disagrees",
    "gene_disagrees",
    "wrong_organism",
    "unavailable",
]

# GTEx dataset -> the GENCODE release that dataset's gene ids are versioned against (research, verified live).
GTEX_DATASETS: dict[str, str] = {"gtex_v8": "v26", "gtex_v10": "v39", "gtex_v11": "v47"}
DEFAULT_GTEX_DATASET = "gtex_v10"

# Only renames we have verified in the source itself go here. Everything else falls back to the approved
# symbol, and lookups should use the Ensembl ID, which does not change when a symbol does.
SOURCE_SYMBOL_OVERRIDES: dict[str, dict[str, str]] = {
    # GBA1: GTEx (v8, v10, v11) and the GDC STAR-count files still say GBA (verified 2026-10-29).
    "HGNC:4177": {"gtex": "GBA", "gdc": "GBA"},
}

_TERM_MAX_LEN = 64
_HGNC_FIELDS = (
    "hgnc_id",
    "symbol",
    "ensembl_gene_id",
    "prev_symbol",
    "alias_symbol",
    "uniprot_ids",
    "entrez_id",
)
_HGNC_ID_PATTERN = r"^HGNC:[0-9]+$"
# UniProtKB accession, the format UniProt documents (and rejects anything else with HTTP 400).
# Public so other modules import it rather than copy it (contract 18.45); the private name stays as an alias.
UNIPROT_PATTERN = r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$"
_UNIPROT_PATTERN = UNIPROT_PATTERN
_MAX_NAME_CHARS = 120
_MAX_LISTED_VALUES = 5  # an echoed list names the first few and counts the rest (write-a-tool, rule 5)


class GeneIdentity(BaseModel):
    """One gene's stable identifiers plus the symbol each data source actually uses."""

    hgnc_id: str = Field(pattern=_HGNC_ID_PATTERN)
    symbol: str
    ensembl_id: str  # "" when HGNC has no Ensembl gene id for this gene
    prev_symbols: list[str] = []
    aliases: list[str] = []
    source_symbols: dict[str, str] = {}
    uniprot_ids: list[str] = []  # HGNC's own accessions for this gene; [] for a gene with no protein product
    entrez_id: str | None = None  # NCBI GeneID, what GEO's uniform counts matrices are keyed by (13.5)


class PairCheck(BaseModel):
    """Whether an (HGNC id, UniProt accession) pair is one and the same human gene in HGNC *and* UniProt."""

    ok: bool
    reason: PairReason
    hgnc_id: str
    uniprot_id: str
    hgnc_symbol: str | None = None
    uniprot_gene: str | None = None
    uniprot_entry: str | None = None
    protein_name: str | None = None
    checked: list[str] = []
    # Both services' readings in one sentence, so a refusal can be reported without re-reading the fields.
    message: str = ""


def _valid_term(term: Any) -> str | None:
    """A gene term safe to put in a URL path, or None if it is not one."""
    if not isinstance(term, str):
        return None
    cleaned = term.strip()
    if not cleaned or len(cleaned) > _TERM_MAX_LEN:
        return None
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:_.-@")
    if not set(cleaned) <= allowed:
        return None
    return cleaned


def _hgnc_docs(http: GenomicsHTTPClient, path: str) -> list[dict[str, Any]]:
    """Documents from one HGNC REST call; an empty list means "not found in HGNC", never an error."""
    payload = http.get_json(f"{HGNC_BASE}/{path}", accept="application/json")
    if not isinstance(payload, dict):
        return []
    response = payload.get("response")
    if not isinstance(response, dict):
        return []
    docs = response.get("docs")
    return [doc for doc in docs if isinstance(doc, dict)] if isinstance(docs, list) else []


def _as_str_list(value: Any) -> list[str]:
    """A JSON field that may be missing, a string or a list of strings, as a list of strings."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _entrez_id(value: Any) -> str | None:
    """The NCBI GeneID as a digit string, or None: HGNC sends it as a string, older mirrors as a number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip().isdigit():
        return value.strip()
    return None


def _identity_from_doc(doc: dict[str, Any]) -> GeneIdentity | None:
    """Build a GeneIdentity from a full HGNC `fetch` document, or None if it lacks an HGNC ID or symbol."""
    hgnc_id = doc.get("hgnc_id")
    symbol = doc.get("symbol")
    if not isinstance(hgnc_id, str) or not isinstance(symbol, str) or not hgnc_id or not symbol:
        return None
    ensembl = doc.get("ensembl_gene_id")
    identity = GeneIdentity(
        hgnc_id=hgnc_id,
        symbol=symbol,
        ensembl_id=ensembl if isinstance(ensembl, str) else "",
        prev_symbols=_as_str_list(doc.get("prev_symbol")),
        aliases=_as_str_list(doc.get("alias_symbol")),
        uniprot_ids=_as_str_list(doc.get("uniprot_ids")),
        entrez_id=_entrez_id(doc.get("entrez_id")),
    )
    identity.source_symbols = dict(SOURCE_SYMBOL_OVERRIDES.get(identity.hgnc_id, {}))
    return identity


def _fetch_identity(http: GenomicsHTTPClient, field: str, value: str) -> GeneIdentity | None:
    """HGNC `fetch/<field>/<value>`; None when it matches nothing or several genes (never guess between two)."""
    docs = _hgnc_docs(http, f"fetch/{field}/{quote(value, safe='')}")
    if not docs:
        return None
    if len(docs) > 1:
        logger.warning("HGNC fetch/%s matched %d genes; treated as unknown", field, len(docs))
        return None
    return _identity_from_doc(docs[0])


def _search_hgnc_id(http: GenomicsHTTPClient, field: str, value: str) -> str | None:
    """HGNC `search/<field>/<value>` reduced to one HGNC ID; None when nothing or more than one matches."""
    docs = _hgnc_docs(http, f"search/{field}/{quote(value, safe='')}")
    ids = {doc["hgnc_id"] for doc in docs if isinstance(doc.get("hgnc_id"), str)}
    if len(ids) != 1:
        if len(ids) > 1:
            logger.warning("HGNC search/%s matched %d genes; treated as unknown", field, len(ids))
        return None
    return ids.pop()


def _identity_from_dossier(conn: Any, term: str) -> GeneIdentity | None:
    """Fall back to the local gene table (same resolution rules as the dossier) when HGNC is unavailable."""
    from bioagents.dossier.store import resolve_gene  # imported here: the dossier needs psycopg at call time only

    row = resolve_gene(conn, term)
    if row is None:
        return None
    accession = row.get("uniprot_id")
    identity = GeneIdentity(
        hgnc_id=str(row["hgnc_id"]),
        symbol=str(row["symbol"]),
        ensembl_id=str(row.get("ensembl_id") or ""),
        prev_symbols=[],
        aliases=_as_str_list(row.get("aliases")),
        # The gene table holds one checked accession per gene and no GeneID, so `entrez_id` stays unknown
        # on this path: unknown is reported as unknown, never guessed from the symbol.
        uniprot_ids=[str(accession)] if isinstance(accession, str) and accession else [],
    )
    identity.source_symbols = dict(SOURCE_SYMBOL_OVERRIDES.get(identity.hgnc_id, {}))
    return identity


def resolve_gene_identity(
    http: GenomicsHTTPClient, term: str, *, dossier_conn: Any | None = None
) -> GeneIdentity | None:
    """Resolve a symbol, HGNC ID, Ensembl ID, previous symbol or alias to stable IDs; None if not resolvable.

    HGNC is the authority and is tried in this order: exact HGNC ID, exact Ensembl gene ID, approved symbol,
    previous symbol, alias. A term that matches several genes is treated as unknown rather than guessed. If
    HGNC cannot be reached and a dossier connection is given, the local gene table answers instead.
    """
    cleaned = _valid_term(term)
    if cleaned is None:
        logger.warning("gene term rejected (empty, too long or unexpected characters)")
        return None
    upper = cleaned.upper()
    try:
        if upper.startswith("HGNC:"):
            found = _fetch_identity(http, "hgnc_id", upper)
            if found is not None:
                return found
        if upper.startswith("ENSG"):
            found = _fetch_identity(http, "ensembl_gene_id", upper.split(".", 1)[0])
            if found is not None:
                return found
        found = _fetch_identity(http, "symbol", cleaned)
        if found is not None:
            return found
        for field in ("prev_symbol", "alias_symbol"):
            hgnc_id = _search_hgnc_id(http, field, cleaned)
            if hgnc_id is not None:
                found = _fetch_identity(http, "hgnc_id", hgnc_id)
                if found is not None:
                    return found
    except (LLMError, ValueError) as exc:
        if dossier_conn is None:
            raise
        logger.warning("HGNC lookup failed (%s); falling back to the local gene table", type(exc).__name__)
        return _identity_from_dossier(dossier_conn, cleaned)
    if dossier_conn is not None:
        return _identity_from_dossier(dossier_conn, cleaned)
    return None  # not found in HGNC: that is all it means


def identity_http_client(
    settings: Settings | None = None,
    cache: HttpCache | None = None,
    *,
    transport: Any | None = None,
    timeout_s: float = 30.0,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """The shared genomics client widened to UniProt: what `verify_gene_protein_pair` needs, and no more.

    An agent whose own client is allow-listed to its data source (agent 11's to ChEMBL and PubChem) takes
    one of these as a separate argument, so reading identity never widens the data client's allow-list.
    Neither HGNC nor UniProt documents a rate limit; the shared polite spacing applies.
    """
    return GenomicsHTTPClient(
        cache,
        contact_email=settings.ncbi_email if settings is not None else None,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        allowed_hosts=IDENTITY_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def _checked_hgnc_id(hgnc_id: Any) -> str:
    """An HGNC id in canonical form, or ValueError (rule 4: validated before anything reaches a URL)."""
    text = hgnc_id.strip().upper() if isinstance(hgnc_id, str) else ""
    if not re.fullmatch(_HGNC_ID_PATTERN, text):
        raise ValueError(f"hgnc_id must look like HGNC:620, got {hgnc_id!r}")
    return text


def _checked_accession(uniprot_id: Any) -> str:
    """A UniProtKB accession in canonical form, or ValueError. An isoform suffix (`-2`) is not accepted."""
    text = uniprot_id.strip().upper() if isinstance(uniprot_id, str) else ""
    if not re.fullmatch(UNIPROT_PATTERN, text):
        raise ValueError(f"uniprot_id must be a UniProtKB accession such as P05067, got {uniprot_id!r}")
    return text


def _uniprot_entry(
    http: GenomicsHTTPClient, accession: str
) -> tuple[dict[str, Any] | None, PairReason | None]:
    """UniProt's record for one accession, or (None, why): `not_in_uniprot` for a rejected accession.

    Every other failure is `unavailable`, which means "we could not check", never "the pair is wrong".
    """
    url = f"{UNIPROT_BASE}/uniprotkb/{quote(accession, safe='')}.json"  # built here: never model-supplied
    try:
        payload = http.get_json(url, {"fields": UNIPROT_FIELDS})
    except LLMBadRequestError:  # 400/404: UniProt does not hold (or no longer holds) this accession
        logger.info("UniProt has no record for %s", accession)
        return None, "not_in_uniprot"
    except (LLMError, ValueError) as exc:
        logger.warning("UniProt could not be read (%s); the pair stays unchecked", type(exc).__name__)
        return None, "unavailable"
    if not isinstance(payload, dict) or not payload:
        return None, "unavailable"
    return payload, None


def _uniprot_gene_names(record: dict[str, Any]) -> tuple[str | None, list[str]]:
    """UniProt's gene name for an entry and its synonyms (GBA1 carries the old symbol GBA as a synonym)."""
    primary: str | None = None
    synonyms: list[str] = []
    entries = record.get("genes")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        name = entry.get("geneName")
        if isinstance(name, dict) and isinstance(name.get("value"), str) and name["value"]:
            if primary is None:
                primary = name["value"]
            else:  # a second gene block names another gene of the same entry: an alias for this check
                synonyms.append(name["value"])
        listed = entry.get("synonyms")
        for synonym in listed if isinstance(listed, list) else []:
            if isinstance(synonym, dict) and isinstance(synonym.get("value"), str) and synonym["value"]:
                synonyms.append(synonym["value"])
    return primary, synonyms


def _uniprot_hgnc_ids(record: dict[str, Any]) -> list[str]:
    """The HGNC ids this UniProt entry cross-references (UniProt's own side of the link)."""
    out: list[str] = []
    xrefs = record.get("uniProtKBCrossReferences")
    for xref in xrefs if isinstance(xrefs, list) else []:
        if not isinstance(xref, dict) or xref.get("database") != "HGNC":
            continue
        value = xref.get("id")
        if isinstance(value, str) and re.fullmatch(_HGNC_ID_PATTERN, value.strip().upper()):
            out.append(value.strip().upper())
    return out


def _uniprot_protein_name(record: dict[str, Any]) -> str | None:
    """The entry's recommended (or first submitted) protein name, clipped; None when it states none."""
    description = record.get("proteinDescription")
    if not isinstance(description, dict):
        return None
    candidates: list[Any] = [description.get("recommendedName")]
    for key in ("submissionNames", "alternativeNames"):
        listed = description.get(key)
        if isinstance(listed, list):
            candidates.extend(listed)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        full = candidate.get("fullName")
        if isinstance(full, dict) and isinstance(full.get("value"), str) and full["value"]:
            return full["value"][:_MAX_NAME_CHARS]
    return None


def _uniprot_organism(record: dict[str, Any]) -> str | None:
    """The entry's organism as UniProt states it (the pair must be human: contract scope)."""
    organism = record.get("organism")
    if isinstance(organism, dict) and isinstance(organism.get("scientificName"), str):
        return organism["scientificName"][:_MAX_NAME_CHARS]
    return None


def _names_agree(identity: GeneIdentity, primary: str | None, synonyms: list[str]) -> bool:
    """True when UniProt's gene name or one of its synonyms is this gene's symbol, previous symbol or alias.

    The synonyms matter: UniProt lists P04062 as gene GBA1 with synonym GBA, and a source that still says
    the old symbol must not be read as a different gene (the rename trap).
    """
    known = {
        text.strip().upper()
        for text in [identity.symbol, *identity.prev_symbols, *identity.aliases]
        if text and text.strip()
    }
    offered = {text.strip().upper() for text in [primary, *synonyms] if text and text.strip()}
    return bool(known & offered)


def _few(values: list[str], limit: int = _MAX_LISTED_VALUES) -> str:
    """The first few values and a count of the rest: an echoed list from a source is never unbounded."""
    if not values:
        return ""
    if len(values) <= limit:
        return ", ".join(values)
    return f"{', '.join(values[:limit])} and {len(values) - limit} more"


def verify_gene_protein_pair(http: GenomicsHTTPClient, hgnc_id: str, uniprot_id: str) -> PairCheck:
    """Check that an (HGNC id, UniProt accession) pair is the same human gene in HGNC *and* in UniProt.

    Both directions are checked and named in `checked`: HGNC must list that accession in `uniprot_ids` for
    that HGNC id, and UniProt's record for the accession must name that gene (gene name or a synonym equal
    to the symbol, a previous symbol or an alias), cross-reference that exact HGNC id, and be Homo sapiens.
    Agreement in both directions is `verified`; any disagreement is a refusal carrying both readings, never
    a silent pass. `unavailable` is **not** `ok` and **not** "the pair is wrong": it means the check could
    not be made (two-service pattern of contract 15.1).
    """
    hgnc = _checked_hgnc_id(hgnc_id)
    accession = _checked_accession(uniprot_id)
    checked: list[str] = []

    try:
        identity = _fetch_identity(http, "hgnc_id", hgnc)
    except (LLMError, ValueError) as exc:
        logger.warning("HGNC could not be read (%s); the pair stays unchecked", type(exc).__name__)
        return PairCheck(
            ok=False, reason="unavailable", hgnc_id=hgnc, uniprot_id=accession, checked=checked,
            message=(
                f"HGNC could not be read ({type(exc).__name__}), so the pair {hgnc} / {accession} could "
                "not be checked. This is not evidence that the pair is wrong."
            ),
        )
    checked.append("HGNC fetch/hgnc_id (uniprot_ids)")
    if identity is None:
        return PairCheck(
            ok=False, reason="not_in_hgnc", hgnc_id=hgnc, uniprot_id=accession, checked=checked,
            message=(
                f"HGNC holds no gene {hgnc}, so the pair {hgnc} / {accession} cannot be confirmed. "
                "Not found in HGNC means exactly that, and nothing about the accession."
            ),
        )
    listed = [text.strip().upper() for text in identity.uniprot_ids if text and text.strip()]
    hgnc_lists_it = accession in listed
    hgnc_reading = (
        f"HGNC says {hgnc} is {identity.symbol} and lists "
        f"{_few(listed) if listed else 'no UniProt accession'}"
    )

    record, failure = _uniprot_entry(http, accession)
    if record is None:
        # A disagreement already detected stands even when the second service cannot be read: the softer
        # "we could not check" must never hide a reading we did get.
        reason: PairReason = "hgnc_disagrees" if not hgnc_lists_it else (failure or "unavailable")
        detail = (
            f"UniProt has no record for {accession}"
            if failure == "not_in_uniprot"
            else f"UniProt could not be read for {accession}"
        )
        return PairCheck(
            ok=False, reason=reason, hgnc_id=hgnc, uniprot_id=accession, hgnc_symbol=identity.symbol,
            checked=checked,
            message=(
                f"{hgnc_reading}; {detail}."
                + (
                    " The pair is refused on HGNC's reading alone."
                    if reason == "hgnc_disagrees"
                    else " The pair could not be checked in both directions."
                    if reason == "unavailable"
                    else ""
                )
            ),
        )
    checked.append(f"UniProt uniprotkb/{accession}.json (gene_names, xref_hgnc, organism_name)")
    primary, synonyms = _uniprot_gene_names(record)
    entry_id = record.get("uniProtkbId") if isinstance(record.get("uniProtkbId"), str) else None
    organism = _uniprot_organism(record)
    xrefs = _uniprot_hgnc_ids(record)
    uniprot_reading = (
        f"UniProt says {accession} ({entry_id or 'entry id not stated'}) is gene "
        f"{primary or 'not stated'}"
        + (f" (synonyms {_few(synonyms)})" if synonyms else "")
        + f", cross-references {_few(xrefs) if xrefs else 'no HGNC id'}"
        + f", organism {organism or 'not stated'}"
    )
    common = {
        "hgnc_id": hgnc,
        "uniprot_id": accession,
        "hgnc_symbol": identity.symbol,
        "uniprot_gene": primary,
        "uniprot_entry": entry_id,
        "protein_name": _uniprot_protein_name(record),
        "checked": checked,
    }

    if not hgnc_lists_it:
        return PairCheck(
            ok=False, reason="hgnc_disagrees", **common,
            message=f"{hgnc_reading}, which does not include {accession}. {uniprot_reading}.",
        )
    if organism != HUMAN_ORGANISM:
        return PairCheck(
            ok=False, reason="wrong_organism", **common,
            message=(
                f"{uniprot_reading}, not {HUMAN_ORGANISM}; this pipeline is human biology only. "
                f"{hgnc_reading}."
            ),
        )
    if hgnc not in xrefs:
        return PairCheck(
            ok=False, reason="hgnc_disagrees", **common,
            message=f"{uniprot_reading}, so it does not cross-reference {hgnc}. {hgnc_reading}.",
        )
    if not _names_agree(identity, primary, synonyms):
        return PairCheck(
            ok=False, reason="gene_disagrees", **common,
            message=(
                f"{uniprot_reading}, and that name is not {identity.symbol}, a previous symbol or an alias "
                f"of it. {hgnc_reading}."
            ),
        )
    logger.info("gene/protein pair verified in both directions: %s / %s", hgnc, accession)
    return PairCheck(
        ok=True, reason="verified", **common,
        message=f"{hgnc_reading}, which includes {accession}. {uniprot_reading}.",
    )


def source_symbol(identity: GeneIdentity, source: SourceName) -> str:
    """The symbol that `source` itself uses for this gene (e.g. GBA for GBA1 in GTEx and the GDC)."""
    if source not in ("gtex", "gdc", "geo"):
        raise ValueError(f"unknown source: {source!r}")
    return identity.source_symbols.get(source) or identity.symbol


def search_terms(identity: GeneIdentity) -> list[str]:
    """Symbol plus previous symbols and aliases, de-duplicated: text searches must cover renamed genes."""
    terms: list[str] = []
    for term in [identity.symbol, *identity.prev_symbols, *identity.aliases]:
        if term and term not in terms:
            terms.append(term)
    return terms


def gtex_dataset_gencode_version(dataset_id: str) -> str:
    """The GENCODE release a GTEx dataset is annotated with; raises ValueError for an unknown dataset."""
    try:
        return GTEX_DATASETS[dataset_id]
    except KeyError:
        raise ValueError(f"unknown GTEx dataset: {dataset_id!r}") from None


def gtex_gencode_id(http: GenomicsHTTPClient, ensembl_id: str, dataset_id: str) -> str | None:
    """The versioned GENCODE id of this gene in that GTEx dataset, or None if the dataset does not list it.

    Mandatory before any GTEx expression call: an unversioned or wrongly versioned id returns an empty
    result with no error, which must never be read as "not expressed".
    """
    version = gtex_dataset_gencode_version(dataset_id)
    unversioned = (ensembl_id or "").strip().split(".", 1)[0].upper()
    if not unversioned.startswith("ENSG") or not unversioned[4:].isdigit():
        raise ValueError("ensembl_id must look like ENSG00000177628")
    payload = http.get_json(
        f"{GTEX_API_BASE}/reference/gene",
        # Parameter names come from the research's verified endpoint list; `genomeBuild` is deliberately not
        # sent (both releases we use are GRCh38 and an unknown enum value would be rejected). A wrong version
        # simply yields no match, which this function reports as None.
        {"geneId": unversioned, "gencodeVersion": version, "itemsPerPage": 100},
    )
    for entry in gtex_response_data(payload):
        gencode_id = entry.get("gencodeId")
        if isinstance(gencode_id, str) and gencode_id.split(".", 1)[0].upper() == unversioned:
            return gencode_id
    logger.info("GTEx %s (GENCODE %s) does not list %s", dataset_id, version, unversioned)
    return None


def gtex_response_data(payload: Any) -> list[dict[str, Any]]:
    """The `data` list of a GTEx API v2 response, tolerating a bare list or a missing key."""
    if isinstance(payload, dict):
        data = payload.get("data")
    else:
        data = payload
    return [entry for entry in data if isinstance(entry, dict)] if isinstance(data, list) else []


def cross_check_ids(http: GenomicsHTTPClient, identity: GeneIdentity) -> list[str]:
    """Compare HGNC's IDs with MyGene.info and return human-readable notes; never changes the identity."""
    notes: list[str] = []
    try:
        payload = http.get_json(
            MYGENE_QUERY_URL,
            {
                "q": f"symbol:{identity.symbol}",
                "species": "human",
                "fields": "symbol,entrezgene,ensembl.gene,HGNC",
            },
        )
    except (LLMError, ValueError) as exc:
        logger.info("MyGene.info cross-check unavailable (%s)", type(exc).__name__)
        return ["cross-check with MyGene.info was unavailable"]
    hits = payload.get("hits") if isinstance(payload, dict) else None
    if not isinstance(hits, list) or not hits:
        return [f"MyGene.info has no hit for symbol {identity.symbol}"]
    ensembl_ids: list[str] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        ensembl = hit.get("ensembl")
        entries = ensembl if isinstance(ensembl, list) else [ensembl]
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("gene"), str):
                ensembl_ids.append(entry["gene"])
        hgnc = hit.get("HGNC")
        if hgnc is not None and f"HGNC:{hgnc}" != identity.hgnc_id:
            notes.append(f"MyGene.info reports HGNC:{hgnc} where HGNC reports {identity.hgnc_id}")
    if identity.ensembl_id and ensembl_ids and identity.ensembl_id not in ensembl_ids:
        notes.append(
            f"MyGene.info lists Ensembl {', '.join(sorted(set(ensembl_ids)))} but HGNC says {identity.ensembl_id}"
        )
    elif len(set(ensembl_ids)) > 1:
        notes.append(f"MyGene.info lists several Ensembl IDs: {', '.join(sorted(set(ensembl_ids)))}")
    return notes
