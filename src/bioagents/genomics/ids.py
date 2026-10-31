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
"""
from __future__ import annotations

import logging
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMError

logger = logging.getLogger(__name__)

HGNC_BASE = "https://rest.genenames.org"
MYGENE_QUERY_URL = "https://mygene.info/v3/query"
GTEX_API_BASE = "https://gtexportal.org/api/v2"

SourceName = Literal["gtex", "gdc", "geo"]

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
_HGNC_FIELDS = ("hgnc_id", "symbol", "ensembl_gene_id", "prev_symbol", "alias_symbol")


class GeneIdentity(BaseModel):
    """One gene's stable identifiers plus the symbol each data source actually uses."""

    hgnc_id: str = Field(pattern=r"^HGNC:[0-9]+$")
    symbol: str
    ensembl_id: str  # "" when HGNC has no Ensembl gene id for this gene
    prev_symbols: list[str] = []
    aliases: list[str] = []
    source_symbols: dict[str, str] = {}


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
    identity = GeneIdentity(
        hgnc_id=str(row["hgnc_id"]),
        symbol=str(row["symbol"]),
        ensembl_id=str(row.get("ensembl_id") or ""),
        prev_symbols=[],
        aliases=_as_str_list(row.get("aliases")),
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
