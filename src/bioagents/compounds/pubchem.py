"""PubChem PUG REST: a second, public-domain reading of a compound's identity (contract 16.1).

PubChem is used for two things only: to cross-check the InChIKey ChEMBL gave us, and to answer a name ChEMBL
does not know. It never supplies bioactivity here.

Verified live 2026-11-03 against `https://pubchem.ncbi.nlm.nih.gov/rest/pug`:

* `/compound/name/aspirin/cids/JSON` -> `{"IdentifierList": {"CID": [2244]}}`.
* `/compound/cid/2244/property/MolecularFormula,MolecularWeight,InChIKey,SMILES,ConnectivitySMILES,Title/JSON`
  -> `SMILES` "CC(=O)OC1=CC=CC=C1C(=O)O", `ConnectivitySMILES` the same, `InChIKey`
  "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", `Title` "Aspirin". The legacy property names `CanonicalSMILES` and
  `IsomericSMILES` are no longer returned under those names: asking for them yields `SMILES` and
  `ConnectivitySMILES` instead, so those are the names this module asks for.
* An unknown name answers HTTP 404 with a `PUGREST.NotFound` fault body, which is "not in PubChem", not an
  error about the request.

PubChem asks for no more than five requests a second, which the shared client's spacing already respects.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Literal
from urllib.parse import quote

from bioagents.compounds.models import (
    AmbiguousCompound,
    Compound,
    classify_compound_text,
)
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMAuthError, LLMBadRequestError

logger = logging.getLogger(__name__)

PUBCHEM_HOST = "pubchem.ncbi.nlm.nih.gov"
PUG_BASE = f"https://{PUBCHEM_HOST}/rest/pug"
PUBCHEM_SOURCE = "PubChem PUG REST (pubchem.ncbi.nlm.nih.gov)"

# Current property names (the legacy CanonicalSMILES / IsomericSMILES names are gone; checked live).
PROPERTY_FIELDS = ("InChIKey", "SMILES", "ConnectivitySMILES", "Title", "MolecularFormula")
MAX_CIDS = 25  # a name can match many CIDs; we read at most this many and report the total


def _lookup(http: GenomicsHTTPClient, path: str) -> Any | None:
    """One PUG REST GET; None when PubChem answers 4xx, which for these paths means "not in PubChem"."""
    try:
        return http.get_json(f"{PUG_BASE}/{path}")
    except (LLMBadRequestError, LLMAuthError) as exc:
        # PUG REST answers 404 with a PUGREST.NotFound fault for an unknown name, InChIKey or CID. A 400 can
        # only mean PubChem would not accept the identifier we built the URL from, which is the same outcome
        # for the caller: nothing found here. It is never evidence about the compound itself.
        logger.info("PubChem returned no record (%s)", type(exc).__name__)
        return None


def pubchem_cids(http: GenomicsHTTPClient, text: str) -> list[int]:
    """PubChem CIDs for a name or an InChIKey, in PubChem's own order; empty means "not in PubChem"."""
    kind = classify_compound_text(text)
    cleaned = text.strip()
    if kind == "chembl_id":
        raise ValueError("PubChem is not queried by ChEMBL id; pass a name or an InChIKey")
    route = "inchikey" if kind == "inchikey" else "name"
    value = cleaned.upper() if kind == "inchikey" else cleaned
    payload = _lookup(http, f"compound/{route}/{quote(value, safe='')}/cids/JSON")
    if not isinstance(payload, dict):
        return []
    listed = (payload.get("IdentifierList") or {}).get("CID")
    if not isinstance(listed, list):
        return []
    return [int(cid) for cid in listed if isinstance(cid, int) and cid > 0]


def pubchem_properties(http: GenomicsHTTPClient, cids: Sequence[int]) -> dict[int, Compound]:
    """Identity properties for up to `MAX_CIDS` CIDs, as compounds keyed by CID (no ChEMBL id, by definition).

    A CID with no InChIKey or no SMILES is left out: identity is the InChIKey, so a record without one cannot
    identify anything. PubChem says nothing about clinical phase or withdrawal, so those fields stay unset.
    """
    wanted = [int(cid) for cid in cids if isinstance(cid, int) and cid > 0][:MAX_CIDS]
    if not wanted:
        return {}
    ids = ",".join(str(cid) for cid in wanted)
    payload = _lookup(http, f"compound/cid/{ids}/property/{','.join(PROPERTY_FIELDS)}/JSON")
    rows = (payload.get("PropertyTable") or {}).get("Properties") if isinstance(payload, dict) else None
    out: dict[int, Compound] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        cid = row.get("CID")
        inchikey = str(row.get("InChIKey") or "").strip().upper()
        smiles = str(row.get("SMILES") or row.get("ConnectivitySMILES") or "").strip()
        if not isinstance(cid, int) or not inchikey or not smiles:
            continue
        title = str(row.get("Title") or "").strip() or None
        try:
            out[cid] = Compound(chembl_id=None, inchikey=inchikey, smiles=smiles[:4_000], pref_name=title)
        except ValueError as exc:  # a malformed InChIKey: report it, never pass it on
            logger.warning("PubChem record for CID %s rejected by validation: %s", cid, exc)
    return out


def pubchem_identity(http: GenomicsHTTPClient, text: str) -> tuple[Compound, list[int]] | None:
    """One PubChem compound for a name or InChIKey, with the CIDs sharing its InChIKey; None if not listed.

    Raises `AmbiguousCompound` (carrying the candidates) when the CIDs cover several different structures: a
    name that means several compounds is never resolved to one of them.
    """
    cids = pubchem_cids(http, text)
    if not cids:
        return None
    by_cid = pubchem_properties(http, cids)
    if not by_cid:
        return None
    keys = list(dict.fromkeys(compound.inchikey for compound in by_cid.values()))
    if len(keys) > 1:
        raise AmbiguousCompound(
            f"Refused: {text.strip()!r} matches {len(keys)} different structures in PubChem "
            f"({len(cids)} CID(s)), so no one compound is meant. Ask again with the InChIKey intended.",
            candidates=list(by_cid.values()),
        )
    chosen_cids = sorted(cid for cid, compound in by_cid.items() if compound.inchikey == keys[0])
    return by_cid[chosen_cids[0]], chosen_cids


CrossCheckOutcome = Literal["checked", "absent", "ambiguous", "unavailable"]


def inchikey_agreement(
    chembl: Compound, pubchem: Compound | None, outcome: CrossCheckOutcome = "absent"
) -> list[str]:
    """Notes comparing ChEMBL's InChIKey with PubChem's; never changes either reading.

    `outcome` says why there is no PubChem compound when there is none. A lookup that FAILED or came back
    ambiguous is not the same as PubChem having no record, and must never be worded as one: that would turn
    "we could not read the source" into "the source says nothing", which contract 16.0 forbids outright.
    """
    if pubchem is None:
        if outcome == "unavailable":
            return [
                "The PubChem cross-check could not be completed: the request to PubChem failed. This is a "
                "failure to read the source, NOT a statement that PubChem has no record."
            ]
        if outcome == "ambiguous":
            return [
                "The PubChem cross-check was not conclusive: PubChem returned several records with "
                "different InChIKeys, so the sources disagree and nothing was merged. This is NOT a "
                "statement that PubChem has no record."
            ]
        return ["PubChem lists no record for this InChIKey, so the identity is not cross-checked."]
    if pubchem.inchikey == chembl.inchikey:
        return [f"PubChem lists the same InChIKey ({chembl.inchikey})."]
    if pubchem.inchikey.split("-")[0] == chembl.inchikey.split("-")[0]:
        return [
            f"PubChem's InChIKey {pubchem.inchikey} shares its skeleton block with ChEMBL's "
            f"{chembl.inchikey} but differs in stereochemistry or protonation; treat them as different "
            "records until that is resolved."
        ]
    return [
        f"PubChem's InChIKey {pubchem.inchikey} differs from ChEMBL's {chembl.inchikey}: the two sources are "
        "not describing the same structure."
    ]
