"""ChEMBL and PubChem payload builders for the compound tests (contract 16.1).

Every fixture is shaped like the live responses the contract and `chembl.py` recorded on 2026-11-03:

* numbers arrive as JSON **strings** (`standard_value` "10000.0", `max_phase` "4.0"), so the parser is what
  turns them into floats;
* the censored row the whole piece exists for is target CHEMBL4361 with `standard_relation` ">",
  `standard_value` "10000.0", `pchembl_value` null and `assay_type` "B";
* a name can match several different structures through `/molecule/search.json` ("aspirin" -> CHEMBL25 and
  CHEMBL5314595), which is the shape that must be refused rather than resolved.

No real network is ever reached: these dicts are served through `httpx.MockTransport` by
`tests.genomics.helpers.Router`, which fails loudly on any URL a test did not route.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from tests.genomics.helpers import Router, json_response

# --------------------------------------------------------------------------------- constants

CHEMBL_VERSION = "ChEMBL_37"
CHEMBL_RELEASE_DATE = "2026-05-01"
RELEASE = f"{CHEMBL_VERSION} (released {CHEMBL_RELEASE_DATE})"

ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_INCHIKEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
ASPIRIN_CID = 2244
# Paracetamol: a *different* structure, used as the second hit of an ambiguous name search.
OTHER_SMILES = "CC(=O)Nc1ccc(O)cc1"
OTHER_INCHIKEY = "RZVAJINKPMORJF-UHFFFAOYSA-N"
OTHER_CID = 1983

SNCA_TARGET = "CHEMBL4361"  # the target whose first activity row is censored (verified live)
SNCA_UNIPROT = "P37840"
APP_UNIPROT = "P05067"

HUMAN = "Homo sapiens"
RAT = "Rattus norvegicus"

# --------------------------------------------------------------------------------- envelopes


def page(key: str, rows: Sequence[Mapping[str, Any]], total: int | None = None) -> dict[str, Any]:
    """A ChEMBL collection envelope: the records under `key` plus `page_meta.total_count`."""
    return {
        key: [dict(row) for row in rows],
        "page_meta": {"limit": len(rows), "offset": 0, "total_count": len(rows) if total is None else total},
    }


def status_payload(version: str = CHEMBL_VERSION, date: str | None = CHEMBL_RELEASE_DATE) -> dict[str, Any]:
    """`/status.json`, which is where every quoted value's release comes from."""
    payload: dict[str, Any] = {"chembl_db_version": version, "status": "UP"}
    if date is not None:
        payload["chembl_release_date"] = date
    return payload


# --------------------------------------------------------------------------------- molecules


def molecule_doc(
    *,
    chembl_id: str | None = "CHEMBL25",
    inchikey: str | None = ASPIRIN_INCHIKEY,
    smiles: str | None = ASPIRIN_SMILES,
    pref_name: str | None = "ASPIRIN",
    max_phase: Any = "4.0",
    first_approval: Any = 1950,
    molecule_type: str | None = "Small molecule",
    withdrawn_flag: Any = False,
    structures: bool = True,
) -> dict[str, Any]:
    """One `/molecule.json` record, with ChEMBL's string-typed numeric fields."""
    doc: dict[str, Any] = {
        "molecule_chembl_id": chembl_id,
        "pref_name": pref_name,
        "max_phase": max_phase,
        "first_approval": first_approval,
        "molecule_type": molecule_type,
        "withdrawn_flag": withdrawn_flag,
    }
    doc["molecule_structures"] = (
        {"standard_inchi_key": inchikey, "canonical_smiles": smiles} if structures else None
    )
    return doc


ASPIRIN_DOC = molecule_doc()
OTHER_DOC = molecule_doc(
    chembl_id="CHEMBL5314595",
    inchikey=OTHER_INCHIKEY,
    smiles=OTHER_SMILES,
    pref_name=None,
    max_phase=None,
    first_approval=None,
)


# --------------------------------------------------------------------------------- activities


def activity_doc(
    *,
    molecule_chembl_id: str | None = "CHEMBL1148466",
    target_chembl_id: str | None = SNCA_TARGET,
    standard_type: str | None = "Kd",
    standard_relation: str | None = "=",
    standard_value: Any = "100.0",
    standard_units: str | None = "nM",
    pchembl_value: Any = "7.00",
    assay_type: str | None = "B",
    assay_description: str | None = "Binding affinity towards human alpha-synuclein",
    target_organism: str | None = HUMAN,
    data_validity_comment: str | None = None,
    document_chembl_id: str | None = "CHEMBL1148466",
) -> dict[str, Any]:
    """One `/activity.json` record. `standard_value` and `pchembl_value` are strings, as ChEMBL sends them."""
    return {
        "molecule_chembl_id": molecule_chembl_id,
        "target_chembl_id": target_chembl_id,
        "standard_type": standard_type,
        "standard_relation": standard_relation,
        "standard_value": standard_value,
        "standard_units": standard_units,
        "pchembl_value": pchembl_value,
        "assay_type": assay_type,
        "assay_description": assay_description,
        "target_organism": target_organism,
        "data_validity_comment": data_validity_comment,
        "document_chembl_id": document_chembl_id,
    }


# The row verified live on CHEMBL4361: a limit, not a measurement.
CENSORED_DOC = activity_doc(
    molecule_chembl_id="CHEMBL2",
    standard_relation=">",
    standard_value="10000.0",
    pchembl_value=None,
    assay_type="B",
)


def activity_handler(
    rows: Sequence[Mapping[str, Any]], *, total: int | None = None
) -> Any:
    """Answer `/activity.json` with real paging: honours `limit` and `offset`, reports `total_count`."""
    records = [dict(row) for row in rows]
    reported = len(records) if total is None else total

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        limit = int(params.get("limit", 20))
        offset = int(params.get("offset", 0))
        window = records[offset : offset + limit]
        return json_response(
            {
                "activities": window,
                "page_meta": {"limit": limit, "offset": offset, "total_count": reported},
            }
        )

    return handler


def big_activity_rows(
    n: int = 2_000,
    *,
    target: str = SNCA_TARGET,
    censored_every: int = 20,
    flagged_every: int = 50,
    pad: int = 300,
) -> list[dict[str, Any]]:
    """A target's worth of rows: long assay descriptions, censored rows, flagged rows, two assay types.

    `censored_every` / `flagged_every` control how many rows land in the censored and flagged lists (both
    capped at MAX_LISTED in the output) and `pad` how long each assay description is, so a test can decide
    whether the echoed `rows` sample alone has to be trimmed or the other lists do as well.
    """
    rows: list[dict[str, Any]] = []
    for index in range(n):
        censored = index % censored_every == 0
        flagged = index % flagged_every == 1
        rows.append(
            activity_doc(
                molecule_chembl_id=f"CHEMBL{100_000 + index}",
                target_chembl_id=target,
                standard_type=("Ki", "IC50", "Kd", "EC50", "Potency")[index % 5],
                standard_relation=">" if censored else "=",
                standard_value="10000.0" if censored else f"{10.0 + index}",
                pchembl_value=None if censored else f"{6.0 + (index % 40) / 10:.2f}",
                assay_type="F" if index % 3 == 0 else "B",
                assay_description=(
                    "Displacement of a radioligand from human alpha-synuclein fibrils " + "d" * pad
                ),
                data_validity_comment="Outside typical range" if flagged else None,
                document_chembl_id=f"CHEMBL{900_000 + index}",
            )
        )
    return rows


# --------------------------------------------------------------------------------- targets


def target_doc(
    *,
    target_chembl_id: str = SNCA_TARGET,
    pref_name: str | None = "Alpha-synuclein",
    target_type: str | None = "SINGLE PROTEIN",
    organism: str | None = HUMAN,
) -> dict[str, Any]:
    """One `/target.json` record."""
    return {
        "target_chembl_id": target_chembl_id,
        "pref_name": pref_name,
        "target_type": target_type,
        "organism": organism,
    }


SNCA_TARGETS = [
    target_doc(),
    target_doc(
        target_chembl_id="CHEMBL4523954",
        pref_name="Alpha-synuclein/Beta-synuclein",
        target_type="PROTEIN-PROTEIN INTERACTION",
    ),
]


# --------------------------------------------------------------------------------- PubChem


def pubchem_cid_payload(*cids: int) -> dict[str, Any]:
    """`/compound/<route>/<value>/cids/JSON`."""
    return {"IdentifierList": {"CID": list(cids)}}


def pubchem_property_payload(*rows: Mapping[str, Any]) -> dict[str, Any]:
    """`/compound/cid/<ids>/property/<fields>/JSON`."""
    return {"PropertyTable": {"Properties": [dict(row) for row in rows]}}


def pubchem_row(
    *, cid: int = ASPIRIN_CID, inchikey: str = ASPIRIN_INCHIKEY, smiles: str = ASPIRIN_SMILES,
    title: str | None = "Aspirin",
) -> dict[str, Any]:
    """One PubChem property row, using the current field names (`SMILES`, not `CanonicalSMILES`)."""
    row: dict[str, Any] = {"CID": cid, "InChIKey": inchikey, "SMILES": smiles, "MolecularFormula": "C9H8O4"}
    if title is not None:
        row["Title"] = title
    return row


PUBCHEM_NOT_FOUND = httpx.Response(
    404,
    json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}},
    headers={"content-type": "application/json"},
)


# --------------------------------------------------------------------------------- routers

_SEARCH_PATH = "chembl/api/data/molecule/search.json"
_MOLECULE_PATH = "chembl/api/data/molecule.json"
_ACTIVITY_PATH = "chembl/api/data/activity.json"
_TARGET_PATH = "chembl/api/data/target.json"
_STATUS_PATH = "chembl/api/data/status.json"
_PUBCHEM_CIDS = "/cids/JSON"
_PUBCHEM_PROPS = "/property/"


def chembl_routes(
    *,
    molecules: Sequence[Mapping[str, Any]] | None = None,
    search: Sequence[Mapping[str, Any]] | None = None,
    activities: Any = None,
    targets: Sequence[Mapping[str, Any]] | None = None,
    status: Any = None,
    pubchem_cids: Any = None,
    pubchem_properties: Any = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Routes for every endpoint the compound tools can reach. The search path is registered first, so it
    is never shadowed by `/molecule.json`."""
    routes: dict[str, Any] = {
        _STATUS_PATH: status if status is not None else json_response(status_payload()),
        _SEARCH_PATH: _molecule_route(search),
        _MOLECULE_PATH: _molecule_route(molecules),
        _ACTIVITY_PATH: activities if activities is not None else activity_handler([]),
        _TARGET_PATH: json_response(page("targets", targets or [])),
        _PUBCHEM_CIDS: pubchem_cids if pubchem_cids is not None else PUBCHEM_NOT_FOUND,
        _PUBCHEM_PROPS: pubchem_properties
        if pubchem_properties is not None
        else json_response(pubchem_property_payload(pubchem_row())),
    }
    routes.update(extra or {})
    return routes


def _molecule_route(rows: Any) -> Any:
    """A molecule route: a list of docs becomes a canned page; anything else is passed straight through."""
    if rows is None:
        return json_response(page("molecules", []))
    if isinstance(rows, (list, tuple)):
        return json_response(page("molecules", rows))
    return rows


def aspirin_router(**kwargs: Any) -> Router:
    """ChEMBL knows aspirin by preferred name and PubChem confirms the same InChIKey."""
    routes = chembl_routes(
        molecules=[ASPIRIN_DOC],
        pubchem_cids=json_response(pubchem_cid_payload(ASPIRIN_CID)),
        **kwargs,
    )
    return Router(routes)
