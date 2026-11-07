"""Payload builders for the bioagents.structure tests.

The sequences are synthetic but their *lengths and key residues* are the real ones recorded in contract
section 14.1 (verified live against UniProt on 2026-10-29), because those are what the numbering guard is
judged on. Every other position is filled with alanine, so a test never has to care about filler: no test
uses "A" as a wild-type residue, which keeps "(matches)" in a candidate frame unambiguous.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

FILLER = "A"


def sequence(length: int, residues: Mapping[int, str] | None = None) -> str:
    """A sequence of exactly `length` residues with the given 1-based positions set."""
    letters = [FILLER] * length
    for position, residue in (residues or {}).items():
        if not 1 <= position <= length:
            raise AssertionError(f"fixture bug: position {position} is outside a {length}-residue sequence")
        letters[position - 1] = residue
    return "".join(letters)


# --- the three fixtures named in contract 14.1 -----------------------------------------------------
# tau: canonical P10636 is 758 aa with residue 301 = F; isoform P10636-8 (2N4R) is 441 aa with 301 = P.
TAU_ID = "P10636"
TAU_ISOFORM_ID = "P10636-8"
TAU_SEQUENCE = sequence(758, {301: "F"})
TAU_ISOFORM_SEQUENCE = sequence(441, {301: "P"})
# GBA1: P04062 has a 39-residue signal peptide, so legacy "N370S" is N409S (UniProt 370 = F, 409 = N).
GBA_ID = "P04062"
GBA_SIGNAL_PEPTIDE = 39
GBA_SEQUENCE = sequence(536, {370: "F", 409: "N"})
# APOE: P02649 has an 18-residue signal peptide, so legacy "C112R" is C130R (UniProt 112 = S, 130 = C).
APOE_ID = "P02649"
APOE_SIGNAL_PEPTIDE = 18
APOE_SEQUENCE = sequence(317, {112: "S", 130: "C"})

UNIPROT_RELEASE = "2026_03"


def uniprot_entry(
    seq: str,
    *,
    version: int = 1,
    signal_peptide: int | None = None,
    isoforms: Sequence[str] = (),
    displayed_isoform: str | None = None,
    features: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """A UniProt REST entry JSON document with the fields `fetch_protein` reads."""
    entry: dict[str, Any] = {
        "primaryAccession": "X00000",
        "entryAudit": {"sequenceVersion": version},
        "sequence": {"value": seq, "length": len(seq)},
        "features": list(features),
    }
    if signal_peptide is not None:
        entry["features"].append(
            {
                "type": "Signal",
                "location": {"start": {"value": 1}, "end": {"value": signal_peptide}},
                "description": "",
            }
        )
    blocks: list[dict[str, Any]] = []
    if displayed_isoform is not None:
        blocks.append({"isoformIds": [displayed_isoform], "isoformSequenceStatus": "Displayed"})
    for identifier in isoforms:
        blocks.append({"isoformIds": [identifier], "isoformSequenceStatus": "Described"})
    if blocks:
        entry["comments"] = [{"commentType": "ALTERNATIVE PRODUCTS", "isoforms": blocks}]
    return entry


def fasta(identifier: str, seq: str, *, line_width: int = 60) -> str:
    """A single-record FASTA document, wrapped the way UniProt wraps it."""
    lines = [seq[i : i + line_width] for i in range(0, len(seq), line_width)]
    return f">sp|{identifier}|TEST_HUMAN Test protein\n" + "\n".join(lines) + "\n"


# --- RCSB ------------------------------------------------------------------------------------------


def rcsb_search_result(*pdb_ids: str, total: int | None = None) -> dict[str, Any]:
    """An RCSB Search API response listing entry identifiers."""
    return {
        "query_id": "q",
        "result_type": "entry",
        "total_count": total if total is not None else len(pdb_ids),
        "result_set": [{"identifier": i, "score": 1.0} for i in pdb_ids],
    }


def rcsb_entry(
    title: str,
    *,
    method: str | None = "X-RAY DIFFRACTION",
    resolution: float | None = 2.0,
    major_revision: int | None = 1,
    minor_revision: int | None = None,
) -> dict[str, Any]:
    """An RCSB Data API core-entry document."""
    entry: dict[str, Any] = {"struct": {"title": title}}
    if method is not None:
        entry["exptl"] = [{"method": method}]
    if resolution is not None:
        entry["rcsb_entry_info"] = {"resolution_combined": [resolution]}
    accession: dict[str, Any] = {}
    if major_revision is not None:
        accession["major_revision"] = major_revision
    if minor_revision is not None:
        accession["minor_revision"] = minor_revision
    if accession:
        entry["rcsb_accession_info"] = accession
    return entry


# --- PDBe SIFTS ------------------------------------------------------------------------------------


def sifts_segment(
    chain: str,
    *,
    unp_start: int,
    unp_end: int,
    pdb_start: int = 1,
    author_start: int = 1,
    pdb_end: int | None = None,
    author_end: int | None = None,
    entity_id: int = 1,
    identity: float = 1.0,
) -> dict[str, Any]:
    """One SIFTS mapping segment. By default all three spans have the same length (a gap-free alignment)."""
    span = unp_end - unp_start
    return {
        "entity_id": entity_id,
        "chain_id": chain,
        "struct_asym_id": chain,
        "unp_start": unp_start,
        "unp_end": unp_end,
        "identity": identity,
        "start": {"residue_number": pdb_start, "author_residue_number": author_start, "author_insertion_code": ""},
        "end": {
            "residue_number": pdb_end if pdb_end is not None else pdb_start + span,
            "author_residue_number": author_end if author_end is not None else author_start + span,
            "author_insertion_code": "",
        },
    }


def pdbe_mappings(
    pdb_id: str,
    accession: str | Mapping[str, Sequence[dict[str, Any]]],
    segments: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A PDBe REST v2 `/mappings/uniprot/{pdb_id}` document, for one protein or for several.

    One protein: `pdbe_mappings("1ogs", "P04062", segments)`. A multi-protein entry (any complex, which
    is the common case for APP, TREM2 and LRRK2): `pdbe_mappings("1ogs", {"P04062": segments,
    "P05067": other_segments})`. The second form is what makes the accession filter of `_mapping_blocks`
    testable at all: with one accession in the document, dropping the filter changes nothing.
    """
    proteins: Mapping[str, Sequence[dict[str, Any]]] = (
        accession if isinstance(accession, Mapping) else {accession: segments or []}
    )
    return {
        pdb_id.lower(): {
            "UniProt": {
                acc.upper(): {
                    "identifier": f"{acc.upper()}_HUMAN",
                    "name": f"{acc.upper()}_HUMAN",
                    "mappings": list(acc_segments),
                }
                for acc, acc_segments in proteins.items()
            }
        }
    }


def pdbe_residue_listing(
    pdb_id: str, chain: str, residues: Sequence[tuple[int, str, float]], *, entity_id: int = 1
) -> dict[str, Any]:
    """A PDBe residue-listing document; each residue is (author number, three-letter name, observed ratio)."""
    return {
        pdb_id.lower(): {
            "molecules": [
                {
                    "entity_id": entity_id,
                    "chains": [
                        {
                            "chain_id": chain,
                            "struct_asym_id": chain,
                            "residues": [
                                {
                                    "residue_number": number,
                                    "author_residue_number": number,
                                    "residue_name": name,
                                    "observed_ratio": ratio,
                                }
                                for number, name, ratio in residues
                            ],
                        }
                    ],
                }
            ]
        }
    }


# --- AlphaFold DB ----------------------------------------------------------------------------------


def afdb_item(
    entry_id: str,
    *,
    cif_url: str | None = None,
    pdb_url: str | None = None,
    bcif_url: str | None = None,
    latest_version: int | None = 4,
    description: str = "test protein",
) -> dict[str, Any]:
    """One AlphaFold DB prediction record. Omit every *_url to model an entry with no file URL."""
    item: dict[str, Any] = {
        "entryId": entry_id,
        "uniprotAccession": entry_id.split("-")[1] if "-" in entry_id else entry_id,
        "uniprotDescription": description,
        "modelCreatedDate": "2024-01-01",
    }
    if latest_version is not None:
        item["latestVersion"] = latest_version
    if cif_url is not None:
        item["cifUrl"] = cif_url
    if pdb_url is not None:
        item["pdbUrl"] = pdb_url
    if bcif_url is not None:
        item["bcifUrl"] = bcif_url
    return item
