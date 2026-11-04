"""Structure-side fakes for agent 7's `link_variant_to_structure` and `protein_site` tests (contract 15.2, 14.1).

`StructureVariantApi` extends the in-memory `VariantApi` with the four structure hosts `find_structures` talks to
(RCSB Search, RCSB Data, PDBe SIFTS and AlphaFold DB). Like its parent it raises AssertionError for any request it
was not seeded for. No network, no LLM.

Fixture care: APP's MANE Select transcript and protein (ENST00000346798.8 / ENSP00000284981.4, RefSeq
NM_000484.4) are the ones in the VEP fixture of payloads.py. The APP and MAPT protein sequences here are
synthetic (alanine filler) with only the residue the test is about set. The MAPT c./g. descriptions below are
SYNTHETIC test values: what matters is that the MANE protein is 2N4R tau (441 aa, 301 = P) while UniProt
canonical P10636 is 758 aa with 301 = F (contract 14.1 fixture).
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from tests.structure import helpers as sh

from . import payloads as p
from .conftest import VariantApi, json_response

RCSB_SEARCH = "search.rcsb.org"
RCSB_DATA = "data.rcsb.org"
PDBE = "www.ebi.ac.uk"
AFDB = "alphafold.ebi.ac.uk"
RCSB_FILES = "files.rcsb.org"
STRUCTURE_HOSTS = {RCSB_SEARCH, RCSB_DATA, PDBE, AFDB, RCSB_FILES}

# --------------------------------------------------------------------------- APP (V717I)
APP_UNIPROT = "P05067"
APP_SEQUENCE = sh.sequence(770, {717: "V"})
APP_MANE_ENST, APP_MANE_ENST_VERSION = "ENST00000346798", 8
APP_MANE_ENSP, APP_MANE_ENSP_VERSION = "ENSP00000284981", 4
APP_REFSEQ = "NM_000484.4"

# --------------------------------------------------------------------------- MAPT (P301L, synthetic HGVS)
MAPT_HGNC = p.MAPT["hgnc_id"]
MAPT_ENSG = p.MAPT["ensembl_gene_id"]
MAPT_REFSEQ = "NM_005910.6"
MAPT_C = "NM_005910.6:c.902C>T"  # synthetic
MAPT_G = "NC_000017.11:g.46010389C>T"  # synthetic
MAPT_P = "NP_005901.2:p.(Pro301Leu)"
MAPT_MANE_ENST, MAPT_MANE_ENSP = "ENST00000262410", "ENSP00000262410"  # synthetic ids


class StructureVariantApi(VariantApi):
    """VariantApi plus RCSB, PDBe and AlphaFold DB, each answering only what a test seeded."""

    def __init__(self) -> None:
        super().__init__()
        self.rcsb_search: Any = sh.rcsb_search_result()  # empty result set unless seeded
        self.rcsb_entries: dict[str, Any] = {}
        self.pdbe_mappings: dict[str, Any] = {}
        self.afdb: dict[str, Any] = {}

    def _route(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if host == RCSB_SEARCH and path == "/rcsbsearch/v2/query" and request.method == "POST":
            json.loads(request.content)  # a real JSON body was sent
            return self._answer(self.rcsb_search, request)
        if host == RCSB_DATA and path.startswith("/rest/v1/core/entry/"):
            key = path.rsplit("/", 1)[-1].upper()
            return self._answer(self.rcsb_entries[key], request) if key in self.rcsb_entries else self._missing(request)
        if host == PDBE and path.startswith("/pdbe/api/v2/mappings/uniprot/"):
            key = path.rsplit("/", 1)[-1].lower()
            if key in self.pdbe_mappings:
                return self._answer(self.pdbe_mappings[key], request)
            return json_response({}, 404)
        if host == AFDB and path.startswith("/api/prediction/"):
            key = path.rsplit("/", 1)[-1].upper()
            if key in self.afdb:
                return self._answer(self.afdb[key], request)
            return json_response({}, 404)
        return super()._route(request)

    # ----------------------------------------------------------------- seeding
    def seed_app_protein(
        self, *, refseq_match: str | None = APP_REFSEQ, mane_sequence: str | None = None,
        uniprot_sequence: str = APP_SEQUENCE,
    ) -> StructureVariantApi:
        """UniProt P05067, Ensembl's APP MANE Select transcript (with `refseq_match`) and its protein sequence."""
        self.uniprot[APP_UNIPROT] = sh.uniprot_entry(uniprot_sequence, version=3)
        mane: dict[str, Any] = {"type": "MANE_Select"}
        if refseq_match is not None:
            mane["refseq_match"] = refseq_match
        self.ensembl_lookup[p.APP_ENSG] = {
            "id": p.APP_ENSG,
            "Transcript": [
                {"id": "ENST00000357903", "version": 7, "MANE": [],
                 "Translation": {"id": "ENSP00000350578", "version": 3}},
                {"id": APP_MANE_ENST, "version": APP_MANE_ENST_VERSION, "MANE": [mane],
                 "Translation": {"id": APP_MANE_ENSP, "version": APP_MANE_ENSP_VERSION}},
            ],
        }
        self.ensembl_seq[APP_MANE_ENSP] = {"id": APP_MANE_ENSP, "seq": mane_sequence or uniprot_sequence}
        return self

    def seed_app_structures(self, *, experimental: bool = True, predicted: bool = True) -> StructureVariantApi:
        """One experimental PDB entry (synthetic id 1AAA) and one AlphaFold DB model for P05067."""
        if experimental:
            self.rcsb_search = sh.rcsb_search_result("1AAA")
            self.rcsb_entries["1AAA"] = sh.rcsb_entry("APP fragment (synthetic)", resolution=2.1)
            self.pdbe_mappings["1aaa"] = sh.pdbe_mappings("1aaa", APP_UNIPROT,
                                                          [sh.sifts_segment("A", unp_start=672, unp_end=770)])
        if predicted:
            self.afdb[APP_UNIPROT] = [sh.afdb_item(
                f"AF-{APP_UNIPROT}-F1", cif_url=f"https://alphafold.ebi.ac.uk/files/AF-{APP_UNIPROT}-F1-model_v4.cif",
            )]
        return self

    def seed_mapt(self) -> StructureVariantApi:
        """MAPT P301L through both normalisers (synthetic HGVS), with 2N4R tau as the MANE protein."""
        self.seed_gene(p.MAPT)
        doc = p.clingen_allele("CA000301", MAPT_G, hgvs_c=MAPT_C, hgvs_p=MAPT_P, gene="MAPT")
        self.clingen[MAPT_C] = doc
        self.vv[MAPT_C] = p.vv_doc(MAPT_G, MAPT_C, tlr=MAPT_P, hgnc_id=MAPT_HGNC, gene_symbol="MAPT",
                                   vcf=("17", "46010389", "C", "T"))
        self.uniprot[sh.TAU_ID] = sh.uniprot_entry(sh.TAU_SEQUENCE, version=5, isoforms=[sh.TAU_ISOFORM_ID],
                                                   displayed_isoform=f"{sh.TAU_ID}-1")
        self.ensembl_lookup[MAPT_ENSG] = {
            "id": MAPT_ENSG,
            "Transcript": [{"id": MAPT_MANE_ENST, "version": 10,
                            "MANE": [{"type": "MANE_Select", "refseq_match": MAPT_REFSEQ}],
                            "Translation": {"id": MAPT_MANE_ENSP, "version": 5}}],
        }
        self.ensembl_seq[MAPT_MANE_ENSP] = {"id": MAPT_MANE_ENSP, "seq": sh.TAU_ISOFORM_SEQUENCE}
        return self

    def structure_requests(self) -> list[httpx.Request]:
        with self._lock:
            return [r for r in self.requests if r.url.host in STRUCTURE_HOSTS]
