"""Structure-side fakes for agent 7's `link_variant_to_structure` and `protein_site` tests (contract 15.2, 14.1).

`StructureVariantApi` extends the in-memory `VariantApi` with the four structure hosts `find_structures` talks to
(RCSB Search, RCSB Data, PDBe SIFTS and AlphaFold DB). Like its parent it raises AssertionError for any request it
was not seeded for. No network, no LLM.

Fixture care: APP's MANE Select transcript and protein (ENST00000346798.8 / ENSP00000284981.4, RefSeq
NM_000484.4) are the ones in the VEP fixture of payloads.py. The APP and MAPT protein sequences here are
synthetic (alanine filler) with only the residue the test is about set. The MAPT c./g. descriptions below are
SYNTHETIC test values: what matters is that the MANE protein is 2N4R tau (441 aa, 301 = P) while UniProt
canonical P10636 is 758 aa with 301 = F (contract 14.1 fixture). `seed_mapt` is now a refusal fixture (its
canonical lacks the 2N4R window); `seed_mapt_mane` is MAPT's real shape (verified live 2026-11-04), where the
833-aa MANE protein equals no UniProt isoform and P693 maps to canonical P618. UniProt isoform sequences are
served as `{acc}-N.fasta`, as `fetch_protein` asks for them.
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from tests.structure import helpers as sh

from . import payloads as p
from .conftest import UNIPROT, UNIPROT_RELEASE, VariantApi, json_response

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

# --------------------------------------------------------------------------- MAPT, real shape (live 2026-11-04)
# The MANE Select protein is NM_001377265.1 / ENSP00000262410.6, 833 aa, identical to NO P10636 isoform.
# NM_005910.6:c.902C>T normalises to NM_001377265.1:c.2078C>T = NP_001364194.1:p.Pro693Leu, which maps to
# canonical P10636 P618 and to P10636-6 P243, -7 P272, -8 P301 (2N4R), -9 P636. Lengths are the real ones;
# the sequences are alanine filler with only those residues (and canonical 301 = F) set.
MAPT_MANE_REFSEQ = "NM_001377265.1"
MAPT_MANE_C = "NM_001377265.1:c.2078C>T"
MAPT_MANE_P = "NP_001364194.1:p.(Pro693Leu)"
MAPT_MANE_ENSP_VERSION = 6
MAPT_MANE_SEQUENCE = sh.sequence(833, {693: "P"})
MAPT_CANONICAL_SEQUENCE = sh.sequence(758, {301: "F", 618: "P"})
# 3R isoforms (-2..-5) lack the exon holding P301, so the window is absent from them.
MAPT_ISOFORMS: dict[str, str] = {
    "P10636-2": sh.sequence(352),
    "P10636-3": sh.sequence(316),
    "P10636-4": sh.sequence(381),
    "P10636-5": sh.sequence(410),
    "P10636-6": sh.sequence(383, {243: "P"}),
    "P10636-7": sh.sequence(412, {272: "P"}),
    "P10636-8": sh.sequence(441, {301: "P"}),
    "P10636-9": sh.sequence(776, {636: "P"}),
}
MAPT_EXPECTED_ISOFORM_POSITIONS = {"P10636-6": 243, "P10636-7": 272, "P10636-8": 301, "P10636-9": 636}


class StructureVariantApi(VariantApi):
    """VariantApi plus RCSB, PDBe and AlphaFold DB, each answering only what a test seeded."""

    def __init__(self) -> None:
        super().__init__()
        self.rcsb_search: Any = sh.rcsb_search_result()  # empty result set unless seeded
        self.rcsb_entries: dict[str, Any] = {}
        self.pdbe_mappings: dict[str, Any] = {}
        self.afdb: dict[str, Any] = {}
        self.uniprot_fasta: dict[str, str] = {}  # isoform accession (P10636-8) -> sequence

    def _route(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if host == UNIPROT and path.startswith("/uniprotkb/") and path.endswith(".fasta"):
            acc = path[len("/uniprotkb/"): -len(".fasta")].upper()
            if acc in self.uniprot_fasta:
                return httpx.Response(
                    200, content=sh.fasta(acc, self.uniprot_fasta[acc]).encode("utf-8"),
                    headers={"content-type": "text/plain", "x-uniprot-release": UNIPROT_RELEASE},
                )
            return json_response({"messages": ["not found"]}, 404)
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
        """MAPT P301L through both normalisers (synthetic HGVS), with 2N4R tau as the MANE protein.

        A REFUSAL fixture: the MANE protein is byte-identical to isoform P10636-8 (served as FASTA), whose
        +-15 window around P301 occurs nowhere in this canonical (which holds no P at all), so the position
        cannot be carried to canonical and protein_site refuses with frames.
        """
        self.seed_gene(p.MAPT)
        doc = p.clingen_allele("CA000301", MAPT_G, hgvs_c=MAPT_C, hgvs_p=MAPT_P, gene="MAPT")
        self.clingen[MAPT_C] = doc
        self.vv[MAPT_C] = p.vv_doc(MAPT_G, MAPT_C, tlr=MAPT_P, hgnc_id=MAPT_HGNC, gene_symbol="MAPT",
                                   vcf=("17", "46010389", "C", "T"))
        self.uniprot[sh.TAU_ID] = sh.uniprot_entry(sh.TAU_SEQUENCE, version=5, isoforms=[sh.TAU_ISOFORM_ID],
                                                   displayed_isoform=f"{sh.TAU_ID}-1")
        self.uniprot_fasta[sh.TAU_ISOFORM_ID] = sh.TAU_ISOFORM_SEQUENCE
        self.ensembl_lookup[MAPT_ENSG] = {
            "id": MAPT_ENSG,
            "Transcript": [{"id": MAPT_MANE_ENST, "version": 10,
                            "MANE": [{"type": "MANE_Select", "refseq_match": MAPT_REFSEQ}],
                            "Translation": {"id": MAPT_MANE_ENSP, "version": 5}}],
        }
        self.ensembl_seq[MAPT_MANE_ENSP] = {"id": MAPT_MANE_ENSP, "seq": sh.TAU_ISOFORM_SEQUENCE}
        return self

    def seed_mapt_mane(self, *, canonical: str = MAPT_CANONICAL_SEQUENCE) -> StructureVariantApi:
        """MAPT P301L in its real shape: the 833-aa MANE protein (P693) identical to no UniProt isoform."""
        self.seed_gene(p.MAPT)
        doc = p.clingen_allele("CA225444", MAPT_G, hgvs_c=MAPT_MANE_C, hgvs_p=MAPT_MANE_P, gene="MAPT")
        self.clingen[MAPT_C] = doc
        self.vv[MAPT_C] = p.vv_doc(MAPT_G, MAPT_MANE_C, tlr=MAPT_MANE_P, hgnc_id=MAPT_HGNC, gene_symbol="MAPT",
                                   vcf=("17", "46010389", "C", "T"))
        self.seed_protein(
            sh.TAU_ID, MAPT_ENSG, canonical=canonical, isoforms=MAPT_ISOFORMS, mane_sequence=MAPT_MANE_SEQUENCE,
            refseq_match=MAPT_MANE_REFSEQ, enst=MAPT_MANE_ENST, ensp=MAPT_MANE_ENSP,
            ensp_version=MAPT_MANE_ENSP_VERSION, version=5,
        )
        return self

    def seed_protein(
        self, accession: str, ensg: str, *, canonical: str, isoforms: dict[str, str], mane_sequence: str,
        refseq_match: str | None, enst: str = "ENST00000999999", ensp: str = "ENSP00000999999",
        ensp_version: int = 1, version: int = 1, displayed: bool = True,
    ) -> StructureVariantApi:
        """UniProt canonical (naming `isoforms`, each served as FASTA), Ensembl's MANE transcript and protein."""
        self.uniprot[accession] = sh.uniprot_entry(
            canonical, version=version, isoforms=list(isoforms),
            displayed_isoform=f"{accession}-1" if displayed else None,
        )
        for name, sequence in isoforms.items():
            self.uniprot_fasta[name.upper()] = sequence
        mane: dict[str, Any] = {"type": "MANE_Select"}
        if refseq_match is not None:
            mane["refseq_match"] = refseq_match
        self.ensembl_lookup[ensg] = {
            "id": ensg,
            "Transcript": [{"id": enst, "version": 10, "MANE": [mane],
                            "Translation": {"id": ensp, "version": ensp_version}}],
        }
        self.ensembl_seq[ensp] = {"id": ensp, "seq": mane_sequence}
        return self

    def fasta_requests(self) -> list[httpx.Request]:
        with self._lock:
            return [r for r in self.requests if r.url.host == UNIPROT and r.url.path.endswith(".fasta")]

    def structure_requests(self) -> list[httpx.Request]:
        with self._lock:
            return [r for r in self.requests if r.url.host in STRUCTURE_HOSTS]
