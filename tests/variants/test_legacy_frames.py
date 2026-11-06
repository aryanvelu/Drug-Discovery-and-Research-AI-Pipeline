"""Documented legacy numbering frames (contract 17.7, `variants/legacy_frames.py`, the legacy path of normalise.py).

Legacy path, as verified live 2026-11-05 (UniProt 2026_04):
(a) canonical passes -> canonical, unless the gene's documented frame also holds the residue: same MANE position
    -> accepted with a warning; different MANE position, or a documented reading that cannot be placed -> refused
    as ambiguous, listing both readings and the table source;
(b) canonical fails and the gene is in the table -> the documented frame, with every residue and mapping check;
    any failed check refuses with the table frame first and NEVER falls back to the exact-isoform rule;
(c) gene not in the table -> the exact-isoform rule (exactly one isoform holds the residue, else refuse).

Sequences are synthetic alanine filler with the REAL lengths and only the residues a test is about set (MAPT
canonical 758 aa F301/P618, P10636-8 441 aa P301, MANE 833 aa P693; GBA1 536 aa, signal 1-39, N409; APOE 317 aa,
signal 1-18, C130, R176). HGVS strings, CA ids and MANE c./p. descriptions follow the live values in the brief
where given (MAPT CA225444, NM_001377265.1:c.2078C>T; GBA1 CA116767, NM_000157.4:c.1226A>G; APOE CA127512,
NM_000041.4:c.388T>C and c.526C>T); genomic coordinates, ENST/ENSP versions and the APOE R158C CA id are
SYNTHETIC test values. All services are in-memory fakes; no network, no LLM.
"""
from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.genomics.ids import resolve_gene_identity
from bioagents.structure.numbering import check_residue_numbering
from bioagents.structure.sources import fetch_protein
from bioagents.variants import NumberingMismatch, VariantQuery, normalise_variant
from bioagents.variants import normalise as normalise_module
from bioagents.variants.legacy_frames import LEGACY_FRAMES, DocumentedFrame, documented_frame
from bioagents.variants.normalise import LegacyNormalisedVariant, _isoform_frame, protein_site
from bioagents.variants.tools import _variant_view
from tests.structure import helpers as sh

from . import payloads as p
from .conftest import CLINGEN, ENSEMBL, HGNC, MUTALYZER, UNIPROT, VV
from .structure_fakes import (
    AFDB,
    MAPT_CANONICAL_SEQUENCE,
    MAPT_ISOFORMS,
    MAPT_MANE_SEQUENCE,
    StructureVariantApi,
)
from .test_isoform_handoff import Rig

MAPT_ENTRY = LEGACY_FRAMES["HGNC:6893"]
GBA1_ENTRY = LEGACY_FRAMES["HGNC:4177"]
APOE_ENTRY = LEGACY_FRAMES["HGNC:613"]
NORMALISER_HOSTS = {CLINGEN, VV, MUTALYZER}


def norm(env: Any, text: str, gene: str) -> Any:
    return normalise_variant(env.http, VariantQuery(text=text, gene=gene, numbering="legacy_protein"),
                             structure_http=env.structure_http)


def seed_trace(api: StructureVariantApi, *, protein_hgvs: str, registered: str, mane_c: str, hgvs_g: str, ca: str,
               tlr: str, gene: dict[str, Any], vcf: tuple[str, str, str, str]) -> None:
    """ClinGen links the MANE protein change to one registered allele; both normalisers then agree on it."""
    api.clingen[protein_hgvs] = {"aminoAcidAlleles": [{"matchingRegisteredTranscripts": [{"hgvs": registered}]}]}
    doc = p.clingen_allele(ca, hgvs_g, hgvs_c=mane_c, hgvs_p=tlr, gene=gene["symbol"],
                           extra_transcript_hgvs=[registered])
    api.clingen[registered] = doc
    api.clingen[mane_c] = doc
    api.vv[mane_c] = p.vv_doc(hgvs_g, mane_c, tlr=tlr, hgnc_id=gene["hgnc_id"], gene_symbol=gene["symbol"], vcf=vcf)


def assert_never_asked_about_the_variant(api: StructureVariantApi) -> None:
    assert not set(api.hosts) & NORMALISER_HOSTS, api.hosts
    for request in api.on(ENSEMBL):  # gene-level MANE lookups only, never VEP
        assert request.url.path.startswith(("/lookup/id/", "/sequence/id/")), request.url


def assert_legacy_text_never_sent(api: StructureVariantApi, *texts: str) -> None:
    for request in api.on(CLINGEN) + api.on(VV) + api.on(MUTALYZER):
        for text in texts:
            assert text not in str(request.url), request.url
            assert text.encode() not in request.url.raw_path, request.url.raw_path


# =========================================================================== MAPT fixtures

MAPT_ENSG = p.MAPT["ensembl_gene_id"]
MAPT_ENSP = "ENSP00000262410.6"
MAPT_P301L_PROTEIN = f"{MAPT_ENSP}:p.Pro693Leu"
MAPT_REGISTERED = "ENST00000262410.10:c.2078C>T"  # synthetic transcript version
MAPT_MANE_C = "NM_001377265.1:c.2078C>T"
MAPT_MANE_P = "NP_001364194.1:p.(Pro693Leu)"
MAPT_G = "NC_000017.11:g.46010389C>T"  # synthetic coordinate


def mapt_api(*, isoforms: dict[str, str] | None = None, mane: str = MAPT_MANE_SEQUENCE,
             canonical: str = MAPT_CANONICAL_SEQUENCE) -> StructureVariantApi:
    api = StructureVariantApi()
    api.seed_gene(p.MAPT)
    api.seed_protein(sh.TAU_ID, MAPT_ENSG, canonical=canonical, isoforms=isoforms or dict(MAPT_ISOFORMS),
                     mane_sequence=mane, refseq_match="NM_001377265.1", enst="ENST00000262410",
                     ensp="ENSP00000262410", ensp_version=6, version=5)
    return api


def seed_mapt_p301l(api: StructureVariantApi) -> StructureVariantApi:
    seed_trace(api, protein_hgvs=MAPT_P301L_PROTEIN, registered=MAPT_REGISTERED, mane_c=MAPT_MANE_C, hgvs_g=MAPT_G,
               ca="CA225444", tlr=MAPT_MANE_P, gene=p.MAPT, vcf=("17", "46010389", "C", "T"))
    return api


# =========================================================================== GBA1 / APOE fixtures

GBA1_CANONICAL = sh.sequence(536, {370: "F", 409: "N"})
GBA1_ENSP = f"{p.GBA_ENSP}.{p.GBA_ENSP_VERSION}"
APOE_CANONICAL = sh.sequence(317, {112: "S", 130: "C", 158: "H", 176: "R"})
APOE_ENSG = p.APOE["ensembl_gene_id"]
APOE_ENSP_ID, APOE_ENSP_VERSION = "ENSP00000252486", 4  # synthetic version
APOE_ENSP = f"{APOE_ENSP_ID}.{APOE_ENSP_VERSION}"


def mature_api(gene: dict[str, Any], *, canonical: str, signal: int | None, enst: str, ensp: str, ensp_version: int,
               refseq: str, mane: str | None = None, api: StructureVariantApi | None = None) -> StructureVariantApi:
    """UniProt canonical with a signal peptide (no isoforms) and Ensembl's MANE transcript and protein."""
    api = api or StructureVariantApi()
    api.seed_gene(gene)
    api.uniprot[gene["uniprot_ids"][0]] = sh.uniprot_entry(canonical, version=3, signal_peptide=signal)
    api.ensembl_lookup[gene["ensembl_gene_id"]] = {
        "id": gene["ensembl_gene_id"],
        "Transcript": [{"id": enst, "version": 9, "MANE": [{"type": "MANE_Select", "refseq_match": refseq}],
                        "Translation": {"id": ensp, "version": ensp_version}}],
    }
    api.ensembl_seq[ensp] = {"id": ensp, "seq": mane if mane is not None else canonical}
    return api


def gba1_api(*, canonical: str = GBA1_CANONICAL, signal: int | None = 39, mane: str | None = None) -> StructureVariantApi:
    return mature_api(p.GBA1, canonical=canonical, signal=signal, enst=p.GBA_ENST, ensp=p.GBA_ENSP,
                      ensp_version=p.GBA_ENSP_VERSION, refseq="NM_000157.4", mane=mane)


def apoe_api(*, canonical: str = APOE_CANONICAL, signal: int | None = 18) -> StructureVariantApi:
    return mature_api(p.APOE, canonical=canonical, signal=signal, enst="ENST00000252486", ensp=APOE_ENSP_ID,
                      ensp_version=APOE_ENSP_VERSION, refseq="NM_000041.4")


def seed_gba1_n370s(api: StructureVariantApi) -> StructureVariantApi:
    seed_trace(api, protein_hgvs=f"{GBA1_ENSP}:p.Asn409Ser", registered=p.GBA_REGISTERED_ENST_C,
               mane_c=p.GBA_REFSEQ_C, hgvs_g=p.GBA_G, ca="CA116767", tlr="NP_000148.2:p.(Asn409Ser)", gene=p.GBA1,
               vcf=("1", "155235843", "T", "C"))
    return api


# =========================================================================== the table itself


def test_the_table_has_exactly_the_three_checked_entries_keyed_by_hgnc_id():
    assert set(LEGACY_FRAMES) == {"HGNC:6893", "HGNC:4177", "HGNC:613"}
    for key, entry in LEGACY_FRAMES.items():
        assert key == entry.hgnc_id, "the table must be keyed by the HGNC id, never the symbol"
        assert key.startswith("HGNC:") and key[5:].isdigit()
    assert (MAPT_ENTRY.symbol, MAPT_ENTRY.kind, MAPT_ENTRY.isoform, MAPT_ENTRY.offset) == ("MAPT", "isoform",
                                                                                        "P10636-8", None)
    assert (GBA1_ENTRY.symbol, GBA1_ENTRY.kind, GBA1_ENTRY.isoform, GBA1_ENTRY.offset) == ("GBA1", "mature", None, 39)
    assert (APOE_ENTRY.symbol, APOE_ENTRY.kind, APOE_ENTRY.isoform, APOE_ENTRY.offset) == ("APOE", "mature", None, 18)


@pytest.mark.parametrize("entry", list(LEGACY_FRAMES.values()), ids=lambda e: e.symbol)
def test_every_entry_has_exactly_one_frame_a_positive_offset_and_a_source(entry):
    assert (entry.isoform is None) != (entry.offset is None), "exactly one of isoform / offset"
    if entry.kind == "isoform":
        assert entry.isoform and "-" in entry.isoform
    else:
        assert isinstance(entry.offset, int) and entry.offset > 0
    assert entry.source.strip() and "2026_04" in entry.source and "2026-11-05" in entry.source
    assert entry.description.strip()


def test_the_table_is_read_only_and_entries_are_frozen():
    with pytest.raises(TypeError):
        LEGACY_FRAMES["HGNC:1"] = MAPT_ENTRY  # type: ignore[index]
    with pytest.raises(ValidationError):
        MAPT_ENTRY.isoform = "P10636-5"  # type: ignore[misc]


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "isoform", "isoform": None},
        {"kind": "isoform", "isoform": "P10636"},  # no isoform suffix
        {"kind": "isoform", "isoform": "P10636-8", "offset": 39},  # both
        {"kind": "mature", "offset": None},
        {"kind": "mature", "offset": 0},
        {"kind": "mature", "offset": -18},
        {"kind": "mature", "offset": 18, "isoform": "P02649-2"},  # both
        {"kind": "signal"},  # not a frame kind
    ],
)
def test_an_invalid_entry_is_rejected(fields):
    base = {"hgnc_id": "HGNC:1", "symbol": "X", "description": "d", "source": "s"}
    with pytest.raises(ValidationError):
        DocumentedFrame(**(base | fields))


def test_documented_frame_lookup_is_by_hgnc_id_only():
    assert documented_frame("HGNC:6893") is MAPT_ENTRY
    assert documented_frame("  hgnc:4177 ") is GBA1_ENTRY
    assert documented_frame("MAPT") is None and documented_frame("APOE") is None  # symbols never match
    assert documented_frame(None) is None and documented_frame("") is None
    assert documented_frame(p.APP_HGNC) is None


# =========================================================================== (b) MAPT through the isoform frame


def test_mapt_p301l_resolves_through_2n4r_with_the_live_values(make_env):
    env = make_env(seed_mapt_p301l(mapt_api()))
    variant = norm(env, "P301L", "MAPT")
    assert isinstance(variant, LegacyNormalisedVariant)
    assert variant.agreement == "agree"
    assert (variant.hgvs_c, variant.hgvs_p, variant.clingen_ca_id) == (MAPT_MANE_C, MAPT_MANE_P, "CA225444")
    frame = variant.numbering_frame
    assert (frame.frame, frame.convention, frame.frame_id, frame.offset) == ("isoform", "documented_table",
                                                                             "P10636-8", None)
    assert frame.source == MAPT_ENTRY.source
    assert (frame.legacy_name, frame.wild_type, frame.position) == ("P301L", "P", 301)
    assert (frame.mane_protein, frame.mane_position) == (MAPT_ENSP, 693)
    assert (frame.canonical_id, frame.canonical_position) == ("P10636", 618)
    assert (frame.sequence_version, frame.release) == (5, "2026_04")
    assert "documented MAPT frame (isoform P10636-8, 2N4R tau)" in frame.statement
    assert "P693" in frame.statement and "canonical P618" in frame.statement
    # The guard runs before the variant is looked up, and ClinGen is asked with the MANE position only.
    hosts = env.api.hosts
    assert hosts.index(UNIPROT) < hosts.index(ENSEMBL) < hosts.index(CLINGEN)
    assert env.api.on(CLINGEN)[0].url.params.get("hgvs") == MAPT_P301L_PROTEIN
    assert_legacy_text_never_sent(env.api, "P301L", "Pro301")


def test_mapt_p301l_is_not_ambiguous_although_other_isoforms_hold_p301(make_env):
    # Live: P10636-5 also holds P301 (mapping to MANE P724). The table picks 2N4R, so this is not ambiguous.
    isoforms = dict(MAPT_ISOFORMS) | {"P10636-5": sh.sequence(410, {295: "W", 301: "P"})}
    env = make_env(seed_mapt_p301l(mapt_api(isoforms=isoforms, mane=sh.sequence(833, {693: "P", 718: "W", 724: "P"}))))
    frame = norm(env, "P301L", "MAPT").numbering_frame
    assert (frame.frame_id, frame.mane_position, frame.convention) == ("P10636-8", 693, "documented_table")


def test_mapt_k301l_refuses_because_2n4r_has_p301(make_env):
    env = make_env(mapt_api())
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "K301L", "MAPT")
    message, frames = info.value.message, info.value.candidate_frames
    assert message.startswith("Numbering check failed: P10636 (canonical, sequence version 5, release 2026_04)")
    assert "has F301 where K301L expects K301" in message
    assert "The documented frame is not applied" in message and "Nothing was looked up" in message
    assert frames[0] == ("the documented MAPT frame (isoform P10636-8, 2N4R tau): P10636-8 (441 aa) has P301 "
                         "(no match)")
    assert set(env.api.hosts) <= {HGNC, UNIPROT}, env.api.hosts


def test_a_table_frame_failure_never_falls_back_to_the_exact_isoform_rule(make_env):
    """K301L: 2N4R has P301, but P10636-5 holds K301 and maps uniquely to MANE K724. The exact-isoform rule WOULD
    resolve it (shown directly below); because MAPT is in the table, normalise must refuse instead."""
    isoforms = dict(MAPT_ISOFORMS) | {"P10636-5": sh.sequence(410, {301: "K"})}
    env = make_env(mapt_api(isoforms=isoforms, mane=sh.sequence(833, {693: "P", 724: "K"})))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "K301L", "MAPT")
    frames = info.value.candidate_frames
    assert frames[0].startswith("the documented MAPT frame"), frames
    assert any("P10636-5" in f and "position 301 is K (matches)" in f for f in frames), frames  # listed, not chosen
    assert "The documented frame is not applied" in info.value.message
    assert env.api.on(ENSEMBL) == [], "the MANE protein must not even be read after the table frame failed"
    assert_never_asked_about_the_variant(env.api)

    # Control: the exact-isoform rule on the same data would have picked P10636-5 -> MANE K724.
    identity = resolve_gene_identity(env.http, "MAPT")
    canonical = fetch_protein(env.structure_http, "P10636")
    check = check_residue_numbering(canonical, "K", 301)
    fallback = _isoform_frame(env.http, env.structure_http, identity, canonical, check, "K301L", "K", 301)
    assert (fallback.frame_id, fallback.mane_position, fallback.convention) == ("P10636-5", 724, "unique_isoform")


def test_a_non_unique_window_on_the_mane_protein_refuses(make_env):
    # Two A-flanked P residues on the MANE protein: 2N4R's window around P301 occurs twice, so no MANE position.
    env = make_env(mapt_api(mane=sh.sequence(833, {693: "P", 760: "P"})))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "P301L", "MAPT")
    message, frames = info.value.message, info.value.candidate_frames
    assert "could not be placed on the MANE Select protein" in message and "occurs 2 times" in message
    assert "never guessed" in message
    assert frames[0] == "the documented MAPT frame (isoform P10636-8, 2N4R tau): P10636-8 position 301 is P (matches)"
    assert_never_asked_about_the_variant(env.api)


def test_an_isoform_frame_naming_another_accession_refuses_without_fetching_it(make_env, monkeypatch):
    stale = DocumentedFrame(hgnc_id="HGNC:6893", symbol="MAPT", kind="isoform", isoform="P05067-4",
                            description="isoform P05067-4 (test)", source="test entry")
    monkeypatch.setattr(normalise_module, "documented_frame", lambda hgnc_id: stale)
    env = make_env(mapt_api())
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "P301L", "MAPT")
    assert "P05067-4, which is not an isoform of P10636" in info.value.message
    assert "table needs review" in info.value.message
    assert info.value.candidate_frames[0] == "the documented MAPT frame (isoform P05067-4 (test)): not an isoform of P10636"
    assert not any("P05067" in r.url.path for r in env.api.fasta_requests())
    assert env.api.on(ENSEMBL) == []
    assert_never_asked_about_the_variant(env.api)


# =========================================================================== (b) GBA1 / APOE through the mature frame


def test_gba1_n370s_resolves_to_n409s_with_the_live_values(make_env):
    env = make_env(seed_gba1_n370s(gba1_api()))
    variant = norm(env, "N370S", "GBA1")
    assert (variant.hgvs_c, variant.clingen_ca_id, variant.agreement) == (p.GBA_REFSEQ_C, "CA116767", "agree")
    frame = variant.numbering_frame
    assert (frame.frame, frame.convention, frame.frame_id, frame.offset) == ("mature", "documented_table", "P04062", 39)
    assert (frame.position, frame.canonical_position, frame.mane_position) == (370, 409, 409)
    assert frame.mane_protein == GBA1_ENSP and frame.source == GBA1_ENTRY.source
    assert "legacy 370 + 39 = canonical 409" in frame.statement and "N409" in frame.statement
    assert env.api.on(CLINGEN)[0].url.params.get("hgvs") == f"{GBA1_ENSP}:p.Asn409Ser"
    assert_legacy_text_never_sent(env.api, "N370S", "Asn370")


@pytest.mark.parametrize(
    "legacy, canonical_pos, protein_change, registered, mane_c, hgvs_g, ca, vcf",
    [
        ("C112R", 130, "Cys130Arg", "ENST00000252486.9:c.388T>C", "NM_000041.4:c.388T>C",
         "NC_000019.10:g.44908684T>C", "CA127512", ("19", "44908684", "T", "C")),
        ("R158C", 176, "Arg176Cys", "ENST00000252486.9:c.526C>T", "NM_000041.4:c.526C>T",
         "NC_000019.10:g.44908822C>T", "CA000176", ("19", "44908822", "C", "T")),
    ],
)
def test_apoe_mature_names_resolve_to_canonical(make_env, legacy, canonical_pos, protein_change, registered, mane_c,
                                                hgvs_g, ca, vcf):
    api = apoe_api()
    seed_trace(api, protein_hgvs=f"{APOE_ENSP}:p.{protein_change}", registered=registered, mane_c=mane_c,
               hgvs_g=hgvs_g, ca=ca, tlr=f"NP_000032.1:p.({protein_change})", gene=p.APOE, vcf=vcf)
    env = make_env(api)
    variant = norm(env, legacy, "APOE")
    assert variant.hgvs_c == mane_c and variant.clingen_ca_id == ca
    frame = variant.numbering_frame
    assert (frame.frame, frame.offset, frame.canonical_position, frame.mane_position) == ("mature", 18, canonical_pos,
                                                                                          canonical_pos)
    assert frame.source == APOE_ENTRY.source
    assert_legacy_text_never_sent(env.api, legacy)


@pytest.mark.parametrize("signal, live_text", [(40, "40"), (None, "not stated")])
def test_a_stale_offset_refuses_before_any_mane_lookup(make_env, signal, live_text):
    env = make_env(gba1_api(signal=signal))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "N370S", "GBA1")
    message = info.value.message
    assert f"gives the signal peptide end as {live_text}, but the table's offset is 39" in message
    assert "table needs review" in message and "The documented frame is not applied" in message
    assert info.value.candidate_frames[0] == (
        f"the documented GBA1 frame (mature protein, signal peptide 1-39 removed): offset 39 differs from UniProt's "
        f"signal peptide end {signal}"
    )
    assert set(env.api.hosts) <= {HGNC, UNIPROT}, env.api.hosts


def test_a_mature_reading_that_cannot_be_placed_on_the_mane_protein_refuses(make_env):
    # The MANE protein differs from canonical and carries the canonical window around N409 twice.
    mane = GBA1_CANONICAL + "A" * 15 + "N" + "A" * 15
    env = make_env(gba1_api(mane=mane))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "N370S", "GBA1")
    assert "could not be placed on the MANE Select protein" in info.value.message
    assert "occurs 2 times" in info.value.message
    assert info.value.candidate_frames[0].endswith("P04062 position 409 is N (matches)")
    assert_never_asked_about_the_variant(env.api)


# =========================================================================== (a) canonical passes


@pytest.mark.parametrize(
    "make_api, gene, legacy, canonical_label, documented_label, entry",
    [
        (lambda: gba1_api(canonical=sh.sequence(536, {144: "L", 183: "L", 370: "F", 409: "N"})), "GBA1", "L144P",
         "L144", "L183", GBA1_ENTRY),
        (lambda: apoe_api(canonical=sh.sequence(317, {77: "E", 95: "E", 112: "S", 130: "C"})), "APOE", "E77K",
         "E77", "E95", APOE_ENTRY),
    ],
    ids=["GBA1-L144P", "APOE-E77K"],
)
def test_canonical_and_documented_both_holding_at_different_mane_positions_refuses(
        make_env, make_api, gene, legacy, canonical_label, documented_label, entry):
    env = make_env(make_api())
    with pytest.raises(NumberingMismatch) as info:
        norm(env, legacy, gene)
    message, frames = info.value.message, info.value.candidate_frames
    assert "ambiguous" in message and "none is chosen" in message
    assert f"MANE protein position {canonical_label}" in message and f"MANE protein position {documented_label}" in message
    assert len(frames) == 2
    assert frames[0].startswith("UniProt canonical reading:") and frames[0].endswith(f"position {canonical_label}")
    assert frames[1].startswith(f"the documented {gene} frame") and f"position {documented_label}" in frames[1]
    assert f"source: {entry.source}" in frames[1]
    assert_never_asked_about_the_variant(env.api)


def _mapt_mane_equals_canonical(extra: dict[int, str]) -> StructureVariantApi:
    """A synthetic MAPT whose MANE protein IS canonical, so a canonical-passing name can be carried over."""
    canonical = sh.sequence(758, {10: "W", 301: "F", 618: "P"} | extra)
    isoforms = dict(MAPT_ISOFORMS) | {"P10636-8": sh.sequence(441, {10: "W", 301: "P"})}
    return mapt_api(isoforms=isoforms, mane=canonical, canonical=canonical)


def test_canonical_and_documented_reaching_the_same_mane_position_is_accepted_with_a_warning(make_env):
    api = _mapt_mane_equals_canonical({})
    seed_trace(api, protein_hgvs=f"{MAPT_ENSP}:p.Trp10Leu", registered="ENST00000262410.10:c.29G>T",
               mane_c="NM_001377265.1:c.29G>T", hgvs_g="NC_000017.11:g.45894000G>T", ca="CA000010",
               tlr="NP_001364194.1:p.(Trp10Leu)", gene=p.MAPT, vcf=("17", "45894000", "G", "T"))
    env = make_env(api)
    variant = norm(env, "W10L", "MAPT")
    frame = variant.numbering_frame
    assert (frame.frame, frame.convention, frame.mane_position, frame.canonical_position) == (
        "canonical", "uniprot_canonical", 10, 10)
    expected = ("W10L also holds in the documented MAPT frame (isoform P10636-8, 2N4R tau), and both readings reach "
                "the same MANE protein position W10")
    assert expected in variant.warnings, variant.warnings


def test_a_documented_reading_that_cannot_be_placed_refuses_even_though_canonical_passes(make_env):
    # A second A-flanked W at 400 on the MANE protein (= canonical) makes 2N4R's window around W10 occur twice.
    env = make_env(_mapt_mane_equals_canonical({400: "W"}))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "W10L", "MAPT")
    message, frames = info.value.message, info.value.candidate_frames
    assert "could not be placed on the MANE protein" in message and "none is chosen" in message
    assert frames[0].startswith("UniProt canonical reading: P10636 W10")
    assert "was not placed on the MANE protein" in frames[1] and f"source: {MAPT_ENTRY.source}" in frames[1]
    assert_never_asked_about_the_variant(env.api)


def test_canonical_passing_without_the_documented_frame_holding_is_plain_canonical(make_env):
    # GBA1 N409S: canonical holds N409; the mature frame would put it at 448 (A), so no ambiguity and no warning.
    api = seed_gba1_n370s(gba1_api())
    env = make_env(api)
    variant = norm(env, "N409S", "GBA1")
    frame = variant.numbering_frame
    assert (frame.frame, frame.convention, frame.canonical_position) == ("canonical", "uniprot_canonical", 409)
    assert not any("also holds in the documented" in w for w in variant.warnings)
    assert not any(w.startswith("documented frame source:") for w in variant.warnings)


# =========================================================================== (c) gene outside the table

APP_CANONICAL = sh.sequence(770, {717: "V"})


def app_api(isoforms: dict[str, str]) -> StructureVariantApi:
    api = StructureVariantApi()
    api.seed_gene(p.APP)
    api.seed_protein("P05067", p.APP_ENSG, canonical=APP_CANONICAL, isoforms=isoforms, mane_sequence=APP_CANONICAL,
                     refseq_match="NM_000484.4", enst="ENST00000346798", ensp="ENSP00000284981", ensp_version=4)
    return api


def test_a_gene_outside_the_table_with_exactly_one_matching_isoform_uses_the_isoform_rule(make_env):
    api = app_api({"P05067-2": sh.sequence(365), "P05067-4": sh.sequence(695, {642: "V"})})
    api.seed_v717i()
    registered = "ENST00000346798.8:c.2149G>A"
    api.clingen["ENSP00000284981.4:p.Val717Ile"] = {"aminoAcidAlleles": [
        {"matchingRegisteredTranscripts": [{"hgvs": registered}]}]}
    api.clingen[registered] = p.clingen_v717i()
    env = make_env(api)
    variant = norm(env, "V642I", "APP")
    frame = variant.numbering_frame
    assert (frame.frame, frame.convention, frame.frame_id) == ("isoform", "unique_isoform", "P05067-4")
    assert (frame.mane_position, frame.canonical_position) == (717, 717)
    assert "not a documented frame" in frame.source
    assert variant.hgvs_g == p.V717I_G


def test_a_gene_outside_the_table_with_two_matching_isoforms_refuses(make_env):
    env = make_env(app_api({"P05067-4": sh.sequence(695, {642: "V"}),
                            "P05067-8": sh.sequence(751, {642: "V"})}))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "V642I", "APP")
    assert "2 named UniProt isoforms have V642" in info.value.message
    assert not any(f.startswith("the documented") for f in info.value.candidate_frames)
    assert_never_asked_about_the_variant(env.api)


# =========================================================================== the frame reaches the model


def test_numbering_frame_is_in_the_tool_result_and_the_numbering_statement(make_env):
    env = make_env(seed_mapt_p301l(mapt_api()))
    _result, out = env.run("normalise_variant", {"variant": "P301L", "gene": "MAPT", "numbering": "legacy_protein"})
    assert out["status"] == "ok", out["message"]
    frame = out["variant"]["numbering_frame"]
    assert frame == {
        "kind": "isoform",
        "convention": "documented_table",
        "frame_id": "P10636-8",
        "offset": None,
        "source": MAPT_ENTRY.source[:297] + "..." if len(MAPT_ENTRY.source) > 300 else MAPT_ENTRY.source,
        "legacy_name": "P301L",
        "mane_protein": MAPT_ENSP,
        "mane_position": 693,
        "canonical_id": "P10636",
        "canonical_position": 618,
        "uniprot_sequence_version": 5,
        "uniprot_release": "2026_04",
        "statement": frame["statement"],
    }
    assert f"Numbering: {frame['statement']}." in out["statements"]
    assert any(s.startswith("Numbering: P301L read in the documented MAPT frame") for s in out["statements"])
    assert out["variant"]["hgvs_c"] == MAPT_MANE_C and out["variant"]["clingen_ca_id"] == "CA225444"
    assert_legacy_text_never_sent(env.api, "P301L", "Pro301")


def test_a_mature_frame_reaches_the_tool_result_with_its_offset(make_env):
    env = make_env(seed_gba1_n370s(gba1_api()))
    _result, out = env.run("normalise_variant", {"variant": "N370S", "gene": "GBA1", "numbering": "legacy_protein"})
    frame = out["variant"]["numbering_frame"]
    assert (frame["kind"], frame["offset"], frame["canonical_position"], frame["mane_position"]) == ("mature", 39,
                                                                                                    409, 409)
    assert any(s.startswith("Numbering: N370S read in the documented GBA1 frame") for s in out["statements"])


def test_variant_view_adds_the_frame_only_for_a_legacy_name(make_env):
    env = make_env(seed_mapt_p301l(mapt_api()))
    legacy = norm(env, "P301L", "MAPT")
    assert _variant_view(legacy)["numbering_frame"]["frame_id"] == "P10636-8"
    assert "numbering_frame" not in _variant_view(p.agreed_variant())


# =========================================================================== handoff to agent 6 (structure)


def _mapt_link_rig(make_env) -> Rig:
    api = seed_mapt_p301l(mapt_api())
    api.afdb[sh.TAU_ID] = [sh.afdb_item("AF-P10636-F1", cif_url="https://alphafold.ebi.ac.uk/files/AF-P10636-F1-model_v4.cif")]
    return Rig(make_env(api))


LINK_ARGS = {"variant": "P301L", "gene": "MAPT", "numbering": "legacy_protein"}


def test_protein_site_for_a_resolved_legacy_name_is_the_canonical_frame(make_env):
    env = make_env(seed_mapt_p301l(mapt_api()))
    variant = norm(env, "P301L", "MAPT")
    site = protein_site(env.http, env.structure_http, variant)
    assert (site.uniprot_id, site.position, site.wild_type) == ("P10636", 618, "P")
    assert site.mane_position == 693 and site.check.ok and site.check.found == "P618"
    assert site.position != variant.numbering_frame.position  # never the legacy number 301
    canonical = fetch_protein(env.structure_http, "P10636")
    assert check_residue_numbering(canonical, "P", 618).ok is True
    at_legacy = check_residue_numbering(canonical, "P", 301)
    assert at_legacy.ok is False and at_legacy.found == "F301"


def test_link_hands_agent_6_the_canonical_accession_and_position_never_the_legacy_number(make_env):
    rig = _mapt_link_rig(make_env)
    out = rig.link(**LINK_ARGS)
    assert out["status"] == "ok", out["message"]
    handoff = out["handoff"]
    assert handoff["check_residue_numbering"] == {"uniprot_id": "P10636", "wild_type": "P", "position": 618}
    assert handoff["find_structures"]["uniprot_id"] == "P10636"
    assert "301" not in json.dumps(handoff)
    assert (out["site"]["uniprot_id"], out["site"]["position"], out["site"]["frame"]) == ("P10636", 618,
                                                                                          "UniProt canonical")
    assert out["provenance"]["parameters"]["uniprot_id"] == "P10636"
    afdb_paths = [r.url.path for r in rig.api.structure_requests() if r.url.host == AFDB]
    assert afdb_paths and all(path.endswith("/P10636") for path in afdb_paths)
    guard = rig.guards()[0]
    assert guard.output["ok"] is True and guard.output["canonical_position"] == 618
    assert guard.inputs["hgvs_p"] == MAPT_MANE_P
    assert_legacy_text_never_sent(rig.api, "P301L", "Pro301")


def test_link_result_carries_the_documented_frame_next_to_the_canonical_handoff(make_env):
    """Requested by the agent 6 owner: the handoff carries the canonical position PLUS the frame the legacy name
    was read in, so agent 6 can state the convention. Looked for on the result, the handoff or a variant block."""
    out = _mapt_link_rig(make_env).link(**LINK_ARGS)
    assert out["status"] == "ok", out["message"]
    frame = (out.get("numbering_frame") or out["handoff"].get("numbering_frame")
             or (out.get("variant") or {}).get("numbering_frame"))
    assert frame is not None, (
        "link_variant_to_structure drops the legacy numbering frame: the result has no numbering_frame (keys: "
        f"{sorted(out)}; handoff keys: {sorted(out['handoff'])})"
    )
    assert frame["convention"] == "documented_table" and frame["frame_id"] == "P10636-8"
    assert frame["canonical_id"] == "P10636" and frame["canonical_position"] == 618
