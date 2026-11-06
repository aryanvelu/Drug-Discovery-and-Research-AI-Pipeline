"""Two-service normalisation, unsupported classes, legacy numbering and HGVS encoding (contract 15.1, 15.8).

What is attacked: a `disagree` reading slipping through; the tie-break siding with one, both or neither;
one service down; both rejecting; legacy names scored at the wrong residue or reaching a normaliser
unchecked; unsupported classes and bad builds reaching the network; a raw `>` on the wire.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.llm.errors import LLMError
from bioagents.variants import (
    AmbiguousVariant,
    InvalidVariant,
    NumberingMismatch,
    UnsupportedVariant,
    VariantDisagreement,
    VariantQuery,
    check_hgvs,
    clinvar_records,
    encode_hgvs,
    hgvs_from_genomic,
    normalise_variant,
    population_frequency,
    unsupported_reason,
    vep_annotation,
)
from tests.structure import helpers as sh

from . import payloads as p
from .conftest import (
    CLINGEN,
    DBSNP,
    ENSEMBL,
    EUTILS,
    GNOMAD,
    HGNC,
    MUTALYZER,
    UNIPROT,
    VV,
    Script,
    VariantApi,
    html,
    status,
)
from .structure_fakes import StructureVariantApi

CLINGEN_NAME, VV_NAME, MUTALYZER_NAME = "ClinGen Allele Registry", "VariantValidator", "Mutalyzer"
DOWNSTREAM_HOSTS = {EUTILS, GNOMAD, ENSEMBL}


def norm(env, text, gene=None, numbering="hgvs"):
    return normalise_variant(env.http, VariantQuery(text=text, gene=gene, numbering=numbering),
                             structure_http=env.structure_http)


# =========================================================================== two-service agreement


def test_both_services_agree_on_v717i(env):
    env.api.seed_v717i()
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "agree"
    assert variant.hgvs_g == p.V717I_G
    assert variant.hgvs_c == p.V717I_C
    assert variant.transcript == "NM_000484.4"
    assert variant.clingen_ca_id == p.V717I_CA
    assert variant.gene_hgnc_id == p.APP_HGNC
    assert variant.clinvar_variation_ids == [p.V717I_CLINVAR]
    assert variant.rsids == [p.V717I_RSID]
    assert variant.gnomad_id == p.V717I_GNOMAD_ID
    assert variant.services == [CLINGEN_NAME, VV_NAME]
    assert env.api.on(MUTALYZER) == [], "Mutalyzer is a tie-break only; it must not be asked when both agree"


def test_disagreement_with_mutalyzer_siding_with_neither_hands_nothing_on(env):
    env.api.seed_disagreement()
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert variant.hgvs_g == ""
    assert variant.clingen_ca_id is None and variant.gnomad_id is None
    assert variant.rsids == [] and variant.clinvar_variation_ids == []
    assert variant.hgvs_c is None and variant.transcript is None and variant.gene_hgnc_id is None
    joined = " ".join(variant.warnings)
    assert p.V717I_G in joined and p.ALT_G in joined, "both readings must be named"
    assert len(env.api.on(MUTALYZER)) == 1


def test_mutalyzer_siding_with_clingen_keeps_only_the_winners_reading(env):
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.V717I_G))
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "agree"
    assert variant.hgvs_g == p.V717I_G
    assert MUTALYZER_NAME in variant.services
    assert variant.gnomad_id == p.V717I_GNOMAD_ID  # ClinGen's, never VariantValidator's 25891785 id
    assert variant.gene_hgnc_id is None, "the loser's gene placement must not be carried over"
    assert any(w.startswith("tie-break") and CLINGEN_NAME in w for w in variant.warnings)


def test_mutalyzer_siding_with_variantvalidator_drops_clingens_ids(env):
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.ALT_G))
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "agree"
    assert variant.hgvs_g == p.ALT_G
    # ClinGen's CA id, ClinVar ids, rsIDs and gnomAD id belong to V717I, not to the winning allele.
    assert variant.clingen_ca_id is None
    assert variant.clinvar_variation_ids == []
    assert variant.rsids == []
    assert variant.gnomad_id == p.ALT_GNOMAD_ID


def test_mutalyzer_siding_with_both_is_still_a_disagreement(env):
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.V717I_G, p.ALT_G))
    assert norm(env, p.V717I_C).agreement == "disagree"


def test_mutalyzer_down_is_a_disagreement_not_a_guess(env):
    env.api.seed_disagreement(mutalyzer=status(503))
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert variant.hgvs_g == ""


def test_mutalyzer_rejecting_is_a_disagreement(env):
    env.api.seed_disagreement(mutalyzer=status(422, {"custom": {"errors": [{"code": "ESEQUENCEMISMATCH"}]}}))
    assert norm(env, p.V717I_C).agreement == "disagree"


def test_clingen_down_gives_single_source_with_a_warning(env):
    env.api.seed_v717i()
    env.api.clingen[p.V717I_C] = status(503)
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "single_source"
    assert variant.services == [VV_NAME]
    assert variant.hgvs_g == p.V717I_G
    assert any("single source" in w and CLINGEN_NAME in w for w in variant.warnings)
    assert variant.clingen_ca_id is None  # nothing invented for the service that did not answer


def test_variantvalidator_down_gives_single_source_with_a_warning(env):
    env.api.seed_v717i()
    env.api.vv[p.V717I_C] = status(500)
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "single_source"
    assert variant.services == [CLINGEN_NAME]
    assert any("single source" in w and VV_NAME in w for w in variant.warnings)


def test_variantvalidator_html_body_counts_as_down_not_as_a_reading(env):
    env.api.seed_v717i()
    env.api.vv[p.V717I_C] = html()
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "single_source"


def test_both_services_reject_raises_invalid(env):
    env.api.clingen[p.V717I_C] = status(400, p.clingen_error())
    env.api.vv[p.V717I_C] = p.vv_reference_mismatch()
    with pytest.raises(InvalidVariant) as info:
        norm(env, p.V717I_C)
    assert CLINGEN_NAME in info.value.message and VV_NAME in info.value.message
    assert not set(env.api.hosts) & DOWNSTREAM_HOSTS


def test_clingen_200_error_body_counts_as_a_rejection(env):
    env.api.clingen[p.V717I_C] = p.clingen_error()
    env.api.vv[p.V717I_C] = p.vv_reference_mismatch()
    with pytest.raises(InvalidVariant):
        norm(env, p.V717I_C)


def test_one_down_and_one_rejecting_is_never_single_source(env):
    env.api.clingen[p.V717I_C] = status(503)
    env.api.vv[p.V717I_C] = p.vv_reference_mismatch()
    with pytest.raises(InvalidVariant):
        norm(env, p.V717I_C)


def test_both_down_is_an_error_not_not_found(env):
    env.api.clingen[p.V717I_C] = status(503)
    env.api.vv[p.V717I_C] = status(503)
    with pytest.raises(LLMError):
        norm(env, p.V717I_C)


def test_one_service_rejecting_and_one_reading_goes_to_the_tie_break(env):
    """A rejection by one service is not agreement: Mutalyzer must be asked."""
    env.api.seed_v717i()
    env.api.vv[p.V717I_C] = p.vv_reference_mismatch()
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C)] = p.mutalyzer_selector_doc("NC_000021.9:g.1C>T")
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert len(env.api.on(MUTALYZER)) == 1


# =========================================================================== downstream refusal of `disagree`


@pytest.mark.parametrize("lookup", ["clinvar", "gnomad", "vep"])
def test_every_downstream_function_refuses_a_real_disagree_variant_without_a_request(env, lookup):
    env.api.seed_disagreement()
    variant = norm(env, p.V717I_C)
    before = len(env.api.requests)
    with pytest.raises(VariantDisagreement) as info:
        if lookup == "clinvar":
            clinvar_records(env.http, variant)
        elif lookup == "gnomad":
            population_frequency(env.gnomad_http, variant)
        else:
            vep_annotation(env.http, variant)
    assert p.V717I_G in info.value.message and p.ALT_G in info.value.message
    assert len(env.api.requests) == before, "no source may be asked about a disagree variant"


@pytest.mark.parametrize("lookup", ["clinvar", "gnomad", "vep"])
def test_downstream_refuses_an_agree_label_with_an_empty_allele(env, lookup):
    variant = p.agreed_variant(hgvs_g="")
    with pytest.raises(VariantDisagreement):
        if lookup == "clinvar":
            clinvar_records(env.http, variant)
        elif lookup == "gnomad":
            population_frequency(env.gnomad_http, variant)
        else:
            vep_annotation(env.http, variant)
    assert env.api.requests == []


# =========================================================================== unsupported classes


UNSUPPORTED = [
    ("NM_001256054.3:c.-45+163GGGGCC[30]", "C9orf72", "hgvs"),
    ("C9orf72 G4C2 hexanucleotide repeat expansion", None, "hgvs"),
    ("(GGGGCC)n", "C9orf72", "hgvs"),
    ("CAG40", "HTT", "hgvs"),
    ("NM_002111.8:c.52CAG[40]", "HTT", "hgvs"),
    ("HTT CAG repeat 40", None, "hgvs"),
    ("e4", "APOE", "hgvs"),
    ("ε4", None, "hgvs"),
    ("e3/e4", "APOE", "hgvs"),
    ("APOE e3/e4", None, "hgvs"),
    ("APOE4", None, "hgvs"),
    ("apoE ε2", None, "hgvs"),
    ("m.3243A>G", None, "hgvs"),
    ("NC_012920.1:m.3243A>G", None, "hgvs"),
    ("MT-3243-A-G", None, "genomic"),
    ("chrM-3243-A-G", None, "genomic"),
    ("NC_000021.9:g.25880000_25890000del", None, "hgvs"),
    ("NC_000021.9:g.25891784_25891833del", None, "hgvs"),  # exactly 50 bp
    ("NC_000021.9:g.25891784_25891833dup", None, "hgvs"),
    ("NC_000021.9:g.25891784_25891833inv", None, "hgvs"),
    ("NC_000021.9:g.25891784_25891785ins" + "A" * 50, None, "hgvs"),
    ("APP whole-gene duplication", None, "hgvs"),
]


@pytest.mark.parametrize("text, gene, numbering", UNSUPPORTED)
def test_unsupported_variants_are_refused_before_any_request(env, text, gene, numbering):
    with pytest.raises(UnsupportedVariant) as info:
        norm(env, text, gene, numbering)
    assert info.value.message
    assert env.api.requests == [], f"{text!r} reached the network: {env.api.hosts}"


def test_a_49_bp_deletion_is_not_called_structural():
    assert unsupported_reason(VariantQuery(text="NC_000021.9:g.25891784_25891832del")) is None


def test_a_vcf_style_structural_deletion_is_refused_before_any_request(env):
    """A >= 50 bp deletion written as a GRCh38 position must be refused like its HGVS form."""
    text = "21-25891783-C" + "A" * 59 + "-C"
    with pytest.raises(UnsupportedVariant):
        norm(env, text, numbering="genomic")
    assert env.api.requests == [], f"structural variant reached the network: {env.api.hosts}"


def test_an_rsid_resolving_to_a_structural_variant_never_reaches_a_normaliser(env):
    env.api.refsnp["999"] = p.refsnp(999, ["NC_000021.9:g.25880000_25890000del"])
    with pytest.raises(UnsupportedVariant):
        norm(env, "rs999", numbering="rsid")
    assert env.api.on(CLINGEN) == [] and env.api.on(VV) == []


def test_variantvalidator_reporting_a_long_allele_stops_the_run(env):
    hgvs = "NC_000021.9:g.25891784_25891785insA"
    env.api.clingen[hgvs] = p.clingen_allele("CA1", hgvs)
    env.api.vv[hgvs] = p.vv_doc(hgvs, None, vcf=("21", "25891784", "C", "C" + "A" * 60))
    with pytest.raises(UnsupportedVariant):
        norm(env, hgvs)


@pytest.mark.parametrize(
    "text",
    [
        "NC_000021.8:g.27264096C>T",  # GRCh37 chromosome 21
        "NC_000001.10:g.155205634T>C",  # GRCh37 chromosome 1
        "NM_000484:c.2149G>A",  # unversioned transcript
        "ENST00000346798:c.2149G>A",  # unversioned Ensembl transcript
        "NC_000021:g.25891784C>T",  # unversioned chromosome
        "chr21:g.25891784C>T",
        "NP_000475.1:p.Val717Ile",  # protein HGVS
        "NM_000484.4:p.Val717Ile",
        "N370S",  # legacy name without gene and numbering
        "p.Asn370Ser",
        "V717I",
        "NM_000484.4:r.2149g>a",  # RNA description
        "",
    ],
)
def test_invalid_descriptions_are_refused_before_any_request(env, text):
    with pytest.raises((InvalidVariant, ValidationError)):
        norm(env, text)
    assert env.api.requests == []


def test_a_legacy_name_with_a_gene_but_hgvs_numbering_is_still_refused_offline(env):
    with pytest.raises(InvalidVariant) as info:
        norm(env, "N370S", gene="GBA1")
    assert "legacy_protein" in info.value.message
    assert env.api.requests == []


@pytest.mark.parametrize("text", ["21-25891784-C-C", "23-100-A-T", "21-25891784-C", "21-0-C-T-"])
def test_bad_genomic_positions_are_refused(text):
    with pytest.raises(InvalidVariant):
        hgvs_from_genomic(text)


def test_genomic_position_converts_to_grch38_refseq_hgvs():
    assert hgvs_from_genomic("21-25891784-C-T") == p.V717I_G
    assert hgvs_from_genomic("chrX:100:A:G") == "NC_000023.11:g.100A>G"


def test_check_hgvs_accepts_versioned_grch38():
    assert check_hgvs(f"  {p.V717I_C} ") == p.V717I_C
    assert check_hgvs(p.V717I_G) == p.V717I_G


# =========================================================================== legacy numbering


@pytest.mark.parametrize("missing_gene", [None, "", "   "])
def test_a_legacy_name_without_a_gene_is_rejected_by_the_model(missing_gene):
    with pytest.raises(ValidationError):
        VariantQuery(text="N370S", gene=missing_gene, numbering="legacy_protein")


def _seed_protein(api: VariantApi, accession: str, entry: dict) -> None:
    api.uniprot[accession] = entry


def _numbering_api(api: VariantApi) -> VariantApi:
    api.seed_gene(p.GBA1).seed_gene(p.APOE).seed_gene(p.MAPT)
    _seed_protein(api, sh.GBA_ID, sh.uniprot_entry(sh.GBA_SEQUENCE, version=3, signal_peptide=sh.GBA_SIGNAL_PEPTIDE))
    _seed_protein(api, sh.APOE_ID, sh.uniprot_entry(sh.APOE_SEQUENCE, version=1, signal_peptide=sh.APOE_SIGNAL_PEPTIDE))
    _seed_protein(api, sh.TAU_ID, sh.uniprot_entry(sh.TAU_SEQUENCE, version=5, isoforms=[sh.TAU_ISOFORM_ID],
                                                   displayed_isoform=f"{sh.TAU_ID}-1"))
    return api


@pytest.mark.parametrize(
    "text, gene, expected_frame",
    [
        # Contract 17.7: GBA1 N370S / APOE C112R / MAPT P301L now RESOLVE through the documented frame (see
        # test_legacy_frames.py). These names still fail in the documented frame, so they must still refuse.
        ("N371S", "GBA1", "P04062 position 410 has A410 (no match)"),
        ("p.Asn371Ser", "GBA1", "P04062 position 410 has A410 (no match)"),
        ("C113R", "APOE", "P02649 position 131 has A131 (no match)"),
        ("K301L", "MAPT", "P10636-8 (441 aa) has P301 (no match)"),  # 2N4R tau has P301, not K301
    ],
)
def test_legacy_names_stop_with_candidate_frames_before_any_variant_lookup(make_env, text, gene, expected_frame):
    api = _numbering_api(StructureVariantApi())
    api.uniprot_fasta[sh.TAU_ISOFORM_ID] = sh.TAU_ISOFORM_SEQUENCE
    env = make_env(api)
    with pytest.raises(NumberingMismatch) as info:
        norm(env, text, gene=gene, numbering="legacy_protein")
    frames = info.value.candidate_frames
    assert frames[0].startswith(f"the documented {gene} frame"), frames  # the table frame is listed first
    assert expected_frame in frames[0], frames
    assert "Nothing was looked up" in info.value.message
    assert "The documented frame is not applied" in info.value.message
    assert set(env.api.hosts) <= {HGNC, UNIPROT}, f"looked something up before the guard passed: {env.api.hosts}"


# MAPT through the isoform frame (contract 15.1 legacy path, 2026-11-05). Synthetic alanine-filler sequences with
# the real lengths: canonical P10636 has F at 301 and P at 618; the 833-aa MANE protein has P at 693. The decoy
# P10636-5 also has P301 (as live), with a W 6 residues before it, so its window lands on a second MANE P at 724.
MAPT_ENSP, MAPT_ENSP_VERSION = "ENSP00000262410", 6
MAPT_PROTEIN_HGVS = f"{MAPT_ENSP}.{MAPT_ENSP_VERSION}:p.Pro693Leu"
MAPT_REGISTERED = "ENST00000262410.10:c.2078C>T"  # synthetic
MAPT_MANE_C = "NM_001377265.1:c.2078C>T"
MAPT_G = "NC_000017.11:g.46010389C>T"  # synthetic
MAPT_CANONICAL = sh.sequence(758, {301: "F", 618: "P"})
ISO_8 = sh.sequence(441, {301: "P"})  # 2N4R
ISO_5_DECOY = sh.sequence(410, {295: "W", 301: "P"})
ISO_2_NO_P = sh.sequence(352)


def _mapt_env(make_env, isoforms: dict[str, str], mane: str):
    api = StructureVariantApi()
    api.seed_gene(p.MAPT)
    api.seed_protein(sh.TAU_ID, p.MAPT["ensembl_gene_id"], canonical=MAPT_CANONICAL, isoforms=isoforms,
                     mane_sequence=mane, refseq_match="NM_001377265.1", enst="ENST00000262410", ensp=MAPT_ENSP,
                     ensp_version=MAPT_ENSP_VERSION, version=5)
    return make_env(api)


def _only_gene_level_ensembl(api) -> None:
    """Ensembl may be asked for the MANE transcript and protein (gene-level), never about the variant."""
    for request in api.on(ENSEMBL):
        assert request.url.path.startswith(("/lookup/id/", "/sequence/id/")), request.url


# The exact-isoform rule now applies only to genes OUTSIDE the documented frame table (contract 17.7), so these
# two refusals use APP (not in the table). Synthetic APP sequences: canonical P05067 770 aa with V717 and A at 642;
# isoform P05067-4 (695 aa) has V642; the decoy P05067-8 also has V642 with a W 6 residues before it, so its window
# lands on a second MANE V at 750.
APP_ACC = p.APP["uniprot_ids"][0]
APP_CANONICAL = sh.sequence(770, {717: "V"})
APP_ISO_4 = sh.sequence(695, {642: "V"})
APP_ISO_8_DECOY = sh.sequence(751, {636: "W", 642: "V"})
APP_ISO_2_NO_V = sh.sequence(365)


def _app_env(make_env, isoforms: dict[str, str], mane: str):
    api = StructureVariantApi()
    api.seed_gene(p.APP)
    api.seed_protein(APP_ACC, p.APP_ENSG, canonical=APP_CANONICAL, isoforms=isoforms, mane_sequence=mane,
                     refseq_match="NM_000484.4", enst="ENST00000346798", ensp="ENSP00000284981", ensp_version=4,
                     version=3)
    return make_env(api)


def test_a_gene_outside_the_table_with_two_isoforms_holding_the_residue_refuses_listing_both_readings(make_env):
    env = _app_env(make_env, {"P05067-2": APP_ISO_2_NO_V, "P05067-4": APP_ISO_4, "P05067-8": APP_ISO_8_DECOY},
                   mane=sh.sequence(770, {717: "V", 744: "W", 750: "V"}))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "V642I", gene="APP", numbering="legacy_protein")
    message, frames = info.value.message, info.value.candidate_frames
    assert "2 named UniProt isoforms have V642" in message and "ambiguous" in message
    assert "P05067-4" in message and "P05067-8" in message
    assert "Nothing was looked up" in message
    assert any("P05067-4" in f and "position 642 is V (matches)" in f for f in frames), frames
    assert any("P05067-8" in f and "position 642 is V (matches)" in f for f in frames), frames
    assert any("P05067-2" in f and "beyond its end" in f for f in frames), frames
    # both readings are shown with where each would land on the MANE protein; neither is chosen
    assert "isoform P05067-4 reading: V642 would be MANE protein position 717" in frames
    assert "isoform P05067-8 reading: V642 would be MANE protein position 750" in frames
    assert set(env.api.hosts) <= {HGNC, UNIPROT, ENSEMBL}, env.api.hosts
    assert env.api.on(CLINGEN) == [] and env.api.on(VV) == []
    _only_gene_level_ensembl(env.api)


def test_legacy_name_with_no_isoform_holding_the_residue_never_asks_ensembl(make_env):
    env = _app_env(make_env, {"P05067-2": sh.sequence(700)}, mane=sh.sequence(770, {717: "V"}))
    with pytest.raises(NumberingMismatch) as info:
        norm(env, "V642I", gene="APP", numbering="legacy_protein")
    assert "No named UniProt isoform" in info.value.message
    assert any("P05067-2" in f and "no match" in f for f in info.value.candidate_frames)
    assert set(env.api.hosts) <= {HGNC, UNIPROT}, env.api.hosts


def _seed_mapt_traced(api) -> None:
    api.clingen[MAPT_PROTEIN_HGVS] = {"aminoAcidAlleles": [{"matchingRegisteredTranscripts": [{"hgvs": MAPT_REGISTERED}]}]}
    doc = p.clingen_allele("CA225444", MAPT_G, hgvs_c=MAPT_MANE_C, gene="MAPT", extra_transcript_hgvs=[MAPT_REGISTERED])
    api.clingen[MAPT_REGISTERED] = doc
    api.clingen[MAPT_MANE_C] = doc
    api.vv[MAPT_MANE_C] = p.vv_doc(MAPT_G, MAPT_MANE_C, hgnc_id=p.MAPT["hgnc_id"], gene_symbol="MAPT",
                                   vcf=("17", "46010389", "C", "T"))


def test_legacy_p301l_resolves_through_the_documented_2n4r_frame_and_states_it(make_env):
    # Contract 17.7: MAPT is in the table, so P301L is read in P10636-8 (2N4R) even with a decoy isoform holding P301.
    env = _mapt_env(make_env, {"P10636-2": ISO_2_NO_P, "P10636-5": ISO_5_DECOY, "P10636-8": ISO_8},
                    mane=sh.sequence(833, {693: "P", 718: "W", 724: "P"}))
    _seed_mapt_traced(env.api)
    variant = norm(env, "P301L", gene="MAPT", numbering="legacy_protein")
    assert variant.agreement == "agree" and variant.hgvs_g == MAPT_G
    frame = variant.numbering_frame
    assert (frame.frame, frame.frame_id, frame.wild_type, frame.position) == ("isoform", "P10636-8", "P", 301)
    assert frame.convention == "documented_table" and frame.offset is None
    assert (frame.mane_protein, frame.mane_position) == (f"{MAPT_ENSP}.{MAPT_ENSP_VERSION}", 693)
    assert (frame.canonical_id, frame.canonical_position) == (sh.TAU_ID, 618)
    assert frame.statement == (
        "P301L read in the documented MAPT frame (isoform P10636-8, 2N4R tau); MANE protein position P693; "
        "canonical P618"
    )
    assert any(w.startswith("numbering frame: P301L read in the documented MAPT frame") for w in variant.warnings)
    assert any(w.startswith("documented frame source: UniProt P10636 release 2026_04") for w in variant.warnings)
    # ClinGen is asked with the MANE position, after the guard; the legacy text never travels
    assert env.api.on(CLINGEN)[0].url.params.get("hgvs") == MAPT_PROTEIN_HGVS
    hosts = env.api.hosts
    assert hosts.index(UNIPROT) < hosts.index(ENSEMBL) < hosts.index(CLINGEN)
    for request in env.api.on(CLINGEN) + env.api.on(VV):
        assert "P301L" not in str(request.url)


def test_legacy_name_without_uniprot_access_is_refused_offline(env):
    with pytest.raises(InvalidVariant):
        normalise_variant(env.http, VariantQuery(text="N409S", gene="GBA1", numbering="legacy_protein"))
    assert env.api.requests == []


def _seed_gba_traced(api: VariantApi, registered: list[str] | None = None, ensembl_seq: str | None = None) -> None:
    _numbering_api(api)
    api.ensembl_lookup[p.GBA1["ensembl_gene_id"]] = {
        "id": p.GBA1["ensembl_gene_id"],
        "Transcript": [
            {"id": "ENST00000000001", "version": 1, "MANE": [], "Translation": {"id": "ENSP00000000001", "version": 1}},
            {"id": p.GBA_ENST, "version": p.GBA_ENST_VERSION,
             "MANE": [{"type": "MANE_Select", "refseq_match": "NM_000157.4"}],
             "Translation": {"id": p.GBA_ENSP, "version": p.GBA_ENSP_VERSION}},
        ],
    }
    api.ensembl_seq[p.GBA_ENSP] = {"id": p.GBA_ENSP, "seq": ensembl_seq or sh.GBA_SEQUENCE}
    protein_hgvs = f"{p.GBA_ENSP}.{p.GBA_ENSP_VERSION}:p.Asn409Ser"
    api.clingen[protein_hgvs] = {"aminoAcidAlleles": [
        {"matchingRegisteredTranscripts": [{"hgvs": h} for h in (registered or [p.GBA_REGISTERED_ENST_C])]}
    ]}
    doc = p.clingen_allele("CA000001", p.GBA_G, hgvs_c=p.GBA_REFSEQ_C, gene="GBA1",
                           extra_transcript_hgvs=[p.GBA_REGISTERED_ENST_C])
    api.clingen[p.GBA_REGISTERED_ENST_C] = doc
    api.clingen[p.GBA_REFSEQ_C] = doc
    api.vv[p.GBA_REFSEQ_C] = p.vv_doc(p.GBA_G, p.GBA_REFSEQ_C, hgnc_id=p.GBA1["hgnc_id"], gene_symbol="GBA1",
                                      vcf=("1", "155235843", "T", "C"))


def test_canonical_legacy_name_is_checked_first_then_traced_to_one_registered_allele(env):
    _seed_gba_traced(env.api)
    variant = norm(env, "N409S", gene="GBA1", numbering="legacy_protein")
    assert variant.agreement == "agree"
    assert variant.hgvs_g == p.GBA_G
    hosts = env.api.hosts
    assert hosts.index(UNIPROT) < hosts.index(CLINGEN), "the numbering guard must run before ClinGen is asked"
    assert hosts.index(UNIPROT) < hosts.index(ENSEMBL)
    # The user's legacy text never travels to a normaliser: only the traced, checked descriptions do.
    for request in env.api.on(CLINGEN) + env.api.on(VV):
        assert "N409S" not in str(request.url) and "N370S" not in str(request.url)
    assert any("numbering checked against UniProt" in w for w in variant.warnings)


def test_mane_protein_differing_from_uniprot_stops_before_clingen(env):
    _seed_gba_traced(env.api, ensembl_seq="M" + sh.GBA_SEQUENCE[1:])
    with pytest.raises(InvalidVariant):
        norm(env, "N409S", gene="GBA1", numbering="legacy_protein")
    assert env.api.on(CLINGEN) == []


def test_protein_change_with_several_registered_nucleotide_changes_is_ambiguous(env):
    _seed_gba_traced(env.api, registered=[p.GBA_REGISTERED_ENST_C, "ENST00000368373.8:c.1226_1227delinsGC"])
    with pytest.raises(AmbiguousVariant):
        norm(env, "N409S", gene="GBA1", numbering="legacy_protein")
    assert env.api.on(VV) == []


def test_legacy_gene_unknown_to_hgnc_is_not_found_not_guessed(env):
    assert norm(env, "N370S", gene="NOTAGENE1", numbering="legacy_protein") is None
    assert set(env.api.hosts) == {HGNC}


# =========================================================================== rsID input


def test_multi_allelic_rsid_is_ambiguous_and_names_the_alleles(env):
    env.api.refsnp["63750264"] = p.refsnp(63750264, ["NC_000021.9:g.25891784C>A", "NC_000021.9:g.25891784C>G",
                                                     p.V717I_G])
    with pytest.raises(AmbiguousVariant) as info:
        norm(env, p.V717I_RSID, numbering="rsid")
    assert "3 alleles" in info.value.message
    assert env.api.on(CLINGEN) == []


def test_unknown_rsid_is_not_found(env):
    assert norm(env, "rs1", numbering="rsid") is None
    assert set(env.api.hosts) == {DBSNP}


def test_merged_rsid_is_followed_and_recorded(env):
    env.api.seed_v717i()
    env.api.refsnp["111"] = p.refsnp(111, [], merged_into=["63750264"])
    env.api.refsnp["63750264"] = p.refsnp(63750264, [p.V717I_G])
    variant = norm(env, "rs111", numbering="rsid")
    assert variant.agreement == "agree"
    assert any("merged into rs63750264" in w for w in variant.warnings)


# =========================================================================== HGVS URL encoding


def test_encode_hgvs_escapes_every_reserved_character():
    assert encode_hgvs(p.V717I_C) == "NM_000484.4%3Ac.2149G%3EA"
    for raw in (">", "/", "?", "#", " ", "&", ":"):
        assert raw not in encode_hgvs(f"NM_1.1:c.1{raw}2")


def test_no_request_ever_carries_a_raw_greater_than(env):
    """Every outgoing URL (path and query) carries %3E, never `>` (contract 15.0)."""
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.V717I_G))  # exercises ClinGen, VV and Mutalyzer
    env.api.seed_v717i()
    env.api.vv[p.V717I_C] = p.vv_doc(p.ALT_G, p.ALT_C, vcf=("21", "25891785", "C", "T"))
    variant = norm(env, p.V717I_C)
    variant = variant.model_copy(update={"clinvar_variation_ids": []})  # force the esearch path (HGVS term)
    env.api.esearch[p.V717I_C] = [p.V717I_CLINVAR]
    clinvar_records(env.http, variant)
    vep_annotation(env.http, variant)
    raws = env.api.raw_urls()
    assert {CLINGEN, VV, MUTALYZER, EUTILS, ENSEMBL} <= set(env.api.hosts)
    for raw in raws:
        assert b">" not in raw, raw
    hgvs_carrying = [r for r in env.api.requests if ">" in str(r.url.path) or ">" in str(dict(r.url.params))]
    assert hgvs_carrying, "the test did not exercise any HGVS-carrying request"
    for request in hgvs_carrying:
        assert b"%3E" in request.url.raw_path, request.url.raw_path
    # The tie-break's chromosome-selector form is fully percent-encoded, parentheses and colon included.
    mutalyzer_paths = [r.url.raw_path for r in env.api.on(MUTALYZER)]
    assert mutalyzer_paths == [b"/api/normalize/NC_000021.9%28NM_000484.4%29%3Ac.2149G%3EA"], mutalyzer_paths
