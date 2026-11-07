"""Piece 5.9 (contract 17.3): a normalised variant mapped onto every Ensembl transcript of its gene and joined with
GTEx isoform usage (`transcripts.variant_isoforms`, tool `map_variant_to_isoforms`).

Attacked: normaliser disagree / unsupported / numbering mismatch / invalid / ambiguous / not found become results,
never exceptions; an allele placed in another gene is refused before VEP; every Ensembl transcript is listed (one
VEP does not report is "outside"); location classification and "hit" = exon or canonical splice site, never intron;
GTEx isoforms matched by stable id, unmatched ones reported; per-tissue hit / not_hit / unmatched fractions sum to 1
and are computed tier; "mainly uses" = the dominant isoform; wording "falls in", never "causes"/"pathogenic"; no
predictor score requested or echoed; the budget order (tissue join, MANE + GTEx rows in full, the rest one line
each, transcripts_hit complete, other_transcripts omitted flagged); a legacy protein name without UniProt access is
refused clearly; HTML from Ensembl is an error result.

The normaliser is replaced by a fake for the mapping tests (agent 7's normaliser has its own tests); the legacy-name
test runs the real one. Everything else is the real code over httpx.MockTransport. No network, no LLM.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from bioagents.llm.errors import LLMServerError
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.isoforms import isoform_usage
from bioagents.transcripts.models import Transcript
from bioagents.transcripts.tools import BANNED_WORDS
from bioagents.transcripts.variant_isoforms import (
    VEP_ALL_TRANSCRIPTS_OPTIONS,
    classify_location,
    isoform_hits,
    map_variant,
    vep_all_transcripts,
)
from bioagents.variants.models import (
    AmbiguousVariant,
    InvalidVariant,
    NormalisedVariant,
    NumberingMismatch,
    UnsupportedVariant,
)
from bioagents.variants.normalise import SERVICE_CLINGEN, SERVICE_VV
from tests.transcripts.helpers import FakeEnsembl, Router, json_response, t1
from tests.transcripts.piece59_helpers import (
    GENCODE,
    GENE,
    GENE_LOOKUP,
    GTEX_EXON,
    GTEX_REF,
    GTEX_TX,
    VEP,
    build_registry,
    csq,
    gtex_exon_page,
    gtex_exon_rows,
    gtex_ref,
    html_response,
    keys_anywhere,
    requests_to,
    transcript_medians,
    vep_payload,
)

MAP = "map_variant_to_isoforms"
HGVS_G = "NC_000001.11:g.1001C>T"
ARGS = {"variant": "NM_000001.1:c.902C>T", "hgnc_id": "HGNC:1111", "numbering": "hgvs", "dataset_id": "gtex_v10",
        "max_isoforms": 100}

# The gene's Ensembl transcripts (stable ids chosen clear of the standard MANE test rows 02-11).
A, B, C, D, E, F, G, H, I, J = (f"ENST000000000{n:02d}" for n in (1, 21, 22, 23, 24, 25, 26, 27, 28, 29))
VEP_ONLY = "ENST00000000099"  # VEP reports it for this gene, the gene lookup does not list it
# GTEx ids at the SAME version Ensembl serves now (A .3, B .2), so dominant_hit can be stated; X: no current transcript.
GTEX_A, GTEX_B, GTEX_X = "ENST00000000001.3", "ENST00000000021.2", "ENST00000000088.1"
# The same isoforms at an OLDER version (GTEx v10 is GENCODE v39): no hit is ever claimed across a version change.
GTEX_A_OLD, GTEX_B_OLD = "ENST00000000001.2", "ENST00000000021.1"


def gene_transcripts():
    """A (MANE, v3) plus nine others, as FakeEnsembl serves them in the gene lookup."""
    other = dict(is_canonical=0)
    return [
        t1(),
        t1(stable_id=B, version=2, coding=False, biotype="retained_intron", utr5="ACGTACGT", cds="", utr3="", **other),
        t1(stable_id=C, version=1, **other),
        t1(stable_id=D, version=1, coding=False, biotype="processed_transcript", utr5="ACGT", cds="", utr3="", **other),
        t1(stable_id=E, version=1, **other),
        t1(stable_id=F, version=1, **other),
        t1(stable_id=G, version=1, **other),
        t1(stable_id=H, version=1, **other),
        t1(stable_id=I, version=1, **other),
        t1(stable_id=J, version=1, **other),
    ]


def consequences() -> list[dict[str, Any]]:
    """What VEP reports at the variant: one row per overlapping transcript, one other gene, one VEP-only row.

    A's row also carries predictor fields (as VEP can return when plugins are on): they must never be echoed.
    """
    return [
        csq(A, ["missense_variant"], exon="5/9", hgvsc=f"{A}.3:c.902C>T", hgvsp="ENSP00000000001.1:p.Pro301Leu",
            cdna_start=918, cds_start=902, protein_start=301, mane_select="NM_000001.1", canonical=1,
            cadd_phred=27.3, am_pathogenicity=0.9876, spliceai={"DS_AG": 0.42}),
        csq(B, ["intron_variant", "non_coding_transcript_variant"], intron="4/8", biotype="retained_intron"),
        csq(C, ["3_prime_UTR_variant", "NMD_transcript_variant"], exon="9/12", hgvsc=f"{C}.1:c.*20C>T"),
        csq(D, ["non_coding_transcript_exon_variant"], exon="2/3", hgvsc=f"{D}.1:n.150C>T"),
        csq(E, ["splice_donor_variant"], intron="3/8", hgvsc=f"{E}.1:c.1000+1G>A"),
        csq(F, ["upstream_gene_variant"], distance=1200),
        csq(G, ["downstream_gene_variant"], distance=300),
        csq(I, ["5_prime_UTR_variant"], exon="1/9", hgvsc=f"{I}.1:c.-12C>T"),
        csq(J, ["synonymous_variant"], exon="5/9", hgvsc=f"{J}.1:c.903G>A", hgvsp="ENSP00000000029.1:p.Pro301%3D"),
        csq(VEP_ONLY, ["missense_variant"], exon="4/8", hgvsc=f"{VEP_ONLY}.1:c.700C>T", biotype="protein_coding"),
        csq("ENST00000000777", ["intron_variant"], gene_id="ENSG00000000777", gene_symbol="TST1-AS1", intron="1/2"),
    ]


# GTEx: Brain_Cortex mainly uses A (hit), Liver B (not hit), Lung X (no current transcript), Muscle nothing.
ISOFORM_TABLE = {
    "Brain_Cortex": {GTEX_A: 30.0, GTEX_B: 10.0, GTEX_X: 10.0},
    "Liver": {GTEX_A: 2.0, GTEX_B: 8.0, GTEX_X: 0.0},
    "Lung": {GTEX_A: 1.0, GTEX_B: 0.0, GTEX_X: 5.0},
    "Muscle_Skeletal": {GTEX_A: 0.0, GTEX_B: 0.0, GTEX_X: 0.0},
}
HITS = {A, C, D, E, I, J, VEP_ONLY}
_OLD = {GTEX_A: GTEX_A_OLD, GTEX_B: GTEX_B_OLD}
ISOFORM_TABLE_OLD = {tissue: {_OLD.get(t, t): v for t, v in row.items()} for tissue, row in ISOFORM_TABLE.items()}


def variant(**overrides: Any) -> NormalisedVariant:
    values: dict[str, Any] = dict(
        clingen_ca_id="CA000001", hgvs_g=HGVS_G, hgvs_c="NM_000001.1:c.902C>T", hgvs_p="NP_000001.1:p.(Pro301Leu)",
        transcript="NM_000001.1", gene_hgnc_id="HGNC:1111", rsids=[], gnomad_id="1-1001-C-T",
        clinvar_variation_ids=[], agreement="agree", services=[SERVICE_CLINGEN, SERVICE_VV], warnings=[],
    )
    values.update(overrides)
    return NormalisedVariant(**values)


class FakeNormaliser:
    """Stands in for agent 7's normaliser: returns a variant or raises, and records each call."""

    def __init__(self, result: Any = None, exc: Exception | None = None) -> None:
        self.result = result if result is not None or exc is not None else variant()
        self.exc = exc
        self.calls: list[tuple[Any, Any]] = []

    def __call__(self, http: Any, query: Any, *, structure_http: Any = None) -> Any:
        self.calls.append((query, structure_http))
        if self.exc is not None:
            raise self.exc
        return self.result


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-59-map")


@pytest.fixture
def variant_client(make_client):
    """A normaliser client whose router has no routes: any request from it fails the test."""
    client, router = make_client(Router({}))
    return client, router


def map_routes(*, vep: Any = None, gtex_tx: Any = None, ref: Any = None, exon: Any = None) -> dict[str, Any]:
    """The default GTEx `reference/exon` answer is GTEx's real answer for an id it does not list (`data: []`),
    so a version change is compared with nothing and stays withheld exactly as in 17.3 (contract 17.8)."""
    return {
        VEP: vep if vep is not None else json_response(vep_payload(consequences())),
        GTEX_REF: ref if ref is not None else gtex_ref(),
        GTEX_TX: gtex_tx if gtex_tx is not None else transcript_medians(ISOFORM_TABLE),
        GTEX_EXON: exon if exon is not None else gtex_exon_page([]),
    }


@pytest.fixture
def build(make_client, make_identity_client, background_dir, variant_client, monkeypatch):
    def _build(normaliser: FakeNormaliser | None = None, *, transcripts=None, routes=None, **kw):
        if normaliser is not None:
            monkeypatch.setattr(tools_module, "normalise_variant", normaliser)
        registry, router, hgnc_router = build_registry(
            make_client, make_identity_client, background_dir,
            transcripts=transcripts if transcripts is not None else gene_transcripts(),
            routes=routes if routes is not None else map_routes(), variant_http=variant_client[0], **kw,
        )
        return registry, router, hgnc_router

    return _build


def run_map(registry, ctx, **overrides):
    result = registry.execute(MAP, {**ARGS, **overrides}, ctx)
    assert result.ok is True, result.content
    assert list(result.data)[:2] == ["status", "message"], list(result.data)[:3]
    return result


# ------------------------------------------------------------------------------ classify_location (pure)


@pytest.mark.parametrize(
    "terms, exon, intron, location, hit",
    [
        (["missense_variant"], "5/9", None, "cds", True),
        (["synonymous_variant"], "5/9", None, "cds", True),
        (["stop_gained", "splice_region_variant"], "5/9", None, "cds", True),
        (["frameshift_variant"], "2/9", None, "cds", True),
        (["5_prime_UTR_variant"], "1/9", None, "utr5", True),
        (["3_prime_UTR_variant", "NMD_transcript_variant"], "9/9", None, "utr3", True),
        (["non_coding_transcript_exon_variant"], "2/3", None, "noncoding_exon", True),
        (["splice_region_variant"], "4/9", None, "exon", True),  # exonic, no more specific term
        (["splice_donor_variant"], None, "3/8", "splice_site", True),
        (["splice_acceptor_variant"], None, "3/8", "splice_site", True),
        (["splice_donor_variant", "intron_variant"], None, "3/8", "splice_site", True),
        (["intron_variant"], None, "4/8", "intron", False),
        (["intron_variant"], None, None, "intron", False),
        (["splice_region_variant", "intron_variant"], None, "4/8", "intron", False),  # near, not the +/-1-2 site
        (["splice_donor_5th_base_variant", "intron_variant"], None, "4/8", "intron", False),
        (["splice_polypyrimidine_tract_variant", "intron_variant"], None, "4/8", "intron", False),
        (["intron_variant", "non_coding_transcript_variant"], None, "2/2", "intron", False),
        (["upstream_gene_variant"], None, None, "upstream", False),
        (["downstream_gene_variant"], None, None, "downstream", False),
        (["regulatory_region_variant"], None, None, "other", False),
        ([], None, None, "other", False),
    ],
)
def test_location_classification_and_hit_is_exon_or_canonical_splice_site_only(terms, exon, intron, location, hit):
    assert classify_location(terms, exon, intron) == (location, hit)


# ------------------------------------------------------------------------------ isoform_hits / map_variant (pure)


def transcript(stable: str, version: int = 1, *, mane: bool = False, biotype: str = "protein_coding") -> Transcript:
    return Transcript(transcript_id=stable, version=version, biotype=biotype, is_mane_select=mane,
                      is_canonical=mane, refseq_match="NM_000001.1" if mane else None, length_nt=100,
                      cds_length_nt=60, protein_id=None)


def listed_transcripts() -> list[Transcript]:
    return [transcript(A, 3, mane=True), transcript(B, 2, biotype="retained_intron"), transcript(C),
            transcript(D, biotype="processed_transcript"), transcript(E), transcript(F), transcript(G),
            transcript(H), transcript(I), transcript(J)]


@pytest.fixture
def usage(make_client):
    client, _ = make_client(Router({GTEX_TX: transcript_medians(ISOFORM_TABLE)}))
    return isoform_usage(client, GENCODE, "gtex_v10")


@pytest.fixture
def usage_old(make_client):
    """GTEx usage where A and B were measured at an older version than Ensembl serves now."""
    client, _ = make_client(Router({GTEX_TX: transcript_medians(ISOFORM_TABLE_OLD)}))
    return isoform_usage(client, GENCODE, "gtex_v10")


def test_every_ensembl_transcript_is_listed_and_a_vep_silent_one_is_outside(usage):
    rows, other_genes, vep_only = isoform_hits({"transcript_consequences": consequences()}, listed_transcripts(),
                                               GENE, usage)
    by_id = {r.transcript_id.split(".")[0]: r for r in rows}
    assert set(by_id) == {A, B, C, D, E, F, G, H, I, J, VEP_ONLY}
    outside = by_id[H]
    assert (outside.location, outside.hit, outside.reported_by_vep) == ("outside", False, False)
    assert outside.consequence_terms == [] and outside.hgvsc is None
    assert other_genes == ["TST1-AS1"]
    assert vep_only == [VEP_ONLY]
    assert by_id[VEP_ONLY].reported_by_vep is True and by_id[VEP_ONLY].biotype == "protein_coding"


def test_rows_carry_location_hit_numbers_and_the_versioned_id_from_the_gene_lookup(usage):
    rows, _, _ = isoform_hits({"transcript_consequences": consequences()}, listed_transcripts(), GENE, usage)
    by_id = {r.transcript_id.split(".")[0]: r for r in rows}
    expected = {A: ("cds", True), B: ("intron", False), C: ("utr3", True), D: ("noncoding_exon", True),
                E: ("splice_site", True), F: ("upstream", False), G: ("downstream", False), H: ("outside", False),
                I: ("utr5", True), J: ("cds", True), VEP_ONLY: ("cds", True)}
    assert {k: (r.location, r.hit) for k, r in by_id.items()} == expected
    mane = by_id[A]
    assert mane.transcript_id == "ENST00000000001.3" and mane.is_mane_select is True
    assert (mane.exon, mane.cdna_position, mane.cds_position, mane.protein_position) == ("5/9", 918, 902, 301)
    assert mane.protein_change == "changed" and mane.hgvsp == "ENSP00000000001.1:p.Pro301Leu"
    assert by_id[J].protein_change == "unchanged" and by_id[J].hgvsp.endswith("p.Pro301=")  # %3D decoded
    assert by_id[C].protein_change == "none"
    assert by_id[B].intron == "4/8" and by_id[B].exon is None
    assert by_id[B].transcript_id == "ENST00000000021.2"  # lookup version, not anything VEP says
    assert by_id[VEP_ONLY].transcript_id == "ENST00000000099.1"  # from VEP's hgvsc when the lookup lacks it


def test_hits_come_first_with_mane_select_leading(usage):
    rows, _, _ = isoform_hits({"transcript_consequences": consequences()}, listed_transcripts(), GENE, usage)
    assert rows[0].transcript_id == "ENST00000000001.3"
    flags = [r.hit for r in rows]
    assert flags == sorted(flags, reverse=True)


def test_gtex_isoforms_are_matched_by_stable_id_across_versions(usage_old):
    rows, _, _ = isoform_hits({"transcript_consequences": consequences()}, listed_transcripts(), GENE, usage_old)
    by_id = {r.transcript_id.split(".")[0]: r for r in rows}
    assert by_id[A].gtex_transcript_id == GTEX_A_OLD  # .2 in GTEx, .3 in Ensembl: same stable id
    assert by_id[B].gtex_transcript_id == GTEX_B_OLD
    assert by_id[A].version_differs is True and by_id[B].version_differs is True  # flagged, not hidden
    assert all(by_id[k].gtex_transcript_id is None for k in (C, D, E, F, G, H, I, J, VEP_ONLY))
    assert all(by_id[k].version_differs is None for k in (C, D, E, F, G, H, I, J, VEP_ONLY))


def test_gtex_isoforms_at_the_current_version_are_matched_and_not_flagged(usage):
    rows, _, _ = isoform_hits({"transcript_consequences": consequences()}, listed_transcripts(), GENE, usage)
    by_id = {r.transcript_id.split(".")[0]: r for r in rows}
    assert by_id[A].gtex_transcript_id == GTEX_A and by_id[B].gtex_transcript_id == GTEX_B
    assert by_id[A].version_differs is False and by_id[B].version_differs is False


def test_the_gene_filter_accepts_a_versioned_or_lower_case_gene_id(usage):
    for gene in ("ENSG00000000001.5", "ensg00000000001"):
        rows, other, _ = isoform_hits({"transcript_consequences": consequences()}, listed_transcripts(), gene, usage)
        assert sum(r.hit for r in rows) == len(HITS) and other == ["TST1-AS1"]


def test_vep_rows_of_another_gene_never_become_rows_of_this_gene(usage):
    only_other = [csq(A, ["missense_variant"], exon="5/9", gene_id="ENSG00000000777", gene_symbol="OTHER")]
    rows, other, vep_only = isoform_hits({"transcript_consequences": only_other}, listed_transcripts(), GENE, usage)
    assert all(r.location == "outside" and not r.hit for r in rows)
    assert other == ["OTHER"] and vep_only == []


def test_per_tissue_fractions_split_hit_not_hit_unmatched_and_sum_to_one(usage):
    mapping = map_variant({"transcript_consequences": consequences(), "assembly_name": "GRCh38",
                           "most_severe_consequence": "missense_variant"}, listed_transcripts(), GENE, usage)
    tissues = {t.tissue: t for t in mapping.tissues}
    cortex, liver, lung, muscle = (tissues[k] for k in ("Brain_Cortex", "Liver", "Lung", "Muscle_Skeletal"))
    assert (cortex.hit_fraction, cortex.not_hit_fraction, cortex.unmatched_fraction) == (0.6, 0.2, 0.2)
    assert (liver.hit_fraction, liver.not_hit_fraction, liver.unmatched_fraction) == (0.2, 0.8, 0.0)
    assert (lung.hit_fraction, lung.not_hit_fraction, lung.unmatched_fraction) == (0.1667, 0.0, 0.8333)
    for use in (cortex, liver, lung):
        assert use.hit_fraction + use.not_hit_fraction + use.unmatched_fraction == pytest.approx(1.0, abs=1e-3)
    # every isoform 0 TPM: no fractions at all, never a fabricated 0 / 0 split
    assert muscle.hit_fraction is None and muscle.not_hit_fraction is None and muscle.unmatched_fraction is None
    # "mainly uses" = the dominant isoform (a GTEx fact), no threshold
    assert (cortex.dominant, cortex.dominant_hit) == (GTEX_A, True)
    assert (liver.dominant, liver.dominant_hit) == (GTEX_B, False)
    assert (lung.dominant, lung.dominant_hit) == (GTEX_X, None)  # unmatched: neither hit nor not hit
    assert (muscle.dominant, muscle.dominant_hit) == (None, None)
    assert cortex.brain is True and liver.brain is False
    assert mapping.gtex_unmatched_isoforms == [GTEX_X]
    assert mapping.vep_assembly == "GRCh38" and mapping.vep_most_severe == "missense_variant"
    # same versions: nothing is flagged and no note is written
    assert all(t.dominant_version_differs in (False, None) and t.note is None for t in mapping.tissues)


def test_across_a_version_change_the_fractions_stand_but_dominant_hit_is_not_stated(usage_old):
    mapping = map_variant({"transcript_consequences": consequences()}, listed_transcripts(), GENE, usage_old)
    tissues = {t.tissue: t for t in mapping.tissues}
    cortex, liver, lung, muscle = (tissues[k] for k in ("Brain_Cortex", "Liver", "Lung", "Muscle_Skeletal"))
    # the fraction sums are matched by stable id, so they are the same as with matching versions
    assert (cortex.hit_fraction, cortex.not_hit_fraction, cortex.unmatched_fraction) == (0.6, 0.2, 0.2)
    assert (liver.hit_fraction, liver.not_hit_fraction, liver.unmatched_fraction) == (0.2, 0.8, 0.0)
    # but no hit / not hit is claimed for a dominant isoform GTEx measured at another version
    for use, gtex_id, current in ((cortex, GTEX_A_OLD, "ENST00000000001.3"), (liver, GTEX_B_OLD, "ENST00000000021.2")):
        assert (use.dominant, use.dominant_hit, use.dominant_version_differs) == (gtex_id, None, True)
        assert use.note is not None and "versions differ" in use.note
        assert gtex_id in use.note and current in use.note
    assert (lung.dominant_hit, lung.dominant_version_differs, lung.note) == (None, None, None)  # unmatched, not a version
    assert (muscle.dominant_hit, muscle.dominant_version_differs, muscle.note) == (None, None, None)


@pytest.mark.parametrize("found", [None, False])
def test_without_gtex_usage_the_mapping_stands_with_no_tissues(usage, found):
    given = None if found is None else usage.model_copy(update={"found": False})
    mapping = map_variant({"transcript_consequences": consequences()}, listed_transcripts(), GENE, given)
    assert mapping.tissues == [] and mapping.gtex_unmatched_isoforms == []
    assert sum(r.hit for r in mapping.isoforms) == len(HITS)
    assert all(r.gtex_transcript_id is None for r in mapping.isoforms)


def test_malformed_vep_fields_are_ignored_not_trusted(usage):
    odd = [csq(A, ["missense_variant"], exon=5, intron=["x"], hgvsp=None, cds_start="902", protein_start=True)]
    rows, _, _ = isoform_hits({"transcript_consequences": [*odd, "not a dict"]}, listed_transcripts(), GENE, usage)
    mane = next(r for r in rows if r.transcript_id.startswith(A))
    # a non-string exon number is not an exon: without it the row is not called a hit
    assert mane.exon is None and mane.intron is None and mane.cds_position is None and mane.protein_position is None
    assert mane.hit is False and mane.location == "other"


# ------------------------------------------------------------------------------ vep_all_transcripts


def test_vep_is_asked_for_all_transcripts_with_no_filter_and_no_predictor_plugins(make_client):
    client, router = make_client(Router({VEP: json_response(vep_payload(consequences()))}))
    payload = vep_all_transcripts(client, HGVS_G)
    assert payload is not None and len(payload["transcript_consequences"]) == len(consequences())
    request = router.requests[0]
    assert dict(request.url.params) == {"hgvs": "1", "numbers": "1", "canonical": "1", "mane": "1"}
    assert VEP_ALL_TRANSCRIPTS_OPTIONS == {"hgvs": 1, "numbers": 1, "canonical": 1, "mane": 1}
    for forbidden in ("pick", "pick_allele", "per_gene", "most_severe", "summary", "flag_pick",
                      "AlphaMissense", "CADD", "SpliceAI", "dbNSFP"):
        assert forbidden.lower() not in str(request.url).lower()
    assert b"%3E" in request.url.raw_path  # ">" encoded in the path segment
    assert request.headers.get("accept") == "application/json"


@pytest.mark.parametrize("body", [[], {}, "text"])
def test_vep_with_nothing_to_say_returns_none(make_client, body):
    client, _ = make_client(Router({VEP: json_response(body)}))
    assert vep_all_transcripts(client, HGVS_G) is None


def test_vep_answers_of_the_wrong_shape_or_html_raise_value_error(make_client):
    client, _ = make_client(Router({VEP: json_response(["not an object"])}))
    with pytest.raises(ValueError, match="unexpected shape"):
        vep_all_transcripts(client, HGVS_G)
    html_client, _ = make_client(Router({VEP: html_response()}))
    with pytest.raises(ValueError, match="not valid JSON"):
        vep_all_transcripts(html_client, HGVS_G)
    with pytest.raises(ValueError, match="no GRCh38 genomic HGVS"):
        vep_all_transcripts(client, "")


# ------------------------------------------------------------------------------ the tool: refusals become results


def test_a_normaliser_disagreement_is_refused_with_both_readings_and_no_vep_call(build, ctx):
    split = variant(agreement="disagree", hgvs_g="", warnings=[
        "disagreement: ClinGen Allele Registry reads NC_000001.11:g.1001C>T; VariantValidator reads "
        "NC_000001.11:g.1002C>T"])
    registry, router, _ = build(FakeNormaliser(split))
    data = run_map(registry, ctx).data
    assert data["status"] == "refused" and data["refusal_kind"] == "disagree"
    assert "g.1001C>T" in data["message"] and "g.1002C>T" in data["message"]
    assert not requests_to(router, VEP) and not requests_to(router, "gtexportal.org")


@pytest.mark.parametrize(
    "exc, status",
    [
        (UnsupportedVariant("Repeat expansions are not supported by this agent in v1."), "unsupported"),
        (NumberingMismatch("Numbering check failed: P10636 has S where P301L expects P.",
                           candidate_frames=["P10636-8 position 301: P"]), "numbering_mismatch"),
        (InvalidVariant("Not a supported HGVS description."), "invalid"),
        (AmbiguousVariant("rs1 names 3 alleles on GRCh38"), "ambiguous"),
    ],
)
def test_normaliser_refusals_become_results_with_the_reason_first(build, ctx, exc, status):
    registry, router, _ = build(FakeNormaliser(exc=exc))
    result = run_map(registry, ctx)
    data = result.data
    assert data["status"] == status and data["refusal_kind"] == exc.status
    assert exc.message.split(":")[0] in data["message"]
    assert result.content.startswith(f'{{"status":"{status}","message":')
    if status == "numbering_mismatch":
        assert data["candidate_frames"] == ["P10636-8 position 301: P"]
    assert not requests_to(router, VEP)
    assert data["evidence_tier"] == "database" and data["commercial_use_ok"] is False
    assert data["provenance"]["parameters"]["vep_options"] == VEP_ALL_TRANSCRIPTS_OPTIONS


def test_a_variant_the_normaliser_cannot_resolve_is_not_found_without_judging_it(build, ctx):
    class NotFound(FakeNormaliser):
        def __call__(self, http, query, *, structure_http=None):
            self.calls.append((query, structure_http))
            return None

    registry, router, _ = build(NotFound())
    data = run_map(registry, ctx).data
    assert data["status"] == "not_found"
    assert "says nothing about the variant" in data["message"]
    assert not requests_to(router, VEP)


def test_a_normaliser_outage_is_an_error_result(build, ctx):
    registry, _, _ = build(FakeNormaliser(exc=LLMServerError("both normalisers are unavailable")))
    data = run_map(registry, ctx).data
    assert data["status"] == "error" and "Nothing can be concluded" in data["message"]


def test_an_allele_in_a_different_gene_is_refused_before_vep(build, ctx):
    registry, router, _ = build(FakeNormaliser(variant(gene_hgnc_id="HGNC:2222")))
    data = run_map(registry, ctx).data
    assert data["status"] == "refused"
    assert "HGNC:2222" in data["message"] and "HGNC:1111" in data["message"]
    assert data["variant"]["gene_hgnc_id"] == "HGNC:2222"
    assert not requests_to(router, VEP) and not requests_to(router, "gtexportal.org")


def test_the_normaliser_gets_the_gene_and_numbering_and_the_structure_client(build, ctx):
    fake = FakeNormaliser()
    sentinel = object()
    registry, _, _ = build(fake, structure_http=sentinel)
    run_map(registry, ctx, variant="  NM_000001.1:c.902C>T ")
    query, structure = fake.calls[0]
    assert (query.text, query.gene, query.numbering) == ("NM_000001.1:c.902C>T", "HGNC:1111", "hgvs")
    assert structure is sentinel


def test_a_legacy_name_without_uniprot_access_is_refused_clearly_by_the_real_normaliser(build, ctx, variant_client):
    registry, router, hgnc_router = build()  # real normalise_variant, no structure_http
    result = run_map(registry, ctx, variant="P301L", numbering="legacy_protein")
    data = result.data
    assert data["status"] == "invalid" and data["refusal_kind"] == "invalid"
    assert "Legacy protein names need UniProt access" in data["message"]
    assert "numbering check" in data["message"]
    assert variant_client[1].requests == []  # refused before any normaliser request
    assert not requests_to(router, VEP)
    assert "UniProt" in data["licence"]


def test_html_from_ensembl_vep_is_an_error_result_not_a_crash(build, ctx):
    registry, router, _ = build(FakeNormaliser(), routes=map_routes(vep=html_response()))
    result = run_map(registry, ctx)
    data = result.data
    assert data["status"] == "error"
    assert "not valid JSON" in data["message"] and "Nothing can be concluded" in data["message"]
    assert data["variant"]["hgvs_g"] == HGVS_G
    assert "isoforms" not in data and "tissue_usage" not in data


def test_html_from_the_ensembl_gene_lookup_is_an_error_result(build, ctx):
    routes = {GENE_LOOKUP: html_response(), **map_routes()}
    registry, _, _ = build(FakeNormaliser(), routes=routes)
    data = run_map(registry, ctx).data
    assert data["status"] == "error" and "Nothing can be concluded" in data["message"]


def test_vep_with_no_result_is_not_found_in_this_source(build, ctx):
    registry, _, _ = build(FakeNormaliser(), routes=map_routes(vep=json_response([])))
    data = run_map(registry, ctx).data
    assert data["status"] == "not_found" and "not found in this source" in data["message"].lower()


def test_a_vep_answer_on_another_assembly_is_refused(build, ctx):
    registry, _, _ = build(FakeNormaliser(),
                           routes=map_routes(vep=json_response(vep_payload(consequences(), assembly="GRCh37"))))
    data = run_map(registry, ctx).data
    assert data["status"] == "refused" and "GRCh37" in data["message"]


# ------------------------------------------------------------------------------ the tool: the mapping


def test_the_mapping_lists_every_transcript_with_full_rows_for_mane_and_gtex_ones(build, ctx):
    registry, router, _ = build(FakeNormaliser())
    data = run_map(registry, ctx).data
    assert data["status"] == "ok"
    assert data["hgvs_g"] == HGVS_G and data["variant"]["agreement"] == "agree"
    assert data["n_transcripts"] == 11 and data["n_hit"] == len(HITS) and data["n_protein_changed"] == 1
    assert {t.split(".")[0] for t in data["transcripts_hit"]} == HITS
    # MANE Select and every GTEx-listed transcript get a full row, MANE first
    rows = data["isoforms"]
    assert [r["transcript_id"] for r in rows] == ["ENST00000000001.3", "ENST00000000021.2"]
    # protein_length_aa (contract 17.8 piece 5.12): Ensembl's translation length (T1 is MAKEL, 5 aa), stated as
    # null for a non-coding transcript rather than left out
    assert rows[0] == {"transcript_id": "ENST00000000001.3", "hit": True, "location": "cds",
                       "biotype": "protein_coding", "mane_select": True, "protein_length_aa": 5,
                       "consequence_terms": ["missense_variant"],
                       "exon": "5/9", "hgvsc": "c.902C>T", "hgvsp": "p.Pro301Leu", "gtex_transcript_id": GTEX_A}
    assert rows[1] == {"transcript_id": "ENST00000000021.2", "hit": False, "location": "intron",
                       "biotype": "retained_intron", "protein_length_aa": None, "intron": "4/8",
                       "gtex_transcript_id": GTEX_B}
    assert data["gtex_exon_models"]["status"] == "not_needed"  # no version differs: GTEx's exons never fetched
    assert not requests_to(router, GTEX_EXON)
    # every other transcript is one line; VEP-silent ones say "outside"
    # (piece 5.12: a coding line also states Ensembl's protein length; a non-coding or VEP-only one does not)
    lines = data["other_transcripts"]
    assert "ENST00000000027.1 outside protein_coding 5 aa" in lines
    assert "ENST00000000025.1 upstream protein_coding 5 aa" in lines
    assert "ENST00000000026.1 downstream protein_coding 5 aa" in lines
    assert "ENST00000000029.1 cds protein_coding 5 aa exon 5/9 c.903G>A p.Pro301=" in lines
    assert "ENST00000000024.1 splice_site protein_coding 5 aa c.1000+1G>A" in lines
    assert "ENST00000000022.1 utr3 protein_coding 5 aa exon 9/12 c.*20C>T" in lines
    assert "ENST00000000023.1 noncoding_exon processed_transcript exon 2/3 n.150C>T" in lines
    assert "ENST00000000099.1 cds protein_coding exon 4/8 c.700C>T" in lines  # not in the lookup: no length
    listed = {r["transcript_id"].split(".")[0] for r in rows} | {line.split(".")[0] for line in lines}
    assert listed == {A, B, C, D, E, F, G, H, I, J, VEP_ONLY}
    assert data["other_genes_at_position"] == ["TST1-AS1"] and data["vep_only_transcripts"] == [VEP_ONLY]
    assert data["vep_most_severe"] == "missense_variant"
    assert "Ensembl release 116" in data["gene_model_version"]


def test_the_tissue_join_reports_hit_fractions_as_computed_and_dominant_isoforms_as_gtex_facts(build, ctx):
    registry, _, _ = build(FakeNormaliser())
    data = run_map(registry, ctx).data
    usage = {t["tissue"]: t for t in data["tissue_usage"]}
    assert [t["tissue"] for t in data["tissue_usage"]] == ["Brain_Cortex", "Liver", "Lung", "Muscle_Skeletal"]
    assert usage["Brain_Cortex"] == {"tissue": "Brain_Cortex", "dominant": GTEX_A, "dominant_hit": True,
                                     "dominant_fraction": 0.6, "hit_fraction": 0.6, "not_hit_fraction": 0.2,
                                     "total_median_tpm": 50.0, "unmatched_fraction": 0.2}
    assert "unmatched_fraction" not in usage["Liver"]  # a zero share is dropped
    for row in data["tissue_usage"]:
        if row["hit_fraction"] is not None:
            total = row["hit_fraction"] + row["not_hit_fraction"] + row.get("unmatched_fraction", 0.0)
            assert total == pytest.approx(1.0, abs=1e-3), row
    assert usage["Muscle_Skeletal"]["hit_fraction"] is None and usage["Muscle_Skeletal"]["dominant"] is None
    summary = data["tissue_summary"]
    assert (summary["n_tissues_dominant_hit"], summary["n_tissues_dominant_not_hit"],
            summary["n_tissues_dominant_unmatched"], summary["n_tissues_no_dominant"]) == (1, 1, 1, 1)
    assert summary["tissues_dominant_hit"] == ["Brain_Cortex"] and summary["tissues_dominant_not_hit"] == ["Liver"]
    tiers = data["field_tiers"]
    for key in ("hit_fraction", "not_hit_fraction", "unmatched_fraction"):
        assert tiers[f"tissue_usage.{key}"] == "computational_prediction"
    assert tiers["tissue_usage.dominant"] == tiers["tissue_usage.dominant_fraction"] == "database"
    assert tiers["isoforms"] == "database"
    assert data["gtex"]["unmatched_isoforms"] == [GTEX_X] and data["gtex"]["n_unmatched_isoforms"] == 1
    assert data["gtex"]["status"] == "ok" and "healthy post-mortem" in data["gtex"]["donors"]
    assert "mainly uses" in data["tissue_usage_note"] and "dominant" in data["tissue_usage_note"]
    assert "1 of 4 tissues" in data["message"]
    # same versions: no version flag, count, note or sentence
    assert all("dominant_version_differs" not in row for row in data["tissue_usage"])
    assert summary["n_tissues_dominant_version_differs"] == 0 and data["tissue_version_note"] is None
    assert "versions differ" not in data["message"]


def _located_gene_lookup(transcripts: list[Any]) -> Any:
    """FakeEnsembl's gene lookup plus a chromosome and strand, so the current exon models can be read (17.8)."""
    fake = FakeEnsembl(*transcripts)

    def lookup(request: Any) -> Any:
        body = json.loads(fake.lookup(request).content)
        if body.get("object_type") == "Gene":
            body.update(seq_region_name="1", strand=1)
        return json_response(body)

    return lookup


def test_the_tissue_join_states_no_dominant_hit_across_a_version_change(build, ctx):
    # Contract 17.8 amendment: a hit is stated across a version change only when the two exon models agree AT THE
    # VARIANT. Here they do not. The variant (chr1:1010) lies in A's current exon 1001-1044; GTEx's A.2 has
    # 1001-1045 (one base off at the variant's own exon). It lies outside B's current exon 1001-1008 but inside
    # GTEx's B.1 exon 1001-1020. Both stay withheld.
    vep = vep_payload(consequences())
    vep[0].update(seq_region_name="1", start=1010, end=1010)
    exons = gtex_exon_page(gtex_exon_rows({GTEX_A_OLD: [(1001, 1045)], GTEX_B_OLD: [(1001, 1020)]},
                                          chromosome="chr1", strand="+"))
    routes = {GENE_LOOKUP: _located_gene_lookup(gene_transcripts()),
              **map_routes(vep=json_response(vep), gtex_tx=transcript_medians(ISOFORM_TABLE_OLD), exon=exons)}
    registry, router, _ = build(FakeNormaliser(), routes=routes)
    data = run_map(registry, ctx).data
    block = data["gtex_exon_models"]
    assert block["status"] == "ok" and len(requests_to(router, GTEX_EXON)) == 1
    assert "2 of 2 version-changed isoforms compared" in block["message"]
    assert "0 identical, 2 different" in block["message"]
    assert "At the variant, 0 of the 2 that differ agree" in block["message"]
    assert "at the variant" in data["tissue_version_note"]
    usage = {t["tissue"]: t for t in data["tissue_usage"]}
    assert usage["Brain_Cortex"] == {"tissue": "Brain_Cortex", "dominant": GTEX_A_OLD, "dominant_hit": None,
                                     "dominant_fraction": 0.6, "hit_fraction": 0.6, "not_hit_fraction": 0.2,
                                     "total_median_tpm": 50.0, "unmatched_fraction": 0.2,
                                     "dominant_version_differs": True}
    assert usage["Liver"]["dominant_hit"] is None and usage["Liver"]["dominant_version_differs"] is True
    assert "dominant_version_differs" not in usage["Lung"] and "dominant_version_differs" not in usage["Muscle_Skeletal"]
    summary = data["tissue_summary"]
    assert (summary["n_tissues_dominant_hit"], summary["n_tissues_dominant_not_hit"],
            summary["n_tissues_dominant_unmatched"], summary["n_tissues_no_dominant"],
            summary["n_tissues_dominant_version_differs"]) == (0, 0, 3, 1, 2)
    assert summary["tissues_dominant_version_differs"] == ["Brain_Cortex", "Liver"]
    assert set(summary["tissues_dominant_version_differs"]) <= set(summary["tissues_dominant_unmatched"])
    note = data["tissue_version_note"]
    assert "2 tissues" in note and GTEX_A_OLD in note and GTEX_B_OLD in note and "dominant_hit is null" in note
    assert "0 of 4 tissues" in data["message"] and "For 2 tissues the versions differ" in data["message"]
    rows = {r["transcript_id"]: r for r in data["isoforms"]}
    assert rows["ENST00000000001.3"]["gtex_transcript_id"] == GTEX_A_OLD
    assert rows["ENST00000000001.3"]["version_differs"] is True
    assert rows["ENST00000000021.2"]["version_differs"] is True
    for row in rows.values():  # neither agreement flag is shown when the models disagree at the variant
        assert "exon_model_identical" not in row and "variant_exon_identical" not in row


def test_wording_is_falls_in_never_causes_and_no_predictor_score_is_requested_or_echoed(build, ctx):
    registry, router, _ = build(FakeNormaliser())
    result = run_map(registry, ctx)
    data = result.data
    assert "falls in" in data["message"] and "falls in" in data["note"] and "is predicted to change" in data["note"]
    assert BANNED_WORDS.search(result.content) is None
    for word in ("causes", "caused by", "pathogenic", "deleterious", "disease-causing", "loss of function"):
        assert word not in result.content.lower()
    keys = keys_anywhere(data)
    assert not {k for k in keys if any(s in k for s in ("cadd", "alphamissense", "am_", "spliceai", "sift",
                                                         "polyphen", "revel"))}
    for value in ("27.3", "0.9876", "0.42"):
        assert value not in result.content
    vep = requests_to(router, VEP)
    assert len(vep) == 1 and dict(vep[0].url.params) == {"hgvs": "1", "numbers": "1", "canonical": "1", "mane": "1"}


def test_licence_combines_the_normalisers_ensembl_and_gtex_and_is_not_commercial(build, ctx):
    registry, _, _ = build(FakeNormaliser())
    data = run_map(registry, ctx).data
    for source in ("ClinGen", "VariantValidator", "Ensembl", "VEP", "GTEx"):
        assert source in data["licence"], source
    assert "Mutalyzer" not in data["licence"]  # only the services that were used
    assert data["commercial_use_ok"] is False
    prov = data["provenance"]["parameters"]
    assert prov["vep_options"] == VEP_ALL_TRANSCRIPTS_OPTIONS and prov["gencode_id"] == GENCODE


def test_a_gtex_failure_leaves_the_isoform_mapping_standing(build, ctx):
    registry, _, _ = build(FakeNormaliser(), routes=map_routes(gtex_tx=html_response()))
    data = run_map(registry, ctx).data
    assert data["status"] == "ok" and data["n_hit"] == len(HITS)
    assert data["gtex"]["status"] == "error" and data["tissue_usage"] == [] and data["tissue_summary"] == {}
    assert "dominant isoform" not in data["message"]


def test_a_gene_gtex_does_not_list_still_gets_its_isoform_mapping(build, ctx):
    registry, _, _ = build(FakeNormaliser(), routes=map_routes(ref=gtex_ref(None)))
    data = run_map(registry, ctx).data
    assert data["status"] == "ok" and data["gtex"]["status"] == "not_found"
    assert data["tissue_usage"] == [] and data["n_transcripts"] == 11
    assert data["isoforms"][0]["transcript_id"] == "ENST00000000001.3"


def test_max_isoforms_caps_rows_but_transcripts_hit_stays_complete(build, ctx):
    registry, _, _ = build(FakeNormaliser())
    data = run_map(registry, ctx, max_isoforms=3).data
    assert [r["transcript_id"] for r in data["isoforms"]] == ["ENST00000000001.3", "ENST00000000021.2"]
    assert len(data["other_transcripts"]) == 1 and data["other_transcripts"][0].startswith("ENST00000000022.1 utr3")
    assert data["isoforms_beyond_max_isoforms"] == 11 - 3
    assert {t.split(".")[0] for t in data["transcripts_hit"]} == HITS  # never cut by max_isoforms
    assert data["n_hit"] == len(HITS)


def test_the_budget_order_keeps_the_tissue_join_and_mane_and_flags_omitted_lines(build, ctx):
    many = [t1(stable_id=f"ENST{100 + i:011d}", version=1, is_canonical=0) for i in range(150)]
    gtex_listed = [f"ENST{100 + i:011d}.1" for i in range(40)]
    tissues = [f"Brain_Region_Number_{i:02d}" if i < 13 else f"Peripheral_Tissue_Number_{i:02d}" for i in range(54)]
    table = {tissue: {GTEX_A: 50.0 + i, **{g: 1.0 + (k % 7) for k, g in enumerate(gtex_listed)}}
             for i, tissue in enumerate(tissues)}
    vep_rows = [csq(A, ["missense_variant"], exon="5/9", hgvsc=f"{A}.3:c.902C>T", hgvsp="ENSP1.1:p.Pro301Leu")]
    for i in range(150):
        stable = f"ENST{100 + i:011d}"
        vep_rows.append(csq(stable, ["missense_variant"], exon="5/9", hgvsc=f"{stable}.1:c.{900 + i}C>T",
                            hgvsp=f"ENSP{100 + i:011d}.1:p.Pro{300 + i}Leu") if i % 3 == 0
                        else csq(stable, ["intron_variant"], intron="4/8"))
    routes = map_routes(vep=json_response(vep_payload(vep_rows)), gtex_tx=transcript_medians(table))
    registry, _, _ = build(FakeNormaliser(), transcripts=[t1(), *many], routes=routes)
    result = run_map(registry, ctx, max_isoforms=200)
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    data = json.loads(result.content)
    assert list(data)[:2] == ["status", "message"] and data["status"] == "ok"
    for key in ("evidence_tier", "licence", "commercial_use_ok", "provenance", "field_tiers", "hit_definition"):
        assert key in data
    # 1. the tissue join, complete
    assert len(data["tissue_usage"]) == 54 and "tissue_usage_truncated" not in data
    # 2. MANE Select's full row first
    assert data["isoforms"][0]["transcript_id"] == "ENST00000000001.3" and data["isoforms"][0]["mane_select"]
    # 3. transcripts_hit complete even though rows are omitted
    assert data["n_hit"] == 51 and len(data["transcripts_hit"]) == 51
    # 4. the one-line rows that did not fit are flagged and counted, never silently dropped
    assert data.get("other_transcripts_truncated") is True
    assert data["other_transcripts_omitted"] > 0
    shown_rows = len(data["isoforms"]) + data.get("isoforms_omitted", 0)
    assert shown_rows == 41  # MANE + the 40 GTEx-listed transcripts
    assert len(data["other_transcripts"]) + data["other_transcripts_omitted"] == 151 - 41


def test_every_internal_step_is_logged_with_inputs_and_duration(build, ctx):
    sink = MemorySink()
    registry, _, _ = build(FakeNormaliser(), logger_factory=lambda run_id: StepLogger(run_id, [sink]))
    run_map(registry, ctx)
    by_name = {r.name: r for r in sink.records}
    for step in ("normalise_variant", "vep_all_transcripts", "ensembl_lookup_gene", "gtex_gencode_id",
                 "gtex_isoform_usage"):
        assert step in by_name, list(by_name)
    assert by_name["vep_all_transcripts"].inputs == {"hgvs_g": HGVS_G}
    assert by_name["normalise_variant"].inputs == {"variant": ARGS["variant"], "numbering": "hgvs"}
    assert all(r.run_id == "run-59-map" and r.duration_ms >= 0 for r in sink.records)


# ------------------------------------------------------------------------------ rule 4


@pytest.mark.parametrize(
    "overrides",
    [
        {"variant": ""},
        {"variant": "   "},
        {"variant": "x" * 201},
        {"variant": "https://rest.ensembl.org/vep/human/hgvs/NC_000001.11:g.1001C>T"},
        {"variant": "file:/etc/passwd"},
        {"variant": "NM_000001.1:c.902C>T//evil"},
        {"variant": "<script>alert(1)</script>"},
        {"variant": "NM_000001.1:c.902C>T\n"},
        {"variant": "P301L", "numbering": "rsid"},  # rsid numbering needs an rs id
        {"numbering": "protein"},
        {"hgnc_id": "TST1"},
        {"hgnc_id": "ENSG00000000001"},
        {"dataset_id": "gtex_v9"},
        {"max_isoforms": 0},
        {"max_isoforms": 201},
        {"max_isoforms": "100"},
        {"max_isoforms": 100.0},
        {"max_isoforms": True},
        {"vep_options": {"pick": 1}},
        {"plugins": ["CADD"]},
    ],
)
def test_bad_map_arguments_are_rejected_before_the_tool_runs(build, ctx, overrides):
    def must_not_run(*a, **k):
        raise AssertionError("the tool body ran")

    registry, router, hgnc_router = build(must_not_run)  # type: ignore[arg-type]
    result = registry.execute(MAP, {**ARGS, **overrides}, ctx)
    assert result.ok is False and result.error_kind == "invalid_arguments", result.content
    assert router.requests == [] and hgnc_router.requests == []


@pytest.mark.parametrize("missing", ["variant", "hgnc_id", "numbering", "dataset_id", "max_isoforms"])
def test_every_map_argument_is_required(build, ctx, missing):
    registry, router, _ = build(FakeNormaliser())
    arguments = {k: v for k, v in ARGS.items() if k != missing}
    result = registry.execute(MAP, arguments, ctx)
    assert result.ok is False and result.error_kind == "invalid_arguments"
    assert router.requests == []
