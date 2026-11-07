"""Piece 5.12 (contract 17.8 item 1 as amended by the coordinator on 2026-11-06, and item 2): agent 8 compares
GTEx's own exon model of the version it measured with Ensembl's current one, and states protein length per isoform.

The rule under attack (17.8 amendment): across a version change, an in-exon hit is stated only when the variant lies
inside an exon of the current model AND GTEx's model has an exon with the same chromosome, strand, start and end; a
"not in this transcript" is stated only when the variant lies outside every exon of BOTH models with no VEP hit.
Anything else is withheld. Coding consequences come only from the current model. Every failure of the GTEx exon
fetch withholds with a status block saying why and never crashes; an unexpected exception type is not swallowed.

The world is APP-shaped (verified live facts from the brief): minus strand, "chr21" / "-" in GTEx vs "21" / -1 in
Ensembl, version-changed transcripts that differ only at the 5'-most exon's end, and a variant in a far exon.
Everything runs through the real code over httpx.MockTransport; the normaliser is a fake. No network, no LLM.
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest

from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.isoforms import IsoformUsage, TissueIsoforms
from bioagents.transcripts.models import Transcript
from bioagents.transcripts.variant_isoforms import (
    EXON_MAX_PAGES,
    ExonModel,
    describe_exon_difference,
    ensembl_exon_models,
    exon_models_identical,
    gtex_exon_models,
    map_variant,
    variant_exon_matches,
    variant_span,
)
from tests.transcripts.helpers import Router, json_response, tst1_hgnc
from tests.transcripts.piece59_helpers import (
    GENCODE,
    GENE,
    GENE_LOOKUP,
    GTEX_EXON,
    GTEX_GENE,
    GTEX_REF,
    GTEX_TX,
    VEP,
    build_registry,
    csq,
    gene_medians,
    gtex_exon_page,
    gtex_exon_rows,
    gtex_ref,
    html_response,
    requests_to,
    transcript_medians,
)
from tests.transcripts.test_variant_isoforms import FakeNormaliser

MAP = "map_variant_to_isoforms"
MAP_ARGS = {"variant": "NM_000001.1:c.902C>T", "hgnc_id": "HGNC:1111", "numbering": "hgvs", "dataset_id": "gtex_v10",
            "max_isoforms": 100}

# Current Ensembl exons (minus strand, so EX1 at the highest coordinates is exon 1, the 5'-most one).
EX1, EX2, EX3 = (9000, 9100), (5000, 5200), (1000, 1300)
EXONS = [EX1, EX2, EX3]
# GTEx v39's model of the older versions: exon 1 ends 50 bp later (the live APP pattern), the rest identical.
GTEX_EXONS = [(9000, 9150), EX2, EX3]
POS = 5100  # the variant, inside EX2 (a far exon, like V717I in APP exon 17)

A, B, C, N = "ENST00000000001", "ENST00000000021", "ENST00000000022", "ENST00000000023"
A_NOW, B_NOW, C_NOW, N_NOW = f"{A}.3", f"{B}.2", f"{C}.4", f"{N}.1"  # A.3 is MANE Select in the standard MANE set
A_OLD, B_OLD, C_OLD = f"{A}.2", f"{B}.1", f"{C}.3"  # what GTEx v10 (GENCODE v39) measured
LENGTHS = {A: 770, B: 751, C: 695}  # deliberately the APP isoform lengths: no code may turn them into names

M_NOW = ExonModel(chromosome="21", strand=-1, exons=tuple(sorted(EXONS)))
M_GTEX = ExonModel(chromosome="21", strand=-1, exons=tuple(sorted(GTEX_EXONS)))
AT = ("21", POS, POS)


def model(*exons: tuple[int, int], chromosome: str = "21", strand: int = -1) -> ExonModel:
    return ExonModel(chromosome=chromosome, strand=strand, exons=tuple(sorted(exons)))


# ------------------------------------------------------------------------------ variant_exon_matches (pure)


def test_an_identical_variant_exon_with_another_exon_differing_matches_and_the_difference_is_named():
    assert M_NOW != M_GTEX  # the full models differ ...
    assert variant_exon_matches(M_NOW, M_GTEX, AT, True) is True  # ... but not at the variant
    # exon 1 is the 5'-most exon: on the minus strand that is the HIGHEST coordinates (the APP case)
    assert describe_exon_difference(M_NOW, M_GTEX, ("GTEx v39", "Ensembl 116")) == \
        "exon 1 end 9150 (GTEx v39) vs 9100 (Ensembl 116)"


@pytest.mark.parametrize("gtex_ex2", [(4999, 5200), (5001, 5200), (5000, 5199), (5000, 5201)],
                         ids=["start-1", "start+1", "end-1", "end+1"])
def test_the_variant_exon_off_by_one_at_either_boundary_is_withheld(gtex_ex2):
    gtex = model(EX1, gtex_ex2, EX3)
    assert gtex_ex2[0] <= POS <= gtex_ex2[1]  # GTEx's exon still contains the variant: containment is not enough
    assert variant_exon_matches(M_NOW, gtex, AT, True) is False


@pytest.mark.parametrize("vep_hit", [False, True])
def test_a_variant_in_an_exon_only_the_gtex_model_has_is_withheld(vep_hit):
    current = model(EX1, EX3)  # Ensembl now has no exon at the variant
    assert variant_exon_matches(current, M_GTEX, AT, vep_hit) is False


@pytest.mark.parametrize("span", [("21", 5190, 5210), ("21", 4990, 5010), ("21", 4990, 5210)],
                         ids=["over-end", "over-start", "over-both"])
def test_an_indel_partly_overlapping_an_exon_edge_is_withheld(span):
    gtex = model((9000, 9150), EX2, EX3)  # EX2 identical in both: partial overlap must still not be stated
    for vep_hit in (True, False):
        assert variant_exon_matches(M_NOW, gtex, span, vep_hit) is False


def test_outside_every_exon_of_both_models_with_no_vep_hit_is_a_stated_not_hit():
    assert variant_exon_matches(M_NOW, M_GTEX, ("21", 7000, 7000), False) is True
    # an insertion's two flanking bases between exons count the same way
    assert variant_exon_matches(M_NOW, M_GTEX, ("21", 7000, 7001), False) is True


def test_outside_the_current_model_but_inside_a_gtex_exon_is_withheld():
    gtex = model(EX1, (6900, 7100), EX2, EX3)
    assert variant_exon_matches(M_NOW, gtex, ("21", 7000, 7000), False) is False


@pytest.mark.parametrize("pos", [5201, 5202, 4999, 4998])
def test_a_splice_site_hit_outside_every_exon_is_withheld(pos):
    # VEP calls a canonical splice site a hit, but the variant is in no exon: the amendment's (a) needs an exon,
    # and (b) needs no hit, so neither can state it
    assert variant_exon_matches(M_NOW, M_GTEX, ("21", pos, pos), True) is False


def test_vep_saying_no_hit_inside_an_identical_exon_is_not_stated_as_a_hit():
    assert variant_exon_matches(M_NOW, M_GTEX, AT, False) is False


@pytest.mark.parametrize("gtex, span", [
    (model(*GTEX_EXONS, strand=1), AT),             # GTEx model on the other strand
    (model(*GTEX_EXONS, chromosome="22"), AT),      # GTEx model on another chromosome
    (M_GTEX, ("22", POS, POS)),                     # the variant on another chromosome
])
def test_a_different_strand_or_chromosome_is_withheld(gtex, span):
    assert variant_exon_matches(M_NOW, gtex, span, True) is False
    # "outside every exon of both" is never stated across a strand/chromosome disagreement either
    assert variant_exon_matches(M_NOW, gtex, (span[0], 7000, 7000), False) is False


def test_a_strand_difference_is_described_as_such_never_as_exon_numbers():
    assert describe_exon_difference(M_NOW, model(*GTEX_EXONS, strand=1)) == \
        "chromosome or strand differs (GTEx vs Ensembl now)"


@pytest.mark.parametrize("current, gtex, span", [(None, M_GTEX, AT), (M_NOW, None, AT), (M_NOW, M_GTEX, None)])
def test_a_missing_model_or_position_is_not_compared(current, gtex, span):
    assert variant_exon_matches(current, gtex, span, True) is None


def test_describe_counts_exons_and_caps_the_list_on_the_plus_strand():
    now = model((100, 200), (300, 400), (500, 600), strand=1)
    assert describe_exon_difference(now, model((100, 200), (300, 400), strand=1)) == \
        "2 exons (GTEx) vs 3 (Ensembl now)"
    shifted = model((101, 201), (301, 400), (500, 600), strand=1)  # plus strand: exon 1 is the LOWEST coordinates
    assert describe_exon_difference(now, shifted) == \
        "exon 1 start 101 (GTEx) vs 100 (Ensembl now); exon 1 end 201 (GTEx) vs 200 (Ensembl now); and 1 more"


# ------------------------------------------------------------------------------ variant_span (pure)


@pytest.mark.parametrize("vep, expected", [
    ({"seq_region_name": "chr21", "start": POS, "end": POS}, ("21", POS, POS)),
    ({"seq_region_name": "21", "start": 5101, "end": 5100}, ("21", 5100, 5101)),  # insertion: start = end + 1
    ({"seq_region_name": "21", "start": "5100", "end": 5100}, None),
    ({"seq_region_name": "21", "start": True, "end": 5100}, None),
    ({"seq_region_name": "", "start": POS, "end": POS}, None),
    ({"start": POS, "end": POS}, None),
    ({}, None),
])
def test_variant_span_normalises_chr_and_refuses_unusable_positions(vep, expected):
    assert variant_span(vep) == expected


# ------------------------------------------------------------------------------ gtex_exon_models / ensembl_exon_models


def tx_record(stable: str, version: int, exons: list[tuple[int, int]] = EXONS, *, length_aa: int | None = None,
              biotype: str = "protein_coding", chromosome: Any = "21", strand: Any = -1,
              exon_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """One transcript of an Ensembl `lookup/id/{ENSG}?expand=1` answer, with exons and (if coding) a Translation."""
    out: dict[str, Any] = {
        "object_type": "Transcript", "id": stable, "version": version, "biotype": biotype, "is_canonical": 0,
        "length": sum(e - s + 1 for s, e in exons), "Parent": GENE, "seq_region_name": chromosome, "strand": strand,
        "Exon": [{"object_type": "Exon", "start": s, "end": e, "seq_region_name": chromosome, "strand": strand,
                  **(exon_extra or {})} for s, e in exons],
    }
    if length_aa is not None:
        low = min(s for s, _ in exons)
        out["Translation"] = {"id": "ENSP" + stable[4:], "version": 1, "start": low, "end": low + 3 * length_aa + 2,
                              "length": length_aa}
    return out


def gene_record(*transcripts: dict[str, Any]) -> dict[str, Any]:
    return {"object_type": "Gene", "id": GENE, "version": 5, "seq_region_name": "21", "strand": -1,
            "Transcript": list(transcripts)}


def standard_records() -> list[dict[str, Any]]:
    return [tx_record(A, 3, length_aa=LENGTHS[A]), tx_record(B, 2, length_aa=LENGTHS[B]),
            tx_record(C, 4, length_aa=LENGTHS[C]), tx_record(N, 1, biotype="retained_intron")]


def test_chr21_minus_from_gtex_equals_21_and_minus_1_from_ensembl(make_client):
    client, _ = make_client(Router({GTEX_EXON: gtex_exon_page(gtex_exon_rows({A_OLD: EXONS}))}))
    gtex = gtex_exon_models(client, GENCODE, "gtex_v10")
    current = ensembl_exon_models(gene_record(tx_record(A, 3)))
    assert gtex[A_OLD] == current[A_NOW] == M_NOW
    assert exon_models_identical(A_NOW, A_OLD, current, gtex) is True
    plus, _ = make_client(Router({GTEX_EXON: gtex_exon_page(gtex_exon_rows({A_OLD: EXONS}, chromosome="Chr21",
                                                                           strand="+"))}))
    assert gtex_exon_models(plus, GENCODE, "gtex_v10")[A_OLD] == model(*EXONS, strand=1)


def test_the_exon_request_carries_the_versioned_gene_the_dataset_gencode_and_the_build(make_client):
    client, router = make_client(Router({GTEX_EXON: gtex_exon_page([])}))
    assert gtex_exon_models(client, GENCODE, "gtex_v10") == {}
    assert router.params == [{"gencodeId": GENCODE, "gencodeVersion": "v39", "genomeBuild": "GRCh38/hg38",
                              "itemsPerPage": "1000", "page": "0"}]
    v8, v8_router = make_client(Router({GTEX_EXON: gtex_exon_page([])}))
    gtex_exon_models(v8, GENCODE, "gtex_v8")
    assert v8_router.params[0]["gencodeVersion"] == "v26"


@pytest.mark.parametrize("gencode_id", ["ENSG00000000001", "ENST00000000001.2", "", "TST1.5"])
def test_an_unversioned_or_non_gene_id_is_refused_before_any_request(make_client, gencode_id):
    client, router = make_client(Router({GTEX_EXON: gtex_exon_page([])}))
    with pytest.raises(ValueError, match="versioned GENCODE id"):
        gtex_exon_models(client, gencode_id, "gtex_v10")
    assert router.requests == []


def test_an_unknown_dataset_is_refused_before_any_request(make_client):
    client, router = make_client(Router({GTEX_EXON: gtex_exon_page([])}))
    with pytest.raises(ValueError, match="unknown GTEx dataset"):
        gtex_exon_models(client, GENCODE, "gtex_v9")
    assert router.requests == []


def test_every_page_is_read_and_a_transcript_split_across_pages_is_joined(make_client):
    rows = gtex_exon_rows({A_OLD: GTEX_EXONS, B_OLD: EXONS})  # 6 rows over 3 pages of 2
    pages = [rows[0:2], rows[2:4], rows[4:6]]

    def serve(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        return gtex_exon_page(pages[page], page=page, pages=3)

    client, router = make_client(Router({GTEX_EXON: serve}))
    models = gtex_exon_models(client, GENCODE, "gtex_v10")
    assert [p["page"] for p in router.params] == ["0", "1", "2"]
    assert models == {A_OLD: M_GTEX, B_OLD: M_NOW}  # A's exons came from pages 0 and 1, B's from 1 and 2


def test_paging_stops_at_50_pages_and_refuses_rather_than_guessing(make_client):
    def endless(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        return gtex_exon_page(gtex_exon_rows({A_OLD: [(page * 10 + 1, page * 10 + 5)]}), page=page, pages=10_000)

    client, router = make_client(Router({GTEX_EXON: endless}))
    with pytest.raises(ValueError, match=f"more than {EXON_MAX_PAGES} pages"):
        gtex_exon_models(client, GENCODE, "gtex_v10")
    assert EXON_MAX_PAGES == 50 and len(router.requests) == 50


@pytest.mark.parametrize("payload", [{"data": gtex_exon_rows({A_OLD: EXONS})}, gtex_exon_rows({A_OLD: EXONS})],
                         ids=["no-paging-info", "bare-list"])
def test_an_answer_without_paging_info_is_read_as_one_page(make_client, payload):
    client, router = make_client(Router({GTEX_EXON: json_response(payload)}))
    assert gtex_exon_models(client, GENCODE, "gtex_v10") == {A_OLD: M_NOW}
    assert len(router.requests) == 1


@pytest.mark.parametrize("paging_info", [None, "1", [1], 3.0], ids=["null", "string", "list", "float"])
def test_a_malformed_paging_info_never_crashes_the_reader(make_client, paging_info):
    """A null or non-object paging_info must end as models or a ValueError (which the tool turns into a withheld
    status), never AttributeError: the tool only catches LLMError and ValueError."""
    body = {"data": gtex_exon_rows({A_OLD: EXONS}), "paging_info": paging_info}
    client, _ = make_client(Router({GTEX_EXON: json_response(body)}))
    try:
        result = gtex_exon_models(client, GENCODE, "gtex_v10")
    except ValueError:
        return
    assert result == {A_OLD: M_NOW}


def _rows_with(transcript: str, **change: Any) -> list[dict[str, Any]]:
    rows = gtex_exon_rows({transcript: EXONS})
    rows[1].update(change)  # only the middle exon is broken
    return rows


@pytest.mark.parametrize("change", [
    {"strand": "+"},                 # mixed strand within one transcript
    {"chromosome": "chr22"},         # mixed chromosome within one transcript
    {"strand": None},
    {"strand": True},
    {"chromosome": 21},              # not a string
    {"start": "5000"},
    {"start": True},
    {"end": None},
    {"start": 5300},                 # start > end
    {"start": 5000.0},
], ids=lambda c: f"{next(iter(c))}={next(iter(c.values()))!r}")
def test_a_transcript_with_any_unreadable_or_inconsistent_exon_row_is_left_out(make_client, change):
    rows = _rows_with(A_OLD, **change) + gtex_exon_rows({B_OLD: EXONS})
    client, _ = make_client(Router({GTEX_EXON: gtex_exon_page(rows)}))
    models = gtex_exon_models(client, GENCODE, "gtex_v10")
    assert A_OLD not in models  # never compared, so never bridged
    assert models == {B_OLD: M_NOW}


@pytest.mark.parametrize("change", [{"start": [5000]}, {"end": {"value": 5200}}], ids=["start-list", "end-dict"])
def test_an_unhashable_coordinate_is_left_out_not_a_crash(make_client, change):
    """A JSON array or object where a coordinate belongs must leave the transcript out like any unreadable row;
    a TypeError would escape the tool's (LLMError, ValueError) handler."""
    rows = _rows_with(A_OLD, **change) + gtex_exon_rows({B_OLD: EXONS})
    client, _ = make_client(Router({GTEX_EXON: gtex_exon_page(rows)}))
    models = gtex_exon_models(client, GENCODE, "gtex_v10")
    assert models == {B_OLD: M_NOW}


def test_non_exon_features_and_unversioned_or_missing_transcript_ids_are_skipped(make_client):
    rows = gtex_exon_rows({A_OLD: EXONS})
    rows.append({**rows[0], "featureType": "CDS", "start": 1, "end": 2})
    rows.append({**rows[0], "transcriptId": A, "start": 1, "end": 2})  # unversioned
    rows.append({**rows[0], "transcriptId": None})
    rows.append("not a row")
    client, _ = make_client(Router({GTEX_EXON: gtex_exon_page(rows)}))  # type: ignore[arg-type]
    assert gtex_exon_models(client, GENCODE, "gtex_v10") == {A_OLD: M_NOW}


def test_ensembl_exon_models_take_the_gene_location_when_a_transcript_omits_it_and_skip_unusable_records():
    bare = tx_record(A, 3)
    for key in ("seq_region_name", "strand"):
        bare.pop(key)
    for exon in bare["Exon"]:
        exon.pop("seq_region_name")
        exon.pop("strand")
    record = gene_record(bare, {"id": B, "version": "2", "Exon": []}, {"id": C}, "junk",
                         tx_record(N, 1, exons=[EX1, EX2], exon_extra={"strand": 1}))  # N: mixed strand
    record["Transcript"][-1]["Exon"][0]["strand"] = -1
    assert ensembl_exon_models(record) == {A_NOW: M_NOW}
    assert ensembl_exon_models(None) == {} and ensembl_exon_models({}) == {}


# ------------------------------------------------------------------------------ map_variant: the tissue join (pure)


def transcript(stable: str, version: int, *, length: int | None, mane: bool = False,
               biotype: str = "protein_coding") -> Transcript:
    return Transcript(transcript_id=stable, version=version, biotype=biotype, is_mane_select=mane, is_canonical=mane,
                      refseq_match=None, length_nt=1000, cds_length_nt=None, protein_id=None,
                      protein_length_aa=length)


def usage(dominants: dict[str, str]) -> IsoformUsage:
    views = [TissueIsoforms(tissue=t, brain=t.startswith("Brain_"), total_median_tpm=10.0, dominant=d,
                            dominant_fraction=0.8, tied=[], fractions={d: 0.8}) for t, d in dominants.items()]
    return IsoformUsage(dataset_id="gtex_v10", gencode_version="v39", gencode_id=GENCODE, gtex_symbol="TST1",
                        found=True, transcripts=sorted(set(dominants.values())), tissues=list(dominants),
                        missing_cells=0, per_tissue=views, per_isoform=[], brain_switch=None)


def vep(consequences: list[dict[str, Any]], *, pos: int = POS, end: int | None = None) -> dict[str, Any]:
    return {"assembly_name": "GRCh38", "most_severe_consequence": "missense_variant", "seq_region_name": "21",
            "start": pos, "end": pos if end is None else end, "transcript_consequences": consequences}


def missense(stable: str, version: int) -> dict[str, Any]:
    return csq(stable, ["missense_variant"], exon="2/3", hgvsc=f"{stable}.{version}:c.2149G>A",
               hgvsp=f"ENSP{stable[4:]}.1:p.Val717Ile", cds_start=2149, protein_start=717)


LABELS = ("GTEx v39", "Ensembl 116")


def one_tissue_map(gtex_model: ExonModel | None, consequences: list[dict[str, Any]], **vep_kw: Any) -> Any:
    current = {A_NOW: M_NOW}
    return map_variant(vep(consequences, **vep_kw), [transcript(A, 3, length=770, mane=True)], GENE,
                       usage({"Brain_Cortex": A_OLD}), current_exons=current,
                       gtex_exons={A_OLD: gtex_model} if gtex_model is not None else {}, labels=LABELS)


def test_across_a_version_change_an_identical_variant_exon_states_the_hit_and_names_the_difference():
    mapping = one_tissue_map(M_GTEX, [missense(A, 3)])
    row, use = mapping.isoforms[0], mapping.tissues[0]
    assert (row.version_differs, row.exon_model_identical, row.variant_exon_identical) == (True, False, True)
    assert row.exon_model_difference == "exon 1 end 9150 (GTEx v39) vs 9100 (Ensembl 116)"
    assert (use.dominant_hit, use.dominant_version_differs, use.dominant_exon_model_identical,
            use.dominant_variant_exon_identical) == (True, True, False, True)
    assert use.dominant_protein_length_aa == 770
    assert A_OLD in use.note and A_NOW in use.note and "exon 1 end 9150 (GTEx v39) vs 9100 (Ensembl 116)" in use.note
    assert "is stated" in use.note and "coding consequence is from the current Ensembl model only" in use.note


@pytest.mark.parametrize("gtex_ex2", [(4999, 5200), (5000, 5201)])
def test_across_a_version_change_an_off_by_one_variant_exon_withholds_the_hit(gtex_ex2):
    mapping = one_tissue_map(model((9000, 9150), gtex_ex2, EX3), [missense(A, 3)])
    row, use = mapping.isoforms[0], mapping.tissues[0]
    assert row.hit is True and row.hgvsp is not None  # the current-model fact itself still stands
    assert (row.exon_model_identical, row.variant_exon_identical, row.exon_model_difference) == (False, False, None)
    assert use.dominant_hit is None and use.dominant_version_differs is True
    assert "at the variant" in use.note and "is not stated" in use.note


def test_across_a_version_change_outside_both_models_states_not_hit():
    mapping = one_tissue_map(M_GTEX, [], pos=7000)  # VEP silent for A: the row is "outside"
    row, use = mapping.isoforms[0], mapping.tissues[0]
    assert (row.location, row.hit, row.variant_exon_identical) == ("outside", False, True)
    assert use.dominant_hit is False and use.dominant_variant_exon_identical is True
    assert "lies outside every exon of both" in use.note


def test_across_a_version_change_outside_current_but_in_a_gtex_exon_withholds():
    mapping = one_tissue_map(model(EX1, (6900, 7100), EX2, EX3), [], pos=7000)
    assert mapping.tissues[0].dominant_hit is None and mapping.isoforms[0].variant_exon_identical is False


def test_across_a_version_change_a_splice_site_hit_outside_exons_withholds():
    splice = csq(A, ["splice_donor_variant"], intron="1/2", hgvsc=f"{A}.3:c.1000+1G>A")
    mapping = one_tissue_map(M_GTEX, [splice], pos=4999)
    row, use = mapping.isoforms[0], mapping.tissues[0]
    assert (row.location, row.hit) == ("splice_site", True)
    assert row.variant_exon_identical is False and use.dominant_hit is None


def test_a_partial_indel_overlap_across_a_version_change_withholds():
    deletion = csq(A, ["frameshift_variant", "splice_region_variant"], exon="2/3", hgvsc=f"{A}.3:c.2140_2160del")
    mapping = one_tissue_map(M_GTEX, [deletion], pos=5190, end=5210)
    assert mapping.isoforms[0].hit is True and mapping.tissues[0].dominant_hit is None


def test_a_wholly_identical_model_states_the_hit_without_a_difference():
    mapping = one_tissue_map(M_NOW, [missense(A, 3)])
    row, use = mapping.isoforms[0], mapping.tissues[0]
    assert (row.exon_model_identical, row.variant_exon_identical, row.exon_model_difference) == (True, True, None)
    assert use.dominant_hit is True and "is identical to Ensembl's current exon model" in use.note


@pytest.mark.parametrize("gtex_model", [None])
def test_no_gtex_model_keeps_the_17_3_behaviour(gtex_model):
    mapping = one_tissue_map(gtex_model, [missense(A, 3)])
    row, use = mapping.isoforms[0], mapping.tissues[0]
    assert (row.exon_model_identical, row.variant_exon_identical) == (None, None)
    assert use.dominant_hit is None and "The exon model may differ" in use.note


def test_a_coding_consequence_is_only_ever_read_from_the_current_model():
    mapping = one_tissue_map(M_GTEX, [missense(A, 3)])
    row = mapping.isoforms[0]
    assert row.transcript_id == A_NOW and row.gtex_transcript_id == A_OLD
    assert row.hgvsc == f"{A_NOW}:c.2149G>A" and row.hgvsp == "ENSP00000000001.1:p.Val717Ile"
    dumped = mapping.model_dump_json()
    assert f"{A_OLD}:c." not in dumped and f"{A_OLD}:p." not in dumped  # never attributed to GTEx's version


# ------------------------------------------------------------------------------ the tool: map_variant_to_isoforms


TISSUES = {"Brain_Cortex": A_OLD, "Liver": B_OLD, "Lung": C_OLD, "Muscle_Skeletal": N_NOW}


def standard_vep(pos: int = POS) -> httpx.Response:
    rows = [missense(A, 3), missense(B, 2), missense(C, 4),
            csq(N, ["non_coding_transcript_exon_variant"], exon="2/3", hgvsc=f"{N_NOW}:n.500G>A",
                biotype="retained_intron")]
    return json_response([{"input": "NC_000021.9:g.25891784C>T", **vep(rows, pos=pos)}])


def tx_table(dominants: dict[str, str]) -> dict[str, dict[str, float]]:
    """Each tissue: its dominant isoform at 40 TPM and every other listed isoform at 5."""
    listed = sorted(set(dominants.values()))
    return {t: {g: (40.0 if g == d else 5.0) for g in listed} for t, d in dominants.items()}


def world(*, exon: Any = None, records: list[dict[str, Any]] | None = None, dominants: dict[str, str] | None = None,
          vep_response: Any = None) -> dict[str, Any]:
    return {
        GENE_LOOKUP: json_response(gene_record(*(records if records is not None else standard_records()))),
        VEP: vep_response if vep_response is not None else standard_vep(),
        GTEX_REF: gtex_ref(),
        GTEX_TX: transcript_medians(tx_table(dominants or TISSUES)),
        GTEX_GENE: gene_medians({t: 10.0 + i for i, t in enumerate(dominants or TISSUES)}),
        GTEX_EXON: exon if exon is not None else gtex_exon_page(
            gtex_exon_rows({A_OLD: GTEX_EXONS, B_OLD: GTEX_EXONS, C_OLD: GTEX_EXONS})),
    }


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-5-12")


@pytest.fixture
def build(make_client, make_identity_client, background_dir, monkeypatch):
    variant_client, _ = make_client(Router({}))

    def _build(routes: dict[str, Any], **kw: Any) -> tuple[Any, Router]:
        monkeypatch.setattr(tools_module, "normalise_variant", FakeNormaliser())
        registry, router, _ = build_registry(make_client, make_identity_client, background_dir, routes=routes,
                                             variant_http=variant_client, **kw)
        return registry, router

    return _build


def run_map(registry: Any, ctx: ToolContext, **overrides: Any) -> Any:
    result = registry.execute(MAP, {**MAP_ARGS, **overrides}, ctx)
    assert result.ok is True, result.content
    assert list(result.data)[:2] == ["status", "message"]
    return result


def test_the_tool_states_hits_across_the_apps_style_version_change_and_says_why(build, ctx):
    registry, router = build(world())
    data = run_map(registry, ctx).data
    usage_rows = {t["tissue"]: t for t in data["tissue_usage"]}
    for tissue in ("Brain_Cortex", "Liver", "Lung"):
        assert usage_rows[tissue]["dominant_hit"] is True and usage_rows[tissue]["dominant_version_differs"] is True
        assert "dominant_exon_model_identical" not in usage_rows[tissue]  # only set for a whole-model match
    assert usage_rows["Muscle_Skeletal"]["dominant_hit"] is True  # same version: stated as before
    summary = data["tissue_summary"]
    assert summary["n_tissues_dominant_hit"] == 4 and summary["n_tissues_dominant_version_differs"] == 0
    assert summary["n_tissues_dominant_variant_exon_identical"] == 3
    assert summary["n_tissues_dominant_exon_model_identical"] == 0
    assert sorted(summary["tissues_dominant_variant_exon_identical"]) == ["Brain_Cortex", "Liver", "Lung"]
    assert "For 3 of them GTEx measured an older version whose exon model differs elsewhere but is identical at " \
           "the variant." in data["message"]
    note = data["tissue_version_note"]
    for old in (A_OLD, B_OLD, C_OLD):
        assert f"{old}: exon 1 end 9150 (GTEx v39) vs 9100 (Ensembl 116)" in note
    assert "coding consequences come from the current model only" in note
    block = data["gtex_exon_models"]
    assert block["status"] == "ok"
    assert "3 of 3 version-changed isoforms compared" in block["message"] and "0 identical, 3 different" in \
        block["message"]
    assert "At the variant, 3 of the 3 that differ agree" in block["message"]
    rows = {r["transcript_id"]: r for r in data["isoforms"]}
    for now, old in ((A_NOW, A_OLD), (B_NOW, B_OLD), (C_NOW, C_OLD)):
        assert rows[now]["gtex_transcript_id"] == old and rows[now]["version_differs"] is True
        assert rows[now]["variant_exon_identical"] is True and "exon_model_identical" not in rows[now]
    assert "version_differs" not in rows[N_NOW]


def test_gtex_exons_are_fetched_once_per_gene_however_many_transcripts_changed(build, ctx):
    registry, router = build(world())
    run_map(registry, ctx)
    calls = requests_to(router, GTEX_EXON)
    assert len(calls) == 1  # three version-changed transcripts, one gene-wide fetch
    assert dict(calls[0].url.params) == {"gencodeId": GENCODE, "gencodeVersion": "v39", "genomeBuild": "GRCh38/hg38",
                                         "itemsPerPage": "1000", "page": "0"}


def test_gtex_exons_are_not_fetched_when_no_version_differs(build, ctx):
    same = {"Brain_Cortex": A_NOW, "Liver": B_NOW, "Lung": C_NOW, "Muscle_Skeletal": N_NOW}
    registry, router = build(world(dominants=same))
    data = run_map(registry, ctx).data
    assert requests_to(router, GTEX_EXON) == []
    assert data["gtex_exon_models"] == {"status": "not_needed",
                                        "message": "No GTEx isoform version differs from the current Ensembl one."}
    assert data["tissue_summary"]["n_tissues_dominant_hit"] == 4


@pytest.mark.parametrize("exon, status, says", [
    (gtex_exon_page([]), "not_found", "GTEx lists no exons for ENSG00000000001.5 in GENCODE v39"),
    (httpx.Response(500), "error", "LLMServerError"),
    (httpx.ReadTimeout("read timed out"), "error", "LLMTimeoutError"),
    (html_response(), "error", "not valid JSON"),
    (lambda request: gtex_exon_page([], page=int(request.url.params["page"]), pages=999), "error",
     "more than 50 pages"),
], ids=["empty", "http-500", "timeout", "html", "50-pages"])
def test_a_failed_exon_fetch_withholds_every_version_changed_hit_and_says_why(build, ctx, exon, status, says):
    registry, router = build(world(exon=exon))
    data = run_map(registry, ctx).data
    assert data["status"] == "ok" and data["n_hit"] == 4  # the current-model mapping stands
    block = data["gtex_exon_models"]
    assert block["status"] == status and says in block["message"]
    assert "no hit is stated across a version change" in block["message"]
    usage_rows = {t["tissue"]: t for t in data["tissue_usage"]}
    for tissue in ("Brain_Cortex", "Liver", "Lung"):
        assert usage_rows[tissue]["dominant_hit"] is None and usage_rows[tissue]["dominant_version_differs"] is True
    assert usage_rows["Muscle_Skeletal"]["dominant_hit"] is True
    assert data["tissue_summary"]["n_tissues_dominant_version_differs"] == 3
    assert all("variant_exon_identical" not in r and "exon_model_identical" not in r for r in data["isoforms"])
    assert "For 3 tissues the versions differ" in data["message"]
    if says in ("LLMServerError", "LLMTimeoutError"):
        assert len(requests_to(router, GTEX_EXON)) > 1  # a transient failure is retried before giving up


def test_one_transcripts_mixed_strand_rows_withhold_only_that_transcript(build, ctx):
    rows = _rows_with(A_OLD, strand="+") + gtex_exon_rows({B_OLD: GTEX_EXONS, C_OLD: GTEX_EXONS})
    registry, _ = build(world(exon=gtex_exon_page(rows)))
    data = run_map(registry, ctx).data
    block = data["gtex_exon_models"]
    assert block["status"] == "ok" and "2 of 3 version-changed isoforms compared" in block["message"]
    usage_rows = {t["tissue"]: t for t in data["tissue_usage"]}
    assert usage_rows["Brain_Cortex"]["dominant_hit"] is None  # A.2 could not be read: withheld
    assert usage_rows["Liver"]["dominant_hit"] is True and usage_rows["Lung"]["dominant_hit"] is True
    assert "dominant_hit is null there" in data["tissue_version_note"] and A_OLD in data["tissue_version_note"]


def test_rows_that_are_all_unreadable_withhold_everything(build, ctx):
    rows = [{**r, "start": str(r["start"])} for r in gtex_exon_rows({A_OLD: GTEX_EXONS, B_OLD: GTEX_EXONS})]
    registry, _ = build(world(exon=gtex_exon_page(rows)))
    data = run_map(registry, ctx).data
    assert data["gtex_exon_models"]["status"] in ("not_found", "error")
    assert all(t["dominant_hit"] is None for t in data["tissue_usage"] if t["tissue"] != "Muscle_Skeletal")


@pytest.mark.parametrize("payload, cortex_hit", [
    # A null paging_info is read as one page (coordinator's fix): A.2's rows are readable and its exon at the
    # variant is identical to the current one, so the hit is stated, exactly as with a well-formed answer.
    ({"data": gtex_exon_rows({A_OLD: GTEX_EXONS}), "paging_info": None}, True),
    # An unhashable coordinate leaves A.2 out, so its hit is withheld.
    ({"data": [{**gtex_exon_rows({A_OLD: GTEX_EXONS})[0], "start": [9000]}],
      "paging_info": {"numberOfPages": 1, "page": 0}}, None),
], ids=["paging-info-null", "start-is-a-list"])
def test_a_malformed_exon_answer_is_a_withheld_result_never_a_crash(build, ctx, payload, cortex_hit):
    registry, _ = build(world(exon=json_response(payload)))
    result = registry.execute(MAP, MAP_ARGS, ctx)
    assert result.ok is True, f"the tool crashed instead of withholding: {result.content}"
    usage_rows = {t["tissue"]: t for t in result.data["tissue_usage"]}
    assert usage_rows["Brain_Cortex"]["dominant_hit"] is cortex_hit


def test_an_unexpected_exception_type_is_not_swallowed(build, ctx, monkeypatch):
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("transcriptId")

    registry, _ = build(world())
    monkeypatch.setattr(tools_module, "gtex_exon_models", broken)
    result = registry.execute(MAP, MAP_ARGS, ctx)
    assert result.ok is False and result.error_kind == "exception"
    assert "KeyError" in result.content


def test_a_coding_consequence_is_never_attributed_to_the_gtex_version_in_tool_output(build, ctx):
    registry, _ = build(world())
    result = run_map(registry, ctx)
    data = result.data
    rows = {r["transcript_id"]: r for r in data["isoforms"]}
    assert rows[B_NOW]["hgvsc"] == "c.2149G>A" and rows[B_NOW]["hgvsp"] == "p.Val717Ile"
    assert rows[B_NOW]["transcript_id"] == B_NOW  # the consequence sits on the current version's row
    for old in (A_OLD, B_OLD, C_OLD):
        assert f"{old}:c." not in result.content and f"{old}:p." not in result.content
        assert not re.search(re.escape(old) + r"[^\"]*(missense|Val717Ile)", result.content)
    assert "coding consequences come from the current model only" in data["tissue_version_note"]
    assert "Coding consequences use the current model only" in data["tissue_usage_note"]


def test_protein_length_is_on_every_map_row_and_null_for_non_coding(build, ctx):
    registry, _ = build(world())
    data = run_map(registry, ctx).data
    rows = {r["transcript_id"]: r for r in data["isoforms"] + []}
    assert {k: rows[k]["protein_length_aa"] for k in (A_NOW, B_NOW, C_NOW)} == {A_NOW: 770, B_NOW: 751, C_NOW: 695}
    assert "protein_length_aa" in rows[N_NOW] and rows[N_NOW]["protein_length_aa"] is None


# ------------------------------------------------------------------------------ protein length on the other two tools


def no_literature_names(content: str) -> None:
    """Code relates nothing to literature names: no "APP695", "APP 751", "isoform 770" style label anywhere."""
    for pattern in (r"(?i)\bAPP[\s_-]?(695|751|770)\b", r"(?i)\bisoform\s*(695|751|770)\b",
                    r"(?i)\b(695|751|770)[\s-]?(aa\s+)?isoform\b", r"(?i)\bKPI\b"):
        assert not re.search(pattern, content), pattern


def test_isoform_usage_gtex_rows_carry_protein_length(build, ctx):
    registry, _ = build(world(), hgnc=(tst1_hgnc(symbol="APP"),))
    result = registry.execute("isoform_usage_gtex", {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10",
                                                     "max_isoforms": 30}, ctx)
    data = result.data
    assert data["status"] == "ok", result.content
    lengths = {i["transcript_id"]: i["protein_length_aa"] for i in data["isoforms"]}
    assert lengths == {A_OLD: 770, B_OLD: 751, C_OLD: 695, N_NOW: None}
    assert all("protein_length_aa" in i for i in data["isoforms"])
    no_literature_names(result.content)


def test_tissue_ranking_rows_carry_the_dominant_protein_length(build, ctx):
    registry, _ = build(world(), hgnc=(tst1_hgnc(symbol="APP"),))
    result = registry.execute("tissue_expression_ranking", {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10"}, ctx)
    data = result.data
    assert data["status"] == "ok", result.content
    lengths = {t["tissue"]: t["dominant_protein_length_aa"] for t in data["tissues"]}
    assert lengths == {"Brain_Cortex": 770, "Liver": 751, "Lung": 695, "Muscle_Skeletal": None}
    no_literature_names(result.content)


def test_the_map_tool_assigns_no_literature_name(build, ctx):
    registry, _ = build(world(), hgnc=(tst1_hgnc(symbol="APP"),))
    no_literature_names(run_map(registry, ctx).content)


# ------------------------------------------------------------------------------ output budget


def many_records(n: int, hit_every: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """A (MANE) plus n other coding transcripts: every `hit_every`-th has the variant exon, the rest skip it."""
    records = [tx_record(A, 3, length_aa=770)]
    consequences = [missense(A, 3)]
    hits = [A_NOW]
    for i in range(n):
        stable = f"ENST{1000 + i:011d}"
        if i % hit_every == 0:
            records.append(tx_record(stable, 2, length_aa=700 + i))
            consequences.append(missense(stable, 2))
            hits.append(f"{stable}.2")
        else:
            records.append(tx_record(stable, 2, [EX1, EX3], length_aa=700 + i))
            consequences.append(csq(stable, ["intron_variant"], intron="1/1"))
    return records, consequences, hits


def test_54_tissues_with_every_dominant_bridged_at_the_variant_still_fit(build, ctx):
    tissues = {(f"Brain_Region_Number_{i:02d}" if i < 13 else f"Peripheral_Tissue_Number_{i:02d}"): A_OLD
               for i in range(54)}
    records, consequences, _ = many_records(40, 3)
    vep_response = json_response([vep(consequences)])
    table = {t: {A_OLD: 50.0, **{f"ENST{1000 + i:011d}.1": 1.0 + i % 7 for i in range(40)}} for t in tissues}
    exon = gtex_exon_page(gtex_exon_rows({A_OLD: GTEX_EXONS}))
    routes = {**world(records=records, dominants=tissues, vep_response=vep_response, exon=exon),
              GTEX_TX: transcript_medians(table)}
    registry, _ = build(routes)
    result = run_map(registry, ctx, max_isoforms=200)
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    data = json.loads(result.content)
    assert len(data["tissue_usage"]) == 54 and "tissue_usage_truncated" not in data
    assert all(t["dominant_hit"] is True for t in data["tissue_usage"])
    assert data["tissue_summary"]["n_tissues_dominant_variant_exon_identical"] == 54
    assert "tissues_dominant_variant_exon_identical" not in data["tissue_summary"]  # > 20: counted, not listed


@pytest.mark.parametrize("hit_every, n_hits", [(10, 21), (100, 3)], ids=["21-hits", "3-hits"])
def test_isoform_truncation_is_flagged_counted_and_never_drops_a_hit_row_before_a_non_hit(build, ctx, hit_every,
                                                                                         n_hits):
    tissues = {(f"Brain_Region_Number_{i:02d}" if i < 13 else f"Peripheral_Tissue_Number_{i:02d}"): A_OLD
               for i in range(54)}
    records, consequences, hits = many_records(199, hit_every)  # 200 transcripts, all GTEx-listed and changed
    listed = {f"ENST{1000 + i:011d}.1": 1.0 for i in range(199)}
    table = {t: {A_OLD: 50.0, **listed} for t in tissues}
    exon = gtex_exon_page(gtex_exon_rows({A_OLD: GTEX_EXONS, **{
        g: GTEX_EXONS if (int(g[4:15]) - 1000) % hit_every == 0 else [(9000, 9150), EX3] for g in listed}}))
    routes = {**world(records=records, dominants=tissues, vep_response=json_response([vep(consequences)]),
                      exon=exon), GTEX_TX: transcript_medians(table)}
    registry, router = build(routes)
    result = run_map(registry, ctx, max_isoforms=200)
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    data = json.loads(result.content)
    assert len(requests_to(router, GTEX_EXON)) == 1  # 200 changed transcripts, still one fetch
    assert data["n_hit"] == len(hits) == n_hits and sorted(data["transcripts_hit"]) == sorted(hits)  # all ids, always
    assert data.get("isoforms_truncated") is True, "200 full rows cannot fit: the cut must be flagged"
    shown = [r["transcript_id"] for r in data["isoforms"]]
    assert len(shown) + data["isoforms_omitted"] == 200  # counted, never silent
    assert shown[0] == A_NOW
    # The cut takes rows from the end of a hits-first order: a non-hit row is never kept while a hit row is dropped.
    if any(not r["hit"] for r in data["isoforms"]):
        assert set(hits) <= set(shown)
    else:
        assert set(shown) <= set(hits)
    if n_hits == 3:
        assert set(hits) <= set(shown)  # few hits: every hit keeps its full row
    assert len(data["tissue_usage"]) == 54 and "tissue_usage_truncated" not in data
