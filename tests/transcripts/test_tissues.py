"""Piece 5.9 (contract 17.3): GTEx tissue ranking (`transcripts.tissues`, tool `tissue_expression_ranking`) and the
`ensembl_current_id` additions beside GTEx isoform ids.

Attacked: competition ranks for ties (5,3,3,1 -> 1,2,2,4); fraction-of-top and tau checked by hand; brain tissues by
the `Brain_` prefix only; identity HGNC -> Ensembl -> versioned GENCODE, never the symbol (GBA vs GBA1 gets a
symbol_note); medians database, rank / fraction / tau computational_prediction with derived_from; the healthy
post-mortem label and no p-values; an isoform lookup failure still returns the ranking with an error block; current
Ensembl ids next to GTEx ids with a version_note, an Ensembl failure reported as unavailable; transcript_regions
still refuses a GTEx (older) version and its description says to pass the current or unversioned id.

No network, no LLM: every host is an httpx.MockTransport router.
"""
from __future__ import annotations

import json
import math

import pytest

from bioagents.genomics.gtex import GtexExpression, TissueMedian
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.isoforms import IsoformUsage, TissueIsoforms
from bioagents.transcripts.tissues import competition_ranks, rank_tissues
from bioagents.transcripts.tools import BANNED_WORDS, TOOL_VERSION, TranscriptTarget
from tests.transcripts.helpers import tst1_hgnc
from tests.transcripts.piece59_helpers import (
    FROZEN_NOW,
    GENCODE,
    GENE_LOOKUP,
    GTEX_GENE,
    GTEX_REF,
    GTEX_TX,
    build_registry,
    gene_medians,
    gtex_ref,
    html_response,
    keys_anywhere,
    requests_to,
    transcript_medians,
)

RANK = "tissue_expression_ranking"
ARGS = {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10"}
MEDIANS = {"Liver": 5.0, "Brain_Cortex": 3.0, "Brain_Hippocampus": 3.0, "Lung": 1.0}
GTEX_A = "ENST00000000001.2"  # GTEx's (older) version of the MANE transcript ENST00000000001.3
GTEX_B = "ENST00000000012.1"  # a GTEx isoform the live Ensembl gene lookup does not list
ISOFORMS = {"Brain_Cortex": {GTEX_A: 30.0, GTEX_B: 10.0}, "Liver": {GTEX_A: 2.0, GTEX_B: 8.0}}
# Hand computation of tau (Yanai 2005) on log2(TPM + 1) for 5, 3, 3, 1:
#   logs = log2 6 = 2.58496, 2, 2, 1; sum(1 - x/max) = 0 + 0.22629 + 0.22629 + 0.61315 = 1.06573; / (n - 1 = 3)
TAU_5331 = 0.3552


def expression(medians: dict[str, float], symbol: str = "TST1") -> GtexExpression:
    return GtexExpression(
        dataset_id="gtex_v10", gencode_version="v39", gencode_id=GENCODE, gtex_symbol=symbol, found=bool(medians),
        tissues=[TissueMedian(tissue_site_detail_id=t, median=m) for t, m in medians.items()],
    )


def usage_of(views: list[TissueIsoforms], found: bool = True) -> IsoformUsage:
    transcripts = sorted({t for v in views for t in v.fractions})
    return IsoformUsage(
        dataset_id="gtex_v10", gencode_version="v39", gencode_id=GENCODE, gtex_symbol="TST1", found=found,
        transcripts=transcripts, tissues=[v.tissue for v in views], missing_cells=0, per_tissue=views,
        per_isoform=[], brain_switch=None,
    )


def view(tissue: str, dominant: str | None, fraction: float | None, tied: list[str] | None = None) -> TissueIsoforms:
    return TissueIsoforms(tissue=tissue, brain=tissue.lower().startswith("brain_"), total_median_tpm=10.0,
                          dominant=dominant, dominant_fraction=fraction, tied=tied or [],
                          fractions={dominant: fraction} if dominant and fraction else {})


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-59-tissues")


@pytest.fixture
def build(make_client, make_identity_client, background_dir):
    def _build(**kw):
        return build_registry(make_client, make_identity_client, background_dir, **kw)

    return _build


def gtex(medians=None, isoforms=None, *, ref=None, symbol="TST1") -> dict:
    return {
        GTEX_REF: ref if ref is not None else gtex_ref(symbol=symbol),
        GTEX_GENE: gene_medians(MEDIANS if medians is None else medians, symbol=symbol),
        GTEX_TX: isoforms if isoforms is not None and not isinstance(isoforms, dict)
        else transcript_medians(ISOFORMS if isoforms is None else isoforms, symbol=symbol),
    }


def result_of(registry, arguments, ctx):
    result = registry.execute(RANK, arguments, ctx)
    assert result.ok is True, result.content
    assert list(result.data)[:2] == ["status", "message"], list(result.data)[:3]
    return result


# ------------------------------------------------------------------------------ competition ranks (pure)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([5.0, 3.0, 3.0, 1.0], [1, 2, 2, 4]),
        ([5.0, 5.0, 3.0], [1, 1, 3]),
        ([2.0, 2.0, 2.0], [1, 1, 1]),
        ([9.0, 1.0, 1.0, 1.0, 0.0], [1, 2, 2, 2, 5]),
        ([7.0], [1]),
        ([], []),
        ([0.0, 0.0], [1, 1]),
    ],
)
def test_competition_ranks_share_a_rank_for_ties_and_skip_the_next(values, expected):
    assert competition_ranks(values) == expected


# ------------------------------------------------------------------------------ rank_tissues (pure)


def test_ranking_orders_by_median_with_ties_sharing_a_rank_and_hand_checked_fraction_and_tau():
    ranking = rank_tissues(expression(MEDIANS), None)
    assert ranking.found is True
    assert [(r.tissue, r.rank) for r in ranking.tissues] == [
        ("Liver", 1), ("Brain_Cortex", 2), ("Brain_Hippocampus", 2), ("Lung", 4),
    ]
    assert [r.fraction_of_top for r in ranking.tissues] == [1.0, 0.6, 0.6, 0.2]
    assert [r.median_tpm for r in ranking.tissues] == [5.0, 3.0, 3.0, 1.0]
    assert ranking.tau == pytest.approx(TAU_5331, abs=1e-4)
    logs = [math.log2(v + 1) for v in (5, 3, 3, 1)]
    assert ranking.tau == round(sum(1 - x / max(logs) for x in logs) / 3, 4)  # same definition, independently
    assert ranking.brain_ranks == {"Brain_Cortex": 2, "Brain_Hippocampus": 2}


def test_fraction_of_top_is_rounded_to_four_places():
    ranking = rank_tissues(expression({"Liver": 7.0, "Lung": 3.0}), None)
    assert [r.fraction_of_top for r in ranking.tissues] == [1.0, 0.4286]  # 3/7 = 0.428571...


@pytest.mark.parametrize(
    "tissue, brain",
    [
        ("Brain_Cortex", True),
        ("Brain_Substantia_nigra", True),
        ("brain_cerebellum", True),  # prefix is matched case-insensitively
        ("Brainstem_Fake", False),  # no underscore: not the GTEx Brain_* family
        ("Nerve_Tibial", False),
        ("Pituitary", False),
        ("Cells_Brain_derived", False),  # "Brain" not at the start
        ("Spinal_cord_cervical_c-1", False),
    ],
)
def test_brain_tissues_are_identified_by_the_brain_prefix(tissue, brain):
    ranking = rank_tissues(expression({tissue: 2.0, "Liver": 1.0}), None)
    row = next(r for r in ranking.tissues if r.tissue == tissue)
    assert row.brain is brain
    assert (tissue in ranking.brain_ranks) is brain


def test_all_zero_medians_give_no_fraction_and_no_tau_never_a_division_by_zero():
    ranking = rank_tissues(expression({"Liver": 0.0, "Lung": 0.0}), None)
    assert [r.rank for r in ranking.tissues] == [1, 1]
    assert all(r.fraction_of_top is None for r in ranking.tissues)
    assert ranking.tau is None


def test_a_single_tissue_has_no_tau():
    ranking = rank_tissues(expression({"Liver": 4.0}), None)
    assert ranking.tau is None and ranking.tissues[0].fraction_of_top == 1.0


def test_negative_medians_are_clipped_and_a_repeated_tissue_keeps_its_first_value():
    exp = GtexExpression(
        dataset_id="gtex_v10", gencode_version="v39", gencode_id=GENCODE, found=True,
        tissues=[TissueMedian(tissue_site_detail_id="Liver", median=4.0),
                 TissueMedian(tissue_site_detail_id="Liver", median=400.0),
                 TissueMedian(tissue_site_detail_id="Lung", median=-2.0)],
    )
    ranking = rank_tissues(exp, None)
    assert [(r.tissue, r.median_tpm) for r in ranking.tissues] == [("Liver", 4.0), ("Lung", 0.0)]


def test_an_empty_expression_is_not_found():
    ranking = rank_tissues(expression({}), None)
    assert ranking.found is False and ranking.tissues == [] and ranking.tau is None and ranking.brain_ranks == {}


def test_dominant_isoforms_are_joined_per_tissue_and_tissues_without_isoform_data_listed():
    views = [view("Brain_Cortex", GTEX_A, 0.75), view("Liver", None, 0.5, tied=[GTEX_A, GTEX_B])]
    ranking = rank_tissues(expression(MEDIANS), usage_of(views))
    rows = {r.tissue: r for r in ranking.tissues}
    assert rows["Brain_Cortex"].dominant_isoform == GTEX_A and rows["Brain_Cortex"].dominant_fraction == 0.75
    assert rows["Liver"].dominant_isoform is None and rows["Liver"].dominant_tied == [GTEX_A, GTEX_B]
    assert rows["Lung"].dominant_isoform is None and rows["Lung"].dominant_fraction is None
    assert ranking.isoforms_found is True
    assert ranking.tissues_without_isoform_data == ["Brain_Hippocampus", "Lung"]


@pytest.mark.parametrize("usage", [None, "not_found"])
def test_no_isoform_data_leaves_dominant_fields_empty(usage):
    given = usage_of([view("Liver", GTEX_A, 1.0)], found=False) if usage == "not_found" else None
    ranking = rank_tissues(expression(MEDIANS), given)
    assert ranking.isoforms_found is False
    assert ranking.tissues_without_isoform_data == []
    assert all(r.dominant_isoform is None for r in ranking.tissues)


# ------------------------------------------------------------------------------ the tool: ok path


def test_the_ranking_result_has_tiers_labels_and_hand_checked_values(build, ctx):
    registry, router, _ = build(routes=gtex())
    result = result_of(registry, ARGS, ctx)
    data = result.data
    assert data["status"] == "ok"
    assert [(t["tissue"], t["rank"], t["fraction_of_top"]) for t in data["tissues"]] == [
        ("Liver", 1, 1.0), ("Brain_Cortex", 2, 0.6), ("Brain_Hippocampus", 2, 0.6), ("Lung", 4, 0.2),
    ]
    assert [t["median_tpm"] for t in data["tissues"]] == [5.0, 3.0, 3.0, 1.0]
    assert [t["brain"] for t in data["tissues"]] == [False, True, True, False]
    stats = data["ranking_statistics"]
    assert stats["tau"] == pytest.approx(TAU_5331, abs=1e-4)
    assert stats["brain_ranks"] == {"Brain_Cortex": 2, "Brain_Hippocampus": 2}
    assert stats["tier"] == "computational_prediction" and stats["derived_from"] == "database"
    # medians, dominant isoforms and their fractions are database facts; rank, fraction of top and tau computed
    tiers = data["field_tiers"]
    assert tiers["median_tpm"] == tiers["dominant_isoform"] == tiers["dominant_fraction"] == "database"
    assert tiers["rank"] == tiers["fraction_of_top"] == tiers["ranking_statistics"] == "computational_prediction"
    assert data["evidence_tier"] == "database"
    assert data["n_tissues"] == 4 and data["gencode_id"] == GENCODE and data["dataset_id"] == "gtex_v10"
    assert "Liver (5 TPM)" in data["message"] and "Brain_Cortex, computed rank 2 of 4" in data["message"]
    # tied brain tissues: the best-ranked one is named deterministically (alphabetical among the tied)
    assert "2 brain tissues listed" in data["message"]
    assert data["licence"].startswith("GTEx") and data["commercial_use_ok"] is True
    prov = data["provenance"]
    assert prov["tool_version"] == TOOL_VERSION and prov["timestamp"] == FROZEN_NOW.isoformat()
    assert prov["parameters"] == {**ARGS, "gencode_id": GENCODE}
    assert prov["data_release"] == "gtex_v10"


def test_the_ranking_is_labelled_healthy_post_mortem_and_descriptive_with_no_p_values(build, ctx):
    registry, _, _ = build(routes=gtex())
    result = result_of(registry, ARGS, ctx)
    data = result.data
    assert "healthy post-mortem" in data["message"] and "no p-values" in data["message"]
    assert "healthy post-mortem" in data["donors"]
    assert "no p-value" in data["note"] and "not a statement that the gene is absent" in data["note"]
    keys = keys_anywhere(data)
    assert not {k for k in keys if k.replace("-", "_") in {"p", "p_value", "pvalue", "q_value", "fdr", "padj"}}
    assert BANNED_WORDS.search(result.content) is None
    lowered = result.content.lower()
    assert "not expressed" not in lowered
    assert "absent" not in lowered.replace("not a statement that the gene is absent there", "")


def test_identity_goes_hgnc_then_ensembl_then_versioned_gencode_never_the_symbol(build, ctx):
    registry, router, hgnc_router = build(routes=gtex())
    result_of(registry, ARGS, ctx)
    assert any("fetch/hgnc_id/HGNC" in t for t in hgnc_router.targets)
    ref = requests_to(router, GTEX_REF)
    assert len(ref) == 1
    assert dict(ref[0].url.params)["geneId"] == "ENSG00000000001"
    assert dict(ref[0].url.params)["gencodeVersion"] == "v39"  # gtex_v10 is GENCODE v39
    medians = requests_to(router, GTEX_GENE)
    assert dict(medians[0].url.params)["gencodeId"] == GENCODE
    assert dict(medians[0].url.params)["datasetId"] == "gtex_v10"
    for request in requests_to(router, "gtexportal.org"):
        assert "TST1" not in str(request.url), str(request.url)


def test_gba1_is_looked_up_by_ensembl_id_and_the_gtex_gba_symbol_gets_a_note(build, ctx):
    gba1 = tst1_hgnc(symbol="GBA1", hgnc_id="HGNC:4177", ensembl_id="ENSG00000177628", prev_symbol=("GBA",))
    routes = {
        GTEX_REF: gtex_ref("ENSG00000177628.16", symbol="GBA"),
        GTEX_GENE: gene_medians({"Brain_Cortex": 10.6011, "Liver": 30.0}, gencode="ENSG00000177628.16",
                                symbol="GBA"),
        GTEX_TX: transcript_medians({}, gencode="ENSG00000177628.16"),
    }
    registry, router, _ = build(routes=routes, hgnc=(gba1,))
    data = result_of(registry, {"hgnc_id": "HGNC:4177", "dataset_id": "gtex_v10"}, ctx).data
    assert data["status"] == "ok"
    assert data["symbol"] == "GBA1" and data["gtex_symbol"] == "GBA"
    assert "GBA" in data["symbol_note"] and "GBA1" in data["symbol_note"]
    assert "Ensembl gene id" in data["symbol_note"]
    assert dict(requests_to(router, GTEX_REF)[0].url.params)["geneId"] == "ENSG00000177628"
    assert dict(requests_to(router, GTEX_GENE)[0].url.params)["gencodeId"] == "ENSG00000177628.16"
    for request in requests_to(router, "gtexportal.org"):
        assert "GBA" not in str(request.url)


def test_no_symbol_note_when_gtex_and_hgnc_agree(build, ctx):
    registry, _, _ = build(routes=gtex())
    data = result_of(registry, ARGS, ctx).data
    assert "symbol_note" not in data


def test_each_tissue_carries_its_dominant_isoform_and_the_current_ensembl_id(build, ctx):
    registry, _, _ = build(routes=gtex())
    data = result_of(registry, ARGS, ctx).data
    rows = {t["tissue"]: t for t in data["tissues"]}
    assert rows["Brain_Cortex"]["dominant_isoform"] == GTEX_A and rows["Brain_Cortex"]["dominant_fraction"] == 0.75
    assert rows["Brain_Cortex"]["dominant_ensembl_current_id"] == "ENST00000000001.3"
    assert rows["Liver"]["dominant_isoform"] == GTEX_B and rows["Liver"]["dominant_fraction"] == 0.8
    assert rows["Liver"]["dominant_ensembl_current_id"] is None  # no longer listed by the live release
    assert rows["Lung"]["dominant_isoform"] is None
    block = data["dominant_isoforms"]
    assert block["status"] == "ok" and block["n_isoforms"] == 2
    assert block["tissues_without_isoform_data"] == ["Brain_Hippocampus", "Lung"]
    assert block["ensembl_ids"]["status"] == "ok"
    assert "Ensembl release 116" in block["ensembl_ids"]["gene_model_version"]
    note = block["version_note"]
    assert "ensembl_current_id" in note and "unversioned" in note and "refused" in note


def test_an_isoform_lookup_failure_still_returns_the_ranking_with_an_error_block(build, ctx):
    registry, router, _ = build(routes=gtex(isoforms=html_response()))
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "ok"
    assert [t["tissue"] for t in data["tissues"]] == ["Liver", "Brain_Cortex", "Brain_Hippocampus", "Lung"]
    assert data["ranking_statistics"]["tau"] == pytest.approx(TAU_5331, abs=1e-4)
    block = data["dominant_isoforms"]
    assert block["status"] == "error"
    assert "isoform lookup failed" in block["message"] and "nothing is concluded" in block["message"]
    assert all(t["dominant_isoform"] is None for t in data["tissues"])
    assert block["ensembl_ids"]["status"] == "unavailable"
    assert not requests_to(router, "rest.ensembl.org/lookup/id/ENSG")  # no isoform ids, so nothing to map


def test_isoforms_not_listed_by_gtex_are_not_found_and_the_ranking_stands(build, ctx):
    registry, _, _ = build(routes=gtex(isoforms={}))
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "ok" and data["dominant_isoforms"]["status"] == "not_found"
    assert "not found in this source" in data["dominant_isoforms"]["message"].lower()


def test_an_ensembl_lookup_failure_is_reported_as_unavailable_and_gtex_ids_are_kept(build, ctx):
    registry, _, _ = build(routes={GENE_LOOKUP: html_response(), **gtex()})
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "ok"
    ids = data["dominant_isoforms"]["ensembl_ids"]
    assert ids["status"] == "unavailable" and "unavailable" in ids["message"]
    rows = {t["tissue"]: t for t in data["tissues"]}
    assert rows["Brain_Cortex"]["dominant_isoform"] == GTEX_A
    assert rows["Brain_Cortex"]["dominant_ensembl_current_id"] is None


# ------------------------------------------------------------------------------ the tool: refusals and not found


def test_a_gene_gtex_does_not_list_is_not_found_in_this_source(build, ctx):
    registry, router, _ = build(routes=gtex(ref=gtex_ref(None)))
    result = result_of(registry, ARGS, ctx)
    assert result.data["status"] == "not_found"
    assert "not found in this source" in result.data["message"].lower()
    assert "absent" not in result.content.lower() and "not expressed" not in result.content.lower()
    assert not requests_to(router, GTEX_GENE)


def test_no_gene_medians_is_not_found(build, ctx):
    registry, _, _ = build(routes=gtex(medians={}))
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "not_found" and "not found in this source" in data["message"].lower()
    assert data["evidence_tier"] == "database" and data["provenance"]["tool_version"] == TOOL_VERSION


def test_a_gtex_failure_on_the_medians_is_an_error_never_not_found(build, ctx):
    registry, _, _ = build(routes=gtex(isoforms={}) | {GTEX_GENE: html_response()})
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "error"
    assert "Nothing can be concluded" in data["message"]


def test_an_hgnc_id_hgnc_does_not_list_is_not_found(build, ctx):
    registry, router, _ = build(routes=gtex(), hgnc=())
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "not_found"
    assert not requests_to(router, "gtexportal.org")


def test_a_gene_without_an_ensembl_id_is_refused_before_gtex(build, ctx):
    registry, router, _ = build(routes=gtex(), hgnc=(tst1_hgnc(ensembl_id=None),))
    data = result_of(registry, ARGS, ctx).data
    assert data["status"] == "refused" and "no Ensembl gene id" in data["message"]
    assert not requests_to(router, "gtexportal.org")


@pytest.mark.parametrize(
    "arguments",
    [
        {"hgnc_id": "TST1", "dataset_id": "gtex_v10"},  # a symbol, never
        {"hgnc_id": "GBA1", "dataset_id": "gtex_v10"},
        {"hgnc_id": "ENSG00000000001", "dataset_id": "gtex_v10"},
        {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v9"},
        {"hgnc_id": "HGNC:1111", "dataset_id": "GTEX_V10"},
        {"hgnc_id": "HGNC:1111"},  # 15.13: dataset_id is required
        {"dataset_id": "gtex_v10"},
        {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10", "gencode_id": GENCODE},
        {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10", "symbol": "TST1"},
        {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10", "url": "https://gtexportal.org/api/v2/"},
        {"hgnc_id": ["HGNC:1111"], "dataset_id": "gtex_v10"},
        {"hgnc_id": "HGNC:1111\n", "dataset_id": "gtex_v10"},
    ],
)
def test_bad_ranking_arguments_are_rejected_before_the_tool_runs(build, ctx, monkeypatch, arguments):
    def must_not_run(*a, **k):
        raise AssertionError("the tool body ran")

    for target in ("resolve_gene_identity", "gtex_gencode_id", "median_gene_expression", "isoform_usage"):
        monkeypatch.setattr(tools_module, target, must_not_run)
    registry, router, hgnc_router = build(routes=gtex())
    result = registry.execute(RANK, arguments, ctx)
    assert result.ok is False and result.error_kind == "invalid_arguments", result.content
    assert router.requests == [] and hgnc_router.requests == []


# ------------------------------------------------------------------------------ budget and logging


def test_54_tissues_with_long_names_stay_inside_the_budget_and_parse_whole(build, ctx):
    tissues = {f"Brain_Region_With_A_Rather_Long_GTEx_Name_{i:02d}": float(100 - i) for i in range(54)}
    isoforms = {t: {GTEX_A: v, GTEX_B: v / 3} for t, v in tissues.items()}
    registry, _, _ = build(routes=gtex(tissues, isoforms))
    result = result_of(registry, ARGS, ctx)
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    parsed = json.loads(result.content)
    assert parsed["status"] == "ok"
    for key in ("evidence_tier", "licence", "commercial_use_ok", "provenance", "ranking_statistics"):
        assert key in parsed
    shown = len(parsed["tissues"]) + parsed.get("tissues_omitted", 0)
    assert shown == 54
    assert parsed["n_tissues"] == 54
    assert len(parsed["ranking_statistics"]["brain_ranks"]) == 54


def test_every_gtex_and_ensembl_step_is_logged_against_the_run(build, ctx):
    sink = MemorySink()
    registry, _, _ = build(routes=gtex(), logger_factory=lambda run_id: StepLogger(run_id, [sink]))
    result_of(registry, ARGS, ctx)
    names = [r.name for r in sink.records]
    for step in ("gtex_gencode_id", "gtex_median_gene_expression", "gtex_isoform_usage", "ensembl_lookup_gene"):
        assert step in names, names
    for record in sink.records:
        assert record.run_id == "run-59-tissues" and record.duration_ms >= 0 and record.inputs


# ------------------------------------------------------------------------------ ensembl_current_id beside GTEx ids


def test_isoform_usage_gtex_carries_current_ids_and_a_version_note(build, ctx):
    registry, _, _ = build(routes=gtex())
    result = registry.execute("isoform_usage_gtex", {**ARGS, "max_isoforms": 30}, ctx)
    data = result.data
    assert data["status"] == "ok", result.content
    current = {i["transcript_id"]: i["ensembl_current_id"] for i in data["isoforms"]}
    assert current == {GTEX_A: "ENST00000000001.3", GTEX_B: None}
    dominant = {d["tissue"]: d["dominant_ensembl_current_id"] for d in data["dominant_by_tissue"]}
    assert dominant == {"Brain_Cortex": "ENST00000000001.3", "Liver": None}
    assert "ensembl_current_id" in data["version_note"] and data["ensembl_ids"]["status"] == "ok"
    assert "ensembl_current_id" in registry.get("isoform_usage_gtex").description


def test_isoform_usage_gtex_reports_an_ensembl_failure_and_keeps_gtex_ids(build, ctx):
    registry, _, _ = build(routes={GENE_LOOKUP: html_response(), **gtex()})
    data = registry.execute("isoform_usage_gtex", {**ARGS, "max_isoforms": 30}, ctx).data
    assert data["status"] == "ok"
    assert data["ensembl_ids"]["status"] in ("error", "unavailable")
    assert "unavailable" in data["ensembl_ids"]["message"]
    assert all(i["ensembl_current_id"] is None for i in data["isoforms"])
    assert {i["transcript_id"] for i in data["isoforms"]} == {GTEX_A, GTEX_B}


def test_transcript_regions_still_refuses_the_gtex_version_and_says_what_to_pass(build, ctx):
    registry, router, _ = build(routes=gtex())
    data = registry.execute("get_transcript_regions", {"transcript_id": GTEX_A}, ctx).data
    assert data["status"] == "refused"
    assert "version 3" in data["message"]
    assert not requests_to(router, "/sequence/")
    # the current id (as ensembl_current_id gives it) and the unversioned id both work
    for target in ("ENST00000000001.3", "ENST00000000001"):
        assert registry.execute("get_transcript_regions", {"transcript_id": target}, ctx).data["status"] == "ok"
    field = TranscriptTarget.model_fields["transcript_id"].description
    assert "current" in field and "unversioned" in field and "ensembl_current_id" in field and "refused" in field
    description = registry.get("get_transcript_regions").description
    assert "current version" in description and "unversioned" in description
