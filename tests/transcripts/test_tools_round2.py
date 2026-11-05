"""The four piece-5.4 tools (contract 15.0, 15.4, 15.10, 15.11): fold_rna_region, mirna_seed_enrichment,
mirna_clip_interactions, isoform_usage_gtex.

Attacked: arguments rejected before the body runs; a fold window over the cap refused (status first, never
truncated); errors returned as results, never raised; licences (ViennaRNA False, miRBase True, a present
TargetScan file flips the seed result to False, ENCORI False, GTEx True); wording ("predicted structure",
"CLIP-supported interaction, not shown to regulate", never "regulates"/"targets"); GTEx descriptive, no p-values;
outputs inside the registry budget.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER, ToolRegistry
from bioagents.transcripts import fold as fold_module
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.mirna import TARGETSCAN_REQUIRED
from bioagents.transcripts.tools import BANNED_WORDS, TOOL_VERSION, make_transcript_tools
from tests.transcripts.helpers import (
    T1_UTR5,
    FakeEnsembl,
    Router,
    hgnc_routes,
    json_response,
    mane_routes,
    t1,
    t2,
    tst1_hgnc,
)
from tests.transcripts.mirna_helpers import (
    ENCORI_PATH,
    LET7A,
    MIR15A,
    MIR16,
    encori_by_target,
    encori_row,
    encori_tsv,
    make_test_mirna_client,
    mirbase_routes,
    text,
)

FROZEN_NOW = datetime(2026, 11, 3, 12, 0, 0, tzinfo=UTC)
T1_ID = "ENST00000000001"
GENE = "ENSG00000000001"
GTEX_REF = "gtexportal.org/api/v2/reference/gene"
GTEX_TX = "gtexportal.org/api/v2/expression/medianTranscriptExpression"
# Contract 15.13 made these fields required; the values are the defaults each description states.
FOLD = {"region": "utr5"}
SEED = {"max_rows": 25}
CLIP = {"clip_min_experiments": 1, "max_rows": 50}
GTEX = {"dataset_id": "gtex_v10", "max_isoforms": 30}
NEVER_WORDS = re.compile(r"\b(regulates|regulated by|targets|folds into|forms|not expressed|absent)\b", re.I)


def gtex_routes(rows: list[dict] | None = None, gencode: str | None = "ENSG00000000001.5") -> dict[str, Any]:
    ref = {"data": [{"gencodeId": gencode, "geneSymbol": "TST1"}]} if gencode else {"data": []}
    if rows is None:
        rows = [
            {"median": 30.0, "transcriptId": "ENST00000000001.2", "tissueSiteDetailId": "Brain_Cortex",
             "geneSymbol": "TST1", "gencodeId": gencode},
            {"median": 10.0, "transcriptId": "ENST00000000012.1", "tissueSiteDetailId": "Brain_Cortex",
             "geneSymbol": "TST1", "gencodeId": gencode},
            {"median": 2.0, "transcriptId": "ENST00000000001.2", "tissueSiteDetailId": "Liver",
             "geneSymbol": "TST1", "gencodeId": gencode},
            {"median": 8.0, "transcriptId": "ENST00000000012.1", "tissueSiteDetailId": "Liver",
             "geneSymbol": "TST1", "gencodeId": gencode},
        ]
    return {GTEX_REF: json_response(ref),
            GTEX_TX: json_response({"data": rows, "paging_info": {"numberOfPages": 1, "page": 0}})}


def encori_ok_rows() -> list[list[str]]:
    return [
        encori_row(MIR15A.accession, MIR15A.name, gene_id=GENE, gene_name="TST1", clip=5),
        encori_row(MIR16.accession, "hsa-miR-16", gene_id=GENE, gene_name="TST1", clip=2),  # renamed via MIMAT
        encori_row("MIMAT0077777", "hsa-miR-9999-3p", gene_id=GENE, gene_name="TST1"),  # unmapped, kept
        encori_row(LET7A.accession, LET7A.name, gene_id="ENSG00000000777", gene_name="TST1P"),  # other gene
    ]


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-r2", settings=Settings(fold_shuffles=5, mirna_shuffles=7))


@pytest.fixture
def build(make_client, make_identity_client, background_dir, fake_time):
    made = []

    def _build(*transcripts, gtex: dict | None = None, encori: Any = None, mirbase: dict | None = None,
               hgnc: tuple | None = None, settings: Settings | None = None, background=None):
        routes = FakeEnsembl(*(transcripts or (t1(),))).routes()
        routes.update(mane_routes())
        routes.update(gtex if gtex is not None else gtex_routes())
        http, ens_router = make_client(Router(routes))
        identity_http, hgnc_router = make_identity_client(
            Router(hgnc_routes(*(hgnc if hgnc is not None else (tst1_hgnc(prev_symbol=("OLD1",)),)))))
        mirna_routes = dict(mirbase if mirbase is not None else mirbase_routes())
        mirna_routes[ENCORI_PATH] = encori if encori is not None else encori_by_target(
            {"TST1": encori_tsv(encori_ok_rows())})
        mirna_router = Router(mirna_routes)
        mirna_http = make_test_mirna_client(mirna_router, fake_time)
        made.append(mirna_http)
        registry = ToolRegistry()
        for tool in make_transcript_tools(http, identity_http, background or background_dir, settings=settings,
                                          now=lambda: FROZEN_NOW, mirna_http=mirna_http):
            registry.register(tool)
        return registry, {"ens": ens_router, "hgnc": hgnc_router, "mirna": mirna_router}

    yield _build
    for client in made:
        client.close()


def call(registry, name, arguments, ctx):
    result = registry.execute(name, arguments, ctx)
    assert result.ok is True, result.content
    assert list(result.data)[:2] == ["status", "message"], list(result.data)[:3]
    return result


def data_of(registry, name, arguments, ctx) -> dict[str, Any]:
    return call(registry, name, arguments, ctx).data


# ------------------------------------------------------------------------------ rule 4


@pytest.mark.parametrize(
    "name, arguments",
    [
        # Each case carries the 15.13 required fields, so it is rejected only for its one deliberate defect.
        ("fold_rna_region", {"transcript_id": T1_ID, "region": "intron"}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "start": 1}),  # start without end
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "end": 5}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "start": 10, "end": 5}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "start": 0, "end": 5}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "start": "1", "end": "5"}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "start": 1.0, "end": 5.0}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "start": 1, "end": 200_001}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "window_max": 100_000}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "n_shuffles": 1}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "seed": 42}),
        ("fold_rna_region", {**FOLD, "transcript_id": T1_ID, "sequence": "ACGU" * 10}),
        ("fold_rna_region", {**FOLD, "hgnc_id": "HGNC:1111", "transcript_id": T1_ID}),
        ("mirna_seed_enrichment", {"transcript_id": T1_ID, "max_rows": 0}),
        ("mirna_seed_enrichment", {"transcript_id": T1_ID, "max_rows": 101}),
        ("mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID, "n_shuffles": 5}),
        ("mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID, "fdr": 0.5}),
        ("mirna_seed_enrichment", {**SEED, "transcript_id": "https://mirbase.org/download/CURRENT/mature.fa"}),
        ("mirna_seed_enrichment", {**SEED}),
        ("mirna_clip_interactions", {**CLIP, "hgnc_id": "GBA1"}),
        ("mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111", "clip_min_experiments": 0}),
        ("mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111", "clip_min_experiments": 51}),
        ("mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111", "max_rows": 201}),
        ("mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111", "symbol": "GBA"}),
        ("mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111", "url": "https://rnasysu.com/encori/api/"}),
        ("mirna_clip_interactions", {**CLIP, "transcript_id": T1_ID}),
        ("isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111", "dataset_id": "gtex_v9"}),
        ("isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111", "dataset_id": "GTEX_V10"}),
        ("isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111", "max_isoforms": 0}),
        ("isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111", "max_isoforms": 101}),
        ("isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111", "gencode_id": "ENSG00000000001"}),
        ("isoform_usage_gtex", {**GTEX, "hgnc_id": "ENSG00000000001"}),
        ("isoform_usage_gtex", None),
    ],
)
def test_bad_arguments_are_rejected_before_the_tool_runs(build, ctx, monkeypatch, name, arguments):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the tool body ran")

    for target in ("fold_region", "seed_enrichment", "encori_interactions", "isoform_usage", "load_mirbase",
                   "resolve_gene_identity", "transcript_regions", "gtex_gencode_id"):
        monkeypatch.setattr(tools_module, target, must_not_run)
    registry, routers = build()
    result = registry.execute(name, arguments, ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", result.content
    assert all(router.requests == [] for router in routers.values())


# ------------------------------------------------------------------------------ fold_rna_region


def test_fold_refuses_a_window_over_the_settings_cap_with_status_first(build, monkeypatch):
    def no_fold(*a, **k):
        raise AssertionError("folded a window over the cap")

    monkeypatch.setattr(fold_module, "mfe_and_ensemble", no_fold)
    registry, _ = build()
    ctx = ToolContext(run_id="r", settings=Settings(fold_window_max_nt=20, fold_shuffles=5))
    result = call(registry, "fold_rna_region", {"transcript_id": T1_ID, "region": "cdna"}, ctx)  # 44 nt
    data = result.data
    assert data["status"] == "refused" and data["refusal"] == "window_too_long"
    assert data["window_max_nt"] == 20
    assert "44" in data["message"] and "not truncated" in data["message"]
    assert result.content.startswith('{"status":"refused","message":')
    assert "prediction" not in data and "shuffle_test" not in data
    assert data["evidence_tier"] == "computational_prediction"
    assert data["commercial_use_ok"] is False and "ViennaRNA" in data["licence"]
    assert data["provenance"]["tool_version"] == TOOL_VERSION


def test_fold_with_real_vienna_is_a_labelled_seeded_prediction(build, ctx):
    registry, _ = build()
    data = data_of(registry, "fold_rna_region", {"transcript_id": T1_ID, "region": "utr5"}, ctx)
    assert data["status"] == "ok"
    assert data["message"].lower().startswith("predicted structure")
    assert data["evidence_tier"] == "computational_prediction" and data["derived_from"] == "database"
    assert data["commercial_use_ok"] is False and "ViennaRNA" in data["licence"]
    assert data["window"]["length_nt"] == len(T1_UTR5)
    assert len(data["prediction"]["dot_bracket"]) == len(T1_UTR5)
    test = data["shuffle_test"]
    assert test["n_shuffles"] == 5 and test["seed"] == 0
    assert test["empirical_p"] == (test["k_as_or_more_stable"] + 1) / 6
    assert "(k + 1) / (N + 1)" in test["p_definition"]
    assert data["provenance"]["parameters"]["seed"] == 0
    assert data["provenance"]["parameters"]["window_max_nt"] == 800
    assert "predicted structure" in data["note"].lower()
    content = json.dumps(data)
    assert not NEVER_WORDS.search(content) and not BANNED_WORDS.search(content)


def test_fold_window_selects_exactly_the_requested_slice(build, ctx, monkeypatch):
    seen: list[str] = []
    real = tools_module.fold_region

    def capture(seq, region, **kw):
        seen.append(seq)
        return real(seq, region, **kw)

    monkeypatch.setattr(tools_module, "fold_region", capture)
    registry, _ = build()
    data = data_of(registry, "fold_rna_region", {"transcript_id": T1_ID, "region": "utr5", "start": 3, "end": 14},
                   ctx)
    assert seen == [T1_UTR5[2:14]]
    assert data["window"] == {"start": 3, "end": 14, "length_nt": 12, "coordinates": "1-based, inclusive, within the region"}


def test_fold_window_off_the_end_of_the_region_is_refused(build, ctx):
    registry, _ = build()
    data = data_of(registry, "fold_rna_region", {"transcript_id": T1_ID, "region": "utr3", "start": 1, "end": 11},
                   ctx)
    assert data["status"] == "refused"
    assert "10 nt" in data["message"]


def test_fold_of_a_region_too_short_is_refused_not_an_exception(build, ctx):
    registry, _ = build(t2())
    data = data_of(registry, "fold_rna_region", {"transcript_id": "ENST00000000002", "region": "utr5"}, ctx)
    assert data["status"] == "refused"


def test_fold_after_a_translation_mismatch_is_refused(build, ctx):
    registry, _ = build(t1(protein="MAKEV"))
    data = data_of(registry, "fold_rna_region", {**FOLD, "transcript_id": T1_ID}, ctx)
    assert data["status"] == "refused" and data["refusal"] == "translation_mismatch"
    assert data["commercial_use_ok"] is False


# ------------------------------------------------------------------------------ mirna_seed_enrichment


def test_seed_enrichment_ok_carries_tier_licence_and_status_first(build, ctx):
    registry, _ = build()
    result = call(registry, "mirna_seed_enrichment", {"transcript_id": T1_ID, "max_rows": 5}, ctx)
    data = result.data
    assert data["status"] == "ok"
    assert data["evidence_tier"] == "computational_prediction" and data["derived_from"] == "database"
    assert "miRBase" in data["licence"] and data["commercial_use_ok"] is True
    assert data["targetscan"]["available"] is False
    assert "predicted seed matches" in data["message"]
    assert data["provenance"]["parameters"]["mirbase_sha256"]
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    assert len(data["lowest_p"]) <= 5
    assert not NEVER_WORDS.search(result.content) and not BANNED_WORDS.search(result.content)


def test_seed_enrichment_uses_settings_mirna_shuffles(build, ctx):
    # Contract 15.11: the seed test's shuffles come from Settings.mirna_shuffles (here 7), not fold_shuffles (5).
    registry, _ = build()
    data = data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID}, ctx)
    assert data["n_shuffles"] == 7
    assert data["provenance"]["parameters"]["n_shuffles"] == 7


def _place_targetscan(directory, header: list[str], rows: list[list[str]]) -> None:
    folder = directory / "targetscan"
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header)] + ["\t".join(r) for r in rows]
    (folder / "Conserved_Site_Context_Scores.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_present_targetscan_file_flips_commercial_use_to_false(build, ctx, background_dir):
    _place_targetscan(background_dir, list(TARGETSCAN_REQUIRED),
                      [[f"{T1_ID}.3", "9606", MIR15A.name, "8mer", "-0.45"]])
    registry, _ = build()
    data = data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID}, ctx)
    assert data["status"] == "ok"
    assert data["targetscan"]["available"] is True
    assert data["commercial_use_ok"] is False
    assert "TargetScan" in data["licence"]


def test_a_targetscan_file_with_an_unexpected_header_is_unavailable_and_changes_nothing(build, ctx, background_dir):
    _place_targetscan(background_dir, ["Transcript", "Tax", "miR", "Type", "score"],
                      [[f"{T1_ID}.3", "9606", MIR15A.name, "8mer", "-0.45"]])
    registry, _ = build()
    data = data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID}, ctx)
    assert data["targetscan"]["available"] is False and "header" in data["targetscan"]["reason"]
    assert data["commercial_use_ok"] is True


def test_a_mirbase_that_is_not_23_1_is_an_error_result_not_an_exception(build, ctx):
    registry, _ = build(mirbase=mirbase_routes(release="24.0"))
    data = data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID}, ctx)
    assert data["status"] == "error"
    assert "24.0" in data["message"]
    assert data["evidence_tier"] == "computational_prediction"
    assert "licence" in data and data["provenance"]["tool_version"] == TOOL_VERSION


def test_mirbase_unreachable_is_an_error_result(build, ctx):
    registry, _ = build(mirbase={"mirbase.org/download/CURRENT/": httpx.Response(503)})
    data = data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID}, ctx)
    assert data["status"] == "error"
    assert "Nothing can be concluded" in data["message"]


def test_a_3_utr_too_short_for_a_seed_is_refused(build, ctx):
    registry, _ = build(t2())  # T2's 3' UTR is CCC
    data = data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": "ENST00000000002"}, ctx)
    assert data["status"] == "refused"


# ------------------------------------------------------------------------------ mirna_clip_interactions


def test_clip_interactions_are_database_with_the_clip_note_and_never_regulation_wording(build, ctx):
    registry, routers = build()
    result = call(registry, "mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111"}, ctx)
    data = result.data
    assert data["status"] == "ok"
    assert data["evidence_tier"] == "database" and "derived_from" not in data
    assert data["commercial_use_ok"] is False and "ENCORI" in data["licence"]
    assert "CLIP-supported interaction, not shown to regulate" in data["message"]
    assert "CLIP-supported interaction, not shown to regulate" in data["note"]
    assert not NEVER_WORDS.search(result.content), NEVER_WORDS.search(result.content)
    assert not BANNED_WORDS.search(result.content)
    assert data["other_gene_rows"] == 1
    assert data["n_sites"] == 3 and data["n_mirnas"] == 3
    assert data["unmapped_names"] == ["hsa-miR-9999-3p"] and data["n_unmapped"] == 1
    assert data["renamed_to_mirbase"] == {"hsa-miR-16": MIR16.name}
    assert {m["encori_name"] for m in data["mirnas"]} == {MIR15A.name, "hsa-miR-16", "hsa-miR-9999-3p"}
    unmapped = next(m for m in data["mirnas"] if m["encori_name"] == "hsa-miR-9999-3p")
    assert unmapped["mapped"] is False and unmapped["mirbase_name"] is None
    assert data["mirbase_release"] == "23.1"
    assert data["provenance"]["parameters"]["symbol_queried"] == "TST1"


def test_clip_falls_back_to_a_previous_symbol(build, ctx):
    registry, routers = build(encori=encori_by_target({"OLD1": encori_tsv(encori_ok_rows())}))
    data = data_of(registry, "mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111"}, ctx)
    assert data["status"] == "ok" and data["symbol_queried"] == "OLD1"
    assert data["provenance"]["parameters"]["symbols_tried"] == ["TST1", "OLD1"]


def test_clip_not_found_is_never_worded_as_absence(build, ctx):
    registry, _ = build(encori=encori_by_target({"TST1": encori_tsv()}))
    result = call(registry, "mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111"}, ctx)
    assert result.data["status"] == "not_found"
    assert "not found in this source" in result.data["message"].lower()
    assert not NEVER_WORDS.search(result.content)
    assert result.data["commercial_use_ok"] is False


@pytest.mark.parametrize(
    "encori",
    [
        text(encori_tsv(encori_ok_rows(), header=["miRNAid", "miRNAName", "geneID"])),  # wrong header
        httpx.Response(503),  # unreachable after retries
        httpx.Response(400),
        text("<html>maintenance</html>"),
    ],
)
def test_clip_failures_are_error_results_never_exceptions(build, ctx, encori):
    registry, _ = build(encori=encori)
    result = call(registry, "mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111"}, ctx)
    data = result.data
    assert data["status"] == "error"
    assert data["evidence_tier"] == "database" and data["commercial_use_ok"] is False
    assert data["provenance"]["tool_version"] == TOOL_VERSION
    assert "Traceback" not in result.content


def test_clip_with_hundreds_of_mirnas_stays_in_budget_with_status_first(build, ctx):
    rows = [encori_row(f"MIMAT08{i:05d}", f"hsa-miR-x{i}-5p", gene_id=GENE, gene_name="TST1",
                       cell="HEK293," * 40) for i in range(400)]
    registry, _ = build(encori=encori_by_target({"TST1": encori_tsv(rows)}))
    result = call(registry, "mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111", "max_rows": 200}, ctx)
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    parsed = json.loads(result.content)
    assert parsed["status"] == "ok"
    assert parsed["n_unmapped"] == 400  # every unmapped name counted ...
    assert len(parsed["unmapped_names"]) + parsed["unmapped_beyond_200"] == 400  # ... and none silently lost
    assert len(parsed["mirnas"]) + parsed.get("mirnas_omitted", 0) == 200


# ------------------------------------------------------------------------------ isoform_usage_gtex


def test_isoform_usage_is_descriptive_healthy_donors_with_no_p_values(build, ctx):
    registry, _ = build()
    result = call(registry, "isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111"}, ctx)
    data = result.data
    assert data["status"] == "ok"
    assert "healthy post-mortem donors" in data["message"] and "no p-values" in data["message"]
    assert "healthy post-mortem donors" in data["donors"]
    assert data["evidence_tier"] == "database"
    assert data["commercial_use_ok"] is True and "GTEx" in data["licence"]
    assert all(item["statistics_tier"] == "computational_prediction" for item in data["isoforms"])
    assert data["gencode_id"] == "ENSG00000000001.5"
    assert data["brain_switch"]["switch"] is True
    lowered = result.content.lower()
    for word in ("p_value", "pvalue", "q_value", "significan", "\"p\":"):
        assert word not in lowered
    assert not NEVER_WORDS.search(result.content) and not BANNED_WORDS.search(result.content)


def test_isoform_usage_when_gtex_has_no_versioned_id_is_not_found(build, ctx):
    registry, routers = build(gtex=gtex_routes(gencode=None))
    result = call(registry, "isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111"}, ctx)
    assert result.data["status"] == "not_found"
    assert "not found in this source" in result.data["message"].lower()
    assert not any("medianTranscriptExpression" in t for t in routers["ens"].targets)
    assert not NEVER_WORDS.search(result.content)


def test_isoform_usage_when_gtex_lists_no_transcripts_is_not_found(build, ctx):
    registry, _ = build(gtex=gtex_routes(rows=[]))
    result = call(registry, "isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111"}, ctx)
    assert result.data["status"] == "not_found"
    assert not NEVER_WORDS.search(result.content)


def test_isoform_usage_gtex_down_is_an_error_result(build, ctx):
    registry, _ = build(gtex={GTEX_REF: httpx.Response(503), GTEX_TX: httpx.Response(503)})
    data = data_of(registry, "isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111"}, ctx)
    assert data["status"] == "error"
    assert data["evidence_tier"] == "database" and "licence" in data and "provenance" in data


# ------------------------------------------------------------------------------ licences in one table


def test_licence_flags_per_tool(build, ctx, background_dir):
    registry, _ = build()
    flags = {
        "fold_rna_region": data_of(registry, "fold_rna_region", {**FOLD, "transcript_id": T1_ID},
                                   ctx)["commercial_use_ok"],
        "mirna_seed_enrichment": data_of(registry, "mirna_seed_enrichment", {**SEED, "transcript_id": T1_ID},
                                         ctx)["commercial_use_ok"],
        "mirna_clip_interactions": data_of(registry, "mirna_clip_interactions", {**CLIP, "hgnc_id": "HGNC:1111"},
                                           ctx)["commercial_use_ok"],
        "isoform_usage_gtex": data_of(registry, "isoform_usage_gtex", {**GTEX, "hgnc_id": "HGNC:1111"},
                                      ctx)["commercial_use_ok"],
    }
    assert flags == {"fold_rna_region": False, "mirna_seed_enrichment": True, "mirna_clip_interactions": False,
                     "isoform_usage_gtex": True}


def test_the_mirna_client_reaches_only_its_own_hosts(fake_time):
    router = Router({})
    http = make_test_mirna_client(router, fake_time)
    try:
        for url in ("https://rest.ensembl.org/info/software", "http://rnasysu.com/encori/api/miRNATarget/",
                    "https://evil.example.com/mature.fa"):
            with pytest.raises(ValueError):
                http.get_text(url)
    finally:
        http.close()
    assert router.requests == []
