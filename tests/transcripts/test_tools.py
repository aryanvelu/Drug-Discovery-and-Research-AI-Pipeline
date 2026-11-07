"""The four model-callable transcript tools (contract 15.0, 15.3, 15.8; rules 4, 5, 6).

Attacked here: arguments rejected before the body runs; sequences never dumped whole, even for a 100 kb
transcript; tiers (database facts, computational_prediction statistics and candidate ORFs with
derived_from); licence, commercial_use_ok, gene_model_version and provenance on every result; refusals
serialised first so a cut cannot hide them; "not found in this source" never worded as absence; banned words.
"""
from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER, ToolRegistry
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.models import COMBINED_LICENCE
from bioagents.transcripts.tools import BANNED_WORDS, TOOL_VERSION, check_wording, make_transcript_tools
from tests.transcripts.helpers import (
    GENE_MODEL_VERSION,
    T1_CDS,
    FakeEnsembl,
    FakeTranscript,
    Router,
    hgnc_routes,
    mane_routes,
    mane_row,
    standard_rows,
    summary_text,
    t1,
    tst1_hgnc,
)
from tests.tools.strict_helpers import assert_strict_within_budget

FROZEN_NOW = datetime(2026, 11, 3, 12, 0, 0, tzinfo=UTC)
TOOL_NAMES = [
    "list_transcripts", "get_transcript_regions", "transcript_sequence_stats", "find_orfs",
    # piece 5.4 (contract 15.4)
    "fold_rna_region", "mirna_seed_enrichment", "mirna_clip_interactions", "isoform_usage_gtex",
    # piece 5.9 (contract 17.3)
    "tissue_expression_ranking", "map_variant_to_isoforms",
]
T1_ID = "ENST00000000001"
# Contract 15.13 made every find_orfs option required; these are the defaults its descriptions state.
ORF_DEFAULTS = {"min_aa": 10, "start_codons": ["ATG"], "region": "all", "max_orfs": 50}


def orf(**arguments: Any) -> dict[str, Any]:
    """find_orfs arguments: the stated defaults, overridden by what the test sets deliberately."""
    return {**ORF_DEFAULTS, **arguments}


def big_transcript() -> FakeTranscript:
    """A 100 kb transcript: random 3' UTR (fixed seed), T1's CDS, which occurs once."""
    rng = random.Random(7)
    utr3 = "".join(rng.choice("ACGT") for _ in range(100_000))
    utr5 = "GACTGACTGACCGCCACC"
    assert (utr5 + T1_CDS + utr3).count(T1_CDS) == 1
    return FakeTranscript(stable_id="ENST00000000099", version=1, utr5=utr5, cds=T1_CDS, utr3=utr3,
                          gene_id="ENSG00000000099")


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-1")


@pytest.fixture
def build(make_client, make_identity_client, background_dir):
    """Factory: build(transcripts=..., summary=..., hgnc=..., logger_factory=...) -> (registry, ens, hgnc)."""

    def _build(
        *transcripts: FakeTranscript,
        summary: str | None = None,
        hgnc: tuple[dict[str, Any], ...] | None = None,
        logger_factory=None,
        settings: Settings | None = None,
    ):
        fake = FakeEnsembl(*(transcripts or (t1(),)))
        routes = fake.routes()
        routes.update(mane_routes(summary=summary))
        http, ens_router = make_client(Router(routes))
        identity_http, hgnc_router = make_identity_client(Router(hgnc_routes(*(hgnc if hgnc is not None else
                                                                              (tst1_hgnc(),)))))
        registry = ToolRegistry()
        for tool in make_transcript_tools(http, identity_http, background_dir, settings=settings,
                                          logger_factory=logger_factory, now=lambda: FROZEN_NOW):
            registry.register(tool)
        return registry, ens_router, hgnc_router

    return _build


def run(registry, name: str, arguments: Any, ctx: ToolContext):
    result = registry.execute(name, arguments, ctx)
    return result


def ok_data(registry, name, arguments, ctx) -> dict[str, Any]:
    result = run(registry, name, arguments, ctx)
    assert result.ok is True, result.content
    assert result.data["status"] == "ok", result.content
    return result.data


# ------------------------------------------------------------------------------------ registration


def test_the_ten_tools_register_with_strict_schemas_and_timeouts(build):
    registry, _, _ = build()
    specs = registry.specs()
    assert [spec.name for spec in specs] == TOOL_NAMES
    assert len(specs) == len(TOOL_NAMES) == 10
    for spec in specs:
        assert spec.input_schema["additionalProperties"] is False
    # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
    assert_strict_within_budget(specs)
    for name in TOOL_NAMES:
        tool = registry.get(name)
        assert tool.input_model.model_config["extra"] == "forbid"
        assert tool.timeout_s >= 300.0
    # Contract 15.13: the two piece-5.9 tools have no optional parameter (every field is required).
    for name in ("tissue_expression_ranking", "map_variant_to_isoforms"):
        schema = registry.get(name).input_model.model_json_schema()
        assert set(schema.get("required", [])) == set(schema["properties"]), name


# ------------------------------------------------------------------- validation before the body runs


@pytest.mark.parametrize(
    "name, arguments",
    [
        # both ids / neither id
        ("get_transcript_regions", {"hgnc_id": "HGNC:1111", "transcript_id": T1_ID}),
        ("transcript_sequence_stats", {"hgnc_id": "HGNC:1111", "transcript_id": T1_ID}),
        ("find_orfs", orf(hgnc_id="HGNC:1111", transcript_id=T1_ID)),
        ("get_transcript_regions", {}),
        ("transcript_sequence_stats", {}),
        ("find_orfs", orf(min_aa=5)),
        ("get_transcript_regions", {"hgnc_id": None, "transcript_id": None}),
        # URLs, symbols, paths
        ("get_transcript_regions", {"transcript_id": "https://rest.ensembl.org/sequence/id/ENST00000000001"}),
        ("get_transcript_regions", {"hgnc_id": "https://rest.genenames.org/fetch/hgnc_id/HGNC:1111"}),
        ("get_transcript_regions", {"hgnc_id": "GBA1"}),
        ("list_transcripts", {"hgnc_id": "APOE"}),
        ("list_transcripts", {"hgnc_id": "4177"}),
        ("transcript_sequence_stats", {"transcript_id": "../../etc/passwd"}),
        # bad ENST patterns
        ("get_transcript_regions", {"transcript_id": "ENST0000000001"}),  # 10 digits
        ("get_transcript_regions", {"transcript_id": "ENST000000000011"}),  # 12 digits
        ("get_transcript_regions", {"transcript_id": "ENSG00000000001"}),
        ("get_transcript_regions", {"transcript_id": "enst00000000001"}),
        ("get_transcript_regions", {"transcript_id": "ENST00000000001.x"}),
        ("get_transcript_regions", {"transcript_id": "ENST00000000001."}),
        ("get_transcript_regions", {"transcript_id": "ENST00000000001\n"}),
        ("get_transcript_regions", {"transcript_id": " ENST00000000001"}),
        ("get_transcript_regions", {"hgnc_id": "HGNC:1111\n"}),
        ("get_transcript_regions", {"transcript_id": 1}),
        ("get_transcript_regions", {"transcript_id": ["ENST00000000001"]}),
        # disallowed start codons
        ("find_orfs", orf(transcript_id=T1_ID, start_codons=["AAA"])),
        ("find_orfs", orf(transcript_id=T1_ID, start_codons=["atg"])),
        ("find_orfs", orf(transcript_id=T1_ID, start_codons=["ATG|CTG"])),
        ("find_orfs", orf(transcript_id=T1_ID, start_codons=[])),
        ("find_orfs", orf(transcript_id=T1_ID, start_codons="ATG")),
        ("find_orfs", orf(transcript_id=T1_ID, start_codons=["ATG"] * 6)),
        # out-of-range or wrongly typed numbers
        ("find_orfs", orf(transcript_id=T1_ID, min_aa=0)),
        ("find_orfs", orf(transcript_id=T1_ID, min_aa=-3)),
        ("find_orfs", orf(transcript_id=T1_ID, min_aa=5001)),
        ("find_orfs", orf(transcript_id=T1_ID, min_aa="10")),
        ("find_orfs", orf(transcript_id=T1_ID, min_aa=10.0)),
        ("find_orfs", orf(transcript_id=T1_ID, min_aa=True)),
        ("find_orfs", orf(transcript_id=T1_ID, max_orfs=0)),
        ("find_orfs", orf(transcript_id=T1_ID, max_orfs=201)),
        ("find_orfs", orf(transcript_id=T1_ID, region="intron")),
        # unknown fields and non-objects
        ("get_transcript_regions", {"transcript_id": T1_ID, "url": "https://evil.example.com"}),
        ("list_transcripts", {"hgnc_id": "HGNC:1111", "transcript_id": T1_ID}),
        ("transcript_sequence_stats", {"transcript_id": T1_ID, "background_dir": "/tmp"}),
        ("list_transcripts", "HGNC:1111"),
        ("find_orfs", None),
    ],
)
def test_bad_arguments_are_rejected_before_the_tool_runs(build, ctx, monkeypatch, name, arguments):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the tool body ran")

    monkeypatch.setattr(tools_module, "build_background", must_not_run)
    monkeypatch.setattr(tools_module, "transcript_regions", must_not_run)
    monkeypatch.setattr(tools_module, "resolve_gene_identity", must_not_run)
    registry, ens_router, hgnc_router = build()
    result = registry.execute(name, arguments, ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", result.content
    assert ens_router.requests == [] and hgnc_router.requests == []
    assert "Traceback" not in result.content


@pytest.mark.parametrize(
    "arguments",
    [
        orf(transcript_id=T1_ID, min_aa=1, max_orfs=1),
        orf(transcript_id=T1_ID, min_aa=5000, max_orfs=200),
        orf(transcript_id=f"{T1_ID}.3", start_codons=["ATG", "CTG", "GTG", "TTG", "ACG"]),
        orf(transcript_id=T1_ID, region="overlapping"),
    ],
)
def test_arguments_at_the_edges_are_accepted(build, ctx, arguments):
    registry, _, _ = build()
    ok_data(registry, "find_orfs", arguments, ctx)


# -------------------------------------------------------------------------- get_transcript_regions


def test_regions_report_lengths_positions_and_previews_with_mane_status(build, ctx):
    registry, _, hgnc_router = build()
    data = ok_data(registry, "get_transcript_regions", {"transcript_id": T1_ID}, ctx)
    assert list(data)[:2] == ["status", "message"]
    assert data["transcript_id"] == "ENST00000000001.3"
    assert data["mane_status"] == "MANE Select"
    assert data["refseq_match"] == "NM_000001.1"
    assert data["lengths"] == {"cdna_nt": 44, "utr5_nt": 16, "cds_nt": 18, "utr3_nt": 10, "protein_aa": 5}
    assert data["cds_position"]["start"] == 17 and data["cds_position"]["end"] == 34
    assert "1-based" in data["cds_position"]["coordinates"]
    assert data["gene_model_version"] == GENE_MODEL_VERSION
    assert data["evidence_tier"] == "database"
    assert "derived_from" not in data
    assert any("translation check passed" in check for check in data["checks"])
    assert hgnc_router.requests == []  # a transcript id needs no gene resolution


def test_an_hgnc_id_defaults_to_the_mane_select_transcript(build, ctx):
    registry, ens_router, hgnc_router = build()
    data = ok_data(registry, "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, ctx)
    assert data["transcript_id"] == "ENST00000000001.3"
    assert data["mane_status"] == "MANE Select"
    assert any("genenames" in target for target in hgnc_router.targets)


def test_a_transcript_whose_version_mane_does_not_name_is_not_called_mane_select(build, ctx):
    summary = summary_text(mane_row("ENST00000000001.2"))
    registry, _, _ = build(summary=summary)
    data = ok_data(registry, "get_transcript_regions", {"transcript_id": T1_ID}, ctx)
    assert data["mane_status"] is None
    assert data["refseq_match"] is None
    assert "ENST00000000001.2" in data["mane_note"]


def test_an_hgnc_default_whose_mane_version_ensembl_no_longer_serves_is_refused(build, ctx):
    registry, ens_router, _ = build(summary=summary_text(mane_row("ENST00000000001.2")))
    result = run(registry, "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, ctx)
    assert result.ok is True
    assert result.data["status"] == "refused"
    assert "version 3" in result.data["message"]
    assert not any("/sequence/" in target for target in ens_router.targets)


# ---------------------------------------------------------------------------- refusals and not found


def test_a_translation_mismatch_is_refused_first_and_logged_as_a_guard(build, ctx):
    sink = MemorySink()
    registry, _, _ = build(t1(protein="MAKEV"), logger_factory=lambda run_id: StepLogger(run_id, [sink]))
    for name in ("get_transcript_regions", "transcript_sequence_stats", "find_orfs"):
        args = orf(transcript_id=T1_ID) if name == "find_orfs" else {"transcript_id": T1_ID}
        result = run(registry, name, args, ctx)
        assert result.ok is True
        data = result.data
        assert list(data)[:2] == ["status", "message"]
        assert data["status"] == "refused"
        assert data["refusal"] == "translation_mismatch"
        assert "residue 5 (L vs V)" in data["message"]
        # status and reason come first, so even a hard cut of the text keeps them
        head = result.content[:300]
        assert head.startswith('{"status":"refused","message":')
        assert "residue 5" in head
        assert "lengths" not in data and "previews" not in data
    guards = [r for r in sink.records if r.kind == "guard" and r.name == "translation_guard"]
    assert len(guards) == 3
    assert all("translation mismatch" in (g.error or "") for g in guards)
    assert all(g.run_id == "run-1" and g.inputs["transcript_id"] == T1_ID for g in guards)


def test_a_refusal_never_triggers_the_background_build(build, ctx, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("background built for a refused transcript")

    monkeypatch.setattr(tools_module, "build_background", must_not_run)
    registry, _, _ = build(t1(protein="MAKEV"))
    for name in ("transcript_sequence_stats", "find_orfs"):
        args = orf(transcript_id=T1_ID) if name == "find_orfs" else {"transcript_id": T1_ID}
        assert run(registry, name, args, ctx).data["status"] == "refused"


def test_a_selenoprotein_is_accepted_by_the_tools_only_where_the_protein_has_u(build, ctx):
    # Contract 15.9: Sec accepted at TGA only where Ensembl's protein has U; flagged on the output.
    seleno = t1(stable_id="ENST00000000004", version=1, utr5="AAAAAA", cds="ATGTGAGCCTAA", utr3="A",
                protein="MUA")
    registry, _, _ = build(seleno)
    data = ok_data(registry, "get_transcript_regions", {"transcript_id": "ENST00000000004"}, ctx)
    assert data["selenoprotein"] is True
    assert data["sec_residues"] == [2]  # 1-based residue of the TGA read as Sec
    assert "selenocysteine" in data["sec_note"].lower()
    assert data["non_atg_start"] is False
    assert any("selenocysteine" in check for check in data["checks"])
    # TGA where the protein has anything else: still refused as a translation mismatch
    not_sec = t1(stable_id="ENST00000000004", version=1, utr5="AAAAAA", cds="ATGTGAGCCTAA", utr3="A",
                 protein="MWA")
    registry2, _, _ = build(not_sec)
    refused = run(registry2, "get_transcript_regions", {"transcript_id": "ENST00000000004"}, ctx).data
    assert refused["status"] == "refused"
    assert refused["refusal"] == "translation_mismatch"
    assert "residue 2 (* vs W)" in refused["message"]
    assert "selenoprotein" not in refused and "sec_residues" not in refused


def test_an_ensembl_400_is_not_found_in_this_source_never_absent(build, ctx):
    registry, _, _ = build()
    for name in ("get_transcript_regions", "transcript_sequence_stats", "find_orfs"):
        target = {"transcript_id": "ENST00000000077"}
        result = run(registry, name, orf(**target) if name == "find_orfs" else target, ctx)
        data = result.data
        assert data["status"] == "not_found"
        assert "not found in this source" in data["message"].lower()
        assert "absent" not in result.content.lower()


def test_a_requested_version_differing_from_the_served_one_is_refused(build, ctx):
    registry, ens_router, _ = build()
    data = run(registry, "get_transcript_regions", {"transcript_id": "ENST00000000001.2"}, ctx).data
    assert data["status"] == "refused"
    assert "version 3" in data["message"]
    assert not any("/sequence/" in target for target in ens_router.targets)


def test_a_non_coding_transcript_is_refused(build, ctx):
    noncoding = t1(stable_id="ENST00000000012", version=2, coding=False, biotype="retained_intron",
                   utr5="ACGTACGT", cds="", utr3="")
    registry, _, _ = build(noncoding)
    for name in ("get_transcript_regions", "transcript_sequence_stats", "find_orfs"):
        target = {"transcript_id": "ENST00000000012"}
        data = run(registry, name, orf(**target) if name == "find_orfs" else target, ctx).data
        assert data["status"] == "refused"
        assert "no annotated CDS" in data["message"]


def test_an_hgnc_id_hgnc_does_not_list_is_not_found(build, ctx):
    registry, ens_router, _ = build(hgnc=())
    for name, args in (("list_transcripts", {"hgnc_id": "HGNC:1111"}),
                       ("get_transcript_regions", {"hgnc_id": "HGNC:1111"})):
        result = run(registry, name, args, ctx)
        assert result.data["status"] == "not_found"
        assert "not found in this source" in result.data["message"].lower()
        assert "absent" not in result.content.lower()
    assert not any("/lookup/" in target for target in ens_router.targets)


def test_a_gene_without_a_mane_select_row_is_not_found_and_points_to_list_transcripts(build, ctx):
    registry, _, _ = build(summary=summary_text(*standard_rows()[1:2]))  # only TST2's row
    data = run(registry, "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, ctx).data
    assert data["status"] == "not_found"
    assert "list_transcripts" in data["message"]
    assert "not found in this source" in data["message"].lower()


def test_a_mane_gene_differing_from_hgnc_s_is_refused(build, ctx):
    summary = summary_text(mane_row("ENST00000000001.3", ensembl_gene="ENSG00000000999.1"))
    registry, ens_router, _ = build(summary=summary)
    data = run(registry, "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, ctx).data
    assert data["status"] == "refused"
    assert "ENSG00000000999" in data["message"] and "ENSG00000000001" in data["message"]
    assert not any("/lookup/" in target for target in ens_router.targets)


def test_a_gene_with_two_mane_select_rows_is_refused_without_picking_one(build, ctx):
    summary = summary_text(mane_row("ENST00000000001.3"), mane_row("ENST00000000021.1"))
    registry, ens_router, _ = build(summary=summary)
    result = run(registry, "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, ctx)
    if result.ok:
        assert result.data["status"] == "refused", result.content
    else:
        assert "MANE Select" in result.content
    assert not any("/lookup/" in target or "/sequence/" in target for target in ens_router.targets)


def test_an_hgnc_answer_for_a_different_gene_is_not_used(build, ctx):
    registry, ens_router, _ = build(hgnc=(tst1_hgnc(hgnc_id="HGNC:2222", symbol="TST2"),))
    result = run(registry, "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, ctx)
    if result.ok:
        assert result.data["status"] in ("refused", "not_found"), result.content
    else:
        assert "HGNC:2222" in result.content
    assert not any("/lookup/" in target for target in ens_router.targets)


def test_a_mane_readme_that_is_not_v1_5_stops_the_tool(build, ctx, make_client, make_identity_client,
                                                       background_dir):
    routes = FakeEnsembl(t1()).routes()
    routes.update(mane_routes(readme="MANE Version\t1.4\nEnsembl Release\t112\n"))
    http, _ = make_client(Router(routes))
    identity_http, _ = make_identity_client(Router(hgnc_routes(tst1_hgnc())))
    registry = ToolRegistry()
    for tool in make_transcript_tools(http, identity_http, background_dir, now=lambda: FROZEN_NOW):
        registry.register(tool)
    result = run(registry, "get_transcript_regions", {"transcript_id": T1_ID}, ctx)
    # Not just "some failure": the run must stop for the MANE release mismatch itself, and say so.
    assert result.ok is True, result.content
    assert result.data["status"] == "refused", result.content
    assert result.data["message"] == "MANE README reports version '1.4', expected 1.5"
    assert result.data["gene_model_version"].startswith("unknown")  # never labelled with the wrong release
    assert "utr5" not in result.content.lower() and "translation check" not in result.content


# ------------------------------------------------------------------------ transcript_sequence_stats


def test_stats_are_predictions_compared_with_the_background_by_mid_rank(build, ctx, background):
    registry, _, _ = build()
    data = ok_data(registry, "transcript_sequence_stats", {"transcript_id": T1_ID}, ctx)
    assert data["evidence_tier"] == "computational_prediction"
    assert data["derived_from"] == "database"
    assert data["sequence_facts"]["tier"] == "database"
    facts = data["sequence_facts"]
    assert (facts["utr5_len"], facts["utr3_len"], facts["cds_len"]) == (16, 10, 18)
    assert facts["utr5_gc"] == pytest.approx(0.625)
    assert facts["utr3_gc"] == pytest.approx(0.6)
    assert facts["cds_gc"] == pytest.approx(7 / 18)
    assert data["codon_usage"]["gc3"] == pytest.approx(0.6)
    assert data["codon_usage"]["cai"] == pytest.approx(1.0)
    assert data["codon_usage"]["enc"] is None
    assert data["translation_start"]["uorf_count"] == 1
    assert data["translation_start"]["uatg_count"] == 1
    assert data["translation_start"]["kozak_score"] == pytest.approx(background.features["kozak_score"][0])
    # background of T1 and T2: a two-value background puts T1 at 25, 50 or 75 by mid-rank
    assert data["percentiles"] == {
        "utr5_len": 75.0, "utr5_gc": 25.0, "utr3_len": 75.0, "utr3_gc": 25.0, "cds_gc": 25.0, "gc3": 25.0,
        "cai": 50.0, "uorf_count": 75.0, "kozak_score": 50.0,
    }
    # robust z: two values -> |z| = 0.5 / 1.4826 * 2 ... = 0.674; MAD 0 (cai, kozak) -> omitted
    assert set(data["robust_z"]) == {"utr5_len", "utr5_gc", "utr3_len", "utr3_gc", "cds_gc", "gc3", "uorf_count"}
    for name, value in data["robust_z"].items():
        assert abs(value) == pytest.approx(0.674, abs=1e-3), name
    assert data["robust_z"]["utr5_len"] > 0 and data["robust_z"]["gc3"] < 0
    assert data["flags"] == [] and data["flag_percentiles"] == [5.0, 95.0]
    assert data["background"] == background.describe()
    assert data["gene_model_version"] == GENE_MODEL_VERSION
    assert data["provenance"]["background"]["n_transcripts"] == 2
    assert data["provenance"]["background"]["files"]["MANE.GRCh38.v1.5.summary.txt.gz"] == "a" * 64


def test_flag_percentiles_come_from_the_run_settings(build, background):
    registry, _, _ = build()
    ctx = ToolContext(run_id="run-2", settings=Settings(background_flag_percentiles=(30.0, 70.0)))
    data = ok_data(registry, "transcript_sequence_stats", {"transcript_id": T1_ID}, ctx)
    assert data["flag_percentiles"] == [30.0, 70.0]
    above = {flag.split(" ")[0] for flag in data["flags"] if "above the 70th" in flag}
    below = {flag.split(" ")[0] for flag in data["flags"] if "below the 30th" in flag}
    assert above == {"utr5_len", "utr3_len", "uorf_count"}
    assert below == {"utr5_gc", "utr3_gc", "cds_gc", "gc3"}


# --------------------------------------------------------------------------------------- find_orfs


def test_find_orfs_returns_candidate_orfs_labelled_by_region(build, ctx):
    registry, _, _ = build()
    data = ok_data(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=1), ctx)
    assert data["evidence_tier"] == "computational_prediction"
    assert data["derived_from"] == "database"
    assert "candidate" in data["message"].lower() and "candidate" in data["note"].lower()
    assert data["n_candidate_orfs"] == 2
    assert data["counts_by_region"] == {"utr5": 1, "overlapping": 0, "cds": 1, "utr3": 0}
    assert data["cds_position"] == {"start": 17, "end": 34}
    by_start = {orf["start"]: orf for orf in data["orfs"]}
    uorf, main = by_start[3], by_start[17]
    assert (uorf["end"], uorf["frame"], uorf["length_aa"], uorf["region"]) == (11, 2, 2, "utr5")
    assert uorf["annotated_cds"] is False
    assert (main["end"], main["frame"], main["length_aa"], main["region"]) == (34, 1, 5, "cds")
    assert main["annotated_cds"] is True


def test_the_annotated_orf_kozak_score_matches_the_stats_one(build, ctx):
    registry, _, _ = build()
    orfs = ok_data(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=5), ctx)["orfs"]
    stats = ok_data(registry, "transcript_sequence_stats", {"transcript_id": T1_ID}, ctx)
    assert len(orfs) == 1
    assert orfs[0]["kozak_score"] == pytest.approx(stats["translation_start"]["kozak_score"])


def test_find_orfs_region_filter_and_default_minimum(build, ctx):
    registry, _, _ = build()
    data = ok_data(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=1, region="utr5"), ctx)
    assert data["n_candidate_orfs"] == 2 and data["n_in_requested_region"] == 1
    assert [item["region"] for item in data["orfs"]] == ["utr5"]
    # 15.13: min_aa is required now; the stated default (10) is sent explicitly.
    default = ok_data(registry, "find_orfs", orf(transcript_id=T1_ID), ctx)  # min_aa 10
    assert default["n_candidate_orfs"] == 0 and default["orfs"] == []


def test_alternative_start_codons_only_when_asked(build, ctx):
    registry, _, _ = build()
    data = ok_data(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=1, start_codons=["CTG"]), ctx)
    # only the CTG (Leu codon) at cDNA 29: CTG TAA, frame 1, inside the CDS
    assert [(o["start"], o["end"], o["start_codon"], o["region"]) for o in data["orfs"]] == [(29, 34, "CTG", "cds")]


def test_max_orfs_caps_the_list_and_counts_the_rest(build, ctx):
    registry, _, _ = build()
    data = ok_data(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=1, max_orfs=1), ctx)
    assert len(data["orfs"]) == 1
    assert data["orfs_beyond_max_orfs"] == 1


# ------------------------------------------------------------------------------- list_transcripts


def test_list_transcripts_lists_mane_first_without_sequences(build, ctx):
    other = t1(stable_id="ENST00000000012", version=2, coding=False, biotype="retained_intron", is_canonical=0,
               utr5="ACGTACGTAAAA", cds="", utr3="")
    registry, _, _ = build(other, t1(is_canonical=0))
    data = ok_data(registry, "list_transcripts", {"hgnc_id": "HGNC:1111"}, ctx)
    assert data["mane_select"] == "ENST00000000001.3"
    assert data["n_transcripts"] == 2
    assert data["transcripts"][0]["transcript_id"] == T1_ID
    assert data["biotypes"] == {"protein_coding": 1, "retained_intron": 1}
    assert data["evidence_tier"] == "database"
    assert data["gene_model_version"] == GENE_MODEL_VERSION
    assert T1_CDS not in json.dumps(data)


def test_list_transcripts_for_a_gene_ensembl_does_not_list(build, ctx):
    registry, _, _ = build(t1(gene_id="ENSG00000000555"))
    data = run(registry, "list_transcripts", {"hgnc_id": "HGNC:1111"}, ctx).data
    assert data["status"] == "not_found"
    assert "not found in this source" in data["message"].lower()


# ---------------------------------------------------------------------- 100 kb transcript budget


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("get_transcript_regions", {"transcript_id": "ENST00000000099"}),
        ("transcript_sequence_stats", {"transcript_id": "ENST00000000099"}),
        ("find_orfs", orf(transcript_id="ENST00000000099", min_aa=1, max_orfs=200)),
    ],
)
def test_a_100_kb_transcript_is_never_dumped_and_stays_in_budget(build, ctx, name, arguments):
    big = big_transcript()
    registry, _, _ = build(big)
    result = run(registry, name, arguments, ctx)
    assert result.ok is True
    assert result.data["status"] == "ok", result.content
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content
    parsed = json.loads(result.content)  # whole JSON: never cut by the registry
    assert list(parsed)[:2] == ["status", "message"]
    for offset in (500, 25_000, 50_000, 99_000):
        assert big.utr3[offset : offset + 40] not in result.content
    for key in ("evidence_tier", "licence", "commercial_use_ok", "provenance"):
        assert key in parsed
    if name == "get_transcript_regions":
        assert parsed["previews"]["utr3"]["length"] == 100_000
        assert len(parsed["previews"]["utr3"]["start"]) == 30 and len(parsed["previews"]["utr3"]["end"]) == 30
        assert len(parsed["previews"]["protein"]["start"]) <= 20
    if name == "find_orfs":
        assert parsed["orfs_truncated"] is True
        assert parsed["orfs_omitted"] > 0
        assert len(parsed["orfs"]) + parsed["orfs_omitted"] == 200
        assert parsed["n_candidate_orfs"] > 200


# ----------------------------------------------------------- tier, licence and provenance everywhere


@pytest.mark.parametrize(
    "name, arguments, tier",
    [
        ("list_transcripts", {"hgnc_id": "HGNC:1111"}, "database"),
        ("get_transcript_regions", {"transcript_id": T1_ID}, "database"),
        ("get_transcript_regions", {"hgnc_id": "HGNC:1111"}, "database"),
        ("transcript_sequence_stats", {"transcript_id": T1_ID}, "computational_prediction"),
        ("find_orfs", orf(transcript_id=T1_ID, min_aa=1), "computational_prediction"),
    ],
)
def test_ok_results_carry_tier_licence_gene_models_and_provenance(build, ctx, name, arguments, tier):
    registry, _, _ = build()
    data = ok_data(registry, name, arguments, ctx)
    assert data["evidence_tier"] == tier
    if tier == "computational_prediction":
        assert data["derived_from"] == "database"
    assert data["licence"] == COMBINED_LICENCE and "Ensembl" in data["licence"] and "MANE" in data["licence"]
    assert data["commercial_use_ok"] is True
    assert data["gene_model_version"] == GENE_MODEL_VERSION
    provenance = data["provenance"]
    assert provenance["tool_version"] == TOOL_VERSION
    assert provenance["timestamp"] == FROZEN_NOW.isoformat()
    assert provenance["data_release"] == GENE_MODEL_VERSION
    assert "Ensembl" in provenance["source"] and "MANE" in provenance["source"]
    for key, value in arguments.items():
        assert provenance["parameters"][key] == value


REFUSALS = [
    ("translation_mismatch", "get_transcript_regions", {"transcript_id": T1_ID}),
    ("ensembl_not_found", "transcript_sequence_stats", {"transcript_id": "ENST00000000077"}),
    ("version_mismatch", "find_orfs", orf(transcript_id="ENST00000000001.2")),
]


@pytest.mark.parametrize("label, name, arguments", REFUSALS)
def test_refusals_carry_tier_licence_and_provenance(build, ctx, label, name, arguments):
    registry, _, _ = build(t1(protein="MAKEV") if label == "translation_mismatch" else t1())
    data = run(registry, name, arguments, ctx).data
    assert data["status"] in ("refused", "not_found")
    assert data["evidence_tier"] in ("database", "computational_prediction")
    assert data["licence"] == COMBINED_LICENCE
    assert data["commercial_use_ok"] is True
    assert data["provenance"]["tool_version"] == TOOL_VERSION
    assert data["provenance"]["timestamp"] == FROZEN_NOW.isoformat()


@pytest.mark.parametrize("label, name, arguments", REFUSALS)
def test_refusals_after_an_ensembl_lookup_carry_the_gene_model_version(build, ctx, label, name, arguments):
    """Contract 15.3: `gene_model_version` (Ensembl release, MANE version) on every output.

    A refusal made after Ensembl was consulted is exactly when the release matters (a mismatch or a version
    change is often a sequence update), so it must say which gene models were in use.
    """
    registry, _, _ = build(t1(protein="MAKEV") if label == "translation_mismatch" else t1())
    data = run(registry, name, arguments, ctx).data
    assert data.get("gene_model_version") == GENE_MODEL_VERSION or (
        data["provenance"].get("data_release") == GENE_MODEL_VERSION
    ), f"{label}: no gene model version on the refusal: {data}"


# ----------------------------------------------------------------------------------- wording rules


@pytest.mark.parametrize(
    "text",
    ["this proves it", "Proven effect", "the proof", "Validated target", "confirmed", "CONFIRMS", "established",
     "a causal variant", "it causes disease", "regulates splicing", "Pathogenic", "benign", "damaging", "proving"],
)
def test_check_wording_raises_on_banned_words(text):
    with pytest.raises(ValueError, match="banned word"):
        check_wording("fine text", text)


@pytest.mark.parametrize("text", ["consistent with", "candidate ORF", "not found in this source", "provenance",
                                  "unusual relative to the background", ""])
def test_check_wording_lets_neutral_text_through(text):
    check_wording(text)


def test_no_tool_output_uses_a_banned_word_or_calls_anything_absent(build, ctx):
    registry, _, _ = build()
    contents = [
        run(registry, "list_transcripts", {"hgnc_id": "HGNC:1111"}, ctx).content,
        run(registry, "get_transcript_regions", {"transcript_id": T1_ID}, ctx).content,
        run(registry, "transcript_sequence_stats", {"transcript_id": T1_ID},
            ToolContext(run_id="r", settings=Settings(background_flag_percentiles=(30.0, 70.0)))).content,
        run(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=1), ctx).content,
        run(registry, "get_transcript_regions", {"transcript_id": "ENST00000000077"}, ctx).content,
        run(registry, "get_transcript_regions", {"transcript_id": "ENST00000000001.2"}, ctx).content,
    ]
    refused_registry, _, _ = build(t1(protein="MAKEV"))
    contents.append(run(refused_registry, "find_orfs", orf(transcript_id=T1_ID), ctx).content)
    for content in contents:
        match = BANNED_WORDS.search(content)
        assert match is None, f"banned word {match.group(0)!r} in {content[:200]}"
        assert "absent" not in content.lower()
        assert "not expressed" not in content.lower()


# ------------------------------------------------------------------------------------- step logging


def test_every_internal_step_is_logged_against_the_run(build, ctx):
    sink = MemorySink()
    registry, _, _ = build(logger_factory=lambda run_id: StepLogger(run_id, [sink]))
    ok_data(registry, "transcript_sequence_stats", {"transcript_id": T1_ID}, ctx)
    ok_data(registry, "find_orfs", orf(transcript_id=T1_ID, min_aa=1), ctx)
    names =[record.name for record in sink.records]
    assert names.count("transcript_regions") == 2
    assert "sequence_stats" in names and "find_orfs" in names
    assert "build_background" in names
    for record in sink.records:
        assert record.run_id == "run-1"
        assert record.kind == "tool"
        assert record.duration_ms >= 0
        assert record.inputs
    orf_step = next(r for r in sink.records if r.name == "find_orfs")
    assert orf_step.inputs == {"transcript_id": "ENST00000000001.3", "min_aa": 1}


def test_a_broken_logger_factory_never_breaks_a_tool(build, ctx):
    def broken(run_id):
        raise RuntimeError("no sink")

    registry, _, _ = build(logger_factory=broken)
    ok_data(registry, "get_transcript_regions", {"transcript_id": T1_ID}, ctx)
