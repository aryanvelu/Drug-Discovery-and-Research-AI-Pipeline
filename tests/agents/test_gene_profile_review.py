"""Regression tests for the gene profile review fixes (a868534, contract 17.4-17.6, 15.12).

Covered: a statement about a refused / failed section is rejected; numbers follow 17.6 rounding; a percent matches
only the fraction x 100; every number from a row must come from ONE row the statement names; numbers only inside
message / notes / licence / warnings never back a statement; database and prediction chunks land in
`other_tier_chunks`, never in the literature chunks; SEA-AD files the profile left out are listed in the section and
summary, with the truncation line; search errors are matched to their own attempt (a late error from a timed-out
search is never read as a later search's error); a missing brain rank cannot crash the summary; the CLI builds its
embedder through `make_embedder` only.

Real `ToolRegistry`, `StepLogger` and `submit_report`; stubbed tool factories (tests/agents/gene_profile_helpers.py).
No network, no database, no API key, no real LLM, no real embedding model.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from bioagents.agents import gene_profile as gp
from bioagents.config import EMBEDDING_DIM
from bioagents.llm.errors import LLMAuthError
from bioagents.retrieval.tools import VectorSearchInput
from bioagents.tools import Tool, ToolContext, ToolRegistry
from tests.agents import gene_profile_helpers as helpers
from tests.agents.gene_profile_helpers import (
    CHUNK_TEXT,
    HGNC,
    QUOTE,
    V1,
    World,
    atlas_ok,
    failures_of,
    gtex_ok,
    isoform_ok,
    quote_claim,
    run_profile,
    stmt,
    submit,
)
from tests.agents.test_gene_profile import _cli_env
from tests.retrieval.helpers import make_chunk


@pytest.fixture
def run(monkeypatch, tmp_path):
    return run_profile(monkeypatch, tmp_path)


def _read(profile: gp.GeneProfile, section: str, target: str = HGNC) -> Any:
    registry = ToolRegistry()
    registry.register(gp.make_get_profile_section_tool(profile))
    return registry.execute("get_profile_section", {"section": section, "target": target}, ToolContext(run_id="r"))


# ============================================================================== refused / failed sections


def _refused_isoforms(world: World) -> None:
    world.isoforms[V1] = {**isoform_ok(), "status": "refused", "message": "the numbering check failed"}


def _error_atlas(world: World) -> None:
    world.atlas = {**atlas_ok(), "status": "error", "message": "partial answer from CELLxGENE"}


def _not_found_gtex(world: World) -> None:
    world.gtex = {**gtex_ok(), "status": "not_found", "message": "GTEx does not list the gene"}


@pytest.mark.parametrize("break_it, section, target, text, status", [
    (_refused_isoforms, "variant_isoforms", V1, "rs7412 falls in 3 of 7 Ensembl transcripts.", "refused"),
    (_error_atlas, "body_expression", HGNC, "APOE is expressed in 81.2% of cells labelled 'astrocyte' in brain.", "error"),
    (_not_found_gtex, "tissue_ranking", HGNC, "GTEx lists 54 tissues for APOE.", "not_found"),
])
def test_a_statement_about_a_section_that_is_not_ok_is_rejected(monkeypatch, tmp_path, break_it, section, target,
                                                                text, status):
    world = World()
    break_it(world)
    r = run_profile(monkeypatch, tmp_path, world)
    found = failures_of(r, stmt(section, target, text))
    assert any(f"has status {status!r}, not ok" in f and "no statement may be made" in f for f in found), found


def test_the_same_statement_is_accepted_when_the_section_is_ok(run):
    assert failures_of(run, stmt("variant_isoforms", V1, "rs7412 falls in 3 of 7 Ensembl transcripts.")) == []


# ============================================================================== 17.6 rounding and percents


@pytest.mark.parametrize("written, accepted", [
    ("a fraction 0.81", True),     # 0.8123 rounded, two significant digits
    ("a fraction 0.812", True),
    ("a fraction 0.8", False),     # one significant digit
    ("81.2%", True),
    ("81%", False),                # whole number: must equal 81.23
    ("8,123 of 10,000", True),     # whole numbers equal to the values
    ("8,120 of 10,000", False),    # whole number not equal
])
def test_17_6_rounding_on_one_named_row(run, written, accepted):
    found = failures_of(run, stmt("body_expression", HGNC, f"APOE is expressed in {written} cells labelled 'astrocyte' in brain."))
    assert (found == []) is accepted, found


@pytest.mark.parametrize("written, accepted", [
    ("81.23%", True),     # fraction 0.8123 x 100
    ("0.8123%", False),   # the raw fraction with a percent sign
    ("8,123%", False),    # a raw count with a percent sign: never value x 1
    ("81.23", False),     # fraction x 100 without a percent sign
])
def test_a_percent_matches_the_fraction_times_100_only(run, written, accepted):
    found = failures_of(run, stmt("body_expression", HGNC, f"APOE is expressed in {written} of cells labelled 'astrocyte' in brain."))
    assert (found == []) is accepted, found


# ============================================================================== one named row


def test_a_number_from_a_row_the_statement_does_not_name_is_refused(run):
    # 64.57% is the microglial cell row; the statement names only astrocyte
    found = failures_of(run, stmt("body_expression", HGNC, "APOE is expressed in 64.57% of cells labelled 'astrocyte' in brain."))
    assert any("64.57" in f and "not all in one body_expression row" in f for f in found), found


def test_numbers_from_two_different_named_rows_are_refused(run):
    text = "APOE is expressed in 81.23% of cells labelled 'astrocyte' in brain and in 2,583 cells labelled 'microglial cell' in brain."
    found = failures_of(run, stmt("body_expression", HGNC, text))
    assert any("not all in one body_expression row" in f and "81.23" in f and "2583" in f for f in found), found


def test_every_number_from_one_named_row_is_accepted(run):
    text = "APOE is expressed in 81.23% of cells labelled 'astrocyte' in brain (8,123 of 10,000 cells)."
    assert failures_of(run, stmt("body_expression", HGNC, text)) == []


def test_a_gtex_number_from_another_tissue_row_is_refused(run):
    # 510.81 is Brain - Cortex's median; the statement names Liver
    found = failures_of(run, stmt("tissue_ranking", HGNC, "APOE median expression in Liver is 510.81 TPM."))
    assert any("510.81" in f and "not all in one tissue_ranking row" in f for f in found), found


# ============================================================================== numbers only in free text


def _atlas_with_text_numbers(**extra: Any) -> dict[str, Any]:
    return {**atlas_ok(), "message": "Returned 37 cell types in 12 tissues", "notes": ["99 rows dropped"],
            "licence": "CC BY 4.0", "warnings": [{"n_dropped": 77}], "note": "snapshot 55", **extra}


@pytest.mark.parametrize("number", ["37", "12", "99", "4.0", "77", "55"])
def test_a_number_only_in_message_notes_licence_or_warnings_is_refused(monkeypatch, tmp_path, number):
    world = World()
    world.atlas = _atlas_with_text_numbers()
    r = run_profile(monkeypatch, tmp_path, world)
    found = failures_of(r, stmt("body_expression", HGNC, f"CELLxGENE reports {number} for APOE."))
    assert any(number in f and "do not appear" in f for f in found), found


def test_the_same_number_in_a_numeric_field_is_accepted(monkeypatch, tmp_path):
    world = World()
    world.atlas = _atlas_with_text_numbers(n_cell_types_returned=37)
    r = run_profile(monkeypatch, tmp_path, world)
    assert failures_of(r, stmt("body_expression", HGNC, "CELLxGENE reports 37 for APOE.")) == []


def test_section_number_groups_skip_free_text_and_non_data_keys():
    data = {"n": 5, "message": "7 things", "notes": [{"k": 8}], "licence": "v9", "provenance": {"x": 10},
            "top_cell_types": [{"cell_type_label": "astrocyte", "tissue_label": "brain", "frac_expressing": 0.5},
                               {"cell_type_label": "", "tissue_label": "brain", "frac_expressing": 0.6}]}
    top, rows = gp.section_number_groups("body_expression", data)
    assert [str(v) for _p, v in top] == ["5"]
    assert [(label, [str(v) for _p, v in numbers]) for label, numbers in rows] == [("astrocyte", ["0.5"])]
    assert rows[0][0].names() == ("astrocyte", "brain")  # a body-wide cell-type row is named with its tissue


# ============================================================================== literature tiers


def _mixed_chunks() -> list[Any]:
    return [
        make_chunk(1, text=CHUNK_TEXT),
        make_chunk(2, text=CHUNK_TEXT + " (curated database record)", evidence_tier="database", document_id=101),
        make_chunk(3, text="Predicted structure model of APOE.", evidence_tier="computational_prediction"),
    ]


@pytest.fixture
def mixed(monkeypatch, tmp_path):
    world = World()
    world.search = _mixed_chunks()
    return run_profile(monkeypatch, tmp_path, world)


def test_database_and_prediction_chunks_land_in_other_tier_chunks_never_literature(mixed):
    lit = mixed.profile.sections.literature
    assert [c["chunk_id"] for c in lit.chunks] == [1]
    assert all(c["evidence_tier"] == "literature" for c in lit.chunks)
    assert [(c["chunk_id"], c["evidence_tier"]) for c in lit.other_tier_chunks] == [
        (2, "database"), (3, "computational_prediction")]
    lines = mixed.profile.summary_lines
    assert "Literature: 1 literature chunk(s) retrieved by 3 search(es)." in lines
    assert "2 other retrieved chunk(s) are database or computational_prediction tier, not literature." in lines


def test_get_profile_section_lists_other_tier_chunks_apart_and_without_text(mixed):
    data = _read(mixed.profile, "literature").data
    assert data["evidence_tier"] == "literature"
    assert [c["chunk_id"] for c in data["chunks"]] == [1]
    assert data["other_tier_chunks"] == [{"chunk_id": 2, "evidence_tier": "database", "title": "Paper 2"},
                                         {"chunk_id": 3, "evidence_tier": "computational_prediction",
                                          "title": "Paper 3"}]
    assert "never cite them as literature" in data["other_tier_note"]


def test_only_other_tier_chunks_gives_zero_literature_chunks(monkeypatch, tmp_path):
    world = World()
    world.search = [make_chunk(2, evidence_tier="database")]
    p = run_profile(monkeypatch, tmp_path, world).profile
    assert p.sections.literature.chunks == []
    assert any(line.startswith("Literature: 0 literature chunk(s)") for line in p.summary_lines)
    data = _read(p, "literature").data
    assert data["chunks"] == [] and [c["chunk_id"] for c in data["other_tier_chunks"]] == [2]


def test_a_literature_claim_quoting_a_database_tier_chunk_is_refused(mixed):
    """The quote is verbatim in chunk 2, which was retrieved, but chunk 2 is database tier: citing it as a
    literature claim would count a non-literature chunk as literature (CLAUDE.md: never retrieved as if literature)."""
    result = submit(mixed, [], [quote_claim(chunk_id=2, quote=QUOTE)])
    assert result.data["accepted"] is False, result.data
    assert any("chunk 2" in f and "'database', not literature" in f for f in result.data["failures"]), result.data


def test_the_same_quote_from_the_literature_chunk_is_accepted(mixed):
    assert submit(mixed, [], [quote_claim(chunk_id=1, quote=QUOTE)]).data["accepted"] is True


# ============================================================================== SEA-AD files left out


SEA_TISSUE = ["middle temporal gyrus"]


def _sea_world(*, truncated: bool) -> World:
    world = World()
    chosen = [SimpleNamespace(dataset_id=f"chosen-{i}", tissues=SEA_TISSUE) for i in range(2)]
    world.sea_ad_selection = (chosen, "3 of 5 SEA-AD files for middle temporal gyrus not covered")
    record = lambda ds, cells, tissues=SEA_TISSUE, coll=gp.SEA_AD_COLLECTION_ID: SimpleNamespace(  # noqa: E731
        dataset_id=ds, collection_id=coll, tissues=list(tissues), cell_types=list(cells))
    world.catalogue = [
        record("chosen-0", ["astrocyte"]), record("chosen-1", ["microglial cell"]),
        record("left-a", ["L2/3 IT neuron", "Sst interneuron"]), record("left-b", ["Pvalb interneuron"]),
        record("left-c", ["Sst interneuron"]),
        record("other-tissue", ["oligodendrocyte"], tissues=["prefrontal cortex"]),
        record("other-collection", ["neuron"], coll="not-sea-ad"),
    ]
    compare: dict[str, Any] = {"status": "ok", "message": "", "evidence_tier": "database", "expression": [
        {"cell_types": [{"cell_type": "astrocyte", "rank": 1,
                         "overall": {"median_frac_expressing": 0.5, "n_donors": 12}}]}]}
    if truncated:
        compare.update(expression_truncated=True, expression_omitted=7)
    world.compare = compare
    return world


def test_sea_ad_profile_not_selected_lists_the_files_left_out_of_the_chosen_tissue(monkeypatch, tmp_path):
    r = run_profile(monkeypatch, tmp_path, _sea_world(truncated=False), include_sea_ad=True)
    section = r.profile.sections.sea_ad
    assert section.status == "ok"
    left = section.data["profile_not_selected"]
    assert left["n_datasets"] == 3 and left["dataset_ids"] == ["left-a", "left-b", "left-c"]
    assert left["cell_types"] == ["L2/3 IT neuron", "Pvalb interneuron", "Sst interneuron"]
    assert left["n_cell_types"] == 3 and "not covered" in left["note"]
    assert section.data["detection_rule"] == gp.SEA_AD_DETECTION_RULE
    lines = r.profile.summary_lines
    assert any(line.startswith("3 SEA-AD file(s) covering 3 cell type(s) were not selected") for line in lines), lines
    assert any(gp.SEA_AD_DETECTION_RULE in line and "astrocyte" in line for line in lines), lines
    assert not any("shortened to fit" in line for line in lines)


def test_sea_ad_truncated_expression_rows_get_their_own_line(monkeypatch, tmp_path):
    r = run_profile(monkeypatch, tmp_path, _sea_world(truncated=True), include_sea_ad=True)
    assert any("SEA-AD expression rows were shortened to fit the tool output (7 omitted)" in line
               and "never means not expressed" in line for line in r.profile.summary_lines), r.profile.summary_lines


def test_sea_ad_with_nothing_left_out_has_a_zero_count_and_no_line(monkeypatch, tmp_path):
    world = _sea_world(truncated=False)
    world.catalogue = world.catalogue[:2]
    r = run_profile(monkeypatch, tmp_path, world, include_sea_ad=True)
    left = r.profile.sections.sea_ad.data["profile_not_selected"]
    assert left["n_datasets"] == 0 and left["dataset_ids"] == [] and left["n_cell_types"] == 0
    assert not any("were not selected by this profile" in line for line in r.profile.summary_lines)


def test_sea_ad_left_out_lists_are_capped_but_counted(monkeypatch, tmp_path):
    world = _sea_world(truncated=False)
    many = [SimpleNamespace(dataset_id=f"left-{i:02d}", collection_id=gp.SEA_AD_COLLECTION_ID, tissues=SEA_TISSUE,
                            cell_types=[f"cell type {i:02d}"]) for i in range(25)]
    world.catalogue = world.catalogue[:2] + many
    r = run_profile(monkeypatch, tmp_path, world, include_sea_ad=True)
    left = r.profile.sections.sea_ad.data["profile_not_selected"]
    assert left["n_datasets"] == 25 and len(left["dataset_ids"]) == gp.MAX_NOT_SELECTED_LISTED
    assert left["n_cell_types"] == 25 and len(left["cell_types"]) == gp.MAX_NOT_SELECTED_LISTED


# ============================================================================== search errors matched by attempt


def test_a_late_llm_error_from_a_timed_out_search_is_not_read_as_the_next_searchs_error(monkeypatch, tmp_path):
    """Attempt 0 times out (1 s) and its LLMAuthError lands while attempt 1 is still running (attempt 1 waits for
    it); attempt 1 then fails with a RuntimeError. Attempt 1 must be 'failed' (RuntimeError), never 'unavailable'."""
    late_error_raised = threading.Event()

    def factory(conn_factory: Any, embedder: Any, session: Any, *_: Any, **__: Any) -> Tool:
        def fn(args: VectorSearchInput, ctx: ToolContext) -> Any:
            attempt = ctx.extra.get("search_attempt")
            if attempt == 0:
                time.sleep(1.2)  # past the timeout: the registry has already moved on to attempt 1
                late_error_raised.set()
                raise LLMAuthError("late provider error")
            if attempt == 1:
                assert late_error_raised.wait(5.0), "attempt 0's late error never came"
                time.sleep(0.1)  # let the wrapper record attempt 0's error first
                raise RuntimeError("database connection failed")
            chunk = make_chunk(1, text=CHUNK_TEXT)
            session.record([chunk])
            return [{"chunk_id": 1, "title": chunk.title, "text": chunk.text}]

        return Tool(name="vector_search", description="stub", input_model=VectorSearchInput, fn=fn, timeout_s=1.0)

    original = helpers.install

    def install(mp: Any, world: World) -> None:
        original(mp, world)
        mp.setattr(gp, "make_vector_search_tool", factory)

    monkeypatch.setattr(helpers, "install", install)
    p = run_profile(monkeypatch, tmp_path).profile
    first, second, third = p.sections.literature.searches
    assert (first.status, first.error_type) == ("failed", "timeout")
    assert (second.status, second.error_type) == ("failed", "RuntimeError")
    assert third.status == "searched" and p.literature_status == "searched"


def test_llm_errors_are_tagged_with_their_own_attempt(monkeypatch, tmp_path):
    world = World()
    outcomes = iter([RuntimeError("db down"), LLMAuthError("no credits"), [make_chunk(1, text=CHUNK_TEXT)]])
    world.search = lambda args: next(outcomes)
    p = run_profile(monkeypatch, tmp_path, world).profile
    statuses = [(s.status, s.error_type) for s in p.sections.literature.searches]
    assert statuses == [("failed", "RuntimeError"), ("unavailable", "LLMAuthError"), ("searched", None)]


# ============================================================================== missing brain rank


@pytest.mark.parametrize("brain_ranks", [
    {"Brain - Cortex": None},
    {"Brain - Cortex": None, "Brain - Cerebellum": None},
    {"Brain - Cortex": True, "Brain - Cerebellum": "3"},
    None,
    [],
])
def test_brain_ranks_without_a_number_give_no_best_rank_line_and_no_crash(monkeypatch, tmp_path, brain_ranks):
    world = World()
    world.gtex = gtex_ok(brain_ranks=brain_ranks)
    r = run_profile(monkeypatch, tmp_path, world)
    assert r.profile.status == "ok" and r.profile.summary_lines
    assert not any(line.startswith("Best-ranked brain tissue") for line in r.profile.summary_lines)
    # the statement check walks the same section without raising
    found = failures_of(r, stmt("tissue_ranking", HGNC, "GTEx lists 54 tissues for APOE."))
    assert found == []


def test_a_none_rank_beside_a_number_uses_the_number(monkeypatch, tmp_path):
    world = World()
    world.gtex = gtex_ok(brain_ranks={"Brain - Cortex": None, "Brain - Cerebellum": 7})
    lines = run_profile(monkeypatch, tmp_path, world).profile.summary_lines
    assert any(line == "Best-ranked brain tissue for APOE in GTEx: Brain - Cerebellum, computed rank 7 of 54."
               for line in lines), lines


# ============================================================================== CLI embedder


def test_cli_builds_its_embedder_through_make_embedder_with_the_loaded_settings(monkeypatch, tmp_path, capsys):
    import bioagents.config as config_module
    import bioagents.retrieval as retrieval_module

    world = _cli_env(monkeypatch, tmp_path)

    def no_direct_openai(**_: Any) -> Any:
        raise AssertionError("the CLI must not build OpenAIEmbedder directly")

    monkeypatch.setattr(retrieval_module, "OpenAIEmbedder", no_direct_openai)
    seen: list[Any] = []
    real_build = gp.build_gene_profile

    def build(llm: Any, conn_factory: Any, embedder: Any, *a: Any, **k: Any) -> Any:
        seen.append(embedder)
        return real_build(llm, conn_factory, embedder, *a, **k)

    monkeypatch.setattr(gp, "build_gene_profile", build)
    assert gp.main(["APOE", "--cache-dir", str(tmp_path / "cache")]) == 0
    assert len(world.embedder_calls) == 1
    assert world.embedder_calls[0] is config_module.load_settings()  # the settings main loaded
    # the embedder make_embedder returned is the one the run used
    assert len(seen) == 1 and type(seen[0]).__name__ == "_FakeEmbedderClass" and seen[0].dim == EMBEDDING_DIM
    assert "status: ok" in capsys.readouterr().out
