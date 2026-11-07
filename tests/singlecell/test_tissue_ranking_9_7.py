"""Adversarial tests for piece 9.7: CELLxGENE tissue ranking by Wilson lower bound, the tissue-cell floor, and the
healthy-donors default (contract 19.7 and its amendment; 17.2; 17.8 piece 5.14).

No network: the Gene Expression API is the recording `Wmg` fake from test_expression_atlas.py (an httpx
MockTransport router), so every /wmg/v2/query and /wmg/v2/filters body is captured. HGNC is the shared mocked
handler. No LLM is involved in this module.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell import expression_atlas as ea
from bioagents.singlecell.expression_atlas import (
    ATLAS_MAX_FILTER_CALLS,
    HEALTHY_DISEASE_TERM,
    AtlasTissue,
    expression_across_body,
    make_atlas_client,
    rank_tissues,
    wilson_lower_bound,
)
from bioagents.singlecell.tools import SingleCellSupport, make_singlecell_tools
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry, strict_budget
from tests.singlecell.harness import FROZEN_NOW, ScEnv
from tests.singlecell.test_expression_atlas import (
    TREM2,
    Wmg,
    client,
    ct,
    label,
    query_payload,
    tissue,
)

HEALTHY = {"disease_ontology_term_ids": [HEALTHY_DISEASE_TERM]}
BIG, SMALL, TINY, EDGE, NOCOUNT, FEW = (
    "UBERON:0000001", "UBERON:0000002", "UBERON:0000003", "UBERON:0000004", "UBERON:0000005", "UBERON:0000006")
CELL = "CL:0000001"


def pct(fraction: float) -> str:
    return f"{100.0 * fraction:.1f}%"


def world() -> tuple[dict[str, Any], dict[str, Any], dict[str, list[str]]]:
    """Six tissues built so each 9.7 rule is visible.

    BIG     98,000 of 1,000,000 cells (9.8%)  -> Wilson ~9.74%
    SMALL      500 of     5,000 cells (10.0%) -> Wilson ~9.2%: higher raw fraction, ranks BELOW BIG
    TINY       450 of     1,000 cells (45.0%) -> under the 5,000-cell floor: dropped and counted
    EDGE       250 of     4,999 cells (5.0%)  -> one cell under the floor: dropped and counted
    NOCOUNT  9,000 expressing, no total_count  -> excluded and counted (cannot be shown to clear the floor)
    FEW        150 of    50,000 cells          -> under the 200-expressing-cell floor
    Each tissue has one annotated cell type with 300 of 1,000 cells.
    """
    specs = {  # tissue id: (name, n expressing, total cells or None)
        BIG: ("big tissue", 98_000, 1_000_000),
        SMALL: ("small tissue", 500, 5_000),
        TINY: ("tiny tissue", 450, 1_000),
        EDGE: ("edge tissue", 250, 4_999),
        NOCOUNT: ("uncounted tissue", 9_000, None),
        FEW: ("few tissue", 150, 50_000),
    }
    summary: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    annotated: dict[str, list[str]] = {}
    for tid, (name, n, total) in specs.items():
        tpc = n / total if total else 0.2
        summary[tid] = tissue(n, tpc, **{CELL: ct(300, 0.3)})
        stats = {"aggregated": {"name": name, "order": 0}}
        if total is not None:
            stats["aggregated"]["total_count"] = total
        labels[tid] = {"tissue_stats": stats, CELL: label("cell type one", 1000)}
        annotated[tid] = [CELL]
    return summary, labels, annotated


def wmg_world(**changes: Any) -> Wmg:
    summary, labels, annotated = world()
    return Wmg(query_payload(summary=summary, labels=labels), annotated=annotated, **changes)


def go(tmp_path: Path, wmg: Wmg | None = None, **kw: Any):
    wmg = wmg or wmg_world()
    http = client(tmp_path, wmg)
    try:
        return expression_across_body(http, TREM2, **kw), wmg
    finally:
        http.close()


def bodies(wmg: Wmg, kind: str) -> list[dict[str, Any]]:
    return [b for k, b in wmg.bodies if k == kind]


def tissue_obj(tid: str, label_: str, n: int, total: int | None, frac: float | None = None,
               wilson: float | None = None) -> AtlasTissue:
    w = wilson if wilson is not None else (wilson_lower_bound(n, total) if total else None)
    return AtlasTissue(tissue_id=tid, tissue_label=label_, label_resolved=True,
                       frac_expressing=frac if frac is not None else (n / total if total else 0.5),
                       n_expressing=n, n_cells=total, mean_ln_cptt_expressing=1.0, wilson_lower_95=w)


# ============================================================================== 1. wilson_lower_bound


def test_wilson_known_value_one_of_five():
    assert wilson_lower_bound(1, 5) == pytest.approx(0.0362, abs=5e-4)


def test_wilson_zero_successes_is_exactly_zero():
    assert wilson_lower_bound(0, 10) == 0.0


@pytest.mark.parametrize("n", [1, 2, 10, 1000, 10**6])
def test_wilson_all_successes_is_below_one(n):
    value = wilson_lower_bound(n, n)
    assert 0.0 < value < 1.0


def test_wilson_matches_the_textbook_formula():
    z = 1.959963984540054
    for k, n in [(3, 7), (500, 5000), (98_000, 1_000_000)]:
        p = k / n
        expected = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
        assert wilson_lower_bound(k, n) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("fraction", [0.05, 0.3, 0.5, 0.9, 1.0])
def test_wilson_is_monotone_increasing_in_n_for_a_fixed_fraction(fraction):
    values = [wilson_lower_bound(round(fraction * n), n) for n in (10, 100, 1_000, 10_000, 100_000)]
    assert values == sorted(values) and len(set(values)) == len(values), values
    assert all(v <= fraction for v in values)


@pytest.mark.parametrize("k, n", [(6, 5), (-1, 5), (0, 0), (1, 0), (1, -3), (0, -1)])
def test_wilson_refuses_impossible_counts(k, n):
    with pytest.raises(ValueError):
        wilson_lower_bound(k, n)


# ============================================================================== 2. ranking


def test_a_small_tissue_with_a_higher_raw_fraction_ranks_below_a_large_one_when_wilson_says_so(tmp_path):
    result, _ = go(tmp_path)
    by_id = {t.tissue_id: t for t in result.top_tissues}
    assert by_id[SMALL].frac_expressing > by_id[BIG].frac_expressing  # raw fraction would put SMALL first
    assert by_id[SMALL].wilson_lower_95 < by_id[BIG].wilson_lower_95
    assert [t.tissue_id for t in result.top_tissues] == [BIG, SMALL]


def test_the_ranking_is_sorted_by_wilson_bound_descending(tmp_path):
    result, _ = go(tmp_path)
    bounds = [t.wilson_lower_95 for t in result.top_tissues]
    assert bounds == sorted(bounds, reverse=True)


def test_rank_tissues_ignores_a_misleading_raw_fraction():
    # The API's tpc can disagree with n / n_cells; the ranking must never read it.
    a = tissue_obj("A", "a", 1000, 100_000, frac=0.99)  # Wilson ~0.0094, raw fraction says 99%
    b = tissue_obj("B", "b", 5000, 100_000, frac=0.01)  # Wilson ~0.0487, raw fraction says 1%
    ranked, below = rank_tissues([a, b], 200)
    assert [t.tissue_id for t in ranked] == ["B", "A"] and below == 0


def test_rank_tissues_ties_on_wilson_break_by_expressing_cells_then_label():
    t1 = tissue_obj("T1", "zeta", 300, 10_000, wilson=0.05)
    t2 = tissue_obj("T2", "alpha", 300, 10_000, wilson=0.05)
    t3 = tissue_obj("T3", "mid", 900, 10_000, wilson=0.05)
    t4 = tissue_obj("T4", "omega", 250, 10_000, wilson=0.07)
    ranked, _ = rank_tissues([t1, t2, t3, t4], 200)
    assert [t.tissue_id for t in ranked] == ["T4", "T3", "T2", "T1"]


def test_identical_tissues_tie_break_by_label_through_the_full_path(tmp_path):
    summary = {BIG: tissue(1000, 0.1, **{CELL: ct(300, 0.3)}), SMALL: tissue(1000, 0.1, **{CELL: ct(300, 0.3)})}
    labels = {BIG: {"tissue_stats": label("zz tissue", 10_000), CELL: label("c", 1000)},
              SMALL: {"tissue_stats": label("aa tissue", 10_000), CELL: label("c", 1000)}}
    result, _ = go(tmp_path, Wmg(query_payload(summary=summary, labels=labels),
                                 annotated={BIG: [CELL], SMALL: [CELL]}))
    assert [t.tissue_label for t in result.top_tissues] == ["aa tissue", "zz tissue"]


def test_tissues_under_the_cell_floor_are_dropped_and_counted(tmp_path):
    result, _ = go(tmp_path)
    ranked = {t.tissue_id for t in result.top_tissues}
    assert TINY not in ranked and EDGE not in ranked
    assert result.min_tissue_cells == 5000 == Settings().atlas_min_tissue_cells
    assert result.counts["tissues_below_tissue_cell_floor"] == 2
    assert result.counts["min_tissue_cells"] == 5000


def test_a_tissue_at_exactly_the_floor_is_kept_and_one_below_is_not(tmp_path):
    result, _ = go(tmp_path)
    by_id = {t.tissue_id: t for t in result.top_tissues}
    assert by_id[SMALL].n_cells == 5000  # exactly the floor: kept
    assert EDGE not in by_id  # 4,999: dropped


def test_a_tissue_without_a_cell_count_is_excluded_and_counted(tmp_path):
    result, _ = go(tmp_path)
    assert NOCOUNT not in {t.tissue_id for t in result.top_tissues}
    assert result.counts["tissues_without_cell_count"] == 1
    assert all(t.n_cells is not None and t.wilson_lower_95 is not None for t in result.top_tissues)


def test_the_expressing_cell_floor_still_applies_to_tissues(tmp_path):
    result, _ = go(tmp_path)
    assert FEW not in {t.tissue_id for t in result.top_tissues}
    assert result.counts["tissues_below_floor"] == 1


def test_the_notes_state_the_floor_and_every_count(tmp_path):
    result, _ = go(tmp_path)
    note = next(n for n in result.notes if "wilson_lower_95" in n and "Settings.atlas_min_tissue_cells" in n)
    assert "5,000" in note
    assert "2 tissue(s) had fewer than 5,000 cells" in note
    assert "1 had no cell count" in note
    assert "1 had fewer than 200 expressing cells" in note


def test_a_lower_floor_passed_by_the_caller_lets_a_small_tissue_in_and_is_recorded(tmp_path):
    result, _ = go(tmp_path, min_tissue_cells=1000)
    ids = [t.tissue_id for t in result.top_tissues]
    assert TINY in ids and EDGE in ids
    assert result.min_tissue_cells == 1000 and result.counts["tissues_below_tissue_cell_floor"] == 0
    # TINY's 45% on 1,000 cells now ranks first: the floor, not the Wilson bound alone, keeps small tissues down.
    assert ids[0] == TINY
    assert any("1,000 cells in total" in n for n in result.notes)


@pytest.mark.parametrize("bad", [0, -5, True, 5000.0, "5000", None])
def test_a_bad_min_tissue_cells_is_refused_before_any_request(tmp_path, bad):
    wmg = wmg_world()
    http = client(tmp_path, wmg)
    try:
        with pytest.raises(ValueError):
            expression_across_body(http, TREM2, min_tissue_cells=bad)
    finally:
        http.close()
    assert wmg.router.requests == []


def test_every_tissue_statement_carries_counts_wilson_bound_and_disease_mode(tmp_path):
    result, _ = go(tmp_path)
    tissue_statements = [s for s in result.statements if "of all sampled cells in" in s]
    assert len(tissue_statements) == len(result.top_tissues) == 2
    for t in result.top_tissues:
        s = next(x for x in tissue_statements if f" in {t.tissue_label} (" in x)
        assert f"{t.n_expressing:,} of {t.n_cells:,} cells" in s
        assert f"Wilson 95% lower bound {pct(t.wilson_lower_95)}" in s
        assert "healthy donors only" in s
        assert "all development stages pooled" in s
        assert pct(t.frac_expressing) in s


def test_dropped_tissues_never_get_a_tissue_statement(tmp_path):
    # The tissue floor governs the tissue ranking only; body-wide (tissue, cell type) rows keep their own
    # expressing-cell floor (17.2), so a cell-type sentence may still name a small tissue.
    result, _ = go(tmp_path)
    tissue_statements = [s for s in result.statements if "of all sampled cells in" in s]
    for name in ("tiny tissue", "edge tissue", "uncounted tissue", "few tissue"):
        assert not any(name in s for s in tissue_statements), name


# ============================================================================== 3. healthy donors by default


def test_query_and_every_filters_body_carry_the_healthy_filter_by_default(tmp_path):
    result, wmg = go(tmp_path)
    queries, filters = bodies(wmg, "query"), bodies(wmg, "filters")
    assert len(queries) == 1 and queries[0]["filter"]["disease_ontology_term_ids"] == ["PATO:0000461"]
    assert filters
    assert all(b["filter"]["disease_ontology_term_ids"] == ["PATO:0000461"] for b in filters)
    assert result.disease_filter == "normal"


def test_include_disease_removes_the_filter_from_query_and_filters_bodies(tmp_path):
    result, wmg = go(tmp_path, include_disease=True)
    queries, filters = bodies(wmg, "query"), bodies(wmg, "filters")
    assert queries and filters
    for b in queries + filters:
        assert "disease_ontology_term_ids" not in b["filter"], b
    assert result.disease_filter == "all"


def test_body_builders_match_the_default_and_pooled_modes():
    assert ea.query_body("ENSG00000095970")["filter"]["disease_ontology_term_ids"] == ["PATO:0000461"]
    assert "disease_ontology_term_ids" not in ea.query_body("ENSG00000095970", include_disease=True)["filter"]
    assert ea.filters_body("ENSG00000095970", "UBERON:1")["filter"]["disease_ontology_term_ids"] == ["PATO:0000461"]
    assert "disease_ontology_term_ids" not in ea.filters_body("ENSG00000095970", "UBERON:1",
                                                              include_disease=True)["filter"]


def test_statements_and_notes_say_healthy_donors_only_by_default(tmp_path):
    result, _ = go(tmp_path)
    tissue_statements = [s for s in result.statements if "of all sampled cells in" in s]
    assert tissue_statements and all("healthy donors only" in s for s in tissue_statements)
    assert not any("all disease states pooled" in s for s in result.statements)
    assert any("healthy donors only" in n and "PATO:0000461" in n for n in result.notes)


def test_statements_and_notes_say_all_disease_states_pooled_when_included(tmp_path):
    result, _ = go(tmp_path, include_disease=True)
    tissue_statements = [s for s in result.statements if "of all sampled cells in" in s]
    assert tissue_statements and all("all disease states pooled" in s for s in tissue_statements)
    assert not any("healthy donors only" in s for s in result.statements)
    assert any("all disease states pooled" in n for n in result.notes)
    assert not any(n.startswith("Disease state: healthy donors only") for n in result.notes)


def test_healthy_and_pooled_answers_are_cached_separately(tmp_path):
    """The two modes must never be served each other's cached answer (different POST bodies)."""
    wmg = wmg_world()
    http = client(tmp_path, wmg)
    try:
        healthy = expression_across_body(http, TREM2)
        pooled = expression_across_body(http, TREM2, include_disease=True)
        healthy_again = expression_across_body(http, TREM2)
    finally:
        http.close()
    queries = bodies(wmg, "query")
    assert len(queries) == 2  # healthy, pooled; the third call is served from the healthy cache entry
    assert "disease_ontology_term_ids" in queries[0]["filter"]
    assert "disease_ontology_term_ids" not in queries[1]["filter"]
    assert healthy.disease_filter == healthy_again.disease_filter == "normal" and pooled.disease_filter == "all"


@pytest.mark.parametrize("bad", ["true", "false", 1, 0, None, "normal", [True]])
def test_include_disease_must_be_a_real_bool(tmp_path, bad):
    wmg = wmg_world()
    http = client(tmp_path, wmg)
    try:
        with pytest.raises(ValueError, match="include_disease"):
            expression_across_body(http, TREM2, include_disease=bad)
    finally:
        http.close()
    assert wmg.router.requests == []


def test_a_not_found_answer_still_records_the_disease_mode(tmp_path):
    payload = query_payload()
    payload["expression_summary"] = {}
    result, wmg = go(tmp_path, Wmg(payload))
    assert result.status == "not_found_in_source" and result.disease_filter == "normal"
    assert bodies(wmg, "query")[0]["filter"]["disease_ontology_term_ids"] == ["PATO:0000461"]


# ============================================================================== 4. development stage


def _keys(node: Any) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


@pytest.mark.parametrize("include_disease", [False, True])
def test_no_development_stage_filter_is_ever_sent(tmp_path, include_disease):
    result, wmg = go(tmp_path, include_disease=include_disease)
    for _, body in wmg.bodies:
        assert not any("development_stage" in k for k in _keys(body)), body
    assert "pooled" in result.development_stage
    assert any(n.startswith("Development stage: all stages pooled") for n in result.notes)


# ============================================================================== 5. the tool layer


class ToolEnv:
    def __init__(self, tmp_path: Path, settings: Settings | None = None, wmg: Wmg | None = None) -> None:
        self.env = ScEnv(tmp_path, records=[], settings=settings)
        self.wmg = wmg or wmg_world()
        self.atlas = make_atlas_client(tmp_path / "wmg-cache", transport=httpx.MockTransport(self.wmg.router),
                                       retry=RetryPolicy(max_attempts=2), sleep=self.env.fake.sleep)
        support = SingleCellSupport(self.env.http, self.env.cxg_http, self.env.cache_dir, self.env.settings,
                                    atlas_http=self.atlas, now=lambda: FROZEN_NOW)
        self.registry = ToolRegistry()
        for t in make_singlecell_tools(support):
            self.registry.register(t)

    def run(self, args: Any):
        try:
            return self.registry.execute("expression_across_body", args, ToolContext(run_id="run-9-7"))
        finally:
            self.close()

    def close(self) -> None:
        self.atlas.close()
        self.env.close()


def test_the_tool_passes_the_default_floor_and_reports_mode_floor_and_stage(tmp_path):
    out = json.loads(ToolEnv(tmp_path).run({"gene": "TREM2", "top_n": 10}).content)
    assert out["status"] == "ok"
    assert out["min_tissue_cells"] == 5000
    assert out["disease_filter"] == "normal"
    assert "pooled" in out["development_stage"]
    assert [t["tissue_id"] for t in out["top_tissues"]] == [BIG, SMALL]
    assert all("wilson_lower_95" in t and "n_cells" in t for t in out["top_tissues"])


def test_changing_the_setting_changes_the_floor_the_tool_uses(tmp_path):
    env = ToolEnv(tmp_path, settings=Settings(atlas_min_tissue_cells=6000))
    out = json.loads(env.run({"gene": "TREM2", "top_n": 10}).content)
    assert out["min_tissue_cells"] == 6000 and out["counts"]["min_tissue_cells"] == 6000
    assert [t["tissue_id"] for t in out["top_tissues"]] == [BIG]  # SMALL (5,000 cells) now under the floor
    assert out["counts"]["tissues_below_tissue_cell_floor"] == 3
    assert any("6,000" in n for n in out["notes"])


def test_a_low_setting_admits_small_tissues_through_the_tool(tmp_path):
    env = ToolEnv(tmp_path, settings=Settings(atlas_min_tissue_cells=500))
    out = json.loads(env.run({"gene": "TREM2", "top_n": 10}).content)
    assert out["min_tissue_cells"] == 500
    ids = [t["tissue_id"] for t in out["top_tissues"]]
    assert TINY in ids and EDGE in ids


def test_the_tool_sends_the_healthy_filter(tmp_path):
    env = ToolEnv(tmp_path)
    env.run({"gene": "TREM2", "top_n": 10})
    assert all(b["filter"].get("disease_ontology_term_ids") == ["PATO:0000461"] for _, b in env.wmg.bodies)


@pytest.mark.parametrize("extra", [
    {"include_disease": True}, {"include_disease": False}, {"min_tissue_cells": 10},
    {"disease": "all"}, {"development_stage": "adult"},
])
def test_the_model_cannot_pass_disease_floor_or_stage_arguments(tmp_path, extra):
    env = ToolEnv(tmp_path)
    result = env.run({"gene": "TREM2", "top_n": 10, **extra})
    assert not result.ok and result.error_kind == "invalid_arguments"
    assert env.wmg.router.requests == []


def test_the_tool_has_no_new_input_property_and_stays_strict(tmp_path):
    env = ToolEnv(tmp_path)
    specs = env.registry.specs()
    env.close()
    spec = next(s for s in specs if s.name == "expression_across_body")
    assert set(spec.input_schema["properties"]) == {"gene", "top_n"}
    assert set(spec.input_schema["required"]) == {"gene", "top_n"}
    assert spec.strict is True and strict_budget(specs).fits


WORDING_SWEEP = re.compile(r"\b(prove[sn]?|proof|established|validated)\b", re.IGNORECASE)


def test_the_tool_description_and_field_descriptions_pass_the_wording_sweep(tmp_path):
    env = ToolEnv(tmp_path)
    specs = env.registry.specs()
    env.close()
    spec = next(s for s in specs if s.name == "expression_across_body")
    texts = [spec.description] + [p.get("description", "") for p in spec.input_schema["properties"].values()]
    for text in texts:
        assert not WORDING_SWEEP.search(text), text
    assert "healthy donors only by default" in spec.description
    assert "Wilson" in spec.description


def test_result_notes_and_statements_pass_the_wording_sweep(tmp_path):
    for include_disease in (False, True):
        result, _ = go(tmp_path / str(include_disease), include_disease=include_disease)
        for text in result.notes + result.statements + result.reasons + [result.development_stage]:
            assert not WORDING_SWEEP.search(text), text


# ============================================================================== 6. within-tissue view under healthy mode


def test_the_within_tissue_view_works_in_healthy_mode_and_covers_only_ranked_tissues(tmp_path):
    result, wmg = go(tmp_path)
    assert [e.tissue_id for e in result.within_tissue] == [t.tissue_id for t in result.top_tissues]
    assert all(e.status == "ok" and e.cell_types for e in result.within_tissue)
    assert all(e.cell_types[0].cell_type_id == CELL for e in result.within_tissue)
    checked = {b["filter"]["tissue_ontology_term_ids"][0] for b in bodies(wmg, "filters")}
    assert TINY not in {e.tissue_id for e in result.within_tissue}
    assert {e.tissue_id for e in result.within_tissue} <= checked
    assert len(bodies(wmg, "filters")) <= ATLAS_MAX_FILTER_CALLS


def test_many_tissues_in_healthy_mode_stay_within_the_filter_budget(tmp_path):
    summary: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    annotated: dict[str, list[str]] = {}
    for i in range(30):
        tid = f"UBERON:{2000000 + i:07d}"
        cells = {f"CL:{3000000 + c:07d}": ct(500 + c, 0.5) for c in range(3)}
        summary[tid] = tissue(1000 + i, 0.1, **cells)
        labels[tid] = {"tissue_stats": label(f"tissue {i:02d}", 10_000),
                       **{cid: label(f"cell {cid}", 1000) for cid in cells}}
        annotated[tid] = list(cells)
    result, wmg = go(tmp_path, Wmg(query_payload(summary=summary, labels=labels), annotated=annotated), top_n=25)
    filters = bodies(wmg, "filters")
    assert len(filters) <= ATLAS_MAX_FILTER_CALLS
    assert all(b["filter"]["disease_ontology_term_ids"] == ["PATO:0000461"] for b in filters)
    assert len({b["filter"]["tissue_ontology_term_ids"][0] for b in filters}) == len(filters)  # once per tissue
    assert len(result.within_tissue) == ea.ATLAS_WITHIN_TISSUES
    # The body-wide walk may spend the shared budget on other tissues; an unchecked top tissue lists nothing and
    # is said so (fail closed), never shown with unchecked rows.
    for entry in result.within_tissue:
        assert entry.status in {"ok", "not_checked"}
        if entry.status == "not_checked":
            assert entry.cell_types == [] and entry.n_not_shown > 0
            assert any(entry.tissue_label in r and "annotation check is limited" in r for r in result.reasons)


def test_the_within_tissue_view_in_pooled_mode_uses_unfiltered_annotations(tmp_path):
    result, wmg = go(tmp_path, include_disease=True)
    assert result.within_tissue and all(e.status == "ok" for e in result.within_tissue)
    assert all("disease_ontology_term_ids" not in b["filter"] for b in bodies(wmg, "filters"))
