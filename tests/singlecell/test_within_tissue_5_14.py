"""Adversarial tests for piece 5.14, part 1: the within-tissue cell-type view of the CELLxGENE atlas.

Read against contract 17.8 piece 5.14 item 1 ("for each of the top tissues, its top cell types ranked within that
tissue (same floors, same annotated-cell-type check), so niche cell types no longer crowd out the main tissues"),
17.2 (rank by fraction expressing with a floor on expressing cells, never by mean; descriptive wording) and 17.5
(frac_expressing = n / n_cells, ranking uses the lower of that and api_pc).

No network: the Gene Expression API is the recording `Wmg` fake from test_expression_atlas.py (an httpx
MockTransport router), so every /wmg/v2/filters POST is counted. No LLM is involved in this module.

The default world ("niche"):
  brain   tpc 0.50: leukocyte 0.9 (NOT annotated, rollup only), microglial cell 0.4, astrocyte 0.3,
                    oligodendrocyte 0.2, neuron 0.1, pericyte 150/151 (below the 200-expressing-cell floor)
  lung    tpc 0.40: macrophage 0.3, alveolar macrophage 0.25, T cell 700/1000 but api_pc 0.05 (ranks by 0.05)
  liver   tpc 0.30: alpha/beta/delta/gamma cell, all 400/1000 (a four-way tie)
  heart   tpc 0.20: cardiac muscle cell 0.3
  kidney  tpc 0.10: podocyte 0.3
  testis  tpc 0.05: five niche cell types at 98-99.7% (they own the body-wide top 5)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from bioagents.singlecell import expression_atlas as ea
from bioagents.singlecell.expression_atlas import (
    ATLAS_MAX_FILTER_CALLS,
    ATLAS_WITHIN_CELL_TYPES,
    ATLAS_WITHIN_TISSUES,
    AtlasTissueCellTypes,
    expression_across_body,
)
from tests.singlecell.test_expression_atlas import (
    FORBIDDEN_WORDING,
    TREM2,
    Wmg,
    client,
    ct,
    label,
    query_payload,
    tissue,
)

BRAIN, LUNG, LIVER, HEART, KIDNEY, TESTIS = (
    "UBERON:0000955", "UBERON:0002048", "UBERON:0002107", "UBERON:0000948", "UBERON:0002113", "UBERON:0000473")
MICRO, ASTRO, OLIGO, NEURON, PERI, LEUKO = (
    "CL:0000129", "CL:0000127", "CL:0000128", "CL:0000540", "CL:0000669", "CL:0000738")
ALV, TCELL, MACRO = "CL:0000583", "CL:0000084", "CL:0000235"
ALPHA, BETA, DELTA, GAMMA = "CL:0000171", "CL:0000169", "CL:0000173", "CL:0002275"
CARDIO, POD = "CL:0000746", "CL:0000653"
NICHE = ["CL:0000216", "CL:0000178", "CL:0000018", "CL:0000017", "CL:0000020"]


@dataclass
class C:
    """One cell type in one tissue: expressing cells, cells of the type, the API's pc, annotation, tpc."""

    cid: str
    name: str
    n: int
    total: int
    pc: float | None = None  # None: the honest n / total
    annotated: bool = True
    tpc: float = 0.01


@dataclass
class T:
    tid: str
    name: str
    n: int
    tpc: float
    total: int
    cells: list[C]


def niche_tissues(*, liver_order: list[str] | None = None) -> list[T]:
    liver = {ALPHA: C(ALPHA, "alpha cell", 400, 1000), BETA: C(BETA, "beta cell", 400, 1000),
             DELTA: C(DELTA, "delta cell", 400, 1000), GAMMA: C(GAMMA, "gamma cell", 400, 1000)}
    order = liver_order or [ALPHA, BETA, DELTA, GAMMA]
    return [
        T(BRAIN, "brain", 5000, 0.50, 10_000, [
            C(MICRO, "microglial cell", 2000, 5000), C(ASTRO, "astrocyte", 1500, 5000),
            C(OLIGO, "oligodendrocyte", 1000, 5000), C(NEURON, "neuron", 500, 5000),
            C(PERI, "pericyte", 150, 151), C(LEUKO, "leukocyte", 4500, 5000, annotated=False)]),
        T(LUNG, "lung", 4000, 0.40, 10_000, [
            C(ALV, "alveolar macrophage", 1000, 4000), C(TCELL, "T cell", 700, 1000, pc=0.05),
            C(MACRO, "macrophage", 600, 2000)]),
        T(LIVER, "liver", 3000, 0.30, 10_000, [liver[c] for c in order]),
        T(HEART, "heart", 2000, 0.20, 10_000, [C(CARDIO, "cardiac muscle cell", 900, 3000)]),
        T(KIDNEY, "kidney", 1000, 0.10, 10_000, [C(POD, "podocyte", 300, 1000)]),
        T(TESTIS, "testis", 1500, 0.05, 30_000, [
            C(cid, f"niche cell {i}", 299 - i, 300) for i, cid in enumerate(NICHE)]),
    ]


def build(tissues: list[T]) -> Wmg:
    summary: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    annotated: dict[str, list[str]] = {}
    for t in tissues:
        summary[t.tid] = tissue(t.n, t.tpc, **{
            c.cid: ct(c.n, c.n / c.total if c.pc is None else c.pc, tpc=c.tpc) for c in t.cells})
        labels[t.tid] = {"tissue_stats": label(t.name, t.total), **{c.cid: label(c.name, c.total) for c in t.cells}}
        annotated[t.tid] = [c.cid for c in t.cells if c.annotated]
    return Wmg(query_payload(summary=summary, labels=labels), annotated=annotated)


def run(tmp_path: Path, wmg: Wmg, **kw: Any):
    http = client(tmp_path, wmg)
    try:
        return expression_across_body(http, TREM2, **kw)
    finally:
        http.close()


def entry(result, tissue_id: str) -> AtlasTissueCellTypes:
    return next(e for e in result.within_tissue if e.tissue_id == tissue_id)


def ids(e: AtlasTissueCellTypes) -> list[str]:
    return [r.cell_type_id for r in e.cell_types]


def filter_tissues(wmg: Wmg) -> list[str]:
    return [b["filter"]["tissue_ontology_term_ids"][0] for k, b in wmg.bodies if k == "filters"]


# ------------------------------------------------------------------------------------------ constants


def test_the_within_tissue_limits_are_the_documented_values():
    assert ATLAS_WITHIN_TISSUES == 5
    assert ATLAS_WITHIN_CELL_TYPES == 3
    assert ATLAS_MAX_FILTER_CALLS == 15


# ------------------------------------------------------------------------------------------ niche cell types


def test_niche_cell_types_own_the_body_wide_list_but_not_the_top_tissues_breakdown(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5)
    assert {r.tissue_id for r in result.top_cell_types} == {TESTIS}  # the body-wide list is all niche
    assert [e.tissue_id for e in result.within_tissue] == [BRAIN, LUNG, LIVER, HEART, KIDNEY]
    assert [e.tissue_rank for e in result.within_tissue] == [1, 2, 3, 4, 5]
    assert ids(entry(result, BRAIN)) == [MICRO, ASTRO, OLIGO]
    for e in result.within_tissue:
        assert not set(ids(e)) & set(NICHE), e.tissue_label


def test_a_low_ranked_tissue_gets_no_breakdown_and_the_note_says_so(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=10)
    assert TESTIS not in [e.tissue_id for e in result.within_tissue]
    assert len(result.top_tissues) == 6
    assert any("top 5 of 6 ranked tissues" in n for n in result.notes), result.notes


def test_within_tissue_never_lists_more_than_three_cell_types_or_five_tissues(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=25)
    assert len(result.within_tissue) <= ATLAS_WITHIN_TISSUES
    assert all(len(e.cell_types) <= ATLAS_WITHIN_CELL_TYPES for e in result.within_tissue)


def test_with_fewer_top_tissues_than_five_only_those_are_broken_down_and_it_is_noted(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=2)
    assert [e.tissue_id for e in result.within_tissue] == [BRAIN, LUNG]
    assert any("top 2 of 6" in n for n in result.notes), result.notes


# ------------------------------------------------------------------------------------------ same rules as body-wide


def test_the_expressing_cell_floor_applies_inside_a_tissue(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5)
    brain = entry(result, BRAIN)
    assert PERI not in ids(brain)
    # micro, astro, oligo, neuron, leukocyte reach the floor; pericyte (150 expressing) does not
    assert brain.n_ranked_in_tissue == 5


def test_a_floor_raised_above_every_row_of_a_tissue_is_none_above_floor_with_a_note(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5, min_cells=950)
    kidney = entry(result, KIDNEY)
    assert kidney.status == "none_above_floor"
    assert kidney.cell_types == [] and kidney.n_ranked_in_tissue == 0
    assert kidney.note
    assert ids(entry(result, BRAIN)) == [MICRO, ASTRO, OLIGO]  # 2000, 1500, 1000 expressing


def test_an_unannotated_rollup_term_is_excluded_and_counted(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5)
    brain = entry(result, BRAIN)
    assert LEUKO not in ids(brain)  # 0.9, the highest fraction in brain, but no dataset annotates it there
    assert brain.n_rollup_only_dropped == 1


def test_a_tissue_whose_ranked_rows_are_all_rollup_only_lists_nothing_and_says_why(tmp_path):
    tissues = niche_tissues()
    for c in tissues[4].cells:  # kidney
        c.annotated = False
    result = run(tmp_path, build(tissues), top_n=5)
    kidney = entry(result, KIDNEY)
    assert kidney.status == "ok" and kidney.cell_types == []
    assert kidney.n_rollup_only_dropped == 1 and kidney.n_not_shown == 0
    assert "annotated" in kidney.note


def test_ranking_inside_a_tissue_uses_the_lower_of_frac_and_api_pc(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5)
    lung = entry(result, LUNG)
    # T cell is 700/1000 = 0.7 but api_pc 0.05: it must rank last, not first
    assert ids(lung) == [MACRO, ALV, TCELL]


def test_ranking_inside_a_tissue_is_never_by_mean(tmp_path):
    tissues = niche_tissues()
    wmg = build(tissues)
    # give the lowest-fraction brain cell type an enormous mean
    wmg.query["expression_summary"][TREM2.ensembl_id][BRAIN][NEURON]["aggregated"]["me"] = 99.0
    result = run(tmp_path, wmg, top_n=5)
    assert NEURON not in ids(entry(result, BRAIN))


def test_ties_are_broken_by_expressing_cells_then_label_whatever_the_input_order(tmp_path):
    forward = run(tmp_path / "a", build(niche_tissues()), top_n=5)
    backward = run(tmp_path / "b", build(niche_tissues(liver_order=[GAMMA, DELTA, BETA, ALPHA])), top_n=5)
    assert ids(entry(forward, LIVER)) == [ALPHA, BETA, DELTA]  # alpha < beta < delta < gamma
    assert ids(entry(backward, LIVER)) == ids(entry(forward, LIVER))
    assert entry(forward, LIVER).n_not_shown == 1


def test_an_equal_fraction_with_more_expressing_cells_ranks_first(tmp_path):
    tissues = niche_tissues()
    tissues[2].cells[3] = C(GAMMA, "gamma cell", 800, 2000)  # 0.4 like the others, more cells
    result = run(tmp_path, build(tissues), top_n=5)
    assert ids(entry(result, LIVER))[0] == GAMMA


# ------------------------------------------------------------------------------------------ counts and notes


def test_counts_add_up_for_every_entry_so_nothing_is_dropped_silently(tmp_path):
    for top_n, calls in ((5, 15), (5, 3), (25, 1), (25, 0)):
        result = run(tmp_path / f"{top_n}-{calls}", build(niche_tissues()), top_n=top_n, max_filter_calls=calls)
        for e in result.within_tissue:
            total = len(e.cell_types) + e.n_rollup_only_dropped + e.n_not_shown
            assert total == e.n_ranked_in_tissue, (top_n, calls, e)


def test_rows_beyond_the_limit_are_counted_and_noted_never_silent(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5)
    brain = entry(result, BRAIN)
    assert brain.n_not_shown == 1  # neuron, never reached
    assert "1 more" in brain.note and "not shown" in brain.note
    lung = entry(result, LUNG)
    assert lung.n_not_shown == 0 and lung.note == ""


def test_the_within_statement_states_rows_not_shown(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5)
    brain_sentence = next(s for s in result.statements if "cell types of brain" in s)
    assert "1 more ranked row(s) not shown" in brain_sentence
    lung_sentence = next(s for s in result.statements if "cell types of lung" in s)
    assert "not shown" not in lung_sentence


# ------------------------------------------------------------------------------------------ the filter-call budget


def test_annotation_answers_are_fetched_once_per_tissue_and_shared_by_both_views(tmp_path):
    wmg = build(niche_tissues())
    result = run(tmp_path, wmg, top_n=25)  # the body-wide walk reaches every tissue
    posted = filter_tissues(wmg)
    assert len(posted) == len(set(posted)), posted
    assert set(posted) == {BRAIN, LUNG, LIVER, HEART, KIDNEY, TESTIS}
    assert all(e.status == "ok" for e in result.within_tissue)
    assert sorted(result.tissues_checked_for_annotation) == sorted(posted)


def test_the_within_view_fetches_tissues_the_body_wide_walk_never_reached(tmp_path):
    wmg = build(niche_tissues())
    run(tmp_path, wmg, top_n=5)
    posted = filter_tissues(wmg)
    assert posted == [TESTIS, BRAIN, LUNG, LIVER, HEART, KIDNEY]


def test_when_the_budget_runs_out_later_tissues_are_not_checked_with_a_reason(tmp_path):
    wmg = build(niche_tissues())
    result = run(tmp_path, wmg, top_n=5, max_filter_calls=3)
    posted = filter_tissues(wmg)
    assert len(posted) == 3 and len(set(posted)) == 3
    assert [e.status for e in result.within_tissue] == ["ok", "ok", "not_checked", "not_checked", "not_checked"]
    for e in result.within_tissue[2:]:
        assert e.cell_types == []
        assert e.n_not_shown == e.n_ranked_in_tissue > 0
        assert "limited to 3 tissues" in e.note
    reason = next(r for r in result.reasons if "within-tissue view" in r)
    for name in ("liver", "heart", "kidney"):
        assert name in reason
    assert "brain" not in reason


def test_a_tissue_already_fetched_by_the_body_wide_walk_is_used_after_the_budget_is_spent(tmp_path):
    wmg = build(niche_tissues())
    result = run(tmp_path, wmg, top_n=7, max_filter_calls=2)
    posted = filter_tissues(wmg)
    assert posted == [TESTIS, BRAIN]
    assert entry(result, BRAIN).status == "ok" and ids(entry(result, BRAIN)) == [MICRO, ASTRO, OLIGO]
    assert [entry(result, t).status for t in (LUNG, LIVER, HEART, KIDNEY)] == ["not_checked"] * 4


def test_a_zero_budget_makes_no_annotation_call_and_lists_nothing(tmp_path):
    wmg = build(niche_tissues())
    result = run(tmp_path, wmg, top_n=5, max_filter_calls=0)
    assert filter_tissues(wmg) == []
    assert result.top_cell_types == []
    assert all(e.status == "not_checked" and not e.cell_types for e in result.within_tissue)
    assert not any("cell types of" in s for s in result.statements)


@pytest.mark.parametrize("calls", [1, 2, 4, 6, 15])
def test_annotation_fetches_never_exceed_the_budget_and_no_tissue_is_fetched_twice(tmp_path, calls):
    for top_n in (1, 5, 10, 25):
        wmg = build(niche_tissues())
        run(tmp_path / f"{top_n}", wmg, top_n=top_n, max_filter_calls=calls)
        posted = filter_tissues(wmg)
        assert len(posted) <= calls, (top_n, posted)
        assert len(posted) == len(set(posted)), (top_n, posted)


def test_the_default_budget_is_shared_not_doubled(tmp_path, monkeypatch):
    # Twenty tissues, each with one annotated cell type: body-wide plus within-tissue must stay inside 15 calls.
    tissues = [T(f"UBERON:99{i:05d}", f"tissue {i:02d}", 1000, 0.5 - i * 0.01, 10_000,
                 [C(f"CL:99{i:05d}", f"cell {i:02d}", 900 - i, 1000)]) for i in range(20)]
    wmg = build(tissues)
    run(tmp_path, wmg, top_n=25)
    posted = filter_tissues(wmg)
    assert len(posted) == ATLAS_MAX_FILTER_CALLS and len(set(posted)) == len(posted)


# ------------------------------------------------------------------------------------------ inconsistent rows


@pytest.mark.parametrize("bad, why", [
    (C("CL:0000999", "over-counted cell", 600, 500), "more expressing cells than cells"),
    (C("CL:0000999", "inflated cell", 400, 1000, pc=1.5), "api_pc above 1"),
    (C("CL:0000999", "negative cell", 400, 1000, pc=-0.2), "api_pc below 0"),
    (C("CL:0000999", "tissue-overflow cell", 400, 1000, tpc=1.7), "fraction of tissue cells above 1"),
])
def test_an_inconsistent_cell_type_row_never_appears_in_either_view(tmp_path, bad, why):
    good = C("CL:0000998", "good cell", 300, 1000)
    tissues = [T(BRAIN, "brain", 2000, 0.3, 10_000, [good, bad])]
    result = run(tmp_path, build(tissues), top_n=5)
    listed = [r.cell_type_id for r in result.top_cell_types]
    within = [r.cell_type_id for e in result.within_tissue for r in e.cell_types]
    assert bad.cid not in listed, why
    assert bad.cid not in within, why
    assert good.cid in listed and good.cid in within
    assert not any(bad.name in s for s in result.statements), why


def test_an_inconsistent_tissue_is_never_ranked_or_broken_down(tmp_path):
    tissues = niche_tissues()
    tissues[0] = T(BRAIN, "brain", 5000, 1.3, 10_000, tissues[0].cells)  # tpc above 1
    result = run(tmp_path, build(tissues), top_n=5)
    assert BRAIN not in [t.tissue_id for t in result.top_tissues]
    assert BRAIN not in [e.tissue_id for e in result.within_tissue]
    assert result.counts["tissue_rows_inconsistent_dropped"] == 1


def test_every_listed_within_row_is_internally_consistent(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=10)
    for e in result.within_tissue:
        for r in e.cell_types:
            assert 0 <= r.n_expressing <= r.n_cells
            assert 0.0 <= r.frac_expressing <= 1.0 and 0.0 <= r.api_pc <= 1.0
            assert r.frac_expressing == pytest.approx(r.n_expressing / r.n_cells)
            assert r.n_expressing >= result.min_expressing_cells


# ------------------------------------------------------------------------------------------ statements


_LISTED = re.compile(r"'([^']+)'(?: \(an ontology id; CELLxGENE gave no name\))? (\d+\.\d)% \(([\d,]+) of ([\d,]+) cells\)")


def test_each_within_statement_number_is_the_rows_own_number(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=10)
    checked = 0
    for e in result.within_tissue:
        if not e.cell_types:
            continue
        sentence = next(s for s in result.statements if f"cell types of {e.tissue_label} " in s)
        assert f"(tissue rank {e.tissue_rank})" in sentence
        listed = _LISTED.findall(sentence)
        assert [name for name, *_ in listed] == [r.cell_type_label for r in e.cell_types]
        for (name, pct, n, total), r in zip(listed, e.cell_types):
            assert pct == f"{100 * r.frac_expressing:.1f}", name
            assert int(n.replace(",", "")) == r.n_expressing
            assert int(total.replace(",", "")) == r.n_cells
            checked += 1
    assert checked >= 9


def test_the_percent_is_frac_expressing_not_the_inflated_api_pc(tmp_path):
    tissues = [T(BRAIN, "brain", 2000, 0.3, 10_000, [C(MICRO, "microglial cell", 300, 1000, pc=0.9)])]
    result = run(tmp_path, build(tissues), top_n=5)
    sentence = next(s for s in result.statements if "cell types of brain" in s)
    assert "30.0%" in sentence and "90.0%" not in sentence


def test_entries_listing_nothing_produce_no_within_statement(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=5, max_filter_calls=3)
    for name in ("liver", "heart", "kidney"):
        assert not any(f"cell types of {name} " in s for s in result.statements), name


def test_within_statements_are_descriptive_only(tmp_path):
    result = run(tmp_path, build(niche_tissues()), top_n=10, max_filter_calls=4)
    for s in result.statements:
        assert not FORBIDDEN_WORDING.search(s), s
    assert any("not found in this view" in n and "never 'not expressed'" in n for n in result.notes)


def test_statements_for_without_within_tissue_is_unchanged():
    assert ea.statements_for("TREM2", [], [], "snap") == []
    entry_ = AtlasTissueCellTypes(tissue_id=BRAIN, tissue_label="brain", tissue_rank=1, status="not_checked",
                                  n_ranked_in_tissue=4, n_not_shown=4)
    assert ea.statements_for("TREM2", [], [], "snap", [entry_]) == []
