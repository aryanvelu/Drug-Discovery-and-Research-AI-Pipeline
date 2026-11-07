"""Piece 9.7 through the gene profile: the new numbers in CELLxGENE tissue rows (total cells, Wilson lower bound)
pass the narrative number check only for a statement naming that tissue (contract 19.7, 17.6, 15.12 row rule).

Gathering is stubbed (gene_profile_helpers); narrative checks go through the real `submit_report` tool. No network,
no database, no API key, no real LLM.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.singlecell.expression_atlas import wilson_lower_bound
from tests.agents.gene_profile_helpers import HGNC, World, atlas_ok, failures_of, run_profile, stmt

BRAIN, LIVER = "UBERON:0000955", "UBERON:0002107"
BRAIN_N, BRAIN_TOTAL = 45_670, 100_000
LIVER_N, LIVER_TOTAL = 3_921, 10_000


def trow(tid: str, name: str, n: int, total: int) -> dict[str, Any]:
    return {"tissue_id": tid, "tissue_label": name, "label_resolved": True, "frac_expressing": n / total,
            "n_expressing": n, "n_cells": total, "mean_ln_cptt_expressing": 1.5,
            "wilson_lower_95": wilson_lower_bound(n, total)}


def pct(fraction: float) -> str:
    return f"{100.0 * fraction:.1f}%"


BRAIN_WILSON = pct(wilson_lower_bound(BRAIN_N, BRAIN_TOTAL))
LIVER_WILSON = pct(wilson_lower_bound(LIVER_N, LIVER_TOTAL))


@pytest.fixture
def run97(monkeypatch, tmp_path):
    world = World()
    out = atlas_ok()
    out["top_tissues"] = [trow(BRAIN, "brain", BRAIN_N, BRAIN_TOTAL), trow(LIVER, "liver", LIVER_N, LIVER_TOTAL)]
    out.update({"min_expressing_cells": 200, "min_tissue_cells": 5000, "disease_filter": "normal",
                "development_stage": "all stages pooled (adult-only filtering not available from the API)"})
    world.atlas = out
    return run_profile(monkeypatch, tmp_path, world)


def test_fixture_numbers_are_distinct_between_tissues():
    assert BRAIN_WILSON != LIVER_WILSON and BRAIN_WILSON != pct(BRAIN_N / BRAIN_TOTAL)


def test_total_cells_and_wilson_percentage_are_accepted_for_the_named_tissue(run97):
    s = stmt("body_expression", HGNC,
             f"APOE is detected in 45.7% of all sampled cells in brain ({BRAIN_N:,} of {BRAIN_TOTAL:,} cells; "
             f"Wilson lower bound {BRAIN_WILSON}; healthy donors only).")
    assert failures_of(run97, s) == []


def test_the_other_tissue_is_accepted_with_its_own_numbers(run97):
    s = stmt("body_expression", HGNC,
             f"APOE is detected in 39.2% of all sampled cells in liver ({LIVER_N:,} of {LIVER_TOTAL:,} cells; "
             f"Wilson lower bound {LIVER_WILSON}; healthy donors only).")
    assert failures_of(run97, s) == []


def test_the_total_cell_count_alone_is_accepted_for_the_named_tissue(run97):
    s = stmt("body_expression", HGNC, f"In brain, CELLxGENE sampled {BRAIN_TOTAL:,} cells from healthy donors.")
    assert failures_of(run97, s) == []


def test_brain_numbers_are_refused_for_liver(run97):
    s = stmt("body_expression", HGNC,
             f"APOE is detected in 45.7% of all sampled cells in liver ({BRAIN_N:,} of {BRAIN_TOTAL:,} cells; "
             f"Wilson lower bound {BRAIN_WILSON}).")
    failures = failures_of(run97, s)
    assert failures and any("one body_expression row" in f for f in failures), failures


def test_a_wilson_percentage_from_another_tissue_is_refused(run97):
    s = stmt("body_expression", HGNC, f"In liver the Wilson lower bound is {BRAIN_WILSON}.")
    assert failures_of(run97, s)


def test_a_total_cell_count_from_another_tissue_is_refused(run97):
    s = stmt("body_expression", HGNC, f"In liver, CELLxGENE sampled {BRAIN_TOTAL:,} cells.")
    assert failures_of(run97, s)


def test_a_wilson_percentage_is_value_times_100_not_the_raw_fraction(run97):
    raw = f"{wilson_lower_bound(BRAIN_N, BRAIN_TOTAL):.4f}"
    s = stmt("body_expression", HGNC, f"In brain the Wilson lower bound is {raw}%.")
    assert failures_of(run97, s)


def test_numbers_with_no_tissue_named_are_refused(run97):
    s = stmt("body_expression", HGNC, f"APOE is detected in {BRAIN_N:,} of {BRAIN_TOTAL:,} sampled cells.")
    assert failures_of(run97, s)


def test_the_tools_own_tissue_sentence_quoted_verbatim_is_accepted(run97):
    """The tool's tissue statement says 'Wilson lower bound X%' (the 95% level is stated once in the notes, not in the sentence). A narrative copying that sentence for the
    right tissue should pass: '95%' is the confidence level, not a data value."""
    s = stmt("body_expression", HGNC,
             f"APOE is detected in 45.7% of all sampled cells in brain ({BRAIN_N:,} of {BRAIN_TOTAL:,} cells; "
             f"Wilson lower bound {BRAIN_WILSON}; healthy donors only; all development stages pooled).")
    assert failures_of(run97, s) == []
