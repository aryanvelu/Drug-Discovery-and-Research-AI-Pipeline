"""Wave 5c code-review fix 2 (contract 15.12 row scoping, 17.8): a body-wide CELLxGENE cell-type row is one cell
type in ONE tissue, so a statement using its numbers must name both the cell type and that row's tissue. Before the
fix the row was named by its cell type only, so "in brain, X% of endothelial cells" could be backed by the lung
endothelial row.

Real `submit_report` through the gene-profile test rig (tests/agents/gene_profile_helpers.py); no network, no LLM.
"""
from __future__ import annotations

from typing import Any

from bioagents.agents import gene_profile as gp
from tests.agents.gene_profile_helpers import HGNC, World, atlas_ok, failures_of, run_profile, stmt


def _row(tissue: str, cell: str, frac: float, n: int, total: int, tissue_id: str, cell_id: str) -> dict[str, Any]:
    return {"tissue_id": tissue_id, "tissue_label": tissue, "cell_type_id": cell_id, "cell_type_label": cell,
            "frac_expressing": frac, "api_pc": frac, "denominator_mismatch": False, "n_expressing": n,
            "n_cells": total}


ENDOTHELIAL_ROWS = [
    _row("lung", "endothelial cell", 0.3012, 3012, 10000, "UBERON:0002048", "CL:0000115"),
    _row("brain", "endothelial cell", 0.1045, 418, 4000, "UBERON:0000955", "CL:0000115"),
]


def _run(monkeypatch, tmp_path, rows=ENDOTHELIAL_ROWS):
    world = World()
    world.atlas = atlas_ok(rows)
    return run_profile(monkeypatch, tmp_path, world)


def test_another_tissue_s_row_for_the_same_cell_type_cannot_back_the_statement(monkeypatch, tmp_path):
    r = _run(monkeypatch, tmp_path)
    found = failures_of(r, stmt("body_expression", HGNC, "In brain, APOE is expressed in 30.12% of endothelial cells."))
    assert any("30.12" in f and "not all in one body_expression row" in f for f in found), found


def test_the_row_s_own_tissue_backs_the_same_statement(monkeypatch, tmp_path):
    r = _run(monkeypatch, tmp_path)
    assert failures_of(r, stmt("body_expression", HGNC, "In lung, APOE is expressed in 30.12% of endothelial cells.")) == []
    assert failures_of(r, stmt("body_expression", HGNC,
                               "In brain, APOE is expressed in 10.45% of endothelial cells (418 of 4,000 cells).")) == []


def test_a_cell_type_statement_naming_no_tissue_is_refused(monkeypatch, tmp_path):
    r = _run(monkeypatch, tmp_path)
    found = failures_of(r, stmt("body_expression", HGNC, "APOE is expressed in 30.12% of endothelial cells."))
    assert any("not all in one body_expression row" in f and "cell type with its tissue" in f for f in found), found


def test_a_top_cell_type_row_without_a_tissue_label_backs_nothing():
    data = {"top_cell_types": [{"cell_type_label": "astrocyte", "frac_expressing": 0.5},
                               {"cell_type_label": "astrocyte", "tissue_label": "  ", "frac_expressing": 0.6},
                               {"cell_type_label": "astrocyte", "tissue_label": "brain", "frac_expressing": 0.7}]}
    _top, rows = gp.section_number_groups("body_expression", data)
    assert [(label.names(), [str(v) for _p, v in numbers]) for label, numbers in rows] == \
        [(("astrocyte", "brain"), ["0.7"])]


def test_within_tissue_sub_rows_keep_their_tissue_qualifier():
    data = {"within_tissue": [{"tissue_label": "brain", "n_cells": 9,
                               "cell_types": [{"cell_type_label": "astrocyte", "frac_expressing": 0.5}]}]}
    _top, rows = gp.section_number_groups("body_expression", data)
    names = sorted(label.names() for label, _numbers in rows)
    assert names == [("astrocyte", "brain"), ("brain",)]


def test_the_profile_s_own_top_cell_type_lines_name_the_row_s_tissue_and_pass(monkeypatch, tmp_path):
    r = _run(monkeypatch, tmp_path)
    lines = [line for line in r.profile.summary_lines if "of cells labelled 'endothelial cell'" in line]
    assert len(lines) == 2 and "in lung" in lines[0] and "in brain" in lines[1], lines
    for line in lines:
        # The code-written line up to its counts (the snapshot id and the detection rule after it are not row
        # numbers) passes the same check a model statement must pass.
        core = line.split("; CELLxGENE Gene Expression snapshot", 1)[0] + ")."
        assert failures_of(r, stmt("body_expression", HGNC, core)) == [], core
