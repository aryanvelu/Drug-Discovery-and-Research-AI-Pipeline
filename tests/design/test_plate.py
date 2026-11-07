"""Adversarial tests for seeded plate layouts (contract 19.1, piece 9.1)."""
from __future__ import annotations

import string

import pytest
from pydantic import ValidationError

from bioagents.design.plate import PlateLayoutError, plate_layout, usable_wells, well_name

CONDITIONS = ["vehicle", "drug_1uM", "drug_10uM", "positive"]


def well_map(layout) -> dict[str, str]:
    """well name -> condition name, checking no well is used twice."""
    out: dict[str, str] = {}
    for condition, wells in layout.wells_by_condition.items():
        for well in wells:
            assert well not in out, f"well {well} assigned twice"
            out[well] = condition
    return out


def test_same_seed_same_layout():
    a = plate_layout(CONDITIONS, 6, seed=42)
    b = plate_layout(CONDITIONS, 6, seed=42)
    assert a.model_dump() == b.model_dump()


@pytest.mark.parametrize("blocking", [True, False])
def test_different_seed_different_layout(blocking):
    a = plate_layout(CONDITIONS, 6, blocking=blocking, seed=1)
    b = plate_layout(CONDITIONS, 6, blocking=blocking, seed=2)
    assert a.wells_by_condition != b.wells_by_condition
    assert a.grid != b.grid


@pytest.mark.parametrize("fmt, shape", [(96, (8, 12)), (384, (16, 24))])
def test_plate_sizes(fmt, shape):
    layout = plate_layout(CONDITIONS, 3, plate_format=fmt, exclude_edges=False, seed=0)
    assert (layout.rows, layout.columns) == shape
    assert len(layout.grid) == shape[0]
    assert layout.wells_usable == shape[0] * shape[1]
    assert layout.wells_used == 12
    assert layout.wells_empty == shape[0] * shape[1] - 12
    assert layout.evidence_tier == "computational_prediction"


@pytest.mark.parametrize("fmt", [96, 384])
@pytest.mark.parametrize("blocking", [True, False])
def test_edge_exclusion_leaves_edges_empty(fmt, blocking):
    rows, cols = {96: (8, 12), 384: (16, 24)}[fmt]
    inner = (rows - 2) * (cols - 2)
    reps = inner // len(CONDITIONS)  # fill the inner wells as far as possible
    layout = plate_layout(CONDITIONS, reps, plate_format=fmt, exclude_edges=True, blocking=blocking, seed=7)
    last_row = string.ascii_uppercase[rows - 1]
    for well in well_map(layout):
        row, col = well[0], int(well[1:])
        assert row not in ("A", last_row), well
        assert col not in (1, cols), well
    # the grid's outer ring is empty
    first, last = layout.grid[0], layout.grid[-1]
    assert "C" not in first.split(":", 1)[1] and "C" not in last.split(":", 1)[1]
    for line in layout.grid:
        cells = line.split(":", 1)[1].split()
        assert len(cells) == cols
        assert cells[0] == "--" and cells[-1] == "--"
    assert layout.wells_usable == inner


def test_without_edge_exclusion_edges_can_be_used():
    layout = plate_layout(CONDITIONS, 24, plate_format=96, exclude_edges=False, seed=0)
    assert layout.wells_used == 96
    assert "A1" in well_map(layout)


@pytest.mark.parametrize("fmt, reps, conditions", [
    (96, 6, CONDITIONS),
    (384, 10, [f"c{i}" for i in range(24)]),
    (96, 1, ["only"]),
])
def test_blocking_puts_one_of_each_condition_per_block(fmt, reps, conditions):
    layout = plate_layout(conditions, reps, plate_format=fmt, exclude_edges=True, blocking=True, seed=3)
    by_well = well_map(layout)
    order = [well_name(r, c) for r, c in usable_wells(fmt, True)]
    k = len(conditions)
    assigned = [by_well[w] for w in order if w in by_well]
    assert len(assigned) == k * reps
    assert layout.blocks == reps
    for b in range(reps):
        block = assigned[b * k:(b + 1) * k]
        assert sorted(block) == sorted(conditions), f"block {b} is not one of each condition: {block}"


def test_blocked_layout_fills_consecutive_usable_wells():
    layout = plate_layout(CONDITIONS, 3, blocking=True, seed=0)
    by_well = well_map(layout)
    order = [well_name(r, c) for r, c in usable_wells(96, True)]
    assert set(by_well) == set(order[:12])


@pytest.mark.parametrize("blocking", [True, False])
@pytest.mark.parametrize("fmt", [96, 384])
def test_every_condition_gets_its_replicates(blocking, fmt):
    conditions = ["a", "b", "c", "d", "e"]
    layout = plate_layout(conditions, 7, plate_format=fmt, blocking=blocking, seed=11)
    assert set(layout.wells_by_condition) == set(conditions)
    for wells in layout.wells_by_condition.values():
        assert len(wells) == 7
    assert layout.wells_used == 35
    assert set(layout.codes.values()) == set(conditions)
    # the grid shows exactly the used wells with codes
    coded = sum(1 for line in layout.grid for cell in line.split(":", 1)[1].split() if cell != "--")
    assert coded == 35


def test_grid_codes_match_wells_by_condition():
    layout = plate_layout(CONDITIONS, 5, seed=9)
    code_of = {name: code for code, name in layout.codes.items()}
    for line in layout.grid:
        row, cells = line.split(":", 1)
        for col, cell in enumerate(cells.split(), start=1):
            well = f"{row}{col}"
            if cell == "--":
                assert all(well not in w for w in layout.wells_by_condition.values())
            else:
                assert well in layout.wells_by_condition[layout.codes[cell]]
                assert code_of[layout.codes[cell]] == cell


def test_exactly_full_inner_plate_fits():
    conds = [f"c{i}" for i in range(6)]
    layout = plate_layout(conds, 10, plate_format=96, exclude_edges=True, seed=0)  # 60 of 60
    assert layout.wells_used == 60 and layout.wells_usable == 60


@pytest.mark.parametrize("conditions, reps, fmt, edges", [
    ([f"c{i}" for i in range(7)], 9, 96, True),     # 63 > 60
    ([f"c{i}" for i in range(6)], 11, 96, True),    # 66 > 60
    (["a", "b"], 49, 96, False),                    # 98 > 96
    ([f"c{i}" for i in range(24)], 13, 384, True),  # 312 > 308
    (["a"], 385 - 1, 96, False),                    # 384 > 96
])
def test_refuses_designs_that_do_not_fit(conditions, reps, fmt, edges):
    with pytest.raises(PlateLayoutError, match="usable wells"):
        plate_layout(conditions, reps, plate_format=fmt, exclude_edges=edges, seed=0)


@pytest.mark.parametrize("conditions", [["dmso", "dmso"], ["DMSO", "dmso"], ["a", "b", "A"]])
def test_duplicate_condition_names_refused(conditions):
    with pytest.raises(ValidationError, match="unique"):
        plate_layout(conditions, 2, seed=0)


@pytest.mark.parametrize("kwargs", [
    {"conditions": []},
    {"conditions": [f"c{i}" for i in range(25)]},
    {"conditions": ["a;rm -rf"]},
    {"conditions": [" leading"]},
    {"conditions": ["x" * 41]},
    {"replicates": 0},
    {"replicates": 385},
    {"plate_format": 100},
    {"seed": -1},
    {"seed": 2**32},
    {"replicates": True},
])
def test_bad_arguments_refused(kwargs):
    args = {"conditions": CONDITIONS, "replicates": 2, "seed": 0, **kwargs}
    with pytest.raises(ValidationError):
        plate_layout(**args)


def test_numpy_version_and_seed_recorded():
    import numpy as np

    layout = plate_layout(CONDITIONS, 2, seed=123)
    assert layout.numpy_version == np.__version__
    assert layout.seed == 123
    assert any("123" in note for note in layout.notes)
