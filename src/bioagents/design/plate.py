"""Seeded, reproducible randomised plate layouts (contract 19.1, piece 9.1).

96-well (8 x 12) or 384-well (16 x 24) plates. Edge wells can be left empty, because evaporation and
temperature gradients make them behave differently. With blocking, the usable wells are split, in reading
order, into consecutive blocks holding one replicate of every condition each, and the conditions are shuffled
inside every block (a randomised complete block design), so each condition is spread across the plate.
Without blocking, the conditions are shuffled over all usable wells. Pure numpy; the same inputs and seed
always give the same layout with the same numpy version, which is recorded.
"""
from __future__ import annotations

import re
import string
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

COMPUTATIONAL_TIER = "computational_prediction"
PlateFormat = Literal[96, 384]
PLATE_SHAPES: dict[int, tuple[int, int]] = {96: (8, 12), 384: (16, 24)}
CONDITION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 _.+\-]{0,39}$"
MAX_CONDITIONS = 24
MAX_REPLICATES = 384
SEED_MAX = 2**32 - 1
EMPTY = "--"
_CONDITION_RE = re.compile(CONDITION_PATTERN)


class PlateLayoutError(ValueError):
    """The requested design does not fit on one plate."""


class PlateRequest(BaseModel):
    """Conditions, replicates per condition, plate format, edge exclusion, blocking and the seed."""

    model_config = ConfigDict(extra="forbid", strict=True)

    conditions: list[str] = Field(min_length=1, max_length=MAX_CONDITIONS)
    replicates: int = Field(ge=1, le=MAX_REPLICATES)
    plate_format: PlateFormat = 96
    exclude_edges: bool = True
    blocking: bool = True
    seed: int = Field(ge=0, le=SEED_MAX)

    @field_validator("conditions")
    @classmethod
    def _check_conditions(cls, value: list[str]) -> list[str]:
        for name in value:
            if not _CONDITION_RE.fullmatch(name):
                raise ValueError(f"condition {name[:40]!r} must match {CONDITION_PATTERN}")
        if len({name.casefold() for name in value}) != len(value):
            raise ValueError("condition names must be unique (ignoring case)")
        return value


class PlateLayout(BaseModel):
    """A layout: short codes per condition, a grid of codes, and each condition's wells."""

    status: Literal["ok"] = "ok"
    plate_format: PlateFormat
    rows: int
    columns: int
    exclude_edges: bool
    blocking: bool
    seed: int
    numpy_version: str
    codes: dict[str, str]  # short code -> condition name
    grid: list[str]  # one string per plate row, "A: C1 C2 -- ..."
    wells_by_condition: dict[str, list[str]]  # condition name -> wells in reading order
    wells_used: int
    wells_usable: int
    wells_empty: int
    blocks: int | None  # number of complete blocks when blocking
    notes: list[str]
    evidence_tier: Literal["computational_prediction"] = COMPUTATIONAL_TIER


def well_name(row: int, column: int) -> str:
    """Well label such as 'A1' or 'P24' from zero-based row and column."""
    return f"{string.ascii_uppercase[row]}{column + 1}"


def usable_wells(plate_format: int, exclude_edges: bool) -> list[tuple[int, int]]:
    """Zero-based (row, column) of every usable well in reading order (row by row)."""
    rows, columns = PLATE_SHAPES[plate_format]
    margin = 1 if exclude_edges else 0
    return [(r, c) for r in range(margin, rows - margin) for c in range(margin, columns - margin)]


def plate_layout(
    conditions: list[str], replicates: int, plate_format: PlateFormat = 96, exclude_edges: bool = True,
    blocking: bool = True, seed: int = 0,
) -> PlateLayout:
    """A seeded randomised layout of conditions x replicates on one plate; refuses if it does not fit."""
    request = PlateRequest(conditions=conditions, replicates=replicates, plate_format=plate_format,
                           exclude_edges=exclude_edges, blocking=blocking, seed=seed)
    wells = usable_wells(request.plate_format, request.exclude_edges)
    k = len(request.conditions)
    needed = k * request.replicates
    if needed > len(wells):
        raise PlateLayoutError(
            f"{k} condition(s) x {request.replicates} replicate(s) = {needed} wells, but the "
            f"{request.plate_format}-well plate has {len(wells)} usable wells"
            f"{' with edge wells excluded' if request.exclude_edges else ''}; use a larger plate or several plates"
        )
    rng = np.random.default_rng(request.seed)
    assignment = _blocked(rng, k, request.replicates) if request.blocking else _unblocked(rng, k, request.replicates, len(wells))
    return _layout(request, wells, assignment)


def _blocked(rng: np.random.Generator, k: int, replicates: int) -> list[int]:
    """Condition index per well for consecutive blocks, each a shuffled copy of every condition."""
    order: list[int] = []
    for _ in range(replicates):
        order.extend(int(i) for i in rng.permutation(k))
    return order


def _unblocked(rng: np.random.Generator, k: int, replicates: int, n_wells: int) -> list[int]:
    """Condition index (or -1 for empty) per usable well, shuffled over all usable wells."""
    labels = np.full(n_wells, -1, dtype=int)
    labels[: k * replicates] = np.repeat(np.arange(k), replicates)
    return [int(i) for i in rng.permutation(labels)]


def _layout(request: PlateRequest, wells: list[tuple[int, int]], assignment: list[int]) -> PlateLayout:
    """Turn a condition index per usable well into codes, a grid and the wells of each condition."""
    rows, columns = PLATE_SHAPES[request.plate_format]
    codes = {f"C{i + 1}": name for i, name in enumerate(request.conditions)}
    width = max(len(EMPTY), *(len(code) for code in codes))
    grid = [[EMPTY] * columns for _ in range(rows)]
    by_condition: dict[str, list[str]] = {name: [] for name in request.conditions}
    for (r, c), index in zip(wells, assignment, strict=False):
        if index < 0:
            continue
        grid[r][c] = f"C{index + 1}"
        by_condition[request.conditions[index]].append(well_name(r, c))
    used = sum(len(v) for v in by_condition.values())
    notes = [
        "Codes C1, C2, ... map to the condition names in `codes`; '--' is an empty well.",
        "Wells are technical replicates unless each holds an independent biological unit; power uses biological n only.",
        f"Reproducible from seed {request.seed} with numpy {np.__version__}; another numpy version may shuffle differently.",
    ]
    if request.exclude_edges:
        notes.append("Edge wells are left empty (fill them with medium to limit evaporation in the inner wells).")
    if request.blocking:
        notes.append("Blocked: each run of consecutive usable wells holds one replicate of every condition, shuffled; "
                     "include block in the analysis model.")
    return PlateLayout(
        plate_format=request.plate_format, rows=rows, columns=columns, exclude_edges=request.exclude_edges,
        blocking=request.blocking, seed=request.seed, numpy_version=np.__version__, codes=codes,
        grid=[f"{string.ascii_uppercase[r]}: " + " ".join(cell.ljust(width) for cell in grid[r]).rstrip()
              for r in range(rows)],
        wells_by_condition=by_condition, wells_used=used, wells_usable=len(wells),
        wells_empty=rows * columns - used, blocks=request.replicates if request.blocking else None, notes=notes,
    )
