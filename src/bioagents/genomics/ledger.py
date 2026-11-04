"""Append-only record of every dataset an agent-5 run touched (contract 13.2).

This exists for one reason: a single positive result must never be presentable without its denominator.
`show_ledger` reads this record and states how many datasets were *tried*, how many were refused and why,
so "gene X is differentially expressed in GSE12345" cannot hide the nine series that showed nothing.

The ledger is append-only by construction: there is no update and no delete, entries carry the run they
belong to and the order they happened in, and `summary()` only reads. When a path is given, every entry is
also appended to a JSONL file, so the denominator survives the process.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from bioagents.steplog.record import utcnow

logger = logging.getLogger(__name__)

LedgerKind = Literal["dataset_considered", "qc", "refusal", "result"]

MAX_DETAIL_ITEMS = 10
MAX_DETAIL_CHARS = 300
MAX_ENTRIES_PER_RUN = 2_000  # a loop cannot grow the ledger without bound

DENOMINATOR_TEMPLATE = (
    "{tried} dataset(s) were tried in this run and {analysed} produced a statistical result. Report that "
    "denominator with any finding: one positive dataset out of many is weak evidence, and a refused dataset "
    "is not a negative result."
)


class GeneEffect(BaseModel):
    """One gene's effect in one dataset, as a statistics tool measured it."""

    dataset_id: str
    gene: str
    method: str
    n_case: int
    n_control: int
    log2_fold_change: float | None = None
    p_value: float | None = None
    fdr: float | None = None
    direction: Literal["up", "down", "none"] = "none"
    significant: bool = False
    measured: bool = True


class LedgerEntry(BaseModel):
    """One thing that happened to one dataset in one run; never modified after it is written."""

    run_id: str
    sequence: int
    recorded_at: datetime
    kind: LedgerKind
    tool: str
    dataset_id: str
    gene: str = ""
    outcome: str = ""
    detail: list[str] = Field(default_factory=list)
    effects: list[GeneEffect] = Field(default_factory=list)


class DatasetLine(BaseModel):
    """What happened to one dataset across a whole run."""

    dataset_id: str
    considered: int = 0
    analysed: int = 0
    refused: int = 0
    outcomes: list[str] = Field(default_factory=list)


class LedgerSummary(BaseModel):
    """The denominator and everything behind it, for `show_ledger`."""

    run_id: str
    datasets_tried: int
    datasets_analysed: int
    datasets_refused: int
    entries: int
    denominator_note: str
    datasets: list[DatasetLine] = Field(default_factory=list)
    refusals: list[str] = Field(default_factory=list)
    effects: list[GeneEffect] = Field(default_factory=list)
    truncated: bool = False


def _clip(text: str) -> str:
    """One detail line, short enough that a ledger entry can always be shown to the model."""
    cleaned = " ".join(str(text).split())
    return cleaned[:MAX_DETAIL_CHARS]


class AnalysisLedger:
    """Append-only log of the datasets a run tried, refused and analysed.

    One ledger object can serve several runs: every entry carries its own `run_id` and the summaries are
    filtered by it, so two runs can never borrow each other's denominator.
    """

    def __init__(
        self,
        *,
        path: Path | None = None,
        now: Callable[[], datetime] = utcnow,
        max_entries_per_run: int = MAX_ENTRIES_PER_RUN,
    ) -> None:
        if max_entries_per_run < 1:
            raise ValueError("max_entries_per_run must be >= 1")
        self.path = Path(path) if path is not None else None
        self._now = now
        self._max = max_entries_per_run
        self._entries: dict[str, list[LedgerEntry]] = {}
        self._dropped: set[str] = set()

    def record(
        self,
        run_id: str,
        kind: LedgerKind,
        tool: str,
        dataset_id: str,
        *,
        gene: str = "",
        outcome: str = "",
        detail: Sequence[str] = (),
        effects: Sequence[GeneEffect] = (),
    ) -> LedgerEntry:
        """Append one entry and return it; existing entries are never touched."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        entries = self._entries.setdefault(run_id, [])
        entry = LedgerEntry(
            run_id=run_id,
            sequence=len(entries),
            recorded_at=self._now(),
            kind=kind,
            tool=tool,
            dataset_id=dataset_id,
            gene=gene,
            outcome=_clip(outcome),
            detail=[_clip(item) for item in list(detail)[:MAX_DETAIL_ITEMS]],
            effects=list(effects),
        )
        if len(entries) >= self._max:
            # Keep the oldest entries (they hold the refusals) and remember that counting stopped being exact.
            self._dropped.add(run_id)
            logger.warning("ledger for run %s is full; entry %s was not kept", run_id, entry.sequence)
        else:
            entries.append(entry)
        self._append_to_disk(entry)
        return entry

    def _append_to_disk(self, entry: LedgerEntry) -> None:
        """Append one JSON line; a disk failure is logged and never breaks the run."""
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.model_dump(mode="json"), ensure_ascii=False) + "\n")
                handle.flush()
        except OSError as exc:
            logger.warning("could not append to the analysis ledger (%s)", type(exc).__name__)

    def entries_for(self, run_id: str) -> list[LedgerEntry]:
        """Every entry of one run, in the order it was written (a copy: callers cannot rewrite history)."""
        return list(self._entries.get(run_id, ()))

    def effects_for(self, run_id: str, gene: str = "") -> list[GeneEffect]:
        """Every measured effect of this run, optionally for one gene only."""
        wanted = gene.strip().upper()
        found: list[GeneEffect] = []
        for entry in self.entries_for(run_id):
            for effect in entry.effects:
                if not wanted or effect.gene.upper() == wanted:
                    found.append(effect)
        return found

    def datasets_tried(self, run_id: str) -> list[str]:
        """Distinct dataset ids this run touched at all, in first-seen order."""
        seen: list[str] = []
        for entry in self.entries_for(run_id):
            if entry.dataset_id and entry.dataset_id not in seen:
                seen.append(entry.dataset_id)
        return seen

    def summary(self, run_id: str) -> LedgerSummary:
        """The run's denominator: datasets tried, analysed and refused, with the refusal reasons."""
        entries = self.entries_for(run_id)
        lines: dict[str, DatasetLine] = {}
        refusals: list[str] = []
        effects: list[GeneEffect] = []
        for entry in entries:
            if not entry.dataset_id:
                # A refusal before any dataset was identified (an unknown proposal id) is still reported, but
                # it is not a dataset and must never inflate the denominator.
                if entry.kind == "refusal":
                    refusals.append(f"{entry.tool}: {entry.detail[0] if entry.detail else entry.outcome}")
                continue
            line = lines.setdefault(entry.dataset_id, DatasetLine(dataset_id=entry.dataset_id))
            if entry.kind == "dataset_considered":
                line.considered += 1
            elif entry.kind == "result":
                line.analysed += 1
            elif entry.kind == "refusal":
                line.refused += 1
                reason = entry.detail[0] if entry.detail else entry.outcome
                refusals.append(f"{entry.dataset_id} ({entry.tool}): {reason}")
            if entry.outcome and entry.outcome not in line.outcomes:
                line.outcomes.append(entry.outcome)
            effects.extend(entry.effects)
        analysed = sum(1 for line in lines.values() if line.analysed)
        refused = sum(1 for line in lines.values() if line.refused and not line.analysed)
        return LedgerSummary(
            run_id=run_id,
            datasets_tried=len(lines),
            datasets_analysed=analysed,
            datasets_refused=refused,
            entries=len(entries),
            denominator_note=DENOMINATOR_TEMPLATE.format(tried=len(lines), analysed=analysed),
            datasets=list(lines.values()),
            refusals=refusals,
            effects=effects,
            truncated=run_id in self._dropped,
        )
