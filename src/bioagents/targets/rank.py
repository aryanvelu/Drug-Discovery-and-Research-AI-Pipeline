"""Agent 12's ranking: pure code over Open Targets' own datatype scores (contract 16.7, 16.4, 16.0).

The ranking is **not** written by the model and not asked of the model. It is a weighted sum computed here
from the `datatypeScores` Open Targets reports for each target-disease pair, with the weights taken from
`Settings.target_rank_weights`. Four properties of this module are load-bearing:

* **Every ranked row shows the component scores that produced it**, each with its weight, the Open Targets
  datatype ids it came from and its weighted contribution, so the ranking can be argued with rather than
  trusted. `priority_score` is reproducible from the components by hand.
* **The weights are an UNCALIBRATED proposal** (contract 16.8). Every ranking says so, in
  `weights_calibrated: false` and in `WEIGHTS_NOTE`, and the composite is tier
  `computational_prediction` with `derived_from: "database"` - it is our arithmetic, not an Open Targets
  number. Open Targets' own overall score and its own rank travel beside ours, quoted and attributed.
* **Genetic and text-mined evidence are never summed into one number without the split being shown**
  (contract 16.4): `genetic_score` and `text_mined_score` are reported separately on every row, and the
  datatypes `literature` and `genetic_literature` are marked text-mined, meaning co-mention in papers.
* **A missing component is reported, not dropped.** A target with no `genetic_association` evidence stays
  in the ranking with that component at 0.0, `present: false`, its name in `missing_components` and a
  sentence saying Open Targets lists none - which is an absent record, never a demonstrated absence.

Associations come from `opentargets.disease_targets_page`, which rolls up evidence from descendant
diseases when `Settings.ot_enable_indirect` is true (the owner's decision, contract 16.10). Every ranking
carries `rollup_note()`, including that a target can appear associated with a parent term on evidence that
is really about one subtype. No part of the ranking is supplied by the model: it passes a disease id and a
row count, nothing else.
"""
from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.llm.errors import LLMError
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.targets.models import (
    DISCLAIMER,
    NOT_FOUND_NOTE,
    OPEN_TARGETS_LICENCE,
    PARTIAL_LIST_NOTE,
    SCORE_NOTE,
    TEXT_MINED_DATATYPES,
    TEXT_MINED_NOTE,
    Association,
    checked_statement,
    quoted,
    rollup_note,
)
from bioagents.targets.opentargets import (
    DEFAULT_MAX_TARGETS,
    MAX_PAGE_SIZE,
    OPENTARGETS_API_URL,
    OpenTargetsHTTPClient,
    check_disease_id,
    disease_targets_page,
)
from bioagents.targets.tools import DISEASE_ID_PATTERN, SOURCE
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

RANK_TOOL_VERSION = "bioagents.targets.rank/0.1"
# The composite is our arithmetic over database values, so it is a computational prediction whose
# `derived_from` is `database` (the evidence-and-citations skill).
COMPOSITE_TIER = "computational_prediction"
DERIVED_FROM = "database"

# Which Open Targets datatype ids feed each weight key of `Settings.target_rank_weights`. The weight keys
# are the owner's "Genetics-first" choice (contract 18.43 item 3) and four of them are Open Targets datatype
# ids already (`genetic_association`, `animal_model`, `affected_pathway`, `clinical` - the 26.09 id for
# drugs and clinical candidates; there is no `known_drug` datatype); the two that are not are mapped here
# and nowhere else:
#   `expression` -> `rna_expression`, the datatype id Open Targets uses (seen live, research/04);
#   `literature` -> `literature` AND `genetic_literature`, because BOTH are text-mined co-mention scores and
#   `genetic_literature` must never be folded into the experimental `genetic_association` component.
# A weight key with no entry here maps to the datatype of the same name, so a new key added to Settings
# keeps working without a code change.
COMPONENT_DATATYPES: dict[str, tuple[str, ...]] = {
    "expression": ("rna_expression",),
    "literature": ("literature", "genetic_literature"),
}
# The component whose absence must always be stated (contract 16.7).
GENETIC_COMPONENT = "genetic_association"

MAX_WEIGHTS = 16
MAX_ROWS_IN_OUTPUT = 10  # the ledger keeps the whole ranking; the model's view is capped, then trimmed
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000

WEIGHTS_NOTE = (
    "The ranking weights are a PROPOSAL and are UNCALIBRATED: they were never fitted to any outcome, no "
    "benchmark has been run on them, and a different set of weights gives a different order. The composite "
    "score is this agent's arithmetic over Open Targets' datatype scores, not an Open Targets number, and "
    "it is a computational prediction derived from database values."
)
SPLIT_NOTE = (
    "Genetic and text-mined evidence are reported separately on every row (genetic_score and "
    "text_mined_score) and are never presented as one number without that split. 'literature' and "
    "'genetic_literature' are text-mined: they mean the target and the disease are co-mentioned in papers, "
    "not that anything was demonstrated."
)
MISSING_COMPONENT_NOTE = (
    "A component Open Targets lists no evidence for scores 0.0 and is named in missing_components. The "
    "target stays in the ranking: an absent record is not a demonstrated absence, and it is not evidence "
    "against the target."
)
UNWEIGHTED_NOTE = (
    "unweighted_datatypes are datatype scores Open Targets reports for this pair that no weight key covers, "
    "or that a weight key covers with a weight of 0 (for example somatic_mutation, or clinical while its "
    "weight is 0). They are shown with their values and contribute 0.0 to the composite, so nothing is "
    "hidden by the weighting."
)
NOT_RANKED_NOTE = (
    "Only the rows Open Targets returned for this page were ranked, in its own score order. A target "
    "missing from this ranking was not looked at, not ruled out, and the ranking says nothing about "
    "tractability, mechanism or risk."
)
NO_SAFETY_NOTE = (
    "This ranking contains no risk assessment. Open Targets' safety liabilities are read by "
    "get_target_profile; an absent liability record is never a statement that a target carries no risk."
)


# --------------------------------------------------------------------------------------------- weights


def component_datatypes(name: str) -> tuple[str, ...]:
    """The Open Targets datatype ids one weight key is computed from."""
    return COMPONENT_DATATYPES.get(name, (name,))


def rank_weights(settings: Settings | None) -> dict[str, float]:
    """The ranking weights from Settings, checked; a broken weight set raises ValueError rather than ranking.

    Fails closed on purpose: a non-numeric, negative, infinite or all-zero weight set would silently
    produce an order nobody chose.
    """
    raw = getattr(settings or Settings(), "target_rank_weights", None)
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Settings.target_rank_weights is missing or empty, so no ranking was computed")
    if len(raw) > MAX_WEIGHTS:
        raise ValueError(f"Settings.target_rank_weights has {len(raw)} entries, more than {MAX_WEIGHTS}")
    weights: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("a ranking weight has a name that is not text")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"ranking weight {key!r} is not a number")
        weight = float(value)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"ranking weight {key!r} must be a finite number >= 0")
        weights[key.strip()] = weight
    if sum(weights.values()) <= 0.0:
        raise ValueError("the ranking weights are all zero, so no ranking was computed")
    return weights


# ---------------------------------------------------------------------------------------------- models


class RankComponent(BaseModel):
    """One weighted component of a ranked row, with the Open Targets datatypes it was computed from."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    weight: float = Field(ge=0.0)
    datatypes: list[str] = Field(min_length=1)
    value: float = Field(ge=0.0)
    weighted: float = Field(ge=0.0)
    present: bool  # False means Open Targets lists no evidence of these datatypes for this pair
    text_mined: bool  # True when every datatype behind it is a co-mention score
    source: Literal["opentargets_datatype_score"] = "opentargets_datatype_score"


class RankedTarget(BaseModel):
    """One ranked target-disease pair: Open Targets' own numbers, quoted, plus our component arithmetic."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    target_id: str = Field(min_length=1, max_length=64)
    target_symbol: str = Field(default="", max_length=64)
    disease_id: str = Field(min_length=1, max_length=64)
    disease_name: str = Field(default="", max_length=400)
    opentargets_score: float = Field(ge=0.0)
    opentargets_rank: int = Field(ge=1)
    opentargets_datatype_scores: dict[str, float] = {}
    priority_score: float = Field(ge=0.0)
    components: list[RankComponent] = Field(min_length=1)
    # Divide a component's `weighted` by this to re-derive the composite by hand.
    weight_total: float = Field(default=1.0, gt=0.0)
    # The three parts of `priority_score`, kept apart because summing genetic and text-mined evidence into
    # one number without the split is exactly what contract 16.4 forbids.
    genetic_score: float = Field(ge=0.0)  # the genetic_association component only (experimental genetics)
    other_score: float = Field(default=0.0, ge=0.0)  # curated non-text-mined components (drugs, models, expression)
    text_mined_score: float = Field(ge=0.0)  # literature / genetic_literature: co-mention in papers
    text_mined_datatypes: list[str] = []
    unweighted_datatypes: dict[str, float] = {}
    missing_components: list[str] = []
    has_genetic_evidence: bool = True
    text_mined_only: bool = False
    statement: str = Field(min_length=1)

    @property
    def name_for_display(self) -> str:
        """The symbol Open Targets uses, falling back to the Ensembl gene id."""
        return self.target_symbol or self.target_id


class TargetRanking(BaseModel):
    """One ranking of a disease's associated targets, computed in code from Open Targets' datatype scores."""

    model_config = ConfigDict(extra="forbid")

    direction: Literal["disease_to_targets"] = "disease_to_targets"
    disease_id: str = Field(min_length=1, max_length=64)
    disease_name: str = Field(default="", max_length=400)
    release: str = Field(min_length=1, max_length=64)
    enable_indirect: bool
    weights: dict[str, float]
    weights_calibrated: Literal[False] = False
    evidence_tier: Literal["computational_prediction"] = COMPOSITE_TIER
    derived_from: Literal["database"] = DERIVED_FROM
    rows: list[RankedTarget] = []
    targets_total: int = Field(default=0, ge=0)
    n_ranked: int = Field(default=0, ge=0)
    without_genetic_evidence: list[str] = []
    text_mined_only_targets: list[str] = []
    timestamp: str = ""

    def row_for(self, target: str) -> RankedTarget | None:
        """The row for an Ensembl gene id or an Open Targets symbol (case-insensitive), or None."""
        wanted = (target or "").strip().upper()
        if not wanted:
            return None
        for row in self.rows:
            if row.target_id.upper() == wanted or row.target_symbol.upper() == wanted:
                return row
        return None


# ------------------------------------------------------------------------------------------- the ranking


def _component_value(association: Association, name: str) -> tuple[float, bool, list[str]]:
    """One component's value: the highest of its datatype scores, whether any was present, and their ids.

    The highest is used rather than a sum because each Open Targets datatype score is already a 0-1
    aggregate; adding two of them would leave the 0-1 scale and mean nothing.
    """
    wanted = component_datatypes(name)
    breakdown = association.breakdown()
    found = {key: breakdown[key] for key in wanted if key in breakdown}
    value = max(found.values()) if found else 0.0
    return value, bool(found), list(wanted)


def components_for(association: Association, weights: Mapping[str, float]) -> list[RankComponent]:
    """Every weighted component of one association, in weight order (largest weight first)."""
    components: list[RankComponent] = []
    for name, weight in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        value, present, datatypes = _component_value(association, name)
        components.append(
            RankComponent(
                name=name,
                weight=weight,
                datatypes=datatypes,
                value=value,
                weighted=weight * value,
                present=present,
                text_mined=all(datatype in TEXT_MINED_DATATYPES for datatype in datatypes),
            )
        )
    return components


def priority_score(components: Sequence[RankComponent]) -> float:
    """The composite: the weighted components divided by the total weight, so it stays on a 0-1 scale."""
    total_weight = sum(component.weight for component in components)
    if total_weight <= 0.0:
        return 0.0
    return sum(component.weighted for component in components) / total_weight


def _unweighted(association: Association, weights: Mapping[str, float]) -> dict[str, float]:
    """Datatype scores Open Targets reports that no positive weight covers; shown, contributing zero.

    A key configured with weight 0 (contract 18.43: `clinical`) does not count as covering its datatypes,
    so their scores are still listed here, labelled unweighted, on every row that has them.
    """
    covered = {
        datatype for name, weight in weights.items() if weight > 0.0 for datatype in component_datatypes(name)
    }
    return {key: value for key, value in association.breakdown().items() if key not in covered}


def _absence_sentence(missing: Sequence[str]) -> str:
    """The sentence that keeps a missing component visible instead of letting a 0.0 pass unexplained."""
    if not missing:
        return ""
    names = ", ".join(missing)
    subject = "that component" if len(missing) == 1 else "those components"
    return (
        f" Open Targets lists no {names} evidence for this pair, so {subject} scored 0.0; an absent record "
        "is not a demonstrated absence."
    )


def row_statement(
    *,
    rank: int,
    n_ranked: int,
    name: str,
    target_id: str,
    disease_name: str,
    disease_id: str,
    release: str,
    opentargets_score: float,
    opentargets_rank: int,
    breakdown: Mapping[str, float],
    composite: float,
    genetic: float,
    other: float,
    text_mined: float,
    text_mined_datatypes: Sequence[str],
    missing: Sequence[str],
) -> str:
    """The fixed sentence for one ranked row: Open Targets' numbers quoted, ours labelled as ours."""
    parts = ", ".join(f"{key} {value:.3f}" for key, value in breakdown.items()) or "no datatype score"
    text = (
        f"Open Targets {release} ({disease_id}): {quoted(name)} ({target_id}) is associated with "
        f"{quoted(disease_name or disease_id)} at an Open Targets overall score of {opentargets_score:.3f}, "
        f"from {parts} - Open Targets' own numbers, quoted. This agent's weighted score, computed in code "
        f"from those datatype scores with uncalibrated proposal weights, is {composite:.3f} on a 0-1 scale, "
        f"which places it {rank} of {n_ranked} ranked rows ({opentargets_rank} of {n_ranked} by Open "
        f"Targets' own score). Of that composite, the experimental genetic_association component "
        f"contributes {genetic:.3f}, the other curated components {other:.3f}, and TEXT-MINED co-mention "
        f"evidence {text_mined:.3f}"
    )
    if text_mined_datatypes:
        text += f" (text-mined datatypes here: {', '.join(text_mined_datatypes)})"
    text += "; the three are shown separately and the genetic and text-mined parts are never added together."
    text += _absence_sentence(missing)
    return checked_statement(text)


def _ranked_row(
    association: Association,
    *,
    weights: Mapping[str, float],
    opentargets_rank: int,
) -> tuple[float, RankedTarget]:
    """One row's components, composite and statement; the rank fields are filled by `rank_associations`."""
    components = components_for(association, weights)
    composite = priority_score(components)
    total_weight = sum(c.weight for c in components) or 1.0
    genetic = sum(c.weighted for c in components if c.name == GENETIC_COMPONENT) / total_weight
    mined = sum(c.weighted for c in components if c.text_mined) / total_weight
    other = sum(
        c.weighted for c in components if c.name != GENETIC_COMPONENT and not c.text_mined
    ) / total_weight
    # Absence is read from the datatypes Open Targets actually returned, never from the weight keys alone, so
    # a statement cannot call a returned datatype absent (the `known_drug` defect, contract 18.43 item 3).
    returned = set(association.breakdown())
    missing = [c.name for c in components if not returned.intersection(c.datatypes)]
    row = RankedTarget(
        rank=opentargets_rank,  # replaced below, once every composite is known
        target_id=association.target_id or "",
        target_symbol=association.target_symbol or "",
        disease_id=association.disease_id,
        disease_name=association.disease_name,
        opentargets_score=association.score,
        opentargets_rank=opentargets_rank,
        opentargets_datatype_scores=association.breakdown(),
        priority_score=composite,
        components=components,
        weight_total=sum(c.weight for c in components),
        genetic_score=genetic,
        other_score=other,
        text_mined_score=mined,
        text_mined_datatypes=association.text_mined_datatypes,
        unweighted_datatypes=_unweighted(association, weights),
        missing_components=missing,
        # Read from Open Targets' own breakdown, not from the components, so the answer does not change if
        # the configured weights drop the genetic key: "no genetic evidence on record" is a fact about the
        # source, not about our weighting.
        has_genetic_evidence=GENETIC_COMPONENT in association.breakdown(),
        text_mined_only=mined > 0.0 and (genetic + other) <= 0.0,
        statement="pending",  # the statement needs the final rank; set in `rank_associations`
    )
    return composite, row


def rank_associations(
    associations: Sequence[Association],
    *,
    release: str,
    weights: Mapping[str, float],
    disease_id: str,
    disease_name: str = "",
    enable_indirect: bool,
    targets_total: int = 0,
    now: Callable[[], datetime] = utcnow,
) -> TargetRanking:
    """Rank target-disease associations in pure code, highest composite first, nothing omitted.

    Rows with no genetic evidence are kept and named in `without_genetic_evidence`; rows whose only
    weighted evidence is text-mined are named in `text_mined_only_targets`. Ties keep Open Targets' order.
    """
    usable = [a for a in associations if a.target_id]
    scored = [
        _ranked_row(association, weights=weights, opentargets_rank=index)
        for index, association in enumerate(usable, start=1)
    ]
    scored.sort(key=lambda item: (-item[0], item[1].opentargets_rank))
    rows: list[RankedTarget] = []
    for position, (_, row) in enumerate(scored, start=1):
        rows.append(
            row.model_copy(
                update={
                    "rank": position,
                    "statement": row_statement(
                        rank=position,
                        n_ranked=len(scored),
                        name=row.name_for_display,
                        target_id=row.target_id,
                        disease_name=row.disease_name,
                        disease_id=row.disease_id,
                        release=release,
                        opentargets_score=row.opentargets_score,
                        opentargets_rank=row.opentargets_rank,
                        breakdown=row.opentargets_datatype_scores,
                        composite=row.priority_score,
                        genetic=row.genetic_score,
                        other=row.other_score,
                        text_mined=row.text_mined_score,
                        text_mined_datatypes=row.text_mined_datatypes,
                        missing=row.missing_components,
                    ),
                }
            )
        )
    return TargetRanking(
        disease_id=disease_id,
        disease_name=disease_name,
        release=release,
        enable_indirect=enable_indirect,
        weights=dict(weights),
        rows=rows,
        targets_total=targets_total,
        n_ranked=len(rows),
        without_genetic_evidence=[row.name_for_display for row in rows if not row.has_genetic_evidence],
        text_mined_only_targets=[row.name_for_display for row in rows if row.text_mined_only],
        timestamp=now().isoformat(),
    )


def ranking_statement(ranking: TargetRanking) -> str:
    """The header sentence: what was ranked, with what weights, and what was not found."""
    weights = ", ".join(f"{name} {weight:.2f}" for name, weight in sorted(ranking.weights.items()))
    text = (
        f"Ranked {ranking.n_ranked} of the {ranking.targets_total} target(s) Open Targets {ranking.release} "
        f"associates with {quoted(ranking.disease_name or ranking.disease_id)} ({ranking.disease_id}). The "
        f"order is this agent's arithmetic over Open Targets' datatype scores with uncalibrated proposal "
        f"weights ({weights}), divided by the total weight; it is a computational prediction derived from "
        "database values, not an Open Targets ranking, and Open Targets' own score and rank are shown on "
        "every row."
    )
    if ranking.without_genetic_evidence:
        shown = ", ".join(quoted(name) for name in ranking.without_genetic_evidence[:10])
        more = len(ranking.without_genetic_evidence) - len(ranking.without_genetic_evidence[:10])
        text += (
            f" Open Targets lists no genetic_association evidence for {len(ranking.without_genetic_evidence)} "
            f"of these targets ({shown}{f' and {more} more' if more > 0 else ''}); they are reported here, "
            "not dropped, and an absent record is not a demonstrated absence."
        )
    else:
        text += " Every ranked row has some genetic_association evidence on record at Open Targets."
    if ranking.text_mined_only_targets:
        shown = ", ".join(quoted(name) for name in ranking.text_mined_only_targets[:10])
        text += (
            f" For {len(ranking.text_mined_only_targets)} row(s) the only weighted evidence is TEXT-MINED "
            f"co-mention ({shown}): that is not a demonstrated relationship."
        )
    return checked_statement(text)


# -------------------------------------------------------------------------------------------- the ledger


class RankingLedger:
    """Every ranking computed in a run, so a report can only name targets the code actually ranked."""

    def __init__(self) -> None:
        self._rankings: dict[str, list[TargetRanking]] = {}
        self._lock = threading.Lock()  # tools run in worker threads

    def record(self, run_id: str, ranking: TargetRanking) -> None:
        """Keep one ranking against the run that produced it."""
        with self._lock:
            self._rankings.setdefault(run_id, []).append(ranking)

    def for_run(self, run_id: str) -> list[TargetRanking]:
        """The rankings this run produced, oldest first."""
        with self._lock:
            return list(self._rankings.get(run_id, []))


# ------------------------------------------------------------------------------- the model-callable tool


class RankTargetsInput(BaseModel):
    """Arguments the model may pass to rank_targets. The weights are configuration, never arguments."""

    model_config = ConfigDict(extra="forbid", strict=True)

    disease_id: str = Field(
        min_length=3,
        max_length=48,
        pattern=DISEASE_ID_PATTERN,
        description="Disease id as Open Targets writes it, e.g. MONDO_0004975 (Alzheimer disease).",
    )
    max_targets: int = Field(
        default=DEFAULT_MAX_TARGETS,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="How many of Open Targets' highest-scoring associated targets to rank.",
    )

    @field_validator("disease_id")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


def _clip(text: Any, limit: int = 300) -> str:
    """Shorten free text echoed back to the model (whitespace collapsed, ellipsis when cut)."""
    if text is None:
        return ""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


_HEAD_KEYS: tuple[str, ...] = (
    "status",
    "message",
    "error_type",
    "error_detail",
    "statements",
    "notes",
    "evidence_tier",
    "derived_from",
    "licence",
    "commercial_use_ok",
    "release",
    "disclaimer",
    "weights",
    "weights_calibrated",
    "enable_indirect",
    "disease",
    "targets_total",
    "n_ranked",
    "rows_shown",
    "without_genetic_evidence",
    "text_mined_only_targets",
    "rejected_value",
    "provenance",
)


def _fit(payload: dict[str, Any]) -> dict[str, Any]:
    """Status, caveats and the counts first; then drop whole ranked rows from the bottom until it fits.

    Rows are dropped entire, lowest-ranked first, and `rows_shown` follows them down, so a trimmed ranking
    can never be read as the whole ranking. The counts above - including which targets have no genetic
    evidence - are never trimmed.
    """
    output: dict[str, Any] = {key: payload[key] for key in _HEAD_KEYS if key in payload}
    for key, value in payload.items():
        if key not in output and key != "rows":
            output[key] = value
    if "rows" in payload:
        output["rows"] = payload["rows"]
    dropped = 0
    while _json_chars(output) > MAX_OUTPUT_CHARS and isinstance(output.get("rows"), list) and output["rows"]:
        output["rows"] = output["rows"][:-1]
        dropped += 1
        output["rows_shown"] = len(output["rows"])
    if dropped:
        output["rows_truncated"] = True
        output["rows_omitted"] = dropped
        if _json_chars(output) > MAX_OUTPUT_CHARS:
            logger.warning("a rank_targets result did not fit the output budget even after trimming")
    return output


def _row_view(row: RankedTarget) -> dict[str, Any]:
    """One ranked row as the model sees it: the composite never travels without its components."""
    return {
        "rank": row.rank,
        "target_id": row.target_id,
        "target_symbol": row.target_symbol,
        "priority_score": round(row.priority_score, 6),
        "opentargets_score": row.opentargets_score,
        "opentargets_rank": row.opentargets_rank,
        "opentargets_datatype_scores": row.opentargets_datatype_scores,
        "components": [
            {
                "name": component.name,
                "weight": component.weight,
                "opentargets_datatypes": component.datatypes,
                "value": component.value,
                "weighted": round(component.weighted, 6),
                "present": component.present,
                "text_mined": component.text_mined,
            }
            for component in row.components
        ],
        "weight_total": row.weight_total,
        "genetic_score": round(row.genetic_score, 6),
        "other_curated_score": round(row.other_score, 6),
        "text_mined_score": round(row.text_mined_score, 6),
        "text_mined_datatypes": row.text_mined_datatypes,
        "unweighted_datatypes": row.unweighted_datatypes,
        "missing_components": row.missing_components,
        "has_genetic_evidence": row.has_genetic_evidence,
        "text_mined_only": row.text_mined_only,
        "statement": row.statement,
    }


def _provenance(parameters: dict[str, Any], release: str | None, now: Callable[[], datetime]) -> dict[str, Any]:
    """Source, tool version, parameters, timestamp and the Open Targets release the numbers came from."""
    return {
        "source": SOURCE,
        "endpoint": OPENTARGETS_API_URL,
        "tool_version": RANK_TOOL_VERSION,
        "parameters": parameters,
        "timestamp": now().isoformat(),
        "release": release,
    }


def _result(
    status: str,
    message: str,
    *,
    provenance: dict[str, Any],
    release: str | None = None,
    statements: Sequence[str] = (),
    notes: Sequence[str] = (),
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One rank_targets result: status first, wording checked, fitted to the output budget."""
    payload: dict[str, Any] = {
        "status": status,
        "message": checked_statement(_clip(message, 1_200)),
        "statements": [checked_statement(statement) for statement in statements],
        "notes": [WEIGHTS_NOTE, SCORE_NOTE, *notes],
        "evidence_tier": COMPOSITE_TIER,
        "derived_from": DERIVED_FROM,
        "licence": OPEN_TARGETS_LICENCE.licence,
        "commercial_use_ok": OPEN_TARGETS_LICENCE.commercial_use_ok,
        "release": release,
        "disclaimer": DISCLAIMER,
        "provenance": provenance,
    }
    payload.update(body or {})
    return _fit(payload)


def _log_step(
    logger_factory: Callable[[str], StepLogger] | None, run_id: str, name: str, inputs: dict[str, Any], **fields: Any
) -> None:
    """Log one finished step against this run's own id (rule 6); a logging failure never changes a result."""
    if logger_factory is None:
        return
    try:
        logger_factory(run_id).log("guard", name, inputs, **fields)
    except Exception as exc:  # noqa: BLE001 - logging must never break the ranking
        logger.warning("step logging failed (%s)", type(exc).__name__)


def make_rank_targets_tool(
    http: OpenTargetsHTTPClient,
    *,
    settings: Settings | None = None,
    logger_factory: Callable[[str], StepLogger] | None = None,
    ledger: RankingLedger | None = None,
    now: Callable[[], datetime] = utcnow,
) -> Tool:
    """Build `rank_targets`: rank a disease's Open Targets associations in code, components shown.

    The weights come from `Settings.target_rank_weights` and the rollup from `Settings.ot_enable_indirect`;
    the model supplies a disease id and a row count and nothing else. Each ranking is kept in `ledger`
    against the run id, so a report can only discuss targets this run actually ranked.
    """
    if not isinstance(http, OpenTargetsHTTPClient):
        raise TypeError("http must be an OpenTargetsHTTPClient (see opentargets.opentargets_http_client)")

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, RankTargetsInput)
        run_settings = ctx.settings or settings or Settings()
        parameters: dict[str, Any] = {
            "disease_id": _clip(args.disease_id, 48),
            "max_targets": args.max_targets,
        }
        try:
            disease_id = check_disease_id(args.disease_id)
        except ValueError as exc:
            return _result(
                "refused",
                "That is not a disease id Open Targets accepts. Use an ontology id such as MONDO_0004975 "
                "or EFO_0000249, not a disease name.",
                provenance=_provenance(parameters, None, now),
                notes=[NOT_FOUND_NOTE],
                body={"rejected_value": _clip(args.disease_id, 48), "error_detail": _clip(exc, 200)},
            )
        try:
            weights = rank_weights(run_settings)
        except ValueError as exc:
            _log_step(logger_factory, ctx.run_id, "rank_targets:bad_weights", parameters, error=_clip(exc, 200))
            return _result(
                "error",
                "The configured ranking weights could not be read, so nothing was ranked. Nothing follows "
                "from this: it is a configuration failure, not a result.",
                provenance=_provenance(parameters, None, now),
                body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
            )
        indirect = bool(run_settings.ot_enable_indirect)
        # The model's row count, capped by the configured maximum and by this client's own page cap.
        configured = int(run_settings.ot_max_associations or DEFAULT_MAX_TARGETS)
        size = max(1, min(int(args.max_targets), max(1, configured), MAX_PAGE_SIZE))
        parameters.update({"max_targets": size, "enable_indirect": indirect, "weights": weights})
        provenance = _provenance(parameters, None, now)
        try:
            page = disease_targets_page(http, disease_id, max_targets=size, enable_indirect=indirect)
        except (LLMError, ValueError, TypeError) as exc:
            logger.warning("rank_targets failed (%s)", type(exc).__name__)
            _log_step(logger_factory, ctx.run_id, "rank_targets:error", parameters, error=_clip(exc, 400))
            return _result(
                "error",
                "The Open Targets lookup failed, so nothing was ranked. Nothing follows from this: it is a "
                "failed request, not an absence of data. See error_type and error_detail.",
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
                body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
            )
        provenance["release"] = page.release
        if not page.associations:
            return _result(
                "not_found",
                f"Open Targets {page.release} lists no associated target for {disease_id}"
                f"{' (' + quoted(_clip(page.disease_name, 120)) + ')' if page.disease_name else ''}, so there "
                "was nothing to rank.",
                provenance=provenance,
                release=page.release,
                notes=[NOT_FOUND_NOTE, rollup_note(indirect)],
                body={
                    "disease": {"disease_id": disease_id, "name": _clip(page.disease_name, 200)},
                    "targets_total": page.targets_total,
                    "n_ranked": 0,
                },
            )
        ranking = rank_associations(
            page.associations,
            release=page.release,
            weights=weights,
            disease_id=disease_id,
            disease_name=page.disease_name,
            enable_indirect=indirect,
            targets_total=page.targets_total,
            now=now,
        )
        if ledger is not None:
            ledger.record(ctx.run_id, ranking)
        _log_step(
            logger_factory,
            ctx.run_id,
            "rank_targets:ranked",
            {"disease_id": disease_id, "max_targets": size},
            output={
                "n_ranked": ranking.n_ranked,
                "release": ranking.release,
                "without_genetic_evidence": len(ranking.without_genetic_evidence),
            },
        )
        views = [_row_view(row) for row in ranking.rows[:MAX_ROWS_IN_OUTPUT]]
        notes = [
            rollup_note(indirect),
            SPLIT_NOTE,
            TEXT_MINED_NOTE,
            MISSING_COMPONENT_NOTE,
            UNWEIGHTED_NOTE,
            NOT_RANKED_NOTE,
            NO_SAFETY_NOTE,
            PARTIAL_LIST_NOTE,
        ]
        return _result(
            "ok",
            f"Ranked {ranking.n_ranked} target(s) for {quoted(_clip(page.disease_name or disease_id, 120))} "
            "with uncalibrated proposal weights. Read each row's components, and Open Targets' own score "
            "beside ours.",
            provenance=provenance,
            release=ranking.release,
            # One header statement only: each row carries its own sentence, and repeating them here would
            # double the output and push the rows themselves out of the budget.
            statements=[ranking_statement(ranking)],
            notes=notes,
            body={
                "weights": ranking.weights,
                "weights_calibrated": False,
                "enable_indirect": indirect,
                "disease": {"disease_id": disease_id, "name": _clip(page.disease_name, 200)},
                "targets_total": ranking.targets_total,
                "n_ranked": ranking.n_ranked,
                "rows_shown": len(views),
                "without_genetic_evidence": ranking.without_genetic_evidence,
                "text_mined_only_targets": ranking.text_mined_only_targets,
                "rows": views,
            },
        )

    return Tool(
        name="rank_targets",
        description=(
            "Rank the targets Open Targets associates with one disease id, in code, using the weights in "
            "configuration (genetic_association, animal_model, affected_pathway, expression, literature, and "
            "clinical, whose weight may be 0, in which case its score is still shown, labelled unweighted). The "
            "weights are an UNCALIBRATED proposal and the composite score is this agent's arithmetic over "
            "Open Targets' datatype scores, not an Open Targets number: Open Targets' own score and rank "
            "are shown on every row, with every component, its weight and its weighted contribution, so the "
            "order can be checked by hand. Genetic and text-mined contributions are reported separately and "
            "never summed into one number; 'literature' and 'genetic_literature' mean co-mention in papers. "
            "A target with no genetic evidence is ranked and named as such, never dropped. The ranking "
            "contains no risk assessment and says nothing about tractability or mechanism. You cannot pass "
            "weights, a query or a URL."
        ),
        input_model=RankTargetsInput,
        fn=run,
        timeout_s=180.0,
    )
