"""Model-callable experiment-design tools for agent 17 (contract 19.1, piece 9.1).

`power_sample_size`, `effect_size_convert`, `rnaseq_power_approx`, `plate_layout` and `controls_checklist`.

What these tools refuse to do, and why:

* They never return a number from a failed solve. A solve that raises, returns a non-finite value, or does
  not reproduce its target power comes back as `status="error"` with the reason and no value.
* They never let technical replicates count as n: power uses `n_biological` only.
* They never hide how much a plan depends on its effect size: every power result carries a sensitivity table.
* They never pass off an effect size without a source as published: it is either cited (chunk id + quote,
  checked by the shared citation check in the agentic layer) or `assumed=true`, and when both exist the
  smaller is used with the choice stated.
* They never improvise controls for an assay outside the four curated ones.

The model supplies numbers, enumerated choices, condition labels, a chunk id, a quote and a seed. It never
supplies a URL, a path, a formula or code. Every output is tier `computational_prediction`; numbers are at
full precision here and the agentic layer rounds what it shows.

Output rules (`.claude/skills/write-a-tool`): arguments checked before the body runs, provenance and evidence
tier on every result, every internal step logged against the run's own id, `status` and the reasons
serialised first, and the output fitted to the registry budget after the notes and provenance are in place.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

import numpy as np
import scipy
import statsmodels
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.design.controls import ASSAYS, CONTROLS_VERSION, CURATION_NOTE, AssayName, controls_checklist
from bioagents.design.effect_size import (
    MAX_QUOTE_WORDS,
    EffectSizeConversion,
    EffectSizeError,
    EffectSizeKind,
    EffectSizeSource,
    choose_effect_size,
    cohens_d_from_means,
    cohens_d_from_t,
    cohens_h,
    d_from_odds_ratio,
    reported_effect_size,
)
from bioagents.design.plate import (
    CONDITION_PATTERN,
    MAX_CONDITIONS,
    MAX_REPLICATES,
    SEED_MAX,
    PlateFormat,
    PlateLayoutError,
    PlateRequest,
    plate_layout,
)
from bioagents.design.power import (
    ALPHA_MAX,
    EFFECT_SIZE_MAX,
    K_GROUPS_MAX,
    N_BIOLOGICAL_MAX,
    N_TECHNICAL_MAX,
    POWER_MAX,
    POWER_MIN,
    RATIO_MAX,
    Alternative,
    PowerRequest,
    PowerSolveError,
    PowerTest,
    solve_request,
)
from bioagents.design.rnaseq_power import (
    DISPERSION_MAX,
    DISPERSION_MIN,
    FOLD_CHANGE_MAX,
    MEAN_COUNT_MAX,
    MEAN_COUNT_MIN,
    METHOD_LABEL,
    RnaSeqPowerError,
    RnaSeqPowerRequest,
    rnaseq_sample_size,
)
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.design/0.1"
COMPUTATIONAL_TIER = "computational_prediction"
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
MAX_TEXT_CHARS = 600
DISCLAIMER = (
    "A computed proposal for planning, not a result: every number here is a computational_prediction that "
    "depends on the inputs given."
)

# Serialised first: if anything is cut, the status, the reason and the tier survive.
_HEAD_KEYS: tuple[str, ...] = ("status", "message", "evidence_tier", "method", "disclaimer", "notes", "provenance")
# Long bodies, trimmed in this order when the budget is tight.
_TRIMMABLE_KEYS: tuple[str, ...] = ("wells_by_condition", "grid")

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]

EffectMethod = Literal[
    "means_sds", "t_two_sample", "t_paired", "odds_ratio", "proportions", "reported_d", "reported_h",
]
# How many values each conversion takes, in order (see the `values` description).
_VALUE_COUNTS: dict[str, tuple[int, ...]] = {
    "means_sds": (4, 6),
    "t_two_sample": (3,),
    "t_paired": (2,),
    "odds_ratio": (1,),
    "proportions": (2,),
    "reported_d": (1,),
    "reported_h": (1,),
}
_INTEGER_POSITIONS: dict[str, tuple[int, ...]] = {
    "means_sds": (4, 5),
    "t_two_sample": (1, 2),
    "t_paired": (1,),
}
_KIND: dict[str, EffectSizeKind] = {"proportions": "cohens_h", "reported_h": "cohens_h"}


# ----------------------------------------------------------------------------- inputs (rule 4)


class PowerSampleSizeInput(PowerRequest):
    """Arguments the model may pass to power_sample_size (every field required; defaults in descriptions)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    test: PowerTest = Field(description=(
        "t_two_sample (two independent groups, statsmodels TTestIndPower), t_paired (paired or one-sample, "
        "TTestPower), z_two_sample (NormalIndPower, also two proportions with Cohen's h), anova_oneway "
        "(FTestAnovaPower, Cohen's f), chi2_gof (GofChisquarePower, Cohen's w)."
    ))
    effect_size: float | None = Field(gt=0, le=EFFECT_SIZE_MAX, description=(
        "Standardised effect size (> 0) in the test's metric, or null to solve for it. Exactly one of "
        "effect_size, n_biological, alpha, power is null."
    ))
    n_biological: int | None = Field(ge=2, le=N_BIOLOGICAL_MAX, description=(
        "Independent biological units (donors, animals, differentiations): per group for two-sample tests and "
        "anova_oneway, pairs for t_paired, total for chi2_gof. Null to solve for it; a solved n is rounded up."
    ))
    alpha: float | None = Field(gt=0, le=ALPHA_MAX, description="Significance level in (0, 0.2], usually 0.05; null to solve for it.")
    power: float | None = Field(ge=POWER_MIN, le=POWER_MAX, description="Target power in [0.5, 0.99], usually 0.8; null to solve for it.")
    ratio: float = Field(gt=0, le=RATIO_MAX, description="Group 2 size over group 1 size for two-sample tests; send 1.0 otherwise.")
    alternative: Alternative = Field(description=(
        "two-sided (send this unless a one-sided test was fixed in advance) or larger (one-sided, effect in the "
        "hypothesised direction)."
    ))
    n_technical: int = Field(ge=1, le=N_TECHNICAL_MAX, description=(
        "Technical replicates per biological unit (send 1 if none). Reported for budgeting only; it never adds to n."
    ))
    k_groups: int = Field(ge=2, le=K_GROUPS_MAX, description="Groups for anova_oneway, categories for chi2_gof; send 2 for t and z tests.")


class EffectSizeConvertInput(BaseModel):
    """Arguments the model may pass to effect_size_convert (every field required; null where unused)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    method: EffectMethod = Field(description=(
        "means_sds: values [mean1, mean2, sd1, sd2] or [mean1, mean2, sd1, sd2, n1, n2] -> Cohen's d. "
        "t_two_sample: [t, n1, n2] -> d. t_paired: [t, n] -> d_z. odds_ratio: [OR] -> d (logistic "
        "approximation). proportions: [p1, p2] -> Cohen's h. reported_d / reported_h: [value] as given."
    ))
    values: list[float] = Field(min_length=1, max_length=6, description="The numbers for the method, in the order listed under method.")
    assumed: bool = Field(description=(
        "true when the numbers have no source in the literature index; false when they come from a retrieved "
        "chunk, which then needs source_chunk_id and quote."
    ))
    source_chunk_id: str | None = Field(min_length=1, max_length=64, description="The retrieved chunk the numbers come from; null when assumed.")
    quote: str | None = Field(min_length=1, max_length=400, description=(
        f"Verbatim text (at most {MAX_QUOTE_WORDS} words) from that chunk stating the numbers; null when assumed."
    ))
    assumed_value: float | None = Field(gt=0, le=EFFECT_SIZE_MAX, description=(
        "An assumed effect size of the same kind to weigh against a cited one: the smaller is used and the "
        "choice stated. Null if none, and null when assumed is true."
    ))

    @model_validator(mode="after")
    def _check_combination(self) -> EffectSizeConvertInput:
        counts = _VALUE_COUNTS[self.method]
        if len(self.values) not in counts:
            raise ValueError(f"{self.method} takes {' or '.join(map(str, counts))} values, got {len(self.values)}")
        if not all(math.isfinite(v) for v in self.values):
            raise ValueError("every value must be a finite number")
        for position in _INTEGER_POSITIONS.get(self.method, ()):
            if position < len(self.values) and not float(self.values[position]).is_integer():
                raise ValueError(f"value {position + 1} of {self.method} is a sample size and must be a whole number")
        if self.assumed and self.assumed_value is not None:
            raise ValueError("assumed_value is for weighing against a cited value; send null when assumed is true")
        if self.assumed_value is not None and not math.isfinite(self.assumed_value):
            raise ValueError("assumed_value must be a finite number")
        if self.assumed and (self.source_chunk_id is not None or self.quote is not None):
            raise ValueError("an assumed effect size has no source_chunk_id or quote; send null for both")
        if not self.assumed and not (self.source_chunk_id and self.source_chunk_id.strip()
                                     and self.quote and self.quote.strip()):
            raise ValueError("a cited effect size needs both source_chunk_id and quote, or assumed=true")
        if self.quote is not None and len(self.quote.split()) > MAX_QUOTE_WORDS:
            raise ValueError(f"quote must be at most {MAX_QUOTE_WORDS} words")
        return self


class RnaSeqPowerInput(RnaSeqPowerRequest):
    """Arguments the model may pass to rnaseq_power_approx."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mean_count: float = Field(ge=MEAN_COUNT_MIN, le=MEAN_COUNT_MAX, description=(
        f"Normalised mean read count of the gene in the control group, {MEAN_COUNT_MIN:g} to {MEAN_COUNT_MAX:g}."
    ))
    dispersion: float = Field(ge=DISPERSION_MIN, le=DISPERSION_MAX, description=(
        f"Negative-binomial dispersion (squared biological CV), {DISPERSION_MIN:g} to {DISPERSION_MAX:g}; human tissue often 0.1-0.4."
    ))
    fold_change: float = Field(ge=1 / FOLD_CHANGE_MAX, le=FOLD_CHANGE_MAX, description=(
        f"Fold change to detect (linear scale): >= 1.1 or <= 1/1.1, at most {FOLD_CHANGE_MAX:g} either way."
    ))
    alpha: float = Field(gt=0, le=ALPHA_MAX, description="Per-gene significance level in (0, 0.2]; no multiple-testing correction is applied.")
    power: float = Field(ge=POWER_MIN, le=POWER_MAX, description="Target power in [0.5, 0.99], usually 0.8.")


class PlateLayoutInput(BaseModel):
    """Arguments the model may pass to plate_layout (every field required)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    conditions: list[str] = Field(min_length=1, max_length=MAX_CONDITIONS, description=(
        f"Unique condition labels (1-{MAX_CONDITIONS}), each matching {CONDITION_PATTERN}."
    ))
    replicates: int = Field(ge=1, le=MAX_REPLICATES, description="Wells per condition.")
    plate_format: PlateFormat = Field(description="96 or 384 wells.")
    exclude_edges: bool = Field(description="true to leave the outer wells empty (recommended).")
    blocking: bool = Field(description="true to place one replicate of every condition per block, shuffled within blocks (recommended).")
    seed: int = Field(ge=0, le=SEED_MAX, description="Random seed; the same seed and inputs give the same layout.")

    @field_validator("conditions")
    @classmethod
    def _check_conditions(cls, value: list[str]) -> list[str]:
        """Label pattern and case-insensitive uniqueness, checked before the tool runs (rule 4), with the same
        rule the layout itself applies."""
        return PlateRequest._check_conditions(value)


class ControlsChecklistInput(BaseModel):
    """Arguments the model may pass to controls_checklist."""

    model_config = ConfigDict(extra="forbid", strict=True)

    assay: AssayName = Field(description=f"One of: {', '.join(ASSAYS)}.")


# ----------------------------------------------------------------------------- output helpers


def _clip(text: Any, limit: int = MAX_TEXT_CHARS) -> str:
    """Shorten free text echoed back to the model."""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _fit(output: dict[str, Any]) -> dict[str, Any]:
    """Head keys first, then the rest, then the long bodies; bodies are dropped from the end until it fits."""
    ordered: dict[str, Any] = {key: output[key] for key in _HEAD_KEYS if key in output}
    ordered.update({k: v for k, v in output.items() if k not in ordered and k not in _TRIMMABLE_KEYS})
    for key in _TRIMMABLE_KEYS:
        if key in output:
            ordered[key] = output[key]
    for key in _TRIMMABLE_KEYS:
        if _json_chars(ordered) <= MAX_OUTPUT_CHARS:
            break
        if key in ordered:
            ordered[key] = {"dropped": "this part did not fit the tool output budget"}
            ordered[f"{key}_truncated"] = True
    if _json_chars(ordered) > MAX_OUTPUT_CHARS:
        logger.warning("a design tool result did not fit the output budget even after trimming")
    return ordered


def _step_output(value: Any) -> Any:
    """A short, loggable description of what a step produced."""
    if isinstance(value, BaseModel):
        data = value.model_dump()
        keys = ("status", "solved_for", "n_biological", "achieved_power", "n_per_group", "value", "chosen",
                "wells_used", "assay", "version")
        return {key: data[key] for key in keys if key in data} or {"type": type(value).__name__}
    return {"type": type(value).__name__}


class _Support:
    """Settings, step logging and the clock shared by the design tools."""

    def __init__(self, *, settings: Settings | None, logger_factory: LoggerFactory | None, now: Clock) -> None:
        self.settings = settings
        self.logger_factory = logger_factory
        self.now = now
        self._loggers: dict[str, StepLogger] = {}

    def step_logger(self, ctx: ToolContext) -> StepLogger | None:
        """One StepLogger per run id, so every internal step is logged against its own run (rule 6)."""
        if self.logger_factory is None:
            return None
        if ctx.run_id not in self._loggers:
            try:
                self._loggers[ctx.run_id] = self.logger_factory(ctx.run_id)
            except Exception as exc:  # logging must never break a tool
                logger.warning("could not build a step logger (%s)", type(exc).__name__)
                return None
        return self._loggers[ctx.run_id]

    def step(self, ctx: ToolContext, name: str, inputs: dict[str, Any], runner: Callable[[], Any]) -> Any:
        """Run one computation, timing and logging it with its inputs and outcome (rule 6)."""
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            return runner()
        with step_logger.timed("tool", name, inputs) as handle:
            value = runner()
            handle.set_output(_step_output(value))
            return value

    def provenance(self, source: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Source, tool version, parameters, timestamp and tier of one result."""
        return {
            "source": source,
            "tool_version": TOOL_VERSION,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
            "evidence_tier": COMPUTATIONAL_TIER,
        }

    def result(self, status: str, message: str, *, provenance: dict[str, Any], method: str | None = None,
               notes: list[str] | None = None, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """One tool result in the fixed shape: status first, tier and provenance always present."""
        output: dict[str, Any] = {
            "status": status,
            "message": _clip(message),
            "evidence_tier": COMPUTATIONAL_TIER,
            "method": method,
            "disclaimer": DISCLAIMER,
            "notes": notes or [],
            "provenance": provenance,
        }
        for key, value in (body or {}).items():
            if key not in output:
                output[key] = value
        return _fit(output)

    def failure(self, status: str, exc: Exception, *, provenance: dict[str, Any], method: str | None = None) -> dict[str, Any]:
        """A refused or failed calculation: the reason, and no number.

        A failed solve's own text quotes the rejected intermediate values, so for status 'error' the model
        sees a fixed reason and the detail goes to the log only: a rejected value must never look like a result.
        """
        logger.info("design tool %s (%s): %s", status, type(exc).__name__, _clip(exc, 400))
        if status == "error":
            reason = ("The solver found no value that reproduces the target when put back into the power "
                      "function, so the calculation failed (details are in the run log). Check the inputs: "
                      "very large effects, very small samples or extreme alpha and power push it outside "
                      "what can be solved")
        else:
            reason = _clip(exc, 400).rstrip(". ")
        return self.result(
            status,
            f"{reason}. No value is returned for this calculation.",
            provenance=provenance,
            method=method,
        )


# ----------------------------------------------------------------------------- power_sample_size


def make_power_sample_size_tool(support: _Support) -> Tool:
    """Build `power_sample_size`: solve one of effect size / n / alpha / power over statsmodels."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, PowerSampleSizeInput)
        parameters = args.model_dump()
        method = f"statsmodels {statsmodels.__version__}"
        provenance = support.provenance(method, parameters)
        try:
            result = support.step(ctx, "statsmodels_solve_power", parameters, lambda: solve_request(args))
        except PowerSolveError as exc:
            return support.failure("error", exc, provenance=provenance, method=method)
        body = result.model_dump(exclude={"status", "notes", "method", "evidence_tier"})
        return support.result(
            "ok",
            _power_message(result.solved_for, result.model_dump()),
            provenance=provenance,
            method=result.method,
            notes=result.notes,
            body=body,
        )

    return Tool(
        name="power_sample_size",
        description=(
            "Classical power or sample size over statsmodels for a two-sample t, paired t, two-sample z, one-way "
            "ANOVA or chi-square goodness-of-fit test. Leave exactly one of effect_size, n_biological, alpha, "
            "power null and it is solved; a solved n is rounded up. n_biological counts independent biological "
            "units only; technical replicates never add to n. Every result has a sensitivity table at 0.5x, "
            "0.75x, 1x and 1.25x the effect size: plan against the smaller rows when the effect size comes from "
            "a paper. status='error' means the solve failed and no number is given."
        ),
        input_model=PowerSampleSizeInput,
        fn=run,
    )


def _power_message(solved_for: str, data: dict[str, Any]) -> str:
    """One-line summary of a power result."""
    if solved_for == "n_biological" and data["n_biological_unrounded"] is None:
        return (f"n_biological = {data['n_biological']} ({data['n_meaning']}), the minimum, which already reaches "
                f"the target; achieved power {data['achieved_power']}.")
    if solved_for == "n_biological":
        return (f"n_biological = {data['n_biological']} ({data['n_meaning']}), rounded up from "
                f"{data['n_biological_unrounded']}; achieved power {data['achieved_power']}.")
    return f"Solved {solved_for} = {data[solved_for]} at n_biological = {data['n_biological']}."


# ----------------------------------------------------------------------------- effect_size_convert


def _convert(args: EffectSizeConvertInput) -> EffectSizeConversion:
    """Run the conversion the method names on the values given."""
    v = args.values
    match args.method:
        case "means_sds":
            n1, n2 = (int(v[4]), int(v[5])) if len(v) == 6 else (None, None)
            return cohens_d_from_means(v[0], v[1], v[2], v[3], n1, n2)
        case "t_two_sample":
            return cohens_d_from_t(v[0], int(v[1]), int(v[2]))
        case "t_paired":
            return cohens_d_from_t(v[0], int(v[1]))
        case "odds_ratio":
            return d_from_odds_ratio(v[0])
        case "proportions":
            return cohens_h(v[0], v[1])
        case "reported_d":
            return reported_effect_size("cohens_d", v[0])
        case "reported_h":
            return reported_effect_size("cohens_h", v[0])
    raise AssertionError(f"unhandled method {args.method}")


def _effect_body(args: EffectSizeConvertInput) -> tuple[str, list[str], dict[str, Any]]:
    """Convert, attach the source, and choose between cited and assumed values."""
    conversion = _convert(args)
    source = EffectSizeSource(kind=conversion.kind, value=conversion.value, assumed=args.assumed,
                              source_chunk_id=args.source_chunk_id, quote=args.quote)
    assumed = (EffectSizeSource(kind=conversion.kind, value=args.assumed_value, assumed=True)
               if args.assumed_value is not None else None)
    choice = (choose_effect_size(assumed=source) if args.assumed
              else choose_effect_size(published=source, assumed=assumed))
    message = (f"{conversion.method}: {conversion.value} ({conversion.direction}). "
               f"Use {choice.value} ({choice.chosen}): {choice.reason}.")
    body = {
        "effect_size_to_use": choice.value,
        "kind": conversion.kind,
        "chosen": choice.chosen,
        "reason": choice.reason,
        "needs_citation_check": choice.needs_citation_check,
        "conversion": conversion.model_dump(exclude={"evidence_tier"}),
        "source": {"assumed": args.assumed, "source_chunk_id": args.source_chunk_id, "quote": args.quote},
        "assumed_value": args.assumed_value,
    }
    return message, choice.notes, body


def make_effect_size_convert_tool(support: _Support) -> Tool:
    """Build `effect_size_convert`: Cohen's d or h from reported numbers, with the cited-vs-assumed choice."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, EffectSizeConvertInput)
        parameters = args.model_dump()
        provenance = support.provenance("bioagents.design.effect_size", parameters)
        try:
            message, notes, body = support.step(ctx, "effect_size_convert", parameters, lambda: _effect_body(args))
        except EffectSizeError as exc:
            return support.failure("refused", exc, provenance=provenance)
        return support.result("ok", message, provenance=provenance, method=body["conversion"]["formula"],
                              notes=notes, body=body)

    return Tool(
        name="effect_size_convert",
        description=(
            "Convert reported numbers to a standardised effect size: Cohen's d from means and SDs, from a t "
            "statistic and n, or from an odds ratio; Cohen's h from two proportions; or take a d or h as given. "
            "Numbers from the literature need the retrieved source_chunk_id and a verbatim quote (the citation "
            "check runs on them later); numbers with no source need assumed=true. Give assumed_value too and "
            "the smaller of the cited and assumed values is used, because published effects tend to be inflated."
        ),
        input_model=EffectSizeConvertInput,
        fn=run,
    )


# ----------------------------------------------------------------------------- rnaseq_power_approx


def make_rnaseq_power_tool(support: _Support) -> Tool:
    """Build `rnaseq_power_approx`: n per group for one gene by a negative-binomial approximation."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, RnaSeqPowerInput)
        parameters = args.model_dump()
        provenance = support.provenance(f"bioagents.design.rnaseq_power (scipy {scipy.__version__})", parameters)
        try:
            result = support.step(ctx, "rnaseq_power_approx", parameters, lambda: rnaseq_sample_size(**parameters))
        except RnaSeqPowerError as exc:
            return support.failure("error", exc, provenance=provenance, method=METHOD_LABEL)
        body = result.model_dump(exclude={"status", "notes", "method", "evidence_tier"})
        return support.result(
            "ok",
            f"n per group = {result.n_per_group} (rounded up from {result.n_per_group_unrounded}); {METHOD_LABEL}.",
            provenance=provenance, method=METHOD_LABEL, notes=result.notes, body=body,
        )

    return Tool(
        name="rnaseq_power_approx",
        description=(
            "RNA-seq samples per group to detect a fold change in ONE gene, by a negative-binomial normal "
            f"approximation: {METHOD_LABEL}. Inputs: normalised mean count, dispersion, fold change, per-gene "
            "alpha and power; n is rounded up and a sensitivity table over the log fold change is included. "
            "Inputs outside the ranges where the approximation is reasonable are refused."
        ),
        input_model=RnaSeqPowerInput,
        fn=run,
    )


# ----------------------------------------------------------------------------- plate_layout


def make_plate_layout_tool(support: _Support) -> Tool:
    """Build `plate_layout`: a seeded randomised 96- or 384-well layout."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, PlateLayoutInput)
        parameters = args.model_dump()
        provenance = support.provenance(f"bioagents.design.plate (numpy {np.__version__})", parameters)
        try:
            layout = support.step(ctx, "plate_layout", parameters, lambda: plate_layout(**parameters))
        except PlateLayoutError as exc:
            return support.failure("refused", exc, provenance=provenance)
        body = layout.model_dump(exclude={"status", "notes", "evidence_tier"})
        return support.result(
            "ok",
            f"{layout.wells_used} of {layout.wells_usable} usable wells assigned on a {layout.plate_format}-well "
            f"plate (seed {layout.seed}).",
            provenance=provenance, method="numpy default_rng permutation", notes=layout.notes, body=body,
        )

    return Tool(
        name="plate_layout",
        description=(
            "A seeded, reproducible randomised plate layout for 96- or 384-well plates: conditions x replicates, "
            "optional empty edge wells, optional blocking (one replicate of every condition per block, shuffled "
            "within blocks). Returns short codes per condition, a grid and each condition's wells. Refused when "
            "the design does not fit on one plate."
        ),
        input_model=PlateLayoutInput,
        fn=run,
    )


# ----------------------------------------------------------------------------- controls_checklist


def make_controls_checklist_tool(support: _Support) -> Tool:
    """Build `controls_checklist`: the curated controls for one of four assays."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ControlsChecklistInput)
        parameters = args.model_dump()
        provenance = support.provenance(f"bioagents.design.controls {CONTROLS_VERSION}", parameters)
        checklist = support.step(ctx, "controls_checklist", parameters, lambda: controls_checklist(args.assay))
        body = checklist.model_dump(exclude={"notes", "evidence_tier"})
        return support.result(
            "ok", f"Controls checklist for {args.assay}, version {CONTROLS_VERSION}: {CURATION_NOTE}.",
            provenance=provenance, method="static curated checklist", notes=[CURATION_NOTE, *checklist.notes],
            body=body,
        )

    return Tool(
        name="controls_checklist",
        description=(
            "A static, versioned controls checklist (positive, negative, vehicle, technical, normalisation, "
            f"blinding, randomisation) for exactly four assays: {', '.join(ASSAYS)}. {CURATION_NOTE}; "
            "treat it as a starting checklist for a proposal, not a protocol."
        ),
        input_model=ControlsChecklistInput,
        fn=run,
    )


# ----------------------------------------------------------------------------- factory


def make_design_tools(
    *,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> list[Tool]:
    """The five design tools of piece 9.1, in the order an agent would normally use them."""
    support = _Support(settings=settings, logger_factory=logger_factory, now=now)
    return [
        make_effect_size_convert_tool(support),
        make_power_sample_size_tool(support),
        make_rnaseq_power_tool(support),
        make_plate_layout_tool(support),
        make_controls_checklist_tool(support),
    ]
