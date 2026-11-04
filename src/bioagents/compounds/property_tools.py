"""Model-callable property tools (contract 16.2): `standardise_smiles`, `compute_properties`, `cns_mpo_approx`.

Pure computation with RDKit: no network, no database, no model. The model supplies a SMILES string and, for
CNS MPO, a measured pKa with its source - never a URL, a path, a file or code (write-a-tool, rule 1).

What these tools will not do:

* They never say a compound reaches the brain, is absorbed, works or is harmless. Every statement they
  build goes through `rules.assert_no_overclaim`, and every rule result carries the note that the rule is a
  heuristic with known approved-drug exceptions (contract 16.0).
* They never rank, filter or optimise for toxicity, and expose no option to do so (contract 16.0). There is
  no sort order, no threshold filter and no "worst compound" mode in any input model here.
* `cns_mpo_approx` never guesses a pKa. Without one it computes five of six components and says so.
* An unparseable SMILES, or one that loses every heavy atom when the largest fragment is kept, is refused
  with `status="refused"` and the reason; it is never returned as an empty result.

`status` and `message` serialise first, so a truncated result can never hide a refusal, and the tier,
licence and provenance are in place before any list is fitted to the budget.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any, Final, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_json

from bioagents.compounds.properties import (
    COMMERCIAL_USE_OK,
    DECIMALS,
    DEFINITIONS,
    LICENCE,
    MAX_SMILES_CHARS,
    PREDICTION_TIER,
    RDKIT_VERSION,
    SOURCE,
    STANDARDISATION_NOTE,
    TOOL_VERSION,
    Descriptors,
    InvalidSmilesError,
    Standardised,
    descriptors_of,
    standardise,
)
from bioagents.compounds.rules import (
    LIPINSKI_LIMITS,
    MPO_CLOGD,
    MPO_CLOGP,
    MPO_COMPONENTS_TOTAL,
    MPO_HBD,
    MPO_MW,
    MPO_PKA,
    MPO_TPSA_HUMP,
    PKA_RANGE,
    VEBER_LIMITS,
    CNSProfile,
    RuleResult,
    assert_no_overclaim,
    cns_mpo,
    describe_cns,
    describe_rule,
    lipinski,
    max_mpo_score,
    veber,
)
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

# The registry cuts tool content at MAX_CONTENT_CHARS, which would leave invalid JSON, so output is built to
# stay inside this budget and says when it had to drop items.
MAX_OUTPUT_CHARS: Final = MAX_CONTENT_CHARS - 1_000
_MAX_SMILES_ECHO: Final = 200

PKA_SOURCE_NOTE: Final = (
    "The pKa and its source were supplied by the caller and are NOT checked here: agent 3 must verify the "
    "identifier and the quoted value before this profile is reported anywhere."
)
TIER_NOTE: Final = (
    f"Computed by us with RDKit {RDKIT_VERSION}, so the tier is computational_prediction: another toolkit, "
    "or another RDKit version, gives slightly different numbers. These are calculated properties, not "
    "measurements."
)

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]


# ---------------------------------------------------------------- inputs (rule 4)


def _smiles_field() -> Any:
    """A fresh SMILES field: one concrete molecule, no whitespace, no wildcard, no query syntax."""
    return Field(
        min_length=1,
        max_length=MAX_SMILES_CHARS,
        pattern=r"^[A-Za-z0-9@+\-\[\]()=#$:/\\%.]+$",
        description=(
            "One molecule as a SMILES string, for example CC(=O)Oc1ccccc1C(=O)O for aspirin. Salts are "
            "accepted; the largest fragment is used and the rest are reported. '*' wildcards and SMARTS "
            "query syntax are rejected."
        ),
    )


class SmilesInput(BaseModel):
    """Arguments for standardise_smiles and compute_properties."""

    model_config = ConfigDict(extra="forbid", strict=True)

    smiles: str = _smiles_field()


class CnsMpoInput(BaseModel):
    """Arguments for cns_mpo_approx: a molecule and, optionally, a *measured* most-basic pKa with its source."""

    model_config = ConfigDict(extra="forbid", strict=True)

    smiles: str = _smiles_field()
    pka_basic: float | None = Field(
        default=None,
        ge=PKA_RANGE[0],
        le=PKA_RANGE[1],
        description=(
            "The measured most-basic pKa, only if a measurement or a published value exists. Leave it out "
            "when there is none: five of the six components are then scored and the score is out of 5.0. "
            "Never estimate or guess this number."
        ),
    )
    pka_source: str | None = Field(
        default=None,
        min_length=3,
        max_length=200,
        description=(
            "Where the pKa comes from: a PMID, DOI, chunk id or database accession. Required whenever "
            "pka_basic is given, so an unsourced number cannot enter the score."
        ),
    )

    @model_validator(mode="after")
    def _pka_needs_a_source(self) -> CnsMpoInput:
        """Rule 4: a pKa without a source is a guess, and a source without a pKa scores nothing."""
        if (self.pka_basic is None) != (self.pka_source is None):
            raise ValueError("give pka_basic and pka_source together, or neither")
        return self


# ---------------------------------------------------------------- output shaping


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _fit(output: dict[str, Any], key: str, items: list[Any]) -> dict[str, Any]:
    """Put as many `items` under `key` as the budget allows, flagging `<key>_truncated` when some are cut."""
    kept: list[Any] = []
    for item in items:
        if _json_chars({**output, key: [*kept, item]}) > MAX_OUTPUT_CHARS:
            output[f"{key}_truncated"] = True
            output[f"{key}_omitted"] = len(items) - len(kept)
            logger.info("%s did not fit the tool output budget; %d item(s) returned", key, len(kept))
            break
        kept.append(item)
    output[key] = kept
    return output


def _status_output(status: Literal["ok", "refused"], message: str, **extra: Any) -> dict[str, Any]:
    """An output dict whose first keys are the status and its reason, both wording-checked."""
    assert_no_overclaim(message)
    return {"status": status, "message": message, **extra}


def _echo(smiles: str) -> str:
    """The caller's SMILES, cut short, for provenance and refusal messages."""
    return smiles if len(smiles) <= _MAX_SMILES_ECHO else smiles[:_MAX_SMILES_ECHO] + "..."


_T = TypeVar("_T")


def _step_output(value: Any) -> Any:
    """A short, loggable description of what one internal step produced (never the whole payload)."""
    if isinstance(value, Standardised):
        return {"inchikey": value.inchikey, "fragments_removed": value.fragments_removed}
    if isinstance(value, Descriptors):
        return {"inchikey": value.inchikey, "mw": value.mw, "logp": value.logp, "tpsa": value.tpsa}
    if isinstance(value, CNSProfile):
        return {"inchikey": value.inchikey, "mpo_score": value.mpo_score, "flags": len(value.flags)}
    if isinstance(value, list):
        return {"items": [_step_output(item) for item in value[:4]], "n": len(value)}
    if isinstance(value, RuleResult):
        return {"rule": value.rule, "passes": value.passes, "total": value.total}
    if isinstance(value, tuple):
        return {"parts": [_step_output(part) for part in value]}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return {"type": type(value).__name__}


class _Context:
    """What the property tools share: step logging and the clock. No clients: nothing here is fetched."""

    def __init__(self, *, logger_factory: LoggerFactory | None = None, now: Clock = utcnow) -> None:
        self.logger_factory = logger_factory
        self.now = now
        self._loggers: dict[str, StepLogger] = {}

    def step_logger(self, ctx: ToolContext) -> StepLogger | None:
        """One StepLogger per run id, so every step is logged against its own run (rule 6)."""
        if self.logger_factory is None:
            return None
        if ctx.run_id not in self._loggers:
            try:
                self._loggers[ctx.run_id] = self.logger_factory(ctx.run_id)
            except Exception as exc:  # logging must never break a tool
                logger.warning("could not build a step logger (%s)", type(exc).__name__)
                return None
        return self._loggers[ctx.run_id]

    def step(
        self,
        ctx: ToolContext,
        kind: Literal["tool", "guard"],
        name: str,
        inputs: dict[str, Any],
        runner: Callable[[], _T],
    ) -> _T:
        """Run one step, timing and logging its inputs *and* what it produced (rule 6).

        The output matters: a step logged with a null output says a calculation happened and nothing about
        it, which is the pattern `compounds/tools.py` already avoids.
        """
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            return runner()
        with step_logger.timed(kind, name, inputs) as handle:
            value = runner()
            handle.set_output(_step_output(value))
            return value

    def log_refusal(self, ctx: ToolContext, name: str, inputs: dict[str, Any], reason: str) -> None:
        """Record a refusal as its own step, so a run shows what it would not compute and why."""
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            return
        try:
            step_logger.log("guard", name, inputs, error=reason)
        except Exception as exc:  # a sink problem is never the caller's problem
            logger.warning("step logging failed (%s)", type(exc).__name__)

    def provenance(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Source, tool version, parameters and timestamp of one result."""
        return {
            "source": SOURCE,
            "tool_version": TOOL_VERSION,
            "rdkit_version": RDKIT_VERSION,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
        }


def _tail(output: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    """Tier, licence and provenance, in place before any list is fitted to the budget."""
    output["evidence_tier"] = PREDICTION_TIER
    output["licence"] = LICENCE
    output["commercial_use_ok"] = COMMERCIAL_USE_OK
    output["provenance"] = provenance
    return output


def _refusal(context: _Context, ctx: ToolContext, tool: str, smiles: str, exc: Exception) -> dict[str, Any]:
    """The one shape a refusal takes: status and reason first, then tier, licence and provenance."""
    reason = str(exc)
    context.log_refusal(ctx, tool, {"smiles": _echo(smiles)}, reason)
    output = _status_output(
        "refused",
        f"This SMILES was refused, so nothing was computed: {reason}",
        smiles_as_given=_echo(smiles),
        refusal="invalid_smiles",
    )
    return _tail(output, context.provenance({"smiles": _echo(smiles), "tool": tool}))


def _standardised_or_refusal(
    context: _Context, ctx: ToolContext, tool: str, smiles: str
) -> tuple[Standardised | None, dict[str, Any] | None]:
    """The standardised molecule, or (None, a refusal output): never an empty molecule (contract 16.2)."""
    try:
        standardised = context.step(
            ctx, "tool", "standardise", {"smiles": _echo(smiles)}, lambda: standardise(smiles)
        )
        return standardised, None
    except InvalidSmilesError as exc:
        return None, _refusal(context, ctx, tool, smiles, exc)


def _standardisation_view(result: Standardised) -> dict[str, Any]:
    """What the model sees of standardisation: the identity it produced and what it dropped."""
    return {
        "inchikey": result.inchikey,
        "standardised_smiles": result.smiles,
        "smiles_as_given": _echo(result.input_smiles),
        "fragments_removed": result.fragments_removed,
        "neutralised": result.neutralised,
    }


# ---------------------------------------------------------------- standardise_smiles


def make_standardise_smiles_tool(context: _Context) -> Tool:
    """Build `standardise_smiles`: one molecule's canonical SMILES and InChIKey, or a refusal."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SmilesInput)
        result, refusal = _standardised_or_refusal(context, ctx, "standardise_smiles", args.smiles)
        if result is None:
            return refusal or {}
        output = _status_output(
            "ok",
            f"Standardised to {result.smiles} with InChIKey {result.inchikey}.",
            **_standardisation_view(result),
            note=STANDARDISATION_NOTE,
        )
        _tail(output, context.provenance({"smiles": _echo(args.smiles)}))
        _fit(output, "removed_fragments", list(result.removed_fragments))
        return _fit(output, "warnings", list(result.warnings))

    return Tool(
        name="standardise_smiles",
        description=(
            "Standardise one molecule given as SMILES and return its canonical SMILES and its InChIKey, "
            "which is how a compound is identified here (never by name). The molecule is cleaned up, the "
            "largest fragment is kept and charges are neutralised where chemistry allows; dropped "
            "counter-ions are listed. An unparseable SMILES, or one left with no heavy atoms, is refused "
            "rather than returned as an empty molecule."
        ),
        input_model=SmilesInput,
        fn=run,
        timeout_s=60.0,
    )


# ---------------------------------------------------------------- compute_properties


def _rule_view(result: RuleResult) -> dict[str, Any]:
    """One rule set as the model sees it: the count, the criteria, the misses and the heuristic caveat."""
    return {
        "rule": result.rule,
        "summary": describe_rule(result),
        "passes": result.passes,
        "total": result.total,
        "criteria": list(result.criteria),
        "failures": list(result.failures),
        "note": result.note,
    }


def make_compute_properties_tool(context: _Context) -> Tool:
    """Build `compute_properties`: twelve descriptors plus the Lipinski and Veber criteria counts."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SmilesInput)
        result, refusal = _standardised_or_refusal(context, ctx, "compute_properties", args.smiles)
        if result is None:
            return refusal or {}
        computed: Descriptors = context.step(
            ctx, "tool", "descriptors", {"inchikey": result.inchikey}, lambda: descriptors_of(result)
        )
        rule_results = context.step(
            ctx,
            "tool",
            "rule_sets",
            {"inchikey": result.inchikey},
            lambda: [lipinski(computed), veber(computed)],
        )
        rules = [_rule_view(item) for item in rule_results]
        output = _status_output(
            "ok",
            f"Descriptors for {result.inchikey}: "
            + "; ".join(
                f"{name} {value}" for name, value in computed.model_dump().items() if name != "inchikey"
            )
            + ".",
            **_standardisation_view(result),
            descriptors=computed.model_dump(),
            # The one-line summaries sit before the full rule bodies, so the counts and their caveat
            # survive even if the criteria lists have to be trimmed to the output budget.
            rule_summaries=[view["summary"] for view in rules],
            definitions=DEFINITIONS,
            thresholds={"lipinski": LIPINSKI_LIMITS, "veber": VEBER_LIMITS},
            decimals=DECIMALS,
            note=f"{TIER_NOTE} {STANDARDISATION_NOTE}",
        )
        _tail(output, context.provenance({"smiles": _echo(args.smiles), "inchikey": result.inchikey}))
        _fit(output, "rules", rules)
        _fit(output, "removed_fragments", list(result.removed_fragments))
        return _fit(output, "warnings", list(result.warnings))

    return Tool(
        name="compute_properties",
        description=(
            "Compute RDKit descriptors for one molecule given as SMILES (molecular weight, Crippen logP, "
            "TPSA, hydrogen-bond donors and acceptors, rotatable bonds, aromatic rings, heavy atoms, "
            "fraction sp3 carbon, formal charge and QED) and count how many Lipinski and Veber criteria it "
            "meets. These rules are heuristics with many known approved-drug exceptions: report the counts "
            "and the thresholds, for example 'satisfies 3 of 4 Lipinski criteria', and never turn a count "
            "into a claim about absorption, exposure or what the compound does. Calculated values, not "
            "measurements."
        ),
        input_model=SmilesInput,
        fn=run,
        timeout_s=60.0,
    )


# ---------------------------------------------------------------- cns_mpo_approx


def make_cns_mpo_tool(context: _Context) -> Tool:
    """Build `cns_mpo_approx`: the six CNS MPO desirability components, five of them without a pKa."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, CnsMpoInput)
        result, refusal = _standardised_or_refusal(context, ctx, "cns_mpo_approx", args.smiles)
        if result is None:
            return refusal or {}
        computed = context.step(
            ctx, "tool", "descriptors", {"inchikey": result.inchikey}, lambda: descriptors_of(result)
        )
        profile = context.step(
            ctx,
            "tool",
            "cns_mpo",
            {"inchikey": result.inchikey, "pka_basic": args.pka_basic},
            lambda: cns_mpo(computed, pka_basic=args.pka_basic),
        )
        flags = list(profile.flags)
        if args.pka_source is not None:
            flags.append(f"pKa {args.pka_basic:g} was supplied by the caller, from {args.pka_source}")
            flags.append(PKA_SOURCE_NOTE)
        output = _status_output(
            "ok",
            describe_cns(profile),
            **_standardisation_view(result),
            mpo_score=profile.mpo_score,
            max_score=max_mpo_score(profile),
            components_computed=len(profile.components),
            components_total=MPO_COMPONENTS_TOTAL,
            components=profile.components,
            inputs={
                "logp": computed.logp,
                "mw": computed.mw,
                "tpsa": computed.tpsa,
                "hbd": computed.hbd,
                "pka_basic": args.pka_basic,
            },
            breakpoints={
                "clogp": MPO_CLOGP,
                "clogd": MPO_CLOGD,
                "mw": MPO_MW,
                "tpsa_hump": MPO_TPSA_HUMP,
                "hbd": MPO_HBD,
                "pka_most_basic": MPO_PKA,
            },
            note=f"{profile.note} {TIER_NOTE}",
        )
        _tail(
            output,
            context.provenance(
                {
                    "smiles": _echo(args.smiles),
                    "inchikey": profile.inchikey,
                    "pka_basic": args.pka_basic,
                    "pka_source": args.pka_source,
                    "clogd_input": "crippen_logp_proxy",
                }
            ),
        )
        _fit(output, "flags", flags)
        return _fit(output, "warnings", list(result.warnings))

    return Tool(
        name="cns_mpo_approx",
        description=(
            "Score the six CNS MPO desirability components (Wager et al. 2010) for one molecule given as "
            "SMILES: ClogP, ClogD(7.4), molecular weight, TPSA, hydrogen-bond donors and most basic pKa. "
            "RDKit computes no pKa, so without a measured one supplied with its source only five "
            "components are scored and the total is out of 5.0, not 6.0 - no pKa is ever guessed. The "
            "ClogD component uses the Crippen logP, which can only lower the score. MPO is a "
            "prioritisation aid with known approved-drug exceptions, not a prediction of brain "
            "penetration: report the per-property scores and the denominator, never a verdict."
        ),
        input_model=CnsMpoInput,
        fn=run,
        timeout_s=60.0,
    )


def make_property_tools(
    *, logger_factory: LoggerFactory | None = None, now: Clock = utcnow
) -> list[Tool]:
    """All three property tools of piece 6.2, sharing one step-logging context."""
    context = _Context(logger_factory=logger_factory, now=now)
    return [
        make_standardise_smiles_tool(context),
        make_compute_properties_tool(context),
        make_cns_mpo_tool(context),
    ]
