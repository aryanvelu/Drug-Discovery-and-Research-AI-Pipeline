"""Agent 10's screening ledger: many compounds through one verified setup, with its own control (16.6).

The one rule this module exists to enforce: **a screen without a working control is not a ranking.**
Reference compounds (compounds ChEMBL records a measured, uncensored pChEMBL value for against the same
human target, read from piece 6.1) are scored in the *same* box, with the *same* seed and the *same*
exhaustiveness as the library, and the screen reports how well they separated from a background set. If
they did not separate, the screen is `uninformative` and `rankings_meaningful` is `False`: the numbers are
still reported, but nothing may be presented as ordered ahead of anything else. This is the docking
equivalent of the denominator rule in the genomics agents.

The rest of the module is bookkeeping that cannot be skipped:

* `screen` refuses outright unless `DockingWorkspace` already holds a setup for the receptor whose status
  is `ok`: a box from a co-crystallised ligand or from guarded residues, and a redocking control that
  passed **where one was possible at all**. Contract 16.3 makes the control mandatory only when the
  receptor has a co-crystallised ligand, so a box no control could check is allowed - but it is never
  silent: `setup.redock_rmsd_a is None` puts `UNVALIDATED_BOX_NOTE` in the screen's caveats, and the
  setup's own warnings are copied in whatever the receptor kind.
* the reference and background compounds are docked **first**, so a screen that runs out of budget still
  has its control rather than a truncated ranking with nothing to judge it by;
* `score_distribution` is always reported, so one good number is never shown without the spread it came
  from, and `n_requested` / `n_attempted` / `n_docked` / `n_failed` / `stopped_because` are always
  reported, so a partial screen cannot look complete;
* every sentence generated here goes through `assert_no_overclaim` (16.0). Text we did not write - a
  receptor id, a ligand code, an InChIKey, the engine's own version string - is substituted into the
  sentence *after* the check (16.10), because quoted source material is data, not our claim.

`DockingWorkspace.dock_smiles_many` (which wraps 16.3's `dock_many`, the sequential-with-budget
primitive) does the actual docking; nothing here re-implements it. Vina is still never downloaded: with no
binary, `screen` refuses with the installation instructions.
"""
from __future__ import annotations

import logging
import statistics
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import to_json

from bioagents.compounds.chembl import (
    CHEMBL_SOURCE,
    activities_for_target,
    activity_count,
    check_chembl_id,
    max_rows_cap,
    resolve_compound,
)
from bioagents.compounds.models import (
    BINDING_ASSAY_TYPE,
    CHEMBL_ID_PATTERN,
    LICENCES,
    SHARE_ALIKE_NOTE,
    Activity,
    CompoundRefusal,
)
from bioagents.config import Settings
from bioagents.docking.models import (
    COMMERCIAL_USE_OK,
    LICENCE,
    NO_TOXICITY_NOTE,
    PREDICTION_TIER,
    SCORE_NOTE,
    TOOL_VERSION,
    VINA_SOURCE,
    DockingBox,
    DockingError,
    DockingResult,
    PreparationError,
    VinaUnavailableError,
    assert_no_overclaim,
    ordinal,
)
from bioagents.docking.prepare import ligand_inchikey
from bioagents.docking.vina import SETTINGS_DEFAULTS, DockingWorkspace
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMError
from bioagents.steplog import StepLogger
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

Role = Literal["library", "reference", "background"]

# How the control is judged. These are module constants, not `Settings`, for the reason 16.9 gives for the
# property rules: they define *which control this is*, and a tunable control is not a control. They are
# uncalibrated project choices, and every result states the threshold it was judged against.
MIN_REFERENCE_COMPOUNDS = 3   # a separation measured on two compounds is a coin toss
MIN_BACKGROUND_COMPOUNDS = 5
MIN_SEPARATION = 0.7          # share of reference/background pairs the reference must win
MIN_REFERENCE_PCHEMBL = 6.0   # ChEMBL's own value, never computed by us
MAX_REFERENCE_COMPOUNDS = 10  # docking the control is not free; ten is enough to see a separation

MAX_RANKED_SHOWN = 25         # rows of the ranking a tool result shows; the full list stays in the model
MAX_SETUP_WARNINGS = 8        # of the setup's own warnings, copied into every screen's caveats

# One screen has to fit inside three limits, and they have to agree or the screen is thrown away after
# running. The ordering, from smallest to largest, is:
#   screen budget (clamped, 35,880 s) < this tool's timeout (36,000 s) < agent 10's `max_wall_s` (39,600 s)
# so the screen stops on its own budget, inside the tool timeout, inside the loop's wall clock. The owner
# raised the timeout to `Settings.screen_total_budget_s` (36,000 s) on 2026-11-04 so a screen of the
# approved size can finish instead of being discarded (contract 16.14, decision 2); agent 10 derives its
# wall clock from this constant. The configured budget is still clamped to the timeout minus
# `SCREEN_BUDGET_MARGIN_S`, with room left for the ChEMBL read and the bookkeeping, so a screen can never
# be killed mid-run with its results unvalidated.
SCREEN_TOOL_TIMEOUT_S = 36_000.0
SCREEN_BUDGET_MARGIN_S = 120.0
MAX_SCREEN_BUDGET_S = SCREEN_TOOL_TIMEOUT_S - SCREEN_BUDGET_MARGIN_S
# Asserted here as well as commented (contract 16.15), and on import, so a margin edited to zero or a
# timeout lowered below the budget cannot pass unnoticed. Agent 10 asserts the third limit of the ordering
# (its own wall clock) against these two.
assert MAX_SCREEN_BUDGET_S < SCREEN_TOOL_TIMEOUT_S, (
    "a screen must stop on its own budget before this tool's timeout kills it and its results are lost: "
    f"{MAX_SCREEN_BUDGET_S} < {SCREEN_TOOL_TIMEOUT_S} does not hold"
)
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
_MAX_REASONS = 10
_MAX_REASON_CHARS = 400

Now = Callable[[], datetime]

# --------------------------------------------------------------------------------------------------
# Fixed notes. Like `docking.models`, nothing here may contain a word the wording rule forbids, and the
# self-check at the bottom of the module proves it on import.
# --------------------------------------------------------------------------------------------------

CONTROL_NOTE = (
    "The control asks one question: in this box, with this seed and this exhaustiveness, do the reference "
    "compounds score lower (more negative, in kcal/mol) than the background compounds? It is reported as "
    "the share of reference/background pairs in which the reference scores lower, where 0.5 is what "
    "random ordering gives. A screen whose reference compounds do not separate from its background tells "
    "you nothing about the compounds in it."
)
REFERENCE_NOTE = (
    f"A reference compound is one for which ChEMBL records a measured, uncensored, unflagged pChEMBL value "
    f"of at least {MIN_REFERENCE_PCHEMBL:g} against this human target in an assay_type B row, read exactly "
    f"as ChEMBL recorded it. That measurement is ChEMBL's, not ours, and it is the only reason the compound "
    f"is in the screen: it is what the control is judged against."
)
UNINFORMATIVE_NOTE = (
    "This screen is uninformative. Its reference compounds did not separate from its background set, so "
    "its ordering may not be presented as meaningful: no compound in it has been shown to be ordered "
    "ahead of another by anything other than this scoring function's own noise. Report the numbers with "
    "this caveat attached, or report nothing."
)
UNVALIDATED_BOX_NOTE = (
    "No redocking control was run on this setup, so its box has never been shown to reproduce a pose "
    "known to be right. The receptor file holds no co-crystallised ligand inside the box, which is "
    "allowed, but every number below is an ordering produced in a box nothing checked."
)
NO_CONTROL_NOTE = (
    "No control was computed for this screen, because too few reference or background compounds were "
    "scored. Nothing therefore shows that this setup can tell compounds with a measured value from the "
    "rest, and the ordering may not be presented as meaningful."
)
BACKGROUND_FROM_LIBRARY_NOTE = (
    "No separate background set was supplied, so the screened library itself is used as the background. A "
    "library is assumed to be mostly compounds with no measured effect on this target; any compound in it "
    "that does have one pulls the two sets together, which can only make the control harder to pass."
)
DISTRIBUTION_NOTE = (
    "The spread is reported with every number: a score of -9 means nothing until you know whether the "
    "screen's scores run from -4 to -9 or from -9 to -14."
)
PARTIAL_NOTE = (
    "A screen that stopped early is reported with the counts of what was requested, attempted, scored and "
    "failed. Compounds that were never attempted are not in the ordering and are not absent from it for "
    "any reason to do with the compounds themselves."
)
IDENTITY_NOTE = (
    "Compound identity is the InChIKey. Two names can mean one structure and one name can mean several, "
    "so the InChIKey travels with every row."
)
# The reference set is chosen from a capped read of the target's rows (`Settings.chembl_max_rows`), so it
# is a sample and carries its denominator like every other count in this wave. The counts go in after the
# wording check, as every other piece of data does (16.10).
REFERENCE_POOL_NOTE = (
    "The reference compounds were chosen from the <read> ChEMBL row(s) read of <total> for this target. A "
    "compound whose rows were not read was never considered, which is not a statement about it."
)

_FIXED_NOTES: tuple[str, ...] = (
    CONTROL_NOTE,
    REFERENCE_NOTE,
    UNINFORMATIVE_NOTE,
    UNVALIDATED_BOX_NOTE,
    NO_CONTROL_NOTE,
    BACKGROUND_FROM_LIBRARY_NOTE,
    DISTRIBUTION_NOTE,
    PARTIAL_NOTE,
    IDENTITY_NOTE,
    REFERENCE_POOL_NOTE,
)

CHEMBL_LICENCE = LICENCES["chembl"]
SCREEN_SOURCE = f"{VINA_SOURCE}; reference compounds from {CHEMBL_SOURCE}"


# --------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------


class ReferenceCompound(BaseModel):
    """A compound ChEMBL records a measured value for against this target: the screen's positive control."""

    inchikey: str
    chembl_id: str | None = None
    smiles: str
    pchembl_value: float
    standard_type: str = ""
    n_rows: int = 0
    source: str = CHEMBL_SOURCE
    # The pool this compound was chosen from. The activity read is capped (`Settings.chembl_max_rows`),
    # so the reference set is drawn from a sample of the target's rows, and a sample needs its
    # denominator like every other count in this wave: `pool_rows_in_chembl` is None only when the total
    # could not be read.
    pool_rows_read: int = 0
    pool_rows_in_chembl: int | None = None


class ScreenControl(BaseModel):
    """How well the reference compounds separated from the background, and whether that is enough."""

    verdict: Literal["passed", "failed", "not_run"]
    reason: str
    separation: float | None = None       # share of reference/background pairs the reference won
    threshold: float = MIN_SEPARATION
    n_reference: int = 0
    n_background: int = 0
    background_source: Literal["caller", "library", "none"] = "none"
    median_reference: float | None = None
    median_background: float | None = None
    best_reference: float | None = None
    min_reference_required: int = MIN_REFERENCE_COMPOUNDS
    min_background_required: int = MIN_BACKGROUND_COMPOUNDS
    note: str = CONTROL_NOTE


class ScreenResult(BaseModel):
    """One screen: the counts, the ordering, the spread it came from, and the control that judges it.

    `status` is first so a truncated serialisation can never hide a refusal (write-a-tool, rule 5), and
    `rankings_meaningful` is the field every caller must read before quoting any position in `ranked`.
    """

    status: Literal["ok", "partial", "uninformative", "failed", "refused"]
    rankings_meaningful: bool = False
    receptor: str = ""
    box: DockingBox | None = None          # None only for a refused screen, as in `DockingSetup`
    redock_rmsd_a: float | None = None
    n_requested: int = 0
    n_attempted: int = 0
    n_docked: int = 0
    n_failed: int = 0
    stopped_because: str | None = None
    ranked: list[dict[str, Any]] = []
    score_distribution: dict[str, float] = {}
    controls: list[dict[str, Any]] = []
    control: ScreenControl | None = None
    wording: str = ""
    caveats: list[str] = []
    refusal_reasons: list[str] = []
    exhaustiveness: int = 0
    seed: int = 0
    vina_version: str = ""
    evidence_tier: Literal["computational_prediction"] = PREDICTION_TIER
    licence: str = LICENCE
    commercial_use_ok: bool = COMMERCIAL_USE_OK


# --------------------------------------------------------------------------------------------------
# Reference compounds from ChEMBL (piece 6.1)
# --------------------------------------------------------------------------------------------------


def _reference_rows(activities: Sequence[Activity], *, min_pchembl: float) -> dict[str, tuple[float, str, int]]:
    """Per molecule: its best usable human pChEMBL value, the standard_type it came from and its row count.

    Only rows that may enter a number at all are used: human target organism, ChEMBL's binding assay type,
    uncensored, unflagged, with ChEMBL's own `pchembl_value` (16.1). A censored row says the compound did
    *not* measure, so using it here would invert the control.
    """
    best: dict[str, tuple[float, str, int]] = {}
    for activity in activities:
        value = activity.usable_pchembl
        if value is None or value < min_pchembl:
            continue
        if activity.assay_type != BINDING_ASSAY_TYPE or not activity.human:
            continue
        previous = best.get(activity.molecule_chembl_id)
        if previous is None:
            best[activity.molecule_chembl_id] = (value, activity.standard_type, 1)
        elif value > previous[0]:
            best[activity.molecule_chembl_id] = (value, activity.standard_type, previous[2] + 1)
        else:
            best[activity.molecule_chembl_id] = (previous[0], previous[1], previous[2] + 1)
    return best


def fetch_reference_compounds(
    http: GenomicsHTTPClient,
    target_chembl_id: str,
    *,
    max_compounds: int = MAX_REFERENCE_COMPOUNDS,
    min_pchembl: float = MIN_REFERENCE_PCHEMBL,
    settings: Settings | None = None,
) -> list[ReferenceCompound]:
    """The screen's positive control: compounds ChEMBL records a measured value for against this target.

    Returns them with the highest ChEMBL value first, each with its SMILES so it can be docked beside the
    library. An empty list means ChEMBL has no such row for this target, which is "not found in this
    source" and never "no compound does anything here".
    """
    target = check_chembl_id(target_chembl_id)
    if not isinstance(max_compounds, int) or isinstance(max_compounds, bool) or not 1 <= max_compounds <= 50:
        raise ValueError("max_compounds must be an integer between 1 and 50")
    activities = activities_for_target(http, target, max_rows=max_rows_cap(settings))
    try:
        rows_in_chembl: int | None = activity_count(http, target)
    except (ValueError, LLMError) as exc:  # the denominator is reported as unknown, never as the sample
        logger.info("the activity total for %s could not be read (%s)", target, type(exc).__name__)
        rows_in_chembl = None
    best = _reference_rows(activities, min_pchembl=float(min_pchembl))
    ordered = sorted(best.items(), key=lambda item: (-item[1][0], item[0]))
    found: list[ReferenceCompound] = []
    for molecule_id, (value, standard_type, rows) in ordered:
        if len(found) >= max_compounds:
            break
        try:
            compound = resolve_compound(http, molecule_id)
        except (CompoundRefusal, ValueError, LLMError) as exc:  # no structure, or the read failed
            logger.info("reference compound %s skipped (%s)", molecule_id, type(exc).__name__)
            continue
        if compound is None:
            continue
        found.append(
            ReferenceCompound(
                inchikey=compound.inchikey,
                chembl_id=compound.chembl_id,
                smiles=compound.smiles,
                pchembl_value=round(float(value), 3),
                standard_type=standard_type,
                n_rows=rows,
                pool_rows_read=len(activities),
                pool_rows_in_chembl=rows_in_chembl,
            )
        )
    logger.info(
        "%d reference compound(s) for %s from %d of %s activity row(s)",
        len(found), target, len(activities), rows_in_chembl,
    )
    return found


# --------------------------------------------------------------------------------------------------
# The numbers
# --------------------------------------------------------------------------------------------------


def distribution(scores: Sequence[float]) -> dict[str, float]:
    """The spread of a set of Vina scores: count, minimum, quartiles, maximum, mean and standard deviation."""
    values = sorted(float(score) for score in scores)
    if not values:
        return {"n": 0.0}
    if len(values) >= 2:
        quartiles = statistics.quantiles(values, n=4, method="inclusive")
        q1, q3 = quartiles[0], quartiles[2]
    else:
        q1 = q3 = values[0]
    return {
        "n": float(len(values)),
        "min_kcal_mol": round(values[0], 3),
        "q1_kcal_mol": round(q1, 3),
        "median_kcal_mol": round(statistics.median(values), 3),
        "q3_kcal_mol": round(q3, 3),
        "max_kcal_mol": round(values[-1], 3),
        "mean_kcal_mol": round(statistics.fmean(values), 3),
        "sd_kcal_mol": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    }


def separation(reference: Sequence[float], background: Sequence[float]) -> float | None:
    """Share of reference/background pairs where the reference scores lower, ties counting a half.

    This is the rank statistic behind a ROC curve (Mann-Whitney U over n_reference * n_background pairs):
    0.5 is what a random ordering gives, 1.0 is a complete separation. None when either set is empty.
    """
    if not reference or not background:
        return None
    wins = 0.0
    for value in reference:
        for other in background:
            if value < other:
                wins += 1.0
            elif value == other:
                wins += 0.5
    return round(wins / (len(reference) * len(background)), 4)


def evaluate_control(
    reference: Sequence[float],
    background: Sequence[float],
    *,
    background_source: Literal["caller", "library", "none"],
    min_reference: int = MIN_REFERENCE_COMPOUNDS,
    min_background: int = MIN_BACKGROUND_COMPOUNDS,
    threshold: float = MIN_SEPARATION,
) -> ScreenControl:
    """Decide in code whether this screen's control passed; nothing else may decide it.

    `not_run` (too few compounds on either side) is treated exactly like `failed` by the caller: in both
    cases nothing shows the setup can tell the two sets apart, so the ordering is not presented as
    meaningful.
    """
    reference_scores = [float(value) for value in reference]
    background_scores = [float(value) for value in background]
    share = separation(reference_scores, background_scores)
    common: dict[str, Any] = {
        "separation": share,
        "threshold": float(threshold),
        "n_reference": len(reference_scores),
        "n_background": len(background_scores),
        "background_source": background_source,
        "median_reference": round(statistics.median(reference_scores), 3) if reference_scores else None,
        "median_background": round(statistics.median(background_scores), 3) if background_scores else None,
        "best_reference": round(min(reference_scores), 3) if reference_scores else None,
        "min_reference_required": int(min_reference),
        "min_background_required": int(min_background),
    }
    if len(reference_scores) < min_reference or len(background_scores) < min_background:
        return ScreenControl(
            verdict="not_run",
            reason=(
                f"the control needs at least {min_reference} reference and {min_background} background "
                f"compounds with a score; this screen has {len(reference_scores)} and "
                f"{len(background_scores)}"
            ),
            **common,
        )
    assert share is not None  # both sets are non-empty here
    if share >= threshold:
        return ScreenControl(
            verdict="passed",
            reason=(
                f"the reference compounds scored lower in {share:.0%} of the "
                f"{len(reference_scores) * len(background_scores):,} reference/background pairs, at or "
                f"above the {threshold:.0%} this project requires"
            ),
            **common,
        )
    return ScreenControl(
        verdict="failed",
        reason=(
            f"the reference compounds scored lower in only {share:.0%} of the "
            f"{len(reference_scores) * len(background_scores):,} reference/background pairs, under the "
            f"{threshold:.0%} this project requires, so this setup did not separate them"
        ),
        **common,
    )


# --------------------------------------------------------------------------------------------------
# Wording, generated in code and checked before it leaves (16.0, 16.10)
# --------------------------------------------------------------------------------------------------


def _with_data(template: str, substitutions: dict[str, str]) -> str:
    """Check our own sentence, then substitute the data (ids, codes, engine strings) into it.

    Text we did not write is not our claim, so it goes in after the check by exact placeholder
    replacement (16.10). That way a receptor called "1HIT" cannot turn a clean report into a crash, and it
    cannot smuggle a claim into a sentence either.
    """
    assert_no_overclaim(template)
    text = template
    for key, value in substitutions.items():
        text = text.replace(f"<{key}>", " ".join(str(value).split())[:120])
    return text


def screen_wording(result_fields: dict[str, Any]) -> str:
    """The screen in one code-generated paragraph: counts first, then the top number, then the control."""
    counts = (
        f"{result_fields['n_docked']:,} of {result_fields['n_requested']:,} compounds were scored against "
        f"receptor <receptor> in one box with seed {result_fields['seed']} and exhaustiveness "
        f"{result_fields['exhaustiveness']}; {result_fields['n_failed']:,} produced no score."
    )
    if result_fields.get("stopped_because"):
        counts += " <stopped>"
    control: ScreenControl | None = result_fields.get("control")
    meaningful = bool(result_fields.get("rankings_meaningful"))
    best = result_fields.get("best_score")
    total = int(result_fields.get("n_ranked") or 0)
    if meaningful and best is not None and total:
        top = (
            f" The lowest score in the screen is {float(best):.1f} kcal/mol, which ranks that compound "
            f"{ordinal(1)} of {total:,} by Vina score."
        )
    elif best is not None:
        top = (
            f" The lowest number in the screen is {float(best):.1f} kcal/mol. It is reported as a number "
            "only: with no control that separated, this screen has no ordering to quote."
        )
    else:
        top = " No compound in this screen produced a score, so there is no number and no ordering."
    reason = f" Control: {control.reason}." if control is not None else ""
    if meaningful:
        tail = ""
    elif control is not None and control.verdict == "failed":
        tail = f" {UNINFORMATIVE_NOTE}"
    else:
        tail = f" {NO_CONTROL_NOTE}"
    template = f"{counts}{top}{reason}{tail} {SCORE_NOTE}"
    return _with_data(
        template,
        {
            "receptor": str(result_fields.get("receptor") or "this receptor"),
            "stopped": str(result_fields.get("stopped_because") or ""),
        },
    )


def refusal_wording(reasons: Sequence[str]) -> str:
    """The sentence for a screen that never ran, so an empty screen is never read as an empty result."""
    detail = " ".join((reasons[0] if reasons else "no reason reported").split())[:300]
    template = (
        "No compound was scored and no ordering exists: <detail>. Nothing may be inferred from this "
        f"refusal about any compound. {SCORE_NOTE}"
    )
    assert_no_overclaim(template)
    return template.replace("<detail>", detail)


# --------------------------------------------------------------------------------------------------
# The screen
# --------------------------------------------------------------------------------------------------


def _unique(smiles: Sequence[str], seen: set[str]) -> list[str]:
    """The SMILES strings not already taken by a higher-priority role, in the order given."""
    out: list[str] = []
    for text in smiles:
        cleaned = (text or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    return out


def _refused(
    receptor: str, reasons: Sequence[str], *, n_requested: int, caveats: Sequence[str] = ()
) -> ScreenResult:
    """A screen that produced nothing, recorded so no caller can read an absence as a result."""
    clipped = [str(reason)[:_MAX_REASON_CHARS] for reason in list(reasons)[:_MAX_REASONS]]
    logger.info("screen against %s refused: %s", receptor, "; ".join(clipped))
    return ScreenResult(
        status="refused",
        rankings_meaningful=False,
        receptor=receptor,
        n_requested=n_requested,
        wording=refusal_wording(clipped),
        caveats=[*caveats, NO_TOXICITY_NOTE],
        refusal_reasons=clipped,
    )


def _scored(results: Sequence[DockingResult]) -> list[DockingResult]:
    """The results that actually produced a score (a failed or timed-out run is not a high score)."""
    return [item for item in results if item.status == "ok" and item.best_score is not None]


def docked_key(compound: ReferenceCompound) -> str | None:
    """The InChIKey this reference compound would be *docked* under, which is not always ChEMBL's own.

    ChEMBL records the key of the structure as deposited; the docked key is recomputed from the SMILES
    after counter-ions are dropped, so for a salt - most approved drugs - the two differ. Matching a
    docked row to its ChEMBL row on ChEMBL's key alone reported "not scored" beside compounds that had
    been scored, and left the control with no reference scores at all.
    """
    try:
        return ligand_inchikey(compound.smiles)
    except PreparationError as exc:  # it will not prepare either; ChEMBL's own key is the only label left
        logger.info("no docking InChIKey for reference %s (%s)", compound.chembl_id, type(exc).__name__)
        return None


def _reference_row(
    key: str,
    compound: ReferenceCompound | None,
    scores: dict[str, float],
    ranks: dict[str, int],
    n_ranked: int,
) -> dict[str, Any]:
    """One reference compound as a control row, keyed by the InChIKey it was actually docked under."""
    return {
        "role": "reference",
        "inchikey": key,
        # ChEMBL's own key for the recorded structure, beside the docked one, so the difference a dropped
        # counter-ion makes stays visible instead of looking like a missing compound.
        "chembl_inchikey": compound.inchikey if compound is not None else None,
        "chembl_id": compound.chembl_id if compound is not None else None,
        "pchembl_value": compound.pchembl_value if compound is not None else None,
        "pchembl_standard_type": compound.standard_type if compound is not None else None,
        "pchembl_source": compound.source if compound is not None else None,
        "pool_rows_read": compound.pool_rows_read if compound is not None else None,
        "pool_rows_in_chembl": compound.pool_rows_in_chembl if compound is not None else None,
        "score_kcal_mol": scores.get(key),
        "rank": ranks.get(key),
        "n_ranked": n_ranked,
        "scored": key in scores,
    }


def _control_rows(
    reference: Sequence[ReferenceCompound],
    scores: dict[str, float],
    ranks: dict[str, int],
    n_ranked: int,
    control: ScreenControl,
    background_scores: Sequence[float],
    role_of: dict[str, Role] | None = None,
) -> list[dict[str, Any]]:
    """The control as rows: every reference compound with its score and position, then the background set.

    The rows are keyed the same way the control is judged - by the role a scored compound was docked in -
    so a row can never say "not scored" about a compound whose score is in the ordering.
    """
    keys = [(compound.inchikey, docked_key(compound)) for compound in reference]
    index_of: dict[str, int] = {}
    for index, pair in enumerate(keys):
        for key in pair:
            if key:
                index_of.setdefault(key, index)
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    for key, role in sorted((role_of or {}).items()):
        if role != "reference":
            continue
        index = index_of.get(key)
        if index is not None:
            used.add(index)
        rows.append(_reference_row(key, reference[index] if index is not None else None, scores, ranks, n_ranked))
    # A reference compound that was never scored (it would not prepare, or the budget ran out) is listed
    # too: its absence from the control is part of the control.
    for index, compound in enumerate(reference):
        if index not in used:
            own, docked = keys[index]
            rows.append(_reference_row(docked or own, compound, scores, ranks, n_ranked))
    rows.append(
        {
            "role": "background_set",
            "source": control.background_source,
            "n_scored": len(background_scores),
            "distribution": distribution(background_scores),
        }
    )
    return rows


def screen(
    workspace: DockingWorkspace,
    *,
    kind: Literal["experimental", "predicted"],
    identifier: str,
    library: Sequence[str],
    reference: Sequence[ReferenceCompound] = (),
    background: Sequence[str] = (),
    max_ligands: int = SETTINGS_DEFAULTS.screen_max_ligands,
    total_budget_s: float = SETTINGS_DEFAULTS.screen_total_budget_s,
    exhaustiveness: int | None = None,
    step_logger: StepLogger | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> ScreenResult:
    """Score a library against one verified setup, alongside its control, and report both or neither.

    Refuses unless `workspace` already holds a verified setup for this receptor (box plus passed redocking
    control) and the Vina binary is present. The reference and background compounds are docked first, so
    the control survives a budget that runs out. The returned `ScreenResult` always carries the counts, the
    score distribution and `rankings_meaningful`, which is `False` unless the control passed.
    """
    if not isinstance(max_ligands, int) or isinstance(max_ligands, bool) or max_ligands < 1:
        raise DockingError("max_ligands must be an integer >= 1")
    if not isinstance(total_budget_s, (int, float)) or total_budget_s <= 0:
        raise DockingError("total_budget_s must be a positive number of seconds")

    receptor_label = (identifier or "").strip().upper()
    setup = workspace.get_setup(kind, identifier)
    if setup is None:
        return _refused(
            receptor_label,
            [
                "no verified docking setup exists for that receptor. Prepare one first with "
                "prepare_docking_setup: the box and the redocking control come before anything is scored, "
                "because a box that cannot reproduce a known pose cannot order unknown compounds"
            ],
            n_requested=len(library) + len(reference) + len(background),
        )
    if setup.status != "ok" or setup.box is None or setup.receptor_pdbqt is None:
        return _refused(
            setup.receptor or receptor_label,
            [
                "the setup for that receptor was refused, so no score may be produced from it: "
                + ("; ".join(setup.refusal_reasons) or "no reason recorded")
            ],
            n_requested=len(library) + len(reference) + len(background),
        )
    try:
        workspace.binary_path()
    except VinaUnavailableError as exc:
        return _refused(
            setup.receptor, [str(exc)], n_requested=len(library) + len(reference) + len(background)
        )

    # Priority order, and the order they are docked in: the control first, so a budget that runs out costs
    # library compounds rather than the control that judges them.
    seen: set[str] = set()
    reference_list = list(reference)[:MAX_REFERENCE_COMPOUNDS]
    reference_smiles = _unique([item.smiles for item in reference_list], seen)
    background_smiles = _unique(background, seen)
    library_smiles = _unique(library, seen)
    n_requested = len(reference_smiles) + len(background_smiles) + len(library_smiles)
    if n_requested == 0:
        return _refused(setup.receptor, ["no compound was given to screen"], n_requested=0)

    caveats: list[str] = []
    control_count = len(reference_smiles) + len(background_smiles)
    if control_count >= max_ligands:
        return _refused(
            setup.receptor,
            [
                f"the control alone needs {control_count:,} of the {max_ligands:,} compounds this screen "
                "may dock, which would leave no room for the library; raise max_ligands or shrink the "
                "control"
            ],
            n_requested=n_requested,
        )
    room = max_ligands - control_count
    stopped: str | None = None
    if len(library_smiles) > room:
        stopped = (
            f"only the first {room:,} of {len(library_smiles):,} library compounds were attempted "
            f"(max_ligands={max_ligands:,} covers the control as well)"
        )
        library_smiles = library_smiles[:room]

    started = clock()
    batches: list[tuple[Role, list[str]]] = [
        ("reference", reference_smiles),
        ("background", background_smiles),
        ("library", library_smiles),
    ]
    results: dict[Role, list[DockingResult]] = {"reference": [], "background": [], "library": []}
    attempted = 0
    for role, smiles in batches:
        if not smiles:
            continue
        remaining = total_budget_s - (clock() - started)
        if remaining <= 0:
            stopped = (
                f"the total budget of {total_budget_s:g}s ran out before the {role} compounds were "
                f"attempted; {attempted:,} of {n_requested:,} compounds had been attempted"
            )
            break
        batch = workspace.dock_smiles_many(
            kind=kind,
            identifier=identifier,
            smiles=smiles,
            max_ligands=len(smiles),
            total_budget_s=remaining,
            exhaustiveness=exhaustiveness,
        )
        results[role] = list(batch.results)
        attempted += batch.n_attempted
        if batch.stopped_because:
            stopped = f"{role} compounds: {batch.stopped_because}"
        if len(batch.results) < len(smiles) and not batch.stopped_because:
            caveats.append(
                f"{len(smiles) - len(batch.results)} {role} compound(s) could not be turned into a file "
                "the engine reads and were never scored."
            )

    # One ordering over everything scored in this box, because that is the only comparison the numbers
    # support. A compound that appears twice (two SMILES of one structure) is kept once.
    role_of: dict[str, Role] = {}
    scores: dict[str, float] = {}
    duplicates = 0
    for role in ("reference", "background", "library"):
        for item in _scored(results[role]):  # type: ignore[index]
            key = item.inchikey or f"unnamed-{len(scores)}"
            if key in scores:
                duplicates += 1
                continue
            scores[key] = float(item.best_score or 0.0)
            role_of[key] = role  # type: ignore[assignment]
    if duplicates:
        caveats.append(
            f"{duplicates} compound(s) were docked more than once (the same structure arrived twice) and "
            "are counted once in the ordering."
        )

    ordered = sorted(scores.items(), key=lambda item: (item[1], item[0]))
    ranks = {key: index for index, (key, _score) in enumerate(ordered, start=1)}
    ranked = [
        {
            "rank": ranks[key],
            "inchikey": key,
            "score_kcal_mol": round(score, 3),
            "role": role_of[key],
            "n_ranked": len(ordered),
            "n_requested": n_requested,
        }
        for key, score in ordered
    ]

    # The control is built from the *role* a scored compound was docked in, never from ChEMBL's recorded
    # InChIKey: the docked key is recomputed after counter-ions are dropped, so for a salt the two differ
    # and matching on ChEMBL's key left `reference_scores` empty while every reference had been scored.
    reference_scores = [score for key, score in scores.items() if role_of[key] == "reference"]
    caller_background = [score for key, score in scores.items() if role_of[key] == "background"]
    library_scores = [score for key, score in scores.items() if role_of[key] == "library"]
    if caller_background:
        background_scores, background_source = caller_background, "caller"
    elif library_scores:
        background_scores, background_source = library_scores, "library"
        if reference_scores:
            caveats.append(BACKGROUND_FROM_LIBRARY_NOTE)
    else:
        background_scores, background_source = [], "none"
    control = evaluate_control(
        reference_scores, background_scores, background_source=background_source  # type: ignore[arg-type]
    )

    n_docked = len(ordered)
    n_failed = max(attempted - n_docked - duplicates, 0) + max(n_requested - attempted, 0)
    meaningful = control.verdict == "passed" and n_docked > 0
    if n_docked == 0:
        status: Literal["ok", "partial", "uninformative", "failed", "refused"] = "failed"
    elif not meaningful:
        status = "uninformative"
    elif stopped is not None or n_docked < n_requested:
        status = "partial"
    else:
        status = "ok"

    if control.verdict == "failed":
        caveats.insert(0, UNINFORMATIVE_NOTE)
    elif control.verdict == "not_run":
        caveats.insert(0, NO_CONTROL_NOTE)
    if status == "partial" or stopped is not None:
        caveats.append(PARTIAL_NOTE)
    if setup.redock_rmsd_a is None:
        # 16.3 only requires the control when the receptor has a co-crystallised ligand, so this setup is
        # allowed to exist - but "the box was never validated" must travel with every number from it.
        caveats.insert(0, UNVALIDATED_BOX_NOTE)
    caveats.extend([CONTROL_NOTE, DISTRIBUTION_NOTE, IDENTITY_NOTE, NO_TOXICITY_NOTE])
    if reference_list:
        caveats.append(REFERENCE_NOTE)
        caveats.append(SHARE_ALIKE_NOTE)
    # The setup's own warnings travel whatever the receptor kind: the predicted-model note is one of
    # them, but so is "no redocking control could be run", which an experimental entry can raise too.
    caveats.extend(setup.warnings[:MAX_SETUP_WARNINGS])

    wording = screen_wording(
        {
            "n_docked": n_docked,
            "n_requested": n_requested,
            "n_failed": n_failed,
            "n_ranked": len(ordered),
            "best_score": ordered[0][1] if ordered else None,
            "receptor": setup.receptor,
            "seed": workspace.seed,
            "exhaustiveness": workspace.exhaustiveness if exhaustiveness is None else int(exhaustiveness),
            "stopped_because": stopped,
            "rankings_meaningful": meaningful,
            "control": control,
        }
    )
    result = ScreenResult(
        status=status,
        rankings_meaningful=meaningful,
        receptor=setup.receptor,
        box=setup.box,
        redock_rmsd_a=setup.redock_rmsd_a,
        n_requested=n_requested,
        n_attempted=attempted,
        n_docked=n_docked,
        n_failed=n_failed,
        stopped_because=stopped,
        ranked=ranked,
        score_distribution=distribution(list(scores.values())),
        controls=_control_rows(
            reference_list, scores, ranks, len(ordered), control, background_scores, role_of
        ),
        control=control,
        wording=wording,
        caveats=caveats,
        exhaustiveness=workspace.exhaustiveness if exhaustiveness is None else int(exhaustiveness),
        seed=workspace.seed,
        vina_version=next(
            (
                item.vina_version
                for item in _scored(results["reference"] + results["background"] + results["library"])
            ),
            "",
        ),
        licence=f"{LICENCE}; {CHEMBL_LICENCE.licence}" if reference_list else LICENCE,
        commercial_use_ok=COMMERCIAL_USE_OK and (CHEMBL_LICENCE.commercial_use_ok or not reference_list),
    )
    if step_logger is not None:
        step_logger.log(
            "tool",
            "screen",
            {
                "receptor": setup.receptor,
                "kind": kind,
                "n_library": len(library_smiles),
                "n_reference": len(reference_smiles),
                "n_background": len(background_smiles),
                "max_ligands": max_ligands,
                "total_budget_s": float(total_budget_s),
            },
            output={
                "status": status,
                "n_docked": n_docked,
                "n_failed": n_failed,
                "control": control.verdict,
                "rankings_meaningful": meaningful,
                "stopped_because": stopped,
            },
        )
    return result


# --------------------------------------------------------------------------------------------------
# The model-callable tool
# --------------------------------------------------------------------------------------------------


def _utcnow() -> datetime:
    """Current UTC time (injectable in the factory so tests can fix the timestamp)."""
    return datetime.now(UTC)


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _fit(output: dict[str, Any], key: str, items: Sequence[Any]) -> dict[str, Any]:
    """Put as many `items` under `key` as the output budget allows; flag the key when some are cut."""
    kept: list[Any] = []
    truncated = False
    for item in items:
        candidate = [*kept, item]
        if _json_chars({**output, key: candidate}) > MAX_OUTPUT_CHARS:
            truncated = True
            break
        kept = candidate
    output[key] = kept
    if truncated:
        output[f"{key}_truncated"] = True
    return output


def _screen_output(result: ScreenResult, parameters: dict[str, Any], now: Now) -> dict[str, Any]:
    """What the model sees of a screen: status, the control and the counts first, long lists fitted after."""
    head: dict[str, Any] = {
        "status": result.status,
        "rankings_meaningful": result.rankings_meaningful,
        "wording": result.wording,
        "refusal_reasons": [str(reason)[:_MAX_REASON_CHARS] for reason in result.refusal_reasons[:_MAX_REASONS]],
        "control": result.control.model_dump() if result.control is not None else None,
        "receptor": result.receptor,
        "n_requested": result.n_requested,
        "n_attempted": result.n_attempted,
        "n_docked": result.n_docked,
        "n_failed": result.n_failed,
        "stopped_because": result.stopped_because,
        "score_distribution": result.score_distribution,
        "redock_rmsd_a": result.redock_rmsd_a,
        "box": result.box.model_dump() if result.box is not None else None,
        "seed": result.seed,
        "exhaustiveness": result.exhaustiveness,
        "vina_version": result.vina_version,
        "evidence_tier": result.evidence_tier,
        "licence": result.licence,
        "commercial_use_ok": result.commercial_use_ok,
        "provenance": {
            "source": SCREEN_SOURCE,
            "tool_version": TOOL_VERSION,
            "parameters": parameters,
            "timestamp": now().isoformat(),
        },
    }
    rows = result.ranked[:MAX_RANKED_SHOWN]
    key = "ranked" if result.rankings_meaningful else "scores_without_a_usable_control"
    _fit(head, key, rows)
    if len(result.ranked) > len(rows):
        head[f"{key}_truncated"] = True
        head["n_ranked_total"] = len(result.ranked)
    _fit(head, "controls", result.controls)
    _fit(head, "caveats", result.caveats)
    return head


class ScreenLibraryInput(BaseModel):
    """Arguments the model may pass to screen_library. The compounds are not among them."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["experimental", "predicted"] = Field(
        description="experimental for a PDB entry, predicted for an AlphaFold DB model."
    )
    identifier: str = Field(
        min_length=4,
        max_length=40,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description=(
            "The receptor you already prepared with prepare_docking_setup (PDB entry id, or a UniProt "
            "accession or AlphaFold model id for a predicted model)."
        ),
    )
    target_chembl_id: str | None = Field(
        default=None,
        min_length=7,
        max_length=18,
        pattern=CHEMBL_ID_PATTERN,
        description=(
            "ChEMBL target id for this protein, from find_chembl_targets. Compounds ChEMBL records "
            "measured values for against it are docked alongside the library as the screen's control. "
            "Without it there is no control and the screen's ordering cannot be presented as meaningful."
        ),
    )
    max_compounds: int | None = Field(
        default=None,
        ge=1,
        le=SETTINGS_DEFAULTS.screen_max_ligands,
        description=(
            "Cap on how many compounds to dock in total, control included. Leave unset for the "
            "configured limit."
        ),
    )
    exhaustiveness: int | None = Field(
        default=None,
        ge=1,
        le=32,
        description=(
            "Search effort for every compound in this screen. Leave unset to use the configured default; "
            "two screens run at different exhaustiveness are not comparable."
        ),
    )


class ScreenSupport:
    """Everything `screen_library` needs server-side: the workspace, the library, ChEMBL and the logger.

    The library is fixed here by the caller, never supplied by the model: a screen is thousands of
    structures, and the model's job is to choose the receptor, the box and the control, not to type
    compounds (write-a-tool, rule 1).
    """

    def __init__(
        self,
        workspace: DockingWorkspace,
        *,
        library: Sequence[str],
        chembl_http: GenomicsHTTPClient | None = None,
        settings: Settings | None = None,
        background: Sequence[str] = (),
        sink: list[ScreenResult] | None = None,
        step_logger: StepLogger | None = None,
        now: Now = _utcnow,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.workspace = workspace
        self.library = [str(item).strip() for item in library if str(item).strip()]
        self.background = [str(item).strip() for item in background if str(item).strip()]
        self.chembl_http = chembl_http
        self.settings = settings
        self.results: list[ScreenResult] = sink if sink is not None else []
        self.step_logger = step_logger
        self.now = now
        self.clock = clock
        self._lock = threading.Lock()
        self._open = True

    def record(self, result: ScreenResult) -> bool:
        """Add a screen to the run's ledger, unless the run is over; False means it arrived too late.

        `ToolRegistry.execute` cannot kill a tool that overran its timeout - it abandons the thread - and
        that thread would otherwise append its screen after the report had been built and checked. A
        screen nothing validated must not be able to appear in a report or produce a finding.
        """
        with self._lock:
            if not self._open:
                logger.warning("a screen finished after its run had ended; it is not part of the report")
                return False
            self.results.append(result)
            return True

    def close(self) -> list[ScreenResult]:
        """Close the ledger and return what is in it; later arrivals are refused, not raced with."""
        with self._lock:
            self._open = False
            return list(self.results)

    def limits(self, ctx: ToolContext, max_compounds: int | None) -> tuple[int, float]:
        """How many compounds this screen may dock and for how long, from `Settings` (16.8), never hard-coded.

        The configured budget is clamped to `MAX_SCREEN_BUDGET_S`: a budget longer than the tool's own
        timeout cannot be spent, and a screen killed by the timeout is abandoned rather than reported.
        """
        settings = ctx.settings or self.settings or Settings()
        cap = int(settings.screen_max_ligands)
        if max_compounds is not None:
            cap = min(cap, int(max_compounds))
        budget = float(settings.screen_total_budget_s)
        if budget > MAX_SCREEN_BUDGET_S:
            logger.info(
                "screen_total_budget_s %.0fs is longer than this tool can run; clamped to %.0fs",
                budget, MAX_SCREEN_BUDGET_S,
            )
            budget = MAX_SCREEN_BUDGET_S
        return max(cap, 1), budget

    def reference_compounds(self, target_chembl_id: str | None) -> tuple[list[ReferenceCompound], list[str]]:
        """The control compounds for this target, and the notes explaining anything missing."""
        if not target_chembl_id:
            return [], [
                "No target_chembl_id was given, so no reference compound could be fetched and this screen "
                "has no control."
            ]
        if self.chembl_http is None:
            return [], ["ChEMBL is not reachable in this run, so this screen has no control."]
        try:
            found = fetch_reference_compounds(
                self.chembl_http, target_chembl_id, settings=self.settings
            )
        except (ValueError, LLMError) as exc:  # a bad id, or the read failed: a failure, never "none exist"
            logger.warning("reference compounds could not be read (%s)", type(exc).__name__)
            return [], [
                f"The reference compounds could not be read from ChEMBL ({type(exc).__name__}), so this "
                "screen has no control. That is a failure to read the source, not a statement that none "
                "exist."
            ]
        if not found:
            return [], [
                f"ChEMBL records no human assay_type B row with an uncensored pChEMBL value of at least "
                f"{MIN_REFERENCE_PCHEMBL:g} for that target, so this screen has no control. Not found in "
                "this source is not evidence about any compound."
            ]
        notes: list[str] = []
        total = found[0].pool_rows_in_chembl
        read = found[0].pool_rows_read
        if read > 0 and (total is None or total > read):
            notes.append(
                REFERENCE_POOL_NOTE.replace("<read>", f"{read:,}").replace(
                    "<total>", "an unknown total" if total is None else f"{total:,}"
                )
            )
        return found, notes


def make_screen_library_tool(support: ScreenSupport) -> Tool:
    """Build `screen_library`: dock the run's library and its control through one verified setup."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ScreenLibraryInput)
        max_ligands, budget_s = support.limits(ctx, args.max_compounds)
        parameters: dict[str, Any] = {
            "kind": args.kind,
            "identifier": args.identifier.upper(),
            "target_chembl_id": args.target_chembl_id.upper() if args.target_chembl_id else None,
            "n_library": len(support.library),
            "max_ligands": max_ligands,
            "total_budget_s": budget_s,
            "exhaustiveness": args.exhaustiveness,
        }
        reference, notes = support.reference_compounds(args.target_chembl_id)
        parameters["n_reference"] = len(reference)
        try:
            result = screen(
                support.workspace,
                kind=args.kind,
                identifier=args.identifier,
                library=support.library,
                reference=reference,
                background=support.background,
                max_ligands=max_ligands,
                total_budget_s=budget_s,
                exhaustiveness=args.exhaustiveness,
                step_logger=support.step_logger,
                clock=support.clock,
            )
        except DockingError as exc:  # a refusal from the engine boundary, returned as a result
            result = _refused(args.identifier.upper(), [str(exc)], n_requested=len(support.library))
        except (OSError, ValueError) as exc:  # a scratch file or an argument we could not use (15.10)
            logger.warning("the screen could not run (%s)", type(exc).__name__)
            result = _refused(
                args.identifier.upper(),
                [
                    f"the screen could not be run ({type(exc).__name__}: {str(exc)[:200]}). That is a "
                    "failure to run it, not a result about any compound."
                ],
                n_requested=len(support.library),
            )
        if notes:
            result.caveats = [*notes, *result.caveats]
        support.record(result)
        return _screen_output(result, parameters, support.now)

    return Tool(
        name="screen_library",
        description=(
            "Dock this run's compound library against a receptor and box you prepared with "
            "prepare_docking_setup, together with its control, and report the ordering with the counts and "
            "the spread it came from. Compounds that ChEMBL records measured values for against the target "
            "you name are docked alongside the library in the same box, with the same seed and the same "
            "exhaustiveness. If they do not separate from the background, the screen comes back "
            "'uninformative' with rankings_meaningful false, and its ordering may not be presented as "
            "meaningful: report the numbers with that caveat or report nothing. The library is fixed by "
            "the caller; you choose the receptor, the box and the control, not the compounds. A Vina score "
            "is a scoring-function number, not a measured affinity and not a prediction that a compound "
            "does anything."
        ),
        input_model=ScreenLibraryInput,
        fn=run,
        timeout_s=SCREEN_TOOL_TIMEOUT_S,
    )


def make_screen_tools(support: ScreenSupport) -> list[Tool]:
    """Agent 10's screening tool (one, sharing the workspace that holds the verified setup)."""
    return [make_screen_library_tool(support)]


# Import-time self-check: every fixed sentence this module can emit obeys the wording rule (16.0), so a
# later edit to one of the notes cannot quietly introduce a claim about a compound.
for _fixed in _FIXED_NOTES:
    assert_no_overclaim(_fixed)
