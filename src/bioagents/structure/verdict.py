"""The verdict on a structural claim, decided in code (contract sections 14 and 14.2).

Nothing in this module asks a model anything. `evaluate_claim` takes the claim as structured numbers and
a `GeometryReport` produced by `bioagents.structure.geometry`, and returns one of exactly three words:

* `consistent_with`   - every measurement that passed the confidence gate satisfies the claim
* `inconsistent_with` - every such measurement contradicts it
* `inconclusive`      - anything else, and every case where the evidence is too weak to say

"proves", "validated", "confirms" and the like are never produced: `_assert_no_overclaim` checks every
sentence this module builds and raises if one slips in, so the wording rule cannot rot silently.

Fail-closed rules, each from contract 14.2 or `research/01-structure-and-variants.md`:

* an unobserved residue, or pLDDT < 50, forces `inconclusive` however good the other copies look;
* a measurement that did not pass the confidence gate is not evidence, in either direction;
* copies that disagree are `inconclusive`, never "mostly consistent";
* a cross-chain measurement on a predicted model needs independent literature support, because a
  precomputed predicted complex is not evidence on its own (the APP/KLK11 case at ipTM 0.78);
* a wild-type versus mutant comparison is always `inconclusive`: a predicted structural difference between
  wild type and mutant is never evidence (near-zero correlation across 1,154 mutations), and 14.1's
  `predict_mutation_effect` does not exist for the same reason.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bioagents.structure.geometry import (
    DEFAULT_THRESHOLDS,
    ConfidenceSummary,
    ConfidenceThresholds,
    DistanceRange,
    GeometryReport,
    Measurement,
)

logger = logging.getLogger(__name__)

Verdict = Literal["consistent_with", "inconsistent_with", "inconclusive"]
VERDICTS: tuple[Verdict, ...] = ("consistent_with", "inconsistent_with", "inconclusive")

Relation = Literal[
    "less_than", "at_most", "about", "at_least", "greater_than", "in_contact", "not_in_contact"
]
NUMERIC_RELATIONS = ("less_than", "at_most", "about", "at_least", "greater_than")
CONTACT_RELATIONS = ("in_contact", "not_in_contact")

# The same word list the dossier curator rejects (contract 12.7), so one vocabulary covers the project.
OVERCLAIM_RE = re.compile(
    r"\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*|demonstrat\w*)\b", re.IGNORECASE
)

# A claimed piece of independent support has to look like a real identifier, so "trust me" does not pass.
SUPPORT_RE = re.compile(r"^(?:PMID:?\s?\d{1,9}|PMC\d{1,9}|10\.\d{4,9}/\S+|[0-9a-fA-F-]{32,36})$")

MAX_STATEMENT_WORDS = 40  # a quoted claim is a quote: the project's limit is 40 words
MAX_SUPPORT_ITEMS = 10

DEFAULT_TOLERANCE_A = 0.5  # for relation "about"; NOT yet approved by the owner (research question 5)

_SUPPORT_NOTE = (
    "The independent support listed here was asserted by the caller and is NOT verified in this piece: "
    "agent 3 must check every identifier and quote before this result is reported."
)
_PREDICTION_WORDING = (
    "This verdict is a computational prediction about a structure, not a biological fact."
)


class Claim(BaseModel):
    """One structural claim from a paper, as numbers code can test (never free text the model interprets)."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=600)
    relation: Relation
    distance_a: float | None = Field(default=None, gt=0.0, le=1000.0)
    tolerance_a: float = Field(default=DEFAULT_TOLERANCE_A, ge=0.0, le=100.0)
    compares_wild_type_and_mutant: bool = False

    @model_validator(mode="after")
    def _distance_matches_relation(self) -> Claim:
        if self.relation in NUMERIC_RELATIONS and self.distance_a is None:
            raise ValueError(f"relation {self.relation} needs distance_a")
        if self.relation in CONTACT_RELATIONS and self.distance_a is not None:
            raise ValueError(f"relation {self.relation} takes no distance_a (the contact cutoff is used)")
        return self

    def quoted_statement(self) -> str:
        """The claim's own wording, cut to the project's 40-word quote limit."""
        words = self.statement.split()
        return " ".join(words[:MAX_STATEMENT_WORDS]) + (" ..." if len(words) > MAX_STATEMENT_WORDS else "")

    def describe(self, cutoff_a: float) -> str:
        """The claim as a testable sentence, e.g. "the distance is less than 8 A"."""
        if self.relation == "in_contact":
            return f"the two residues are in contact (closest heavy atoms within {cutoff_a:g} A)"
        if self.relation == "not_in_contact":
            return f"the two residues are not in contact (closest heavy atoms beyond {cutoff_a:g} A)"
        words = {
            "less_than": "less than",
            "at_most": "at most",
            "about": f"about (+/- {self.tolerance_a:g} A)",
            "at_least": "at least",
            "greater_than": "greater than",
        }[self.relation]
        return f"the distance is {words} {self.distance_a:g} A"


class ClaimEvaluation(BaseModel):
    """The verdict and everything it rests on. `verdict` is the first field, so a cut cannot hide it."""

    verdict: Verdict
    confidence: Literal["high", "moderate", "low"]
    wording: str
    reasons: list[str] = []
    claim: Claim | None = None
    claim_as_tested: str = ""
    structure_identifier: str = ""
    structure_kind: Literal["experimental", "predicted"] = "predicted"
    geometry_status: str = ""
    measurements_counted: int = 0
    measurements_total: int = 0
    measured_range_a: DistanceRange | None = None          # every copy and model measured
    measured_range_counted_a: DistanceRange | None = None  # only those that passed the confidence gate
    measurements: list[Measurement] = []
    structure_confidence: ConfidenceSummary | None = None
    independent_support: list[str] = []
    support_verified: bool = False
    warnings: list[str] = []
    evidence_tier: Literal["computational_prediction"] = "computational_prediction"
    structure_identity_tier: Literal["database"] = "database"


def _assert_no_overclaim(text: str) -> str:
    """Return the text, or raise if this code ever produced a banned word such as "proves" or "validated"."""
    match = OVERCLAIM_RE.search(text)
    if match is not None:
        raise AssertionError(f"wording rule broken: agent 6 may not say {match.group(0)!r}")
    return text


def check_support(items: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split claimed independent support into identifier-shaped items and complaints about the rest."""
    kept: list[str] = []
    problems: list[str] = []
    for item in list(items)[:MAX_SUPPORT_ITEMS]:
        text = (item or "").strip()
        if SUPPORT_RE.match(text):
            kept.append(text)
        else:
            problems.append(
                f"'{text[:60]}' is not a PMID, PMCID, DOI or chunk id, so it does not count as independent support"
            )
    return kept, problems


def satisfies(distance_a: float, claim: Claim, cutoff_a: float) -> bool:
    """Whether one measured distance satisfies the claim as written."""
    if claim.relation == "in_contact":
        return distance_a <= cutoff_a
    if claim.relation == "not_in_contact":
        return distance_a > cutoff_a
    stated = float(claim.distance_a or 0.0)
    if claim.relation == "less_than":
        return distance_a < stated
    if claim.relation == "at_most":
        return distance_a <= stated
    if claim.relation == "about":
        return abs(distance_a - stated) <= claim.tolerance_a
    if claim.relation == "at_least":
        return distance_a >= stated
    return distance_a > stated


def _confidence_level(
    report: GeometryReport,
    counted: Sequence[Measurement],
    thresholds: ConfidenceThresholds,
    verdict: Verdict,
) -> Literal["high", "moderate", "low"]:
    """How much weight this evidence can carry, from pLDDT, resolution and whether copies agree."""
    if verdict == "inconclusive":
        # An inconclusive verdict means the structure did not answer the question, however good the
        # model is. Labelling it "high" would read downstream as a strong result. The copies-disagree
        # branch reaches this function instead of _inconclusive(), so the rule is enforced here too.
        return "low"
    if not counted:
        return "low"
    if report.kind == "experimental":
        resolution = report.confidence.resolution_a if report.confidence else None
        if resolution is not None and resolution <= thresholds.high_resolution_a:
            return "high"
        return "moderate" if resolution is not None else "low"
    values = [
        value
        for measurement in counted
        for value in (measurement.confidence_a, measurement.confidence_b)
        if value is not None
    ]
    if not values:
        return "low"
    lowest = min(values)
    cross_chain = any(not measurement.same_chain for measurement in counted)
    if cross_chain:
        # Without ipTM there is no high-confidence cross-chain case at all (contract 14.2).
        iptm = report.confidence.iptm if report.confidence else None
        if iptm is None or iptm < thresholds.high_iptm:
            return "low"
    if lowest >= thresholds.high_plddt:
        return "high"
    return "moderate" if lowest >= thresholds.min_plddt else "low"


def _wording(
    verdict: Verdict, claim: Claim, report: GeometryReport, measured: DistanceRange | None, cutoff_a: float
) -> str:
    """One plain sentence stating the verdict, the range measured and the structure it came from."""
    where = f"{'AlphaFold DB model' if report.kind == 'predicted' else 'PDB entry'} {report.identifier}"
    if measured is None:
        measurement = "no distance could be measured"
    elif measured.min_a == measured.max_a:
        copies = "copy" if measured.n == 1 else "copies"
        measurement = f"the distance measured {measured.min_a:g} A in {measured.n} {copies}"
    else:
        measurement = (
            f"the distance measured {measured.min_a:g}-{measured.max_a:g} A across {measured.n} copies"
        )
    confidence = ""
    if report.confidence is not None and report.confidence.min_value is not None:
        label = "pLDDT" if report.confidence.metric == "plddt" else "B-factor"
        confidence = f" ({label} {report.confidence.min_value:g}-{report.confidence.max_value:g})"
    phrase = {
        "consistent_with": "is consistent with",
        "inconsistent_with": "is inconsistent with",
        "inconclusive": "is inconclusive about",
    }[verdict]
    sentence = (
        f"In {where}{confidence}, {measurement}; this {phrase} the claim that {claim.describe(cutoff_a)}."
    )
    if report.kind == "predicted":
        sentence = f"{sentence} {_PREDICTION_WORDING}"
    return _assert_no_overclaim(sentence)


def _inconclusive(
    claim: Claim,
    report: GeometryReport,
    reasons: Sequence[str],
    *,
    thresholds: ConfidenceThresholds,
    support: Sequence[str] = (),
    measurements: Sequence[Measurement] = (),
) -> ClaimEvaluation:
    """Build the inconclusive answer, with the reasons first and the measurements still shown."""
    shown = report.distance_range_counted or report.distance_range
    return ClaimEvaluation(
        verdict="inconclusive",
        confidence="low",
        wording=_wording("inconclusive", claim, report, shown, thresholds.contact_cutoff_a),
        reasons=list(reasons),
        claim=claim,
        claim_as_tested=claim.describe(thresholds.contact_cutoff_a),
        structure_identifier=report.identifier,
        structure_kind=report.kind,
        geometry_status=report.status,
        measurements_counted=0,
        measurements_total=len(report.measurements),
        measured_range_a=report.distance_range,
        measured_range_counted_a=report.distance_range_counted,
        measurements=list(measurements),
        structure_confidence=report.confidence,
        independent_support=list(support),
        warnings=list(report.warnings),
    )


def evaluate_claim(
    claim: Claim,
    report: GeometryReport,
    *,
    independent_support: Sequence[str] = (),
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
) -> ClaimEvaluation:
    """Decide, in code alone, whether a structure is consistent with, inconsistent with, or inconclusive about a claim."""
    cutoff = thresholds.contact_cutoff_a
    support, support_problems = check_support(independent_support)
    reasons: list[str] = list(report.reasons)

    if claim.compares_wild_type_and_mutant:
        reasons.insert(
            0,
            "this claim compares a wild-type structure with a mutant one; a predicted wild-type versus "
            "mutant difference is never evidence, and no tool here measures one",
        )
        return _inconclusive(claim, report, reasons, thresholds=thresholds, support=support)

    if report.status != "ok":
        reasons.insert(0, f"nothing could be measured: {report.status}")
        if report.stop:
            reasons.insert(0, report.message or "the numbering guard stopped this run")
        return _inconclusive(claim, report, reasons, thresholds=thresholds, support=support)

    if report.forces_inconclusive:
        reasons.insert(
            0,
            "an unobserved residue or a pLDDT below "
            f"{thresholds.very_low_plddt:g} is present, which forces an inconclusive verdict",
        )
        return _inconclusive(
            claim, report, reasons, thresholds=thresholds, support=support, measurements=report.measurements
        )

    counted = [measurement for measurement in report.measurements if measurement.counts]
    if not counted:
        reasons.insert(
            0,
            "no measurement passed the confidence gate, so this structure says nothing either way about "
            "the claim",
        )
        reasons.extend(
            f"{measurement.label_a}-{measurement.label_b} (model {measurement.model_num}): {why}"
            for measurement in report.measurements
            for why in measurement.excluded_because
        )
        return _inconclusive(
            claim, report, reasons, thresholds=thresholds, support=support, measurements=report.measurements
        )

    if report.kind == "predicted" and any(not measurement.same_chain for measurement in counted):
        if not support:
            reasons.insert(
                0,
                "this is a predicted complex, which is not evidence on its own: independent literature or "
                "experimental support for the interaction is required before any verdict",
            )
            reasons.extend(support_problems)
            return _inconclusive(
                claim, report, reasons, thresholds=thresholds, support=support, measurements=counted
            )
        reasons.append(_SUPPORT_NOTE)

    results = [satisfies(measurement.distance_a, claim, cutoff) for measurement in counted]
    measured = report.distance_range_counted
    if all(results):
        verdict: Verdict = "consistent_with"
    elif not any(results):
        verdict = "inconsistent_with"
    else:
        verdict = "inconclusive"
        reasons.insert(
            0,
            f"{sum(results)} of {len(results)} copies satisfy the claim and the rest do not, so the copies "
            "disagree and no verdict can be given",
        )
    reasons.extend(support_problems)
    evaluation = ClaimEvaluation(
        verdict=verdict,
        confidence=_confidence_level(report, counted, thresholds, verdict),
        wording=_wording(verdict, claim, report, measured, cutoff),
        reasons=reasons,
        claim=claim,
        claim_as_tested=claim.describe(cutoff),
        structure_identifier=report.identifier,
        structure_kind=report.kind,
        geometry_status=report.status,
        measurements_counted=len(counted),
        measurements_total=len(report.measurements),
        measured_range_a=report.distance_range,
        measured_range_counted_a=measured,
        measurements=list(report.measurements),
        structure_confidence=report.confidence,
        independent_support=support,
        support_verified=False,
        warnings=list(report.warnings),
    )
    logger.info(
        "claim verdict %s (%s confidence) on %s from %d/%d measurements",
        evaluation.verdict, evaluation.confidence, report.identifier,
        evaluation.measurements_counted, evaluation.measurements_total,
    )
    return evaluation
