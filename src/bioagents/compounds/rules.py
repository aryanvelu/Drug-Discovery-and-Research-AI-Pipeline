"""Property rule sets: Lipinski, Veber and CNS MPO (contract 16.2). Pure computation, no network.

**A rule here is a heuristic, not a prediction** (contract 16.0). Lipinski, Veber and CNS MPO are chemists'
rules of thumb with many known approved-drug exceptions, so this module reports the number, the rule's own
threshold and which criteria were met - never a conclusion about a compound. Nothing in it may say that a
molecule reaches the brain, is absorbed orally, works or is harmless, and `assert_no_overclaim` checks every
sentence this module builds, the way `bioagents.structure.verdict._assert_no_overclaim` does for agent 6, so
the wording rule cannot rot silently. `RuleResult` and `CNSProfile` also refuse to exist unless their note
carries the warning, which makes the caveat structural rather than a habit.

Breakpoints are the published ones, recorded in `research/03-chemistry-docking-safety.md`:

* Lipinski et al. 1997: MW <= 500, logP <= 5, donors <= 5, acceptors <= 10.
* Veber et al. 2002: rotatable bonds <= 10, polar surface area <= 140 A^2, donors + acceptors <= 12.
* CNS MPO (Wager et al. 2010): six equally weighted 0-1 desirability curves - ClogP, ClogD(7.4), MW, TPSA,
  HBD and most basic pKa - summing to at most 6.

Two honest gaps in CNS MPO, both reported in `flags` on every profile and never papered over:

* RDKit computes no pKa. Without one supplied by the caller, five components are computed and the score is
  out of 5.0. **No pKa is guessed or estimated** (contract 16.2).
* RDKit computes no logD(7.4) either. The Crippen logP is used for that component, which can only lower the
  score (logD at pH 7.4 is never above logP), never raise it.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bioagents.compounds.properties import Descriptors

logger = logging.getLogger(__name__)

# Agent 6's overclaim vocabulary (contract 12.7) plus the claims this piece must never make: brain
# penetration, oral absorption, similarity to a medicine, potency, selectivity, activity and harmlessness.
# "brain penetration" as a noun is deliberately allowed, because the required caveat has to say the words
# "not a prediction of brain penetration".
OVERCLAIM_RE: Final = re.compile(
    r"\b("
    r"prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*|demonstrat\w*"
    r"|penetrant|penetrates|penetrating|permeant"
    r"|bioavailab\w*|drug-?like\w*|druglike\w*"
    r"|efficac\w*|potent\b|potency|selectiv\w*"
    r"|non-?toxic|nontoxic|safe\b|harmless"
    r"|binds\b|is active|are active|is a hit|is potent"
    r")\b",
    re.IGNORECASE,
)

# Every RuleResult.note must say both of these; every CNSProfile.note must say the MPO pair.
REQUIRED_RULE_PHRASES: Final = ("heuristic", "approved-drug exception")
REQUIRED_CNS_PHRASES: Final = ("prioritisation aid", "not a prediction of brain penetration")

LIPINSKI_NOTE: Final = (
    "Lipinski's rule of five (Lipinski et al. 1997, Adv Drug Deliv Rev 23:3) is a heuristic for oral "
    "absorption with many known approved-drug exceptions, among them antibiotics, antifungals, peptides and "
    "natural products. What follows is a count of criteria met at the rule's own thresholds and nothing "
    "more: meeting all four says nothing about what a compound does in an animal, and failing one does not "
    "rule a compound out, as approved medicines that fail it show."
)
VEBER_NOTE: Final = (
    "Veber et al. 2002 (J Med Chem 45:2615) is a heuristic drawn from rat oral-exposure data, with known "
    "approved-drug exceptions. The paper's own form offers polar surface area at most 140 A^2 OR a total "
    "hydrogen-bond count of at most 12 as alternatives; all three numbers are reported separately here "
    "rather than merged into one answer."
)
CNS_MPO_NOTE: Final = (
    "CNS MPO (Wager et al. 2010, ACS Chem Neurosci 1:435) is a prioritisation aid, not a prediction of brain "
    "penetration. It is a heuristic with known approved-drug exceptions: in the authors' own check, 74% of "
    "119 marketed CNS medicines scored 4 or more, so about a quarter of them did not. The authors warn "
    "that it was tuned on one company's data and on commercial calculators, that it weights lipophilicity "
    "and pKa heavily, and that the per-property scores say more than the total does."
)

# Thresholds stay here as named constants rather than in Settings: they are published numbers that define
# which rule this is, not tunables (contract 16.8 adds no property thresholds to Settings).
LIPINSKI_LIMITS: Final[dict[str, float]] = {"mw": 500.0, "logp": 5.0, "hbd": 5.0, "hba": 10.0}
VEBER_LIMITS: Final[dict[str, float]] = {"rotb": 10.0, "tpsa": 140.0, "hbd_plus_hba": 12.0}

# CNS MPO desirability breakpoints (Wager et al. 2010; verified in research/03).
MPO_CLOGP: Final = (3.0, 5.0)        # 1.0 at or below 3, 0.0 at or above 5
MPO_CLOGD: Final = (2.0, 4.0)
MPO_MW: Final = (360.0, 500.0)
MPO_HBD: Final = (0.5, 3.5)
MPO_PKA: Final = (8.0, 10.0)
MPO_TPSA_HUMP: Final = (20.0, 40.0, 90.0, 120.0)  # 0 at/below 20, 1 from 40 to 90, 0 at/above 120
MPO_COMPONENTS_TOTAL: Final = 6
PKA_RANGE: Final = (-5.0, 20.0)  # a measured aqueous pKa outside this is a typing mistake, not a molecule

CLOGD_PROXY_FLAG: Final = (
    "the ClogD(7.4) component uses the Crippen logP, because RDKit computes no logD; logD at pH 7.4 is never "
    "above logP, so this component can only understate the score, never overstate it"
)
MISSING_PKA_FLAG: Final = (
    "no measured most-basic pKa was supplied, so that component was not computed and mpo_score is out of "
    "5.0 rather than 6.0; no pKa has been guessed or estimated"
)


def assert_no_overclaim(text: str) -> str:
    """Return the text, or raise if this code ever produced a banned word such as "validated" or "potent"."""
    match = OVERCLAIM_RE.search(text)
    if match is not None:
        raise AssertionError(f"wording rule broken: a property rule may not say {match.group(0)!r}")
    return text


def _check_note(note: str, required: tuple[str, ...]) -> str:
    """A note that passes the wording check and carries every phrase the contract requires of it."""
    assert_no_overclaim(note)
    lowered = note.lower()
    missing = [phrase for phrase in required if phrase not in lowered]
    if missing:
        raise ValueError(f"note must state: {', '.join(missing)}")
    return note


class RuleResult(BaseModel):
    """How many of one rule set's criteria a molecule meets, with the rule's own thresholds and its caveat."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    criteria: list[str] = Field(default_factory=list)
    passes: int = 0
    total: int = 0
    failures: list[str] = Field(default_factory=list)
    note: str

    @field_validator("note")
    @classmethod
    def _note_carries_the_caveat(cls, value: str) -> str:
        """A RuleResult cannot exist without saying it is a heuristic with approved-drug exceptions."""
        return _check_note(value, REQUIRED_RULE_PHRASES)

    @field_validator("criteria", "failures")
    @classmethod
    def _wording(cls, value: list[str]) -> list[str]:
        for text in value:
            assert_no_overclaim(text)
        return value


class CNSProfile(BaseModel):
    """A CNS MPO profile: the per-property desirability scores, the total, and what is missing from it."""

    model_config = ConfigDict(extra="forbid")

    inchikey: str
    mpo_score: float
    components: dict[str, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    note: str

    @field_validator("note")
    @classmethod
    def _note_carries_the_caveat(cls, value: str) -> str:
        """A CNSProfile cannot exist without calling MPO a prioritisation aid, not a prediction."""
        return _check_note(value, REQUIRED_CNS_PHRASES)

    @field_validator("flags")
    @classmethod
    def _wording(cls, value: list[str]) -> list[str]:
        for text in value:
            assert_no_overclaim(text)
        return value


def _number(value: float) -> str:
    """A descriptor formatted for a criterion line: 180.16, 1.31, 5 (no trailing noise)."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def _rule_result(rule: str, note: str, criteria: list[tuple[str, float, float]]) -> RuleResult:
    """One rule set applied: every criterion is "value at most limit", so the count is plain arithmetic."""
    lines: list[str] = []
    failures: list[str] = []
    met = 0
    for label, value, limit in criteria:
        ok = value <= limit
        met += int(ok)
        lines.append(f"{label} {_number(value)} <= {_number(limit)}: {'met' if ok else 'not met'}")
        if not ok:
            failures.append(f"{label} {_number(value)} is above the rule's threshold of {_number(limit)}")
    return RuleResult(
        rule=rule, criteria=lines, passes=met, total=len(criteria), failures=failures, note=note
    )


def lipinski(d: Descriptors) -> RuleResult:
    """Count how many of Lipinski's four criteria a molecule meets (a heuristic, not a prediction)."""
    return _rule_result(
        "Lipinski rule of five (Lipinski et al. 1997)",
        LIPINSKI_NOTE,
        [
            ("molecular weight (g/mol)", d.mw, LIPINSKI_LIMITS["mw"]),
            ("Crippen logP", d.logp, LIPINSKI_LIMITS["logp"]),
            ("hydrogen-bond donors (N-H + O-H)", float(d.hbd), LIPINSKI_LIMITS["hbd"]),
            ("hydrogen-bond acceptors (N + O)", float(d.hba), LIPINSKI_LIMITS["hba"]),
        ],
    )


def veber(d: Descriptors) -> RuleResult:
    """Count how many of Veber's three criteria a molecule meets (a heuristic, not a prediction)."""
    return _rule_result(
        "Veber criteria (Veber et al. 2002)",
        VEBER_NOTE,
        [
            ("rotatable bonds", float(d.rotb), VEBER_LIMITS["rotb"]),
            ("topological polar surface area (A^2)", d.tpsa, VEBER_LIMITS["tpsa"]),
            ("hydrogen-bond donors + acceptors", float(d.hbd + d.hba), VEBER_LIMITS["hbd_plus_hba"]),
        ],
    )


def describe_rule(result: RuleResult) -> str:
    """The sentence a caller may repeat: "satisfies 4 of 4 criteria of ...", and nothing stronger."""
    return assert_no_overclaim(
        f"Satisfies {result.passes} of {result.total} criteria of the {result.rule} at the rule's own "
        "thresholds. This is a count of criteria, not a conclusion about the compound."
    )


def _descending(value: float, best: float, worst: float) -> float:
    """A CNS MPO monotonic curve: 1.0 at or below `best`, 0.0 at or above `worst`, linear between."""
    if value <= best:
        return 1.0
    if value >= worst:
        return 0.0
    return (worst - value) / (worst - best)


def _hump(value: float, breaks: tuple[float, float, float, float]) -> float:
    """The CNS MPO TPSA curve: 0 outside `breaks`, 1.0 between the middle two, linear on each shoulder."""
    zero_low, one_low, one_high, zero_high = breaks
    if value <= zero_low or value >= zero_high:
        return 0.0
    if one_low <= value <= one_high:
        return 1.0
    if value < one_low:
        return (value - zero_low) / (one_low - zero_low)
    return (zero_high - value) / (zero_high - one_high)


def _check_pka(pka_basic: float | None) -> float | None:
    """A supplied pKa must be a real number in an aqueous range; anything else is refused, never ignored."""
    if pka_basic is None:
        return None
    value = float(pka_basic)
    if not math.isfinite(value):
        raise ValueError("pka_basic must be a finite number")
    low, high = PKA_RANGE
    if not low <= value <= high:
        raise ValueError(f"pka_basic {value:g} is outside the plausible range {low:g} to {high:g}")
    return value


def cns_mpo(d: Descriptors, *, pka_basic: float | None = None) -> CNSProfile:
    """Score the CNS MPO desirability components; without a measured pKa the score is out of 5.0, not 6.0."""
    pka = _check_pka(pka_basic)
    components = {
        "clogp": _descending(d.logp, *MPO_CLOGP),
        "clogd": _descending(d.logp, *MPO_CLOGD),  # logP stands in for logD(7.4); see CLOGD_PROXY_FLAG
        "mw": _descending(d.mw, *MPO_MW),
        "tpsa": _hump(d.tpsa, MPO_TPSA_HUMP),
        "hbd": _descending(float(d.hbd), *MPO_HBD),
    }
    flags = [CLOGD_PROXY_FLAG]
    if pka is None:
        flags.append(MISSING_PKA_FLAG)
    else:
        components["pka_most_basic"] = _descending(pka, *MPO_PKA)
    rounded = {name: round(score, 3) for name, score in components.items()}
    profile = CNSProfile(
        inchikey=d.inchikey,
        mpo_score=round(sum(components.values()), 2),
        components=rounded,
        flags=flags,
        note=CNS_MPO_NOTE,
    )
    logger.info(
        "CNS MPO %.2f of %.1f for %s (%d of %d components)",
        profile.mpo_score, max_mpo_score(profile), profile.inchikey,
        len(profile.components), MPO_COMPONENTS_TOTAL,
    )
    return profile


def max_mpo_score(profile: CNSProfile) -> float:
    """The highest score this profile could have reached: one point per component actually computed."""
    return float(len(profile.components))


def describe_cns(profile: CNSProfile) -> str:
    """The sentence a caller may repeat about an MPO score, with its denominator and its caveat attached."""
    return assert_no_overclaim(
        f"CNS MPO desirability sums to {profile.mpo_score:.2f} out of a possible "
        f"{max_mpo_score(profile):.1f}, from {len(profile.components)} of {MPO_COMPONENTS_TOTAL} components. "
        "The score orders compounds for a chemist to look at; it is not a statement about brain exposure."
    )
