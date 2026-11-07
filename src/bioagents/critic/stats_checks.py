"""Re-computation checks on reported statistics (contract 19.2): p from a test statistic, GRIM, p adjustment.

Every result is evidence tier `computational_prediction`. A mismatch is reported as a **possible
inconsistency** -- a typo, a one-sided test, a corrected df or rounding can all cause one -- and never as
misconduct or error on anyone's part.

Library facts checked by calling them (scipy 1.18.1, statsmodels 0.15.0, 2026-11-07):
`statsmodels.stats.multitest.multipletests(pvals, alpha=0.05, method='hs', ...)` accepts exactly the method
names in `ADJUST_METHODS`; an unlisted name such as 'bh' raises `ValueError('method not recognized')`.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel
from scipy import stats
from statsmodels.stats.multitest import multipletests

PREDICTION_TIER = "computational_prediction"
TOOL_VERSION = "bioagents.critic.stats/0.1"
POSSIBLE = "possible inconsistency"
CONSISTENT = "consistent"
NOT_CHECKED = "not checked"
NOT_INFORMATIVE = "not informative"
NOT_MISCONDUCT_NOTE = (
    "A mismatch is a possible inconsistency only: a typo, a one-sided test, a corrected df, a different "
    "test or rounding can cause it. It says nothing about anyone's intent."
)

TestName = Literal["t", "F", "chi2", "z"]
Verdict = Literal["consistent", "possible inconsistency", "not checked", "not informative"]
Comparator = Literal["=", "<", ">", "<=", ">="]

ADJUST_METHODS: tuple[str, ...] = (
    "bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel",
    "fdr_bh", "fdr_by", "fdr_tsbh", "fdr_tsbky",
)
AdjustMethod = Literal[
    "bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel",
    "fdr_bh", "fdr_by", "fdr_tsbh", "fdr_tsbky",
]
MAX_PVALUES = 10_000
_TOLERANCE = 1e-12  # floating-point slack at an interval edge

_P_RE = re.compile(
    r"""^\s*(?:p\s*)?(?P<cmp><=|>=|≤|≥|=|<|>)?\s*
        (?P<mant>\d*\.?\d+)
        (?:\s*(?:e|[x×*]\s*10\s*\^?)\s*(?P<exp>[-−+]?\s*\d+))?\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


class ReportedP(BaseModel):
    """A reported p-value as written: comparator, value and the interval its printed precision allows."""

    text: str
    comparator: Comparator
    value: float
    low: float
    high: float


class PRecomputation(BaseModel):
    """A p-value recomputed from a test statistic, and how it compares with the reported one."""

    verdict: Verdict
    message: str
    test: TestName
    statistic: float
    df1: float | None
    df2: float | None
    two_sided: bool
    tail: str
    p_value: float
    p_low: float
    p_high: float
    reported: ReportedP | None = None
    notes: list[str]
    evidence_tier: str = PREDICTION_TIER
    tool_version: str = TOOL_VERSION


class GrimResult(BaseModel):
    """Whether a reported mean of integer data is arithmetically possible for its n (GRIM)."""

    verdict: Verdict
    message: str
    mean: float
    n: int
    items: int
    decimals: int
    nearest_possible_means: list[float]
    notes: list[str]
    evidence_tier: str = PREDICTION_TIER
    tool_version: str = TOOL_VERSION


class AdjustedPValues(BaseModel):
    """p-values adjusted for multiple comparisons by statsmodels `multipletests`."""

    method: AdjustMethod
    alpha: float
    p_values: list[float]
    adjusted: list[float]
    reject: list[bool]
    n_rejected: int
    notes: list[str]
    evidence_tier: str = PREDICTION_TIER
    tool_version: str = TOOL_VERSION


# ------------------------------------------------------------------------------- recompute_p


def parse_reported_p(text: str) -> ReportedP:
    """Parse 'p = 0.03', '< .001', '3.2e-4' or '3.2 x 10^-4' with the interval its precision allows."""
    if not isinstance(text, str):
        raise ValueError("reported p must be text, e.g. '0.030' or '< 0.001'")
    match = _P_RE.match(text.replace(",", "."))
    if match is None:
        raise ValueError(f"cannot read a p-value from {text[:40]!r}")
    cmp_raw = match.group("cmp") or "="
    comparator: Comparator = {"≤": "<=", "≥": ">="}.get(cmp_raw, cmp_raw)  # type: ignore[assignment]
    mantissa = match.group("mant")
    exponent = int(re.sub(r"\s", "", (match.group("exp") or "0").replace("−", "-")))
    decimals = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
    scale = 10.0**exponent
    value = float(mantissa) * scale
    half_step = 0.5 * 10.0 ** (-decimals) * scale
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"a p-value must lie in [0, 1], read {value}")
    low, high = (max(0.0, value - half_step), min(1.0, value + half_step)) if comparator == "=" else (value, value)
    return ReportedP(text=text.strip()[:40], comparator=comparator, value=value, low=low, high=high)


def _p_from(test: TestName, statistic: float, df1: float | None, df2: float | None, two_sided: bool) -> float:
    """The p-value for one statistic value; F and chi2 always use the upper tail."""
    if test == "t":
        tail = stats.t.sf(abs(statistic), df1)
        return float(min(1.0, 2.0 * tail if two_sided else tail))
    if test == "z":
        tail = stats.norm.sf(abs(statistic))
        return float(min(1.0, 2.0 * tail if two_sided else tail))
    if test == "F":
        return float(stats.f.sf(statistic, df1, df2))
    return float(stats.chi2.sf(statistic, df1))


def _validate_test(test: str, statistic: float, df1: float | None, df2: float | None) -> None:
    """Raise ValueError on a statistic or df the named test cannot have."""
    if test not in ("t", "F", "chi2", "z"):
        raise ValueError("test must be one of t, F, chi2, z")
    for name, value in (("statistic", statistic), ("df1", df1), ("df2", df2)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError(f"{name} must be a finite number")
    if test in ("F", "chi2") and statistic < 0:
        raise ValueError(f"a {test} statistic cannot be negative")
    if test in ("t", "F", "chi2") and (df1 is None or df1 <= 0):
        raise ValueError(f"a {test} test needs df1 > 0")
    if test == "F" and (df2 is None or df2 <= 0):
        raise ValueError("an F test needs df2 > 0")
    if test != "F" and df2 is not None:
        raise ValueError("df2 applies to the F test only")
    if test == "z" and df1 is not None:
        raise ValueError("a z test has no degrees of freedom")


def _statistic_bounds(test: TestName, statistic: float, decimals: int | None) -> tuple[float, float]:
    """The statistic interval its printed precision allows (statcheck's approach), clamped at 0 for F/chi2."""
    if decimals is None:
        return statistic, statistic
    half = 0.5 * 10.0 ** (-decimals)
    low, high = statistic - half, statistic + half
    if test in ("F", "chi2"):
        low = max(0.0, low)
    return low, high


def _p_interval(
    test: TestName, bounds: tuple[float, float], df1: float | None, df2: float | None, two_sided: bool
) -> tuple[float, float]:
    """Smallest and largest p over the statistic interval (p is monotone in |statistic|)."""
    low, high = bounds
    if test in ("t", "z") and low < 0 < high:
        values = [_p_from(test, 0.0, df1, df2, two_sided), _p_from(test, low, df1, df2, two_sided),
                  _p_from(test, high, df1, df2, two_sided)]
    else:
        values = [_p_from(test, low, df1, df2, two_sided), _p_from(test, high, df1, df2, two_sided)]
    return min(values), max(values)


def _consistent(reported: ReportedP, p_low: float, p_high: float) -> bool:
    """Whether any p in [p_low, p_high] is compatible with the reported value at its precision."""
    if reported.comparator == "=":
        return p_high >= reported.low - _TOLERANCE and p_low <= reported.high + _TOLERANCE
    if reported.comparator in ("<", "<="):
        return p_low <= reported.value + _TOLERANCE
    return p_high >= reported.value - _TOLERANCE


def recompute_p(
    test: TestName,
    statistic: float,
    df1: float | None,
    df2: float | None = None,
    two_sided: bool = True,
    *,
    reported_p: str | None = None,
    statistic_decimals: int | None = None,
) -> PRecomputation:
    """Recompute p for a t, F, chi2 or z statistic and compare it with a reported p at its printed precision.

    `statistic_decimals` is how many decimals the statistic was printed with ("t = 2.20" -> 2); the check
    then allows every statistic that rounds to the printed one. `reported_p` is the p as written, so its
    precision and comparator are known ("0.030", "< .001").
    """
    _validate_test(test, statistic, df1, df2)
    if statistic_decimals is not None and (isinstance(statistic_decimals, bool) or not 0 <= statistic_decimals <= 8):
        raise ValueError("statistic_decimals must be between 0 and 8")
    notes: list[str] = []
    if test in ("F", "chi2"):
        tail = "upper"
        if not two_sided:
            notes.append(f"{test} p-values use the upper tail; two_sided does not change them.")
    else:
        tail = "two-sided" if two_sided else "one-sided (upper tail of |statistic|)"
    p_value = _p_from(test, statistic, df1, df2, two_sided)
    p_low, p_high = _p_interval(test, _statistic_bounds(test, statistic, statistic_decimals), df1, df2, two_sided)
    if statistic_decimals is None:
        notes.append("statistic_decimals not given: the statistic's own rounding was not allowed for.")
    reported = parse_reported_p(reported_p) if reported_p is not None and reported_p.strip() else None
    if reported is None:
        verdict: Verdict = NOT_CHECKED
        message = f"Recomputed p = {p_value:.4g} ({tail}); no reported p was given, so nothing was compared."
    elif _consistent(reported, p_low, p_high):
        verdict = CONSISTENT
        message = (
            f"Reported p {reported.comparator} {reported.text.lstrip('pP=<>≤≥ ')} is consistent with the "
            f"recomputed p = {p_value:.4g} (range {p_low:.4g} to {p_high:.4g} over the statistic's rounding)."
        )
    else:
        verdict = POSSIBLE
        message = (
            f"Possible inconsistency: reported p {reported.comparator} {reported.text.lstrip('pP=<>≤≥ ')} but "
            f"recomputed p = {p_value:.4g} ({tail}, range {p_low:.4g} to {p_high:.4g} over the statistic's "
            "rounding). " + NOT_MISCONDUCT_NOTE
        )
        if test in ("t", "z") and two_sided:
            one_low, one_high = _p_interval(
                test, _statistic_bounds(test, statistic, statistic_decimals), df1, df2, False
            )
            if _consistent(reported, one_low, one_high):
                notes.append("The reported p matches a one-sided test of the same statistic.")
    return PRecomputation(
        verdict=verdict, message=message, test=test, statistic=float(statistic),
        df1=None if df1 is None else float(df1), df2=None if df2 is None else float(df2),
        two_sided=two_sided, tail=tail, p_value=p_value, p_low=p_low, p_high=p_high,
        reported=reported, notes=notes,
    )


# ------------------------------------------------------------------------------- GRIM


def _round(value: Decimal, decimals: int, mode: str) -> Decimal:
    """Round a Decimal to `decimals` places with the given rounding mode."""
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=mode)


def grim_check(mean: float, n: int, decimals: int, *, items: int = 1) -> GrimResult:
    """GRIM: can a mean of `n` integer responses (x `items` per person) round to the reported mean?

    Both half-up and half-even rounding are accepted, so a mean is flagged only when no integer total
    gives it under either convention. With n * items >= 10**decimals every mean is possible, and the check
    says it is not informative instead of passing it.
    """
    if isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean):
        raise ValueError("mean must be a finite number")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 1_000_000:
        raise ValueError("n must be an integer between 1 and 1,000,000")
    if isinstance(items, bool) or not isinstance(items, int) or not 1 <= items <= 1_000:
        raise ValueError("items must be an integer between 1 and 1,000")
    if isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 6:
        raise ValueError("decimals must be an integer between 0 and 6")
    total_n = n * items
    reported = _round(Decimal(repr(float(mean))), decimals, ROUND_HALF_EVEN)
    notes = ["GRIM applies only to means of integer-valued data (counts, Likert items)."]
    if total_n >= 10**decimals:
        return GrimResult(
            verdict=NOT_INFORMATIVE,
            message=(f"Not informative: with n x items = {total_n} and {decimals} decimals every mean is "
                     "arithmetically possible."),
            mean=float(mean), n=n, items=items, decimals=decimals, nearest_possible_means=[], notes=notes,
        )
    centre = math.floor(float(mean) * total_n)
    possible: list[Decimal] = []
    for total in range(centre - 2, centre + 4):
        exact = Decimal(total) / Decimal(total_n)
        for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN):
            rounded = _round(exact, decimals, mode)
            if rounded not in possible:
                possible.append(rounded)
    possible.sort()
    nearest = sorted(possible, key=lambda value: abs(value - reported))[:2]
    if reported in possible:
        verdict: Verdict = CONSISTENT
        message = f"Consistent: a mean of {reported} is possible for {total_n} integer responses."
    else:
        verdict = POSSIBLE
        message = (
            f"Possible inconsistency: a mean of {reported} cannot arise from {total_n} integer responses "
            f"(nearest possible: {', '.join(str(v) for v in sorted(nearest))}). " + NOT_MISCONDUCT_NOTE
        )
    return GrimResult(
        verdict=verdict, message=message, mean=float(mean), n=n, items=items, decimals=decimals,
        nearest_possible_means=[float(v) for v in sorted(nearest)], notes=notes,
    )


# ------------------------------------------------------------------------------- multiple comparisons


def adjust_pvalues(pvals: Sequence[float], method: AdjustMethod, *, alpha: float = 0.05) -> AdjustedPValues:
    """Adjust p-values for multiple comparisons with statsmodels `multipletests` (method names as listed)."""
    if method not in ADJUST_METHODS:
        raise ValueError(f"method must be one of {', '.join(ADJUST_METHODS)}")
    if isinstance(pvals, (str, bytes)) or not 1 <= len(pvals) <= MAX_PVALUES:
        raise ValueError(f"pvals must hold between 1 and {MAX_PVALUES} values")
    values: list[float] = []
    for value in pvals:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ValueError("every p-value must be a number in [0, 1]")
        values.append(float(value))
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    reject, adjusted, _, _ = multipletests(values, alpha=alpha, method=method)
    flags = [bool(flag) for flag in reject]
    return AdjustedPValues(
        method=method, alpha=float(alpha), p_values=values, adjusted=[float(v) for v in adjusted],
        reject=flags, n_rejected=sum(flags),
        notes=[f"Adjusted with statsmodels multipletests(method={method!r}, alpha={alpha})."],
    )
