"""Classical power and sample-size calculations over statsmodels (contract 19.1, piece 9.1).

Exactly one of effect size, biological n, alpha and power is left as None and solved for; the other three
are given. A solved n is always rounded **up**. A solve that fails, or that returns a value which does not
reproduce the target when put back into the power function, raises `PowerSolveError`: no number is ever
returned from a failed solve.

Biological and technical replicates are kept apart. Power uses `n_biological` only (independent donors,
animals, differentiations); technical replicates are averaged inside each biological unit and add nothing
to n. Every result carries a sensitivity table at 0.5x, 0.75x, 1x and 1.25x the effect size, because a
planned effect size is the least certain input. Every output is a `computational_prediction`.
"""
from __future__ import annotations

import logging
import math
import warnings
from typing import Any, Literal

import statsmodels
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import brentq
from scipy.stats import nct
from scipy.stats import t as student_t
from statsmodels.stats.power import (
    FTestAnovaPower,
    GofChisquarePower,
    NormalIndPower,
    TTestIndPower,
    TTestPower,
)

logger = logging.getLogger(__name__)

COMPUTATIONAL_TIER = "computational_prediction"
PowerTest = Literal["t_two_sample", "t_paired", "z_two_sample", "anova_oneway", "chi2_gof"]
# One-sided means "larger": effect_size > 0 is the effect in the hypothesised direction.
Alternative = Literal["two-sided", "larger"]
SolvedFor = Literal["effect_size", "n_biological", "alpha", "power"]

ALPHA_MAX = 0.2
POWER_MIN = 0.5
POWER_MAX = 0.99
EFFECT_SIZE_MAX = 10.0  # a standardised effect above this is a data-entry slip, not a plan
N_BIOLOGICAL_MAX = 1_000_000
N_TECHNICAL_MAX = 50
RATIO_MAX = 10.0
K_GROUPS_MAX = 50
SENSITIVITY_MULTIPLIERS: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25)
# A solved value must reproduce the target power to within this when put back into the power function.
_BACK_CHECK_TOLERANCE = 1e-6

_TWO_SAMPLE: frozenset[str] = frozenset({"t_two_sample", "z_two_sample"})
_T_TESTS: frozenset[str] = frozenset({"t_two_sample", "t_paired"})
_ONE_TAILED_OK: frozenset[str] = frozenset({"t_two_sample", "t_paired", "z_two_sample"})
_MIN_N: dict[str, int] = {
    "t_two_sample": 2,
    "t_paired": 2,
    "z_two_sample": 2,
    "anova_oneway": 2,
    "chi2_gof": 2,
}
STATSMODELS_CLASS: dict[str, str] = {
    "t_two_sample": "TTestIndPower",
    "t_paired": "TTestPower",
    "z_two_sample": "NormalIndPower",
    "anova_oneway": "FTestAnovaPower",
    "chi2_gof": "GofChisquarePower",
}
EFFECT_SIZE_METRIC: dict[str, str] = {
    "t_two_sample": "Cohen's d (difference in means over the pooled SD)",
    "t_paired": "Cohen's d_z (mean paired difference over the SD of the differences)",
    "z_two_sample": "Cohen's d, or Cohen's h for two proportions",
    "anova_oneway": "Cohen's f (SD of the group means over the within-group SD)",
    "chi2_gof": "Cohen's w",
}
N_MEANING: dict[str, str] = {
    "t_two_sample": "biological units in group 1; group 2 has ceil(ratio x n)",
    "t_paired": "biological units (pairs), each measured under both conditions",
    "z_two_sample": "biological units in group 1; group 2 has ceil(ratio x n)",
    "anova_oneway": "biological units per group (equal groups); total is n x k_groups",
    "chi2_gof": "biological units in total, spread over k_groups categories",
}
TECHNICAL_NOTE = (
    "Power uses n_biological only. Technical replicates (wells, repeat injections, repeat reads of one "
    "sample) are averaged within each biological unit before testing and do not add to n."
)
SENSITIVITY_NOTE = (
    "Sensitivity table: the same calculation at 0.5x, 0.75x, 1x and 1.25x the effect size. Published effect "
    "sizes tend to be inflated, so the smaller rows are the realistic ones to plan against."
)


class PowerSolveError(ValueError):
    """A power or sample-size solve failed or gave a non-finite or inconsistent value; nothing is returned."""


class PowerRequest(BaseModel):
    """One power calculation: exactly one of effect_size / n_biological / alpha / power is None."""

    model_config = ConfigDict(extra="forbid", strict=True)

    test: PowerTest
    effect_size: float | None = Field(gt=0, le=EFFECT_SIZE_MAX)
    n_biological: int | None = Field(ge=2, le=N_BIOLOGICAL_MAX)
    alpha: float | None = Field(gt=0, le=ALPHA_MAX)
    power: float | None = Field(ge=POWER_MIN, le=POWER_MAX)
    ratio: float = Field(default=1.0, gt=0, le=RATIO_MAX)
    alternative: Alternative = "two-sided"
    n_technical: int = Field(default=1, ge=1, le=N_TECHNICAL_MAX)
    k_groups: int = Field(default=2, ge=2, le=K_GROUPS_MAX)

    @model_validator(mode="after")
    def _check_combination(self) -> PowerRequest:
        missing = [name for name in ("effect_size", "n_biological", "alpha", "power") if getattr(self, name) is None]
        if len(missing) != 1:
            raise ValueError(
                "exactly one of effect_size, n_biological, alpha, power must be None (the one to solve for); "
                f"got {len(missing)} None: {', '.join(missing) or 'none'}"
            )
        for name in ("effect_size", "alpha", "power"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not math.isfinite(self.ratio):
            raise ValueError("ratio must be a finite number")
        if self.test not in _TWO_SAMPLE and self.ratio != 1.0:
            raise ValueError(f"ratio applies only to two-sample tests; send 1.0 for {self.test}")
        if self.test not in _ONE_TAILED_OK and self.alternative != "two-sided":
            raise ValueError(f"{self.test} has no one-sided form; send alternative='two-sided'")
        if self.test not in ("anova_oneway", "chi2_gof") and self.k_groups != 2:
            raise ValueError(f"k_groups applies only to anova_oneway and chi2_gof; send 2 for {self.test}")
        return self

    @property
    def solved_for(self) -> SolvedFor:
        """The one quantity left as None."""
        for name in ("effect_size", "n_biological", "alpha", "power"):
            if getattr(self, name) is None:
                return name  # type: ignore[return-value]
        raise AssertionError("unreachable: the validator requires exactly one None")


class SensitivityRow(BaseModel):
    """One row of the sensitivity table: the calculation repeated at a multiple of the effect size."""

    multiplier: float
    effect_size: float
    n_biological_required: int | None  # at the base alpha and power, rounded up
    power_at_n_biological: float | None  # at the base alpha and the result's n
    failure: str | None = None  # why a cell is None; a failed cell is never filled with a guess


class PowerResult(BaseModel):
    """A solved power calculation with its sensitivity table and its limits stated."""

    status: Literal["ok"] = "ok"
    test: PowerTest
    solved_for: SolvedFor
    statsmodels_class: str
    effect_size_metric: str
    effect_size: float
    alpha: float
    power: float  # target power, or the solved power when n was given
    alternative: Alternative
    ratio: float
    k_groups: int
    n_biological: int  # rounded up when solved; the n every count below uses
    n_biological_unrounded: float | None  # the raw solved n, before rounding up
    n_biological_floor_applied: bool  # the solve gave less than the minimum of 2, so 2 is used
    n_meaning: str
    n_biological_group2: int | None
    n_biological_total: int
    n_technical: int
    measurements_total: int  # n_biological_total x n_technical: wells or assays to budget, not n
    achieved_power: float  # power at the rounded n (>= target when n was solved)
    sensitivity: list[SensitivityRow]
    notes: list[str]
    evidence_tier: Literal["computational_prediction"] = COMPUTATIONAL_TIER
    method: str


# ----------------------------------------------------------------------------- statsmodels calls


def _engine(test: str) -> Any:
    """The statsmodels power class for one test."""
    return {
        "t_two_sample": TTestIndPower,
        "t_paired": TTestPower,
        "z_two_sample": NormalIndPower,
        "anova_oneway": FTestAnovaPower,
        "chi2_gof": GofChisquarePower,
    }[test]()


def _nobs_from_n(test: str, n: float | None, k_groups: int) -> float | None:
    """statsmodels' nobs argument from our n (ANOVA's nobs is the total over all groups)."""
    if n is None:
        return None
    return n * k_groups if test == "anova_oneway" else n


def _n_from_nobs(test: str, nobs: float, k_groups: int) -> float:
    """Our n from statsmodels' solved nobs."""
    return nobs / k_groups if test == "anova_oneway" else nobs


def _kwargs(
    test: str, *, effect_size: float | None, n: float | None, alpha: float | None, power: float | None,
    ratio: float, alternative: str, k_groups: int,
) -> dict[str, Any]:
    """Keyword arguments for one statsmodels solve_power / power call."""
    nobs = _nobs_from_n(test, n, k_groups)
    kwargs: dict[str, Any] = {"effect_size": effect_size, "alpha": alpha, "power": power}
    if test in _TWO_SAMPLE:
        kwargs.update(nobs1=nobs, ratio=ratio, alternative=alternative)
    elif test == "t_paired":
        kwargs.update(nobs=nobs, alternative=alternative)
    elif test == "anova_oneway":
        kwargs.update(nobs=nobs, k_groups=k_groups)
    else:
        kwargs.update(nobs=nobs, n_bins=k_groups)
    return kwargs


def _finite_scalar(value: Any, what: str) -> float:
    """A statsmodels return value as a finite float, or PowerSolveError."""
    try:
        number = float(value.item() if hasattr(value, "item") else value)
    except (TypeError, ValueError) as exc:
        raise PowerSolveError(f"the {what} solve returned no usable number ({type(value).__name__})") from exc
    if not math.isfinite(number):
        raise PowerSolveError(f"the {what} solve returned a non-finite value ({number})")
    return number


def power_at(
    test: str, effect_size: float, n: float, alpha: float, *, ratio: float = 1.0,
    alternative: str = "two-sided", k_groups: int = 2,
) -> float:
    """Power of one test at a given effect size, n and alpha (statsmodels `power`)."""
    kwargs = _kwargs(test, effect_size=effect_size, n=n, alpha=alpha, power=None, ratio=ratio,
                     alternative=alternative, k_groups=k_groups)
    kwargs.pop("power")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = _engine(test).power(**kwargs)
    except Exception as exc:  # statsmodels raises several types on bad numerics
        raise PowerSolveError(f"the power calculation failed ({type(exc).__name__}: {exc})") from exc
    if _is_nan(value) and test in _T_TESTS:
        value = _t_power_scipy(test, effect_size, n, alpha, ratio, alternative)
    return _finite_scalar(value, "power")


def _is_nan(value: Any) -> bool:
    """True when statsmodels handed back NaN (it does so for t tests at extreme tails)."""
    try:
        return math.isnan(float(value.item() if hasattr(value, "item") else value))
    except (TypeError, ValueError):
        return False


def _t_power_scipy(test: str, effect_size: float, n: float, alpha: float, ratio: float, alternative: str) -> float:
    """t-test power from scipy's survival function, used only when statsmodels returns NaN.

    statsmodels computes tails as 1 - nct.cdf(c, df, nc) and nct.cdf(-c, df, nc), which scipy returns as NaN
    at extreme tails (power near 1, e.g. d = 2 at n = 38 per group two-sided). The same tails are
    nct.sf(c, df, nc) and nct.sf(c, df, -nc), which scipy computes. df and nc are statsmodels' own
    definitions; on the range where statsmodels answers, the two agree to rounding.
    """
    if test == "t_two_sample":
        n2 = n * ratio
        df = n + n2 - 2
        nc = effect_size * math.sqrt(1 / (1 / n + 1 / n2))
    else:
        df = n - 1
        nc = effect_size * math.sqrt(n)
    logger.info("statsmodels returned NaN for a t-test power (d=%s, n=%s, alpha=%s); using scipy nct.sf",
                effect_size, n, alpha)
    if alternative == "two-sided":
        crit = float(student_t.isf(alpha / 2, df))
        return float(nct.sf(crit, df, nc) + nct.sf(crit, df, -nc))
    return float(nct.sf(float(student_t.isf(alpha, df)), df, nc))


def _solve(
    test: str, *, effect_size: float | None, n: float | None, alpha: float | None, power: float | None,
    ratio: float, alternative: str, k_groups: int,
) -> float:
    """Solve for the one None argument and back-check it; raises PowerSolveError on any doubt.

    statsmodels' `solve_power` is tried first. If it fails or its answer does not reproduce the target power,
    the same statsmodels power function is root-found with scipy's brentq over a bracket, and that answer is
    back-checked too. Only a value that passes the back-check is ever returned.
    """
    what = next(name for name, value in (("effect_size", effect_size), ("n_biological", n), ("alpha", alpha),
                                         ("power", power)) if value is None)
    common = {"effect_size": effect_size, "n": n, "alpha": alpha, "power": power, "ratio": ratio,
              "alternative": alternative, "k_groups": k_groups}
    if what == "power":
        # Power is evaluated, not root-found: statsmodels' `power` (with the NaN fallback in power_at).
        assert effect_size is not None and n is not None and alpha is not None
        value = power_at(test, effect_size, n, alpha, ratio=ratio, alternative=alternative, k_groups=k_groups)
        if not 0.0 < value <= 1.0:
            raise PowerSolveError(f"the power calculation returned {value}, outside (0, 1]")
        return value
    try:
        value = _statsmodels_solve(test, what, **common)
        _back_check(test, what, value, **common)
        return value
    except PowerSolveError as first:
        logger.info("statsmodels %s solve not usable (%s); trying a bracketed root search", what, first)
        try:
            value = _bracket_solve(test, what, **common)
            _back_check(test, what, value, **common)
        except PowerSolveError as second:
            raise PowerSolveError(f"{first}; the bracketed search also failed: {second}") from second
        return value


def _statsmodels_solve(
    test: str, what: str, *, effect_size: float | None, n: float | None, alpha: float | None,
    power: float | None, ratio: float, alternative: str, k_groups: int,
) -> float:
    """statsmodels `solve_power` for the one None argument, as a finite float in our units."""
    kwargs = _kwargs(test, effect_size=effect_size, n=n, alpha=alpha, power=power, ratio=ratio,
                     alternative=alternative, k_groups=k_groups)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            raw = _engine(test).solve_power(**kwargs)
    except Exception as exc:
        raise PowerSolveError(f"the {what} solve failed ({type(exc).__name__}: {exc})") from exc
    if caught:
        logger.info("statsmodels warned during the %s solve: %s", what, "; ".join(str(w.message)[:120] for w in caught))
    value = _finite_scalar(raw, what)
    return _n_from_nobs(test, value, k_groups) if what == "n_biological" else value


def _bracket_solve(
    test: str, what: str, *, effect_size: float | None, n: float | None, alpha: float | None,
    power: float | None, ratio: float, alternative: str, k_groups: int,
) -> float:
    """Root of power_at(x) - target over a bracket, power rising in n, effect size and alpha."""
    assert power is not None

    def gap(x: float) -> float:
        es = x if what == "effect_size" else effect_size
        nn = x if what == "n_biological" else n
        aa = x if what == "alpha" else alpha
        assert es is not None and nn is not None and aa is not None
        return power_at(test, es, nn, aa, ratio=ratio, alternative=alternative, k_groups=k_groups) - power

    low, high = {"effect_size": (1e-6, EFFECT_SIZE_MAX), "n_biological": (float(_MIN_N[test]), float(N_BIOLOGICAL_MAX)),
                 "alpha": (1e-6, 1 - 1e-9)}[what]
    g_low, g_high = gap(low), gap(high)
    if g_low > 0 or g_high < 0:
        raise PowerSolveError(f"no {what} in [{low}, {high}] reaches power {power}")
    try:
        return float(brentq(gap, low, high, xtol=1e-10, rtol=1e-12, maxiter=500))
    except (ValueError, RuntimeError) as exc:
        raise PowerSolveError(f"the bracketed {what} search failed ({exc})") from exc


def _back_check(
    test: str, what: str, value: float, *, effect_size: float | None, n: float | None, alpha: float | None,
    power: float | None, ratio: float, alternative: str, k_groups: int,
) -> None:
    """Put the solved value back into the power function; it must reproduce the target power."""
    if value <= 0 or (what == "alpha" and value >= 1):
        raise PowerSolveError(f"the {what} solve returned {value}, outside its possible range")
    es = value if what == "effect_size" else effect_size
    nn = value if what == "n_biological" else n
    aa = value if what == "alpha" else alpha
    assert es is not None and nn is not None and aa is not None and power is not None
    if what == "n_biological" and test in _TWO_SAMPLE and nn * ratio <= 1:
        raise PowerSolveError(f"the n solve returned {value}, too small for a two-sample test")
    reproduced = power_at(test, es, nn, aa, ratio=ratio, alternative=alternative, k_groups=k_groups)
    if abs(reproduced - power) > _BACK_CHECK_TOLERANCE:
        raise PowerSolveError(
            f"the {what} solve returned {value}, which gives power {reproduced} instead of the target {power}: "
            "the solver did not converge"
        )


# ----------------------------------------------------------------------------- the public calculation


def power_sample_size(
    test: PowerTest,
    effect_size: float | None = None,
    alpha: float | None = None,
    power: float | None = None,
    ratio: float = 1.0,
    alternative: Alternative = "two-sided",
    n_biological: int | None = None,
    *,
    n_technical: int = 1,
    k_groups: int = 2,
) -> PowerResult:
    """Solve the one None of effect_size / n_biological / alpha / power; n is rounded up; failures raise."""
    request = PowerRequest(
        test=test, effect_size=effect_size, n_biological=n_biological, alpha=alpha, power=power,
        ratio=ratio, alternative=alternative, n_technical=n_technical, k_groups=k_groups,
    )
    return solve_request(request)


def _solve_n(test: str, effect_size: float, alpha: float, power: float, *, ratio: float, alternative: str,
             k_groups: int) -> float | None:
    """Raw n for a target power, or None when the minimum n already reaches it (statsmodels has no root there)."""
    try:
        return _solve(test, effect_size=effect_size, n=None, alpha=alpha, power=power, ratio=ratio,
                      alternative=alternative, k_groups=k_groups)
    except PowerSolveError:
        # Very large effects have no root above the minimum n; that case is computed, not assumed.
        at_min = power_at(test, effect_size, _MIN_N[test], alpha, ratio=ratio, alternative=alternative,
                          k_groups=k_groups)
        if at_min >= power:
            return None
        raise


def solve_request(request: PowerRequest) -> PowerResult:
    """Run a checked PowerRequest: solve, round n up, compute achieved power and the sensitivity table."""
    what = request.solved_for
    common = {"ratio": request.ratio, "alternative": request.alternative, "k_groups": request.k_groups}
    notes = [TECHNICAL_NOTE, SENSITIVITY_NOTE]
    unrounded: float | None = None
    floor_applied = False
    if what == "n_biological":
        assert request.effect_size is not None and request.alpha is not None and request.power is not None
        effect, alpha, target_power = request.effect_size, request.alpha, request.power
        unrounded = _solve_n(request.test, effect, alpha, target_power, **common)
        minimum = _MIN_N[request.test]
        n = minimum if unrounded is None else math.ceil(unrounded)
        if n < minimum or unrounded is None:
            n, floor_applied = minimum, True
            notes.append(f"The minimum of {minimum} biological units already reaches the target power, so {minimum} is used.")
    else:
        solved = _solve(request.test, effect_size=request.effect_size, n=request.n_biological,
                        alpha=request.alpha, power=request.power, **common)
        effect = solved if what == "effect_size" else request.effect_size
        alpha = solved if what == "alpha" else request.alpha
        target_power = solved if what == "power" else request.power
        assert effect is not None and alpha is not None and target_power is not None and request.n_biological
        n = request.n_biological
    if what == "alpha" and alpha > ALPHA_MAX:
        notes.append(f"The solved alpha ({alpha}) is above {ALPHA_MAX}, the largest alpha this tool accepts as input.")
    achieved = power_at(request.test, effect, n, alpha, **common)
    if what == "n_biological" and achieved + 1e-9 < target_power:
        raise PowerSolveError(f"n rounded up to {n} gives power {achieved}, below the target {target_power}")

    group2 = math.ceil(request.ratio * n) if request.test in _TWO_SAMPLE else None
    total = _total_n(request.test, n, group2, request.k_groups)
    return PowerResult(
        test=request.test,
        solved_for=what,
        statsmodels_class=STATSMODELS_CLASS[request.test],
        effect_size_metric=EFFECT_SIZE_METRIC[request.test],
        effect_size=effect,
        alpha=alpha,
        power=target_power,
        alternative=request.alternative,
        ratio=request.ratio,
        k_groups=request.k_groups,
        n_biological=n,
        n_biological_unrounded=unrounded,
        n_biological_floor_applied=floor_applied,
        n_meaning=N_MEANING[request.test],
        n_biological_group2=group2,
        n_biological_total=total,
        n_technical=request.n_technical,
        measurements_total=total * request.n_technical,
        achieved_power=achieved,
        sensitivity=sensitivity_table(request.test, effect, n, alpha, target_power, **common),
        notes=notes,
        method=f"statsmodels {statsmodels.__version__} {STATSMODELS_CLASS[request.test]}",
    )


def _total_n(test: str, n: int, group2: int | None, k_groups: int) -> int:
    """All biological units in the design."""
    if group2 is not None:
        return n + group2
    if test == "t_paired":
        return n  # each unit is measured under both conditions
    if test == "anova_oneway":
        return n * k_groups
    return n


def sensitivity_table(
    test: str, effect_size: float, n: int, alpha: float, power: float, *, ratio: float = 1.0,
    alternative: str = "two-sided", k_groups: int = 2,
) -> list[SensitivityRow]:
    """The calculation at 0.5x, 0.75x, 1x and 1.25x the effect size: n needed and power at the given n."""
    common = {"ratio": ratio, "alternative": alternative, "k_groups": k_groups}
    rows: list[SensitivityRow] = []
    for multiplier in SENSITIVITY_MULTIPLIERS:
        es = effect_size * multiplier
        failures: list[str] = []
        required: int | None = None
        achieved: float | None = None
        try:
            raw = _solve_n(test, es, alpha, power, **common)
            required = _MIN_N[test] if raw is None else max(math.ceil(raw), _MIN_N[test])
        except PowerSolveError as exc:
            failures.append(f"n: {exc}")
        try:
            achieved = power_at(test, es, n, alpha, **common)
        except PowerSolveError as exc:
            failures.append(f"power: {exc}")
        rows.append(SensitivityRow(
            multiplier=multiplier, effect_size=es, n_biological_required=required,
            power_at_n_biological=achieved, failure="; ".join(failures) or None,
        ))
    return rows
