"""Adversarial tests for agent 17's power and sample-size calculation (contract 19.1, piece 9.1).

Known answers are computed independently (tests/design/independent.py: scipy noncentral distributions, not
the code under test and not statsmodels' solver). No network, no LLM.
"""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError
from scipy.stats import nct
from scipy.stats import t as student_t
from statsmodels.stats.power import TTestIndPower

from bioagents.design import power as power_mod
from bioagents.design.power import (
    SENSITIVITY_MULTIPLIERS,
    PowerRequest,
    PowerSolveError,
    power_at,
    power_sample_size,
    solve_request,
)
from tests.design import independent as ind

BASE = {"test": "t_two_sample", "effect_size": 0.5, "n_biological": None, "alpha": 0.05, "power": 0.8}


def request(**overrides) -> PowerRequest:
    return PowerRequest(**{**BASE, **overrides})


# ----------------------------------------------------------------------------- PowerRequest validation


def test_zero_nones_is_rejected():
    with pytest.raises(ValidationError, match="exactly one"):
        request(n_biological=20)


@pytest.mark.parametrize("pair", [("effect_size", "n_biological"), ("alpha", "power"), ("effect_size", "power")])
def test_two_nones_is_rejected(pair):
    overrides = {name: None for name in pair}
    if "n_biological" not in pair:
        overrides["n_biological"] = 20
    with pytest.raises(ValidationError, match="exactly one"):
        request(**overrides)


def test_four_nones_is_rejected():
    with pytest.raises(ValidationError):
        request(effect_size=None, alpha=None, power=None)


@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf"), float("-inf"), 10.01])
def test_bad_effect_size_rejected(bad):
    with pytest.raises(ValidationError):
        request(effect_size=bad)


@pytest.mark.parametrize("bad", [0.0, -0.01, 0.2000001, 0.5, float("nan"), float("inf")])
def test_bad_alpha_rejected(bad):
    with pytest.raises(ValidationError):
        request(alpha=bad)


def test_alpha_boundary_accepted():
    assert request(alpha=0.2).alpha == 0.2


@pytest.mark.parametrize("bad", [0.49, 0.0, 0.991, 1.0, float("nan"), float("inf")])
def test_bad_power_rejected(bad):
    with pytest.raises(ValidationError):
        request(power=bad)


@pytest.mark.parametrize("ok", [0.5, 0.99])
def test_power_boundaries_accepted(ok):
    assert request(power=ok).power == ok


@pytest.mark.parametrize("test", ["t_paired", "anova_oneway", "chi2_gof"])
def test_ratio_only_for_two_sample_tests(test):
    with pytest.raises(ValidationError, match="ratio"):
        request(test=test, ratio=2.0)


@pytest.mark.parametrize("test", ["t_two_sample", "z_two_sample"])
def test_ratio_accepted_for_two_sample_tests(test):
    assert request(test=test, ratio=2.0).ratio == 2.0


@pytest.mark.parametrize("bad", [0.0, -1.0, 10.5, float("nan"), float("inf")])
def test_bad_ratio_rejected(bad):
    with pytest.raises(ValidationError):
        request(ratio=bad)


@pytest.mark.parametrize("test", ["t_two_sample", "t_paired", "z_two_sample"])
def test_k_groups_only_for_anova_and_chi2(test):
    with pytest.raises(ValidationError, match="k_groups"):
        request(test=test, k_groups=3)


@pytest.mark.parametrize("test", ["anova_oneway", "chi2_gof"])
def test_k_groups_accepted_for_anova_and_chi2(test):
    assert request(test=test, k_groups=4).k_groups == 4


@pytest.mark.parametrize("test", ["anova_oneway", "chi2_gof"])
def test_one_sided_refused_for_anova_and_chi2(test):
    with pytest.raises(ValidationError):
        request(test=test, k_groups=3, alternative="larger")


@pytest.mark.parametrize("bad", [{"n_biological": 1, "effect_size": None}, {"n_biological": 1_000_001, "effect_size": None},
                                 {"n_biological": True, "effect_size": None}, {"n_technical": 0},
                                 {"n_technical": 51}, {"alternative": "less"}, {"test": "t_one_sample"},
                                 {"k_groups": 1}, {"effect_size": "0.5"}])
def test_other_bad_arguments_rejected(bad):
    with pytest.raises(ValidationError):
        request(**bad)


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        PowerRequest(**BASE, sides=2)


def test_solved_for_names_the_none():
    assert request().solved_for == "n_biological"
    assert request(n_biological=30, alpha=None).solved_for == "alpha"


# ----------------------------------------------------------------------------- known answers for n


def test_textbook_two_sample_answer_is_64_per_group():
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=0.8)
    assert result.n_biological == 64
    assert result.n_biological_unrounded == pytest.approx(63.7656, abs=1e-3)
    assert result.n_biological_group2 == 64
    assert result.n_biological_total == 128
    assert result.evidence_tier == "computational_prediction"
    assert result.status == "ok" and result.solved_for == "n_biological"


N_CASES = [
    # (test, effect, alpha, power, extra kwargs)
    ("t_two_sample", 0.5, 0.05, 0.8, {}),
    ("t_two_sample", 0.5, 0.05, 0.8, {"alternative": "larger"}),
    ("t_two_sample", 0.8, 0.01, 0.9, {"ratio": 2.0}),
    ("t_paired", 0.5, 0.05, 0.8, {}),
    ("t_paired", 0.3, 0.05, 0.9, {"alternative": "larger"}),
    ("z_two_sample", 0.5, 0.05, 0.8, {}),
    ("z_two_sample", 0.2, 0.05, 0.8, {"ratio": 3.0}),
    ("anova_oneway", 0.25, 0.05, 0.8, {"k_groups": 3}),
    ("anova_oneway", 0.4, 0.01, 0.95, {"k_groups": 5}),
    ("chi2_gof", 0.3, 0.05, 0.8, {"k_groups": 4}),
    ("chi2_gof", 0.1, 0.05, 0.8, {"k_groups": 2}),
]


def _ind_kwargs(kw: dict) -> dict:
    out = {"ratio": kw.get("ratio", 1.0), "alternative": kw.get("alternative", "two-sided")}
    out["k"] = kw.get("k_groups", 2)
    return out


@pytest.mark.parametrize("test, es, alpha, target, kw", N_CASES, ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(N_CASES)])
def test_n_is_rounded_up_and_matches_the_independent_calculation(test, es, alpha, target, kw):
    result = power_sample_size(test, effect_size=es, alpha=alpha, power=target, **kw)
    n = result.n_biological
    ik = _ind_kwargs(kw)
    expected_raw = ind.raw_n(test, es, alpha, target, **ik)
    assert result.n_biological_unrounded == pytest.approx(expected_raw, rel=1e-4)
    assert n == math.ceil(expected_raw)
    # n is rounded UP: unrounded in (n-1, n]
    assert n - 1 < result.n_biological_unrounded <= n
    # achieved power at n reaches the target; at n-1 it does not
    assert ind.power_of(test, es, n, alpha, **ik) >= target
    assert ind.power_of(test, es, n - 1, alpha, **ik) < target
    assert result.achieved_power >= target
    assert result.achieved_power == pytest.approx(ind.power_of(test, es, n, alpha, **ik), abs=1e-6)
    assert not result.n_biological_floor_applied


def test_anova_n_is_per_group_and_total_is_n_times_k():
    result = power_sample_size("anova_oneway", effect_size=0.25, alpha=0.05, power=0.8, k_groups=3)
    assert result.n_biological_total == result.n_biological * 3
    assert result.n_biological_group2 is None
    assert "per group" in result.n_meaning


def test_chi2_n_is_the_total():
    result = power_sample_size("chi2_gof", effect_size=0.3, alpha=0.05, power=0.8, k_groups=4)
    assert result.n_biological_total == result.n_biological
    assert "total" in result.n_meaning


def test_paired_total_is_the_number_of_pairs():
    result = power_sample_size("t_paired", effect_size=0.5, alpha=0.05, power=0.8)
    assert result.n_biological_total == result.n_biological == 34


def test_unequal_groups_round_group2_up():
    result = power_sample_size("t_two_sample", effect_size=0.8, alpha=0.01, power=0.9, ratio=1.5)
    assert result.n_biological_group2 == math.ceil(1.5 * result.n_biological)
    assert result.n_biological_total == result.n_biological + result.n_biological_group2


def test_floor_of_two_is_flagged_when_it_applies():
    result = power_sample_size("t_two_sample", effect_size=10.0, alpha=0.05, power=0.8)
    assert result.n_biological == 2
    assert result.n_biological_floor_applied is True
    assert result.n_biological_unrounded is None or result.n_biological_unrounded < 2
    assert result.achieved_power >= 0.8
    assert any("minimum" in note for note in result.notes)


@pytest.mark.parametrize("es", [1.5, 2.0, 3.0, 5.0, 10.0])
def test_small_n_is_either_floored_and_flagged_or_genuinely_rounded(es):
    result = power_sample_size("t_two_sample", effect_size=es, alpha=0.05, power=0.8)
    n = result.n_biological
    assert n >= 2
    assert ind.power_of("t_two_sample", es, n, 0.05) >= 0.8
    if n > 2:
        assert ind.power_of("t_two_sample", es, n - 1, 0.05) < 0.8
        assert not result.n_biological_floor_applied
    else:
        # either the floor applied (and says so) or the raw solve really was in (1, 2]
        assert result.n_biological_floor_applied or (1 < result.n_biological_unrounded <= 2)


# ----------------------------------------------------------------------------- solving alpha, power, effect size


def test_solved_power_matches_independent():
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=None, n_biological=64)
    assert result.solved_for == "power"
    assert result.power == pytest.approx(ind.t_two_sample(0.5, 64, 0.05), abs=1e-6)
    assert result.n_biological_unrounded is None
    assert result.n_biological == 64


def test_solved_alpha_back_checks_against_the_power_function():
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=None, power=0.8, n_biological=64)
    assert result.solved_for == "alpha"
    assert 0 < result.alpha < 0.05  # 64 per group is slightly more than needed at alpha 0.05
    assert ind.t_two_sample(0.5, 64, result.alpha) == pytest.approx(0.8, abs=1e-5)


def test_solved_effect_size_back_checks_against_the_power_function():
    result = power_sample_size("t_paired", effect_size=None, alpha=0.05, power=0.9, n_biological=20)
    assert result.solved_for == "effect_size"
    assert ind.t_paired(result.effect_size, 20, 0.05) == pytest.approx(0.9, abs=1e-5)


@pytest.mark.parametrize("test, kw, n", [("anova_oneway", {"k_groups": 4}, 15), ("chi2_gof", {"k_groups": 3}, 100),
                                         ("z_two_sample", {}, 40)])
def test_solved_effect_size_for_other_tests(test, kw, n):
    result = power_sample_size(test, effect_size=None, alpha=0.05, power=0.8, n_biological=n, **kw)
    assert ind.power_of(test, result.effect_size, n, 0.05, k=kw.get("k_groups", 2)) == pytest.approx(0.8, abs=1e-5)


def test_solved_alpha_above_the_input_ceiling_is_noted():
    result = power_sample_size("t_two_sample", effect_size=0.3, alpha=None, power=0.8, n_biological=20)
    assert result.alpha > 0.2
    assert ind.t_two_sample(0.3, 20, result.alpha) == pytest.approx(0.8, abs=1e-5)
    assert any("above" in note and "alpha" in note for note in result.notes)


def test_huge_n_power_is_finite_and_at_most_one():
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=None, n_biological=1_000_000)
    assert 0 < result.power <= 1.0 and math.isfinite(result.power)
    for row in result.sensitivity:
        # a target power of 1.0 may not be solvable for n: then the cell is None with a reason, never a guess
        assert (row.n_biological_required is not None) or row.failure


# ----------------------------------------------------------------------------- failing solves raise, no number


def _nan_solve(self, *args, **kwargs):
    return float("nan")


def _raise_solve(self, *args, **kwargs):
    raise RuntimeError("solver diverged at 12.345")


def _nan_brentq(*args, **kwargs):
    return float("nan")


def _raise_brentq(*args, **kwargs):
    raise ValueError("f(a) and f(b) must have different signs")


@pytest.mark.parametrize("solve", [_nan_solve, _raise_solve], ids=["solve_nan", "solve_raises"])
@pytest.mark.parametrize("root", [_nan_brentq, _raise_brentq], ids=["brentq_nan", "brentq_raises"])
def test_failing_n_solve_raises_and_returns_nothing(monkeypatch, solve, root):
    monkeypatch.setattr(TTestIndPower, "solve_power", solve)
    monkeypatch.setattr(power_mod, "brentq", root)
    with pytest.raises(PowerSolveError):
        power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=0.8)


@pytest.mark.parametrize("what", ["alpha", "effect_size"])
def test_failing_alpha_or_effect_solve_raises(monkeypatch, what):
    monkeypatch.setattr(TTestIndPower, "solve_power", _nan_solve)
    monkeypatch.setattr(power_mod, "brentq", _nan_brentq)
    kwargs = {"effect_size": 0.5, "alpha": 0.05, "power": 0.8, "n_biological": 30, what: None}
    with pytest.raises(PowerSolveError):
        power_sample_size("t_two_sample", **kwargs)


def test_solve_returning_a_wrong_value_is_caught_by_the_back_check(monkeypatch):
    """statsmodels 'answers' 10 (finite, plausible, wrong) and brentq fails: the back-check must refuse it."""
    monkeypatch.setattr(TTestIndPower, "solve_power", lambda self, **kw: 10.0)
    monkeypatch.setattr(power_mod, "brentq", _raise_brentq)
    with pytest.raises(PowerSolveError):
        power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=0.8)


def test_wrong_statsmodels_value_falls_back_to_the_bracket_search(monkeypatch):
    """statsmodels 'answers' 10 but brentq is real: the back-check rejects 10 and the bracket gives the truth."""
    monkeypatch.setattr(TTestIndPower, "solve_power", lambda self, **kw: 10.0)
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=0.8)
    assert result.n_biological == 64


def test_power_function_returning_nan_for_anova_raises(monkeypatch):
    from statsmodels.stats.power import FTestAnovaPower

    monkeypatch.setattr(FTestAnovaPower, "power", lambda self, **kw: float("nan"))
    with pytest.raises(PowerSolveError):
        power_sample_size("anova_oneway", effect_size=0.25, alpha=0.05, power=None, n_biological=20, k_groups=3)


# ----------------------------------------------------------------------------- sensitivity table


def test_sensitivity_rows_are_the_four_multipliers_and_match_independent():
    result = power_sample_size("t_two_sample", effect_size=0.6, alpha=0.05, power=0.8)
    assert SENSITIVITY_MULTIPLIERS == (0.5, 0.75, 1.0, 1.25)
    assert [row.multiplier for row in result.sensitivity] == [0.5, 0.75, 1.0, 1.25]
    for row in result.sensitivity:
        assert row.effect_size == pytest.approx(0.6 * row.multiplier)
        assert row.failure is None
        expected_n = max(math.ceil(ind.raw_n("t_two_sample", row.effect_size, 0.05, 0.8)), 2)
        assert row.n_biological_required == expected_n
        assert row.power_at_n_biological == pytest.approx(
            ind.t_two_sample(row.effect_size, result.n_biological, 0.05), abs=1e-6)
    one = next(row for row in result.sensitivity if row.multiplier == 1.0)
    assert one.n_biological_required == result.n_biological
    # smaller effects need more units
    ns = [row.n_biological_required for row in result.sensitivity]
    assert ns == sorted(ns, reverse=True)


def test_sensitivity_present_when_solving_alpha_power_or_effect():
    for kwargs in ({"alpha": None}, {"power": None}, {"effect_size": None}):
        base = {"effect_size": 0.5, "alpha": 0.05, "power": 0.8, "n_biological": 40, **kwargs}
        result = power_sample_size("t_two_sample", **base)
        assert len(result.sensitivity) == 4


def test_a_failing_sensitivity_cell_is_none_with_a_reason(monkeypatch):
    real = power_mod._solve_n

    def flaky(test, effect_size, alpha, power, **kw):
        if math.isclose(effect_size, 0.25):
            raise PowerSolveError("forced failure for this cell")
        return real(test, effect_size, alpha, power, **kw)

    monkeypatch.setattr(power_mod, "_solve_n", flaky)
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=None, n_biological=40)
    half = result.sensitivity[0]
    assert half.multiplier == 0.5
    assert half.n_biological_required is None
    assert half.failure and "forced failure" in half.failure
    assert half.power_at_n_biological is not None  # the other cell still computed
    for row in result.sensitivity[1:]:
        assert row.failure is None and row.n_biological_required is not None


def test_a_failing_power_cell_is_none_with_a_reason(monkeypatch):
    real = power_mod.power_at

    def flaky(test, effect_size, n, alpha, **kw):
        if math.isclose(effect_size, 0.625):
            raise PowerSolveError("power cell broke")
        return real(test, effect_size, n, alpha, **kw)

    monkeypatch.setattr(power_mod, "power_at", flaky)
    result = power_sample_size("t_two_sample", effect_size=0.5, alpha=0.05, power=None, n_biological=40)
    last = result.sensitivity[-1]
    assert last.multiplier == 1.25
    assert last.power_at_n_biological is None
    assert last.failure and "power cell broke" in last.failure


# ----------------------------------------------------------------------------- technical replicates


@pytest.mark.parametrize("kwargs", [
    {"effect_size": 0.5, "alpha": 0.05, "power": 0.8},
    {"effect_size": 0.5, "alpha": 0.05, "n_biological": 30},
    {"effect_size": None, "alpha": 0.05, "power": 0.8, "n_biological": 30},
])
def test_n_technical_never_changes_the_power_result(kwargs):
    one = power_sample_size("t_two_sample", n_technical=1, **kwargs).model_dump()
    many = power_sample_size("t_two_sample", n_technical=6, **kwargs).model_dump()
    assert one.pop("n_technical") == 1 and many.pop("n_technical") == 6
    assert many.pop("measurements_total") == 6 * one.pop("measurements_total")
    assert one == many


def test_measurements_total_is_total_biological_times_technical():
    result = power_sample_size("anova_oneway", effect_size=0.25, alpha=0.05, power=0.8, k_groups=3, n_technical=3)
    assert result.measurements_total == result.n_biological * 3 * 3


# ----------------------------------------------------------------------------- the NaN fallback in power_at


def _scipy_two_sided(d: float, n: int, alpha: float) -> float:
    df = 2 * n - 2
    nc = d * math.sqrt(n / 2)
    crit = student_t.isf(alpha / 2, df)
    return float(nct.sf(crit, df, nc) + nct.sf(crit, df, -nc))


def test_power_at_extreme_tail_agrees_with_scipy():
    value = power_at("t_two_sample", 2.0, 38, 0.05)
    assert math.isfinite(value) and 0 < value <= 1
    assert value == pytest.approx(_scipy_two_sided(2.0, 38, 0.05), abs=1e-9)


def test_power_at_fallback_path_is_used_when_statsmodels_returns_nan(monkeypatch):
    """Non-vacuity: force statsmodels to hand back NaN and check the scipy fallback answers instead."""
    monkeypatch.setattr(TTestIndPower, "power", lambda self, **kw: float("nan"))
    value = power_at("t_two_sample", 0.5, 64, 0.05)
    assert value == pytest.approx(ind.t_two_sample(0.5, 64, 0.05), abs=1e-6)


def test_power_at_fallback_agrees_with_statsmodels_where_both_answer(monkeypatch):
    expected = power_at("t_paired", 0.4, 30, 0.05)
    from statsmodels.stats.power import TTestPower

    monkeypatch.setattr(TTestPower, "power", lambda self, **kw: float("nan"))
    assert power_at("t_paired", 0.4, 30, 0.05) == pytest.approx(expected, abs=1e-6)


def test_solve_request_accepts_a_checked_request():
    result = solve_request(request())
    assert result.n_biological == 64
