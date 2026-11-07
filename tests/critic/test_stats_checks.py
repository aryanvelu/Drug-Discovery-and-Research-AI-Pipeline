"""Adversarial tests for `bioagents.critic.stats_checks` (contract 19.2): recompute_p, GRIM, p adjustment.

Reference values come from calling scipy and statsmodels directly in the test (never from the code under
test), plus a few textbook critical values as a sanity anchor.
"""
from __future__ import annotations

import math
import re

import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from bioagents.critic.stats_checks import (
    ADJUST_METHODS,
    adjust_pvalues,
    grim_check,
    parse_reported_p,
    recompute_p,
)

BANNED = re.compile(r"\b(misconduct|fraud\w*|fabricat\w*|falsif\w*|manipulat\w*|cheat\w*|dishonest\w*)\b",
                    re.IGNORECASE)


def assert_no_accusation(*texts: str) -> None:
    for text in texts:
        assert not BANNED.search(text), text


# ------------------------------------------------------------------------- recompute_p: the numbers


@pytest.mark.parametrize(
    "test, statistic, df1, df2, two_sided, expected",
    [
        ("t", 2.20, 28, None, True, 2 * stats.t.sf(2.20, 28)),
        ("t", -2.20, 28, None, True, 2 * stats.t.sf(2.20, 28)),  # sign does not matter two-sided
        ("t", 2.20, 28, None, False, stats.t.sf(2.20, 28)),
        ("t", 0.0, 5, None, True, 1.0),
        ("z", 1.96, None, None, True, 2 * stats.norm.sf(1.96)),
        ("z", -3.1, None, None, False, stats.norm.sf(3.1)),
        ("F", 4.5, 2, 30, True, stats.f.sf(4.5, 2, 30)),
        ("F", 0.0, 2, 30, True, 1.0),
        ("chi2", 7.81, 3, None, True, stats.chi2.sf(7.81, 3)),
        ("t", 2.0, 2.5, None, True, 2 * stats.t.sf(2.0, 2.5)),  # Welch df is fractional
    ],
)
def test_recompute_p_matches_scipy(test, statistic, df1, df2, two_sided, expected):
    result = recompute_p(test, statistic, df1, df2, two_sided)
    assert result.p_value == pytest.approx(float(expected), rel=1e-12, abs=1e-15)
    assert 0.0 <= result.p_value <= 1.0
    assert result.verdict == "not checked"
    assert result.evidence_tier == "computational_prediction"


@pytest.mark.parametrize(
    "test, statistic, df1, df2",
    [("z", 1.959964, None, None), ("t", 2.228139, 10, None), ("chi2", 3.841459, 1, None), ("F", 4.964603, 1, 10)],
)
def test_textbook_critical_values_give_p_of_005(test, statistic, df1, df2):
    assert recompute_p(test, statistic, df1, df2).p_value == pytest.approx(0.05, abs=2e-6)


def test_f_and_chi2_ignore_two_sided_and_say_so():
    upper = recompute_p("F", 4.5, 2, 30, True)
    flag = recompute_p("F", 4.5, 2, 30, False)
    assert flag.p_value == upper.p_value
    assert any("upper tail" in n for n in flag.notes)
    assert flag.tail == "upper"


# ------------------------------------------------------------------------- reported p at its precision


def test_parse_reported_p_spans_its_printed_precision():
    p = parse_reported_p("0.03")
    assert (p.comparator, p.value) == ("=", pytest.approx(0.03))
    assert p.low == pytest.approx(0.025) and p.high == pytest.approx(0.035)
    p3 = parse_reported_p("p = .030")
    assert p3.low == pytest.approx(0.0295) and p3.high == pytest.approx(0.0305)


@pytest.mark.parametrize(
    "text, comparator, value",
    [("< .001", "<", 0.001), ("p<0.05", "<", 0.05), ("P ≤ 0.01", "<=", 0.01), ("p > 0.05", ">", 0.05),
     ("3.2e-4", "=", 3.2e-4), ("3.2 x 10^-4", "=", 3.2e-4), ("p = 3.2 × 10−4", "=", 3.2e-4), ("0,04", "=", 0.04),
     ("1", "=", 1.0), ("0.000", "=", 0.0)],
)
def test_parse_reported_p_forms(text, comparator, value):
    p = parse_reported_p(text)
    assert p.comparator == comparator
    assert p.value == pytest.approx(value)


@pytest.mark.parametrize("text", ["1.5", "2", "p = 12", "ns", "", "p", "-0.01", "0.05*", "5e2", None, 0.05])
def test_parse_reported_p_rejects_impossible_or_unreadable(text):
    with pytest.raises(ValueError):
        parse_reported_p(text)  # type: ignore[arg-type]


def _z_for_two_sided(p: float) -> float:
    return float(stats.norm.isf(p / 2))


@pytest.mark.parametrize("true_p, verdict", [
    (0.0251, "consistent"), (0.0300, "consistent"), (0.0349, "consistent"),
    (0.0245, "possible inconsistency"), (0.0355, "possible inconsistency"), (0.05, "possible inconsistency"),
])
def test_consistency_at_printed_precision_two_decimals(true_p, verdict):
    """'0.03' allows any p in [0.025, 0.035]; the statistic is given exactly (no rounding allowance)."""
    result = recompute_p("z", _z_for_two_sided(true_p), None, reported_p="0.03")
    assert result.verdict == verdict, result.message


def test_three_decimals_narrow_the_interval():
    z = _z_for_two_sided(0.0340)
    assert recompute_p("z", z, None, reported_p="0.03").verdict == "consistent"
    assert recompute_p("z", z, None, reported_p="0.030").verdict == "possible inconsistency"


def test_less_than_and_greater_than_comparators():
    z_small = _z_for_two_sided(0.0004)
    assert recompute_p("z", z_small, None, reported_p="< .001").verdict == "consistent"
    assert recompute_p("z", _z_for_two_sided(0.002), None, reported_p="< .001").verdict == "possible inconsistency"
    assert recompute_p("z", _z_for_two_sided(0.2), None, reported_p="> 0.05").verdict == "consistent"
    assert recompute_p("z", _z_for_two_sided(0.01), None, reported_p="> 0.05").verdict == "possible inconsistency"


def test_statistic_decimals_allows_every_statistic_that_rounds_to_the_printed_one():
    """t(28) = 2.20 printed with 2 decimals spans 2.195-2.205. A reported p that only 2.196 gives must be
    consistent with the allowance and a possible inconsistency without it."""
    p_at_edge = 2 * stats.t.sf(2.1955, 28)
    reported = f"{p_at_edge:.4f}"
    p_exact = 2 * stats.t.sf(2.20, 28)
    assert abs(float(reported) - p_exact) > 0.00005  # precondition: the exact statistic misses it
    with_allowance = recompute_p("t", 2.20, 28, reported_p=reported, statistic_decimals=2)
    without = recompute_p("t", 2.20, 28, reported_p=reported)
    assert with_allowance.verdict == "consistent"
    assert without.verdict == "possible inconsistency"
    assert any("statistic_decimals not given" in n for n in without.notes)
    assert with_allowance.p_low == pytest.approx(2 * stats.t.sf(2.205, 28))
    assert with_allowance.p_high == pytest.approx(2 * stats.t.sf(2.195, 28))


def test_statistic_rounding_across_zero_reaches_p_of_one():
    result = recompute_p("t", 0.0, 10, reported_p="1.00", statistic_decimals=1)
    assert result.p_high == pytest.approx(1.0)
    assert result.verdict == "consistent"


def test_chi2_rounding_interval_is_clamped_at_zero():
    result = recompute_p("chi2", 0.0, 1, statistic_decimals=0)  # 0 printed: true value in [0, 0.5]
    assert result.p_high == pytest.approx(1.0)
    assert result.p_low == pytest.approx(stats.chi2.sf(0.5, 1))


def test_a_one_sided_report_is_noted():
    t, df = 1.80, 20
    one_sided = stats.t.sf(t, df)
    result = recompute_p("t", t, df, two_sided=True, reported_p=f"{one_sided:.3f}", statistic_decimals=2)
    assert result.verdict == "possible inconsistency"
    assert "The reported p matches a one-sided test of the same statistic." in result.notes
    # Twin: when the report is genuinely off, the one-sided note does not appear.
    other = recompute_p("t", t, df, two_sided=True, reported_p="0.500", statistic_decimals=2)
    assert other.verdict == "possible inconsistency"
    assert not any("one-sided" in n for n in other.notes)


def test_possible_inconsistency_wording_never_accuses_anyone():
    result = recompute_p("t", 2.20, 28, reported_p="0.001", statistic_decimals=2)
    assert result.verdict == "possible inconsistency"
    assert result.message.startswith("Possible inconsistency")
    assert_no_accusation(result.message, *result.notes)
    lowered = result.message.lower()
    assert "error" not in lowered and "wrong" not in lowered


@pytest.mark.parametrize(
    "args",
    [
        ("t", 2.0, 0, None), ("t", 2.0, -3, None), ("t", 2.0, None, None),
        ("F", 2.0, 2, None), ("F", 2.0, 2, 0), ("F", 2.0, 0, 10), ("F", -1.0, 2, 10),
        ("chi2", -0.1, 2, None), ("chi2", 1.0, 0, None), ("chi2", 1.0, 2, 5),
        ("t", 2.0, 10, 5),  # df2 only for F
        ("z", 2.0, 5, None), ("z", 2.0, 0, None),  # a z test has no df at all at the function layer
        ("t", float("nan"), 10, None), ("t", float("inf"), 10, None), ("t", 2.0, float("inf"), None),
        ("t", True, 10, None), ("t", "2.0", 10, None), ("w", 2.0, 10, None),
    ],
)
def test_invalid_tests_and_degrees_of_freedom_are_rejected(args):
    with pytest.raises(ValueError):
        recompute_p(*args)


@pytest.mark.parametrize("decimals", [-1, 9, True])
def test_statistic_decimals_out_of_range(decimals):
    with pytest.raises(ValueError):
        recompute_p("t", 2.0, 10, statistic_decimals=decimals)


def test_reported_p_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError):
        recompute_p("t", 2.0, 10, reported_p="1.2")


def test_blank_reported_p_means_not_checked():
    assert recompute_p("t", 2.0, 10, reported_p="   ").verdict == "not checked"


# ------------------------------------------------------------------------- GRIM


def test_grim_classic_inconsistent_case():
    """5.19 from 28 integer responses: 145/28 = 5.18, 146/28 = 5.21, so 5.19 cannot arise."""
    result = grim_check(5.19, 28, 2)
    assert result.verdict == "possible inconsistency"
    assert result.nearest_possible_means == [5.18, 5.21]
    assert_no_accusation(result.message, *result.notes)
    assert result.evidence_tier == "computational_prediction"


def test_grim_accepted_twin():
    assert grim_check(5.18, 28, 2).verdict == "consistent"
    assert grim_check(5.21, 28, 2).verdict == "consistent"


def test_grim_items_multiply_the_denominator():
    assert grim_check(5.19, 14, 2, items=2).verdict == "possible inconsistency"  # 28 responses again
    assert grim_check(5.19, 28, 2, items=4).verdict == "not informative"  # 112 >= 100


def test_grim_not_informative_boundary():
    """n x items >= 10**decimals: every mean is possible, so the check must say not informative."""
    assert grim_check(5.19, 100, 2).verdict == "not informative"
    assert grim_check(5.19, 99, 2).verdict != "not informative"
    assert grim_check(3.4, 10, 1).verdict == "not informative"
    assert grim_check(3.45, 10, 0).verdict == "not informative"
    informative = grim_check(5.19, 99, 2)
    assert informative.verdict in ("consistent", "possible inconsistency")


def test_grim_accepts_both_rounding_conventions():
    """1/8 = 0.125: half-up gives 0.13, half-even gives 0.12. Both are possible; 0.14 is not."""
    assert grim_check(0.13, 8, 2).verdict == "consistent"
    assert grim_check(0.12, 8, 2).verdict == "consistent"
    assert grim_check(0.14, 8, 2).verdict == "possible inconsistency"
    # 3/8 = 0.375: both conventions give 0.38; 0.37 is impossible.
    assert grim_check(0.38, 8, 2).verdict == "consistent"
    assert grim_check(0.37, 8, 2).verdict == "possible inconsistency"


def test_grim_integer_mean_and_zero_decimals():
    assert grim_check(3, 7, 0).verdict == "not informative"  # 7 >= 1
    assert grim_check(2.0, 3, 1).verdict == "consistent"  # 6/3


@pytest.mark.parametrize(
    "mean, n, decimals, items",
    [(float("nan"), 10, 2, 1), (float("inf"), 10, 2, 1), ("5.19", 28, 2, 1), (True, 28, 2, 1),
     (5.19, 0, 2, 1), (5.19, -1, 2, 1), (5.19, 2.5, 2, 1), (5.19, True, 2, 1), (5.19, 1_000_001, 2, 1),
     (5.19, 28, -1, 1), (5.19, 28, 7, 1), (5.19, 28, 2, 0), (5.19, 28, 2, 1001)],
)
def test_grim_rejects_bad_arguments(mean, n, decimals, items):
    with pytest.raises(ValueError):
        grim_check(mean, n, decimals, items=items)


# ------------------------------------------------------------------------- adjust_pvalues


PVALS = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, 0.222, 0.251, 0.269, 0.275,
         0.34, 0.341, 0.384, 0.569, 0.594, 0.696, 0.762, 0.94, 0.942, 0.975, 0.986]


@pytest.mark.parametrize("method", ADJUST_METHODS)
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_adjust_pvalues_matches_statsmodels(method, alpha):
    reject, adjusted, _, _ = multipletests(PVALS, alpha=alpha, method=method)
    result = adjust_pvalues(PVALS, method, alpha=alpha)
    assert result.adjusted == pytest.approx([float(v) for v in adjusted], rel=1e-12, abs=1e-15)
    assert result.reject == [bool(v) for v in reject]
    assert result.n_rejected == int(sum(reject))
    assert result.p_values == PVALS
    assert result.evidence_tier == "computational_prediction"


def test_adjust_pvalues_single_value_and_extremes():
    assert adjust_pvalues([0.0], "bonferroni").adjusted == [0.0]
    assert adjust_pvalues([1.0, 1.0], "holm").adjusted == [1.0, 1.0]
    assert adjust_pvalues([0.01, 0.04], "bonferroni").adjusted == pytest.approx([0.02, 0.08])


@pytest.mark.parametrize("method", ["bh", "BH", "fdr", "Bonferroni", "", "fdr_bh ", None])
def test_adjust_pvalues_rejects_unknown_methods(method):
    with pytest.raises(ValueError):
        adjust_pvalues([0.01, 0.02], method)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "pvals, alpha",
    [([], 0.05), ([1.5], 0.05), ([-0.1], 0.05), ([float("nan")], 0.05), ([True], 0.05), (["0.1"], 0.05),
     ("0.1", 0.05), ([0.1], 0.0), ([0.1], 1.0), ([0.1], True), ([0.1] * 10_001, 0.05)],
)
def test_adjust_pvalues_rejects_bad_values(pvals, alpha):
    with pytest.raises(ValueError):
        adjust_pvalues(pvals, "fdr_bh", alpha=alpha)


def test_all_results_are_finite():
    for value in adjust_pvalues(PVALS, "fdr_by").adjusted:
        assert math.isfinite(value) and 0.0 <= value <= 1.0
