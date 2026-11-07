"""Independent power functions for checking agent 17's calculation layer (contract 19.1).

Written from the textbook definitions with scipy's noncentral distributions, NOT by calling the code under
test and NOT by calling statsmodels' `solve_power`, so a shared bug cannot make both sides agree. The
definitions (df, noncentrality) are the ones statsmodels documents for each class:

* TTestIndPower:   df = n1 + n2 - 2, nc = d * sqrt(n1 n2 / (n1 + n2))
* TTestPower:      df = n - 1,       nc = d * sqrt(n)
* NormalIndPower:  nc = d * sqrt(n1 n2 / (n1 + n2)), normal tails
* FTestAnovaPower: N = n * k total, df = (k - 1, N - k), nc = f^2 N
* GofChisquarePower: df = k - 1, nc = w^2 N
"""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import chi2, f, ncf, nct, ncx2, norm
from scipy.stats import t as student_t


def _t_tails(df: float, nc: float, alpha: float, alternative: str) -> float:
    # Lower tail written as P(T < -c | nc) = P(T > c | -nc), via sf on both sides: scipy's nct.cdf returns
    # NaN deep in the tails, sf does not.
    if alternative == "two-sided":
        crit = student_t.isf(alpha / 2, df)
        return float(nct.sf(crit, df, nc) + nct.sf(crit, df, -nc))
    return float(nct.sf(student_t.isf(alpha, df), df, nc))


def t_two_sample(d: float, n1: float, alpha: float, ratio: float = 1.0, alternative: str = "two-sided") -> float:
    n2 = n1 * ratio
    return _t_tails(n1 + n2 - 2, d * math.sqrt(n1 * n2 / (n1 + n2)), alpha, alternative)


def t_paired(d: float, n: float, alpha: float, alternative: str = "two-sided") -> float:
    return _t_tails(n - 1, d * math.sqrt(n), alpha, alternative)


def z_two_sample(d: float, n1: float, alpha: float, ratio: float = 1.0, alternative: str = "two-sided") -> float:
    n2 = n1 * ratio
    nc = d * math.sqrt(n1 * n2 / (n1 + n2))
    if alternative == "two-sided":
        crit = norm.isf(alpha / 2)
        return float(norm.sf(crit - nc) + norm.cdf(-crit - nc))
    return float(norm.sf(norm.isf(alpha) - nc))


def anova(f_effect: float, n_per_group: float, alpha: float, k: int) -> float:
    total = n_per_group * k
    df1, df2 = k - 1, total - k
    crit = f.isf(alpha, df1, df2)
    return float(ncf.sf(crit, df1, df2, f_effect**2 * total))


def chi2_gof(w: float, n_total: float, alpha: float, k: int) -> float:
    df = k - 1
    crit = chi2.isf(alpha, df)
    return float(ncx2.sf(crit, df, w**2 * n_total))


def power_of(test: str, es: float, n: float, alpha: float, *, ratio: float = 1.0,
             alternative: str = "two-sided", k: int = 2) -> float:
    """Power of one test, the independent way."""
    if test == "t_two_sample":
        return t_two_sample(es, n, alpha, ratio, alternative)
    if test == "t_paired":
        return t_paired(es, n, alpha, alternative)
    if test == "z_two_sample":
        return z_two_sample(es, n, alpha, ratio, alternative)
    if test == "anova_oneway":
        return anova(es, n, alpha, k)
    if test == "chi2_gof":
        return chi2_gof(es, n, alpha, k)
    raise ValueError(test)


def raw_n(test: str, es: float, alpha: float, power: float, **kw) -> float:
    """Unrounded n reaching `power`, by brentq on the independent power function (lower bound just above 2)."""
    low = 2.0 + 1e-9 if test != "t_paired" else 2.0
    return float(brentq(lambda n: power_of(test, es, n, alpha, **kw) - power, low, 1e5, xtol=1e-10))
