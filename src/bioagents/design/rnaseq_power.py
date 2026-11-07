"""RNA-seq sample size for one gene by a negative-binomial approximation (contract 19.1, piece 9.1).

This is an **approximation, not a simulation (no RnaSeqSampleSize/PROPER)**. It uses the normal
approximation to a Wald test of the log fold change between two groups of negative-binomial counts, after
Hart et al. 2013 (J Comput Biol): with Var(count) = mu + phi mu^2, the variance of a group's log mean is
about (1/mu + phi) / n, so

    n per group = (z_{1-alpha/2} + z_{power})^2 * (1/mu1 + 1/mu2 + 2 phi) / (ln FC)^2,  mu2 = mu1 * FC.

It covers one gene, at one normalised mean count and one dispersion, and assumes equal library sizes and
equal group sizes. It does not correct for testing thousands of genes: pass a per-gene alpha for that.
Inputs outside the ranges where the approximation is reasonable are refused. n is rounded up.
"""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import norm

COMPUTATIONAL_TIER = "computational_prediction"
METHOD_LABEL = "approximation, not a simulation (no RnaSeqSampleSize/PROPER)"
FORMULA = "n = (z_{1-alpha/2} + z_power)^2 * (1/mu1 + 1/mu2 + 2*phi) / ln(FC)^2, mu2 = mu1*FC"
MEAN_COUNT_MIN = 5.0
MEAN_COUNT_MAX = 100_000.0
DISPERSION_MIN = 0.001
DISPERSION_MAX = 2.0
FOLD_CHANGE_MIN = 1.1  # or its reciprocal; smaller changes are below what the approximation resolves
FOLD_CHANGE_MAX = 20.0
ALPHA_MAX = 0.2
POWER_MIN = 0.5
POWER_MAX = 0.99
MIN_N = 2
SENSITIVITY_MULTIPLIERS: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25)
NOTES: tuple[str, ...] = (
    "One gene only, at the given normalised mean count and dispersion; equal library sizes and equal groups assumed.",
    "No multiple-testing correction is applied: for a genome-wide screen pass a per-gene alpha.",
    "Dispersion (phi) is the negative-binomial dispersion, the squared biological coefficient of variation; "
    "human tissue is often 0.1-0.4, cell lines lower. It is the input that moves n most.",
    "Sensitivity table: the same calculation at 0.5x, 0.75x, 1x and 1.25x the log fold change.",
    "n counts biological replicates per group; technical replicates (re-sequencing one library) do not add to n.",
)


class RnaSeqPowerError(ValueError):
    """The approximation could not give a finite sample size for these inputs."""


class RnaSeqPowerRequest(BaseModel):
    """Inputs for one gene: control-group mean count, dispersion, fold change, alpha and power."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mean_count: float = Field(ge=MEAN_COUNT_MIN, le=MEAN_COUNT_MAX)
    dispersion: float = Field(ge=DISPERSION_MIN, le=DISPERSION_MAX)
    fold_change: float = Field(ge=1 / FOLD_CHANGE_MAX, le=FOLD_CHANGE_MAX)
    alpha: float = Field(gt=0, le=ALPHA_MAX)
    power: float = Field(ge=POWER_MIN, le=POWER_MAX)

    @model_validator(mode="after")
    def _check_fold_change(self) -> RnaSeqPowerRequest:
        for name in ("mean_count", "dispersion", "fold_change", "alpha", "power"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be a finite number")
        if 1 / FOLD_CHANGE_MIN < self.fold_change < FOLD_CHANGE_MIN:
            raise ValueError(
                f"fold_change must be >= {FOLD_CHANGE_MIN} or <= 1/{FOLD_CHANGE_MIN}; "
                "smaller changes are outside what this approximation resolves"
            )
        return self


class RnaSeqSensitivityRow(BaseModel):
    """The calculation at a multiple of the log fold change."""

    multiplier: float
    fold_change: float
    n_per_group: int


class RnaSeqPowerResult(BaseModel):
    """n per group for one gene, with the method label, formula and limits stated."""

    status: Literal["ok"] = "ok"
    method: str = METHOD_LABEL
    formula: str = FORMULA
    mean_count: float
    dispersion: float
    fold_change: float
    log2_fold_change: float
    alpha: float
    power: float
    n_per_group: int  # rounded up, at least 2
    n_per_group_unrounded: float
    n_total: int
    sensitivity: list[RnaSeqSensitivityRow]
    notes: list[str]
    evidence_tier: Literal["computational_prediction"] = COMPUTATIONAL_TIER


def _raw_n(mean_count: float, dispersion: float, fold_change: float, alpha: float, power: float) -> float:
    """Unrounded n per group from the formula; raises if it is not a finite positive number."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    variance = 1 / mean_count + 1 / (mean_count * fold_change) + 2 * dispersion
    n = float(z**2 * variance / math.log(fold_change) ** 2)
    if not math.isfinite(n) or n <= 0:
        raise RnaSeqPowerError(f"the approximation gave n = {n}, which is not a usable sample size")
    return n


def _rounded(n: float) -> int:
    """n rounded up, never below the minimum of 2 per group."""
    return max(math.ceil(n), MIN_N)


def rnaseq_sample_size(
    mean_count: float, dispersion: float, fold_change: float, alpha: float = 0.05, power: float = 0.8,
) -> RnaSeqPowerResult:
    """n per group to detect a fold change in one gene (negative-binomial approximation, not a simulation)."""
    request = RnaSeqPowerRequest(mean_count=mean_count, dispersion=dispersion, fold_change=fold_change,
                                 alpha=alpha, power=power)
    raw = _raw_n(request.mean_count, request.dispersion, request.fold_change, request.alpha, request.power)
    n = _rounded(raw)
    notes = list(NOTES)
    if raw < MIN_N:
        notes.append(f"The approximation gave n = {raw}; the minimum of {MIN_N} per group is used instead.")
    rows = []
    log_fc = math.log(request.fold_change)
    for multiplier in SENSITIVITY_MULTIPLIERS:
        fc = math.exp(log_fc * multiplier)
        rows.append(RnaSeqSensitivityRow(
            multiplier=multiplier, fold_change=fc,
            n_per_group=_rounded(_raw_n(request.mean_count, request.dispersion, fc, request.alpha, request.power)),
        ))
    return RnaSeqPowerResult(
        mean_count=request.mean_count, dispersion=request.dispersion, fold_change=request.fold_change,
        log2_fold_change=math.log2(request.fold_change), alpha=request.alpha, power=request.power,
        n_per_group=n, n_per_group_unrounded=raw, n_total=2 * n, sensitivity=rows, notes=notes,
    )
