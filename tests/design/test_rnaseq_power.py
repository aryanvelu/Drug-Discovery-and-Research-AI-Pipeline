"""Adversarial tests for the RNA-seq negative-binomial approximation (contract 19.1, piece 9.1)."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError
from scipy.stats import norm

from bioagents.design.rnaseq_power import METHOD_LABEL, rnaseq_sample_size


def formula(mu: float, phi: float, fc: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Hart et al. 2013 style normal approximation, written out independently."""
    z_a = norm.isf(alpha / 2)
    z_b = norm.isf(1 - power)
    return (z_a + z_b) ** 2 * (1 / mu + 1 / (mu * fc) + 2 * phi) / (math.log(fc) ** 2)


@pytest.mark.parametrize("mu, phi, fc, alpha, power", [
    (100.0, 0.1, 2.0, 0.05, 0.8),
    (10.0, 0.4, 1.5, 0.01, 0.9),
    (1000.0, 0.05, 0.5, 0.05, 0.8),
    (50.0, 0.2, 1.1, 0.001, 0.95),
    (5.0, 2.0, 20.0, 0.2, 0.5),
])
def test_matches_the_formula_and_rounds_up(mu, phi, fc, alpha, power):
    result = rnaseq_sample_size(mu, phi, fc, alpha, power)
    raw = formula(mu, phi, fc, alpha, power)
    assert result.n_per_group_unrounded == pytest.approx(raw, rel=1e-9)
    assert result.n_per_group == max(math.ceil(raw), 2)
    assert result.n_total == 2 * result.n_per_group
    assert result.log2_fold_change == pytest.approx(math.log2(fc))
    assert result.evidence_tier == "computational_prediction"


def test_known_value():
    # (1.959964 + 0.841621)^2 * (0.01 + 0.005 + 0.2) / ln(2)^2 = 7.8489 * 0.215 / 0.480453 = 3.5124
    result = rnaseq_sample_size(100.0, 0.1, 2.0)
    assert result.n_per_group_unrounded == pytest.approx(3.5124, abs=1e-3)
    assert result.n_per_group == 4


def test_label_says_approximation_not_simulation():
    result = rnaseq_sample_size(100.0, 0.1, 2.0)
    assert "approximation, not a simulation" in result.method
    assert result.method == METHOD_LABEL
    assert "approximation, not a simulation" in METHOD_LABEL


def test_minimum_two_per_group_with_note():
    result = rnaseq_sample_size(100_000.0, 0.001, 20.0, 0.2, 0.5)
    assert result.n_per_group_unrounded < 2
    assert result.n_per_group == 2
    assert any("minimum" in note for note in result.notes)


def test_down_regulation_is_symmetric_in_log_space_except_mean_term():
    up = rnaseq_sample_size(100.0, 0.1, 2.0)
    down = rnaseq_sample_size(100.0, 0.1, 0.5)
    assert down.n_per_group_unrounded == pytest.approx(formula(100.0, 0.1, 0.5))
    assert down.n_per_group >= up.n_per_group  # mu2 = mu/2 is noisier


def test_sensitivity_rows_scale_the_log_fold_change():
    result = rnaseq_sample_size(100.0, 0.1, 2.0)
    assert [row.multiplier for row in result.sensitivity] == [0.5, 0.75, 1.0, 1.25]
    for row in result.sensitivity:
        assert row.fold_change == pytest.approx(2.0 ** row.multiplier)
        assert row.n_per_group == max(math.ceil(formula(100.0, 0.1, row.fold_change)), 2)
    assert result.sensitivity[2].n_per_group == result.n_per_group


@pytest.mark.parametrize("kwargs", [
    {"mean_count": 4.99}, {"mean_count": 100_001.0}, {"mean_count": float("nan")}, {"mean_count": float("inf")},
    {"dispersion": 0.0009}, {"dispersion": 2.01}, {"dispersion": 0.0}, {"dispersion": float("nan")},
    {"fold_change": 1.0}, {"fold_change": 1.05}, {"fold_change": 0.95}, {"fold_change": 20.01},
    {"fold_change": 1 / 20.01}, {"fold_change": 0.0}, {"fold_change": -2.0}, {"fold_change": float("inf")},
    {"alpha": 0.0}, {"alpha": 0.21}, {"power": 0.49}, {"power": 0.995},
])
def test_refuses_outside_the_ranges(kwargs):
    args = {"mean_count": 100.0, "dispersion": 0.1, "fold_change": 2.0, "alpha": 0.05, "power": 0.8, **kwargs}
    with pytest.raises(ValidationError):
        rnaseq_sample_size(**args)


@pytest.mark.parametrize("fc", [1.1, 1 / 1.1, 20.0, 1 / 20.0])
def test_boundary_fold_changes_accepted(fc):
    assert rnaseq_sample_size(100.0, 0.1, fc).n_per_group >= 2


def test_notes_state_the_limits():
    notes = " ".join(rnaseq_sample_size(100.0, 0.1, 2.0).notes)
    assert "One gene" in notes
    assert "multiple-testing" in notes
    assert "technical" in notes
