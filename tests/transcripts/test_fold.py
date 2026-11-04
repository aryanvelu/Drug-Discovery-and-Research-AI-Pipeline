"""Folding with a shuffle test (contract 15.4, 15.8): the Altschul-Erickson shuffle, the statistics and wording.

The shuffle is checked as a property over many seeds and lengths. The statistics are checked by hand with an
injected `mfe_fn` and a stubbed ViennaRNA call, so every number is known. ViennaRNA itself is called only on
short sequences.
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter

import pytest

from bioagents.transcripts import fold as fold_module
from bioagents.transcripts.fold import (
    FoldWindowTooLongError,
    dinucleotide_counts,
    dinucleotide_shuffle,
    fold_region,
    mfe_only,
    to_rna,
)
from bioagents.transcripts.models import PREDICTION_TIER, TranscriptError
from bioagents.transcripts.tools import BANNED_WORDS, FOLD_NOTE

FORBIDDEN_WORDING = re.compile(r"\b(folds into|forms|formed|forming|the structure is|adopts)\b", re.I)


def random_rna(n: int, seed: int, alphabet: str = "ACGU") -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(alphabet) for _ in range(n))


def stub_vienna(monkeypatch, mfe: float = -10.0, ensemble: float = -11.0) -> list[str]:
    """Replace the real-sequence ViennaRNA call; returns the list of sequences it was asked to fold."""
    seen: list[str] = []

    def fake(seq: str):
        seen.append(seq)
        return "." * len(seq), mfe, ensemble, "2.7.2", 37.0

    monkeypatch.setattr(fold_module, "mfe_and_ensemble", fake)
    return seen


def scripted(values):
    """An mfe_fn returning `values` in order and recording what it was given."""
    it = iter(values)
    calls: list[str] = []

    def fn(seq: str) -> float:
        calls.append(seq)
        return float(next(it))

    fn.calls = calls  # type: ignore[attr-defined]
    return fn


# ------------------------------------------------------------------------------ the shuffle (property)


@pytest.mark.parametrize("length", [3, 4, 5, 7, 10, 23, 64, 151, 500])
def test_the_shuffle_preserves_every_dinucleotide_and_both_ends(length):
    for seed in range(40):
        seq = random_rna(length, 1000 + seed)
        shuffled = dinucleotide_shuffle(seq, random.Random(seed))
        assert len(shuffled) == len(seq)
        assert shuffled[0] == seq[0] and shuffled[-1] == seq[-1]
        assert dinucleotide_counts(shuffled) == dinucleotide_counts(seq), (seq, shuffled)
        assert Counter(shuffled) == Counter(seq)


@pytest.mark.parametrize(
    "seq",
    ["AAAAAAAAAA", "ACACACACAC", "AUGCAUGCAUGC", "GGGGGCCCCC", "AN" * 8 + "G", "ACGUN" * 9, "UUUUUA", "AAU"],
)
def test_the_shuffle_preserves_dinucleotides_on_low_complexity_and_n(seq):
    for seed in range(25):
        shuffled = dinucleotide_shuffle(seq, random.Random(seed))
        assert shuffled[0] == seq[0] and shuffled[-1] == seq[-1]
        assert dinucleotide_counts(shuffled) == dinucleotide_counts(seq)


def test_short_sequences_are_returned_unchanged():
    for seq in ("", "A", "AC"):
        assert dinucleotide_shuffle(seq, random.Random(0)) == seq


def test_the_shuffle_actually_shuffles():
    seq = random_rna(300, 3)
    outputs = {dinucleotide_shuffle(seq, random.Random(seed)) for seed in range(20)}
    assert seq not in outputs or len(outputs) > 1
    assert len(outputs) >= 18  # not one fixed permutation


def test_the_shuffle_is_reproducible_for_a_seed():
    seq = random_rna(200, 9)
    a = [dinucleotide_shuffle(seq, rng) for rng in [random.Random(5)] for _ in range(10)]
    rng = random.Random(5)
    b = [dinucleotide_shuffle(seq, rng) for _ in range(10)]
    assert a[0] == b[0]
    rng1, rng2 = random.Random(11), random.Random(11)
    assert [dinucleotide_shuffle(seq, rng1) for _ in range(10)] == [dinucleotide_shuffle(seq, rng2) for _ in range(10)]
    assert dinucleotide_shuffle(seq, random.Random(1)) != dinucleotide_shuffle(seq, random.Random(2))


# ------------------------------------------------------------------------------ seeded fold_region


def test_fold_region_is_reproducible_and_seeded(monkeypatch):
    stub_vienna(monkeypatch)
    seq = random_rna(60, 4)
    fn1, fn2, fn3 = scripted([-5.0] * 30), scripted([-5.0] * 30), scripted([-5.0] * 30)
    r1 = fold_region(seq, "utr5", window_max=800, n_shuffles=30, seed=7, mfe_fn=fn1)
    r2 = fold_region(seq, "utr5", window_max=800, n_shuffles=30, seed=7, mfe_fn=fn2)
    fold_region(seq, "utr5", window_max=800, n_shuffles=30, seed=8, mfe_fn=fn3)
    assert fn1.calls == fn2.calls  # the very same shuffles for the same seed
    assert fn1.calls != fn3.calls  # and different ones for another seed
    assert r1 == r2
    assert r1.seed == 7
    assert len(fn1.calls) == 30
    for shuffled in fn1.calls:
        assert dinucleotide_counts(shuffled) == dinucleotide_counts(seq)


def test_real_vienna_end_to_end_is_reproducible():
    seq = "GGGAAAUCCCGCGCAAAAGCGCGGGAUUUCCCUUUU"
    a = fold_region(seq, "utr3", window_max=800, n_shuffles=12, seed=3)
    b = fold_region(seq, "utr3", window_max=800, n_shuffles=12, seed=3)
    assert a == b
    assert len(a.dot_bracket) == len(seq)
    assert a.dot_bracket.count("(") == a.dot_bracket.count(")")
    assert set(a.dot_bracket) <= set("().")
    assert a.mfe_kcal_mol <= 0.0
    assert a.ensemble_free_energy_kcal_mol <= a.mfe_kcal_mol + 1e-6  # G_ensemble <= MFE
    assert a.vienna_version and a.temperature_c == pytest.approx(37.0)
    assert a.evidence_tier == PREDICTION_TIER
    assert mfe_only(seq) == pytest.approx(a.mfe_kcal_mol, abs=0.01)


# ------------------------------------------------------------------------------ the window cap


def test_a_window_over_the_cap_is_refused_before_anything_is_folded(monkeypatch):
    seen = stub_vienna(monkeypatch)
    fn = scripted([])
    with pytest.raises(FoldWindowTooLongError) as caught:
        fold_region(random_rna(801, 1), "cds", window_max=800, n_shuffles=5, seed=0, mfe_fn=fn)
    assert "801" in str(caught.value) and "800" in str(caught.value)
    assert "not truncated" in str(caught.value)
    assert seen == [] and fn.calls == []  # refused, not truncated and folded


def test_a_window_exactly_at_the_cap_is_folded_whole(monkeypatch):
    seen = stub_vienna(monkeypatch)
    seq = random_rna(800, 2)
    result = fold_region(seq, "cds", window_max=800, n_shuffles=2, seed=0, mfe_fn=scripted([-1.0, -2.0]))
    assert seen == [seq]  # the whole window, not a prefix
    assert result.length_nt == 800


def test_the_cap_counts_the_cleaned_sequence_and_t_is_read_as_u(monkeypatch):
    seen = stub_vienna(monkeypatch)
    fold_region("  acgtacgtacgt  ", "utr5", window_max=12, n_shuffles=1, seed=0, mfe_fn=scripted([-1.0]))
    assert seen == ["ACGUACGUACGU"]
    with pytest.raises(FoldWindowTooLongError):
        fold_region("ACGUACGUACGUA", "utr5", window_max=12, n_shuffles=1, seed=0, mfe_fn=scripted([-1.0]))


@pytest.mark.parametrize("seq", ["ACGUACGU", "", "ACG"])
def test_a_window_too_short_is_refused(monkeypatch, seq):
    stub_vienna(monkeypatch)
    with pytest.raises(TranscriptError, match="at least"):
        fold_region(seq, "utr5", window_max=800, n_shuffles=5, seed=0, mfe_fn=scripted([0.0] * 5))


@pytest.mark.parametrize("seq", ["ACGUACGUXACGU", "ACGU ACGUACGU", "ACGU-ACGUACGU", "ACGUACGU<b>AC"])
def test_letters_other_than_rna_are_refused(seq):
    with pytest.raises(TranscriptError):
        to_rna(seq)


def test_zero_shuffles_is_refused(monkeypatch):
    stub_vienna(monkeypatch)
    with pytest.raises(ValueError):
        fold_region(random_rna(40, 1), "utr5", window_max=800, n_shuffles=0, seed=0, mfe_fn=scripted([]))


# ------------------------------------------------------------------------------ the statistics by hand


def test_p_z_and_percentage_by_hand(monkeypatch):
    stub_vienna(monkeypatch, mfe=-10.0, ensemble=-11.5)
    shuffled = [-12.0, -10.0, -8.0, -5.0, -3.0]
    result = fold_region(random_rna(50, 5), "utr3", window_max=800, n_shuffles=5, seed=1, mfe_fn=scripted(shuffled))
    # k counts shuffles AS stable or more (MFE <= -10): -12 and -10 -> k = 2
    assert result.k_as_or_more_stable == 2
    assert result.empirical_p == 3 / 6  # exactly (k + 1) / (N + 1)
    assert result.pct_shuffles_less_stable == 60.0  # 100 * (N - k) / N
    # mean -7.6; sample variance 53.2 / 4 = 13.3; sd 3.6469; z = (-10 + 7.6) / 3.6469 = -0.658
    assert result.shuffled_mean_mfe == pytest.approx(-7.6)
    assert result.shuffled_sd_mfe == pytest.approx(3.647, abs=1e-3)
    assert result.z_score == pytest.approx(-0.658, abs=1e-3)
    assert result.z_score == pytest.approx((-10.0 - statistics.fmean(shuffled)) / statistics.stdev(shuffled), abs=1e-3)
    assert result.n_shuffles == 5
    assert result.mfe_kcal_mol == -10.0 and result.ensemble_free_energy_kcal_mol == -11.5
    assert "60.0%" in result.statement and "p = 0.5" in result.statement and "k = 2 of 5" in result.statement


@pytest.mark.parametrize(
    "shuffled, k",
    [
        ([-1.0] * 9, 0),  # every shuffle less stable: smallest p is 1 / (N + 1), never 0
        ([-20.0] * 9, 9),  # every shuffle more stable: p = 1
        ([-10.0] * 9, 9),  # ties count as "as stable"
        ([-10.0, -9.999, -10.001, -3.0, -30.0, -10.0, -1.0, -2.0, -11.0], 5),
    ],
)
def test_empirical_p_is_exactly_k_plus_one_over_n_plus_one(monkeypatch, shuffled, k):
    stub_vienna(monkeypatch, mfe=-10.0)
    result = fold_region(random_rna(40, 6), "utr5", window_max=800, n_shuffles=len(shuffled), seed=0,
                         mfe_fn=scripted(shuffled))
    assert result.k_as_or_more_stable == k
    assert result.empirical_p == (k + 1) / (len(shuffled) + 1)
    assert 0 < result.empirical_p <= 1


def test_zero_spread_gives_no_z_score_rather_than_infinity(monkeypatch):
    stub_vienna(monkeypatch, mfe=-10.0)
    result = fold_region(random_rna(40, 7), "utr5", window_max=800, n_shuffles=4, seed=0,
                         mfe_fn=scripted([-4.0] * 4))
    assert result.z_score is None and result.shuffled_sd_mfe is None
    assert result.empirical_p == 1 / 5


def test_one_shuffle_gives_no_z_score(monkeypatch):
    stub_vienna(monkeypatch, mfe=-10.0)
    result = fold_region(random_rna(40, 8), "utr5", window_max=800, n_shuffles=1, seed=0, mfe_fn=scripted([-12.0]))
    assert result.z_score is None
    assert result.empirical_p == 2 / 2


# ------------------------------------------------------------------------------ wording


def test_wording_is_predicted_structure_never_folds_into_or_forms(monkeypatch):
    stub_vienna(monkeypatch)
    result = fold_region(random_rna(40, 9), "utr5", window_max=800, n_shuffles=3, seed=0,
                         mfe_fn=scripted([-1.0, -2.0, -3.0]))
    for text in (result.statement, FOLD_NOTE):
        assert "predicted structure" in text.lower()
        assert not FORBIDDEN_WORDING.search(text), text
        assert not BANNED_WORDS.search(text), text
    assert "composition-matched" in result.statement
    assert result.evidence_tier == PREDICTION_TIER
    assert "dinucleotide" in result.shuffle_method.lower()
