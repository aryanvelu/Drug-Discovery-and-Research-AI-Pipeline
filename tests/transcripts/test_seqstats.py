"""Hand-computed checks of the sequence statistics (contract 15.3): GC, GC3, CAI, ENC, Kozak, percentiles.

Every expected number below is worked out by hand in the comment beside it, on sequences short enough to
check on paper, so a test cannot pass by agreeing with the code's own arithmetic.
"""
from __future__ import annotations

import math

import pytest

from bioagents.transcripts.models import SequenceStats, TranscriptError
from bioagents.transcripts.seqstats import (
    ENC_MAX,
    GENETIC_CODE,
    MAD_CONSISTENCY,
    STOP_CODONS,
    annotated_kozak_score,
    cai,
    cai_weights,
    clean_sequence,
    codon_counts,
    empirical_percentile,
    enc,
    flag_features,
    gc3,
    gc_fraction,
    kozak_context,
    kozak_pwm,
    kozak_score,
    robust_z,
    translate,
    uatg_count,
)

UNIFORM = {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
LOG2_TWO_THIRDS = math.log2(2 / 3)


def cds_of(*codon_list: str) -> str:
    """ATG + the codons + TAA."""
    return "ATG" + "".join(codon_list) + "TAA"


# ------------------------------------------------------------------------------- the genetic code


def test_the_standard_genetic_code_is_table_one():
    assert len(GENETIC_CODE) == 64
    assert STOP_CODONS == {"TAA", "TAG", "TGA"}
    assert GENETIC_CODE["ATG"] == "M"
    assert GENETIC_CODE["TGG"] == "W"
    assert GENETIC_CODE["TGA"] == "*"  # never U: selenocysteine is not in table 1
    assert GENETIC_CODE["CTG"] == "L"
    assert GENETIC_CODE["AGA"] == "R"
    assert GENETIC_CODE["AGC"] == "S"
    assert GENETIC_CODE["ATA"] == "I"
    assert sum(1 for aa in GENETIC_CODE.values() if aa != "*") == 61


def test_translate_handles_rna_lower_case_and_n():
    assert translate("augGCCaaauaa") == "MAK*"
    assert translate("ATGNNNAAA") == "MXK"


def test_translate_refuses_a_cds_that_is_not_whole_codons():
    with pytest.raises(TranscriptError, match="not a multiple of 3"):
        translate("ATGGCCAA")


@pytest.mark.parametrize("bad", ["ATGXAA", "ATG-GCC", "ATG GCC", "ATG\nGCC"])
def test_clean_sequence_rejects_anything_but_acgtun(bad):
    with pytest.raises(TranscriptError):
        clean_sequence(bad)


# ------------------------------------------------------------------------------------ GC and GC3


@pytest.mark.parametrize("seq", ["", "N", "NNNN"])
def test_gc_of_an_empty_region_is_nan_never_zero(seq):
    value = gc_fraction(seq)
    assert math.isnan(value)


def test_gc_counts_only_acgt_bases():
    assert gc_fraction("GCAT") == 0.5
    assert gc_fraction("GGNN") == 1.0  # N is not in the denominator
    assert gc_fraction("AAAT") == 0.0  # a real zero is still zero


def test_gc3_excludes_the_terminal_stop():
    # ATG GCC AAA | TAG: thirds G, C, A -> 2/3. With the stop it would be G, C, A, G -> 3/4.
    assert gc3("ATGGCCAAATAG") == pytest.approx(2 / 3)
    # ATG AAA | TAA: thirds G, A -> 1/2 (with the stop: 1/3).
    assert gc3("ATGAAATAA") == pytest.approx(0.5)


def test_gc3_keeps_the_last_codon_when_it_is_not_a_stop():
    # ATG GCC: thirds G, C -> 1.0 (an incomplete 3' end has no stop to drop)
    assert gc3("ATGGCC") == 1.0


def test_gc3_with_no_sense_codon_is_nan():
    assert math.isnan(gc3("TAA"))
    assert math.isnan(gc3(""))


# ------------------------------------------------------------------------------------------- CAI


def test_cai_is_the_geometric_mean_of_the_weights():
    # Weighted codons GCC (1.0), GCA (0.25), AAA (0.5): (1 * 0.25 * 0.5) ** (1/3) = 0.125 ** (1/3) = 0.5.
    # ATG has no weight and is skipped; the terminal TAA must not count even though it has a weight here.
    weights = {"GCC": 1.0, "GCA": 0.25, "AAA": 0.5, "AAG": 1.0, "TAA": 0.001}
    assert cai(cds_of("GCC", "GCA", "AAA"), weights) == pytest.approx(0.5)


def test_cai_is_none_when_no_codon_has_a_weight():
    weights = cai_weights({"GCC": 3})
    assert "ATG" not in weights and "TGG" not in weights
    assert cai("ATGTGGTAA", weights) is None


def test_cai_weights_are_relative_to_the_most_used_synonym_with_a_half_count_pseudocount():
    weights = cai_weights({"GCC": 4, "GCA": 2})
    assert weights["GCC"] == 1.0
    assert weights["GCA"] == 0.5
    assert weights["GCG"] == pytest.approx(0.5 / 4)  # never seen: 0.5 pseudocount over the top count 4
    assert weights["GCT"] == pytest.approx(0.125)
    assert weights["AAA"] == weights["AAG"] == 1.0  # a family never seen: all 0.5 -> all 1.0
    for no_synonym in ("ATG", "TGG", "TAA", "TAG", "TGA"):
        assert no_synonym not in weights


def test_codon_counts_skip_the_terminal_stop():
    counts = codon_counts("ATGGCCGCCTAA")
    assert counts == {"ATG": 1, "GCC": 2}


# ------------------------------------------------------------------------------------------- ENC


def test_enc_of_one_codon_per_amino_acid_is_twenty():
    # Every amino acid seen twice with one codon: F = (2 * 1 - 1) / (2 - 1) = 1 in every class.
    # ENC = 2 + 9/1 + 1/1 + 5/1 + 3/1 = 20.
    cds = cds_of("AAA", "AAA", "ATT", "ATT", "GCC", "GCC", "CTG", "CTG")
    assert enc(cds) == pytest.approx(20.0)


def test_enc_ignores_an_amino_acid_seen_only_once():
    # Same as above plus one Asp (n = 1): F is undefined for Asp, so it is skipped -> still 20.
    cds = cds_of("AAA", "AAA", "ATT", "ATT", "GCC", "GCC", "CTG", "CTG", "GAT")
    assert enc(cds) == pytest.approx(20.0)


def test_enc_averages_f_within_a_degeneracy_class():
    # 2-fold: Lys AAA x2 -> F = 1; Glu GAA x2 + GAG x1 -> sum p^2 = 4/9 + 1/9 = 5/9, F = (3 * 5/9 - 1) / 2 = 1/3.
    # F2 = (1 + 1/3) / 2 = 2/3 -> 9 / (2/3) = 13.5.  ENC = 2 + 13.5 + 1 + 5 + 3 = 24.5.
    cds = cds_of("AAA", "AAA", "GAA", "GAA", "GAG", "ATT", "ATT", "GCC", "GCC", "CTG", "CTG")
    assert enc(cds) == pytest.approx(24.5)


def test_enc_uses_wrights_rule_when_isoleucine_is_missing():
    # F2 = 1 (Lys AAA x2). F4: Ala GCC x3 + GCA x1 -> sum p^2 = 0.5625 + 0.0625 = 0.625,
    # F = (4 * 0.625 - 1) / 3 = 0.5. F6 = 1 (Leu CTG x2). No Ile: F3 = (F2 + F4) / 2 = 0.75.
    # ENC = 2 + 9/1 + 1/0.75 + 5/0.5 + 3/1 = 2 + 9 + 1.3333 + 10 + 3 = 25.3333.
    cds = cds_of("AAA", "AAA", "GCC", "GCC", "GCC", "GCA", "CTG", "CTG")
    assert enc(cds) == pytest.approx(25 + 1 / 3)


@pytest.mark.parametrize(
    "codon_list",
    [
        ("AAA", "AAA", "ATT", "ATT", "GCC", "GCC"),  # no 6-fold amino acid (no Leu, Arg, Ser)
        ("ATT", "ATT", "GCC", "GCC", "CTG", "CTG"),  # no 2-fold amino acid
        ("AAA", "AAA", "ATT", "ATT", "CTG", "CTG"),  # no 4-fold amino acid
        (),  # nothing at all
    ],
)
def test_enc_is_none_when_a_whole_class_is_missing(codon_list):
    assert enc(cds_of(*codon_list)) is None


def test_enc_is_none_when_a_class_average_is_not_positive():
    # Lys AAA x1 + AAG x1: sum p^2 = 0.5, F = (2 * 0.5 - 1) / 1 = 0 -> 9 / 0 is undefined.
    cds = cds_of("AAA", "AAG", "ATT", "ATT", "GCC", "GCC", "CTG", "CTG")
    assert enc(cds) is None


def test_enc_is_capped_at_61():
    # F2: Lys AAA x2 + AAG x1 -> 1/3 -> 9 / (1/3) = 27.
    # F4: Ala GCC x2, GCA, GCG, GCT -> sum p^2 = 7/25, F = (5 * 7/25 - 1) / 4 = 0.1 -> 5 / 0.1 = 50.
    # F3 = F6 = 1. Uncapped ENC = 2 + 27 + 1 + 50 + 3 = 83 > 61.
    cds = cds_of("AAA", "AAA", "AAG", "GCC", "GCC", "GCA", "GCG", "GCT", "ATT", "ATT", "CTG", "CTG")
    assert enc(cds) == ENC_MAX == 61.0


# -------------------------------------------------------------------- percentile and robust z


def test_empirical_percentile_is_mid_rank():
    values = [1.0, 2.0, 2.0, 3.0]
    assert empirical_percentile(values, 2.0) == 50.0  # (1 below + 2 equal / 2) / 4
    assert empirical_percentile(values, 3.0) == 87.5  # (3 + 0.5) / 4
    assert empirical_percentile(values, 1.0) == 12.5  # (0 + 0.5) / 4
    assert empirical_percentile(values, 0.0) == 0.0
    assert empirical_percentile(values, 10.0) == 100.0
    assert empirical_percentile(values, 2.5) == 75.0  # between values: 3 below, none equal


def test_empirical_percentile_of_an_empty_background_raises():
    with pytest.raises(ValueError):
        empirical_percentile([], 1.0)


def test_robust_z_uses_the_median_and_1_4826_mad():
    # median 3; |x - 3| = 2, 1, 0, 1, 97 -> MAD 1; z(5) = 2 / 1.4826.
    assert MAD_CONSISTENCY == 1.4826
    assert robust_z([1, 2, 3, 4, 100], 5) == pytest.approx(2 / 1.4826)
    assert robust_z([1, 2, 3, 4, 100], 3) == 0.0


def test_robust_z_is_none_when_the_mad_is_zero():
    # mostly-zero features such as uORF counts: median 0, MAD 0 -> undefined, never infinite
    assert robust_z([0, 0, 0, 1], 5) is None
    assert robust_z([2.0, 2.0, 2.0], 2.0) is None


# ----------------------------------------------------------------------------------------- Kozak


def test_kozak_pwm_is_log2_odds_with_a_plus_one_pseudocount():
    # Two complete contexts (the N one and the short one are skipped): per position the observed base has
    # (2 + 1) / (2 + 4) = 0.5 -> log2(0.5 / 0.25) = 1; the others (0 + 1) / 6 -> log2((1/6) / 0.25) = log2(2/3).
    contexts = ["AAAAAAATGAA", "AAAAAAATGAA", "NAAAAAATGAA", "AAAA"]
    pwm, used = kozak_pwm(contexts, UNIFORM)
    assert used == 2
    assert len(pwm) == 11
    assert pwm[0]["A"] == pytest.approx(1.0)
    assert pwm[0]["C"] == pytest.approx(LOG2_TWO_THIRDS)
    assert pwm[7]["T"] == pytest.approx(1.0)
    assert pwm[7]["A"] == pytest.approx(LOG2_TWO_THIRDS)


def test_kozak_pwm_scores_against_the_background_base_frequency():
    frequency = {"A": 0.4, "C": 0.2, "G": 0.2, "T": 0.2}
    pwm, _ = kozak_pwm(["AAAAAAATGAA"], frequency)
    # one context: observed (1 + 1) / 5 = 0.4; A: log2(0.4 / 0.4) = 0; C unobserved: log2(0.2 / 0.2) = 0
    assert pwm[0]["A"] == pytest.approx(0.0)
    assert pwm[0]["C"] == pytest.approx(0.0)
    assert pwm[7]["T"] == pytest.approx(math.log2(0.4 / 0.2))


def test_kozak_pwm_without_any_complete_context_raises():
    with pytest.raises(ValueError):
        kozak_pwm(["NNNNNNATGAA", "ATG"], UNIFORM)


def test_kozak_score_sums_the_matrix_and_n_contributes_zero():
    pwm, _ = kozak_pwm(["AAAAAAATGAA", "AAAAAAATGAA"], UNIFORM)
    assert kozak_score("AAAAAAATGAA", pwm) == pytest.approx(11.0)
    # C at positions -6..-1 and +4, +5: 8 x log2(2/3); A, T, G of the start codon: 3 x 1.
    assert kozak_score("CCCCCCATGCC", pwm) == pytest.approx(3 + 8 * LOG2_TWO_THIRDS)
    assert kozak_score("NAAAAAATGAA", pwm) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        kozak_score("AAAATGAA", pwm)


def test_kozak_context_pads_with_n_off_the_sequence():
    assert kozak_context("ATGTAA", 0) == "NNNNNNATGTA"
    assert kozak_context("CCATG", 2) == "NNNNCCATGNN"


def test_annotated_kozak_score_needs_six_nt_of_5_utr():
    pwm, _ = kozak_pwm(["AAAAAAATGAA"], UNIFORM)
    assert annotated_kozak_score("AAAAA", "ATGAATAA", pwm) is None
    assert annotated_kozak_score("AAAAAA", "ATGAATAA", pwm) is not None
    assert annotated_kozak_score("AANAAA", "ATGAATAA", pwm) is None  # an N in the context: incomplete


def test_uatg_count_counts_every_frame_and_overlaps():
    assert uatg_count("ATGATG") == 2
    assert uatg_count("CATGCATGA") == 2
    assert uatg_count("") == 0


# ----------------------------------------------------------------------------------------- flags


def stats_with(percentiles: dict[str, float]) -> SequenceStats:
    return SequenceStats(
        transcript_id="ENST00000000001.3", utr5_len=1, utr3_len=1, utr5_gc=0.5, utr3_gc=0.5, cds_gc=0.5,
        gc3=0.5, cai=None, enc=None, uorf_count=0, uatg_count=0, kozak_score=None, percentiles=percentiles,
        robust_z={}, background="test",
    )


def test_flags_are_strictly_outside_the_5th_and_95th_percentiles():
    stats = stats_with({"utr5_len": 5.0, "utr3_len": 95.0, "cds_gc": 4.99, "gc3": 95.01, "cai": 50.0})
    flags = flag_features(stats, (5.0, 95.0))
    assert len(flags) == 2
    assert any(flag.startswith("cds_gc is below the 5th percentile") for flag in flags)
    assert any(flag.startswith("gc3 is above the 95th percentile") for flag in flags)
    assert not any(flag.startswith(("utr5_len", "utr3_len", "cai")) for flag in flags)


def test_flags_at_the_extremes():
    flags = flag_features(stats_with({"utr5_len": 0.0, "utr3_len": 100.0}), (5.0, 95.0))
    assert len(flags) == 2


@pytest.mark.parametrize("bounds", [(95.0, 5.0), (5.0, 5.0), (-1.0, 95.0), (5.0, 101.0)])
def test_flag_bounds_are_checked(bounds):
    with pytest.raises(ValueError):
        flag_features(stats_with({}), bounds)
