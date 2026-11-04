"""Candidate ORFs (contract 15.3): 1-based inclusive coordinates, longest per stop, three frames, regions.

The three-frame sequence used throughout, indexed 0-based:

    0         1
    01234567890123456789
    ATGTAACATGTGACATGTAG
    ^ATG  ^frame-1 ATG at 7, TGA at 10
       ^TAA      ^frame-2 ATG at 14, TAG at 17

ORFs (0-based, end-exclusive): [0, 6) frame 0, [7, 13) frame 1, [14, 20) frame 2; each one codon long.
"""
from __future__ import annotations

import math

import pytest

from bioagents.transcripts.seqstats import find_orfs, kozak_pwm, upstream_orfs

THREE_FRAMES = "ATGTAACATGTGACATGTAG"
UNIFORM = {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}


def spans(orfs):
    return [(orf.start, orf.end, orf.frame, orf.length_aa) for orf in orfs]


def test_coordinates_are_one_based_and_inclusive_with_end_on_the_last_stop_base():
    # CC ATG AAA TAG CC: ATG at 1-based 3..5, stop TAG at 1-based 9..11.
    orfs = find_orfs("CCATGAAATAGCC", min_aa=1)
    assert spans(orfs) == [(3, 11, 2, 2)]
    assert orfs[0].start_codon == "ATG"
    seq = "CCATGAAATAGCC"
    assert seq[orfs[0].start - 1 : orfs[0].start + 2] == "ATG"
    assert seq[orfs[0].end - 3 : orfs[0].end] == "TAG"


def test_orfs_are_found_in_all_three_frames():
    orfs = find_orfs(THREE_FRAMES, min_aa=1)
    assert spans(orfs) == [(1, 6, 0, 1), (8, 13, 1, 1), (15, 20, 2, 1)]


def test_only_the_longest_orf_per_stop_is_kept():
    # ATG ATG AAA TAA: both ATGs share the stop; only the upstream one (3 codons) is reported.
    orfs = find_orfs("ATGATGAAATAA", min_aa=1)
    assert spans(orfs) == [(1, 12, 0, 3)]


def test_a_start_after_an_in_frame_stop_begins_a_new_orf():
    # ATG TAA ATG AAA TGA: two ORFs in frame 0, each ending at its own stop.
    orfs = find_orfs("ATGTAAATGAAATGA", min_aa=1)
    assert spans(orfs) == [(1, 6, 0, 1), (7, 15, 0, 2)]


@pytest.mark.parametrize("seq", ["ATGAAAAAA", "ATGAAATA", "CCCATG", "ATG", "", "CCCCCC"])
def test_no_orf_runs_past_the_end_of_the_sequence(seq):
    assert find_orfs(seq, min_aa=1) == []


def test_every_orf_lies_inside_the_sequence():
    seq = "ATGAAATAGATGCCCATGTTTTGAATG" * 3 + "ATGAAA"
    for orf in find_orfs(seq, min_aa=1, starts=("ATG", "CTG", "GTG", "TTG", "ACG")):
        assert 1 <= orf.start < orf.end <= len(seq)
        assert (orf.end - orf.start + 1) % 3 == 0
        assert seq[orf.end - 3 : orf.end] in {"TAA", "TAG", "TGA"}
        assert orf.frame == (orf.start - 1) % 3
        assert orf.length_aa == (orf.end - orf.start + 1) // 3 - 1


def test_min_aa_filters_by_codons_before_the_stop():
    assert find_orfs(THREE_FRAMES, min_aa=2) == []
    assert len(find_orfs("ATGATGAAATAA", min_aa=3)) == 1
    assert find_orfs("ATGATGAAATAA", min_aa=4) == []


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "10", None])
def test_min_aa_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError):
        find_orfs(THREE_FRAMES, min_aa=bad)


# ------------------------------------------------------------------------------- start codons


def test_alternative_start_codons_only_when_requested():
    assert find_orfs("CTGAAATAA", min_aa=1) == []
    orfs = find_orfs("CTGAAATAA", min_aa=1, starts=("CTG",))
    assert spans(orfs) == [(1, 9, 0, 2)]
    assert orfs[0].start_codon == "CTG"


def test_start_codons_are_case_insensitive_and_deduplicated():
    orfs = find_orfs("CTGAAATAA", min_aa=1, starts=("ctg", "CTG"))
    assert len(orfs) == 1


@pytest.mark.parametrize("starts", [("AAA",), ("ATG", "TAA"), (), ("AT",), ("ATG|CTG",), (".TG",)])
def test_disallowed_start_codons_are_refused(starts):
    with pytest.raises(ValueError):
        find_orfs("ATGAAATAA", min_aa=1, starts=starts)


# ------------------------------------------------------------------------------------ regions


def test_region_labels_relative_to_the_cds():
    # cds = [6, 13): [0,6) ends exactly at the CDS start -> utr5; [7,13) inside -> cds; [14,20) after -> utr3
    orfs = find_orfs(THREE_FRAMES, min_aa=1, cds_bounds=(6, 13))
    assert [orf.region for orf in orfs] == ["utr5", "cds", "utr3"]


def test_region_overlapping_when_an_orf_crosses_a_cds_boundary():
    # cds = [3, 10): [0,6) crosses its start; [7,13) crosses its end; [14,20) after -> utr3
    orfs = find_orfs(THREE_FRAMES, min_aa=1, cds_bounds=(3, 10))
    assert [orf.region for orf in orfs] == ["overlapping", "overlapping", "utr3"]


def test_without_cds_bounds_every_orf_is_labelled_utr5():
    assert {orf.region for orf in find_orfs(THREE_FRAMES, min_aa=1)} == {"utr5"}


@pytest.mark.parametrize("bounds", [(5, 3), (-1, 4), (0, 21)])
def test_invalid_cds_bounds_are_refused(bounds):
    with pytest.raises(ValueError):
        find_orfs(THREE_FRAMES, min_aa=1, cds_bounds=bounds)


# ---------------------------------------------------------------------------------- Kozak on ORFs


def test_orf_kozak_score_is_nan_without_a_matrix():
    orfs = find_orfs(THREE_FRAMES, min_aa=1)
    assert all(math.isnan(orf.kozak_score) for orf in orfs)


def test_orf_kozak_positions_off_the_sequence_contribute_zero():
    pwm, _ = kozak_pwm(["AAAAAAATGAA", "AAAAAAATGAA"], UNIFORM)
    orfs = find_orfs("ATGTAA", min_aa=1, kozak_pwm=pwm)
    # context NNNNNN ATG TA: A, T, G of the start match (3 x 1), T at +4 does not (log2(2/3)), A at +5 does (1)
    assert orfs[0].kozak_score == pytest.approx(4 + math.log2(2 / 3))


# --------------------------------------------------------------------------------------- uORFs


def test_uorfs_exclude_in_frame_extensions_of_the_cds():
    # 5' UTR "ATGCCC" in frame with the CDS "ATGAAATAA": the upstream ATG reaches the annotated stop,
    # so it is an N-terminal extension, not a uORF.
    cdna = "ATGCCC" + "ATGAAATAA"
    assert upstream_orfs(cdna, 6, 15) == []
    # an out-of-frame uATG with its own stop is a uORF
    cdna = "CATGTAGC" + "ATGAAATAA"
    assert upstream_orfs(cdna, 8, 17) == [(1, 7)]
