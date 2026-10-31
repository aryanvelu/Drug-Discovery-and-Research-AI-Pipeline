"""The residue-numbering guard (contract 14.1, CLAUDE.md agent-6 notes).

The research names residue numbering as the main source of silent error in structural claim checking, so
these tests pin the three real fixtures exactly: tau P10636 (758 aa, 301 = F) against isoform P10636-8
(441 aa, 301 = P); GBA1 P04062 with its 39-residue signal peptide; APOE P02649 with its 18-residue signal
peptide. Nothing may be measured unless the check returns ok=True.
"""
from __future__ import annotations

import pytest

from bioagents.structure import NumberingCheck, Protein, check_residue_numbering, fetch_protein
from bioagents.structure.numbering import STOP_MESSAGE

from . import helpers as h


@pytest.fixture
def tau(http) -> Protein:
    return fetch_protein(http, h.TAU_ID)


@pytest.fixture
def tau_2n4r(http) -> Protein:
    return fetch_protein(http, h.TAU_ISOFORM_ID)


@pytest.fixture
def gba(http) -> Protein:
    return fetch_protein(http, h.GBA_ID)


@pytest.fixture
def apoe(http) -> Protein:
    return fetch_protein(http, h.APOE_ID)


def matching_frames(check: NumberingCheck) -> list[str]:
    """Candidate frames that say the wild-type residue is actually there."""
    return [frame for frame in check.candidate_frames if "(matches)" in frame]


# --------------------------------------------------------------------------------------------------
# tau P301L: the canonical sequence must mismatch, and the 2N4R isoform must be offered
# --------------------------------------------------------------------------------------------------


def test_tau_fixture_is_the_real_one(tau, tau_2n4r):
    """758 aa with 301 = F; isoform P10636-8 is 441 aa with 301 = P (contract 14.1)."""
    assert len(tau.sequence) == 758
    assert tau.sequence[300] == "F"
    assert len(tau_2n4r.sequence) == 441
    assert tau_2n4r.sequence[300] == "P"


def test_p301l_mismatches_canonical_tau(tau):
    check = check_residue_numbering(tau, "P", 301)
    assert check.ok is False
    assert check.reason == "mismatch"
    assert check.expected == "P301"
    assert check.found == "F301"
    assert check.isoform_used == "P10636"


def test_p301l_mismatch_offers_the_2n4r_isoform_frame(tau):
    frames = check_residue_numbering(tau, "P", 301).candidate_frames
    assert any("P10636-8" in frame for frame in frames), frames
    # the frame as given must say plainly that the canonical position holds F, not P
    assert any("position 301 is F" in frame and "no match" in frame for frame in frames), frames


def test_p301l_passes_on_the_2n4r_isoform(tau_2n4r):
    check = check_residue_numbering(tau_2n4r, "P", 301)
    assert check.ok is True
    assert check.reason == "ok"
    assert check.found == "P301"
    assert check.isoform_used == "P10636-8"
    assert check.candidate_frames == []


def test_isoform_frame_points_back_at_the_canonical_sequence(tau_2n4r):
    """From the isoform, a mismatch must offer the canonical accession as the other frame to try."""
    frames = check_residue_numbering(tau_2n4r, "F", 301).candidate_frames
    assert any(frame.startswith("canonical P10636:") for frame in frames), frames
    # ...and must not offer the sequence it just used as an alternative to itself
    assert not any("isoform P10636-8" in frame for frame in frames), frames


def test_canonical_tau_passes_for_the_residue_it_really_holds(tau):
    assert check_residue_numbering(tau, "F", 301).ok is True


# --------------------------------------------------------------------------------------------------
# GBA1 N370S: legacy mature-protein numbering, 39-residue signal peptide, UniProt position 409
# --------------------------------------------------------------------------------------------------


def test_gba_signal_peptide_is_read_from_uniprot(gba):
    assert gba.signal_peptide_end == 39
    assert len(gba.sequence) == 536


def test_legacy_n370s_mismatches_uniprot_numbering(gba):
    check = check_residue_numbering(gba, "N", 370)
    assert (check.ok, check.reason) == (False, "mismatch")
    assert check.expected == "N370"
    assert check.found == "F370"


def test_gba_mature_frame_points_at_position_409(gba):
    check = check_residue_numbering(gba, "N", 370)
    good = matching_frames(check)
    assert len(good) == 1, check.candidate_frames
    assert "position 409 is N (matches)" in good[0]
    assert "39-residue signal peptide" in good[0]


def test_n409s_passes_on_uniprot_numbering(gba):
    check = check_residue_numbering(gba, "N", 409)
    assert check.ok is True and check.found == "N409"


def test_gba_offers_both_signal_peptide_directions(gba):
    """A paper may number either way, so the guard offers +39 and -39 (only +39 can match here)."""
    frames = check_residue_numbering(gba, "N", 370).candidate_frames
    assert any("add the 39-residue signal peptide" in f for f in frames), frames
    assert any("subtract 39" in f for f in frames), frames


# --------------------------------------------------------------------------------------------------
# APOE C112R: legacy mature-protein numbering, 18-residue signal peptide, UniProt position 130
# --------------------------------------------------------------------------------------------------


def test_apoe_signal_peptide_is_read_from_uniprot(apoe):
    assert apoe.signal_peptide_end == 18
    assert len(apoe.sequence) == 317


def test_legacy_c112r_mismatches_and_points_at_130(apoe):
    check = check_residue_numbering(apoe, "C", 112)
    assert (check.ok, check.reason, check.expected, check.found) == (False, "mismatch", "C112", "S112")
    good = matching_frames(check)
    assert len(good) == 1, good
    assert "position 130 is C (matches)" in good[0]
    assert "18-residue signal peptide" in good[0]


def test_c130r_passes_on_uniprot_numbering(apoe):
    assert check_residue_numbering(apoe, "C", 130).ok is True


# --------------------------------------------------------------------------------------------------
# Out of range, unknown isoform, bad wild type
# --------------------------------------------------------------------------------------------------


def test_position_past_the_end_is_out_of_range(apoe):
    check = check_residue_numbering(apoe, "C", 5000)
    assert (check.ok, check.reason) == (False, "out_of_range")
    assert check.found is None
    assert check.expected == "C5000"
    assert any("beyond the end" in frame and "317 aa" in frame for frame in check.candidate_frames)
    assert matching_frames(check) == []


@pytest.mark.parametrize("position", [1, 317])
def test_the_two_ends_of_the_sequence_are_in_range(apoe, position):
    assert check_residue_numbering(apoe, "A", position).reason == "ok"


def test_one_past_the_last_residue_is_out_of_range(apoe):
    assert check_residue_numbering(apoe, "A", 318).reason == "out_of_range"


@pytest.mark.parametrize("position", [0, -1, -317])
def test_non_positive_positions_are_out_of_range(apoe, position):
    assert check_residue_numbering(apoe, "C", position).reason == "out_of_range"


def test_unknown_isoform_is_reported_not_silently_ignored(apoe):
    check = check_residue_numbering(apoe, "C", 112, isoform="P02649-2")
    assert (check.ok, check.reason) == (False, "unknown_isoform")
    assert check.found is None, "we hold another sequence, so there is no 'found' residue to report"
    assert check.isoform_used == "P02649"
    assert check.candidate_frames[0].startswith("isoform P02649-2: fetch it")


def test_asking_for_the_isoform_we_already_hold_is_not_an_unknown_isoform(tau_2n4r):
    for requested in ("P10636-8", "p10636-8", " P10636-8 "):
        assert check_residue_numbering(tau_2n4r, "P", 301, isoform=requested).ok is True


@pytest.mark.parametrize("wild_type", ["Z", "B", "X", "U", "O", "", "  ", "PP", "p3", "*", "1", None, "ASN"])
def test_a_wild_type_that_is_not_a_standard_amino_acid_is_rejected(apoe, wild_type):
    with pytest.raises(ValueError, match="standard amino-acid"):
        check_residue_numbering(apoe, wild_type, 112)  # type: ignore[arg-type]


def test_lower_case_wild_type_letters_are_accepted(apoe):
    assert check_residue_numbering(apoe, "c", 130).ok is True
    assert check_residue_numbering(apoe, " c ", 130).ok is True


@pytest.mark.parametrize("position", [1.0, 301.5, "301", True, False, None])
def test_a_position_that_is_not_an_integer_is_rejected(apoe, position):
    with pytest.raises(ValueError, match="position must be an integer"):
        check_residue_numbering(apoe, "C", position)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
# A failed check stops the run
# --------------------------------------------------------------------------------------------------


def test_stop_message_tells_the_caller_not_to_measure():
    assert "do not measure" in STOP_MESSAGE.lower()
    assert "candidate frames" in STOP_MESSAGE
    assert "numbering" in STOP_MESSAGE.lower()


@pytest.mark.parametrize(
    "wild_type, position, isoform, reason",
    [("P", 301, None, "mismatch"), ("P", 99_999, None, "out_of_range"), ("P", 301, "P10636-9", "unknown_isoform")],
)
def test_every_failure_mode_withholds_permission_to_measure(tau, wild_type, position, isoform, reason):
    check = check_residue_numbering(tau, wild_type, position, isoform=isoform)
    assert check.reason == reason
    assert check.ok is False, "ok=True is the only result that may let a measurement go ahead"


def test_a_protein_with_no_signal_peptide_offers_no_mature_frame(tau):
    assert tau.signal_peptide_end is None
    frames = check_residue_numbering(tau, "P", 301).candidate_frames
    assert not any("signal peptide" in frame for frame in frames), frames


def test_check_never_changes_the_protein(gba):
    before = gba.model_dump()
    check_residue_numbering(gba, "N", 370)
    assert gba.model_dump() == before


def test_mismatch_is_logged_as_a_warning(gba, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="bioagents.structure.numbering")
    check_residue_numbering(gba, "N", 370)
    assert "numbering mismatch" in caplog.text
    assert "P04062" in caplog.text


def test_guard_works_on_a_hand_built_protein_without_any_http():
    """The guard is a pure function: no network, no DB, nothing but the Protein it is handed."""
    protein = Protein(
        uniprot_id="P12345", sequence="MKVNS", sequence_version=2, release="2026_03",
        isoforms=[], signal_peptide_end=None,
    )
    assert check_residue_numbering(protein, "N", 4).ok is True
    assert check_residue_numbering(protein, "N", 5).reason == "mismatch"
