"""The residue-numbering guard (contract section 14.1, CLAUDE.md agent-6 notes).

Residue numbering is the main source of silent error in structural claim checking: papers use legacy
numbering, mature-protein numbering or a non-canonical isoform. This check must pass before anything is
measured. On a mismatch it returns candidate frames and the run stops until the paper's own numbering
statement is cited.

Fixtures from research/01-structure-and-variants.md (live UniProt, 2026-10-29):

* tau P10636 canonical is 758 aa with residue 301 = F, while isoform P10636-8 (2N4R, 441 aa) has 301 = P,
  so "P301L" is 2N4R numbering.
* GBA1 P04062 has a 39-residue signal peptide: UniProt 409 = N and 370 = F, so legacy "N370S" is N409S.
* APOE P02649 has an 18-residue signal peptide: UniProt 130 = C and 112 = S, so legacy "C112R" is C130R.
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel

from bioagents.structure.sources import STANDARD_AMINO_ACIDS, Protein

logger = logging.getLogger(__name__)

STOP_MESSAGE = (
    "Numbering check failed: do not measure anything. Try one of the candidate frames, or cite the "
    "paper's own statement of which sequence and numbering it used."
)


class NumberingCheck(BaseModel):
    """Whether the paper's wild-type residue really sits at that position of the sequence we hold."""

    ok: bool
    reason: Literal["ok", "mismatch", "unknown_isoform", "out_of_range"]
    expected: str | None = None
    found: str | None = None
    candidate_frames: list[str] = []
    isoform_used: str


def _residue_at(sequence: str, position: int) -> str | None:
    """The one-letter residue at a 1-based position, or None when the position is outside the sequence."""
    if position < 1 or position > len(sequence):
        return None
    return sequence[position - 1]


def _frame_line(label: str, protein: Protein, position: int, wild_type: str) -> str | None:
    """One candidate-frame description, or None when the position falls outside the sequence."""
    residue = _residue_at(protein.sequence, position)
    if residue is None:
        return None
    verdict = "matches" if residue == wild_type else f"no match, that position is {residue}"
    return f"{label}: {protein.uniprot_id} position {position} is {residue} ({verdict})"


def _candidate_frames(protein: Protein, wild_type: str, position: int) -> list[str]:
    """Numbering frames worth trying: the canonical sequence, mature-protein offsets, named isoforms."""
    frames: list[str] = []
    canonical = _frame_line(
        f"as given, against the sequence we hold ({len(protein.sequence)} aa)", protein, position, wild_type
    )
    frames.append(
        canonical
        if canonical is not None
        else (
            f"as given: position {position} is beyond the end of {protein.uniprot_id} "
            f"({len(protein.sequence)} aa)"
        )
    )
    offset = protein.signal_peptide_end
    if offset:
        # A paper numbering the mature protein omits the signal peptide, so UniProt sits `offset` higher.
        shifted = _frame_line(
            f"mature-protein numbering (add the {offset}-residue signal peptide)",
            protein, position + offset, wild_type,
        )
        if shifted is not None:
            frames.append(shifted)
        back = _frame_line(
            f"reverse of mature-protein numbering (subtract {offset})", protein, position - offset, wild_type
        )
        if back is not None:
            frames.append(back)
    for isoform in protein.isoforms:
        if isoform.upper() == protein.uniprot_id.upper():
            continue  # that is the sequence this check already used
        frames.append(
            f"isoform {isoform}: fetch it with fetch_protein and re-check "
            f"(this check used {protein.uniprot_id})"
        )
    base = protein.uniprot_id.split("-")[0]
    if base != protein.uniprot_id:
        frames.append(f"canonical {base}: fetch it with fetch_protein and re-check")
    return frames


def check_residue_numbering(
    protein: Protein, wild_type: str, position: int, *, isoform: str | None = None
) -> NumberingCheck:
    """Check that `wild_type` really is the residue at `position` of this protein's sequence.

    `ok=True` is the only result that allows a measurement to go ahead. A mismatch, an out-of-range
    position or a request for an isoform other than the one held returns `ok=False` plus candidate
    frames (canonical, mature-protein offset, named isoforms) for the caller to try.
    """
    residue = (wild_type or "").strip().upper()
    if len(residue) != 1 or residue not in STANDARD_AMINO_ACIDS:
        raise ValueError(f"wild_type must be one standard amino-acid letter, not {wild_type!r}")
    if isinstance(position, bool) or not isinstance(position, int):
        raise ValueError("position must be an integer")
    expected = f"{residue}{position}"
    requested = (isoform or "").strip().upper()
    if requested and requested != protein.uniprot_id.upper():
        # We hold one sequence only; checking another isoform means fetching it first.
        logger.info("numbering check asked for isoform %s but holds %s", requested, protein.uniprot_id)
        frames = [f"isoform {requested}: fetch it with fetch_protein and re-check", *_candidate_frames(protein, residue, position)]
        return NumberingCheck(
            ok=False, reason="unknown_isoform", expected=expected, found=None,
            candidate_frames=frames, isoform_used=protein.uniprot_id,
        )
    found_residue = _residue_at(protein.sequence, position)
    if found_residue is None:
        return NumberingCheck(
            ok=False, reason="out_of_range", expected=expected, found=None,
            candidate_frames=_candidate_frames(protein, residue, position), isoform_used=protein.uniprot_id,
        )
    if found_residue == residue:
        return NumberingCheck(
            ok=True, reason="ok", expected=expected, found=f"{found_residue}{position}",
            candidate_frames=[], isoform_used=protein.uniprot_id,
        )
    logger.warning(
        "numbering mismatch: %s position %d is %s, the claim says %s",
        protein.uniprot_id, position, found_residue, expected,
    )
    return NumberingCheck(
        ok=False, reason="mismatch", expected=expected, found=f"{found_residue}{position}",
        candidate_frames=_candidate_frames(protein, residue, position), isoform_used=protein.uniprot_id,
    )
