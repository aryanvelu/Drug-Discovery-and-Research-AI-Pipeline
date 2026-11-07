"""Data models for agent 8's transcript data, regions and sequence statistics (contract 15.3).

Tiers (contract 15.3, 15.0): sequence facts read from Ensembl and MANE (lengths, regions, MANE status) are
`database`; everything we compute from them (percentiles, robust z-scores, CAI, ENC, Kozak scores, ORFs) is
`computational_prediction` with `derived_from = "database"`. ORFs are only ever "candidate" ORFs.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

EvidenceTier = Literal["literature", "database", "computational_prediction"]
DATABASE_TIER: EvidenceTier = "database"
PREDICTION_TIER: EvidenceTier = "computational_prediction"
DERIVED_FROM = "database"

# Owner's decision 2026-11-03: every output carries a licence and a commercial-use flag. Ensembl and NCBI
# (MANE) data are public data with no use restriction we know of.
ENSEMBL_LICENCE = "Ensembl public data (EMBL-EBI terms of use)"
MANE_LICENCE = "NCBI MANE public data (NCBI and EMBL-EBI)"
COMBINED_LICENCE = f"{ENSEMBL_LICENCE}; {MANE_LICENCE}"
COMMERCIAL_USE_OK = True

ENST_PATTERN = r"^ENST\d{11}(\.\d+)?$"
HGNC_ID_PATTERN = r"^HGNC:\d{1,7}$"
_ENST_RE = re.compile(ENST_PATTERN)


class TranscriptError(ValueError):
    """A transcript cannot be described safely (unknown id, no CDS, ambiguous region boundaries)."""


class TranscriptNotFoundError(TranscriptError):
    """The source does not list this id. That means "not found in this source", never "does not exist"."""


class TranslationMismatchError(TranscriptError):
    """Our translation of the CDS differs from Ensembl's protein: the regions cannot be trusted."""


def split_transcript_id(transcript_id: str) -> tuple[str, int | None]:
    """`ENST00000368373.8` -> (`ENST00000368373`, 8); raises TranscriptError if it is not an ENST id."""
    text = (transcript_id or "").strip()
    if not _ENST_RE.fullmatch(text):
        raise TranscriptError("transcript id must look like ENST00000368373 or ENST00000368373.8")
    stable, _, version = text.partition(".")
    return stable, int(version) if version else None


class Transcript(BaseModel):
    """One Ensembl transcript of a gene, with its MANE status (tier `database`)."""

    transcript_id: str
    version: int
    biotype: str
    is_mane_select: bool
    is_canonical: bool
    refseq_match: str | None
    length_nt: int
    cds_length_nt: int | None
    protein_id: str | None
    # Ensembl's translation length of this version (contract 17.8); None for a non-coding transcript. Code never
    # maps a length to a literature isoform name.
    protein_length_aa: int | None = None


class TranscriptRegions(BaseModel):
    """A transcript split into 5' UTR, CDS and 3' UTR, with the protein Ensembl reports (tier `database`).

    `cds` runs from the first base of the start codon through the last base of the stop codon (when the
    transcript has one). `checks` lists every guard that ran, in plain words.
    """

    transcript_id: str
    utr5: str
    cds: str
    utr3: str
    protein: str | None
    gene_model_version: str
    checks: list[str]
    # Contract 15.9: TGA read as selenocysteine only where Ensembl's protein has U (0-based codon indices),
    # and a near-cognate first codon accepted as the initiator only where Ensembl's protein starts with M.
    selenoprotein: bool = False
    sec_codons: list[int] = []
    non_atg_start: bool = False


class TranslationCheck(BaseModel):
    """Outcome of the translation guard: the check line plus what was accepted beyond the standard code."""

    line: str
    sec_codons: list[int] = []  # 0-based codon indices of TGA codons accepted as selenocysteine
    non_atg_start: bool = False


class SequenceStats(BaseModel):
    """Sequence statistics of one transcript compared with the human MANE Select background.

    The raw lengths and GC fractions are sequence facts; CAI, ENC, Kozak score, uORF counts, percentiles and
    robust z-scores are our computations (tier `computational_prediction`). A GC fraction of an empty region
    is NaN (serialised as null), never 0.
    """

    transcript_id: str
    utr5_len: int
    utr3_len: int
    utr5_gc: float
    utr3_gc: float
    cds_gc: float
    gc3: float
    cai: float | None
    enc: float | None
    uorf_count: int
    uatg_count: int
    kozak_score: float | None
    percentiles: dict[str, float]
    robust_z: dict[str, float]
    background: str
    selenoprotein: bool = False  # Sec codons were excluded from CAI, ENC and GC3 (contract 15.9)
    non_atg_start: bool = False


class Orf(BaseModel):
    """A candidate open reading frame on a sequence (tier `computational_prediction`).

    Coordinates are 1-based and inclusive on the sequence passed in; `end` is the last base of the stop codon.
    `frame` is (start - 1) % 3. `length_aa` counts codons from the start codon up to, not including, the stop.
    """

    start: int
    end: int
    frame: int
    length_aa: int
    region: Literal["utr5", "cds", "utr3", "overlapping"]
    start_codon: str
    kozak_score: float


class Background(BaseModel):
    """The human MANE Select background: per-feature reference values, CAI weights and the Kozak PWM.

    `features` holds, per feature name, the sorted values over every background transcript that passed the
    checks. `kozak_pwm` has 11 rows (positions -6..-1 then +1..+5 relative to the A of the start codon), each
    a mapping base -> log2 odds against `base_frequency`. `checksum` is the SHA-256 of everything else, so a
    cached file that was edited or cut short is detected and rebuilt.
    """

    mane_version: str
    mane_ensembl_release: str
    source_files: dict[str, str]  # file name -> sha256 of the downloaded bytes
    n_transcripts: int
    n_excluded: int
    exclusions: dict[str, int]
    features: dict[str, list[float]]
    codon_counts: dict[str, int]
    codon_weights: dict[str, float]
    base_frequency: dict[str, float]
    kozak_pwm: list[dict[str, float]] = Field(min_length=11, max_length=11)
    kozak_n_contexts: int
    n_selenoproteins: int = 0  # transcripts admitted with their selenocysteine codons excluded (contract 15.9)
    notes: list[str] = []
    checksum: str = ""

    def describe(self) -> str:
        """One line naming the background, used in every statistics output."""
        return (
            f"human MANE Select v{self.mane_version} coding background (n={self.n_transcripts} transcripts, "
            f"MANE built on Ensembl release {self.mane_ensembl_release}; {self.n_excluded} excluded by checks)"
        )
