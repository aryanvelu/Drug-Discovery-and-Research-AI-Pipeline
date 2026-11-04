"""Agent 8, round 1: transcript data, regions and sequence statistics (contract 15.3).

Sequence facts come from Ensembl REST and NCBI MANE v1.5 (tier `database`); everything computed from them
(percentiles, robust z-scores, CAI, ENC, Kozak scores, candidate ORFs) is `computational_prediction`. The CDS
is translated in code and must equal Ensembl's protein, or the transcript is refused (selenocysteine TGA and
near-cognate starts accepted only where Ensembl's protein says so, contract 15.9).

Round 2 (contract 15.4): predicted RNA structure with a shuffle test (`fold`), ENCORI CLIP-supported miRNA
sites and a seed-match enrichment test (`mirna`), and GTEx isoform usage across tissues (`isoforms`).
"""
from __future__ import annotations

from bioagents.transcripts.background import build_background, load_cached_background
from bioagents.transcripts.fold import FoldResult, FoldWindowTooLongError, dinucleotide_shuffle, fold_region
from bioagents.transcripts.isoforms import IsoformUsage, isoform_usage
from bioagents.transcripts.mirna import (
    MIRNA_HOSTS,
    EncoriResult,
    SeedEnrichmentResult,
    encori_interactions,
    load_mirbase,
    make_mirna_client,
    seed_enrichment,
)
from bioagents.transcripts.ensembl import TRANSCRIPT_HOSTS, ensembl_release, make_transcripts_client
from bioagents.transcripts.mane import MANE_VERSION, ManeRecord
from bioagents.transcripts.models import (
    Background,
    Orf,
    SequenceStats,
    Transcript,
    TranscriptError,
    TranscriptNotFoundError,
    TranscriptRegions,
    TranslationMismatchError,
)
from bioagents.transcripts.regions import (
    check_translation,
    gene_model_version,
    list_transcripts,
    transcript_regions,
    translation_check,
)
from bioagents.transcripts.seqstats import (
    cai,
    enc,
    find_orfs,
    flag_features,
    gc3,
    sequence_stats,
    translate,
)
from bioagents.transcripts.tools import make_transcript_tools

__all__ = [
    "MANE_VERSION",
    "MIRNA_HOSTS",
    "TRANSCRIPT_HOSTS",
    "Background",
    "EncoriResult",
    "FoldResult",
    "FoldWindowTooLongError",
    "IsoformUsage",
    "ManeRecord",
    "SeedEnrichmentResult",
    "dinucleotide_shuffle",
    "encori_interactions",
    "fold_region",
    "isoform_usage",
    "load_mirbase",
    "make_mirna_client",
    "seed_enrichment",
    "translation_check",
    "Orf",
    "SequenceStats",
    "Transcript",
    "TranscriptError",
    "TranscriptNotFoundError",
    "TranscriptRegions",
    "TranslationMismatchError",
    "build_background",
    "cai",
    "check_translation",
    "enc",
    "ensembl_release",
    "find_orfs",
    "flag_features",
    "gc3",
    "gene_model_version",
    "list_transcripts",
    "load_cached_background",
    "make_transcript_tools",
    "make_transcripts_client",
    "sequence_stats",
    "transcript_regions",
    "translate",
]
