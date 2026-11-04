"""The human MANE Select background, built once from MANE v1.5 and cached with a checksum (contract 15.3).

What goes in: every `MANE Select` row of the summary (19,363 in v1.5), its cDNA from the Ensembl RNA FASTA,
and its CDS position from the Ensembl GTF (CDS features plus the separate stop_codon feature). A transcript
is excluded, and counted by reason, when its sequence is missing, it is non-coding, the GTF and FASTA
lengths disagree, the CDS is not a whole number of codons, does not start with ATG, does not end in a stop
codon, contains an internal stop or contains a base other than A/C/G/T. Excluding them keeps the codon
weights and the Kozak matrix built only from cleanly translating coding sequences.

Measured on v1.5 (2026-11-03): 19,231 transcripts kept and 132 excluded: 70 non-coding (PVT1, RMRP, TERC,
...), 37 non-ATG starts (MYC CTG, EIF4G2 GTG, BAG1 CTG, ...), 24 internal stops (selenoproteins, TGA read
as selenocysteine) and 1 CDS not a multiple of 3. The build takes about 20 s on a laptop.

Selenoproteins (contract 15.9, piece 5.4): the MANE GTF has no Selenocysteine feature, so the background also
reads MANE's Ensembl protein FASTA. A transcript whose internal stops are all TGA, at positions where its
protein has U (and whose protein length matches the CDS), now joins the background with those codons left
out of the codon counts, CAI, ENC and GC3. Any other internal stop still excludes the transcript. If the
protein file cannot be fetched (HTTP 4xx), selenoproteins stay excluded as before and `notes` says so.
Non-ATG starts stay excluded: the Kozak matrix is built from annotated ATG start contexts.

The cache file holds the MANE version, the SHA-256 of each downloaded file and a checksum over its own
content; a file that does not match is ignored and rebuilt, never trusted.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path

from bioagents.genomics.cache import GenomicsHTTPClient, sha256_hex
from bioagents.llm.errors import LLMAuthError, LLMBadRequestError
from bioagents.transcripts.mane import (
    GTF_FILE,
    MANE_SELECT,
    CdsBounds,
    MANE_VERSION,
    PROTEIN_FASTA_FILE,
    RNA_FASTA_FILE,
    SUMMARY_FILE,
    fetch_versions,
    gunzip_text,
    parse_fasta,
    parse_gtf_cds_bounds,
    parse_protein_fasta,
    parse_summary,
    url_for,
)
from bioagents.transcripts.models import Background, TranscriptError
from bioagents.transcripts.seqstats import (
    FEATURES,
    KOZAK_DOWNSTREAM,
    KOZAK_UPSTREAM,
    STOP_CODONS,
    base_frequency,
    cai_weights,
    codon_counts,
    codons,
    kozak_pwm,
    transcript_features,
)

logger = logging.getLogger(__name__)

# `_v2`: selenoproteins admitted with Sec codons excluded (piece 5.4), so a round-1 cache is not reused.
CACHE_FILE = f"mane_v{MANE_VERSION}_background_v2.json"
NO_PROTEIN_NOTE = (
    "MANE Ensembl protein FASTA unavailable: selenoproteins were excluded (internal stop codon) instead of "
    "admitted with their selenocysteine codons left out."
)


def background_checksum(background: Background) -> str:
    """SHA-256 over the background's content (everything except the checksum itself)."""
    payload = background.model_dump_json(exclude={"checksum"})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_cached_background(cache_dir: Path) -> Background | None:
    """The cached background if present, of this MANE version and with a matching checksum; else None."""
    path = Path(cache_dir) / CACHE_FILE
    try:
        background = Background.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("cached background unreadable (%s); rebuilding", type(exc).__name__)
        return None
    if background.mane_version != MANE_VERSION or background.checksum != background_checksum(background):
        logger.warning("cached background has the wrong version or checksum; rebuilding")
        return None
    return background


def _save(background: Background, cache_dir: Path) -> None:
    """Write the background atomically, so a crash cannot leave a half-written file."""
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / CACHE_FILE
    tmp = target.with_suffix(".part")
    tmp.write_text(background.model_dump_json(), encoding="utf-8")
    tmp.replace(target)


def selenocysteine_codons(split: list[str], protein: str | None) -> list[int] | None:
    """0-based indices of internal stops that are Sec (TGA where the protein has U); None if any stop is not."""
    internal = [index for index, codon in enumerate(split[:-1]) if codon in STOP_CODONS]
    if not internal:
        return []
    if protein is None:
        return None
    sense = protein.rstrip("*")
    if len(sense) != len(split) - 1:
        return None
    if all(split[index] == "TGA" and sense[index] == "U" for index in internal):
        return internal
    return None


def _exclusion_reason(
    cdna: str | None, bounds: CdsBounds | None, protein: str | None = None
) -> tuple[str | None, list[int]]:
    """Why a MANE Select transcript cannot join the background (None if it is clean), and its Sec codons."""
    if cdna is None:
        return "no cDNA in the FASTA", []
    if bounds is None:
        return "non-coding (no CDS in the GTF)", []
    if bounds.cdna_length != len(cdna):
        return "GTF exon length differs from the FASTA", []
    cds = cdna[bounds.cds_start : bounds.cds_end]
    if not set(cdna) <= set("ACGT"):
        return "base other than A/C/G/T", []
    if len(cds) % 3:
        return "CDS length not a multiple of 3", []
    if not cds.startswith("ATG"):
        return "CDS does not start with ATG", []
    split = codons(cds)
    if split[-1] not in STOP_CODONS:
        return "CDS does not end in a stop codon", []
    sec = selenocysteine_codons(split, protein)
    if sec is None:
        return "internal stop codon", []
    return None, sec


CleanTranscript = tuple[str, str, str, list[int]]  # 5' UTR, CDS, 3' UTR, Sec codon indices


def _clean_transcripts(
    summary_text: str, fasta_text: str, gtf_text: str, protein_text: str | None = None
) -> tuple[list[CleanTranscript], Counter[str]]:
    """(5' UTR, CDS, 3' UTR, Sec codons) of every clean MANE Select transcript, and the exclusion counts."""
    selects = [row.ensembl_nuc for row in parse_summary(summary_text) if row.status == MANE_SELECT and row.ensembl_nuc]
    sequences = parse_fasta(fasta_text)
    bounds = parse_gtf_cds_bounds(gtf_text)
    proteins = parse_protein_fasta(protein_text) if protein_text is not None else {}
    clean: list[CleanTranscript] = []
    excluded: Counter[str] = Counter()
    for transcript_id in selects:
        cdna, span = sequences.get(transcript_id), bounds.get(transcript_id)
        reason, sec = _exclusion_reason(cdna, span, proteins.get(transcript_id))
        if reason is not None:
            excluded[reason] += 1
            continue
        assert cdna is not None and span is not None
        clean.append((cdna[: span.cds_start], cdna[span.cds_start : span.cds_end], cdna[span.cds_end :], sec))
    return clean, excluded


def background_from_texts(
    summary_text: str,
    fasta_text: str,
    gtf_text: str,
    *,
    source_files: dict[str, str],
    mane_ensembl_release: str,
    protein_text: str | None = None,
    notes: list[str] | None = None,
) -> Background:
    """Build the background from the decompressed MANE files (pure code, no network).

    Without `protein_text` no TGA can be read as selenocysteine, so selenoproteins are excluded.
    """
    clean, excluded = _clean_transcripts(summary_text, fasta_text, gtf_text, protein_text)
    if not clean:
        raise TranscriptError("no MANE Select transcript passed the checks; the background cannot be built")
    pooled: Counter[str] = Counter()
    for _, cds, _, sec in clean:
        pooled.update(codon_counts(cds, sec))
    weights = cai_weights(pooled)
    frequency = base_frequency(u5 + cds + u3 for u5, cds, u3, _ in clean)
    contexts = (u5[-KOZAK_UPSTREAM:] + cds[:KOZAK_DOWNSTREAM] for u5, cds, _, _ in clean if len(u5) >= KOZAK_UPSTREAM)
    pwm, n_contexts = kozak_pwm(contexts, frequency)
    columns: dict[str, list[float]] = {name: [] for name in FEATURES}
    for u5, cds, u3, sec in clean:
        for name, value in transcript_features(u5, cds, u3, weights=weights, pwm=pwm, sec_codons=sec).items():
            if value is not None and not math.isnan(value):
                columns[name].append(float(value))
    background = Background(
        mane_version=MANE_VERSION,
        mane_ensembl_release=mane_ensembl_release,
        source_files=source_files,
        n_transcripts=len(clean),
        n_excluded=sum(excluded.values()),
        exclusions=dict(sorted(excluded.items())),
        features={name: sorted(values) for name, values in columns.items()},
        codon_counts=dict(sorted(pooled.items())),
        codon_weights=dict(sorted(weights.items())),
        base_frequency=frequency,
        kozak_pwm=pwm,
        kozak_n_contexts=n_contexts,
        n_selenoproteins=sum(1 for *_, sec in clean if sec),
        notes=list(notes or []),
    )
    background.checksum = background_checksum(background)
    return background


def _fetch_proteins(http: GenomicsHTTPClient, hashes: dict[str, str], notes: list[str]) -> str | None:
    """The MANE Ensembl protein FASTA text, or None (with a note) when the server answers 4xx."""
    try:
        raw = http.get_bytes(url_for(PROTEIN_FASTA_FILE), use_cache=False)
    except (LLMBadRequestError, LLMAuthError) as exc:  # the client maps 401/403 to LLMAuthError, other 4xx here
        logger.warning("MANE protein FASTA unavailable (%s); selenoproteins stay excluded", type(exc).__name__)
        notes.append(NO_PROTEIN_NOTE)
        return None
    hashes[PROTEIN_FASTA_FILE] = sha256_hex(raw)
    return gunzip_text(raw)


def build_background(http: GenomicsHTTPClient, cache_dir: Path) -> Background:
    """The MANE Select background: loaded from `cache_dir` when valid, otherwise downloaded, built and cached."""
    cached = load_cached_background(cache_dir)
    if cached is not None:
        return cached
    versions = fetch_versions(http)
    texts: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for name in (SUMMARY_FILE, RNA_FASTA_FILE, GTF_FILE):
        # Not kept in the HTTP cache: the derived background is what is cached, the raw files are not needed again.
        raw = http.get_bytes(url_for(name), use_cache=False)
        hashes[name] = sha256_hex(raw)
        texts[name] = gunzip_text(raw)
    notes: list[str] = []
    protein_text = _fetch_proteins(http, hashes, notes)
    logger.info("building the MANE v%s background from %s", MANE_VERSION, json.dumps(hashes))
    background = background_from_texts(
        texts[SUMMARY_FILE],
        texts[RNA_FASTA_FILE],
        texts[GTF_FILE],
        source_files=hashes,
        mane_ensembl_release=versions.get("Ensembl Release", "unknown"),
        protein_text=protein_text,
        notes=notes,
    )
    _save(background, cache_dir)
    logger.info(
        "MANE background built: %d transcripts, %d excluded %s",
        background.n_transcripts, background.n_excluded, background.exclusions,
    )
    return background
