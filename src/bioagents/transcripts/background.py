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
from bioagents.transcripts.mane import (
    GTF_FILE,
    MANE_SELECT,
    CdsBounds,
    MANE_VERSION,
    RNA_FASTA_FILE,
    SUMMARY_FILE,
    fetch_versions,
    gunzip_text,
    parse_fasta,
    parse_gtf_cds_bounds,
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

CACHE_FILE = f"mane_v{MANE_VERSION}_background.json"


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


def _exclusion_reason(cdna: str | None, bounds: CdsBounds | None) -> str | None:
    """Why a MANE Select transcript cannot join the background, or None if it is clean."""
    if cdna is None:
        return "no cDNA in the FASTA"
    if bounds is None:
        return "non-coding (no CDS in the GTF)"
    if bounds.cdna_length != len(cdna):
        return "GTF exon length differs from the FASTA"
    cds = cdna[bounds.cds_start : bounds.cds_end]
    if not set(cdna) <= set("ACGT"):
        return "base other than A/C/G/T"
    if len(cds) % 3:
        return "CDS length not a multiple of 3"
    if not cds.startswith("ATG"):
        return "CDS does not start with ATG"
    split = codons(cds)
    if split[-1] not in STOP_CODONS:
        return "CDS does not end in a stop codon"
    if any(codon in STOP_CODONS for codon in split[:-1]):
        return "internal stop codon"
    return None


def _clean_transcripts(
    summary_text: str, fasta_text: str, gtf_text: str
) -> tuple[list[tuple[str, str, str]], Counter[str]]:
    """(5' UTR, CDS, 3' UTR) of every clean MANE Select transcript, and the exclusion counts."""
    selects = [row.ensembl_nuc for row in parse_summary(summary_text) if row.status == MANE_SELECT and row.ensembl_nuc]
    sequences = parse_fasta(fasta_text)
    bounds = parse_gtf_cds_bounds(gtf_text)
    clean: list[tuple[str, str, str]] = []
    excluded: Counter[str] = Counter()
    for transcript_id in selects:
        cdna, span = sequences.get(transcript_id), bounds.get(transcript_id)
        reason = _exclusion_reason(cdna, span)
        if reason is not None:
            excluded[reason] += 1
            continue
        assert cdna is not None and span is not None
        clean.append((cdna[: span.cds_start], cdna[span.cds_start : span.cds_end], cdna[span.cds_end :]))
    return clean, excluded


def background_from_texts(
    summary_text: str,
    fasta_text: str,
    gtf_text: str,
    *,
    source_files: dict[str, str],
    mane_ensembl_release: str,
) -> Background:
    """Build the background from the three decompressed MANE files (pure code, no network)."""
    clean, excluded = _clean_transcripts(summary_text, fasta_text, gtf_text)
    if not clean:
        raise TranscriptError("no MANE Select transcript passed the checks; the background cannot be built")
    pooled: Counter[str] = Counter()
    for _, cds, _ in clean:
        pooled.update(codon_counts(cds))
    weights = cai_weights(pooled)
    frequency = base_frequency(u5 + cds + u3 for u5, cds, u3 in clean)
    contexts = (u5[-KOZAK_UPSTREAM:] + cds[:KOZAK_DOWNSTREAM] for u5, cds, _ in clean if len(u5) >= KOZAK_UPSTREAM)
    pwm, n_contexts = kozak_pwm(contexts, frequency)
    columns: dict[str, list[float]] = {name: [] for name in FEATURES}
    for u5, cds, u3 in clean:
        for name, value in transcript_features(u5, cds, u3, weights=weights, pwm=pwm).items():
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
    )
    background.checksum = background_checksum(background)
    return background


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
    logger.info("building the MANE v%s background from %s", MANE_VERSION, json.dumps(hashes))
    background = background_from_texts(
        texts[SUMMARY_FILE],
        texts[RNA_FASTA_FILE],
        texts[GTF_FILE],
        source_files=hashes,
        mane_ensembl_release=versions.get("Ensembl Release", "unknown"),
    )
    _save(background, cache_dir)
    logger.info(
        "MANE background built: %d transcripts, %d excluded %s",
        background.n_transcripts, background.n_excluded, background.exclusions,
    )
    return background
