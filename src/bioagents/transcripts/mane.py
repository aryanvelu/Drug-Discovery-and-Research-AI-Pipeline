"""NCBI MANE v1.5: the summary table, the Ensembl RNA FASTA and the Ensembl GTF (contract 15.3).

Verified live on 2026-11-03 from the directory listing (rule 10; no file name is guessed):

* `https://ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/release_1.5/` is the pinned release directory (the
  `current/` directory holds the same v1.5 files today, but would move silently at the next release).
* `MANE.GRCh38.v1.5.summary.txt.gz` (1.1 MB): tab-separated, header `#NCBI_GeneID Ensembl_Gene HGNC_ID symbol
  name RefSeq_nuc RefSeq_prot Ensembl_nuc Ensembl_prot MANE_status GRCh38_chr chr_start chr_end chr_strand`;
  19,363 `MANE Select` rows and 74 `MANE Plus Clinical` rows; ids are versioned (`ENST00000368373.8`).
* `MANE.GRCh38.v1.5.ensembl_rna.fna.gz` (23,100,298 bytes, under the client's 32 MB cap): one cDNA per
  transcript, header `>ENST00000263100.8 cdna chromosome:... gene_symbol:A1BG ...`, 19,437 records.
* `MANE.GRCh38.v1.5.ensembl_genomic.gtf.gz` (8,634,035 bytes): GENCODE-style GTF with `exon`, `CDS`,
  `start_codon`, `stop_codon` and `UTR` features; `CDS` excludes the stop codon, which is its own feature.
* `README_versions.txt`: `MANE Version 1.5`, `Ensembl Release 116` (tab-separated key/value lines).
"""
from __future__ import annotations

import gzip
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient

logger = logging.getLogger(__name__)

MANE_VERSION = "1.5"
MANE_BASE = f"https://ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/release_{MANE_VERSION}"
SUMMARY_FILE = f"MANE.GRCh38.v{MANE_VERSION}.summary.txt.gz"
RNA_FASTA_FILE = f"MANE.GRCh38.v{MANE_VERSION}.ensembl_rna.fna.gz"
GTF_FILE = f"MANE.GRCh38.v{MANE_VERSION}.ensembl_genomic.gtf.gz"
# Verified live 2026-11-03 (piece 5.4): 7,966,056 bytes, 19,367 records, header
# `>ENSP00000263100.2 pep ... transcript:ENST00000263100.8 ...`; selenoproteins carry U (29 sequences). The
# GTF has no Selenocysteine feature, so this is how the background learns which TGA codons are Sec.
PROTEIN_FASTA_FILE = f"MANE.GRCh38.v{MANE_VERSION}.ensembl_protein.faa.gz"
README_FILE = "README_versions.txt"

MANE_SELECT = "MANE Select"
MANE_PLUS_CLINICAL = "MANE Plus Clinical"
_SUMMARY_COLUMNS = (
    "#NCBI_GeneID", "Ensembl_Gene", "HGNC_ID", "symbol", "name", "RefSeq_nuc", "RefSeq_prot",
    "Ensembl_nuc", "Ensembl_prot", "MANE_status",
)


class ManeRecord(BaseModel):
    """One row of the MANE summary: a gene's MANE transcript in RefSeq and Ensembl."""

    ncbi_gene_id: str
    ensembl_gene: str  # versioned
    hgnc_id: str
    symbol: str
    refseq_nuc: str
    refseq_prot: str
    ensembl_nuc: str  # versioned ENST
    ensembl_prot: str
    status: str

    @property
    def stable_transcript_id(self) -> str:
        """The Ensembl transcript id without its version."""
        return self.ensembl_nuc.split(".", 1)[0]

    @property
    def transcript_version(self) -> int | None:
        """The Ensembl transcript version MANE names, or None if the id carries none."""
        _, _, version = self.ensembl_nuc.partition(".")
        return int(version) if version.isdigit() else None


def url_for(file_name: str) -> str:
    """Download URL of one file of the pinned MANE release."""
    if file_name not in (SUMMARY_FILE, RNA_FASTA_FILE, GTF_FILE, PROTEIN_FASTA_FILE, README_FILE):
        raise ValueError(f"not a MANE file this module reads: {file_name!r}")
    return f"{MANE_BASE}/{file_name}"


def gunzip_text(raw: bytes) -> str:
    """Decompress a gzip body (or pass plain text through) and decode it as UTF-8."""
    data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    return data.decode("utf-8", errors="replace")


def parse_versions(text: str) -> dict[str, str]:
    """`README_versions.txt` as a mapping, e.g. {"MANE Version": "1.5", "Ensembl Release": "116"}."""
    versions: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("\t")
        if sep and key.strip():
            versions[key.strip()] = value.strip()
    return versions


def fetch_versions(http: GenomicsHTTPClient) -> dict[str, str]:
    """The release README of the pinned MANE release; raises if it does not say this release's version."""
    # Never cached: get_text caches before any check, so a wrong or garbled README would stick (contract 15.10).
    versions = parse_versions(http.get_text(url_for(README_FILE), use_cache=False))
    if versions.get("MANE Version") != MANE_VERSION:
        raise ValueError(f"MANE README reports version {versions.get('MANE Version')!r}, expected {MANE_VERSION}")
    return versions


def parse_summary(text: str) -> list[ManeRecord]:
    """Rows of the MANE summary table; raises ValueError if the header is not the verified one."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("MANE summary is empty")
    header = lines[0].split("\t")
    if tuple(header[: len(_SUMMARY_COLUMNS)]) != _SUMMARY_COLUMNS:
        raise ValueError("MANE summary header is not the expected one; refusing to guess the columns")
    records: list[ManeRecord] = []
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) < len(_SUMMARY_COLUMNS):
            continue
        records.append(
            ManeRecord(
                ncbi_gene_id=cells[0].removeprefix("GeneID:"),
                ensembl_gene=cells[1],
                hgnc_id=cells[2],
                symbol=cells[3],
                refseq_nuc=cells[5],
                refseq_prot=cells[6],
                ensembl_nuc=cells[7],
                ensembl_prot=cells[8],
                status=cells[9],
            )
        )
    return records


def fetch_summary(http: GenomicsHTTPClient) -> list[ManeRecord]:
    """The MANE summary rows (the body is cached by the HTTP client)."""
    return parse_summary(gunzip_text(http.get_bytes(url_for(SUMMARY_FILE))))


def records_for_gene(records: Iterable[ManeRecord], hgnc_id: str) -> list[ManeRecord]:
    """Every MANE row (Select and Plus Clinical) of one gene, by HGNC id."""
    return [record for record in records if record.hgnc_id == hgnc_id]


def mane_select_for_gene(records: Iterable[ManeRecord], hgnc_id: str) -> ManeRecord | None:
    """The gene's MANE Select row, or None when MANE v1.5 has none (not found in this source)."""
    selects = [r for r in records_for_gene(records, hgnc_id) if r.status == MANE_SELECT]
    if len(selects) > 1:
        raise ValueError(f"MANE lists {len(selects)} MANE Select transcripts for {hgnc_id}; refusing to pick one")
    return selects[0] if selects else None


def records_by_transcript(records: Iterable[ManeRecord]) -> dict[str, ManeRecord]:
    """MANE rows keyed by the stable (unversioned) Ensembl transcript id."""
    return {record.stable_transcript_id: record for record in records if record.ensembl_nuc}


def parse_fasta(text: str) -> dict[str, str]:
    """FASTA records keyed by the first word of the header (the versioned ENST id), sequences upper-cased."""
    sequences: dict[str, str] = {}
    current: str | None = None
    chunks: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if current is not None:
                sequences[current] = "".join(chunks).upper()
            words = line[1:].split()
            current = words[0] if words else None
            chunks = []
        elif current is not None:
            chunks.append(line.strip())
    if current is not None:
        sequences[current] = "".join(chunks).upper()
    return sequences


def parse_protein_fasta(text: str) -> dict[str, str]:
    """Ensembl protein FASTA records keyed by the versioned ENST id named in each header (`transcript:ENST...`)."""
    proteins: dict[str, str] = {}
    current: str | None = None
    chunks: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if current is not None:
                proteins[current] = "".join(chunks).upper()
            current = next((w.removeprefix("transcript:") for w in line[1:].split() if w.startswith("transcript:")), None)
            chunks = []
        elif current is not None:
            chunks.append(line.strip())
    if current is not None:
        proteins[current] = "".join(chunks).upper()
    return proteins


@dataclass
class _GtfTranscript:
    """Genomic features of one transcript, collected from the GTF."""

    strand: str = ""
    exons: list[tuple[int, int]] = field(default_factory=list)
    cds: list[tuple[int, int]] = field(default_factory=list)
    stop: list[tuple[int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class CdsBounds:
    """Where the CDS sits on a transcript's cDNA: 0-based, end-exclusive, stop codon included if annotated."""

    cdna_length: int
    cds_start: int
    cds_end: int
    has_stop_codon: bool


def _attribute(attributes: str, key: str) -> str | None:
    """The value of `key "value";` in a GTF attribute column."""
    marker = f'{key} "'
    at = attributes.find(marker)
    if at < 0:
        return None
    start = at + len(marker)
    end = attributes.find('"', start)
    return attributes[start:end] if end > start else None


def _collect_gtf(text: str) -> dict[str, _GtfTranscript]:
    """Exons, CDS pieces and stop codons per versioned transcript id."""
    transcripts: dict[str, _GtfTranscript] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 9 or cols[2] not in ("exon", "CDS", "stop_codon"):
            continue
        transcript_id = _attribute(cols[8], "transcript_id")
        if transcript_id is None:
            continue
        entry = transcripts.setdefault(transcript_id, _GtfTranscript())
        entry.strand = cols[6]
        span = (int(cols[3]), int(cols[4]))
        {"exon": entry.exons, "CDS": entry.cds, "stop_codon": entry.stop}[cols[2]].append(span)
    return transcripts


def _transcript_offset(exons: list[tuple[int, int]], strand: str, position: int) -> int:
    """0-based cDNA index of a genomic position, walking the exons in transcript order."""
    ordered = sorted(exons, key=lambda span: span[0], reverse=strand == "-")
    offset = 0
    for start, end in ordered:
        if start <= position <= end:
            return offset + (position - start if strand == "+" else end - position)
        offset += end - start + 1
    raise ValueError("genomic position is not inside any exon")


def parse_gtf_cds_bounds(text: str) -> dict[str, CdsBounds]:
    """CDS position on the cDNA for every coding transcript in the GTF, keyed by versioned transcript id."""
    bounds: dict[str, CdsBounds] = {}
    for transcript_id, entry in _collect_gtf(text).items():
        if not entry.cds or not entry.exons or entry.strand not in ("+", "-"):
            continue
        coding = entry.cds + entry.stop
        if entry.strand == "+":
            first, last = min(s for s, _ in entry.cds), max(e for _, e in coding)
        else:
            first, last = max(e for _, e in entry.cds), min(s for s, _ in coding)
        try:
            start = _transcript_offset(entry.exons, entry.strand, first)
            end = _transcript_offset(entry.exons, entry.strand, last) + 1
        except ValueError:
            logger.warning("GTF CDS of %s lies outside its exons; skipped", transcript_id)
            continue
        bounds[transcript_id] = CdsBounds(
            cdna_length=sum(e - s + 1 for s, e in entry.exons),
            cds_start=start,
            cds_end=end,
            has_stop_codon=bool(entry.stop),
        )
    return bounds
