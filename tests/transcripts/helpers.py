"""Builders for the transcript tests: synthetic transcripts, fake Ensembl REST, and small MANE v1.5 files.

Every sequence here is tiny and written so the expected numbers can be worked out by hand. The standard set:

* T1 `ENST00000000001.3` (gene ENSG00000000001, HGNC:1111, TST1), MANE Select:
  5' UTR `CCATGACCTAGCCACC` (16 nt, one uATG at 0-based 2 with an in-frame TAG at 8: one 2-codon uORF),
  CDS `ATGGCCAAAGAACTGTAA` (M A K E L *, 18 nt), 3' UTR `GCGCGCAAAA` (10 nt).
* T2 `ENST00000000002.1` (gene ENSG00000000002, HGNC:2222, TST2), MANE Select:
  5' UTR `GCA` (3 nt, too short for a Kozak context), CDS `ATGGGCTGGTGA` (M G W *), 3' UTR `CCC`.
* T3..T10 are MANE Select rows that the background must exclude, one per reason; T11 is a MANE Plus
  Clinical row with a clean sequence that must not enter the background at all.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from typing import Any

import httpx

from bioagents.transcripts.mane import GTF_FILE, PROTEIN_FASTA_FILE, README_FILE, RNA_FASTA_FILE, SUMMARY_FILE
from bioagents.transcripts.seqstats import translate
from tests.genomics.helpers import Router, hgnc_docs, hgnc_gene, json_response, text_response

__all__ = ["Router", "hgnc_docs", "hgnc_gene", "json_response", "text_response"]

MANE_DIR = "ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/release_1.5/"
ENSEMBL_RELEASE = 116
MANE_ENSEMBL_RELEASE = "113"
GENE_MODEL_VERSION = f"Ensembl release {ENSEMBL_RELEASE}; MANE v1.5 (built on Ensembl release {MANE_ENSEMBL_RELEASE})"

SUMMARY_HEADER = "\t".join(
    [
        "#NCBI_GeneID", "Ensembl_Gene", "HGNC_ID", "symbol", "name", "RefSeq_nuc", "RefSeq_prot",
        "Ensembl_nuc", "Ensembl_prot", "MANE_status", "GRCh38_chr", "chr_start", "chr_end", "chr_strand",
    ]
)
README_TEXT = f"MANE Version\t1.5\nEnsembl Release\t{MANE_ENSEMBL_RELEASE}\n"

T1_UTR5 = "CCATGACCTAGCCACC"
T1_CDS = "ATGGCCAAAGAACTGTAA"
T1_UTR3 = "GCGCGCAAAA"
T2_UTR5 = "GCA"
T2_CDS = "ATGGGCTGGTGA"
T2_UTR3 = "CCC"


@dataclass
class FakeTranscript:
    """One transcript as Ensembl REST would describe it, plus what MANE files would hold for it."""

    stable_id: str
    version: int
    utr5: str
    cds: str
    utr3: str
    gene_id: str = "ENSG00000000001"
    protein: str | None = None  # default: our own translation without the stop
    biotype: str = "protein_coding"
    coding: bool = True
    is_canonical: int = 1
    lookup_length: int | None = None  # override the cDNA length the lookup reports
    seq_versions: dict[str, int] = field(default_factory=dict)  # override `version` per sequence type
    cdna_override: str | None = None  # serve a different cDNA than utr5 + cds + utr3
    has_stop: bool = True  # whether the GTF annotates a stop_codon feature
    gtf_exon_extra: int = 0  # extra nt on the GTF exon (length disagreement with the FASTA)

    @property
    def cdna(self) -> str:
        return self.cdna_override if self.cdna_override is not None else self.utr5 + self.cds + self.utr3

    @property
    def versioned(self) -> str:
        return f"{self.stable_id}.{self.version}"

    @property
    def protein_id(self) -> str:
        return "ENSP" + self.stable_id[4:]

    @property
    def ensembl_protein(self) -> str:
        if self.protein is not None:
            return self.protein
        return translate(self.cds).rstrip("*")

    def record(self) -> dict[str, Any]:
        """The `/lookup/id/{ENST}?expand=1` body: one exon at 1001.., translation span including the stop."""
        start = 1001
        length = len(self.utr5 + self.cds + self.utr3)
        out: dict[str, Any] = {
            "object_type": "Transcript",
            "id": self.stable_id,
            "version": self.version,
            "biotype": self.biotype,
            "is_canonical": self.is_canonical,
            "length": self.lookup_length if self.lookup_length is not None else len(self.cdna),
            "Parent": self.gene_id,
            "Exon": [{"start": start, "end": start + length - 1, "object_type": "Exon"}],
        }
        if self.coding:
            t_start = start + len(self.utr5)
            out["Translation"] = {
                "id": self.protein_id,
                "version": 1,
                "start": t_start,
                "end": t_start + len(self.cds) - 1,
                "length": len(self.ensembl_protein),
            }
        return out

    def sequence(self, seq_type: str) -> dict[str, Any] | None:
        """The `/sequence/id/{ENST}?type=...` body, or None (Ensembl answers 400)."""
        if seq_type == "cdna":
            return {"id": self.stable_id, "seq": self.cdna, "version": self.seq_versions.get("cdna", self.version),
                    "molecule": "dna"}
        if not self.coding:
            return None
        if seq_type == "cds":
            return {"id": self.stable_id, "seq": self.cds, "version": self.seq_versions.get("cds", self.version),
                    "molecule": "dna"}
        if seq_type == "protein":
            return {"id": self.protein_id, "seq": self.ensembl_protein, "version": 1, "molecule": "protein"}
        return None


def t1(**overrides: Any) -> FakeTranscript:
    values: dict[str, Any] = dict(stable_id="ENST00000000001", version=3, utr5=T1_UTR5, cds=T1_CDS, utr3=T1_UTR3)
    values.update(overrides)
    return FakeTranscript(**values)


def t2(**overrides: Any) -> FakeTranscript:
    values: dict[str, Any] = dict(
        stable_id="ENST00000000002", version=1, utr5=T2_UTR5, cds=T2_CDS, utr3=T2_UTR3, gene_id="ENSG00000000002"
    )
    values.update(overrides)
    return FakeTranscript(**values)


def bad_request() -> httpx.Response:
    """Ensembl's answer for an id it does not list."""
    return json_response({"error": "ID not found"}, status=400)


class FakeEnsembl:
    """A stand-in for rest.ensembl.org: lookup (genes and transcripts), sequence, and /info/software."""

    def __init__(self, *transcripts: FakeTranscript, release: int = ENSEMBL_RELEASE) -> None:
        self.transcripts = {t.stable_id: t for t in transcripts}
        self.extra_gene_transcripts: dict[str, list[dict[str, Any]]] = {}
        self.release = release

    def add(self, transcript: FakeTranscript) -> FakeEnsembl:
        self.transcripts[transcript.stable_id] = transcript
        return self

    def lookup(self, request: httpx.Request) -> httpx.Response:
        stable = request.url.path.rstrip("/").rsplit("/", 1)[-1]
        if stable.startswith("ENSG"):
            members = [t.record() for t in self.transcripts.values() if t.gene_id == stable]
            members += self.extra_gene_transcripts.get(stable, [])
            if not members:
                return bad_request()
            return json_response({"object_type": "Gene", "id": stable, "version": 5, "Transcript": members})
        transcript = self.transcripts.get(stable)
        return json_response(transcript.record()) if transcript is not None else bad_request()

    def seq(self, request: httpx.Request) -> httpx.Response:
        stable = request.url.path.rstrip("/").rsplit("/", 1)[-1]
        transcript = self.transcripts.get(stable)
        payload = transcript.sequence(request.url.params.get("type", "")) if transcript is not None else None
        return json_response(payload) if payload is not None else bad_request()

    def routes(self) -> dict[str, Any]:
        return {
            "rest.ensembl.org/info/software": lambda request: json_response({"release": self.release}),
            "rest.ensembl.org/lookup/id/": self.lookup,
            "rest.ensembl.org/sequence/id/": self.seq,
        }


# ------------------------------------------------------------------------------------------- MANE files


def mane_row(
    transcript: str,
    *,
    hgnc_id: str = "HGNC:1111",
    symbol: str = "TST1",
    ensembl_gene: str = "ENSG00000000001.5",
    status: str = "MANE Select",
    refseq: str = "NM_000001.1",
    gene_number: int = 1,
) -> str:
    """One tab-separated row of the MANE summary table."""
    return "\t".join(
        [
            f"GeneID:{gene_number}", ensembl_gene, hgnc_id, symbol, f"{symbol} test gene", refseq,
            refseq.replace("NM_", "NP_"), transcript, "ENSP" + transcript[4:], status, "1", "1001", "2000", "+",
        ]
    )


def summary_text(*rows: str, header: str = SUMMARY_HEADER) -> str:
    return "\n".join([header, *rows]) + "\n"


def standard_rows() -> list[str]:
    """MANE rows for the standard set: T1, T2 clean; T3..T10 to be excluded; T11 Plus Clinical."""
    rows = [
        mane_row("ENST00000000001.3"),
        mane_row("ENST00000000002.1", hgnc_id="HGNC:2222", symbol="TST2", ensembl_gene="ENSG00000000002.1",
                 refseq="NM_000002.1", gene_number=2),
    ]
    for number in range(3, 11):
        rows.append(
            mane_row(f"ENST000000000{number:02d}.1", hgnc_id=f"HGNC:{number}{number}", symbol=f"TST{number}",
                     ensembl_gene=f"ENSG000000000{number:02d}.1", refseq=f"NM_0000{number:02d}.1",
                     gene_number=number)
        )
    rows.append(mane_row("ENST00000000011.1", status="MANE Plus Clinical", refseq="NM_000011.1"))
    return rows


@dataclass
class ManeEntry:
    """A transcript as it appears in the MANE Ensembl FASTA and GTF."""

    versioned: str
    utr5: str
    cds: str
    utr3: str
    in_fasta: bool = True
    coding: bool = True
    has_stop: bool = True
    exon_extra: int = 0

    @property
    def cdna(self) -> str:
        return self.utr5 + self.cds + self.utr3


def standard_entries() -> list[ManeEntry]:
    """The FASTA/GTF content of the standard set (see the module docstring)."""
    return [
        ManeEntry("ENST00000000001.3", T1_UTR5, T1_CDS, T1_UTR3),
        ManeEntry("ENST00000000002.1", T2_UTR5, T2_CDS, T2_UTR3),
        ManeEntry("ENST00000000003.1", "AAAAAA", "CTGGCCTAA", "A"),  # non-ATG start
        # internal TGA: excluded unless the protein FASTA has U there (contract 15.9); the standard protein
        # FASTA gives T4 no protein, so it stays excluded
        ManeEntry("ENST00000000004.1", "AAAAAA", "ATGTGAGCCTAA", "A"),  # internal stop
        ManeEntry("ENST00000000005.1", "AAAAAA", "ATGGCCTAA", "A", in_fasta=False),  # missing from the FASTA
        ManeEntry("ENST00000000006.1", "AAAAAAAAAACCCC", "", "", coding=False),  # non-coding
        ManeEntry("ENST00000000007.1", "AAAAAA", "ATGGCCAATAA", "A"),  # 11 nt CDS
        ManeEntry("ENST00000000008.1", "AAAAAA", "ATGGCCTAA", "A", exon_extra=5),  # GTF length differs
        ManeEntry("ENST00000000009.1", "AAAAAA", "ATGGCCTAA", "AN"),  # N base
        ManeEntry("ENST00000000010.1", "AAAAAA", "ATGGCCAAA", "CCC", has_stop=False),  # no stop codon
        ManeEntry("ENST00000000011.1", "GGGGGGGG", "ATGAAGTAA", "TTTT"),  # Plus Clinical, clean
    ]


EXPECTED_EXCLUSIONS = {
    "CDS does not end in a stop codon": 1,
    "CDS does not start with ATG": 1,
    "CDS length not a multiple of 3": 1,
    "GTF exon length differs from the FASTA": 1,
    "base other than A/C/G/T": 1,
    "internal stop codon": 1,
    "no cDNA in the FASTA": 1,
    "non-coding (no CDS in the GTF)": 1,
}


def fasta_text(entries: list[ManeEntry], width: int = 7) -> str:
    """MANE-style FASTA, wrapped at `width` so the parser must join lines."""
    lines: list[str] = []
    for entry in entries:
        if not entry.in_fasta:
            continue
        lines.append(f">{entry.versioned} cdna chromosome:GRCh38:1:1001:2000:1 gene_symbol:X")
        seq = entry.cdna.lower()  # lower case on purpose: the parser must upper-case
        lines.extend(seq[i : i + width] for i in range(0, len(seq), width))
    return "\n".join(lines) + "\n"


def _gtf_line(feature: str, start: int, end: int, transcript: str, strand: str = "+") -> str:
    attributes = f'gene_id "ENSG_X"; transcript_id "{transcript}"; gene_name "X";'
    return "\t".join(["chr1", "MANE", feature, str(start), str(end), ".", strand, ".", attributes])


def gtf_text(entries: list[ManeEntry]) -> str:
    """GENCODE-style GTF, plus strand, one exon per transcript; CDS excludes the stop codon."""
    lines = ["#!genome-build GRCh38"]
    for entry in entries:
        start = 1001
        lines.append(_gtf_line("transcript", start, start + len(entry.cdna) - 1, entry.versioned))
        lines.append(_gtf_line("exon", start, start + len(entry.cdna) - 1 + entry.exon_extra, entry.versioned))
        if entry.coding and entry.cds:
            cds_start = start + len(entry.utr5)
            coding_len = len(entry.cds) - (3 if entry.has_stop else 0)
            lines.append(_gtf_line("start_codon", cds_start, cds_start + 2, entry.versioned))
            lines.append(_gtf_line("CDS", cds_start, cds_start + coding_len - 1, entry.versioned))
            if entry.has_stop:
                stop_start = cds_start + coding_len
                lines.append(_gtf_line("stop_codon", stop_start, stop_start + 2, entry.versioned))
    return "\n".join(lines) + "\n"


def standard_texts() -> tuple[str, str, str]:
    """(summary, FASTA, GTF) of the standard set, decompressed."""
    entries = standard_entries()
    return summary_text(*standard_rows()), fasta_text(entries), gtf_text(entries)


def gz(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"), mtime=0)


def bytes_response(body: bytes) -> httpx.Response:
    return httpx.Response(200, content=body, headers={"content-type": "application/octet-stream"})


def protein_fasta_text(proteins: dict[str, str], width: int = 5) -> str:
    """MANE-style Ensembl protein FASTA (`>ENSP... pep ... transcript:ENST... ...`), wrapped at `width`."""
    lines: list[str] = []
    for transcript, protein in proteins.items():
        lines.append(f">ENSP{transcript[4:]} pep chromosome:GRCh38:1:1001:2000:1 gene:ENSG_X transcript:{transcript} "
                     "gene_biotype:protein_coding")
        lines.extend(protein[i : i + width] for i in range(0, len(protein), width))
    return "\n".join(lines) + "\n"


def standard_proteins() -> dict[str, str]:
    """Proteins of the clean standard transcripts only (T1, T2, T11). T4 has none, so it stays excluded."""
    return {"ENST00000000001.3": "MAKEL", "ENST00000000002.1": "MGW", "ENST00000000011.1": "MK"}


def mane_routes(
    *,
    summary: str | None = None,
    fasta: str | None = None,
    gtf: str | None = None,
    readme: str = README_TEXT,
    protein: Any = None,
) -> dict[str, Any]:
    """Routes for the pinned MANE release directory; files default to the standard set, gzipped.

    `protein` is the protein FASTA text (default: `standard_proteins()`), or an httpx.Response to answer with
    instead (for example a 404).
    """
    std_summary, std_fasta, std_gtf = standard_texts()
    if isinstance(protein, httpx.Response):
        protein_route: Any = protein
    else:
        protein_body = protein if protein is not None else protein_fasta_text(standard_proteins())
        protein_route = lambda request: bytes_response(gz(protein_body))  # noqa: E731
    return {
        MANE_DIR + README_FILE: text_response(readme),
        MANE_DIR + SUMMARY_FILE: lambda request: bytes_response(gz(summary if summary is not None else std_summary)),
        MANE_DIR + RNA_FASTA_FILE: lambda request: bytes_response(gz(fasta if fasta is not None else std_fasta)),
        MANE_DIR + GTF_FILE: lambda request: bytes_response(gz(gtf if gtf is not None else std_gtf)),
        MANE_DIR + PROTEIN_FASTA_FILE: protein_route,
    }


def hgnc_routes(*docs: dict[str, Any]) -> dict[str, Any]:
    """HGNC `fetch/hgnc_id` answering with the given documents (none: HGNC does not list the id)."""
    return {
        "rest.genenames.org/fetch/": json_response(hgnc_docs(*docs)),
        # previous-symbol and alias searches (tried after a failed fetch) find nothing
        "rest.genenames.org/search/": json_response(hgnc_docs()),
    }


def tst1_hgnc(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = dict(symbol="TST1", hgnc_id="HGNC:1111", ensembl_id="ENSG00000000001",
                                  prev_symbol=None, alias_symbol=None)
    values.update(overrides)
    return hgnc_gene(**values)
