"""miRNA sites: ENCORI CLIP-supported interactions and a seed-match enrichment test (contract 15.4).

Two separate outputs, never merged:

1. **ENCORI CLIP-supported interactions** (tier `database`, "CLIP-supported interaction, not shown to
   regulate"). Verified live 2026-11-03 (rule 10): `GET https://rnasysu.com/encori/api/miRNATarget/` with
   `assembly=hg38&geneType=mRNA&miRNA=all&clipExpNum=1&degraExpNum=0&pancancerNum=0&programNum=1&program=None
   &target=<SYMBOL>&cellType=all` answers HTTP 200 with a TSV: two `#` citation lines, then the header
   `miRNAid miRNAname geneID geneName geneType chromosome narrowStart narrowEnd broadStart broadEnd strand
   clipExpNum degraExpNum RBP PITA RNA22 miRmap microT miRanda PicTar TargetScan TDMDScore phyloP pancancerNum
   cellline/tissue` (APP: 200 rows, 152 miRNAs). A gene with no rows at that threshold returns the header only
   (TREM2, and `GBA`). A symbol ENCORI does not know returns the header followed by one line, `The "target"
   parameter haven't been set correctly! ...` (`GBA1`, and an Ensembl id): ENCORI still uses the pre-2019 symbol `GBA`, so the
   approved symbol is tried first, then HGNC's previous symbols, and only rows whose `geneID` equals the HGNC
   Ensembl gene id are kept (others are counted, never silently dropped). `programNum=1` (as specified by the
   coordinator) means ENCORI also requires one prediction program to support the site.
2. **Seed matches with an enrichment test** (tier `computational_prediction`). Every miRBase 23.1 human
   mature miRNA is scanned in the 3' UTR for 8mer, 7mer-m8 and 7mer-A1 sites (Bartel 2009 definitions, each
   site counted once at its best type), counted in code, against `n_shuffles` (the tools pass
   Settings.fold_shuffles, 200) Altschul-Erickson dinucleotide shuffles of the same 3' UTR, seeded. Per miRNA:
   observed, expected (shuffle mean), fold, empirical p = (k + 1) / (N + 1) with k = shuffles with at least
   as many sites, and Benjamini-Hochberg q across all miRNAs tested (statsmodels). Only q < mirna_fdr is
   called enriched; the wording is "predicted seed matches, enriched over shuffled sequence".

miRBase, verified live 2026-11-03: `https://mirbase.org/download/CURRENT/` says "THIS IS RELEASE 23.1" and lists
`mature.fa`. That file is served as HTML-wrapped FASTA (`<p>&gt;cel-let-7-5p MIMAT0000001 ...<br>UGAG...<br>`,
6,797,401 bytes, SHA-256 25344bb9...7cfe at that date), 74,463 records (matching the README) of which 2,789
are `hsa-`. Public domain (README section 4). It is downloaded once, checked, and cached with its SHA-256.

TargetScan 8.0 context++ scores are read ONLY from a file the owner has placed in the cache
(`<cache>/targetscan/Conserved_Site_Context_Scores.txt[.zip]`; the site has a bot check, so nothing is
fetched). Its column names were not verified live: the header is checked by name and anything unexpected is
reported as unavailable, never guessed.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import logging
import random
import re
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.retry import RetryPolicy
from bioagents.transcripts.fold import dinucleotide_shuffle
from bioagents.transcripts.models import PREDICTION_TIER, TranscriptError

logger = logging.getLogger(__name__)

ENCORI_HOST = "rnasysu.com"
MIRBASE_HOST = "mirbase.org"
TARGETSCAN_HOST = "www.targetscan.org"
# This piece's own allow-list (contract 15.0). TargetScan is listed but never fetched (bot check).
MIRNA_HOSTS: frozenset[str] = frozenset({ENCORI_HOST, MIRBASE_HOST, TARGETSCAN_HOST})
MIRNA_MIN_INTERVAL_S = 1.0  # neither ENCORI nor miRBase documents a limit; one request per second is polite

ENCORI_URL = f"https://{ENCORI_HOST}/encori/api/miRNATarget/"
ENCORI_LICENCE = "ENCORI (rnasysu.com) terms not verified"
ENCORI_COMMERCIAL_USE_OK = False
ENCORI_CITATION = "Zhou K. et al. An Encyclopedic Regulatory and Functional Atlas of RNA Interactomes. Nature Methods (2026)."
ENCORI_COLUMNS = (
    "miRNAid", "miRNAname", "geneID", "geneName", "geneType", "chromosome", "narrowStart", "narrowEnd",
    "broadStart", "broadEnd", "strand", "clipExpNum", "degraExpNum", "RBP", "PITA", "RNA22", "miRmap", "microT",
    "miRanda", "PicTar", "TargetScan", "TDMDScore", "phyloP", "pancancerNum", "cellline/tissue",
)
ENCORI_UNKNOWN_TARGET = 'The "target" parameter'
CLIP_NOTE = "CLIP-supported interaction, not shown to regulate."

MIRBASE_RELEASE = "23.1"
MIRBASE_LISTING_URL = f"https://{MIRBASE_HOST}/download/CURRENT/"
MIRBASE_MATURE_URL = f"https://{MIRBASE_HOST}/download/CURRENT/mature.fa"
MIRBASE_LICENCE = "miRBase: public domain"
MIRBASE_COMMERCIAL_USE_OK = True
MIRBASE_DIR = "mirbase"
MIN_HUMAN_MATURE = 2_000  # 2,789 human mature miRNAs in 23.1; far fewer means a broken download
_RELEASE_RE = re.compile(r"THIS IS RELEASE\s+(\d+(?:\.\d+)?)", re.IGNORECASE)

TARGETSCAN_DIR = "targetscan"
TARGETSCAN_FILES = ("Conserved_Site_Context_Scores.txt.zip", "Conserved_Site_Context_Scores.txt")
TARGETSCAN_LICENCE = "TargetScan 8.0 terms not verified"
TARGETSCAN_COMMERCIAL_USE_OK = False
TARGETSCAN_REQUIRED = ("Transcript ID", "Gene Tax ID", "miRNA", "Site Type", "context++ score")
HUMAN_TAX_ID = "9606"

SEED_STATEMENT = "predicted seed matches, enriched over shuffled sequence"
SITE_TYPES = ("8mer", "7mer-m8", "7mer-A1")
_COMPLEMENT = str.maketrans("ACGU", "UGCA")


class MirbaseError(TranscriptError):
    """miRBase is not the pinned release, or its file is not what was verified."""


class MatureMirna(BaseModel):
    """One mature miRNA of miRBase (name, MIMAT accession, RNA sequence)."""

    name: str
    accession: str
    sequence: str


class MirbaseRelease(BaseModel):
    """The human mature miRNAs of one miRBase release, with the file's checksum."""

    release: str
    sha256: str
    source_url: str
    n_records: int
    human: list[MatureMirna]

    def by_accession(self) -> dict[str, MatureMirna]:
        """Human mature miRNAs keyed by MIMAT accession."""
        return {m.accession: m for m in self.human}

    def by_name(self) -> dict[str, MatureMirna]:
        """Human mature miRNAs keyed by name."""
        return {m.name: m for m in self.human}


def make_mirna_client(
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 120.0,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """An HTTP client limited to ENCORI, miRBase and TargetScan, one request per second, no HTTP cache."""
    return GenomicsHTTPClient(
        None,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=MIRNA_MIN_INTERVAL_S,
        allowed_hosts=MIRNA_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


# ---------------------------------------------------------------- miRBase


def unwrap_html_fasta(text: str) -> str:
    """Plain FASTA from miRBase's HTML-wrapped file (`<p>&gt;...<br>`); plain FASTA passes through."""
    if "<br" not in text[:2000].lower():
        return text
    body = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    body = re.sub(r"</?p>", "", body, flags=re.IGNORECASE)
    return html.unescape(body)


def parse_mature_fasta(text: str) -> list[MatureMirna]:
    """Every record of miRBase `mature.fa` (header `>name MIMAT... species name`), sequences as RNA."""
    records: list[MatureMirna] = []
    name: str | None = None
    accession = ""
    chunks: list[str] = []

    def flush() -> None:
        if name is not None:
            records.append(MatureMirna(name=name, accession=accession, sequence="".join(chunks).upper().replace("T", "U")))

    for raw in unwrap_html_fasta(text).splitlines():
        line = raw.strip()
        if line.startswith(">"):
            flush()
            words = line[1:].split()
            name = words[0] if words else None
            accession = words[1] if len(words) > 1 else ""
            chunks = []
        elif name is not None and line:
            chunks.append(line)
    flush()
    return records


def _release_from_listing(http: GenomicsHTTPClient) -> str:
    """The release number miRBase's CURRENT directory announces."""
    match = _RELEASE_RE.search(http.get_text(MIRBASE_LISTING_URL, use_cache=False))
    if match is None:
        raise MirbaseError("miRBase's CURRENT listing does not state a release number")
    return match.group(1)


def _release_from_bytes(raw: bytes, sha256: str) -> MirbaseRelease:
    """Parse and check a mature.fa body; raises MirbaseError if it is not a plausible miRBase file."""
    records = parse_mature_fasta(raw.decode("utf-8", errors="replace"))
    human = [r for r in records if r.name.startswith("hsa-") and r.accession.startswith("MIMAT")]
    bad = [r.name for r in human if not r.sequence or not set(r.sequence) <= set("ACGU")]
    if len(human) < MIN_HUMAN_MATURE or bad:
        raise MirbaseError(
            f"miRBase mature.fa has {len(human)} human records and {len(bad)} malformed ones; refusing to use it"
        )
    return MirbaseRelease(
        release=MIRBASE_RELEASE, sha256=sha256, source_url=MIRBASE_MATURE_URL, n_records=len(records), human=human
    )


def load_mirbase(http: GenomicsHTTPClient, cache_dir: Path) -> MirbaseRelease:
    """miRBase 23.1 human mature miRNAs: from the checksummed cache, else downloaded once, checked and cached."""
    directory = Path(cache_dir) / MIRBASE_DIR
    data_path = directory / f"mature_{MIRBASE_RELEASE}.fa"
    meta_path = directory / f"mature_{MIRBASE_RELEASE}.json"
    cached = _load_cached_mirbase(data_path, meta_path)
    if cached is not None:
        return cached
    release = _release_from_listing(http)
    if release != MIRBASE_RELEASE:
        raise MirbaseError(f"miRBase now serves release {release}, not the pinned {MIRBASE_RELEASE}; refusing to mix names")
    raw = http.get_bytes(MIRBASE_MATURE_URL, use_cache=False)
    sha = hashlib.sha256(raw).hexdigest()
    parsed = _release_from_bytes(raw, sha)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(data_path, raw)
    meta = {"release": MIRBASE_RELEASE, "sha256": sha, "bytes": len(raw), "source_url": MIRBASE_MATURE_URL}
    _atomic_write(meta_path, json.dumps(meta).encode("utf-8"))
    logger.info("miRBase %s mature.fa cached (%d bytes, sha256 %s)", MIRBASE_RELEASE, len(raw), sha)
    return parsed


def _load_cached_mirbase(data_path: Path, meta_path: Path) -> MirbaseRelease | None:
    """The cached release if its bytes still match the recorded SHA-256; None (re-download) otherwise."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = data_path.read_bytes()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("miRBase cache unreadable (%s); downloading again", type(exc).__name__)
        return None
    sha = hashlib.sha256(raw).hexdigest()
    if not isinstance(meta, dict) or meta.get("sha256") != sha or meta.get("release") != MIRBASE_RELEASE:
        logger.warning("miRBase cache checksum or release mismatch; downloading again")
        return None
    try:
        return _release_from_bytes(raw, sha)
    except MirbaseError:
        return None


def _atomic_write(path: Path, data: bytes) -> None:
    """Write via a temporary file and rename, so a crash never leaves a half-written cache file."""
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


# ---------------------------------------------------------------- ENCORI


class EncoriInteraction(BaseModel):
    """One ENCORI CLIP-supported miRNA-target site (tier database), with its miRBase 23.1 mapping."""

    encori_mirna_id: str
    encori_mirna_name: str
    mirbase_name: str | None  # the miRBase 23.1 name, None when unmapped
    mapped: bool
    gene_id: str
    gene_name: str
    chromosome: str
    narrow_start: int | None
    narrow_end: int | None
    strand: str
    clip_exp_num: int | None
    degra_exp_num: int | None
    rbps: str
    pancancer_num: int | None
    cell_lines: str


class EncoriResult(BaseModel):
    """ENCORI's answer for one gene: rows kept, the symbol that worked, and what was not mapped."""

    found: bool
    symbol_queried: str | None
    symbols_tried: list[str]
    interactions: list[EncoriInteraction]
    other_gene_rows: int  # rows naming a different Ensembl gene id: counted, never used
    unmapped_names: list[str]
    renamed: dict[str, str]  # ENCORI name -> miRBase 23.1 name, where they differ


class EncoriUnknownTarget(ValueError):
    """ENCORI does not accept this symbol as a target."""


def _int_or_none(text: str) -> int | None:
    """An integer cell, or None when it is not one."""
    try:
        return int(text)
    except ValueError:
        return None


def parse_encori(text: str) -> list[dict[str, str]]:
    """ENCORI TSV rows as dicts; raises EncoriUnknownTarget or ValueError when the body is not the verified one."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    # Verified for GBA1: the message follows the header line, so it is looked for on every line.
    if any(line.startswith(ENCORI_UNKNOWN_TARGET) for line in lines):
        raise EncoriUnknownTarget("ENCORI does not accept this target symbol")
    if not lines:
        raise ValueError("ENCORI returned no header line")
    header = tuple(lines[0].split("\t"))
    if header[: len(ENCORI_COLUMNS)] != ENCORI_COLUMNS:
        raise ValueError("ENCORI header is not the verified one; refusing to guess the columns")
    rows = []
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) >= len(ENCORI_COLUMNS):
            rows.append(dict(zip(ENCORI_COLUMNS, cells)))
    return rows


def _map_name(
    row: dict[str, str], by_accession: dict[str, MatureMirna], by_name: dict[str, MatureMirna]
) -> str | None:
    """The miRBase 23.1 name of an ENCORI miRNA: by MIMAT accession first, then by exact name."""
    hit = by_accession.get(row["miRNAid"]) or by_name.get(row["miRNAname"])
    return hit.name if hit is not None else None


def _interaction(row: dict[str, str], mirbase_name: str | None) -> EncoriInteraction:
    """One ENCORI row as a typed interaction."""
    return EncoriInteraction(
        encori_mirna_id=row["miRNAid"],
        encori_mirna_name=row["miRNAname"],
        mirbase_name=mirbase_name,
        mapped=mirbase_name is not None,
        gene_id=row["geneID"],
        gene_name=row["geneName"],
        chromosome=row["chromosome"],
        narrow_start=_int_or_none(row["narrowStart"]),
        narrow_end=_int_or_none(row["narrowEnd"]),
        strand=row["strand"],
        clip_exp_num=_int_or_none(row["clipExpNum"]),
        degra_exp_num=_int_or_none(row["degraExpNum"]),
        rbps=row["RBP"][:200],
        pancancer_num=_int_or_none(row["pancancerNum"]),
        cell_lines=row["cellline/tissue"][:200],
    )


def encori_params(symbol: str, clip_exp_num: int) -> dict[str, Any]:
    """The verified ENCORI query for one target symbol."""
    return {
        "assembly": "hg38", "geneType": "mRNA", "miRNA": "all", "clipExpNum": clip_exp_num, "degraExpNum": 0,
        "pancancerNum": 0, "programNum": 1, "program": "None", "target": symbol, "cellType": "all",
    }


def encori_interactions(
    http: GenomicsHTTPClient, identity: GeneIdentity, mirbase: MirbaseRelease, *, clip_exp_num: int = 1
) -> EncoriResult:
    """ENCORI CLIP-supported interactions for one gene; `found=False` means "not found in this source"."""
    stable_gene = identity.ensembl_id.split(".", 1)[0].upper()
    tried: list[str] = []
    for symbol in dict.fromkeys([identity.symbol, *identity.prev_symbols]):
        if not symbol:
            continue
        tried.append(symbol)
        # Never cached: ENCORI answers a TSV whose validity is only known after parsing (contract 15.10).
        text = http.get_text(ENCORI_URL, encori_params(symbol, clip_exp_num), use_cache=False)
        try:
            rows = parse_encori(text)
        except EncoriUnknownTarget:
            continue
        return _encori_result(rows, symbol, tried, stable_gene, mirbase)
    return EncoriResult(found=False, symbol_queried=None, symbols_tried=tried, interactions=[], other_gene_rows=0,
                        unmapped_names=[], renamed={})


def _encori_result(
    rows: list[dict[str, str]], symbol: str, tried: list[str], stable_gene: str, mirbase: MirbaseRelease
) -> EncoriResult:
    """Keep the rows of this Ensembl gene, map each miRNA name to miRBase 23.1, list what did not map."""
    kept: list[EncoriInteraction] = []
    other = 0
    unmapped: list[str] = []
    renamed: dict[str, str] = {}
    by_accession, by_name = mirbase.by_accession(), mirbase.by_name()
    for row in rows:
        if stable_gene and row["geneID"].split(".", 1)[0].upper() != stable_gene:
            other += 1
            continue
        name = _map_name(row, by_accession, by_name)
        if name is None and row["miRNAname"] not in unmapped:
            unmapped.append(row["miRNAname"])
        elif name is not None and name != row["miRNAname"]:
            renamed[row["miRNAname"]] = name
        kept.append(_interaction(row, name))
    return EncoriResult(found=bool(kept), symbol_queried=symbol, symbols_tried=tried, interactions=kept,
                        other_gene_rows=other, unmapped_names=unmapped, renamed=renamed)


# ---------------------------------------------------------------- seed matches


def site_kmers(mature: str) -> tuple[str, str, str]:
    """(8mer, 7mer-m8, 7mer-A1) target-site sequences in the mRNA (DNA letters) for one mature miRNA."""
    rna = mature.upper().replace("T", "U")
    if len(rna) < 8:
        raise ValueError("a mature miRNA needs at least 8 nt for seed sites")
    m8 = rna[1:8].translate(_COMPLEMENT)[::-1].replace("U", "T")  # pairs with positions 2-8
    a1 = rna[1:7].translate(_COMPLEMENT)[::-1].replace("U", "T") + "A"  # positions 2-7 plus an A opposite 1
    return m8 + "A", m8, a1


def _kmer_counts(seq: str) -> tuple[Counter[str], Counter[str]]:
    """Overlapping 7-mer and 8-mer counts of a DNA sequence."""
    return (Counter(seq[i : i + 7] for i in range(len(seq) - 6)), Counter(seq[i : i + 8] for i in range(len(seq) - 7)))


def site_counts(sites: tuple[str, str, str], counts: tuple[Counter[str], Counter[str]]) -> tuple[int, int, int]:
    """(8mer, 7mer-m8, 7mer-A1) counts, each site counted once at its best type."""
    eight, m8, a1 = sites
    c7, c8 = counts
    n8 = c8[eight]
    return n8, c7[m8] - n8, c7[a1] - n8


class SeedEnrichment(BaseModel):
    """Seed matches of one miRNA in a 3' UTR against dinucleotide shuffles (tier computational_prediction)."""

    mirna: str
    accession: str
    seed: str  # positions 2-8 of the mature miRNA (RNA)
    observed_8mer: int
    observed_7mer_m8: int
    observed_7mer_a1: int
    observed_total: int
    expected_total: float
    fold: float | None
    empirical_p: float
    q_bh: float
    enriched: bool
    targetscan: dict[str, Any] | None = None


class SeedEnrichmentResult(BaseModel):
    """The seed-match test over every human mature miRNA in one 3' UTR."""

    utr3_len: int
    n_mirnas_tested: int
    n_shuffles: int
    seed: int
    fdr: float
    min_attainable_p: float
    results: list[SeedEnrichment]  # every miRNA tested, ordered by p then name
    statement: str
    evidence_tier: str = PREDICTION_TIER
    mirbase_release: str


def seed_enrichment(
    utr3: str, mirnas: Sequence[MatureMirna], *, n_shuffles: int, seed: int, fdr: float, mirbase_release: str
) -> SeedEnrichmentResult:
    """Count seed sites of every miRNA in the 3' UTR and test them against seeded dinucleotide shuffles."""
    from statsmodels.stats.multitest import multipletests  # imported on use; heavy

    text = (utr3 or "").upper().replace("U", "T")
    if len(text) < 8:
        raise TranscriptError(f"the 3' UTR is {len(text)} nt; at least 8 nt are needed for a seed match")
    if n_shuffles < 1 or not mirnas:
        raise ValueError("n_shuffles must be >= 1 and at least one miRNA is needed")
    sites = {m.name: site_kmers(m.sequence) for m in mirnas}
    unique = sorted(set(sites.values()))
    real_counts = _kmer_counts(text)
    observed = {key: site_counts(key, real_counts) for key in unique}
    rng = random.Random(seed)
    shuffled_totals: dict[tuple[str, str, str], list[int]] = {key: [] for key in unique}
    for _ in range(n_shuffles):
        counts = _kmer_counts(dinucleotide_shuffle(text, rng))
        for key in unique:
            shuffled_totals[key].append(sum(site_counts(key, counts)))
    rows = [_seed_row(m, sites[m.name], observed[sites[m.name]], shuffled_totals[sites[m.name]]) for m in mirnas]
    q_values = multipletests([row["empirical_p"] for row in rows], method="fdr_bh")[1]
    results = [SeedEnrichment(**row, q_bh=float(q), enriched=bool(q < fdr)) for row, q in zip(rows, q_values)]
    results.sort(key=lambda r: (r.empirical_p, -r.observed_total, r.mirna))
    return SeedEnrichmentResult(
        utr3_len=len(text), n_mirnas_tested=len(results), n_shuffles=n_shuffles, seed=seed, fdr=fdr,
        min_attainable_p=1.0 / (n_shuffles + 1), results=results, statement=SEED_STATEMENT,
        mirbase_release=mirbase_release,
    )


def _seed_row(
    mirna: MatureMirna, sites: tuple[str, str, str], observed: tuple[int, int, int], shuffled: list[int]
) -> dict[str, Any]:
    """Observed, expected, fold and empirical p for one miRNA."""
    total = sum(observed)
    expected = sum(shuffled) / len(shuffled)
    k = sum(1 for value in shuffled if value >= total)
    return {
        "mirna": mirna.name,
        "accession": mirna.accession,
        "seed": mirna.sequence[1:8],
        "observed_8mer": observed[0],
        "observed_7mer_m8": observed[1],
        "observed_7mer_a1": observed[2],
        "observed_total": total,
        "expected_total": round(expected, 3),
        "fold": round(total / expected, 3) if expected > 0 else None,
        "empirical_p": (k + 1) / (len(shuffled) + 1),
    }


# ---------------------------------------------------------------- TargetScan (only if the owner placed the file)


class TargetScanColumn(BaseModel):
    """TargetScan 8.0 conserved-site context++ scores for one transcript, per miRNA, from the cached file."""

    available: bool
    reason: str = ""
    file: str | None = None
    sha256: str | None = None
    by_mirna: dict[str, dict[str, Any]] = {}


def targetscan_file(cache_dir: Path) -> Path | None:
    """The TargetScan file the owner placed in the cache, or None."""
    for name in TARGETSCAN_FILES:
        path = Path(cache_dir) / TARGETSCAN_DIR / name
        if path.is_file():
            return path
    return None


def _targetscan_lines(path: Path, raw: bytes) -> Iterable[str]:
    """Text lines of the TargetScan file (the first .txt member of a zip, or the plain file)."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = [n for n in archive.namelist() if n.endswith(".txt")]
            if not members:
                raise ValueError("the TargetScan zip holds no .txt file")
            data = archive.read(members[0])
    else:
        data = raw
    return data.decode("utf-8", errors="replace").splitlines()


def targetscan_column(cache_dir: Path, transcript_id: str) -> TargetScanColumn:
    """Per-miRNA conserved-site context++ scores of one transcript; `available=False` with the reason otherwise."""
    path = targetscan_file(cache_dir)
    if path is None:
        return TargetScanColumn(available=False, reason="TargetScan 8.0 file not present in the cache (not downloaded)")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    lines = iter(_targetscan_lines(path, raw))
    header = next(lines, "").split("\t")
    missing = [name for name in TARGETSCAN_REQUIRED if name not in header]
    if missing:
        return TargetScanColumn(available=False, reason=f"TargetScan header lacks {missing}", file=path.name, sha256=sha)
    col = {name: header.index(name) for name in TARGETSCAN_REQUIRED}
    stable = transcript_id.split(".", 1)[0]
    by_mirna: dict[str, dict[str, Any]] = {}
    for line in lines:
        cells = line.split("\t")
        if len(cells) < len(header) or cells[col["Gene Tax ID"]] != HUMAN_TAX_ID:
            continue
        if cells[col["Transcript ID"]].split(".", 1)[0] != stable:
            continue
        entry = by_mirna.setdefault(cells[col["miRNA"]], {"n_conserved_sites": 0, "min_context_pp_score": None})
        entry["n_conserved_sites"] += 1
        score = _float_or_none(cells[col["context++ score"]])
        if score is not None and (entry["min_context_pp_score"] is None or score < entry["min_context_pp_score"]):
            entry["min_context_pp_score"] = score
    return TargetScanColumn(available=True, file=path.name, sha256=sha, by_mirna=by_mirna)


def _float_or_none(text: str) -> float | None:
    """A float cell, or None when it is not one."""
    try:
        return float(text)
    except ValueError:
        return None


def attach_targetscan(result: SeedEnrichmentResult, column: TargetScanColumn) -> None:
    """Add the TargetScan column to each miRNA it names (never changes the test itself)."""
    if not column.available:
        return
    for row in result.results:
        row.targetscan = column.by_mirna.get(row.mirna)
