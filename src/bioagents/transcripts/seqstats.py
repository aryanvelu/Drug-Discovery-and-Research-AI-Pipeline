"""Sequence statistics in plain Python and numpy: translation, GC, CAI, ENC, Kozak, ORFs (contract 15.3).

No Biopython (not a dependency). Every definition used is written out here so it can be checked:

* **Genetic code**: the standard code (NCBI translation table 1), built from the canonical TCAG ordering.
* **GC3**: fraction of G or C at the third position of every codon of the CDS except the terminal stop.
* **CAI** (Sharp and Li 1987): weight w(c) = count(c) / max count among codons for the same amino acid,
  counts pooled over the whole MANE Select CDS set, so the index is "relative to the human MANE coding
  background", not to a highly-expressed reference set. Met (ATG), Trp (TGG) and stop codons have no
  synonyms and are excluded; a codon never seen in the background gets the conventional 0.5 pseudocount.
  CAI = exp(mean ln w) over the CDS codons that have a weight. GC3 is always reported beside it because
  CAI computed this way tracks GC3.
* **ENC** (Wright 1990, Gene 87:23-29): for each amino acid with k >= 2 codons and n >= 2 observed codons,
  F = (n * sum(p_i^2) - 1) / (n - 1). F is averaged within each degeneracy class of the standard code
  (2-fold: C D E F H K N Q Y; 3-fold: I; 4-fold: A G P T V; 6-fold: L R S), and
  ENC = 2 + 9/F2 + 1/F3 + 5/F4 + 3/F6. Missing amino acids: if Ile (the only 3-fold) is missing,
  F3 = (F2 + F4) / 2, as Wright proposed; if a whole 2-, 4- or 6-fold class is missing, or a class average is
  not positive, ENC is undefined (None). Values above 61 are capped at 61.
* **Kozak score**: log2-odds position weight matrix over positions -6..-1 and +1..+5 (A of the start codon
  = +1), estimated from the annotated start contexts of the background with a +1 pseudocount per base, and
  scored against the base frequency of the background cDNA. A transcript whose 5' UTR is shorter than 6 nt
  has no complete context and gets None; for candidate ORFs, positions off the sequence or not A/C/G/T
  contribute 0.
* **ORFs**: a start codon followed in frame by a stop codon (TAA, TAG, TGA). For each stop codon only the
  longest ORF (the most upstream in-frame start after the previous in-frame stop) is kept, so nested starts
  are not counted twice. A start with no in-frame stop before the end of the sequence is not an ORF.
* **uORFs**: ATG-initiated ORFs that start in the 5' UTR and end anywhere, except those ending at the
  annotated stop codon (in-frame N-terminal extensions of the CDS). Minimum length 1 codon.
* **uATGs**: ATG trinucleotides lying wholly inside the 5' UTR, any frame.
* **Selenocysteine** (contract 15.9): a TGA codon accepted as Sec by the translation guard (Ensembl's
  protein has U there) is passed in as a 0-based codon index in `sec_codons` and left out of GC3, CAI and
  ENC, because it is neither a stop nor a synonymous choice. A uORF that ends at such a codon is an in-frame
  extension of the CDS, not a uORF.
* **Background comparison**: empirical percentile = 100 * (n_below + n_equal / 2) / n (mid-rank), robust
  z = (x - median) / (1.4826 * MAD); 1.4826 makes the MAD consistent with the standard deviation for normal
  data. When the MAD is 0 (for example uORF counts, mostly 0) the robust z is undefined and omitted.
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence

import numpy as np

from bioagents.transcripts.models import Background, Orf, SequenceStats, TranscriptError, TranscriptRegions

# ---------------------------------------------------------------- the standard genetic code (table 1)

_BASES = "TCAG"
_AMINO_ACIDS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
GENETIC_CODE: dict[str, str] = {
    a + b + c: _AMINO_ACIDS[16 * i + 4 * j + k]
    for i, a in enumerate(_BASES)
    for j, b in enumerate(_BASES)
    for k, c in enumerate(_BASES)
}
STOP_CODONS: frozenset[str] = frozenset(codon for codon, aa in GENETIC_CODE.items() if aa == "*")
SYNONYMS: dict[str, tuple[str, ...]] = {
    aa: tuple(sorted(codon for codon, a in GENETIC_CODE.items() if a == aa))
    for aa in sorted(set(_AMINO_ACIDS) - {"*"})
}
# Degeneracy classes for Wright's ENC (standard code; Leu, Arg and Ser as six-codon families).
_ENC_CLASSES: dict[int, tuple[str, ...]] = {
    2: tuple(aa for aa, codons in SYNONYMS.items() if len(codons) == 2),
    3: tuple(aa for aa, codons in SYNONYMS.items() if len(codons) == 3),
    4: tuple(aa for aa, codons in SYNONYMS.items() if len(codons) == 4),
    6: tuple(aa for aa, codons in SYNONYMS.items() if len(codons) == 6),
}
_ENC_NUMERATORS = {2: 9.0, 3: 1.0, 4: 5.0, 6: 3.0}  # number of amino acids in each class
ENC_MAX = 61.0
CAI_ZERO_COUNT_PSEUDOCOUNT = 0.5

ALLOWED_START_CODONS: frozenset[str] = frozenset({"ATG", "CTG", "GTG", "TTG", "ACG"})
KOZAK_UPSTREAM = 6    # positions -6..-1
KOZAK_DOWNSTREAM = 5  # positions +1..+5 (the start codon is +1..+3)
KOZAK_WIDTH = KOZAK_UPSTREAM + KOZAK_DOWNSTREAM
MAD_CONSISTENCY = 1.4826
FEATURES: tuple[str, ...] = (
    "utr5_len", "utr5_gc", "utr3_len", "utr3_gc", "cds_gc", "gc3", "cai", "enc", "uorf_count", "kozak_score",
)
_SEQ_ALPHABET = re.compile(r"^[ACGTN]*$")
_STOP_RE = re.compile(r"(?=(TAA|TAG|TGA))")


def clean_sequence(seq: str) -> str:
    """Upper-case DNA (U read as T); raises TranscriptError on any letter other than A, C, G, T, N."""
    text = (seq or "").strip().upper().replace("U", "T")
    if not _SEQ_ALPHABET.fullmatch(text):
        raise TranscriptError("sequence may contain only A, C, G, T (or U) and N")
    return text


def codons(cds: str) -> list[str]:
    """The CDS split into codons; raises TranscriptError when its length is not a multiple of 3."""
    if len(cds) % 3:
        raise TranscriptError(f"CDS length {len(cds)} is not a multiple of 3")
    return [cds[i : i + 3] for i in range(0, len(cds), 3)]


def translate(cds: str) -> str:
    """Translate a CDS with the standard genetic code; stops are `*`, codons with N are `X`."""
    return "".join(GENETIC_CODE.get(codon, "X") for codon in codons(clean_sequence(cds)))


def _sense_codons(cds: str, sec_codons: Collection[int] = ()) -> list[str]:
    """Codons of the CDS without the terminal stop codon and without selenocysteine codons."""
    split = codons(cds)
    if split and split[-1] in STOP_CODONS:
        split = split[:-1]
    if sec_codons:
        excluded = set(sec_codons)
        split = [codon for index, codon in enumerate(split) if index not in excluded]
    return split


def gc_fraction(seq: str) -> float:
    """Fraction of G or C among the A/C/G/T bases; NaN for a sequence with none (never 0)."""
    acgt = sum(seq.count(base) for base in "ACGT")
    if acgt == 0:
        return math.nan
    return (seq.count("G") + seq.count("C")) / acgt


def gc3(cds: str, sec_codons: Collection[int] = ()) -> float:
    """GC fraction at third codon positions, terminal stop and Sec codons excluded; NaN with no sense codon."""
    thirds = "".join(codon[2] for codon in _sense_codons(cds, sec_codons))
    return gc_fraction(thirds)


def codon_counts(cds: str, sec_codons: Collection[int] = ()) -> Counter[str]:
    """Counts of the sense codons (A/C/G/T only) of a CDS; stop and Sec codons are not counted."""
    return Counter(c for c in _sense_codons(cds, sec_codons) if c in GENETIC_CODE and c not in STOP_CODONS)


def cai_weights(counts: Mapping[str, int]) -> dict[str, float]:
    """Sharp-Li relative adaptiveness per codon from pooled counts; Met, Trp and stops are left out."""
    weights: dict[str, float] = {}
    for aa, family in SYNONYMS.items():
        if len(family) < 2:
            continue
        observed = {codon: float(counts.get(codon, 0)) or CAI_ZERO_COUNT_PSEUDOCOUNT for codon in family}
        top = max(observed.values())
        for codon, value in observed.items():
            weights[codon] = value / top
    return weights


def cai(cds: str, weights: Mapping[str, float], sec_codons: Collection[int] = ()) -> float | None:
    """Codon adaptation index of a CDS against `weights`; None when no codon of the CDS has a weight."""
    logs = [math.log(weights[c]) for c in _sense_codons(cds, sec_codons) if c in weights and weights[c] > 0]
    if not logs:
        return None
    return math.exp(sum(logs) / len(logs))


def _homozygosity(counts: Mapping[str, int], family: Sequence[str]) -> float | None:
    """Wright's F for one amino acid; None when fewer than two of its codons were observed."""
    n = sum(counts.get(codon, 0) for codon in family)
    if n < 2:
        return None
    squares = sum((counts.get(codon, 0) / n) ** 2 for codon in family)
    return (n * squares - 1.0) / (n - 1.0)


def enc(cds: str, sec_codons: Collection[int] = ()) -> float | None:
    """Wright's effective number of codons (20..61); None when a degeneracy class cannot be estimated."""
    counts = codon_counts(cds, sec_codons)
    averages: dict[int, float] = {}
    for degeneracy, amino_acids in _ENC_CLASSES.items():
        values = [f for aa in amino_acids if (f := _homozygosity(counts, SYNONYMS[aa])) is not None]
        if values:
            averages[degeneracy] = sum(values) / len(values)
    if 3 not in averages and 2 in averages and 4 in averages:
        averages[3] = (averages[2] + averages[4]) / 2.0  # Wright's rule for a missing isoleucine
    if any(averages.get(d) is None or averages[d] <= 0 for d in _ENC_CLASSES):
        return None
    value = 2.0 + sum(_ENC_NUMERATORS[d] / averages[d] for d in _ENC_CLASSES)
    return min(value, ENC_MAX)


# ---------------------------------------------------------------- Kozak context


def kozak_context(seq: str, start: int) -> str:
    """The -6..+5 window around a start codon at 0-based `start`, padded with N where it runs off the sequence."""
    left = seq[max(0, start - KOZAK_UPSTREAM) : start].rjust(KOZAK_UPSTREAM, "N")
    right = seq[start : start + KOZAK_DOWNSTREAM].ljust(KOZAK_DOWNSTREAM, "N")
    return left + right


def base_frequency(sequences: Iterable[str]) -> dict[str, float]:
    """A/C/G/T frequencies pooled over sequences."""
    totals = Counter[str]()
    for seq in sequences:
        for base in "ACGT":
            totals[base] += seq.count(base)
    grand = sum(totals.values())
    if grand == 0:
        raise ValueError("no A/C/G/T bases to estimate a base frequency from")
    return {base: totals[base] / grand for base in "ACGT"}


def kozak_pwm(contexts: Iterable[str], frequency: Mapping[str, float]) -> tuple[list[dict[str, float]], int]:
    """Log2-odds PWM (11 positions) from complete start contexts, +1 pseudocount per base; also the n used."""
    counts = [Counter[str]() for _ in range(KOZAK_WIDTH)]
    used = 0
    for context in contexts:
        if len(context) != KOZAK_WIDTH or not set(context) <= set("ACGT"):
            continue
        used += 1
        for position, base in enumerate(context):
            counts[position][base] += 1
    if used == 0:
        raise ValueError("no complete start contexts to build a Kozak PWM from")
    pwm: list[dict[str, float]] = []
    for position_counts in counts:
        total = used + 4
        pwm.append(
            {base: math.log2(((position_counts[base] + 1) / total) / frequency[base]) for base in "ACGT"}
        )
    return pwm, used


def kozak_score(context: str, pwm: Sequence[Mapping[str, float]]) -> float:
    """Sum of PWM log-odds over an 11-base context; N or any other letter contributes 0."""
    if len(context) != KOZAK_WIDTH or len(pwm) != KOZAK_WIDTH:
        raise ValueError("a Kozak context and PWM must both span positions -6..+5 (11 bases)")
    return float(sum(pwm[i].get(base, 0.0) for i, base in enumerate(context)))


def annotated_kozak_score(utr5: str, cds: str, pwm: Sequence[Mapping[str, float]]) -> float | None:
    """Kozak score of the annotated start; None when the 5' UTR is shorter than 6 nt (incomplete context)."""
    if len(utr5) < KOZAK_UPSTREAM or len(cds) < KOZAK_DOWNSTREAM:
        return None
    context = utr5[-KOZAK_UPSTREAM:] + cds[:KOZAK_DOWNSTREAM]
    if not set(context) <= set("ACGT"):
        return None
    return kozak_score(context, pwm)


# ---------------------------------------------------------------- ORFs


def _check_starts(starts: Sequence[str]) -> tuple[str, ...]:
    """Start codons, upper-cased and checked against the allowed set."""
    cleaned = tuple(dict.fromkeys(s.strip().upper() for s in starts))
    if not cleaned:
        raise ValueError("at least one start codon is required")
    unknown = [s for s in cleaned if s not in ALLOWED_START_CODONS]
    if unknown:
        raise ValueError(f"start codons must be among {sorted(ALLOWED_START_CODONS)}; got {unknown}")
    return cleaned


def _region(start: int, end: int, cds_start: int, cds_end: int) -> str:
    """Which region a 0-based, end-exclusive interval sits in relative to the CDS."""
    if end <= cds_start:
        return "utr5"
    if start >= cds_end:
        return "utr3"
    if start >= cds_start and end <= cds_end:
        return "cds"
    return "overlapping"


def _orf_spans(seq: str, starts: tuple[str, ...]) -> list[tuple[int, int]]:
    """(start, end) 0-based end-exclusive spans of the longest ORF per in-frame stop codon."""
    pattern = re.compile("(?=(" + "|".join(starts) + "))")
    start_positions = [m.start() for m in pattern.finditer(seq)]
    stops_by_frame: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for m in _STOP_RE.finditer(seq):
        stops_by_frame[m.start() % 3].append(m.start())
    spans: dict[int, int] = {}  # stop position -> earliest start
    for start in start_positions:
        frame_stops = stops_by_frame[start % 3]
        at = bisect.bisect_right(frame_stops, start)
        if at == len(frame_stops):
            continue  # no in-frame stop before the end of the sequence: not an ORF
        stop = frame_stops[at]
        spans.setdefault(stop, start)  # starts are ascending, so the first one seen is the most upstream
    return sorted((start, stop + 3) for stop, start in spans.items())


def find_orfs(
    seq: str,
    *,
    min_aa: int,
    starts: Sequence[str] = ("ATG",),
    cds_bounds: tuple[int, int] | None = None,
    kozak_pwm: Sequence[Mapping[str, float]] | None = None,
) -> list[Orf]:
    """Candidate ORFs on `seq`, longest per stop codon, at least `min_aa` codons, 1-based coordinates.

    `cds_bounds` is the annotated CDS as 0-based, end-exclusive positions on `seq`; without it the whole
    sequence is treated as untranslated sequence upstream of a CDS (so every ORF is labelled `utr5`, which is
    what a 5' UTR passed on its own is). Without `kozak_pwm` the Kozak score is NaN (serialised as null).
    """
    if isinstance(min_aa, bool) or not isinstance(min_aa, int) or min_aa < 1:
        raise ValueError("min_aa must be an integer >= 1")
    text = clean_sequence(seq)
    start_codons = _check_starts(starts)
    cds_start, cds_end = cds_bounds if cds_bounds is not None else (len(text), len(text))
    if not 0 <= cds_start <= cds_end <= len(text):
        raise ValueError("cds_bounds must satisfy 0 <= start <= end <= len(seq)")
    orfs: list[Orf] = []
    for start, end in _orf_spans(text, start_codons):
        length_aa = (end - start) // 3 - 1
        if length_aa < min_aa:
            continue
        score = kozak_score(kozak_context(text, start), kozak_pwm) if kozak_pwm is not None else math.nan
        orfs.append(
            Orf(
                start=start + 1,
                end=end,
                frame=start % 3,
                length_aa=length_aa,
                region=_region(start, end, cds_start, cds_end),  # type: ignore[arg-type]
                start_codon=text[start : start + 3],
                kozak_score=score,
            )
        )
    return orfs


def upstream_orfs(
    cdna: str, cds_start: int, cds_end: int, sec_codons: Collection[int] = ()
) -> list[tuple[int, int]]:
    """uORF spans (0-based, end-exclusive): ATG starts in the 5' UTR, not ending at the annotated stop.

    An ORF ending at a selenocysteine codon of the CDS is an in-frame extension of the CDS, so it is left out too.
    """
    in_frame_ends = {cds_end} | {cds_start + 3 * index + 3 for index in sec_codons}
    return [
        (start, end)
        for start, end in _orf_spans(cdna, ("ATG",))
        if start < cds_start and end not in in_frame_ends
    ]


def uatg_count(utr5: str) -> int:
    """ATG trinucleotides wholly inside the 5' UTR, any frame."""
    return sum(1 for _ in re.finditer("(?=ATG)", utr5))


# ---------------------------------------------------------------- features and the background


def transcript_features(
    utr5: str,
    cds: str,
    utr3: str,
    *,
    weights: Mapping[str, float] | None,
    pwm: Sequence[Mapping[str, float]] | None,
    sec_codons: Collection[int] = (),
) -> dict[str, float | None]:
    """Every background-compared feature of one transcript (None where a feature is undefined).

    `sec_codons` are 0-based codon indices of TGA codons read as selenocysteine; they are left out of the
    synonymous-codon statistics (GC3, CAI, ENC) and of the uORF end rule.
    """
    cdna = utr5 + cds + utr3
    cds_start, cds_end = len(utr5), len(utr5) + len(cds)
    return {
        "utr5_len": float(len(utr5)),
        "utr5_gc": _none_if_nan(gc_fraction(utr5)),
        "utr3_len": float(len(utr3)),
        "utr3_gc": _none_if_nan(gc_fraction(utr3)),
        "cds_gc": _none_if_nan(gc_fraction(cds)),
        "gc3": _none_if_nan(gc3(cds, sec_codons)),
        "cai": cai(cds, weights, sec_codons) if weights is not None else None,
        "enc": enc(cds, sec_codons),
        "uorf_count": float(len(upstream_orfs(cdna, cds_start, cds_end, sec_codons))),
        "kozak_score": annotated_kozak_score(utr5, cds, pwm) if pwm is not None else None,
    }


def _none_if_nan(value: float) -> float | None:
    """NaN as None, so undefined features are skipped rather than ranked."""
    return None if math.isnan(value) else value


def empirical_percentile(sorted_values: Sequence[float], value: float) -> float:
    """Mid-rank percentile (0..100) of `value` among the sorted background values."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("empty background")
    below = bisect.bisect_left(sorted_values, value)
    equal = bisect.bisect_right(sorted_values, value) - below
    return 100.0 * (below + 0.5 * equal) / n


def robust_z(values: Sequence[float], value: float) -> float | None:
    """(value - median) / (1.4826 * MAD); None when the MAD is 0 and the scale is undefined."""
    array = np.asarray(values, dtype=float)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    if mad == 0:
        return None
    return (value - median) / (MAD_CONSISTENCY * mad)


def compare_to_background(
    features: Mapping[str, float | None], background: Background
) -> tuple[dict[str, float], dict[str, float]]:
    """Percentile and robust z of every defined feature against the background distributions."""
    percentiles: dict[str, float] = {}
    zscores: dict[str, float] = {}
    for name in FEATURES:
        value = features.get(name)
        reference = background.features.get(name) or []
        if value is None or not reference or math.isnan(value):
            continue
        percentiles[name] = round(empirical_percentile(reference, value), 2)
        z = robust_z(reference, value)
        if z is not None:
            zscores[name] = round(z, 3)
    return percentiles, zscores


def sequence_stats(regions: TranscriptRegions, background: Background) -> SequenceStats:
    """Sequence statistics of one transcript compared with the MANE Select background."""
    utr5, cds, utr3 = (clean_sequence(part) for part in (regions.utr5, regions.cds, regions.utr3))
    if not cds:
        raise TranscriptError(f"{regions.transcript_id} has no CDS; coding statistics are not defined")
    features = transcript_features(
        utr5, cds, utr3, weights=background.codon_weights, pwm=background.kozak_pwm, sec_codons=regions.sec_codons
    )
    percentiles, zscores = compare_to_background(features, background)
    return SequenceStats(
        transcript_id=regions.transcript_id,
        utr5_len=len(utr5),
        utr3_len=len(utr3),
        utr5_gc=gc_fraction(utr5),
        utr3_gc=gc_fraction(utr3),
        cds_gc=gc_fraction(cds),
        gc3=gc3(cds, regions.sec_codons),
        cai=features["cai"],
        enc=features["enc"],
        uorf_count=int(features["uorf_count"] or 0),
        uatg_count=uatg_count(utr5),
        kozak_score=features["kozak_score"],
        percentiles=percentiles,
        robust_z=zscores,
        background=background.describe(),
        selenoprotein=regions.selenoprotein,
        non_atg_start=regions.non_atg_start,
    )


def flag_features(stats: SequenceStats, flag_percentiles: tuple[float, float]) -> list[str]:
    """Plain-language flags for every feature below the low or above the high background percentile."""
    low, high = flag_percentiles
    if not 0 <= low < high <= 100:
        raise ValueError("flag percentiles must satisfy 0 <= low < high <= 100")
    flags: list[str] = []
    for name in FEATURES:
        percentile = stats.percentiles.get(name)
        if percentile is None:
            continue
        if percentile < low:
            flags.append(f"{name} is below the {low:g}th percentile of the background ({percentile:.1f})")
        elif percentile > high:
            flags.append(f"{name} is above the {high:g}th percentile of the background ({percentile:.1f})")
    return flags
