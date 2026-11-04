"""RNA secondary-structure prediction with a shuffle significance test (contract 15.4).

ViennaRNA 2.7.2 Python API, checked by introspection on 2026-11-03 (rule 10), not from memory:

* `RNA.fold_compound(seq, md)` builds the folding object; `RNA.md()` holds the model details (default
  temperature 37.0 C, Turner 2004 energies); `md.compute_bpp = 0` skips base-pair probabilities.
* `fc.mfe()` returns `(dot_bracket, mfe_kcal_per_mol)`.
* `fc.exp_params_rescale(mfe)` then `fc.pf()` returns `[pf_structure_string, ensemble_free_energy]`, the
  ensemble free energy G = -RT ln Q in kcal/mol (the docstring says so).
* An 800 nt random sequence folds (MFE) in about 0.65 s on the laptop, so 200 shuffles take about 2 minutes.

The shuffle is Altschul and Erickson's dinucleotide-preserving shuffle (Altschul & Erickson 1985, Mol Biol
Evol 2:526-538), written here and seeded: it keeps the first and last base and every dinucleotide count, so
a shuffled window has the same composition and stacking context as the real one. Statistics:

* z-score = (MFE - mean of shuffled MFEs) / sample sd of shuffled MFEs (None when the sd is 0);
* k = shuffles whose MFE is as low as or lower than the real one; empirical p = (k + 1) / (N + 1);
* "more stable than X% of composition-matched shuffles", X = 100 * (N - k) / N.

Everything here is a prediction (`computational_prediction`): "predicted structure", never "the structure".
Windows longer than the cap are refused, never truncated.
"""
from __future__ import annotations

import logging
import math
import random
import statistics
from collections import Counter
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from bioagents.transcripts.models import PREDICTION_TIER, TranscriptError

logger = logging.getLogger(__name__)

FoldRegion = Literal["utr5", "cds", "utr3", "cdna"]
VIENNA_LICENCE = "ViennaRNA custom licence, research use; no redistribution for a fee"
VIENNA_COMMERCIAL_USE_OK = False
_RNA_ALPHABET = frozenset("ACGUN")
MIN_FOLD_NT = 10
MAX_SHUFFLE_ATTEMPTS = 1_000  # rejection sampling of the last-edge tree; succeeds within a few tries in practice


class FoldWindowTooLongError(TranscriptError):
    """The window is longer than `fold_window_max_nt`: refused, never truncated (contract 15.4)."""


class FoldResult(BaseModel):
    """A predicted structure of one window and how it compares with composition-matched shuffles."""

    region: str
    length_nt: int
    mfe_kcal_mol: float
    ensemble_free_energy_kcal_mol: float
    dot_bracket: str
    n_shuffles: int
    shuffle_method: str
    seed: int
    shuffled_mean_mfe: float | None
    shuffled_sd_mfe: float | None
    z_score: float | None
    k_as_or_more_stable: int
    empirical_p: float
    pct_shuffles_less_stable: float
    statement: str
    evidence_tier: str = PREDICTION_TIER
    vienna_version: str
    temperature_c: float


def to_rna(seq: str) -> str:
    """Upper-case RNA (T read as U); raises TranscriptError on any letter other than A, C, G, U, N."""
    text = (seq or "").strip().upper().replace("T", "U")
    if not set(text) <= _RNA_ALPHABET:
        raise TranscriptError("sequence may contain only A, C, G, U (or T) and N")
    return text


def _last_edges_reach_end(last: dict[str, str], end: str) -> bool:
    """True when following every vertex's chosen last edge leads to `end` (the last edges form a tree)."""
    for start in last:
        seen: set[str] = set()
        vertex = start
        while vertex != end:
            if vertex in seen:
                return False
            seen.add(vertex)
            vertex = last[vertex]
    return True


def dinucleotide_shuffle(seq: str, rng: random.Random) -> str:
    """One Altschul-Erickson shuffle of `seq`: same first and last letter and the same dinucleotide counts.

    The sequence is a walk through a graph whose vertices are letters and whose edges are its dinucleotides.
    A random Eulerian walk is drawn by choosing, for every vertex but the final one, a random last exit that
    leads to the final vertex (rejection-sampled until these exits form a tree), then shuffling the other exits.
    """
    if len(seq) < 3:
        return seq
    edges: dict[str, list[str]] = {}
    for a, b in zip(seq, seq[1:]):
        edges.setdefault(a, []).append(b)
    end = seq[-1]
    for _ in range(MAX_SHUFFLE_ATTEMPTS):
        last = {v: rng.choice(out) for v, out in edges.items() if v != end}
        if _last_edges_reach_end(last, end):
            break
    else:  # pragma: no cover - a valid tree always exists (the original walk gives one)
        raise RuntimeError("no valid last-edge tree found")
    exits: dict[str, list[str]] = {}
    for vertex, out in edges.items():
        rest = list(out)
        if vertex in last:
            rest.remove(last[vertex])
        rng.shuffle(rest)
        if vertex in last:
            rest.append(last[vertex])
        exits[vertex] = rest
    walk = [seq[0]]
    position = {vertex: 0 for vertex in exits}
    for _ in range(len(seq) - 1):
        vertex = walk[-1]
        walk.append(exits[vertex][position[vertex]])
        position[vertex] += 1
    return "".join(walk)


def dinucleotide_counts(seq: str) -> Counter[str]:
    """Counts of every overlapping dinucleotide (used to check that a shuffle preserved them)."""
    return Counter(seq[i : i + 2] for i in range(len(seq) - 1))


def _vienna() -> object:
    """The ViennaRNA module, imported on first use so importing this package stays cheap."""
    import RNA  # ViennaRNA 2.7.2; custom licence, research use (owner approved 2026-11-03)

    return RNA


def mfe_and_ensemble(seq: str) -> tuple[str, float, float, str, float]:
    """(dot-bracket, MFE, ensemble free energy, ViennaRNA version, temperature) for an RNA sequence."""
    RNA = _vienna()
    md = RNA.md()  # type: ignore[attr-defined]
    md.compute_bpp = 0
    fc = RNA.fold_compound(seq, md)  # type: ignore[attr-defined]
    structure, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, ensemble = fc.pf()
    return structure, float(mfe), float(ensemble), str(RNA.__version__), float(md.temperature)  # type: ignore[attr-defined]


def mfe_only(seq: str) -> float:
    """The minimum free energy (kcal/mol) of an RNA sequence."""
    RNA = _vienna()
    _, mfe = RNA.fold_compound(seq).mfe()  # type: ignore[attr-defined]
    return float(mfe)


def fold_region(
    seq: str,
    region: str,
    *,
    window_max: int,
    n_shuffles: int,
    seed: int,
    mfe_fn: Callable[[str], float] = mfe_only,
) -> FoldResult:
    """Fold one window with ViennaRNA and test its MFE against `n_shuffles` dinucleotide shuffles (seeded).

    Raises FoldWindowTooLongError above `window_max` (refused, not truncated) and TranscriptError for a
    window that is too short or not RNA.
    """
    rna = to_rna(seq)
    if len(rna) > window_max:
        raise FoldWindowTooLongError(
            f"the {region} window is {len(rna)} nt, longer than the {window_max} nt folding cap; "
            "choose a window of at most that length (it is refused, not truncated)"
        )
    if len(rna) < MIN_FOLD_NT:
        raise TranscriptError(f"the {region} window is {len(rna)} nt; at least {MIN_FOLD_NT} nt are needed to fold")
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be >= 1")
    structure, mfe, ensemble, version, temperature = mfe_and_ensemble(rna)
    rng = random.Random(seed)
    shuffled = [mfe_fn(dinucleotide_shuffle(rna, rng)) for _ in range(n_shuffles)]
    return _result(region, rna, structure, mfe, ensemble, shuffled, seed, version, temperature)


def _result(
    region: str, rna: str, structure: str, mfe: float, ensemble: float, shuffled: list[float],
    seed: int, version: str, temperature: float,
) -> FoldResult:
    """Assemble the statistics and the fixed wording of a fold result."""
    n = len(shuffled)
    mean = statistics.fmean(shuffled)
    sd = statistics.stdev(shuffled) if n > 1 else 0.0
    z = (mfe - mean) / sd if sd > 0 and math.isfinite(sd) else None
    k = sum(1 for value in shuffled if value <= mfe)
    p = (k + 1) / (n + 1)
    pct = 100.0 * (n - k) / n
    statement = (
        f"Predicted structure (ViennaRNA MFE {mfe:.2f} kcal/mol) of the {len(rna)} nt {region} window; more stable "
        f"than {pct:.1f}% of {n} composition-matched (dinucleotide-preserving) shuffles; empirical p = {p:.4g}"
        f" (k = {k} of {n} shuffles as or more stable)."
    )
    return FoldResult(
        region=region,
        length_nt=len(rna),
        mfe_kcal_mol=round(mfe, 2),
        ensemble_free_energy_kcal_mol=round(ensemble, 2),
        dot_bracket=structure,
        n_shuffles=n,
        shuffle_method="Altschul-Erickson dinucleotide-preserving shuffle",
        seed=seed,
        shuffled_mean_mfe=round(mean, 3),
        shuffled_sd_mfe=round(sd, 3) if sd > 0 else None,
        z_score=round(z, 3) if z is not None else None,
        k_as_or_more_stable=k,
        empirical_p=p,
        pct_shuffles_less_stable=round(pct, 1),
        statement=statement,
        vienna_version=version,
        temperature_c=temperature,
    )
