"""Effect-size conversions and the published-versus-assumed choice (contract 19.1, piece 9.1).

Conversions: Cohen's d from two means and SDs, from a t statistic and n, from an odds ratio, and Cohen's h
from two proportions. Every value is returned as a magnitude (power needs effect_size > 0) with the signed
value and the direction kept beside it.

Provenance rule: a published effect size carries a `source_chunk_id` and a verbatim `quote` (at most 40
words). This module only carries them; the shared citation check in the agentic layer decides whether the
chunk was retrieved and the quote is verbatim. An effect size without a source must say `assumed=True`.
When a published and an assumed value both exist, the smaller is used and the choice is stated, because
published effect sizes tend to be inflated.
"""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

COMPUTATIONAL_TIER = "computational_prediction"
EffectSizeKind = Literal["cohens_d", "cohens_h"]
MAX_QUOTE_WORDS = 40
CITATION_NOTE = (
    "The source_chunk_id and quote are carried, not checked, here: the shared citation check in the agentic "
    "layer decides whether the chunk was retrieved and the quote is verbatim."
)
INFLATION_NOTE = "Published effect sizes tend to be inflated, so the smaller of the published and assumed values is used."
_MAX_CHUNK_ID_CHARS = 64


class EffectSizeError(ValueError):
    """A conversion was asked for with inputs that give no finite, non-zero effect size."""


class EffectSizeConversion(BaseModel):
    """One converted effect size: its magnitude, sign, the formula used and its inputs."""

    kind: EffectSizeKind
    value: float  # magnitude, > 0
    signed_value: float
    direction: Literal["group 1 higher", "group 2 higher"]
    method: str
    formula: str
    inputs: dict[str, float | int | None]
    evidence_tier: Literal["computational_prediction"] = COMPUTATIONAL_TIER


class EffectSizeSource(BaseModel):
    """An effect size with where it came from: a cited chunk and quote, or assumed=True."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: EffectSizeKind
    value: float = Field(gt=0)
    assumed: bool
    source_chunk_id: str | None = Field(default=None, min_length=1, max_length=_MAX_CHUNK_ID_CHARS)
    quote: str | None = Field(default=None, min_length=1, max_length=400)

    @model_validator(mode="after")
    def _check_source(self) -> EffectSizeSource:
        if not math.isfinite(self.value):
            raise ValueError("value must be a finite number")
        has_source = self.source_chunk_id is not None or self.quote is not None
        if self.assumed and has_source:
            raise ValueError("an assumed effect size has no source_chunk_id or quote; send assumed=false to cite one")
        if not self.assumed:
            if not (self.source_chunk_id and self.source_chunk_id.strip() and self.quote and self.quote.strip()):
                raise ValueError("a published effect size needs both source_chunk_id and quote, or assumed=true")
            if len(self.quote.split()) > MAX_QUOTE_WORDS:
                raise ValueError(f"quote must be at most {MAX_QUOTE_WORDS} words")
        return self


class EffectSizeChoice(BaseModel):
    """Which effect size to plan with, and why."""

    kind: EffectSizeKind
    value: float
    chosen: Literal["published", "assumed"]
    reason: str
    published: EffectSizeSource | None
    assumed: EffectSizeSource | None
    needs_citation_check: bool  # True whenever a published value is present
    notes: list[str]
    evidence_tier: Literal["computational_prediction"] = COMPUTATIONAL_TIER


# ----------------------------------------------------------------------------- conversions


def _finite(name: str, value: float) -> float:
    """The value as a float, or EffectSizeError if it is not a finite number."""
    number = float(value)
    if not math.isfinite(number):
        raise EffectSizeError(f"{name} must be a finite number")
    return number


def _conversion(kind: EffectSizeKind, signed: float, method: str, formula: str,
                inputs: dict[str, float | int | None]) -> EffectSizeConversion:
    """Package a signed effect size; a zero or non-finite one raises (power needs effect_size > 0)."""
    if not math.isfinite(signed):
        raise EffectSizeError(f"{method} gave a non-finite effect size")
    if signed == 0:
        raise EffectSizeError(f"{method} gave an effect size of 0; no power calculation can plan for no difference")
    return EffectSizeConversion(
        kind=kind, value=abs(signed), signed_value=signed,
        direction="group 1 higher" if signed > 0 else "group 2 higher",
        method=method, formula=formula, inputs=inputs,
    )


def cohens_d_from_means(
    mean1: float, mean2: float, sd1: float, sd2: float, n1: int | None = None, n2: int | None = None,
) -> EffectSizeConversion:
    """Cohen's d from two means and SDs: pooled SD weighted by n when both n are given, else the RMS of the SDs."""
    m1, m2, s1, s2 = (_finite(k, v) for k, v in (("mean1", mean1), ("mean2", mean2), ("sd1", sd1), ("sd2", sd2)))
    if s1 <= 0 or s2 <= 0:
        raise EffectSizeError("sd1 and sd2 must be > 0")
    if (n1 is None) != (n2 is None):
        raise EffectSizeError("give both n1 and n2, or neither")
    if n1 is not None and n2 is not None:
        if n1 < 2 or n2 < 2:
            raise EffectSizeError("n1 and n2 must each be >= 2")
        pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        formula = "d = (mean1 - mean2) / sqrt(((n1-1) sd1^2 + (n2-1) sd2^2) / (n1 + n2 - 2))"
    else:
        pooled = math.sqrt((s1**2 + s2**2) / 2)
        formula = "d = (mean1 - mean2) / sqrt((sd1^2 + sd2^2) / 2)"
    return _conversion("cohens_d", (m1 - m2) / pooled, "Cohen's d from means and SDs", formula,
                       {"mean1": m1, "mean2": m2, "sd1": s1, "sd2": s2, "n1": n1, "n2": n2})


def cohens_d_from_t(t: float, n1: int, n2: int | None = None) -> EffectSizeConversion:
    """Cohen's d from a t statistic: two-sample when n2 is given (t sqrt(1/n1 + 1/n2)), else paired d_z (t / sqrt(n))."""
    tt = _finite("t", t)
    if n1 < 2 or (n2 is not None and n2 < 2):
        raise EffectSizeError("each n must be >= 2")
    if n2 is None:
        return _conversion("cohens_d", tt / math.sqrt(n1), "Cohen's d_z from a paired or one-sample t",
                           "d_z = t / sqrt(n)", {"t": tt, "n1": n1, "n2": None})
    return _conversion("cohens_d", tt * math.sqrt(1 / n1 + 1 / n2), "Cohen's d from a two-sample t",
                       "d = t * sqrt(1/n1 + 1/n2)", {"t": tt, "n1": n1, "n2": n2})


def d_from_odds_ratio(odds_ratio: float) -> EffectSizeConversion:
    """Cohen's d from an odds ratio by the logistic approximation d = ln(OR) sqrt(3) / pi."""
    ratio = _finite("odds_ratio", odds_ratio)
    if ratio <= 0:
        raise EffectSizeError("odds_ratio must be > 0")
    return _conversion("cohens_d", math.log(ratio) * math.sqrt(3) / math.pi,
                       "Cohen's d from an odds ratio (logistic approximation)", "d = ln(OR) * sqrt(3) / pi",
                       {"odds_ratio": ratio})


def cohens_h(p1: float, p2: float) -> EffectSizeConversion:
    """Cohen's h for two proportions: 2 asin(sqrt(p1)) - 2 asin(sqrt(p2))."""
    a, b = _finite("p1", p1), _finite("p2", p2)
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise EffectSizeError("p1 and p2 must be proportions in [0, 1]")
    return _conversion("cohens_h", 2 * math.asin(math.sqrt(a)) - 2 * math.asin(math.sqrt(b)),
                       "Cohen's h from two proportions", "h = 2 asin(sqrt(p1)) - 2 asin(sqrt(p2))",
                       {"p1": a, "p2": b})


def reported_effect_size(kind: EffectSizeKind, value: float) -> EffectSizeConversion:
    """An effect size given directly (from a paper or assumed), kept as reported with its magnitude taken."""
    signed = _finite("value", value)
    label = "Cohen's d" if kind == "cohens_d" else "Cohen's h"
    return _conversion(kind, signed, f"{label} as given", "no conversion", {"value": signed})


# ----------------------------------------------------------------------------- published versus assumed


def choose_effect_size(
    published: EffectSizeSource | None = None, assumed: EffectSizeSource | None = None,
) -> EffectSizeChoice:
    """Pick the effect size to plan with: the smaller of published and assumed when both exist, choice stated."""
    if published is None and assumed is None:
        raise EffectSizeError("no effect size given: send a published value with its source, or an assumed one")
    if published is not None and published.assumed:
        raise EffectSizeError("the published value is marked assumed=true; send it as the assumed value")
    if assumed is not None and not assumed.assumed:
        raise EffectSizeError("the assumed value is marked assumed=false; send it as the published value")
    if published is not None and assumed is not None and published.kind != assumed.kind:
        raise EffectSizeError(f"cannot compare a {published.kind} with a {assumed.kind}; convert them to one kind")
    notes: list[str] = []
    if published is not None:
        notes.append(CITATION_NOTE)
    if published is not None and assumed is not None:
        notes.append(INFLATION_NOTE)
        if assumed.value < published.value:
            chosen, value = "assumed", assumed.value
            reason = f"assumed {assumed.value} is smaller than published {published.value}, so the assumed value is used"
        else:
            chosen, value = "published", published.value
            reason = (f"published {published.value} is not larger than assumed {assumed.value}, "
                      "so the published value is used")
    elif published is not None:
        chosen, value, reason = "published", published.value, "only a published value was given"
    else:
        assert assumed is not None
        chosen, value, reason = "assumed", assumed.value, "assumed, no source"
    kind = (published or assumed).kind  # type: ignore[union-attr]
    return EffectSizeChoice(
        kind=kind, value=value, chosen=chosen, reason=reason, published=published, assumed=assumed,
        needs_citation_check=published is not None, notes=notes,
    )
