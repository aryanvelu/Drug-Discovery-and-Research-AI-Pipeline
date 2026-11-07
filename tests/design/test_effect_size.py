"""Adversarial tests for effect-size conversions and the published-versus-assumed choice (contract 19.1)."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from bioagents.design.effect_size import (
    EffectSizeError,
    EffectSizeSource,
    choose_effect_size,
    cohens_d_from_means,
    cohens_d_from_t,
    cohens_h,
    d_from_odds_ratio,
    reported_effect_size,
)

QUOTE = "Mean uptake was 10.0 (SD 2.0) in carriers and 8.0 (SD 2.0) in controls."


# ----------------------------------------------------------------------------- conversions


def test_d_from_means_equal_sds():
    c = cohens_d_from_means(10.0, 8.0, 2.0, 2.0)
    assert c.value == pytest.approx(1.0)
    assert c.signed_value == pytest.approx(1.0)
    assert c.direction == "group 1 higher"
    assert c.kind == "cohens_d"
    assert c.evidence_tier == "computational_prediction"


def test_d_from_means_unweighted_rms_of_sds():
    # sqrt((2^2 + 4^2) / 2) = sqrt(10)
    c = cohens_d_from_means(10.0, 8.0, 2.0, 4.0)
    assert c.value == pytest.approx(2.0 / math.sqrt(10.0))


def test_d_from_means_weighted_by_n():
    # pooled = sqrt((4*4 + 14*16) / 18) = sqrt(240/18)
    c = cohens_d_from_means(10.0, 8.0, 2.0, 4.0, 5, 15)
    assert c.value == pytest.approx(2.0 / math.sqrt(240.0 / 18.0))
    assert c.inputs["n1"] == 5 and c.inputs["n2"] == 15


def test_d_from_means_keeps_sign_and_direction():
    c = cohens_d_from_means(8.0, 10.0, 2.0, 2.0)
    assert c.value == pytest.approx(1.0)
    assert c.signed_value == pytest.approx(-1.0)
    assert c.direction == "group 2 higher"


@pytest.mark.parametrize("args", [
    (5.0, 5.0, 1.0, 1.0),               # zero effect
    (5.0, 4.0, 0.0, 1.0),               # zero SD
    (5.0, 4.0, -1.0, 1.0),              # negative SD
    (float("nan"), 4.0, 1.0, 1.0),
    (float("inf"), 4.0, 1.0, 1.0),
    (5.0, 4.0, float("inf"), 1.0),
])
def test_d_from_means_refusals(args):
    with pytest.raises(EffectSizeError):
        cohens_d_from_means(*args)


def test_d_from_means_needs_both_or_neither_n():
    with pytest.raises(EffectSizeError):
        cohens_d_from_means(10.0, 8.0, 2.0, 2.0, 10, None)
    with pytest.raises(EffectSizeError):
        cohens_d_from_means(10.0, 8.0, 2.0, 2.0, 1, 10)


def test_d_from_two_sample_t():
    c = cohens_d_from_t(2.5, 20, 20)
    assert c.value == pytest.approx(2.5 * math.sqrt(1 / 20 + 1 / 20))


def test_d_from_paired_t():
    c = cohens_d_from_t(-3.0, 16)
    assert c.value == pytest.approx(0.75)
    assert c.signed_value == pytest.approx(-0.75)
    assert c.direction == "group 2 higher"


@pytest.mark.parametrize("args", [(0.0, 20, 20), (2.0, 1, 20), (2.0, 20, 1), (float("nan"), 20, 20), (2.0, 1)])
def test_d_from_t_refusals(args):
    with pytest.raises(EffectSizeError):
        cohens_d_from_t(*args)


def test_d_from_odds_ratio():
    assert d_from_odds_ratio(2.0).value == pytest.approx(math.log(2.0) * math.sqrt(3) / math.pi)
    low = d_from_odds_ratio(0.5)
    assert low.signed_value == pytest.approx(-math.log(2.0) * math.sqrt(3) / math.pi)
    assert low.direction == "group 2 higher"


@pytest.mark.parametrize("bad", [1.0, 0.0, -2.0, float("nan"), float("inf")])
def test_d_from_odds_ratio_refusals(bad):
    with pytest.raises(EffectSizeError):
        d_from_odds_ratio(bad)


def test_cohens_h():
    expected = 2 * math.asin(math.sqrt(0.5)) - 2 * math.asin(math.sqrt(0.3))
    c = cohens_h(0.5, 0.3)
    assert c.kind == "cohens_h"
    assert c.value == pytest.approx(expected)
    assert c.value == pytest.approx(0.4115168, abs=1e-6)
    assert cohens_h(0.3, 0.5).signed_value == pytest.approx(-expected)


def test_cohens_h_extremes_are_finite():
    assert cohens_h(1.0, 0.0).value == pytest.approx(math.pi)


@pytest.mark.parametrize("args", [(0.4, 0.4), (1.2, 0.3), (0.3, -0.1), (float("nan"), 0.3)])
def test_cohens_h_refusals(args):
    with pytest.raises(EffectSizeError):
        cohens_h(*args)


def test_reported_effect_size_keeps_sign():
    c = reported_effect_size("cohens_d", -0.4)
    assert c.value == pytest.approx(0.4) and c.signed_value == pytest.approx(-0.4)
    assert reported_effect_size("cohens_h", 0.3).kind == "cohens_h"


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_reported_effect_size_refusals(bad):
    with pytest.raises(EffectSizeError):
        reported_effect_size("cohens_d", bad)


# ----------------------------------------------------------------------------- EffectSizeSource


def published(value: float = 0.8, **kw) -> EffectSizeSource:
    return EffectSizeSource(kind=kw.pop("kind", "cohens_d"), value=value, assumed=False,
                            source_chunk_id=kw.pop("source_chunk_id", "chunk-123"), quote=kw.pop("quote", QUOTE))


def assumed(value: float = 0.5, kind: str = "cohens_d") -> EffectSizeSource:
    return EffectSizeSource(kind=kind, value=value, assumed=True)


def test_published_needs_chunk_and_quote():
    with pytest.raises(ValidationError):
        EffectSizeSource(kind="cohens_d", value=0.8, assumed=False, quote=QUOTE)
    with pytest.raises(ValidationError):
        EffectSizeSource(kind="cohens_d", value=0.8, assumed=False, source_chunk_id="chunk-1")
    with pytest.raises(ValidationError):
        EffectSizeSource(kind="cohens_d", value=0.8, assumed=False)


@pytest.mark.parametrize("field, blank", [("source_chunk_id", "   "), ("quote", "   ")])
def test_published_whitespace_source_refused(field, blank):
    with pytest.raises(ValidationError):
        published(**{field: blank})


def test_quote_word_limit_is_forty():
    assert published(quote=" ".join(["word"] * 40)).quote
    with pytest.raises(ValidationError):
        published(quote=" ".join(["word"] * 41))


def test_assumed_needs_no_source_and_refuses_one():
    assert assumed().source_chunk_id is None
    with pytest.raises(ValidationError):
        EffectSizeSource(kind="cohens_d", value=0.5, assumed=True, source_chunk_id="chunk-1")
    with pytest.raises(ValidationError):
        EffectSizeSource(kind="cohens_d", value=0.5, assumed=True, quote=QUOTE)


@pytest.mark.parametrize("bad", [0.0, -0.3, float("nan"), float("inf")])
def test_source_value_must_be_positive_and_finite(bad):
    with pytest.raises(ValidationError):
        assumed(bad)


def test_overlong_chunk_id_refused():
    with pytest.raises(ValidationError):
        published(source_chunk_id="x" * 65)


# ----------------------------------------------------------------------------- choose_effect_size


def test_choose_takes_the_smaller_assumed_and_says_why():
    choice = choose_effect_size(published=published(0.8), assumed=assumed(0.5))
    assert choice.chosen == "assumed" and choice.value == 0.5
    assert "0.5" in choice.reason and "0.8" in choice.reason and "smaller" in choice.reason
    assert choice.needs_citation_check is True
    assert any("inflated" in note for note in choice.notes)
    assert choice.evidence_tier == "computational_prediction"


def test_choose_takes_the_smaller_published():
    choice = choose_effect_size(published=published(0.4), assumed=assumed(0.5))
    assert choice.chosen == "published" and choice.value == 0.4
    assert choice.needs_citation_check is True


def test_choose_tie_goes_to_published_but_value_is_the_same():
    choice = choose_effect_size(published=published(0.5), assumed=assumed(0.5))
    assert choice.value == 0.5


def test_choose_published_only_needs_citation_check():
    choice = choose_effect_size(published=published(0.8))
    assert choice.chosen == "published" and choice.needs_citation_check is True
    assert choice.notes  # carries the citation note


def test_choose_assumed_only_needs_no_citation_check():
    choice = choose_effect_size(assumed=assumed(0.5))
    assert choice.chosen == "assumed" and choice.needs_citation_check is False
    assert "assumed" in choice.reason and "no source" in choice.reason


def test_choose_refuses_d_versus_h():
    with pytest.raises(EffectSizeError, match="cohens_d"):
        choose_effect_size(published=published(0.8, kind="cohens_d"), assumed=assumed(0.5, kind="cohens_h"))


def test_choose_refuses_nothing():
    with pytest.raises(EffectSizeError):
        choose_effect_size()


def test_choose_refuses_swapped_flags():
    with pytest.raises(EffectSizeError):
        choose_effect_size(published=assumed(0.5))
    with pytest.raises(EffectSizeError):
        choose_effect_size(assumed=published(0.5))
