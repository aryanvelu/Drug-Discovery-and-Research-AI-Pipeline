"""verify_quote: a quote ending in a letter may stop before a citation number glued to its last word (b48d1ec).

Chunks often carry reference numbers flattened into the text: "loss of protective factors.9 Such". Before the
fix, "." followed by a digit counted as the word continuing, so "loss of protective factors" was refused and the
agent shortened its quote until it no longer covered its statement (live run 772751eb).

The new rule: "." or "," followed by a digit ends the word, but only when the quote's own last character is a
letter. Every accepted case here has a refused twin with the same letters (CLAUDE.md: every wording guard needs
an accepted twin, and every widening needs its refusals re-pinned). Pure functions, no DB, no LLM.
"""
from __future__ import annotations

import pytest

from bioagents.retrieval.guard import verify_quote

GLUED_FULL_STOP = "Ageing involves loss of protective factors.9 Such losses accumulate."
GLUED_COMMA = "Ageing involves loss of protective factors,12 and other changes."
QUOTE = "loss of protective factors"


class TestCitationNumberAfterALetterIsAccepted:
    def test_full_stop_then_reference_number(self) -> None:
        check = verify_quote(QUOTE, GLUED_FULL_STOP)
        assert check.ok, check
        assert check.reason == "ok"
        assert check.word_count == 4

    def test_comma_then_multi_digit_reference_number(self) -> None:
        assert verify_quote(QUOTE, GLUED_COMMA).ok

    def test_reference_number_at_the_very_end_of_the_chunk(self) -> None:
        assert verify_quote(QUOTE, "Ageing involves loss of protective factors.9").ok

    def test_reference_range_and_list_after_the_word(self) -> None:
        assert verify_quote(QUOTE, "loss of protective factors.9-11 Such").ok
        assert verify_quote(QUOTE, "loss of protective factors,3,4 and more").ok

    def test_greek_letter_counts_as_a_letter(self) -> None:
        # str.isalpha() is True for Greek letters, and NFKC leaves U+03B1 alone, so "α" ends a word like "s" does.
        assert "α".isalpha()
        assert verify_quote("levels of TNF-α", "Raised levels of TNF-α.4 Such cytokines").ok
        assert verify_quote("levels of TNF-α", "Raised levels of TNF-α,4 and IL-1β").ok

    def test_the_whole_glued_text_still_verifies(self) -> None:
        assert verify_quote("protective factors.9 Such", GLUED_FULL_STOP).ok

    def test_quote_ending_in_the_full_stop_still_verifies(self) -> None:
        assert verify_quote("loss of protective factors.", GLUED_FULL_STOP).ok


class TestDeliberateWidening:
    """Known, accepted cost of the fix: a letter-ending token before ".digit" is now treated as a citation number.

    "APOE.4" and "Fig.7" are rare spellings, and the text quoted is still verbatim; pinned so that a later change
    to this behaviour is a decision rather than an accident.
    """

    def test_gene_symbol_before_dotted_digit_is_accepted_deliberately(self) -> None:
        assert verify_quote("APOE", "carriers of APOE.4 alleles").ok

    def test_figure_abbreviation_before_digit_is_accepted_deliberately(self) -> None:
        assert verify_quote("Fig", "as shown in Fig.7 above").ok


class TestStillRefused:
    """The refused twins: same letters, but the quote really does cut a word or number in half."""

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("5", "a dose of 0.5 mg daily"),  # ends in a digit: a decimal, not a citation
            ("5 mg", "a dose of 0.5 mg daily"),  # starts mid-number
            ("5 mg", "a dose of 0,5 mg daily"),  # decimal comma
            ("1", "a cohort of 1,234 people"),  # ends in a digit before a thousands comma
            ("0", "a ratio of 0.5 was seen"),  # ends in a digit before ".5": the rule is for letters only
            ("tau", "the tau.protein aggregates"),  # "." followed by a letter still joins
            ("IL", "serum IL-6 was raised"),  # hyphen joins are untouched
            ("significant", "the result was non-significant overall"),
            ("APOE", "carriers of APOE4 were enrolled"),  # a digit glued with no punctuation
            ("factors", "loss of protective factors9 Such"),  # same, on the motivating word
            ("v", "release v1.5 of the tool"),
        ],
    )
    def test_refused(self, quote: str, chunk: str) -> None:
        check = verify_quote(quote, chunk)
        assert not check.ok, (quote, chunk)
        assert check.reason == "not_found"

    def test_comma_followed_by_a_letter_still_joins(self) -> None:
        assert not verify_quote("factors", "protective factors,and more").ok

    def test_number_ending_quote_before_comma_digit_refused(self) -> None:
        # "risk 2" must not verify against "risk 2,5": the quote ends in a digit, so the old rule stands.
        assert not verify_quote("risk 2", "a relative risk 2,5 times higher").ok

    def test_cutting_into_the_start_of_a_word_is_still_refused(self) -> None:
        # The fix only touches the end of a quote; the start check is unchanged.
        assert not verify_quote("rotective factors", GLUED_FULL_STOP).ok


class TestLoneFinalLetterGetsNoExemption:
    """A quote ending in a one-letter token (an HGVS prefix such as "c" of "c.388T>C") is not a word before a citation."""

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("the variant c", "the variant c.388T>C was common"),
            ("the variant g", "the variant g.12345A>G was common"),
            ("c", "c.388T>C"),
        ],
    )
    def test_refused(self, quote: str, chunk: str) -> None:
        assert not verify_quote(quote, chunk).ok

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("levels of TNF-α", "high levels of TNF-α.4 and"),  # hyphen before the final letter: still a word
            ("soluble Aβ", "soluble Aβ.9 Next"),  # two letters
        ],
    )
    def test_accepted_twins(self, quote: str, chunk: str) -> None:
        assert verify_quote(quote, chunk).ok


class TestQuoteEdgeMustNotCutANumber:
    """A quote whose edge is a number's "." or "," must not cut off the rest of that number (contract line 355)."""

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("the cohort included 1,", "the cohort included 1,234 patients"),  # number check would read "1"
            ("with p = 0.", "with p = 0.05 overall"),
            (",234 patients", "the cohort included 1,234 patients"),  # same, at the start
            (".05 overall", "with p = 0.05 overall"),
        ],
    )
    def test_refused(self, quote: str, chunk: str) -> None:
        assert not verify_quote(quote, chunk).ok

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("the score was 5.", "the score was 5. Then it fell"),  # a sentence-ending full stop
            ("the score was 5,", "the score was 5, then it fell"),  # a clause comma
            ("the cohort included 1,234", "the cohort included 1,234 patients"),  # the whole number
            ("protective factors.", "loss of protective factors.9 Such"),  # letter before the stop: not a number
        ],
    )
    def test_accepted_twins(self, quote: str, chunk: str) -> None:
        assert verify_quote(quote, chunk).ok
