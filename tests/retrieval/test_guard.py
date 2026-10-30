"""Citation guard (project rule 5): normalize_text, verify_quote, check_cited_ids. Pure functions, no DB, no LLM.

Cases already pinned in test_hardening_regressions.py (word boundaries, super/subscripts, primes, the
unstripped-quote fallback, bool/None/str IDs) are not repeated here; this file covers the rest of the contract.
"""
from __future__ import annotations

import random
import time

import pytest

from bioagents.retrieval.guard import IdCheck, QuoteCheck, check_cited_ids, normalize_text, verify_quote

# A realistic neuroscience passage with the characters that make quote checking hard: curly quotes,
# a prime mark, superscripts, subscripts, a Greek letter and a minus sign. No phrase is repeated.
CHUNK = (
    "Background: The TREM2 R47H variant increases the risk of Alzheimer’s disease roughly two- to four-fold. "
    "In P301L tau transgenic mice, Aβ42 deposition was reduced by 35% (p < 0.05) after treatment. "
    "We mapped transcription start sites in the 5′ UTR of MAPT, and measured 10⁻⁶ M concentrations of H₂O₂ "
    "in the culture medium. Microglia expressing α-synuclein inclusions showed a log2 fold change of −1.5 "
    "relative to controls, whereas neurons were “largely unaffected” by the same exposure. "
    "These findings support a model in which impaired phagocytosis contributes to plaque compaction."
)


# ======================================================================================== normalize_text

class TestNormalizeText:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("x³", "x^3"),
            ("Ca²⁺", "Ca^2+"),
            ("aⁿ", "a^n"),
            ("xⁱ", "x^i"),
            ("10⁻³ to 10⁻⁶", "10^-3 to 10^-6"),
            ("CO₂", "CO_2"),
            ("H₂O₂", "H_2O_2"),
            ("x₍₁₎", "x_(1)"),
            ("x²₃", "x^2_3"),
            ("Fe³⁺ and Fe²⁺", "Fe^3+ and Fe^2+"),
        ],
    )
    def test_super_and_subscript_forms(self, raw: str, expected: str) -> None:
        assert normalize_text(raw) == expected

    def test_a_plain_digit_never_equals_a_superscript_or_subscript(self) -> None:
        assert normalize_text("10²") != normalize_text("102")
        assert normalize_text("H₂O") != normalize_text("H2O")
        assert normalize_text("10²") != normalize_text("10₂")

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("5′", "5'"),
            ("3″", '3"'),
            ("5′-AUG-3′", "5'-AUG-3'"),
            ("5′ UTR and 3′ UTR", "5' UTR and 3' UTR"),
        ],
    )
    def test_prime_marks(self, raw: str, expected: str) -> None:
        assert normalize_text(raw) == expected

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("ﬁnding", "finding"),  # fi ligature
            ("ﬂuorescence", "fluorescence"),  # fl ligature
            ("ﬃcient", "fficient"),  # ffi ligature
            ("１２３", "123"),  # full-width digits
            ("ＴＲＥＭ２", "TREM2"),  # full-width Latin letters and digit
            ("Ｒ４７Ｈ", "R47H"),
            ("µM", "μM"),  # micro sign becomes Greek mu
            ("Å", "Å"),  # angstrom sign becomes A with ring
            ("é", "é"),  # e + combining acute becomes the precomposed e-acute
            ("Ⅳ", "IV"),  # roman numeral four
            ("＂a＂", '"a"'),  # full-width quotation marks
        ],
    )
    def test_nfkc_folding(self, raw: str, expected: str) -> None:
        assert normalize_text(raw) == expected

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("“a”", '"a"'),
            ("‘a’", "'a'"),
            ("„a‟", '"a"'),
            ("‚a‛", "'a'"),
            ("Alzheimer’s", "Alzheimer's"),
            ("“It’s ‘nested’”", "\"It's 'nested'\""),
        ],
    )
    def test_curly_quotes_and_apostrophes_become_straight(self, raw: str, expected: str) -> None:
        assert normalize_text(raw) == expected

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("a b", "a b"),
            ("a b", "a b"),  # no-break space
            ("a\tb\nc\r\nd", "a b c d"),
            ("a\rb", "a b"),
            ("  a   b  ", "a b"),
            ("a b", "a b"),  # em space
            ("a b", "a b"),  # thin space
            ("a　b", "a b"),  # ideographic space
            ("a b c", "a b c"),  # line and paragraph separators
            ("a\x85b", "a b"),  # next line
            ("a\x0b\x0cb", "a b"),  # vertical tab, form feed
            ("\n\n  a   \t b\n", "a b"),
        ],
    )
    def test_whitespace_runs_collapse_to_one_space(self, raw: str, expected: str) -> None:
        assert normalize_text(raw) == expected

    @pytest.mark.parametrize("raw", ["", " ", "\n\t   ", "\r\n"])
    def test_blank_input_gives_empty_string(self, raw: str) -> None:
        assert normalize_text(raw) == ""

    @pytest.mark.parametrize("dash", ["-", "–", "—", "−", "‐"])
    def test_dashes_and_minus_signs_are_not_altered(self, dash: str) -> None:
        assert normalize_text(f"a{dash}b {dash}1") == f"a{dash}b {dash}1"

    def test_the_different_dash_characters_stay_different(self) -> None:
        forms = {normalize_text(f"α{d}synuclein") for d in ["-", "–", "—", "−"]}
        assert len(forms) == 4

    @pytest.mark.parametrize("invisible", ["​", "‌", "‍", "﻿", "­", "⁠"])
    def test_zero_width_and_invisible_characters_are_removed(self, invisible: str) -> None:
        # Category Cf (format) characters are removed, so "in<soft hyphen>significant" becomes "insignificant".
        assert normalize_text(f"TREM2{invisible}R47H") == "TREM2R47H"

    def test_plain_ascii_is_unchanged(self) -> None:
        text = "The quick brown fox, jumping over 13 lazy dogs (n = 5)."
        assert normalize_text(text) == text

    def test_is_idempotent_on_the_realistic_passage_and_on_tricky_strings(self) -> None:
        samples = [
            CHUNK,
            "10²  H₂O  5′ UTR “quoted” ﬁnding １２３",
            "a  b\n\nc",
            "’‘“”„‟‚‛",
            "",
        ]
        for sample in samples:
            once = normalize_text(sample)
            assert normalize_text(once) == once

    def test_realistic_passage_normalises_as_expected(self) -> None:
        out = normalize_text(CHUNK)
        assert "Alzheimer's disease" in out
        assert "5' UTR" in out
        assert "10^-6 M" in out
        assert "H_2O_2" in out
        assert '"largely unaffected"' in out
        assert "  " not in out and " " not in out
        assert "−1.5" in out  # minus sign untouched

    def test_one_megabyte_input(self) -> None:
        unit = "TREM2 R47H, 10² H₂O 5′ “x”\n"
        text = unit * (1_000_000 // len(unit) + 1)
        start = time.perf_counter()
        out = normalize_text(text)
        assert time.perf_counter() - start < 10
        assert out.startswith("TREM2 R47H, 10^2 H_2O 5' \"x\" TREM2")
        assert "\n" not in out and " " not in out

    def test_one_megabyte_of_whitespace(self) -> None:
        assert normalize_text(" \t\n" * 400_000) == ""


# ======================================================================================== verify_quote

class TestVerifyQuoteBasics:
    def test_exact_substring_of_a_sentence(self) -> None:
        result = verify_quote("The TREM2 R47H variant increases the risk", CHUNK)
        assert result == QuoteCheck(ok=True, reason="ok", word_count=7)

    def test_result_type_and_fields(self) -> None:
        result = verify_quote("TREM2 R47H", CHUNK)
        assert isinstance(result, QuoteCheck)
        assert set(result.model_dump()) == {"ok", "reason", "word_count"}

    @pytest.mark.parametrize("quote", ["trem2 r47h", "Trem2 R47H", "TREM2 r47h", "THE TREM2 R47H"])
    def test_matching_is_case_sensitive(self, quote: str) -> None:
        result = verify_quote(quote, CHUNK)
        assert not result.ok and result.reason == "not_found"

    def test_quote_must_be_contiguous(self) -> None:
        result = verify_quote("TREM2 R47H risk of Alzheimer's disease", CHUNK)  # skips "variant increases the"
        assert not result.ok and result.reason == "not_found"

    def test_changed_word_is_not_found(self) -> None:
        assert verify_quote("The TREM2 R47H variant decreases the risk", CHUNK).reason == "not_found"

    def test_added_word_is_not_found(self) -> None:
        assert verify_quote("The TREM2 R47H variant strongly increases the risk", CHUNK).reason == "not_found"

    def test_spaces_are_significant(self) -> None:
        assert verify_quote("TREM2R47H", CHUNK).reason == "not_found"
        assert verify_quote("(p<0.05)", CHUNK).reason == "not_found"  # the passage has "(p < 0.05)"
        assert verify_quote("(p < 0.05)", CHUNK).ok

    def test_extra_internal_whitespace_in_the_quote_is_collapsed(self) -> None:
        assert verify_quote("TREM2   R47H\t\tvariant\n increases", CHUNK).ok

    def test_leading_and_trailing_whitespace_in_the_quote_is_ignored(self) -> None:
        assert verify_quote("   TREM2 R47H variant \n", CHUNK).ok

    def test_quote_may_end_with_the_chunk_s_last_word_and_start_with_its_first(self) -> None:
        chunk = "alpha beta gamma delta"
        assert verify_quote("alpha beta", chunk).ok  # prefix
        assert verify_quote("gamma delta", chunk).ok  # suffix
        assert verify_quote("beta gamma", chunk).ok  # middle
        assert verify_quote("alpha beta gamma delta", chunk).ok  # the whole chunk

    def test_quote_longer_than_the_chunk_is_not_found(self) -> None:
        chunk = "alpha beta"
        assert verify_quote("alpha beta gamma", chunk).reason == "not_found"
        assert verify_quote("zeta alpha beta", chunk).reason == "not_found"

    def test_single_word_quote_equal_to_the_whole_chunk(self) -> None:
        assert verify_quote("TREM2", "TREM2").ok

    @pytest.mark.parametrize(
        "quote, ok",
        [
            ("R47", False),  # ends in the middle of "R47H"
            ("47H", False),  # starts in the middle of "R47H"
            ("R47H", True),
            ("Aβ4", False),
            ("42", False),
            ("Aβ42", True),
            ("P301", False),
            ("P301L tau", True),
        ],
    )
    def test_variant_names_need_whole_tokens(self, quote: str, ok: bool) -> None:
        assert verify_quote(quote, CHUNK).ok is ok

    def test_greek_letters_count_as_letters_for_word_boundaries(self) -> None:
        assert not verify_quote("synuclein", "αsynuclein").ok  # a Greek letter right before blocks the match
        # "-" followed by a letter joins words ("α-synuclein" is one term), so "synuclein" alone is a partial word.
        assert verify_quote("synuclein inclusions", CHUNK).reason == "not_found"
        assert verify_quote("α-synuclein inclusions", CHUNK).ok

    def test_overlapping_occurrences_are_considered(self) -> None:
        # The first occurrence ("xa a") starts mid-word; the overlapping one ("a a" at index 3) is valid.
        assert verify_quote("a a", "xa a a").ok

    def test_line_break_hyphenation_is_not_repaired(self) -> None:
        chunk = "Microglia showed signifi-\ncant changes."
        assert verify_quote("significant changes", chunk).reason == "not_found"
        assert verify_quote("signifi- cant changes", chunk).ok  # the newline is just whitespace

    def test_empty_and_whitespace_only_chunks(self) -> None:
        assert verify_quote("TREM2", "").reason == "not_found"
        assert verify_quote("TREM2", "   \n\t ").reason == "not_found"
        assert verify_quote("", "").reason == "empty"

    def test_chunk_text_is_not_modified_by_the_check(self) -> None:
        before = CHUNK
        verify_quote("TREM2 R47H", CHUNK)
        assert CHUNK == before


class TestVerifyQuoteNormalisation:
    def test_curly_chunk_matches_straight_quote_and_the_reverse(self) -> None:
        assert verify_quote("risk of Alzheimer's disease", CHUNK).ok  # chunk has U+2019
        assert verify_quote("risk of Alzheimer’s disease", CHUNK.replace("’", "'")).ok
        assert verify_quote('neurons were "largely unaffected" by', CHUNK).ok  # chunk has curly double quotes

    def test_prime_in_chunk_matches_apostrophe_in_quote(self) -> None:
        assert verify_quote("sites in the 5' UTR of MAPT", CHUNK).ok

    def test_superscripts_in_chunk_verify_against_themselves(self) -> None:
        assert verify_quote("measured 10⁻⁶ M concentrations of H₂O₂", CHUNK).ok

    def test_plain_digits_do_not_stand_in_for_superscripts(self) -> None:
        assert verify_quote("measured 10-6 M concentrations", CHUNK).reason == "not_found"
        assert verify_quote("measured 106 M concentrations", CHUNK).reason == "not_found"
        assert verify_quote("concentrations of H2O2", CHUNK).reason == "not_found"

    def test_non_breaking_and_unusual_whitespace_in_the_chunk(self) -> None:
        chunk = "The TREM2 R47H\r\nvariant\t\tincreases the risk."
        assert verify_quote("TREM2 R47H variant increases the risk", chunk).ok

    def test_mixed_line_breaks_in_the_quote(self) -> None:
        assert verify_quote("TREM2\r\nR47H\rvariant\nincreases", CHUNK).ok

    def test_ligatures_full_width_digits_and_micro_sign(self) -> None:
        assert verify_quote("finding", "A ﬁnding of note").ok
        assert verify_quote("ﬁnding", "A finding of note").ok
        assert verify_quote("R47H", "variant R４７H here").ok
        assert verify_quote("R４７H", "variant R47H here").ok
        assert verify_quote("10 µM", "at 10 μM the cells died").ok  # micro sign vs Greek mu

    def test_decomposed_and_precomposed_accents_match(self) -> None:
        assert verify_quote("café", "a café visit").ok
        assert verify_quote("café", "a café visit").ok

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("α–synuclein", "Microglia expressing α-synuclein inclusions"),  # en dash vs hyphen
            ("α-synuclein", "Microglia expressing α–synuclein inclusions"),
            ("change of -1.5", "a log2 fold change of −1.5 relative"),  # hyphen-minus vs minus sign
            ("change of −1.5", "a log2 fold change of -1.5 relative"),
            ("two—to four", "roughly two- to four-fold"),  # em dash vs hyphen
        ],
    )
    def test_different_dashes_are_not_equivalent(self, quote: str, chunk: str) -> None:
        assert verify_quote(quote, chunk).reason == "not_found"

    def test_minus_sign_verifies_against_itself(self) -> None:
        assert verify_quote("fold change of −1.5 relative", CHUNK).ok

    @pytest.mark.parametrize("invisible", ["​", "‌", "‍", "﻿", "­"])
    def test_invisible_character_is_ignored_on_either_side(self, invisible: str) -> None:
        # Invisible format characters are removed from quote and chunk alike; a space is not an invisible character.
        with_it = f"The TREM2{invisible}R47H variant"
        assert verify_quote("TREM2 R47H variant", with_it).reason == "not_found"
        assert verify_quote("TREM2R47H variant", with_it).ok
        assert verify_quote(f"TREM2{invisible}R47H variant", "The TREM2R47H variant").ok
        assert verify_quote(f"TREM2{invisible}R47H variant", "The TREM2 R47H variant").reason == "not_found"

    def test_invisible_character_present_in_both_still_matches(self) -> None:
        text = "The TREM2​R47H variant"
        assert verify_quote("TREM2​R47H variant", text).ok

    def test_zero_width_space_hidden_in_a_quoted_word_cannot_borrow_a_longer_word(self) -> None:
        # An invisible character inside a quoted word is removed, so the quote is "significant" and verifies
        # against the chunk's own word, but never against a longer word that merely contains it.
        assert verify_quote("signifi​cant", "The effect was significant.").ok
        assert verify_quote("signifi​cant", "The effect was insignificant.").reason == "not_found"


class TestVerifyQuoteWrappingMarks:
    @pytest.mark.parametrize(
        "quote",
        [
            '"TREM2 R47H variant"',
            "“TREM2 R47H variant”",
            "'TREM2 R47H variant'",
            "‘TREM2 R47H variant’",
            '""TREM2 R47H variant""',
            "“‘TREM2 R47H variant’”",
            '" TREM2 R47H variant "',
            "＂TREM2 R47H variant＂",
            '  "TREM2 R47H variant"  ',
        ],
    )
    def test_marks_around_the_whole_quote_are_stripped(self, quote: str) -> None:
        result = verify_quote(quote, CHUNK)
        assert result.ok, result
        assert result.word_count == 3  # the marks are not counted as words

    def test_marks_inside_the_chunk_around_the_same_text_are_fine(self) -> None:
        assert verify_quote("“largely unaffected”", CHUNK).ok  # the chunk has these marks too
        assert verify_quote("largely unaffected", CHUNK).ok

    def test_wrapped_quote_that_is_not_in_the_chunk(self) -> None:
        assert verify_quote('"TREM2 R47H variant decreases"', CHUNK).reason == "not_found"

    def test_wrapped_partial_word_is_still_rejected(self) -> None:
        assert verify_quote('"R47"', CHUNK).reason == "not_found"

    @pytest.mark.parametrize("quote", ['""', "“”", "''", '"  "', "‘ ’", '""""'])
    def test_only_marks_is_empty(self, quote: str) -> None:
        result = verify_quote(quote, CHUNK)
        assert result == QuoteCheck(ok=False, reason="empty", word_count=0)

    def test_marks_are_only_stripped_when_they_wrap_the_whole_quote(self) -> None:
        assert verify_quote('"TREM2" R47H', 'The "TREM2" R47H variant').ok
        assert verify_quote('"TREM2" R47H', "The TREM2 R47H variant").reason == "not_found"

    def test_too_long_check_ignores_the_wrapping_marks(self) -> None:
        words = " ".join(f"w{i}" for i in range(41))
        result = verify_quote(f'"{words}"', words)
        assert result.reason == "too_long" and result.word_count == 41


class TestVerifyQuoteEmptyAndLimits:
    @pytest.mark.parametrize("quote", ["", " ", "   \n\t", " ", " 　", "\r\n\r\n"])
    def test_empty_or_blank_quote(self, quote: str) -> None:
        assert verify_quote(quote, CHUNK) == QuoteCheck(ok=False, reason="empty", word_count=0)

    def test_empty_quote_against_empty_chunk(self) -> None:
        assert verify_quote("", "").reason == "empty"

    def test_exactly_forty_words_passes(self) -> None:
        words = [f"word{i}" for i in range(60)]
        chunk = " ".join(words)
        result = verify_quote(" ".join(words[10:50]), chunk)
        assert result == QuoteCheck(ok=True, reason="ok", word_count=40)

    def test_forty_one_words_is_too_long_even_though_it_is_in_the_chunk(self) -> None:
        words = [f"word{i}" for i in range(60)]
        result = verify_quote(" ".join(words[10:51]), " ".join(words))
        assert result == QuoteCheck(ok=False, reason="too_long", word_count=41)

    def test_words_are_counted_after_normalisation_and_across_any_whitespace(self) -> None:
        words = [f"w{i}" for i in range(40)]
        messy = " ".join(words[:10]) + "\n\n" + "\t".join(words[10:20]) + "   " + " ".join(words[20:])
        chunk = " ".join(words)
        assert verify_quote(messy, chunk) == QuoteCheck(ok=True, reason="ok", word_count=40)

    @pytest.mark.parametrize("max_words, quote, expected_reason", [
        (1, "TREM2", "ok"),
        (1, "TREM2 R47H", "too_long"),
        (2, "TREM2 R47H", "ok"),
        (2, "TREM2 R47H variant", "too_long"),
        (100, "TREM2 R47H variant", "ok"),
    ])
    def test_custom_max_words(self, max_words: int, quote: str, expected_reason: str) -> None:
        assert verify_quote(quote, CHUNK, max_words=max_words).reason == expected_reason

    @pytest.mark.parametrize("bad", [0, -1, -40])
    def test_max_words_below_one_raises(self, bad: int) -> None:
        with pytest.raises(ValueError):
            verify_quote("TREM2", CHUNK, max_words=bad)

    def test_max_words_is_validated_before_anything_else(self) -> None:
        with pytest.raises(ValueError):
            verify_quote("", CHUNK, max_words=0)

    def test_very_many_words_reports_the_real_count(self) -> None:
        quote = " ".join(["w"] * 100_000)
        result = verify_quote(quote, "w")
        assert result.reason == "too_long" and result.word_count == 100_000

    @pytest.mark.parametrize("quote", [
        "results … were clear",
        "Results show…",
        "…and then",
        "results ⋯ were clear",
        "results ⋯",
        "results.... were clear",
        "results...",
        '"results ... were clear"',
    ])
    def test_ellipsis_variants_are_rejected_even_if_the_chunk_has_the_same_text(self, quote: str) -> None:
        for chunk in (quote, normalize_text(quote), f"x {quote} y", CHUNK):
            result = verify_quote(quote, chunk)
            assert not result.ok and result.reason == "ellipsis"

    def test_two_dots_and_spaced_dots_are_not_an_ellipsis(self) -> None:
        assert verify_quote("end.. start", "the end.. start of it").ok
        assert verify_quote("a . b", "x a . b y").ok

    def test_ellipsis_reports_the_word_count(self) -> None:
        # The ellipsis character is normalised to "..." and counts as a word of its own.
        assert verify_quote("one … two three", "").word_count == 4

    def test_check_order_too_long_then_ellipsis_then_not_found(self) -> None:
        long_with_ellipsis = " ".join(["w"] * 41) + " ..."
        assert verify_quote(long_with_ellipsis, "w").reason == "too_long"
        assert verify_quote("a ... b", "zzz").reason == "ellipsis"
        assert verify_quote("a b", "zzz").reason == "not_found"
        assert verify_quote("   ", "zzz").reason == "empty"

    def test_ellipsis_in_the_chunk_only_is_irrelevant(self) -> None:
        assert verify_quote("before the gap", "text before the gap ... and after").ok


class TestVerifyQuoteProperties:
    """Property-style checks over every whitespace-token span of the realistic passage."""

    TOKENS = CHUNK.split()
    # Rule 5 sign rule: a span that starts with a number right after a sign or comparison character ("< 0.05)")
    # cuts the number out of its comparison and is rejected on purpose; see test_guard_signs_and_dashes.py.
    SIGNS = "-+\u2212\u00b1<>\u2264\u2265~\u2248"

    def cuts_a_signed_number(self, index: int) -> bool:
        return index > 0 and self.TOKENS[index][0].isdigit() and self.TOKENS[index - 1][-1] in self.SIGNS

    def spans(self, rng: random.Random, n: int, min_len: int = 1, max_len: int = 40) -> list[list[str]]:
        out = []
        while len(out) < n:
            length = rng.randint(min_len, min(max_len, len(self.TOKENS)))
            start = rng.randint(0, len(self.TOKENS) - length)
            if self.cuts_a_signed_number(start):
                continue
            out.append(self.TOKENS[start : start + length])
        return out

    def test_every_token_span_of_the_chunk_verifies(self) -> None:
        rng = random.Random(20261029)
        for tokens in self.spans(rng, 300):
            quote = " ".join(tokens)
            result = verify_quote(quote, CHUNK)
            assert result.ok, (quote, result)
            assert result.word_count == len(tokens)

    def test_every_single_token_of_the_chunk_verifies(self) -> None:
        for index, token in enumerate(self.TOKENS):
            if self.cuts_a_signed_number(index):
                assert not verify_quote(token, CHUNK).ok, token  # "0.05)" out of "p < 0.05)" changes the meaning
            elif any(ch.isalnum() for ch in token):
                assert verify_quote(token, CHUNK).ok, token
            else:  # a punctuation-only token (such as "<") is not a quote: it needs a letter or digit
                assert verify_quote(token, CHUNK).reason == "no_text", token

    def test_token_spans_verify_when_whitespace_is_scrambled(self) -> None:
        rng = random.Random(7)
        seps = [" ", "  ", "\n", "\t", " ", "\r\n", "   "]
        for tokens in self.spans(rng, 100):
            quote = "".join(t + rng.choice(seps) for t in tokens)
            assert verify_quote(quote, CHUNK).ok, repr(quote)

    def test_token_spans_verify_inside_a_chunk_with_scrambled_whitespace(self) -> None:
        rng = random.Random(11)
        seps = [" ", "\n", "\t", " ", "\r\n"]
        scrambled = "".join(t + rng.choice(seps) for t in self.TOKENS)
        for tokens in self.spans(rng, 100):
            assert verify_quote(" ".join(tokens), scrambled).ok

    def test_inserting_a_foreign_token_always_fails(self) -> None:
        rng = random.Random(3)
        for tokens in self.spans(rng, 100, min_len=2, max_len=30):
            mutated = list(tokens)
            mutated.insert(rng.randint(1, len(mutated) - 1), "ZZQX")
            result = verify_quote(" ".join(mutated), CHUNK)
            assert not result.ok and result.reason == "not_found"

    def test_dropping_a_middle_token_always_fails(self) -> None:
        rng = random.Random(5)
        for tokens in self.spans(rng, 100, min_len=3, max_len=30):
            mutated = list(tokens)
            del mutated[rng.randint(1, len(mutated) - 2)]
            assert not verify_quote(" ".join(mutated), CHUNK).ok, mutated

    def test_cutting_the_last_word_in_half_always_fails(self) -> None:
        rng = random.Random(13)
        checked = 0
        for tokens in self.spans(rng, 400, min_len=3, max_len=12):
            last = tokens[-1]
            if not (last.isascii() and last.isalpha() and len(last) >= 3):
                continue
            quote = " ".join([*tokens[:-1], last[:-1]])  # ends in the middle of a word
            assert not verify_quote(quote, CHUNK).ok, quote
            checked += 1
        assert checked > 20  # the property was really exercised

    def test_cutting_the_first_word_in_half_always_fails(self) -> None:
        rng = random.Random(17)
        checked = 0
        for tokens in self.spans(rng, 400, min_len=3, max_len=12):
            first = tokens[0]
            if not (first.isascii() and first.isalpha() and len(first) >= 3):
                continue
            quote = " ".join([first[1:], *tokens[1:]])  # starts in the middle of a word
            assert not verify_quote(quote, CHUNK).ok, quote
            checked += 1
        assert checked > 20

    def test_upper_casing_a_span_with_letters_always_fails(self) -> None:
        rng = random.Random(19)
        for tokens in self.spans(rng, 100, min_len=2, max_len=15):
            quote = " ".join(tokens)
            if quote.upper() == quote:
                continue
            assert not verify_quote(quote.upper(), CHUNK).ok

    def test_a_quote_never_verifies_against_an_unrelated_chunk(self) -> None:
        other = "Completely different text about dopamine neurons in the substantia nigra of mice."
        rng = random.Random(23)
        for tokens in self.spans(rng, 100, min_len=3, max_len=20):
            assert not verify_quote(" ".join(tokens), other).ok


class TestVerifyQuoteHugeInputs:
    def test_one_megabyte_chunk_quote_at_start_middle_and_end(self) -> None:
        filler = "dopamine neurons degenerate slowly. " * 28_000  # about 1 MB
        chunk = "FIRSTMARK sentence. " + filler + "The TREM2 R47H variant increases risk. " + filler + "LASTMARK sentence."
        assert len(chunk) > 1_000_000
        start = time.perf_counter()
        assert verify_quote("FIRSTMARK sentence.", chunk).ok
        assert verify_quote("TREM2 R47H variant increases", chunk).ok
        assert verify_quote("LASTMARK sentence.", chunk).ok
        assert verify_quote("TREM2 R47H variant decreases", chunk).reason == "not_found"
        assert time.perf_counter() - start < 20

    def test_one_megabyte_chunk_of_near_misses(self) -> None:
        # "significant" occurs 70k times, always inside "insignificant"; only the final one is a whole word.
        chunk = "insignificant " * 70_000
        start = time.perf_counter()
        assert verify_quote("significant", chunk).reason == "not_found"
        assert verify_quote("significant", chunk + "significant").ok
        assert time.perf_counter() - start < 20

    def test_one_megabyte_single_token_chunk(self) -> None:
        chunk = "a" * 1_000_000
        start = time.perf_counter()
        assert verify_quote("a", chunk).reason == "not_found"  # every "a" is inside a longer word
        assert verify_quote(chunk, chunk).reason == "ok"
        assert time.perf_counter() - start < 20

    def test_one_megabyte_quote_without_spaces_is_one_word(self) -> None:
        chunk = "x" * 1_000_000
        result = verify_quote(chunk, "start " + chunk + " end")
        assert result == QuoteCheck(ok=True, reason="ok", word_count=1)

    def test_one_megabyte_chunk_with_unicode_normalisation_work(self) -> None:
        chunk = "Aβ₄₂ levels of 10²   ﬁbrils rose. " * 30_000
        assert verify_quote("Aβ₄₂ levels of 10² ﬁbrils rose.", chunk).ok
        assert verify_quote("Aβ42 levels of 102 fibrils rose.", chunk).reason == "not_found"


# ====================================================================================== check_cited_ids

class TestCheckCitedIds:
    def test_result_type(self) -> None:
        result = check_cited_ids([1], [1])
        assert isinstance(result, IdCheck)
        assert set(result.model_dump()) == {"ok", "missing", "invalid"}

    def test_missing_is_sorted_and_deduplicated(self) -> None:
        result = check_cited_ids([9, 3, 9, 5, 3, 1], [1])
        assert result.missing == [3, 5, 9]
        assert not result.ok

    def test_nothing_retrieved_means_everything_is_missing(self) -> None:
        for retrieved in ([], set(), frozenset(), iter([])):
            result = check_cited_ids([4, 2], retrieved)
            assert not result.ok and result.missing == [2, 4]

    def test_empty_citations_are_never_ok_whatever_was_retrieved(self) -> None:
        for retrieved in ([], [1], range(100)):
            assert not check_cited_ids([], retrieved).ok

    def test_accepts_sets_frozensets_ranges_tuples_and_generators(self) -> None:
        assert check_cited_ids((1, 2), frozenset({1, 2, 3})).ok
        assert check_cited_ids({1, 2}, range(1, 10)).ok
        assert check_cited_ids((i for i in (3, 4)), (i for i in (3, 4))).ok

    def test_zero_and_negative_ints_are_plain_ints_and_follow_the_same_rule(self) -> None:
        assert check_cited_ids([0, -1], [0, -1]).ok
        result = check_cited_ids([0, -1], [1])
        assert result.missing == [-1, 0] and result.invalid == []

    def test_huge_ints(self) -> None:
        big = 10**30
        assert check_cited_ids([big], [big]).ok
        assert check_cited_ids([big], [1]).missing == [big]

    @pytest.mark.parametrize("bad", [1.0, float("nan"), float("inf"), "1", b"1", None, [1], (1,), {1}, {"id": 1}, object, 1 + 0j])
    def test_non_int_items_are_invalid_and_never_raise(self, bad: object) -> None:
        result = check_cited_ids([bad], [1])
        assert not result.ok
        assert result.invalid == [repr(bad)]
        assert result.missing == []

    def test_true_does_not_pass_as_chunk_one_even_when_chunk_one_was_retrieved(self) -> None:
        assert check_cited_ids([True], [1]).invalid == ["True"]
        assert not check_cited_ids([True], [1]).ok

    def test_a_bool_in_the_retrieved_set_does_not_make_chunk_one_retrieved(self) -> None:
        result = check_cited_ids([1], [True])
        assert not result.ok and result.missing == [1]
        assert not check_cited_ids([0], [False]).ok

    def test_non_int_items_in_the_retrieved_set_are_ignored(self) -> None:
        result = check_cited_ids([1], ["1", 1.0, None, 2])
        assert not result.ok and result.missing == [1]

    def test_invalid_keeps_citation_order_and_valid_ids_are_still_checked(self) -> None:
        result = check_cited_ids(["b", 5, None, 2.5, 7], [7])
        assert result.invalid == ["'b'", "None", "2.5"]
        assert result.missing == [5]
        assert not result.ok

    def test_duplicates_of_a_good_id_are_fine(self) -> None:
        assert check_cited_ids([2, 2, 2], [2]).ok

    def test_a_huge_invalid_string_does_not_break_anything(self) -> None:
        huge = "9" * 1_000_000
        result = check_cited_ids([huge], [9])
        assert not result.ok and len(result.invalid) == 1

    def test_one_hundred_thousand_ids(self) -> None:
        cited = list(range(100_000))
        assert check_cited_ids(cited, range(100_000)).ok
        result = check_cited_ids(cited, range(99_990))
        assert result.missing == list(range(99_990, 100_000))

    def test_invalid_default_is_not_shared_between_results(self) -> None:
        first = check_cited_ids([1], [1])
        first.invalid.append("x")
        assert check_cited_ids([1], [1]).invalid == []
