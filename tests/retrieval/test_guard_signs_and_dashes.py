"""Citation guard rule 5: a quote must not change meaning by cutting text out of a word or a signed number.

Covers the Unicode hyphens, dashes and minus sign as word joiners, and the sign rule (a quote starting with a
digit must not be preceded by a sign or comparison character). Pure functions, no DB, no LLM.
"""
from __future__ import annotations

import pytest

from bioagents.retrieval.guard import verify_quote

# U+2010 hyphen, U+2011 non-breaking hyphen, U+2012 figure dash, U+2013 en dash, U+2014 em dash,
# U+2015 horizontal bar, U+2212 minus sign.
JOINERS = ["‐", "‑", "‒", "–", "—", "―", "−"]
SIGNS = ["-", "+", "−", "±", "<", ">", "≤", "≥", "~", "≈"]


class TestUnicodeDashesJoinWords:
    @pytest.mark.parametrize("joiner", JOINERS)
    def test_suffix_of_a_dashed_compound_fails(self, joiner: str) -> None:
        assert not verify_quote("significant", f"was non{joiner}significant here").ok

    @pytest.mark.parametrize("joiner", JOINERS)
    def test_prefix_of_a_dashed_compound_fails(self, joiner: str) -> None:
        assert not verify_quote("non", f"was non{joiner}significant here").ok

    @pytest.mark.parametrize("joiner", JOINERS)
    def test_the_whole_compound_still_verifies(self, joiner: str) -> None:
        chunk = f"the effect was non{joiner}significant here"
        assert verify_quote(f"non{joiner}significant", chunk).ok

    def test_non_breaking_hyphen_is_checked_after_normalisation(self) -> None:
        # NFKC turns U+2011 into U+2010: the check must still see it as a joiner.
        assert not verify_quote("significant", "non‑significant").ok
        assert not verify_quote("significant", "non‐significant").ok

    def test_en_dash_and_minus_sign_examples(self) -> None:
        assert not verify_quote("significant", "non–significant").ok
        assert not verify_quote("significant", "non−significant").ok

    @pytest.mark.parametrize("joiner", JOINERS)
    def test_a_dash_followed_by_a_space_is_a_boundary(self, joiner: str) -> None:
        assert verify_quote("significant", f"was non {joiner} significant").ok
        assert verify_quote("non", f"was non{joiner} significant").ok

    def test_a_range_cannot_be_cut_in_half(self) -> None:
        assert not verify_quote("70", "between 50\u201370 mV").ok
        assert not verify_quote("50", "between 50\u201370 mV").ok
        assert verify_quote("50\u201370 mV", "between 50\u201370 mV").ok

    def test_neuroscience_gene_names(self) -> None:
        assert not verify_quote("synuclein", "α‑synuclein inclusions").ok
        assert verify_quote("α‑synuclein inclusions", "α‑synuclein inclusions").ok
        assert verify_quote("α‐synuclein", "α‑synuclein inclusions").ok  # NFKC makes both U+2010


class TestSignRule:
    def test_minus_sign_before_the_number_fails(self) -> None:
        assert not verify_quote("5 mV", "was −5 mV").ok

    def test_hyphen_minus_before_the_number_fails(self) -> None:
        assert not verify_quote("5 mV", "was -5 mV").ok

    def test_less_than_before_the_number_fails(self) -> None:
        assert not verify_quote("0.05", "p < 0.05").ok
        assert not verify_quote("0.05", "p<0.05").ok

    def test_greater_or_equal_before_the_number_fails(self) -> None:
        assert not verify_quote("3", "≥3").ok
        assert not verify_quote("3", "n ≥ 3").ok

    @pytest.mark.parametrize("sign", SIGNS)
    def test_every_sign_character_blocks_a_leading_digit(self, sign: str) -> None:
        assert not verify_quote("5 mV", f"was {sign}5 mV").ok
        assert not verify_quote("5 mV", f"was {sign} 5 mV").ok

    @pytest.mark.parametrize("sign", SIGNS)
    def test_sign_rule_holds_whatever_is_beyond_the_sign(self, sign: str) -> None:
        assert not verify_quote("5 mV", f"12{sign}5 mV").ok
        assert not verify_quote("5 mV", f"mean{sign}5 mV").ok

    def test_unsigned_number_still_verifies(self) -> None:
        assert verify_quote("5 mV", "was 5 mV").ok

    def test_number_after_a_space_and_a_word_still_verifies(self) -> None:
        assert verify_quote("5 mV", "at 10 mV and 5 mV").ok

    def test_number_at_the_very_start_of_the_text_verifies(self) -> None:
        assert verify_quote("5 mV", "5 mV was recorded").ok

    def test_a_later_unsigned_occurrence_rescues_the_quote(self) -> None:
        assert verify_quote("5 mV", "was −5 mV, then 5 mV").ok

    def test_the_sign_rule_applies_only_to_quotes_starting_with_a_digit(self) -> None:
        assert verify_quote("mV", "was −5 mV").ok
        assert verify_quote("mean 5 mV", "the mean 5 mV").ok
        assert verify_quote("p", "x < p").ok

    def test_sign_inside_the_quote_is_fine(self) -> None:
        assert verify_quote("p < 0.05", "reduced (p < 0.05) after treatment").ok
        assert verify_quote("−5 mV", "was −5 mV").ok

    def test_a_quote_that_starts_with_the_sign_is_not_subject_to_the_rule(self) -> None:
        assert verify_quote("-5 mV", "was -5 mV").ok


class TestRealisticNeuroscience:
    def test_p_value_cut_out_of_a_comparison_fails(self) -> None:
        chunk = "Aβ42 deposition was reduced by 35% (p < 0.05) after treatment."
        assert not verify_quote("0.05) after treatment", chunk).ok
        assert verify_quote("p < 0.05) after treatment", chunk).ok

    def test_resting_potential_sign_is_kept(self) -> None:
        chunk = "Neurons had a resting membrane potential of −70 mV resting potential in slices."
        assert not verify_quote("70 mV resting potential", chunk).ok
        assert verify_quote("−70 mV resting potential", chunk).ok

    def test_resting_potential_with_ascii_hyphen(self) -> None:
        chunk = "The cells sat at -70 mV resting potential."
        assert not verify_quote("70 mV resting potential", chunk).ok
        assert verify_quote("-70 mV resting potential", chunk).ok

    def test_amyloid_ratio(self) -> None:
        chunk = "The Aβ42/40 ratio in CSF was lower in carriers."
        assert verify_quote("Aβ42/40 ratio", chunk).ok
        assert not verify_quote("40 ratio", chunk).ok  # "/" joins 42/40
        assert not verify_quote("Aβ42", chunk).ok  # "/40" continues the token

    def test_five_prime_utr(self) -> None:
        chunk = "Variants in the 5′-UTR of MAPT were rare."
        assert verify_quote("5′-UTR", chunk).ok
        assert verify_quote("5'-UTR of MAPT", chunk).ok
        assert not verify_quote("UTR", "the 5\u2011UTR region").ok  # without the prime the dash joins 5 and UTR

    def test_fold_change_is_not_stripped_of_its_sign(self) -> None:
        chunk = "a log2 fold change of −1.5 relative to controls"
        assert not verify_quote("1.5 relative to controls", chunk).ok
        assert verify_quote("−1.5 relative to controls", chunk).ok

    def test_dash_in_a_clinical_phrase(self) -> None:
        chunk = "Effects were non‑significant in the placebo arm."
        assert not verify_quote("significant in the placebo arm", chunk).ok
        assert verify_quote("non‑significant in the placebo arm", chunk).ok
