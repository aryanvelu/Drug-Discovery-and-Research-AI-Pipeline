"""The numbers_supported failure reason names the unsupported token(s) (agent 19 live run 0a93da76: agent 2 resubmitted
five times against "claims[11]: statement contains a number that is not in its quotes or metadata values" without
being told which token). Only the message changes: what is accepted is the same, and the old reason stays the prefix
so code matching it (agent 18's `_NUMBERS_REASON`) still matches.

No network, no database, no model.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.agents import hypothesis_critic
from bioagents.agents.citation import (
    NUMBERS_REASON,
    claim_citation_failures,
    numbers_supported,
    unsupported_number_tokens,
)
from tests.agents.test_shared_citation_check import claim, quote, session_with

OLD_REASON = "statement contains a number that is not in its quotes or metadata values"

# Every numbers_supported row of tests/agents/test_citation.py and test_shared_citation_check.py, with its verdict.
CASES: list[tuple[str, Any, bool]] = [
    ("Risk rose 5-fold.", ["increased 5-fold in microglia"], True),
    ("Risk rose 5-fold.", ["increased 15-fold in microglia"], False),
    ("Risk rose 5-fold.", ["increased 0.5-fold in microglia"], False),
    ("Risk rose 5-fold.", ["a -5 shift in microglia"], False),
    ("IL-6 was measured.", ["levels of 6 were seen"], False),
    ("A p value of 0.05 was reported.", ["p < 0.05 in all groups"], True),
    ("1000 cells were counted.", ["1,000 cells were counted"], True),
    ("No numbers here at all.", [], True),
    ("The variant R273H was found.", ["the R273H variant"], True),
    ("The variant R273H was found.", ["the R273C variant"], False),
    ("Rates differed.", "a bare string of evidence", True),
    ("APOE4 carriers were studied.", ["APOE e4 carriers were studied"], True),
    ("APOE4 carriers were studied.", ["APOE ε4 carriers were studied"], True),
    ("ε4 carriers were studied.", ["APOE e4 carriers were studied"], True),
    ("IL-6 was raised.", ["IL-1 was raised"], False),
    ("The pocket is in PDB 1TUP.", ["the pocket is in this structure"], False),
    ("Risk rose 42%.", ["risk rose markedly"], False),
    ("The IC50 was 10nM.", ["an IC50 of 10 nM"], True),
    ("The IC50 was 10nM.", ["a dose of 10 mg"], False),
    ("The p value was 1e-5.", ["a p value of 1e5"], False),
    ("The p value was 1e-5.", ["a p value of 1e-5"], True),
    ("The 17q21.31 locus was implicated.", ["the locus was implicated"], False),
    ("Plaques formed in 5xFAD mice.", ["plaques formed in 5xFAD mice"], True),
    ("APOE4 carriers had a 3-fold risk.", ["APOE4 carriers had a raised risk"], False),
    ("APOE4 carriers had a 3-fold risk.", ["APOE4 carriers had a 3-fold risk"], True),
    ("APOE4 carriers had a 3-fold risk.", ["APOE carriers in 4 cohorts"], False),
]


@pytest.mark.parametrize(("statement", "evidence", "expected"), CASES)
def test_acceptance_is_unchanged_and_tokens_are_named_exactly_when_it_fails(statement: str, evidence: Any,
                                                                           expected: bool) -> None:
    assert numbers_supported(statement, evidence) is expected
    assert (unsupported_number_tokens(statement, evidence) == []) is expected


def test_the_reason_keeps_the_old_prefix() -> None:
    assert NUMBERS_REASON == OLD_REASON
    assert hypothesis_critic._NUMBERS_REASON == OLD_REASON


def test_the_reason_names_each_unsupported_token_and_not_the_supported_ones() -> None:
    statement = "TREM2 R62H carriers had 12% more risk."  # TREM2 is in the quote; R62H and 12 are not
    failures = claim_citation_failures(claim(statement=statement), session_with(), prefix="claims[11]")
    assert failures == [f"claims[11]: {OLD_REASON}: 'R62H', '12'"]


def test_a_supported_twin_passes() -> None:
    cited = claim(quote(1, "TREM2 variants raise the risk of Alzheimer's disease by about 2.5 fold"),
                  statement="TREM2 variants raise Alzheimer's risk about 2.5 fold.")
    assert claim_citation_failures(cited, session_with()) == []


def test_the_named_tokens_are_clipped() -> None:
    statement = "Values were 11, 12, 13, 14, 15, 16 and 17."
    failures = claim_citation_failures(claim(statement=statement), session_with())
    assert failures == [f"claim: {OLD_REASON}: '11', '12', '13', '14', '15' and 2 more"]


def test_a_signed_number_is_named_with_its_sign() -> None:
    assert unsupported_number_tokens("The score was -7.1 kcal/mol.", ["a score of 7.1"]) == ["-7.1"]


def test_agent_18_still_reads_the_longer_reason_as_a_numbers_flag_not_a_citation_failure() -> None:
    """hypothesis_critic matches the prefix, so the reason with tokens is still a `numbers` flag (not a blocker)."""
    bad = hypothesis_critic.TargetStatement(text="TREM2 variants raise Alzheimer's risk 3.5 fold.", citations=[quote()])
    facts = hypothesis_critic._statement_facts(0, bad, "report", session_with(), {}, None)
    assert facts.citation_failures == []
    assert facts.numbers_found_in_citations is False and facts.missing_numbers == ["3.5"]
    # the twin: an unknown chunk is a citation failure, never read as a numbers flag
    other = hypothesis_critic.TargetStatement(text="TREM2 variants raise Alzheimer's risk.", citations=[quote(9)])
    facts = hypothesis_critic._statement_facts(0, other, "report", session_with(), {}, None)
    assert facts.citation_failures and facts.numbers_found_in_citations is not False
