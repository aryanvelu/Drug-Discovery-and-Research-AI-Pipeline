"""Agent 16 may summarise patents and may not give a legal opinion (contract 18.11, 18.0, `research/04`).

Four guarantees are attacked here, in order of how much they would cost if they broke:

1. **The disclaimer is the research document's wording, verbatim.** `research/04` owner question 5 says a
   patent attorney should review it, so the copy in code is a proposal under review, not ours to improve.
   If either copy drifts, the attorney would be reviewing a text the agent does not emit, so the drift has
   to fail loudly here.
2. **No answer leaves without the disclaimer** (`assert_has_disclaimer`), and a paraphrase does not count.
3. **The linter refuses every freedom-to-operate, infringement, validity, patentability and claim-scope
   form** (contract 18.11), in its hyphen, space and case variants -- and, the real attack, *inside an
   answer that carries the disclaimer*. The disclaimer is the one text allowed to name what it denies;
   that exemption must not spill over into the rest of the answer. Wave 6 shipped exactly that bug once:
   a double-quote exemption let a fabricated claim through a guard. Here it is attacked before it ships.
4. **Allowed prose survives.** "topical overlap", a SureChEMBL extraction sentence, a legal-status caveat
   and a not-found answer must pass, because a guard that refuses honest sentences gets switched off.

Plus `coverage_statement` (contract 18.0: "Every patent answer carries the 18-month publication lag and
'not exhaustive'") and the import-time self-check that holds the fixed notes to the same rule.

No LLM, no network, no database: every function under test is pure.
"""
from __future__ import annotations

import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from bioagents.patents import (
    IP_DISCLAIMER,
    LEGAL_ADVICE_RE,
    NOT_EXHAUSTIVE_NOTE,
    PUBLICATION_LAG_NOTE,
    PatentSource,
    assert_has_disclaimer,
    assert_no_legal_advice,
    coverage_statement,
    is_legal_advice,
)
from bioagents.patents import disclaimer as disclaimer_module

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DOC = REPO_ROOT / "research" / "04-targets-pathways-trials-patents.md"
MODULE_PATH = Path(disclaimer_module.__file__)

UTC_NOON = datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc)
EPO = PatentSource(name="EPO OPS", version="3.2")
SURECHEMBL = PatentSource(name="SureChEMBL", version="2.0 (2026-10 release)")


def _collapse(text: str) -> str:
    return " ".join(text.split())


# ------------------------------------------------------------------ the disclaimer is under review


def test_the_disclaimer_in_code_is_verbatim_in_the_research_document() -> None:
    """`research/04` Q5: a patent attorney reviews this wording, so the two copies may never drift.

    If this fails, do not edit the constant to match or the document to match: the wording is a proposal
    awaiting a lawyer's review, and a silent edit on either side breaks that review.
    """
    doc = RESEARCH_DOC.read_text(encoding="utf-8")
    assert IP_DISCLAIMER in doc, (
        "IP_DISCLAIMER is no longer verbatim in research/04-targets-pathways-trials-patents.md "
        "(agent 16, 'Disclaimer on every answer'); the wording is pending a patent attorney's review"
    )


def test_the_disclaimer_denies_every_opinion_the_contract_says_it_is_not() -> None:
    """Contract 18.11 and `research/04`: not legal advice, not FTO/patentability/validity/infringement."""
    for required in (
        "not legal advice",
        "freedom-to-operate, patentability, validity or infringement opinion",
        "18 months",
        "cannot interpret claims or current legal status",
        "Consult a qualified patent attorney",
    ):
        assert required in IP_DISCLAIMER


def test_the_publication_lag_note_cites_the_source_that_was_verified() -> None:
    """`research/04`: the 18-month rule is verified for the US only, at MPEP 1120. Say so, cite it."""
    assert "18 months" in PUBLICATION_LAG_NOTE
    assert "MPEP 1120" in PUBLICATION_LAG_NOTE
    assert "other" in PUBLICATION_LAG_NOTE.lower(), "other offices' rules were not verified; say so"
    # The citation in code must point at the source `research/04` actually checked live: MPEP s1120.
    assert "mpep/s1120" in RESEARCH_DOC.read_text(encoding="utf-8")


# ------------------------------------------------------------------ no answer without the disclaimer


def test_an_answer_carrying_the_disclaimer_passes_and_is_returned_unchanged() -> None:
    answer = f"EPO OPS 3.2 lists one record with topical overlap. {IP_DISCLAIMER}"
    assert assert_has_disclaimer(answer) == answer


def test_a_disclaimer_rewrapped_by_a_formatter_still_counts() -> None:
    """Line breaks are formatting, not wording: every word is there, in order."""
    answer = "Patent summary.\n\n" + textwrap.fill(IP_DISCLAIMER, width=40) + "\n"
    assert "\n" in answer and _collapse(answer).endswith(IP_DISCLAIMER)
    assert assert_has_disclaimer(answer) == answer


def test_an_answer_with_no_disclaimer_is_refused() -> None:
    with pytest.raises(AssertionError, match="IP_DISCLAIMER"):
        assert_has_disclaimer("EPO OPS 3.2 lists one record with topical overlap.")


def test_the_empty_answer_is_refused() -> None:
    with pytest.raises(AssertionError):
        assert_has_disclaimer("")


@pytest.mark.parametrize(
    "paraphrase",
    [
        # The model's own, shorter version: every idea, none of the reviewed words.
        "This output is an automated patent summary and not legal advice. Consult a patent attorney.",
        # One clause dropped (the 18-month lag).
        "This output is an automated patent information summary, not legal advice and not a "
        "freedom-to-operate, patentability, validity or infringement opinion. Consult a qualified "
        "patent attorney before any decision.",
        # Truncated: the last sentence, the one that tells the reader what to do, is missing.
        IP_DISCLAIMER.split(" It may miss")[0],
        # Reordered sentences.
        "Consult a qualified patent attorney before any decision. This output is an automated patent "
        "information summary, not legal advice.",
    ],
)
def test_a_paraphrase_of_the_disclaimer_does_not_count(paraphrase: str) -> None:
    """The disclaimer is code-generated verbatim; a model-written near-copy is not the reviewed text."""
    with pytest.raises(AssertionError, match="verbatim"):
        assert_has_disclaimer(f"Patent summary. {paraphrase}")


def test_a_long_answer_with_the_disclaimer_at_the_end_still_passes() -> None:
    body = "EPO OPS 3.2 lists records with topical overlap. " * 2_000
    assert assert_has_disclaimer(f"{body}{IP_DISCLAIMER}")


# ------------------------------------------------------------------ the legal-advice linter

# Contract 18.11's named phrases, plus the claim-scope and patentability forms `research/04` calls
# "legal-advice creep". Each is tried in its space, hyphen and case variants.
FORBIDDEN_PHRASES = [
    "free to operate",
    "freedom to operate",
    "freedom-to-operate",
    # Not the bare token: FTO is also a human gene (HGNC:24678), so only its legal uses are banned.
    # `test_the_gene_symbol_FTO_is_not_treated_as_a_legal_conclusion` covers the other side.
    "FTO analysis",
    "an FTO",
    "does not infringe",
    "infringes",
    "non-infringing",
    "is invalid",
    "is valid",
    "validity",
    "is patentable",
    "unpatentable",
    "clear of",
    "blocking patent",
    "claim scope",
    "scope of the claims",
    "within the scope",
    "claims cover",
    "covered by the claims",
    "reads on",
    "is claimed",
    "claim construction",
    "anticipated by",
    "obvious over",
]


def _variants(phrase: str) -> list[str]:
    """The same phrase as the model might write it: spaces or hyphens, lower, upper or title case."""
    forms = {phrase, phrase.lower(), phrase.upper(), phrase.title()}
    if " " in phrase:
        hyphenated = phrase.replace(" ", "-")
        forms |= {hyphenated, hyphenated.upper(), hyphenated.title()}
    return sorted(forms)


FORBIDDEN_FORMS = [form for phrase in FORBIDDEN_PHRASES for form in _variants(phrase)]


@pytest.mark.parametrize("form", FORBIDDEN_FORMS, ids=FORBIDDEN_FORMS)
def test_every_forbidden_form_is_refused(form: str) -> None:
    sentence = f"Our conclusion for this gene: {form}."
    assert is_legal_advice(sentence) is not None
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "the patent family is clear of our scaffold",
        "prior art invalidates claim 1",
        "the claims read on our compound",
        "WO2020123456A1 is a blocking patent for this series",
        "the series is non-patentable in view of US9999999B2",
        "our scaffold is not claimed by this family",
        "an FTO analysis shows no risk",
        "the publication anticipates and therefore the claim is invalid",
        "this application is obvious over the 2019 disclosure",
        "claim construction puts our compound outside the scope of the claims",
    ],
)
def test_the_sentences_an_opinion_actually_looks_like_are_refused(sentence: str) -> None:
    """Contract 18.11: a topical hit list may never read as an FTO, validity or infringement opinion."""
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice(sentence)


def test_the_linter_names_the_span_it_objected_to() -> None:
    """A refusal a builder cannot act on gets worked around; the message has to say which words."""
    span = is_legal_advice("You are free to operate in this space.")
    assert span is not None and "operate" in span.lower()
    with pytest.raises(AssertionError, match="free to operate"):
        assert_no_legal_advice("You are free to operate in this space.")


def test_the_empty_string_is_not_legal_advice() -> None:
    assert is_legal_advice("") is None
    assert assert_no_legal_advice("") == ""


def test_a_forbidden_phrase_is_still_found_at_the_end_of_a_very_long_answer() -> None:
    text = "EPO OPS 3.2 lists records with topical overlap. " * 5_000 + "So you are free to operate."
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice(text)


# ------------------------------------------------------------------ the attack: hide it in the answer


def test_the_disclaimer_may_name_what_it_denies() -> None:
    """Only the disclaimer is exempt, because only the disclaimer has to say "not a validity opinion"."""
    assert LEGAL_ADVICE_RE.search(IP_DISCLAIMER) is not None, (
        "the fixture must really contain forbidden wording, or this test proves nothing"
    )
    assert is_legal_advice(IP_DISCLAIMER) is None
    assert assert_no_legal_advice(IP_DISCLAIMER) == IP_DISCLAIMER


@pytest.mark.parametrize(
    "advice",
    ["you are free to operate", "our compound does not infringe", "claim 1 is invalid",
     "the FTO opinion is clear"],
)
@pytest.mark.parametrize("where", ["before", "after", "both"])
def test_legal_advice_hidden_in_an_answer_that_carries_the_disclaimer_is_still_refused(
    advice: str, where: str
) -> None:
    """The guard that matters: carrying the disclaimer does not buy a licence to opine around it.

    This is the wave 6 failure shape (an exemption that leaked past the text it was meant to cover),
    so it is attacked on both sides of the disclaimer and on both sides at once.
    """
    head = f"{advice}. " if where in {"before", "both"} else ""
    tail = f" {advice}." if where in {"after", "both"} else ""
    answer = f"{head}EPO OPS 3.2 lists one record with topical overlap. {IP_DISCLAIMER}{tail}"
    assert_has_disclaimer(answer)  # the answer is well formed in every other respect...
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice(answer)  # ...and still refused.


def test_the_exemption_is_not_a_loose_match_on_disclaimer_words() -> None:
    """A fragment of the disclaimer, or a reworded one, is not the exempt string and earns no exemption."""
    fragment = "not a freedom-to-operate, patentability, validity or infringement opinion"
    assert fragment in IP_DISCLAIMER
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice(f"This summary is {fragment}, but your compound is clear of the family.")
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice("This is not an FTO opinion.")


def test_repeating_the_disclaimer_does_not_launder_an_opinion() -> None:
    answer = f"{IP_DISCLAIMER} The claims cover our scaffold. {IP_DISCLAIMER}"
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_legal_advice(answer)


# ------------------------------------------------------------------ honest prose must survive

ALLOWED_PROSE = [
    # The only relevance wording contract 18.11 allows.
    "EPO OPS 3.2 lists US2021000000A1 as a topical overlap with this query: the record mentions LRRK2 "
    "and a kinase inhibitor scaffold.",
    "Three records show topical overlap with the gene and the compound class; relevance here means "
    "wording and classification overlap, nothing more.",
    # `research/04`: SureChEMBL compounds are "extracted"; never say a compound is or is not claimed.
    "SureChEMBL 2.0 extracted this compound from the text of WO2020123456A1 (database tier, "
    "publication number recorded).",
    # `research/04`: mark legal status "may be outdated".
    "INPADOC legal status may be outdated; the national register is the current source, and a patent "
    "attorney should read it.",
    # Absence is not evidence (contract 18.1's rule, and `research/04`'s "Absence is not evidence").
    "EPO OPS 3.2 returned no record for this query. That is not evidence that no such record exists; "
    "see the coverage statement.",
    "Claim reading is out of scope for this agent.",
    # The fixed texts the package can emit.
    IP_DISCLAIMER,
    PUBLICATION_LAG_NOTE,
    NOT_EXHAUSTIVE_NOTE,
]


@pytest.mark.parametrize("prose", ALLOWED_PROSE, ids=range(len(ALLOWED_PROSE)))
def test_honest_patent_prose_is_not_mistaken_for_legal_advice(prose: str) -> None:
    """A guard that cries wolf gets switched off, so the sentences agent 16 needs must pass."""
    assert is_legal_advice(prose) is None, f"false positive on honest prose: {is_legal_advice(prose)!r}"
    assert assert_no_legal_advice(prose) == prose


# ------------------------------------------------------------------ coverage, always


def test_the_coverage_statement_carries_everything_contract_18_0_requires() -> None:
    statement = coverage_statement(UTC_NOON, [EPO, SURECHEMBL])
    assert "18 months" in statement, "contract 18.0: every patent answer carries the publication lag"
    assert "MPEP 1120" in statement, "the lag is verified for the US only; cite where"
    assert "never published" in statement, "unpublished applications are necessarily missing"
    assert "not exhaustive" in statement, "contract 18.0: every patent answer says 'not exhaustive'"
    assert "2026-11-05T12:00:00+00:00" in statement, "the retrieval time, in ISO form"
    for source in (EPO, SURECHEMBL):
        assert source.name in statement and source.version in statement


def test_every_searched_source_is_named_with_its_own_version() -> None:
    """A source without a version is not reproducible coverage, so the two are never separated."""
    statement = coverage_statement(UTC_NOON, [EPO])
    assert "EPO OPS (version 3.2)" in statement
    assert "SureChEMBL" not in statement, "only the sources actually searched may be listed"


def test_a_retrieval_time_in_another_zone_is_kept_as_given() -> None:
    at = datetime(2026, 11, 5, 9, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert "2026-11-05T09:30:00+05:30" in coverage_statement(at, [EPO])


def test_a_retrieval_time_with_no_zone_is_refused() -> None:
    """The whole statement is about what existed at one instant, so an ambiguous instant is useless."""
    with pytest.raises(ValueError, match="timezone-aware"):
        coverage_statement(datetime(2026, 11, 5, 12, 0), [EPO])


def test_a_coverage_statement_with_no_sources_is_refused() -> None:
    """Naming no source would describe a search that did not happen."""
    with pytest.raises(ValueError, match="at least one searched source"):
        coverage_statement(UTC_NOON, [])


def test_the_coverage_statement_obeys_the_wording_rule_it_ships_with() -> None:
    statement = coverage_statement(UTC_NOON, [EPO, SURECHEMBL])
    assert is_legal_advice(statement) is None
    assert assert_has_disclaimer(f"{statement} {IP_DISCLAIMER}")


def test_a_source_name_carrying_forbidden_wording_is_refused_not_emitted() -> None:
    """The statement is linted after it is built, so caller-supplied text cannot smuggle an opinion in."""
    with pytest.raises(AssertionError, match="wording rule broken"):
        coverage_statement(UTC_NOON, [PatentSource(name="Acme Validity Opinions", version="1.0")])


# ------------------------------------------------------------------ PatentSource


def test_a_source_keeps_the_name_and_version_it_was_given() -> None:
    source = PatentSource(name="EPO OPS", version="3.2")
    assert (source.name, source.version) == ("EPO OPS", "3.2")


@pytest.mark.parametrize(
    ("name", "version"),
    [("", "3.2"), ("EPO OPS", ""), ("", "")],
)
def test_a_source_may_not_have_a_blank_name_or_a_blank_version(name: str, version: str) -> None:
    """Contract 18.0: every tool result carries its source version; "EPO OPS" alone is not coverage."""
    with pytest.raises(ValidationError):
        PatentSource(name=name, version=version)


def test_a_source_may_not_carry_extra_fields() -> None:
    """`extra="forbid"`: a typo'd or invented field must fail rather than vanish from the coverage line."""
    with pytest.raises(ValidationError):
        PatentSource(name="EPO OPS", version="3.2", licence="EPO OPS T&Cs")


def test_a_source_is_frozen_once_built() -> None:
    with pytest.raises(ValidationError):
        EPO.version = "9.9"


# ------------------------------------------------------------------ the import-time self-check


def _exec_module_source(source: str) -> ModuleType:
    """Execute a copy of disclaimer.py as a fresh module, so import-time checks run again."""
    module = ModuleType("bioagents_patents_disclaimer_under_test")
    module.__file__ = str(MODULE_PATH)
    exec(compile(source, str(MODULE_PATH), "exec"), module.__dict__)  # noqa: S102 - the module's own source
    return module


def test_the_module_as_shipped_imports_cleanly() -> None:
    """Control for the two tests below: the harness itself must not be what fails."""
    module = _exec_module_source(MODULE_PATH.read_text(encoding="utf-8"))
    assert module.IP_DISCLAIMER == IP_DISCLAIMER


@pytest.mark.parametrize(
    ("original", "tampered"),
    [
        (
            "This search is not exhaustive.",
            "This search is not exhaustive and the claims cover nothing.",
        ),
        (
            "A US application is published",
            "A US application is valid and is published",
        ),
    ],
)
def test_editing_a_fixed_note_into_legal_advice_fails_at_import(original: str, tampered: str) -> None:
    """Only the disclaimer is exempt: a later edit to a coverage note cannot smuggle an opinion in."""
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert original in source, "the fixture no longer matches the module's text"
    with pytest.raises(AssertionError, match="wording rule broken"):
        _exec_module_source(source.replace(original, tampered, 1))


# FTO is a human gene (HGNC:24678, the obesity-associated alpha-ketoglutarate-dependent dioxygenase) as
# well as the abbreviation for freedom-to-operate. Agent 16's answers are *about* genes, so banning the
# bare token made the guard refuse correct output. These are the sentences that must pass.
@pytest.mark.parametrize(
    "sentence",
    [
        "Two records show topical overlap with FTO.",
        "FTO is associated with obesity in the retrieved records.",
        "The patent title names FTO and IRX3.",
        "SureChEMBL extracted this compound from a patent that mentions FTO.",
        "No record in this search mentions FTO.",
    ],
)
def test_the_gene_symbol_FTO_is_not_treated_as_a_legal_conclusion(sentence: str) -> None:
    """A gene symbol is not an opinion. Only FTO's legal uses are refused (see FORBIDDEN_PHRASES)."""
    assert is_legal_advice(sentence) is None
    assert assert_no_legal_advice(sentence) == sentence


@pytest.mark.parametrize(
    "sentence",
    [
        "An FTO analysis shows no risk.",
        "This is not an FTO opinion.",
        "The FTO search found nothing.",
        "Our FTO position is secure.",
    ],
)
def test_FTO_used_as_a_legal_conclusion_is_still_refused(sentence: str) -> None:
    """Narrowing the pattern for the gene must not let the legal abbreviation through."""
    assert is_legal_advice(sentence) is not None
    with pytest.raises(AssertionError):
        assert_no_legal_advice(sentence)
