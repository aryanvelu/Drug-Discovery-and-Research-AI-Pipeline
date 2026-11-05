"""Agent 16's guard layer: the fixed IP disclaimer, the legal-advice linter, and the coverage statement.

**Why this module exists before any patent data does.** Agent 16's data layer is blocked on the owner
(contract 18.15 item 2): EPO OPS needs an OAuth consumer key that the owner has to register personally,
accepting the EPO terms in his own name, and the USPTO Open Data Portal needs a USPTO.gov account with
ID.me identity verification. Neither account can be created on the owner's behalf, so no patent source
can be called yet. The guards land now, with nothing to guard, so that the data layer cannot arrive
later without them -- the same ordering as agent 15's guard layer (contract 18.10).

The one thing this module exists to stop: **a patent summary turning into a legal opinion.** A topical
hit list is not a freedom-to-operate, patentability, validity or infringement opinion, and reading claims
is out of scope entirely. So every sentence agent 16 generates goes through `assert_no_legal_advice`,
which raises on "free to operate", "infringes", "is invalid", "is patentable", "clear of", "blocking
patent" and the claim-scope phrasings; the only relevance wording allowed is "topical overlap". Code
emits `IP_DISCLAIMER` on every answer and `assert_has_disclaimer` refuses an answer without it. The
disclaimer is never written by the model.

`IP_DISCLAIMER` is quoted verbatim from `research/04-targets-pathways-trials-patents.md`. Its wording is
a proposal pending a patent attorney's review (that research document's owner question 5), so it must
stay reviewable exactly as written: do not improve it here.

Like `bioagents.docking.models`, the fixed disclaimer constants are the only strings allowed to contain
a forbidden phrase -- a disclaimer has to be able to name the thing it is denying -- and they are removed
by whole-string match before the regex runs, never by a loose exemption.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------------------------------
# The fixed texts. These are the only strings allowed to contain a forbidden phrase, and they are
# removed by whole-string match before the wording check runs.
# --------------------------------------------------------------------------------------------------

# Verbatim from `research/04-targets-pathways-trials-patents.md`, agent 16, "Disclaimer on every answer".
# Pending a patent attorney's review: the wording is not ours to change.
IP_DISCLAIMER = (
    "This output is an automated patent information summary, not legal advice and not a "
    "freedom-to-operate, patentability, validity or infringement opinion. It may miss relevant patents, "
    "including applications not yet published (typically 18 months after the earliest filing date), and "
    "it cannot interpret claims or current legal status. Consult a qualified patent attorney before any "
    "decision."
)

# The publication lag is verified for the US only: MPEP 1120 (publication of an application about 18
# months after the earliest filing date). Other offices' rules were not verified (`research/04`).
PUBLICATION_LAG_NOTE = (
    "A US application is published about 18 months after its earliest filing date (MPEP 1120), so "
    "anything filed within roughly the last 18 months, and any application that was never published at "
    "all, is necessarily absent from this search and cannot be found by it. Publication rules at other "
    "offices were not checked."
)

NOT_EXHAUSTIVE_NOTE = (
    "This search is not exhaustive. It covers only the sources and versions named above, only the query "
    "that was run, and only records those sources had indexed at the retrieval time; result caps, "
    "classification and wording differences, and indexing delays all hide records that exist."
)

# Only the disclaimer is exempt, because only the disclaimer has to name what it denies. The two
# coverage notes are held to the rule like any other sentence (see the import-time check at the bottom).
_ALLOWED_PHRASES: tuple[str, ...] = (IP_DISCLAIMER,)

# Contract 18.11 plus `research/04`'s "legal-advice creep" list. Two families beyond the named phrases
# are in here on purpose:
#   * validity in any form ("invalid", "invalidates", "validity"), because "the patent is invalid" and
#     "prior art invalidates claim 1" are the same forbidden conclusion in different clothes;
#   * claim scope in any form, because claim reading is out of scope for this agent entirely -- "the
#     claims cover", "within the scope of", "reads on", "is claimed" are all claim construction.
# "anticipated by" and "obvious over" are patentability conclusions and terms of art, so they go too.
# This list is deliberately stricter than the phrase list: a guard that refuses an awkward sentence costs
# a rewrite, while one that passes a legal opinion costs the owner a legal opinion he never asked for.
LEGAL_ADVICE_RE = re.compile(
    r"\b("
    # "free to operate", "freedom to operate", "freedom-to-operate", and the abbreviation
    r"free(?:dom)?[\s\-]+to[\s\-]+operate"
    # "FTO" is NOT banned on its own: FTO is also a human gene (HGNC:24678, the obesity-associated
    # alpha-ketoglutarate-dependent dioxygenase), squarely inside this project's chronic-disease scope.
    # Banning the bare token refused honest output such as "two records show topical overlap with FTO",
    # and patent titles containing the symbol. The abbreviation is banned only where it is being used as
    # a legal conclusion, which is the thing the guard is for.
    r"|FTO[\s\-]+(?:analys\w+|opinion\w*|search\w*|review\w*|stud(?:y|ies)|clearance|risk|assessment"
    r"|position|conclusion|advice|call)"
    r"|\b(?:an|the|our|its|their|a)[\s\-]+FTO\b"
    # "does not infringe", "infringes", "non-infringing", "infringement"
    r"|(?:non[\s\-]*)?infring(?:e|es|ed|ing|ement|ements)"
    # validity
    r"|invalid|invalidity|invalidat(?:e|es|ed|ing|ion)|validity"
    r"|(?:is|are|was|were|remains?|stays?|still)[\s\-]+valid"
    # patentability: "is patentable", "unpatentable", "non-patentable", "patentability"
    r"|(?:un|non[\s\-]*)?patentab(?:le|ility)"
    # the two phrases that make an FTO call without using the words
    r"|clear[\s\-]+of"
    r"|block(?:ing|s|ed)?[\s\-]+(?:patent|patents|claim|claims|art|IP)"
    # claim scope
    r"|claim[\s\-]+(?:scope|construction|coverage|breadth|language)"
    r"|scope[\s\-]+of[\s\-]+(?:the[\s\-]+)?claims?"
    r"|(?:with)?in[\s\-]+the[\s\-]+scope"
    r"|claims?[\s\-]+(?:cover|covers|covered|covering|encompass(?:es|ed)?|read|reads|recite[sd]?)"
    r"|(?:cover(?:s|ed|ing)?|encompass(?:es|ed)?|captur(?:es|ed))[\s\-]+by[\s\-]+(?:the[\s\-]+)?claims?"
    r"|reads?[\s\-]+on"
    r"|(?:is|are|was|were)[\s\-]+(?:not[\s\-]+)?claimed"
    r"|anticipated[\s\-]+by"
    r"|obvious[\s\-]+over"
    r")\b",
    re.IGNORECASE,
)


def _without_allowed_phrases(text: str) -> str:
    """The text with each fixed disclaimer removed by whole-string match, so only our own words remain.

    Both sides are whitespace-collapsed first, so the exemption survives a formatter re-wrapping the
    disclaimer. Without that, a re-wrapped disclaimer passed `assert_has_disclaimer` (which collapses)
    and then failed `assert_no_legal_advice` on the disclaimer's *own* words ("freedom-to-operate",
    "validity", "infringement") -- the two guards disagreeing about the same compliant answer.
    The match stays a whole-string one, so a fragment or paraphrase earns no exemption.
    """
    stripped = _collapsed(text)
    for phrase in _ALLOWED_PHRASES:
        stripped = stripped.replace(_collapsed(phrase), " ")
    return stripped


def is_legal_advice(text: str) -> str | None:
    """The first forbidden span in a text, or None. Used to check text we did not write ourselves."""
    match = LEGAL_ADVICE_RE.search(_without_allowed_phrases(text))
    return match.group(0) if match is not None else None


def assert_no_legal_advice(text: str) -> str:
    """Return the text, or raise if agent 16 ever generated legal advice such as "does not infringe"."""
    span = is_legal_advice(text)
    if span is not None:
        raise AssertionError(
            f"wording rule broken: agent 16 may not say {span!r}; a patent hit is a topical overlap, "
            f"not a freedom-to-operate, patentability, validity or infringement conclusion"
        )
    return text


def assert_has_disclaimer(text: str) -> str:
    """Return the text, or raise if it does not carry `IP_DISCLAIMER` (no patent answer leaves without it).

    Whitespace is collapsed before the comparison, so a copy re-wrapped by a formatter still passes,
    but every word of the disclaimer has to be there in order.
    """
    if _collapsed(IP_DISCLAIMER) not in _collapsed(text):
        raise AssertionError(
            "no patent answer may be emitted without IP_DISCLAIMER: append "
            "bioagents.patents.disclaimer.IP_DISCLAIMER verbatim (it is code-generated, never written "
            "by the model)"
        )
    return text


def _collapsed(text: str) -> str:
    """The text with every run of whitespace reduced to one space, for whitespace-insensitive matching."""
    return " ".join(text.split())


class PatentSource(BaseModel):
    """One patent source that was actually searched, with the version of it that answered."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # A source may not be listed without a version: "EPO OPS 3.2" and "SureChEMBL 2.0 (2026-10 release)"
    # are coverage, "EPO OPS" alone is not reproducible. Where a version is genuinely unavailable the
    # caller says so in words, e.g. "version not reported by the API (checked 2026-11-05)".
    # Whitespace is stripped before the length check, so " " cannot satisfy `min_length=1` and be
    # rendered into the coverage line as a source with no name.
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")
    version: str = Field(min_length=1, max_length=120, pattern=r"\S")


def coverage_statement(retrieved_at: datetime, sources: Sequence[PatentSource]) -> str:
    """The coverage paragraph for a patent answer: the 18-month lag, the sources, the date, "not exhaustive".

    `retrieved_at` must be timezone-aware, because the whole statement is about what existed at a point
    in time. An empty `sources` raises: a coverage statement that names no source would describe a search
    that did not happen.
    """
    if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
        raise ValueError("retrieved_at must be timezone-aware: a retrieval time without a zone is ambiguous")
    if not sources:
        raise ValueError(
            "coverage_statement needs at least one searched source: with none, there is no coverage to "
            "state and no patent answer to make"
        )
    searched = "; ".join(f"{source.name} (version {source.version})" for source in sources)
    statement = (
        f"Coverage. Searched: {searched}. Retrieved {retrieved_at.isoformat()}. {PUBLICATION_LAG_NOTE} "
        f"{NOT_EXHAUSTIVE_NOTE}"
    )
    return assert_no_legal_advice(statement)


# Import-time self-check: every fixed sentence this package can emit, other than the disclaimer itself,
# obeys the wording rule, so a later edit to one of the notes cannot quietly introduce legal advice.
for _fixed in (PUBLICATION_LAG_NOTE, NOT_EXHAUSTIVE_NOTE):
    assert_no_legal_advice(_fixed)
