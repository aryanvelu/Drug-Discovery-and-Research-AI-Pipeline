"""Agent 16 (patent / IP landscape): the guard layer only (contract 18.11).

There is no data layer here and that is deliberate. Contract 18.15 item 2 holds it pending the owner:
EPO Open Patent Services needs an OAuth consumer key that the owner must register personally under the
EPO terms, and the USPTO Open Data Portal needs a USPTO.gov account with ID.me identity verification.
Neither account can be created on his behalf, so until then agent 16 has guards and no patents.

What the guards do: `IP_DISCLAIMER` (verbatim from `research/04`, pending a patent attorney's review)
goes on every patent answer and `assert_has_disclaimer` refuses one without it; `assert_no_legal_advice`
blocks freedom-to-operate, infringement, validity, patentability and claim-scope wording, leaving
"topical overlap" as the only relevance phrasing; `coverage_statement` states the ~18-month publication
lag (MPEP 1120, so unpublished applications are necessarily missing), which sources and versions were
searched, when, and that the search is not exhaustive.
"""
from __future__ import annotations

from bioagents.patents.disclaimer import (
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

__all__ = [
    "IP_DISCLAIMER",
    "LEGAL_ADVICE_RE",
    "NOT_EXHAUSTIVE_NOTE",
    "PUBLICATION_LAG_NOTE",
    "PatentSource",
    "assert_has_disclaimer",
    "assert_no_legal_advice",
    "coverage_statement",
    "is_legal_advice",
]
