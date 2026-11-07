"""Agent 4's database-tier exemption for a verbatim source label (docs/CONTRACT.md 18.42.3, built on 18.38).

A `database` finding may quote a source's own label -- a Reactome pathway name, a ClinVar classification --
even when the label contains a word the curator bans for unproven tiers (`Established`, `Establishment`),
because the words are the source's, not ours. The exemption holds only when the double-quoted span EQUALS,
whole and case-sensitively, a string value the producer recorded in the finding's payload.

Every accepted twin here has a refused partner with the same statement and no payload, so the test shows the
exemption is what lets it through (not a guard that never fired). The refused twins are chosen adversarially
(18.37: a widening added to fix an over-wide guard needs its own refused twin): banned words outside the quote,
partial values, glued quotes, case changes, keys, provenance and echoed arguments, the prediction tier, and
invisible or look-alike characters hiding a banned word next to an exempt quote.

All tests go through the public `curate()` against the in-memory `FakeDossierDB`; no database, no network.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.agents.claims import Finding, Provenance
from bioagents.agents.curator import CurationResult, curate
from bioagents.retrieval.embedder import FakeEmbedder
from tests.agents.curator_fakes import APOE, FakeDossierConn, FakeDossierDB

PATHWAY = "Establishment of Sister Chromatid Cohesion"
CLASSIFICATION = "Established risk allele"
PATHWAY_STATEMENT = f'Member of Reactome pathway "{PATHWAY}"'
CLINVAR_STATEMENT = f'ClinVar classification: "{CLASSIFICATION}"'
BOTH_PAYLOAD = {"pathway_name": PATHWAY, "classification": CLASSIFICATION, "stId": "R-HSA-2468052"}

PROVENANCE = Provenance(
    source="agent-13", tool_version="1.0.0", parameters={}, timestamp="2026-11-07T00:00:00+00:00",
)


def _curate(statement: str, payload: dict[str, Any], *, tier: str = "database", kind: str = "other") -> CurationResult:
    db = FakeDossierDB()
    run_id = db.add_run()
    finding = Finding(
        hgnc_id=APOE, kind=kind, evidence_tier=tier, statement=statement, payload=payload,
        source_agent="agent-13", run_id=run_id, provenance=PROVENANCE, citation_ids=[], edges=[],
    )
    return curate(FakeDossierConn(db), FakeEmbedder(), [finding])


def _accepted(result: CurationResult) -> bool:
    return len(result.accepted) == 1 and result.rejected == []


def _wording_reason(result: CurationResult) -> str:
    assert result.accepted == [], f"expected a rejection, got accepted ids {result.accepted}"
    assert len(result.rejected) == 1
    reason = result.rejected[0][1]
    assert "forbidden wording" in reason, reason
    return reason


# ------------------------------------------------------------------------------------------ accepted twins

ACCEPTED_TWINS = [
    pytest.param(PATHWAY_STATEMENT, {"pathway_name": PATHWAY, "stId": "R-HSA-2468052"}, "pathway",
                 id="reactome-pathway-name"),
    pytest.param(CLINVAR_STATEMENT, {"classification": CLASSIFICATION}, "variant", id="clinvar-classification"),
    pytest.param(CLINVAR_STATEMENT,
                 {"clinvar": {"germline": [{"review": "criteria provided", "classification": CLASSIFICATION}]}},
                 "variant", id="label-nested-in-dicts-and-lists"),
    pytest.param(f'{PATHWAY_STATEMENT}; {CLINVAR_STATEMENT}', BOTH_PAYLOAD, "other", id="two-exempt-quotes"),
    pytest.param('Member of Reactome pathway "Establishment  of Sister Chromatid Cohesion"',
                 {"pathway_name": PATHWAY}, "pathway", id="whitespace-run-in-the-quote"),
    pytest.param(f'Member of Reactome pathway "Establish​ment of Sister Chromatid Cohesion"',
                 {"pathway_name": PATHWAY}, "pathway", id="zero-width-inside-the-quote-is-the-same-label"),
]


@pytest.mark.parametrize(("statement", "payload", "kind"), ACCEPTED_TWINS)
def test_a_verbatim_source_label_is_accepted_at_database_tier(statement: str, payload: dict[str, Any],
                                                             kind: str) -> None:
    result = _curate(statement, payload, kind=kind)
    assert _accepted(result), result.rejected


@pytest.mark.parametrize(("statement", "payload", "kind"), ACCEPTED_TWINS)
def test_the_same_statement_without_the_payload_value_is_refused(statement: str, payload: dict[str, Any],
                                                                 kind: str) -> None:
    """Shows the accepted twin is accepted BECAUSE of the payload, not because the guard is blind to it."""
    _wording_reason(_curate(statement, {}, kind=kind))


def test_an_unrelated_database_statement_still_passes_with_a_payload() -> None:
    """The exemption path must not refuse an ordinary statement that has nothing quoted."""
    assert _accepted(_curate("APOE median TPM in cortex is 512.3 (GTEx v10).", {"tpm": 512.3, "tissue": "cortex"}))


# ------------------------------------------------------------------------------------------- refused twins

REFUSED = [
    # a banned word or verb outside the exempt quote
    pytest.param(f"{CLINVAR_STATEMENT}, so it is established", BOTH_PAYLOAD, "established", id="banned-word-after"),
    pytest.param(f"{PATHWAY_STATEMENT}, which proves its role", BOTH_PAYLOAD, "proves", id="banned-verb-after"),
    pytest.param(f"Validated: {CLINVAR_STATEMENT}", BOTH_PAYLOAD, "Validated", id="banned-word-before"),
    pytest.param(f'{CLINVAR_STATEMENT} and "confirmed"', BOTH_PAYLOAD, "confirmed",
                 id="second-quote-not-in-payload"),
    # the quoted span is not a whole payload value
    pytest.param('ClinVar classification: "Established"', BOTH_PAYLOAD, "Established", id="partial-value-quoted"),
    pytest.param('Member of Reactome pathway "Establishment of Sister"', BOTH_PAYLOAD, "Establishment",
                 id="partial-pathway-name"),
    pytest.param('ClinVar classification: "Established pathogenic"', BOTH_PAYLOAD, "Established",
                 id="quote-not-in-payload"),
    pytest.param(CLINVAR_STATEMENT, {"classification": "Established"}, "Established",
                 id="payload-value-shorter-than-quote"),
    pytest.param(f'ClinVar classification: "{CLASSIFICATION}, proven"', BOTH_PAYLOAD, "Established",
                 id="quote-longer-than-value"),
    pytest.param('ClinVar classification: "established risk allele"', BOTH_PAYLOAD, "established",
                 id="case-mismatch"),
    # a quote glued to letters is not a quoted label
    pytest.param('ClinVar classification: "Establish"ed risk allele', {"classification": "Establish"},
                 "Establish", id="glued-suffix"),
    pytest.param(f'ClinVar classification: un"{CLASSIFICATION}"', BOTH_PAYLOAD, "Established",
                 id="glued-prefix"),
    pytest.param(f'ClinVar classification: "{CLASSIFICATION}"proven', BOTH_PAYLOAD, "Established",
                 id="banned-word-glued-after"),
    # the label exists, but not as a value the producer recorded as data
    pytest.param(CLINVAR_STATEMENT, {CLASSIFICATION: "yes"}, "Established", id="label-only-as-a-key"),
    pytest.param(CLINVAR_STATEMENT, {"provenance": {"label": CLASSIFICATION}}, "Established", id="under-provenance"),
    pytest.param(CLINVAR_STATEMENT, {"parameters": {"label": CLASSIFICATION}}, "Established", id="under-parameters"),
    pytest.param(CLINVAR_STATEMENT, {"query_sent": CLASSIFICATION}, "Established", id="under-query-sent"),
    pytest.param(CLINVAR_STATEMENT, {"query": CLASSIFICATION}, "Established", id="echoed-query"),
    pytest.param(CLINVAR_STATEMENT, {"text": CLASSIFICATION}, "Established", id="echoed-text"),
    pytest.param(CLINVAR_STATEMENT, {"gene": CLASSIFICATION}, "Established", id="echoed-gene"),
    pytest.param(CLINVAR_STATEMENT, {"result": {"provenance": {"parameters": {"x": CLASSIFICATION}}}},
                 "Established", id="nested-provenance"),
    pytest.param(CLINVAR_STATEMENT, {"classification": 1}, "Established", id="value-is-not-a-string"),
    # a banned word hidden by invisible or look-alike characters, outside the exempt quote
    pytest.param(f"{CLINVAR_STATEMENT}; it is prov­en", BOTH_PAYLOAD, "proven", id="soft-hyphen-outside"),
    pytest.param(f"{CLINVAR_STATEMENT}; con​firmed", BOTH_PAYLOAD, "confirmed", id="zero-width-outside"),
    pytest.param(f"{PATHWAY_STATEMENT}; establ­ished", BOTH_PAYLOAD, "established",
                 id="soft-hyphen-established-outside"),
    pytest.param(f"{CLINVAR_STATEMENT}; ｐｒｏｖｅｎ", BOTH_PAYLOAD, "proven",
                 id="fullwidth-lookalike-outside"),
    pytest.param(f'ClinVar classification: "{CLASSIFICATION}"​proven', BOTH_PAYLOAD, "Established",
                 id="zero-width-gluing-a-word-to-the-quote"),
    pytest.param(f'ClinVar classification: un­"{CLASSIFICATION}"', BOTH_PAYLOAD, "Established",
                 id="soft-hyphen-gluing-a-prefix-to-the-quote"),
]


@pytest.mark.parametrize(("statement", "payload", "word"), REFUSED)
def test_adversarial_statements_are_refused(statement: str, payload: dict[str, Any], word: str) -> None:
    reason = _wording_reason(_curate(statement, payload))
    assert repr(word) in reason, reason


@pytest.mark.parametrize(("statement", "payload", "kind"), ACCEPTED_TWINS)
def test_the_exemption_is_database_tier_only(statement: str, payload: dict[str, Any], kind: str) -> None:
    """A prediction's statement is ours throughout (12.7): the same label at computational_prediction tier is refused."""
    reason = _wording_reason(_curate(statement, payload, tier="computational_prediction", kind=kind))
    assert reason.startswith("computational_prediction finding uses forbidden wording")


@pytest.mark.parametrize("word", ["proves", "proven", "proof", "validated", "confirms", "confirmed", "established"])
def test_every_banned_word_beside_an_exempt_quote_is_still_seen(word: str) -> None:
    """The exemption blanks only the quote: each banned word right next to it is still read."""
    _wording_reason(_curate(f"{CLINVAR_STATEMENT} {word}", BOTH_PAYLOAD))
    _wording_reason(_curate(f"{word} {CLINVAR_STATEMENT}", BOTH_PAYLOAD))


def test_a_label_with_a_compatibility_character_is_still_its_own_label() -> None:
    label = "Establishment of Ca²⁺ homeostasis"
    result = _curate(f'Member of Reactome pathway "{label}"', {"pathway_name": label}, kind="pathway")
    assert _accepted(result), result.rejected


# ------------------------------------- payload values are folded too (piece 8.4 review fix, 18.42.3)
#
# The fix folds payload strings (NFKC + invisible-character removal) the way the statement is folded, so a
# label with a compatibility character equals its own quote. Folding must widen nothing else: these attack it.

CA_LABEL = "Establishment of Ca²⁺ homeostasis"
CA_STATEMENT = f'Member of Reactome pathway "{CA_LABEL}"'

FOLDED_ACCEPTED = [
    pytest.param(CA_STATEMENT, {"pathway_name": CA_LABEL}, id="compatibility-label-in-payload"),
    pytest.param(CA_STATEMENT, {"pathway_name": "Establishment of Ca2+ homeostasis"},
                 id="payload-holds-the-folded-spelling"),
    pytest.param('Member of Reactome pathway "Establishment of Ca2+ homeostasis"', {"pathway_name": CA_LABEL},
                 id="statement-holds-the-folded-spelling"),
    pytest.param(CA_STATEMENT, {"pathway_name": "Establish​ment of Ca²⁺ homeostasis"},
                 id="zero-width-inside-the-payload-value"),
    pytest.param(CA_STATEMENT, {"pathways": [{"name": CA_LABEL}]}, id="folded-label-nested-in-a-list"),
]


@pytest.mark.parametrize(("statement", "payload"), FOLDED_ACCEPTED)
def test_a_folded_payload_label_exempts_its_own_quote(statement: str, payload: dict[str, Any]) -> None:
    assert _accepted(_curate(statement, payload, kind="pathway")), "folding refused a verbatim label"


@pytest.mark.parametrize(("statement", "payload"), FOLDED_ACCEPTED)
def test_the_folded_twin_without_its_payload_is_refused(statement: str, payload: dict[str, Any]) -> None:
    """Each accepted twin is accepted because of its payload value, not because folding blinds the guard."""
    _wording_reason(_curate(statement, {}, kind="pathway"))


FOLDED_REFUSED = [
    pytest.param(CA_STATEMENT, {"pathway_name": "Establishment of Ca²⁺ transport"}, "Establishment",
                 id="quoted-folded-span-matching-no-payload-value"),
    pytest.param(CA_STATEMENT, {"pathway_name": "Establishment of Ca²⁺"}, "Establishment",
                 id="payload-value-only-part-of-the-folded-quote"),
    pytest.param('Member of Reactome pathway "Establishment of Ca²⁺"', {"pathway_name": CA_LABEL},
                 "Establishment", id="folded-quote-only-part-of-the-payload-value"),
    pytest.param(f"{CA_STATEMENT}, proven", {"pathway_name": CA_LABEL}, "proven",
                 id="banned-word-beside-an-exempt-folded-quote"),
    pytest.param(f"{CA_STATEMENT}; ｃｏｎｆｉｒｍｅｄ", {"pathway_name": CA_LABEL}, "confirmed",
                 id="fullwidth-banned-word-beside-an-exempt-folded-quote"),
    pytest.param(f"{CA_STATEMENT}; establ­ished", {"pathway_name": CA_LABEL}, "established",
                 id="soft-hyphen-banned-word-beside-an-exempt-folded-quote"),
    pytest.param(CA_STATEMENT, {"query": CA_LABEL}, "Establishment", id="folded-label-only-as-an-echoed-query"),
    pytest.param(CA_STATEMENT, {"provenance": {"label": CA_LABEL}}, "Establishment",
                 id="folded-label-only-under-provenance"),
    pytest.param(CA_STATEMENT, {CA_LABEL: "yes"}, "Establishment", id="folded-label-only-as-a-key"),
    pytest.param('Member of Reactome pathway "establishment of Ca²⁺ homeostasis"', {"pathway_name": CA_LABEL},
                 "establishment", id="case-mismatch-survives-folding"),
]


@pytest.mark.parametrize(("statement", "payload", "word"), FOLDED_REFUSED)
def test_folding_the_payload_opens_no_new_exemption(statement: str, payload: dict[str, Any], word: str) -> None:
    reason = _wording_reason(_curate(statement, payload, kind="pathway"))
    assert repr(word) in reason, reason
