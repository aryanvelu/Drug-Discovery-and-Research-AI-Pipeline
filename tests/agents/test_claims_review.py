"""Regression tests from the review of agents/claims.py: a citation or claim must not carry unverifiable evidence."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.agents.claims import CitedAnswer, Citation, Claim, Edge, Entity, Finding, Provenance, VerifiedClaim


def _quote(**overrides: object) -> dict[str, object]:
    return {"kind": "quote", "chunk_id": 1, "quote": "TREM2 was upregulated", **overrides}


def _metadata(**overrides: object) -> dict[str, object]:
    return {"kind": "metadata", "document_id": 1, "field": "pub_year", "value": "2023", **overrides}


def _finding(**overrides: object) -> Finding:
    values: dict[str, object] = {
        "hgnc_id": "HGNC:613", "kind": "other", "evidence_tier": "database", "statement": "A statement.",
        "source_agent": "agent", "run_id": "r",
        "provenance": Provenance(source="s", tool_version="1", timestamp="2026-10-31T00:00:00Z"),
        **overrides,
    }
    return Finding.model_validate(values)


class TestCitationCarriesOnlyItsOwnKindOfEvidence:
    """The contract's number check accepts numbers found in "quotes or metadata values". If a quote citation could
    also hold `value`, an invented figure placed there would pass that check without ever being verified."""

    @pytest.mark.parametrize("stray", [{"value": "73"}, {"field": "pub_year"}, {"document_id": 2}])
    def test_quote_citation_rejects_metadata_fields(self, stray: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            Citation.model_validate(_quote(**stray))

    @pytest.mark.parametrize("stray", [{"quote": "73 percent of cases"}, {"chunk_id": 2}])
    def test_metadata_citation_rejects_quote_fields(self, stray: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            Citation.model_validate(_metadata(**stray))

    @pytest.mark.parametrize("value", ["", "   ", "​"])
    def test_metadata_value_must_not_be_blank(self, value: str) -> None:
        # A blank value equals a NULL journal or DOI once both sides are normalised to "".
        with pytest.raises(ValidationError):
            Citation.model_validate(_metadata(value=value))

    @pytest.mark.parametrize("quote", ["   ", "​"])
    def test_quote_must_not_be_blank(self, quote: str) -> None:
        with pytest.raises(ValidationError):
            Citation.model_validate(_quote(quote=quote))

    def test_explicit_nulls_for_the_other_kind_are_fine(self) -> None:
        # With strict tool schemas the model may send every field, using null for the unused ones.
        Citation.model_validate(_quote(document_id=None, field=None, value=None))
        Citation.model_validate(_metadata(chunk_id=None, quote=None))


class TestBlankStatements:
    @pytest.mark.parametrize("statement", ["   ", "\n\t", "​"])
    def test_claim_statement_must_have_text(self, statement: str) -> None:
        with pytest.raises(ValidationError):
            Claim(statement=statement, citations=[Citation.model_validate(_quote())])

    @pytest.mark.parametrize("statement", ["   ", "​"])
    def test_finding_statement_must_have_text(self, statement: str) -> None:
        with pytest.raises(ValidationError):
            _finding(statement=statement)


class TestVerifiedClaimIsAlwaysCited:
    @pytest.mark.parametrize("fields", [
        {"ref_numbers": [], "citation_ids": [1]},
        {"ref_numbers": [1], "citation_ids": []},
    ])
    def test_rejects_a_claim_without_citation_or_reference(self, fields: dict[str, list[int]]) -> None:
        with pytest.raises(ValidationError):
            VerifiedClaim(statement="A claim.", **fields)


def test_cited_answer_accepts_every_status_the_qa_agent_can_return() -> None:
    # QAOutput.status includes max_steps (contract 12.3); passing it through must not crash the citation step.
    for status in ("answered", "not_found", "refused", "error", "max_steps"):
        assert CitedAnswer(run_id="r", question="q", status=status).status == status


@pytest.mark.parametrize("bad", ["HGNC:613\n", "hgnc:613", "HGNC:", " HGNC:613"])
def test_hgnc_id_pattern_is_anchored(bad: str) -> None:
    with pytest.raises(ValidationError):
        _finding(hgnc_id=bad)


def test_edge_predicate_rejects_a_trailing_newline() -> None:
    gene, paper = Entity(type="gene", id="HGNC:613"), Entity(type="paper", id="1")
    with pytest.raises(ValidationError):
        Edge(subject=gene, predicate="mentioned_in\n", object=paper)
