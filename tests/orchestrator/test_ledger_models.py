"""NewLedgerEntry write rules and the database-free parts of `ledger` (contract 19.3, rule 4).

Every rejected case has an accepted twin, so a test cannot pass because the model refuses everything.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.orchestrator import ledger
from bioagents.orchestrator.ledger import LedgerError
from bioagents.orchestrator.models import LedgerEntry, NewLedgerEntry

RUN = "0b7c3a52-31d8-4d6e-9f43-0f6d1d7c2a11"


def make(**overrides: Any) -> NewLedgerEntry:
    return NewLedgerEntry(**overrides)


CHUNK = {"kind": "chunk_ref", "source_ref": "chunk:12", "claim_text": "TREM2 variants raise AD risk.",
         "quote": "TREM2 variants increase risk", "evidence_tier": "literature", "produced_by": "literature_qa"}
COMPUTATION = {"kind": "computation", "source_ref": "tool:dock_compound:1ABC:BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
               "claim_text": "The predicted score is -7.1 kcal/mol.", "evidence_tier": "computational_prediction",
               "produced_by": "dock"}
LIT_META = {"kind": "metadata", "source_ref": "document:3#pub_year", "claim_text": "Published in 2022.",
            "quote": "2022", "evidence_tier": "literature", "produced_by": "literature_qa"}
DB_META = {"kind": "metadata", "source_ref": "tool:summarise_evidence:NC_000019.10:g.1A>G:ClinVar",
           "claim_text": "ClinVar lists it as reported.", "evidence_tier": "database", "produced_by": "variant"}
CRITIQUE = {"kind": "critique", "source_ref": "anything at all, agent 18 decides", "claim_text": "Overclaims.",
            "evidence_tier": "literature", "produced_by": "critic"}


def with_(base: dict[str, Any], **changes: Any) -> dict[str, Any]:
    out = dict(base)
    for key, value in changes.items():
        if value is _DROP:
            out.pop(key, None)
        else:
            out[key] = value
    return out


_DROP = object()


# ============================================================================= accepted twins


@pytest.mark.parametrize("base", [CHUNK, COMPUTATION, LIT_META, DB_META, CRITIQUE],
                         ids=["chunk_ref", "computation", "metadata-literature", "metadata-database", "critique"])
def test_each_well_formed_kind_is_accepted(base: dict[str, Any]) -> None:
    entry = make(**base)
    assert entry.kind == base["kind"]
    assert entry.parent_ids == []


@pytest.mark.parametrize("tier", ["literature", "database", "computational_prediction"])
def test_a_critique_is_free_form_in_every_tier(tier: str) -> None:
    make(**with_(CRITIQUE, evidence_tier=tier, source_ref="x"))


@pytest.mark.parametrize("ref", ["tool:a", "tool:dock_compound", "tool:x1_y2:", "tool:x:detail with spaces: and colons"])
def test_tool_refs_with_and_without_detail(ref: str) -> None:
    make(**with_(COMPUTATION, source_ref=ref))


@pytest.mark.parametrize("field", ["title", "journal", "pub_year", "doi", "pmid", "pmcid"])
def test_each_document_field_is_accepted(field: str) -> None:
    make(**with_(LIT_META, source_ref=f"document:3#{field}"))


# ============================================================================= chunk_ref


@pytest.mark.parametrize("ref", ["chunk:0", "chunk:-1", "chunk:abc", "chunk:", "chunk:012", "chunk:1.5", " chunk:12",
                                 "chunk:12 ", "CHUNK:12", "chunk 12", "document:1#title", "tool:vector_search",
                                 "chunk:12,13"])
def test_chunk_ref_needs_chunk_colon_positive_id(ref: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(CHUNK, source_ref=ref))


def test_a_trailing_newline_does_not_make_a_chunk_ref() -> None:
    # `$` in a Python regex also matches just before a final newline; source_ref must be exactly chunk:<id>.
    with pytest.raises(ValidationError):
        make(**with_(CHUNK, source_ref="chunk:12\n"))


@pytest.mark.parametrize("quote", [None, "", "   ", "...", "“”"])
def test_chunk_ref_needs_a_quote_with_text(quote: Any) -> None:
    with pytest.raises(ValidationError):
        make(**with_(CHUNK, quote=quote))


def test_chunk_ref_quote_length_is_checked_at_verify_time_not_here() -> None:
    # 41 words are accepted by the model; `verify` is where the 40-word rule fails it (and records why).
    make(**with_(CHUNK, quote=" ".join(["word"] * 41)))


# ============================================================================= computation


@pytest.mark.parametrize("tier", ["literature", "database"])
def test_computation_is_always_a_prediction(tier: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, evidence_tier=tier))


@pytest.mark.parametrize("ref", ["tool:", "tool:Dock", "tool:1dock", "tool:dock-compound", "chunk:1",
                                 "document:1#title", "dock_compound", "tool :dock", "tool:" + "a" * 65])
def test_computation_needs_tool_colon_name(ref: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, source_ref=ref))


def test_computation_tool_name_of_64_chars_is_accepted() -> None:
    make(**with_(COMPUTATION, source_ref="tool:" + "a" * 64))


@pytest.mark.parametrize("quote", ["-7.1", ""])
def test_computation_carries_no_quote(quote: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, quote=quote))


# ============================================================================= metadata


@pytest.mark.parametrize("ref", ["document:3", "document:3#abstract", "document:3#authors", "document:0#title",
                                 "document:x#title", "tool:summarise_evidence", "chunk:3", "document:3#title#doi"])
def test_literature_metadata_needs_document_ref_with_a_known_field(ref: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(LIT_META, source_ref=ref))


@pytest.mark.parametrize("quote", [None, "", "  ", "--"])
def test_literature_metadata_needs_the_value_in_quote(quote: Any) -> None:
    with pytest.raises(ValidationError):
        make(**with_(LIT_META, quote=quote))


@pytest.mark.parametrize("ref", ["document:3#title", "chunk:3", "summarise_evidence", "tool:Bad"])
def test_database_metadata_needs_a_tool_ref(ref: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(DB_META, source_ref=ref))


def test_database_metadata_carries_no_quote() -> None:
    with pytest.raises(ValidationError):
        make(**with_(DB_META, quote="Pathogenic"))


@pytest.mark.parametrize("ref", ["tool:evaluate_claim", "document:3#title"])
def test_metadata_is_never_a_prediction(ref: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(DB_META, evidence_tier="computational_prediction", source_ref=ref, quote=None))


# ============================================================================= shared fields


@pytest.mark.parametrize("text", ["", "   ", "...", "​"])
def test_claim_text_must_contain_text(text: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, claim_text=text))


def test_claim_text_length_limit() -> None:
    make(**with_(COMPUTATION, claim_text="a" * 4000))
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, claim_text="a" * 4001))


@pytest.mark.parametrize("producer", ["Dock", "dock-agent", "", "1dock", "dock agent", "a" * 65])
def test_produced_by_is_an_identifier(producer: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, produced_by=producer))


@pytest.mark.parametrize("parents", [[0], [-3], [1, 0]])
def test_parent_ids_must_be_positive(parents: list[int]) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, parent_ids=parents))


def test_parent_ids_capped_at_50() -> None:
    make(**with_(COMPUTATION, parent_ids=list(range(1, 51))))
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, parent_ids=list(range(1, 52))))


@pytest.mark.parametrize("field", ["verified", "verification", "id", "run_id"])
def test_a_writer_cannot_set_verification_or_ids(field: str) -> None:
    with pytest.raises(ValidationError):
        make(**with_(COMPUTATION, **{field: True if field == "verified" else "x"}))


@pytest.mark.parametrize("kind", ["claim", "Chunk_ref", None])
def test_unknown_kind(kind: Any) -> None:
    with pytest.raises(ValidationError):
        make(**with_(CRITIQUE, kind=kind))


@pytest.mark.parametrize("tier", ["peer_review", "Literature", None])
def test_unknown_tier(tier: Any) -> None:
    with pytest.raises(ValidationError):
        make(**with_(CRITIQUE, evidence_tier=tier))


# ============================================================================= ledger, no database


class ExplodingConn:
    """A connection that must never be used: the check under test has to fail before any SQL."""

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("SQL ran before the input was checked")


@pytest.mark.parametrize("bad", ["", "not-a-uuid", "1234", "0b7c3a52-31d8-4d6e-9f43", "'; DROP TABLE runs; --"])
def test_append_refuses_a_bad_run_id_before_any_sql(bad: str) -> None:
    with pytest.raises(LedgerError):
        ledger.append(ExplodingConn(), bad, make(**COMPUTATION))


@pytest.mark.parametrize("bad", ["", "nope", "12"])
def test_entries_for_run_refuses_a_bad_run_id_before_any_sql(bad: str) -> None:
    with pytest.raises(LedgerError):
        ledger.entries_for_run(ExplodingConn(), bad)


def test_append_rechecks_a_model_mutated_after_validation() -> None:
    entry = make(**COMPUTATION)
    entry.evidence_tier = "database"  # no validate_assignment: the object is now a computation in the wrong tier
    with pytest.raises(ValidationError):
        ledger.append(ExplodingConn(), RUN, entry)


def test_append_rechecks_a_model_built_without_validation() -> None:
    entry = NewLedgerEntry.model_construct(**with_(CHUNK, source_ref="chunk:0", quote=None))
    with pytest.raises(ValidationError):
        ledger.append(ExplodingConn(), RUN, entry)


def stored(**overrides: Any) -> LedgerEntry:
    base = {"id": 1, "run_id": RUN, "verified": False, "verification": None, "parent_ids": [],
            "created_at": datetime(2026, 11, 7, tzinfo=UTC), "quote": None, **COMPUTATION}
    base.update(overrides)
    return LedgerEntry(**base)


class TestToolBackedChecks:
    """`computation` and database `metadata` verify only against a tool that ran without error in this run."""

    @pytest.mark.parametrize("entry", [stored(), stored(**DB_META)], ids=["computation", "metadata-database"])
    def test_passes_when_the_named_tool_ran(self, entry: LedgerEntry) -> None:
        tool = entry.source_ref.split(":")[1]
        passed, text = ledger._check(ExplodingConn(), entry, frozenset({tool, "other"}))
        assert passed is True
        assert tool in text
        assert "does not re-read" in text  # the verification says what it could not check

    @pytest.mark.parametrize("entry", [stored(), stored(**DB_META)], ids=["computation", "metadata-database"])
    @pytest.mark.parametrize("ran", [frozenset(), frozenset({"other_tool"}), frozenset({"dock"}),
                                     frozenset({"summarise"}), frozenset({"dock_compound_v2"})])
    def test_fails_when_the_named_tool_did_not_run(self, entry: LedgerEntry, ran: frozenset[str]) -> None:
        passed, text = ledger._check(ExplodingConn(), entry, ran)
        assert passed is False
        assert "no successful step" in text

    def test_the_detail_after_the_tool_name_is_not_part_of_the_name(self) -> None:
        entry = stored(source_ref="tool:dock_compound:1ABC:KEY")
        assert ledger._check(ExplodingConn(), entry, {"dock_compound"})[0] is True
        assert ledger._check(ExplodingConn(), entry, {"dock_compound:1ABC:KEY"})[0] is False

    def test_a_stored_row_with_a_malformed_tool_ref_fails(self) -> None:
        # A row read back is not re-validated on write rules; verify must still not pass it.
        entry = stored(source_ref="dock_compound")
        passed, text = ledger._check(ExplodingConn(), entry, {"dock_compound"})
        assert passed is False and "tool:<name>" in text

    @pytest.mark.parametrize("tier", ["literature", "database", "computational_prediction"])
    def test_a_critique_always_fails_for_now(self, tier: str) -> None:
        entry = stored(**with_(CRITIQUE, evidence_tier=tier))
        passed, text = ledger._check(ExplodingConn(), entry, {"anything"})
        assert passed is False
        assert "critique" in text
