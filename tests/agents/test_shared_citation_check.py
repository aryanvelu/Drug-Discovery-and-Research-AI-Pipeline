"""Piece 9.6: the one shared citation check, attacked (docs/CONTRACT.md 19.6 and its amendment, 12.4, 12.8).

`claim_citation_failures` replaced eight lighter copies. Its promise is the strict union of what those copies and
agent 3's `verify_claim` checked: retrieved ids, verbatim quotes of at most 40 words, literature tier only, metadata
values equal to the document record, the metadata-only rule and `numbers_supported`, whose identifier rule decides
whether "APOE4" is backed by "APOE e4". Every rejection here has an accepted twin, so a guard that refused
everything would fail these tests as surely as one that refused nothing (18.32).

The second half drives each of the eight agents through its own `submit_report` / `submit_answer`: a claim quoting
a `computational_prediction` chunk (which the old light copies accepted) is refused, and the same claim over a
literature chunk still passes.

No network, no database, no model and no key: fake connections, FakeLLMClient and the agents' own test harnesses.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
import pytest

from bioagents.agents import citation as citation_module
from bioagents.agents.citation import (
    MAX_QUOTE_WORDS,
    NO_DATABASE_REASON,
    ClaimDatabase,
    citation_failure,
    citations_failures,
    claim_citation_failures,
    numbers_supported,
    verified_quotes,
)
from bioagents.agents.claims import Citation, Claim
from bioagents.retrieval.session import RetrievalSession
from tests.retrieval.helpers import FakeConnection, make_chunk, make_row

LITERATURE = "literature"
PREDICTION = "computational_prediction"
DATABASE = "database"

CHUNK_TEXT = (
    "TREM2 variants raise the risk of Alzheimer's disease by about 2.5 fold in carriers, and microglial "
    "responses were weaker in the 5xFAD model."
)
QUOTE = "TREM2 variants raise the risk of Alzheimer's disease"
STATEMENT = "TREM2 variants raise Alzheimer's risk."
DOC = 101  # make_chunk gives chunk N the document 100 + N


# ------------------------------------------------------------------------------------------- builders


def quote(chunk_id: int = 1, text: str = QUOTE) -> Citation:
    return Citation(kind="quote", chunk_id=chunk_id, quote=text)


def meta(document_id: int = DOC, field: str = "pub_year", value: str = "2023") -> Citation:
    return Citation(kind="metadata", document_id=document_id, field=field, value=value)


def claim(*citations: Citation, statement: str = STATEMENT) -> Claim:
    return Claim(statement=statement, citations=list(citations) or [quote()])


def session_with(*chunks: Any) -> RetrievalSession:
    session = RetrievalSession()
    session.record(list(chunks) or [make_chunk(1, text=CHUNK_TEXT)])
    return session


def document_record(document_id: int = DOC, **overrides: Any) -> dict[str, Any]:
    """A row as agent 3's `_DOCUMENT_SQL` returns it."""
    row: dict[str, Any] = {
        "id": document_id, "source": "pubmed", "title": "TREM2 variants and Alzheimer risk",
        "authors": [{"family": "Smith", "given": "A"}], "journal": "Journal of Tests", "pub_year": 2023,
        "doi": "10.1000/test.1", "pmid": "30000001", "pmcid": None,
    }
    row.update(overrides)
    return row


def documents_connection(*records: dict[str, Any]) -> FakeConnection:
    """A fake connection answering agent 3's document query by id; everything else returns no rows."""
    table = {record["id"]: record for record in records}

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if "FROM documents WHERE id = %s" in sql and isinstance(params, tuple):
            row = table.get(params[0])
            return [dict(row)] if row else []
        return []

    return FakeConnection(respond)


class CountingFactory:
    """A connection factory that counts its calls; `error` makes every call fail."""

    def __init__(self, conn: Any = None, error: BaseException | None = None) -> None:
        self.conn = conn if conn is not None else documents_connection(document_record())
        self.error = error
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.conn


def db_for(*records: dict[str, Any]) -> ClaimDatabase:
    conn = documents_connection(*(records or (document_record(),)))
    return ClaimDatabase(lambda: conn)


# ============================================================================ numbers_supported: identifiers


class TestNumbersSupportedIdentifiers:
    """Every row the coordinator listed for the identifier rule (19.6 amendment), with its expected verdict."""

    @pytest.mark.parametrize(
        ("statement", "evidence", "expected"),
        [
            # An allele written apart from its gene still names the same allele.
            ("APOE4 carriers were studied.", "APOE e4 carriers were studied", True),
            ("APOE4 carriers were studied.", "APOE ε4 carriers were studied", True),
            ("APOE4 carriers were studied.", "APOE4 carriers were studied", True),
            ("ε4 carriers were studied.", "APOE e4 carriers were studied", True),
            # A protein change is one identifier: a different residue or substitution is not support.
            ("The R273H variant was found.", "the R273C variant", False),
            ("The R273H variant was found.", "the R273H variant", True),
            # IL-6 is not IL-1, and its "6" is not a free-standing number.
            ("IL-6 was raised.", "IL-1 was raised", False),
            ("IL-6 was raised.", "IL-6 was raised", True),
            # A structure id must be in the evidence.
            ("The pocket is in PDB 1TUP.", "the pocket is in PDB 1TUP", True),
            ("The pocket is in PDB 1TUP.", "the pocket is in this structure", False),
            # A percentage with no number in the evidence.
            ("Risk rose 42%.", "risk rose markedly", False),
            # A number with a listed unit, written together or apart; a different unit is not the same value.
            ("The IC50 was 10nM.", "an IC50 of 10 nM", True),
            ("The IC50 was 10nM.", "a dose of 10 mg", False),
            # Scientific notation keeps its sign.
            ("The p value was 1e-5.", "a p value of 1e5", False),
            ("The p value was 1e-5.", "a p value of 1e-5", True),
            # A locus and a mouse model are identifiers that must be found.
            ("The 17q21.31 locus was implicated.", "the locus was implicated", False),
            ("The 17q21.31 locus was implicated.", "the 17q21.31 locus was implicated", True),
            ("Plaques formed in 5xFAD mice.", "plaques formed in transgenic mice", False),
            ("Plaques formed in 5xFAD mice.", "plaques formed in 5xFAD mice", True),
            # Both the identifier and the number must be backed.
            ("APOE4 carriers had a 3-fold risk.", "APOE4 carriers had a raised risk", False),
            ("APOE4 carriers had a 3-fold risk.", "APOE4 carriers had a 3-fold risk", True),
        ],
    )
    def test_identifier_rows(self, statement: str, evidence: str, expected: bool) -> None:
        assert numbers_supported(statement, [evidence]) is expected

    def test_the_3_must_be_present_even_when_the_identifier_is(self) -> None:
        assert numbers_supported("APOE4 carriers had a 3-fold risk.", ["APOE e4 carriers had a 4-fold risk"]) is False

    def test_identifier_found_in_any_evidence_item(self) -> None:
        assert numbers_supported("R273H and IL-6 were reported.", ["the R273H variant", "IL-6 levels"]) is True

    def test_an_allele_number_alone_does_not_make_apoe4(self) -> None:
        """'e4' only joins to a gene written next to it; a stray '4' elsewhere is not APOE4."""
        assert numbers_supported("APOE4 carriers were studied.", ["APOE carriers in 4 cohorts"]) is False

    @pytest.mark.parametrize("evidence", [[], [""], [None], "plain text with no numbers"])
    def test_empty_or_odd_evidence_never_backs_an_identifier(self, evidence: Any) -> None:
        assert numbers_supported("R273H was found.", evidence) is False

    def test_a_statement_without_digits_needs_nothing(self) -> None:
        assert numbers_supported("Microglia responded.", []) is True

    def test_huge_input_does_not_hang(self) -> None:
        evidence = " ".join(f"R{i}H" for i in range(20_000))
        assert numbers_supported("R19999H was found.", [evidence]) is True
        assert numbers_supported("R20000H was found.", [evidence]) is False


class TestGeneSymbolInQuote:
    """Accepted twins for the gene-symbol-in-quote rule the other session needs: case, a hyphen and a following
    word do not hide the symbol, but a different gene is not support."""

    @pytest.mark.parametrize(
        "evidence",
        ["TREM2 protein levels rose", "Trem2 levels rose", "TREM-2 levels rose", "the TREM2 receptor was cleaved"],
    )
    def test_trem2_statement_is_supported_by_a_quote_naming_trem2(self, evidence: str) -> None:
        assert numbers_supported("TREM2 levels rose.", [evidence]) is True

    def test_lrrk2_statement_is_supported_by_lrrk2_kinase(self) -> None:
        assert numbers_supported("LRRK2 activity was elevated.", ["LRRK2 kinase activity was elevated"]) is True

    @pytest.mark.parametrize("evidence", ["TREM1 protein levels rose", "TREM levels rose", "levels rose"])
    def test_a_quote_naming_a_different_gene_is_rejected(self, evidence: str) -> None:
        assert numbers_supported("TREM2 levels rose.", [evidence]) is False

    @pytest.mark.parametrize(
        ("chunk_text", "quote_text", "ok"),
        [
            ("TREM2 protein levels rose in microglia.", "TREM2 protein levels rose", True),
            ("Trem2 levels rose in mouse microglia.", "Trem2 levels rose", True),
            ("TREM-2 levels rose in microglia.", "TREM-2 levels rose", True),
            ("In cortex the TREM2 receptor was cleaved.", "the TREM2 receptor was cleaved", True),
            ("TREM1 protein levels rose in microglia.", "TREM1 protein levels rose", False),
        ],
    )
    def test_the_same_rule_through_the_shared_check(self, chunk_text: str, quote_text: str, ok: bool) -> None:
        session = session_with(make_chunk(1, text=chunk_text))
        failures = claim_citation_failures(claim(quote(1, quote_text), statement="TREM2 levels rose."), session)
        assert (failures == []) is ok, failures

    def test_lrrk2_kinase_through_the_shared_check(self) -> None:
        session = session_with(make_chunk(1, text="LRRK2 kinase activity was elevated in patients."))
        cited = claim(quote(1, "LRRK2 kinase activity was elevated"), statement="LRRK2 activity was elevated.")
        assert claim_citation_failures(cited, session) == []


# ============================================================================ claim_citation_failures


class TestClaimCitationFailures:
    def test_a_valid_literature_quote_claim_passes(self) -> None:
        assert claim_citation_failures(claim(), session_with()) == []

    def test_an_unretrieved_chunk_is_rejected(self) -> None:
        failures = claim_citation_failures(claim(quote(99)), session_with())
        assert failures == ["claim.citations[0]: chunk_id 99 was not retrieved in this run"]

    def test_a_non_verbatim_quote_is_rejected(self) -> None:
        failures = claim_citation_failures(claim(quote(1, "TREM2 variants raise the risk of Parkinson's disease")),
                                           session_with())
        assert len(failures) == 1 and "quote for chunk_id 1 failed" in failures[0]

    def test_a_quote_of_41_words_is_rejected_and_40_passes(self) -> None:
        words = [f"word{i}" for i in range(60)]
        session = session_with(make_chunk(1, text=" ".join(words)))
        ok = claim(quote(1, " ".join(words[:MAX_QUOTE_WORDS])), statement="The passage lists words.")
        too_long = claim(quote(1, " ".join(words[:MAX_QUOTE_WORDS + 1])), statement="The passage lists words.")
        assert claim_citation_failures(ok, session) == []
        failures = claim_citation_failures(too_long, session)
        assert len(failures) == 1 and "41 words" in failures[0]

    @pytest.mark.parametrize("tier", [PREDICTION, DATABASE])
    def test_a_non_literature_chunk_is_rejected(self, tier: str) -> None:
        session = session_with(make_chunk(1, text=CHUNK_TEXT, evidence_tier=tier))
        failures = claim_citation_failures(claim(), session)
        assert len(failures) == 1
        assert f"evidence tier {tier!r}, not literature" in failures[0]

    def test_the_tier_check_names_the_failing_citation_among_good_ones(self) -> None:
        session = session_with(
            make_chunk(1, text=CHUNK_TEXT), make_chunk(2, text=CHUNK_TEXT, evidence_tier=PREDICTION)
        )
        failures = claim_citation_failures(claim(quote(1), quote(2)), session, prefix="claims[3]")
        assert failures == [
            "claims[3].citations[1]: chunk_id 2 has evidence tier 'computational_prediction', not literature; "
            "a literature claim cites literature-tier chunks only"
        ]

    def test_a_number_absent_from_the_quote_is_rejected(self) -> None:
        failures = claim_citation_failures(claim(statement="TREM2 variants raise risk 3.5 fold."), session_with())
        assert failures == ["claim: statement contains a number that is not in its quotes or metadata values: '3.5'"]

    def test_a_number_present_in_the_quote_passes(self) -> None:
        cited = claim(quote(1, "raise the risk of Alzheimer's disease by about 2.5 fold"),
                      statement="Risk rose about 2.5 fold.")
        assert claim_citation_failures(cited, session_with()) == []

    def test_an_identifier_absent_from_the_quote_is_rejected(self) -> None:
        """5xFAD is in the chunk but not in the quote: only the quote is evidence."""
        cited = claim(quote(1, "microglial responses were weaker"), statement="Microglia responded less in 5xFAD.")
        failures = claim_citation_failures(cited, session_with())
        assert failures and "number that is not in its quotes" in failures[0]

    def test_per_citation_failures_are_all_listed_before_verify_claim_runs(self) -> None:
        failures = claim_citation_failures(claim(quote(98), quote(99)), session_with())
        assert [f.split(":")[0] for f in failures] == ["claim.citations[0]", "claim.citations[1]"]

    def test_a_claim_without_citations_is_rejected(self) -> None:
        bare = Claim.model_construct(statement="TREM2 matters.", citations=[])
        assert claim_citation_failures(bare, session_with(), prefix="claims[0]") == [
            "claims[0]: claim has no citations"
        ]

    def test_an_empty_session_rejects_everything(self) -> None:
        failures = claim_citation_failures(claim(), RetrievalSession())
        assert failures and "not retrieved" in failures[0]


class TestMetadataCitations:
    def test_a_matching_metadata_value_passes(self) -> None:
        cited = claim(meta(), statement="The paper was published in 2023.")
        assert claim_citation_failures(cited, session_with(), db_for()) == []

    def test_a_metadata_value_that_differs_from_the_record_is_rejected(self) -> None:
        cited = claim(meta(value="2022"), statement="The paper was published in 2022.")
        failures = claim_citation_failures(cited, session_with(), db_for())
        assert len(failures) == 1
        assert failures[0].startswith("claim.citations[0]: metadata citation for document_id 101 failed")
        assert "does not match" in failures[0]

    def test_a_journal_value_is_compared_too(self) -> None:
        good = claim(meta(field="journal", value="Journal of Tests"), statement="Published in Journal of Tests.")
        bad = claim(meta(field="journal", value="Nature"), statement="Published in Nature.")
        assert claim_citation_failures(good, session_with(), db_for()) == []
        assert "does not match" in claim_citation_failures(bad, session_with(), db_for())[0]

    @pytest.mark.parametrize("db", [None, ClaimDatabase(None)], ids=["no_source", "no_factory"])
    def test_metadata_with_no_database_is_rejected_never_passed(self, db: Any) -> None:
        cited = claim(meta(), statement="The paper was published in 2023.")
        failures = claim_citation_failures(cited, session_with(), db)
        assert failures == [f"claim.citations[0]: document_id 101: {NO_DATABASE_REASON}"]

    def test_a_document_not_returned_in_this_run_is_rejected_before_any_database_call(self) -> None:
        factory = CountingFactory()
        db = ClaimDatabase(factory)
        failures = claim_citation_failures(claim(meta(document_id=555), statement="Published in 2023."),
                                           session_with(), db)
        assert "document_id 555 was not returned" in failures[0]
        assert factory.calls == 0

    def test_a_document_missing_from_the_database_is_rejected(self) -> None:
        failures = claim_citation_failures(claim(meta(), statement="The paper was published in 2023."),
                                           session_with(), db_for(document_record(999)))
        assert "document 101 not found" in failures[0]

    def test_an_agent_written_document_is_rejected(self) -> None:
        failures = claim_citation_failures(claim(meta(), statement="The paper was published in 2023."),
                                           session_with(), db_for(document_record(source="agent")))
        assert "agent-written document" in failures[0]

    def test_metadata_only_claim_asserting_a_finding_is_rejected(self) -> None:
        """Rule 12.8: a journal or a year is no evidence for a finding."""
        for cited in (
            claim(meta(), statement="TREM2 variants raise risk, published in 2023."),
            claim(meta(field="journal", value="Journal of Tests"),
                  statement="Journal of Tests reports microglia drive disease."),
        ):
            failures = claim_citation_failures(cited, session_with(), db_for())
            assert len(failures) == 1, failures
            assert "says more than the cited document record" in failures[0]

    def test_metadata_only_claim_that_omits_its_value_is_rejected(self) -> None:
        failures = claim_citation_failures(claim(meta(), statement="The paper was published recently."),
                                           session_with(), db_for())
        assert failures and "does not state the cited pub_year" in failures[0]

    def test_a_finding_backed_by_a_quote_may_also_carry_a_year(self) -> None:
        """The metadata-only rule is about claims cited only by metadata; a quote changes that."""
        cited = claim(quote(), meta(), statement="TREM2 variants raise Alzheimer's risk (2023).")
        assert claim_citation_failures(cited, session_with(), db_for()) == []


class TestNeverRaises:
    def test_a_failing_connection_factory_is_a_reason(self) -> None:
        db = ClaimDatabase(CountingFactory(error=psycopg.OperationalError("password=secret host=db")))
        failures = claim_citation_failures(claim(meta(), statement="The paper was published in 2023."),
                                           session_with(), db)
        assert failures == [f"claim.citations[0]: document_id 101: {NO_DATABASE_REASON}"]
        assert "secret" not in failures[0]

    def test_a_query_error_is_a_reason_without_the_driver_message(self) -> None:
        conn = FakeConnection(execute_error=psycopg.OperationalError("password=secret"))
        failures = claim_citation_failures(claim(meta(), statement="The paper was published in 2023."),
                                           session_with(), ClaimDatabase(lambda: conn))
        assert len(failures) == 1
        assert "OperationalError" in failures[0] and "secret" not in failures[0]
        assert "rollback" in conn.events

    def test_a_connection_source_whose_get_raises_is_a_reason(self) -> None:
        class Exploding:
            def get(self) -> Any:
                raise RuntimeError("boom")

        failures = claim_citation_failures(claim(meta(), statement="The paper was published in 2023."),
                                           session_with(), Exploding())
        assert failures == ["claim.citations[0]: citation check failed: RuntimeError"]

    def test_a_non_dict_row_is_a_reason(self) -> None:
        conn = FakeConnection(lambda sql, params: [("not", "a", "dict")])  # type: ignore[list-item]
        failures = claim_citation_failures(claim(meta(), statement="The paper was published in 2023."),
                                           session_with(), ClaimDatabase(lambda: conn))
        assert failures and "TypeError" in failures[0]

    def test_a_session_that_raises_is_a_reason(self) -> None:
        class BrokenSession(RetrievalSession):
            @property
            def retrieved_ids(self) -> frozenset[int]:  # type: ignore[override]
                raise RuntimeError("lost")

        failures = claim_citation_failures(claim(), BrokenSession())
        assert failures == ["claim.citations[0]: citation check failed: RuntimeError"]

    def test_verify_claim_raising_is_a_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def explode(*args: Any, **kwargs: Any) -> Any:
            raise ValueError("bug")

        monkeypatch.setattr(citation_module, "verify_claim", explode)
        assert claim_citation_failures(claim(), session_with()) == ["claim: verification failed: ValueError"]

    def test_an_unknown_kind_is_a_reason(self) -> None:
        odd = Citation.model_construct(kind="hearsay", chunk_id=1, quote=QUOTE)
        assert citation_failure(odd, session_with()) == "unknown citation kind: 'hearsay'"


class TestPerCitationChecksOnly:
    """Non-literature items (pathway statements, assessments, compound and cell-type claims) get the per-citation
    checks only: `verify_claim` and `numbers_supported` must not run on them, since their numbers come from tools."""

    def test_citations_failures_never_calls_verify_claim_or_numbers_supported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("must not run on a non-literature item")

        monkeypatch.setattr(citation_module, "numbers_supported", forbidden)
        monkeypatch.setattr(citation_module, "metadata_only_reason", forbidden)
        monkeypatch.setattr(citation_module, "verify_claim", forbidden)
        assert citations_failures("assessments[0]", [quote()], session_with()) == []
        failures = citations_failures("assessments[0]", [quote(99)], session_with())
        assert failures == ["assessments[0].citations[0]: chunk_id 99 was not retrieved in this run"]

    def test_per_citation_checks_still_include_tier_and_verbatim(self) -> None:
        session = session_with(make_chunk(1, text=CHUNK_TEXT, evidence_tier=PREDICTION), make_chunk(2, text=CHUNK_TEXT))
        failures = citations_failures("x", [quote(1), quote(2, "not in the chunk")], session)
        assert len(failures) == 2
        assert "not literature" in failures[0] and "quote for chunk_id 2 failed" in failures[1]

    def test_verified_quotes_keeps_only_quotes_that_pass(self) -> None:
        session = session_with(make_chunk(1, text=CHUNK_TEXT), make_chunk(2, text=CHUNK_TEXT, evidence_tier=PREDICTION))
        kept = verified_quotes([quote(1), quote(2), quote(99), meta()], session)
        assert kept == [QUOTE]


# ============================================================================ ClaimDatabase


class TestClaimDatabase:
    def test_nothing_is_opened_on_construction(self) -> None:
        factory = CountingFactory()
        ClaimDatabase(factory)
        assert factory.calls == 0

    def test_a_quote_only_claim_never_opens_a_connection(self) -> None:
        factory = CountingFactory()
        db = ClaimDatabase(factory)
        assert claim_citation_failures(claim(), session_with(), db) == []
        db.close()
        assert factory.calls == 0

    def test_at_most_one_connection_for_many_metadata_citations_and_claims(self) -> None:
        factory = CountingFactory()
        db = ClaimDatabase(factory)
        first = claim(meta(), meta(field="journal", value="Journal of Tests"),
                      statement="Published in Journal of Tests in 2023.")
        second = claim(meta(), statement="The paper was published in 2023.")
        assert claim_citation_failures(first, session_with(), db) == []
        assert claim_citation_failures(second, session_with(), db) == []
        assert factory.calls == 1
        db.close()
        assert factory.conn.close_calls == 1

    def test_a_failure_is_remembered_and_not_retried(self) -> None:
        factory = CountingFactory(error=RuntimeError("down"))
        db = ClaimDatabase(factory)
        assert db.get() is None
        assert db.get() is None
        for _ in range(3):
            claim_citation_failures(claim(meta(), statement="The paper was published in 2023."), session_with(), db)
        assert factory.calls == 1

    def test_no_factory_gives_none(self) -> None:
        assert ClaimDatabase(None).get() is None

    def test_close_without_open_is_a_no_op_and_close_errors_are_swallowed(self) -> None:
        ClaimDatabase(CountingFactory()).close()
        conn = FakeConnection(close_error=RuntimeError("close failed"))
        db = ClaimDatabase(lambda: conn)
        assert db.get() is conn
        db.close()  # must not raise
        db.close()  # already closed: no second close
        assert conn.close_calls == 1


# ============================================================================ the eight agents (19.6)
#
# For each agent: the same claim, once over a literature chunk (accepted) and once over the same text stored as a
# computational_prediction (refused by the tier check). The fake database ignores the SQL tier filter, which is
# exactly the failure the code check exists for (19.6 amendment, item 2). The light copies in agents 2, 10, 11,
# 12, 13 and 14 had no tier check at all; agents 7 and 9 already ran `verify_claim` on literature claims, so for
# them this pins that the merge kept it.


def _submission_payloads(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = []
    for block in blocks:
        try:
            body = json.loads(block["content"])
        except (TypeError, ValueError):
            continue
        if isinstance(body, dict) and "accepted" in body:
            found.append(body)
    return found


def _last_submission(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    payloads = _submission_payloads(blocks)
    assert payloads, "the run never got a submission result"
    return payloads[-1]


def _assert_tier_refusal(body: dict[str, Any]) -> None:
    assert body["accepted"] is False, body
    assert any("computational_prediction" in str(f) and "not literature" in str(f) for f in body["failures"]), body


TIERS = [LITERATURE, PREDICTION]


class TestEightAgentsUseTheUnion:
    @pytest.mark.parametrize("tier", TIERS)
    def test_literature_qa(self, tier: str) -> None:
        from tests.agents import test_literature_qa as h

        corpus = h.Corpus(hits=[make_row(1, text=h.CHUNK_1, evidence_tier=tier)])
        run = h.Run([h.turn(h.search()), h.turn(h.submit("answered", [h.claim()])), h.done()], corpus)
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
            assert run.output.status == "answered"
        else:
            _assert_tier_refusal(body)
            assert run.output.claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_variant_interpreter(self, tier: str) -> None:
        from tests.agents import test_variant_interpreter as h

        corpus = h.Corpus(hits=[make_row(1, text=h.CHUNK_1, evidence_tier=tier)])
        run = h.Run(h.happy_script(), corpus=corpus)
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
            assert run.report.status == "ok"
        else:
            _assert_tier_refusal(body)
            assert run.report.claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_singlecell_analyst_literature_claim(self, tier: str, tmp_path: Path) -> None:
        from tests.agents import test_singlecell_analyst as h

        literature_claim = {
            "statement": "A paper reports APOE expression in astrocytes and microglia.", "citations": [h.quote()],
        }
        run = h.Run(
            tmp_path,
            [h.turn(h.search()), h.turn(h.submit(claims=[literature_claim])), h.done()],
            rows=(make_row(1, text=h.CHUNK_APOE, evidence_tier=tier),),
        )
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
        else:
            _assert_tier_refusal(body)
            assert run.report.claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_singlecell_analyst_cell_type_claim_citation(self, tier: str, tmp_path: Path) -> None:
        """A cell-type claim's citation went through the light copy with no tier check before 9.6."""
        from tests.agents import test_singlecell_analyst as h

        run = h.Run(tmp_path, h.happy_script(), rows=(make_row(1, text=h.CHUNK_APOE, evidence_tier=tier),))
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
        else:
            _assert_tier_refusal(body)
            assert run.report.cell_type_claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_pathway_analyst(self, tier: str, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.agents import pathway_fakes as h

        run = h.Run(
            h.full_script(pathway_statements=[h.MEMBERSHIP_STATEMENT], claims=[h.CLAIM]),
            monkeypatch=monkeypatch,
            rows=[make_row(1, text=h.CHUNK_TEXT, evidence_tier=tier)],
        )
        body = run.last_submission()
        if tier == LITERATURE:
            assert body["accepted"] is True, body
        else:
            _assert_tier_refusal(body)

    @pytest.mark.parametrize("tier", TIERS)
    def test_docking_agent(self, tier: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from tests.agents import test_docking_agent as h

        literature_claim = {
            "statement": "Published work describes the pocket this box is centred on.",
            "citations": [h.quote_cite(1, h.QUOTE)],
        }
        run = h.screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[h.score_claim(h.SCORE_ONLY)],
            claims=[literature_claim],
            rows=[make_row(1, text=h.CHUNK_TEXT, evidence_tier=tier)],
        )
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
            assert len(run.report.claims) == 1
        else:
            _assert_tier_refusal(body)
            assert run.report.claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_medchem(self, tier: str, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.agents import test_medchem as h

        literature_claim = {
            "statement": "A paper reports that aspirin acetylates cyclooxygenase in human platelets.",
            "citations": [h.quote_cite()],
        }
        run = h.Run(
            [h.turn(h.search()), h.turn(*h.read_rows()), h.turn(h.submit(claims=[literature_claim])), h.done()],
            responses=dict(h.FULL_RESPONSES),
            monkeypatch=monkeypatch,
            rows=[make_row(1, text=h.CHUNK_TEXT, evidence_tier=tier)],
        )
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
        else:
            _assert_tier_refusal(body)
            assert run.report.claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_trials_analyst(self, tier: str) -> None:
        from tests.agents import trials_fakes as h

        run = h.Run(h.happy(claims=[h.claim()]), rows=[make_row(1, text=h.CHUNK, evidence_tier=tier)])
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
        else:
            _assert_tier_refusal(body)
            assert run.report.claims == []

    @pytest.mark.parametrize("tier", TIERS)
    def test_target_prioritiser(self, tier: str, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.agents import test_target_prioritiser as h

        literature_claim = {
            "statement": "Published work reports that mutations segregate with early-onset disease in several "
                         "pedigrees.",
            "citations": [h.quote_cite()],
        }
        run = h.ranked_run(
            monkeypatch,
            assessments=[h.assessment(h.APP_STATEMENT)],
            claims=[literature_claim],
            rows=[make_row(1, text=h.CHUNK_TEXT, evidence_tier=tier)],
        )
        body = _last_submission(run.blocks())
        if tier == LITERATURE:
            assert body["accepted"] is True, body
        else:
            _assert_tier_refusal(body)
            assert run.report.claims == []


class TestNonLiteratureItemsThroughAnAgent:
    def test_an_assessment_citing_a_quote_is_not_number_checked_against_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Agent 12's assessment carries Open Targets numbers (0.874, 0.936, 26.09) that its quote lacks; only the
        per-citation checks run on it, so it passes, while the same text as a literature claim does not."""
        from tests.agents import test_target_prioritiser as h

        cited = h.assessment(h.APP_STATEMENT, citations=[h.quote_cite()])
        run = h.ranked_run(monkeypatch, assessments=[cited])
        assert _last_submission(run.blocks())["accepted"] is True

        as_claim = {"statement": h.APP_STATEMENT, "citations": [h.quote_cite()]}
        run = h.ranked_run(monkeypatch, assessments=[h.assessment(h.APP_STATEMENT)], claims=[as_claim])
        body = _last_submission(run.blocks())
        assert body["accepted"] is False
        assert any("claims[0]: statement contains a number" in str(f) for f in body["failures"]), body

    def test_an_assessment_citing_a_prediction_chunk_is_still_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.agents import test_target_prioritiser as h

        cited = h.assessment(h.APP_STATEMENT, citations=[h.quote_cite()])
        run = h.ranked_run(
            monkeypatch, assessments=[cited], rows=[make_row(1, text=h.CHUNK_TEXT, evidence_tier=PREDICTION)]
        )
        _assert_tier_refusal(_last_submission(run.blocks()))
