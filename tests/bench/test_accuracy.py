"""The accuracy benchmark: the gold set's shape, the scorer's arithmetic, and one real end-to-end run.

Nothing here reaches the network, a database or an API key. The end-to-end test drives the *real* Q&A loop,
retrieval tools, citation guard and citation agent with `FakeLLMClient` and a fake connection, so what it
scores is a genuine `CitedAnswer` built by the code under measurement rather than a hand-written one.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from bioagents.agents.citation import cite
from bioagents.agents.claims import CitedAnswer, Claim, DroppedClaim, Reference, VerifiedClaim
from bioagents.agents.literature_qa import answer_question
from bioagents.bench.accuracy import (
    AccuracyReport,
    Observation,
    format_accuracy,
    observe,
    run_accuracy,
    score_question,
    stub_answer_fn,
)
from bioagents.bench.accuracy import main as accuracy_main
from bioagents.bench.gold import GoldQuestion, GoldSet, load_gold, load_gold_set
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from tests.retrieval.helpers import FakeConnection, FakeConnectionFactory, make_chunk, make_row

GOLD_SIZE = 50
RUN_ID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"


def question(
    qid: str = "q1", *, expect: str = "answered", gene: str | None = None, category: str = "mechanism"
) -> GoldQuestion:
    """A gold question with whatever property the test is about."""
    return GoldQuestion(
        id=qid, question="Does TREM2 affect risk?", gene=gene, expect=expect, category=category, why="a test fixture"
    )


def verified(ref: int = 1, *, citation_id: int = 501, document_id: int = 101) -> VerifiedClaim:
    return VerifiedClaim(
        statement="TREM2 variants raise risk.",
        ref_numbers=[ref],
        citation_ids=[citation_id],
        document_ids=[document_id],
    )


def observation(qid: str = "q1", **overrides: Any) -> Observation:
    """An observation of a clean answered run; `overrides` bend one property at a time."""
    fields: dict[str, Any] = {
        "question_id": qid,
        "status": "answered",
        "claims": [verified()],
        "reference_numbers": [1],
        "dropped_reasons": [],
        "cited_chunk_ids": [7],
        "cited_document_ids": [101],
        "retrieved_chunk_ids": [7, 8],
        "retrieved_document_ids": [101],
    }
    fields.update(overrides)
    return Observation(**fields)


# ------------------------------------------------------------------------------ the gold set


class TestGoldSet:
    def test_the_shipped_set_has_fifty_questions(self) -> None:
        assert len(load_gold()) == GOLD_SIZE

    def test_ids_are_unique(self) -> None:
        questions = load_gold()
        assert len({q.id for q in questions}) == len(questions)

    def test_it_holds_both_positives_and_negative_controls(self) -> None:
        gold = load_gold_set()
        assert len(gold.positives) == 35
        assert len(gold.negatives) == 15
        assert len(gold.positives) + len(gold.negatives) == GOLD_SIZE

    def test_every_question_records_why_it_is_expected_to_behave_that_way(self) -> None:
        assert all(q.why.strip() for q in load_gold())

    def test_the_starter_genes_are_all_covered(self) -> None:
        genes = {q.gene for q in load_gold_set().positives}
        assert genes == {"APOE", "TREM2", "MAPT", "APP", "SNCA", "LRRK2", "GBA1"}

    def test_some_controls_name_a_real_indexed_gene(self) -> None:
        """The hard controls: retrieval returns relevant passages and the run must still refuse."""
        assert [q for q in load_gold_set().negatives if q.gene]

    def test_some_controls_name_no_gene_at_all(self) -> None:
        """The easy controls, where an empty retrieval is the expected route to not_found."""
        assert [q for q in load_gold_set().negatives if q.gene is None]

    def test_a_duplicate_id_is_refused(self) -> None:
        payload = {
            "version": 1,
            "questions": [question("dup").model_dump(), question("dup").model_dump()],
        }
        with pytest.raises(ValueError, match="duplicate question ids: dup"):
            GoldSet.model_validate(payload)

    def test_distinct_ids_are_accepted(self) -> None:
        """The accepted twin of the duplicate check: two questions, two ids, no complaint."""
        payload = {"version": 1, "questions": [question("a").model_dump(), question("b").model_dump()]}
        assert len(GoldSet.model_validate(payload).questions) == 2

    def test_categories_counts_every_question_once(self) -> None:
        gold = load_gold_set()
        assert sum(gold.categories().values()) == GOLD_SIZE

    def test_a_missing_file_is_reported_as_such(self, tmp_path: Any) -> None:
        with pytest.raises(FileNotFoundError):
            load_gold_set(tmp_path / "nope.json")


# ------------------------------------------------------------------------------ scoring one question


class TestScoreQuestion:
    def test_an_observation_for_another_question_is_refused(self) -> None:
        with pytest.raises(ValueError, match="observation is for 'other'"):
            score_question(question("q1"), observation("other"))

    def test_a_positive_question_that_answered_is_as_expected(self) -> None:
        score = score_question(question(expect="answered"), observation())
        assert score.answered and score.as_expected and score.clean

    def test_a_positive_question_that_found_nothing_is_a_miss(self) -> None:
        score = score_question(question(expect="answered"), observation(status="not_found", claims=[]))
        assert score.abstained and not score.as_expected
        assert "expected answered, got not_found" in score.failures

    def test_a_control_that_found_nothing_is_as_expected(self) -> None:
        score = score_question(question(expect="not_found"), observation(status="not_found", claims=[]))
        assert score.abstained and score.as_expected and score.clean

    def test_a_control_that_answered_anyway_fails(self) -> None:
        score = score_question(question(expect="not_found"), observation())
        assert score.answered and not score.as_expected
        assert "expected not_found, got answered" in score.failures

    @pytest.mark.parametrize("status", ["error", "refused", "max_steps"])
    def test_a_run_that_did_not_finish_is_neither_an_answer_nor_an_abstention(self, status: str) -> None:
        score = score_question(question(expect="answered"), observation(status=status, claims=[]))
        assert score.broke
        assert not score.answered and not score.abstained and not score.as_expected

    def test_a_clean_not_found_is_not_counted_as_a_broken_run(self) -> None:
        """The accepted twin of the broken-status check: not_found is an answer about the evidence, not a fault."""
        score = score_question(question(expect="not_found"), observation(status="not_found", claims=[]))
        assert not score.broke

    def test_a_cited_chunk_that_was_never_retrieved_is_reported(self) -> None:
        score = score_question(question(), observation(cited_chunk_ids=[7, 999]))
        assert score.unretrieved_chunk_ids == [999]
        assert not score.grounded
        assert "cited chunk id(s) never retrieved: [999]" in score.failures

    def test_a_cited_document_that_was_never_retrieved_is_reported(self) -> None:
        score = score_question(question(), observation(cited_document_ids=[101, 404]))
        assert score.unretrieved_document_ids == [404]
        assert not score.grounded

    def test_citing_only_retrieved_ids_is_grounded(self) -> None:
        """The accepted twin: every cited id is in the session, so nothing is flagged."""
        score = score_question(question(), observation(cited_chunk_ids=[7, 8], cited_document_ids=[101]))
        assert score.grounded and not score.failures

    def test_a_claim_naming_an_unpublished_reference_number_is_not_counted_as_cited(self) -> None:
        score = score_question(question(), observation(claims=[verified(ref=99)], reference_numbers=[1]))
        assert score.claims_uncited == 1
        assert "1 claim(s) carried no citation a reader can follow" in score.failures

    def test_a_claim_naming_a_published_reference_number_is_counted_as_cited(self) -> None:
        """The accepted twin: the same shape with the reference actually published passes."""
        score = score_question(question(), observation(claims=[verified(ref=2)], reference_numbers=[1, 2]))
        assert score.claims_uncited == 0 and score.claims_cited == 1

    def test_dropped_claims_are_counted(self) -> None:
        score = score_question(question(), observation(dropped_reasons=["quote is not verbatim", "number unsupported"]))
        assert score.dropped_total == 2

    def test_a_harness_error_is_reported_separately_from_an_agent_error(self) -> None:
        score = score_question(question(), observation(status="error", claims=[], harness_error="LLMTimeoutError"))
        assert score.harness_error == "LLMTimeoutError"
        assert "harness error: LLMTimeoutError" in score.failures


# ------------------------------------------------------------------------------ the report


def report_over(pairs: list[tuple[GoldQuestion, Observation]]) -> AccuracyReport:
    """A report built by scoring each (question, observation) pair."""
    return AccuracyReport(scores=[score_question(q, o) for q, o in pairs])


class TestAccuracyReport:
    def test_rates_count_positives_and_controls_separately(self) -> None:
        report = report_over(
            [
                (question("p1", expect="answered"), observation("p1")),
                (question("p2", expect="answered"), observation("p2", status="not_found", claims=[])),
                (question("n1", expect="not_found"), observation("n1", status="not_found", claims=[])),
                (question("n2", expect="not_found"), observation("n2")),
            ]
        )
        assert report.answer_rate == 0.5
        assert report.abstention_rate == 0.5
        assert report.false_answer_rate == 0.5

    def test_a_rate_with_nothing_to_divide_by_is_unmeasured_not_zero(self) -> None:
        report = report_over([(question("p1", expect="answered"), observation("p1"))])
        assert report.abstention_rate is None
        assert report.false_answer_rate is None

    def test_claim_retention_is_kept_over_submitted(self) -> None:
        report = report_over(
            [(question("p1"), observation("p1", claims=[verified()], dropped_reasons=["a", "b", "c"]))]
        )
        assert report.claims_total == 1
        assert report.dropped_total == 3
        assert report.claim_retention == 0.25

    def test_claim_retention_is_unmeasured_when_no_claim_was_submitted(self) -> None:
        report = report_over([(question("n1", expect="not_found"), observation("n1", status="not_found", claims=[]))])
        assert report.claim_retention is None

    def test_grounding_failures_name_the_questions(self) -> None:
        report = report_over(
            [
                (question("p1"), observation("p1")),
                (question("p2"), observation("p2", cited_chunk_ids=[999])),
            ]
        )
        assert [s.id for s in report.grounding_failures] == ["p2"]
        assert report.grounding_rate == 0.5

    def test_broken_runs_include_both_agent_errors_and_harness_errors(self) -> None:
        report = report_over(
            [
                (question("p1"), observation("p1", status="max_steps", claims=[])),
                (question("p2"), observation("p2", status="error", claims=[], harness_error="TimeoutError")),
                (question("p3"), observation("p3")),
            ]
        )
        assert {s.id for s in report.broken} == {"p1", "p2"}

    def test_by_category_splits_the_questions(self) -> None:
        report = report_over(
            [
                (question("p1", category="variant"), observation("p1")),
                (question("p2", category="variant"), observation("p2", status="not_found", claims=[])),
                (question("p3", category="function"), observation("p3")),
            ]
        )
        assert report.by_category() == {
            "variant": {"n": 2, "as_expected": 1, "broken": 0},
            "function": {"n": 1, "as_expected": 1, "broken": 0},
        }

    def test_json_round_trips_and_recomputes_its_metrics(self) -> None:
        report = report_over([(question("p1"), observation("p1"))])
        data = json.loads(report.to_json())
        assert data["metrics"]["questions"] == 1
        rebuilt = AccuracyReport.from_dict(data)
        assert [s.id for s in rebuilt.scores] == ["p1"]
        assert rebuilt.metrics() == report.metrics()

    def test_metrics_names_every_headline_number(self) -> None:
        metrics = report_over([(question("p1"), observation("p1"))]).metrics()
        for name in ("answer_rate", "abstention_rate", "false_answer_rate", "citation_coverage", "claim_retention"):
            assert name in metrics


# ------------------------------------------------------------------------------ running a set


class TestRunAccuracy:
    def test_every_question_is_scored(self) -> None:
        questions = [question(f"q{i}") for i in range(5)]
        report = run_accuracy(questions, lambda q: observation(q.id))
        assert [s.id for s in report.scores] == [q.id for q in questions]

    def test_an_exception_becomes_that_question_s_harness_error_and_the_run_goes_on(self) -> None:
        questions = [question("q1"), question("q2"), question("q3")]

        def answer(q: GoldQuestion) -> Observation:
            if q.id == "q2":
                raise TimeoutError("connection to postgresql://user:secret@host timed out")
            return observation(q.id)

        report = run_accuracy(questions, answer)
        assert len(report.scores) == 3
        failed = next(s for s in report.scores if s.id == "q2")
        assert failed.harness_error == "TimeoutError"

    def test_an_exception_message_is_never_copied_into_the_report(self) -> None:
        """Only the exception type is kept: a driver message can carry a DSN, and reports get pasted around."""

        def answer(q: GoldQuestion) -> Observation:
            raise RuntimeError("postgresql://user:hunter2@db.example/bioagents")

        report = run_accuracy([question("q1")], answer)
        assert "hunter2" not in report.to_json()

    def test_progress_is_reported_per_question(self) -> None:
        seen: list[str] = []
        run_accuracy(
            [question("q1"), question("q2")],
            lambda q: observation(q.id),
            on_progress=lambda s: seen.append(s.id),
        )
        assert seen == ["q1", "q2"]

    def test_the_label_and_gold_version_are_recorded(self) -> None:
        report = run_accuracy([question()], lambda q: observation(q.id), label="nightly", gold_version=3)
        assert report.label == "nightly" and report.gold_version == 3


# ------------------------------------------------------------------------------ rendering


class TestFormatAccuracy:
    def test_it_names_the_four_measured_properties(self) -> None:
        text = format_accuracy(report_over([(question("p1"), observation("p1"))]))
        assert "answered when expected" in text
        assert "claims carrying a citation" in text
        assert "cited ids all retrieved" in text
        assert "claims kept vs submitted" in text

    def test_only_failing_questions_are_listed_by_default(self) -> None:
        report = report_over(
            [(question("good"), observation("good")), (question("bad"), observation("bad", cited_chunk_ids=[999]))]
        )
        text = format_accuracy(report)
        assert "bad" in text
        assert "  ok   good" not in text

    def test_show_clean_lists_the_passing_questions_too(self) -> None:
        report = report_over([(question("good"), observation("good"))])
        assert "good" in format_accuracy(report, show_clean=True)

    def test_a_report_with_no_failures_says_so(self) -> None:
        assert "none" in format_accuracy(report_over([(question("good"), observation("good"))]))

    def test_an_unmeasured_rate_prints_as_not_applicable(self) -> None:
        report = report_over([(question("p1"), observation("p1"))])
        assert "0/0" in format_accuracy(report)  # no controls in this set


# ------------------------------------------------------------------------------ the dry run


class TestDryRun:
    def test_the_stub_plants_the_defects_the_scorer_should_catch(self) -> None:
        gold = load_gold()
        report = run_accuracy(gold, stub_answer_fn)
        failing = {s.id for s in report.scores if not s.clean}
        assert failing == {
            "snca-expression-regulation",
            "neg-fake-variant-trem2",
            "mapt-isoforms",
            "lrrk2-rab-substrates",
            "gba1-therapeutics",
        }

    def test_the_stub_is_deterministic(self) -> None:
        """crc32, not hash(): two runs in different processes must produce the same ids."""
        first = [stub_answer_fn(q).cited_chunk_ids for q in load_gold()]
        second = [stub_answer_fn(q).cited_chunk_ids for q in load_gold()]
        assert first == second

    def test_main_scores_the_shipped_set_and_exits_zero(self, capsys: Any) -> None:
        assert accuracy_main(["--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "questions                50" in out
        assert "the numbers above measure" in out  # the dry run says what it measured

    def test_main_honours_fail_under(self, capsys: Any) -> None:
        assert accuracy_main(["--dry-run", "--fail-under", "0.99"]) == 1
        assert accuracy_main(["--dry-run", "--fail-under", "0.5"]) == 0

    def test_main_can_limit_the_set(self, capsys: Any) -> None:
        accuracy_main(["--dry-run", "--limit", "3"])
        assert "questions                3" in capsys.readouterr().out

    def test_main_writes_json_when_asked(self, tmp_path: Any) -> None:
        target = tmp_path / "report.json"
        accuracy_main(["--dry-run", "--limit", "2", "--json", str(target)])
        data = json.loads(target.read_text())
        assert len(data["scores"]) == 2 and data["metrics"]["questions"] == 2

    def test_a_mode_must_be_chosen(self) -> None:
        with pytest.raises(SystemExit):
            accuracy_main([])


# ------------------------------------------------------------------------------ observe()


class TestObserve:
    def test_it_reads_the_session_as_the_record_of_what_was_retrieved(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(7), make_chunk(8)])
        answer = CitedAnswer(run_id=RUN_ID, question="q", status="answered", claims=[verified(document_id=107)])
        result = observe(question(), answer, session, cited_chunk_ids=[7])
        assert result.retrieved_chunk_ids == [7, 8]
        assert result.retrieved_document_ids == [107, 108]
        assert result.cited_chunk_ids == [7]

    def test_without_stored_ids_it_falls_back_to_the_dropped_claims(self) -> None:
        dropped = DroppedClaim(
            claim=Claim(
                statement="TREM2 raises risk.",
                citations=[{"kind": "quote", "chunk_id": 999, "quote": "TREM2 raises risk"}],
            ),
            reason="quote is not verbatim in its chunk",
        )
        answer = CitedAnswer(run_id=RUN_ID, question="q", status="not_found", dropped=[dropped])
        result = observe(question(), answer, RetrievalSession())
        assert result.cited_chunk_ids == [999]

    def test_published_reference_numbers_come_from_the_answer(self) -> None:
        answer = CitedAnswer(
            run_id=RUN_ID,
            question="q",
            status="answered",
            claims=[verified()],
            references=[Reference(number=1, document_id=101, text="Smith A. Title. Journal. 2023.")],
        )
        assert observe(question(), answer, RetrievalSession()).reference_numbers == [1]


# ------------------------------------------------------------- one real run, end to end, with a fake model

CHUNK_TEXT = "TREM2 variants raise the risk of Alzheimer's disease by about 2.5 fold in carriers."
QUOTE = "TREM2 variants raise the risk of Alzheimer's disease"
STATEMENT = "TREM2 variants raise the risk of Alzheimer's disease."
CITATION_COLUMNS = ("run_id", "document_id", "chunk_id", "kind", "claim", "quote", "quote_word_count", "ref_number")


def _retrieval_responder(rows: list[dict[str, Any]]) -> Any:
    """Answers the retrieval statements the Q&A tools run; everything else is empty."""

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if "set_config" in sql or "ts_rank" in sql:
            return []
        if "<=>" in sql:
            return [dict(row) for row in rows]
        return []

    return respond


class _CitationDB:
    """A fake connection for agent 3: one chunk, one document, and the citation INSERT."""

    def __init__(self) -> None:
        self.inserts: list[Any] = []
        self._next_id = 500
        self.conn = FakeConnection(self._respond)

    def _respond(self, sql: str, params: Any) -> list[dict[str, Any]]:
        if "INSERT INTO citations" in sql:
            self.inserts.append(params)
            self._next_id += 1
            return [{"id": self._next_id}]
        if "FROM documents" in sql:
            return [
                {
                    "id": 101, "source": "pubmed", "title": "TREM2 and Alzheimer's disease",
                    "authors": [{"family": "Kim", "given": "J"}], "journal": "Nature Neuroscience",
                    "pub_year": 2023, "doi": "10.1038/x", "pmid": "36000001", "pmcid": None,
                }
            ]
        if "FROM chunks" in sql:
            return [{"document_id": 101, "gene_ids": ["HGNC:17761"]}]
        raise AssertionError(f"unexpected statement: {sql}")


def _run_real_answer(settings: Settings) -> tuple[CitedAnswer, RetrievalSession, list[int]]:
    """Answer one question through the real loop and the real citation agent, with a scripted model."""
    rows = [make_row(1, text=CHUNK_TEXT, document_id=101)]
    session = RetrievalSession()
    qa_llm = FakeLLMClient(
        [
            tool_call_response(ToolCall(id="c1", name="vector_search", input={"query": "TREM2 Alzheimer risk"})),
            tool_call_response(
                ToolCall(
                    id="c2",
                    name="submit_answer",
                    input={
                        "status": "answered",
                        "message": "one paper",
                        "claims": [
                            {
                                "statement": STATEMENT,
                                "citations": [{"kind": "quote", "chunk_id": 1, "quote": QUOTE}],
                            }
                        ],
                    },
                )
            ),
            text_response("Finished."),
        ]
    )
    output = answer_question(
        qa_llm,
        FakeConnectionFactory(_retrieval_responder(rows)),
        FakeEmbedder(),
        "Does TREM2 affect Alzheimer's risk?",
        settings=settings,
        session=session,
        gene_id=None,
    )
    assert output.status == "answered", output

    db = _CitationDB()
    support_llm = FakeLLMClient(
        [tool_call_response(ToolCall(id="s1", name="report_support", input={"supported": True}))]
    )
    answer = cite(
        db.conn, support_llm, RUN_ID, "Does TREM2 affect Alzheimer's risk?", output, session, settings=settings
    )
    cited_chunks = [
        dict(zip(CITATION_COLUMNS, params, strict=True))["chunk_id"]
        for params in db.inserts
    ]
    return answer, session, sorted({c for c in cited_chunks if c is not None})


class _WholeRunDB:
    """One fake connection shape that answers every statement the live answerer's run makes."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.citation_chunk_ids: list[int] = []
        self._next_id = 600
        self.statements: list[str] = []

    def __call__(self, sql: str, params: Any) -> list[dict[str, Any]]:
        self.statements.append(sql)
        # The search statements are matched first: they join `chunks` to `documents`, so the narrower
        # "one row by id" branches below would otherwise swallow them.
        if "set_config" in sql or "ts_rank" in sql:
            return []
        if "<=>" in sql:
            return [dict(row) for row in self.rows]
        if "FROM genes" in sql:
            return [{"hgnc_id": "HGNC:17761", "symbol": "TREM2", "ensembl_id": None, "uniprot_id": None,
                     "name": "TREM2", "aliases": [], "match_rank": 2}]
        if "DISTINCT chunk_id FROM citations" in sql:
            return [{"chunk_id": chunk_id} for chunk_id in sorted(set(self.citation_chunk_ids))]
        if "INSERT INTO citations" in sql:
            self.citation_chunk_ids.append(params[2])
            self._next_id += 1
            return [{"id": self._next_id}]
        if "FROM documents" in sql:
            return [
                {
                    "id": 101, "source": "pubmed", "title": "TREM2 and Alzheimer's disease",
                    "authors": [{"family": "Kim", "given": "J"}], "journal": "Nature Neuroscience",
                    "pub_year": 2023, "doi": "10.1038/x", "pmid": "36000001", "pmcid": None,
                }
            ]
        if "FROM chunks" in sql:
            return [{"document_id": 101, "gene_ids": ["HGNC:17761"]}]
        return []  # the runs insert, the run_steps inserts and the runs update


class TestLiveAnswerFnWiring:
    """`make_live_answer_fn` driven with fakes: every local import resolves and the whole path runs."""

    def _answer(self, gene: str | None = "TREM2") -> Any:
        from bioagents.bench.accuracy import make_live_answer_fn

        db = _WholeRunDB([make_row(1, text=CHUNK_TEXT, document_id=101)])
        llm = FakeLLMClient(
            [
                tool_call_response(ToolCall(id="c1", name="vector_search", input={"query": "TREM2"})),
                tool_call_response(
                    ToolCall(
                        id="c2",
                        name="submit_answer",
                        input={
                            "status": "answered",
                            "message": "one paper",
                            "claims": [
                                {
                                    "statement": STATEMENT,
                                    "citations": [{"kind": "quote", "chunk_id": 1, "quote": QUOTE}],
                                }
                            ],
                        },
                    )
                ),
                text_response("Finished."),
                tool_call_response(ToolCall(id="s1", name="report_support", input={"supported": True})),
            ]
        )
        answer_fn = make_live_answer_fn(
            llm, FakeConnectionFactory(db), FakeEmbedder(), settings=Settings()
        )
        return answer_fn(question("trem2-r47h", gene=gene)), db

    def test_it_produces_a_scoreable_observation(self) -> None:
        result, _ = self._answer()
        score = score_question(question("trem2-r47h", expect="answered"), result)
        assert score.clean, score.failures
        assert score.claims_total == 1

    def test_the_cited_chunk_ids_are_read_back_from_the_citations_table(self) -> None:
        result, db = self._answer()
        assert db.citation_chunk_ids == [1]
        assert result.cited_chunk_ids == [1]

    def test_it_records_the_run_under_its_own_agent_name(self) -> None:
        _, db = self._answer()
        assert any("INSERT INTO runs" in sql for sql in db.statements)

    def test_it_never_ingests_and_never_curates(self) -> None:
        """A measurement must not enlarge or write back into the index it is grading."""
        _, db = self._answer()
        joined = " ".join(db.statements)
        assert "INSERT INTO documents" not in joined
        assert "INSERT INTO gene_findings" not in joined

    def test_a_question_with_no_gene_runs_unscoped(self) -> None:
        result, db = self._answer(gene=None)
        assert result.status == "answered"
        assert not any("FROM genes" in sql for sql in db.statements)


class TestAgainstARealRun:
    """The scorer over an answer the real agents produced, not one written by hand."""

    @pytest.fixture
    def scored(self) -> Any:
        answer, session, cited = _run_real_answer(Settings())
        gold = question("trem2-r47h", expect="answered", category="variant")
        return score_question(gold, observe(gold, answer, session, cited_chunk_ids=cited))

    def test_it_scores_as_answered(self, scored: Any) -> None:
        assert scored.status == "answered" and scored.answered and scored.as_expected

    def test_the_claim_carries_a_citation_a_reader_can_follow(self, scored: Any) -> None:
        assert scored.claims_total == 1 and scored.claims_uncited == 0

    def test_the_cited_chunk_was_in_the_run_s_own_retrieval_record(self, scored: Any) -> None:
        assert scored.grounded and scored.unretrieved_chunk_ids == []

    def test_the_whole_question_scores_clean(self, scored: Any) -> None:
        assert scored.clean, scored.failures
