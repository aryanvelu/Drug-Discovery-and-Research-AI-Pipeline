"""Piece 8.7 (contract 18.44 item 1): a gene's literature index is thin unless BOTH counts reach their bars.

Covered means >= `min_literature_documents` (10) distinct literature documents AND >= `min_literature_chunks`
(50) literature chunks tagged with the gene. The chunk floor exists because SNCA held 5 documents / 12 chunks
of passing mentions and retrieval found nothing relevant. Both directions of each boundary are pinned here,
and the `index_check` step must log both counts and both thresholds, not just the verdict (rule 6).

No network, no database, no model: the database is `tests.retrieval.helpers.FakeConnectionFactory` and the
model is a scripted `FakeLLMClient`.
"""
from __future__ import annotations

import socket
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.agents import pipeline
from bioagents.agents.ingestion import CoverageReport
from bioagents.agents.pipeline import (
    _counts_are_thin,
    _index_is_thin,
    _literature_coverage,
    _literature_documents,
    ask,
)
from bioagents.config import EMBEDDING_DIM, Settings, load_settings
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.steplog import MemorySink, StepLogger
from tests.retrieval.helpers import FakeConnection, FakeConnectionFactory

SETTINGS = Settings()
COVERAGE_SQL_MARK = "count(DISTINCT document_id)"


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a pipeline test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


# ------------------------------------------------------------------ settings


class TestThresholdSettings:
    def test_the_defaults_are_ten_documents_and_fifty_chunks(self) -> None:
        assert SETTINGS.min_literature_documents == 10
        assert SETTINGS.min_literature_chunks == 50

    def test_min_literature_chunks_loads_from_the_environment(self) -> None:
        settings = load_settings(env_file=None, environ={"MIN_LITERATURE_CHUNKS": "75"})
        assert settings.min_literature_chunks == 75
        assert settings.min_literature_documents == 10  # the other bar is untouched

    def test_both_thresholds_load_together(self) -> None:
        settings = load_settings(
            env_file=None, environ={"MIN_LITERATURE_DOCUMENTS": "4", "MIN_LITERATURE_CHUNKS": "8"}
        )
        assert (settings.min_literature_documents, settings.min_literature_chunks) == (4, 8)

    def test_an_absent_variable_keeps_the_default(self) -> None:
        assert load_settings(env_file=None, environ={}).min_literature_chunks == 50

    @pytest.mark.parametrize("value", ["0", "-1", "-50"])
    def test_a_zero_or_negative_chunk_floor_from_the_environment_is_rejected(self, value: str) -> None:
        """A floor of 0 would make every gene "covered" and turn --ingest into a silent no-op (18.23 again)."""
        with pytest.raises(ValidationError):
            load_settings(env_file=None, environ={"MIN_LITERATURE_CHUNKS": value})

    def test_a_non_number_from_the_environment_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            load_settings(env_file=None, environ={"MIN_LITERATURE_CHUNKS": "fifty"})

    def test_a_zero_chunk_floor_in_code_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Settings(min_literature_chunks=0)


# ------------------------------------------------------------------ the pure rule


class TestCountsAreThin:
    @pytest.mark.parametrize(
        ("documents", "chunks", "thin"),
        [
            (9, 60, True),       # chunks plenty, one paper short
            (10, 49, True),      # papers enough, one chunk short: the SNCA case in miniature
            (10, 50, False),     # both bars met exactly: covered
            (11, 51, False),
            (5, 12, True),       # SNCA as measured on 2026-11-07
            (0, 0, True),
            (17, 116, False),    # APP as measured
            (10**6, 10**9, False),
            (10**6, 49, True),   # a huge document count never compensates for too few chunks
            (9, 10**9, True),    # nor the other way round
        ],
    )
    def test_both_bars_must_be_met(self, documents: int, chunks: int, thin: bool) -> None:
        assert _counts_are_thin(documents, chunks, SETTINGS) is thin

    def test_the_bars_come_from_settings_not_constants(self) -> None:
        low = Settings(min_literature_documents=2, min_literature_chunks=3)
        assert _counts_are_thin(2, 3, low) is False
        assert _counts_are_thin(2, 2, low) is True
        assert _counts_are_thin(1, 3, low) is True


# ------------------------------------------------------------------ reading the counts


def _conn(rows: list[Any]) -> FakeConnection:
    return FakeConnection(lambda sql, params: rows)


class TestLiteratureCoverage:
    def test_dict_rows_are_read_by_name(self) -> None:
        assert _literature_coverage(_conn([{"documents": 9, "chunks": 60}]), "HGNC:613") == (9, 60)

    def test_tuple_rows_are_read_by_position(self) -> None:
        assert _literature_coverage(_conn([(10, 49)]), "HGNC:613") == (10, 49)

    def test_no_row_is_zero_and_zero(self) -> None:
        assert _literature_coverage(_conn([]), "HGNC:613") == (0, 0)

    def test_null_counts_are_zero(self) -> None:
        assert _literature_coverage(_conn([{"documents": None, "chunks": None}]), None) == (0, 0)
        assert _literature_coverage(_conn([(None, None)]), None) == (0, 0)

    def test_both_counts_come_from_one_query_scoped_to_the_gene(self) -> None:
        conn = _conn([{"documents": 3, "chunks": 4}])
        _literature_coverage(conn, "HGNC:613")
        assert len(conn.executed) == 1, "one round trip, not one per count"
        sql, params = conn.executed[0]
        assert "count(DISTINCT document_id)" in sql and "count(*)" in sql
        assert "evidence_tier = 'literature'" in sql
        assert "gene_ids" in sql
        assert params == (["HGNC:613"],)

    def test_without_a_gene_the_whole_index_is_counted(self) -> None:
        conn = _conn([{"documents": 3, "chunks": 4}])
        _literature_coverage(conn, None)
        sql, params = conn.executed[0]
        assert "gene_ids" not in sql
        assert params == ()

    def test_literature_documents_is_still_the_document_count(self) -> None:
        assert _literature_documents(_conn([{"documents": 9, "chunks": 60}]), None) == 9

    @pytest.mark.parametrize(
        ("row", "thin"),
        [({"documents": 9, "chunks": 60}, True), ({"documents": 10, "chunks": 49}, True),
         ({"documents": 10, "chunks": 50}, False), ((10, 50), False), ((9, 50), True)],
    )
    def test_index_is_thin_reads_both_counts(self, row: Any, thin: bool) -> None:
        assert _index_is_thin(_conn([row]), "HGNC:613", SETTINGS) is thin


# ------------------------------------------------------------------ the index_check step of a whole run


def _not_found_llm() -> FakeLLMClient:
    """Search once, then submit not_found: the shortest run that still reaches the index check."""
    return FakeLLMClient([
        tool_call_response(ToolCall(id="c1", name="vector_search", input={"query": "SNCA aggregation"})),
        tool_call_response(
            ToolCall(
                id="c2",
                name="submit_answer",
                input={"status": "not_found", "message": "nothing relevant was retrieved", "claims": []},
            )
        ),
        text_response("Nothing relevant was found."),
    ])


def _run(
    monkeypatch: pytest.MonkeyPatch, documents: int, chunks: int, settings: Settings = SETTINGS
) -> tuple[Any, MemorySink, list[dict[str, Any]]]:
    """One `ask --ingest` run whose index holds these counts; ingestion is replaced by a recorder."""
    ingested: list[dict[str, Any]] = []

    def fake_ingestion(llm: Any, conn_factory: Any, ncbi: Any, embedder: Any, question: str, gene: Any,
                       hgnc_id: Any, settings: Any, logger: Any) -> CoverageReport:
        ingested.append({"question": question, "gene": gene})
        return CoverageReport(status="insufficient", subject=question, queries=[], reports=[], gaps=[])

    monkeypatch.setattr(pipeline, "_run_ingestion", fake_ingestion)

    def responder(sql: str, params: Any) -> list[dict[str, Any]]:
        if COVERAGE_SQL_MARK in sql:
            return [{"documents": documents, "chunks": chunks}]
        return []

    sink = MemorySink()
    result = ask(
        _not_found_llm(),
        FakeConnectionFactory(responder),
        None,  # NCBI is only reached through ingestion, which is replaced above
        FakeEmbedder(EMBEDDING_DIM),
        "Does SNCA aggregate in Parkinson's disease?",
        settings=settings,
        gene=None,
        ingest_if_thin=True,
        logger=StepLogger("caller-run", [sink]),
    )
    return result, sink, ingested


def _index_check(sink: MemorySink) -> Any:
    records = [record for record in sink.records if record.name == "index_check"]
    assert len(records) == 1, "exactly one index_check step per run"
    return records[0]


class TestIndexCheckStep:
    @pytest.mark.parametrize(
        ("documents", "chunks", "thin"),
        [(9, 60, True), (10, 49, True), (10, 50, False)],
    )
    def test_the_step_logs_both_counts_both_thresholds_and_the_verdict(
        self, monkeypatch: pytest.MonkeyPatch, documents: int, chunks: int, thin: bool
    ) -> None:
        result, sink, ingested = _run(monkeypatch, documents, chunks)
        assert result.status != "error", result.answer.message
        output = _index_check(sink).output
        assert output["thin"] is thin
        assert output["literature_documents"] == documents
        assert output["literature_chunks"] == chunks
        assert output["min_literature_documents"] == 10
        assert output["min_literature_chunks"] == 50
        # Thin runs ingestion; covered skips it. Both directions, so a skip is never silent and never wrong.
        assert (len(ingested) == 1) is thin

    def test_the_logged_thresholds_are_the_run_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = Settings(min_literature_documents=3, min_literature_chunks=7)
        _result, sink, ingested = _run(monkeypatch, 3, 7, settings)
        output = _index_check(sink).output
        assert (output["min_literature_documents"], output["min_literature_chunks"]) == (3, 7)
        assert output["thin"] is False
        assert ingested == []

    def test_an_empty_index_is_thin_and_logged_as_zero_and_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def responder_empty(sql: str, params: Any) -> list[dict[str, Any]]:
            return []

        monkeypatch.setattr(
            pipeline, "_run_ingestion",
            lambda *a, **k: CoverageReport(status="insufficient", subject="s", queries=[], reports=[], gaps=[]),
        )
        sink = MemorySink()
        ask(
            _not_found_llm(), FakeConnectionFactory(responder_empty), None, FakeEmbedder(EMBEDDING_DIM),
            "Does SNCA aggregate?", settings=SETTINGS, gene=None, ingest_if_thin=True,
            logger=StepLogger("caller-run", [sink]),
        )
        output = _index_check(sink).output
        assert (output["literature_documents"], output["literature_chunks"], output["thin"]) == (0, 0, True)

    def test_without_ingest_the_index_is_not_counted_and_the_counts_are_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The step is still logged, but nothing claims a count that was never read."""
        queried: list[str] = []

        def responder(sql: str, params: Any) -> list[dict[str, Any]]:
            queried.append(sql)
            return []

        sink = MemorySink()
        ask(
            _not_found_llm(), FakeConnectionFactory(responder), None, FakeEmbedder(EMBEDDING_DIM),
            "Does SNCA aggregate?", settings=SETTINGS, gene=None, ingest_if_thin=False,
            logger=StepLogger("caller-run", [sink]),
        )
        output = _index_check(sink).output
        assert output["thin"] is False
        assert output["literature_documents"] is None and output["literature_chunks"] is None
        assert output["min_literature_chunks"] == 50
        assert not any(COVERAGE_SQL_MARK in sql for sql in queried)
