"""Regression test from review round 3 of agents/pipeline.py (rule 6, contract 12.6).

`create_run` mints its own run id, so a caller-supplied `StepLogger` kept pointing at a different run. Every step
of the run then carried a `run_id` with no row in `runs`, and because `StepLogger` swallows a failing sink by
design, a `PostgresSink` would have dropped all of them on a foreign-key error without anyone noticing.

The whole `ask` chain runs here against fakes: no network, no database, no API key.
"""
from __future__ import annotations

import socket
from typing import Any

import pytest

from bioagents.agents.pipeline import _logger_for_run, ask
from bioagents.config import EMBEDDING_DIM, Settings
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.steplog import MemorySink, StepLogger
from tests.retrieval.helpers import FakeConnectionFactory

CALLERS_RUN_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
SETTINGS = Settings()


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a pipeline test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def responder(sql: str, params: Any) -> list[dict[str, Any]]:
    """Enough of a database for one run that finds nothing: searches return no rows, writes return nothing."""
    return []


def not_found_llm() -> FakeLLMClient:
    """Search once, then submit not_found: the shortest run that still logs steps at every stage."""
    return FakeLLMClient([
        tool_call_response(ToolCall(id="c1", name="vector_search", input={"query": "APOE and amyloid"})),
        tool_call_response(
            ToolCall(
                id="c2",
                name="submit_answer",
                input={"status": "not_found", "message": "nothing relevant was retrieved", "claims": []},
            )
        ),
        text_response("Nothing relevant was found."),
    ])


def run_ask(logger: StepLogger | None) -> Any:
    return ask(
        not_found_llm(),
        FakeConnectionFactory(responder),
        None,  # the NCBI client is only touched when ingestion runs, and ingest_if_thin is False
        FakeEmbedder(EMBEDDING_DIM),
        "Is APOE linked to amyloid burden?",
        settings=SETTINGS,
        logger=logger,
    )


class TestEveryStepIsLoggedAgainstTheRunThatExists:
    def test_a_callers_logger_is_re_pointed_at_this_run(self) -> None:
        sink = MemorySink()
        result = run_ask(StepLogger(CALLERS_RUN_ID, [sink]))
        assert result.status == "not_found"
        assert sink.records, "rule 6: the run's steps must be logged"
        # Before the fix every record carried CALLERS_RUN_ID, which has no row in `runs`.
        assert {record.run_id for record in sink.records} == {result.run_id}
        assert result.run_id != CALLERS_RUN_ID

    def test_the_steps_cover_the_stages_of_the_run(self) -> None:
        sink = MemorySink()
        run_ask(StepLogger(CALLERS_RUN_ID, [sink]))
        names = [record.name for record in sink.records]
        assert "index_check" in names and "vector_search" in names and "submit_answer" in names

    def test_step_indices_stay_unique_within_the_run(self) -> None:
        # run_steps has UNIQUE (run_id, step_index), so a repeated index would lose a step.
        sink = MemorySink()
        run_ask(StepLogger(CALLERS_RUN_ID, [sink]))
        indices = [record.step_index for record in sink.records]
        assert len(indices) == len(set(indices))


class TestTheRunRowIsAlwaysClosed:
    """`ask` promises that no failure after the run row is created leaves that row open."""

    def test_a_failing_index_check_returns_an_error_instead_of_raising(self) -> None:
        def failing(sql: str, params: Any) -> list[dict[str, Any]]:
            if "evidence_tier = 'literature'" in sql:
                raise RuntimeError("the index check failed")
            return []

        factory = FakeConnectionFactory(failing)
        sink = MemorySink()
        result = ask(
            not_found_llm(),
            factory,
            None,
            FakeEmbedder(EMBEDDING_DIM),
            "Is APOE linked to amyloid burden?",
            settings=SETTINGS,
            gene=None,
            ingest_if_thin=True,  # only then is the index checked at all
            logger=StepLogger(CALLERS_RUN_ID, [sink]),
        )
        assert result.status == "error"
        assert result.answer.status == "error"
        # The run row was closed: the last statement of the run is the UPDATE that finishes it.
        statements = [sql for conn in factory.connections for sql in conn.statements]
        assert any("UPDATE runs SET status" in sql for sql in statements)


class TestLoggerSelection:
    def test_a_matching_logger_is_left_alone_and_no_sink_is_owned(self) -> None:
        given = StepLogger("the-run", [MemorySink()])
        logger, sink = _logger_for_run("the-run", given, FakeConnectionFactory(responder))
        assert logger is given and sink is None

    def test_a_mismatched_logger_keeps_its_sinks_but_takes_the_run_id(self) -> None:
        memory = MemorySink()
        given = StepLogger("another-run", [memory])
        logger, sink = _logger_for_run("the-run", given, FakeConnectionFactory(responder))
        assert sink is None and logger.run_id == "the-run"
        logger.log("guard", "probe", {})
        assert [record.run_id for record in memory.records] == ["the-run"]

    def test_without_a_logger_ask_owns_a_postgres_sink(self) -> None:
        logger, sink = _logger_for_run("the-run", None, FakeConnectionFactory(responder))
        assert logger.run_id == "the-run" and sink is not None
        sink.close()
