"""run_specialist end to end against a real ledger table (mocked entry point). Skipped unless RUN_DB_TESTS=1."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import psycopg
import pytest

from bioagents.agents.claims import Citation, Claim
from bioagents.cli import Deps
from bioagents.config import Settings
from bioagents.db import connect
from bioagents.orchestrator import ledger
from bioagents.orchestrator.adapters import make_env, run_specialist
from bioagents.orchestrator.models import SpecialistTask
from bioagents.steplog import MemorySink, StepLogger
from tests.db.helpers import count, insert_chunk, insert_document
from tests.orchestrator.conftest import requires_db

pytestmark = requires_db

TEXT = "Twelve interventional trials of TREM2 agonists were registered between 2020 and 2024."


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    import bioagents.orchestrator.adapters as adapters

    monkeypatch.setattr(adapters, "_http_cache", lambda *a, **k: object())
    monkeypatch.setattr(importlib.import_module("bioagents.trials.ctgov"), "ctgov_http_client", lambda *a, **k: object())


def env_for(dsn: str, run_id: str, tmp_path: Path) -> tuple[Any, MemorySink]:
    sink = MemorySink()
    deps = Deps(settings=Settings(), cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")
    env = make_env(deps, StepLogger(run_id=run_id, sinks=[sink]), llm=object(),
                   conn_factory=lambda: connect(dsn=dsn), embedder=object(), curate=False)
    return env, sink


def test_entries_are_written_and_verified_in_code(migrated_conn: psycopg.Connection, run_id: str, temp_db_dsn: str,
                                                  tmp_path: Path, monkeypatch, offline) -> None:
    from bioagents.agents.trials_analyst import RegistryStatement, TrialsReport

    document = insert_document(migrated_conn, pmid="33000001", pub_year=2024)
    chunk = insert_chunk(migrated_conn, document, text=TEXT)
    migrated_conn.commit()

    report = TrialsReport(status="ok", claims=[
        Claim(statement="Twelve trials were registered.", citations=[
            Citation(kind="quote", chunk_id=chunk, quote="Twelve interventional trials of TREM2 agonists"),
            Citation(kind="metadata", document_id=document, field="pub_year", value="2024"),
            Citation(kind="quote", chunk_id=chunk, quote="Fifteen interventional trials"),  # not in the chunk
        ]),
    ], statements=[
        RegistryStatement(tool="ct_landscape_counts", nct_id="", statement="12 recruiting.", evidence_tier="database"),
        RegistryStatement(tool="ct_stop_reasons", nct_id="NCT02450006", statement="Classed administrative.",
                          evidence_tier="computational_prediction"),
    ])

    def fake(*args: Any, logger: Any = None, **kwargs: Any) -> Any:
        logger.log("tool", "ct_landscape_counts", {"condition": "AD"}, output={"n": 12})
        logger.log("tool", "ct_stop_reasons", {"condition": "AD"}, error="exception")
        return report

    monkeypatch.setattr(importlib.import_module("bioagents.agents.trials_analyst"), "analyse_trials", fake)
    env, _ = env_for(temp_db_dsn, run_id, tmp_path)
    result = run_specialist(env, SpecialistTask(agent="trials", question="Trials of TREM2 agonists?"))

    assert result.error is None, result.error
    stored = ledger.entries_for_run(migrated_conn, run_id)
    assert [e.id for e in stored] == result.ledger_ids
    assert [(e.kind, e.verified) for e in stored] == [
        ("chunk_ref", True), ("metadata", True), ("chunk_ref", False),  # wrong quote fails
        ("metadata", True),                                            # tool ran without error
        ("computation", False),                                        # tool step had an error
    ]
    assert all(e.verification for e in stored)
    assert [e.id for e in ledger.entries_for_run(migrated_conn, run_id, verified_only=True)] == \
        [result.ledger_ids[i] for i in (0, 1, 3)]
    assert "5 ledger entries, 3 verified" in result.summary


def test_a_run_id_that_is_not_a_runs_row_writes_nothing(migrated_conn: psycopg.Connection, temp_db_dsn: str,
                                                        tmp_path: Path, monkeypatch, offline) -> None:
    from bioagents.agents.trials_analyst import RegistryStatement, TrialsReport

    report = TrialsReport(status="ok", statements=[
        RegistryStatement(tool="ct_landscape_counts", nct_id="", statement="12 recruiting.", evidence_tier="database"),
        RegistryStatement(tool="ct_landscape_counts", nct_id="", statement="3 completed.", evidence_tier="database"),
    ])
    monkeypatch.setattr(importlib.import_module("bioagents.agents.trials_analyst"), "analyse_trials",
                        lambda *a, **k: report)
    env, _ = env_for(temp_db_dsn, "7a0c2f8e-1111-4222-8333-944444444444", tmp_path)
    result = run_specialist(env, SpecialistTask(agent="trials", question="q"))
    assert result.status == "ok"
    assert result.error and result.error.startswith("ledger write failed")
    assert result.ledger_ids == []
    assert count(migrated_conn, "ledger_entries") == 0
