"""A CLI-recorded run against real Postgres, and the finding-kind CHECK enumerated (contract 18.40.1, 18.42).

The `db` tests run only with RUN_DB_TESTS=1, each in a brand-new throw-away database (dossier findings cannot
be deleted). `cli._run_recorded` is the one helper every agent subcommand 5-14 goes through, so it is driven
directly with a fake agent call: no LLM, no network, a `FakeEmbedder`.

The kind CHECK test is the enumerate-don't-list rule (reviewer finding on piece 8.1): it compares the
constraint Postgres actually holds with `get_args(FindingKind)`, so a kind added on one side only fails here.
A no-database twin reads the newest migration that defines the constraint, so the worktree suite covers it too.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any, get_args

import psycopg
import pytest
from pydantic import BaseModel

from bioagents import cli
from bioagents.agents.claims import Finding, FindingKind, Provenance
from bioagents.config import Settings

APOE = "HGNC:613"
LABEL = "Established risk allele"
MIGRATIONS = Path(__file__).resolve().parents[2] / "src" / "bioagents" / "db" / "migrations"

needs_postgres = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"
)


class _Report(BaseModel):
    status: str
    message: str = ""
    findings: list[Finding] = []


def _kinds_in(constraint_sql: str) -> list[str]:
    return re.findall(r"'([^']*)'", constraint_sql)


@pytest.mark.db
@needs_postgres
def test_a_cli_recorded_run_leaves_a_run_its_steps_and_a_curated_finding(
    temp_db_dsn: str, migrated_conn: psycopg.Connection[Any], fake_embedder: Any, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bioagents.db import connect

    def conn_factory() -> Any:
        return connect(dsn=temp_db_dsn)

    deps = cli.Deps(settings=Settings(postgres_password="not-a-real-password"), cache_dir=tmp_path / "c",
                    work_dir=tmp_path / "w")
    args = argparse.Namespace(log_file=None, json=False, no_curate=False)
    seen: dict[str, str] = {}

    def call(step_logger: Any) -> _Report:
        seen["run_id"] = step_logger.run_id
        step_logger.log("tool", "fake_tool", {"q": "APOE"}, output={"ok": True}, duration_ms=2)
        finding = Finding(
            hgnc_id=APOE, kind="variant", evidence_tier="database",
            statement=f'ClinVar classification: "{LABEL}"', payload={"classification": LABEL},
            source_agent="agent-7", run_id=step_logger.run_id,
            provenance=Provenance(source="clinvar", tool_version="1", parameters={},
                                  timestamp="2026-11-07T00:00:00+00:00"),
        )
        return _Report(status="ok", findings=[finding])

    result, code = cli._run_recorded(args, deps, "variant", {"query": "APOE e4"}, conn_factory, fake_embedder,
                                     call)
    out = capsys.readouterr().out
    assert code == 0
    assert "curation (agent 4): 1 accepted, 0 rejected" in out
    run_id = seen["run_id"]

    run = migrated_conn.execute(
        "SELECT agent, status, finished_at, config, input, output FROM runs WHERE id = %s::uuid", (run_id,)
    ).fetchone()
    assert run is not None, "the CLI left no runs row"
    assert run["agent"] == "variant"
    assert run["status"] == "ok"
    assert run["finished_at"] is not None
    assert run["config"] == {"entry": "cli"}
    assert run["output"]["curation"]["accepted"] == 1

    steps = migrated_conn.execute(
        "SELECT step_index, kind, name FROM run_steps WHERE run_id = %s::uuid ORDER BY step_index", (run_id,)
    ).fetchall()
    assert [(s["kind"], s["name"]) for s in steps] == [("tool", "fake_tool"), ("guard", "curate")]
    assert [s["step_index"] for s in steps] == [0, 1]

    rows = migrated_conn.execute(
        "SELECT hgnc_id, kind, evidence_tier, statement, run_id::text AS run_id FROM dossier_findings "
        "WHERE run_id = %s::uuid", (run_id,)
    ).fetchall()
    assert rows == [{"hgnc_id": APOE, "kind": "variant", "evidence_tier": "database",
                     "statement": f'ClinVar classification: "{LABEL}"', "run_id": run_id}]


@pytest.mark.db
@needs_postgres
def test_the_kind_check_constraint_equals_finding_kind(migrated_conn: psycopg.Connection[Any]) -> None:
    row = migrated_conn.execute(
        "SELECT pg_get_constraintdef(oid) AS def FROM pg_constraint "
        "WHERE conname = 'dossier_findings_kind_check' AND conrelid = 'dossier_findings'::regclass"
    ).fetchone()
    assert row is not None, "dossier_findings has no kind CHECK constraint"
    kinds = _kinds_in(row["def"])
    assert len(kinds) == len(set(kinds)), row["def"]
    assert sorted(kinds) == sorted(get_args(FindingKind)), row["def"]


def test_the_newest_migration_defining_the_kind_check_equals_finding_kind() -> None:
    """No-database twin: the last migration that (re)adds the constraint lists exactly `FindingKind`."""
    pattern = re.compile(
        r"ADD\s+CONSTRAINT\s+dossier_findings_kind_check\s+CHECK\s*\((.*?)\)\s*\)\s*;", re.IGNORECASE | re.DOTALL
    )
    newest: tuple[str, str] | None = None
    for path in sorted(MIGRATIONS.glob("*.sql")):
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            newest = (path.name, match.group(1))
    assert newest is not None, "no migration adds dossier_findings_kind_check"
    name, body = newest
    kinds = _kinds_in(body)
    assert len(kinds) == len(set(kinds)), name
    assert sorted(kinds) == sorted(get_args(FindingKind)), name
