"""A run that times out or crashes stays readable by its own caller -- proved against real Postgres.

Review finding 6. The defect, in two halves:

* a timed-out `ask` run answered **504 with no run id**, because agents 1-4 create their own `runs` row
  inside the pipeline (contract 12.6) and this layer did not learn the id until the pipeline returned;
* a crashed `ask` run left that row **untagged** -- `config.api_caller` was merged in only after the
  pipeline finished -- and a row with no recorded caller is readable by nobody (the owner's fail-closed
  decision of 2026-12-29). The run was permanently a 404 at `GET /v1/runs/{id}`.

Together: the run existed, it had spent money, and nobody could ever look at it.

The fix is not to weaken the fail-closed rule. It is to record and tag the row **before the work
starts**, by watching the one thing the pipeline hands this layer early: the logger it re-points at the
row it just created (`AgentRunner._run_ask` and `runner._announcing_logger`). This file is the proof,
and it needs a database, because "readable by its own caller and nobody else" is a predicate in SQL
(`app._RUN_SQL` matches `config->>'api_caller'`). It therefore **skips locally and runs in CI**, on a
throw-away database per test (`temp_db_dsn` / `migrated_conn` from `tests/db/conftest.py`).

No model is called and no network is touched. The pipeline itself is replaced by a stand-in that does
the two things the real one does before its first model call -- create the run row, then re-point the
logger at it -- and then times out or raises. `tests/api/test_runner.py` pins that the real
`pipeline._logger_for_run` really does that re-pointing, so the stand-in cannot quietly drift from it.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from bioagents.api.runner import AgentRunner
from bioagents.config import Settings
from bioagents.db import connect
from bioagents.steplog import create_run
from tests.api.helpers import AUTH, CALLER, OTHER_AUTH, build_app

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

#: A syntactically valid UUID that is deliberately never inserted: the reference 404.
ABSENT_RUN_ID = "11111111-2222-3333-4444-555555555555"

#: Agent 1-4's route. The whole point of the finding is that this path, and only this path, creates its
#: run row inside the pipeline rather than in the runner.
ASK_PATH = "/v1/agents/ask/run"
ASK_BODY: dict[str, Any] = {"question": "What is known about TREM2 in Alzheimer disease?"}

CONTACT = "tests@example.org"


class _Stopped(RuntimeError):
    """What the crashing stand-in raises: an exception from inside the pipeline, after its row exists."""


@pytest.fixture
def conn_factory(temp_db_dsn: str, migrated_conn: psycopg.Connection) -> Callable[[], psycopg.Connection]:
    """Fresh connections onto the migrated throw-away database, as the app and the runner both use."""
    migrated_conn.commit()  # the schema is committed before any other connection looks for it
    return lambda: connect(dsn=temp_db_dsn)


def _runner(conn_factory: Callable[[], psycopg.Connection], behaviour: Callable[[], None]) -> AgentRunner:
    """A real `AgentRunner` whose agent 1-4 pipeline is a stand-in with the real one's early steps.

    `behaviour` is what happens *after* the row exists and the logger has been re-pointed: block, or
    raise. Everything else -- the capability gate, `_build_logger`, the announcing logger, the caller
    tag, the cost columns -- is the production code.
    """
    runner = AgentRunner(Settings(ncbi_email=CONTACT), conn_factory=conn_factory,
                         llm_factory=lambda _s: None, embedder_factory=lambda: None, curate=False)

    def stand_in(payload: Any, step_logger: Any, _ncbi: Any) -> Any:
        conn = conn_factory()
        try:
            run_id = create_run(conn, "ask", "fake-model", {"entry": "cli"}, {"question": "q"})
        finally:
            conn.close()
        step_logger.run_id = run_id  # exactly what `pipeline._logger_for_run` does, and when
        behaviour()
        raise AssertionError("the stand-in must never reach here")

    runner._ask_pipeline = stand_in  # type: ignore[method-assign]
    return runner


@pytest.fixture
def released() -> Iterator[threading.Event]:
    """A gate the test releases, so no held run is left parked when a test stops early."""
    gate = threading.Event()
    try:
        yield gate
    finally:
        gate.set()


# ------------------------------------------------------------------------------- shared assertions
#
# As functions, so the mutation harness at the bottom can run the very same checks under a broken fix
# and assert that they fail. Importing a `test_*` function would collect it twice.


def assert_the_owner_can_read_it_and_nobody_else_can(client: TestClient, run_id: str) -> None:
    """The two halves of the control: the caller that started the run reads it, another key does not."""
    mine = client.get(f"/v1/runs/{run_id}", headers=AUTH)
    assert mine.status_code == 200, (
        f"the run that was lost is still invisible to the caller that started it: {mine.text}"
    )
    assert mine.json()["result"]["run_id"] == run_id
    assert mine.json()["result"]["agent"] == "ask"

    theirs = client.get(f"/v1/runs/{run_id}", headers=OTHER_AUTH)
    absent = client.get(f"/v1/runs/{ABSENT_RUN_ID}", headers=OTHER_AUTH)
    assert theirs.status_code == 404, "another key could read this run"
    # Bytes, not parsed JSON: a body that differs by a word still tells a prober which ids exist.
    assert theirs.content == absent.content, (
        f"a run that is not yours must be byte-identical to an id that was never issued\n"
        f"  not-yours: {theirs.text}\n  unknown:   {absent.text}"
    )


def assert_the_row_carries_its_caller(conn: psycopg.Connection, run_id: str) -> None:
    """Read on a different connection from the one that wrote it, so the tag really was committed."""
    conn.rollback()
    row = conn.execute("SELECT config FROM runs WHERE id = %s::uuid", (run_id,)).fetchone()
    assert row is not None, "the run row vanished"
    assert dict(row["config"]).get("api_caller") == CALLER, dict(row["config"])


# ====================================================================== 1. a run that times out


def test_a_timed_out_run_is_named_in_the_504_and_readable_afterwards(
    conn_factory: Callable[[], psycopg.Connection], migrated_conn: psycopg.Connection,
    released: threading.Event,
) -> None:
    """The timeout half of finding 6, end to end over HTTP."""
    runner = _runner(conn_factory, lambda: released.wait(timeout=30))
    app = build_app(runner=runner, conn_factory=conn_factory, run_timeout_s=0.5)
    with TestClient(app) as client:
        response = client.post(ASK_PATH, json=ASK_BODY, headers=AUTH)
        assert response.status_code == 504, response.text
        detail = response.json()["detail"]

        # The id has to be *in the body*: a caller that cannot see it cannot go and look.
        run_id = _run_id_in(detail)
        assert f"/v1/runs/{run_id}" in detail, f"the 504 does not say where to look: {detail!r}"

        assert_the_row_carries_its_caller(migrated_conn, run_id)
        assert_the_owner_can_read_it_and_nobody_else_can(client, run_id)
    released.set()


def _run_id_in(detail: str) -> str:
    """The run id the 504's sentence names, asserting that it names exactly one."""
    import re

    found = re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", detail)
    assert found, f"the 504 names no run id at all, so the run is unfindable: {detail!r}"
    assert len(set(found)) == 1, f"the 504 names more than one run: {found}"
    return found[0]


# ========================================================================= 2. a run that raises


def test_a_crashed_run_is_readable_by_its_own_caller_afterwards(
    conn_factory: Callable[[], psycopg.Connection], migrated_conn: psycopg.Connection,
) -> None:
    """The crash half of finding 6: the row is tagged before the work, so the crash cannot untag it."""
    runner = _runner(conn_factory, lambda: (_ for _ in ()).throw(_Stopped("the run blew up")))
    app = build_app(runner=runner, conn_factory=conn_factory, run_timeout_s=30.0)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ASK_PATH, json=ASK_BODY, headers=AUTH)
        assert response.status_code == 500, response.text
        assert "the run blew up" not in response.text, "the 500 leaked the exception's message"

        run_id = _only_run_id(migrated_conn)
        assert_the_row_carries_its_caller(migrated_conn, run_id)
        assert_the_owner_can_read_it_and_nobody_else_can(client, run_id)


def _only_run_id(conn: psycopg.Connection) -> str:
    """The id of the single `runs` row in the throw-away database."""
    conn.rollback()
    rows = conn.execute("SELECT id::text AS id FROM runs").fetchall()
    assert len(rows) == 1, f"expected exactly one run row, found {len(rows)}"
    return str(rows[0]["id"])


# ============================================================ 3. the accepted twin: a run that works


def test_a_run_that_finishes_normally_is_also_readable_by_its_own_caller(
    conn_factory: Callable[[], psycopg.Connection], migrated_conn: psycopg.Connection,
) -> None:
    """Without this, tagging *every* row for the requesting caller would pass both tests above.

    What it pins: the tag is written on the ordinary path too, and the scoping still holds, so the
    fix did not turn "fail closed" into "tag whatever asks".
    """
    from bioagents.agents.pipeline import PipelineResult
    from bioagents.agents.citation import CitedAnswer

    captured: dict[str, str] = {}

    def finishing(payload: Any, step_logger: Any, _ncbi: Any) -> Any:
        conn = conn_factory()
        try:
            run_id = create_run(conn, "ask", "fake-model", {"entry": "cli"}, {"question": "q"})
        finally:
            conn.close()
        step_logger.run_id = run_id
        captured["run_id"] = run_id
        return PipelineResult(
            run_id=run_id, question="q", status="ok", coverage=None, curation=None,
            answer=CitedAnswer(run_id=run_id, question="q", status="answered"),
        )

    runner = AgentRunner(Settings(ncbi_email=CONTACT), conn_factory=conn_factory,
                         llm_factory=lambda _s: None, embedder_factory=lambda: None, curate=False)
    runner._ask_pipeline = finishing  # type: ignore[method-assign]
    app = build_app(runner=runner, conn_factory=conn_factory, run_timeout_s=30.0)
    with TestClient(app) as client:
        response = client.post(ASK_PATH, json=ASK_BODY, headers=AUTH)
        assert response.status_code == 200, response.text
        assert response.json()["run_id"] == captured["run_id"]
        assert_the_row_carries_its_caller(migrated_conn, captured["run_id"])
        assert_the_owner_can_read_it_and_nobody_else_can(client, captured["run_id"])


def test_a_run_started_by_the_cli_stays_invisible_to_every_api_key(
    conn_factory: Callable[[], psycopg.Connection], migrated_conn: psycopg.Connection,
) -> None:
    """The owner's 2026-12-29 fail-closed decision, re-pinned here because this fix touches tagging.

    The fix moves *when* the caller is recorded, not *whether* a row with no caller is readable. A run
    with no `api_caller` -- a CLI run, or a row from an older build -- belongs to nobody and must stay
    unreadable, which is the direction the project chose to fail in.
    """
    conn = conn_factory()
    try:
        run_id = create_run(conn, "ask", "fake-model", {"entry": "cli"}, {"question": "q"})
    finally:
        conn.close()
    app = build_app(runner=_runner(conn_factory, lambda: None), conn_factory=conn_factory)
    with TestClient(app) as client:
        for headers in (AUTH, OTHER_AUTH):
            response = client.get(f"/v1/runs/{run_id}", headers=headers)
            reference = client.get(f"/v1/runs/{ABSENT_RUN_ID}", headers=headers)
            assert response.status_code == 404, "an untagged run became readable"
            assert response.content == reference.content
    assert_untagged(migrated_conn, run_id)


def assert_untagged(conn: psycopg.Connection, run_id: str) -> None:
    conn.rollback()
    row = conn.execute("SELECT config FROM runs WHERE id = %s::uuid", (run_id,)).fetchone()
    assert row is not None
    assert "api_caller" not in dict(row["config"]), "nothing should have tagged a CLI run"


# ================================================================================= 4. the mutation
#
# A test for a control that cannot fail is worse than no test. This breaks the fix -- the logger is no
# longer watched, which is exactly the pre-fix behaviour -- and asserts the checks above fail.


def test_the_checks_fail_when_the_run_id_is_only_published_at_the_end(
    conn_factory: Callable[[], psycopg.Connection], released: threading.Event,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-fix behaviour, restored: `_build_logger` ignores `announce`, so nothing is tagged early."""
    from bioagents.api import runner as runner_module
    from bioagents.steplog import MemorySink, PostgresSink, StepLogger

    def unwatched(self: Any, run_id: str | None, *, to_postgres: bool | None = None,
                  announce: Any = None) -> tuple[Any, Any, Any]:
        memory = MemorySink()
        postgres = PostgresSink(self._conn_factory) if to_postgres else None
        sinks = [memory] + ([postgres] if postgres is not None else [])
        return StepLogger(run_id=run_id or ABSENT_RUN_ID, sinks=sinks), memory, postgres

    monkeypatch.setattr(runner_module.AgentRunner, "_build_logger", unwatched)
    runner = _runner(conn_factory, lambda: released.wait(timeout=30))
    app = build_app(runner=runner, conn_factory=conn_factory, run_timeout_s=0.5)
    with TestClient(app) as client:
        response = client.post(ASK_PATH, json=ASK_BODY, headers=AUTH)
        assert response.status_code == 504
        with pytest.raises(AssertionError):
            _run_id_in(response.json()["detail"])  # the 504 names nothing, as it used to
    released.set()
