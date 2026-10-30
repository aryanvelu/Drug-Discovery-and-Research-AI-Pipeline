"""create_run / finish_run: stand-in connection for SQL shape, real Postgres for the @db tests."""
from __future__ import annotations

import copy
import uuid

import psycopg
import pytest
from psycopg.types.json import Jsonb

from bioagents.steplog import create_run, finish_run

ANT_KEY = "sk-ant-api03-SuperSecretValue0123456789"


# ---------- create_run (stand-in connection) ----------


def test_create_run_returns_a_uuid_string(fake_conn):
    run_id = create_run(fake_conn, "qa_agent", "claude-haiku-5-5", {}, {})
    assert isinstance(run_id, str)
    assert str(uuid.UUID(run_id)) == run_id


def test_create_run_ids_are_unique(fake_conn):
    assert len({create_run(fake_conn, "a", "m", {}, {}) for _ in range(20)}) == 20


def test_create_run_sql_is_parameterised_and_uses_returned_id(fake_conn):
    run_id = create_run(fake_conn, "qa_agent", "claude-haiku-5-5", {"max_steps": 12}, {"question": "Q"})
    (sql, params), = fake_conn.executed
    assert sql.lstrip().upper().startswith("INSERT INTO RUNS")
    assert sql.count("%s") == len(params)
    assert "qa_agent" not in sql and "claude-haiku-5-5" not in sql and "max_steps" not in sql
    assert params[0] == run_id and "qa_agent" in params and "claude-haiku-5-5" in params
    jsons = [p for p in params if isinstance(p, Jsonb)]
    assert [j.obj for j in jsons] == [{"max_steps": 12}, {"question": "Q"}]


def test_create_run_hostile_strings_stay_out_of_the_sql(fake_conn):
    nasty = "x'); DROP TABLE runs; --"
    create_run(fake_conn, nasty, nasty, {"k": nasty}, {"q": nasty})
    (sql, params), = fake_conn.executed
    assert nasty not in sql and "DROP" not in sql
    assert params.count(nasty) == 2


def test_create_run_redacts_config_and_input(fake_conn):
    config = {"api_key": "hunter2", "model": "m", "note": f"key {ANT_KEY}"}
    inp = {"question": "q", "password": "hunter2", "auth": "Bearer abc123token"}
    create_run(fake_conn, "a", "m", config, inp)
    _, params = fake_conn.executed[0]
    cfg, inpt = [p.obj for p in params if isinstance(p, Jsonb)]
    assert cfg == {"api_key": "[REDACTED]", "model": "m", "note": "key [REDACTED]"}
    assert inpt == {"question": "q", "password": "[REDACTED]", "auth": "[REDACTED]"}
    assert "hunter2" not in repr(params) and "SuperSecretValue" not in repr(params)


def test_create_run_does_not_mutate_its_arguments(fake_conn):
    config = {"api_key": "hunter2"}
    inp = {"password": "hunter2"}
    snap = copy.deepcopy((config, inp))
    create_run(fake_conn, "a", "m", config, inp)
    assert (config, inp) == snap


def test_create_run_commits_once_after_the_insert(fake_conn):
    create_run(fake_conn, "a", "m", {}, {})
    assert fake_conn.events == ["execute", "commit"]


def test_create_run_failure_rolls_back_and_reraises(fake_conn):
    fake_conn.execute_error = psycopg.OperationalError("db down")
    with pytest.raises(psycopg.OperationalError, match="db down"):
        create_run(fake_conn, "a", "m", {}, {})
    assert fake_conn.rollbacks == 1 and fake_conn.commits == 0


# ---------- finish_run (stand-in connection) ----------


@pytest.mark.parametrize("status", ["ok", "error", "max_steps", "refused"])
def test_finish_run_accepts_each_final_status(fake_conn, status):
    rid = str(uuid.uuid4())
    finish_run(fake_conn, rid, status, {"answer": "a"})
    (sql, params), = fake_conn.executed
    assert sql.lstrip().upper().startswith("UPDATE RUNS")
    assert "WHERE" in sql.upper() and "finished_at" in sql
    assert sql.count("%s") == len(params)
    assert status in params and rid in params
    assert fake_conn.events == ["execute", "commit"]


@pytest.mark.parametrize("status", ["running", "OK", "Ok", "", "done", "failed", "success", None, 1])
def test_finish_run_rejects_other_statuses_before_touching_the_db(fake_conn, status):
    with pytest.raises(ValueError):
        finish_run(fake_conn, str(uuid.uuid4()), status, {})  # type: ignore[arg-type]
    assert fake_conn.executed == [] and fake_conn.events == []


def test_finish_run_redacts_output(fake_conn):
    finish_run(fake_conn, str(uuid.uuid4()), "ok", {"answer": "a", "api_key": "hunter2", "e": f"x {ANT_KEY}"})
    _, params = fake_conn.executed[0]
    (out,) = [p.obj for p in params if isinstance(p, Jsonb)]
    assert out == {"answer": "a", "api_key": "[REDACTED]", "e": "x [REDACTED]"}


def test_finish_run_none_output_is_sql_null(fake_conn):
    finish_run(fake_conn, str(uuid.uuid4()), "error", None)
    _, params = fake_conn.executed[0]
    assert None in params and not any(isinstance(p, Jsonb) for p in params)


def test_finish_run_failure_rolls_back_and_reraises(fake_conn):
    fake_conn.execute_error = psycopg.OperationalError("db down")
    with pytest.raises(psycopg.OperationalError):
        finish_run(fake_conn, str(uuid.uuid4()), "ok", {})
    assert fake_conn.rollbacks == 1 and fake_conn.commits == 0


# ---------- real Postgres ----------


def _row(conn, run_id: str):
    return conn.execute("SELECT * FROM runs WHERE id = %s::uuid", (run_id,)).fetchone()


@pytest.mark.db
def test_db_create_run_inserts_a_running_row_with_redacted_json(db_conn, run_ids):
    run_id = create_run(db_conn, "qa_agent", "claude-haiku-5-5",
                        {"api_key": "hunter2", "max_steps": 12}, {"question": "Does APOE4 raise risk?"})
    run_ids.append(run_id)
    row = _row(db_conn, run_id)
    assert row["agent"] == "qa_agent" and row["model"] == "claude-haiku-5-5"
    assert row["status"] == "running"
    assert row["config"] == {"api_key": "[REDACTED]", "max_steps": 12}
    assert row["input"] == {"question": "Does APOE4 raise risk?"}
    assert row["output"] is None and row["finished_at"] is None
    assert row["started_at"] is not None


@pytest.mark.db
def test_db_create_run_is_committed_and_visible_to_other_connections(migrated_dsn, db_conn, run_ids):
    from bioagents.db import connect

    run_id = create_run(db_conn, "a", "m", {}, {})
    run_ids.append(run_id)
    other = connect(dsn=migrated_dsn)
    try:
        assert _row(other, run_id) is not None
    finally:
        other.close()


@pytest.mark.db
@pytest.mark.parametrize("status", ["ok", "error", "max_steps", "refused"])
def test_db_finish_run_sets_status_output_and_finished_at(db_conn, run_ids, status):
    run_id = create_run(db_conn, "a", "m", {}, {})
    run_ids.append(run_id)
    finish_run(db_conn, run_id, status, {"final_text": "done", "token": "hunter2"})
    row = _row(db_conn, run_id)
    assert row["status"] == status
    assert row["output"] == {"final_text": "done", "token": "[REDACTED]"}
    assert row["finished_at"] is not None and row["finished_at"] >= row["started_at"]


@pytest.mark.db
def test_db_finish_run_with_none_output_stores_sql_null(db_conn, run_ids):
    run_id = create_run(db_conn, "a", "m", {}, {})
    run_ids.append(run_id)
    finish_run(db_conn, run_id, "error", None)
    row = db_conn.execute("SELECT status, output IS NULL AS out_null FROM runs WHERE id = %s::uuid",
                          (run_id,)).fetchone()
    assert row == {"status": "error", "out_null": True}


@pytest.mark.db
def test_db_finish_run_invalid_status_leaves_row_unchanged(db_conn, run_ids):
    run_id = create_run(db_conn, "a", "m", {}, {})
    run_ids.append(run_id)
    with pytest.raises(ValueError):
        finish_run(db_conn, run_id, "running", {})  # type: ignore[arg-type]
    row = _row(db_conn, run_id)
    assert row["status"] == "running" and row["finished_at"] is None


@pytest.mark.db
def test_db_connection_usable_after_failed_finish_run(db_conn, run_ids):
    run_id = create_run(db_conn, "a", "m", {}, {})
    run_ids.append(run_id)
    with pytest.raises(psycopg.errors.InvalidTextRepresentation):
        finish_run(db_conn, "not-a-uuid", "ok", {})
    finish_run(db_conn, run_id, "ok", {})  # rollback in finish_run left the connection healthy
    assert _row(db_conn, run_id)["status"] == "ok"


@pytest.mark.db
def test_db_deleting_a_run_cascades_to_its_steps(migrated_dsn, db_conn, make_record):
    from bioagents.db import connect
    from bioagents.steplog import PostgresSink

    run_id = create_run(db_conn, "a", "m", {}, {})
    opened = []

    def factory():
        c = connect(dsn=migrated_dsn)
        opened.append(c)
        return c

    try:
        PostgresSink(factory).write(make_record(run_id=run_id))
        db_conn.execute("DELETE FROM runs WHERE id = %s::uuid", (run_id,))
        db_conn.commit()
        n = db_conn.execute("SELECT count(*) AS n FROM run_steps WHERE run_id = %s::uuid", (run_id,)).fetchone()
        assert n["n"] == 0
    finally:
        for c in opened:
            c.close()
        db_conn.execute("DELETE FROM runs WHERE id = %s::uuid", (run_id,))
        db_conn.commit()
