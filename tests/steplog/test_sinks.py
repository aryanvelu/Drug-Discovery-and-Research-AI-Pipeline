"""MemorySink, JsonlSink and PostgresSink (stand-in connection for most tests, real Postgres for @db tests)."""
from __future__ import annotations

import json
import threading
from datetime import UTC, datetime

import psycopg
import pytest
from psycopg.types.json import Jsonb

from bioagents.steplog import JsonlSink, MemorySink, PostgresSink, StepLogger

# ---------- MemorySink ----------


def test_memory_sink_starts_empty_and_keeps_order(make_record):
    sink = MemorySink()
    assert sink.records == []
    recs = [make_record(step_index=i) for i in range(3)]
    for r in recs:
        sink.write(r)
    assert [r.step_index for r in sink.records] == [0, 1, 2]
    assert sink.records[0] is recs[0]


def test_all_sinks_have_a_write_method(tmp_path, conn_factory):
    for sink in (MemorySink(), JsonlSink(tmp_path / "x.jsonl"), PostgresSink(conn_factory)):
        assert callable(sink.write)


# ---------- JsonlSink ----------


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_jsonl_writes_one_parseable_line_per_record(tmp_path, make_record):
    path = tmp_path / "steps.jsonl"
    sink = JsonlSink(path)
    for i in range(3):
        sink.write(make_record(step_index=i, name=f"tool{i}"))
    lines = _lines(path)
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert [p["step_index"] for p in parsed] == [0, 1, 2]
    assert parsed[1]["name"] == "tool1"
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_jsonl_line_has_all_record_fields(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    JsonlSink(path).write(make_record(error="ValueError: x", meta={"stop_reason": "end_turn"}))
    row = json.loads(_lines(path)[0])
    assert set(row) == {"run_id", "step_index", "kind", "name", "inputs", "output", "error",
                        "duration_ms", "started_at", "meta"}
    assert row["inputs"] == {"query": "tau"} and row["output"] == {"n": 1}
    assert row["error"] == "ValueError: x" and row["duration_ms"] == 12
    assert datetime.fromisoformat(row["started_at"]) == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    assert row["meta"] == {"stop_reason": "end_turn"}


def test_jsonl_creates_missing_parent_directories(tmp_path, make_record):
    path = tmp_path / "a" / "b" / "c" / "steps.jsonl"
    JsonlSink(path).write(make_record())
    assert path.is_file()


def test_jsonl_appends_and_does_not_overwrite(tmp_path, make_record):
    path = tmp_path / "steps.jsonl"
    JsonlSink(path).write(make_record(step_index=0))
    JsonlSink(path).write(make_record(step_index=1))  # a second sink instance on the same file
    assert [json.loads(line)["step_index"] for line in _lines(path)] == [0, 1]


def test_jsonl_data_is_on_disk_right_after_each_write(tmp_path, make_record):
    path = tmp_path / "steps.jsonl"
    sink = JsonlSink(path)
    for i in range(3):
        sink.write(make_record(step_index=i))
        assert len(_lines(path)) == i + 1  # visible without closing or deleting the sink


def test_jsonl_newlines_inside_strings_stay_on_one_line(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    JsonlSink(path).write(make_record(output="line1\nline2\r\nline3", inputs={"q": "a\nb"}))
    lines = _lines(path)
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["output"] == "line1\nline2\r\nline3"


def test_jsonl_unicode_round_trips(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    JsonlSink(path).write(make_record(output="β-amyloid and tau – \U0001f9ec", inputs={"gène": "APOE ε4"}))
    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["output"] == "β-amyloid and tau – \U0001f9ec"
    assert row["inputs"] == {"gène": "APOE ε4"}


def test_jsonl_non_json_values_fall_back_to_str(tmp_path, make_record):
    class Odd:
        def __str__(self) -> str:
            return "odd-thing"

    path = tmp_path / "s.jsonl"
    JsonlSink(path).write(make_record(output={"thing": Odd()}))
    assert json.loads(_lines(path)[0])["output"] == {"thing": "odd-thing"}


def test_jsonl_lone_surrogate_does_not_lose_the_line(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    JsonlSink(path).write(make_record(output="bad \ud800 char"))
    lines = _lines(path)
    assert len(lines) == 1
    json.loads(lines[0])


def test_jsonl_large_record(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    big = {"rows": [{"i": i, "t": "x" * 100} for i in range(5_000)]}
    JsonlSink(path).write(make_record(output=big))
    assert json.loads(_lines(path)[0])["output"] == big


def test_jsonl_concurrent_writes_never_interleave(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    sink = JsonlSink(path)

    def work(t: int) -> None:
        for i in range(40):
            sink.write(make_record(step_index=t * 100 + i, output="y" * 500))

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    parsed = [json.loads(line) for line in _lines(path)]
    assert len(parsed) == 320
    assert len({p["step_index"] for p in parsed}) == 320


def test_jsonl_unwritable_path_raises(tmp_path, make_record):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        JsonlSink(blocker / "sub" / "s.jsonl").write(make_record())


# ---------- PostgresSink with a stand-in connection ----------


def test_postgres_sink_is_lazy_about_connecting(conn_factory):
    PostgresSink(conn_factory)
    assert conn_factory.connections == []


def test_postgres_sink_uses_one_connection_for_many_writes(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    for i in range(5):
        sink.write(make_record(step_index=i))
    assert len(conn_factory.connections) == 1
    assert len(conn_factory.connections[0].executed) == 5


def test_postgres_sink_commits_after_every_insert(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    sink.write(make_record(step_index=1))
    conn = conn_factory.connections[0]
    assert conn.commits == 2
    assert conn.events == ["execute", "commit", "execute", "commit"]


def test_postgres_sink_insert_is_parameterised(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    nasty = "x'); DROP TABLE run_steps; --"
    sink.write(make_record(name=nasty, error=nasty, inputs={"q": nasty}, output={"o": nasty}, meta={"m": nasty}))
    sql, params = conn_factory.connections[0].executed[0]
    assert sql.lstrip().upper().startswith("INSERT INTO RUN_STEPS")
    assert sql.count("%s") == len(params) == 10
    assert nasty not in sql and "DROP" not in sql
    assert "tau" not in sql and "vector_search" not in sql


def test_postgres_sink_parameter_order_and_json_wrapping(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    rec = make_record(step_index=3, kind="guard", name="cite_check", inputs={"ids": [1, 2]},
                      output={"ok": True}, error="E: x", duration_ms=250, meta={"k": "v"})
    sink.write(rec)
    sql, p = conn_factory.connections[0].executed[0]
    for column in ("run_id", "step_index", "kind", "name", "inputs", "output", "error",
                   "duration_ms", "meta", "started_at"):
        assert column in sql
    assert p[0] == rec.run_id and p[1] == 3 and p[2] == "guard" and p[3] == "cite_check"
    assert isinstance(p[4], Jsonb) and p[4].obj == {"ids": [1, 2]}
    assert isinstance(p[5], Jsonb) and p[5].obj == {"ok": True}
    assert p[6] == "E: x" and p[7] == 250
    assert isinstance(p[8], Jsonb) and p[8].obj == {"k": "v"}
    assert p[9] == rec.started_at


def test_postgres_sink_none_output_and_error_are_sql_null(conn_factory, make_record):
    PostgresSink(conn_factory).write(make_record(output=None, error=None))
    _, p = conn_factory.connections[0].executed[0]
    assert p[5] is None and p[6] is None


def test_postgres_sink_jsonb_can_serialise_stray_non_json_values(conn_factory, make_record):
    PostgresSink(conn_factory).write(make_record(output={"when": datetime(2026, 1, 1, tzinfo=UTC), "o": object}))
    _, p = conn_factory.connections[0].executed[0]
    assert json.loads(p[5].dumps(p[5].obj))["when"].startswith("2026-01-01")


def test_postgres_sink_execute_error_rolls_back_and_reraises(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    conn = conn_factory.connections[0]
    conn.execute_error = psycopg.OperationalError("db down")
    with pytest.raises(psycopg.OperationalError, match="db down"):
        sink.write(make_record(step_index=1))
    assert conn.rollbacks == 1
    assert conn.commits == 1  # the failed insert was not committed


def test_postgres_sink_commit_error_rolls_back_and_reraises(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    conn = conn_factory.connections[0]
    conn.commit_error = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        sink.write(make_record(step_index=1))
    assert conn.rollbacks == 1


def test_postgres_sink_recovers_after_an_error(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    conn_factory.connections[0].execute_error = psycopg.OperationalError("boom")
    with pytest.raises(psycopg.OperationalError):
        sink.write(make_record(step_index=1))
    conn_factory.connections[0].execute_error = None
    sink.write(make_record(step_index=2))  # works again, on whichever connection the sink now uses
    inserted = [c.executed for c in conn_factory.connections]
    assert sum(len(e) for e in inserted) == 2  # step 0 and step 2; the failed step 1 was never recorded
    assert conn_factory.connections[-1].executed[-1][1][1] == 2


def test_postgres_sink_reconnects_when_rollback_also_fails(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    first = conn_factory.connections[0]
    first.execute_error = psycopg.OperationalError("original failure")
    first.rollback_error = psycopg.OperationalError("rollback failed too")
    with pytest.raises(psycopg.OperationalError, match="original failure"):
        sink.write(make_record(step_index=1))  # the original error surfaces, not the rollback one
    sink.write(make_record(step_index=2))
    assert len(conn_factory.connections) == 2
    assert len(conn_factory.connections[1].executed) == 1


def test_postgres_sink_replaces_a_closed_connection(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    conn_factory.connections[0].closed = True
    sink.write(make_record(step_index=1))
    assert len(conn_factory.connections) == 2
    assert len(conn_factory.connections[1].executed) == 1


def test_postgres_sink_connection_factory_failure_propagates_then_retries(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    conn_factory.error = psycopg.OperationalError("cannot connect")
    with pytest.raises(psycopg.OperationalError, match="cannot connect"):
        sink.write(make_record())
    conn_factory.error = None
    sink.write(make_record())
    assert len(conn_factory.connections) == 1 and len(conn_factory.connections[0].executed) == 1


def test_logger_survives_postgres_sink_failure_and_other_sinks_still_get_records(conn_factory, tmp_path):
    conn_factory.error = psycopg.OperationalError("down")
    mem = MemorySink()
    path = tmp_path / "s.jsonl"
    logger = StepLogger("00000000-0000-4000-8000-000000000001", [PostgresSink(conn_factory), mem, JsonlSink(path)])
    logger.log("tool", "t", {"a": 1}, output="ok")
    assert len(mem.records) == 1 and len(_lines(path)) == 1


# ---------- PostgresSink against real Postgres ----------


@pytest.mark.db
def test_db_steps_round_trip_with_redaction(migrated_dsn, db_conn, run_ids, fake_clock):
    from bioagents.db import connect
    from bioagents.steplog import create_run

    run_id = create_run(db_conn, "test_agent", "test-model", {}, {})
    run_ids.append(run_id)
    opened: list = []

    def factory():
        c = connect(dsn=migrated_dsn)
        opened.append(c)
        return c

    try:
        logger = StepLogger(run_id, [PostgresSink(factory)], clock=fake_clock)
        logger.log("llm", "claude-haiku-5-5", {"messages": 2, "api_key": "sk-ant-SECRET1234567890"},
                   output={"text_len": 10, "stop_reason": "end_turn"}, duration_ms=321,
                   meta={"usage": {"input_tokens": 11, "output_tokens": 22}})
        try:
            with logger.timed("tool", "vector_search", {"query": "tau"}) as h:
                fake_clock.advance(0.5)
                h.set_output("a\x00b nan=" + str(float("nan")))
                raise ValueError("failed with Bearer abc123")
        except ValueError:
            pass
        logger.log("guard", "cite_check", {"ids": [1]})

        rows = db_conn.execute(
            "SELECT * FROM run_steps WHERE run_id = %s::uuid ORDER BY step_index", (run_id,)
        ).fetchall()
    finally:
        for c in opened:
            c.close()

    assert [r["step_index"] for r in rows] == [0, 1, 2]
    first, second, third = rows
    assert first["kind"] == "llm" and first["name"] == "claude-haiku-5-5" and first["duration_ms"] == 321
    assert first["inputs"] == {"messages": 2, "api_key": "[REDACTED]"}
    assert first["output"] == {"text_len": 10, "stop_reason": "end_turn"}
    assert first["error"] is None
    assert first["meta"] == {"usage": {"input_tokens": 11, "output_tokens": 22}}
    assert first["started_at"].tzinfo is not None

    assert second["duration_ms"] == 500
    assert second["error"] == "ValueError: failed with [REDACTED]"
    assert second["output"] == "ab nan=nan"

    assert third["kind"] == "guard" and third["output"] is None  # SQL NULL, not JSON null
    raw = db_conn.execute("SELECT output IS NULL AS is_null FROM run_steps WHERE run_id = %s::uuid "
                          "AND step_index = 2", (run_id,)).fetchone()
    assert raw["is_null"] is True


@pytest.mark.db
def test_db_unique_violation_rolls_back_and_sink_stays_usable(migrated_dsn, db_conn, run_ids, make_record):
    from bioagents.db import connect
    from bioagents.steplog import create_run

    run_id = create_run(db_conn, "test_agent", "m", {}, {})
    run_ids.append(run_id)
    opened: list = []

    def factory():
        c = connect(dsn=migrated_dsn)
        opened.append(c)
        return c

    sink = PostgresSink(factory)
    try:
        sink.write(make_record(run_id=run_id, step_index=0))
        with pytest.raises(psycopg.errors.UniqueViolation):
            sink.write(make_record(run_id=run_id, step_index=0))
        sink.write(make_record(run_id=run_id, step_index=1))
        count = db_conn.execute("SELECT count(*) AS n FROM run_steps WHERE run_id = %s::uuid", (run_id,)).fetchone()
    finally:
        for c in opened:
            c.close()
    assert count["n"] == 2


@pytest.mark.db
def test_db_unknown_run_id_violates_foreign_key_and_sink_recovers(migrated_dsn, db_conn, run_ids, make_record):
    from bioagents.db import connect
    from bioagents.steplog import create_run

    good = create_run(db_conn, "test_agent", "m", {}, {})
    run_ids.append(good)
    opened: list = []

    def factory():
        c = connect(dsn=migrated_dsn)
        opened.append(c)
        return c

    sink = PostgresSink(factory)
    try:
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            sink.write(make_record(run_id="ffffffff-ffff-4fff-8fff-ffffffffffff"))
        sink.write(make_record(run_id=good))
        count = db_conn.execute("SELECT count(*) AS n FROM run_steps WHERE run_id = %s::uuid", (good,)).fetchone()
    finally:
        for c in opened:
            c.close()
    assert count["n"] == 1


# ---------- PostgresSink.close ----------


def test_postgres_sink_close_closes_the_connection(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    conn = conn_factory.connections[0]
    sink.close()
    assert conn.closed is True


def test_postgres_sink_close_twice_and_before_any_write_is_safe(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.close()  # never connected
    sink.write(make_record(step_index=0))
    sink.close()
    sink.close()
    assert len(conn_factory.connections) == 1
    assert conn_factory.connections[0].events.count("close") == 1


def test_postgres_sink_reconnects_on_write_after_close(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))
    sink.close()
    sink.write(make_record(step_index=1))
    assert len(conn_factory.connections) == 2
    assert len(conn_factory.connections[1].executed) == 1


def test_postgres_sink_close_forgets_the_connection_even_if_close_fails(conn_factory, make_record):
    sink = PostgresSink(conn_factory)
    sink.write(make_record(step_index=0))

    def boom() -> None:
        raise RuntimeError("already gone")

    conn_factory.connections[0].close = boom
    sink.close()  # must not raise
    sink.write(make_record(step_index=1))
    assert len(conn_factory.connections) == 2
