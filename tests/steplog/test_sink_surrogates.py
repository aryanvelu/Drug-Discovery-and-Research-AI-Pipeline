"""Sinks must stay robust on their own: lone surrogates and NULs never lose or break a step."""
from __future__ import annotations

import json

from bioagents.steplog import JsonlSink, MemorySink, PostgresSink, StepLogger
from bioagents.steplog.redact import encodable_text, encodable_tree

BAD = "bad \ud800 char"
RUN_ID = "00000000-0000-4000-8000-000000000001"


def _assert_encodable(value) -> None:
    if isinstance(value, str):
        value.encode("utf-8")
        assert "\x00" not in value
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_encodable(k)
            _assert_encodable(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _assert_encodable(v)


def test_encodable_text_replaces_surrogates_and_drops_nul():
    assert encodable_text("a\ud800b\x00c") == "a?bc"
    assert encodable_text("plain β") == "plain β"


def test_encodable_tree_cleans_keys_values_and_does_not_mutate():
    original = {"k\ud800": ["v\ud800", {"n\x00": ("t\ud800", 1, None)}], 2: 3.5}
    cleaned = encodable_tree(original)
    _assert_encodable(cleaned)
    assert cleaned["k?"] == ["v?", {"n": ["t?", 1, None]}]
    assert cleaned[2] == 3.5
    assert "k\ud800" in original and original["k\ud800"][0] == "v\ud800"  # input untouched


def test_encodable_tree_is_bounded_on_very_deep_input():
    deep: list = []
    node = deep
    for _ in range(500):
        child: list = []
        node.append(child)
        node = child
    encodable_tree(deep)  # must not raise RecursionError


def test_jsonl_surrogate_in_output_error_inputs_key_and_name(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    rec = make_record(
        name="tool\ud800",
        inputs={"key\ud800": "val\ud800", "nested": {"k\ud800": ["x\ud800"]}},
        output={"text": BAD, "list": [BAD]},
        error="E: " + BAD,
        meta={"m\ud800": BAD},
    )
    JsonlSink(path).write(rec)
    raw = path.read_bytes()
    raw.decode("utf-8")  # valid UTF-8 on disk
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["name"] == "tool?"
    assert row["inputs"] == {"key?": "val?", "nested": {"k?": ["x?"]}}
    assert row["output"] == {"text": "bad ? char", "list": ["bad ? char"]}
    assert row["error"] == "E: bad ? char"
    assert row["meta"] == {"m?": "bad ? char"}


def test_jsonl_surrogate_does_not_affect_following_lines(tmp_path, make_record):
    path = tmp_path / "s.jsonl"
    sink = JsonlSink(path)
    sink.write(make_record(step_index=0, output=BAD))
    sink.write(make_record(step_index=1, output="fine"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["step_index"] for r in rows] == [0, 1]


def test_jsonl_surrogate_inside_a_non_json_value_str_fallback(tmp_path, make_record):
    class Odd:
        def __str__(self) -> str:
            return "odd\ud800"

    path = tmp_path / "s.jsonl"
    JsonlSink(path).write(make_record(output={"thing": Odd()}))
    assert json.loads(path.read_text(encoding="utf-8"))["output"] == {"thing": "odd?"}


def test_postgres_parameters_are_encodable_with_surrogates_and_nul(conn_factory, make_record):
    rec = make_record(
        name="tool\ud800",
        inputs={"key\ud800": "val\ud800"},
        output={"text": BAD + "\x00", "list": [BAD]},
        error="E: " + BAD,
        meta={"m\ud800": BAD},
    )
    PostgresSink(conn_factory).write(rec)
    _, params = conn_factory.connections[0].executed[0]
    assert params[3] == "tool?"
    assert params[6] == "E: bad ? char"
    for index in (4, 5, 8):
        jsonb = params[index]
        _assert_encodable(jsonb.obj)
        text = jsonb.dumps(jsonb.obj)
        text.encode("utf-8")
        assert "\\ud800" not in text.lower()  # an escaped lone surrogate would be rejected by jsonb
        assert "\\u0000" not in text
    assert params[4].obj == {"key?": "val?"}
    assert params[5].obj == {"text": "bad ? char", "list": ["bad ? char"]}
    assert params[8].obj == {"m?": "bad ? char"}


def test_postgres_none_output_and_error_stay_sql_null_with_cleaning(conn_factory, make_record):
    PostgresSink(conn_factory).write(make_record(output=None, error=None))
    _, params = conn_factory.connections[0].executed[0]
    assert params[5] is None and params[6] is None


def test_logger_surrogate_in_name_reaches_every_sink(tmp_path, conn_factory):
    mem = MemorySink()
    path = tmp_path / "s.jsonl"
    logger = StepLogger(RUN_ID, [mem, JsonlSink(path), PostgresSink(conn_factory)])
    logger.log("tool", "name\ud800", {"a": 1}, output="ok")
    with logger.timed("tool", "timed\ud800", {"a": 1}) as handle:
        handle.set_output("ok")
    assert [r.name for r in mem.records] == ["name?", "timed?"]
    assert [json.loads(line)["name"] for line in path.read_text(encoding="utf-8").splitlines()] == [
        "name?", "timed?"
    ]
    assert [p[3] for _, p in conn_factory.connections[0].executed] == ["name?", "timed?"]


def test_logger_does_not_secret_mask_the_name(tmp_path):
    mem = MemorySink()
    StepLogger(RUN_ID, [mem]).log("tool", "token_counter", {})
    assert mem.records[0].name == "token_counter"
