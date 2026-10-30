"""redact_default: secrets never survive, input is never mutated, output is always JSON-safe."""
from __future__ import annotations

import copy
import dataclasses
import json
import math
from enum import Enum

import pytest
from pydantic import BaseModel, ConfigDict, SecretBytes, SecretStr

from bioagents.config import Settings
from bioagents.steplog import redact_default

REDACTED = "[REDACTED]"
ANT_KEY = "sk-ant-api03-AbCdEf0123456789_xyz-QWERTY"
OPENAI_KEY = "sk-" + "A1b2C3d4E5" * 3  # 30 chars after the prefix


def _dumps(value: object) -> str:
    return json.dumps(value, allow_nan=False)


# ---------- secret keys ----------

SECRET_KEYS = [
    "api_key", "API_KEY", "apikey", "api-key", "ApiKey", "anthropic_api_key", "x-api-key",
    "token", "access_token", "Authorization", "client_secret", "password", "db_password",
    "credential", "credentials",
]


@pytest.mark.parametrize("key", SECRET_KEYS)
def test_secret_key_value_is_masked(key):
    assert redact_default({key: "hunter2"}) == {key: REDACTED}


@pytest.mark.parametrize("value", [12345, 1.5, True, None, ["a", "b"], {"nested": "x"}, b"raw"])
def test_secret_key_masked_whatever_the_value_type(value):
    assert redact_default({"password": value}) == {"password": REDACTED}


@pytest.mark.parametrize("key", ["query", "gene_id", "pmid", "text", "name"])
def test_ordinary_keys_are_untouched(key):
    assert redact_default({key: "APOE"}) == {key: "APOE"}


def test_secret_key_masked_deep_inside_lists_and_dicts():
    value = {"a": [{"b": {"api_key": "hunter2", "ok": 1}}]}
    assert redact_default(value) == {"a": [{"b": {"api_key": REDACTED, "ok": 1}}]}


# ---------- token usage counters stay readable ----------

COUNTERS = [
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "total_tokens", "max_tokens", "token_count",
]


@pytest.mark.parametrize("key", COUNTERS)
def test_int_counter_keys_are_kept(key):
    assert redact_default({key: 1234}) == {key: 1234}


def test_counters_kept_when_nested_in_usage_block():
    usage = {"usage": {k: i for i, k in enumerate(COUNTERS)}}
    assert redact_default(usage) == usage


@pytest.mark.parametrize("value", ["1234", 12.5, True, None, [1]])
def test_counter_key_with_non_int_value_is_masked(value):
    # Only plain ints are spared; a string under "input_tokens" could be a real token.
    assert redact_default({"input_tokens": value}) == {"input_tokens": REDACTED}


def test_other_token_keys_with_int_values_are_still_masked():
    assert redact_default({"refresh_token": 123456}) == {"refresh_token": REDACTED}


# ---------- secret-looking substrings ----------


def test_anthropic_key_in_string_is_replaced():
    out = redact_default(f"key is {ANT_KEY} ok")
    assert out == f"key is {REDACTED} ok"


def test_openai_style_key_in_string_is_replaced():
    assert redact_default(f"x {OPENAI_KEY} y") == f"x {REDACTED} y"


def test_sk_key_boundary_is_20_chars():
    assert redact_default("sk-" + "a" * 20) == REDACTED
    short = "sk-" + "a" * 19
    assert redact_default(short) == short


def test_bearer_token_replaced_but_rest_of_string_stays():
    out = redact_default("Authorization: Bearer abc.DEF-123_xyz== was rejected")
    assert "abc.DEF" not in out
    assert out.startswith("Authorization: ")
    assert out.endswith(" was rejected")
    assert REDACTED in out


def test_several_secrets_in_one_string_all_replaced():
    out = redact_default(f"a {ANT_KEY} b {OPENAI_KEY} c Bearer tok123 d")
    assert out == f"a {REDACTED} b {REDACTED} c {REDACTED} d"


def test_secret_in_list_element_and_value_of_ordinary_key():
    out = redact_default({"error": f"401 for {ANT_KEY}", "lines": [OPENAI_KEY, "fine"]})
    assert out == {"error": f"401 for {REDACTED}", "lines": [REDACTED, "fine"]}


def test_plain_text_is_unchanged():
    text = "APOE e4 carriers show higher amyloid burden (Smith 2021)."
    assert redact_default(text) == text


# ---------- truncation ----------


def test_string_of_exactly_10000_chars_is_not_truncated():
    s = "x" * 10_000
    assert redact_default(s) == s


def test_string_over_limit_is_truncated_with_marker():
    out = redact_default("a" * 10_000 + "TAIL" * 100)
    assert out.startswith("a" * 10_000)
    assert "TAIL" not in out
    assert "truncated" in out
    assert len(out) < 10_100


def test_huge_string_is_truncated():
    out = redact_default("z" * 5_000_000)
    assert len(out) < 10_100 and "truncated" in out


def test_secret_straddling_truncation_point_is_fully_masked():
    # Masking must happen before truncation, otherwise a cut-off secret prefix could survive.
    secret = "sk-ant-" + "Q" * 200
    text = "x" * 9_990 + secret + "y" * 500
    out = redact_default(text)
    assert "sk-ant" not in out
    assert "QQQQ" not in out
    assert REDACTED in out


def test_nested_long_string_is_truncated():
    out = redact_default({"a": ["b" * 20_000]})
    assert len(out["a"][0]) < 10_100


# ---------- structure handling ----------


def test_input_is_not_mutated_and_copy_is_returned():
    original = {"api_key": "hunter2", "nested": {"text": f"x {ANT_KEY}", "items": [1, {"token": "t"}]}}
    snapshot = copy.deepcopy(original)
    out = redact_default(original)
    assert original == snapshot
    assert out is not original
    assert out["nested"] is not original["nested"]
    assert out["nested"]["items"] is not original["nested"]["items"]


def test_cycle_in_dict_becomes_marker():
    d: dict = {"name": "loop"}
    d["self"] = d
    assert redact_default(d) == {"name": "loop", "self": "[CYCLE]"}


def test_cycle_in_list_becomes_marker():
    lst: list = [1]
    lst.append(lst)
    assert redact_default(lst) == [1, "[CYCLE]"]


def test_mutual_cycle_is_cut():
    a: dict = {}
    b: dict = {"a": a}
    a["b"] = b
    assert redact_default(a) == {"b": {"a": "[CYCLE]"}}


def test_shared_object_used_twice_is_not_a_cycle():
    shared = {"x": 1}
    assert redact_default({"p": shared, "q": shared, "r": [shared, shared]}) == {
        "p": {"x": 1}, "q": {"x": 1}, "r": [{"x": 1}, {"x": 1}],
    }


def test_excessive_depth_becomes_marker_without_error():
    root: dict = {}
    cur = root
    for _ in range(5_000):
        nxt: dict = {}
        cur["a"] = nxt
        cur = nxt
    out = redact_default(root)
    levels = 0
    node = out
    while isinstance(node, dict):
        levels += 1
        node = node["a"]
    assert node == "[MAX_DEPTH]"
    assert 50 <= levels <= 51
    _dumps(out)


def test_deeply_nested_lists_do_not_raise():
    value: list = []
    cur = value
    for _ in range(2_000):
        nxt: list = []
        cur.append(nxt)
        cur = nxt
    _dumps(redact_default(value))


def test_bytes_are_replaced_by_length_only():
    assert redact_default(b"abcde") == "<5 bytes>"
    assert redact_default(bytearray(b"ab")) == "<2 bytes>"
    assert redact_default({"blob": ANT_KEY.encode()}) == {"blob": f"<{len(ANT_KEY)} bytes>"}


def test_secretstr_and_secretbytes_are_masked():
    assert redact_default(SecretStr("hunter2")) == REDACTED
    assert redact_default(SecretBytes(b"hunter2")) == REDACTED
    assert redact_default({"note": [SecretStr("hunter2")]}) == {"note": [REDACTED]}


def test_nan_and_infinity_become_strings():
    out = redact_default({"a": float("nan"), "b": float("inf"), "c": -math.inf, "d": 1.5})
    assert out == {"a": "nan", "b": "inf", "c": "-inf", "d": 1.5}
    _dumps(out)


def test_plain_scalars_keep_their_type():
    out = redact_default([None, True, False, 0, -3, 2.5])
    assert out == [None, True, False, 0, -3, 2.5]
    assert out[1] is True and out[2] is False


def test_tuple_stays_tuple_and_set_becomes_list():
    assert redact_default((1, "a", (2,))) == (1, "a", (2,))
    assert redact_default({7}) == [7]
    out = redact_default({"s": {"b", "a", "c"}, "f": frozenset({1, 2})})
    assert isinstance(out["s"], list) and sorted(out["s"]) == ["a", "b", "c"]
    assert isinstance(out["f"], list) and sorted(out["f"]) == [1, 2]


def test_nul_characters_are_removed():
    assert redact_default("a\x00b") == "ab"
    assert redact_default({"k": ["\x00x\x00"]}) == {"k": ["x"]}


def test_lone_surrogate_does_not_survive_as_unencodable_text():
    # A lone surrogate cannot be encoded as UTF-8, so Postgres and the JSONL file could not store it.
    out = redact_default({"k": "bad \ud800 char"})
    json.dumps(out).encode("utf-8")
    out["k"].encode("utf-8")


def test_non_string_keys_become_strings():
    assert redact_default({1: "a", 2.5: "b"}) == {"1": "a", "2.5": "b"}


def test_enum_becomes_its_value():
    class Color(Enum):
        RED = "red"

    assert redact_default({"c": Color.RED}) == {"c": "red"}


def test_unknown_object_becomes_its_str_and_is_still_scrubbed():
    class Thing:
        def __str__(self) -> str:
            return f"Thing holding {ANT_KEY}"

    assert redact_default(Thing()) == f"Thing holding {REDACTED}"


def test_object_with_failing_str_does_not_raise():
    class Hostile:
        def __str__(self) -> str:
            raise RuntimeError("no str for you")

    out = redact_default({"x": Hostile()})
    assert isinstance(out["x"], str) and "Hostile" in out["x"]


def test_empty_containers_and_none():
    assert redact_default(None) is None
    assert redact_default({}) == {}
    assert redact_default([]) == []
    assert redact_default("") == ""


# ---------- pydantic models and dataclasses ----------


def test_pydantic_model_is_converted_and_secret_fields_masked():
    class Payload(BaseModel):
        query: str
        api_key: str
        input_tokens: int = 7

    out = redact_default(Payload(query="tau", api_key="hunter2"))
    assert out == {"query": "tau", "api_key": REDACTED, "input_tokens": 7}


def test_pydantic_model_extra_fields_are_masked_too():
    class Loose(BaseModel):
        model_config = ConfigDict(extra="allow")
        name: str

    out = redact_default(Loose(name="n", password="hunter2"))
    assert out == {"name": "n", "password": REDACTED}


def test_settings_object_leaks_no_secret():
    settings = Settings(
        anthropic_api_key=SecretStr("sk-ant-REALSECRET0123456789"),
        openai_api_key=SecretStr("sk-OPENAISECRET0123456789ABCDEF"),
        ncbi_api_key=SecretStr("ncbi-secret-value"),
        postgres_password=SecretStr("pg-secret-value"),
    )
    dumped = _dumps(redact_default(settings))
    for leaked in ("REALSECRET", "OPENAISECRET", "ncbi-secret-value", "pg-secret-value"):
        assert leaked not in dumped
    assert "claude-haiku-5-5" in dumped  # ordinary config stays readable


def test_dataclass_instance_is_converted_and_secret_fields_masked():
    @dataclasses.dataclass
    class Cfg:
        model: str
        secret: str

    assert redact_default(Cfg("m", "hunter2")) == {"model": "m", "secret": REDACTED}


def test_dataclass_inside_a_list():
    @dataclasses.dataclass
    class Cfg:
        authorization: str

    assert redact_default([Cfg("Bearer abc")]) == [{"authorization": REDACTED}]


# ---------- never raises, always JSON-safe ----------


def test_failing_mapping_at_top_level_is_unredactable_not_raw():
    class BadMapping(dict):
        def items(self):
            raise RuntimeError("boom")

    assert redact_default(BadMapping(secret_thing="hunter2")) == "[UNREDACTABLE]"


def test_failing_mapping_nested_only_loses_that_branch():
    class BadMapping(dict):
        def items(self):
            raise RuntimeError("boom")

    out = redact_default({"bad": BadMapping(a="hunter2"), "good": 1})
    assert out == {"bad": "[UNREDACTABLE]", "good": 1}


def test_failing_sequence_iteration_does_not_leak_or_raise():
    class BadList(list):
        def __iter__(self):
            raise RuntimeError("boom")

    assert redact_default({"x": BadList(["hunter2"])}) == {"x": "[UNREDACTABLE]"}


def test_mixed_nasty_structure_is_json_serialisable():
    d: dict = {"nan": float("nan"), "bytes": b"\x00\x01", "set": {1, 2}, "tuple": (1, 2), "nul": "a\x00",
               "obj": object(), "secret": SecretStr("s"), 5: "int key"}
    d["me"] = d
    out = redact_default(d)
    _dumps(out)
    assert out["me"] == "[CYCLE]"


def test_large_collection_is_handled():
    big = {f"k{i}": [i, str(i)] for i in range(20_000)}
    out = redact_default(big)
    assert len(out) == 20_000 and out["k19999"] == [19999, "19999"]


def test_redacting_twice_gives_same_result():
    value = {"api_key": "x", "t": f"a {ANT_KEY}", "n": [1, 2], "usage": {"input_tokens": 3}}
    once = redact_default(value)
    assert redact_default(once) == once
