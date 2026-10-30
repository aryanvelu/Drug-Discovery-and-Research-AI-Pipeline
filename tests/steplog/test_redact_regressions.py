"""Regression tests: secret-pattern left boundary and lone-surrogate handling in redact_default."""
from __future__ import annotations

import json

import pytest

from bioagents.steplog import JsonlSink, StepLogger
from bioagents.steplog.redact import REDACTED, redact_default

TOKEN = "sk-" + "aB3dE6gH9jK2mN5pQ8sT1vW4"  # 24 chars after the prefix

# ---------- sk- left boundary ----------


@pytest.mark.parametrize(
    "text",
    [
        "risk-assessment-for-neurodegeneration",
        "a risk-assessment-for-neurodegeneration study",
        "task-force-on-neurodegenerative-disease",
        "Task-force-on-neurodegenerative-disease-biomarkers",
        "disk-encryption-for-genomic-data-storage",
    ],
)
def test_ordinary_hyphenated_text_is_unchanged(text):
    assert redact_default(text) == text


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (f"{TOKEN}", REDACTED),
        (f" {TOKEN}", f" {REDACTED}"),
        (f"key={TOKEN}", f"key={REDACTED}"),
        (f'"{TOKEN}"', f'"{REDACTED}"'),
        (f"key:{TOKEN}", f"key:{REDACTED}"),
        (f"use {TOKEN} here", f"use {REDACTED} here"),
    ],
)
def test_real_secret_is_masked_after_non_alphanumeric_or_at_start(template, expected):
    assert redact_default(template) == expected


def test_anthropic_style_secret_is_masked():
    secret = "sk-ant-api03-abcDEF_123-ghiJKL"
    assert redact_default(secret) == REDACTED
    assert redact_default(f"x-api: {secret}") == f"x-api: {REDACTED}"
    assert secret not in redact_default({"note": f"key={secret}"})["note"]


def test_short_sk_prefix_after_boundary_is_still_not_a_secret():
    assert redact_default("sk-short") == "sk-short"


# ---------- lone surrogates ----------


def test_lone_surrogate_string_becomes_utf8_encodable():
    out = redact_default("bad \ud800 char")
    assert isinstance(out, str)
    out.encode("utf-8")
    assert out.startswith("bad ") and out.endswith(" char")


def test_lone_surrogate_in_nested_value_and_key_is_encodable():
    out = redact_default({"k\udc80ey": ["x\ud800y", {"inner": "\udfff"}]})
    json.dumps(out, ensure_ascii=False).encode("utf-8")


def test_lone_surrogate_step_survives_jsonl_write_through_the_logger(tmp_path):
    # Goes through StepLogger so the record is redacted before the sink sees it.
    path = tmp_path / "s.jsonl"
    logger = StepLogger("00000000-0000-4000-8000-000000000001", [JsonlSink(path)])
    logger.log("tool", "vector_search", {"q": "a\ud800b"}, output="bad \ud800 char", error="e\udc00")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["output"].startswith("bad ")
    assert row["inputs"]["q"].startswith("a")


def test_secret_glued_to_preceding_text_with_anthropic_prefix_is_still_masked():
    assert "QQQQ" not in redact_default("xxxx" + "sk-ant-" + "Q" * 40)


# ---------- passwords in connection strings and free text ----------


@pytest.mark.parametrize(
    "text, leaked",
    [
        ("postgresql://postgres:hunter2@127.0.0.1:5432/bioagents", "hunter2"),
        ("connect failed for postgresql://app:ab%2Fcd%3Aef%40x@db:5432/x", "ab%2Fcd"),
        ("DSN=postgres://user:p/a:ss@host/db and more text", "p/a:ss"),
        ("password=hunter2", "hunter2"),
        ("Password: hunter2 was rejected", "hunter2"),
        ("PGPASSWORD=hunter2 psql", "hunter2"),
        ("password  =  hunter2", "hunter2"),
    ],
)
def test_passwords_in_strings_are_masked(text, leaked):
    out = redact_default(text)
    assert leaked not in out
    assert REDACTED in out


def test_connection_string_keeps_user_and_host_for_debugging():
    out = redact_default("postgresql://postgres:hunter2@127.0.0.1:5432/bioagents")
    assert out == f"postgresql://postgres:{REDACTED}@127.0.0.1:5432/bioagents"


def test_password_masking_works_inside_nested_values():
    out = redact_default({"error": ["could not connect to postgresql://u:hunter2@h/db"]})
    assert "hunter2" not in str(out)


@pytest.mark.parametrize(
    "text",
    [
        "The password must be rotated every 90 days.",
        "Reset your password",
        "password: ",
        "password policy: strict",
        "postgresql://postgres@127.0.0.1:5432/bioagents",
        "https://example.org:8080/path",
        "contact user@example.org",
    ],
)
def test_ordinary_text_with_the_word_password_or_urls_is_untouched(text):
    assert redact_default(text) == text


def test_sk_boundary_behaviour_is_unchanged():
    assert redact_default("risk-assessment-for-neurodegeneration") == "risk-assessment-for-neurodegeneration"
    assert TOKEN not in redact_default(f"key {TOKEN}")
