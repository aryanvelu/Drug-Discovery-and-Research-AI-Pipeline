"""StepRecord model, utcnow, and the package's public names."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

import bioagents.steplog as steplog
from bioagents.steplog import StepRecord
from bioagents.steplog.record import utcnow


def test_defaults(make_record):
    rec = StepRecord(run_id="r", step_index=0, kind="llm", name="n", inputs={}, duration_ms=1,
                     started_at=datetime(2026, 1, 1, tzinfo=UTC))
    assert rec.output is None and rec.error is None and rec.meta == {}


def test_meta_default_is_not_shared_between_records():
    kw = dict(run_id="r", step_index=0, kind="llm", name="n", inputs={}, duration_ms=1,
              started_at=datetime(2026, 1, 1, tzinfo=UTC))
    a, b = StepRecord(**kw), StepRecord(**kw)
    a.meta["x"] = 1
    assert b.meta == {}


@pytest.mark.parametrize("kind", ["llm", "tool", "guard"])
def test_valid_kinds(make_record, kind):
    assert make_record(kind=kind).kind == kind


@pytest.mark.parametrize("kind", ["", "LLM", "retrieval", None])
def test_invalid_kind_rejected(make_record, kind):
    with pytest.raises(ValidationError):
        make_record(kind=kind)


def test_inputs_must_be_a_dict(make_record):
    with pytest.raises(ValidationError):
        make_record(inputs="not a dict")


def test_utcnow_is_timezone_aware_utc():
    now = utcnow()
    assert now.tzinfo is not None and now.utcoffset().total_seconds() == 0


def test_public_names_are_exported():
    expected = {"JsonlSink", "MemorySink", "PostgresSink", "StepLogger", "StepRecord", "StepSink",
                "create_run", "finish_run", "redact_default"}
    assert expected <= set(steplog.__all__)
    for name in expected:
        assert hasattr(steplog, name)
