"""The record models: what a profile stores, what it derives, and that it round-trips exactly.

These are the numbers every optimisation claim will be quoted from, so each derived value is checked
against a figure computed in the test, every ratio is checked with an all-zero denominator, and the
JSON round trip is asserted to be lossless rather than merely parseable.
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from bioagents.bench import DBRecord, HTTPRecord, LLMCallRecord, PhaseTiming, RunProfile

from tests.bench.conftest import FIXED_START

# The fields a RunProfile actually stores. Everything else on the class is a derived @property, so a
# dump must not contain it: a stored summary could disagree with the calls it summarises.
STORED_FIELDS = {
    "agent",
    "label",
    "started_at",
    "wall_ms",
    "llm_calls",
    "http",
    "db",
    "phases",
    "steps",
}
DERIVED_NAMES = (
    "total_cost_usd",
    "total_input_tokens",
    "total_output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_hit_ratio",
    "llm_wall_ms",
    "http_wall_ms",
    "db_wall_ms",
    "http_by_host",
    "http_cache_hit_ratio",
)


def full_profile() -> RunProfile:
    """A profile with one of everything, used by the round-trip and summary tests."""
    return RunProfile(
        agent="report",
        label="cached-prefix",
        started_at=FIXED_START,
        wall_ms=12_345.75,
        llm_calls=[
            LLMCallRecord(
                model="claude-haiku-5-5",
                input_tokens=1_000,
                output_tokens=200,
                cache_read_tokens=5_000,
                cache_write_tokens=400,
                duration_ms=1_250.5,
                stop_reason="tool_use",
                cost_usd=0.000_3,
            ),
            LLMCallRecord(
                model="claude-sonnet-5-5",
                input_tokens=50,
                output_tokens=25,
                duration_ms=900.25,
                stop_reason="end_turn",
                cost_usd=0.000_35,
            ),
        ],
        http=[
            HTTPRecord(host="rest.ensembl.org", method="GET", status=200, duration_ms=120.5),
            HTTPRecord(host="rest.ensembl.org", method="GET", status=200, duration_ms=0.25, cache_hit=True),
            HTTPRecord(host="reactome.org", method="POST", status=None, duration_ms=30_000.0),
        ],
        db=[
            DBRecord(operation="vector_search", duration_ms=45.5),
            DBRecord(operation="step_log_insert", duration_ms=5.0),
        ],
        phases=[
            PhaseTiming(name="plan", wall_ms=500.0, count=1),
            PhaseTiming(name="retrieval", wall_ms=750.25, count=3),
        ],
        steps=2,
    )


# -- serialisation -------------------------------------------------------------------------------


def test_a_profile_round_trips_through_json_without_losing_anything() -> None:
    profile = full_profile()
    assert RunProfile.from_json(profile.to_json()) == profile


def test_a_profile_round_trips_through_a_plain_dict_as_well() -> None:
    profile = full_profile()
    assert RunProfile.from_dict(profile.to_dict()) == profile


def test_a_round_tripped_profile_reports_the_same_summary_numbers() -> None:
    profile = full_profile()
    assert RunProfile.from_json(profile.to_json()).metrics() == profile.metrics()


def test_a_dump_holds_only_stored_fields_and_no_derived_summary() -> None:
    data = full_profile().to_dict()
    assert set(data) == STORED_FIELDS
    for name in DERIVED_NAMES:
        assert name not in data


def test_to_json_is_sorted_and_indented_so_two_profiles_diff_cleanly() -> None:
    text = full_profile().to_json()
    parsed = json.loads(text)
    assert list(parsed) == sorted(parsed)
    assert "\n  " in text


def test_to_json_can_be_asked_for_one_compact_line() -> None:
    text = full_profile().to_json(indent=None)
    assert "\n" not in text
    assert RunProfile.from_json(text) == full_profile()


def test_an_empty_profile_round_trips_and_reports_zeroes() -> None:
    profile = RunProfile(agent="targets")
    assert RunProfile.from_json(profile.to_json()) == profile
    assert profile.label == ""
    assert profile.steps == 0
    assert profile.llm_wall_ms == 0.0
    assert profile.http_wall_ms == 0.0
    assert profile.db_wall_ms == 0.0
    assert profile.http_by_host == {}
    # No model call was made, so nothing was spent -- that is a known 0.0, not an unknown.
    assert profile.total_cost_usd == 0.0


# -- derived model usage -------------------------------------------------------------------------


def test_token_totals_add_up_over_every_model_call() -> None:
    profile = full_profile()
    assert profile.total_input_tokens == 1_050
    assert profile.total_output_tokens == 225
    assert profile.cache_read_tokens == 5_000
    assert profile.cache_write_tokens == 400
    assert profile.llm_wall_ms == pytest.approx(1_250.5 + 900.25)


def test_total_cost_usd_adds_up_the_individual_call_costs() -> None:
    assert full_profile().total_cost_usd == pytest.approx(0.000_3 + 0.000_35)


def test_total_cost_usd_is_none_when_any_single_call_has_no_price() -> None:
    profile = RunProfile(
        agent="report",
        llm_calls=[
            LLMCallRecord(model="claude-haiku-5-5", input_tokens=10, cost_usd=0.5),
            LLMCallRecord(model="claude-model-with-no-price", input_tokens=10, cost_usd=None),
        ],
    )
    # One unknown makes the whole run unknown: a half-measured run is not evidence of a saving.
    assert profile.total_cost_usd is None
    assert profile.metrics()["total_cost_usd"] is None


def test_cache_hit_ratio_is_the_share_of_prompt_tokens_served_from_cache() -> None:
    profile = RunProfile(
        agent="report",
        llm_calls=[LLMCallRecord(model="claude-haiku-5-5", input_tokens=250, cache_read_tokens=750)],
    )
    assert profile.cache_hit_ratio == pytest.approx(750 / 1000)


def test_cache_hit_ratio_is_zero_when_no_prompt_tokens_were_counted_at_all() -> None:
    # The all-zero denominator: a ratio of 0/0 must be 0.0, not a ZeroDivisionError or a nan.
    profile = RunProfile(agent="report", llm_calls=[LLMCallRecord(model="claude-haiku-5-5")])
    assert profile.cache_hit_ratio == 0.0
    assert RunProfile(agent="report").cache_hit_ratio == 0.0


def test_cache_hit_ratio_is_one_when_every_prompt_token_came_from_cache() -> None:
    profile = RunProfile(
        agent="report",
        llm_calls=[LLMCallRecord(model="claude-haiku-5-5", cache_read_tokens=9_000)],
    )
    assert profile.cache_hit_ratio == 1.0


def test_enormous_token_counts_still_give_a_finite_cost_and_a_bounded_ratio() -> None:
    profile = RunProfile(
        agent="report",
        llm_calls=[
            LLMCallRecord(
                model="claude-haiku-5-5",
                input_tokens=10**12,
                output_tokens=10**12,
                cache_read_tokens=10**12,
                cost_usd=1.5e8,
            )
        ],
    )
    total = profile.total_cost_usd
    assert total is not None
    assert total == pytest.approx(1.5e8)
    assert 0.0 <= profile.cache_hit_ratio <= 1.0


# -- derived HTTP and database ---------------------------------------------------------------------


def test_http_by_host_counts_requests_and_sums_their_milliseconds() -> None:
    assert full_profile().http_by_host == {
        "rest.ensembl.org": (2, pytest.approx(120.75)),
        "reactome.org": (1, pytest.approx(30_000.0)),
    }


def test_http_cache_hit_ratio_is_the_share_of_requests_a_cache_answered() -> None:
    assert full_profile().http_cache_hit_ratio == pytest.approx(1 / 3)


def test_http_cache_hit_ratio_is_zero_when_there_were_no_requests() -> None:
    # Another all-zero denominator: no requests means no hits, not a crash.
    assert RunProfile(agent="targets").http_cache_hit_ratio == 0.0


def test_wall_times_sum_each_kind_of_recorded_work_separately() -> None:
    profile = full_profile()
    assert profile.http_wall_ms == pytest.approx(120.5 + 0.25 + 30_000.0)
    assert profile.db_wall_ms == pytest.approx(45.5 + 5.0)


# -- metrics() -------------------------------------------------------------------------------------


def test_metrics_reports_every_comparable_scalar_and_no_breakdown() -> None:
    metrics = full_profile().metrics()
    assert set(metrics) == {
        "wall_ms",
        "steps",
        "llm_call_count",
        "llm_wall_ms",
        "total_input_tokens",
        "total_output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "cache_hit_ratio",
        "total_cost_usd",
        "http_request_count",
        "http_wall_ms",
        "http_cache_hit_ratio",
        "db_operation_count",
        "db_wall_ms",
    }
    assert "http_by_host" not in metrics
    for name, value in metrics.items():
        assert value is None or isinstance(value, (int, float)), name
        assert not isinstance(value, (dict, list, str)), name


def test_metrics_counts_match_the_recorded_lists() -> None:
    metrics = full_profile().metrics()
    assert metrics["llm_call_count"] == 2
    assert metrics["http_request_count"] == 3
    assert metrics["db_operation_count"] == 2
    assert metrics["steps"] == 2
    assert metrics["wall_ms"] == pytest.approx(12_345.75)


# -- validation ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_tokens": -1},
        {"output_tokens": -1},
        {"cache_read_tokens": -1},
        {"cache_write_tokens": -1},
        {"duration_ms": -0.5},
    ],
)
def test_a_negative_count_or_duration_is_refused_by_the_call_record(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        LLMCallRecord(model="claude-haiku-5-5", **kwargs)


def test_a_negative_wall_time_or_step_count_is_refused_by_the_profile() -> None:
    with pytest.raises(ValidationError):
        RunProfile(agent="targets", wall_ms=-1.0)
    with pytest.raises(ValidationError):
        RunProfile(agent="targets", steps=-1)


def test_a_phase_needs_a_name_and_a_non_negative_total() -> None:
    with pytest.raises(ValidationError):
        PhaseTiming(name="", wall_ms=1.0, count=1)
    with pytest.raises(ValidationError):
        PhaseTiming(name="retrieval", wall_ms=-1.0, count=1)


def test_an_unknown_field_is_refused_rather_than_quietly_kept() -> None:
    # extra="forbid" everywhere: a profile read back from an older or newer file fails loudly.
    with pytest.raises(ValidationError):
        RunProfile(agent="targets", total_cost_usd=0.0)
    with pytest.raises(ValidationError):
        HTTPRecord(host="rest.ensembl.org", method="GET", url="https://rest.ensembl.org/x?api_key=K")


def test_from_json_refuses_text_that_is_not_a_profile() -> None:
    with pytest.raises(ValidationError):
        RunProfile.from_json('{"label": "baseline"}')  # no agent
    with pytest.raises(json.JSONDecodeError):
        RunProfile.from_json("not json at all")
