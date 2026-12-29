"""compare() and the two formatters: safe division, honest unknowns, and no crash on an empty run.

The division rules are the point of these tests. A zero baseline is normal (a run that made no HTTP
request, a cache-hit ratio that started at 0.0), so `pct_change` must be None rather than infinity, a
nan or an exception -- a benchmark table that prints "+inf%" is a table nobody can act on.
"""
from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import Field

from bioagents.bench import (
    HTTPRecord,
    LLMCallRecord,
    PhaseTiming,
    RunProfile,
    compare,
    format_profile,
    format_table,
)

from tests.bench.conftest import FIXED_START, SECRET_HOST, SECRET_SUBSTRINGS


class ScriptedMetrics(RunProfile):
    """A RunProfile whose metric set is scripted.

    `compare` takes `RunProfile` objects, but a real profile's numeric fields are all `ge=0`, so a
    negative baseline and a one-sided metric cannot be produced from real recordings. Scripting
    `metrics()` is the only way to test the division rules against those values.
    """

    scripted: dict[str, float | int | None] = Field(default_factory=dict)

    def metrics(self) -> dict[str, float | int | None]:
        return dict(self.scripted)


def scripted(label: str, **metrics: float | int | None) -> ScriptedMetrics:
    return ScriptedMetrics(agent="report", label=label, started_at=FIXED_START, scripted=metrics)


def profile(label: str, **fields: Any) -> RunProfile:
    return RunProfile(agent="report", label=label, started_at=FIXED_START, **fields)


# -- compare ---------------------------------------------------------------------------------------


def test_compare_reports_before_after_delta_and_percentage_for_each_metric() -> None:
    before = profile("baseline", wall_ms=1_000.0, steps=4)
    after = profile("cached-prefix", wall_ms=750.0, steps=3)
    result = compare(before, after)

    assert result["wall_ms"] == {
        "before": pytest.approx(1_000.0),
        "after": pytest.approx(750.0),
        "delta": pytest.approx(-250.0),
        "pct_change": pytest.approx(-25.0),
    }
    assert result["steps"]["delta"] == -1
    assert result["steps"]["pct_change"] == pytest.approx(-25.0)


def test_compare_names_both_runs_so_a_table_says_what_was_compared() -> None:
    result = compare(profile("baseline"), profile("cached-prefix"))
    assert result["runs"] == {
        "before": {"agent": "report", "label": "baseline"},
        "after": {"agent": "report", "label": "cached-prefix"},
    }


def test_compare_covers_every_metric_of_a_real_profile() -> None:
    before = profile("baseline")
    assert set(compare(before, profile("after"))) == set(before.metrics()) | {"runs"}


def test_comparing_a_run_with_itself_gives_zero_deltas_everywhere() -> None:
    one = profile(
        "baseline",
        wall_ms=1_234.5,
        steps=3,
        llm_calls=[LLMCallRecord(model="claude-haiku-5-5", input_tokens=10, cost_usd=0.1)],
        http=[HTTPRecord(host="reactome.org", method="GET", status=200, duration_ms=5.0)],
    )
    result = compare(one, one)
    for name, entry in result.items():
        if name == "runs":
            continue
        assert entry["delta"] == 0, name
        assert entry["pct_change"] == 0.0 or entry["pct_change"] is None, name


def test_a_zero_baseline_gives_no_percentage_change_rather_than_infinity() -> None:
    before = profile("baseline")  # no HTTP requests at all
    after = profile(
        "after",
        http=[
            HTTPRecord(host="reactome.org", method="GET", status=200, duration_ms=5.0),
            HTTPRecord(host="reactome.org", method="GET", status=200, duration_ms=7.0),
        ],
    )
    entry = compare(before, after)["http_request_count"]
    assert entry["before"] == 0
    assert entry["after"] == 2
    assert entry["delta"] == 2  # the delta is still reported
    assert entry["pct_change"] is None  # never inf, never nan, never an exception


def test_a_zero_baseline_and_a_zero_after_is_also_no_percentage_change() -> None:
    entry = compare(scripted("baseline", db_wall_ms=0.0), scripted("after", db_wall_ms=0.0))["db_wall_ms"]
    assert entry["delta"] == 0.0
    assert entry["pct_change"] is None


@pytest.mark.parametrize(
    ("before_value", "after_value", "expected_pct"),
    [
        (-100.0, -50.0, 50.0),  # less negative is an increase
        (-100.0, -150.0, -50.0),  # more negative is a decrease
        (-100.0, 0.0, 100.0),
        (-10.0, 10.0, 200.0),
        (100.0, 50.0, -50.0),  # the ordinary positive baseline, for contrast
    ],
)
def test_a_negative_baseline_keeps_the_sign_of_the_change(
    before_value: float, after_value: float, expected_pct: float
) -> None:
    entry = compare(scripted("baseline", wall_ms=before_value), scripted("after", wall_ms=after_value))[
        "wall_ms"
    ]
    assert entry["delta"] == pytest.approx(after_value - before_value)
    assert entry["pct_change"] == pytest.approx(expected_pct)
    assert math.isfinite(entry["pct_change"])


def test_a_metric_present_on_only_one_side_has_no_delta_or_percentage() -> None:
    result = compare(scripted("baseline", only_before=5.0), scripted("after", only_after=9.0))

    assert result["only_before"] == {"before": 5.0, "after": None, "delta": None, "pct_change": None}
    assert result["only_after"] == {"before": None, "after": 9.0, "delta": None, "pct_change": None}
    # Before's metrics come first, then any the after run adds.
    assert [name for name in result if name != "runs"] == ["only_before", "only_after"]


def test_an_unknown_cost_propagates_as_none_through_delta_and_percentage() -> None:
    before = profile(
        "baseline", llm_calls=[LLMCallRecord(model="claude-haiku-5-5", input_tokens=10, cost_usd=0.4)]
    )
    after = profile(
        "after", llm_calls=[LLMCallRecord(model="claude-model-with-no-price", input_tokens=10)]
    )
    entry = compare(before, after)["total_cost_usd"]
    assert entry["before"] == pytest.approx(0.4)
    assert entry["after"] is None
    assert entry["delta"] is None  # not -0.4: an unmeasurable run is not a saving
    assert entry["pct_change"] is None


def test_comparing_two_empty_profiles_does_not_crash() -> None:
    result = compare(RunProfile(agent="targets"), RunProfile(agent="targets"))
    assert result["wall_ms"]["pct_change"] is None
    assert result["steps"]["delta"] == 0


# -- format_table ------------------------------------------------------------------------------


def test_format_table_renders_one_row_per_metric_and_skips_the_runs_entry() -> None:
    comparison = compare(profile("baseline", wall_ms=1_000.0), profile("cached", wall_ms=500.0))
    lines = format_table(comparison).splitlines()

    assert lines[0].startswith("metric")
    assert set(lines[1].replace(" ", "")) == {"-"}
    assert len(lines) == 2 + (len(comparison) - 1)  # heading, rule, one row per metric
    assert "runs" not in [line.split()[0] for line in lines[2:]]
    assert any(line.startswith("wall_ms") for line in lines[2:])


def test_format_table_uses_the_run_labels_as_column_headings() -> None:
    heading = format_table(compare(profile("baseline"), profile("cached-prefix"))).splitlines()[0]
    assert "baseline" in heading
    assert "cached-prefix" in heading


def test_format_table_falls_back_to_the_agent_name_when_a_run_has_no_label() -> None:
    heading = format_table(
        compare(RunProfile(agent="targets", label=""), RunProfile(agent="report", label=""))
    ).splitlines()[0]
    assert "targets" in heading
    assert "report" in heading


def test_format_table_falls_back_to_before_and_after_when_there_are_no_runs() -> None:
    heading = format_table(
        {"wall_ms": {"before": 1.0, "after": 2.0, "delta": 1.0, "pct_change": 100.0}}
    ).splitlines()[0]
    assert "before" in heading
    assert "after" in heading


def test_format_table_shows_n_a_for_a_zero_baseline_and_an_unknown_cost() -> None:
    comparison = {
        "http_request_count": {"before": 0, "after": 3, "delta": 3, "pct_change": None},
        "total_cost_usd": {"before": None, "after": None, "delta": None, "pct_change": None},
    }
    text = format_table(comparison)
    assert "inf" not in text
    assert "nan" not in text
    assert text.count("n/a") == 5  # one for the zero baseline, four for the unknown cost row


def test_format_table_signs_a_positive_delta_and_a_positive_percentage() -> None:
    text = format_table({"wall_ms": {"before": 100.0, "after": 150.0, "delta": 50.0, "pct_change": 50.0}})
    assert "+50.0" in text
    assert "+50.0%" in text


def test_format_table_does_not_crash_on_an_empty_comparison() -> None:
    lines = format_table({}).splitlines()
    assert lines[0].startswith("metric")
    assert len(lines) == 2  # heading and rule, no rows


def test_format_table_does_not_crash_on_a_comparison_of_nothing_but_runs() -> None:
    text = format_table({"runs": {"before": {"agent": "a", "label": ""}, "after": None}})
    assert len(text.splitlines()) == 2


def test_format_table_does_not_crash_when_every_value_is_none() -> None:
    names = list(RunProfile(agent="targets").metrics())
    comparison = {
        name: {"before": None, "after": None, "delta": None, "pct_change": None} for name in names
    }
    text = format_table(comparison)
    assert len(text.splitlines()) == 2 + len(names)
    assert "n/a" in text


def test_format_table_ignores_an_entry_that_is_not_a_mapping() -> None:
    text = format_table({"note": "written by hand", "wall_ms": {"before": 1.0, "after": 2.0}})
    assert "wall_ms" in text
    assert "written by hand" not in text


def test_format_table_renders_a_value_of_an_unexpected_type_without_crashing() -> None:
    text = format_table(
        {"wall_ms": {"before": "unknown", "after": None, "delta": None, "pct_change": None}}
    )
    assert "unknown" in text


# -- format_profile ------------------------------------------------------------------------------


def test_format_profile_does_not_crash_on_an_empty_profile() -> None:
    text = format_profile(RunProfile(agent="targets", started_at=FIXED_START))
    assert text.startswith("run: targets\n")
    assert "started: 2026-12-29T09:30:15.123456+00:00" in text
    assert "wall_ms" in text
    assert "phases" not in text  # nothing recorded, so no breakdown is printed
    assert "http by host" not in text


def test_format_profile_shows_the_label_next_to_the_agent() -> None:
    assert format_profile(profile("cached-prefix")).startswith("run: report [cached-prefix]")


def test_format_profile_shows_every_metric_with_its_phases_and_hosts() -> None:
    one = profile(
        "baseline",
        wall_ms=1_234.5,
        llm_calls=[
            LLMCallRecord(
                model="claude-haiku-5-5",
                input_tokens=250,
                output_tokens=100,
                cache_read_tokens=750,
                duration_ms=900.0,
                stop_reason="end_turn",
                cost_usd=0.0125,
            )
        ],
        http=[
            HTTPRecord(host="reactome.org", method="GET", status=200, duration_ms=12.5),
            HTTPRecord(host="rest.ensembl.org", method="GET", status=200, duration_ms=7.5),
        ],
        phases=[PhaseTiming(name="retrieval", wall_ms=333.25, count=2)],
    )
    text = format_profile(one)

    for name in one.metrics():
        assert name in text
    assert "1234.5" in text  # a millisecond metric to one decimal
    assert "0.750" in text  # the cache-hit ratio to three
    assert "0.0125" in text  # a cost to four
    assert "retrieval: 333.2 ms over 2" in text or "retrieval: 333.3 ms over 2" in text
    assert "reactome.org: 1 request(s), 12.5 ms" in text
    assert "rest.ensembl.org: 1 request(s), 7.5 ms" in text


def test_format_profile_shows_n_a_for_an_unknown_cost() -> None:
    one = profile("baseline", llm_calls=[LLMCallRecord(model="claude-model-with-no-price")])
    text = format_profile(one)
    assert "total_cost_usd" in text
    assert "n/a" in text
    assert "0.0000" not in text  # unknown must not be rendered as a price of zero


def test_format_profile_lists_hosts_in_a_stable_order() -> None:
    one = profile(
        "baseline",
        http=[
            HTTPRecord(host="z.example.org", method="GET", status=200),
            HTTPRecord(host="a.example.org", method="GET", status=200),
        ],
    )
    text = format_profile(one)
    assert text.index("a.example.org") < text.index("z.example.org")


# -- credentials in rendered output -----------------------------------------------------------


def test_no_credential_appears_in_either_rendered_form(secret_url_profile: RunProfile) -> None:
    rendered = (
        format_profile(secret_url_profile)
        + "\n"
        + format_table(compare(secret_url_profile, secret_url_profile))
    )
    assert SECRET_HOST in rendered  # the request really is in there
    for secret in SECRET_SUBSTRINGS:
        assert secret not in rendered, f"{secret!r} leaked into the rendered report"
