"""Adversarial tests for agent 17's five registry tools (contract 19.1, piece 9.1).

Arguments are checked before any body runs (spied), status is serialised first, provenance and the
computational_prediction tier are on every result, one step is logged per call, outputs fit the budget,
the strict-tool budget fits, and descriptions pass the wording sweep. No network, no LLM.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

import pytest
from statsmodels.stats.power import TTestIndPower

from bioagents.design import power as power_mod
from bioagents.design import tools as tools_mod
from bioagents.design.controls import CURATION_NOTE
from bioagents.design.tools import MAX_OUTPUT_CHARS, TOOL_VERSION, make_design_tools
from bioagents.steplog import MemorySink, StepLogger
from bioagents.structure.verdict import OVERCLAIM_RE
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER, strict_budget
from tests.tools.strict_helpers import assert_strict_within_budget

FIXED_NOW = datetime(2026, 11, 7, 12, 0, tzinfo=UTC)
TIER = "computational_prediction"
NAMES = ["effect_size_convert", "power_sample_size", "rnaseq_power_approx", "plate_layout", "controls_checklist"]
BANNED_RE = re.compile(r"\b(prov(e|es|ed|en|ing)|proof|validated|established|optimal\w*)\b", re.IGNORECASE)

POWER_OK = {"test": "t_two_sample", "effect_size": 0.5, "n_biological": None, "alpha": 0.05, "power": 0.8,
            "ratio": 1.0, "alternative": "two-sided", "n_technical": 1, "k_groups": 2}
EFFECT_OK = {"method": "means_sds", "values": [10.0, 8.0, 2.0, 2.0], "assumed": False,
             "source_chunk_id": "chunk-42", "quote": "uptake 10.0 (SD 2.0) versus 8.0 (SD 2.0)",
             "assumed_value": None}
RNASEQ_OK = {"mean_count": 100.0, "dispersion": 0.1, "fold_change": 2.0, "alpha": 0.05, "power": 0.8}
PLATE_OK = {"conditions": ["vehicle", "drug", "positive"], "replicates": 4, "plate_format": 96,
            "exclude_edges": True, "blocking": True, "seed": 5}
CONTROLS_OK = {"assay": "qpcr"}
GOOD = {"power_sample_size": POWER_OK, "effect_size_convert": EFFECT_OK, "rnaseq_power_approx": RNASEQ_OK,
        "plate_layout": PLATE_OK, "controls_checklist": CONTROLS_OK}


class Harness:
    def __init__(self) -> None:
        self.sinks: dict[str, MemorySink] = {}
        self.tools = make_design_tools(logger_factory=self._logger, now=lambda: FIXED_NOW)
        self.registry = ToolRegistry()
        for tool in self.tools:
            self.registry.register(tool)

    def _logger(self, run_id: str) -> StepLogger:
        sink = self.sinks.setdefault(run_id, MemorySink())
        return StepLogger(run_id, [sink])

    def records(self, run_id: str = "run-1") -> list:
        return self.sinks[run_id].records if run_id in self.sinks else []

    def call(self, name: str, args: dict[str, Any], run_id: str = "run-1"):
        return self.registry.execute(name, args, ToolContext(run_id=run_id))


@pytest.fixture
def h() -> Harness:
    return Harness()


def walk(value: Any):
    """Every (key, value) pair in a nested structure."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


# ----------------------------------------------------------------------------- registration


def test_the_five_tools_in_order(h):
    assert [t.name for t in h.tools] == NAMES


def test_strict_budget_fits_with_every_tool_strict(h):
    specs = h.registry.specs()
    assert_strict_within_budget(specs)
    assert all(spec.strict for spec in specs)
    assert strict_budget(specs).fits


def _descriptions(schema: Any):
    if isinstance(schema, dict):
        if isinstance(schema.get("description"), str):
            yield schema["description"]
        for value in schema.values():
            yield from _descriptions(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _descriptions(value)


def test_descriptions_pass_the_wording_sweep(h):
    for spec in h.registry.specs():
        texts = [spec.description, *_descriptions(spec.input_schema)]
        for text in texts:
            assert not OVERCLAIM_RE.search(text), (spec.name, text)
            assert not BANNED_RE.search(text), (spec.name, text)


def test_caveat_constants_pass_the_wording_sweep():
    from bioagents.design import controls, effect_size, plate, power, rnaseq_power

    texts = [tools_mod.DISCLAIMER, CURATION_NOTE, power.TECHNICAL_NOTE, power.SENSITIVITY_NOTE,
             effect_size.CITATION_NOTE, effect_size.INFLATION_NOTE, rnaseq_power.METHOD_LABEL,
             *rnaseq_power.NOTES, *power.N_MEANING.values(), *power.EFFECT_SIZE_METRIC.values()]
    for assay in controls.ASSAYS:
        dumped = controls.controls_checklist(assay).model_dump()
        texts.extend(v for _, v in walk(dumped) if isinstance(v, str))
    texts.extend(plate.plate_layout(["a", "b"], 2, seed=0).notes)
    for text in texts:
        assert not OVERCLAIM_RE.search(text), text
        assert not BANNED_RE.search(text), text


def test_wording_sweep_has_a_refused_twin():
    """Non-vacuity: the sweep would catch the words it is meant to catch."""
    for bad in ("this proves it", "an established effect", "validated design", "the optimal n", "proof"):
        assert BANNED_RE.search(bad) or OVERCLAIM_RE.search(bad)
    assert not BANNED_RE.search("a proposed design, not shown") and not OVERCLAIM_RE.search("a proposed design")


# ----------------------------------------------------------------------------- validation before the body


BAD_CALLS = [
    ("power_sample_size", {**POWER_OK, "n_biological": 20}),                      # zero Nones
    ("power_sample_size", {**POWER_OK, "alpha": None}),                           # two Nones
    ("power_sample_size", {**POWER_OK, "effect_size": -0.5}),
    ("power_sample_size", {**POWER_OK, "effect_size": 0.0}),
    ("power_sample_size", {**POWER_OK, "effect_size": float("nan")}),
    ("power_sample_size", {**POWER_OK, "effect_size": float("inf")}),
    ("power_sample_size", {**POWER_OK, "effect_size": "0.5"}),
    ("power_sample_size", {**POWER_OK, "alpha": 0.0, "n_biological": 20, "effect_size": None}),
    ("power_sample_size", {**POWER_OK, "alpha": 0.3}),
    ("power_sample_size", {**POWER_OK, "power": 0.3}),
    ("power_sample_size", {**POWER_OK, "power": 0.999}),
    ("power_sample_size", {**POWER_OK, "test": "t_paired", "ratio": 2.0}),
    ("power_sample_size", {**POWER_OK, "k_groups": 3}),
    ("power_sample_size", {**POWER_OK, "test": "anova_oneway", "alternative": "larger"}),
    ("power_sample_size", {**POWER_OK, "n_technical": 0}),
    ("power_sample_size", {**POWER_OK, "extra": 1}),
    ("power_sample_size", {k: v for k, v in POWER_OK.items() if k != "n_technical"}),
    ("power_sample_size", {**POWER_OK, "effect_size": None, "n_biological": True}),
    ("effect_size_convert", {**EFFECT_OK, "method": "cohens_f"}),
    ("effect_size_convert", {**EFFECT_OK, "values": [10.0, 8.0, 2.0]}),
    ("effect_size_convert", {**EFFECT_OK, "values": [10.0, 8.0, 2.0, 2.0, 5.5, 6.0]}),
    ("effect_size_convert", {**EFFECT_OK, "values": [10.0, float("nan"), 2.0, 2.0]}),
    ("effect_size_convert", {**EFFECT_OK, "assumed": True}),                     # assumed with a source
    ("effect_size_convert", {**EFFECT_OK, "quote": None}),
    ("effect_size_convert", {**EFFECT_OK, "source_chunk_id": None}),
    ("effect_size_convert", {**EFFECT_OK, "quote": " ".join(["w"] * 41)}),
    ("effect_size_convert", {**EFFECT_OK, "assumed": True, "source_chunk_id": None, "quote": None,
                             "assumed_value": 0.3}),
    ("effect_size_convert", {**EFFECT_OK, "assumed_value": 0.0}),
    ("effect_size_convert", {**EFFECT_OK, "method": "t_paired", "values": [2.0, 10.5]}),
    ("rnaseq_power_approx", {**RNASEQ_OK, "fold_change": 1.0}),
    ("rnaseq_power_approx", {**RNASEQ_OK, "mean_count": 1.0}),
    ("rnaseq_power_approx", {**RNASEQ_OK, "dispersion": 3.0}),
    ("rnaseq_power_approx", {**RNASEQ_OK, "fold_change": 25.0}),
    ("rnaseq_power_approx", {**RNASEQ_OK, "alpha": 0.0}),
    ("rnaseq_power_approx", {k: v for k, v in RNASEQ_OK.items() if k != "power"}),
    ("plate_layout", {**PLATE_OK, "conditions": ["a", "A"]}),
    ("plate_layout", {**PLATE_OK, "conditions": []}),
    ("plate_layout", {**PLATE_OK, "conditions": ["a;b"]}),
    ("plate_layout", {**PLATE_OK, "plate_format": 100}),
    ("plate_layout", {**PLATE_OK, "seed": -1}),
    ("plate_layout", {**PLATE_OK, "replicates": 0}),
    ("plate_layout", {k: v for k, v in PLATE_OK.items() if k != "blocking"}),
    ("controls_checklist", {"assay": "western_blot"}),
    ("controls_checklist", {"assay": "QPCR"}),
    ("controls_checklist", {}),
]
BODIES = {"power_sample_size": "solve_request", "effect_size_convert": "_effect_body",
          "rnaseq_power_approx": "rnaseq_sample_size", "plate_layout": "plate_layout",
          "controls_checklist": "controls_checklist"}


@pytest.mark.parametrize("name, args", BAD_CALLS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(BAD_CALLS)])
def test_bad_arguments_are_rejected_before_the_body_runs(monkeypatch, h, name, args):
    calls: list[Any] = []

    def spy(*a, **kw):
        calls.append((a, kw))
        raise AssertionError("the body must not run")

    monkeypatch.setattr(tools_mod, BODIES[name], spy)
    result = h.call(name, args)
    assert result.ok is False and result.error_kind == "invalid_arguments", result.content
    assert calls == []
    assert h.records() == []


@pytest.mark.parametrize("conditions", [["a", "A"], ["a;b"]])
def test_plate_condition_rules_are_argument_validation_not_a_body_exception(h, conditions):
    """Unspied: duplicate or ill-formed condition labels must come back as invalid_arguments (rule 4), not as an
    exception raised from inside the tool body after a step has been opened."""
    result = h.call("plate_layout", {**PLATE_OK, "conditions": conditions})
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", (result.error_kind, result.content)
    assert h.records() == []


@pytest.mark.parametrize("name", NAMES)
def test_the_spy_does_run_on_good_arguments(monkeypatch, h, name):
    """Non-vacuity for the test above: with good arguments the spied body is reached."""
    calls: list[Any] = []

    def spy(*a, **kw):
        calls.append(1)
        raise RuntimeError("spy reached")

    monkeypatch.setattr(tools_mod, BODIES[name], spy)
    h.call(name, GOOD[name])
    assert calls == [1]


# ----------------------------------------------------------------------------- shape of every result


@pytest.mark.parametrize("name", NAMES)
def test_status_first_tier_and_provenance(h, name):
    result = h.call(name, GOOD[name])
    assert result.ok, result.content
    data = result.data
    assert list(data)[0] == "status"
    assert result.content.startswith('{"status":')
    assert data["status"] == "ok"
    assert data["evidence_tier"] == TIER
    prov = data["provenance"]
    assert prov["tool_version"] == TOOL_VERSION
    assert prov["timestamp"] == FIXED_NOW.isoformat()
    assert prov["evidence_tier"] == TIER
    assert prov["source"]
    assert prov["parameters"] == GOOD[name]
    for key, value in walk(data):
        if key == "evidence_tier":
            assert value == TIER


@pytest.mark.parametrize("name", NAMES)
def test_one_step_logged_per_call(h, name):
    h.call(name, GOOD[name])
    records = h.records()
    assert len(records) == 1
    record = records[0]
    assert record.run_id == "run-1"
    assert record.kind == "tool"
    assert record.name
    assert record.duration_ms >= 0
    assert record.output is not None
    assert record.error is None
    assert set(record.inputs) == set(GOOD[name])
    h.call(name, GOOD[name])
    assert len(h.records()) == 2


def test_steps_are_logged_against_each_runs_own_id(h):
    h.call("controls_checklist", CONTROLS_OK, run_id="run-a")
    h.call("controls_checklist", CONTROLS_OK, run_id="run-b")
    assert [r.run_id for r in h.records("run-a")] == ["run-a"]
    assert [r.run_id for r in h.records("run-b")] == ["run-b"]


@pytest.mark.parametrize("name", NAMES)
def test_output_within_budget(h, name):
    result = h.call(name, GOOD[name])
    assert len(result.content) <= MAX_OUTPUT_CHARS
    assert not result.content.endswith(TRUNCATION_MARKER)
    json.loads(result.content)


def test_largest_plate_fits_the_budget_and_still_parses(h):
    args = {"conditions": [f"condition_{i:02d}" for i in range(24)], "replicates": 16, "plate_format": 384,
            "exclude_edges": False, "blocking": False, "seed": 1}
    result = h.call("plate_layout", args)
    assert result.ok
    assert len(result.content) <= MAX_CONTENT_CHARS
    data = json.loads(result.content)
    assert data["status"] == "ok" and data["evidence_tier"] == TIER and "provenance" in data
    if "wells_by_condition_truncated" not in data:
        assert all(len(w) == 16 for w in data["wells_by_condition"].values())


def test_tools_work_without_a_logger_factory():
    registry = ToolRegistry()
    for tool in make_design_tools():
        registry.register(tool)
    result = registry.execute("controls_checklist", CONTROLS_OK, ToolContext(run_id="r"))
    assert result.ok and result.data["status"] == "ok"


# ----------------------------------------------------------------------------- per-tool content


def test_power_tool_known_answer(h):
    data = h.call("power_sample_size", POWER_OK).data
    assert data["n_biological"] == 64
    assert data["solved_for"] == "n_biological"
    assert len(data["sensitivity"]) == 4
    assert data["achieved_power"] >= 0.8
    assert "64" in data["message"]


def test_power_tool_n_technical_is_budget_only(h):
    one = h.call("power_sample_size", POWER_OK).data
    six = h.call("power_sample_size", {**POWER_OK, "n_technical": 6}).data
    assert one["n_biological"] == six["n_biological"]
    assert one["achieved_power"] == six["achieved_power"]
    assert six["measurements_total"] == 6 * one["measurements_total"]


def test_power_tool_failed_solve_returns_error_and_no_number(monkeypatch, h):
    monkeypatch.setattr(TTestIndPower, "solve_power", lambda self, **kw: float("nan"))
    monkeypatch.setattr(power_mod, "brentq", lambda *a, **kw: float("nan"))
    result = h.call("power_sample_size", POWER_OK)
    assert result.ok  # the tool answered; the calculation did not
    data = result.data
    assert data["status"] == "error"
    assert not re.search(r"\d", data["message"]), data["message"]
    outside_provenance = {k: v for k, v in data.items() if k != "provenance"}
    for key in ("n_biological", "achieved_power", "sensitivity", "effect_size", "n_biological_unrounded"):
        assert key not in outside_provenance
    assert data["evidence_tier"] == TIER
    # the failure is still one logged step, carrying the error
    records = h.records()
    assert len(records) == 1 and records[0].error


def test_power_tool_failed_solve_with_raising_solvers(monkeypatch, h):
    def boom(*a, **kw):
        raise RuntimeError("diverged at 63.7656 after 50 iterations")

    monkeypatch.setattr(TTestIndPower, "solve_power", boom)
    monkeypatch.setattr(power_mod, "brentq", lambda *a, **kw: (_ for _ in ()).throw(ValueError("no root 1.5")))
    data = h.call("power_sample_size", POWER_OK).data
    assert data["status"] == "error"
    assert not re.search(r"\d", data["message"]), data["message"]


def test_effect_tool_cited_needs_citation_check(h):
    data = h.call("effect_size_convert", EFFECT_OK).data
    assert data["status"] == "ok"
    assert data["effect_size_to_use"] == pytest.approx(1.0)
    assert data["chosen"] == "published"
    assert data["needs_citation_check"] is True
    assert data["source"]["source_chunk_id"] == "chunk-42"


def test_effect_tool_takes_the_smaller_assumed_value(h):
    data = h.call("effect_size_convert", {**EFFECT_OK, "assumed_value": 0.4}).data
    assert data["chosen"] == "assumed" and data["effect_size_to_use"] == 0.4
    assert data["needs_citation_check"] is True
    assert "smaller" in data["reason"]


def test_effect_tool_assumed_needs_no_citation_check(h):
    args = {**EFFECT_OK, "method": "reported_d", "values": [-0.3], "assumed": True,
            "source_chunk_id": None, "quote": None}
    data = h.call("effect_size_convert", args).data
    assert data["chosen"] == "assumed" and data["needs_citation_check"] is False
    assert data["conversion"]["signed_value"] == pytest.approx(-0.3)
    assert data["effect_size_to_use"] == pytest.approx(0.3)


def test_effect_tool_h_with_assumed(h):
    args = {**EFFECT_OK, "method": "proportions", "values": [0.5, 0.3], "assumed_value": 0.2}
    data = h.call("effect_size_convert", args).data
    assert data["kind"] == "cohens_h" and data["chosen"] == "assumed"


@pytest.mark.parametrize("method, values", [("odds_ratio", [1.0]), ("proportions", [0.4, 0.4]),
                                            ("means_sds", [5.0, 5.0, 1.0, 1.0]), ("means_sds", [5.0, 4.0, 0.0, 1.0])])
def test_effect_tool_zero_effect_is_refused(h, method, values):
    data = h.call("effect_size_convert", {**EFFECT_OK, "method": method, "values": values}).data
    assert data["status"] == "refused"
    assert "effect_size_to_use" not in data


def test_rnaseq_tool_labels_the_method(h):
    data = h.call("rnaseq_power_approx", RNASEQ_OK).data
    assert data["status"] == "ok"
    assert "approximation, not a simulation" in data["method"]
    assert data["n_per_group"] == 4


def test_plate_tool_refuses_a_design_that_does_not_fit(h):
    data = h.call("plate_layout", {**PLATE_OK, "conditions": [f"c{i}" for i in range(7)], "replicates": 9}).data
    assert data["status"] == "refused"
    assert "grid" not in data and "wells_by_condition" not in data


def test_plate_tool_is_reproducible(h):
    a = h.call("plate_layout", PLATE_OK).data
    b = h.call("plate_layout", PLATE_OK).data
    assert a["grid"] == b["grid"] and a["wells_by_condition"] == b["wells_by_condition"]


def test_controls_tool_carries_the_curation_note(h):
    data = h.call("controls_checklist", {"assay": "elisa"}).data
    assert CURATION_NOTE in data["notes"]
    assert data["curation"] == CURATION_NOTE
    assert data["assay"] == "elisa"
