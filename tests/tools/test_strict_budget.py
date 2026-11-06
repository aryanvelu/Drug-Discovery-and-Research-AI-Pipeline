"""Contract 15.13: tools are sent strict only within the API's strict-tool limits.

Pinned here:

* `schema_cost` counts the documented way: optional properties at every object level and every node using
  `anyOf` or a type array, with each `$ref` expanded once per USE (not once per definition), and it terminates
  on recursive models;
* `strict_budget(specs)` is pure and totals only the specs marked strict, against the margins 20 / 22 / 14;
* `ToolRegistry.specs()` keeps registration order, considers critical tools first, sends a tool that would
  overflow the margins non-strict, logs the non-strict names at INFO, warns when a critical tool does not fit,
  and changes nothing when everything fits;
* rule 4 is unchanged: a tool sent non-strict still has its arguments validated before its body runs;
* the real registries of agents 1, 2, 7, 8 and 9 (built with fake dependencies, through their real agent
  entry points) fit the budget with their submit/finish tool strict;
* agents 8 and 9 reject a call missing any field that 15.13 made required, and each such field's description
  states the default the model should send.

No network, no database, no real LLM: FakeLLMClient, FakeEmbedder, fake connection factories, MockTransport.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model

from bioagents.agents import singlecell_analyst as sa
from bioagents.agents import transcript_analyst as ta
from bioagents.config import Settings
from bioagents.llm.types import ToolSpec
from bioagents.retrieval.session import RetrievalSession
from bioagents.singlecell.tools import ResultLedger, SingleCellSupport, make_singlecell_tools
from bioagents.tools import Tool, ToolContext, ToolRegistry
from bioagents.tools.registry import (
    STRICT_MAX_OPTIONAL,
    STRICT_MAX_TOOLS,
    STRICT_MAX_UNION,
    schema_cost,
    strict_budget,
)
from bioagents.transcripts.tools import make_transcript_tools

REGISTRY_LOGGER = "bioagents.tools.registry"
CTX = ToolContext(run_id="strict-budget")


# ------------------------------------------------------------------------------ helpers


def model_with(name: str, *, optional: int = 0, union_required: int = 0) -> type[BaseModel]:
    """A closed argument model with `optional` defaulted int fields and `union_required` required `int | None`."""
    fields: dict[str, Any] = {f"opt{i}": (int, 0) for i in range(optional)}
    fields.update({f"uni{i}": (int | None, ...) for i in range(union_required)})
    return create_model(name, __config__=ConfigDict(extra="forbid"), **fields)


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Recorder:
    """A tool body that records every call, so a test can prove it never ran."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def __call__(self, args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        self.calls.append(args)
        return {"ok": True}


def tool(name: str, model: type[BaseModel] = Empty, *, critical: bool = False, fn: Any = None) -> Tool:
    return Tool(name=name, description=f"Tool {name}.", input_model=model, fn=fn or Recorder(), critical=critical)


def registry_of(*tools: Tool) -> ToolRegistry:
    registry = ToolRegistry()
    for item in tools:
        registry.register(item)
    return registry


def strict_map(specs: list[ToolSpec]) -> dict[str, bool]:
    return {spec.name: spec.strict for spec in specs}


def spec(name: str, schema: dict[str, Any], strict: bool = True) -> ToolSpec:
    return ToolSpec(name=name, description="d", input_schema=schema, strict=strict)


# ------------------------------------------------------------------------------ the margins


def test_the_margins_are_the_contract_ones():
    assert (STRICT_MAX_TOOLS, STRICT_MAX_OPTIONAL, STRICT_MAX_UNION) == (20, 22, 14)


# ------------------------------------------------------------------------------ schema_cost


class Inner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int
    y: int = 0  # one optional property inside the referenced model


class TwoUses(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: Inner
    b: Inner


class OptionalUse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: Inner
    b: Inner | None = None


class ListUse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Inner]


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int
    children: list[Node] = []


class Ping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pong: Pong | None = None


class Pong(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ping: Ping | None = None


class Holder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tree: Node
    other: Node


Node.model_rebuild()
Ping.model_rebuild()
Pong.model_rebuild()
Holder.model_rebuild()


def test_flat_model_counts_optional_and_union_parameters():
    model = create_model("Flat", __config__=ConfigDict(extra="forbid"), req=(int, ...), opt=(int, 0),
                         maybe=(int | None, None))
    # opt and maybe are optional; maybe is an anyOf node.
    assert schema_cost(model.model_json_schema()) == (2, 1)


def test_empty_and_all_required_models_cost_nothing():
    assert schema_cost(Empty.model_json_schema()) == (0, 0)
    assert schema_cost({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}) == (0, 0)


def test_a_type_array_counts_as_a_union():
    schema = {"type": "object", "properties": {"a": {"type": ["string", "null"]}}, "required": ["a"]}
    assert schema_cost(schema) == (0, 1)


def test_a_ref_is_counted_once_per_use_not_once_per_definition():
    schema = TwoUses.model_json_schema()
    assert "$defs" in schema  # Inner is a shared definition
    assert schema_cost(schema) == (2, 0)  # Inner.y counted for a AND for b


def test_a_ref_inside_an_optional_union_is_expanded_too():
    # top-level b is optional (1) and an anyOf (1); Inner.y via a (1) and via b's anyOf branch (1).
    assert schema_cost(OptionalUse.model_json_schema()) == (3, 1)


def test_a_ref_in_array_items_is_expanded():
    assert schema_cost(ListUse.model_json_schema()) == (1, 0)


def test_the_strict_rewritten_schema_costs_the_same_as_the_raw_one():
    registry = registry_of(tool("two_uses", TwoUses), tool("optional_use", OptionalUse))
    by_name = {s.name: s.input_schema for s in registry.specs()}
    assert schema_cost(by_name["two_uses"]) == schema_cost(TwoUses.model_json_schema())
    assert schema_cost(by_name["optional_use"]) == schema_cost(OptionalUse.model_json_schema())


def test_a_recursive_model_terminates_and_is_counted_once_along_each_path():
    assert schema_cost(Node.model_json_schema()) == (1, 0)  # Node.children, not expanded again below itself


def test_mutually_recursive_models_terminate():
    optional, union = schema_cost(Ping.model_json_schema())
    # Ping.pong (optional, anyOf) -> Pong.ping (optional, anyOf) -> back to Ping: stops.
    assert (optional, union) == (2, 2)


def test_a_recursive_model_used_twice_is_counted_per_use():
    assert schema_cost(Holder.model_json_schema()) == (2, 0)


def test_an_unknown_ref_and_odd_nodes_do_not_crash():
    schema = {"type": "object", "properties": {"a": {"$ref": "#/$defs/Missing"}, "b": "not a node"}}
    assert schema_cost(schema) == (2, 0)  # both properties optional; nothing to expand


# ------------------------------------------------------------------------------ strict_budget


def test_strict_budget_totals_only_the_strict_specs_and_is_pure():
    five = model_with("Five", optional=5, union_required=1).model_json_schema()
    specs = [spec("a", five), spec("b", five, strict=False), spec("c", five)]
    before = [s.model_copy(deep=True) for s in specs]
    budget = strict_budget(specs)
    assert specs == before  # nothing mutated
    assert (budget.strict_tools, budget.optional, budget.union) == (2, 10, 2)
    assert [(c.name, c.optional, c.union, c.strict) for c in budget.tools] == [
        ("a", 5, 1, True), ("b", 5, 1, False), ("c", 5, 1, True)]
    assert budget.non_strict == ["b"]
    assert budget.fits is True


@pytest.mark.parametrize(
    "specs, fits",
    [
        ([spec(f"t{i}", Empty.model_json_schema()) for i in range(20)], True),
        ([spec(f"t{i}", Empty.model_json_schema()) for i in range(21)], False),
        ([spec("o", model_with("O22", optional=22).model_json_schema())], True),
        ([spec("o", model_with("O23", optional=23).model_json_schema())], False),
        ([spec("u", model_with("U14", union_required=14).model_json_schema())], True),
        ([spec("u", model_with("U15", union_required=15).model_json_schema())], False),
        ([spec("o", model_with("O23b", optional=23).model_json_schema(), strict=False)], True),
        ([], True),
    ],
    ids=["20_tools", "21_tools", "22_optional", "23_optional", "14_union", "15_union", "over_but_not_strict",
         "empty"],
)
def test_fits_is_each_margin_inclusive(specs, fits):
    assert strict_budget(specs).fits is fits


# ------------------------------------------------------------------------------ specs()


def test_specs_are_unchanged_when_everything_fits(caplog):
    registry = registry_of(tool("alpha", model_with("A", optional=3)), tool("beta", Empty),
                           tool("gamma", model_with("G", union_required=2), critical=True))
    with caplog.at_level(logging.INFO, logger=REGISTRY_LOGGER):
        specs = registry.specs()
    assert [s.name for s in specs] == ["alpha", "beta", "gamma"]
    assert all(s.strict for s in specs)
    assert strict_budget(specs).fits
    assert not [r for r in caplog.records if r.name == REGISTRY_LOGGER and "non-strict" in r.getMessage()]


def test_too_many_tools_keeps_registration_order_and_the_critical_tool_strict(caplog):
    tools = [tool(f"t{i:02d}") for i in range(21)] + [tool("submit_report", critical=True)]
    registry = registry_of(*tools)
    with caplog.at_level(logging.INFO, logger=REGISTRY_LOGGER):
        specs = registry.specs()
    assert [s.name for s in specs] == [t.name for t in tools]  # registration order, critical not moved
    strict = strict_map(specs)
    assert strict["submit_report"] is True  # considered first despite being registered last
    assert [name for name, ok in strict.items() if not ok] == ["t19", "t20"]  # 1 critical + t00..t18 = 20
    assert strict_budget(specs).fits and strict_budget(specs).strict_tools == STRICT_MAX_TOOLS
    info = [r for r in caplog.records if r.name == REGISTRY_LOGGER and r.levelno == logging.INFO
            and "non-strict" in r.getMessage()]
    assert len(info) == 1 and "t19" in info[0].getMessage() and "t20" in info[0].getMessage()
    assert "submit_report" not in info[0].getMessage()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_optional_parameters_overflowing_the_margin_send_that_tool_non_strict():
    tools = [tool(name, model_with(name.upper(), optional=5)) for name in ("a", "b", "c", "d", "e")]
    tools.append(tool("small", model_with("Small", optional=2)))
    specs = registry_of(*tools).specs()
    strict = strict_map(specs)
    # a-d use 20 of 22; e (5 more) would overflow and goes non-strict; small (2) still fits.
    assert strict == {"a": True, "b": True, "c": True, "d": True, "e": False, "small": True}
    budget = strict_budget(specs)
    assert budget.fits and budget.optional == 22


def test_union_parameters_overflowing_the_margin_send_that_tool_non_strict():
    tools = [tool(f"u{i:02d}", model_with(f"U{i}", union_required=1)) for i in range(15)]
    specs = registry_of(*tools).specs()
    assert [s.name for s in specs if not s.strict] == ["u14"]
    assert strict_budget(specs).union == STRICT_MAX_UNION


def test_critical_tools_are_considered_first_so_they_win_the_budget():
    hog = tool("hog", model_with("Hog", optional=20))
    submit = tool("submit_answer", model_with("Submit", optional=5), critical=True)
    specs = registry_of(hog, submit).specs()
    assert [s.name for s in specs] == ["hog", "submit_answer"]
    assert strict_map(specs) == {"hog": False, "submit_answer": True}


def test_a_critical_tool_that_cannot_fit_is_warned_about_and_sent_non_strict(caplog):
    registry = registry_of(tool("ok_tool", Empty), tool("finish", model_with("Huge", optional=23), critical=True))
    with caplog.at_level(logging.INFO, logger=REGISTRY_LOGGER):
        specs = registry.specs()
    assert strict_map(specs) == {"ok_tool": True, "finish": False}
    warnings = [r for r in caplog.records if r.name == REGISTRY_LOGGER and r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "finish" in warnings[0].getMessage()
    assert strict_budget(specs).fits


def test_specs_does_not_change_the_registered_tools_or_later_specs():
    tools = [tool(f"t{i:02d}") for i in range(22)]
    registry = registry_of(*tools)
    first = registry.specs()
    second = registry.specs()
    assert first == second
    assert all(registry.get(t.name) is t for t in tools)


def test_a_non_strict_tool_still_rejects_bad_arguments_before_its_body_runs():
    body = Recorder()
    filler = [tool(f"f{i:02d}", model_with(f"F{i}", optional=11)) for i in range(2)]  # 22 optional used up
    late = tool("late", model_with("Late", optional=1, union_required=1), fn=body)
    registry = registry_of(*filler, late)
    assert strict_map(registry.specs())["late"] is False
    for bad in ({"uni0": "seven"}, {"uni0": 1, "opt0": 2.5}, {"uni0": 1, "extra": True}, {}):
        result = registry.execute("late", bad, CTX)
        assert result.ok is False and result.error_kind == "invalid_arguments", (bad, result.content)
    assert body.calls == []
    good = registry.execute("late", {"uni0": None}, CTX)
    assert good.ok is True and len(body.calls) == 1


# ------------------------------------------------------------------------------ the real agent registries


def _agent1_requests(tmp_path: Path) -> list[Any]:
    from tests.agents.test_ingestion import Run as IngestRun, done as ingest_done

    return IngestRun([ingest_done("nothing to do")]).requests


def _agent2_requests(tmp_path: Path) -> list[Any]:
    from tests.agents.test_literature_qa import Run as QARun, done as qa_done

    return QARun([qa_done()]).requests


def _agent7_requests(tmp_path: Path) -> list[Any]:
    from tests.agents.test_variant_interpreter import Run as VariantRun, done as variant_done

    return VariantRun([variant_done()]).requests


def _agent8_requests(tmp_path: Path) -> list[Any]:
    from tests.agents.test_transcript_analyst import Run as TranscriptRun, done as transcript_done

    return TranscriptRun(tmp_path, [transcript_done()]).fake.requests


def _agent9_requests(tmp_path: Path) -> list[Any]:
    from tests.agents.test_singlecell_analyst import Run as ScRun, done as sc_done

    return ScRun(tmp_path, [sc_done()]).fake.requests


@pytest.mark.parametrize(
    "requests_of, submit, at_least",
    [
        (_agent1_requests, "finish", 5),
        (_agent2_requests, "submit_answer", 5),
        (_agent7_requests, "submit_report", 7),
        (_agent8_requests, "submit_report", 10),
        (_agent9_requests, "submit_report", 10),
    ],
    ids=["agent1_ingestion", "agent2_literature_qa", "agent7_variants", "agent8_transcripts", "agent9_singlecell"],
)
def test_each_real_agent_registry_fits_with_its_submit_tool_strict(tmp_path, requests_of, submit, at_least):
    requests = requests_of(tmp_path)
    assert requests, "the agent made no LLM call"
    for request in requests:
        specs = list(request.tools)
        assert len(specs) >= at_least, [s.name for s in specs]
        budget = strict_budget(specs)
        assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.non_strict)
        assert strict_map(specs)[submit] is True, f"{submit} must be strict (critical)"


# ------------------------------------------------------------------------------ agents 8 and 9: required fields


HGNC = "HGNC:1111"
T1 = "ENST00000000001"
HANDLE = "sch_0123456789abcdef"
SC_DATASET = "11111111-2222-4333-8444-555555555555"

FULL_CALLS: dict[str, dict[str, Any]] = {
    # agent 8 tools
    "find_orfs": {"transcript_id": T1, "min_aa": 10, "start_codons": ["ATG"], "region": "all", "max_orfs": 50},
    "fold_rna_region": {"transcript_id": T1, "region": "utr5"},
    "mirna_seed_enrichment": {"transcript_id": T1, "max_rows": 25},
    "mirna_clip_interactions": {"hgnc_id": HGNC, "clip_min_experiments": 1, "max_rows": 50},
    "isoform_usage_gtex": {"hgnc_id": HGNC, "dataset_id": "gtex_v10", "max_isoforms": 30},
    # agent 9 tools
    "find_sc_datasets": {"tissue": "any", "disease": "any", "cell_type": "any", "max_results": 10},
    "load_sc_dataset": {"dataset_id": SC_DATASET, "genes": []},
    "sc_pseudobulk_de": {"handle_id": HANDLE, "cell_type": "microglial cell", "case_label": "dementia",
                         "control_label": "normal", "genes": []},
    "sc_composition": {"handle_ids": [HANDLE], "case_label": "dementia", "control_label": "normal"},
}
NEWLY_REQUIRED: list[tuple[str, str, str]] = [
    # (tool, field, the default the description must state)
    ("find_orfs", "min_aa", "use 10 by default"),
    ("find_orfs", "start_codons", 'use ["ATG"] by default'),
    ("find_orfs", "region", 'use "all" by default'),
    ("find_orfs", "max_orfs", "use 50 by default"),
    ("fold_rna_region", "region", 'use "utr5" by default'),
    ("mirna_seed_enrichment", "max_rows", "use 25 by default"),
    ("mirna_clip_interactions", "clip_min_experiments", "use 1 by default"),
    ("mirna_clip_interactions", "max_rows", "use 50 by default"),
    ("isoform_usage_gtex", "dataset_id", 'use "gtex_v10" by default'),
    ("isoform_usage_gtex", "max_isoforms", "use 30 by default"),
    ("find_sc_datasets", "max_results", "use 10 by default"),
    # Agent 9 live fixes: the filters are required, "any" meaning no filter on that field.
    ("find_sc_datasets", "tissue", '"any" = no tissue filter'),
    ("find_sc_datasets", "disease", '"any" = no disease filter'),
    ("find_sc_datasets", "cell_type", '"any" = no cell-type filter'),
    ("load_sc_dataset", "genes", "[] for none"),
    ("sc_pseudobulk_de", "control_label", 'use "normal" by default'),
    ("sc_pseudobulk_de", "genes", "[] reports every loaded gene"),
    ("sc_composition", "control_label", 'use "normal" by default'),
]


@pytest.fixture
def domain_tools(tmp_path) -> dict[str, Tool]:
    """The real agent-8 and agent-9 domain tools. Nothing here runs a body: every call below fails validation.
    The HTTP clients are never touched (None), so a body that did run would fail loudly, not reach a network."""
    transcript = make_transcript_tools(None, None, tmp_path / "bg", settings=Settings(), mirna_http=None)
    singlecell = make_singlecell_tools(SingleCellSupport(None, None, tmp_path / "sc", Settings()))
    return {t.name: t for t in [*transcript, *singlecell]}


@pytest.fixture
def submit_tools() -> dict[str, Tool]:
    agent8 = ta.make_submit_report_tool(RetrievalSession(), ta.ToolOutputs(), threading.Event(), [], None)
    agent9 = sa.make_submit_report_tool(RetrievalSession(), ResultLedger(), [], search_ran=lambda: True,
                                        conn_factory=None)
    return {"agent8": agent8, "agent9": agent9}


@pytest.mark.parametrize("name", sorted(FULL_CALLS))
def test_the_full_calls_are_valid(domain_tools, name):
    domain_tools[name].input_model.model_validate(FULL_CALLS[name], strict=True)


@pytest.mark.parametrize(("name", "field", "default_text"), NEWLY_REQUIRED,
                         ids=[f"{n}-{f}" for n, f, _ in NEWLY_REQUIRED])
def test_a_call_missing_a_newly_required_field_is_rejected_before_the_body(domain_tools, name, field, default_text):
    registry = registry_of(domain_tools[name])
    arguments = {k: v for k, v in FULL_CALLS[name].items() if k != field}
    result = registry.execute(name, arguments, CTX)
    assert result.ok is False and result.error_kind == "invalid_arguments", result.content
    assert f"{field}: Field required" in result.content
    # The field is required in the advertised schema too, and its description tells the model the default.
    (advertised,) = registry.specs()
    assert field in advertised.input_schema["required"]
    assert default_text in advertised.input_schema["properties"][field]["description"]


SUBMITS = [
    ("agent8", {"status": "not_found", "message": "", "results": [], "claims": []}, ("message", "results", "claims")),
    ("agent9", {"status": "not_found", "message": "", "claims": [], "cell_type_claims": []},
     ("message", "claims", "cell_type_claims")),
]


@pytest.mark.parametrize(
    ("agent", "full", "field"),
    [(agent, full, field) for agent, full, fields in SUBMITS for field in fields],
    ids=[f"{agent}-{field}" for agent, _, fields in SUBMITS for field in fields],
)
def test_a_submission_missing_a_newly_required_field_is_rejected(submit_tools, agent, full, field):
    submit = submit_tools[agent]
    submit.input_model.model_validate(full, strict=True)  # the complete submission is well formed
    registry = registry_of(submit)
    result = registry.execute("submit_report", {k: v for k, v in full.items() if k != field}, CTX)
    assert result.ok is False and result.error_kind == "invalid_arguments", result.content
    assert f"{field}: Field required" in result.content
    (advertised,) = registry.specs()
    assert field in advertised.input_schema["required"]
    assert advertised.strict is True


@pytest.mark.parametrize("agent", ["agent8", "agent9"])
def test_the_submit_tools_are_marked_critical(submit_tools, agent):
    assert submit_tools[agent].critical is True


# ------------------------------------------------------------------ agents 10, 11 and 12 (contract 18.19)
# These were missing from this file when wave 6 landed, and that is exactly why the bug survived:
# `submit_report` was the ONLY non-strict tool in all three agents, because none of their factories set
# `critical=True`, so specs() let the submit tool lose the budget race. The wave 6 shared fake asserted
# only `strict_budget(...).fits`, which stays true whichever tool is downgraded -- an aggregate assertion
# cannot see a priority bug. Keep every agent listed here as new ones are built.

def _agent10_requests(monkeypatch: Any, tmp_path: Path) -> list[Any]:
    from tests.agents.test_docking_agent import screened_run

    return screened_run(monkeypatch, tmp_path).requests


def _agent11_requests(monkeypatch: Any, tmp_path: Path) -> list[Any]:
    from tests.agents.test_medchem import full_run

    return full_run(monkeypatch).requests


def _agent12_requests(monkeypatch: Any, tmp_path: Path) -> list[Any]:
    from tests.agents.test_target_prioritiser import ranked_run

    return ranked_run(monkeypatch).requests


@pytest.mark.parametrize(
    "requests_of, at_least",
    [(_agent10_requests, 9), (_agent11_requests, 8), (_agent12_requests, 7)],
    ids=["agent10_docking", "agent11_medchem", "agent12_targets"],
)
def test_wave6_agents_send_submit_report_strict(monkeypatch, tmp_path, requests_of, at_least):
    """submit_report runs the citation guard, so it is the one tool whose schema must be enforced."""
    requests = requests_of(monkeypatch, tmp_path)
    assert requests, "the agent made no LLM call"
    for request in requests:
        specs = list(request.tools)
        assert len(specs) >= at_least, [s.name for s in specs]
        budget = strict_budget(specs)
        assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.non_strict)
        assert strict_map(specs)["submit_report"] is True, (
            "submit_report must be strict: mark its Tool critical=True so specs() keeps it first"
        )
