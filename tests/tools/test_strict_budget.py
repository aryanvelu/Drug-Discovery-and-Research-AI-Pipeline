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
  states the default the model should send;
* **agents 5 and 6** (the section at the end): agent 5's measured grammar surface (65 properties, over the
  ceiling of 60) and the exact set of tools it therefore sends non-strict; agent 6's surface after the
  contract 18.40 item 2 trim (57 properties, 20 optional, 12 union, under 10,000 schema bytes -- every
  margin met by name, nothing downgraded); that a compiled-grammar refusal is recovered from and bounded by
  MAX_GRAMMAR_DOWNGRADES, that the run still reaches a terminal status, and that `submit_report` is
  critical and survives every downgrade -- proved non-vacuous for agent 5 by removing `critical=True` and
  watching it lose the build-time race, and for agent 6 (which has no build-time race left) by walking
  `next_downgrade` to exhaustion with the flag cleared;
* **agents 13 and 14** (the wave-8 section): agent 13's measured surface (44 properties, 21 optional, 15
  union) fits the property ceiling and the optional margin and overflows **union**, so `dossier_lookup` is
  the one tool it downgrades; agent 14 downgrades nothing at 35 properties and 9,237 schema bytes against
  the advisory 10,000. Both keep `submit_report` critical and strict -- proved non-vacuous for agent 13 by
  removing `critical=True` and watching the live request send it non-strict, and for agent 14 (which
  downgrades nothing, so the live request cannot show it) by walking `next_downgrade` to exhaustion with
  and without the flag;
* every agent module that runs the shared loop is covered by this file, so agent 13 or 14 landing without
  a case here is a test failure rather than a hole.

No network, no database, no real LLM: FakeLLMClient, FakeEmbedder, fake connection factories, MockTransport.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model

import bioagents.agents
from bioagents.agent.loop import GRAMMAR_TOO_LARGE_TEXT, MAX_GRAMMAR_DOWNGRADES
from bioagents.agents import genomic_analyst as ga
from bioagents.agents import singlecell_analyst as sa
from bioagents.agents import structure_validator as sv
from bioagents.agents import transcript_analyst as ta
from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity
from bioagents.genomics.ledger import AnalysisLedger
from bioagents.llm.errors import LLMBadRequestError
from bioagents.llm.fake import FakeLLMClient, text_response
from bioagents.llm.types import LLMRequest, ToolSpec
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.singlecell.tools import ResultLedger, SingleCellSupport, make_singlecell_tools
from bioagents.steplog import MemorySink, StepLogger
from bioagents.structure import StructureHttp
from bioagents.structure.geometry import DEFAULT_THRESHOLDS
from bioagents.structure.tools import make_geometry_tools, make_structure_tools
from bioagents.tools import Tool, ToolContext, ToolRegistry
from bioagents.tools.registry import (
    STRICT_MAX_OPTIONAL,
    STRICT_MAX_PROPERTIES,
    STRICT_MAX_SCHEMA_CHARS,
    STRICT_MAX_TOOLS,
    STRICT_MAX_UNION,
    property_cost,
    schema_cost,
    strict_budget,
)
from bioagents.transcripts.tools import make_transcript_tools
from tests.genomics.helpers import GBA1_HGNC_ROUTES, Router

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
    # Agents 5 and 6 are in the section at the end of this file: their registries are over the
    # compiled-grammar ceiling, so they need the downgrade assertions, not only this one.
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


# ------------------------------------------------ agents 5 and 6 (contract 18.13, 18.14, 18.24 - 18.26)
# Agents 5 and 6 landed after this file was written and were missing from it, the same hole that let
# three wave-6 agents ship `submit_report` non-strict.
#
# What the limit is (contract 18.26, measured against the live API on 2026-11-05): the API refuses a
# request with HTTP 400 "The compiled grammar is too large" on the TOTAL NUMBER OF PROPERTIES over every
# strict tool, counted at every object level with $refs expanded per use. Not tool count, not bytes:
# 20 tools at 2,040 bytes pass, 9 tools at 3,726 bytes fail, one tool with 20 properties is fine. The
# boundary sits between 60 (accepted) and 64 (refused), so STRICT_MAX_PROPERTIES is 60.
#
# Agent 5 does not fit that ceiling: it is at 65 and sends EIGHT tools non-strict (including vector_search
# and get_chunk), the designed pre-filter of contract 18.25. Agent 6 did not fit either (74 properties, six
# tools downgraded) until contract 18.40 item 2 trimmed its schemas: it is now at 57 and sends every tool
# strict. So what is asserted is: the measured totals, the exact downgrade set (empty for agent 6), each
# margin by name, that the runtime downgrade is bounded, that the run still reaches a terminal status,
# and above all that `submit_report` is critical and is never the tool that gets downgraded.
#
# The numbers below are the measured ones. They are asserted so a schema change that silently inflates
# the grammar surface fails here instead of at the first live call.


def no_database() -> Any:
    """The conn_factory for these tests: no tool body runs, so nothing may ever open a connection."""
    raise AssertionError("a strict-budget test must not open a database connection")


def deny_network(request: httpx.Request) -> httpx.Response:
    """Transport handler: a strict-budget test builds tools, it never calls one."""
    raise AssertionError(f"a strict-budget test must not reach the network: {request.url}")


def structure_http() -> StructureHttp:
    """Agent 6's structure client (UniProt, PDBe, RCSB, AlphaFold DB) wired to a refusing transport."""
    return StructureHttp(
        "tester@example.org", transport=httpx.MockTransport(deny_network), min_interval_s=0.0
    )


def genomics_http() -> GenomicsHTTPClient:
    """Agent 5's HTTP client. Only the HGNC/MyGene routes answer: that is all `analyse_genomics` needs
    before the loop, and no tool body runs afterwards."""
    return GenomicsHTTPClient(
        None,
        contact_email="tester@example.org",
        transport=httpx.MockTransport(Router(GBA1_HGNC_ROUTES)),
        min_interval_s=0.0,
        sleep=lambda _seconds: None,
    )


AGENT5_GENE = "GBA1"
AGENT5_QUESTION = "Is GBA1 expression different in Parkinson's disease brain RNA-seq series?"
AGENT6_QUESTION = "Does the paper's claim that N409 is within 5 A of F370 in GBA1 (P04062) hold?"
AGENT5_IDENTITY = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id="ENSG00000177628")

# Agent 5's fourteen own tools (six from contract 13.1, seven statistics tools from 13.2, plus the
# reasoning-model method choice), and agent 6's nine (five source tools from 14.1, four geometry tools
# from 14.2). The shared RAG and dossier tools and submit_report are checked separately.
AGENT5_OWN_TOOLS = (
    "resolve_gene", "search_geo_series", "inspect_geo_series", "propose_groups", "gtex_expression",
    "gdc_cohort_summary", "run_qc", "de_rnaseq_counts", "de_rank_test", "correlate",
    "tcga_tumor_vs_normal", "combine_results", "show_ledger", "choose_statistics_method",
)
AGENT6_OWN_TOOLS = (
    "resolve_protein", "check_residue_numbering", "find_structures", "map_residue", "fetch_structure",
    "measure_geometry", "interface_contacts", "get_confidence", "evaluate_claim",
)
# Registered by every agentic layer and checked in tests/retrieval and tests/dossier, not here.
SHARED_TOOLS = ("vector_search", "get_chunk", "get_document_metadata", "dossier_lookup")

# Measured property counts over EVERY advertised tool of each agent (strict or not), so the number does
# not move when the budget changes which tools are strict. Agent 5 is over STRICT_MAX_PROPERTIES (60).
# Agent 6 was at 74 until contract 18.40 item 2 trimmed its schemas to 57, under the ceiling.
AGENT5_PROPERTIES = 65
AGENT6_PROPERTIES = 57
# Measured (tools, optional, union, properties) of each agent if nothing were downgraded, against the
# margins (20, 22, 14) and the ceiling 60. Pinned so any schema change shows up as a number here.
#   agent 5: 31 optional and 65 properties are both over (22 and 60).
#   agent 6: 20 optional, 12 union and 57 properties, all within (22, 14 and 60) since 18.40 item 2
#            (it was 28 / 18 / 74, all over).
AGENT5_IF_ALL_STRICT = (19, 31, 11, AGENT5_PROPERTIES)
AGENT6_IF_ALL_STRICT = (14, 20, 12, AGENT6_PROPERTIES)
# Agent 6's strict schema size is NOT pinned to the byte: the builder measured 9,465 of the advisory 10,000
# (18.24) on a base without piece 8.1, and 8.1's "pathway" dossier kind adds 10 bytes to dossier_lookup
# (as it did to agent 14: 9,237 -> 9,247). The margin is asserted below instead.
# Agent 6 sends every tool strict since 18.40 item 2 (it shed six under 18.25/18.28).
AGENT6_NON_STRICT: list[str] = []
# Agent 5's own measured downgrade set, in registration order: eight tools, not six.
AGENT5_NON_STRICT = [
    "correlate", "tcga_tumor_vs_normal", "combine_results", "choose_statistics_method",
    "vector_search", "get_chunk", "get_document_metadata", "dossier_lookup",
]

GRAMMAR_REFUSAL_MESSAGE = (
    f"invalid_request_error: The {GRAMMAR_TOO_LARGE_TEXT}, which would cause performance issues. "
    "Simplify your tool schemas or reduce the number of strict tools."
)


def grammar_refusal() -> LLMBadRequestError:
    """The API's compiled-grammar refusal, worded as `is_grammar_too_large` matches it."""
    return LLMBadRequestError(GRAMMAR_REFUSAL_MESSAGE)


# ---------------------------------------------------------------- the real runs, through the real entry points


def agent5_run(tmp_path: Path, script: list[Any]) -> tuple[FakeLLMClient, Any]:
    """Run agent 5 end to end on a scripted fake LLM; no network beyond HGNC, no database, no real key."""
    llm = FakeLLMClient(list(script))
    http = genomics_http()
    cache = tmp_path / "genomics-cache"
    cache.mkdir(exist_ok=True)
    try:
        report = ga.analyse_genomics(
            llm, no_database, FakeEmbedder(), http, AGENT5_QUESTION,
            gene=AGENT5_GENE, settings=Settings(), session=RetrievalSession(), cache_dir=cache,
            logger=StepLogger("strict-budget-agent5", [MemorySink()]),
        )
    finally:
        http.close()
    return llm, report


def agent6_run(tmp_path: Path, script: list[Any]) -> tuple[FakeLLMClient, Any]:
    """Run agent 6 end to end on a scripted fake LLM. No sites are handed over, so the pre-loop
    numbering guard has nothing to check and no structure request is ever made."""
    llm = FakeLLMClient(list(script))
    http = structure_http()
    cache = tmp_path / "structure-cache"
    cache.mkdir(exist_ok=True)
    try:
        report = sv.validate_structural_claim(
            llm, no_database, FakeEmbedder(), http, AGENT6_QUESTION,
            settings=Settings(), session=RetrievalSession(), cache_dir=cache,
            logger=StepLogger("strict-budget-agent6", [MemorySink()]),
        )
    finally:
        http.close()
    return llm, report


def _agent5_requests(tmp_path: Path) -> list[LLMRequest]:
    return agent5_run(tmp_path, [text_response("stopping here")])[0].requests


def _agent6_requests(tmp_path: Path) -> list[LLMRequest]:
    return agent6_run(tmp_path, [text_response("stopping here")])[0].requests


def specs_of(requests: list[LLMRequest]) -> list[ToolSpec]:
    """The tool specs of the one LLM call these runs make."""
    assert len(requests) == 1, f"expected one LLM call, got {len(requests)}"
    return list(requests[0].tools)


def total_properties(specs: list[ToolSpec]) -> int:
    """The grammar surface of every advertised tool, strict or not."""
    return sum(property_cost(spec.input_schema) for spec in specs)


def all_strict(specs: list[ToolSpec]) -> list[ToolSpec]:
    return [spec.model_copy(update={"strict": True}) for spec in specs]


@pytest.mark.parametrize(
    "requests_of, submit, at_least",
    [(_agent5_requests, "submit_report", 19), (_agent6_requests, "submit_report", 14)],
    ids=["agent5_genomics", "agent6_structure"],
)
def test_each_real_agent_registry_fits_with_its_submit_tool_strict_5_and_6(
    tmp_path, requests_of, submit, at_least
):
    """The same per-agent check the agents above get: what the loop actually sends fits the limits (after
    the downgrades below), and the submit tool is strict in every request."""
    requests = requests_of(tmp_path)
    assert requests, "the agent made no LLM call"
    for request in requests:
        specs = list(request.tools)
        assert len(specs) >= at_least, [spec.name for spec in specs]
        budget = strict_budget(specs)
        assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.properties)
        assert strict_map(specs)[submit] is True, f"{submit} must be strict (critical)"


# ------------------------------------------------- agent 5: over the ceiling by eight tools (measured)


def test_agent5_registry_tools_are_the_expected_ones(tmp_path):
    specs = specs_of(_agent5_requests(tmp_path))
    assert [spec.name for spec in specs] == [*AGENT5_OWN_TOOLS, *SHARED_TOOLS, "submit_report"]


def test_agent5_property_count_is_the_measured_one(tmp_path):
    """Measured: agent 5's grammar surface is 65 properties, over the 60 ceiling, so it does NOT fit
    either and specs() downgrades the tools listed in AGENT5_NON_STRICT. Never `submit_report`."""
    specs = specs_of(_agent5_requests(tmp_path))
    assert total_properties(specs) == AGENT5_PROPERTIES
    would_be = strict_budget(all_strict(specs))
    assert (would_be.strict_tools, would_be.optional, would_be.union,
            would_be.properties) == AGENT5_IF_ALL_STRICT
    assert would_be.properties > STRICT_MAX_PROPERTIES, "agent 5 is expected to overflow the ceiling"
    assert would_be.fits is False
    budget = strict_budget(specs)
    assert budget.non_strict == AGENT5_NON_STRICT
    assert "submit_report" not in budget.non_strict
    assert budget.properties <= STRICT_MAX_PROPERTIES
    assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.properties)
    assert strict_map(specs)["submit_report"] is True


# ------------------------------------- agent 6: every margin met, nothing downgraded (18.40 item 2)


def test_agent6_registry_tools_are_the_expected_ones(tmp_path):
    specs = specs_of(_agent6_requests(tmp_path))
    assert [spec.name for spec in specs] == [*AGENT6_OWN_TOOLS, *SHARED_TOOLS, "submit_report"]


def test_agent6_fits_every_margin_and_downgrades_no_tool(tmp_path):
    """Contract 18.40 item 2 (rewritten from "downgrades exactly six tools"): agent 6's trimmed surface fits
    all four strict margins plus the tool count, so specs() sends every tool strict -- by name."""
    specs = specs_of(_agent6_requests(tmp_path))
    assert total_properties(specs) == AGENT6_PROPERTIES
    budget = strict_budget(specs)
    assert budget.non_strict == AGENT6_NON_STRICT == []
    assert [spec.name for spec in specs if not spec.strict] == []
    assert (budget.strict_tools, budget.optional, budget.union, budget.properties) == AGENT6_IF_ALL_STRICT
    # Each margin by name, so a regression says which one it broke.
    assert budget.strict_tools <= STRICT_MAX_TOOLS, ("tools", budget.strict_tools)
    assert budget.properties <= STRICT_MAX_PROPERTIES, ("properties", budget.properties)
    assert budget.optional <= STRICT_MAX_OPTIONAL, ("optional", budget.optional)
    assert budget.union <= STRICT_MAX_UNION, ("union", budget.union)
    assert budget.schema_chars <= STRICT_MAX_SCHEMA_CHARS, ("schema_chars", budget.schema_chars)
    assert budget.fits
    assert strict_map(specs)["submit_report"] is True


def test_agent6_grammar_refusals_are_bounded_and_never_cost_submit_report(tmp_path):
    """Every retry drops one more non-critical tool, at most MAX_GRAMMAR_DOWNGRADES times, and
    submit_report stays strict in every request the loop actually sends (contract 18.25). Since 18.40 item
    2 the first request downgrades nothing, so each retry's non-strict set is exactly the drops so far."""
    llm, report = agent6_run(tmp_path, [grammar_refusal() for _ in range(MAX_GRAMMAR_DOWNGRADES + 3)])
    assert len(llm.requests) == MAX_GRAMMAR_DOWNGRADES + 1  # bounded: it does not retry for ever
    non_strict = [[spec.name for spec in request.tools if not spec.strict] for request in llm.requests]
    assert [len(names) for names in non_strict] == [
        len(AGENT6_NON_STRICT) + attempt for attempt in range(MAX_GRAMMAR_DOWNGRADES + 1)
    ]
    assert non_strict[0] == AGENT6_NON_STRICT == []
    for names, request in zip(non_strict, llm.requests, strict=True):
        assert "submit_report" not in names
        assert strict_map(list(request.tools))["submit_report"] is True
    assert report.status == "error"  # terminal, and the refusal is reported rather than raised
    assert GRAMMAR_TOO_LARGE_TEXT in report.message


def test_agent6_recovers_from_a_grammar_refusal_and_reaches_a_terminal_status(tmp_path):
    """Two refusals, then the model answers: the run goes on and ends with a real status, not a crash."""
    refusal = text_response("I cannot help with that.", stop_reason="refusal")
    llm, report = agent6_run(tmp_path, [grammar_refusal(), grammar_refusal(), refusal])
    assert len(llm.requests) == 3
    assert report.status == "refused"
    assert strict_map(list(llm.requests[-1].tools))["submit_report"] is True


# ---------------------------------------------------------------- submit_report: critical, and never downgraded


@pytest.fixture
def submit_tools_5_and_6() -> dict[str, Tool]:
    """The real submit_report tools of agents 5 and 6, built with fake dependencies."""
    agent5 = ga.make_submit_report_tool(
        RetrievalSession(), ga.ToolOutputs(), AGENT5_IDENTITY, threading.Event(), [], no_database,
        ga.SearchFailures(),
    )
    agent6 = sv.make_submit_report_tool(
        sv.NumberingGate(structure_http()), sv.ToolOutputs(), threading.Event(), [], RetrievalSession(),
        no_database,
    )
    return {"agent5": agent5, "agent6": agent6}


@pytest.mark.parametrize("agent", ["agent5", "agent6"])
def test_the_submit_report_tool_is_critical_and_advertised_strict(submit_tools_5_and_6, agent):
    """Rule 5's guard lives in this tool, so it is the one tool whose schema the API must enforce."""
    tool = submit_tools_5_and_6[agent]
    assert tool.critical is True, "mark submit_report critical=True so specs() keeps it strict first"
    (advertised,) = registry_of(tool).specs()
    assert advertised.name == "submit_report"
    assert advertised.strict is True


def agent5_registry(tmp_path: Path) -> ToolRegistry:
    """Agent 5's real registry, built by the agent's own `_registry` with fake dependencies."""
    http = genomics_http()
    cache = tmp_path / "genomics-registry"
    cache.mkdir(exist_ok=True)
    return ga._registry(
        FakeLLMClient([]), http, cache, no_database, FakeEmbedder(), RetrievalSession(), Settings(),
        AGENT5_IDENTITY, ga.ToolOutputs(), ga.ProposalStore(), AnalysisLedger(), threading.Event(), [],
        ga.SearchFailures(), StepLogger("strict-budget-agent5", [MemorySink()]), time.monotonic,
    )


def agent6_registry(tmp_path: Path) -> ToolRegistry:
    """Agent 6's real registry, built by the agent's own `_registry` with fake dependencies."""
    http = structure_http()
    cache = tmp_path / "structure-registry"
    cache.mkdir(exist_ok=True)
    tools = [
        *make_structure_tools(http, cache),
        *make_geometry_tools(http, cache, thresholds=DEFAULT_THRESHOLDS),
    ]
    return sv._registry(
        tools, gate=sv.NumberingGate(http), outputs=sv.ToolOutputs(), searched=threading.Event(),
        sink=[], conn_factory=no_database, embedder=FakeEmbedder(), session=RetrievalSession(),
        settings=Settings(), monotonic=time.monotonic,
    )


@pytest.mark.parametrize("registry_of_agent", [agent5_registry, agent6_registry],
                         ids=["agent5_genomics", "agent6_structure"])
def test_submit_report_survives_every_downgrade_step(tmp_path, registry_of_agent):
    """`next_downgrade` is what the loop drops next. Walk it to exhaustion: submit_report is never
    offered up, and it is still strict when only critical tools are left strict."""
    registry = registry_of_agent(tmp_path)
    forced: list[str] = []
    for _ in range(50):
        drop = registry.next_downgrade(forced)
        if drop is None:
            break
        assert drop.name != "submit_report", "the grammar fallback must never drop the critical tool"
        forced.append(drop.name)
        assert strict_map(registry.specs(forced))["submit_report"] is True
    else:
        pytest.fail("next_downgrade never ran out of non-critical tools")
    assert forced, "nothing could be downgraded at all"
    final = registry.specs(forced)
    assert strict_map(final)["submit_report"] is True
    # Only critical tools are strict now, and submit_report is the only critical one.
    assert [spec.name for spec in final if spec.strict] == ["submit_report"]


def _without_critical(registry: ToolRegistry) -> ToolRegistry:
    """The same registry with `critical` cleared on submit_report: the state wave 6 shipped in."""
    tools = [registry.get(spec.name) for spec in registry.specs()]
    return registry_of(*[
        tool.model_copy(update={"critical": False}) if tool.name == "submit_report" else tool  # type: ignore[union-attr]
        for tool in tools
    ])


@pytest.mark.parametrize("registry_of_agent", [agent5_registry], ids=["agent5_genomics"])
def test_the_critical_flag_is_what_keeps_submit_report_strict(tmp_path, registry_of_agent):
    """Proof the assertion above is not free: rebuild the same registry with `critical=False` on
    submit_report and the budget race drops exactly the tool that runs the citation guard. This is the
    wave-6 bug (three agents shipped submit_report non-strict) reproduced on purpose.

    Agent 6 was parametrized here until 18.40 item 2: its registry now fits, so there is no build-time race
    for the flag to decide. Its runtime counterpart is the next test."""
    registry = registry_of_agent(tmp_path)
    tools = [registry.get(spec.name) for spec in registry.specs()]
    mutated = registry_of(*[
        tool.model_copy(update={"critical": False}) if tool.name == "submit_report" else tool
        for tool in tools
    ])
    assert strict_map(mutated.specs())["submit_report"] is False
    # It does not even reach the grammar fallback: it has already lost the budget race, so the API never
    # enforces its schema and `next_downgrade` (which only ever picks a strict tool) cannot save it.
    assert "submit_report" not in [spec.name for spec in mutated.specs() if spec.strict]
    forced: list[str] = []
    while (drop := mutated.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    assert "submit_report" not in forced
    assert [spec.name for spec in mutated.specs(forced) if spec.strict] == []  # nothing left strict


def test_the_critical_flag_is_what_protects_agent6_submit_report_at_runtime(tmp_path):
    """Agent 6 since 18.40 item 2: with `critical` cleared, the build-time specs are unchanged (everything
    fits), but the grammar fallback's walk offers submit_report up like any other tool -- so the flag is
    still what keeps the citation guard's schema enforced when the API refuses a grammar."""
    registry = agent6_registry(tmp_path)
    mutated = _without_critical(registry)
    # What no longer holds: at build time the flag changes nothing for agent 6.
    assert all(spec.strict for spec in mutated.specs())
    assert strict_map(mutated.specs()) == strict_map(registry.specs())
    forced: list[str] = []
    while (drop := mutated.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    assert "submit_report" in forced
    assert [spec.name for spec in mutated.specs(forced) if spec.strict] == []


@pytest.mark.parametrize(
    ("module", "requests_of"), [(ga, _agent5_requests)], ids=["agent5_genomics"],
)
def test_without_critical_the_live_request_would_send_submit_report_non_strict(
    monkeypatch, tmp_path, module, requests_of
):
    """The same proof through the real entry point: with `critical=True` removed from the factory, the
    request the loop actually sends carries submit_report NON-strict. So the assertions above are
    measuring the thing that broke in wave 6, not a margin that happens to be comfortable."""
    real = module.make_submit_report_tool
    monkeypatch.setattr(
        module, "make_submit_report_tool",
        lambda *args, **kwargs: real(*args, **kwargs).model_copy(update={"critical": False}),
    )
    specs = specs_of(requests_of(tmp_path))
    assert strict_map(specs)["submit_report"] is False


def test_without_critical_agent6_live_requests_lose_submit_report_only_through_the_fallback(
    monkeypatch, tmp_path
):
    """Rewritten for 18.40 item 2. Through the real entry point with `critical=True` removed: the first
    request now sends submit_report strict (nothing is downgraded), and only repeated grammar refusals can
    take it -- once the fallback has dropped every larger tool. With the flag set it is never dropped
    (test_agent6_grammar_refusals_are_bounded_and_never_cost_submit_report)."""
    real = sv.make_submit_report_tool
    monkeypatch.setattr(
        sv, "make_submit_report_tool",
        lambda *args, **kwargs: real(*args, **kwargs).model_copy(update={"critical": False}),
    )
    first = specs_of(_agent6_requests(tmp_path))
    assert strict_map(first)["submit_report"] is True, "no build-time race is left to lose"
    # Which drop takes it depends on grammar_cost order; the registry walk names it exactly.
    mutated = _without_critical(agent6_registry(tmp_path))
    forced: list[str] = []
    while (drop := mutated.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    position = forced.index("submit_report") + 1  # the refusal number that would drop it
    assert position <= MAX_GRAMMAR_DOWNGRADES, "non-vacuity: the live loop must be able to reach that drop"
    llm, _report = agent6_run(tmp_path, [grammar_refusal() for _ in range(position + 1)])
    assert strict_map(list(llm.requests[position].tools))["submit_report"] is False
    assert all(strict_map(list(r.tools))["submit_report"] for r in llm.requests[:position])


def test_a_critical_submit_report_cannot_be_forced_non_strict_by_name(tmp_path, caplog):
    """Defence in depth (registry._forced_names): even asked directly, a critical tool stays strict."""
    for registry_of_agent in (agent5_registry, agent6_registry):
        registry = registry_of_agent(tmp_path)
        with caplog.at_level(logging.WARNING, logger=REGISTRY_LOGGER):
            specs = registry.specs(["submit_report"])
        assert strict_map(specs)["submit_report"] is True
        assert any("submit_report" in record.getMessage() for record in caplog.records)


# ---------------------------------------------------------------- full calls against the real schemas


AGENT5_FULL_CALLS: dict[str, dict[str, Any]] = {
    "resolve_gene": {"gene": "GBA1"},
    "search_geo_series": {"query": "GBA1 Parkinson substantia nigra", "max_results": 10, "min_samples": 6},
    "inspect_geo_series": {"accession": "GSE7621"},
    "propose_groups": {
        "accession": "GSE7621", "case_label": "Parkinson", "case_field": "characteristic_1",
        "case_values": ["Parkinson's Disease"], "control_label": "normal",
        "control_field": "characteristic_1", "control_values": ["Old Control"], "covariates": ["age"],
    },
    "gtex_expression": {"gene": "GBA1", "dataset_id": "gtex_v10", "brain_only": True},
    "gdc_cohort_summary": {"project_id": "TCGA-GBM", "gene": "GBA1"},
    "run_qc": {"proposal_id": "gse7621-1", "batch_field": "scan_date"},
    "de_rnaseq_counts": {"proposal_id": "gse7621-1", "genes": ["GBA1"], "alpha": 0.05},
    "de_rank_test": {"proposal_id": "gse7621-1", "genes": ["GBA1"], "alpha": 0.05},
    "tcga_tumor_vs_normal": {"proposal_id": "tcga-gbm-1", "genes": ["GBA1"], "alpha": 0.05},
    "correlate": {"proposal_id": "gse7621-1", "gene_a": "GBA1", "gene_b": "SNCA", "sample_field": "",
                  "method": "spearman"},
    "combine_results": {"gene": "GBA1", "alpha": 0.05},
    "show_ledger": {"gene": "GBA1"},
    "choose_statistics_method": {"proposal_id": "gse7621-1"},
    "submit_report": {"status": "not_found", "message": "", "results": [], "claims": [],
                      "literature_status": "searched"},
}
AGENT6_FULL_CALLS: dict[str, dict[str, Any]] = {
    "resolve_protein": {"uniprot_id": "P04062"},
    # Contract 18.40 item 2: no isoform / include_predicted / kind / fetch uniprot_id / tolerance_a, and
    # each residue is one "N409:A" string.
    "check_residue_numbering": {"uniprot_id": "P04062", "wild_type": "N", "position": 409},
    "find_structures": {"uniprot_id": "P04062", "max_results": 5},
    "map_residue": {"pdb_id": "1OGS", "uniprot_id": "P04062", "uniprot_position": 409},
    "fetch_structure": {"identifier": "1OGS"},
    "measure_geometry": {
        "identifier": "1OGS", "uniprot_id": "P04062", "residue_a": "N409:A", "residue_b": "F370:A",
        "distance_type": "closest_heavy_atom",
    },
    "interface_contacts": {"identifier": "1OGS", "chain_a": "A", "chain_b": "B", "cutoff_a": 4.5},
    "get_confidence": {"identifier": "AF-P04062-F1", "chain": "A"},
    "evaluate_claim": {
        "identifier": "1OGS", "uniprot_id": "P04062", "residue_a": "N409:A", "residue_b": "F370:A",
        "distance_type": "closest_heavy_atom",
        "claim_statement": "N409 lies within 5 A of F370.", "relation": "less_than",
        "claimed_distance_a": 5.0, "compares_wild_type_and_mutant": False,
        "independent_support": ["PMID:12345678"],
    },
    "submit_report": {"status": "refused", "message": "", "results": [], "claims": [],
                      "predicted_instead_of_experimental_because": ""},
}
FULL_CALLS_BY_AGENT = {"agent5": AGENT5_FULL_CALLS, "agent6": AGENT6_FULL_CALLS}


def _registered(registry: ToolRegistry) -> dict[str, Tool]:
    """Every tool a registry advertises, by name."""
    return {spec.name: registry.get(spec.name) for spec in registry.specs()}  # type: ignore[misc]


@pytest.fixture
def tools_5_and_6(tmp_path) -> dict[str, dict[str, Tool]]:
    """Every registered tool of agents 5 and 6, by agent and name."""
    return {
        "agent5": _registered(agent5_registry(tmp_path)),
        "agent6": _registered(agent6_registry(tmp_path)),
    }


@pytest.mark.parametrize(
    ("agent", "name"),
    [(agent, name) for agent, calls in FULL_CALLS_BY_AGENT.items() for name in sorted(calls)],
    ids=[f"{agent}-{name}" for agent, calls in FULL_CALLS_BY_AGENT.items() for name in sorted(calls)],
)
def test_the_full_calls_of_agents_5_and_6_are_valid(tools_5_and_6, agent, name):
    """Every field 15.13 made required can actually be supplied, and nothing else is needed."""
    tool = tools_5_and_6[agent][name]
    tool.input_model.model_validate(FULL_CALLS_BY_AGENT[agent][name], strict=True)


@pytest.mark.parametrize(
    ("agent", "own"), [("agent5", AGENT5_OWN_TOOLS), ("agent6", AGENT6_OWN_TOOLS)]
)
def test_every_own_tool_of_agents_5_and_6_has_a_full_call(tools_5_and_6, agent, own):
    """A tool added to either agent fails here until a full call for it is written."""
    registered = set(tools_5_and_6[agent])
    assert set(own) | {"submit_report"} | set(SHARED_TOOLS) == registered
    assert set(FULL_CALLS_BY_AGENT[agent]) == set(own) | {"submit_report"}


# ------------------------------------------------ agents 13 and 14 (contract 18.5, 18.9, 18.26, 18.28)
# Added by the wave-8 test-writer, for the reason 18.27 gives: the coverage test below fails while any
# looping agent is missing from this file, and agents 13 and 14 were the two it named. Both were built
# "under instructions to fit" (18.28), so unlike agents 5 and 6 the interesting claim is that they stay
# UNDER the ceiling - which is a claim that only stays true if a number is pinned.
#
# Measured here, not copied from the build reports (and the reports' figures are checked against these):
#   agent 13: 41 properties of 60, `dossier_lookup` the single downgraded tool, and the binding
#             constraint is `union` at its cap of 14 - not properties.
#   agent 14: 35 properties, nothing downgraded, 9,237 schema bytes against the advisory 10,000.

AGENT13_QUESTION = "What pathway and network context do Reactome and STRING hold for APP?"
AGENT14_QUESTION = "What does the trials landscape look like for Alzheimer Disease?"

# Agent 13's six tools (contract 18.4) and agent 14's six (18.8), in registration order.
AGENT13_OWN_TOOLS = (
    "reactome_pathways_for_gene", "string_resolve", "string_neighbours",
    "reactome_overrepresentation", "string_enrichment", "network_metrics",
)
AGENT14_OWN_TOOLS = (
    "ct_data_version", "ct_search_studies", "ct_get_study", "ct_landscape_counts", "ct_stop_reasons",
    "ct_primary_endpoints",
)

# Measured property counts over EVERY advertised tool of each agent (strict or not).
AGENT13_PROPERTIES = 44
AGENT14_PROPERTIES = 35
# Measured (tools, optional, union, properties) if nothing were downgraded, against (20, 22, 14) and 60.
AGENT13_IF_ALL_STRICT = (11, 21, 15, AGENT13_PROPERTIES)
AGENT14_IF_ALL_STRICT = (11, 12, 10, AGENT14_PROPERTIES)
# The tools each agent actually sends non-strict on every call.
AGENT13_NON_STRICT = ["dossier_lookup"]
AGENT14_NON_STRICT: list[str] = []
# Agent 14's strict schema size against the advisory ceiling of 18.24: pinned so the next tool added trips
# a test here instead of a live refusal. 9,237 -> 9,247 (contract 18.40 item 1): dossier_lookup's `kinds` enum
# gained "pathway". 9,247 -> 9,232 (piece 8.3, contract 18.41): RegistryStatement.evidence_tier's description
# was reworded when counts became database facts (-15, measured against 109d1a5 on its own base: 9,237 ->
# 9,222).
AGENT14_SCHEMA_CHARS = 9_232


def pathway_clients() -> tuple[Any, Any]:
    """Agent 13's Reactome and STRING clients, wired to a transport that refuses every request."""
    from bioagents.pathways.enrich import reactome_analysis_client
    from bioagents.pathways.string_db import string_http_client

    transport = httpx.MockTransport(deny_network)
    return (
        reactome_analysis_client(None, transport=transport, min_interval_s=0.0,
                                 sleep=lambda _seconds: None),
        string_http_client(None, transport=transport, min_interval_s=0.0, sleep=lambda _seconds: None),
    )


def trials_client() -> Any:
    """Agent 14's ClinicalTrials.gov client, wired to a transport that refuses every request."""
    from bioagents.trials import ctgov_http_client

    return ctgov_http_client(
        None, transport=httpx.MockTransport(deny_network), min_interval_s=0.0,
        sleep=lambda _seconds: None,
    )


def agent13_run(script: list[Any]) -> tuple[FakeLLMClient, Any]:
    """Run agent 13 end to end on a scripted fake LLM; no network, no database, no real key."""
    from bioagents.agents import pathway_analyst as pw

    llm = FakeLLMClient(list(script))
    reactome, string = pathway_clients()
    try:
        report = pw.analyse_pathways(
            llm, no_database, FakeEmbedder(), reactome, string, object(), AGENT13_QUESTION,
            settings=Settings(), session=RetrievalSession(),
            logger=StepLogger("strict-budget-agent13", [MemorySink()]),
        )
    finally:
        reactome.close()
        string.close()
    return llm, report


def agent14_run(script: list[Any]) -> tuple[FakeLLMClient, Any]:
    """Run agent 14 end to end on a scripted fake LLM; no network, no database, no real key."""
    from bioagents.agents import trials_analyst as tr

    llm = FakeLLMClient(list(script))
    http = trials_client()
    try:
        report = tr.analyse_trials(
            llm, no_database, FakeEmbedder(), http, AGENT14_QUESTION,
            settings=Settings(), session=RetrievalSession(),
            logger=StepLogger("strict-budget-agent14", [MemorySink()]),
        )
    finally:
        http.close()
    return llm, report


def _agent13_requests(tmp_path: Path) -> list[LLMRequest]:
    return agent13_run([text_response("stopping here")])[0].requests


def _agent14_requests(tmp_path: Path) -> list[LLMRequest]:
    return agent14_run([text_response("stopping here")])[0].requests


@pytest.mark.parametrize(
    "requests_of, submit, at_least",
    [(_agent13_requests, "submit_report", 11), (_agent14_requests, "submit_report", 11)],
    ids=["agent13_pathways", "agent14_trials"],
)
def test_each_real_agent_registry_fits_with_its_submit_tool_strict_13_and_14(
    tmp_path, requests_of, submit, at_least
):
    requests = requests_of(tmp_path)
    assert requests, "the agent made no LLM call"
    for request in requests:
        specs = list(request.tools)
        assert len(specs) >= at_least, [spec.name for spec in specs]
        budget = strict_budget(specs)
        assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.properties)
        assert strict_map(specs)[submit] is True, f"{submit} must be strict (critical)"


def test_agent13_registry_tools_are_the_expected_ones(tmp_path):
    specs = specs_of(_agent13_requests(tmp_path))
    assert [spec.name for spec in specs] == [*AGENT13_OWN_TOOLS, *SHARED_TOOLS, "submit_report"]


def test_agent14_registry_tools_are_the_expected_ones(tmp_path):
    specs = specs_of(_agent14_requests(tmp_path))
    assert [spec.name for spec in specs] == [*AGENT14_OWN_TOOLS, *SHARED_TOOLS, "submit_report"]


def test_agent13_property_count_is_the_measured_one_and_union_is_what_binds(tmp_path):
    """Agent 13 fits the 60-property ceiling (44 measured) and the 22-optional margin (21). What it does
    NOT fit is `union` at 14: it needs 15, so one tool is downgraded for that reason alone. Asserting the
    property count alone would therefore have missed the constraint that actually binds."""
    specs = specs_of(_agent13_requests(tmp_path))
    assert total_properties(specs) == AGENT13_PROPERTIES
    would_be = strict_budget(all_strict(specs))
    assert (would_be.strict_tools, would_be.optional, would_be.union,
            would_be.properties) == AGENT13_IF_ALL_STRICT
    assert would_be.properties <= STRICT_MAX_PROPERTIES, "agent 13 was built to fit the ceiling"
    assert would_be.optional <= STRICT_MAX_OPTIONAL
    assert would_be.union > STRICT_MAX_UNION, "the union margin is the constraint that binds here"
    assert would_be.fits is False
    budget = strict_budget(specs)
    assert budget.non_strict == AGENT13_NON_STRICT
    assert "submit_report" not in budget.non_strict
    assert budget.union <= STRICT_MAX_UNION and budget.properties <= STRICT_MAX_PROPERTIES
    assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.properties)
    assert strict_map(specs)["submit_report"] is True


def test_agent14_sends_every_tool_strict(tmp_path):
    """Agent 14 is the only agent of waves 7-8 that downgrades nothing. Pinned so a new tool, or a wider
    schema on an existing one, fails here rather than at the first live call."""
    specs = specs_of(_agent14_requests(tmp_path))
    assert total_properties(specs) == AGENT14_PROPERTIES
    budget = strict_budget(specs)
    assert budget.non_strict == AGENT14_NON_STRICT
    assert (budget.strict_tools, budget.optional, budget.union,
            budget.properties) == AGENT14_IF_ALL_STRICT
    assert budget.properties <= STRICT_MAX_PROPERTIES
    assert budget.union <= STRICT_MAX_UNION
    assert budget.optional <= STRICT_MAX_OPTIONAL
    assert budget.fits
    assert all(spec.strict for spec in specs), [s.name for s in specs if not s.strict]


def test_agent14_schema_bytes_against_the_advisory_ceiling(tmp_path):
    """18.24's byte ceiling is advisory, and agent 14 sits close to it: 9,232 of 10,000. The margin is
    pinned so the next schema change shows up as a number here."""
    specs = specs_of(_agent14_requests(tmp_path))
    budget = strict_budget(specs)
    assert budget.schema_chars == AGENT14_SCHEMA_CHARS
    assert budget.schema_chars <= STRICT_MAX_SCHEMA_CHARS
    assert STRICT_MAX_SCHEMA_CHARS - budget.schema_chars < 1_000, (
        "agent 14 is within 1,000 bytes of the advisory ceiling; adding a tool will cross it"
    )


@pytest.mark.parametrize(
    "requests_of, expected",
    [(_agent13_requests, AGENT13_NON_STRICT), (_agent14_requests, AGENT14_NON_STRICT)],
    ids=["agent13_pathways", "agent14_trials"],
)
def test_the_downgrade_set_is_exactly_these_tools(tmp_path, requests_of, expected):
    specs = specs_of(requests_of(tmp_path))
    assert [spec.name for spec in specs if not spec.strict] == expected


@pytest.fixture
def submit_tools_13_and_14() -> dict[str, Tool]:
    """The real submit_report tools of agents 13 and 14, built with fake dependencies."""
    from bioagents.agents import pathway_analyst as pw
    from bioagents.agents import trials_analyst as tr
    from bioagents.pathways.tools import PathwayLedger

    agent13 = pw.make_submit_report_tool(
        RetrievalSession(), pw._RunState(), PathwayLedger(), [], search_ran=lambda: True
    )
    agent14 = tr.make_submit_report_tool(
        RetrievalSession(), tr._RunOutputs(), [], searched=lambda: True, evidence=tr._RunEvidence()
    )
    return {"agent13": agent13, "agent14": agent14}


@pytest.mark.parametrize("agent", ["agent13", "agent14"])
def test_the_submit_report_tool_of_13_and_14_is_critical_and_advertised_strict(
    submit_tools_13_and_14, agent
):
    tool = submit_tools_13_and_14[agent]
    assert tool.critical is True, "mark submit_report critical=True so specs() keeps it strict first"
    (advertised,) = registry_of(tool).specs()
    assert advertised.name == "submit_report"
    assert advertised.strict is True


def test_without_critical_agent13_would_send_submit_report_non_strict(monkeypatch, tmp_path):
    """The proof that agent 13's strict assertions are load-bearing: with `critical=True` removed from the
    factory, the request the loop actually sends carries submit_report NON-strict - the wave-6 bug, on the
    agent that has to downgrade something."""
    from bioagents.agents import pathway_analyst as pw

    real = pw.make_submit_report_tool
    monkeypatch.setattr(
        pw, "make_submit_report_tool",
        lambda *args, **kwargs: real(*args, **kwargs).model_copy(update={"critical": False}),
    )
    specs = specs_of(_agent13_requests(tmp_path))
    assert strict_map(specs)["submit_report"] is False
    assert "submit_report" in [spec.name for spec in specs if not spec.strict]


def agent14_registry(critical: bool = True) -> ToolRegistry:
    """Agent 14's real registry, built by the agent's own `_registry` with fake dependencies."""
    from bioagents.agents import trials_analyst as tr
    from bioagents.trials.tools import make_trials_tools

    http = trials_client()
    try:
        tools, _ledger = make_trials_tools(http)
    finally:
        http.close()
    registry = tr._registry(
        tools, outputs=tr._RunOutputs(), evidence=tr._RunEvidence(), searched=threading.Event(),
        sink=[], conn_factory=no_database, embedder=FakeEmbedder(), session=RetrievalSession(),
        settings=Settings(),
    )
    if critical:
        return registry
    # Rebuild with the flag cleared, which is the state wave 6 shipped three agents in.
    return registry_of(*[
        registry.get(spec.name).model_copy(update={"critical": False})  # type: ignore[union-attr]
        if spec.name == "submit_report" else registry.get(spec.name)  # type: ignore[arg-type]
        for spec in registry.specs()
    ])


def test_agent14_submit_report_survives_every_downgrade_step():
    """Agent 14 downgrades nothing today, so the live request cannot show the `critical` flag doing work.
    `next_downgrade` can: it is what the grammar fallback drops next, and submit_report is never offered."""
    registry = agent14_registry()
    forced: list[str] = []
    for _ in range(50):
        drop = registry.next_downgrade(forced)
        if drop is None:
            break
        assert drop.name != "submit_report", "the grammar fallback must never drop the critical tool"
        forced.append(drop.name)
        assert strict_map(registry.specs(forced))["submit_report"] is True
    else:
        pytest.fail("next_downgrade never ran out of non-critical tools")
    assert len(forced) == 10, forced  # every other tool was offered up first
    assert [spec.name for spec in registry.specs(forced) if spec.strict] == ["submit_report"]


def test_the_critical_flag_is_what_protects_agent14_submit_report():
    """Proof the assertion above is not free: with `critical` cleared, the same walk offers submit_report
    up like any other tool and nothing is left strict at the end."""
    mutated = agent14_registry(critical=False)
    forced: list[str] = []
    while (drop := mutated.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    assert "submit_report" in forced
    assert [spec.name for spec in mutated.specs(forced) if spec.strict] == []
    with pytest.raises(AssertionError):  # and the guarantee the test above asserts is gone
        assert "submit_report" not in forced


# ---------------------------------------------------------------- agent 17 (contract 19.4, piece 9.4A)
# Added by the piece 9.4 test-writer: `test_every_agent_with_an_agentic_layer_is_covered_by_this_file` named
# experiment_designer once its loop landed. Its critical tool is `submit_plan`, not `submit_report`, so the
# generic per-agent checks above (keyed to submit_report) cannot be reused as they are.

AGENT17_QUESTION = "Knocking down TREM2 reduces phagocytosis of pHrodo beads by human iPSC-derived microglia."
AGENT17_OWN_TOOLS = (
    "effect_size_convert", "power_sample_size", "rnaseq_power_approx", "plate_layout", "controls_checklist",
)
AGENT17_SHARED_TOOLS = ("vector_search", "get_chunk", "dossier_lookup")


def agent17_run(script: list[Any]) -> tuple[FakeLLMClient, Any]:
    """Run agent 17 end to end on a scripted fake LLM; no network, no database, no real key."""
    from bioagents.agents import experiment_designer as ed

    llm = FakeLLMClient(list(script))
    report = ed.design_experiment(
        llm, no_database, FakeEmbedder(), AGENT17_QUESTION, settings=Settings(), session=RetrievalSession(),
        logger=StepLogger("strict-budget-agent17", [MemorySink()]),
    )
    return llm, report


def _agent17_requests(tmp_path: Path) -> list[LLMRequest]:
    return agent17_run([text_response("stopping here")])[0].requests


def test_agent17_registry_tools_are_the_expected_ones(tmp_path):
    specs = specs_of(_agent17_requests(tmp_path))
    assert [spec.name for spec in specs] == ["submit_plan", *AGENT17_OWN_TOOLS, *AGENT17_SHARED_TOOLS]


def test_agent17_fits_with_submit_plan_strict(tmp_path):
    specs = specs_of(_agent17_requests(tmp_path))
    budget = strict_budget(specs)
    assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.properties)
    assert strict_map(specs)["submit_plan"] is True, "submit_plan must be strict (critical)"
    assert "submit_plan" not in budget.non_strict


# Measured 2026-11-07 on the merge of piece 9.4A (dd83ad1). If nothing were downgraded agent 17 would be over
# THREE margins at once: union 15 > 14, properties 69 > 60, schema chars 15,803 > 10,000. specs() therefore
# sends six of its nine tools non-strict on every call, including power_sample_size and vector_search; only
# submit_plan, effect_size_convert and rnaseq_power_approx stay strict (45 properties, 9,826 chars).
# Arguments are still validated in code (rule 4); this is a loss of API-side enforcement, reported, not a hole.
AGENT17_PROPERTIES = 69
AGENT17_IF_ALL_STRICT = (9, 10, 15, AGENT17_PROPERTIES)
AGENT17_SENT = (3, 5, 8, 45)
AGENT17_NON_STRICT = [
    "power_sample_size", "plate_layout", "controls_checklist", "vector_search", "get_chunk", "dossier_lookup",
]


def test_agent17_measured_surface_and_downgrade_set(tmp_path):
    specs = specs_of(_agent17_requests(tmp_path))
    assert total_properties(specs) == AGENT17_PROPERTIES
    would_be = strict_budget(all_strict(specs))
    assert (would_be.strict_tools, would_be.optional, would_be.union,
            would_be.properties) == AGENT17_IF_ALL_STRICT
    assert would_be.union > STRICT_MAX_UNION and would_be.properties > STRICT_MAX_PROPERTIES
    assert would_be.schema_chars > STRICT_MAX_SCHEMA_CHARS
    assert would_be.fits is False
    budget = strict_budget(specs)
    assert budget.non_strict == AGENT17_NON_STRICT
    assert (budget.strict_tools, budget.optional, budget.union, budget.properties) == AGENT17_SENT
    assert budget.schema_chars <= STRICT_MAX_SCHEMA_CHARS
    assert budget.fits


def agent17_registry() -> ToolRegistry:
    """Agent 17's real registry, built by the agent's own `_registry` with fake dependencies."""
    from datetime import UTC, datetime

    from bioagents.agents import experiment_designer as ed

    return ed._registry(
        no_database, FakeEmbedder(), RetrievalSession(), Settings(), ed.DesignOutputs(), threading.Event(), [],
        AGENT17_QUESTION, StepLogger("strict-budget-agent17", [MemorySink()]), time.monotonic,
        lambda: datetime(2026, 11, 7, tzinfo=UTC),
    )


def test_agent17_submit_plan_survives_every_downgrade_step():
    """Walk `next_downgrade` (what the grammar fallback drops next) to exhaustion: submit_plan is never
    offered, and is the only strict tool left at the end."""
    registry = agent17_registry()
    forced: list[str] = []
    for _ in range(50):
        drop = registry.next_downgrade(forced)
        if drop is None:
            break
        assert drop.name != "submit_plan"
        forced.append(drop.name)
        assert strict_map(registry.specs(forced))["submit_plan"] is True
    else:
        pytest.fail("next_downgrade never ran out of non-critical tools")
    assert [spec.name for spec in registry.specs(forced) if spec.strict] == ["submit_plan"]


def test_the_critical_flag_is_what_protects_agent17_submit_plan():
    """Non-vacuity. submit_plan is registered first, so at build time it wins the budget race with or
    without the flag (measured: clearing it changes nothing in the first request). What the flag decides is
    the grammar fallback: with `critical` cleared, the same walk offers submit_plan up like any other tool."""
    registry = agent17_registry()
    # `_without_critical` above is keyed to submit_report, so the flag is cleared on submit_plan here.
    mutated = registry_of(*[
        registry.get(spec.name).model_copy(update={"critical": False})  # type: ignore[union-attr]
        if spec.name == "submit_plan" else registry.get(spec.name)  # type: ignore[arg-type]
        for spec in registry.specs()
    ])
    assert mutated.get("submit_plan").critical is False  # type: ignore[union-attr]
    assert strict_map(mutated.specs()) == strict_map(registry.specs())  # build time: no difference
    forced: list[str] = []
    while (drop := mutated.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    assert "submit_plan" in forced
    assert [spec.name for spec in mutated.specs(forced) if spec.strict] == []


def test_agent17_submit_plan_is_critical_and_advertised_strict():
    from bioagents.agents import experiment_designer as ed

    tool = ed.make_submit_plan_tool(ed.DesignOutputs(), RetrievalSession(), [], searched=lambda: True,
                                    question=AGENT17_QUESTION)
    assert tool.critical is True, "mark submit_plan critical=True so specs() keeps it strict first"
    (advertised,) = registry_of(tool).specs()
    assert advertised.name == "submit_plan"
    assert advertised.strict is True


# ---------------------------------------------------------------- the hole itself: an uncovered agent


# Every agent module with an agentic layer must be checked by this file. Agent 13 or 14 landing without
# being added here is the hole that let agents 5, 6, 10, 11 and 12 slip through, so it is a test failure.
AGENTS_COVERED_HERE = {
    "ingestion", "literature_qa", "genomic_analyst", "structure_validator", "variant_interpreter",
    "transcript_analyst", "singlecell_analyst", "docking_agent", "medchem", "target_prioritiser",
    "pathway_analyst", "trials_analyst", "experiment_designer",
}
# Looping modules deliberately checked elsewhere, with the reason. Not a place to park a fleet agent.
AGENTS_COVERED_ELSEWHERE = {
    # Not a fleet agent: a code-driven chain of agents 7-9 whose one narrative loop and its critical
    # submit_report are checked against 15.13 in tests/agents/test_gene_profile.py.
    "gene_profile",
}


def _agent_modules_with_a_loop() -> set[str]:
    """Agent modules that run the shared loop, read from the source rather than from a list here."""
    package = Path(bioagents.agents.__file__).parent
    return {
        path.stem for path in sorted(package.glob("*.py"))
        if "run_agent(" in path.read_text(encoding="utf-8")
    }


def test_every_agent_with_an_agentic_layer_is_covered_by_this_file():
    with_a_loop = _agent_modules_with_a_loop()
    assert len(with_a_loop) >= 10, f"the probe found too few looping agents: {sorted(with_a_loop)}"
    uncovered = with_a_loop - AGENTS_COVERED_HERE - AGENTS_COVERED_ELSEWHERE
    assert not uncovered, (
        f"these agents run the loop but no test in tests/tools/test_strict_budget.py checks their "
        f"strict-tool budget: {sorted(uncovered)}. Add a per-agent case (and its measured property "
        "count) here; do not add them to AGENTS_COVERED_ELSEWHERE without a reason."
    )
    stale = (AGENTS_COVERED_HERE | AGENTS_COVERED_ELSEWHERE) - with_a_loop
    assert not stale, f"these modules no longer run the loop: {sorted(stale)}"


def test_each_covered_agent_is_actually_exercised_here():
    """Guard against the list above drifting into a promise: each covered agent must be named by a
    helper or an import in this file, not only inside AGENTS_COVERED_HERE."""
    source = Path(__file__).read_text(encoding="utf-8")
    for module in sorted(AGENTS_COVERED_HERE):
        assert source.count(module) >= 2, (
            f"{module} is listed as covered but appears only in the list: add a per-agent case"
        )


# BEGIN agent 18 (hypothesis_critic, piece 9.4B) -- added by the agent-18 test-writer as a separate block
# so it merges cleanly beside the agent-17 block. The critic's registry is submit_critique (critical) plus
# its seven check tools (contract 19.2) plus vector_search and get_chunk.
# ======================================================================================================

AGENT18_CLAIM = "APOE4 carriers show higher amyloid PET signal than non-carriers."
AGENT18_TOOLS = (
    "submit_critique", "check_retraction", "recompute_p", "grim_check", "adjust_pvalues",
    "tier_and_wording_audit", "check_independence", "find_contradicting_evidence", "vector_search", "get_chunk",
)


class _Agent18PrefetchConn:
    """The critic opens one connection before the loop even for an uncited claim; nothing is queried."""

    def cursor(self) -> Any:
        raise AssertionError("a strict-budget test must not query the database")

    def close(self) -> None:
        return None


def agent18_run(script: list[Any]) -> tuple[FakeLLMClient, Any]:
    """Run agent 18 end to end on a scripted fake LLM; Crossref/Europe PMC refuse, no database queries."""
    from bioagents.agents import hypothesis_critic as hc
    from bioagents.critic.retraction import critic_http_client

    llm = FakeLLMClient(list(script))
    http = critic_http_client(transport=httpx.MockTransport(deny_network), min_interval_s=0.0,
                              sleep=lambda _seconds: None)
    try:
        report = hc.critique(
            llm, _Agent18PrefetchConn, FakeEmbedder(), AGENT18_CLAIM,
            settings=Settings(ncbi_email="tester@example.org"), session=RetrievalSession(),
            logger=StepLogger("strict-budget-agent18", [MemorySink()]), critic_http=http,
        )
    finally:
        http.close()
    return llm, report


def _agent18_requests(tmp_path: Path) -> list[LLMRequest]:
    return agent18_run([text_response("stopping here")])[0].requests


def agent18_registry(critical: bool = True) -> ToolRegistry:
    """Agent 18's real registry, built by the agent's own `_registry` with fake dependencies."""
    from bioagents.agents import hypothesis_critic as hc
    from bioagents.critic.retraction import RetractionChecker, critic_http_client
    from bioagents.critic.tools import make_critic_tools

    http = critic_http_client(transport=httpx.MockTransport(deny_network), min_interval_s=0.0,
                              sleep=lambda _seconds: None)
    session = RetrievalSession()
    critic_tools, _record = make_critic_tools(
        checker=RetractionChecker(http, mailto=None), conn_factory=no_database, embedder=FakeEmbedder(),
        session=session, settings=Settings(),
    )
    registry = hc._registry(
        critic_tools, log=hc._RunLog(), context=None, sink=[], conn_factory=no_database,  # type: ignore[arg-type]
        embedder=FakeEmbedder(), session=session, settings=Settings(),
    )
    if critical:
        return registry
    return registry_of(*[
        registry.get(spec.name).model_copy(update={"critical": False})  # type: ignore[union-attr]
        if spec.name == "submit_critique" else registry.get(spec.name)  # type: ignore[arg-type]
        for spec in registry.specs()
    ])


def test_agent18_registry_fits_with_submit_critique_strict(tmp_path):
    llm, report = agent18_run([text_response("stopping here")])
    assert report.status == "error"  # ended its turn without a critique; terminal, not a crash
    specs = specs_of(llm.requests)
    assert [spec.name for spec in specs] == list(AGENT18_TOOLS)
    budget = strict_budget(specs)
    assert budget.fits, (budget.strict_tools, budget.optional, budget.union, budget.properties)
    assert budget.properties <= STRICT_MAX_PROPERTIES, ("properties", budget.properties)
    assert budget.optional <= STRICT_MAX_OPTIONAL, ("optional", budget.optional)
    assert budget.union <= STRICT_MAX_UNION, ("union", budget.union)
    assert strict_map(specs)["submit_critique"] is True, "submit_critique must be strict (critical)"
    assert "submit_critique" not in budget.non_strict


def test_agent18_measured_surface_sends_every_tool_strict(tmp_path):
    """Measured 2026-11-07 on this branch: 47 properties of 60, 8 optional, 7 union, nothing downgraded --
    and 9,989 strict-schema bytes, 11 under the advisory 10,000 of 18.24. Pinned so the next field added to
    any critic tool shows up here as a number (agent 6 was refused live at 57 properties, 18.44 item 3)."""
    specs = specs_of(_agent18_requests(tmp_path))
    assert total_properties(specs) == AGENT18_PROPERTIES
    budget = strict_budget(specs)
    assert budget.non_strict == AGENT18_NON_STRICT == []
    assert (budget.strict_tools, budget.optional, budget.union, budget.properties) == AGENT18_IF_ALL_STRICT
    assert budget.schema_chars == AGENT18_SCHEMA_CHARS
    assert budget.schema_chars <= STRICT_MAX_SCHEMA_CHARS
    assert all(spec.strict for spec in specs), [s.name for s in specs if not s.strict]


AGENT18_PROPERTIES = 47
AGENT18_IF_ALL_STRICT = (10, 8, 7, AGENT18_PROPERTIES)
AGENT18_NON_STRICT: list[str] = []
AGENT18_SCHEMA_CHARS = 9_989


def test_agent18_submit_critique_is_critical_and_advertised_strict():
    from bioagents.agents import hypothesis_critic as hc

    tool = hc.make_submit_critique_tool(None, [])  # type: ignore[arg-type]  # context is read only at run time
    assert tool.critical is True, "mark submit_critique critical=True so specs() keeps it strict first"
    (advertised,) = registry_of(tool).specs()
    assert advertised.name == "submit_critique" and advertised.strict is True


def test_agent18_submit_critique_survives_every_downgrade_step():
    registry = agent18_registry()
    forced: list[str] = []
    for _ in range(50):
        drop = registry.next_downgrade(forced)
        if drop is None:
            break
        assert drop.name != "submit_critique", "the grammar fallback must never drop the critical tool"
        forced.append(drop.name)
        assert strict_map(registry.specs(forced))["submit_critique"] is True
    else:
        pytest.fail("next_downgrade never ran out of non-critical tools")
    assert [spec.name for spec in registry.specs(forced) if spec.strict] == ["submit_critique"]


def test_the_critical_flag_is_what_protects_agent18_submit_critique():
    """Non-vacuity: with `critical` cleared, the same walk offers submit_critique up like any other tool."""
    mutated = agent18_registry(critical=False)
    forced: list[str] = []
    while (drop := mutated.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    assert "submit_critique" in forced
    assert [spec.name for spec in mutated.specs(forced) if spec.strict] == []


AGENTS_COVERED_HERE.add("hypothesis_critic")

# END agent 18 (hypothesis_critic) block


# BEGIN agent 19 (orchestrator, piece 9.5) -- added by the agent-19 test-writer as a separate block.
# Agent 19 runs the shared loop twice per report, each time with a one-tool registry: `submit_plan` (planning)
# and `submit_draft` (drafting), both critical. Its routing call is a direct request with one strict tool,
# `route_question`. The live requests come from a full `write_report` run on the fakes in
# tests/agents/test_orchestrator.py (no network, no database, no real key).
# ======================================================================================================

# Measured 2026-11-07 on the merge of piece 9.5 (b6030c4): SubmitPlanInput has 2 top-level properties plus the 9
# of PlanTaskInput; SubmitDraftInput has 3 plus the 2 of DraftTopic. Every field is required, so no optional or
# union cost.
AGENT19_SUBMIT_PLAN_PROPERTIES = 11
AGENT19_SUBMIT_DRAFT_PROPERTIES = 5


def agent19_tools() -> dict[str, Tool]:
    from bioagents.agents import orchestrator

    return {"submit_plan": orchestrator.make_submit_plan_tool([]),
            "submit_draft": orchestrator.make_submit_draft_tool([])}


@pytest.mark.parametrize("name, properties", [("submit_plan", AGENT19_SUBMIT_PLAN_PROPERTIES),
                                              ("submit_draft", AGENT19_SUBMIT_DRAFT_PROPERTIES)])
def test_agent19_submit_tools_are_critical_strict_and_measured(name, properties):
    tool = agent19_tools()[name]
    assert tool.critical is True, f"mark {name} critical=True so specs() keeps it strict first"
    (advertised,) = registry_of(tool).specs()
    assert advertised.name == name and advertised.strict is True
    assert property_cost(advertised.input_schema) == properties
    budget = strict_budget([advertised])
    assert (budget.strict_tools, budget.optional, budget.union, budget.properties) == (1, 0, 0, properties)
    assert budget.fits and budget.non_strict == []


def test_agent19_route_question_tool_is_strict_and_tiny():
    from bioagents.agents import orchestrator

    spec = orchestrator._route_tool_spec()
    assert spec.strict is True and property_cost(spec.input_schema) == 1
    assert strict_budget([spec]).fits


def test_agent19_live_requests_send_every_tool_strict(tmp_path, monkeypatch):
    """Through the real entry point: routing, planning (two calls) and drafting (two calls); every request fits
    and its one tool is strict."""
    from tests.agents.test_orchestrator import HAPPY_DRAFT, HAPPY_PLAN, LIT_Q, World, end, route

    world = World(tmp_path, monkeypatch, [route("orchestrate"), HAPPY_PLAN, end(), HAPPY_DRAFT, end()])
    report = world.run(LIT_Q)
    assert report.status == "ok", report.message
    names = [[spec.name for spec in request.tools] for request in world.fake.requests]
    assert names == [["route_question"], ["submit_plan"], ["submit_plan"], ["submit_draft"], ["submit_draft"]]
    for request in world.fake.requests:
        specs = list(request.tools)
        budget = strict_budget(specs)
        assert budget.fits and budget.non_strict == [], (budget.optional, budget.union, budget.properties)
        assert all(spec.strict for spec in specs)


def test_the_critical_flag_is_what_protects_agent19_submit_tools():
    """Non-vacuity: a one-tool registry has nothing to downgrade but the tool itself; with `critical` cleared
    the grammar fallback offers it up, with the flag set it never does."""
    for tool in agent19_tools().values():
        assert registry_of(tool).next_downgrade([]) is None
        cleared = registry_of(tool.model_copy(update={"critical": False}))
        drop = cleared.next_downgrade([])
        assert drop is not None and drop.name == tool.name


AGENTS_COVERED_HERE.add("orchestrator")

# END agent 19 (orchestrator) block
