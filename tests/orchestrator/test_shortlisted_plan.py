"""Agent 19 asking the router which specialists a question needs, and timing what it then does.

The world is `tests.agents.test_orchestrator.World`, so the report runs through the real routing, plan
and draft loops, the real budget and the real guards; only the model, the specialists and the two
reference queries are fakes.
"""
from __future__ import annotations

import json
from typing import Any

from bioagents.agents import orchestrator as orch
from tests.agents.test_orchestrator import (
    HAPPY_DRAFT,
    World,
    draft,
    end,
    plan,
    ptask,
    shortlist,
)


def shortlisted_world(tmp_path: Any, monkeypatch: Any, *agents: str, tasks: list[dict[str, Any]],
                      **kw: Any) -> World:
    script = [plan(*tasks), end(),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end()]
    return World(tmp_path, monkeypatch, script, shortlisted=shortlist(*agents),
                 ids={"literature_qa": [2], "variant": [4]}, **kw)


def plan_payload(world: World) -> dict[str, Any]:
    return json.loads(world.fake.requests[0].messages[0].content)


def test_the_planner_is_told_which_specialists_the_question_needs(tmp_path, monkeypatch) -> None:
    w = shortlisted_world(tmp_path, monkeypatch, "literature_qa", "variant",
                          tasks=[ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")])
    report = w.run()
    assert report.status == "ok"
    assert plan_payload(w)["specialists_you_may_use"] == ["literature_qa", "variant"]
    # Two shortlisted specialists, so at most two tasks: a third would ask one of them twice.
    assert plan_payload(w)["max_tasks"] == 2
    assert w.agents_called == ["literature_qa", "variant", "critique"]
    assert report.specialist_shortlist == ["literature_qa", "variant"]
    assert report.shortlist_reason


def test_a_plan_naming_a_specialist_outside_the_shortlist_is_sent_back_to_the_planner(
        tmp_path, monkeypatch) -> None:
    script = [plan(ptask("trials", "What trials target TREM2?", topic="Trials")),  # not shortlisted
              plan(ptask()),                                                       # the fix
              end(), HAPPY_DRAFT, end()]
    w = World(tmp_path, monkeypatch, script, shortlisted=shortlist("literature_qa", "variant"),
              ids={"literature_qa": [1, 2, 5]})
    report = w.run()
    assert w.agents_called == ["literature_qa", "critique"]
    assert report.status == "ok"
    failures = [r for r in w.sink.records if r.kind == "tool" and r.name == "submit_plan"]
    assert any("plan tasks only for those specialists" in json.dumps(r.output) for r in failures)


def test_an_unnarrowed_shortlist_leaves_every_specialist_plannable(tmp_path, monkeypatch) -> None:
    """The accepted twin: with no usable shortlist the planner may still name any plannable specialist."""
    script = [plan(ptask("trials", "What trials target TREM2?", topic="Trials")), end(),
              draft(topics=[("Trials", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, shortlisted=end(), ids={"trials": [2]})
    report = w.run()
    assert w.agents_called == ["trials", "critique"] and report.status == "ok"
    assert "specialists_you_may_use" not in plan_payload(w)
    assert plan_payload(w)["max_tasks"] == orch.plan_task_cap(w.settings)
    assert report.specialist_shortlist == []


def test_a_report_carries_its_wall_clock_and_the_phases_inside_it(tmp_path, monkeypatch) -> None:
    w = shortlisted_world(tmp_path, monkeypatch, "literature_qa",
                          tasks=[ptask()])
    report = w.run()
    assert report.status == "ok" and report.wall_clock_s > 0
    # Every phase an orchestrated report goes through, each measured, longest first. `route` is there
    # even when code alone decided the route, which is a measurement of that: no call, no time.
    assert set(report.phase_seconds) == {"route", "shortlist", "plan", "specialists", "draft", "review",
                                         "render"}
    assert list(report.phase_seconds.values()) == sorted(report.phase_seconds.values(), reverse=True)
    assert sum(report.phase_seconds.values()) <= report.wall_clock_s
    step = next(r for r in w.sink.records if r.kind == "guard" and r.name == "report")
    assert step.output["wall_clock_s"] == report.wall_clock_s
    assert step.output["phase_seconds"] == report.phase_seconds


def test_a_run_without_a_shared_client_pool_prefetches_nothing(tmp_path, monkeypatch) -> None:
    """The gate that keeps a test, and this benchmark, off the network: no pool, no prefetch.

    `World` builds `Deps` with no pool, as every test here does. If the prefetch ran anyway it would
    build its own clients and really fetch TREM2 from HGNC, Open Targets, Reactome, ChEMBL and STRING.
    """
    started: list[Any] = []
    monkeypatch.setattr(orch.GenePrefetch, "start", lambda self, genes, **kw: started.append(genes) or ())
    w = shortlisted_world(tmp_path, monkeypatch, "literature_qa", tasks=[ptask()])
    report = w.run()
    assert report.status == "ok" and started == []
    # Nothing started because there is no pool -- not because the question names no gene.
    assert w.env.deps.http is None and orch.genes_in_question(report.question)


def test_the_genes_a_question_names_are_the_ones_prefetched() -> None:
    assert orch.genes_in_question("Do TREM2 variants matter in APOE carriers?") == ("TREM2", "APOE")
    assert orch.genes_in_question("What about it?") == ()
    assert len(orch.genes_in_question("TREM2 APOE MAPT APP SNCA")) == orch.MAX_PREFETCH_GENES
