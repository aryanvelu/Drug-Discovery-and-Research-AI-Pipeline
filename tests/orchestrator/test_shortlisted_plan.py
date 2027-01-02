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


def test_a_narrowed_report_says_which_specialists_were_never_planned(tmp_path, monkeypatch) -> None:
    """A specialist that was never planned produces no findings and no line of its own, so it says so."""
    w = shortlisted_world(tmp_path, monkeypatch, "literature_qa", tasks=[ptask()])
    report = w.run()
    assert report.status == "ok" and report.markdown_path is not None
    saved = report.markdown_path.read_text(encoding="utf-8")
    line = next(item for item in report.not_completed if item.startswith("Not planned ("))
    assert "narrowed to literature_qa before planning" in line
    assert "These specialists cover the question." in line  # the router's own reason, as it gave it
    for never_planned in ("trials", "targets", "genomics"):
        assert never_planned in line
    assert "literature_qa" not in line.split("):")[0]      # the one that did run is not in the list
    assert line in saved                                    # and the reader of the file sees it


def test_an_unnarrowed_report_says_nothing_about_narrowing(tmp_path, monkeypatch) -> None:
    """The accepted twin: no shortlist, no disclosure -- the fleet was not narrowed, so nothing is owed."""
    script = [plan(ptask()), end(), HAPPY_DRAFT, end()]
    w = World(tmp_path, monkeypatch, script, shortlisted=end(), ids={"literature_qa": [1, 2, 5]})
    report = w.run()
    assert report.status == "ok"
    assert not [item for item in report.not_completed if item.startswith("Not planned (")]


def test_a_cloud_gpu_task_is_still_listed_when_its_specialist_was_not_shortlisted(
        tmp_path, monkeypatch) -> None:
    """The planner is told to list GPU work so the report discloses it; the shortlist must not hide it."""
    script = [plan(ptask(), ptask("structure", "Model the TREM2-DAP12 complex", topic="Structure",
                                  gpu=True)),
              end(), HAPPY_DRAFT, end()]
    w = World(tmp_path, monkeypatch, script, shortlisted=shortlist("literature_qa"),
              ids={"literature_qa": [1, 2, 5]})
    report = w.run()
    assert report.status == "ok"                      # the plan was accepted first time, not sent back
    assert w.agents_called == ["literature_qa", "critique"]   # and nothing was run on a GPU that is absent
    assert any("needs a cloud GPU" in item for item in report.not_completed)
    failures = [r for r in w.sink.records if r.kind == "tool" and r.name == "submit_plan"]
    assert not any("plan tasks only for those specialists" in json.dumps(r.output) for r in failures)


def test_a_report_purges_the_source_cache_rows_past_their_lifetime(tmp_path, monkeypatch) -> None:
    """Nothing else deletes a row: the lifetime only hides one from a read."""
    class Cache:
        ttl_s = 60.0
        available = True

        def __init__(self) -> None:
            self.purges = 0

        def purge_expired(self) -> int:
            self.purges += 1
            return 2

    cache = Cache()
    monkeypatch.setattr(orch, "pooled_source_cache", lambda *a, **k: cache)
    monkeypatch.setattr(orch, "install_source_caches", lambda deps, db: ())
    monkeypatch.setattr(orch.GenePrefetch, "start", lambda self, genes, **kw: ())
    w = shortlisted_world(tmp_path, monkeypatch, "literature_qa", tasks=[ptask()])
    report = w.run()
    assert report.status == "ok" and cache.purges == 1
    record = next(r for r in w.sink.records if r.kind == "guard" and r.name == "source_cache_purge")
    assert record.output["rows_deleted"] == 2 and record.inputs["ttl_s"] == 60.0


def test_a_run_with_no_source_cache_purges_nothing(tmp_path, monkeypatch) -> None:
    """The accepted twin: a run that installed no cache (no pool) has nothing to purge and says nothing."""
    w = shortlisted_world(tmp_path, monkeypatch, "literature_qa", tasks=[ptask()])
    report = w.run()
    assert report.status == "ok"
    assert not [r for r in w.sink.records if r.name == "source_cache_purge"]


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
