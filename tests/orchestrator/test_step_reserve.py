"""Agent 19's step reserve (live run 0a93da76-aa5b-4300-be7b-c68f5877d613: $0.25 spent, but the 40-step limit was
reached by the specialists, so drafting and agent 18's review never started).

Once the steps used, plus the most any specialist of the report has used, would pass report_max_steps minus
Settings.report_review_reserve_steps (UNCALIBRATED, 12), no further planned specialist starts; it is listed under
Not completed, naming the step reserve, and drafting and review still run. The planner is told how many fit.

No network, no database, no real model.
"""
from __future__ import annotations

import json
from typing import Any

from bioagents.agents import orchestrator as orch
from bioagents.agents.orchestrator import Budget, BudgetExceeded
from bioagents.config import Settings
from bioagents.llm.fake import text_response
from bioagents.llm.types import LLMRequest, Message, Usage
from tests.agents.test_orchestrator import HAIKU, World, draft, end, plan, ptask, refusal, result

STEPS_EACH = 8

FOUR_TASKS = plan(
    ptask(),
    ptask("variant", "Summarise ClinVar evidence for TREM2 R47H.", topic="Variants"),
    ptask("dock", "Dock CCO against TREM2 5ELI with local AutoDock Vina.", topic="Docking", smiles=["CCO"]),
    ptask("targets", "Rank Open Targets evidence for Alzheimer disease.", topic="Targets"),
)
DRAFT = draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])])


def ok() -> Any:
    return text_response("ok", usage=Usage(input_tokens=1000, output_tokens=100))


def uses_steps(agent: str, ids: list[int], steps: int = STEPS_EACH) -> Any:
    """A scripted specialist that makes `steps` model calls through the report's budgeted client."""
    def behaviour(env: Any, task: Any) -> Any:
        try:
            for _ in range(steps):
                env.llm.complete(LLMRequest(model=HAIKU, system=agent, messages=[Message(role="user", content="x")]))
        except BudgetExceeded as exc:
            return result(agent, ids, status="error", error=f"BudgetExceeded: {exc}")
        return result(agent, ids, verdict="pass") if agent == "critique" else result(agent, ids)
    return behaviour


def world(tmp_path: Any, monkeypatch: Any, settings: Settings) -> World:
    script = [FOUR_TASKS, end()] + [ok() for _ in range(3 * STEPS_EACH)] + [DRAFT, end()] + \
             [ok() for _ in range(STEPS_EACH)]
    behaviours = {
        "literature_qa": uses_steps("literature_qa", [1, 2, 5]),
        "variant": uses_steps("variant", [4]),
        "dock": uses_steps("dock", [3]),
        "targets": uses_steps("targets", []),
        "critique": uses_steps("critique", []),
    }
    return World(tmp_path, monkeypatch, script, settings=settings, behaviours=behaviours)


# ====================================================================== the setting and the Budget


def test_the_setting_default_and_its_budget_field() -> None:
    assert Settings().report_review_reserve_steps == 12
    assert Budget.from_settings(Settings()).reserve_steps == 12


def test_a_planned_specialist_stops_once_the_projected_steps_pass_the_reserve() -> None:
    b = Budget.from_settings(Settings())  # 40 steps, reserve 12: room for planned specialists up to step 28
    b.note_specialist_steps(8)
    b.steps = 20                          # 20 + 8 = 28: not past
    assert b.before_specialist(keep_reserve=True) is None
    b.steps = 21                          # 21 + 8 = 29: past
    reason = b.before_specialist(keep_reserve=True)
    assert reason and "step reserve 12" in reason and "report_review_reserve_steps" in reason
    assert b.stop_reason is None          # not a budget stop
    assert b.before_specialist() is None  # the review is still allowed
    assert b.specialist_calls == 2


def test_a_zero_step_reserve_changes_nothing() -> None:
    b = Budget.from_settings(Settings(report_review_reserve_steps=0))
    b.note_specialist_steps(11)
    b.steps = 39
    assert b.before_specialist(keep_reserve=True) is None


def test_the_cost_reserve_still_works_and_names_its_setting() -> None:
    b = Budget.from_settings(Settings())
    # $0.66: past 1.00 - 0.35, with only 0 steps used. 1.32M prompt tokens at Haiku's above-100K rate of
    # $0.50/M (contract 20.2); the figure the reserve turns on is the $0.66, not the token count.
    b.after_call(HAIKU, Usage(input_tokens=1_320_000))
    reason = b.before_specialist(keep_reserve=True)
    assert reason and "report_review_reserve_usd" in reason and b.stop_reason is None


# ====================================================================== a scripted report


def test_the_fourth_specialist_is_skipped_and_drafting_and_review_still_run(tmp_path, monkeypatch) -> None:
    w = world(tmp_path, monkeypatch, Settings(reasoning_model=HAIKU))
    report = w.run()
    assert w.agents_called == ["literature_qa", "variant", "dock", "critique"]
    assert any(item.startswith("Targets (targets): not started") and "step reserve" in item
               and "drafting and review" in item for item in report.not_completed), report.not_completed
    assert report.status == "ok" and report.finalised and report.budget_stop_reason is None
    # the shortlist, planning, three specialists, the draft and the review
    assert report.steps_used == 1 + 2 + 3 * STEPS_EACH + 2 + STEPS_EACH
    assert report.steps_used <= 40
    assert len(w.fake.requests) == report.steps_used - 1  # the shortlist call is answered off-script


def test_without_the_step_reserve_the_review_is_starved(tmp_path, monkeypatch) -> None:
    """Non-vacuity: with no step reserve all four specialists run and the 40-step limit stops agent 18's review."""
    w = world(tmp_path, monkeypatch, Settings(reasoning_model=HAIKU, report_review_reserve_steps=0))
    # the fourth specialist's 8 calls come before the draft in this run
    w.fake = type(w.fake)([FOUR_TASKS, end()] + [ok() for _ in range(4 * STEPS_EACH)] + [DRAFT, end()]
                          + [ok() for _ in range(STEPS_EACH)])
    w.env = type(w.env)(**{**w.env.__dict__, "llm": w.fake})
    report = w.run()
    assert w.agents_called == ["literature_qa", "variant", "dock", "targets", "critique"]
    assert report.status == "budget_stopped" and "report_max_steps" in (report.budget_stop_reason or "")
    assert report.steps_used == 40


def test_the_cost_reserve_still_stops_specialists_in_a_report(tmp_path, monkeypatch) -> None:
    """A costly first specialist passes the cost reserve with few steps used: the cost reason is the one given."""
    def costly(env: Any, task: Any) -> Any:
        env.llm.complete(LLMRequest(model=HAIKU, system="s", messages=[Message(role="user", content="x")]))
        return result("literature_qa", [1, 2, 5])

    # $0.70 on Haiku as 1.4M prompt tokens at the above-100K rate of $0.50/M (contract 20.2): the test turns on
    # the spend passing 1.00 - 0.35 after one specialist, not on how many tokens that took.
    script = [FOUR_TASKS, end(), text_response("ok", usage=Usage(input_tokens=1_400_000)), DRAFT, end(), ok()]
    w = World(tmp_path, monkeypatch, script, settings=Settings(reasoning_model=HAIKU),
              behaviours={"literature_qa": costly, "critique": uses_steps("critique", [], steps=1)})
    report = w.run()
    assert w.agents_called == ["literature_qa", "critique"]
    assert any("Variants (variant): not started" in item and "report_review_reserve_usd" in item
               for item in report.not_completed), report.not_completed
    assert report.status == "ok" and report.cost_usd is not None and report.cost_usd <= 1.0


# ====================================================================== the planner is told


def test_the_planner_is_told_about_three_specialists_fit(tmp_path, monkeypatch) -> None:
    assert orch.specialist_calls_that_fit(Settings()) == 3
    w = World(tmp_path, monkeypatch, [refusal()])
    w.run()
    request = w.fake.requests[0]
    payload = json.loads(request.messages[0].content)
    assert payload["specialist_calls_that_fit"] == 3 and payload["review_reserve_model_calls"] == 12
    assert payload["max_tasks"] == 7  # the code limit is unchanged
    assert "specialist_calls_that_fit" in request.system and "6-11 model calls" in request.system
    (spec,) = [t for t in request.tools if t.name == "submit_plan"]
    assert "specialist_calls_that_fit" in spec.description


def test_the_hint_never_drops_below_one() -> None:
    assert orch.specialist_calls_that_fit(Settings(report_max_steps=10, report_review_reserve_steps=12)) == 1
