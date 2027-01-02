"""Contract 19.11, adversarially: agent 19 plans and writes on `Settings.report_model` (Sonnet), and a report keeps
at most MAX_REPORT_SENTENCES = 15 sentences. No network, database, key or real model.

Guarantees attacked:
- plan and draft requests carry report_model; the routing request carries agent_model; every request agent 18
  makes inside a report (the real critic loop, reached through the real adapter) carries critic_model (19.12);
- REPORT_MODEL in the environment overrides the default through load_settings;
- an unpriced report_model fails closed before any request;
- 15 sentences are accepted and 16 rejected by submit_draft (schema per list, shape check in total), and
  guard_sentences keeps 15 and removes the 16th with the new reason, for a draft and for the listing path;
- summary sentences count within the 15; the writer's prompt states 15; 15 <= MAX_REVIEW_STATEMENTS;
- Sonnet's cost and projection at $2/$10 with 0.1x cache reads and 1.25x writes;
- no request to Sonnet carries sampling parameters, thinking or tool_choice, at the request and SDK level.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anthropic
import pytest

from bioagents.agents import hypothesis_critic
from bioagents.agents import orchestrator as orch
from bioagents.agents.orchestrator import (
    DRAFT_SYSTEM,
    MAX_REPORT_SENTENCES,
    MAX_REVIEW_STATEMENTS,
    MAX_SUMMARY_SENTENCES,
    Budget,
    BudgetedLLM,
    BudgetExceeded,
    guard_sentences,
    listing_sections,
    make_submit_draft_tool,
)
from bioagents.config import Settings, load_settings
from bioagents.llm import AnthropicClient
from bioagents.llm.fake import FakeLLMClient
from bioagents.llm.types import LLMRequest, Message, Usage
from bioagents.orchestrator import adapters
from bioagents.orchestrator.models import call_cost_usd
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from tests.agents.test_orchestrator import (
    HAIKU,
    HAPPY_DRAFT,
    HAPPY_PLAN,
    LIT_Q,
    OPUS,
    RUN,
    SONNET,
    World,
    draft,
    end,
    lit,
    result,
    route,
    usage_response,
)
from tests.llm.conftest import FakeSDK

CTX = ToolContext(run_id=RUN)
LIMIT_REASON = "over the report's limit of 15 sentences (MAX_REPORT_SENTENCES)"
PRICES = Settings().model_prices_usd_per_mtok


# ====================================================================== helpers


def real_critique(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A `critique` behaviour that runs the real adapter and the real agent 18 loop on the report's budgeted LLM.

    Only the database reads before the loop are stubbed (the fake world has no chunks table): no cited documents,
    no pre-check facts. The loop itself, its LoopConfig and its model choice are agent 18's own."""
    monkeypatch.setattr(hypothesis_critic, "prefetch_cited", lambda conn_factory, statements, session: {})
    monkeypatch.setattr(hypothesis_critic, "precheck_target", lambda *a, **kw: [])
    monkeypatch.setattr(hypothesis_critic, "_task_text", lambda mode, statements, facts: json.dumps({"mode": mode}))

    def behaviour(env: Any, task: Any) -> Any:
        return adapters.run_specialist(env, task)

    return behaviour


def submit(registry: ToolRegistry, payload: dict[str, Any]) -> Any:
    return registry.execute("submit_draft", payload, CTX)


def accepted(out: Any) -> bool:
    return out.ok and json.loads(out.content)["accepted"] is True


def draft_registry() -> tuple[ToolRegistry, list[Any]]:
    sink: list[Any] = []
    registry = ToolRegistry()
    registry.register(make_submit_draft_tool(sink))
    return registry, sink


def plain(n: int, word: str = "evidence") -> list[str]:
    """n distinct sentences with no number, symbol or causal verb: they pass the guard without a marker."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [f"The {word} here is thin, item {letters[i % 26]}{letters[i // 26]}." for i in range(n)]


# ====================================================================== which model each call uses


def test_report_model_default_and_price() -> None:
    s = Settings()
    assert s.report_model == SONNET
    assert s.model_prices_usd_per_mtok[SONNET] == pytest.approx((2.0, 10.0))  # the 5-6 generation costs the same
    # the other routes are unchanged
    assert (s.agent_model, s.reasoning_model) == (HAIKU, OPUS)


def test_plan_and_draft_carry_report_model_and_the_route_carries_agent_model(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("orchestrate"), HAPPY_PLAN, end(), HAPPY_DRAFT, end()])
    report = w.run(LIT_Q)
    assert report.status == "ok", report.message
    by_tool = [(r.tools[0].name, r.model) for r in w.fake.requests]
    assert by_tool == [("route_question", HAIKU), ("submit_plan", SONNET), ("submit_plan", SONNET),
                       ("submit_draft", SONNET), ("submit_draft", SONNET)]


def test_three_distinct_models_each_go_to_their_own_step(tmp_path, monkeypatch) -> None:
    """Non-vacuity: with every model distinct and none a default, each step shows the one it is wired to."""
    settings = Settings(agent_model="claude-haiku-5-5", report_model=OPUS, critic_model=SONNET, reasoning_model="claude-fable-5-1",
                        report_max_usd=5.0)
    w = World(tmp_path, monkeypatch, [route("orchestrate"), HAPPY_PLAN, end(), HAPPY_DRAFT, end(), end()],
              settings=settings, behaviours={"critique": real_critique(monkeypatch)})
    w.run(LIT_Q)
    models = [r.model for r in w.fake.requests]
    assert models[0] == HAIKU and models[1:5] == [OPUS] * 4 and models[5:] == [SONNET]


def test_every_agent18_request_inside_a_report_carries_critic_model(tmp_path, monkeypatch) -> None:
    # critic_model set apart from report_model and reasoning_model, so a critic left on either would show
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end(), end()],
              settings=Settings(critic_model=HAIKU, reasoning_model=OPUS),
              behaviours={"critique": real_critique(monkeypatch)})
    report = w.run()
    critic = [r for r in w.fake.requests if r.system == hypothesis_critic.SYSTEM_PROMPT]
    assert critic, "the real critic made no request"
    assert all(r.model == HAIKU == w.settings.critic_model for r in critic)
    assert all(r.model == SONNET for r in w.fake.requests if r.system in (orch.PLAN_SYSTEM, orch.DRAFT_SYSTEM))
    assert len(w.fake.requests) == 5
    # the critic ended without submit_critique, so the review did not complete and the report is not finalised
    assert report.status == "blocked" and report.finalised is False


def test_an_unpriced_critic_model_stops_the_real_critic_before_its_request(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end(), end()],
              settings=Settings(critic_model="claude-mystery-9"),
              behaviours={"critique": real_critique(monkeypatch)})
    report = w.run()
    assert [r.model for r in w.fake.requests] == [SONNET] * 4
    assert report.status == "budget_stopped" and "cost unknown" in (report.budget_stop_reason or "")
    assert report.finalised is False


def test_critic_model_defaults_to_sonnet_and_reasoning_model_stays_opus() -> None:
    """Contract 19.12: agent 18 on Sonnet by default; reasoning_model (agent 5's method choice) unchanged."""
    s = Settings()
    assert s.critic_model == SONNET and s.reasoning_model == OPUS


# The override values are the superseded `claude-opus-5-5` and the current `claude-haiku-5-5` on purpose: both are
# still priced (contract 20.2), so pinning either is a legitimate thing an owner may do. The point of these two tests
# is that the override reaches exactly one field, so the *untouched* expectations are the current 5-6 defaults.
@pytest.mark.parametrize("value", ["claude-opus-5-5", "claude-haiku-5-5"])
def test_critic_model_env_override(tmp_path: Path, value: str) -> None:
    s = load_settings(env_file=tmp_path / "missing.env", environ={"CRITIC_MODEL": value})
    assert s.critic_model == value
    assert (s.report_model, s.reasoning_model, s.agent_model) == (SONNET, OPUS, HAIKU)  # only the one field moves


@pytest.mark.parametrize("value", ["claude-opus-5-5", "claude-haiku-5-5"])
def test_report_model_env_override(tmp_path: Path, value: str) -> None:
    s = load_settings(env_file=tmp_path / "missing.env", environ={"REPORT_MODEL": value})
    assert s.report_model == value
    assert s.reasoning_model == OPUS and s.agent_model == HAIKU  # only the one field moves


def test_report_model_from_an_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(f"REPORT_MODEL={OPUS}\n")
    assert load_settings(env_file=env_file, environ={}).report_model == OPUS


def test_an_empty_report_model_env_keeps_the_default(tmp_path: Path) -> None:
    assert load_settings(env_file=tmp_path / "missing.env", environ={"REPORT_MODEL": ""}).report_model == SONNET


def test_report_model_env_reaches_the_planner(tmp_path, monkeypatch) -> None:
    settings = load_settings(env_file=tmp_path / "missing.env",
                             environ={"REPORT_MODEL": "claude-haiku-5-5"})
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end()], settings=settings)
    w.run()
    assert [r.model for r in w.fake.requests] == [HAIKU] * 4


# ====================================================================== fail closed


@pytest.mark.parametrize("model", ["claude-mystery-9", "claude-sonnet-4-5", "Claude-Sonnet-5-6", ""])
def test_an_unknown_report_model_fails_closed_before_any_request(tmp_path, monkeypatch, model) -> None:
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end()], settings=Settings(report_model=model))
    report = w.run()
    assert w.fake.requests == [] and w.agents_called == []
    assert report.status == "budget_stopped" and "cost unknown" in (report.budget_stop_reason or "")
    # One step: the shortlist call, which runs on the agent model. Nothing was sent on the unpriced one.
    assert report.cost_usd == 0.0 and report.steps_used == 1


def test_removing_sonnet_from_the_price_table_fails_closed(tmp_path, monkeypatch) -> None:
    """The reason the price was added (19.11): without it the default planner's first call is refused.

    It must be the id the default *actually uses* that is removed. Since contract 20.2 the superseded
    `claude-sonnet-5-5` row is kept in the table on purpose (so REPORT_MODEL can pin it), and removing that row
    alone would leave the run perfectly healthy -- see the twin below, which is what stops this test passing for
    the wrong reason.
    """
    assert Settings().report_model == SONNET
    prices = {k: v for k, v in PRICES.items() if k != SONNET}
    assert "claude-sonnet-5-5" in prices  # still listed, still unused by the default, and no rescue
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end()], settings=Settings(model_prices_usd_per_mtok=prices))
    report = w.run()
    assert w.fake.requests == [] and report.status == "budget_stopped"
    # refused for the right reason: the planner's own model has no price, not some later limit
    reason = report.budget_stop_reason or ""
    assert "cost unknown" in reason and SONNET in reason
    # One step: the shortlist call on the agent model, which is still priced. Nothing on Sonnet.
    assert report.cost_usd == 0.0 and report.steps_used == 1


def test_removing_only_the_superseded_sonnet_price_changes_nothing(tmp_path, monkeypatch) -> None:
    """The accepted twin for the test above: the previous generation's row is priced but unused, so dropping it
    leaves a default report running normally. Together the two tests pin *which* row the budget depends on."""
    prices = {k: v for k, v in PRICES.items() if k != "claude-sonnet-5-5"}
    assert SONNET in prices
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end()],
              settings=Settings(model_prices_usd_per_mtok=prices))
    report = w.run()
    assert report.status == "ok", report.message
    assert [r.model for r in w.fake.requests] == [SONNET] * 4


# ====================================================================== 15 sentences: submit_draft


def test_the_limits_are_related_as_the_contract_says() -> None:
    assert MAX_REPORT_SENTENCES == 15
    assert MAX_REVIEW_STATEMENTS == 25
    assert MAX_REPORT_SENTENCES <= MAX_REVIEW_STATEMENTS  # agent 18 can review every kept sentence
    assert MAX_SUMMARY_SENTENCES == 6 and MAX_SUMMARY_SENTENCES <= MAX_REPORT_SENTENCES


def test_the_draft_schema_caps_each_list_at_15() -> None:
    schema = orch.SubmitDraftInput.model_json_schema()
    topic = orch.DraftTopic.model_json_schema()
    assert topic["properties"]["sentences"]["maxItems"] == 15
    assert schema["properties"]["computational"]["maxItems"] == 15
    assert schema["properties"]["summary"]["maxItems"] == MAX_SUMMARY_SENTENCES


@pytest.mark.parametrize("where", ["topic", "computational"])
def test_fifteen_in_one_list_is_accepted(where: str) -> None:
    registry, sink = draft_registry()
    payload: dict[str, Any] = {"summary": [], "topics": [], "computational": []}
    if where == "topic":
        payload["topics"] = [{"title": "t", "sentences": plain(15)}]
    else:
        payload["computational"] = plain(15)
    assert accepted(submit(registry, payload)) and len(sink) == 1


@pytest.mark.parametrize("where", ["topic", "computational"])
def test_sixteen_in_one_list_is_rejected_by_the_schema_before_the_body(where: str) -> None:
    registry, sink = draft_registry()
    payload: dict[str, Any] = {"summary": [], "topics": [], "computational": []}
    if where == "topic":
        payload["topics"] = [{"title": "t", "sentences": plain(16)}]
    else:
        payload["computational"] = plain(16)
    out = submit(registry, payload)
    assert out.ok is False and out.error_kind == "invalid_arguments" and sink == []


@pytest.mark.parametrize("split", [(6, [9], 0), (6, [5, 4], 0), (0, [8], 7), (3, [4, 4], 4), (0, [1] * 8, 7)])
def test_fifteen_across_lists_is_accepted(split: tuple[int, list[int], int]) -> None:
    summary_n, topic_ns, comp_n = split
    assert summary_n + sum(topic_ns) + comp_n == 15
    registry, sink = draft_registry()
    payload = {"summary": plain(summary_n, "summary"),
               "topics": [{"title": f"t{i}", "sentences": plain(n, f"topic{i}")} for i, n in enumerate(topic_ns)],
               "computational": plain(comp_n, "computed")}
    assert accepted(submit(registry, payload)) and len(sink) == 1


@pytest.mark.parametrize("split", [(6, [10], 0), (6, [5, 5], 0), (0, [8], 8), (3, [4, 4], 5), (1, [1] * 8, 7)])
def test_sixteen_across_lists_is_rejected_by_the_shape_check(split: tuple[int, list[int], int]) -> None:
    """Each list is inside its own schema limit, so only the total (summary included) refuses it."""
    summary_n, topic_ns, comp_n = split
    assert summary_n + sum(topic_ns) + comp_n == 16
    registry, sink = draft_registry()
    payload = {"summary": plain(summary_n, "summary"),
               "topics": [{"title": f"t{i}", "sentences": plain(n, f"topic{i}")} for i, n in enumerate(topic_ns)],
               "computational": plain(comp_n, "computed")}
    out = submit(registry, payload)
    assert out.ok is True  # the schema passed; the tool body refused
    body = json.loads(out.content)
    assert body["accepted"] is False and sink == []
    assert any("16 sentences; at most 15" in f for f in body["failures"])


# ====================================================================== 15 sentences: guard_sentences


def _log() -> tuple[StepLogger, MemorySink]:
    sink = MemorySink()
    return StepLogger(RUN, [sink]), sink


def test_guard_keeps_exactly_fifteen() -> None:
    log, sink = _log()
    kept, removed = guard_sentences([("summary", s) for s in plain(15)], {}, log)
    assert len(kept) == 15 and removed == []
    assert not [r for r in sink.records if r.name == "sentence_removed"]


def test_guard_removes_the_sixteenth_with_the_new_reason_and_logs_it() -> None:
    log, sink = _log()
    sentences = plain(16)
    kept, removed = guard_sentences([("topic:X", s) for s in sentences], {}, log)
    assert [k.text for k in kept] == sentences[:15]
    assert [(r.text, r.reason) for r in removed] == [(sentences[15], LIMIT_REASON)]
    (step,) = [r for r in sink.records if r.name == "sentence_removed"]
    assert step.output == {"reason": LIMIT_REASON}
    assert "agent 18" not in LIMIT_REASON  # the old reason named agent 18's limit


def test_summary_sentences_count_within_the_fifteen() -> None:
    log, _ = _log()
    sections = ([("summary", s) for s in plain(6, "summary")]
                + [("topic:T", s) for s in plain(10, "topic")])
    kept, removed = guard_sentences(sections, {}, log)
    assert len(kept) == 15 and sum(k.section == "summary" for k in kept) == 6
    assert [r.section for r in removed] == ["topic:T"] and removed[0].reason == LIMIT_REASON


def test_a_failing_sentence_does_not_use_up_a_place() -> None:
    """Only kept sentences count: a removed sentence before the 15th leaves room for the next good one."""
    log, _ = _log()
    good = plain(15)
    sections = [("summary", "APOE is everywhere.")] + [("topic:T", s) for s in good]
    kept, removed = guard_sentences(sections, {}, log)
    assert [k.text for k in kept] == good
    assert len(removed) == 1 and "no [L<id>] marker" in removed[0].reason


def _sixteen_entries() -> list[Any]:
    return [lit(100 + i, f"Microglia observation {i} was reported in this cohort.", 10,
                f"observation {i} was reported") for i in range(16)]


def test_listing_path_keeps_fifteen_and_removes_the_sixteenth() -> None:
    entries = _sixteen_entries()
    by_id = {e.id: e for e in entries}
    sections = listing_sections(entries, {})
    assert len(sections) == 16
    log, _ = _log()
    kept, removed = guard_sentences(sections, by_id, log)
    assert len(kept) == 15 and [k.ledger_ids for k in kept] == [(100 + i,) for i in range(15)]
    assert len(removed) == 1 and removed[0].reason == LIMIT_REASON
    assert "[L115]" in removed[0].text


def test_listing_path_on_the_agent2_route_keeps_fifteen(tmp_path, monkeypatch) -> None:
    entries = _sixteen_entries()
    w = World(tmp_path, monkeypatch, [route("literature_qa")], entries=entries,
              ids={"literature_qa": [e.id for e in entries]})
    report = w.run(LIT_Q)
    assert report.route == "literature_qa" and report.status == "ok", report.message
    assert len(report.ledger_ids) == 15
    assert [r.reason for r in report.removed_sentences] == [LIMIT_REASON]
    assert "[L115]" not in report.markdown_path.read_text()


def test_listing_path_on_a_budget_stop_keeps_fifteen(tmp_path, monkeypatch) -> None:
    """The listing written when the budget stops before drafting is capped at 15 too."""
    entries = _sixteen_entries()

    def spends_it_all(env: Any, task: Any) -> Any:
        env.llm.complete(LLMRequest(model=HAIKU, system="x", messages=[Message(role="user", content="x")]))
        return result("literature_qa", [e.id for e in entries])

    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), usage_response(10_000_000)], entries=entries,
              behaviours={"literature_qa": spends_it_all})
    report = w.run()
    assert report.status == "budget_stopped"
    assert len(report.ledger_ids) == 15
    assert LIMIT_REASON in [r.reason for r in report.removed_sentences]


def test_a_full_draft_of_sixteen_cannot_reach_the_review(tmp_path, monkeypatch) -> None:
    """A writer that ignores the limit is refused by submit_draft; its fixed 15-sentence draft is reviewed whole."""
    # cited sentences (only sentences with a marker go to agent 18), no number or symbol, so each passes the guard
    cited = [s[:-1] + " [L2]." for s in plain(15)]
    sixteen = draft(summary=["TREM2 is expressed by microglia [L2]."], topics=[("Literature", cited)])
    fifteen = draft(summary=["TREM2 is expressed by microglia [L2]."], topics=[("Literature", cited[:14])])
    reviewed: list[Any] = []

    def review(env: Any, task: Any) -> Any:
        reviewed.append(task)
        return result("critique", verdict="pass")

    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), sixteen, fifteen, end()], behaviours={"critique": review})
    report = w.run()
    assert report.status == "ok", report.message
    third = json.loads(w.fake.requests[3].messages[-1].content[0]["content"])
    assert third["accepted"] is False
    assert len(reviewed[0].statements) == 15


# ====================================================================== the writer's prompt


def test_the_writer_prompt_states_fifteen_not_twenty_five() -> None:
    assert "At most 15 sentences in total." in " ".join(DRAFT_SYSTEM.split())
    assert "25" not in DRAFT_SYSTEM


def test_the_writer_prompt_reaches_the_sonnet_draft_request(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end()])
    w.run()
    (first_draft, *_rest) = [r for r in w.fake.requests if r.tools[0].name == "submit_draft"]
    assert first_draft.model == SONNET and first_draft.system == DRAFT_SYSTEM
    # The strict schema sent to the API carries no maxItems (outside the strict subset), so the 15 is enforced
    # by the prompt and by code (the schema and shape tests above), never by the API alone.
    assert first_draft.tools[0].name == "submit_draft" and first_draft.tools[0].strict is True


# ====================================================================== Sonnet's cost


@pytest.mark.parametrize("usage, expected", [
    ({"input_tokens": 1_000_000}, 2.0),
    ({"output_tokens": 1_000_000}, 10.0),
    ({"cache_read_tokens": 1_000_000}, 0.2),     # 0.1x of $2
    ({"cache_write_tokens": 1_000_000}, 2.5),    # 1.25x of $2
    ({"input_tokens": 10_000, "cache_read_tokens": 200_000, "cache_write_tokens": 40_000, "output_tokens": 3_000},
     (10_000 * 2.0 + 200_000 * 0.2 + 40_000 * 2.5 + 3_000 * 10.0) / 1e6),
])
def test_sonnet_cost(usage: dict[str, int], expected: float) -> None:
    assert call_cost_usd(SONNET, usage, PRICES) == pytest.approx(expected)


def test_sonnet_first_call_projection() -> None:
    b = Budget.from_settings(Settings())
    req = LLMRequest(model=SONNET, system="s", messages=[Message(role="user", content="q")])
    assert b.projected_cost(req) == pytest.approx((20_000 * 1.25 * 2.0 + 16_000 * 10.0) / 1e6)  # $0.21


def test_sonnet_later_call_projection_prices_the_whole_previous_input_as_a_write() -> None:
    b = Budget.from_settings(Settings())
    first = LLMRequest(model=SONNET, system="s", messages=[Message(role="user", content="q")])
    b.after_call(SONNET, Usage(input_tokens=100_000, cache_read_tokens=50_000, cache_write_tokens=10_000), first)
    later = first.model_copy(update={"messages": [*first.messages, Message(role="assistant", content="a"),
                                                  Message(role="user", content="b")]})
    assert b.projected_cost(later) == pytest.approx((160_000 * 1.25 * 2.0 + 16_000 * 10.0) / 1e6)  # $0.56
    assert b.cost_usd() == pytest.approx((100_000 * 2.0 + 50_000 * 0.2 + 10_000 * 2.5) / 1e6)


def test_a_sonnet_call_that_would_cross_the_cap_is_never_sent() -> None:
    b = Budget.from_settings(Settings())
    fake = FakeLLMClient([usage_response(400_000), usage_response(0)])  # $0.80 of Sonnet input
    llm = BudgetedLLM(fake, b)
    llm.complete(LLMRequest(model=SONNET, system="a", messages=[Message(role="user", content="q")]))
    with pytest.raises(BudgetExceeded):  # 0.80 + 0.21 projected > 1.00
        llm.complete(LLMRequest(model=SONNET, system="b", messages=[Message(role="user", content="q")]))
    assert len(fake.requests) == 1 and b.cost_usd() == pytest.approx(0.8)


# ====================================================================== Claude 5.x rules for Sonnet requests

BANNED = ("temperature", "top_p", "top_k", "thinking", "budget_tokens", "tool_choice")


def _sonnet_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[LLMRequest]:
    w = World(tmp_path, monkeypatch, [route("orchestrate"), HAPPY_PLAN, end(), HAPPY_DRAFT, end()])
    w.run(LIT_Q)
    sonnet = [r for r in w.fake.requests if r.model == SONNET]
    assert len(sonnet) == 4
    return sonnet


def test_no_sonnet_request_carries_a_banned_field(tmp_path, monkeypatch) -> None:
    for req in _sonnet_requests(tmp_path, monkeypatch):
        fields = set(req.model_dump())
        assert fields.isdisjoint(BANNED), fields & set(BANNED)
        assert req.messages[0].role == "user" and req.messages[-1].role == "user"  # no prefill
        assert all(spec.strict for spec in req.tools)


def _fake_message() -> anthropic.types.Message:
    return anthropic.types.Message.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": SONNET,
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1}})


def test_no_sonnet_request_sends_a_banned_parameter_to_the_sdk(tmp_path, monkeypatch) -> None:
    """Replay each Sonnet request of a report through the real Claude client against a fake SDK."""
    requests = _sonnet_requests(tmp_path, monkeypatch)
    sdk = FakeSDK([_fake_message() for _ in requests])
    client = AnthropicClient(client=sdk)
    for req in requests:
        client.complete(req)
    assert len(sdk.calls) == 4
    for call in sdk.calls:
        assert call["model"] == SONNET
        assert set(BANNED).isdisjoint(call), set(BANNED) & set(call)
        assert set(call) <= {"model", "max_tokens", "system", "messages", "timeout", "tools", "cache_control",
                             "output_config"}
        assert "budget_tokens" not in json.dumps(call, default=str)
