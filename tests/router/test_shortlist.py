"""`select_specialists`: which specialists a question needs, and what code does with the answer.

The model is a scripted fake. Every test here is about the reading of its reply, because that is where
the rule lives: a name is used only if the caller offered it, and an answer code cannot use leaves the
plan unnarrowed rather than narrowed to a guess.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.retry import RetryPolicy
from bioagents.llm.types import LLMResponse, ToolCall
from bioagents.router import SHORTLIST_TOOL_NAME, select_specialists
from bioagents.steplog import MemorySink, StepLogger

QUESTION = "Do TREM2 variants change microglial pathway activity in Alzheimer disease?"
CATALOGUE = {
    "literature_qa": "answers from the indexed literature with citations",
    "variant": "ClinVar and gnomAD evidence for one variant",
    "pathways": "Reactome membership and STRING network context",
    "trials": "the ClinicalTrials.gov landscape",
}
RUN = "11111111-2222-4333-8444-555555555555"


def reply(agents: list[str], reason: str = "These cover the question.") -> LLMResponse:
    return tool_call_response(ToolCall(id="toolu_1", name=SHORTLIST_TOOL_NAME,
                                       input={"agents": agents, "reason": reason}))


def ask(script: list[Any], *, limit: int = 3, catalogue: dict[str, str] | None = None,
        logger: StepLogger | None = None) -> Any:
    return select_specialists(QUESTION, FakeLLMClient(script), Settings(anthropic_api_key=None),
                              catalogue=CATALOGUE if catalogue is None else catalogue, limit=limit,
                              step_logger=logger, sleep=lambda _s: None)


def test_the_named_specialists_come_back_in_the_order_they_were_named() -> None:
    shortlist = ask([reply(["variant", "pathways"])])
    assert shortlist.agents == ("variant", "pathways") and shortlist.narrowed
    assert shortlist.decided_by == "model" and shortlist.rejected is None
    assert shortlist.reason == "These cover the question."


def test_one_invented_name_leaves_the_whole_plan_unnarrowed() -> None:
    """A reply code has judged partly wrong does not get to narrow a plan with what is left of it."""
    shortlist = ask([reply(["proteomics", "variant", "pathways"])])
    assert shortlist.agents == () and not shortlist.narrowed and shortlist.decided_by == "code"
    assert "proteomics" in (shortlist.rejected or "")
    # The accepted twin: the same three names, all real, narrow the plan exactly as asked.
    assert ask([reply(["trials", "variant", "pathways"])]).agents == ("trials", "variant", "pathways")


def test_a_repeated_name_is_named_once() -> None:
    assert ask([reply(["variant", "variant", "trials"])]).agents == ("variant", "trials")


def test_more_specialists_than_fit_are_trimmed_to_the_limit() -> None:
    shortlist = ask([reply(["variant", "pathways", "trials", "literature_qa"])], limit=2)
    assert shortlist.agents == ("variant", "pathways")


def test_naming_nobody_at_all_leaves_the_plan_unnarrowed() -> None:
    shortlist = ask([reply([])])
    assert shortlist.agents == () and not shortlist.narrowed
    assert shortlist.decided_by == "code" and "no specialist this report can plan" in (shortlist.rejected or "")


@pytest.mark.parametrize("response", [
    text_response("I think you want the variant agent."),          # no tool call at all
    LLMResponse(text="", stop_reason="refusal", model="fake", assistant_content=[]),
    tool_call_response(ToolCall(id="t", name="something_else", input={})),
    tool_call_response(ToolCall(id="t", name=SHORTLIST_TOOL_NAME, input={"agents": "variant", "reason": "x"})),
])
def test_a_reply_code_cannot_use_leaves_the_plan_unnarrowed(response: LLMResponse) -> None:
    shortlist = ask([response])
    assert shortlist.agents == () and shortlist.decided_by == "code" and shortlist.rejected


def test_a_client_that_already_retries_is_not_wrapped_in_a_second_retry_layer() -> None:
    """Two retry layers multiply their waits, and agent 19's client has one inside it already."""
    from bioagents.llm.retry import RetryingClient
    from bioagents.router.classify import _retrying

    class Wrapper:  # how BudgetedLLM holds the report's retrying client
        def __init__(self, inner: Any) -> None:
            self._inner = inner

    fake = FakeLLMClient([])
    retrying = RetryingClient(fake)
    assert _retrying(Wrapper(retrying), RetryPolicy(), lambda _s: None, lambda: 0.5) is not retrying
    assert isinstance(_retrying(Wrapper(retrying), RetryPolicy(), lambda _s: None, lambda: 0.5), Wrapper)
    # The accepted twin: a client with no retries of its own is still wrapped, so rule 3 still holds.
    assert isinstance(_retrying(Wrapper(fake), RetryPolicy(), lambda _s: None, lambda: 0.5), RetryingClient)


def test_a_failed_call_leaves_the_plan_unnarrowed_and_does_not_raise() -> None:
    shortlist = ask([RuntimeError("the API is down")])
    assert shortlist.agents == () and "the shortlist call failed (RuntimeError)" == shortlist.rejected


def test_an_empty_catalogue_is_not_asked_at_all() -> None:
    client = FakeLLMClient([reply(["variant"])])
    shortlist = select_specialists(QUESTION, client, Settings(anthropic_api_key=None), catalogue={}, limit=3)
    assert shortlist.agents == () and client.requests == []


def test_a_reason_that_mentions_money_is_replaced_with_our_own_wording() -> None:
    shortlist = ask([reply(["variant"], reason="Cheapest: only $0.30 of specialists.")])
    assert shortlist.agents == ("variant",) and "$" not in shortlist.reason
    assert "variant" in shortlist.reason


def test_the_call_is_one_triage_call_carrying_the_candidates_and_the_limit() -> None:
    client = FakeLLMClient([reply(["variant"])])
    settings = Settings(anthropic_api_key=None)
    select_specialists(QUESTION, client, settings, catalogue=CATALOGUE, limit=3)
    (request,) = client.requests
    assert request.model == settings.agent_model and request.timeout_s == settings.llm_timeout_s
    assert [tool.name for tool in request.tools] == [SHORTLIST_TOOL_NAME]
    enum = request.tools[0].input_schema["properties"]["agents"]["items"]["enum"]
    assert enum == list(CATALOGUE) and request.tools[0].strict
    assert '"max_specialists": 3' in request.messages[0].content
    for name, described in CATALOGUE.items():
        assert f"- {name}: {described}" in request.system


def test_the_call_is_logged_with_what_code_accepted() -> None:
    sink = MemorySink()
    ask([reply(["variant", "trials"])], logger=StepLogger(RUN, [sink]))
    (record,) = [r for r in sink.records if r.kind == "llm"]
    assert record.name.startswith(f"{SHORTLIST_TOOL_NAME}:")
    assert record.output["agents"] == ["variant", "trials"] and record.inputs["max_specialists"] == 3
    assert record.output["rejected"] is None


def test_a_rejected_reply_is_logged_with_the_reason_code_refused_it() -> None:
    sink = MemorySink()
    ask([reply(["variant", "proteomics"])], logger=StepLogger(RUN, [sink]))
    (record,) = [r for r in sink.records if r.kind == "llm"]
    assert record.output["agents"] == [] and "proteomics" in record.output["rejected"]
