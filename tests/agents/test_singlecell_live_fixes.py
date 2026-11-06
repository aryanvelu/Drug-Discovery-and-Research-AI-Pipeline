"""Agent 9 live-run fixes (commit "Agent 9: required dataset filters, a scoped Alzheimer rule for the message, and a
repeat-call guard").

* The message's Alzheimer/AD rule applies only when the run's ledger holds dataset records: with no dataset result
  there is no label to protect, so the message may name the question's disease; banned words and absence wording
  are still refused. After a dementia-labelled record, "Alzheimer"/"AD" in the message is refused again.
* `_RepeatGuard`: from the second identical call (same tool, same arguments, same result ignoring provenance) the
  result carries `repeat_note` with the count. Changed arguments or a changed result do not get the note.
  submit_report is not wrapped.
* The system prompt tells the model to pass the question's tissue, disease and cell type to find_sc_datasets.

FakeLLMClient, a fake connection factory and mocked HTTP routers only. No network, database or API key.
"""
from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from bioagents.agents import singlecell_analyst as sa
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.tools import Tool, ToolContext, ToolRegistry
from tests.agents.test_singlecell_literature_unavailable import LoopRun, call, failures, gbc_record, lit

ANY = {"tissue": "any", "disease": "any", "cell_type": "any", "max_results": 10}
CTX = ToolContext(run_id="run-repeat")


def message_failures(message: str, records: list) -> list[str]:
    """The failures a status-ok submission gets for its message alone (claim failures filtered out)."""
    out = failures(records, claims=[lit()], message=message)
    return [f for f in out if f.startswith("message:")]


# --------------------------------------------------------------------------- the message's Alzheimer rule


@pytest.mark.parametrize("message", [
    "Scope: the question asks about Alzheimer disease; no dataset was loaded.",
    "Scope: AD question; literature only.",
    "Scope: Alzheimer's disease, literature only.",
])
def test_message_may_name_alzheimer_when_no_dataset_was_loaded(message):
    assert message_failures(message, []) == []


@pytest.mark.parametrize("message", [
    "Scope: one Alzheimer disease dataset.",
    "Scope: AD donors versus controls.",
])
def test_message_naming_alzheimer_is_refused_after_a_dementia_labelled_record(message):
    found = message_failures(message, [gbc_record(labels=("dementia", "normal"))])
    assert len(found) == 1
    assert "dementia" in found[0] and "never reworded" in found[0]


def test_message_naming_alzheimer_passes_when_a_record_carries_an_alzheimer_label():
    assert message_failures("Scope: one Alzheimer disease dataset.",
                            [gbc_record(labels=("Alzheimer disease", "normal"))]) == []


def test_one_dementia_record_among_alzheimer_records_still_allows_the_word():
    # Labels are pooled across the run's records: one Alzheimer label anywhere allows the word (unchanged rule).
    records = [gbc_record(labels=("dementia", "normal")), gbc_record(labels=("Alzheimer disease", "normal"))]
    assert message_failures("Scope: Alzheimer disease and dementia datasets.", records) == []


@pytest.mark.parametrize(("message", "fragment"), [
    ("Scope: this proves APOE matters.", "proves"),
    ("Scope: APOE was not expressed here.", "not expressed"),
    ("Scope: APOE is absent from the literature.", "absent"),
])
def test_banned_and_absence_wording_in_the_message_is_still_refused_with_no_dataset(message, fragment):
    found = message_failures(message, [])
    assert found, "the message rule must still apply with no dataset loaded"
    assert any(fragment in f.lower() for f in found)


def test_message_without_alzheimer_passes_either_way():
    msg = "Scope: one dementia dataset, middle temporal gyrus."
    assert message_failures(msg, []) == []
    assert message_failures(msg, [gbc_record()]) == []


def test_lowercase_ad_word_is_not_the_abbreviation():
    assert message_failures("Scope: an ad hoc look at one dataset.", [gbc_record()]) == []


# --------------------------------------------------------------------------- _RepeatGuard, unit level


class EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    q: str


class Counter:
    """A fake tool body whose result is controlled by the test; counts calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.value = "same"
        self.stamp = 0

    def __call__(self, args: BaseModel, ctx: ToolContext) -> Any:
        self.calls += 1
        self.stamp += 1  # provenance changes every call, like a real timestamp
        return {"status": "ok", "q": args.q, "value": self.value,
                "provenance": {"timestamp": f"2026-11-06T00:00:{self.stamp:02d}Z"}}


def guarded(body: Any, name: str = "echo") -> tuple[ToolRegistry, sa._RepeatGuard]:
    guard = sa._RepeatGuard()
    registry = ToolRegistry()
    registry.register(guard.wrap(Tool(name=name, description="echo", input_model=EchoInput, fn=body)))
    return registry, guard


def run(registry: ToolRegistry, q: str = "x", name: str = "echo") -> dict[str, Any]:
    result = registry.execute(name, {"q": q}, CTX)
    assert result.ok, result.content
    return json.loads(result.content)


def test_first_call_has_no_repeat_note():
    registry, _ = guarded(Counter())
    assert "repeat_note" not in run(registry)


def test_second_and_third_identical_results_carry_the_note_with_the_count():
    body = Counter()
    registry, _ = guarded(body)
    first, second, third = run(registry), run(registry), run(registry)
    assert "repeat_note" not in first
    assert "2 times" in second["repeat_note"] and "echo" in second["repeat_note"]
    assert "3 times" in third["repeat_note"]
    assert body.calls == 3  # the tool still runs every time; the guard only annotates
    # The real result is passed through unchanged beside the note (provenance included).
    assert {k: v for k, v in third.items() if k != "repeat_note"}["value"] == "same"
    assert third["provenance"]["timestamp"].endswith("03Z")


def test_note_tells_the_model_to_change_arguments_or_submit():
    registry, _ = guarded(Counter())
    run(registry)
    note = run(registry)["repeat_note"]
    assert "Change the arguments" in note and "submit_report" in note


def test_provenance_difference_alone_does_not_hide_a_repeat():
    # Counter's provenance timestamp differs on every call; the note must still appear.
    registry, _ = guarded(Counter())
    run(registry)
    assert "repeat_note" in run(registry)


def test_changed_arguments_get_no_note():
    registry, _ = guarded(Counter())
    run(registry, "a")
    assert "repeat_note" not in run(registry, "b")
    assert "repeat_note" not in run(registry, "c")


def test_counts_are_kept_per_argument_set_when_calls_interleave():
    registry, _ = guarded(Counter())
    run(registry, "a")
    run(registry, "b")
    assert "2 times" in run(registry, "a")["repeat_note"]
    assert "2 times" in run(registry, "b")["repeat_note"]


def test_a_changed_result_resets_the_count():
    body = Counter()
    registry, _ = guarded(body)
    run(registry)
    assert "repeat_note" in run(registry)
    body.value = "different"
    assert "repeat_note" not in run(registry)  # new result: count back to 1
    assert "2 times" in run(registry)["repeat_note"]


def test_same_arguments_on_different_tools_are_counted_separately():
    guard = sa._RepeatGuard()
    registry = ToolRegistry()
    for name in ("echo", "echo_two"):
        registry.register(guard.wrap(Tool(name=name, description="echo", input_model=EchoInput, fn=Counter())))
    run(registry, name="echo")
    assert "repeat_note" not in run(registry, name="echo_two")


def test_a_new_guard_starts_from_zero():
    body = Counter()
    first_registry, _ = guarded(body)
    run(first_registry)
    run(first_registry)
    second_registry, _ = guarded(body)
    assert "repeat_note" not in run(second_registry)


def test_a_non_dict_result_is_wrapped_with_the_note():
    registry, _ = guarded(lambda args, ctx: ["row1", "row2"])
    assert run(registry) == ["row1", "row2"]
    second = run(registry)
    assert "2 times" in second["repeat_note"] and second["result"] == ["row1", "row2"]


def test_wrapping_keeps_the_tool_definition():
    tool = Tool(name="echo", description="echo it", input_model=EchoInput, fn=Counter(), timeout_s=7.0,
                critical=False)
    wrapped = sa._RepeatGuard().wrap(tool)
    assert (wrapped.name, wrapped.description, wrapped.input_model, wrapped.timeout_s) == (
        "echo", "echo it", EchoInput, 7.0)
    assert wrapped.fn is not tool.fn


# --------------------------------------------------------------------------- _RepeatGuard, through agent 9's loop


def tool_results(run_: LoopRun) -> list[tuple[str, Any]]:
    """(tool name, parsed content) of every tool result the model saw, in order."""
    names: dict[str, str] = {}
    out: list[tuple[str, Any]] = []
    for message in run_.fake.requests[-1].messages:
        if not isinstance(message.content, list):
            continue
        for block in message.content:
            if not isinstance(block, dict):
                block = block.model_dump() if hasattr(block, "model_dump") else vars(block)
            if block.get("type") == "tool_use":
                names[block["id"]] = block["name"]
            elif block.get("type") == "tool_result":
                try:
                    payload = json.loads(block["content"])
                except (ValueError, TypeError):
                    payload = block["content"]
                out.append((names.get(block.get("tool_use_id"), "?"), payload))
    return out


def repeat_script() -> list[Any]:
    bad_submit = dict(status="ok", message="Scope: none.", claims=[], cell_type_claims=[],
                      literature_status="available")
    return [
        tool_call_response(call("find_sc_datasets", **ANY)),
        tool_call_response(call("find_sc_datasets", **ANY)),
        tool_call_response(call("find_sc_datasets", **ANY)),
        tool_call_response(call("find_sc_datasets", **{**ANY, "disease": "dementia"})),
        tool_call_response(call("vector_search", query="APOE microglia")),
        tool_call_response(call("vector_search", query="APOE microglia")),
        tool_call_response(call("submit_report", **bad_submit)),
        tool_call_response(call("submit_report", **bad_submit)),
        tool_call_response(call("submit_report", **bad_submit)),
        text_response("Finished."),
    ]


@pytest.fixture
def repeat_run(tmp_path) -> LoopRun:
    return LoopRun(tmp_path, repeat_script(), embedder=FakeEmbedder())


def test_loop_identical_find_calls_get_the_note_from_the_second_on(repeat_run):
    finds = [payload for name, payload in tool_results(repeat_run) if name == "find_sc_datasets"]
    assert len(finds) == 4, finds
    assert "repeat_note" not in finds[0]
    assert "2 times" in finds[1]["repeat_note"] and "find_sc_datasets" in finds[1]["repeat_note"]
    assert "3 times" in finds[2]["repeat_note"]
    assert finds[2]["status"] == finds[0]["status"] and finds[2]["n_matched"] == finds[0]["n_matched"]
    assert "repeat_note" not in finds[3]  # different arguments (disease "dementia")


def test_loop_a_repeated_vector_search_is_also_noted(repeat_run):
    searches = [payload for name, payload in tool_results(repeat_run) if name == "vector_search"]
    assert len(searches) == 2
    assert "repeat_note" not in json.dumps(searches[0])
    assert isinstance(searches[1], dict) and "2 times" in searches[1]["repeat_note"]


def test_loop_submit_report_is_never_given_a_repeat_note(repeat_run):
    subs = [payload for name, payload in tool_results(repeat_run) if name == "submit_report"]
    assert len(subs) == 3, subs
    for payload in subs:
        assert payload["accepted"] is False
        assert "repeat_note" not in payload


def test_loop_logged_step_output_shows_the_note(repeat_run):
    logged = [r for r in repeat_run.sink.records if r.kind == "tool" and r.name == "find_sc_datasets"
              and r.inputs.get("disease") == "any"]
    assert len(logged) == 3, [(r.name, r.inputs) for r in repeat_run.sink.records]
    assert "repeat_note" not in json.dumps(logged[0].output, default=str)
    assert "repeat_note" in json.dumps(logged[1].output, default=str)
    assert all(r.duration_ms >= 0 for r in logged)


# --------------------------------------------------------------------------- the system prompt


def test_system_prompt_tells_the_model_to_pass_the_questions_filters():
    prompt = sa.SYSTEM_PROMPT
    assert "Pass find_sc_datasets the tissue, disease and cell type named in the question" in prompt
    assert '"any" only for a field it leaves open' in prompt
