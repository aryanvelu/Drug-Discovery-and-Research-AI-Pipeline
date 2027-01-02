"""`POST /v1/route` must answer with an agent a caller can actually post to, and never with a cost.

The mistake this guards against is a question box that dead-ends: the router names a route, the UI is
handed something it cannot turn into a run, and the researcher is shown a choice they were not supposed
to have to make. So every assertion here is about what a caller can *do* with the answer -- the agent
name is one the API serves, and `question_field` is a property that agent's own schema actually declares.

No network, no key and no database: the model is `FakeLLMClient`, the runner is the shared fake, and the
settings are built in the test.
"""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from bioagents.api.routing import (
    BUSY_DETAIL,
    ROUTE_PATH,
    ROUTING_SLOTS,
    question_field,
    required_inputs,
)
from bioagents.api.schemas import REQUEST_MODELS
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.router import ROUTE_TOOL_NAME

from .helpers import AUTH, build_app

QUESTION = "What does the literature say about TREM2 in Alzheimer's disease?"


@contextmanager
def client_for(*script: object) -> Iterator[TestClient]:
    """The whole app with the routing endpoint registered over a scripted model."""
    # The endpoint `create_app` already registered, over a scripted model. Registering a second one
    # here would not replace it: the app answers from the first route matching the path, so the real
    # one -- and its real client -- would answer, and the script would never be read.
    app = build_app(llm_factory=lambda _s: FakeLLMClient(list(script)))  # type: ignore[arg-type]
    with TestClient(app) as client:
        yield client


def route_call(name: str | None, choice: str, reason: str = "The indexed literature covers this.") -> object:
    """A scripted routing answer: one call to the routing tool, as the real model would make it."""
    return tool_call_response(
        ToolCall(id="call-1", name=ROUTE_TOOL_NAME,
                 input={"choice": choice, "agent": name, "reason": reason}),
    )


@pytest.fixture
def literature_client() -> Iterator[TestClient]:
    with client_for(route_call("ask", "single_agent")) as client:
        yield client


def test_a_question_routes_to_an_agent_the_api_serves(literature_client: TestClient) -> None:
    response = literature_client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH)
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["agent"] in REQUEST_MODELS
    assert result["choice"] == "single_agent"
    assert result["reason"]
    # The caller can build the run body from this alone.
    assert result["question_field"] in REQUEST_MODELS[result["agent"]].model_json_schema()["properties"]


def test_the_answer_never_carries_a_cost(literature_client: TestClient) -> None:
    result = literature_client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).json()["result"]
    assert "estimated_usd" not in result and "estimate_basis" not in result
    assert "$" not in result["reason"]


def test_a_whole_fleet_question_names_the_report_agent() -> None:
    with client_for(route_call(None, "full_report")) as client:
        result = client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).json()["result"]
        assert result["choice"] == "full_report"
        assert result["agent"] == "report"
        assert result["question_field"] == "question"


def test_an_invented_agent_name_routes_down_instead_of_being_dispatched() -> None:
    with client_for(route_call("telepathy", "single_agent")) as client:
        result = client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).json()["result"]
        assert result["agent"] in REQUEST_MODELS
        assert result["decided_by"] == "code"


def test_a_model_that_answers_with_prose_routes_down() -> None:
    with client_for(text_response("I think this needs the whole fleet.")) as client:
        result = client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).json()["result"]
        assert result["choice"] == "single_agent"
        assert result["agent"] in REQUEST_MODELS
        assert result["decided_by"] == "code"


def test_routing_needs_a_credential() -> None:
    with client_for(route_call("ask", "single_agent")) as client:
        assert client.post(ROUTE_PATH, json={"question": QUESTION}).status_code == 401


def test_an_empty_question_is_refused_before_any_model_call() -> None:
    with client_for() as client:  # an exhausted script: a model call here would raise
        assert client.post(ROUTE_PATH, json={"question": "   "}, headers=AUTH).status_code == 422


def test_every_agent_either_takes_a_bare_question_or_says_what_else_it_needs() -> None:
    """No agent may be returned with neither a question field nor the inputs it is missing."""
    for agent in REQUEST_MODELS:
        assert question_field(agent) is not None or len(required_inputs(agent)) > 1


class _RoutingBoom(RuntimeError):
    """A routing call that fails outright: not retryable, so it is attempted once and routes down."""


class _BlockingModel:
    """A model client whose calls stop inside `classify_query` until the test lets them go.

    What a slow routing call really does to the server: the request thread is held for the whole call,
    and a real one can be held for minutes by its retries.
    """

    def __init__(self, reply: object) -> None:
        self._reply = reply
        self.inside = threading.Semaphore(0)  # released once per call that has reached the model
        self.go = threading.Event()

    def complete(self, request: object) -> object:
        self.inside.release()
        assert self.go.wait(timeout=30), "the test never released the blocked routing calls"
        return self._reply


def ask(client: TestClient) -> int:
    """Post one question and give back the status code."""
    return client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).status_code


def test_a_question_is_refused_while_every_routing_slot_is_busy() -> None:
    """Saturation answers 503 instead of taking another request thread into a minutes-long call."""
    model = _BlockingModel(route_call("ask", "single_agent"))
    app = build_app(llm_factory=lambda _s: model)  # type: ignore[arg-type]
    with TestClient(app) as client:
        held: list[int] = []
        threads = [threading.Thread(target=lambda: held.append(ask(client))) for _ in range(ROUTING_SLOTS)]
        for thread in threads:
            thread.start()
        try:
            for _ in range(ROUTING_SLOTS):
                assert model.inside.acquire(timeout=30), "a routing call never reached the model"
            refused = client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH)
        finally:
            model.go.set()
            for thread in threads:
                thread.join(timeout=30)

        assert refused.status_code == 503
        assert BUSY_DETAIL in refused.text
        # ACCEPTED TWIN: only the request that found no slot is refused. The calls that were already
        # inside the model all answered, and a question asked once they finished is answered too, so
        # the bound refuses nobody until the server is genuinely full.
        assert held == [200] * ROUTING_SLOTS
        assert ask(client) == 200


def test_a_failed_routing_call_gives_its_slot_back() -> None:
    """More failures than there are slots, one after another: a held slot would refuse the last one."""
    with client_for(*(_RoutingBoom("connect timeout") for _ in range(ROUTING_SLOTS + 1))) as client:
        assert [ask(client) for _ in range(ROUTING_SLOTS + 1)] == [200] * (ROUTING_SLOTS + 1)


def test_the_model_client_is_built_once_and_serves_every_question() -> None:
    """One client, one connection pool: a client per request leaks a pool per request."""
    built: list[FakeLLMClient] = []

    def factory(_settings: Settings) -> FakeLLMClient:
        made = FakeLLMClient([route_call("ask", "single_agent") for _ in range(3)])  # type: ignore[list-item]
        built.append(made)
        return made

    app = build_app(llm_factory=factory)  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert [ask(client) for _ in range(3)] == [200, 200, 200]

    assert len(built) == 1
    # ACCEPTED TWIN: the one client is the one that answered -- memoising it did not quietly route the
    # questions somewhere else.
    assert len(built[0].requests) == 3


def test_a_failed_routing_call_does_not_name_its_exception_class() -> None:
    """What a researcher is shown is what happened, not the type that raised inside the client."""
    with client_for(_RoutingBoom("connect timeout")) as client:
        result = client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).json()["result"]
        assert result["decided_by"] == "code"
        assert result["reason"]
        assert "RoutingBoom" not in result["reason"]
        assert "connect timeout" not in result["reason"]


def test_a_reason_the_model_wrote_reaches_the_caller_unchanged() -> None:
    """ACCEPTED TWIN for the line above: research prose, parentheses and capitals included, survives."""
    reason = "The indexed literature covers TREM2 (microglial function) on its own."
    with client_for(route_call("ask", "single_agent", reason)) as client:
        result = client.post(ROUTE_PATH, json={"question": QUESTION}, headers=AUTH).json()["result"]
        assert result["reason"] == reason
