"""`POST /v1/route`: one typed question in, the route it needs out.

A researcher types a question and should not have to know that seventeen agents exist. This endpoint is
how a UI asks `bioagents.router` which of them answers it: one model call on the routing model, a strict
tool, and every part of the answer checked in code before it is handed back (`router/classify.py`).

It **proposes**. Nothing here starts a run, dispatches an agent or reaches the database: the caller takes
the agent name it is given, builds that agent's own validated request body and posts it to
`/v1/agents/{agent}/run` like any other caller. So a routing call costs one cheap model call, and the
expensive path is still entered deliberately.

What the response carries, and what it does not:

* `agent` -- the agent to run. For a whole-fleet question that is the report agent, named here because
  the caller needs a name to post to; the router itself reports that route as `full_report`.
* `question_field` -- the property on that agent's published schema to put the question in, when the
  agent needs nothing else, and null when it needs more (a gene symbol, for instance). A caller must
  never invent the rest: `required_inputs` names what the agent asks for, and a UI can send the
  researcher to the agent's own form instead.
* **No cost estimate.** `RouteDecision.estimated_usd` is for budget code; a researcher is not shown a
  figure for what their question would cost, so nothing here serialises one.

Wiring: `add_routing_routes(app)` on an app built by `create_app`. Metered through the same bucket every
other authenticated endpoint spends from, because it makes a model call.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Final

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import Field, field_validator

from bioagents.agents.orchestrator import MAX_QUESTION_CHARS
from bioagents.api.app import _meter
from bioagents.api.auth import Caller
from bioagents.api.schemas import REQUEST_MODELS, RunEnvelope, StrictModel
from bioagents.config import Settings, load_settings
from bioagents.llm.types import LLMClient
from bioagents.router import FULL_REPORT_AGENT, RouteDecision, RoutingQuery, classify_query
from bioagents.router.models import MAX_RUN_ID_CHARS

_log = logging.getLogger(__name__)

ROUTE_PATH: Final = "/v1/route"


class RouteRequest(StrictModel):
    """A question to route, and the finished run it follows up on if there is one."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS,
                          description="The researcher's question, as typed.")
    run_id: str | None = Field(default=None, max_length=MAX_RUN_ID_CHARS,
                               description="A finished run the question is about, if there is one.")

    @field_validator("question")
    @classmethod
    def _not_only_whitespace(cls, value: str) -> str:
        """A blank question is a bad request, answered as one, rather than a model call with nothing in it."""
        text = value.strip()
        if not text:
            raise ValueError("question must not be empty")
        return text


def required_inputs(agent: str) -> list[str]:
    """The property names that agent's own published request model requires, in its own order."""
    model = REQUEST_MODELS.get(agent)
    if model is None:
        return []
    schema = model.model_json_schema()
    return [str(name) for name in schema.get("required", ())]


def question_field(agent: str) -> str | None:
    """The one string property to put a bare question in, or None when the agent needs more than one.

    The fleet's agents name that property differently (`question`, `query`, `request`, `claim`), so the
    name is read off the agent's own schema rather than assumed. Two agents require a gene symbol as well
    as a question; for those this is None, and the caller has something to ask the researcher for instead
    of a value to invent.
    """
    names = required_inputs(agent)
    if len(names) != 1:
        return None
    schema = REQUEST_MODELS[agent].model_json_schema()
    declared = schema.get("properties", {}).get(names[0], {})
    return names[0] if declared.get("type") == "string" else None


def describe_route(decision: RouteDecision) -> dict[str, Any]:
    """One routing decision as a caller is told it: which agent, why, and what that agent needs."""
    agent = decision.agent
    if agent is None and decision.choice == "full_report":
        agent = FULL_REPORT_AGENT
    return {
        "choice": decision.choice,
        "agent": agent,
        "reason": decision.reason,
        "decided_by": decision.decided_by,
        "question_field": question_field(agent) if agent is not None else None,
        "required_inputs": required_inputs(agent) if agent is not None else [],
    }


def add_routing_routes(
    app: FastAPI,
    *,
    settings: Settings | None = None,
    llm_factory: Callable[[Settings], LLMClient] | None = None,
) -> None:
    """Register `POST /v1/route` on an app built by `create_app`.

    `settings` and `llm_factory` are injectable for the same reason every other dependency of this API
    is: a test runs the whole endpoint over `bioagents.llm.fake.FakeLLMClient` with no network and no
    key. With nothing passed, the settings come from the repo's `.env` plus the environment and the
    client is the retrying Claude client the CLI and the run path already use.
    """
    resolved = settings if settings is not None else load_settings()
    make_client = llm_factory if llm_factory is not None else _default_llm_factory

    @app.post(ROUTE_PATH, tags=["agents"], response_model=None,
              summary="Decide which agent a question needs, without running one.")
    def route_question(payload: RouteRequest, request: Request, caller: Caller) -> Response:
        """Route one question. One model call, no run, nothing dispatched."""
        _meter(request, caller)
        query = RoutingQuery(question=payload.question, run_id=payload.run_id)
        decision = classify_query(query, make_client(resolved), resolved)
        _log.info("caller %s routed a question to %s (%s, decided by %s)", caller.describe(),
                  decision.agent or decision.choice, decision.choice, decision.decided_by)
        envelope = RunEnvelope(status="ok", result=describe_route(decision))
        return JSONResponse(envelope.model_dump(mode="json"))


def _default_llm_factory(settings: Settings) -> LLMClient:
    """The retrying Claude client, built exactly as the run path builds it."""
    from bioagents.cli import _llm

    return _llm(settings)  # type: ignore[no-any-return]


__all__ = ["ROUTE_PATH", "RouteRequest", "add_routing_routes", "describe_route", "question_field",
           "required_inputs"]
