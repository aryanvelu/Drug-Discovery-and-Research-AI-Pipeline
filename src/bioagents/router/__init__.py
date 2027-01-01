"""Query routing (ticket C2, contract 21.4): which kind of work a question needs, before anything is spent.

`classify_query` makes one model call and returns a `RouteDecision` -- `follow_up`, `single_agent` (with
an agent name validated against the API's `REQUEST_MODELS`) or `full_report` -- with a reason in research
terms. It **proposes**: no run is started and no agent is dispatched here, and when the classifier's
answer cannot be used the question routes to the cheaper option, never the dearer one.

`RouteDecision.estimated_usd` is for programmatic callers and budget enforcement only; researchers are not
shown an estimated cost (owner's amendment to 21.4, 2026-12-30), which is why `reason` is validated to
carry no currency figure.
"""
from __future__ import annotations

from bioagents.router.classify import (
    ROUTE_TOOL_NAME,
    classify_query,
    fallback_decision,
    route_tool,
    system_prompt,
)
from bioagents.router.models import (
    CHOICES_CHEAPEST_FIRST,
    FLOOR_AGENT,
    FULL_REPORT_AGENT,
    RouteChoice,
    RouteDecision,
    RouterError,
    RoutingQuery,
    agent_catalogue,
    build_decision,
    check_agent_name,
    dispatchable_agents,
    estimate_basis,
    estimate_route_usd,
    floor_agent,
    mentions_money,
)

__all__ = [
    "CHOICES_CHEAPEST_FIRST",
    "FLOOR_AGENT",
    "FULL_REPORT_AGENT",
    "ROUTE_TOOL_NAME",
    "RouteChoice",
    "RouteDecision",
    "RouterError",
    "RoutingQuery",
    "agent_catalogue",
    "build_decision",
    "check_agent_name",
    "classify_query",
    "dispatchable_agents",
    "estimate_basis",
    "estimate_route_usd",
    "fallback_decision",
    "floor_agent",
    "mentions_money",
    "route_tool",
    "system_prompt",
]
