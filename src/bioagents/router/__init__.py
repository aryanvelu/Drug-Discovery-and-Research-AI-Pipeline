"""Query routing (ticket C2, contract 21.4): which kind of work a question needs, before anything is spent.

`classify_query` makes one model call and returns a `RouteDecision` -- `follow_up`, `single_agent` (with
an agent name validated against the API's `REQUEST_MODELS`) or `full_report` -- with a reason in research
terms. It **proposes**: no run is started and no agent is dispatched here, and when the classifier's
answer cannot be used the question routes to the cheaper option, never the dearer one.

`select_specialists` answers the next question, for agent 19: of the specialists that could run, which
two or three does this question actually need. It proposes in the same way -- every name is validated
against the candidates the caller offered, and an answer code cannot use leaves the plan unnarrowed.

`RouteDecision.estimated_usd` is for programmatic callers and budget enforcement only; researchers are not
shown an estimated cost (owner's amendment to 21.4, 2026-12-30), which is why `reason` is validated to
carry no currency figure.
"""
from __future__ import annotations

from bioagents.router.classify import (
    ROUTE_TOOL_NAME,
    SHORTLIST_TOOL_NAME,
    classify_query,
    fallback_decision,
    route_tool,
    select_specialists,
    shortlist_system_prompt,
    shortlist_tool,
    system_prompt,
    unnarrowed_shortlist,
)
from bioagents.router.models import (
    CHOICES_CHEAPEST_FIRST,
    FLOOR_AGENT,
    FULL_REPORT_AGENT,
    RouteChoice,
    RouteDecision,
    RouterError,
    RoutingQuery,
    SpecialistShortlist,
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
    "SHORTLIST_TOOL_NAME",
    "RouteChoice",
    "RouteDecision",
    "RouterError",
    "RoutingQuery",
    "SpecialistShortlist",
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
    "select_specialists",
    "shortlist_system_prompt",
    "shortlist_tool",
    "system_prompt",
    "unnarrowed_shortlist",
]
