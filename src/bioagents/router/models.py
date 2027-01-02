"""What a routing decision is, and what each route is estimated to cost (contract 21.4).

The router **proposes**. Nothing here starts a run, dispatches an agent or spends anything: a
`RouteDecision` is a suggestion with a reason the caller can show a researcher, and the caller decides
whether to act on it. The failure this design prevents is a one-line question quietly costing what a
full reviewed report costs.

Two deliberate absences:

* **No confidence score.** A language model cannot honestly produce a calibrated number for "how sure
  am I that this question needs the whole fleet", and nothing here has ever been measured against
  outcomes, so inventing one would dress a guess up as a measurement. The honest output is prose
  (`RouteDecision.reason`) plus the fact of which side code fell back to when it was unsure.
* **No money in the prose.** `estimated_usd` is for programmatic callers and budget enforcement only
  (owner's amendment to 21.4, 2026-12-30): researchers are not shown an estimated cost, so `reason`
  is validated to carry no currency figure. `estimate_basis` names where the number came from and is
  developer-facing provenance, not display text.
"""
from __future__ import annotations

import logging
import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bioagents.config import Settings
from bioagents.llm.types import LLMRequest, Message

logger = logging.getLogger(__name__)

# The three routes of contract 21.4, cheapest first. The order is the one `estimate_route_usd` below
# produces with this project's prices (one model call < one agent loop < a whole reviewed report), and it
# is what "ambiguity routes down, not up" means in code: a fallback walks this tuple from the left.
RouteChoice = Literal["follow_up", "single_agent", "full_report"]
CHOICES_CHEAPEST_FIRST: Final[tuple[RouteChoice, ...]] = ("follow_up", "single_agent", "full_report")

# `REQUEST_MODELS` holds one name per agent the API can run, agent 19 (`report`) included. Agent 19 *is*
# the full-report route, so it is never a `single_agent` choice: a model that names it has not chosen one
# agent's work, it has chosen the expensive path by another name.
FULL_REPORT_AGENT: Final = "report"
# Where code falls back when the classifier's answer cannot be used and no finished run is in scope.
# `ask` (agents 1-4) is the one route whose request is a bare question -- every other agent needs a gene,
# a variant, a structure or a SMILES string, which the router has no business inventing -- and it answers
# from the literature already indexed. It is a *proposal* like any other: the caller still decides.
FLOOR_AGENT: Final = "ask"

MAX_RUN_ID_CHARS: Final = 64      # a run id is a UUID string; this is a sanity bound, not a format check
MAX_REASON_CHARS: Final = 400     # the reason is one or two sentences of prose, not an essay

# A currency figure or money word in prose that a caller may show a researcher. Narrow on purpose: a
# symbol followed by a digit, or an explicit money word. "percent", "recent" and "descent" do not match
# (the letters are preceded by a word character, so `\b` fails there), and a plain number such as
# "40 trials" does not match either -- only money does.
_MONEY_RE = re.compile(r"[$£€]\s*\d|\b(?:usd|dollars?|cents?)\b", re.IGNORECASE)


class RouterError(RuntimeError):
    """Raised when the router cannot be used at all (for example the agent catalogue has no floor route)."""


class RoutingQuery(BaseModel):
    """A researcher's question, plus the finished run (if any) they are looking at."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(description="The researcher's question, as typed.")
    # Only while a finished run is in scope is `follow_up` a route at all: there is nothing to follow up
    # on otherwise. The router never reads the run itself -- that is ticket C1's package, not this one.
    run_id: str | None = Field(default=None, max_length=MAX_RUN_ID_CHARS,
                               description="A finished run the researcher is asking about, if there is one.")

    @field_validator("question")
    @classmethod
    def _question_within_the_fleet_cap(cls, value: str) -> str:
        """Non-empty, and no longer than the question cap the fleet already enforces."""
        text = value.strip()
        if not text:
            raise ValueError("question must not be empty")
        if len(text) > _max_question_chars():
            raise ValueError(f"question must be at most {_max_question_chars()} characters")
        return text

    @field_validator("run_id")
    @classmethod
    def _run_id_not_blank(cls, value: str | None) -> str | None:
        """A supplied run id must actually be an id, not whitespace."""
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("run_id must not be blank")
        return text

    @property
    def has_run(self) -> bool:
        """True when a finished run is in scope, which is the only time `follow_up` is available."""
        return self.run_id is not None


class RouteDecision(BaseModel):
    """One proposal: which route, why, and -- for callers only -- what that route is estimated to cost."""

    model_config = ConfigDict(extra="forbid", strict=True)

    choice: RouteChoice
    # Set only when `choice` is `single_agent`, and only ever a name validated against `REQUEST_MODELS`.
    agent: str | None = None
    # Prose a caller can show a researcher: why this route fits the question, in research terms. Never a
    # cost (owner's amendment, 2026-12-30) and never a confidence score.
    reason: str
    # Upper-bound USD for the route, from this project's own price table and budget code. `None` means
    # "unknown" exactly as it does in `Budget.cost_usd` -- an unknown cost is never reported as $0.00 --
    # and a caller enforcing a cap must fail closed on it. NOT researcher-facing.
    estimated_usd: float | None = None
    # Developer-facing provenance of `estimated_usd`: which setting and which call pattern produced it.
    # Carries no currency figure, and is not display text.
    estimate_basis: str = ""
    # Who chose: the model's answer was used, or code fell back. A fallback always routes to a cheaper or
    # equal route, never a dearer one.
    decided_by: Literal["model", "code"] = "model"
    # What code refused about the model's answer, verbatim enough to audit: an invented agent name, a
    # refusal, a missing tool call. None when the model's answer was used as given.
    rejected: str | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> RouteDecision:
        """An agent name belongs to `single_agent` alone, and the reason is money-free prose."""
        if self.choice == "single_agent":
            if not self.agent:
                raise ValueError("a single_agent decision must name the agent")
        elif self.agent is not None:
            raise ValueError(f"a {self.choice} decision must not name an agent")
        if not self.reason.strip():
            raise ValueError("reason must not be empty")
        if _MONEY_RE.search(self.reason):
            raise ValueError("reason must not mention money: researchers are not shown an estimated cost")
        return self


class SpecialistShortlist(BaseModel):
    """The few specialists one question needs, or an empty list meaning "no shortlist: plan as before".

    `agents` is validated against the candidate names the caller offered, never against a list written
    here, so a name the model invented cannot reach a dispatcher (rule 4). An empty `agents` is the
    honest answer when the model's reply could not be used: the caller then plans over every candidate,
    which is what it did before a shortlist existed. Narrowing is the risky direction here -- a wrong
    shortlist drops the specialist that mattered -- so code never narrows on its own.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    agents: tuple[str, ...] = ()
    reason: str
    decided_by: Literal["model", "code"] = "model"
    rejected: str | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> SpecialistShortlist:
        """Distinct names, money-free prose, and no shortlist without a reason."""
        if len(set(self.agents)) != len(self.agents):
            raise ValueError("a shortlist must not name the same specialist twice")
        if not self.reason.strip():
            raise ValueError("reason must not be empty")
        if _MONEY_RE.search(self.reason):
            raise ValueError("reason must not mention money: researchers are not shown an estimated cost")
        return self

    @property
    def narrowed(self) -> bool:
        """True when this shortlist actually constrains the plan."""
        return bool(self.agents)


def mentions_money(text: str) -> bool:
    """True when prose carries a currency figure or a money word (so it may not be used as a `reason`)."""
    return bool(_MONEY_RE.search(text))


def dispatchable_agents() -> tuple[str, ...]:
    """Every agent name the router may propose for `single_agent`, from `REQUEST_MODELS` (never a copy).

    Agent 19 (`report`) is excluded: it is the `full_report` route, not one agent's work. The import is
    deferred because `bioagents.api.schemas` imports every agent module (and with them rdkit, scanpy and
    numpy) to reuse their validation limits, which would make `import bioagents.router` cost seconds.
    """
    from bioagents.api.schemas import REQUEST_MODELS

    return tuple(sorted(name for name in REQUEST_MODELS if name != FULL_REPORT_AGENT))


def agent_catalogue() -> dict[str, str]:
    """Each dispatchable agent name with the one-line description the API publishes for it."""
    from bioagents.api.schemas import AGENT_DESCRIPTIONS

    return {name: AGENT_DESCRIPTIONS[name] for name in dispatchable_agents() if name in AGENT_DESCRIPTIONS}


def check_agent_name(name: str | None) -> str | None:
    """The name if `REQUEST_MODELS` holds it as a dispatchable agent, else None (rule 4).

    This is the check that stops a name the model invented from ever reaching a dispatcher. It answers
    None rather than raising, because an unusable name is a routing decision (route down), not a crash.
    """
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    return cleaned if cleaned in dispatchable_agents() else None


def floor_agent() -> str:
    """`FLOOR_AGENT`, confirmed against `REQUEST_MODELS`; raises if the catalogue no longer holds it.

    Code's fallback must be a name a caller can actually dispatch. If `ask` ever leaves `REQUEST_MODELS`
    this fails loudly here rather than handing back a name nothing can run.
    """
    if FLOOR_AGENT not in dispatchable_agents():
        raise RouterError(f"the floor route {FLOOR_AGENT!r} is not in REQUEST_MODELS; the router has no fallback")
    return FLOOR_AGENT


def _max_question_chars() -> int:
    """The fleet's shared question cap, read from the module that defines it rather than copied."""
    from bioagents.agents.orchestrator import MAX_QUESTION_CHARS

    return MAX_QUESTION_CHARS


def _one_call_usd(model: str, settings: Settings) -> float | None:
    """Upper-bound USD for one model call on `model`, from agent 19's own budget code.

    `Budget.projected_cost` is the project's existing pre-call projection: the input tokens of a loop's
    first call (`FIRST_CALL_INPUT_TOKENS`) priced at the cache-write rate, plus `max_tokens` of output at
    the output rate, both at the price tier that prompt size selects. Nothing here invents a token count
    or a price: the tokens come from that module, `max_tokens` is `LLMRequest`'s own default (the same
    16,000 `LoopConfig` uses) and the prices come from `Settings.model_prices_usd_per_mtok`.
    """
    from bioagents.agents.orchestrator import Budget

    budget = Budget.from_settings(settings)
    probe = LLMRequest(
        model=model,
        system="",
        messages=[Message(role="user", content="")],  # one message: projected as a loop's first call
        timeout_s=settings.llm_timeout_s,
    )
    return budget.projected_cost(probe)


def estimate_route_usd(choice: RouteChoice, settings: Settings) -> float | None:
    """Upper-bound USD for a route, or None when a model it would use has no price on file.

    Not researcher-facing (owner's amendment, 2026-12-30); it exists so a caller can enforce a cap or
    ask for confirmation before the expensive path starts.

    * `full_report` is `Settings.report_max_usd`, the cap agent 19 enforces call by call -- a report
      cannot cost more than that, and measured reviewed reports have cost well under it.
    * `single_agent` is `Settings.max_steps` calls on `Settings.agent_model`, the loop's own limits.
    * `follow_up` is one call on `Settings.agent_model`, which is the model contract 21.3 routes a
      conversation turn to; if ticket C1 adds a separate chat-model setting, this should read that.

    All three are upper bounds, so the cheap routes are never understated and the dear one is never
    understated either. None is returned unchanged rather than as 0.0, so a caller fails closed.
    """
    if choice == "full_report":
        return float(settings.report_max_usd)
    per_call = _one_call_usd(settings.agent_model, settings)
    if per_call is None:
        logger.warning("model %r has no price in Settings.model_prices_usd_per_mtok; route cost is unknown",
                       settings.agent_model)
        return None
    calls = 1 if choice == "follow_up" else settings.max_steps
    return per_call * calls


def estimate_basis(choice: RouteChoice) -> str:
    """Where `estimated_usd` for this route came from. Developer-facing provenance, money-free."""
    if choice == "full_report":
        return ("upper bound: Settings.report_max_usd, the cap agent 19's Budget enforces before every call "
                "(measured reviewed reports have come in under it)")
    if choice == "single_agent":
        return ("upper bound: Settings.max_steps calls on Settings.agent_model, each projected by "
                "agents.orchestrator.Budget.projected_cost at Settings.model_prices_usd_per_mtok")
    return ("upper bound: one call on Settings.agent_model, projected by "
            "agents.orchestrator.Budget.projected_cost at Settings.model_prices_usd_per_mtok")


def build_decision(choice: RouteChoice, reason: str, settings: Settings, *, agent: str | None = None,
                   decided_by: Literal["model", "code"] = "model", rejected: str | None = None) -> RouteDecision:
    """One `RouteDecision` with its cost estimate filled in from the price table."""
    return RouteDecision(
        choice=choice,
        agent=agent,
        reason=reason.strip()[:MAX_REASON_CHARS],
        estimated_usd=estimate_route_usd(choice, settings),
        estimate_basis=estimate_basis(choice),
        decided_by=decided_by,
        rejected=rejected,
    )


__all__ = [
    "CHOICES_CHEAPEST_FIRST",
    "FLOOR_AGENT",
    "FULL_REPORT_AGENT",
    "MAX_REASON_CHARS",
    "MAX_RUN_ID_CHARS",
    "RouteChoice",
    "RouteDecision",
    "RouterError",
    "RoutingQuery",
    "SpecialistShortlist",
    "agent_catalogue",
    "build_decision",
    "check_agent_name",
    "dispatchable_agents",
    "estimate_basis",
    "estimate_route_usd",
    "floor_agent",
    "mentions_money",
]
