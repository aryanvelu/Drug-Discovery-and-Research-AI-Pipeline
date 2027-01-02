"""Agent 19, the report writer / orchestrator (contract 19.5), adversarially, with no network, database or real model.

What is faked: the LLM (FakeLLMClient, wrapped by the orchestrator's own BudgetedLLM), `run_specialist` (each
specialist is a stub returning an AgentResult, and may itself call `env.llm` to prove specialist model calls are
budgeted), `ledger.entries_for_run` (an in-memory ledger, filtered by run and by `verified` the way the SQL is), and
the connection factory (answers only the two read-only reference queries). Everything else is the real module: the
routing, the plan and draft tools run through the real agent loop and tool registry, the sentence guard, the
budget, the review step and the markdown writer.

Owner's budget, verbatim: "$1, 40 steps, 8 calls" (contract 19, owner answers).
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bioagents.agents import orchestrator as orch
from bioagents.agents.orchestrator import (
    CLOUD_GPU_RE,
    Budget,
    BudgetedLLM,
    BudgetExceeded,
    PlanTaskInput,
    check_plan_task,
    code_route,
    guard_sentences,
    make_submit_draft_tool,
    make_submit_plan_tool,
    sentence_failure,
    write_report,
)
from bioagents.cli import Deps
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import LLMRequest, LLMResponse, Message, ToolCall, Usage
from bioagents.orchestrator.adapters import SpecialistEnv
from bioagents.router import SHORTLIST_TOOL_NAME
from bioagents.orchestrator.models import (
    CACHE_READ_INPUT_MULTIPLIER,
    CACHE_WRITE_INPUT_MULTIPLIER,
    AgentResult,
    LedgerEntry,
    call_cost_usd,
    estimate_cost,
)
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry

RUN = "11111111-2222-4333-8444-555555555555"
OTHER_RUN = "22222222-3333-4444-8555-666666666666"
NOW = datetime(2026, 11, 7, 12, 0, tzinfo=UTC)
CTX = ToolContext(run_id=RUN)

LIT_Q = "When was the TREM2 microglia paper in the index published?"
ORCH_Q = "What do TREM2 variants and TREM2 levels tell us about Alzheimer disease?"

# The routed defaults (CLAUDE.md's model-routing block, contract 20.2, owner 2026-12-29): the reasoning, report and
# critic routes moved to the 5-6 generation at identical prices. The superseded 5-5 ids stay priced so they can be
# pinned through the environment, and are written out in full wherever a test pins one on purpose.
HAIKU, SONNET, OPUS, FABLE = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6", "claude-fable-5-1"
OLD_SONNET, OLD_OPUS = "claude-sonnet-5-5", "claude-opus-5-5"


# ====================================================================== ledger entries


def _entry(entry_id: int, kind: str, source_ref: str, claim: str, tier: str, quote: str | None, *,
           verified: bool = True, run: str = RUN, produced_by: str = "literature_qa") -> LedgerEntry:
    return LedgerEntry(id=entry_id, run_id=run, kind=kind, source_ref=source_ref, claim_text=claim, quote=quote,
                       evidence_tier=tier, produced_by=produced_by, verified=verified,
                       verification="checked" if verified else "failed", parent_ids=[], created_at=NOW)


@pytest.fixture(autouse=True)
def no_retraction_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review fix 5 added a code-only retraction check to the agent-2 route; stub it so no test reaches Crossref
    or Europe PMC. Tests of the check itself live in test_orchestrator_review_fixes.py."""
    monkeypatch.setattr(orch, "check_retraction",
                        lambda doi=None, pmid=None, **kw: SimpleNamespace(status="none_found", message="none found"))


def lit(entry_id: int, claim: str, chunk: int, quote: str, **kw: Any) -> LedgerEntry:
    return _entry(entry_id, "chunk_ref", f"chunk:{chunk}", claim, "literature", quote, **kw)


def doc_meta(entry_id: int, claim: str, document: int, field: str, value: str, **kw: Any) -> LedgerEntry:
    return _entry(entry_id, "metadata", f"document:{document}#{field}", claim, "literature", value, **kw)


def db(entry_id: int, claim: str, tool: str, **kw: Any) -> LedgerEntry:
    return _entry(entry_id, "metadata", f"tool:{tool}", claim, "database", None, **kw)


def comp(entry_id: int, claim: str, tool: str, **kw: Any) -> LedgerEntry:
    return _entry(entry_id, "computation", f"tool:{tool}", claim, "computational_prediction", None, **kw)


def crit(entry_id: int, claim: str, **kw: Any) -> LedgerEntry:
    return _entry(entry_id, "critique", "agent18:statement:0:citation:blocker:code", claim,
                  "computational_prediction", None, produced_by="critique", **kw)


L1 = lit(1, "TREM2 R47H carriers had a 2.9-fold higher Alzheimer disease risk.", 10,
         "R47H carriers had a 2.9-fold higher risk")
L2 = lit(2, "TREM2 is expressed by microglia in the brain.", 20, "TREM2 is expressed by microglia")
L3 = comp(3, "Predicted Vina score for CCO against 5ELI was -7.1 kcal/mol.", "dock_compound:5ELI:CCO",
          produced_by="dock")
L4 = db(4, "ClinVar lists 12 TREM2 variants as pathogenic.", "summarise_evidence", produced_by="variant")
L5 = lit(5, "Microglia cluster around amyloid plaques.", 11, "Microglia cluster around amyloid plaques")
HAPPY_ENTRIES = [L1, L2, L3, L4, L5]
CHUNK_DOCS = {10: 100, 11: 100, 20: 200}
DOCUMENTS = {
    100: {"id": 100, "title": "TREM2 variants in Alzheimer disease", "authors": [{"family": "Smith", "given": "Jane"}],
          "journal": "Nature", "pub_year": 2022, "doi": "10.1038/s100", "pmid": None, "pmcid": None},
    200: {"id": 200, "title": "Microglial TREM2", "authors": [{"family": "Doe", "given": "John"}],
          "journal": "Cell", "pub_year": 2021, "doi": None, "pmid": "123456", "pmcid": None},
}


# ====================================================================== scripted model replies

_ids = iter(range(1, 10_000))


def call(name: str, payload: dict[str, Any]) -> LLMResponse:
    return tool_call_response(ToolCall(id=f"toolu_{next(_ids)}", name=name, input=payload))


def end(text: str = "done.") -> LLMResponse:
    return text_response(text)


def refusal() -> LLMResponse:
    return LLMResponse(text="", stop_reason="refusal", model="fake-model", assistant_content=[])


def route(choice: str) -> LLMResponse:
    return call("route_question", {"route": choice})


def shortlist(*agents: str, reason: str = "These specialists cover the question.") -> LLMResponse:
    """The router's answer to "which specialists does this question need"."""
    return call("select_specialists", {"agents": list(agents), "reason": reason})


# What `World` answers the shortlist call with unless a test scripts its own: a reply code cannot use, so
# the plan is not narrowed and every plannable specialist stays available -- the behaviour these tests
# were written against. A test of the narrowed plan scripts `shortlist(...)` itself.
UNNARROWED = end


class ShortlistAware:
    """The scripted client, with agent 19's shortlist call answered off the positional script.

    Every orchestrated report asks the router which specialists the question needs before it plans. That
    call is not what these tests are about, so its reply comes from `shortlisted` and consumes no script
    entry: a test still scripts the plan, the draft and the review in order. Its requests are recorded
    separately, so a test that checks what every request carries can ask for them.
    """

    def __init__(self, inner: FakeLLMClient | list[Any], shortlisted: LLMResponse | None = None) -> None:
        # A list is accepted so that `type(w.fake)([...])` re-scripts a world the way it always did.
        self.inner = FakeLLMClient(list(inner)) if isinstance(inner, list) else inner
        self.shortlisted = shortlisted if shortlisted is not None else UNNARROWED()
        self.shortlist_requests: list[Any] = []

    def complete(self, request: Any) -> LLMResponse:
        if any(tool.name == SHORTLIST_TOOL_NAME for tool in (request.tools or ())):
            self.shortlist_requests.append(request)
            return self.shortlisted
        return self.inner.complete(request)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def ptask(agent: str = "literature_qa", question: str = "What is known about TREM2 in microglia?", *,
          topic: str = "Literature", gene: str = "", hgnc_id: str = "", uniprot_id: str = "",
          sites: list[str] | None = None, smiles: list[str] | None = None, gpu: bool = False) -> dict[str, Any]:
    return {"agent": agent, "topic": topic, "question": question, "gene": gene, "hgnc_id": hgnc_id,
            "uniprot_id": uniprot_id, "sites": sites or [], "smiles": smiles or [], "needs_cloud_gpu": gpu}


def plan(*tasks: dict[str, Any], note: str = "") -> LLMResponse:
    return call("submit_plan", {"tasks": list(tasks), "note": note})


def draft(summary: list[str] | None = None, topics: list[tuple[str, list[str]]] | None = None,
          computational: list[str] | None = None) -> LLMResponse:
    return call("submit_draft", {"summary": summary or [],
                                 "topics": [{"title": t, "sentences": s} for t, s in (topics or [])],
                                 "computational": computational or []})


HAPPY_PLAN = plan(ptask(), ptask("variant", "Summarise ClinVar evidence for TREM2 R47H.", topic="Variants"),
                  ptask("dock", "Dock CCO against TREM2 5ELI with local AutoDock Vina.", topic="Docking",
                        smiles=["CCO"]))
HAPPY_DRAFT = draft(
    summary=["TREM2 is expressed by microglia [L2]."],
    topics=[("Literature", ["TREM2 R47H carriers had a 2.9-fold higher Alzheimer disease risk [L1].",
                            "Microglia cluster around amyloid plaques [L5]."]),
            ("Variants", ["ClinVar lists 12 TREM2 variants as pathogenic [L4]."])],
    computational=["The predicted Vina score for CCO against 5ELI was -7.1 kcal/mol [L3]."],
)
HAPPY_IDS = {"literature_qa": [1, 2, 5], "variant": [4], "dock": [3]}


# ====================================================================== the fake world


def result(agent: str, ids: list[int] | tuple[int, ...] = (), status: str = "ok", **kw: Any) -> AgentResult:
    return AgentResult(agent=agent, status=status, summary=f"{agent}: {status}", ledger_ids=list(ids), **kw)


def clean_review(env: Any, task: Any) -> AgentResult:
    return result("critique", verdict="pass")


class FakeConn:
    """Answers only the two read-only reference queries of the orchestrator."""

    def __init__(self, world: World) -> None:
        self.world = world

    def execute(self, sql: str, params: Any = None) -> Any:
        wanted = list(params[0]) if params else []
        if sql == orch._CHUNK_DOC_SQL:
            rows = [{"id": c, "document_id": self.world.chunk_docs[c]} for c in wanted if c in self.world.chunk_docs]
        elif sql == orch._REFERENCE_DOC_SQL:
            rows = [self.world.documents[d] for d in wanted if d in self.world.documents]
        else:
            raise AssertionError(f"unexpected SQL: {sql}")
        self.world.queries.append(sql)
        return SimpleNamespace(fetchall=lambda: rows)

    def close(self) -> None:
        self.world.closed += 1


class World:
    """One write_report call's fakes; `behaviours[agent](env, task)` returns that specialist's AgentResult."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: list[Any], *,
                 settings: Settings | None = None, entries: list[LedgerEntry] | None = None,
                 ids: dict[str, list[int]] | None = None,
                 behaviours: dict[str, Callable[[Any, Any], AgentResult]] | None = None,
                 shortlisted: LLMResponse | None = None) -> None:
        self.fake = ShortlistAware(FakeLLMClient(list(script)),
                                   shortlisted if shortlisted is not None else UNNARROWED())
        self.sink = MemorySink()
        self.logger = StepLogger(RUN, [self.sink])
        self.settings = settings or Settings()
        self.entries = list(entries if entries is not None else HAPPY_ENTRIES)
        self.chunk_docs = dict(CHUNK_DOCS)
        self.documents = dict(DOCUMENTS)
        self.queries: list[str] = []
        self.closed = 0
        self.calls: list[tuple[Any, Any]] = []
        self.out = tmp_path / "reports"
        ids = HAPPY_IDS if ids is None else ids
        self.behaviours: dict[str, Callable[[Any, Any], AgentResult]] = {
            agent: (lambda env, task, _a=agent, _i=tuple(agent_ids): result(_a, _i)) for agent, agent_ids in ids.items()
        }
        self.behaviours.setdefault("critique", clean_review)
        self.behaviours.update(behaviours or {})
        monkeypatch.setattr(orch, "run_specialist", self._run_specialist)
        monkeypatch.setattr(orch.ledger_store, "entries_for_run", self._entries_for_run)
        deps = Deps(settings=self.settings, cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")
        self.env = SpecialistEnv(deps=deps, conn_factory=lambda: FakeConn(self), embedder=object(), llm=self.fake,
                                 step_logger=self.logger, curate=False)

    def _run_specialist(self, env: Any, task: Any) -> AgentResult:
        self.calls.append((env, task))
        behaviour = self.behaviours.get(task.agent)
        if behaviour is None:
            return result(task.agent, status="not_found")
        return behaviour(env, task)

    def _entries_for_run(self, conn: Any, run_id: str, *, verified_only: bool = False) -> list[LedgerEntry]:
        assert isinstance(conn, FakeConn)
        return [e for e in self.entries if e.run_id == run_id and (e.verified or not verified_only)]

    def run(self, question: Any = ORCH_Q) -> orch.OrchestratorReport:
        return write_report(question, env=self.env, settings=self.settings, out_dir=self.out, now=lambda: NOW)

    @property
    def agents_called(self) -> list[str]:
        return [task.agent for _env, task in self.calls]

    def files(self) -> list[str]:
        return sorted(p.name for p in self.out.iterdir()) if self.out.exists() else []

    def steps(self, kind: str, name: str) -> list[Any]:
        return [r for r in self.sink.records if r.kind == kind and r.name == name]


def happy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> World:
    return World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end()], **kw)


def usage_response(model_tokens_in: int = 0, tokens_out: int = 0, **extra: int) -> LLMResponse:
    return text_response("ok", usage=Usage(input_tokens=model_tokens_in, output_tokens=tokens_out, **extra))


def request(model: str = HAIKU) -> LLMRequest:
    return LLMRequest(model=model, system="s", messages=[Message(role="user", content="q")])


def budget(settings: Settings | None = None, **overrides: Any) -> Budget:
    b = Budget.from_settings(settings or Settings())
    for key, value in overrides.items():
        setattr(b, key, value)
    return b


# ====================================================================== budget: prices and cost


def test_prices_are_the_claude_md_ones() -> None:
    """Exactly the table CLAUDE.md's model-routing block and contract 20.2 document, so the code's prices and the
    documented prices cannot drift apart.

    CLAUDE.md: Haiku 5.5 "$0.10 / $0.50 per M tokens up to a 100K-token prompt, $0.50 / $2.50 above it"; Opus 5.6
    $4 / $20; Sonnet 5.6 $2 / $10; Fable 5.1 $10 / $50; and "the previous IDs stay priced in
    model_prices_usd_per_mtok, so REASONING_MODEL / REPORT_MODEL / CRITIC_MODEL can pin them without the budget
    failing closed" -- hence the 5-5 rows at the same prices as their 5-6 replacements.
    """
    documented = {
        HAIKU: (0.10, 0.50, 100_000, 0.50, 2.50),
        SONNET: (2.0, 10.0), OLD_SONNET: (2.0, 10.0),
        OPUS: (4.0, 20.0), OLD_OPUS: (4.0, 20.0),
        FABLE: (10.0, 50.0),
    }
    prices = Settings().model_prices_usd_per_mtok
    assert set(prices) == set(documented)  # no model priced in code that the docs do not list, and none missing
    for model, value in documented.items():
        assert prices[model] == pytest.approx(value), model
    # and every model the defaults actually route to is one of them (an unpriced default fails every run closed)
    s = Settings()
    assert {s.agent_model, s.reasoning_model, s.report_model, s.critic_model} <= set(prices)


def test_the_owner_budget_is_the_default() -> None:
    s = Settings()
    assert (s.report_max_usd, s.report_max_steps, s.report_max_specialist_calls) == (1.0, 40, 8)


@pytest.mark.parametrize("model, usage, expected", [
    # Haiku's input price is $0.10/M only inside its base tier, so the rate is read off a 100,000-token prompt
    # (contract 20.2); a 1M-token prompt is above the threshold and is billed at $0.50/M.
    (HAIKU, {"input_tokens": 100_000}, 0.01),
    (HAIKU, {"input_tokens": 1_000_000}, 0.50),
    (HAIKU, {"output_tokens": 1_000_000}, 0.50),  # output alone: the prompt is empty, so the base tier
    (OPUS, {"input_tokens": 1_000_000, "output_tokens": 1_000_000}, 24.0),
    (FABLE, {"input_tokens": 1_000_000, "output_tokens": 1_000_000}, 60.0),
    # cache tokens at Anthropic's documented rates (contract 19.10): a read at 0.1x the input price, a 5-minute
    # write at 1.25x it
    (OPUS, {"cache_read_tokens": 1_000_000}, 0.4),
    (OPUS, {"cache_write_tokens": 1_000_000}, 5.0),
    # The mixed read/write shape, inside one Haiku tier and then above it: (0.1 x reads + 1.25 x writes) at the
    # tier's input rate. 100,000 prompt tokens -> $0.10/M; 1,000,000 -> $0.50/M, five times as much.
    (HAIKU, {"cache_read_tokens": 50_000, "cache_write_tokens": 50_000}, 0.00675),
    (HAIKU, {"cache_read_tokens": 500_000, "cache_write_tokens": 500_000}, 0.3375),
])
def test_call_cost_from_tokens(model: str, usage: dict[str, int], expected: float) -> None:
    assert call_cost_usd(model, usage, Settings().model_prices_usd_per_mtok) == pytest.approx(expected)


def test_cache_multipliers_are_the_documented_rates() -> None:
    assert (CACHE_READ_INPUT_MULTIPLIER, CACHE_WRITE_INPUT_MULTIPLIER) == (0.1, 1.25)


def test_unknown_model_cost_is_none_and_poisons_the_total() -> None:
    prices = Settings().model_prices_usd_per_mtok
    assert call_cost_usd("claude-mystery-9", {"input_tokens": 1}, prices) is None
    assert estimate_cost({HAIKU: {"input_tokens": 1}, "claude-mystery-9": {"input_tokens": 0}}, prices) is None


# ====================================================================== budget: the BudgetedLLM gate


def test_cost_reaching_one_dollar_refuses_the_next_call_before_it_is_sent() -> None:
    b = budget()
    fake = FakeLLMClient([usage_response(250_000)] * 2)  # opus input: 250k tokens = $1.00 exactly
    llm = BudgetedLLM(fake, b)
    llm.complete(request(OPUS))
    assert b.cost_usd() == pytest.approx(1.0)
    with pytest.raises(BudgetExceeded):
        llm.complete(request(OPUS))
    assert len(fake.requests) == 1  # refused before the request reached the client
    assert "report_max_usd" in (b.stop_reason or "")


def test_a_call_whose_projection_fits_is_sent_near_the_cap() -> None:
    """Live-run fix 4a: near the cap, a call is still sent when its projected cost fits (a small Haiku call)."""
    b = budget()
    # 1.94M prompt tokens are above Haiku's 100K threshold, so they bill at $0.50/M (contract 20.2): $0.97 spent.
    fake = FakeLLMClient([usage_response(1_940_000), usage_response(0)])
    llm = BudgetedLLM(fake, b)
    llm.complete(request(HAIKU))
    small = request(HAIKU).model_copy(update={"max_tokens": 1000})
    llm.complete(small)
    assert len(fake.requests) == 2 and b.stop_reason is None


def test_ten_calls_of_ten_cents_stop_exactly_at_one_dollar_with_no_float_drift() -> None:
    # Non-vacuity: summing ten float costs of 0.1 falls short of 1.0, so a cost kept as a running float would
    # allow an eleventh call. Cost is computed from summed integer tokens instead.
    running = 0.0
    for _ in range(10):
        running += 0.1  # a running total, as a per-call cost accumulator would keep it (sum() compensates)
    assert running < 1.0
    b = budget()
    # Ten cents of Haiku each: every call's prompt is 200k tokens, above the 100K threshold, so $0.50/M applies
    # to all ten and to their sum (contract 20.2) -- one tier throughout, so "ten calls of ten cents" still holds.
    fake = FakeLLMClient([usage_response(200_000) for _ in range(11)])
    llm = BudgetedLLM(fake, b)
    for _ in range(10):
        llm.complete(request(HAIKU))
    assert b.cost_usd() == pytest.approx(1.0)
    # the non-drift proof: a running float total would be under $1 here and would let an eleventh call through
    with pytest.raises(BudgetExceeded):
        llm.complete(request(HAIKU))
    assert len(fake.requests) == 10


def test_the_call_that_would_cross_the_cap_is_never_sent() -> None:
    """Live-run fix 4a: the old rule let one call overrun (the live run reached $1.47); now a call whose projected
    cost would cross the cap is refused before it is sent, so spend stays at or under $1."""
    b = budget()
    fake = FakeLLMClient([usage_response(240_000), usage_response(0)])
    llm = BudgetedLLM(fake, b)
    llm.complete(request(OPUS))          # $0.96 spent
    with pytest.raises(BudgetExceeded):
        llm.complete(request(OPUS))      # projected Opus call would cross $1: never sent
    assert len(fake.requests) == 1
    assert b.cost_usd() <= 1.0


def test_forty_calls_then_refused() -> None:
    b = budget()
    fake = FakeLLMClient([usage_response(0) for _ in range(41)])
    llm = BudgetedLLM(fake, b)
    for _ in range(40):
        llm.complete(request(HAIKU))
    with pytest.raises(BudgetExceeded):
        llm.complete(request(HAIKU))
    assert len(fake.requests) == 40 and b.steps == 40
    assert "report_max_steps" in (b.stop_reason or "")


def test_a_model_with_no_price_is_refused_before_any_request() -> None:
    b = budget()
    fake = FakeLLMClient([usage_response(0)])
    with pytest.raises(BudgetExceeded):
        BudgetedLLM(fake, b).complete(request("claude-mystery-9"))
    assert fake.requests == [] and b.steps == 0
    assert "cost unknown" in (b.stop_reason or "")


def test_a_failed_call_still_counts_as_a_step() -> None:
    b = budget()
    fake = FakeLLMClient([RuntimeError("timeout")])
    with pytest.raises(RuntimeError):
        BudgetedLLM(fake, b).complete(request(HAIKU))
    assert b.steps == 1


def test_the_first_stop_reason_is_kept() -> None:
    b = budget(max_steps=1)
    llm = BudgetedLLM(FakeLLMClient([usage_response(0)]), b)
    llm.complete(request(HAIKU))
    with pytest.raises(BudgetExceeded):
        llm.complete(request(HAIKU))
    first = b.stop_reason
    with pytest.raises(BudgetExceeded):
        llm.complete(request("claude-mystery-9"))
    assert b.stop_reason == first


def test_eight_specialist_calls_then_refused() -> None:
    b = budget()
    assert [b.before_specialist() for _ in range(8)] == [None] * 8
    reason = b.before_specialist()
    assert reason and "report_max_specialist_calls" in reason
    assert b.specialist_calls == 8 and b.stop_reason == reason


def test_a_specialist_call_is_refused_once_the_money_is_spent() -> None:
    b = budget()
    b.after_call(OPUS, Usage(input_tokens=250_000))
    assert b.before_specialist() is not None
    assert b.specialist_calls == 0


# ====================================================================== routing


@pytest.mark.parametrize("question", [
    "Is TREM2 differentially expressed in Alzheimer disease?",
    "What does ClinVar say about TREM2 R47H?",
    "Which compounds bind GBA1?",
    "Design an experiment to test TREM2 knockdown in microglia.",
    "Rank targets for Parkinson disease.",
    "What pathways is SNCA in?",
    "Are there trials of LRRK2 inhibitors?",
    "Is the effect of p.R47H on TREM2 known",
    "When was the TREM2 paper published? Who wrote it?",
])
def test_code_route_orchestrates_specialist_and_multi_questions(question: str) -> None:
    assert code_route(question) == "orchestrate"


@pytest.mark.parametrize("question", [LIT_Q, "What did the 2022 Nature paper report about microglia in APOE carriers?"])
def test_code_route_leaves_a_plain_literature_question_to_the_model(question: str) -> None:
    assert code_route(question) is None


def test_a_specialist_question_is_orchestrated_with_no_routing_call(tmp_path, monkeypatch) -> None:
    w = happy(tmp_path, monkeypatch)
    report = w.run(ORCH_Q)
    assert report.route == "orchestrated"
    assert all(r.tools[0].name != "route_question" for r in w.fake.requests)


def test_a_literature_question_makes_one_routing_call_on_the_agent_model(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("literature_qa")], ids={"literature_qa": [1, 2]})
    report = w.run(LIT_Q)
    assert len(w.fake.requests) == 1
    req = w.fake.requests[0]
    assert req.model == w.settings.agent_model == HAIKU
    assert [t.name for t in req.tools] == ["route_question"] and req.tools[0].strict is True
    assert json.loads(req.messages[0].content) == {"question": LIT_Q}  # the question goes in as data
    assert report.route == "literature_qa" and report.status == "ok"
    assert w.agents_called == ["literature_qa"]  # one specialist call, no review


def test_the_agent2_route_saves_an_unreviewed_report(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("literature_qa")], ids={"literature_qa": [1, 2]})
    report = w.run(LIT_Q)
    assert report.markdown_path == w.out / f"{RUN}.md"
    text = report.markdown_path.read_text()
    assert orch.UNREVIEWED_NOTE in text  # the "unreviewed" banner
    assert "Not reviewed by agent 18" in text.split("## Question")[0]  # in the banner, above the body
    assert "[L1]" in text and "[L2]" in text
    assert report.specialist_calls == 1 and report.steps_used == 1


def test_the_agent2_route_says_so_when_nothing_relevant_was_found(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("literature_qa")], ids={"literature_qa": []})
    report = w.run(LIT_Q)
    text = report.markdown_path.read_text()
    assert "No relevant, verified answer was found" in text
    assert report.ledger_ids == []


@pytest.mark.parametrize("reply", [
    end("I think literature_qa"),                          # no tool call
    call("route_question", {"route": "agent2"}),           # a value outside the enum
    call("route_question", {}),                            # nothing chosen
    call("other_tool", {"route": "literature_qa"}),        # the wrong tool
    tool_call_response(ToolCall(id="a", name="route_question", input={"route": "literature_qa"}),
                       ToolCall(id="b", name="route_question", input={"route": "literature_qa"})),  # two answers
    RuntimeError("the routing call timed out"),            # the call failed
    LLMResponse(text="", stop_reason="max_tokens", model="m",
                tool_calls=[ToolCall(id="t", name="route_question", input={"route": "literature_qa"})]),
])
def test_an_unreadable_or_failed_routing_reply_orchestrates(tmp_path, monkeypatch, reply) -> None:
    w = World(tmp_path, monkeypatch, [reply, refusal()])
    report = w.run(LIT_Q)
    assert report.route == "orchestrated"
    # the next call is the planner, on report_model (contract 19.11)
    assert w.fake.requests[1].model == w.settings.report_model
    assert w.fake.requests[1].tools[0].name == "submit_plan"
    assert w.agents_called == []


def test_a_routing_refusal_is_refused_with_no_specialist_and_no_file(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [refusal()])
    report = w.run(LIT_Q)
    assert report.status == "refused"
    assert w.agents_called == [] and w.files() == []
    assert len(w.fake.requests) == 1


def test_a_cloud_gpu_question_is_refused_before_any_model_call(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [])
    report = w.run("Run AlphaFold-Multimer on the TREM2 and TYROBP complex")
    assert report.status == "refused" and w.fake.requests == [] and w.files() == []
    assert any("cloud GPU" in item for item in report.not_completed)


# ====================================================================== planning


def _plan_input(n: int, agent: str = "literature_qa") -> dict[str, Any]:
    return {"tasks": [ptask(agent, f"Question number {i} about TREM2?") for i in range(n)], "note": ""}


def test_submit_plan_accepts_eight_tasks_and_rejects_nine_before_its_body() -> None:
    sink: list[Any] = []
    registry = ToolRegistry()
    registry.register(make_submit_plan_tool(sink))
    rejected = registry.execute("submit_plan", _plan_input(9), CTX)
    assert rejected.ok is False and rejected.error_kind == "invalid_arguments" and sink == []
    accepted = registry.execute("submit_plan", _plan_input(8), CTX)
    assert accepted.ok is True and len(sink[-1]) == 8


def test_submit_plan_rejects_an_empty_plan() -> None:
    registry = ToolRegistry()
    sink: list[Any] = []
    registry.register(make_submit_plan_tool(sink))
    assert registry.execute("submit_plan", _plan_input(0), CTX).ok is False and sink == []


@pytest.mark.parametrize("agent", ["critique", "orchestrator", "report", "agent18", "literature-qa"])
def test_depth_one_a_plan_naming_critique_or_the_orchestrator_is_rejected(agent: str) -> None:
    sink: list[Any] = []
    registry = ToolRegistry()
    registry.register(make_submit_plan_tool(sink))
    out = registry.execute("submit_plan", {"tasks": [ptask(agent)], "note": ""}, CTX)
    assert out.ok is False and out.error_kind == "invalid_arguments" and sink == []


def test_accepted_twin_every_plannable_agent_is_accepted_by_the_schema() -> None:
    for agent in sorted(orch.PLANNABLE):
        PlanTaskInput.model_validate(ptask(agent))
    assert "critique" not in orch.PLANNABLE


def test_a_model_that_keeps_naming_critique_gets_no_plan_and_runs_nothing(tmp_path, monkeypatch) -> None:
    bad = plan(ptask("critique"))
    w = World(tmp_path, monkeypatch, [bad, bad, bad])
    report = w.run()
    assert report.status == "error" and w.agents_called == [] and w.files() == []
    assert len(w.fake.requests) == orch.PLAN_MAX_STEPS


def test_the_planner_is_asked_for_one_less_than_the_specialist_limit(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [refusal()])
    w.run()
    payload = json.loads(w.fake.requests[0].messages[0].content)
    assert payload["max_tasks"] == 7
    assert payload["budget"] == {"max_usd": 1.0, "max_model_calls": 40, "max_specialist_calls": 8}


@pytest.mark.parametrize("question", [
    "Run AlphaFold-Multimer on TREM2 with TYROBP.",
    "Predict the complex with ColabFold.",
    "Run molecular dynamics of the TREM2 ectodomain.",
    "Run MD simulations of R47H.",
    "Use a cloud GPU to model the dimer.",
    "Predict the structure of the TREM2-TYROBP complex.",
    "Fold the complex of APOE and TREM2.",
    "Model it with AlphaFold3.",
    "Use RoseTTAFold to model the interface.",
])
def test_a_cloud_gpu_task_is_refused(question: str) -> None:
    planned, problem = check_plan_task(PlanTaskInput.model_validate(ptask("structure", question)))
    assert problem is None and planned is not None
    assert planned.task is None and planned.refusal and "cloud GPU" in planned.refusal


def test_a_task_flagged_needs_cloud_gpu_is_refused_whatever_its_wording() -> None:
    planned, _ = check_plan_task(PlanTaskInput.model_validate(ptask("structure", "Check N409 in 2V3D.", gpu=True)))
    assert planned is not None and planned.task is None and planned.refusal


@pytest.mark.parametrize("agent, question, extra", [
    ("dock", "Dock CCO against TREM2 with local AutoDock Vina.", {"smiles": ["CCO"]}),
    ("structure", "Check the AlphaFold DB predicted structure of GBA1 at N409.", {}),
    ("structure", "Measure the distance in experimental PDB structure 2V3D.", {}),
    ("literature_qa", "What do papers report about microglial dynamics?", {}),
])
def test_accepted_twin_local_and_precomputed_tasks_run(agent: str, question: str, extra: dict[str, Any]) -> None:
    assert CLOUD_GPU_RE.search(question) is None
    planned, problem = check_plan_task(PlanTaskInput.model_validate(ptask(agent, question, **extra)))
    assert problem is None and planned is not None and planned.task is not None and planned.refusal is None


def test_a_dock_task_without_smiles_is_malformed() -> None:
    planned, problem = check_plan_task(PlanTaskInput.model_validate(ptask("dock", "Dock against TREM2 locally.")))
    assert planned is None and problem and "SMILES" in problem


def test_a_task_with_a_field_its_agent_does_not_take_is_returned_to_the_model() -> None:
    sink: list[Any] = []
    registry = ToolRegistry()
    registry.register(make_submit_plan_tool(sink))
    out = registry.execute("submit_plan", {"tasks": [ptask("variant", gene="TREM2")], "note": ""}, CTX)
    assert out.ok is True  # the tool ran, and reported the failure for the model to fix
    assert json.loads(out.content)["accepted"] is False and sink == []


def test_a_gpu_task_is_listed_not_completed_and_the_rest_still_runs(tmp_path, monkeypatch) -> None:
    script = [plan(ptask(), ptask("structure", "Run ColabFold on the TREM2-TYROBP complex.", topic="Complex")),
              end(), draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert w.agents_called == ["literature_qa", "critique"]
    assert any("Complex (structure)" in item and "cloud GPU" in item for item in report.not_completed)
    assert "cloud GPU" in report.markdown_path.read_text().split("## Not completed")[1]


def test_a_plan_of_only_gpu_tasks_is_refused(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [plan(ptask("structure", "Check N409.", gpu=True)), end()])
    report = w.run()
    assert report.status == "refused" and w.agents_called == [] and w.files() == []


def test_a_duplicate_task_is_served_from_the_cache(tmp_path, monkeypatch) -> None:
    script = [plan(ptask(topic="A"), ptask(topic="B")), end(),
              draft(topics=[("A", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert w.agents_called == ["literature_qa", "critique"]
    assert report.cache_hits == 1 and report.specialist_calls == 2  # one real call plus the review
    assert len(w.steps("guard", "specialist_cache")) == 1


def test_accepted_twin_tasks_differing_in_one_field_are_both_run(tmp_path, monkeypatch) -> None:
    script = [plan(ptask(), ptask(hgnc_id="HGNC:17761")), end(),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert w.agents_called == ["literature_qa", "literature_qa", "critique"] and report.cache_hits == 0


# ====================================================================== the sentence guard (unit, with twins)


ENTRIES = {e.id: e for e in HAPPY_ENTRIES}


def failure(text: str, entries: dict[int, LedgerEntry] | None = None) -> str | None:
    return sentence_failure(text, ENTRIES if entries is None else entries)[0]


@pytest.mark.parametrize("bad, good", [
    # a marker naming an id that is not a verified entry of this run (the dict holds only those)
    ("TREM2 is expressed by microglia [L99].", "TREM2 is expressed by microglia [L2]."),
    # malformed markers
    ("TREM2 is expressed by microglia [L 2].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 is expressed by microglia [L2, L5].", "TREM2 is expressed by microglia [L2][L5]."),
    ("TREM2 is expressed by microglia [L02].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 is expressed by microglia [L0].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 is expressed by microglia [L2a].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 is expressed by microglia [ L2].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 is expressed by microglia [L-2].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 is expressed by microglia [LL2].", "TREM2 is expressed by microglia [L2]."),
])
def test_marker_twins(bad: str, good: str) -> None:
    assert failure(bad) is not None
    assert failure(good) is None


def test_marker_naming_an_unverified_critique_or_other_run_entry_is_removed_in_the_full_run(tmp_path,
                                                                                         monkeypatch) -> None:
    unverified = lit(6, "TREM2 is expressed by microglia.", 20, "TREM2 is expressed by microglia", verified=False)
    critique = crit(7, "TREM2 is expressed by microglia.", verified=True)
    other_run = lit(8, "TREM2 is expressed by microglia.", 20, "TREM2 is expressed by microglia", run=OTHER_RUN)
    not_returned = lit(9, "TREM2 is expressed by microglia.", 20, "TREM2 is expressed by microglia")
    entries = [L2, unverified, critique, other_run, not_returned]
    sentences = [f"TREM2 is expressed by microglia [L{i}]." for i in (6, 7, 8, 9)]
    script = [plan(ptask()), end(),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2].", *sentences])]), end()]
    # the specialist "returns" 6, 7 and 8 as well; 9 is in the ledger for this run but no specialist returned it
    w = World(tmp_path, monkeypatch, script, entries=entries, ids={"literature_qa": [2, 6, 7, 8]})
    report = w.run()
    assert report.status == "ok"
    removed = {r.text: r.reason for r in report.removed_sentences}
    assert set(removed) == set(sentences)
    assert all("not a verified ledger entry of this run" in reason for reason in removed.values())
    assert report.ledger_ids == [2]
    body = report.markdown_path.read_text()
    for i in (6, 7, 8, 9):
        assert f"[L{i}]" not in body


def test_more_than_five_markers_twin() -> None:
    entries = {i: lit(i, "TREM2 is expressed by microglia.", 20, "TREM2 is expressed by microglia")
               for i in range(1, 7)}
    six = "TREM2 is expressed by microglia " + "".join(f"[L{i}]" for i in range(1, 7)) + "."
    five = "TREM2 is expressed by microglia " + "".join(f"[L{i}]" for i in range(1, 6)) + "."
    assert "more than 5" in (failure(six, entries) or "")
    assert failure(five, entries) is None


@pytest.mark.parametrize("bad, good", [
    ("Carriers had a 2.9-fold higher risk.", "Carriers had a 2.9-fold higher risk [L1]."),
    ("TREM2 is expressed by microglia.", "TREM2 is expressed by microglia [L2]."),
])
def test_number_symbol_or_causal_verb_needs_a_marker(bad: str, good: str) -> None:
    assert "no [L<id>] marker" in (failure(bad) or "")
    assert failure(good) is None


@pytest.mark.parametrize("sentence", ["Microglia drive plaque compaction.", "Plaques cause microglial clustering."])
def test_a_causal_verb_needs_a_marker_and_a_cited_entry_that_states_causation(sentence: str) -> None:
    """Review fix 4: a causal sentence needs a marker, and the cited entry must itself state causation. L5
    ("Microglia cluster around amyloid plaques.") states co-location only, so citing it is refused; an entry
    stating the causal link is accepted."""
    assert "no [L<id>] marker" in (failure(sentence) or "")
    assert failure(sentence.rstrip(".") + " [L5].") is not None
    causal = {7: lit(7, sentence, 20, sentence.rstrip("."))}
    assert failure(sentence.rstrip(".") + " [L7].", causal) is None


def test_accepted_twin_a_plain_sentence_needs_no_marker() -> None:
    assert failure("The evidence on this question is thin.") is None


@pytest.mark.parametrize("bad, good", [
    ("Carriers had a 3.9-fold higher risk [L1].", "Carriers had a 2.9-fold higher risk [L1]."),
    ("ClinVar lists 13 variants as pathogenic [L4].", "ClinVar lists 12 variants as pathogenic [L4]."),
    ("Carriers had a 2.9-fold higher risk [L2].", "Carriers had a 2.9-fold higher risk [L1]."),  # wrong entry
    ("The score was 7.1 kcal/mol, computed [L3].", "The score was -7.1 kcal/mol, computed [L3]."),  # sign
])
def test_number_must_be_in_the_cited_entries(bad: str, good: str) -> None:
    assert "not in the cited entries" in (failure(bad) or "")
    assert failure(good) is None


@pytest.mark.parametrize("written, ok", [
    ("2.4449", True),   # as stored
    ("2.445", True),    # rounds from the stored value at three places
    ("2.44", True),     # rounds from the stored value at two places
    ("2.4", True),      # one decimal place, two significant digits: 17.6 accepts it
    ("2.45", False),    # double rounding 2.4449 -> 2.445 -> 2.45: refused (17.6)
    ("2.5", False),     # 2.4449 -> 2.45 -> 2.5: refused
    ("2", False),       # a whole number matches only an equal value
])
def test_display_double_rounding_is_refused(written: str, ok: bool) -> None:
    entries = {1: lit(1, "The odds ratio was 2.4449.", 10, "The odds ratio was 2.4449")}
    reason = failure(f"The odds ratio was {written} [L1].", entries)
    assert (reason is None) is ok, reason


@pytest.mark.parametrize("written", ["1", "0", "3"])
def test_a_whole_number_matches_only_an_equal_value(written: str) -> None:
    entries = {1: lit(1, "Effect 1.25 and 0.42 and 2.6 were seen.", 10, "Effect 1.25 and 0.42 and 2.6")}
    assert failure(f"An effect of {written} was seen [L1].", entries) is not None


def test_a_number_written_as_in_the_quote_but_not_the_claim_is_accepted() -> None:
    entries = {1: lit(1, "Risk was higher in carriers.", 10, "risk was 2.9-fold higher in carriers")}
    assert failure("Risk was 2.9-fold higher in carriers [L1].", entries) is None


@pytest.mark.parametrize("bad, good", [
    ("APOE is expressed by microglia [L2].", "TREM2 is expressed by microglia [L2]."),
    ("TREM2 R62H carriers had a 2.9-fold higher risk [L1].", "TREM2 R47H carriers had a 2.9-fold higher risk [L1]."),
    ("TREM2 is expressed by microglia [L5].", "TREM2 is expressed by microglia [L2]."),  # symbol not in L5
])
def test_gene_symbol_must_be_in_the_cited_entries(bad: str, good: str) -> None:
    assert "not in the cited entries" in (failure(bad) or "")
    assert failure(good) is None


@pytest.mark.parametrize("bad, good", [
    ("The Vina score for CCO against 5ELI was -7.1 kcal/mol [L3].",
     "The predicted Vina score for CCO against 5ELI was -7.1 kcal/mol [L3]."),
    ("CCO binds 5ELI with a score of -7.1 kcal/mol [L3].",
     "CCO has a computed score of -7.1 kcal/mol against 5ELI [L3]."),
    ("Microglia cluster around amyloid plaques, with CCO at -7.1 kcal/mol [L5][L3].",
     "Microglia cluster around amyloid plaques, with CCO predicted at -7.1 kcal/mol [L5][L3]."),
])
def test_a_computational_entry_must_be_called_predicted_or_computed(bad: str, good: str) -> None:
    assert "computational prediction" in (failure(bad) or "")
    assert failure(good) is None


# ---- pinned findings: acronyms count as gene-like symbols (reported, not a fix)


def test_finding_an_uncited_acronym_removes_the_sentence() -> None:
    """FINDING (pinned): _GENE_LIKE matches any all-capitals token of 2+ characters, so a sentence with "AD" or
    "DNA" and no marker is removed exactly as one naming a gene would be. Conservative (it only removes), and the
    module says so; recorded here so a change in either direction is visible."""
    assert "gene-like symbol" in (failure("Patients with AD were compared with controls.") or "")
    assert "gene-like symbol" in (failure("DNA was extracted from blood.") or "")
    assert failure("Patients with Alzheimer disease were compared with controls.") is None


def test_finding_a_cited_acronym_must_also_appear_in_the_cited_entry() -> None:
    """FINDING (pinned): with a marker, "AD" must be written in the cited entry; "Alzheimer disease" in the entry
    does not cover it, so the writer loses a correct sentence whenever it abbreviates."""
    reason = failure("TREM2 R47H carriers had a 2.9-fold higher AD risk [L1].")
    assert reason and "symbol(s) AD not in the cited entries" in reason
    assert failure("TREM2 R47H carriers had a 2.9-fold higher Alzheimer disease risk [L1].") is None


def test_a_marker_only_sentence_is_removed_not_kept() -> None:
    """A "sentence" that is only a marker says nothing; keeping it would put an empty statement in the report
    (and agent 18's ReportStatement refuses empty text)."""
    assert failure("[L2]") is not None
    assert failure("[L2].") is not None


def test_guard_logs_each_removal_as_a_step() -> None:
    sink = MemorySink()
    log = StepLogger(RUN, [sink])
    kept, removed = guard_sentences([("summary", "TREM2 is expressed by microglia [L2]."),
                                     ("topic:X", "APOE is everywhere.")], ENTRIES, log)
    assert [k.text for k in kept] == ["TREM2 is expressed by microglia [L2]."] and kept[0].ledger_ids == (2,)
    assert [(r.section, r.text) for r in removed] == [("topic:X", "APOE is everywhere.")]
    (step,) = [r for r in sink.records if r.name == "sentence_removed"]
    assert step.kind == "guard" and step.inputs == {"section": "topic:X", "sentence": "APOE is everywhere."}
    assert "no [L<id>] marker" in step.output["reason"]


def test_guard_keeps_at_most_15_sentences() -> None:
    """Contract 19.11: the report keeps at most MAX_REPORT_SENTENCES = 15 (was agent 18's 25)."""
    log = StepLogger(RUN, [MemorySink()])
    kept, removed = guard_sentences([("summary", "The evidence is thin.")] * 17, ENTRIES, log)
    assert len(kept) == 15 and len(removed) == 2 and "limit of 15 sentences" in removed[0].reason


def test_removed_sentences_are_recorded_and_logged_in_a_full_run(tmp_path, monkeypatch) -> None:
    bad = "APOE drives everything [L2]."
    script = [plan(ptask()), end(), draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2].", bad])]),
              end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert [r.text for r in report.removed_sentences] == [bad]
    assert [s.inputs["sentence"] for s in w.steps("guard", "sentence_removed")] == [bad]
    assert bad not in report.markdown_path.read_text()


def test_a_draft_with_a_marker_only_sentence_still_finalises(tmp_path, monkeypatch) -> None:
    script = [plan(ptask()), end(), draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2].", "[L2]"])]),
              end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert report.status == "ok", report.message
    assert [r.text for r in report.removed_sentences] == ["[L2]"]


def test_every_sentence_failing_is_an_error_with_no_file(tmp_path, monkeypatch) -> None:
    script = [plan(ptask()), end(), draft(topics=[("Literature", ["APOE is everywhere."])]), end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert report.status == "error" and w.files() == [] and report.markdown_path is None
    assert "critique" not in w.agents_called


def test_submit_draft_rejects_a_draft_with_no_sentences_and_more_than_15() -> None:
    sink: list[Any] = []
    registry = ToolRegistry()
    registry.register(make_submit_draft_tool(sink))
    empty = registry.execute("submit_draft", {"summary": [], "topics": [], "computational": []}, CTX)
    assert json.loads(empty.content)["accepted"] is False
    # 6 + 9 + 1 = 16: every list is inside its own schema limit, so the total is what the shape check refuses
    many = {"summary": ["a."] * 6, "topics": [{"title": "t", "sentences": ["b."] * 9}], "computational": ["c."]}
    assert json.loads(registry.execute("submit_draft", many, CTX).content)["accepted"] is False
    assert sink == []
    ok = {"summary": ["a."], "topics": [], "computational": []}
    assert json.loads(registry.execute("submit_draft", ok, CTX).content)["accepted"] is True and len(sink) == 1


# ====================================================================== review and finalisation


def test_a_clean_review_writes_the_final_report(tmp_path, monkeypatch) -> None:
    w = happy(tmp_path, monkeypatch)
    report = w.run()
    assert report.status == "ok" and report.finalised is True
    assert w.files() == [f"{RUN}.md"]
    assert report.markdown_path == w.out / f"{RUN}.md"
    text = report.markdown_path.read_text()
    headings = ["## Question", "## Summary", "## Findings by topic", "## Computational predictions",
                "## Not completed", "## References"]
    positions = [text.index(h) for h in headings]
    assert positions == sorted(positions)
    assert "## Blockers" not in text
    assert ORCH_Q in text


def test_references_are_numbered_in_order_of_first_citation_nature_style(tmp_path, monkeypatch) -> None:
    report = happy(tmp_path, monkeypatch).run()
    refs = report.markdown_path.read_text().split("## References")[1].strip().splitlines()
    assert refs[0] == "1. Doe, J. Microglial TREM2. Cell (2021). https://pubmed.ncbi.nlm.nih.gov/123456/ (ledger L2)"
    assert refs[1] == ("2. Smith, J. TREM2 variants in Alzheimer disease. Nature (2022). "
                       "https://doi.org/10.1038/s100 (ledger L1, L5)")
    assert refs[2].startswith("3. Database record: ClinVar lists 12 TREM2 variants as pathogenic.")
    assert refs[2].endswith("(ledger L4)")
    assert len(refs) == 3  # the computational entry is a Computation note, not a reference


def test_computation_notes_are_labelled_computational_predictions(tmp_path, monkeypatch) -> None:
    text = happy(tmp_path, monkeypatch).run().markdown_path.read_text()
    section = text.split("## Computational predictions")[1].split("## Not completed")[0]
    assert "not an observation" in section
    assert "- The predicted Vina score for CCO against 5ELI was -7.1 kcal/mol [L3]." in section
    (note,) = [line for line in section.splitlines() if line.startswith("Computation ")]
    assert note.startswith("Computation 1 [L3]: Predicted Vina score")
    assert note.endswith("computational prediction)")


def test_the_review_sees_marker_free_statements_with_chunk_citations(tmp_path, monkeypatch) -> None:
    w = happy(tmp_path, monkeypatch)
    w.run()
    (env, task), = [(e, t) for e, t in w.calls if t.agent == "critique"]
    texts = [s.text for s in task.statements]
    # markers are stripped (a space is left before the full stop: cosmetic, not pinned)
    assert texts[0].replace(" .", ".") == "TREM2 is expressed by microglia."
    assert all("[L" not in t for t in texts)
    texts = [t.replace(" .", ".") for t in texts]
    assert task.statements[0].citations[0].model_dump(exclude_none=True) == {
        "kind": "quote", "chunk_id": 20, "quote": "TREM2 is expressed by microglia"}
    tiers = {s.text.replace(" .", "."): s.evidence_tier for s in task.statements}
    assert tiers["The predicted Vina score for CCO against 5ELI was -7.1 kcal/mol."] == "computational_prediction"
    assert tiers["ClinVar lists 12 TREM2 variants as pathogenic."] == "database"


def test_any_blocker_blocks_and_saves_blocked_only(tmp_path, monkeypatch) -> None:
    def blocking(env: Any, task: Any) -> AgentResult:
        return result("critique", verdict="blocked", blockers=["statement 0 (retraction): the paper is retracted"])

    w = happy(tmp_path, monkeypatch, behaviours={"critique": blocking})
    report = w.run()
    assert report.status == "blocked" and report.finalised is False
    assert w.files() == [f"{RUN}.BLOCKED.md"]
    assert not (w.out / f"{RUN}.md").exists()
    text = report.markdown_path.read_text()
    assert "## Blockers (agent 18)" in text and "the paper is retracted" in text
    assert report.blockers == ["statement 0 (retraction): the paper is retracted"]


def test_a_blocker_with_a_passing_verdict_still_blocks(tmp_path, monkeypatch) -> None:
    def odd(env: Any, task: Any) -> AgentResult:
        return result("critique", verdict="pass", blockers=["statement 1 (citation): quote not found"])

    report = happy(tmp_path, monkeypatch, behaviours={"critique": odd}).run()
    assert report.status == "blocked"


def test_a_blocked_verdict_without_blocker_items_still_blocks(tmp_path, monkeypatch) -> None:
    report = happy(tmp_path, monkeypatch,
                   behaviours={"critique": lambda env, task: result("critique", verdict="blocked")}).run()
    assert report.status == "blocked" and report.blockers


@pytest.mark.parametrize("status", ["error", "max_steps", "refused", "not_found"])
def test_a_review_that_did_not_complete_blocks_fail_closed(tmp_path, monkeypatch, status) -> None:
    def broken(env: Any, task: Any) -> AgentResult:
        return result("critique", status=status, error="critic unavailable" if status == "error" else None)

    w = happy(tmp_path, monkeypatch, behaviours={"critique": broken})
    report = w.run()
    assert report.status == "blocked", status
    assert w.files() == [f"{RUN}.BLOCKED.md"]
    assert any("did not complete" in b for b in report.blockers)


def test_accepted_twin_pass_with_issues_and_no_blocker_finalises(tmp_path, monkeypatch) -> None:
    report = happy(tmp_path, monkeypatch,
                   behaviours={"critique": lambda env, task: result("critique", verdict="pass_with_issues")}).run()
    assert report.status == "ok" and report.finalised


def test_an_existing_report_file_is_never_overwritten(tmp_path, monkeypatch) -> None:
    w = happy(tmp_path, monkeypatch)
    w.out.mkdir(parents=True)
    existing = w.out / f"{RUN}.md"
    existing.write_text("the owner's earlier report")
    report = w.run()
    assert existing.read_text() == "the owner's earlier report"
    assert report.status == "error" and report.markdown_path is None


def test_budget_stop_saves_budget_stopped_with_not_completed(tmp_path, monkeypatch) -> None:
    script = [plan(ptask(topic="First"), ptask("variant", "ClinVar on TREM2 R47H?", topic="Second"),
                   ptask("trials", "TREM2 trials?", topic="Third")), end()]
    w = World(tmp_path, monkeypatch, script, settings=Settings(report_max_specialist_calls=2),
              ids={"literature_qa": [2], "variant": [4]})
    report = w.run()
    assert report.status == "budget_stopped" and report.finalised is False
    assert w.files() == [f"{RUN}.BUDGET_STOPPED.md"]
    assert w.agents_called == ["literature_qa", "variant"]
    assert len(w.fake.requests) == 2  # the plan only: no draft call after the stop
    text = report.markdown_path.read_text()
    not_completed = text.split("## Not completed")[1].split("## References")[0]
    assert "Third (trials): not started" in not_completed
    assert "Review by agent 18" in not_completed
    assert "Synthesis by the report writer" in not_completed
    assert "BUDGET STOPPED" in text and "Not reviewed by agent 18" in text
    assert "[L2]" in text and "[L4]" in text  # what was verified before the stop is listed


def test_a_plan_longer_than_the_cap_stops_before_the_review(tmp_path, monkeypatch) -> None:
    tasks = [ptask(question=f"Question {i} about TREM2 in microglia?", topic=f"T{i}") for i in range(8)]
    script = [plan(*tasks), end(), draft(topics=[("T0", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert w.agents_called == ["literature_qa"] * 8
    assert report.status == "budget_stopped"
    assert "Review by agent 18: not started" in report.markdown_path.read_text()
    assert w.files() == [f"{RUN}.BUDGET_STOPPED.md"]


@pytest.mark.parametrize("script", [[refusal()], [plan(ptask()), end(), refusal()]])
def test_refused_writes_no_file(tmp_path, monkeypatch, script) -> None:
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert report.status == "refused" and w.files() == [] and report.markdown_path is None


@pytest.mark.parametrize("question", [None, "", "   ", "???", "x" * 2001, 42])
def test_bad_questions_are_errors_without_a_call_or_file(tmp_path, monkeypatch, question) -> None:
    w = World(tmp_path, monkeypatch, [])
    report = w.run(question)
    assert report.status == "error" and w.fake.requests == [] and w.files() == []


def test_a_run_id_that_is_not_a_uuid_is_an_error(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [])
    w.env = SpecialistEnv(deps=w.env.deps, conn_factory=w.env.conn_factory, embedder=object(), llm=w.fake,
                          step_logger=StepLogger("../../etc/passwd", [MemorySink()]))
    report = w.run()
    assert report.status == "error" and w.files() == []


def test_write_report_never_raises_when_the_database_fails(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [plan(ptask()), end()], ids={"literature_qa": [2]})

    def broken() -> Any:
        raise RuntimeError("could not connect to postgresql://postgres:hunter2@db/x")

    w.env = SpecialistEnv(deps=w.env.deps, conn_factory=broken, embedder=object(), llm=w.fake,
                          step_logger=w.logger)
    report = w.run()
    assert report.status == "error"
    assert "hunter2" not in report.model_dump_json()
    assert w.files() == []


def test_write_report_never_raises_when_a_specialist_raises(tmp_path, monkeypatch) -> None:
    def explode(env: Any, task: Any) -> AgentResult:
        raise ValueError("adapter bug")

    w = World(tmp_path, monkeypatch, [plan(ptask()), end()], behaviours={"literature_qa": explode})
    report = w.run()
    assert report.status == "error" and "ValueError" in report.message


def test_no_verified_evidence_says_so_and_claims_nothing(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [plan(ptask()), end()], ids={"literature_qa": []})
    report = w.run()
    assert report.status == "ok" and len(w.fake.requests) == 2  # no draft call with nothing to draft from
    text = report.markdown_path.read_text()
    assert "No verified evidence was found" in text and "No verified findings to report." in text


def test_a_specialist_whose_ledger_write_failed_is_listed_as_not_completed(tmp_path, monkeypatch) -> None:
    """Adversarial: the adapter reports status ok with error "ledger write failed (...)". Its evidence is lost,
    so the report must not read as if that specialist simply found nothing."""
    def lost(env: Any, task: Any) -> AgentResult:
        return result("variant", status="ok", error="ledger write failed (RuntimeError: disk full)")

    script = [plan(ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")), end(),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]}, behaviours={"variant": lost})
    report = w.run()
    assert any("Variants (variant)" in item for item in report.not_completed), report.not_completed


def test_each_step_is_logged_with_a_report_step(tmp_path, monkeypatch) -> None:
    w = happy(tmp_path, monkeypatch)
    report = w.run()
    (step,) = w.steps("guard", "report")
    assert step.inputs == {"question": ORCH_Q}
    assert step.output["status"] == "ok" and step.output["path"] == str(report.markdown_path)
    assert len([r for r in w.sink.records if r.kind == "llm"]) == 5  # shortlist, 2 plan, 2 draft
    assert w.steps("guard", "save_report")[0].output["references"] == 3


# ====================================================================== the budget inside a real run


def test_specialist_model_calls_go_through_the_budget(tmp_path, monkeypatch) -> None:
    seen: list[Any] = []

    def calls_the_model(env: Any, task: Any) -> AgentResult:
        seen.append(env.llm)
        env.llm.complete(request(HAIKU))
        return result("literature_qa", [2])

    # the specialist's own call: 200k prompt tokens on Haiku, above its 100K tier, so $0.50/M = $0.10
    script = [plan(ptask()), end(), usage_response(200_000),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, behaviours={"literature_qa": calls_the_model})
    report = w.run()
    assert isinstance(seen[0], BudgetedLLM)
    assert report.steps_used == 6  # 1 shortlist + 2 plan + 1 specialist + 2 draft
    assert report.cost_usd == pytest.approx(0.10)
    assert report.status == "ok"


def test_a_specialist_spending_the_dollar_stops_the_next_specialist(tmp_path, monkeypatch) -> None:
    def expensive(env: Any, task: Any) -> AgentResult:
        env.llm.complete(request(HAIKU))
        return result("literature_qa", [2])

    script = [plan(ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")), end(),
              usage_response(10_000_000)]  # haiku above its 100K tier: 10M input at $0.50/M = $5.00, past the cap
    w = World(tmp_path, monkeypatch, script, behaviours={"literature_qa": expensive}, ids={"variant": [4]})
    report = w.run()
    assert w.agents_called == ["literature_qa"]
    assert report.status == "budget_stopped" and "report_max_usd" in (report.budget_stop_reason or "")
    assert len(w.fake.requests) == 3
    assert any("Variants (variant): not started" in item for item in report.not_completed)


def test_a_specialist_stopped_by_the_budget_mid_run_is_listed(tmp_path, monkeypatch) -> None:
    def runs_out(env: Any, task: Any) -> AgentResult:
        try:
            env.llm.complete(request(HAIKU))
            env.llm.complete(request(HAIKU))
        except BudgetExceeded as exc:
            return result("literature_qa", [2], status="error", error=f"BudgetExceeded: {exc}")
        raise AssertionError("the second call should have been refused")

    script = [plan(ptask()), end(), usage_response(10_000_000)]
    w = World(tmp_path, monkeypatch, script, behaviours={"literature_qa": runs_out})
    report = w.run()
    assert report.status == "budget_stopped"
    assert any("stopped by the budget during the run" in item for item in report.not_completed)
    assert len(w.fake.requests) == 3


def test_reaching_the_dollar_in_planning_stops_before_any_specialist(tmp_path, monkeypatch) -> None:
    # The planner runs on report_model, Sonnet at $2/M input (contract 19.11): 500k input tokens = $1.00
    assert Settings().report_model == SONNET
    pricey_plan = plan(ptask()).model_copy(update={"usage": Usage(input_tokens=500_000)})
    w = World(tmp_path, monkeypatch, [pricey_plan, end()], ids={"literature_qa": [2]})
    report = w.run()
    assert len(w.fake.requests) == 1  # the planner's closing call was refused before it was sent
    assert w.agents_called == []
    assert report.status == "budget_stopped" and w.files() == [f"{RUN}.BUDGET_STOPPED.md"]
    assert report.cost_usd == pytest.approx(1.0)


def test_reaching_forty_steps_in_planning_stops_before_any_specialist(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [plan(ptask()), end()], settings=Settings(report_max_steps=1),
              ids={"literature_qa": [2]})
    report = w.run()
    # The one call the budget allowed was the shortlist; the plan was refused before it was sent.
    assert len(w.fake.shortlist_requests) == 1 and w.fake.requests == [] and w.agents_called == []
    assert report.status == "budget_stopped" and "report_max_steps" in (report.budget_stop_reason or "")


def test_an_unpriced_report_model_fails_closed_before_any_request(tmp_path, monkeypatch) -> None:
    # The planner runs on report_model (contract 19.11), so an unpriced one stops the run before any request.
    w = World(tmp_path, monkeypatch, [plan(ptask()), end()], settings=Settings(report_model="claude-mystery-9"))
    report = w.run()
    assert w.fake.requests == [] and w.agents_called == []
    assert report.status == "budget_stopped" and "cost unknown" in (report.budget_stop_reason or "")
    assert report.cost_usd == 0.0
    assert "Planning: stopped by the budget" in report.not_completed


def reviews_on_the_critic_model(env: Any, task: Any) -> AgentResult:
    """A stand-in agent 18 that makes its call on `settings.critic_model` (19.12), as hypothesis_critic.critique does
    (the real critic's model is tested in test_report_model_19_11.py)."""
    try:
        env.llm.complete(request(env.deps.settings.critic_model))
    except BudgetExceeded as exc:
        return result("critique", status="error", error=f"BudgetExceeded: {exc}")
    return result("critique", verdict="pass")


def test_an_unpriced_critic_model_fails_closed_at_the_review(tmp_path, monkeypatch) -> None:
    """Planning and drafting run on report_model; agent 18's review call on the unpriced critic_model is
    refused before it is sent, so the report is budget-stopped, not finalised."""
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end(), usage_response(0)],
              settings=Settings(critic_model="claude-mystery-9"),
              behaviours={"critique": reviews_on_the_critic_model})
    report = w.run()
    assert [r.model for r in w.fake.requests] == [SONNET] * 4  # no request on the unpriced model
    assert w.agents_called[-1] == "critique"
    assert report.status == "budget_stopped" and "cost unknown" in (report.budget_stop_reason or "")
    assert "Review by agent 18: stopped by the budget during the run" in report.not_completed
    assert report.finalised is False


def test_fable_as_report_model_at_the_default_cap_stops_before_the_first_call(tmp_path, monkeypatch) -> None:
    # Contract 19.10: a first planner call projects 20,000 input at 1.25 * $10/M plus 16,000 output at $50/M
    # = $0.25 + $0.80 = $1.05, over the owner's $1 cap, so it is refused before it is sent. The planner is on
    # report_model since contract 19.11.
    assert Budget.from_settings(Settings()).projected_cost(
        LLMRequest(model=FABLE, system="s", messages=[Message(role="user", content="q")])) == pytest.approx(1.05)
    w = World(tmp_path, monkeypatch, [plan(ptask()), end()], settings=Settings(report_model=FABLE),
              ids={"literature_qa": [2]})
    report = w.run()
    assert w.fake.requests == [] and w.agents_called == []
    assert report.status == "budget_stopped" and w.files() == [f"{RUN}.BUDGET_STOPPED.md"]
    assert "projected" in (report.budget_stop_reason or "")
    assert report.cost_usd == 0.0
    assert "Planning: stopped by the budget" in report.not_completed


def test_fable_as_critic_model_at_the_default_cap_stops_only_the_review(tmp_path, monkeypatch) -> None:
    """Since 19.11 the reasoning model is agent 18's only: planning and drafting run on Sonnet, and the review's
    first Fable call ($1.05 projected) is refused before it is sent."""
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end(), usage_response(0)],
              settings=Settings(critic_model=FABLE), behaviours={"critique": reviews_on_the_critic_model})
    report = w.run()
    assert [r.model for r in w.fake.requests] == [SONNET] * 4
    assert report.status == "budget_stopped" and "projected" in (report.budget_stop_reason or "")
    assert "Review by agent 18: stopped by the budget during the run" in report.not_completed
    assert w.files() == [f"{RUN}.BUDGET_STOPPED.md"]


def test_an_unpriced_routing_model_fails_closed_before_any_request(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("literature_qa")], settings=Settings(agent_model="claude-mystery-9"))
    report = w.run(LIT_Q)
    assert w.fake.requests == [] and w.agents_called == []
    assert report.status == "budget_stopped" and "Routing: stopped by the budget" in report.not_completed


# ====================================================================== models and Claude 5.x request rules


def test_planning_and_drafting_use_the_report_model(tmp_path, monkeypatch) -> None:
    # $2 cap: at the default $1 a Fable first call is refused (see the Fable tests above). Three distinct models,
    # so a planner or writer left on reasoning_model (the pre-19.11 behaviour) or agent_model would show.
    settings = Settings(report_model=FABLE, critic_model=OPUS, reasoning_model=SONNET, agent_model=HAIKU, report_max_usd=2.0)
    w = World(tmp_path, monkeypatch, [HAPPY_PLAN, end(), HAPPY_DRAFT, end(), usage_response(0)], settings=settings,
              behaviours={"critique": reviews_on_the_critic_model})
    report = w.run()
    assert report.status == "ok", report.message
    assert [r.model for r in w.fake.requests[:4]] == [FABLE] * 4
    assert [r.tools[0].name for r in w.fake.requests[:4]] == ["submit_plan", "submit_plan", "submit_draft",
                                                              "submit_draft"]
    # the critique's request (the fifth) is on critic_model; the real critic is checked in test_report_model_19_11
    assert [r.model for r in w.fake.requests[4:]] == [OPUS]


def test_routing_uses_the_agent_model(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("literature_qa")], settings=Settings(agent_model=OPUS),
              ids={"literature_qa": [2]})
    w.run(LIT_Q)
    assert [r.model for r in w.fake.requests] == [OPUS]


def test_requests_follow_the_claude_5_rules(tmp_path, monkeypatch) -> None:
    w = World(tmp_path, monkeypatch, [route("orchestrate"), HAPPY_PLAN, end(), HAPPY_DRAFT, end()])
    w.run(LIT_Q)
    assert len(w.fake.requests) == 5
    for req in w.fake.requests:
        dumped = json.dumps(req.model_dump())
        for banned in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens"):
            assert banned not in dumped, banned
        assert req.messages[-1].role == "user"  # no assistant prefill
        assert req.messages[0].role == "user"
        assert all(spec.strict for spec in req.tools)
        assert req.timeout_s == w.settings.llm_timeout_s


def test_the_assistant_content_is_appended_back_unchanged(tmp_path, monkeypatch) -> None:
    first = plan(ptask())
    blocks = [{"type": "thinking", "thinking": "plan it", "signature": "sig-1"}, *first.assistant_content]
    first = first.model_copy(update={"assistant_content": blocks})
    w = World(tmp_path, monkeypatch, [first, refusal()], ids={"literature_qa": [2]})
    w.run()
    second = w.fake.requests[1]
    assert second.messages[1].role == "assistant" and second.messages[1].content == blocks
    assert second.messages[2].content[0]["type"] == "tool_result"


def test_a_planner_refusal_is_reported_as_refused(tmp_path, monkeypatch) -> None:
    report = World(tmp_path, monkeypatch, [refusal()]).run()
    assert report.status == "refused"


def test_the_writer_sees_only_verified_entries_of_this_run(tmp_path, monkeypatch) -> None:
    unverified = lit(6, "SECRET unverified claim about APOE.", 20, "x", verified=False)
    other = lit(8, "OTHER run claim about SNCA.", 20, "x", run=OTHER_RUN)
    script = [plan(ptask()), end(), draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end()]
    w = World(tmp_path, monkeypatch, script, entries=[L2, unverified, other], ids={"literature_qa": [2, 6, 8]})
    w.run()
    payload = json.loads(w.fake.requests[2].messages[0].content)
    assert [e["id"] for e in payload["entries"]] == ["L2"]
    assert "SECRET" not in w.fake.requests[2].messages[0].content


def test_number_matching_helper_is_the_17_6_rule() -> None:
    # sanity anchor for the twins above: the guard defers to gene_profile.number_matches
    from bioagents.agents.gene_profile import number_matches

    assert number_matches("0.29", Decimal("0.29358")) and not number_matches("0.3", Decimal("0.29358"))
