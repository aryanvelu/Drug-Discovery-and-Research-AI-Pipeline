"""Wall clock of a full report path, serial vs concurrent specialist dispatch (ticket T21).

    PYTHONPATH=src python -m bioagents.bench.report_latency --specialists 6 --calls 5 --delay 0.8

What it measures, and what it does not. The report runs through the **real** agent 19: the real routing,
the real plan and draft loops with the real tool registry, the real `Budget` and `BudgetedLLM`, the real
sentence guard, the real markdown writer, and the real wave dispatch. Three things are faked, because the
alternative is spending money:

* the model -- a `FakeLLMClient` script, wrapped so that every call **waits `--delay` seconds** before it
  returns. That wait is the injected per-call latency, and it is the only latency in the benchmark;
* the specialists -- each is a stub that makes `--calls` model calls through the report's own budgeted
  client, so a specialist's cost, steps and refusals are counted exactly as a real one's are. What the
  benchmark is measuring is the DISPATCH, so the specialists' own work is deliberately nothing but waiting
  on the model, which is what profiling found them to be (BENCHMARKS.md section 1: the time is thin and
  flat, and spread across model calls);
* the database -- the two read-only reference queries are answered from a dict, and the run's ledger
  entries are fabricated.

Choosing `--delay`. A reviewed report takes about 4 minutes and makes on the order of 30 model calls
inside its 40-step budget, which is roughly **8 seconds a call** -- long because these are Sonnet and Opus
calls with thinking on and prompts of tens of thousands of tokens. `--delay 8` therefore reproduces the
real wall clock, and anything smaller is the same experiment scaled down: the speed-up is a ratio of call
waits, so it does not depend on the delay. The default is 0.8 s (a tenth scale) so the script finishes in
under a minute; the numbers recorded in BENCHMARKS.md name the delay they used.

No network, no database, no model, no money.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from bioagents.agents import orchestrator as orch
from bioagents.cli import Deps
from bioagents.config import Settings
from bioagents.llm.fake import text_response, tool_call_response
from bioagents.llm.types import LLMRequest, LLMResponse, Message, ToolCall, Usage
from bioagents.orchestrator.adapters import SpecialistEnv
from bioagents.orchestrator.models import AgentResult, LedgerEntry
from bioagents.router import SHORTLIST_TOOL_NAME
from bioagents.steplog import MemorySink, StepLogger

RUN_ID = "11111111-2222-4333-8444-555555555555"
NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
QUESTION = "What do TREM2 variants, TREM2 expression and TREM2 trials tell us about Alzheimer disease?"

# Parallel-safe specialists only (agents 9 and 10 are `orch.SERIAL_ONLY`; see the comment above `_waves`'
# replacement in agents/orchestrator.py). Taken in this order, as many as `--specialists` asks for.
AGENTS = ["literature_qa", "variant", "pathways", "trials", "targets", "compound", "structure", "design"]


# ---------------------------------------------------------------------------- the faked world


class DelayingLLM:
    """A scripted client that waits `delay_s` before every call: the injected per-call model latency.

    The wait is taken outside the script's lock, because that is the part of a real call that overlaps;
    the script itself is read one caller at a time, so a concurrent run consumes exactly the same script.
    """

    def __init__(self, inner: Any, delay_s: float) -> None:
        self._inner = inner
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.peak_overlap = 0
        self._inside = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        with self._lock:
            self._inside += 1
            self.peak_overlap = max(self.peak_overlap, self._inside)
        try:
            if self._delay_s:
                time.sleep(self._delay_s)
            with self._lock:
                return self._inner.complete(request)
        finally:
            with self._lock:
                self._inside -= 1


class _Conn:
    """Answers only agent 19's two read-only reference queries."""

    def __init__(self, world: _World) -> None:
        self._world = world

    def execute(self, sql: str, params: Any = None) -> Any:
        wanted = list(params[0]) if params else []
        if sql == orch._CHUNK_DOC_SQL:
            rows: list[Any] = [{"id": c, "document_id": 100} for c in wanted]
        elif sql == orch._REFERENCE_DOC_SQL:
            rows = [self._world.document for d in wanted if d == 100]
        else:
            raise AssertionError(f"unexpected SQL: {sql}")
        return _Rows(rows)

    def close(self) -> None:
        return None


@dataclass
class _Rows:
    rows: list[Any]

    def fetchall(self) -> list[Any]:
        return self.rows


def _entry(entry_id: int, agent: str) -> LedgerEntry:
    return LedgerEntry(id=entry_id, run_id=RUN_ID, kind="chunk_ref", source_ref=f"chunk:{entry_id}",
                       claim_text="TREM2 is expressed by microglia in the brain.",
                       quote="TREM2 is expressed by microglia", evidence_tier="literature", produced_by=agent,
                       verified=True, verification="checked", parent_ids=[], created_at=NOW)


class _World:
    """One measured report: the fakes, and the stub specialists that stand in for the eleven adapters."""

    def __init__(self, tmp: Path, agents: list[str], calls: int, delay_s: float, *,
                 shortlisted: bool = False) -> None:
        self.agents = agents
        # Whether the router narrows the plan to exactly these specialists. The plan is the same either
        # way: what changes is that an unnarrowed report is free to plan (and start) more of them.
        self.shortlisted = shortlisted
        self.calls = calls
        self.document = {"id": 100, "title": "TREM2 variants in Alzheimer disease",
                         "authors": [{"family": "Smith", "given": "Jane"}], "journal": "Nature",
                         "pub_year": 2022, "doi": "10.1038/s100", "pmid": None, "pmcid": None}
        self.entries = [_entry(index + 1, agent) for index, agent in enumerate(agents)]
        self.settings = Settings(anthropic_api_key=None)
        self.sink = MemorySink()
        self.logger = StepLogger(RUN_ID, [self.sink])
        self.fake = RoleScriptedLLM(self._plan_response(), _draft_response(), self._usage(),
                                    self._shortlist_response())
        self.llm = DelayingLLM(self.fake, delay_s)
        deps = Deps(settings=self.settings, cache_dir=tmp / "cache", work_dir=tmp / "work")
        self.env = SpecialistEnv(deps=deps, conn_factory=lambda: _Conn(self), embedder=object(), llm=self.llm,
                                 step_logger=self.logger, curate=False)
        self.out = tmp / "reports"
        self.dispatched: list[str] = []

    def _plan_response(self) -> LLMResponse:
        tasks = [{"agent": agent, "topic": agent.replace("_", " ").title(),
                  "question": f"What does {agent} know about TREM2 in Alzheimer disease?",
                  "gene": "", "hgnc_id": "", "uniprot_id": "", "sites": [], "smiles": [],
                  "needs_cloud_gpu": False} for agent in self.agents]
        return tool_call_response(ToolCall(id="toolu_plan", name="submit_plan",
                                           input={"tasks": tasks, "note": ""}))

    def _shortlist_response(self) -> LLMResponse | None:
        """The router's shortlist for this report, or None to leave the plan unnarrowed."""
        if not self.shortlisted:
            return None
        return tool_call_response(ToolCall(
            id="toolu_shortlist", name=SHORTLIST_TOOL_NAME,
            input={"agents": list(self.agents), "reason": "These specialists hold the evidence asked for."}))

    @staticmethod
    def _usage() -> LLMResponse:
        return text_response("ok", usage=Usage(input_tokens=2_000, output_tokens=200))

    def specialist(self, env: Any, task: Any) -> AgentResult:
        """Stand in for one adapter: `calls` model calls through the report's budgeted client, then a result."""
        self.dispatched.append(task.agent)
        ids = [e.id for e in self.entries if e.produced_by == task.agent]
        try:
            for _ in range(1 if task.agent == "critique" else self.calls):
                env.llm.complete(LLMRequest(model=self.settings.agent_model, system=task.agent,
                                            messages=[Message(role="user", content=task.question)]))
        except orch.BudgetExceeded as exc:
            return AgentResult(agent=task.agent, status="error", summary="stopped", error=f"BudgetExceeded: {exc}")
        verdict = "pass" if task.agent == "critique" else None
        # cost_usd is what `adapters._with_usage` measures for a real specialist: `calls` priced calls.
        cost = self.calls * 2_000 * 0.10 / 1_000_000 + self.calls * 200 * 0.50 / 1_000_000
        return AgentResult(agent=task.agent, status="ok", summary=f"{task.agent}: ok", ledger_ids=ids,
                           cost_usd=cost, steps=self.calls, verdict=verdict)


def _end() -> LLMResponse:
    return text_response("done.")


def _draft_response() -> LLMResponse:
    return tool_call_response(ToolCall(id="toolu_draft", name="submit_draft", input={
        "summary": ["TREM2 is expressed by microglia in the brain [L1]."], "topics": [], "computational": []}))


class RoleScriptedLLM:
    """Answers by WHICH loop is calling, not by position in a script.

    A positional script cannot be used here: how many calls the specialists make depends on the budget and
    on the dispatch, so the plan's and the draft's replies would land in the wrong loop as soon as a
    specialist is skipped -- which is how the first run of this benchmark measured an `error` report. Keyed
    on the system prompt, each loop gets its own reply whatever order the loops interleave in: the planner
    submits a plan and then ends, the writer submits a draft and then ends, and every other call (the
    specialists' and the review's) returns the same small priced answer.
    """

    def __init__(self, plan: LLMResponse, draft: LLMResponse, usage: LLMResponse,
                 shortlist: LLMResponse | None = None) -> None:
        self._plan = plan
        self._draft = draft
        self._usage = usage
        # None leaves the shortlist call answered with plain text, which code cannot use: the plan is then
        # not narrowed, which is the report as it was before shortlisting.
        self._shortlist = shortlist
        self._seen: dict[str, int] = {}
        self._lock = threading.Lock()
        self.requests = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        tools = [tool.name for tool in (request.tools or ())]
        if SHORTLIST_TOOL_NAME in tools:
            role = "shortlist"
        elif request.system == orch.PLAN_SYSTEM:
            role = "plan"
        elif request.system == orch.DRAFT_SYSTEM:
            role = "draft"
        else:
            role = "other"
        with self._lock:
            self.requests += 1
            count = self._seen.get(role, 0)
            self._seen[role] = count + 1
        if role == "other":
            return self._usage
        if role == "shortlist":
            return self._shortlist if self._shortlist is not None else _end()
        if count == 0:
            return self._plan if role == "plan" else self._draft
        return _end()


# ---------------------------------------------------------------------------- one measured run


@dataclass
class Measurement:
    max_parallel: int
    wall_s: float
    status: str
    steps: int
    specialist_calls: int
    cost_usd: float | None
    peak_overlap: int
    logged_steps: int
    label: str = ""
    specialists: int = 0
    dispatched: int = 0
    phases: dict[str, float] = field(default_factory=dict)


def measure(max_parallel: int, *, specialists: int, calls: int, delay_s: float,
            settings: Settings | None = None, shortlisted: bool = False,
            label: str = "") -> Measurement:
    """Run one full report with `max_parallel` specialists at a time and return its wall clock."""
    with TemporaryDirectory(prefix="bioagents-bench-") as raw:
        tmp = Path(raw)
        world = _World(tmp, AGENTS[:specialists], calls, delay_s, shortlisted=shortlisted)
        if settings is not None:
            world.settings = settings
            world.env = type(world.env)(**{**world.env.__dict__,
                                           "deps": Deps(settings=settings, cache_dir=tmp / "cache",
                                                        work_dir=tmp / "work")})
        real_specialist = orch.run_specialist
        real_entries = orch.ledger_store.entries_for_run
        orch.run_specialist = world.specialist                      # type: ignore[assignment]
        orch.ledger_store.entries_for_run = (                       # type: ignore[assignment]
            lambda conn, run_id, *, verified_only=False: list(world.entries))
        try:
            started = time.monotonic()
            report = orch.write_report(QUESTION, env=world.env, settings=world.settings, out_dir=world.out,
                                       now=lambda: NOW, max_parallel_specialists=max_parallel)
            wall = time.monotonic() - started
        finally:
            orch.run_specialist = real_specialist                   # type: ignore[assignment]
            orch.ledger_store.entries_for_run = real_entries        # type: ignore[assignment]
    dispatched = len([agent for agent in world.dispatched if agent != "critique"])
    return Measurement(max_parallel=max_parallel, wall_s=wall, status=report.status, steps=report.steps_used,
                       specialist_calls=report.specialist_calls, cost_usd=report.cost_usd,
                       peak_overlap=world.llm.peak_overlap, logged_steps=len(world.sink.records),
                       label=label or f"{specialists} specialists", specialists=specialists,
                       dispatched=dispatched, phases=dict(report.phase_seconds))


def format_table(rows: list[Measurement], baseline: Measurement) -> str:
    lines = ["| max_parallel_specialists | wall clock | speed-up | status | model calls | cost | peak overlap |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        speedup = baseline.wall_s / row.wall_s if row.wall_s else float("inf")
        cost = "unknown" if row.cost_usd is None else f"${row.cost_usd:.4f}"
        lines.append(f"| {row.max_parallel} | {row.wall_s:.2f} s | {speedup:.2f}x | {row.status} | "
                     f"{row.steps} | {cost} | {row.peak_overlap} |")
    return "\n".join(lines)


def format_routing(rows: list[Measurement], target_s: float) -> str:
    """The arms of the routing comparison, each against the target wall clock."""
    lines = ["| report | wall clock | under target | specialists planned | run | model calls | cost |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        cost = "unknown" if row.cost_usd is None else f"${row.cost_usd:.4f}"
        lines.append(f"| {row.label} | {row.wall_s:.2f} s | {'yes' if row.wall_s < target_s else 'NO'} | "
                     f"{row.specialists} | {row.dispatched} | {row.steps} | {cost} |")
    return "\n".join(lines)


def format_phases(row: Measurement) -> str:
    """Where one report's wall clock went, longest phase first, with what is left over named."""
    named = sum(row.phases.values())
    lines = [f"{row.label}: {row.wall_s:.2f} s total"]
    for name, seconds in row.phases.items():
        share = 100 * seconds / row.wall_s if row.wall_s else 0.0
        lines.append(f"  {name:<12} {seconds:7.2f} s  {share:5.1f} %")
    rest = row.wall_s - named
    lines.append(f"  {'elsewhere':<12} {rest:7.2f} s  {100 * rest / row.wall_s if row.wall_s else 0:5.1f} %"
                 "   (the phases that are not named: routing decisions in code, guards, accounting)")
    return "\n".join(lines)


def routing_rows(args: argparse.Namespace) -> list[Measurement]:
    """The two reports the routing comparison measures: the wide plan, and the router's shortlist."""
    return [
        measure(args.parallel[-1], specialists=args.specialists, calls=args.calls, delay_s=args.delay,
                label=f"no shortlist, {args.specialists} specialists planned"),
        measure(args.parallel[-1], specialists=args.shortlist, calls=args.calls, delay_s=args.delay,
                shortlisted=True, label=f"router shortlist of {args.shortlist}"),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specialists", type=int, default=6, help="planned specialists in the report (1-8)")
    parser.add_argument("--calls", type=int, default=5, help="model calls each specialist makes")
    parser.add_argument("--delay", type=float, default=0.8,
                        help="seconds every model call waits (8.0 reproduces a real report's 4 minutes)")
    parser.add_argument("--parallel", type=int, nargs="+", default=[1, 2, 4],
                        help="the max_parallel_specialists settings to compare; 1 is today's serial dispatch")
    parser.add_argument("--routing", action="store_true",
                        help="compare a report whose plan the router narrowed with one it did not, and "
                             "print where each one's wall clock went")
    parser.add_argument("--shortlist", type=int, default=3,
                        help="specialists in the router's shortlist for the --routing comparison")
    parser.add_argument("--target", type=float, default=45.0,
                        help="the wall clock the --routing comparison reports each arm against")
    args = parser.parse_args(argv)
    if not 1 <= args.specialists <= len(AGENTS):
        parser.error(f"--specialists must be between 1 and {len(AGENTS)}")
    if args.routing:
        if not 1 <= args.shortlist <= args.specialists:
            parser.error(f"--shortlist must be between 1 and --specialists ({args.specialists})")
        rows = routing_rows(args)
        print(f"{args.calls} model calls a specialist, {args.delay:g} s injected per call, "
              f"{args.parallel[-1]} specialists at a time (fake model, no network, no database)")
        print(format_routing(rows, args.target))
        for row in rows:
            print()
            print(format_phases(row))
        return 0
    rows = [measure(setting, specialists=args.specialists, calls=args.calls, delay_s=args.delay)
            for setting in args.parallel]
    baseline = next((row for row in rows if row.max_parallel == 1), rows[0])
    print(f"{args.specialists} specialists x {args.calls} model calls, {args.delay:g} s injected per call "
          f"(fake model, no network, no database)")
    print(format_table(rows, baseline))
    costs = {row.cost_usd for row in rows}
    steps = {row.steps for row in rows}
    logged = {row.logged_steps for row in rows}
    print(f"\ncost identical across settings: {len(costs) == 1} {sorted(str(c) for c in costs)}")
    print(f"model calls identical across settings: {len(steps) == 1} {sorted(steps)}")
    print(f"logged steps identical across settings: {len(logged) == 1} {sorted(logged)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - a script
    sys.exit(main())
