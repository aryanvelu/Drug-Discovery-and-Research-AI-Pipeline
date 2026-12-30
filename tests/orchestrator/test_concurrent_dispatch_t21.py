"""Agent 19 dispatching independent specialists at the same time (ticket T21), adversarially.

Four things concurrency can break here, one section each:

1. **The budget must not over-admit.** Several calls in flight can each pass a check that looks only at spend
   so far, and the report then passes its cap. Admission reserves the call's projection instead.
2. **An unreadable price stays `None`, never `0.0`** -- the fail-open fixed in T20, re-asserted against every
   new reader of a price.
3. **Only genuinely independent specialists run together.** `singlecell` evicts from a shared cache and `dock`
   shells out into a shared working directory, so they run alone; two tasks for one agent never overlap.
4. **The step log stays deterministic and complete** (rule 6): a concurrent report's steps come out in exactly
   the order and number a serial one produces.

No network, no database, no real model: the fake LLM, with a per-call delay injected where the point is time.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from bioagents.agents import orchestrator as orch
from bioagents.agents.orchestrator import (
    Budget,
    BudgetedLLM,
    BudgetExceeded,
    may_join_wave,
    write_report,
)
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient, text_response
from bioagents.llm.types import LLMRequest, Message, Usage
from bioagents.orchestrator.adapters import locked_embedder
from tests.agents.test_orchestrator import (
    HAIKU,
    NOW,
    OPUS,
    ORCH_Q,
    World,
    draft,
    end,
    plan,
    ptask,
    request,
    result,
)

# ====================================================================== helpers


def ok(tokens_in: int = 1_000) -> Any:
    return text_response("ok", usage=Usage(input_tokens=tokens_in, output_tokens=100))


class SlowLLM:
    """A client that waits `delay_s` before each call, so overlap is measurable with no real model.

    The wait is taken OUTSIDE the inner client's lock on purpose: that is what a real API call does, and it is
    the only thing concurrency is meant to overlap. The scripted client itself is entered one at a time, so a
    concurrent run still consumes exactly the same script.
    """

    def __init__(self, inner: Any, delay_s: float) -> None:
        self._inner = inner
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.overlap = 0  # the most calls that were inside `complete` at the same moment
        self._inside = 0

    def complete(self, request: LLMRequest) -> Any:
        with self._lock:
            self._inside += 1
            self.overlap = max(self.overlap, self._inside)
        try:
            time.sleep(self._delay_s)
            with self._lock:
                return self._inner.complete(request)
        finally:
            with self._lock:
                self._inside -= 1


def sleeper(agent: str, ids: list[int], *, calls: int = 2, cost_usd: float | None = 0.001) -> Any:
    """A scripted specialist that makes `calls` model calls through the report's budgeted client.

    `cost_usd` is what the adapter measures for a real specialist (`_with_usage`); the dispatch stays serial
    while it is None, because an unmeasured specialist cannot be projected.
    """
    def behaviour(env: Any, task: Any) -> Any:
        try:
            for _ in range(calls):
                env.llm.complete(LLMRequest(model=HAIKU, system=agent,
                                            messages=[Message(role="user", content="x")]))
        except BudgetExceeded as exc:
            return result(agent, ids, status="error", error=f"BudgetExceeded: {exc}")
        out = result(agent, ids, cost_usd=cost_usd)
        return out.model_copy(update={"verdict": "pass"}) if agent == "critique" else out
    return behaviour


PLAN_FOUR = plan(
    ptask(),
    ptask("variant", "Summarise ClinVar evidence for TREM2 R47H.", topic="Variants"),
    ptask("pathways", "Reactome and STRING context for TREM2.", topic="Pathways"),
    ptask("trials", "Trials naming TREM2.", topic="Trials"),
)
DRAFT = draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])])
IDS = {"literature_qa": [1, 2, 5], "variant": [4], "pathways": [], "trials": []}


def four_specialist_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, delay_s: float = 0.0,
                          calls: int = 2, cost_usd: float | None = 0.001,
                          usages: list[int] | None = None) -> World:
    """A report of four independent specialists, each making `calls` model calls."""
    body = usages if usages is not None else [1_000] * (4 * calls + 1)
    script = [PLAN_FOUR, end()] + [ok(t) for t in body[: 4 * calls]] + [DRAFT, end()] + \
             [ok(t) for t in body[4 * calls:]]
    behaviours = {name: sleeper(name, ids, calls=calls, cost_usd=cost_usd) for name, ids in IDS.items()}
    behaviours["critique"] = sleeper("critique", [], calls=1, cost_usd=cost_usd)
    world = World(tmp_path, monkeypatch, script, behaviours=behaviours)
    if delay_s:
        slow = SlowLLM(world.fake, delay_s)
        world.slow = slow  # type: ignore[attr-defined]
        world.env = type(world.env)(**{**world.env.__dict__, "llm": slow})
    return world


def run_report(world: World, max_parallel: int) -> Any:
    """`World.run`, but choosing the dispatch: 1 is the serial one, anything higher may form waves."""
    return write_report(ORCH_Q, env=world.env, settings=world.settings, out_dir=world.out, now=lambda: NOW,
                        max_parallel_specialists=max_parallel)


# ============================================================ 1. the budget must not over-admit


def test_a_call_in_flight_is_counted_against_the_cap_before_it_reports_its_cost() -> None:
    """The over-admission bug itself: two calls admitted against the same unspent dollar.

    Each Opus call here projects more than half the cap, so the second must be refused while the first is
    still in flight -- which, before reservations, it was not: the check saw $0.00 spent twice.
    """
    b = Budget.from_settings(Settings())
    big = request(OPUS).model_copy(update={"max_tokens": 32_000})  # projects ~$0.74
    first = b.before_call(OPUS, big)
    assert first > b.max_usd / 2
    with pytest.raises(BudgetExceeded):
        b.before_call(OPUS, big)          # nothing has been spent yet, but a call IS in flight
    # the accepted twin: once the first call reports a small real cost, the room is back and a call is admitted
    b.after_call(OPUS, Usage(input_tokens=10), big, reserved=first)
    assert b.before_call(OPUS, big) > 0.0


def test_eight_threads_cannot_admit_more_calls_than_the_cap_allows() -> None:
    """Eight threads racing the admission check: the number admitted is the number that fits, not eight."""
    b = Budget.from_settings(Settings())
    big = request(OPUS).model_copy(update={"max_tokens": 32_000})
    projected = Budget.from_settings(Settings()).projected_cost(big)
    assert projected is not None
    fits = int(b.max_usd // projected)
    admitted: list[float] = []
    start = threading.Barrier(8)

    def admit() -> None:
        start.wait()
        try:
            admitted.append(b.before_call(OPUS, big))
        except BudgetExceeded:
            pass

    threads = [threading.Thread(target=admit) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(admitted) == fits == 1
    assert b.steps == len(admitted)  # a refused call counts no step


def test_a_failed_call_gives_its_reservation_back() -> None:
    """A reservation that outlived its call would refuse calls the budget does allow."""
    b = Budget.from_settings(Settings())
    boom = RuntimeError("the API failed")
    llm = BudgetedLLM(FakeLLMClient([boom, ok()]), b)
    big = request(OPUS).model_copy(update={"max_tokens": 32_000})
    with pytest.raises(RuntimeError):
        llm.complete(big)
    assert b._reservations == []
    llm.complete(big)  # the twin: the room the failed call held is free again


def test_the_same_report_costs_the_same_serially_and_concurrently(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Identical total cost, to the float: `math.fsum` is order-independent and concurrency reorders.

    Non-vacuity: the nine scripted calls have nine DIFFERENT token counts, so a concurrent run sums them in a
    different order from a serial one. A running-float total would differ in the last bits; this must not.
    """
    usages = [1_001, 2_003, 3_007, 4_011, 5_013, 6_017, 7_019, 8_023, 9_029]
    serial = four_specialist_world(tmp_path / "a", monkeypatch, usages=list(usages))
    concurrent = four_specialist_world(tmp_path / "b", monkeypatch, usages=list(usages))
    first = run_report(serial, 1)
    second = run_report(concurrent, 4)
    assert first.status == second.status == "ok"
    assert first.cost_usd is not None
    assert first.cost_usd == second.cost_usd          # exactly, not approximately
    assert first.steps_used == second.steps_used
    assert first.specialist_calls == second.specialist_calls


def test_a_runaway_report_stops_at_the_same_point_either_way(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Specialists spending far more per call than the projection expects: concurrency changes nothing.

    Each call reports a 1.2M-token Haiku prompt, $0.60 at the above-100K rate, while a loop's FIRST call is
    projected from `FIRST_CALL_INPUT_TOKENS` (20,000) and so projects a fraction of a cent. The cap is
    therefore crossed by the call itself -- the under-projection contract 20.2 records as still outstanding,
    and it is the SERIAL dispatch's behaviour too. What this test pins is that the concurrent dispatch stops
    at the very same spend, for the same reason: the reservations fixed the over-admission that concurrency
    adds, and do not pretend to fix a projection that was already too small.
    """
    usages = [1_200_000] * 9
    serial = four_specialist_world(tmp_path / "s", monkeypatch, usages=list(usages))
    concurrent = four_specialist_world(tmp_path / "c", monkeypatch, usages=list(usages))
    first, second = run_report(serial, 1), run_report(concurrent, 4)
    assert first.status == second.status == "budget_stopped"
    assert "report_max_usd" in (first.budget_stop_reason or "")
    assert first.budget_stop_reason == second.budget_stop_reason
    assert first.cost_usd == second.cost_usd


# ============================================================ 2. an unreadable price stays None


def test_an_unknown_price_keeps_the_dispatch_serial_and_the_cost_unknown() -> None:
    """Every new reader of a price fails closed on one it cannot read -- none of them reads it as $0.00."""
    b = Budget.from_settings(Settings())
    b.note_specialist_steps(2)
    b.note_specialist_cost(0.01)
    assert b.can_add_concurrent(1) is True            # the twin: a readable price lets a wave form
    b.after_call("claude-mystery-9", Usage(input_tokens=1_000))
    assert b.cost_usd() is None and b._committed_usd() is None
    assert b.can_add_concurrent(1) is False           # unknown cost: no second specialist starts


def test_an_unmeasured_specialist_cost_is_not_zero() -> None:
    """`note_specialist_cost(None)` records nothing; it must never be read as a free specialist."""
    b = Budget.from_settings(Settings())
    b.note_specialist_steps(2)
    b.note_specialist_cost(None)
    assert b.largest_specialist_usd == 0.0 and b.can_add_concurrent(1) is False
    b.note_specialist_cost(0.02)                      # the twin
    assert b.largest_specialist_usd == 0.02 and b.can_add_concurrent(1) is True


def test_a_price_whose_shape_cannot_be_read_refuses_the_call() -> None:
    prices = dict(Settings().model_prices_usd_per_mtok)
    prices["claude-broken-1"] = (1.0, 2.0, 3.0)  # type: ignore[assignment]  # not a readable shape
    b = Budget.from_settings(Settings())
    b.prices = prices
    broken = request("claude-broken-1")
    assert b.projected_cost(broken) is None
    with pytest.raises(BudgetExceeded):
        b.before_call("claude-broken-1", broken)
    assert b._reservations == [] and b.steps == 0


# ============================================================ 2b. the reserve still bounds a wave


def test_a_wave_may_not_cross_the_review_reserve() -> None:
    """The reserve is defined on measured spend, so a wave is projected at the most a specialist HAS cost."""
    b = Budget.from_settings(Settings())  # $1, reserve $0.35 -> $0.65 for planned specialists
    b.note_specialist_steps(2)
    b.note_specialist_cost(0.30)
    b.after_call(HAIKU, Usage(input_tokens=1_000))     # a cent of nothing
    assert b.can_add_concurrent(1) is True             # 2 x $0.30 fits under $0.65 (the twin)
    assert b.can_add_concurrent(2) is False            # 3 x $0.30 does not


def test_a_wave_may_not_cross_the_step_reserve() -> None:
    b = Budget.from_settings(Settings())  # 40 steps, reserve 12 -> 28 for planned specialists
    b.note_specialist_cost(0.001)
    b.note_specialist_steps(9)
    b.steps = 9
    assert b.can_add_concurrent(1) is True             # 9 + 2 x 9 = 27 <= 28 (the twin)
    b.steps = 11
    assert b.can_add_concurrent(1) is False            # 11 + 18 = 29 > 28


def test_nothing_joins_a_wave_before_a_specialist_has_been_measured() -> None:
    """The first specialist of every report runs alone: its cost is the measurement the rest are projected on."""
    b = Budget.from_settings(Settings())
    assert b.can_add_concurrent(1) is False
    b.note_specialist_steps(3)
    b.note_specialist_cost(0.01)
    assert b.can_add_concurrent(1) is True             # the twin, once there is a measurement


def test_the_specialist_call_cap_bounds_a_wave() -> None:
    b = Budget.from_settings(Settings())
    b.note_specialist_steps(1)
    b.note_specialist_cost(0.001)
    assert b.can_add_concurrent(1) is True
    b.specialist_calls = b.max_specialist_calls
    assert b.can_add_concurrent(1) is False


# ============================================================ 3. only independent specialists run together


def test_a_different_parallel_safe_agent_joins_a_wave() -> None:
    """The accepted twin for every refusal below: this is the case concurrency exists for."""
    assert may_join_wave([], "literature_qa", 4) is True
    assert may_join_wave(["literature_qa"], "variant", 4) is True
    assert may_join_wave(["literature_qa", "variant", "pathways"], "trials", 4) is True


@pytest.mark.parametrize("running, agent, why", [
    (["literature_qa"], "literature_qa", "two tasks for one agent share that agent's caches"),
    (["literature_qa"], "singlecell", "agent 9 evicts from a shared 4 GB cache"),
    (["literature_qa"], "dock", "agent 10 shells out into a shared working directory"),
    (["singlecell"], "variant", "a running agent 9 must not have company either"),
    (["dock"], "variant", "nor a running agent 10"),
])
def test_what_never_shares_a_wave(running: list[str], agent: str, why: str) -> None:
    assert may_join_wave(running, agent, 4) is False, why


def test_a_full_wave_takes_nobody_else() -> None:
    assert may_join_wave(["literature_qa", "variant"], "trials", 2) is False
    assert may_join_wave(["literature_qa"], "trials", 2) is True  # the twin


def test_the_serial_only_agents_are_the_two_the_grep_found() -> None:
    """`grep -rl evict src/bioagents` finds single-cell alone; `grep -rl subprocess` finds docking alone.

    If another agent gains an evicting cache or a subprocess, this test is the one that should fail.
    """
    assert orch.SERIAL_ONLY == frozenset({"singlecell", "dock"})
    assert orch.SERIAL_ONLY <= orch.PLANNABLE


def test_dock_and_singlecell_run_alone_in_a_real_report(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end: a plan mixing parallel-safe agents with agents 9 and 10 never overlaps the latter."""
    inside: dict[str, int] = {}
    peak: list[set[str]] = []
    lock = threading.Lock()

    def watched(agent: str, ids: list[int]) -> Any:
        def behaviour(env: Any, task: Any) -> Any:
            with lock:
                inside[agent] = inside.get(agent, 0) + 1
                peak.append({name for name, n in inside.items() if n > 0})
            try:
                env.llm.complete(LLMRequest(model=HAIKU, system=agent,
                                            messages=[Message(role="user", content="x")]))
                time.sleep(0.05)
            finally:
                with lock:
                    inside[agent] -= 1
            return result(agent, ids, cost_usd=0.001)
        return behaviour

    agents = ["literature_qa", "variant", "singlecell", "dock", "pathways", "trials"]
    tasks = [ptask()] + [ptask(a, f"{a} task", topic=a.title(), smiles=["CCO"] if a == "dock" else None)
                         for a in agents[1:]]
    script = [plan(*tasks), end()] + [ok() for _ in range(6)] + [DRAFT, end()] + [ok()]
    behaviours = {a: watched(a, [1, 2, 5] if a == "literature_qa" else []) for a in agents}
    behaviours["critique"] = sleeper("critique", [], calls=1)
    world = World(tmp_path, monkeypatch, script, behaviours=behaviours)
    report = run_report(world, 4)
    assert report.status in {"ok", "blocked"}
    assert world.agents_called[:6] == agents  # plan order, whatever the completion order
    assert max(len(group) for group in peak) > 1, "nothing ran concurrently; this test proved nothing"
    for group in peak:
        if len(group) > 1:
            assert not (group & orch.SERIAL_ONLY), f"{group} ran together, but agents 9 and 10 run alone"


def test_specialists_really_do_overlap_and_a_report_gets_faster(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """The changed path must actually run (BENCHMARKS.md section 6): measured overlap, not a green suite."""
    serial = four_specialist_world(tmp_path / "s", monkeypatch, delay_s=0.05, calls=2)
    concurrent = four_specialist_world(tmp_path / "c", monkeypatch, delay_s=0.05, calls=2)
    t0 = time.monotonic()
    first = run_report(serial, 1)
    serial_s = time.monotonic() - t0
    t0 = time.monotonic()
    second = run_report(concurrent, 4)
    concurrent_s = time.monotonic() - t0
    assert first.status == second.status == "ok"
    assert serial.slow.overlap == 1, "the serial dispatch must never overlap two calls"  # type: ignore[attr-defined]
    assert concurrent.slow.overlap > 1, "no call overlapped: the concurrent path did not run"  # type: ignore[attr-defined]
    assert concurrent_s < serial_s


# ============================================================ 4. the step log stays deterministic


def names(world: World) -> list[tuple[str, str]]:
    return [(r.kind, r.name) for r in world.sink.records]


def test_a_concurrent_report_logs_exactly_what_a_serial_one_logs(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 6: same steps, same order, none lost, none interleaved into nonsense."""
    serial = four_specialist_world(tmp_path / "s", monkeypatch, calls=2)
    concurrent = four_specialist_world(tmp_path / "c", monkeypatch, calls=2)
    run_report(serial, 1)
    run_report(concurrent, 4)
    assert names(concurrent) == names(serial)
    indices = [r.step_index for r in concurrent.sink.records]
    assert indices == list(range(len(indices)))  # numbered without a gap or a repeat


def test_a_specialists_own_steps_are_replayed_as_one_block_in_plan_order(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """A concurrent specialist logs into its own buffer; its steps reach the report's log together, in order."""
    def chatty(agent: str, ids: list[int]) -> Any:
        def behaviour(env: Any, task: Any) -> Any:
            for index in range(3):
                env.step_logger.log("guard", f"{agent}:{index}", {"i": index})
                time.sleep(0.01)
            env.llm.complete(LLMRequest(model=HAIKU, system=agent, messages=[Message(role="user", content="x")]))
            return result(agent, ids, cost_usd=0.001)
        return behaviour

    behaviours = {name: chatty(name, ids) for name, ids in IDS.items()}
    behaviours["critique"] = sleeper("critique", [], calls=1)
    script = [PLAN_FOUR, end()] + [ok() for _ in range(4)] + [DRAFT, end()] + [ok()]
    world = World(tmp_path, monkeypatch, script, behaviours=behaviours)
    run_report(world, 4)
    own = [r.name for r in world.sink.records if ":" in r.name and r.name.split(":")[0] in IDS]
    assert own == [f"{agent}:{i}" for agent in IDS for i in range(3)], "steps interleaved or were lost"


def test_the_real_run_specialist_logs_into_the_buffer_and_nothing_leaks_live(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_run_specialist_buffered` against the REAL `run_specialist`, not a stub of it.

    Verified by calling: the adapter's own wrapper step (`specialist:<agent>`) and the agent's relayed steps
    must all land in the returned buffer, and NOTHING may reach the report's logger until `_replay` puts it
    there. A stubbed `run_specialist` could not show that, because the step relay is inside it.
    """
    from dataclasses import replace as dataclass_replace

    from bioagents.orchestrator import adapters
    from bioagents.orchestrator.models import SpecialistTask

    def fake_call(env: Any, task: Any, log: Any) -> Any:
        log.log("tool", "vector_search", {"query": task.question}, output={"chunks": []})
        return AgentResultLike(agent=task.agent)

    monkeypatch.setitem(adapters.ADAPTERS, "literature_qa", (fake_call, lambda report, producer: []))
    world = four_specialist_world(tmp_path, monkeypatch, calls=0)
    monkeypatch.setattr(orch, "run_specialist", adapters.run_specialist)  # undo World's stub: the real one here
    run = orch._Run(question=ORCH_Q, run_id=world.logger.run_id, settings=world.settings,
                    env=dataclass_replace(world.env, conn_factory=_no_conn), log=world.logger,
                    budget=orch.Budget.from_settings(world.settings),
                    llm=orch.BudgetedLLM(world.env.llm, orch.Budget.from_settings(world.settings)),
                    out_dir=world.out, now=lambda: NOW, max_parallel=4)
    before = len(world.sink.records)
    result, records, calls = orch._run_specialist_buffered(
        run, SpecialistTask(agent="literature_qa", question="What is known about TREM2?"))
    assert result.status == "refused" and calls == 0
    # the agent's own step, the adapter's "ledger: skipped" guard step (logged straight on `env.step_logger`,
    # so this is what proves the WHOLE adapter logs into the buffer), and the adapter's wrapper step last
    assert [(r.kind, r.name) for r in records] == [("tool", "vector_search"), ("guard", "ledger"),
                                                   ("guard", "specialist:literature_qa")]
    assert len(world.sink.records) == before, "a concurrent specialist's steps must not reach the report live"
    orch._replay(run, records)
    assert [(r.kind, r.name) for r in world.sink.records[before:]] == [(r.kind, r.name) for r in records]


class AgentResultLike:
    """A refused specialist report: refused means no ledger write and no curation, so no database is needed."""

    def __init__(self, agent: str) -> None:
        self.status = "refused"
        self.message = "nothing to answer from"
        self.findings: list[Any] = []
        self.claims: list[Any] = []
        self.agent = agent


def _no_conn() -> Any:
    raise AssertionError("a refused specialist must not reach the database")


# ============================================================ the shared embedder


class _Embedder:
    """Counts how many callers are inside `embed` at once, and carries one non-callable attribute."""

    dim = 7

    def __init__(self) -> None:
        self.inside = 0
        self.peak = 0
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.inside += 1
            self.peak = max(self.peak, self.inside)
        time.sleep(0.01)
        with self._lock:
            self.inside -= 1
        return [[0.0] * self.dim for _ in texts]


def test_one_caller_at_a_time_reaches_a_shared_embedder() -> None:
    inner = _Embedder()
    guarded = locked_embedder(inner, threading.Lock())
    threads = [threading.Thread(target=lambda: guarded.embed(["a"])) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert inner.peak == 1


def test_the_lock_changes_nothing_a_caller_can_see() -> None:
    """The accepted twin: same results, same attributes, and an attribute it does not have is still missing."""
    inner = _Embedder()
    guarded = locked_embedder(inner, threading.Lock())
    assert guarded.embed(["a", "b"]) == inner.embed(["a", "b"])
    assert guarded.dim == 7                                   # a non-callable attribute passes through
    assert getattr(guarded, "embed_query", None) is None      # as `retrieval/search.py:131` asks
    with pytest.raises(AttributeError):
        guarded.not_a_method
    assert locked_embedder(inner, None) is inner              # no lock, no wrapper
