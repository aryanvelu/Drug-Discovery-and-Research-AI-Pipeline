"""Adversarial tests for agent 17, the experiment designer (`agents/experiment_designer.py`, contract 19.4).

Every run goes through the real entry point `design_experiment`, the real registry, the real design tools
(statsmodels / scipy, piece 9.1), the real `vector_search` tool and the real shared citation check (19.6).
Only the edges are faked:

* the model: `FakeLLMClient`, scripted, every request recorded;
* retrieval: `bioagents.retrieval.tools.hybrid_search` is replaced by a function that embeds the query with
  the run's embedder (so an embedder failure is a real failure) and returns canned `RetrievedChunk`s;
* Postgres: `FakeConnectionFactory`, answering only a `get_chunk` lookup.

No network, no database, no real key. Every refusal has an accepted twin (18.32): the twin differs from the
refused plan in the one detail the guard is about, so a guard that refuses everything fails here too.

The numbers used below are the ones the real tools compute (measured, not invented):
* power t_two_sample, d = 1.0, alpha 0.05, power 0.8, n_technical 3 -> n_biological 17, achieved power
  0.8070367151472196 (shown 0.8070), sensitivity rows 0.5x -> 64 / 0.2929571394446654, 0.75x -> 29,
  1.25x -> 12;
* power t_two_sample, d = 0.8 -> n_biological 26, achieved power 0.8074866151465275 (shown 0.8075);
* power t_two_sample, effect size solved at n 10 -> 1.3249473683308217 (shown 1.325);
* rnaseq_power_approx mean 100, dispersion 0.2, FC 1.5 -> n_per_group 20.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

import bioagents.retrieval.tools as retrieval_tools
from bioagents.agents import experiment_designer as ed
from bioagents.agents.experiment_designer import (
    ASSUMED_LABEL,
    BANNED_WORDS,
    CAVEATS,
    MAX_STEPS,
    SYSTEM_PROMPT,
    ExperimentDesignReport,
    NumberScope,
    design_experiment,
    missing_numbers,
    number_in_scope,
    result_scopes,
)
from bioagents.config import EMBEDDING_DIM, Settings
from bioagents.llm.errors import LLMAuthError
from bioagents.llm.fake import FakeLLMClient
from bioagents.llm.types import LLMResponse, ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from tests.agents.wave6_fakes import (
    assert_assistant_content_replayed,
    assert_claude5_rules,
    blocks,
    call,
    done,
    payload,
    refusal,
    turn,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_chunk, make_row

RUN_ID = "17171717-0000-4000-8000-000000000017"
QUESTION = "Knocking down TREM2 reduces phagocytosis of pHrodo beads by human iPSC-derived microglia."

# The retrieved results passage. The effect-size quote and the claim quote are verbatim inside it.
CHUNK_TEXT = (
    "In the results, microglia from independent donors were given labelled beads and imaged after knockdown. "
    "Uptake fell from a mean 120 vs 100 arbitrary units, SD 20 and 20, in control and knockdown cells. "
    "Each donor line was differentiated separately and wells from one differentiation were averaged before "
    "testing, and plates were imaged in a randomised order by an analyst who did not know the conditions."
)
EFFECT_QUOTE = "a mean 120 vs 100 arbitrary units, SD 20 and 20"
CLAIM_QUOTE = "Uptake fell from a mean 120 vs 100 arbitrary units"
CLAIM_TEXT = "Mean uptake fell from 120 to 100 arbitrary units after knockdown."


def literature_chunk(chunk_id: int = 1, **overrides: Any) -> Any:
    return make_chunk(chunk_id, text=CHUNK_TEXT, section="results", **overrides)


# ------------------------------------------------------------------------------- scripted tool calls


def search(query: str = "microglia phagocytosis methods and results effect size") -> ToolCall:
    return call("vector_search", query=query)


def checklist(assay: str = "microglia_phagocytosis") -> ToolCall:
    return call("controls_checklist", assay=assay)


def convert_cited(values: Sequence[float] = (120.0, 100.0, 20.0, 20.0), *, quote: str = EFFECT_QUOTE,
                  chunk_id: str = "1", assumed_value: float | None = None) -> ToolCall:
    return call("effect_size_convert", method="means_sds", values=list(values), assumed=False,
                source_chunk_id=chunk_id, quote=quote, assumed_value=assumed_value)


def convert_assumed(value: float = 0.8) -> ToolCall:
    return call("effect_size_convert", method="reported_d", values=[value], assumed=True, source_chunk_id=None,
                quote=None, assumed_value=None)


def power(effect_size: float | None = 1.0, *, n: int | None = None, n_technical: int = 3) -> ToolCall:
    return call("power_sample_size", test="t_two_sample", effect_size=effect_size, n_biological=n, alpha=0.05,
                power=0.8, ratio=1.0, alternative="two-sided", n_technical=n_technical, k_groups=2)


def rnaseq() -> ToolCall:
    return call("rnaseq_power_approx", mean_count=100.0, dispersion=0.2, fold_change=1.5, alpha=0.05, power=0.8)


def plate() -> ToolCall:
    return call("plate_layout", conditions=["ctrl", "kd"], replicates=3, plate_format=96, exclude_edges=True,
                blocking=True, seed=7)


def claim(statement: str = CLAIM_TEXT, *, chunk_id: int = 1, quote: str = CLAIM_QUOTE) -> dict[str, Any]:
    return {"statement": statement, "citations": [{"kind": "quote", "chunk_id": chunk_id, "quote": quote}]}


def control(category: str, item: int = 0, assay: str = "microglia_phagocytosis") -> dict[str, Any]:
    return {"assay": assay, "category": category, "item": item}


def plan(**overrides: Any) -> dict[str, Any]:
    """The literature plan of the happy run: convert r1, power r2, checklist r3."""
    body: dict[str, Any] = {
        "hypothesis": QUESTION,
        "design": ("A proposed two-group comparison of knockdown and control microglia; the biological unit "
                   "is an independent donor line."),
        "assays": [{"assay": "microglia_phagocytosis", "other_reason": ""}],
        "n_biological": 17,
        "n_technical": 3,
        "sample_size_ref": "r2",
        "effect_size": {"basis": "literature", "result_ref": "r1",
                        "statement": "The effect size is converted from the cited means and SDs."},
        "controls": [control("positive"), control("negative")],
        "randomisation": "Conditions are assigned to wells with a seeded layout, edge wells empty.",
        "blinding": "The analyst sees coded plate positions only until analysis is locked.",
        "plate_layout_ref": "",
        "analysis_plan": ("A two-sided t test at alpha 0.05 on donor means. Technical wells are averaged first; "
                          "wells failing the pre-set QC are excluded before unblinding."),
        "assumptions": ["Donor lines respond independently of one another."],
        "statements": [{"result_ref": "r2",
                        "statement": "power_sample_size gives n_biological 17 per group, achieved power 0.8070."}],
        "literature_claims": [claim()],
        "literature_status": "found",
    }
    body.update(overrides)
    return body


def submit(body: dict[str, Any]) -> ToolCall:
    return call("submit_plan", **body)


def literature_script(body: dict[str, Any] | None = None, *, convert: ToolCall | None = None) -> list[LLMResponse]:
    """Search, then convert (r1), power (r2) and the checklist (r3), then submit and end."""
    return [
        turn(search()),
        turn(convert if convert is not None else convert_cited(), power(1.0), checklist()),
        turn(submit(body if body is not None else plan())),
        done(),
    ]


def assumed_plan(**overrides: Any) -> dict[str, Any]:
    """Assumed effect size 0.8 (r1), power d = 0.8 n_technical 1 (r2, n 26), checklist (r3); nothing found."""
    body = plan(
        n_biological=26, n_technical=1,
        effect_size={"basis": "assumed", "result_ref": "r1",
                     "statement": f"The effect size 0.8 is {ASSUMED_LABEL}."},
        statements=[{"result_ref": "r2", "statement": "power_sample_size gives n_biological 26, achieved power 0.8075."}],
        literature_claims=[], literature_status="none_found",
    )
    body.update(overrides)
    return body


def assumed_script(body: dict[str, Any] | None = None) -> list[LLMResponse]:
    return [
        turn(search()),
        turn(convert_assumed(0.8), power(0.8, n_technical=1), checklist()),
        turn(submit(body if body is not None else assumed_plan())),
        done(),
    ]


# ------------------------------------------------------------------------------- the run harness


class FailingEmbedder:
    """An embedder whose every call fails, as an out-of-credit OpenAI account does."""

    dim = EMBEDDING_DIM

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise LLMAuthError("embedding service unavailable")


def chunk_responder(chunks: Sequence[Any]) -> Any:
    """`get_chunk` reads one literature row by id; nothing else in these runs touches the database."""
    by_id = {c.chunk_id: c for c in chunks}

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if isinstance(params, dict) and "chunk_id" in params and params["chunk_id"] in by_id:
            chunk = by_id[params["chunk_id"]]
            if chunk.evidence_tier != "literature":
                return []
            return [make_row(chunk.chunk_id, text=chunk.text, section=chunk.section, score=0.0)]
        return []

    return respond


class Run:
    """One `design_experiment` call with a scripted model, canned retrieval and no database."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        script: Sequence[Any],
        *,
        chunks: Sequence[Any] | None = None,
        question: str = QUESTION,
        gene: str | None = None,
        embedder: Any = None,
        monotonic: Any = None,
    ) -> None:
        self.script = list(script)
        self.chunks = [literature_chunk()] if chunks is None else list(chunks)
        self.searches: list[str] = []

        def fake_hybrid_search(conn: Any, embedder: Any, query: str, **kwargs: Any) -> list[Any]:
            embedder.embed([query])  # a failing embedder fails the search, as in production
            self.searches.append(query)
            return [c.model_copy() for c in self.chunks]

        monkeypatch.setattr(retrieval_tools, "hybrid_search", fake_hybrid_search)
        self.fake = FakeLLMClient(list(self.script))
        self.factory = FakeConnectionFactory(chunk_responder(self.chunks))
        self.session = RetrievalSession()
        self.sink = MemorySink()
        self.logger = StepLogger(RUN_ID, [self.sink])
        self.embedder = embedder if embedder is not None else FakeEmbedder()
        kwargs: dict[str, Any] = {}
        if monotonic is not None:
            kwargs["monotonic"] = monotonic
        self.report: ExperimentDesignReport = design_experiment(
            self.fake, self.factory, self.embedder, question, gene=gene, settings=Settings(),
            session=self.session, logger=self.logger, **kwargs,
        )

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    def blocks(self) -> list[dict[str, Any]]:
        return blocks(self.requests)

    def results_for(self, tool: str) -> list[dict[str, Any]]:
        """Every tool_result block that answered a call to `tool`, in order."""
        wanted = {c.id for r in self.script if isinstance(r, LLMResponse) for c in r.tool_calls if c.name == tool}
        return [b for b in self.blocks() if b["tool_use_id"] in wanted]

    def submissions(self) -> list[dict[str, Any]]:
        out = []
        for block in self.results_for("submit_plan"):
            assert block["is_error"] is False, block["content"]
            out.append(payload(block))
        return out


def failures(run: Run) -> list[str]:
    """The guard's reasons for refusing the (only) submission, asserting it was refused."""
    subs = run.submissions()
    assert subs, "submit_plan never answered"
    assert subs[-1]["accepted"] is False, subs[-1]
    assert run.report.plan is None
    return [str(f) for f in subs[-1]["failures"]]


def accepted(run: Run) -> ed.ProposedPlan:
    subs = run.submissions()
    assert subs and subs[-1]["accepted"] is True, subs[-1] if subs else "no submission"
    assert run.report.status == "ok", run.report.message
    assert run.report.plan is not None
    return run.report.plan


def any_failure(reasons: list[str], *needles: str) -> bool:
    return any(all(n in r for n in needles) for r in reasons)


# =============================================================================== end to end: accepted plans


class TestAcceptedPlans:
    def test_cited_effect_size_is_labelled_published_and_citation_checked(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        p = accepted(run)
        assert p.effect_size.basis == "literature"
        assert p.effect_size.label == "published, citation checked"
        assert p.effect_size.source_chunk_id == 1
        assert p.effect_size.quote == EFFECT_QUOTE
        assert p.effect_size.effect_size_result_id == "r1"
        assert p.effect_size.value == 1.0
        assert (p.n_biological, p.n_technical, p.sample_size_result_id) == (17, 3, "r2")
        assert p.sample_size_tool == "power_sample_size"
        assert [c.category for c in p.controls] == ["positive", "negative"]
        assert all(c.checklist_result_id == "r3" for c in p.controls)
        assert p.literature_status == "found"
        assert [c.statement for c in run.report.claims] == [CLAIM_TEXT]
        assert run.report.literature_searched is True
        assert run.report.retrieved_sections == ["results"]

    def test_controls_are_the_checklists_own_text_not_the_models(self, monkeypatch):
        from bioagents.design.controls import controls_checklist

        p = accepted(Run(monkeypatch, literature_script()))
        sheet = controls_checklist("microglia_phagocytosis")
        assert p.controls[0].text == sheet.positive[0]
        assert p.controls[1].text == sheet.negative[0]

    def test_assumed_effect_size_is_labelled_and_carries_the_sensitivity_table(self, monkeypatch):
        run = Run(monkeypatch, assumed_script(), chunks=[])
        p = accepted(run)
        assert p.effect_size.basis == "assumed"
        assert p.effect_size.label == ASSUMED_LABEL == "assumed, no source"
        assert p.effect_size.value == 0.8
        assert p.effect_size.source_chunk_id is None and p.effect_size.quote is None
        assert p.literature_status == "none_found"
        assert [row["multiplier"] for row in p.sensitivity] == [0.5, 0.75, 1.0, 1.25]
        assert [row["n_biological_required"] for row in p.sensitivity] == [100, 45, 26, 17]
        assert run.report.literature_searched is True  # an empty search is still a search
        assert run.report.claims == []

    def test_minimum_detectable_path(self, monkeypatch):
        body = plan(
            n_biological=10, n_technical=1, sample_size_ref="r1",
            effect_size={"basis": "minimum_detectable", "result_ref": "",
                         "statement": "The minimum detectable effect size at this n is 1.325."},
            controls=[control("positive"), control("negative")],
            statements=[], literature_claims=[], literature_status="none_found",
        )
        script = [turn(search()), turn(power(None, n=10, n_technical=1), checklist()), turn(submit(body)), done()]
        run = Run(monkeypatch, script, chunks=[])
        p = accepted(run)
        assert p.effect_size.basis == "minimum_detectable"
        assert p.effect_size.label == "minimum detectable"
        assert p.effect_size.value == pytest.approx(1.3249473683308217)
        assert len(p.sensitivity) == 4

    def test_minimum_detectable_must_say_so(self, monkeypatch):
        body = plan(
            n_biological=10, n_technical=1, sample_size_ref="r1",
            effect_size={"basis": "minimum_detectable", "result_ref": "",
                         "statement": "The effect size at this n is 1.325."},
            statements=[], literature_claims=[], literature_status="none_found",
        )
        script = [turn(search()), turn(power(None, n=10, n_technical=1), checklist()), turn(submit(body)), done()]
        reasons = failures(Run(monkeypatch, script, chunks=[]))
        assert any_failure(reasons, "minimum detectable")

    def test_a_solved_effect_size_cannot_be_passed_off_as_assumed(self, monkeypatch):
        body = plan(
            n_biological=10, n_technical=1, sample_size_ref="r1",
            effect_size={"basis": "assumed", "result_ref": "", "statement": f"1.325 is {ASSUMED_LABEL}."},
            statements=[], literature_claims=[], literature_status="none_found",
        )
        script = [turn(search()), turn(power(None, n=10, n_technical=1), checklist()), turn(submit(body)), done()]
        reasons = failures(Run(monkeypatch, script, chunks=[]))
        assert any_failure(reasons, "effect_size.basis", "minimum_detectable")

    def test_plate_layout_reference_is_resolved(self, monkeypatch):
        script = [
            turn(search()),
            turn(convert_cited(), power(1.0), checklist(), plate()),
            turn(submit(plan(plate_layout_ref="r4"))),
            done(),
        ]
        p = accepted(Run(monkeypatch, script))
        assert p.plate_layout_result_id == "r4"

    def test_a_rejected_plan_can_be_fixed_and_resubmitted(self, monkeypatch):
        script = [
            turn(search()),
            turn(convert_cited(), power(1.0), checklist()),
            turn(submit(plan(n_biological=16))),
            turn(submit(plan())),
            done(),
        ]
        run = Run(monkeypatch, script)
        subs = run.submissions()
        assert [s["accepted"] for s in subs] == [False, True]
        assert accepted(run).n_biological == 17


# =============================================================================== retrieve first


class TestRetrieveFirst:
    def test_submit_without_any_search_is_refused(self, monkeypatch):
        script = [turn(convert_cited(), power(1.0), checklist()), turn(submit(plan())), done()]
        run = Run(monkeypatch, script)
        reasons = failures(run)
        assert any_failure(reasons, "no vector_search has completed")
        assert run.report.status == "error"
        assert run.report.literature_searched is False

    def test_calculations_before_the_search_are_refused(self, monkeypatch):
        script = [
            turn(convert_assumed(0.8), power(0.8, n_technical=1), checklist()),
            turn(search()),
            turn(submit(assumed_plan())),
            done(),
        ]
        reasons = failures(Run(monkeypatch, script, chunks=[]))
        assert any_failure(reasons, "sample_size_ref", "before any literature search")
        assert any_failure(reasons, "controls_checklist")  # the checklist from before the search does not count

    def test_calculation_listed_before_the_search_in_the_same_turn_is_refused(self, monkeypatch):
        script = [
            turn(convert_assumed(0.8), power(0.8, n_technical=1), checklist(), search()),
            turn(submit(assumed_plan())),
            done(),
        ]
        reasons = failures(Run(monkeypatch, script, chunks=[]))
        assert any_failure(reasons, "before any literature search")

    def test_twin_calculation_listed_after_the_search_in_the_same_turn_is_accepted(self, monkeypatch):
        """Tool calls of one turn run in order (agent/loop.py `_run_tools`), so a calculation placed after the
        search in the same turn started after a completed search: 19.4's "after" is met. Pinned so the
        coordinator sees the boundary is call order, not turn."""
        script = [
            turn(search(), convert_assumed(0.8), power(0.8, n_technical=1), checklist()),
            turn(submit(assumed_plan())),
            done(),
        ]
        accepted(Run(monkeypatch, script, chunks=[]))

    def test_a_failed_search_does_not_count_as_a_search(self, monkeypatch):
        embedder = FailingEmbedder()
        run = Run(monkeypatch, assumed_script(), chunks=[], embedder=embedder)
        assert embedder.calls >= 1
        reasons = failures(run)
        assert any_failure(reasons, "no vector_search has completed")
        assert run.report.status == "error"
        assert run.report.plan is None
        assert run.report.literature_searched is False

    def test_found_needs_a_claim(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(literature_claims=[]))))
        assert any_failure(reasons, 'literature_status "found"')

    def test_none_found_must_carry_no_literature_effect_size(self, monkeypatch):
        """The module docstring: '"none_found" carries no claims and no literature-based effect size'. A plan
        saying nothing relevant was found while its effect size is cited from a retrieved chunk contradicts
        itself (rule 5: say so instead of answering)."""
        body = plan(literature_claims=[], literature_status="none_found")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "none_found")

    def test_none_found_must_carry_no_claims(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(literature_status="none_found"))))
        assert any_failure(reasons, 'literature_status "none_found"')


# =============================================================================== n comes from a calculation


class TestSampleSize:
    def test_n_biological_must_equal_the_power_result(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(n_biological=16))))
        assert any_failure(reasons, "n_biological 16", "(17)")

    def test_n_biological_larger_than_the_result_is_refused_too(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(n_biological=18))))
        assert any_failure(reasons, "n_biological 18")

    def test_n_technical_must_equal_the_power_result(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(n_technical=1))))
        assert any_failure(reasons, "n_technical 1", "n_technical 3")

    def test_sample_size_ref_must_be_a_sample_size_tool(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(sample_size_ref="r1"))))
        assert any_failure(reasons, "sample_size_ref", "effect_size_convert result")

    def test_sample_size_ref_must_exist(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(sample_size_ref="r9"))))
        assert any_failure(reasons, "'r9' is not a result_id of this run")

    @staticmethod
    def _rnaseq_plan(**overrides: Any) -> dict[str, Any]:
        body = plan(
            assays=[{"assay": "qpcr", "other_reason": ""}],
            n_biological=20, n_technical=1, sample_size_ref="r1",
            effect_size={"basis": "assumed", "result_ref": "",
                         "statement": f"A fold change of 1.5 is {ASSUMED_LABEL}."},
            controls=[control("positive", assay="qpcr"), control("negative", assay="qpcr")],
            analysis_plan="A per-gene test at alpha 0.05, fixed before any data are collected.",
            statements=[{"result_ref": "r1", "statement": "rnaseq_power_approx gives 20 per group."}],
            literature_claims=[], literature_status="none_found",
        )
        body.update(overrides)
        return body

    def _rnaseq_run(self, monkeypatch, body: dict[str, Any]) -> Run:
        script = [turn(search()), turn(rnaseq(), checklist("qpcr")), turn(submit(body)), done()]
        return Run(monkeypatch, script, chunks=[])

    def test_rnaseq_twin_accepted(self, monkeypatch):
        p = accepted(self._rnaseq_run(monkeypatch, self._rnaseq_plan()))
        assert p.sample_size_tool == "rnaseq_power_approx"
        assert (p.n_biological, p.n_technical) == (20, 1)
        assert [row["n_per_group"] for row in p.sensitivity] == [80, 36, 20, 13]

    def test_rnaseq_n_biological_must_equal_n_per_group(self, monkeypatch):
        reasons = failures(self._rnaseq_run(monkeypatch, self._rnaseq_plan(n_biological=19)))
        assert any_failure(reasons, "n_biological 19", "(20)")

    def test_rnaseq_has_no_technical_replicate_term(self, monkeypatch):
        reasons = failures(self._rnaseq_run(monkeypatch, self._rnaseq_plan(n_technical=3)))
        assert any_failure(reasons, "no technical-replicate term")

    def test_rnaseq_cannot_take_a_cohens_d_convert_result(self, monkeypatch):
        body = self._rnaseq_plan(sample_size_ref="r2", effect_size={
            "basis": "assumed", "result_ref": "r1", "statement": f"The effect is {ASSUMED_LABEL}."})
        script = [turn(search()), turn(convert_assumed(0.8), rnaseq(), checklist("qpcr")), turn(submit(body)), done()]
        reasons = failures(Run(monkeypatch, script, chunks=[]))
        assert any_failure(reasons, "rnaseq_power_approx does not use")


# =============================================================================== the effect size


class TestEffectSize:
    def test_effect_size_quote_missing_an_input_number_is_refused(self, monkeypatch):
        short_quote = "a mean 120 vs 100 arbitrary units"  # verbatim, but the SDs (20, 20) are not in it
        reasons = failures(Run(monkeypatch, literature_script(convert=convert_cited(quote=short_quote))))
        assert any_failure(reasons, "numbers passed to effect_size_convert")

    def test_effect_size_from_an_unretrieved_chunk_is_refused(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(convert=convert_cited(chunk_id="99"))))
        assert any_failure(reasons, "effect_size.source")

    def test_effect_size_quote_not_verbatim_is_refused(self, monkeypatch):
        bad = "a mean 120 vs 100 units, SD 20 and 20"  # "arbitrary" dropped: not verbatim
        reasons = failures(Run(monkeypatch, literature_script(convert=convert_cited(quote=bad))))
        assert any_failure(reasons, "effect_size.source")

    def test_literature_basis_needs_a_convert_result(self, monkeypatch):
        body = plan(effect_size={"basis": "literature", "result_ref": "",
                                 "statement": "The effect size is converted from the cited means and SDs."})
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "effect_size.result_ref", "literature effect size needs")

    def test_assumed_convert_cannot_be_called_literature(self, monkeypatch):
        body = assumed_plan(effect_size={"basis": "literature", "result_ref": "r1",
                                         "statement": "The effect size is from the literature."})
        reasons = failures(Run(monkeypatch, assumed_script(body), chunks=[]))
        assert any_failure(reasons, "chose the assumed value")

    def test_assumed_statement_without_the_label_is_refused(self, monkeypatch):
        body = assumed_plan(effect_size={"basis": "assumed", "result_ref": "r1",
                                         "statement": "The effect size 0.8 is a reasonable guess."})
        reasons = failures(Run(monkeypatch, assumed_script(body), chunks=[]))
        assert any_failure(reasons, ASSUMED_LABEL)

    def test_a_published_choice_cannot_be_called_assumed(self, monkeypatch):
        body = plan(effect_size={"basis": "assumed", "result_ref": "r1",
                                 "statement": f"The effect size is {ASSUMED_LABEL}."})
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "chose the published value")

    def test_power_must_use_the_converted_value(self, monkeypatch):
        script = [
            turn(search()),
            turn(convert_cited(), power(0.8, n_technical=3), checklist()),
            turn(submit(plan(n_biological=26))),
            done(),
        ]
        reasons = failures(Run(monkeypatch, script))
        assert any_failure(reasons, "used effect size 0.8", "r1")

    def test_smaller_assumed_value_wins_and_basis_is_then_assumed(self, monkeypatch):
        """Cited d = 1.0 with assumed_value 0.8: the tool chooses 0.8 (assumed); calling it literature fails."""
        convert = convert_cited(assumed_value=0.8)
        body_lit = plan(n_biological=26, n_technical=1)
        script = [turn(search()), turn(convert, power(0.8, n_technical=1), checklist()), turn(submit(body_lit)),
                  done()]
        reasons = failures(Run(monkeypatch, script))
        assert any_failure(reasons, "chose the assumed value")

    def test_twin_smaller_assumed_value_accepted_as_assumed(self, monkeypatch):
        convert = convert_cited(assumed_value=0.8)
        body = plan(n_biological=26, n_technical=1,
                    effect_size={"basis": "assumed", "result_ref": "r1",
                                 "statement": f"The effect size 0.8 is {ASSUMED_LABEL}."},
                    statements=[])
        script = [turn(search()), turn(convert, power(0.8, n_technical=1), checklist()), turn(submit(body)), done()]
        p = accepted(Run(monkeypatch, script))
        assert p.effect_size.basis == "assumed" and p.effect_size.effect_size_result_id == "r1"


# =============================================================================== numbers (17.6, 17.8)


class TestNumbers:
    def test_invented_number_in_a_statement_is_refused(self, monkeypatch):
        body = plan(statements=[{"result_ref": "r2", "statement": "power_sample_size gives n_biological 18."}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "statements[0]", "'18'")

    def test_invented_number_in_a_free_text_sentence_is_refused(self, monkeypatch):
        body = plan(design="A proposed two-group comparison with 18 donor lines per group.")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "design", "'18'")

    def test_twin_number_from_the_result_in_free_text_is_accepted(self, monkeypatch):
        accepted(Run(monkeypatch, literature_script(plan(
            design="A proposed two-group comparison with 17 donor lines per group."))))

    def test_invented_number_in_an_assumption_is_refused(self, monkeypatch):
        body = plan(assumptions=["Donor lines differ by at most 37 percent at baseline."])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "assumptions[0]", "'37'")

    def test_invented_number_in_the_effect_statement_is_refused(self, monkeypatch):
        body = plan(effect_size={"basis": "literature", "result_ref": "r1",
                                 "statement": "The effect size is 1.4 from the cited means and SDs."})
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "effect_size.statement", "'1.4'")

    def test_numbers_from_two_results_in_one_sentence_are_refused(self, monkeypatch):
        body = plan(design="A proposed design with 17 donor lines per group, from means of 120 and 100.")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "design", "not all in one result")

    def test_twin_numbers_from_two_results_in_two_sentences_are_accepted(self, monkeypatch):
        accepted(Run(monkeypatch, literature_script(plan(
            design="A proposed design with 17 donor lines per group. The effect comes from means of 120 and 100."
        ))))

    def test_numbers_from_two_sensitivity_rows_in_one_statement_are_refused(self, monkeypatch):
        body = plan(statements=[{"result_ref": "r2",
                                 "statement": "At half the effect size 64 lines are needed, and 12 at 1.25 times."}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "statements[0]", "do not appear together")

    def test_twin_one_sensitivity_row_plus_top_level_is_accepted(self, monkeypatch):
        accepted(Run(monkeypatch, literature_script(plan(statements=[{
            "result_ref": "r2",
            "statement": "At 0.5 times the effect size, 64 lines are needed; power at n 17 is 0.2930.",
        }]))))

    def test_a_statement_number_from_another_result_is_refused(self, monkeypatch):
        body = plan(statements=[{"result_ref": "r2", "statement": "The cited means were 120 and 100."}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "statements[0]")

    def test_twin_statement_naming_its_own_result_is_accepted(self, monkeypatch):
        accepted(Run(monkeypatch, literature_script(plan(statements=[
            {"result_ref": "r1", "statement": "effect_size_convert read means of 120 and 100."}]))))

    def test_display_is_never_rounded_again(self, monkeypatch):
        """achieved power is 0.8074866151465275, shown 0.8075. "0.808" is the display rounded again: refused."""
        body = assumed_plan(statements=[{"result_ref": "r2", "statement": "Achieved power is 0.808."}])
        reasons = failures(Run(monkeypatch, assumed_script(body), chunks=[]))
        assert any_failure(reasons, "statements[0]", "'0.808'")

    @pytest.mark.parametrize("written", ["0.8075", "0.807", "0.81", "0.8074866151465275"])
    def test_twin_display_by_equality_or_full_value_rounded_is_accepted(self, monkeypatch, written):
        body = assumed_plan(statements=[{"result_ref": "r2", "statement": f"Achieved power is {written}."}])
        accepted(Run(monkeypatch, assumed_script(body), chunks=[]))

    def test_a_plate_number_backs_a_sentence_only_when_the_plate_is_referenced(self, monkeypatch):
        """The plate result (r4) holds the seed 7. Unreferenced, it backs nothing; referenced, it does."""
        sentence = "Wells are laid out by a plan with seed 7."
        unreferenced = [turn(search()), turn(convert_cited(), power(1.0), checklist(), plate()),
                        turn(submit(plan(randomisation=sentence))), done()]
        reasons = failures(Run(monkeypatch, unreferenced))
        assert any_failure(reasons, "randomisation", "'7'")
        referenced = [turn(search()), turn(convert_cited(), power(1.0), checklist(), plate()),
                      turn(submit(plan(plate_layout_ref="r4", randomisation=sentence))), done()]
        accepted(Run(monkeypatch, referenced))

    def test_hypothesis_numbers_must_come_from_the_input(self, monkeypatch):
        body = plan(hypothesis="Knocking down TREM2 reduces phagocytosis by 40 percent.")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "hypothesis", "'40'")


class TestNumberHelpers:
    """The number matcher in isolation: 17.6 full-precision rounding, 17.8 display by equality."""

    def test_double_rounding_is_refused_and_display_equality_accepted(self):
        scopes = result_scopes({"p": 0.8074866151465275})
        assert missing_numbers("p is 0.808", scopes) == ["0.808"]
        assert missing_numbers("p is 0.8075", scopes) == []
        assert missing_numbers("p is 0.807", scopes) == []

    def test_a_whole_number_must_equal_the_value(self):
        scope = NumberScope(full=[], shown=[])
        assert number_in_scope("17", result_scopes({"n": 17})[0])
        assert not number_in_scope("17", result_scopes({"n": 16.714722446954013})[0])
        assert not number_in_scope("17", scope)

    def test_row_scoping(self):
        out = {"n": 17, "rows": [{"m": 0.5, "req": 64}, {"m": 1.25, "req": 12}]}
        scopes = result_scopes(out)
        assert missing_numbers("64 at 0.5 with 17", scopes) == []
        assert missing_numbers("64 and 12", scopes) != []

    def test_provenance_and_result_id_are_skipped(self):
        scopes = result_scopes({"result_id": "r5", "provenance": {"seed": 2099}, "n": 3})
        assert missing_numbers("2099", scopes) == ["2099"]


# =============================================================================== literature claims (19.6)


class TestLiteratureClaims:
    def test_unretrieved_chunk_is_refused(self, monkeypatch):
        reasons = failures(Run(monkeypatch, literature_script(plan(literature_claims=[claim(chunk_id=99)]))))
        assert any_failure(reasons, "literature_claims[0]")

    def test_non_literature_tier_chunk_is_refused(self, monkeypatch):
        prediction = literature_chunk(2, evidence_tier="computational_prediction")
        run = Run(monkeypatch, literature_script(plan(literature_claims=[claim(chunk_id=2)])),
                  chunks=[literature_chunk(), prediction])
        reasons = failures(run)
        assert any_failure(reasons, "literature_claims[0]")

    def test_twin_same_text_literature_tier_is_accepted(self, monkeypatch):
        run = Run(monkeypatch, literature_script(plan(literature_claims=[claim(chunk_id=2)])),
                  chunks=[literature_chunk(), literature_chunk(2)])
        accepted(run)

    def test_quote_over_40_words_is_refused(self, monkeypatch):
        words = CHUNK_TEXT.split()
        assert len(words) > 41
        long_quote = " ".join(words[:41])
        body = plan(literature_claims=[claim("Microglia took up labelled beads after knockdown.", quote=long_quote)])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "literature_claims[0]")

    def test_twin_quote_of_exactly_40_words_is_accepted(self, monkeypatch):
        quote = " ".join(CHUNK_TEXT.split()[:40])
        body = plan(literature_claims=[claim("Mean uptake fell from 120 to 100 arbitrary units after knockdown.",
                                             quote=quote)])
        accepted(Run(monkeypatch, literature_script(body)))

    def test_claim_number_not_in_its_quote_is_refused(self, monkeypatch):
        body = plan(literature_claims=[claim("Mean uptake fell from 120 to 90 arbitrary units.")])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "literature_claims[0]")

    def test_banned_word_in_a_claim_is_refused(self, monkeypatch):
        body = plan(literature_claims=[claim("Knockdown proves that mean uptake fell from 120 to 100 arbitrary units.")])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "literature_claims[0]", "proves")


# =============================================================================== controls and assays


class TestControlsAndAssays:
    def test_control_index_past_the_checklist_is_refused(self, monkeypatch):
        body = plan(controls=[control("positive", 2), control("negative")])  # 2 positive items: 0 and 1
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "controls[0]", "index 2 does not exist")

    def test_twin_last_valid_index_is_accepted(self, monkeypatch):
        p = accepted(Run(monkeypatch, literature_script(plan(controls=[control("positive", 1), control("negative", 3)]))))
        assert len(p.controls) == 2

    def test_curated_assay_without_a_negative_control_is_refused(self, monkeypatch):
        body = plan(controls=[control("positive"), control("vehicle")])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "needs at least one negative control")

    def test_curated_assay_without_a_positive_control_is_refused(self, monkeypatch):
        body = plan(controls=[control("negative"), control("negative", 1)])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "needs at least one positive control")

    def test_the_same_control_twice_is_refused(self, monkeypatch):
        body = plan(controls=[control("positive"), control("negative"), control("negative")])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "listed twice")

    def test_control_for_an_assay_not_in_the_plan_is_refused(self, monkeypatch):
        body = plan(controls=[control("positive"), control("negative"), control("negative", assay="elisa")])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "controls[2]", "elisa")

    def test_curated_assay_without_its_checklist_result_is_refused(self, monkeypatch):
        body = plan(assays=[{"assay": "microglia_phagocytosis", "other_reason": ""},
                            {"assay": "elisa", "other_reason": ""}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "assays[1]", "call controls_checklist for elisa")

    def test_other_assay_without_a_reason_is_refused(self, monkeypatch):
        body = plan(assays=[{"assay": "microglia_phagocytosis", "other_reason": ""},
                            {"assay": "other", "other_reason": "   "}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "assays[1]", "other_reason")

    def test_twin_other_assay_with_a_reason_is_accepted_and_gets_no_curated_controls(self, monkeypatch):
        body = plan(assays=[{"assay": "microglia_phagocytosis", "other_reason": ""},
                            {"assay": "other",
                             "other_reason": "Live imaging of lysosomal pH, which none of the curated four covers."}])
        p = accepted(Run(monkeypatch, literature_script(body)))
        assert {c.assay for c in p.controls} == {"microglia_phagocytosis"}

    def test_a_curated_assay_may_not_carry_other_reason(self, monkeypatch):
        body = plan(assays=[{"assay": "microglia_phagocytosis", "other_reason": "because"}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "other_reason is only for")

    def test_an_assay_listed_twice_is_refused(self, monkeypatch):
        body = plan(assays=[{"assay": "microglia_phagocytosis", "other_reason": ""},
                            {"assay": "microglia_phagocytosis", "other_reason": ""}])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "listed twice")


# =============================================================================== wording


BANNED = ["optimal", "proves", "proven", "guarantees", "established", "validated", "confirms"]
TWINS = ["suboptimal", "provenance", "establish", "confirmatory", "validation", "guarantee"]


class TestWording:
    def test_design_must_say_proposed(self, monkeypatch):
        body = plan(design="A two-group comparison of knockdown and control microglia.")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "design", "proposed")

    @pytest.mark.parametrize("word", BANNED)
    def test_each_banned_word_is_refused_in_the_design(self, monkeypatch, word):
        body = plan(design=f"A proposed two-group comparison; this layout is {word} by prior work.")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "design", word)

    @pytest.mark.parametrize("word", ["Optimal", "PROVES", "Validated"])
    def test_banned_words_are_case_insensitive(self, monkeypatch, word):
        body = plan(blinding=f"{word} blinding of the analyst to plate codes.")
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "blinding", word.lower())

    @pytest.mark.parametrize(
        "field", ["randomisation", "blinding", "analysis_plan"]
    )
    def test_banned_word_refused_in_every_free_text_field(self, monkeypatch, field):
        body = plan(**{field: "This step is validated and coded."})
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, field, "validated")

    def test_banned_word_refused_in_assumptions_statements_effect_and_other_reason(self, monkeypatch):
        body = plan(
            assumptions=["The model confirms donor independence."],
            statements=[{"result_ref": "r2", "statement": "n_biological 17 guarantees power."}],
            effect_size={"basis": "literature", "result_ref": "r1",
                         "statement": "The cited effect is established."},
            assays=[{"assay": "microglia_phagocytosis", "other_reason": ""},
                    {"assay": "other", "other_reason": "An optimal live-imaging assay."}],
        )
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "assumptions[0]", "confirms")
        assert any_failure(reasons, "statements[0]", "guarantees")
        assert any_failure(reasons, "effect_size.statement", "established")
        assert any_failure(reasons, "assays[1]", "optimal")

    def test_banned_word_quoted_is_still_refused(self, monkeypatch):
        body = plan(blinding='Coded plates; the source calls it "validated".')
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "blinding", "validated")

    @pytest.mark.parametrize("word", TWINS)
    def test_twin_words_sharing_the_letters_are_accepted(self, monkeypatch, word):
        body = plan(design=f"A proposed two-group comparison; note on {word} for the reader.")
        accepted(Run(monkeypatch, literature_script(body)))

    def test_hypothesis_given_verbatim_is_exempt_but_a_rewrite_is_checked(self, monkeypatch):
        question = "Knocking down TREM2 proves nothing about phagocytosis unless tested."
        script = literature_script(plan(hypothesis=question))
        accepted(Run(monkeypatch, script, question=question))
        script2 = literature_script(plan(hypothesis="Knocking down TREM2 proves reduced phagocytosis."))
        reasons = failures(Run(monkeypatch, script2, question=question))
        assert any_failure(reasons, "hypothesis", "proves")

    def test_established_cell_line_is_sayable_but_established_as_a_claim_is_refused(self, monkeypatch):
        """Coordinator decision (18.32 accepted twin): "established" is refused as a claim word, but the lab term
        for a cell line ("an established cell line", "cell lines were established") is allowed."""
        for text in ("Each donor uses an established cell line as reference.",
                     "Isogenic cell lines were established before the experiment."):
            body = plan(assumptions=[text])
            run = Run(monkeypatch, literature_script(body))
            assert run.submissions()[-1]["accepted"] is True, run.submissions()[-1]
        body = plan(assumptions=["The effect of TREM2 on phagocytosis is established."])
        reasons = failures(Run(monkeypatch, literature_script(body)))
        assert any_failure(reasons, "assumptions[0]", "established")

    def test_the_agents_own_prompt_and_caveats_pass_its_wording_guard(self):
        """18.39: every agent's tests run its wording guard over its own SYSTEM_PROMPT and caveats.
        The prompt names the banned words in order to forbid them, so only the prompt's other lines are
        held to the guard; the caveats must be fully clean."""
        for caveat in CAVEATS:
            assert BANNED_WORDS.search(caveat) is None, caveat
        offending = [line for line in SYSTEM_PROMPT.splitlines()
                     if BANNED_WORDS.search(line) and "Never write" not in line]
        assert offending == []


# =============================================================================== statuses


class TestStatuses:
    def test_refusal(self, monkeypatch):
        run = Run(monkeypatch, [refusal()])
        assert run.report.status == "refused"
        assert run.report.plan is None

    def test_refusal_after_a_search_still_has_no_plan(self, monkeypatch):
        run = Run(monkeypatch, [turn(search()), refusal()])
        assert run.report.status == "refused"
        assert run.report.plan is None and run.report.literature_searched is True

    def test_step_limit(self, monkeypatch):
        script = [turn(search(f"query {i}")) for i in range(MAX_STEPS + 2)]
        run = Run(monkeypatch, script)
        assert run.report.status == "max_steps"
        assert len(run.requests) == MAX_STEPS == 16
        assert run.report.plan is None

    def test_rejected_submissions_until_the_step_limit_end_in_max_steps(self, monkeypatch):
        script = [turn(search())] + [turn(submit(plan(n_biological=16))) for _ in range(MAX_STEPS)]
        run = Run(monkeypatch, script)
        assert run.report.status == "max_steps"
        assert run.report.plan is None

    def test_ending_without_a_plan_is_an_error(self, monkeypatch):
        run = Run(monkeypatch, [turn(search()), done("Here is my plan in prose: use 17 donors.")])
        assert run.report.status == "error"
        assert run.report.plan is None
        assert "17 donors" not in run.report.message

    @pytest.mark.parametrize("question", ["", "   ", "\n\t", "x" * 2001])
    def test_bad_hypothesis_is_an_error_before_any_llm_call(self, monkeypatch, question):
        run = Run(monkeypatch, [done()], question=question)
        assert run.report.status == "error"
        assert run.requests == []

    def test_hypothesis_at_the_limit_runs(self, monkeypatch):
        run = Run(monkeypatch, [done()], question="x" * 2000)
        assert len(run.requests) == 1

    @pytest.mark.parametrize("gene", ["BAD GENE", "TREM2; DROP TABLE", "", "-TREM2", "A" * 33, "TREM2\n"])
    def test_bad_gene_is_an_error_before_any_llm_call(self, monkeypatch, gene):
        run = Run(monkeypatch, [done()], gene=gene)
        if gene == "TREM2\n":  # stripped before matching: a trailing newline is tolerated
            assert len(run.requests) == 1 and run.report.gene == "TREM2"
            return
        assert run.report.status == "error"
        assert run.requests == []

    @pytest.mark.parametrize("gene", ["TREM2", "HGNC:17761", "ENSG00000095970"])
    def test_twin_good_gene_reaches_the_model(self, monkeypatch, gene):
        run = Run(monkeypatch, [done()], gene=gene)
        assert len(run.requests) == 1
        assert gene in run.requests[0].messages[0].content

    def test_embedder_failure_is_an_error_with_no_accepted_plan(self, monkeypatch):
        run = Run(monkeypatch, literature_script(), embedder=FailingEmbedder())
        search_results = run.results_for("vector_search")
        assert search_results and search_results[0]["is_error"] is True
        assert run.report.status == "error"
        assert run.report.plan is None
        assert all(s["accepted"] is False for s in run.submissions())

    def test_llm_exception_is_an_error(self, monkeypatch):
        run = Run(monkeypatch, [RuntimeError("boom")])
        assert run.report.status == "error"
        assert run.report.plan is None


# =============================================================================== report contents


class TestReport:
    def test_results_are_full_precision_while_the_model_saw_4_significant_figures(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        stored = {r.result_id: r for r in run.report.results}
        # Full precision means agreement to ~12 significant figures, not bit-for-bit: the root
        # finder's last digits differ between macOS and Linux (CI saw ...54024 vs ...54013).
        # 1e-12 is still eight orders tighter than the 4 significant figures the model saw.
        full = lambda x: pytest.approx(x, rel=1e-12, abs=0)  # noqa: E731
        assert stored["r2"].output["achieved_power"] == full(0.8070367151472196)
        assert stored["r2"].output["n_biological_unrounded"] == full(16.714722446954013)
        assert stored["r2"].output["sensitivity"][0]["power_at_n_biological"] == full(0.2929571394446654)
        assert stored["r2"].output["n_biological_unrounded"] != full(16.71)
        seen = payload(run.results_for("power_sample_size")[0])
        assert seen["result_id"] == "r2"
        assert seen["achieved_power"] == 0.807
        assert seen["n_biological_unrounded"] == 16.71
        assert seen["sensitivity"][0]["power_at_n_biological"] == 0.293
        assert seen["n_biological"] == 17  # integers exact
        # the plan's sensitivity table is copied at full precision
        assert run.report.plan.sensitivity[0]["power_at_n_biological"] == full(0.2929571394446654)

    def test_every_result_id_is_shown_to_the_model(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        ids = [payload(b)["result_id"] for t in ("effect_size_convert", "power_sample_size", "controls_checklist")
               for b in run.results_for(t)]
        assert ids == ["r1", "r2", "r3"]

    def test_no_findings_and_never_writes_the_dossier(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        assert "findings" not in ExperimentDesignReport.model_fields
        assert not hasattr(run.report, "findings")
        assert run.report.writes_dossier_findings is False
        assert ed.WRITES_DOSSIER_FINDINGS is False
        # nothing was written: no INSERT reached the fake database
        statements = [sql for conn in run.factory.connections for sql in conn.statements]
        assert not any("INSERT" in sql.upper() for sql in statements)

    def test_tier_wording_and_analysis_fixed(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        assert run.report.evidence_tier == "computational_prediction"
        p = run.report.plan
        assert p.wording == "proposed"
        assert p.analysis_fixed_before_data is True
        assert p.evidence_tier == "computational_prediction"
        assert run.report.caveats == list(CAVEATS)
        assert "computational_prediction" in run.report.message

    def test_the_last_accepted_plan_wins(self, monkeypatch):
        second = plan(design="A proposed comparison, second version.")
        script = [turn(search()), turn(convert_cited(), power(1.0), checklist()), turn(submit(plan())),
                  turn(submit(second)), done()]
        run = Run(monkeypatch, script)
        assert run.report.plan.design == "A proposed comparison, second version."

    def test_a_result_arriving_after_its_deadline_is_not_stored(self, monkeypatch):
        """Each design call reads the clock twice (start, end). The power call (r2) finishes after its
        deadline: it is shown to the model but not recorded, so a plan naming it is refused."""

        class Clock:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self) -> float:
                self.calls += 1
                return 1e9 if self.calls == 4 else 0.0  # call 3 = r2 start, call 4 = r2 end

        clock = Clock()
        run = Run(monkeypatch, literature_script(), monotonic=clock)
        ids = [r.result_id for r in run.report.results]
        assert ids == ["r1", "r3"]
        assert payload(run.results_for("power_sample_size")[0])["result_id"] == "r2"
        reasons = failures(run)
        assert any_failure(reasons, "'r2' is not a result_id of this run")

    def test_twin_result_in_time_is_stored(self, monkeypatch):
        run = Run(monkeypatch, literature_script(), monotonic=lambda: 0.0)
        assert [r.result_id for r in run.report.results] == ["r1", "r2", "r3"]
        accepted(run)

    def test_results_record_whether_they_came_after_a_search(self, monkeypatch):
        script = [turn(checklist()), turn(search()), turn(checklist()), done()]
        run = Run(monkeypatch, script)
        assert [(r.result_id, r.after_search) for r in run.report.results] == [("r1", False), ("r2", True)]

    def test_every_step_is_logged(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        records = run.sink.records
        tools = [r.name for r in records if r.kind == "tool"]
        for name in ("vector_search", "effect_size_convert", "power_sample_size", "controls_checklist",
                     "submit_plan"):
            assert name in tools
        assert all(r.run_id == RUN_ID for r in records)
        assert any(r.kind == "llm" for r in records)


# =============================================================================== Claude 5.x request rules


class TestClaude5Rules:
    def test_requests_obey_the_claude5_rules(self, monkeypatch):
        run = Run(monkeypatch, literature_script())
        assert_claude5_rules(run.requests)
        for request in run.requests:
            dumped = request.model_dump()
            for forbidden in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens"):
                assert forbidden not in dumped
            assert request.messages[-1].role == "user"  # no assistant prefill
            strict = {s.name: s.strict for s in request.tools}
            assert strict["submit_plan"] is True
            assert request.model == Settings().agent_model
            assert request.timeout_s == Settings().llm_timeout_s

    def test_assistant_content_is_replayed_unchanged(self, monkeypatch):
        thinking = LLMResponse(
            text="", stop_reason="tool_use", model="fake-model",
            tool_calls=[ToolCall(id="think_1", name="vector_search", input={"query": "phagocytosis methods"})],
            assistant_content=[
                {"type": "thinking", "thinking": "plan the search", "signature": "sig-abc"},
                {"type": "tool_use", "id": "think_1", "name": "vector_search",
                 "input": {"query": "phagocytosis methods"}},
            ],
        )
        script = [thinking, *literature_script()[1:]]
        run = Run(monkeypatch, script)
        accepted(run)
        assert_assistant_content_replayed(run.requests, script)
        first_assistant = next(m for m in run.requests[-1].messages if m.role == "assistant")
        assert first_assistant.content[0]["signature"] == "sig-abc"

    def test_the_tools_advertised_are_the_contract_ones(self, monkeypatch):
        run = Run(monkeypatch, [done()])
        names = [s.name for s in run.requests[0].tools]
        assert sorted(names) == sorted([
            "submit_plan", "effect_size_convert", "power_sample_size", "rnaseq_power_approx", "plate_layout",
            "controls_checklist", "vector_search", "get_chunk", "dossier_lookup",
        ])
        assert run.requests[0].system == SYSTEM_PROMPT

    def test_invalid_submit_arguments_are_rejected_before_the_guard_runs(self, monkeypatch):
        bad = plan(n_biological="17")  # a string: rule 4 rejects it before submit_plan's body runs
        script = [turn(search()), turn(convert_cited(), power(1.0), checklist()), turn(submit(bad)), done()]
        run = Run(monkeypatch, script)
        block = run.results_for("submit_plan")[0]
        assert block["is_error"] is True
        assert run.report.plan is None

    @pytest.mark.parametrize("override", [
        {"n_biological": 1}, {"n_technical": 0}, {"n_technical": 101},
        {"controls": [{"assay": "microglia_phagocytosis", "category": "positive", "item": -1}]},
        {"literature_status": "maybe"}, {"extra_field": True},
    ])
    def test_out_of_range_or_disallowed_values_are_rejected(self, monkeypatch, override):
        script = [turn(search()), turn(convert_cited(), power(1.0), checklist()), turn(submit(plan(**override))),
                  done()]
        run = Run(monkeypatch, script)
        assert run.results_for("submit_plan")[0]["is_error"] is True
        assert run.report.plan is None


def test_tool_results_are_json_the_model_can_read(monkeypatch):
    run = Run(monkeypatch, literature_script())
    for block in run.blocks():
        json.loads(block["content"])
