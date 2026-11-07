"""Agent 6's loop discipline, advertised surface and terminal statuses (CONTRACT 18.14, 18.24-18.28).

Attacked here: the step ceiling, the per-call timeout, retries with exponential backoff (mocked clock),
rule 6's step log, every value of the report's `status` Literal, and the strict-tool surface: since the
18.40 item 2 trim every tool is sent strict, and the runtime compiled-grammar fallback of 18.25 must
**never** make `submit_report`, the one tool that runs the citation guard, lose its schema enforcement.
"""
from __future__ import annotations

import pytest

from bioagents.agents import structure_validator as sv
from bioagents.agents.structure_validator import (
    MAX_STEPS,
    SOURCE_AGENT,
    ClaimSite,
    validate_structural_claim,
)
from bioagents.config import Settings
from bioagents.llm.errors import LLMBadRequestError, LLMServerError
from bioagents.llm.fake import FakeLLMClient
from bioagents.llm.retry import RetryingClient, RetryPolicy
from bioagents.tools.registry import (
    STRICT_MAX_OPTIONAL,
    STRICT_MAX_PROPERTIES,
    STRICT_MAX_SCHEMA_CHARS,
    STRICT_MAX_TOOLS,
    STRICT_MAX_UNION,
    property_cost,
    strict_budget,
)
from tests.agents.structure6_fakes import (  # noqa: F401  (_no_real_network is an autouse fixture)
    EVALUATE_STATEMENT,
    GBA,
    PRIORITY_REASON,
    QUESTION,
    RESOLVE_STATEMENT,
    SITE_N409,
    Run,
    _no_real_network,
    agent6_registry,
    done,
    evaluate,
    find,
    refusal,
    resolve,
    search,
    statement,
    structure_api,
    structure_http,
    submit,
    turn,
)
from tests.agents.wave6_fakes import assert_assistant_content_replayed, assert_claude5_rules

HGNC_GBA1 = "HGNC:4177"

# Contract 18.40 item 2 trimmed agent 6's schemas so the whole registry fits every strict-tool margin:
# specs() downgrades NO tool (it shed six under 18.28). Every tool is sent strict on every call; the
# runtime grammar fallback (18.25) is still what protects submit_report if the API refuses anyway.

AGENT6_TOOLS = {
    "resolve_protein",
    "check_residue_numbering",
    "find_structures",
    "map_residue",
    "fetch_structure",
    "measure_geometry",
    "interface_contacts",
    "get_confidence",
    "evaluate_claim",
    "vector_search",
    "get_chunk",
    "get_document_metadata",
    "dossier_lookup",
    "submit_report",
}

MINIMAL = (
    search(),
    resolve(),
    submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
)


def minimal_script():
    return [turn(item) for item in MINIMAL] + [done()]


def happy_script():
    return [
        turn(search()),
        turn(resolve()),
        turn(find()),
        turn(evaluate()),
        turn(search()),
        turn(
            submit(
                results=[
                    statement("resolve_protein", RESOLVE_STATEMENT),
                    statement("evaluate_claim", EVALUATE_STATEMENT),
                ],
                because=PRIORITY_REASON,
            )
        ),
        done(),
    ]


@pytest.fixture
def registry(tmp_path):
    api = structure_api()
    http = structure_http(api)
    try:
        yield agent6_registry(http, tmp_path)
    finally:
        http.close()


# --------------------------------------------------------------------------------------------------
# The advertised surface
# --------------------------------------------------------------------------------------------------


def test_the_registry_advertises_agent_sixs_fourteen_tools(registry):
    assert {spec.name for spec in registry.specs()} == AGENT6_TOOLS


def test_no_tool_offers_to_run_a_prediction_or_to_predict_a_mutation_effect(registry):
    names = {spec.name for spec in registry.specs()}
    assert "submit_prediction" not in names
    assert "predict_mutation_effect" not in names
    assert not any("predict" in name for name in names)


def test_only_submit_report_writes_anything_and_the_dossier_lookup_is_read_only(registry):
    assert registry.get("submit_report").critical is True
    assert registry.get("dossier_lookup").critical is False
    assert not hasattr(sv, "curate"), "agent 6 must never call the dossier curator itself"


def test_every_tool_has_a_finite_timeout(registry):
    for spec in registry.specs():
        timeout = registry.get(spec.name).timeout_s
        assert 0 < timeout <= 300, spec.name


# --------------------------------------------------------------------------------------------------
# Contract 18.24-18.28: the compiled-grammar ceiling, and what it may not cost us
# --------------------------------------------------------------------------------------------------


def test_the_whole_registry_fits_every_strict_margin_with_nothing_downgraded(registry):
    """Contract 18.40 item 2: the trim's goal, margin by margin (it used to be 74 properties, over 60)."""
    specs = registry.specs()
    budget = strict_budget(specs)
    assert sum(property_cost(spec.input_schema) for spec in specs) == budget.properties
    assert budget.strict_tools == len(specs) <= STRICT_MAX_TOOLS
    assert budget.properties <= STRICT_MAX_PROPERTIES
    assert budget.optional <= STRICT_MAX_OPTIONAL
    assert budget.union <= STRICT_MAX_UNION
    assert budget.schema_chars <= STRICT_MAX_SCHEMA_CHARS
    assert budget.fits


def test_every_tool_of_agent_six_is_sent_strict(registry):
    """By name, not by count: no tool loses API-side schema enforcement, submit_report least of all."""
    strict_by_name = {spec.name: spec.strict for spec in registry.specs()}
    assert set(strict_by_name) == AGENT6_TOOLS
    assert [name for name, strict in strict_by_name.items() if not strict] == []
    assert strict_by_name["submit_report"] is True, (
        "submit_report runs the citation guard: it is critical and must keep its schema enforcement"
    )


def test_the_downgrade_never_picks_submit_report(registry):
    drop = registry.next_downgrade()
    assert drop is not None
    assert drop.name != "submit_report"
    assert drop.grammar_cost > 0
    # Even asked directly, the registry refuses to weaken a critical tool.
    forced = {spec.name: spec.strict for spec in registry.specs(["submit_report"])}
    assert forced["submit_report"] is True


def test_without_critical_true_the_runtime_fallback_would_drop_submit_report(tmp_path):
    """Rewritten for 18.40 item 2. Proves `critical` is still load-bearing, now at RUNTIME.

    Before the trim, clearing `critical` lost submit_report the build-time budget race (contract 18.19).
    With everything fitting there is no race left at build time -- so what `critical` still decides is the
    grammar fallback of 18.25: walk `next_downgrade` to exhaustion with the flag cleared and submit_report
    is offered up like any other tool; with the flag set (test above) it never is.
    """
    from bioagents.tools import ToolRegistry

    api = structure_api()
    http = structure_http(api)
    try:
        source = agent6_registry(http, tmp_path)
        rebuilt = ToolRegistry()
        for spec in source.specs():
            tool = source.get(spec.name)
            rebuilt.register(tool.model_copy(update={"critical": False}))
    finally:
        http.close()
    # What no longer holds: at build time the flag changes nothing, everything is strict either way.
    assert all(spec.strict for spec in rebuilt.specs())
    forced: list[str] = []
    while (drop := rebuilt.next_downgrade(forced)) is not None:
        forced.append(drop.name)
    assert "submit_report" in forced, "without critical, the fallback gives up the citation guard's schema"
    assert [spec.name for spec in rebuilt.specs(forced) if spec.strict] == []


def test_a_tool_forced_non_strict_still_validates_its_arguments(registry):
    """Nothing is downgraded at build time now, so force one the way the grammar fallback would.

    A downgrade costs API-side enforcement only; rule 4 is unconditional.
    """
    from bioagents.tools import ToolContext

    ctx = ToolContext(run_id="agent6-downgrade-test")
    non_strict = {spec.name for spec in registry.specs(["evaluate_claim"]) if not spec.strict}
    assert non_strict == {"evaluate_claim"}
    for bad in (
        {"kind": "theoretical"},
        # a contradicting kind: 1OGS is a PDB entry, and kind is no longer an argument at all
        {"identifier": "1OGS", "kind": "predicted", "uniprot_id": GBA, "residue_a": "N409",
         "residue_b": "F370", "claim_statement": "x", "relation": "less_than", "claimed_distance_a": 8.0},
        # a residue that is not one
        {"identifier": GBA, "uniprot_id": GBA, "residue_a": "409", "residue_b": "F370",
         "claim_statement": "x", "relation": "less_than", "claimed_distance_a": 8.0},
    ):
        result = registry.execute("evaluate_claim", bad, ctx)
        assert (result.ok, result.error_kind) == (False, "invalid_arguments"), bad


def test_every_request_of_a_real_run_sends_every_tool_strict(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path)
    assert run.report.status == "ok", run.report.message
    assert_claude5_rules(run.requests)
    for request in run.requests:
        by_name = {spec.name: spec.strict for spec in request.tools}
        assert by_name["submit_report"] is True
        assert [name for name, strict in by_name.items() if not strict] == []


def test_a_compiled_grammar_refusal_drops_a_non_critical_tool_and_the_run_still_completes(tmp_path):
    """Contract 18.25's runtime fallback, exercised through agent 6 (18.28: still unproven live)."""
    grammar = LLMBadRequestError(
        "The compiled grammar is too large, which would cause performance issues. "
        "Simplify your tool schemas or reduce the number of strict tools."
    )
    run = Run([grammar, *minimal_script()], tmp_path=tmp_path)
    assert run.report.status == "ok", run.report.message
    first, retried = run.requests[0], run.requests[1]
    dropped = {s.name for s in retried.tools if not s.strict} - {
        s.name for s in first.tools if not s.strict
    }
    assert len(dropped) == 1
    assert "submit_report" not in dropped
    for request in run.requests:
        assert {s.name: s.strict for s in request.tools}["submit_report"] is True
    steps = [r for r in run.records if r.name == "strict_downgrade"]
    assert len(steps) == 1
    assert steps[0].inputs["tool"] in dropped
    assert steps[0].inputs["grammar_cost"] > 0
    assert steps[0].inputs["attempt"] == 1


def test_an_unrelated_bad_request_is_not_retried_by_the_grammar_path(tmp_path):
    run = Run([LLMBadRequestError("model: unknown model name")], tmp_path=tmp_path)
    assert run.report.status == "error"
    assert "LLMBadRequestError" in run.report.message
    assert len(run.requests) == 1
    assert [r for r in run.records if r.name == "strict_downgrade"] == []


# --------------------------------------------------------------------------------------------------
# Rule 3: a ceiling on steps, a timeout on every call, retries with exponential backoff
# --------------------------------------------------------------------------------------------------


def test_the_loop_stops_at_the_step_ceiling_with_the_right_status(tmp_path):
    run = Run([turn(search()) for _ in range(MAX_STEPS + 3)], tmp_path=tmp_path)
    assert run.report.status == "max_steps"
    assert run.report.message == f"no verified report was submitted within {MAX_STEPS} steps"
    assert len(run.requests) == MAX_STEPS
    assert run.report.verdicts == [] and run.report.results == []


def test_every_llm_call_carries_the_configured_timeout(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path, settings=Settings(llm_timeout_s=11.5))
    assert run.requests
    assert {request.timeout_s for request in run.requests} == {11.5}


def test_the_configured_agent_model_is_the_one_called(tmp_path):
    run = Run(minimal_script(), tmp_path=tmp_path, settings=Settings(agent_model="claude-haiku-5-5"))
    assert {request.model for request in run.requests} == {"claude-haiku-5-5"}


def test_transient_failures_are_retried_with_exponential_backoff(tmp_path):
    """Rule 3, with a mocked clock: the wait doubles after each failure (jitter fixed at 1.0)."""
    inner = FakeLLMClient([LLMServerError("502"), LLMServerError("502"), *minimal_script()])
    sleeps: list[float] = []
    client = RetryingClient(
        inner,
        RetryPolicy(max_attempts=4, base_delay_s=1.0, jitter=0.2),
        sleep=sleeps.append,
        rng=lambda: 0.5,
    )
    run = Run([], tmp_path=tmp_path, llm=client)
    assert run.report.status == "ok", run.report.message
    assert sleeps == [1.0, 2.0]
    assert sleeps[1] == pytest.approx(sleeps[0] * 2)


def test_the_backoff_is_capped_and_a_longer_outage_ends_as_a_status_not_a_crash(tmp_path):
    inner = FakeLLMClient([LLMServerError("502"), LLMServerError("502"), LLMServerError("502")])
    sleeps: list[float] = []
    client = RetryingClient(
        inner,
        RetryPolicy(max_attempts=3, base_delay_s=1.0, max_delay_s=1.5, jitter=0.2),
        sleep=sleeps.append,
        rng=lambda: 0.5,
    )
    run = Run([], tmp_path=tmp_path, llm=client)
    assert sleeps == [1.0, 1.5], "the delay is capped at max_delay_s"
    assert run.report.status == "error"
    assert "LLMServerError" in run.report.message
    assert run.report.numbering_checks[0].ok is True, "the guard still ran before the loop"


# --------------------------------------------------------------------------------------------------
# Rule 6: every step logged with its tool, inputs, duration and result
# --------------------------------------------------------------------------------------------------


def test_every_llm_and_tool_step_is_logged_with_inputs_duration_and_output(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path)
    kinds = {record.kind for record in run.records}
    assert kinds == {"guard", "llm", "tool"}
    tool_steps = [record for record in run.records if record.kind == "tool"]
    # The loop logs one step per tool call; the geometry layer logs its own `measure_distances` step too.
    assert [record.name for record in tool_steps if record.name in AGENT6_TOOLS] == [
        "vector_search",
        "resolve_protein",
        "find_structures",
        "evaluate_claim",
        "vector_search",
        "submit_report",
    ]
    assert "measure_distances" in [record.name for record in tool_steps]
    for record in tool_steps:
        assert record.inputs, record.name
        assert record.output is not None, record.name
        assert record.duration_ms >= 0
        assert record.started_at.tzinfo is not None
        assert record.run_id == "agent6-test-run"
    llm_steps = [record for record in run.records if record.kind == "llm"]
    assert len(llm_steps) == len(run.requests)
    for record in llm_steps:
        assert record.name == "claude-haiku-5-5"
        assert record.inputs["n_messages"] >= 1
        assert record.output["stop_reason"] in ("tool_use", "end_turn")


def test_the_step_log_records_the_arguments_each_tool_was_called_with(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path)
    measured = [r for r in run.records if r.kind == "tool" and r.name == "evaluate_claim"][0]
    assert measured.inputs["residue_a"] == "N409"
    assert measured.inputs["residue_b"] == "F370"
    assert measured.inputs["identifier"] == GBA
    assert '"verdict":"consistent_with"' in measured.output


def test_a_rejected_submission_is_logged_too(tmp_path):
    run = Run([turn(search()), turn(submit()), done()], tmp_path=tmp_path)
    record = [r for r in run.records if r.name == "submit_report"][0]
    assert '"accepted":false' in record.output
    assert record.error is None, "a rejection is a normal result, not a tool error"


# --------------------------------------------------------------------------------------------------
# Claude 5.x request rules (contract section 7)
# --------------------------------------------------------------------------------------------------


def test_the_requests_obey_the_claude_5_rules_and_replay_the_assistant_content(tmp_path):
    script = happy_script()
    run = Run(script, tmp_path=tmp_path)
    assert_claude5_rules(run.requests)
    assert_assistant_content_replayed(run.requests, script)


def test_the_system_prompt_states_the_rules_the_code_enforces(tmp_path):
    run = Run(minimal_script(), tmp_path=tmp_path)
    system = run.requests[0].system
    assert 'say so with submit_report (status "refused")' in system
    assert "Do not try other positions to find one that passes." in system
    assert "an experimental PDB entry first" in system
    assert "Every distance you report must name its confidence next to it" in system
    assert "B-factors are not pLDDT" in system
    assert '"proves"' in system and '"validated"' in system


# --------------------------------------------------------------------------------------------------
# Every value of the status Literal
# --------------------------------------------------------------------------------------------------


def test_a_model_refusal_surfaces_as_a_clean_status(tmp_path):
    run = Run([turn(search()), refusal("I will not help with that.")], tmp_path=tmp_path)
    assert run.report.status == "refused"
    assert "refusal" in run.report.message
    assert run.report.results == [] and run.report.claims == []


def test_ending_the_turn_without_a_verified_submission_is_an_error(tmp_path):
    run = Run([turn(search()), done("Here is my answer in prose.")], tmp_path=tmp_path)
    assert run.report.status == "error"
    assert "no verified report was submitted" in run.report.message
    assert "Here is my answer in prose." not in run.report.message, (
        "free text from the model must never become the report"
    )


def test_a_rejected_submission_followed_by_the_end_of_the_turn_is_an_error(tmp_path):
    run = Run([turn(search()), turn(submit()), done()], tmp_path=tmp_path)
    assert run.report.status == "error"
    assert run.report.results == []


@pytest.mark.parametrize(
    "question",
    [
        "What is the ddG of the N409S substitution?",
        "What is the ΔΔG of the N409S substitution?",
        "What is the stability change for N409S?",
        "Does N409S destabilise the enzyme?",
        "Compare wild-type vs mutant for N409S.",
        "Compare mutant versus wild type for N409S.",
        "Predict the effect of the mutation N409S.",
        "Run a structure prediction for the GBA1 complex.",
        "Predict the structure of this complex.",
        "Please fold this protein.",
    ],
)
def test_an_out_of_scope_question_is_refused_before_any_call(tmp_path, question):
    run = Run([], tmp_path=tmp_path, question=question)
    assert run.report.status == "unsupported"
    assert run.report.message.startswith("Not supported in v1:")
    assert run.requests == [], "the model was called for a question code refuses"
    assert run.api.requests == [], "UniProt was called for a question code refuses"
    assert run.report.sites == [SITE_N409]


def test_a_predicted_wild_type_versus_mutant_question_says_why_it_is_refused(tmp_path):
    run = Run([], tmp_path=tmp_path, question="Predict the effect of the mutation N409S.")
    assert "never evidence" in run.report.message
    assert "no tool here predicts a mutant structure" in run.report.message


def test_a_question_about_a_predicted_model_is_not_over_refused(tmp_path):
    """The twin: the refusal must not swallow legitimate questions about AlphaFold DB models."""
    run = Run(
        minimal_script(),
        tmp_path=tmp_path,
        question="Is N409 within 8 A of F370 in the AlphaFold DB predicted model?",
    )
    assert run.report.status == "ok", run.report.message


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"question": ""}, "the question is empty"),
        ({"question": "   "}, "the question is empty"),
        ({"question": "x" * 2001}, "longer than 2000 characters"),
        (
            {"sites": [SITE_N409] * 7},
            "at most 6 residues may be handed over in one run",
        ),
        ({"hgnc_id": "GBA1"}, "hgnc_id must look like HGNC:613"),
        ({"hgnc_id": "HGNC:"}, "hgnc_id must look like HGNC:613"),
    ],
)
def test_a_bad_input_is_an_error_before_anything_runs(tmp_path, kwargs, fragment):
    run = Run([], tmp_path=tmp_path, **kwargs)
    assert run.report.status == "error"
    assert fragment in run.report.message
    assert run.requests == [] and run.api.requests == []


def test_a_numbering_frame_that_overclaims_is_refused(tmp_path):
    """The frame text ends up inside a generated finding statement, so it goes through the guard too."""
    site = ClaimSite(
        uniprot_id=GBA, wild_type="N", position=409, numbering_frame="the frame the paper validated"
    )
    run = Run([], tmp_path=tmp_path, sites=[site])
    assert run.report.status == "error"
    assert "uses banned wording: 'validated'" in run.report.message
    assert run.requests == []


def test_the_question_is_echoed_back_on_every_status(tmp_path):
    assert Run(minimal_script(), tmp_path=tmp_path).report.question == QUESTION
    assert Run([], tmp_path=tmp_path, question="What is the ddG of N409S?").report.question == (
        "What is the ddG of N409S?"
    )


def test_an_unusable_cache_directory_is_an_error_not_a_crash(tmp_path):
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    api = structure_api()
    http = structure_http(api)
    try:
        report = validate_structural_claim(
            FakeLLMClient([]),
            lambda: None,
            object(),
            http,
            QUESTION,
            settings=Settings(),
            session=sv.RetrievalSession(),
            cache_dir=blocker,
            sites=[SITE_N409],
        )
    finally:
        http.close()
    # Either the tools refuse to build (an error) or the first fetch fails; neither may raise.
    assert report.status in ("error", "max_steps", "refused")


# --------------------------------------------------------------------------------------------------
# Dossier findings: computational_prediction, through the curator, never written here
# --------------------------------------------------------------------------------------------------


def test_a_decided_verdict_becomes_a_computational_prediction_finding(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path, hgnc_id=HGNC_GBA1)
    assert run.report.status == "ok", run.report.message
    assert len(run.report.findings) == 1
    finding = run.report.findings[0]
    assert finding.evidence_tier == "computational_prediction"
    assert finding.kind == "structure"
    assert finding.hgnc_id == HGNC_GBA1
    assert finding.source_agent == SOURCE_AGENT
    assert finding.run_id == "agent6-test-run"
    assert finding.payload["verdict"] == "consistent_with"
    assert finding.payload["confidence"], "a finding must carry the confidence it rests on"
    assert "AlphaFold DB" in finding.provenance.source and "gemmi" in finding.provenance.source
    assert finding.edges[0].predicate == "has_structure_evidence"
    assert "Residue numbering frame: UniProt canonical" in finding.statement


def test_no_finding_is_written_to_the_database_by_agent_six(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path, hgnc_id=HGNC_GBA1)
    statements = [sql for conn in run.factory.connections for sql in conn.statements]
    assert statements, "the run made no database call at all, so this test would be vacuous"
    for sql in statements:
        lowered = sql.lower()
        assert "insert" not in lowered, sql
        assert "update" not in lowered, sql
        assert "findings" not in lowered, sql


def test_without_a_gene_the_verdicts_are_returned_but_nothing_is_written_back(tmp_path):
    run = Run(happy_script(), tmp_path=tmp_path, hgnc_id=None)
    assert run.report.verdicts and run.report.findings == []


def test_an_inconclusive_verdict_is_reported_but_never_written_back(tmp_path):
    script = [
        turn(search()),
        turn(evaluate(compares_wild_type_and_mutant=True)),
        turn(
            submit(
                results=[
                    statement(
                        "evaluate_claim", "evaluate_claim is inconclusive about the paper's claim."
                    )
                ]
            )
        ),
        done(),
    ]
    run = Run(script, tmp_path=tmp_path, hgnc_id=HGNC_GBA1)
    assert run.report.status == "ok", run.report.message
    assert [record.verdict for record in run.report.verdicts] == ["inconclusive"]
    assert run.report.findings == [], "an inconclusive verdict is not a dossier finding"
