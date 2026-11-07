"""What agent 6 is allowed to say: `submit_report`'s checks in code (docs/CONTRACT.md 18.14, 18.0).

Every statement must be backed by ONE recorded result of its own tool, with that tool's evidence tier,
every number copied from it, the confidence beside every measured distance, and the verdict word code
decided -- and never "proves", "validated" or "confirms". Each failure path is attacked separately, and
each rejection test has an accepted twin so a rejection cannot pass for the wrong reason.
"""
from __future__ import annotations

import json

import pytest

from bioagents.agents.structure_validator import (
    SubmitReportInput,
    ToolStatement,
    _backing_failures,
    _number_in,
)
from bioagents.tools import ToolContext
from tests.agents.structure6_fakes import (  # noqa: F401  (_no_real_network is an autouse fixture)
    CLAIM_TEXT,
    EVALUATE_STATEMENT,
    GBA,
    LONG_QUOTE,
    MEASURE_STATEMENT,
    PRIORITY_REASON,
    QUOTE,
    RESOLVE_STATEMENT,
    FailingAfter,
    JumpClock,
    Run,
    _no_real_network,
    agent6_registry,
    confidence,
    done,
    evaluate,
    find,
    literature_claim,
    measure,
    resolve,
    search,
    statement,
    structure_api,
    structure_http,
    submit,
    turn,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_row, search_responder

APOE = "P02649"


def run_with(tmp_path, *calls_then_submit, **kwargs):
    """Script: one turn per tool call, then the submission, then end the turn."""
    script = [turn(item) for item in calls_then_submit]
    return Run([*script, done()], tmp_path=tmp_path, **kwargs)


def failures(run):
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False, body
    assert body["failures"], "a rejection must say why"
    return [str(item) for item in body["failures"]]


def accepted_body(run):
    body = run.last_result_for("submit_report")
    assert body["accepted"] is True, body
    assert body["failures"] == []
    return body


# --------------------------------------------------------------------------------------------------
# The accepted baseline (so every rejection below is known to be caused by the thing under test)
# --------------------------------------------------------------------------------------------------


def minimal_ok(tmp_path, **kwargs):
    return run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
        **kwargs,
    )


def test_a_statement_backed_by_one_tool_result_is_accepted(tmp_path):
    run = minimal_ok(tmp_path)
    accepted_body(run)
    assert run.report.status == "ok"
    assert run.report.results[0].statement == RESOLVE_STATEMENT
    assert run.report.results[0].evidence_tier == "database"
    assert run.report.literature_searched is True


# --------------------------------------------------------------------------------------------------
# Wording: never "proves", "validated", "confirms"; "consistent with" is the only verdict vocabulary
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, word",
    [
        ("resolve_protein proves that UniProt P04062 holds 536 residues.", "proves"),
        ("resolve_protein confirms that UniProt P04062 holds 536 residues.", "confirms"),
        ("This is validated: UniProt P04062 holds 536 residues.", "validated"),
        ("It is proof that UniProt P04062 holds 536 residues.", "proof"),
        ("resolve_protein demonstrates that UniProt P04062 holds 536 residues.", "demonstrates"),
        ("resolve_protein establishes that UniProt P04062 holds 536 residues.", "establishes"),
        ("resolve_protein shows that UniProt P04062 holds 536 residues.", "shows"),
    ],
)
def test_a_banned_word_in_a_statement_is_rejected(tmp_path, text, word):
    run = run_with(
        tmp_path, search(), resolve(), submit(results=[statement("resolve_protein", text)])
    )
    assert any(f"banned wording '{word}'" in failure for failure in failures(run))


def test_the_same_statement_without_the_banned_word_is_accepted(tmp_path):
    """The twin of the test above: only the wording differed."""
    accepted_body(minimal_ok(tmp_path))


def test_a_banned_word_in_the_message_or_the_priority_reason_is_rejected(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(
            message="This proves the paper's claim.",
            results=[statement("resolve_protein", RESOLVE_STATEMENT)],
        ),
    )
    assert any("message: banned wording 'proves'" in f for f in failures(run))
    other = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(
            results=[statement("resolve_protein", RESOLVE_STATEMENT)],
            because="The experimental entry validated a different construct.",
        ),
    )
    assert any(
        "predicted_instead_of_experimental_because: banned wording 'validated'" in f
        for f in failures(other)
    )


def test_a_mutation_asserted_to_change_a_structure_is_rejected(tmp_path):
    """CLAUDE.md: a predicted wild-type versus mutant difference is never evidence."""
    text = (
        "evaluate_claim is consistent with the paper, and the N409S mutation shortens this distance; "
        "measured 5 A at pLDDT 95."
    )
    run = run_with(
        tmp_path, search(), evaluate(), submit(results=[statement("evaluate_claim", text)])
    )
    assert any("banned wording" in f for f in failures(run))


def test_naming_wild_type_and_mutant_without_asserting_a_difference_is_allowed(tmp_path):
    """The twin: an inconclusive answer about a mutant has to stay sayable."""
    text = (
        "evaluate_claim is consistent with the paper for the wild-type residues; no mutant structure "
        "was read. The distance measured 5 A at pLDDT 95."
    )
    run = run_with(
        tmp_path,
        search(),
        find(),  # source priority: the experimental entries are looked up before the model is measured
        evaluate(),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    accepted_body(run)


# --------------------------------------------------------------------------------------------------
# Confidence beside every measured distance (pLDDT / PAE / ipTM)
# --------------------------------------------------------------------------------------------------


def test_a_distance_without_its_confidence_is_rejected(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        measure(),
        submit(
            results=[
                statement(
                    "measure_geometry",
                    "measure_geometry puts the closest heavy atoms of N409 and F370 at 5 A.",
                )
            ]
        ),
    )
    assert any("must be reported next to its confidence" in f for f in failures(run))


def test_the_same_distance_with_its_confidence_is_accepted(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        measure(),
        submit(results=[statement("measure_geometry", MEASURE_STATEMENT)]),
    )
    accepted_body(run)
    assert run.report.results[0].evidence_tier == "computational_prediction"


def test_an_evaluate_claim_statement_also_needs_its_confidence(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        evaluate(),
        submit(
            results=[
                statement("evaluate_claim", "evaluate_claim is consistent with the paper at 5 A.")
            ],
            because=PRIORITY_REASON,
        ),
    )
    assert any("must be reported next to its confidence" in f for f in failures(run))


# --------------------------------------------------------------------------------------------------
# Numbers are checked against ONE recorded result, never pooled and never invented
# --------------------------------------------------------------------------------------------------


def test_an_invented_number_is_rejected(tmp_path):
    text = "evaluate_claim is consistent with the paper: the distance measured 7 A at pLDDT 95."
    run = run_with(
        tmp_path,
        search(),
        evaluate(),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    assert any("do not appear in the evaluate_claim result" in f for f in failures(run))
    assert any("'7'" in f for f in failures(run))


# `evaluate_claim` echoes the caller's own arguments back in its result body: the whole `Claim` (its
# free-text `claim_statement` included), the claim as tested, and the support ids it was handed. A number
# found only there was never measured by anything, so it may not back a statement.
INVENTED_CLAIM_STATEMENT = "N409 lies within 4.2 A of D127 at pLDDT 99 in 7 copies."


def test_a_number_only_in_the_models_own_claim_statement_backs_nothing(tmp_path):
    """The model may not launder its invented numbers through the arguments evaluate_claim echoes back.

    The fixture measures 5 A at pLDDT 95 and 92 in one copy. Every number in the statement below comes
    from the model's own `claim_statement` and from nothing else.
    """
    text = (
        "evaluate_claim is consistent with the paper: the distance measured 4.2 A at pLDDT 99 in 7 copies."
    )
    run = run_with(
        tmp_path,
        search(),
        evaluate(claim_statement=INVENTED_CLAIM_STATEMENT),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    reported = failures(run)
    assert any("do not appear in the evaluate_claim result" in f for f in reported)
    assert any("'4.2'" in f and "'99'" in f and "'7'" in f for f in reported)
    # The echo really is in the result the model saw: the rejection is not an accident of a thin fixture.
    assert run.last_result_for("evaluate_claim")["claim"]["statement"] == INVENTED_CLAIM_STATEMENT


@pytest.mark.parametrize(
    "support, number",
    [(["PMID:99"], "99"), (["10.1038/s41586-020-2547-7"], "10.1038")],
)
def test_a_number_only_in_the_claimed_support_ids_backs_nothing(tmp_path, support, number):
    """An identifier the model listed as support donates no measurement either."""
    text = f"evaluate_claim is consistent with the paper: the distance measured 5 A at pLDDT {number}."
    run = run_with(
        tmp_path,
        search(),
        evaluate(independent_support=support),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    reported = failures(run)
    assert any(f"'{number}'" in f for f in reported)
    assert run.last_result_for("evaluate_claim")["independent_support"] == support


def test_the_measured_numbers_of_that_same_result_are_still_accepted(tmp_path):
    """The twin: the same call, with the statement quoting only what was measured."""
    run = run_with(
        tmp_path,
        search(),
        find(),  # source priority: the experimental entries are listed before the model is measured
        evaluate(claim_statement=INVENTED_CLAIM_STATEMENT, independent_support=["PMID:99"]),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON),
    )
    accepted_body(run)
    assert run.report.verdicts[0].verdict == "consistent_with"


def test_the_model_may_not_retype_the_claimed_distance_itself(tmp_path):
    """The paper's own threshold is not a measurement, so the model may not state it as one.

    `claimed_distance_a` is a float the *model* chose. Code quotes it back in `wording` ("...the claim
    that the distance is less than 8 A", `structure/verdict.py`), which is why it used to back a
    statement -- and one model-chosen float per call is all it takes to fake a confidence value:
    `claimed_distance_a=99.0` made "at pLDDT 99" sayable against a real pLDDT of 95 and 92.

    Nothing is lost by refusing it. That same code-built sentence, verbatim and unalterable, is already
    in the report as `VerdictRecord.wording`, and the threshold is in `claim_as_tested` as well, so the
    reader is told what the paper claimed by code. The model only has to not retype it. Do not "fix"
    this test by putting `wording` back in the haystack.
    """
    text = (
        "evaluate_claim is consistent with the paper's claim of less than 8 A: the distance measured 5 A "
        "at pLDDT 95 and 92."
    )
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    assert any("'8'" in f for f in failures(run))


def test_the_claimed_distance_still_reaches_the_report_by_code(tmp_path):
    """The other half of the test above: code says what the paper claimed, so nothing is hidden."""
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON),
    )
    accepted_body(run)
    record = run.report.verdicts[0]
    assert record.claim_as_tested == "the distance is less than 8 A"
    assert "the claim that the distance is less than 8 A" in record.wording


def test_a_number_check_on_a_real_evaluate_claim_result(tmp_path):
    """Unit-level, but on a REAL result body rather than a hand-built dict.

    Every other number test in this file feeds `_backing_failures` a dict such as `{"distance_a": 5.0}`,
    which holds none of the keys that echo the caller's arguments -- which is how the laundering above
    survived. This one takes the result the tool actually produced.
    """
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(claim_statement=INVENTED_CLAIM_STATEMENT, independent_support=["PMID:99"]),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON),
    )
    accepted_body(run)
    output = run.last_result_for("evaluate_claim")
    for key in ("claim", "claim_as_tested", "independent_support", "provenance", "wording"):
        assert key in output, f"{key} is no longer echoed; the exclusion list needs updating"
    # The measured numbers are backed by the code-built measurement keys, not by any excluded one.
    measured_only = json.dumps(
        {key: output[key] for key in ("measured_range_a", "measurements", "structure_confidence")},
        default=str,
    )
    assert all(_number_in(number, measured_only) for number in ("5", "95", "92"))

    def check(text: str) -> list[str]:
        return _backing_failures(
            ToolStatement(
                tool="evaluate_claim", statement=text, evidence_tier="computational_prediction"
            ),
            output,
        )

    assert check(EVALUATE_STATEMENT) == [], "the measured numbers back the statement"
    assert check(
        "evaluate_claim is consistent with the paper: the distance measured 4.2 A at pLDDT 99."
    ) == ["number(s) ['4.2', '99'] do not appear in the evaluate_claim result"]


def test_numbers_from_two_results_of_the_same_tool_are_not_pooled(tmp_path):
    """Each statement is checked against ONE result; two accessions' lengths cannot be mixed."""
    pooled = (
        "resolve_protein reports a sequence of 536 residues for P04062 and of 317 residues for P02649."
    )
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        resolve(uniprot_id=APOE),
        submit(results=[statement("resolve_protein", pooled)]),
    )
    assert any("do not appear in the resolve_protein result" in f for f in failures(run))


def test_each_of_those_two_statements_on_its_own_is_accepted(tmp_path):
    """The twin: both numbers are real, they just belong to different results."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        resolve(uniprot_id=APOE),
        submit(
            results=[
                statement("resolve_protein", RESOLVE_STATEMENT),
                statement("resolve_protein", "resolve_protein reports 317 residues for P02649."),
            ]
        ),
    )
    accepted_body(run)


def test_a_statement_about_a_tool_that_never_ran_is_rejected(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(
            results=[
                statement("interface_contacts", "interface_contacts found 4 contacts at pLDDT 95.")
            ]
        ),
    )
    assert any("interface_contacts returned no usable result in this run" in f for f in failures(run))


def test_a_result_that_outlived_its_tool_timeout_is_not_usable(tmp_path):
    """The registry abandons a late worker, so its output must not become citable (contract 9.1)."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
        monotonic=JumpClock(0.0, 10**6),
    )
    assert any("resolve_protein returned no usable result in this run" in f for f in failures(run))


# --------------------------------------------------------------------------------------------------
# Evidence tiers: the tier a statement carries is the tier its tool returns
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool, text, wrong_tier, expected",
    [
        ("resolve_protein", RESOLVE_STATEMENT, "computational_prediction", "database"),
        ("measure_geometry", MEASURE_STATEMENT, "database", "computational_prediction"),
    ],
)
def test_the_wrong_evidence_tier_is_rejected(tmp_path, tool, text, wrong_tier, expected):
    first = resolve() if tool == "resolve_protein" else measure()
    run = run_with(
        tmp_path, search(), first, submit(results=[statement(tool, text, tier=wrong_tier)])
    )
    assert any(f"{tool} statements have tier {expected}" in f for f in failures(run))


def test_a_measurement_on_a_predicted_model_is_a_computational_prediction(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        find(),  # source priority: the experimental entries are looked up before the model is measured
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON),
    )
    accepted_body(run)
    assert run.report.verdicts[0].evidence_tier == "computational_prediction"
    assert run.report.verdicts[0].structure_kind == "predicted"
    assert run.report.results[0].evidence_tier == "computational_prediction"


# --------------------------------------------------------------------------------------------------
# The verdict word: only evaluate_claim may use one, and only the one code decided
# --------------------------------------------------------------------------------------------------


def test_only_an_evaluate_claim_statement_may_use_a_verdict_word(tmp_path):
    text = "measure_geometry is consistent with the claim: 5 A at pLDDT 95."
    run = run_with(
        tmp_path, search(), measure(), submit(results=[statement("measure_geometry", text)])
    )
    assert any("only an evaluate_claim statement may use a verdict word" in f for f in failures(run))


def test_an_evaluate_claim_statement_must_state_the_verdict(tmp_path):
    text = "evaluate_claim measured the distance at 5 A with pLDDT 95."
    run = run_with(
        tmp_path,
        search(),
        evaluate(),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    assert any('state the verdict code decided ("consistent with")' in f for f in failures(run))


def test_the_wrong_verdict_word_is_rejected(tmp_path):
    text = "evaluate_claim is inconsistent with the paper: 5 A at pLDDT 95."
    run = run_with(
        tmp_path,
        search(),
        evaluate(),
        submit(results=[statement("evaluate_claim", text)], because=PRIORITY_REASON),
    )
    assert any("the verdict code decided is consistent_with" in f for f in failures(run))


def test_the_verdict_the_code_decided_is_the_one_reported(tmp_path):
    """The twin, and the wording rule of 18.14: "consistent with" / "inconsistent with" only."""
    run = run_with(
        tmp_path,
        search(),
        find(),  # source priority: the experimental entries are looked up before the model is measured
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON),
    )
    accepted_body(run)
    assert run.report.verdicts[0].verdict == "consistent_with"
    assert "is consistent with the claim" in run.report.verdicts[0].wording


def test_an_evaluate_claim_result_with_no_verdict_backs_nothing(tmp_path):
    """Unit-level: a malformed result cannot be reported as a verdict."""
    item = ToolStatement(
        tool="evaluate_claim",
        statement="evaluate_claim is consistent with the paper at 5 A with pLDDT 95.",
        evidence_tier="computational_prediction",
    )
    backed = {"distance_a": 5.0, "confidence_a": 95.0}
    assert _backing_failures(item, {**backed, "verdict": None}) == [
        "this evaluate_claim result carries no verdict"
    ]
    assert _backing_failures(item, {**backed, "verdict": "proven"}) == [
        "this evaluate_claim result carries no verdict"
    ]
    # The twin: with a real verdict the same statement is backed.
    assert _backing_failures(item, {**backed, "verdict": "consistent_with"}) == []


# --------------------------------------------------------------------------------------------------
# Structure source priority: experimental PDB first, then AlphaFold DB
# --------------------------------------------------------------------------------------------------


def test_find_structures_lists_the_experimental_entries_before_the_predicted_model(tmp_path):
    run = run_with(
        tmp_path, search(), find(), submit(status="not_found"), api=structure_api()
    )
    listed = run.last_result_for("find_structures")["structures"]
    kinds = [hit["kind"] for hit in listed]
    assert kinds == sorted(kinds, key=lambda kind: kind != "experimental")
    assert kinds[0] == "experimental"
    assert kinds[-1] == "predicted"
    assert listed[-1]["is_prediction"] is True
    assert listed[0]["resolution_a"] == 1.8, "experimental entries come best-resolution first"


def test_a_predicted_verdict_needs_a_reason_when_an_experimental_entry_was_listed(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=""),
    )
    assert any("experimental structures come first" in f for f in failures(run))


def test_the_same_report_with_the_reason_is_accepted(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(
            results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON
        ),
    )
    accepted_body(run)
    assert run.report.predicted_instead_of_experimental_because == PRIORITY_REASON


def test_a_predicted_verdict_is_refused_when_the_experimental_entries_were_never_checked(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=""),
    )
    assert failures(run)


def test_a_verdict_measured_on_the_experimental_entry_needs_no_reason(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(identifier="1OGS"),  # a PDB id: experimental, read from the identifier
        submit(
            results=[
                statement(
                    "evaluate_claim",
                    "evaluate_claim is consistent with the paper: 5 A at resolution 2 A.",
                )
            ],
            because="",
        ),
    )
    accepted_body(run)
    assert run.report.verdicts[0].structure_kind == "experimental"
    assert run.report.verdicts[0].structure_identifier == "1OGS"


# --------------------------------------------------------------------------------------------------
# Status: every status has to be earned by what the tools did
# --------------------------------------------------------------------------------------------------


def test_ok_needs_a_completed_vector_search(tmp_path):
    run = run_with(
        tmp_path, resolve(), submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)])
    )
    assert any("needs at least one completed vector_search" in f for f in failures(run))


def test_ok_needs_at_least_one_result_or_claim(tmp_path):
    run = run_with(tmp_path, search(), submit())
    assert "ok needs at least one result or claim" in failures(run)


def test_not_found_needs_a_find_structures_result_with_count_zero(tmp_path):
    run = run_with(tmp_path, search(), find(), submit(status="not_found"))
    assert "not_found needs a find_structures result with count 0 in this run" in failures(run)


def test_absence_is_a_real_answer_and_never_an_error(tmp_path):
    """Contract 18.1/18.0: "no structure was found" is an answer, not a failure and not an empty ok."""
    message = "Neither the PDB nor AlphaFold DB lists a structure for P04062."
    run = run_with(
        tmp_path,
        search(),
        find(),
        submit(status="not_found", message=message),
        api=structure_api(no_structures=True),
    )
    accepted_body(run)
    assert run.last_result_for("find_structures")["count"] == 0
    assert run.report.status == "not_found"
    assert run.report.message == message
    assert run.report.results == [] and run.report.claims == [] and run.report.verdicts == []
    assert run.report.numbering_checks, "the guard still ran on the handoff"


def test_not_found_must_not_carry_results(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        find(),
        resolve(),
        submit(
            status="not_found", results=[statement("resolve_protein", RESOLVE_STATEMENT)]
        ),
        api=structure_api(no_structures=True),
    )
    assert "not_found must not carry results or claims" in failures(run)


# --------------------------------------------------------------------------------------------------
# Literature claims: the citation guard (rule 5)
# --------------------------------------------------------------------------------------------------


def with_claim(tmp_path, claim, **kwargs):
    return run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)], claims=[claim]),
        **kwargs,
    )


def test_a_verbatim_quote_from_a_retrieved_chunk_is_accepted(tmp_path):
    run = with_claim(tmp_path, literature_claim())
    accepted_body(run)
    assert run.report.claims[0].statement == CLAIM_TEXT
    assert run.report.claims[0].citations[0].chunk_id == 1


def test_a_chunk_id_that_was_not_retrieved_is_rejected(tmp_path):
    run = with_claim(tmp_path, literature_claim(chunk_id=99))
    assert any("cited chunk ids were not retrieved" in f for f in failures(run))


def test_a_quote_that_is_not_verbatim_is_rejected(tmp_path):
    run = with_claim(tmp_path, literature_claim(quote="the residue sits in the active site"))
    assert any("quote failed verification against chunk 1" in f for f in failures(run))


def test_a_quote_over_forty_words_is_rejected(tmp_path):
    run = with_claim(tmp_path, literature_claim(quote=LONG_QUOTE))
    assert len(LONG_QUOTE.split()) == 45
    assert any("quote failed verification against chunk 1" in f for f in failures(run))


def test_a_number_in_a_claim_must_come_from_its_citation(tmp_path):
    run = with_claim(
        tmp_path, literature_claim("The residue sits 5 A from the catalytic domain.")
    )
    assert any("number that is not in its quotes" in f for f in failures(run))


def test_a_banned_word_in_a_claim_statement_is_rejected(tmp_path):
    run = with_claim(
        tmp_path, literature_claim("The paper proves the residue sits in the catalytic domain.")
    )
    assert any("claims[0]: banned wording 'proves'" in f for f in failures(run))


def test_no_connection_means_no_literature_claim_passes(tmp_path):
    """Fail closed: the claim checks need a database, and its absence is never a pass."""
    factory = FailingAfter(
        FakeConnectionFactory(search_responder(vector_rows=[make_row(1)])), ok_calls=1
    )
    run = with_claim(tmp_path, literature_claim(), conn_factory=factory)
    assert any("the database could not be reached" in f for f in failures(run))


def test_when_nothing_relevant_was_retrieved_no_claim_can_be_made(tmp_path):
    """Rule 5: an empty search is still a search, but it makes every citation uncitable."""
    run = with_claim(tmp_path, literature_claim(), rows=[])
    assert any("cited chunk ids were not retrieved" in f for f in failures(run))
    assert run.report.literature_searched is True
    assert run.report.claims == []


def test_a_report_with_no_literature_claim_is_still_allowed(tmp_path):
    """Agent 6's answer comes from the structure tools; it must not invent a claim to pass."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
        rows=[],
    )
    accepted_body(run)
    assert run.report.status == "ok"
    assert run.report.claims == []


# --------------------------------------------------------------------------------------------------
# Rule 4: submit_report's own arguments are validated before the guard ever runs
# --------------------------------------------------------------------------------------------------

GOOD_ARGS = {
    "status": "ok",
    "message": "note",
    "results": [statement("resolve_protein", RESOLVE_STATEMENT)],
    "claims": [],
    "predicted_instead_of_experimental_because": "",
}


@pytest.fixture
def registry(tmp_path):
    api = structure_api()
    http = structure_http(api)
    try:
        yield agent6_registry(http, tmp_path)
    finally:
        http.close()


@pytest.fixture
def ctx():
    return ToolContext(run_id="agent6-arg-test")


@pytest.mark.parametrize(
    "args",
    [
        {**GOOD_ARGS, "status": "maybe"},
        {**GOOD_ARGS, "status": "OK"},
        {**GOOD_ARGS, "status": "unsupported"},
        {**GOOD_ARGS, "status": "max_steps"},
        {**GOOD_ARGS, "status": None},
        {**GOOD_ARGS, "note": "an extra field"},
        {key: value for key, value in GOOD_ARGS.items() if key != "status"},
        {key: value for key, value in GOOD_ARGS.items() if key != "message"},
        {key: value for key, value in GOOD_ARGS.items() if key != "results"},
        {key: value for key, value in GOOD_ARGS.items() if key != "claims"},
        {
            key: value
            for key, value in GOOD_ARGS.items()
            if key != "predicted_instead_of_experimental_because"
        },
        {**GOOD_ARGS, "message": "x" * 2001},
        {**GOOD_ARGS, "predicted_instead_of_experimental_because": "x" * 601},
        {**GOOD_ARGS, "results": statement("resolve_protein", RESOLVE_STATEMENT)},
        {**GOOD_ARGS, "results": [statement("resolve_protein", RESOLVE_STATEMENT)] * 31},
        {**GOOD_ARGS, "claims": [literature_claim()] * 21},
        {
            **GOOD_ARGS,
            "results": [
                {
                    "tool": "dossier_lookup",
                    "statement": "not one of the nine tools",
                    "evidence_tier": "database",
                }
            ],
        },
        {
            **GOOD_ARGS,
            "results": [
                {
                    "tool": "vector_search",
                    "statement": "not one of the nine tools",
                    "evidence_tier": "database",
                }
            ],
        },
        {**GOOD_ARGS, "results": [statement("resolve_protein", RESOLVE_STATEMENT, tier="literature")]},
        {**GOOD_ARGS, "results": [statement("resolve_protein", "")]},
        {**GOOD_ARGS, "results": [statement("resolve_protein", "x" * 601)]},
        {**GOOD_ARGS, "results": [{"tool": "resolve_protein", "statement": RESOLVE_STATEMENT}]},
        {
            **GOOD_ARGS,
            "results": [
                {**statement("resolve_protein", RESOLVE_STATEMENT), "chunk_id": 1}
            ],
        },
        {**GOOD_ARGS, "claims": [{"statement": CLAIM_TEXT, "citations": []}]},
        {**GOOD_ARGS, "claims": [{"statement": CLAIM_TEXT}]},
        {
            **GOOD_ARGS,
            "claims": [
                {"statement": CLAIM_TEXT, "citations": [{"kind": "quote", "chunk_id": 1}]}
            ],
        },
        {
            **GOOD_ARGS,
            "claims": [
                {
                    "statement": CLAIM_TEXT,
                    "citations": [
                        {"kind": "quote", "chunk_id": 1, "quote": QUOTE, "document_id": 2}
                    ],
                }
            ],
        },
        {**GOOD_ARGS, "message": 7},
    ],
)
def test_a_bad_submit_report_argument_is_rejected_before_the_guard_runs(registry, ctx, args):
    result = registry.execute("submit_report", args, ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", result.content
    assert "Traceback" not in result.content


@pytest.mark.parametrize("args", ["ok", None, ["ok"], 7])
def test_submit_report_refuses_arguments_that_are_not_an_object(registry, ctx, args):
    result = registry.execute("submit_report", args, ctx)
    assert (result.ok, result.error_kind) == (False, "invalid_arguments")


def test_submit_reports_schema_is_closed(registry):
    spec = next(item for item in registry.specs() if item.name == "submit_report")
    assert spec.input_schema["additionalProperties"] is False
    assert set(spec.input_schema["required"]) == set(GOOD_ARGS)


def test_every_field_of_the_submission_model_is_required():
    """Contract 15.13: no optional fields, so the model cannot omit the one that is checked."""
    assert set(SubmitReportInput.model_fields) == set(GOOD_ARGS)
    for name, field in SubmitReportInput.model_fields.items():
        assert field.is_required(), name
