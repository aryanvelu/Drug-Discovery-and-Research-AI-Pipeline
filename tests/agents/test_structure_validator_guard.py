"""Agent 6's residue-numbering guard, in code, before anything is measured (CONTRACT 18.14, 14.1).

This is agent 6's single most important rule, so every test here is written to fail if the guard were
removed, and in **both directions**: the correct residue must really be measured (otherwise "nothing bad
was measured" is true and worthless) and the mismatched one must stop the run before a coordinate file is
even downloaded.

The fixture is the GBA1 one of contract 14.1: in canonical P04062, position 409 is N and position 370 is
F, so `N409` passes and the literature's legacy `N370` fails.
"""
from __future__ import annotations

import pytest

from bioagents.agents.structure_validator import MAX_STEPS, ClaimSite
from bioagents.structure.numbering import STOP_MESSAGE
from tests.agents.structure6_fakes import (  # noqa: F401  (_no_real_network is an autouse fixture)
    EVALUATE_STATEMENT,
    GBA,
    PRIORITY_REASON,
    QUESTION,
    RESOLVE_STATEMENT,
    SITE_LEGACY_N370,
    SITE_N409,
    Run,
    _no_real_network,
    call,
    check_numbering,
    done,
    evaluate,
    fetch,
    find,
    measure,
    resolve,
    search,
    statement,
    submit,
    turn as _turn,
)


def happy_run(tmp_path, **kwargs):
    """Retrieve, resolve, list structures, evaluate the claim, retrieve again, submit, end the turn."""
    return Run(
        [
            _turn(search()),
            _turn(resolve()),
            _turn(find()),
            _turn(evaluate()),
            _turn(search()),
            _turn(
                submit(
                    results=[
                        statement("resolve_protein", RESOLVE_STATEMENT),
                        statement("evaluate_claim", EVALUATE_STATEMENT),
                    ],
                    because=PRIORITY_REASON,
                )
            ),
            done(),
        ],
        tmp_path=tmp_path,
        **kwargs,
    )


# --------------------------------------------------------------------------------------------------
# Direction 1: the correct residue passes AND a distance is actually measured
# --------------------------------------------------------------------------------------------------


def test_the_handed_over_residue_passes_the_guard_and_the_run_really_measures(tmp_path):
    """Non-vacuity anchor: N409 is the right residue, so coordinates are read and a verdict is decided."""
    run = happy_run(tmp_path)
    assert run.report.status == "ok", run.report.message
    assert [record.ok for record in run.report.numbering_checks] == [True, True, True]
    # The guard did not merely pass: a coordinate file was downloaded and a distance came out of it.
    assert run.fetched_coordinates(), "no coordinate file was read, so nothing was measured"
    payload = run.last_result_for("evaluate_claim")
    assert payload["verdict"] == "consistent_with"
    assert payload["measurements_counted"] >= 1
    assert payload["measurements"][0]["distance_a"] == 5.0
    assert [record.verdict for record in run.report.verdicts] == ["consistent_with"]


# --------------------------------------------------------------------------------------------------
# Direction 2: a mismatch stops the run, before any structure is looked up
# --------------------------------------------------------------------------------------------------


def test_a_legacy_position_is_refused_before_the_loop_and_before_any_lookup(tmp_path):
    """"N370S" is mature-protein numbering: canonical 370 is F. The run must refuse, not re-frame it."""
    run = Run([], tmp_path=tmp_path, sites=[SITE_LEGACY_N370])
    assert run.report.status == "refused"
    assert run.requests == [], "the model was called although the guard had already refused the claim"
    assert run.fetched_coordinates() == [], "a structure was looked up after a numbering mismatch"
    assert "N370 is not that residue in P04062" in run.report.message
    assert "mismatch" in run.report.message
    assert "found F370" in run.report.message


def test_the_refusal_names_the_mature_protein_frame_that_would_have_matched(tmp_path):
    """The guard does not translate the frame; it reports the candidates so a human can decide."""
    run = Run([], tmp_path=tmp_path, sites=[SITE_LEGACY_N370])
    frames = " | ".join(run.report.warnings)
    assert "mature-protein numbering" in frames
    assert "position 409 is N (matches)" in frames
    assert "position 370 is F" in frames


def test_the_handoff_frame_is_recorded_on_the_refusal(tmp_path):
    run = Run([], tmp_path=tmp_path, sites=[SITE_LEGACY_N370])
    assert "mature protein, signal peptide 1-39 removed" in run.report.message
    record = run.report.numbering_checks[0]
    assert (record.checked, record.ok, record.reason) == ("before_loop", False, "mismatch")
    assert record.numbering_frame == "mature protein, signal peptide 1-39 removed"
    assert record.evidence_tier == "database"


def test_a_good_site_and_a_bad_site_together_still_refuse_the_whole_run(tmp_path):
    run = Run([], tmp_path=tmp_path, sites=[SITE_N409, SITE_LEGACY_N370])
    assert run.report.status == "refused"
    assert [record.ok for record in run.report.numbering_checks] == [True, False]
    assert run.requests == []


# --------------------------------------------------------------------------------------------------
# The guard runs again on the arguments of the call that is about to measure
# --------------------------------------------------------------------------------------------------


def test_the_guard_runs_at_both_checkpoints(tmp_path):
    """The live run logs `before_loop` for the handoff and `before_measurement` for every measurement."""
    run = happy_run(tmp_path)
    checked = [record.checked for record in run.report.numbering_checks]
    assert checked[0] == "before_loop"
    assert checked[1:] == ["before_measurement", "before_measurement"]
    positions = [(record.wild_type, record.position) for record in run.report.numbering_checks]
    assert positions == [("N", 409), ("N", 409), ("F", 370)]


def test_a_mismatched_measurement_argument_stops_the_run_and_measures_nothing(tmp_path):
    """The model passes a position the guard never saw: the gate checks the call, not the model's word."""
    run = Run(
        [
            _turn(search()),
            # N370 is F in canonical numbering. Measuring here would read the wrong atom.
            _turn(measure(residue_b="N370")),
            _turn(submit(status="refused", message="the numbering check failed", results=[], claims=[])),
            done(),
        ],
        tmp_path=tmp_path,
    )
    payload = run.last_result_for("measure_geometry")
    assert payload["status"] == "numbering_failed"
    assert payload["stop"] is True
    assert payload["may_measure"] is False
    assert payload["message"] == STOP_MESSAGE
    assert "measurements" not in payload, "the gate returned a measurement body"
    assert any("N370 is not that residue in P04062" in reason for reason in payload["reasons"])
    assert run.fetched_coordinates() == [], "a coordinate file was downloaded past the guard"
    assert run.report.status == "refused"


def test_once_the_guard_has_stopped_the_run_every_structure_lookup_is_refused(tmp_path):
    """"A mismatch stops the run" means no further lookup either, not just no further measurement."""
    run = Run(
        [
            _turn(search()),
            _turn(measure(residue_b="N370")),
            _turn(find()),
            _turn(resolve()),
            _turn(submit(status="refused", message="the numbering check failed")),
            done(),
        ],
        tmp_path=tmp_path,
    )
    stopped = run.last_result_for("find_structures")
    assert stopped["status"] == "stopped"
    assert stopped["stop"] is True
    assert stopped["may_measure"] is False
    assert "structures" not in stopped
    # resolve_protein is not a structure lookup, so it still answers: the stop is scoped, not global.
    assert run.last_result_for("resolve_protein")["sequence_length"] == 536
    assert run.report.status == "refused"


def test_a_stopped_run_cannot_submit_an_ok_report(tmp_path):
    run = Run(
        [
            _turn(search()),
            _turn(measure(residue_b="N370")),
            _turn(submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)])),
            done(),
        ],
        tmp_path=tmp_path,
    )
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False
    assert any('the only status is "refused"' in failure for failure in body["failures"])
    assert run.report.status == "refused"


def test_a_guard_stop_after_an_accepted_submission_still_refuses_the_run(tmp_path):
    """The stop wins even when a report was already stored and accepted.

    `submit_report` can only have been accepted before the guard stopped the run, so the stored report is
    about a run that then turned out to have asked for a residue that is not there. The final report must
    be the refusal, not the stored submission.
    """
    run = Run(
        [
            _turn(search()),
            _turn(resolve()),
            _turn(submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)])),
            # Only now does the model ask to measure a residue the guard refuses (canonical 370 is F).
            _turn(evaluate(residue_b="N370")),
            done(),
        ],
        tmp_path=tmp_path,
    )
    assert run.last_result_for("submit_report")["accepted"] is True, "the submission was stored"
    assert run.last_result_for("evaluate_claim")["stop"] is True
    assert run.report.status == "refused"
    assert "the residue-numbering guard stopped this run" in run.report.message
    assert "N370 does not match P04062" in run.report.message
    assert run.report.results == [], "a refused run must not carry the stored statements"
    assert run.report.verdicts == []
    assert run.report.findings == []


def test_a_refused_report_must_not_carry_results_or_claims(tmp_path):
    run = Run(
        [
            _turn(search()),
            _turn(measure(residue_b="N370")),
            _turn(
                submit(
                    status="refused",
                    results=[statement("resolve_protein", RESOLVE_STATEMENT)],
                )
            ),
            done(),
        ],
        tmp_path=tmp_path,
    )
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False
    assert "refused must not carry results or claims" in body["failures"]


def test_refused_needs_a_failed_check_in_this_run(tmp_path):
    """A model cannot simply declare a refusal the guard never produced."""
    run = Run(
        [_turn(search()), _turn(submit(status="refused")), done()],
        tmp_path=tmp_path,
    )
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False
    assert any("refused needs a failed numbering check" in f for f in body["failures"])


# --------------------------------------------------------------------------------------------------
# Frames and isoforms (contract 17.7)
# --------------------------------------------------------------------------------------------------


def test_a_frame_whose_isoform_is_missing_refuses_cleanly(tmp_path):
    """UniProt cannot be read for that isoform: refuse and say so, never measure unchecked."""
    site = ClaimSite(
        uniprot_id="P10636-9",  # no such isoform in the fixture: the fetch 404s
        wild_type="P",
        position=301,
        numbering_frame="isoform P10636-9, a frame that does not exist",
    )
    run = Run([], tmp_path=tmp_path, sites=[site])
    assert run.report.status == "refused"
    assert "could not be run" in run.report.message
    assert run.report.numbering_checks[0].reason == "guard_unavailable"
    assert run.requests == []
    assert run.fetched_coordinates() == []


def test_a_missing_isoform_is_distinguished_from_a_numbering_mismatch(tmp_path):
    """UniProt being unreachable is not a mismatch: the message must not read as one."""
    site = ClaimSite(uniprot_id="P10636-9", wild_type="P", position=301)
    mismatch = Run([], tmp_path=tmp_path, sites=[SITE_LEGACY_N370]).report
    unavailable = Run([], tmp_path=tmp_path, sites=[site]).report
    assert "refused this claim" in mismatch.message
    assert "refused this claim" not in unavailable.message
    assert "nothing was looked up or measured" in unavailable.message


def test_a_guard_that_could_not_run_refuses_the_measurement_but_leaves_the_run_open(tmp_path):
    """UniProt being unreachable is not a numbering mismatch: refuse the call, do not end the run."""
    run = Run(
        [
            _turn(search()),
            _turn(measure(uniprot_id="P99999")),  # no such entry in the fixture: the guard cannot run
            _turn(resolve()),
            _turn(submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)])),
            done(),
        ],
        tmp_path=tmp_path,
    )
    payload = run.last_result_for("measure_geometry")
    assert payload["status"] == "numbering_failed"
    assert "measurements" not in payload
    assert any("guard_unavailable" in reason for reason in payload["reasons"])
    assert run.fetched_coordinates() == [], "coordinates were read although the guard could not run"
    # The run is not stopped: an unreachable UniProt must not be reported as a numbering mismatch.
    assert run.report.status == "ok", run.report.message
    assert [record.reason for record in run.report.numbering_checks] == [
        "ok",
        "guard_unavailable",
        "guard_unavailable",
    ]


def test_the_declared_frame_travels_into_the_report_and_the_step_log(tmp_path):
    frame = "mature protein, signal peptide 1-39 removed (N370S = N409S)"
    site = ClaimSite(uniprot_id=GBA, wild_type="N", position=409, numbering_frame=frame, legacy_name="N370S")
    run = happy_run(tmp_path, sites=[site])
    assert run.report.status == "ok", run.report.message
    assert run.report.sites[0].numbering_frame == frame
    assert run.report.numbering_checks[0].numbering_frame == frame
    guard_steps = [record for record in run.records if record.kind == "guard"]
    assert guard_steps, "the numbering guard logged no step (rule 6)"
    assert guard_steps[0].inputs["numbering_frame"] == frame
    assert frame in run.report.verdicts[0].numbering_frames


def test_a_position_no_frame_was_declared_for_is_marked_as_such(tmp_path):
    """F370 is not in the handoff, so its frame is recorded as undeclared rather than assumed."""
    run = happy_run(tmp_path)
    by_position = {record.position: record.numbering_frame for record in run.report.numbering_checks}
    assert by_position[409] == "UniProt canonical"
    assert by_position[370] == "UniProt canonical (not declared)"


def test_the_task_tells_the_model_not_to_re_frame_the_positions(tmp_path):
    run = happy_run(tmp_path)
    task = run.requests[0].messages[0].content
    assert "N409 of P04062" in task
    assert "already passed the numbering guard in code" in task
    assert "do not translate them into another numbering frame" in task


# --------------------------------------------------------------------------------------------------
# Rule 6 for the guard itself
# --------------------------------------------------------------------------------------------------


def gate_steps(run):
    """The gate's own guard steps (the geometry tool logs a second check with a different input shape)."""
    return [
        record
        for record in run.records
        if record.kind == "guard"
        and record.name == "check_residue_numbering"
        and "numbering_frame" in record.inputs
    ]


def test_the_geometry_tool_logs_its_own_check_beside_the_gate(tmp_path):
    """Defence in depth: the gate runs before the tool, and the tool checks again inside."""
    run = happy_run(tmp_path)
    all_checks = [r for r in run.records if r.name == "check_residue_numbering"]
    assert len(all_checks) == len(gate_steps(run)) + 1
    inner = [r for r in all_checks if "numbering_frame" not in r.inputs][0]
    assert inner.inputs["residues"] == ["N409", "F370"]
    assert inner.output == {"ok": True, "failures": []}


def test_every_guard_run_is_logged_with_its_inputs_and_its_outcome(tmp_path):
    run = happy_run(tmp_path)
    guard_steps = gate_steps(run)
    assert len(guard_steps) == 3
    for record in guard_steps:
        assert set(record.inputs) == {"uniprot_id", "wild_type", "position", "numbering_frame"}
        assert record.output["ok"] is True
        assert record.error is None
        assert record.duration_ms >= 0
        assert record.started_at.tzinfo is not None


def test_a_failed_guard_step_records_the_reason_as_its_error(tmp_path):
    run = Run([], tmp_path=tmp_path, sites=[SITE_LEGACY_N370])
    record = [r for r in run.records if r.name == "check_residue_numbering"][0]
    assert record.error == "mismatch"
    assert record.output["found"] == "F370"
    assert record.output["expected"] == "N370"


# --------------------------------------------------------------------------------------------------
# The model's own check_residue_numbering call cannot widen the guard
# --------------------------------------------------------------------------------------------------


def test_the_tool_check_also_reports_the_mismatch_and_does_not_unlock_measuring(tmp_path):
    """The model's own failed check stops the run by itself (contract 18.44 item 4).

    The measurement after it names residues that are both correct (N409, F370), so only the stop set by
    the in-loop check can refuse it. An earlier version measured N370 here, which tripped the gate on its
    own and hid that the in-loop check never reached the gate.
    """
    run = Run(
        [
            _turn(search()),
            _turn(check_numbering(position=370)),
            _turn(measure()),  # N409 and F370: the guard would pass these on their own
            _turn(submit(status="refused", message="the numbering check failed")),
            done(),
        ],
        tmp_path=tmp_path,
    )
    checked = run.last_result_for("check_residue_numbering")
    assert (checked["ok"], checked["may_measure"], checked["stop"]) == (False, False, True)
    assert run.last_result_for("measure_geometry")["status"] == "stopped"
    assert run.fetched_coordinates() == []
    assert run.last_result_for("submit_report")["accepted"] is True
    assert run.report.status == "refused"


def test_a_failed_in_loop_check_alone_lets_the_model_report_the_refusal(tmp_path):
    """Live run 2026-11-07: E340 failed in the loop and seven refused submissions were rejected."""
    run = Run(
        [
            _turn(search()),
            _turn(check_numbering(position=370)),  # canonical P04062 370 is F
            _turn(submit(status="refused", message="N370 is not that residue in canonical P04062.")),
            done(),
        ],
        tmp_path=tmp_path,
    )
    assert run.last_result_for("submit_report")["accepted"] is True
    assert run.report.status == "refused"
    assert "N370 does not match P04062" in run.report.message
    assert run.report.results == [] and run.report.verdicts == [] and run.report.findings == []
    in_loop = run.report.numbering_checks[-1]
    assert (in_loop.wild_type, in_loop.position, in_loop.ok, in_loop.reason) == ("N", 370, False, "mismatch")


def test_a_failed_in_loop_check_stops_every_later_structure_tool(tmp_path):
    """stop=true from the model's own check is honoured run-wide: no lookup, no coordinate file."""
    run = Run(
        [
            _turn(search()),
            _turn(check_numbering(position=370)),
            _turn(find()),
            _turn(fetch("1OGS")),
            done(),
        ],
        tmp_path=tmp_path,
    )
    assert run.last_result_for("find_structures")["status"] == "stopped"
    assert run.last_result_for("fetch_structure")["status"] == "stopped"
    assert run.fetched_coordinates() == []
    assert run.report.status == "refused"


def test_a_passing_in_loop_check_leaves_the_run_open_and_it_really_measures(tmp_path):
    """Accepted twin: the model checking the correct residue N409 itself must not stop anything."""
    run = Run(
        [
            _turn(search()),
            _turn(resolve()),
            _turn(check_numbering(position=409)),
            _turn(find()),
            _turn(evaluate()),
            _turn(search()),
            _turn(
                submit(
                    results=[
                        statement("resolve_protein", RESOLVE_STATEMENT),
                        statement("evaluate_claim", EVALUATE_STATEMENT),
                    ],
                    because=PRIORITY_REASON,
                )
            ),
            done(),
        ],
        tmp_path=tmp_path,
    )
    assert run.report.status == "ok", run.report.message
    assert run.last_result_for("check_residue_numbering")["ok"] is True
    assert run.last_result_for("find_structures").get("status") != "stopped"
    assert run.fetched_coordinates(), "no coordinate file was read, so nothing was measured"
    assert run.last_result_for("evaluate_claim")["verdict"] == "consistent_with"
    positions = [(r.wild_type, r.position, r.ok) for r in run.report.numbering_checks]
    assert positions == [("N", 409, True), ("N", 409, True), ("N", 409, True), ("F", 370, True)]


def test_an_in_loop_check_that_cannot_reach_uniprot_does_not_stop_the_run(tmp_path):
    """An unreachable entry is not a numbering mismatch: later structure tools still answer."""
    run = Run(
        [
            _turn(search()),
            _turn(call("check_residue_numbering", uniprot_id="P99999", wild_type="N", position=409)),
            _turn(resolve()),
            _turn(find()),
            _turn(submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)])),
            done(),
        ],
        tmp_path=tmp_path,
    )
    assert run.last_result_for("find_structures").get("status") != "stopped"
    assert run.last_result_for("submit_report")["accepted"] is True
    assert run.report.status == "ok", run.report.message
    assert [record.reason for record in run.report.numbering_checks] == ["ok", "guard_unavailable"]


def test_the_guard_refuses_arguments_that_are_not_a_standard_residue(tmp_path):
    """ClaimSite only accepts the 20 standard letters, so nothing reaches `check_residue_numbering`."""
    with pytest.raises(ValueError):
        ClaimSite(uniprot_id=GBA, wild_type="X", position=409)
    with pytest.raises(ValueError):
        ClaimSite(uniprot_id=GBA, wild_type="N", position=0)
    with pytest.raises(ValueError):
        ClaimSite(uniprot_id="P040", wild_type="N", position=409)
    with pytest.raises(ValueError):
        ClaimSite(uniprot_id=GBA, wild_type="N", position=409, extra="no")


def test_the_loop_has_a_step_ceiling_the_guard_can_rely_on(tmp_path):
    assert MAX_STEPS == 14
    run = Run([_turn(search()) for _ in range(MAX_STEPS)], tmp_path=tmp_path)
    assert run.report.status == "max_steps"
    assert len(run.requests) == MAX_STEPS
    assert f"within {MAX_STEPS} steps" in run.report.message
    assert run.report.numbering_checks[0].checked == "before_loop"
