"""Contract 18.40 item 2 through agent 6's live registry and loop.

* The numbering gate in code (`NumberingGate`, not only the tool's own check) still reads the merged
  residue strings: a wrong wild type stops the run whether or not a `:chain` suffix or lower case is used.
* `find_structures` always asks AlphaFold DB, so a `not_found` report is refused while a model exists.
* Every description the model reads -- each tool's and each field's, nested definitions included -- passes
  agent 6's own `banned_wording`. The registry is enumerated, not listed by hand (CLAUDE.md, wave 8): an
  over-wide or self-contradicting description is the defect 18.39 recorded (the verdict tool told the model
  "Never report the result as proof", a word agent 6's guard bans).

No network, no database, no real model: FakeLLMClient and the structure `Api` behind MockTransport.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.agents.structure_validator import banned_wording, banned_wording_in_claim
from bioagents.structure.numbering import STOP_MESSAGE
from bioagents.tools import ToolContext
from tests.agents.structure6_fakes import (  # noqa: F401  (_no_real_network is an autouse fixture)
    RESOLVE_STATEMENT,
    Run,
    _no_real_network,
    agent6_registry,
    done,
    find,
    measure,
    search,
    statement,
    structure_api,
    structure_http,
    submit,
    turn,
)
from tests.structure import helpers as h

GBA = h.GBA_ID


@pytest.fixture
def live(tmp_path):
    """Agent 6's registry exactly as the loop builds it (gate, capture, RAG, dossier, submit_report)."""
    api = structure_api()
    http = structure_http(api)
    try:
        yield agent6_registry(http, tmp_path), api
    finally:
        http.close()


# --------------------------------------------------------------------------------------------------
# The gate in code reads the merged residue strings
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("residue_b", ["N370", "N370:A", "n370"])
@pytest.mark.parametrize("tool", ["measure_geometry", "evaluate_claim"])
def test_the_gate_stops_a_wrong_wild_type_however_the_residue_is_written(live, tool, residue_b):
    registry, api = live
    args: dict[str, Any] = {"identifier": GBA, "uniprot_id": GBA, "residue_a": "N409", "residue_b": residue_b}
    if tool == "evaluate_claim":
        args.update(claim_statement="N409 lies within 8 A of N370.", relation="less_than", claimed_distance_a=8.0)
    result = registry.execute(tool, args, ToolContext(run_id="gate-merged"))
    assert result.ok is True, result.content
    payload = result.data
    assert payload["status"] == "numbering_failed"
    assert payload["stop"] is True
    assert payload["message"] == STOP_MESSAGE
    assert any("N370 is not that residue in P04062" in reason for reason in payload["reasons"])
    assert not any("/files/" in url for url in api.urls), "coordinates were read past the gate"
    # The stop is run-wide: the next structure lookup is refused too.
    after = registry.execute("find_structures", {"uniprot_id": GBA, "max_results": 5},
                             ToolContext(run_id="gate-merged"))
    assert after.data["status"] == "stopped"


def test_the_accepted_twin_passes_the_gate_and_is_measured(live):
    registry, api = live
    result = registry.execute(
        "measure_geometry",
        {"identifier": GBA, "uniprot_id": GBA, "residue_a": "N409:A", "residue_b": "f370"},
        ToolContext(run_id="gate-merged"),
    )
    assert result.ok is True, result.content
    assert result.data["status"] == "ok"
    assert result.data["measurements"][0]["distance_a"] == 5.0


def test_a_legacy_name_in_the_loop_refuses_the_run(tmp_path):
    run = Run(
        [
            turn(search()),
            turn(measure(residue_b="N370:A")),
            turn(submit(status="refused", message="the numbering check failed")),
            done(),
        ],
        tmp_path=tmp_path,
    )
    assert run.last_result_for("measure_geometry")["status"] == "numbering_failed"
    assert run.fetched_coordinates() == []
    assert run.report.status == "refused"


# --------------------------------------------------------------------------------------------------
# not_found is refused while AlphaFold DB has a model
# --------------------------------------------------------------------------------------------------


def no_pdb_entries_api():
    """GBA1 with no experimental entry, but its AlphaFold DB model still there."""
    api = structure_api()
    api.rcsb_search = h.rcsb_search_result()
    return api


def test_not_found_is_refused_when_only_an_alphafold_model_exists(tmp_path):
    run = Run(
        [turn(search()), turn(find()), turn(submit(status="not_found", message="")), done()],
        tmp_path=tmp_path,
        api=no_pdb_entries_api(),
    )
    found = run.last_result_for("find_structures")
    assert found["count"] == 1 and found["structures"][0]["kind"] == "predicted"
    assert any("alphafold.ebi.ac.uk/api/prediction/" in url for url in run.urls)
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False
    assert any("not_found needs a find_structures result with count 0" in f for f in body["failures"])
    assert run.report.status != "not_found"


def test_not_found_is_accepted_when_nothing_exists_anywhere(tmp_path):
    """The accepted twin: absence is a real answer once both sources were asked."""
    run = Run(
        [turn(search()), turn(find()), turn(submit(status="not_found", message="")), done()],
        tmp_path=tmp_path,
        api=structure_api(no_structures=True),
    )
    assert run.last_result_for("find_structures")["count"] == 0
    assert any("alphafold.ebi.ac.uk/api/prediction/" in url for url in run.urls)
    assert run.last_result_for("submit_report")["accepted"] is True
    assert run.report.status == "not_found"


def test_the_model_cannot_switch_alphafold_db_off(tmp_path):
    run = Run(
        [
            turn(search()),
            turn(find(include_predicted=False)),
            turn(submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)])),
            done(),
        ],
        tmp_path=tmp_path,
    )
    (seen,) = run.results_for("find_structures")
    assert "Invalid arguments for find_structures" in seen["_raw"]
    assert "include_predicted" in seen["_raw"]
    assert not any("search.rcsb.org" in url for url in run.urls), "the lookup ran despite the extra argument"
    assert not any("alphafold.ebi.ac.uk" in url for url in run.urls)


# --------------------------------------------------------------------------------------------------
# Every description the model reads passes agent 6's own wording guard
# --------------------------------------------------------------------------------------------------


def descriptions_in(schema: Any, where: str) -> list[tuple[str, str]]:
    """Every `description` string anywhere in a JSON schema, with a path to it."""
    found: list[tuple[str, str]] = []
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "description" and isinstance(value, str):
                found.append((where, value))
            else:
                found.extend(descriptions_in(value, f"{where}.{key}"))
    elif isinstance(schema, list):
        for index, item in enumerate(schema):
            found.extend(descriptions_in(item, f"{where}[{index}]"))
    return found


def sweep(registry) -> list[tuple[str, str, str]]:
    """(tool, path, text) for every tool description and every field description of the live registry."""
    items: list[tuple[str, str, str]] = []
    for spec in registry.specs():
        items.append((spec.name, "description", spec.description))
        items.extend((spec.name, path, text) for path, text in descriptions_in(spec.input_schema, "input_schema"))
    return items


# dossier_lookup is the shared tool from bioagents/dossier/tools.py, not agent 6's code; it is swept like
# every other tool, and asserted on its own below so a hit there is recorded rather than silently skipped.
SHARED_DOSSIER = "dossier_lookup"


def test_the_sweep_is_not_vacuous(live):
    registry, _ = live
    items = sweep(registry)
    assert len(items) >= 40, len(items)
    assert {tool for tool, _, _ in items} == {spec.name for spec in registry.specs()}
    assert len({tool for tool, _, _ in items}) == 14


def test_no_description_of_agent_sixs_own_tools_uses_a_banned_word(live):
    registry, _ = live
    hits = [
        (tool, path, banned_wording(text), text)
        for tool, path, text in sweep(registry)
        if tool != SHARED_DOSSIER and banned_wording(text) is not None
    ]
    assert hits == []


def test_the_shared_dossier_lookup_descriptions_pass_agent_sixs_guard(live):
    registry, _ = live
    hits = [
        (path, banned_wording(text), text)
        for tool, path, text in sweep(registry)
        if tool == SHARED_DOSSIER and banned_wording(text) is not None
    ]
    assert hits == []


def test_the_guard_used_by_the_sweep_really_bites():
    """Non-vacuity for the sweep: an asserting sentence is refused, two legitimate ones are its accepted twins.

    `banned_wording` is the forgiving of agent 6's two strengths (contract 18.39): it is used on
    `message` and on our own fixed prose, where a banned word may be *mentioned* inside an
    instruction frame without being asserted. So the probe has to be an actual assertion. The
    sweep is still not vacuous -- a tool description that claimed its own result proved something
    would be refused here, which is the thing this test exists to prove.
    """
    assert banned_wording("The distance proves the mutation disrupts the interface.") == "proves"
    # Accepted twin 1: the verdict instruction the sweep's own descriptions use.
    assert banned_wording("Report the verdict word unchanged and claim nothing stronger than it.") is None
    # Accepted twin 2: a banned word mentioned in order to forbid it. This sentence WAS refused
    # before 18.39 -- agent 6's own prompt being refused by its own guard was the defect fixed
    # there -- so its passing now is the fix, not a regression. The strict strength still refuses
    # it, which is why claim fields go through `banned_wording_in_claim` instead.
    assert banned_wording("Never report the result as proof or validation.") is None
    assert banned_wording_in_claim("Never report the result as proof or validation.") == "proof"
