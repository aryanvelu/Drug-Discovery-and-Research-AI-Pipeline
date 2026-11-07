"""Agent 6's five source tools (contract 14.1, rules 4 and 6, section 5).

What is pinned here: arguments are validated *before* the tool function runs (so a bad argument makes no
HTTP request at all), every result carries provenance including the UniProt sequence version and release,
predicted models are labelled as predictions and never as established fact, a failed numbering check tells
the caller to stop, and the output stays inside the registry's 20,000-character budget even for the longest
human protein.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from bioagents.structure import StructureHttp, make_structure_tools
from bioagents.structure.numbering import STOP_MESSAGE
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from tests.tools.strict_helpers import assert_strict_within_budget

from . import helpers as h
from .conftest import AFDB_GBA_ENTRY, Api, content_of

FIXED_NOW = datetime(2026, 10, 31, 12, 30, 0, tzinfo=UTC)
TOOL_NAMES = ["check_residue_numbering", "find_structures", "fetch_structure", "map_residue", "resolve_protein"]


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="structure-test-run")


@pytest.fixture
def registry(http: StructureHttp, tmp_path) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in make_structure_tools(http, tmp_path / "files", now=lambda: FIXED_NOW):
        reg.register(tool)
    return reg


def run(registry: ToolRegistry, ctx: ToolContext, name: str, args: dict) -> tuple[object, object]:
    """Execute a tool and return (result, parsed content)."""
    result = registry.execute(name, args, ctx)
    return result, (content_of(result) if result.ok else result.content)


# --------------------------------------------------------------------------------------------------
# The registry surface
# --------------------------------------------------------------------------------------------------


def test_exactly_five_tools_are_advertised(registry):
    assert sorted(spec.name for spec in registry.specs()) == sorted(TOOL_NAMES)


def test_no_tool_offers_to_run_a_prediction_or_judge_a_mutation(registry):
    """Contract 14.3: `submit_prediction` and `predict_mutation_effect` are absent, not stubbed."""
    names = {spec.name for spec in registry.specs()}
    assert "submit_prediction" not in names
    assert "predict_mutation_effect" not in names
    assert not any(word in name for name in names for word in ("predict", "submit", "measure", "distance"))


def test_every_schema_is_strict_and_closed(registry):
    specs = registry.specs()
    for spec in specs:
        assert spec.input_schema["additionalProperties"] is False, spec.name
        assert spec.input_schema["type"] == "object"
    # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
    assert_strict_within_budget(specs)


def test_every_description_tells_the_model_what_an_empty_result_means(registry):
    by_name = {spec.name: spec.description for spec in registry.specs()}
    assert "empty" in by_name["find_structures"].lower()
    assert "empty" in by_name["map_residue"].lower()
    assert "ok=true" in by_name["check_residue_numbering"].lower()


# --------------------------------------------------------------------------------------------------
# Rule 4: arguments are validated before the tool runs
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, args",
    [
        # wrong type
        ("resolve_protein", {"uniprot_id": 10636}),
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P", "position": "301"}),
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P", "position": 301.0}),
        ("find_structures", {"uniprot_id": 4062}),
        ("find_structures", {"uniprot_id": "P04062", "max_results": "3"}),
        ("map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": None}),
        # out of range
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P", "position": 0}),
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P", "position": -1}),
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P", "position": 100_001}),
        ("find_structures", {"uniprot_id": "P04062", "max_results": 0}),
        ("find_structures", {"uniprot_id": "P04062", "max_results": 11}),
        ("map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 0}),
        # disallowed value
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "Z", "position": 301}),
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "PRO", "position": 301}),
        ("fetch_structure", {"identifier": "../../etc/passwd"}),
        ("fetch_structure", {"identifier": "1OG"}),  # too short for any identifier
        # contract 18.40 item 2: these arguments were removed; supplying one is refused, never ignored
        ("fetch_structure", {"kind": "theoretical", "identifier": "1OGS"}),
        ("fetch_structure", {"kind": "experimental", "identifier": "1OGS"}),
        ("fetch_structure", {"identifier": "1OGS", "uniprot_id": "P04062"}),
        ("find_structures", {"uniprot_id": "P04062", "include_predicted": False}),
        ("check_residue_numbering",
         {"uniprot_id": "P10636", "wild_type": "P", "position": 301, "isoform": "P10636-8"}),
        ("map_residue", {"pdb_id": "1ogs; DROP TABLE", "uniprot_id": "P04062", "uniprot_position": 409}),
        ("resolve_protein", {"uniprot_id": "P10636 "}),
        # missing or extra fields
        ("resolve_protein", {}),
        ("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P"}),
        ("resolve_protein", {"uniprot_id": "P10636", "extra": 1}),
        ("fetch_structure", {}),
        # not an object at all
        ("resolve_protein", "P10636"),
        ("resolve_protein", None),
        ("resolve_protein", ["P10636"]),
    ],
)
def test_bad_arguments_are_rejected_before_any_request_is_made(registry, ctx, api, name, args):
    result = registry.execute(name, args, ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", result.content
    assert api.requests == [], "the tool function ran despite invalid arguments"
    assert "Traceback" not in result.content


def test_a_validation_message_names_the_field_and_hides_no_stack_trace(registry, ctx):
    result = registry.execute("check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "Z"}, ctx)
    assert result.error_kind == "invalid_arguments"
    assert "wild_type" in result.content and "position" in result.content


def test_an_unknown_tool_is_reported_not_raised(registry, ctx, api):
    result = registry.execute("predict_mutation_effect", {"uniprot_id": "P10636"}, ctx)
    assert (result.ok, result.error_kind) == (False, "unknown_tool")
    assert api.requests == []


def test_an_accession_that_passes_the_pattern_but_is_not_one_fails_cleanly(registry, ctx):
    result = registry.execute("resolve_protein", {"uniprot_id": "ABCDEFG"}, ctx)
    assert (result.ok, result.error_kind) == (False, "exception")
    assert "UniProt accession" in result.content


def test_every_tool_result_carries_the_four_provenance_fields(registry, ctx):
    calls = [
        ("resolve_protein", {"uniprot_id": "P10636"}),
        ("check_residue_numbering", {"uniprot_id": "P04062", "wild_type": "N", "position": 409}),
        ("find_structures", {"uniprot_id": "P04062", "max_results": 3}),
        ("map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409}),
        ("fetch_structure", {"identifier": "P04062"}),
    ]
    for name, args in calls:
        result, payload = run(registry, ctx, name, args)
        assert result.ok is True, (name, result.content)
        assert payload["evidence_tier"] == "database", name
        provenance = payload["provenance"]
        assert set(provenance) == {"source", "tool_version", "parameters", "timestamp"}, name
        assert provenance["source"] and provenance["tool_version"], name
        assert provenance["timestamp"] == FIXED_NOW.isoformat(), name


@pytest.mark.parametrize(
    "name, args, in_provenance",
    [
        ("resolve_protein", {"uniprot_id": "P04062"}, True),
        ("check_residue_numbering", {"uniprot_id": "P04062", "wild_type": "N", "position": 409}, True),
        ("map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409}, True),
    ],
)
def test_the_uniprot_version_and_release_travel_with_every_sequence_result(registry, ctx, name, args, in_provenance):
    """Contract 14.1: "`sequence_version` plus release go in provenance".

    All three sequence tools put them in `provenance.parameters`, so a stored result always records which
    sequence a residue position was judged against. `resolve_protein` also repeats them at the top level,
    where the model reads them.
    """
    _, payload = run(registry, ctx, name, args)
    assert payload["provenance"]["parameters"]["sequence_version"] == 3
    assert payload["provenance"]["parameters"]["release"] == h.UNIPROT_RELEASE
    if name == "resolve_protein":
        assert payload["sequence_version"] == 3
        assert payload["release"] == h.UNIPROT_RELEASE


def test_the_registry_logs_the_tool_name_outcome_and_duration(registry, ctx, caplog):
    """Rule 6 at this layer: the registry records tool, outcome and duration for every call."""
    import logging

    caplog.set_level(logging.INFO, logger="bioagents.tools.registry")
    registry.execute("resolve_protein", {"uniprot_id": "P10636"}, ctx)
    registry.execute("resolve_protein", {}, ctx)
    assert "tool=resolve_protein ok=True error_kind=None duration_ms=" in caplog.text
    assert "tool=resolve_protein ok=False error_kind=invalid_arguments duration_ms=" in caplog.text


def test_every_result_records_how_long_it_took(registry, ctx):
    result = registry.execute("resolve_protein", {"uniprot_id": "P10636"}, ctx)
    assert result.ok is True
    assert result.duration_ms >= 0
    bad = registry.execute("resolve_protein", {}, ctx)
    assert bad.duration_ms >= 0


# --------------------------------------------------------------------------------------------------
# resolve_protein
# --------------------------------------------------------------------------------------------------


def test_resolve_protein_reports_the_sequence_without_sending_it(registry, ctx):
    _, payload = run(registry, ctx, "resolve_protein", {"uniprot_id": "P10636"})
    assert payload["sequence_length"] == 758
    assert len(payload["sequence_preview"]) == 60
    assert payload["sequence_preview"] == h.TAU_SEQUENCE[:60]
    assert payload["isoforms"] == ["P10636-8"]
    assert payload["signal_peptide_end"] is None


def test_resolve_protein_states_the_version_and_release(registry, ctx):
    _, payload = run(registry, ctx, "resolve_protein", {"uniprot_id": "P04062"})
    assert payload["sequence_version"] == 3
    assert payload["release"] == h.UNIPROT_RELEASE
    assert payload["signal_peptide_end"] == 39


def test_resolve_protein_is_database_tier_with_full_provenance(registry, ctx):
    _, payload = run(registry, ctx, "resolve_protein", {"uniprot_id": "P10636"})
    assert payload["evidence_tier"] == "database"
    provenance = payload["provenance"]
    assert provenance["source"] == "UniProt REST"
    assert provenance["tool_version"] == "bioagents.structure/0.1"
    # Contract 14.1 requires the sequence version and release in provenance, so a stored result records which
    # sequence the numbering was judged against.
    assert provenance["parameters"] == {
        "uniprot_id": "P10636", "sequence_version": 5, "release": h.UNIPROT_RELEASE,
    }
    assert provenance["timestamp"] == FIXED_NOW.isoformat()


# --------------------------------------------------------------------------------------------------
# check_residue_numbering: the guard, through the tool
# --------------------------------------------------------------------------------------------------


def test_the_numbering_tool_stops_the_run_on_a_mismatch(registry, ctx):
    _, payload = run(registry, ctx, "check_residue_numbering", {"uniprot_id": "P10636", "wild_type": "P", "position": 301})
    assert payload["ok"] is False
    assert payload["reason"] == "mismatch"
    assert payload["found"] == "F301"
    assert payload["may_measure"] is False
    assert payload["stop"] is True
    assert payload["message"] == STOP_MESSAGE
    assert any("P10636-8" in frame for frame in payload["candidate_frames"])


def test_the_numbering_tool_passes_on_the_isoform_the_paper_used(registry, ctx):
    """Contract 18.40 item 2: the isoform is passed as the uniprot_id itself (no separate argument)."""
    _, payload = run(
        registry, ctx,
        "check_residue_numbering",
        {"uniprot_id": "P10636-8", "wild_type": "P", "position": 301},
    )
    assert payload["ok"] is True
    assert payload["may_measure"] is True
    assert "stop" not in payload
    assert "message" not in payload
    assert payload["isoform_used"] == "P10636-8"
    assert payload["sequence_length"] == 441


@pytest.mark.parametrize(
    "args, reason",
    [
        ({"uniprot_id": "P04062", "wild_type": "N", "position": 370}, "mismatch"),
        ({"uniprot_id": "P02649", "wild_type": "C", "position": 112}, "mismatch"),
        ({"uniprot_id": "P02649", "wild_type": "C", "position": 5000}, "out_of_range"),
    ],
)
def test_the_numbering_tool_withholds_permission_for_every_failure(registry, ctx, args, reason):
    _, payload = run(registry, ctx, "check_residue_numbering", args)
    assert (payload["reason"], payload["may_measure"], payload["stop"]) == (reason, False, True)


def test_the_legacy_gba_and_apoe_positions_are_offered_by_the_tool(registry, ctx):
    _, gba = run(registry, ctx, "check_residue_numbering", {"uniprot_id": "P04062", "wild_type": "N", "position": 370})
    assert any("position 409 is N (matches)" in frame for frame in gba["candidate_frames"])
    _, apoe = run(registry, ctx, "check_residue_numbering", {"uniprot_id": "P02649", "wild_type": "C", "position": 112})
    assert any("position 130 is C (matches)" in frame for frame in apoe["candidate_frames"])


def test_the_numbering_provenance_carries_the_sequence_version_and_release(registry, ctx):
    _, payload = run(registry, ctx, "check_residue_numbering", {"uniprot_id": "P04062", "wild_type": "N", "position": 409})
    parameters = payload["provenance"]["parameters"]
    assert parameters["sequence_version"] == 3
    assert parameters["release"] == h.UNIPROT_RELEASE
    assert parameters["uniprot_id"] == "P04062"
    assert parameters["wild_type"] == "N"
    assert parameters["position"] == 409
    assert payload["provenance"]["source"] == "UniProt REST"


def test_a_lower_case_wild_type_is_recorded_upper_case_in_provenance(registry, ctx):
    _, payload = run(registry, ctx, "check_residue_numbering", {"uniprot_id": "P04062", "wild_type": "n", "position": 409})
    assert payload["ok"] is True
    assert payload["provenance"]["parameters"]["wild_type"] == "N"


# --------------------------------------------------------------------------------------------------
# find_structures and fetch_structure: a prediction is never a fact
# --------------------------------------------------------------------------------------------------


def test_find_structures_flags_the_prediction_and_keeps_the_experimental_order(registry, ctx):
    _, payload = run(registry, ctx, "find_structures", {"uniprot_id": "P04062", "max_results": 3})
    structures = payload["structures"]
    assert [s["identifier"] for s in structures] == ["2NT0", "1OGS", AFDB_GBA_ENTRY]
    assert [s["is_prediction"] for s in structures] == [False, False, True]
    assert structures[2]["kind"] == "predicted"
    assert structures[2]["resolution_a"] is None
    assert payload["count"] == 3
    assert payload["evidence_tier"] == "database"


def test_find_structures_warns_in_words_that_a_prediction_is_not_fact(registry, ctx):
    _, payload = run(registry, ctx, "find_structures", {"uniprot_id": "P04062", "max_results": 3})
    notes = payload["notes"]
    assert "computational predictions" in notes
    assert "Never present one as established fact" in notes
    assert "report" in notes and "confidence" in notes
    assert "proves" not in notes and "validated" not in notes


def test_an_empty_structure_list_is_not_an_error(registry, ctx, api):
    api.rcsb_search = h.rcsb_search_result()
    api.afdb.clear()
    result, payload = run(registry, ctx, "find_structures", {"uniprot_id": "P02649"})
    assert result.ok is True
    assert payload["structures"] == [] and payload["count"] == 0
    assert "empty list means no structure was found" in payload["notes"]


def test_fetch_structure_downloads_the_predicted_model_and_labels_it(registry, ctx, tmp_path):
    _, payload = run(registry, ctx, "fetch_structure", {"identifier": "P04062"})
    assert payload["kind"] == "predicted"
    assert payload["identifier"] == AFDB_GBA_ENTRY
    assert payload["file_name"] == "AF-P04062-F1_v6.cif"
    assert payload["version"] == "6"
    assert payload["bytes"] > 0
    assert payload["provenance"]["source"] == "AlphaFold DB"
    assert "computational predictions" in payload["notes"]
    assert (tmp_path / "files" / "AF-P04062-F1_v6.cif").exists()


def test_fetch_structure_does_not_call_an_experimental_entry_a_prediction(registry, ctx):
    _, payload = run(registry, ctx, "fetch_structure", {"identifier": "1OGS"})
    assert payload["kind"] == "experimental"
    assert payload["provenance"]["source"] == "RCSB PDB file service"
    assert "computational predictions" not in payload["notes"]
    assert payload["notes"].startswith("The file is on the server")


def test_fetch_structure_reports_a_missing_model_instead_of_inventing_a_url(registry, ctx, api):
    api.afdb.clear()
    result, content = run(registry, ctx, "fetch_structure", {"identifier": "P02649"})
    assert result.ok is False and result.error_kind == "exception"
    assert "no model for that identifier" in content
    assert not any("/files/" in url for url in api.urls)


def test_the_model_cannot_choose_where_a_file_is_written(registry, ctx, tmp_path):
    """`fetch_structure` takes no path argument: the destination is fixed by the server."""
    spec = next(s for s in registry.specs() if s.name == "fetch_structure")
    assert set(spec.input_schema["properties"]) == {"identifier"}
    _, payload = run(registry, ctx, "fetch_structure", {"identifier": "1OGS"})
    assert Path(payload["path"]).parent == (tmp_path / "files").resolve()


# --------------------------------------------------------------------------------------------------
# map_residue through the tool: cross-check against UniProt, warnings, provenance
# --------------------------------------------------------------------------------------------------


def test_map_residue_cross_checks_the_structure_residue_against_uniprot(registry, ctx):
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409})
    assert payload["uniprot_residue"] == "N"
    assert payload["count"] == 1
    mapping = payload["mappings"][0]
    assert mapping["chain"] == "A"
    assert mapping["author_residue_number"] == 370
    assert mapping["residue_one_letter"] == "N"
    assert mapping["matches_uniprot"] is True
    assert mapping["observed"] is True
    assert payload["warnings"] == []


def test_map_residue_provenance_carries_the_sequence_version_and_release(registry, ctx):
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409})
    parameters = payload["provenance"]["parameters"]
    assert parameters["sequence_version"] == 3
    assert parameters["release"] == h.UNIPROT_RELEASE
    assert "SIFTS" in payload["provenance"]["source"]
    assert "never from arithmetic" in payload["notes"]


def test_no_mapping_is_a_warning_not_a_measurement(registry, ctx):
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "2nt0", "uniprot_id": "P04062", "uniprot_position": 409})
    assert payload["mappings"] == []
    assert any("nothing may be measured" in warning for warning in payload["warnings"])


def test_a_different_residue_in_the_structure_is_warned_about(registry, ctx, api):
    api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, "SER", 1.0)])
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409})
    assert payload["mappings"][0]["matches_uniprot"] is False
    assert any("engineered" in warning for warning in payload["warnings"])
    assert any("Do not measure" in warning for warning in payload["warnings"])


def test_an_unconfirmed_residue_identity_is_warned_about(registry, ctx, api):
    api.pdbe_residues.clear()  # the residue listing call 404s
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409})
    assert payload["mappings"][0]["matches_uniprot"] is None
    assert any("unconfirmed" in warning for warning in payload["warnings"])
    assert any("inconclusive" in warning for warning in payload["warnings"])


def test_an_unobserved_residue_is_warned_about(registry, ctx, api):
    api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, "ASN", 0.0)])
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 409})
    assert any("not observed" in warning for warning in payload["warnings"])


def test_a_position_past_the_end_of_the_sequence_has_no_uniprot_residue(registry, ctx, api):
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", "P04062", [])
    _, payload = run(registry, ctx, "map_residue", {"pdb_id": "1ogs", "uniprot_id": "P04062", "uniprot_position": 99_999})
    assert payload["uniprot_residue"] is None
    assert payload["mappings"] == []


# --------------------------------------------------------------------------------------------------
# Output budget: the longest human protein must still fit (registry cuts at 20,000 characters)
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def titin_api() -> Api:
    """Titin-sized protein (34,350 aa) with many isoforms and very long titles."""
    api = Api().seed_proteins()
    api.uniprot_json["Q8WZ42"] = h.uniprot_entry(
        h.sequence(34_350, {26_000: "W"}),
        version=4,
        signal_peptide=None,
        isoforms=[f"Q8WZ42-{n}" for n in range(1, 80)],
    )
    api.rcsb_search = h.rcsb_search_result(*[f"{n}TTN" for n in range(1, 10)])
    for n in range(1, 10):
        api.rcsb_entries[f"{n}ttn"] = h.rcsb_entry("Titin " + "very long title " * 60, resolution=1.0 + n / 10)
        api.pdbe_mappings[f"{n}ttn"] = h.pdbe_mappings(
            f"{n}ttn", "Q8WZ42", [h.sifts_segment(chain, unp_start=1, unp_end=34_350) for chain in "ABCDEFGHIJ"]
        )
    api.afdb["Q8WZ42"] = [
        h.afdb_item(
            "AF-Q8WZ42-F1",
            cif_url="https://alphafold.ebi.ac.uk/files/AF-Q8WZ42-F1-model_v4.cif",
            description="titin " + "long description " * 40,
        )
    ]
    return api


@pytest.fixture
def titin_registry(make_http, titin_api, tmp_path) -> ToolRegistry:
    http, _ = make_http(titin_api)
    reg = ToolRegistry()
    for tool in make_structure_tools(http, tmp_path / "files", now=lambda: FIXED_NOW):
        reg.register(tool)
    return reg


def assert_within_budget(result) -> None:
    assert result.ok is True, result.content
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content


def test_resolve_protein_on_a_34000_residue_protein_stays_inside_the_budget(titin_registry, ctx):
    result = titin_registry.execute("resolve_protein", {"uniprot_id": "Q8WZ42"}, ctx)
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["sequence_length"] == 34_350
    assert len(payload["sequence_preview"]) == 60
    assert len(payload["isoforms"]) == 50, "the isoform list is capped"
    assert h.sequence(34_350)[:200] not in result.content, "the full sequence never reaches the model"


def test_the_numbering_check_on_a_34000_residue_protein_stays_inside_the_budget(titin_registry, ctx):
    result = titin_registry.execute(
        "check_residue_numbering", {"uniprot_id": "Q8WZ42", "wild_type": "P", "position": 26_000}, ctx
    )
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["found"] == "W26000"
    assert payload["sequence_length"] == 34_350
    assert payload["may_measure"] is False


def test_find_structures_with_long_titles_stays_inside_the_budget(titin_registry, ctx):
    result = titin_registry.execute("find_structures", {"uniprot_id": "Q8WZ42", "max_results": 10}, ctx)
    assert_within_budget(result)
    payload = content_of(result)
    assert len(payload["structures"]) == 10
    assert all(len(s["title"]) <= 300 for s in payload["structures"])
    assert payload["structures"][0]["title"].endswith("...")


def test_map_residue_with_many_chains_stays_inside_the_budget(titin_registry, ctx):
    result = titin_registry.execute(
        "map_residue", {"pdb_id": "1ttn", "uniprot_id": "Q8WZ42", "uniprot_position": 26_000}, ctx
    )
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["count"] == 10
    assert payload["uniprot_residue"] == "W"


# --------------------------------------------------------------------------------------------------
# Timeouts are set on every tool (rule 3)
# --------------------------------------------------------------------------------------------------


def test_every_tool_has_a_finite_timeout(http, tmp_path):
    for tool in make_structure_tools(http, tmp_path / "files"):
        assert tool.timeout_s > 0
        assert tool.timeout_s <= 300, tool.name


def test_the_default_timestamp_is_real_utc(http, tmp_path, ctx):
    reg = ToolRegistry()
    for tool in make_structure_tools(http, tmp_path / "files"):
        reg.register(tool)
    payload = content_of(reg.execute("resolve_protein", {"uniprot_id": "P10636"}, ctx))
    stamped = datetime.fromisoformat(payload["provenance"]["timestamp"])
    assert stamped.tzinfo is not None
    assert abs((datetime.now(UTC) - stamped).total_seconds()) < 60
