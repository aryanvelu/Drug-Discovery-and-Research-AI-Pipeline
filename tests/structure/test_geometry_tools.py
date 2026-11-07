"""Agent 6's four geometry tools (contract 14.2) as the model sees them.

Attacked here: rule 4 (every argument validated before the tool body runs, including a contact relation
that carries a distance), the impossibility of handing the tool a path, the output budget when a structure
has 40 models and 10 chain copies, the evidence tiers, provenance on every result, and rule 6 (each step
logged with its tool, inputs, duration and output).
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest

from bioagents.steplog import MemorySink, StepLogger
from bioagents.structure.geometry import GEMMI_VERSION, ConfidenceThresholds
from bioagents.structure.tools import MAX_OUTPUT_CHARS, make_geometry_tools
from bioagents.structure.verdict import OVERCLAIM_RE
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER

from . import coords as c
from . import helpers as h
from .conftest import (
    AFDB_CHAIN_A,
    AFDB_GBA_PDB_URL,
    RCSB_1OGS_FILE_URL,
    content_of,
)

FIXED_NOW = datetime(2026, 11, 3, 9, 15, 0, tzinfo=UTC)
TOOL_NAMES = ["evaluate_claim", "get_confidence", "interface_contacts", "measure_geometry"]
GBA = h.GBA_ID

# Contract 18.40 item 2: a residue is one string ("N409", or "N409:A" for chain A only) and the
# structure's kind is read from the identifier (a UniProt accession here, so an AlphaFold DB model).
MEASURE_ARGS = {
    "identifier": GBA,
    "uniprot_id": GBA,
    "residue_a": "N409",
    "residue_b": "F370",
}
CLAIM_ARGS = {
    **MEASURE_ARGS,
    "claim_statement": "N409 lies within 8 A of F370.",
    "relation": "less_than",
    "claimed_distance_a": 8.0,
}


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="geometry-test-run")


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def registry(geo_http, tmp_path, sink) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in make_geometry_tools(
        geo_http, tmp_path / "files", now=lambda: FIXED_NOW,
        step_logger=StepLogger("geometry-test-run", [sink]),
    ):
        reg.register(tool)
    return reg


def run(registry: ToolRegistry, ctx: ToolContext, name: str, args):
    """Execute a tool and return (result, parsed content or the error text)."""
    result = registry.execute(name, args, ctx)
    return result, (content_of(result) if result.ok else result.content)


def property_names(schema) -> set[str]:
    """Every property name anywhere in a JSON schema."""
    names: set[str] = set()
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                names.update(value)
            names |= property_names(value)
    elif isinstance(schema, list):
        for item in schema:
            names |= property_names(item)
    return names


# --------------------------------------------------------------------------------------------------
# The advertised surface
# --------------------------------------------------------------------------------------------------


def test_exactly_four_geometry_tools_are_advertised(registry):
    assert sorted(spec.name for spec in registry.specs()) == TOOL_NAMES


def test_no_geometry_tool_offers_a_prediction_run_or_a_mutation_verdict(registry):
    names = {spec.name for spec in registry.specs()}
    assert "submit_prediction" not in names
    assert "predict_mutation_effect" not in names
    assert not any(word in name for name in names for word in ("predict", "submit", "mutation"))


def test_every_geometry_schema_is_strict_and_closed(registry):
    for spec in registry.specs():
        assert spec.strict is True
        assert spec.input_schema["type"] == "object"
        assert spec.input_schema["additionalProperties"] is False, spec.name


@pytest.mark.parametrize("forbidden", ["path", "file", "file_name", "filename", "url", "dir",
                                       "dest_dir", "directory", "coordinates", "pdb_file"])
def test_no_geometry_tool_lets_the_model_name_a_file(registry, forbidden):
    """Contract 14.2: coordinates come only from the file fetch_structure wrote."""
    for spec in registry.specs():
        assert forbidden not in property_names(spec.input_schema), spec.name


def test_the_verdict_tool_tells_the_model_that_code_decides_and_to_claim_nothing_stronger(registry):
    """Rewritten for 18.40 item 2 / 18.39: the old sentence ("Never report the result as proof or
    validation.") contained a word agent 6's own guard bans, so the description now says the same thing
    without it -- and must pass that guard."""
    from bioagents.agents.structure_validator import banned_wording

    description = next(s.description for s in registry.specs() if s.name == "evaluate_claim")
    assert "code decides" in description
    assert "'consistent_with', 'inconsistent_with' or 'inconclusive'" in description
    assert "Report the verdict word unchanged and claim nothing stronger than it." in description
    assert banned_wording(description) is None, banned_wording(description)


def test_no_tool_description_claims_a_structure_can_prove_anything(registry):
    """A banned word may appear in a tool description only inside a prohibition."""
    for spec in registry.specs():
        for sentence in spec.description.split("."):
            if OVERCLAIM_RE.search(sentence):
                assert "never" in sentence.lower(), (spec.name, sentence)


def test_every_geometry_tool_has_a_finite_timeout(geo_http, tmp_path):
    for tool in make_geometry_tools(geo_http, tmp_path / "files"):
        assert 0 < tool.timeout_s <= 300, tool.name


def test_the_descriptions_explain_what_counts_as_evidence(registry):
    by_name = {spec.name: spec.description for spec in registry.specs()}
    assert "counts=false" in by_name["measure_geometry"]
    assert "range is reported" in by_name["measure_geometry"]
    assert "numbering guard runs first" in by_name["measure_geometry"]
    assert "independent literature support" in by_name["interface_contacts"]
    assert "B-factors are NOT" in by_name["get_confidence"]


# --------------------------------------------------------------------------------------------------
# Rule 4: validated before the tool body runs (so a bad argument makes no request at all)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, args",
    [
        # --- wrong type -------------------------------------------------------------------------
        ("measure_geometry", {**MEASURE_ARGS, "identifier": 1636}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": 409}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": None}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": ["N", 409]}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_b": {"wild_type": "F", "position": 370}}),
        ("measure_geometry", {**MEASURE_ARGS, "distance_type": True}),
        ("interface_contacts", {"identifier": GBA, "chain_a": "A", "chain_b": "B", "cutoff_a": "5"}),
        ("get_confidence", {"identifier": GBA, "chain": ["A"]}),
        ("evaluate_claim", {**CLAIM_ARGS, "claimed_distance_a": "8"}),
        ("evaluate_claim", {**CLAIM_ARGS, "compares_wild_type_and_mutant": "yes"}),
        ("evaluate_claim", {**CLAIM_ARGS, "independent_support": "PMID:12345678"}),
        ("evaluate_claim", {**CLAIM_ARGS, "independent_support": [12345678]}),
        # --- out of range -----------------------------------------------------------------------
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": "N0"}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": "N-409"}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_b": "F100000"}),
        ("measure_geometry", {**MEASURE_ARGS, "identifier": "1OG"}),
        ("measure_geometry", {**MEASURE_ARGS, "identifier": "A" * 41}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": "N409:" + "A" * 9}),
        ("interface_contacts", {"identifier": GBA, "chain_a": "A", "chain_b": "B", "cutoff_a": 0.5}),
        ("interface_contacts", {"identifier": GBA, "chain_a": "A", "chain_b": "B", "cutoff_a": 20.1}),
        ("evaluate_claim", {**CLAIM_ARGS, "claimed_distance_a": 0.0}),
        ("evaluate_claim", {**CLAIM_ARGS, "claimed_distance_a": -8.0}),
        ("evaluate_claim", {**CLAIM_ARGS, "claimed_distance_a": 1000.1}),
        ("evaluate_claim", {**CLAIM_ARGS, "claim_statement": ""}),
        ("evaluate_claim", {**CLAIM_ARGS, "claim_statement": "x" * 601}),
        ("evaluate_claim", {**CLAIM_ARGS, "independent_support": [f"PMID:{n}" for n in range(11)]}),
        # --- disallowed value -------------------------------------------------------------------
        ("measure_geometry", {**MEASURE_ARGS, "distance_type": "centre_of_mass"}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": "Z409"}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_b": "PRO370"}),
        ("measure_geometry", {**MEASURE_ARGS, "identifier": "../../etc/passwd"}),
        ("measure_geometry", {**MEASURE_ARGS, "identifier": "/etc/passwd"}),
        ("measure_geometry", {**MEASURE_ARGS, "identifier": "1ogs.cif;rm -rf /"}),
        ("measure_geometry", {**MEASURE_ARGS, "uniprot_id": "P04062 "}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": "N409:"}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_b": "F370:A/B"}),
        ("evaluate_claim", {**CLAIM_ARGS, "relation": "roughly"}),
        ("evaluate_claim", {**CLAIM_ARGS, "relation": "equals"}),
        # --- the relation and its number must agree ---------------------------------------------
        ("evaluate_claim", {**CLAIM_ARGS, "relation": "in_contact"}),
        ("evaluate_claim", {**CLAIM_ARGS, "relation": "not_in_contact"}),
        ("evaluate_claim", {**CLAIM_ARGS, "relation": "at_most", "claimed_distance_a": None}),
        ("evaluate_claim", {**CLAIM_ARGS, "relation": "about", "claimed_distance_a": None}),
        # --- arguments removed by 18.40 item 2: refused, never silently ignored ------------------
        ("measure_geometry", {**MEASURE_ARGS, "kind": "theoretical"}),
        ("measure_geometry", {**MEASURE_ARGS, "kind": "PREDICTED"}),
        ("measure_geometry", {**MEASURE_ARGS, "kind": "predicted"}),
        ("measure_geometry", {**MEASURE_ARGS, "wild_type_a": "N", "position_a": 409}),
        ("measure_geometry", {**MEASURE_ARGS, "chain_a": "A"}),
        ("evaluate_claim", {**CLAIM_ARGS, "tolerance_a": 0.5}),
        ("evaluate_claim", {**CLAIM_ARGS, "tolerance_a": 100.0}),
        ("evaluate_claim", {**CLAIM_ARGS, "tolerance_a": None}),
        ("interface_contacts", {"kind": "experimental", "identifier": "1OGS", "chain_a": "A",
                                "chain_b": "B"}),
        ("get_confidence", {"kind": "predicted", "identifier": GBA}),
        # --- extra or missing fields ------------------------------------------------------------
        ("measure_geometry", {**MEASURE_ARGS, "path": "/etc/passwd"}),
        ("measure_geometry", {**MEASURE_ARGS, "file_name": "AF-P04062-F1_v6.pdb"}),
        ("measure_geometry", {**MEASURE_ARGS, "thresholds": {"min_plddt": 0}}),
        ("measure_geometry", {k: v for k, v in MEASURE_ARGS.items() if k != "residue_b"}),
        ("measure_geometry", {k: v for k, v in MEASURE_ARGS.items() if k != "identifier"}),
        ("interface_contacts", {"identifier": GBA, "chain_a": "A"}),
        ("get_confidence", {}),
        ("evaluate_claim", {k: v for k, v in CLAIM_ARGS.items() if k != "relation"}),
        # --- not an object at all ---------------------------------------------------------------
        ("measure_geometry", "P04062"),
        ("measure_geometry", None),
        ("measure_geometry", ["P04062"]),
        ("evaluate_claim", 8.0),
    ],
)
def test_a_bad_argument_is_rejected_before_anything_is_fetched(registry, ctx, geo_api, name, args):
    result = registry.execute(name, args, ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", result.content
    assert geo_api.requests == [], "the tool body ran despite invalid arguments"
    assert "Traceback" not in result.content


def test_a_contact_relation_carrying_a_distance_says_which_field_is_wrong(registry, ctx):
    result = registry.execute(
        "evaluate_claim", {**CLAIM_ARGS, "relation": "in_contact"}, ctx
    )
    assert result.error_kind == "invalid_arguments"
    assert "takes no claimed_distance_a" in result.content
    assert "the contact cutoff is used" in result.content


def test_a_numeric_relation_without_its_number_says_so(registry, ctx):
    result = registry.execute(
        "evaluate_claim", {**CLAIM_ARGS, "relation": "greater_than", "claimed_distance_a": None}, ctx
    )
    assert result.error_kind == "invalid_arguments"
    assert "needs claimed_distance_a" in result.content


def test_a_contact_claim_without_a_distance_is_accepted(registry, ctx, geo_api):
    geo_api.files[AFDB_GBA_PDB_URL] = c.pdb_text([{"A": AFDB_CHAIN_A}]).encode("utf-8")
    args = {k: v for k, v in CLAIM_ARGS.items() if k != "claimed_distance_a"}
    result, payload = run(registry, ctx, "evaluate_claim", {**args, "relation": "in_contact"})
    assert result.ok is True, result.content
    assert payload["verdict"] == "consistent_with"  # 5 A is inside the 5 A cutoff
    assert "within 5 A" in payload["claim_as_tested"]


def test_an_unknown_geometry_tool_is_reported_not_raised(registry, ctx, geo_api):
    result = registry.execute("submit_prediction", {"identifier": GBA}, ctx)
    assert (result.ok, result.error_kind) == (False, "unknown_tool")
    assert geo_api.requests == []


# --------------------------------------------------------------------------------------------------
# measure_geometry through the registry
# --------------------------------------------------------------------------------------------------


def test_measure_geometry_returns_the_distance_with_its_confidence_and_provenance(registry, ctx):
    result, payload = run(registry, ctx, "measure_geometry", MEASURE_ARGS)
    assert result.ok is True, result.content
    assert payload["status"] == "ok"
    assert payload["usable_measurements"] == 1
    measurement = payload["measurements"][0]
    assert measurement["distance_a"] == 5.0
    assert measurement["confidence_metric"] == "plddt"
    assert (measurement["confidence_a"], measurement["confidence_b"]) == (95.0, 92.0)
    assert measurement["counts"] is True
    assert payload["evidence_tier"] == "computational_prediction"
    assert payload["structure_identity_tier"] == "database"
    provenance = payload["provenance"]
    assert set(provenance) == {"source", "tool_version", "parameters", "timestamp"}
    assert provenance["timestamp"] == FIXED_NOW.isoformat()
    assert provenance["parameters"]["reader"] == f"gemmi {GEMMI_VERSION}"
    assert provenance["parameters"]["residue_a"] == "N409"
    assert provenance["parameters"]["thresholds"]["min_plddt"] == 70.0
    assert "gemmi" in provenance["source"] and "fetch_structure" in provenance["source"]


def test_measure_geometry_puts_the_status_before_the_long_body(registry, ctx):
    result, payload = run(registry, ctx, "measure_geometry", MEASURE_ARGS)
    text = result.content
    assert text.index('"status"') < text.index('"measurements"')
    assert text.index('"forces_inconclusive"') < text.index('"measurements"')
    assert "note" in payload and "provenance" in payload


def test_measure_geometry_tells_the_model_what_counts_false_means(registry, ctx):
    _result, payload = run(registry, ctx, "measure_geometry", MEASURE_ARGS)
    assert "not evidence in either direction" in payload["note"]
    assert "range is reported" in payload["note"]


def test_measure_geometry_stops_on_a_numbering_mismatch_without_a_measurement(registry, ctx, geo_api):
    _result, payload = run(
        registry, ctx, "measure_geometry",
        {**MEASURE_ARGS, "residue_a": "N370", "residue_b": "W100"},
    )
    assert payload["status"] == "numbering_failed"
    assert payload["stop"] is True
    assert payload["forces_inconclusive"] is True
    assert payload["measurements"] == []
    assert not any("/files/" in url for url in geo_api.urls), "a file was fetched before the guard passed"


def test_measure_geometry_never_shows_the_model_a_server_path(registry, ctx, tmp_path):
    result, payload = run(registry, ctx, "measure_geometry", MEASURE_ARGS)
    assert "path" not in payload
    assert str(tmp_path) not in result.content


def test_measure_geometry_on_an_experimental_entry_keeps_the_database_identity(registry, ctx):
    _result, payload = run(registry, ctx, "measure_geometry", {**MEASURE_ARGS, "identifier": "1OGS"})
    assert payload["status"] == "ok"
    assert payload["kind"] == "experimental"  # read from the PDB id, never supplied
    assert payload["confidence"]["metric"] == "b_factor"
    assert payload["confidence"]["resolution_a"] == 2.0
    assert payload["confidence"]["method"] == "X-RAY DIFFRACTION"
    assert payload["structure_identity_tier"] == "database"
    assert payload["evidence_tier"] == "computational_prediction"
    assert any("NOT" in note and "pLDDT" in note for note in payload["confidence"]["notes"])


def test_a_junk_pdb_file_yields_no_measurement_at_all(registry, ctx, geo_api):
    """gemmi's PDB reader skips lines it does not know, so a junk file parses to no residues: the
    result must then be "that residue is not in this structure", never a distance."""
    geo_api.files[AFDB_GBA_PDB_URL] = b"this is not a coordinate file\n"
    result, payload = run(registry, ctx, "measure_geometry", MEASURE_ARGS)
    assert result.ok is True, result.content
    assert payload["status"] == "residue_not_in_structure"
    assert payload["forces_inconclusive"] is True
    assert payload["measurements"] == []
    assert payload["distance_range"] is None


def test_an_unparsable_mmcif_file_is_an_error_not_a_measurement(registry, ctx, geo_api):
    geo_api.files[RCSB_1OGS_FILE_URL] = b"this is not a coordinate file\n"
    result, content = run(registry, ctx, "measure_geometry", {**MEASURE_ARGS, "identifier": "1OGS"})
    assert result.ok is False
    assert result.error_kind == "exception"
    assert "Traceback" not in content
    assert "could not read coordinates" in content or "holds no model" in content


def test_a_structure_that_does_not_exist_is_an_error_not_an_invented_url(registry, ctx, geo_api):
    geo_api.afdb.clear()
    result, content = run(registry, ctx, "measure_geometry", MEASURE_ARGS)
    assert result.ok is False
    assert "no model for that identifier" in content
    assert not any("/files/" in url for url in geo_api.urls)


# --------------------------------------------------------------------------------------------------
# evaluate_claim through the registry
# --------------------------------------------------------------------------------------------------


def test_evaluate_claim_returns_a_code_decided_verdict_first(registry, ctx):
    result, payload = run(registry, ctx, "evaluate_claim", CLAIM_ARGS)
    assert result.ok is True, result.content
    assert payload["verdict"] == "consistent_with"
    assert payload["confidence"] == "high"
    assert result.content.index('"verdict"') < result.content.index('"measurements"')
    assert payload["measurements_counted"] == 1
    assert payload["geometry_status"] == "ok"
    assert payload["evidence_tier"] == "computational_prediction"
    assert "decided by code from the measurements, not by you" in payload["note"]


def test_evaluate_claim_records_the_claim_it_tested_in_provenance(registry, ctx):
    _result, payload = run(registry, ctx, "evaluate_claim", CLAIM_ARGS)
    parameters = payload["provenance"]["parameters"]
    assert parameters["relation"] == "less_than"
    assert parameters["claimed_distance_a"] == 8.0
    assert parameters["tolerance_a"] == 0.5
    assert parameters["residue_a"] == "N409"
    assert parameters["residue_b"] == "F370"
    assert payload["claim_as_tested"] == "the distance is less than 8 A"


@pytest.mark.parametrize(
    "overrides, verdict",
    [
        ({"claimed_distance_a": 8.0}, "consistent_with"),
        ({"claimed_distance_a": 3.0}, "inconsistent_with"),
        ({"relation": "about", "claimed_distance_a": 5.0}, "consistent_with"),
        ({"relation": "greater_than", "claimed_distance_a": 4.0}, "consistent_with"),
        ({"compares_wild_type_and_mutant": True}, "inconclusive"),
    ],
)
def test_the_verdict_is_only_ever_one_of_the_three_words(registry, ctx, overrides, verdict):
    _result, payload = run(registry, ctx, "evaluate_claim", {**CLAIM_ARGS, **overrides})
    assert payload["verdict"] == verdict
    assert payload["verdict"] in ("consistent_with", "inconsistent_with", "inconclusive")


def test_a_wild_type_versus_mutant_claim_is_refused_in_words(registry, ctx):
    _result, payload = run(
        registry, ctx, "evaluate_claim", {**CLAIM_ARGS, "compares_wild_type_and_mutant": True}
    )
    assert payload["verdict"] == "inconclusive"
    assert any("never evidence" in reason for reason in payload["reasons"])


def test_nothing_in_a_verdict_result_overclaims(registry, ctx):
    """The paper may say "proves"; agent 6's own fields may not."""
    statement = "This structure proves the contact and is validated by our docking."
    _result, payload = run(registry, ctx, "evaluate_claim", {**CLAIM_ARGS, "claim_statement": statement})
    own_text = " ".join([
        payload["wording"], payload["claim_as_tested"], *payload["reasons"], *payload["warnings"],
    ])
    assert OVERCLAIM_RE.search(own_text) is None
    assert payload["claim"]["statement"] == statement, "the paper's wording is quoted, not rewritten"
    # The only banned words in the result's own prose are the instruction not to use them.
    assert "Never restate it as proof or validation." in payload["note"]
    for sentence in payload["note"].split("."):
        if OVERCLAIM_RE.search(sentence):
            assert "never" in sentence.lower(), sentence


@pytest.mark.parametrize(
    "name, args",
    [
        ("measure_geometry", MEASURE_ARGS),
        ("measure_geometry", {**MEASURE_ARGS, "identifier": "1OGS"}),
        ("measure_geometry", {**MEASURE_ARGS, "residue_a": "N370", "residue_b": "W100"}),
        ("evaluate_claim", CLAIM_ARGS),
        ("evaluate_claim", {**CLAIM_ARGS, "claimed_distance_a": 3.0}),
        ("evaluate_claim", {**CLAIM_ARGS, "compares_wild_type_and_mutant": True}),
        ("evaluate_claim", {**CLAIM_ARGS, "identifier": "1OGS"}),
        ("interface_contacts", {"identifier": "1OGS", "chain_a": "A", "chain_b": "B"}),
        ("get_confidence", {"identifier": GBA}),
        ("get_confidence", {"identifier": "1OGS"}),
    ],
)
def test_no_result_of_any_geometry_tool_claims_proof(registry, ctx, name, args):
    """One sweep over every tool: the only banned words in any result are the standing prohibition."""
    result = registry.execute(name, args, ctx)
    assert result.ok is True, result.content
    text = result.content.replace("Never restate it as proof or validation.", "")
    match = OVERCLAIM_RE.search(text)
    assert match is None, (name, text[max(0, match.start() - 80):match.end() + 80] if match else "")


def test_a_failed_numbering_check_reaches_the_model_as_inconclusive(registry, ctx):
    _result, payload = run(
        registry, ctx, "evaluate_claim",
        {**CLAIM_ARGS, "residue_a": "N370", "residue_b": "W100"},
    )
    assert payload["verdict"] == "inconclusive"
    assert payload["geometry_status"] == "numbering_failed"
    assert any("do not measure anything" in reason.lower() for reason in payload["reasons"])


def test_a_cross_chain_predicted_claim_is_inconclusive_even_with_support(registry, ctx, geo_api):
    geo_api.files[AFDB_GBA_PDB_URL] = c.pdb_text(
        [{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=4.0)}]
    ).encode("utf-8")
    _result, payload = run(
        registry, ctx, "evaluate_claim",
        {**CLAIM_ARGS, "residue_a": "N409:A", "residue_b": "F370:B",
         "independent_support": ["PMID:12345678"]},
    )
    assert payload["verdict"] == "inconclusive"
    assert any("PAE" in reason and "ipTM" in reason for reason in payload["reasons"])


# --------------------------------------------------------------------------------------------------
# interface_contacts and get_confidence through the registry
# --------------------------------------------------------------------------------------------------


def test_interface_contacts_marks_a_predicted_interface_unusable(registry, ctx, geo_api):
    geo_api.files[AFDB_GBA_PDB_URL] = c.pdb_text(
        [{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=4.0)}]
    ).encode("utf-8")
    result, payload = run(
        registry, ctx, "interface_contacts",
        {"identifier": GBA, "chain_a": "A", "chain_b": "B"},
    )
    assert result.ok is True, result.content
    assert payload["status"] == "ok"
    assert payload["usable"] is False
    assert payload["requires_independent_literature_support"] is True
    assert payload["evidence_tier"] == "computational_prediction"
    assert payload["contacts"]
    for contact in payload["contacts"]:
        assert contact["confidence_a"] is not None and contact["confidence_b"] is not None
    assert result.content.index('"status"') < result.content.index('"contacts"')
    assert payload["provenance"]["parameters"]["cutoff_a"] == 5.0


def test_interface_contacts_refuses_one_chain_against_itself(registry, ctx):
    _result, payload = run(
        registry, ctx, "interface_contacts",
        {"identifier": "1OGS", "chain_a": "A", "chain_b": "A"},
    )
    assert payload["status"] == "chain_not_found"
    assert any("different chains" in reason for reason in payload["reasons"])


def test_get_confidence_reports_plddt_for_a_prediction(registry, ctx):
    result, payload = run(registry, ctx, "get_confidence", {"identifier": GBA})
    assert result.ok is True, result.content
    assert payload["metric"] == "plddt"
    assert payload["chains"][0]["fraction_below_very_low"] == 0.25
    assert payload["thresholds"]["min_plddt"] == 70.0
    assert any("PAE and ipTM" in reason for reason in payload["reasons"])
    assert payload["evidence_tier"] == "computational_prediction"


def test_get_confidence_refuses_to_call_a_b_factor_a_plddt(registry, ctx):
    _result, payload = run(registry, ctx, "get_confidence", {"identifier": "1OGS"})
    assert payload["metric"] == "b_factor"
    assert payload["chains"][0]["fraction_at_or_above_min"] is None
    assert any("NOT" in reason and "pLDDT" in reason for reason in payload["reasons"])


# --------------------------------------------------------------------------------------------------
# Rule 6: every step logged, with duration
# --------------------------------------------------------------------------------------------------


def test_each_geometry_step_is_logged_with_its_tool_inputs_and_output(registry, ctx, sink):
    registry.execute("measure_geometry", MEASURE_ARGS, ctx)
    names = [record.name for record in sink.records]
    assert names == ["check_residue_numbering", "measure_distances"]
    for record in sink.records:
        assert record.kind in ("guard", "tool")
        assert record.inputs
        assert record.output is not None
        assert record.duration_ms >= 0
        assert record.started_at.tzinfo is not None


def test_the_registry_records_the_duration_of_every_geometry_call(registry, ctx, caplog):
    caplog.set_level(logging.INFO, logger="bioagents.tools.registry")
    good = registry.execute("measure_geometry", MEASURE_ARGS, ctx)
    bad = registry.execute("measure_geometry", {"identifier": GBA}, ctx)
    assert good.duration_ms >= 0 and bad.duration_ms >= 0
    assert "tool=measure_geometry ok=True error_kind=None duration_ms=" in caplog.text
    assert "tool=measure_geometry ok=False error_kind=invalid_arguments duration_ms=" in caplog.text


def test_the_verdict_run_logs_the_guard_and_the_measurement(registry, ctx, sink):
    registry.execute("evaluate_claim", CLAIM_ARGS, ctx)
    assert [record.name for record in sink.records] == ["check_residue_numbering", "measure_distances"]
    guard = sink.records[0]
    assert guard.output == {"ok": True, "failures": []}
    assert guard.inputs["residues"] == ["N409", "F370"]


# --------------------------------------------------------------------------------------------------
# The output budget: 40 models and 10 chain copies must not push out the verdict or the provenance
# --------------------------------------------------------------------------------------------------

CHAINS = "ABCDEFGHIJ"


def big_models(models: int = 40, chains: str = CHAINS):
    """A structure with `models` models and one copy of the pair in each of `chains` chains."""
    return [
        {
            chain: [
                c.aa("N", 409, x=float(index), b=95.0),
                c.aa("F", 370, x=float(index) + 5.0 + offset / 10, b=92.0),
            ]
            for offset, chain in enumerate(chains)
        }
        for index in range(models)
    ]


@pytest.fixture
def crowded(geo_api):
    geo_api.files[AFDB_GBA_PDB_URL] = c.pdb_text(big_models()).encode("utf-8")
    return geo_api


def assert_within_budget(result) -> None:
    assert result.ok is True, result.content
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert len(result.content) <= MAX_OUTPUT_CHARS + 1_000
    assert TRUNCATION_MARKER not in result.content, "the registry had to cut the JSON"


def test_a_crowded_measurement_keeps_its_status_and_provenance(registry, ctx, crowded):
    result = registry.execute("measure_geometry", MEASURE_ARGS, ctx)
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["status"] == "ok"
    assert payload["usable_measurements"] == 400, "every copy in every model was measured"
    assert len(payload["models_measured"]) == 40
    assert payload["measurements_truncated"] is True
    assert len(payload["measurements"]) <= 60
    assert payload["provenance"]["timestamp"] == FIXED_NOW.isoformat()
    assert payload["distance_range"]["n"] == 400
    assert payload["distance_range"]["min_a"] != payload["distance_range"]["max_a"]
    text = result.content
    assert text.index('"status"') < text.index('"measurements"')


def test_a_crowded_verdict_keeps_the_verdict_in_front_and_the_provenance_intact(registry, ctx, crowded):
    result = registry.execute("evaluate_claim", CLAIM_ARGS, ctx)
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["verdict"] in ("consistent_with", "inconsistent_with", "inconclusive")
    assert payload["measurements_total"] == 400
    assert payload["measurements_truncated"] is True
    assert payload["provenance"]["parameters"]["identifier"] == "P04062"
    text = result.content
    assert text.index('"verdict"') < text.index('"measurements"')
    assert text.index('"wording"') < text.index('"measurements"')
    assert text.index('"provenance"') < text.index('"measurements"')


def test_a_crowded_interface_keeps_its_status_and_provenance(registry, ctx, geo_api):
    wide_a = [c.aa("A", number, x=0.0, y=float(number), b=90.0) for number in range(1, 61)]
    wide_b = [c.aa("A", number, x=3.0, y=float(number), b=90.0) for number in range(1, 61)]
    geo_api.files[AFDB_GBA_PDB_URL] = c.pdb_text([{"A": wide_a, "B": wide_b}]).encode("utf-8")
    result = registry.execute(
        "interface_contacts",
        {"identifier": GBA, "chain_a": "A", "chain_b": "B", "cutoff_a": 20.0},
        ctx,
    )
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["status"] == "ok"
    assert payload["contact_count_max"] > len(payload["contacts"])
    assert payload["contacts_truncated"] is True
    assert payload["provenance"]["parameters"]["chain_a"] == "A"
    assert result.content.index('"status"') < result.content.index('"contacts"')


def test_a_crowded_confidence_report_keeps_its_status_and_provenance(registry, ctx, geo_api):
    many_chains = {
        chain: [c.aa("A", number, x=float(number), b=90.0) for number in range(1, 40)]
        for chain in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    }
    geo_api.files[AFDB_GBA_PDB_URL] = c.pdb_text([many_chains]).encode("utf-8")
    result = registry.execute("get_confidence", {"identifier": GBA}, ctx)
    assert_within_budget(result)
    payload = content_of(result)
    assert payload["status"] == "ok"
    assert payload["metric"] == "plddt"
    assert payload["provenance"]["parameters"]["kind"] == "predicted"
    assert result.content.index('"status"') < result.content.index('"chains"')


def test_the_thresholds_the_owner_configures_are_the_ones_applied(geo_http, geo_api, tmp_path, ctx):
    """Thresholds are configuration, not something the model may pass per call."""
    strict = ConfidenceThresholds(min_plddt=95.0, high_plddt=99.0)
    reg = ToolRegistry()
    for tool in make_geometry_tools(
        geo_http, tmp_path / "files", thresholds=strict, now=lambda: FIXED_NOW
    ):
        reg.register(tool)
    payload = content_of(reg.execute("measure_geometry", MEASURE_ARGS, ctx))
    assert payload["measurements"][0]["counts"] is False, "pLDDT 92 is below the configured 95"
    assert payload["usable_measurements"] == 0
    assert payload["provenance"]["parameters"]["thresholds"]["min_plddt"] == 95.0
