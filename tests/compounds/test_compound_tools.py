"""The three model-callable compound tools of piece 6.1 (contract 16.0, 16.1, 16.10; rules 3, 4, 6).

What is attacked here:

* every argument the model passes is validated BEFORE the tool body runs, and no HTTP request is made;
* a censored row survives into the output as a limit, is counted, and never reaches a median;
* an all-censored target reports a gap in the data, not an absence of activity and not a median;
* a non-human target gets `median_pchembl = None`, and the wording never turns None into "no activity";
* "not found in this source" is never inactivity, and a failed read is a failure, never an absence;
* the output budget trims only the echoed sample of rows and flags what it dropped; the status, the
  exclusions, the summary, the licence and the provenance always survive;
* every result carries the tier, the licence, `commercial_use_ok` and ChEMBL's share-alike note;
* every internal step is logged against the run's own id.
"""
from __future__ import annotations

from typing import Any

import httpx
import pytest

from bioagents.compounds.chembl import chembl_release, compounds_http_client
from bioagents.compounds.models import (
    DATABASE_TIER,
    NOT_FOUND_NOTE,
    SHARE_ALIKE_NOTE,
)
from bioagents.compounds.tools import (
    MAX_LISTED,
    MAX_OUTPUT_CHARS,
    MAX_ROWS_SHOWN,
    TOOL_VERSION,
    make_compound_tools,
)
from bioagents.config import Settings
from bioagents.llm.retry import RetryPolicy
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from tests.compounds.conftest import FROZEN_NOW, RecordingLoggers
from tests.compounds.helpers import (
    ASPIRIN_CID,
    ASPIRIN_DOC,
    ASPIRIN_INCHIKEY,
    ASPIRIN_SMILES,
    CENSORED_DOC,
    HUMAN,
    OTHER_DOC,
    OTHER_INCHIKEY,
    RAT,
    RELEASE,
    SNCA_TARGET,
    SNCA_TARGETS,
    SNCA_UNIPROT,
    activity_doc,
    activity_handler,
    big_activity_rows,
    chembl_routes,
    molecule_doc,
    pubchem_cid_payload,
    pubchem_property_payload,
    pubchem_row,
    status_payload,
)
from tests.genomics.helpers import Router, json_response
from tests.tools.strict_helpers import assert_strict_within_budget

TOOL_NAMES = ["resolve_compound", "find_chembl_targets", "target_bioactivity"]


def aspirin_routes(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("molecules", [ASPIRIN_DOC])
    kwargs.setdefault("pubchem_cids", json_response(pubchem_cid_payload(ASPIRIN_CID)))
    return chembl_routes(**kwargs)


def bioactivity_routes(docs: list[dict[str, Any]], *, total: int | None = None, **kwargs: Any) -> dict[str, Any]:
    return chembl_routes(activities=activity_handler(docs, total=total), **kwargs)


# ------------------------------------------------------------------------------------- registration


def test_the_three_tools_of_piece_61_are_built_in_order(make_http):
    http, _ = make_http(chembl_routes())
    assert [tool.name for tool in make_compound_tools(http)] == TOOL_NAMES


def test_every_tool_registers_a_strict_schema_a_timeout_and_forbids_extra_fields(compound_registry):
    registry, _ = compound_registry(chembl_routes())
    specs = registry.specs()

    assert [spec.name for spec in specs] == TOOL_NAMES
    for spec in specs:
        assert spec.input_schema["additionalProperties"] is False
        assert spec.description.strip()
    # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
    assert_strict_within_budget(specs)


def test_every_tool_has_a_timeout_and_a_forbidding_input_model(make_http):
    http, _ = make_http(chembl_routes())
    for tool in make_compound_tools(http):
        assert tool.timeout_s >= 180.0
        assert tool.input_model.model_config["extra"] == "forbid"
        assert tool.input_model.model_config["strict"] is True


def test_the_output_budget_leaves_room_for_the_registry_limit():
    assert MAX_OUTPUT_CHARS < MAX_CONTENT_CHARS


# ------------------------------------------------------------------------- argument validation (rule 4)


@pytest.mark.parametrize(
    "name, arguments",
    [
        # wrong type
        ("resolve_compound", {"text": 25}),
        ("resolve_compound", {"text": ["aspirin"]}),
        ("resolve_compound", {"text": None}),
        ("find_chembl_targets", {"uniprot_id": 37840}),
        ("target_bioactivity", {"target_chembl_id": 4361}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": "100"}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": 100.0}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": True}),
        # a SMILES where a name belongs
        ("resolve_compound", {"text": ASPIRIN_SMILES}),
        ("resolve_compound", {"text": "C1=CC=CC=C1"}),
        ("resolve_compound", {"text": "CC(=O)Nc1ccc(O)cc1"}),
        ("find_chembl_targets", {"uniprot_id": ASPIRIN_SMILES}),
        # a bad ChEMBL id
        ("target_bioactivity", {"target_chembl_id": "chembl4361"}),
        ("target_bioactivity", {"target_chembl_id": "CHEMBL"}),
        ("target_bioactivity", {"target_chembl_id": "CHEMBL 4361"}),
        ("target_bioactivity", {"target_chembl_id": "CHEMBL4361x"}),
        ("target_bioactivity", {"target_chembl_id": "P37840"}),
        ("target_bioactivity", {"target_chembl_id": ""}),
        # a bad UniProt accession
        ("find_chembl_targets", {"uniprot_id": "p37840"}),
        ("find_chembl_targets", {"uniprot_id": "P3784"}),
        ("find_chembl_targets", {"uniprot_id": "SNCA"}),
        ("find_chembl_targets", {"uniprot_id": "P37840-1"}),
        # out of range row counts
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": 0}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": -1}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": 10_001}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": 10**9}),
        # a disallowed value
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "assay_type": "b"}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "assay_type": "binding"}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "assay_type": "Z"}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "assay_type": None}),
        # extra fields
        ("resolve_compound", {"text": "aspirin", "limit": 5}),
        ("resolve_compound", {"text": "aspirin", "url": "https://evil.example.com"}),
        ("resolve_compound", {"text": "aspirin", "smiles": ASPIRIN_SMILES}),
        ("find_chembl_targets", {"uniprot_id": SNCA_UNIPROT, "organism": "mouse"}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "order_by": "standard_value"}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "only": "pchembl_value"}),
        # missing or blank
        ("resolve_compound", {}),
        ("resolve_compound", {"text": ""}),
        ("resolve_compound", {"text": "   "}),
        ("resolve_compound", {"text": "a" * 129}),
        ("find_chembl_targets", {}),
        ("target_bioactivity", {}),
        # not an object at all
        ("resolve_compound", "aspirin"),
        ("target_bioactivity", None),
        ("target_bioactivity", [SNCA_TARGET]),
    ],
)
def test_bad_arguments_are_rejected_before_any_request_is_made(compound_registry, ctx, name, arguments):
    registry, router = compound_registry(aspirin_routes(targets=SNCA_TARGETS))

    result = registry.execute(name, arguments, ctx)

    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert router.requests == []
    assert "Traceback" not in result.content


def test_an_unknown_tool_reaches_no_network(compound_registry, ctx):
    registry, router = compound_registry(aspirin_routes())
    result = registry.execute("predict_affinity", {"smiles": ASPIRIN_SMILES}, ctx)

    assert result.error_kind == "unknown_tool"
    assert router.requests == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"target_chembl_id": SNCA_TARGET, "max_rows": 1},
        {"target_chembl_id": SNCA_TARGET, "max_rows": 10_000},
        {"target_chembl_id": SNCA_TARGET, "assay_type": "all"},
        {"target_chembl_id": "CHEMBL1", "assay_type": "P"},
    ],
)
def test_the_edges_of_the_accepted_ranges_are_accepted(compound_registry, ctx, arguments):
    registry, _ = compound_registry(bioactivity_routes([activity_doc(target_chembl_id=arguments["target_chembl_id"])]))
    assert registry.execute("target_bioactivity", arguments, ctx).ok is True


@pytest.mark.parametrize("text", ["aspirin", "CHEMBL25", ASPIRIN_INCHIKEY, "(R)-thalidomide", "beta-D-glucose"])
def test_the_three_identifier_forms_are_accepted(compound_registry, ctx, text):
    registry, _ = compound_registry(aspirin_routes())
    result = registry.execute("resolve_compound", {"text": text}, ctx)
    assert result.ok is True and result.error_kind is None


# ------------------------------------------------------------- tier, licence and provenance (16.0)


def every_call() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("resolve_compound", {"text": "aspirin"}),
        ("find_chembl_targets", {"uniprot_id": SNCA_UNIPROT}),
        ("target_bioactivity", {"target_chembl_id": SNCA_TARGET}),
    ]


@pytest.mark.parametrize("name, arguments", every_call())
def test_every_result_carries_the_tier_the_licence_and_the_share_alike_note(
    compound_registry, ctx, name, arguments
):
    registry, _ = compound_registry(
        aspirin_routes(targets=SNCA_TARGETS, activities=activity_handler([activity_doc()]))
    )
    data = registry.execute(name, arguments, ctx).data

    assert data["evidence_tier"] == DATABASE_TIER == "database"
    assert "CC BY-SA 3.0" in data["licence"]
    assert data["commercial_use_ok"] is True
    assert data["share_alike"] == SHARE_ALIKE_NOTE
    assert "Research use only" in data["disclaimer"]


@pytest.mark.parametrize("name, arguments", every_call())
def test_every_result_carries_full_provenance_including_the_release(compound_registry, ctx, name, arguments):
    registry, _ = compound_registry(
        aspirin_routes(targets=SNCA_TARGETS, activities=activity_handler([activity_doc()]))
    )
    provenance = registry.execute(name, arguments, ctx).data["provenance"]

    assert "www.ebi.ac.uk" in provenance["source"]
    assert provenance["tool_version"] == TOOL_VERSION
    assert provenance["timestamp"] == FROZEN_NOW.isoformat()
    assert provenance["release"] == RELEASE
    assert isinstance(provenance["parameters"], dict) and provenance["parameters"]


def test_a_release_chembl_does_not_state_is_said_rather_than_guessed(compound_registry, ctx):
    registry, _ = compound_registry(aspirin_routes(status=json_response({"status": "UP"})))
    data = registry.execute("resolve_compound", {"text": "aspirin"}, ctx).data

    assert data["provenance"]["release"] == "ChEMBL (release not stated by /status.json)"


def test_a_pubchem_only_answer_is_not_labelled_share_alike(compound_registry, ctx):
    """ChEMBL has nothing, so nothing in the result is ChEMBL's and the share-alike note must not apply."""
    registry, _ = compound_registry(
        chembl_routes(
            molecules=[],
            search=[],
            pubchem_cids=json_response(pubchem_cid_payload(ASPIRIN_CID)),
            pubchem_properties=json_response(pubchem_property_payload(pubchem_row())),
        )
    )
    data = registry.execute("resolve_compound", {"text": "aspirin"}, ctx).data

    assert data["status"] == "ok"
    assert data["match_kind"] == "pubchem_name"
    assert "public domain" in data["licence"]
    assert "CC BY-SA" not in data["licence"]
    assert data["share_alike"] is None
    assert data["chembl"]["found"] is False
    assert data["compound"]["inchikey"] == ASPIRIN_INCHIKEY


# ------------------------------------------------------------------------------------- identity


def test_a_resolved_compound_leads_with_its_inchikey_and_quotes_chembls_own_fields(compound_registry, ctx):
    registry, _ = compound_registry(aspirin_routes())
    data = registry.execute("resolve_compound", {"text": "aspirin"}, ctx).data

    assert data["status"] == "ok"
    assert data["compound"]["inchikey"] == ASPIRIN_INCHIKEY
    assert data["compound"]["chembl_id"] == "CHEMBL25"
    assert data["match_kind"] == "pref_name"
    assert data["pubchem"]["inchikey"] == ASPIRIN_INCHIKEY
    assert any("max_phase 4" in statement for statement in data["statements"])
    assert any("InChIKey" in note for note in data["notes"])


def test_an_ambiguous_name_is_refused_with_its_candidates_and_nothing_is_chosen(compound_registry, ctx):
    registry, _ = compound_registry(chembl_routes(molecules=[], search=[ASPIRIN_DOC, OTHER_DOC]))
    result = registry.execute("resolve_compound", {"text": "aspirin"}, ctx)
    data = result.data

    assert result.ok is True  # a refusal is a result, not a crash
    assert data["status"] == "ambiguous"
    assert data["refusal_kind"] == "ambiguous"
    assert data["may_continue"] is False
    assert data["candidate_count"] == 2
    assert sorted(c["inchikey"] for c in data["candidates"]) == sorted([ASPIRIN_INCHIKEY, OTHER_INCHIKEY])
    assert "compound" not in data  # no structure was picked
    assert "2 different structures" in data["message"]


def test_a_record_with_no_structure_is_refused_rather_than_given_an_identity(compound_registry, ctx):
    registry, _ = compound_registry(chembl_routes(molecules=[molecule_doc(structures=False)]))
    data = registry.execute("resolve_compound", {"text": "aducanumab"}, ctx).data

    assert data["status"] == "refused"
    assert data["refusal_kind"] == "no_structure"
    assert "compound" not in data


def test_duplicate_records_of_one_structure_are_reported_as_one_compound(compound_registry, ctx):
    registry, _ = compound_registry(
        aspirin_routes(molecules=[molecule_doc(chembl_id="CHEMBL1001"), ASPIRIN_DOC])
    )
    data = registry.execute("resolve_compound", {"text": "aspirin"}, ctx).data

    assert data["compound"]["chembl_id"] == "CHEMBL25"
    assert data["chembl_records_with_this_structure"] == 2


def test_nothing_in_either_source_is_not_found_and_explicitly_not_inactivity(compound_registry, ctx):
    registry, _ = compound_registry(chembl_routes(molecules=[], search=[]))
    data = registry.execute("resolve_compound", {"text": "fictitious-compound"}, ctx).data

    assert data["status"] == "not_found"
    assert data.get("compound") is None
    assert "not evidence of inactivity" in data["message"]
    assert NOT_FOUND_NOTE in data["notes"]


def test_a_chembl_id_chembl_does_not_know_is_a_failure_not_an_absence_of_activity(compound_registry, ctx):
    """PubChem cannot be queried by a ChEMBL id, so the fallback cannot run.

    The tool must not call that "no evidence": today it reports `status="error"` with "this is a failure to
    read the source, not a result". Worth noting as a wart (the honest answer is "ChEMBL has no molecule
    with that id"), but it is never an activity claim, which is what this test pins down.
    """
    registry, _ = compound_registry(chembl_routes(molecules=[], search=[]))
    data = registry.execute("resolve_compound", {"text": "CHEMBL9999999"}, ctx).data

    assert data["status"] in {"error", "not_found"}
    assert data.get("compound") is None
    assert "inactive" not in data["message"].lower()
    assert "no activity" not in data["message"].lower()


def test_a_mischievous_compound_name_cannot_break_the_wording_guard(compound_registry, ctx):
    """The query is echoed back inside double quotes, where banned vocabulary is data, not our claim."""
    registry, _ = compound_registry(chembl_routes(molecules=[], search=[]))
    result = registry.execute("resolve_compound", {"text": "potent selective inhibitor"}, ctx)

    assert result.ok is True
    assert result.data["status"] == "not_found"
    assert any("potent selective inhibitor" in statement for statement in result.data["statements"])


def test_no_chembl_hydrogen_bond_field_is_surfaced_next_to_the_lipinski_counts(compound_registry, ctx):
    """Contract 16.9: ChEMBL's own `hba` (3 for aspirin) and the Lipinski count (4) must never be merged.
    Piece 6.1 avoids the clash by not reading ChEMBL's molecule_properties at all."""
    registry, _ = compound_registry(aspirin_routes(activities=activity_handler([activity_doc()])))

    for name, arguments in every_call():
        content = registry.execute(name, arguments, ctx).content
        assert "hba" not in content
        assert "hbd" not in content
        assert "molecule_properties" not in content


# ------------------------------------------------------------------------------------- targets


def test_the_targets_of_an_accession_are_listed_with_their_type_and_none_is_chosen(compound_registry, ctx):
    registry, _ = compound_registry(chembl_routes(targets=SNCA_TARGETS))
    data = registry.execute("find_chembl_targets", {"uniprot_id": SNCA_UNIPROT}, ctx).data

    assert data["status"] == "ok"
    assert data["n_targets"] == 2
    assert [t["target_chembl_id"] for t in data["targets"]] == ["CHEMBL4361", "CHEMBL4523954"]
    assert any("is not the single protein" in statement for statement in data["statements"])
    assert "none of them is chosen here" in data["message"]


def test_a_non_human_target_is_reported_separately_in_the_target_list(compound_registry, ctx):
    rat_target = dict(SNCA_TARGETS[0], target_chembl_id="CHEMBL5", organism=RAT)
    registry, _ = compound_registry(chembl_routes(targets=[SNCA_TARGETS[0], rat_target]))
    data = registry.execute("find_chembl_targets", {"uniprot_id": SNCA_UNIPROT}, ctx).data

    assert any(RAT in statement for statement in data["statements"])
    assert any("may not rest on them" in statement for statement in data["statements"])


def test_no_target_for_an_accession_is_not_found_and_not_undruggable(compound_registry, ctx):
    registry, _ = compound_registry(chembl_routes(targets=[]))
    data = registry.execute("find_chembl_targets", {"uniprot_id": SNCA_UNIPROT}, ctx).data

    assert data["status"] == "not_found"
    assert data["n_targets"] == 0
    assert "not evidence that the target is undruggable" in data["message"]


# ------------------------------------------------------------------------------- bioactivity output


def test_the_censored_row_reaches_the_model_as_a_limit_and_never_as_a_median(compound_registry, ctx):
    registry, _ = compound_registry(bioactivity_routes([CENSORED_DOC, activity_doc(pchembl_value="8.00")]))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["status"] == "ok"
    assert data["summary"]["censored_excluded"] == 1
    assert data["summary"]["median_pchembl"] == 8.0
    [censored] = data["censored_rows"]
    assert censored["standard_relation"] == ">"
    assert censored["standard_value"] == 10_000.0
    assert censored["pchembl_value"] is None
    assert censored["usable_in_median"] is False
    assert "limit, not a measurement" in censored["censored_meaning"]
    assert "excluded from every median" in data["message"]


def test_an_all_censored_target_reports_a_gap_in_the_data_not_an_absence_of_activity(compound_registry, ctx):
    docs = [CENSORED_DOC, activity_doc(molecule_chembl_id="CHEMBL3", standard_relation=">", pchembl_value=None)]
    registry, _ = compound_registry(bioactivity_routes(docs))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data
    joined = " ".join(data["statements"]).lower()

    assert data["status"] == "ok"  # rows exist, so this is not "not_found"
    assert data["summary"]["median_pchembl"] is None
    assert data["medians_human"] == {}
    assert "gap in the data, not a measurement" in " ".join(data["statements"])
    assert "no activity" not in joined
    assert "inactive" not in joined
    assert "does not bind" not in joined


def test_binding_and_functional_medians_are_reported_apart(compound_registry, ctx):
    docs = [
        activity_doc(molecule_chembl_id="CHEMBL1", assay_type="B", pchembl_value="8.00"),
        activity_doc(molecule_chembl_id="CHEMBL2", assay_type="B", pchembl_value="9.00"),
        activity_doc(molecule_chembl_id="CHEMBL3", assay_type="F", pchembl_value="5.00"),
    ]
    registry, _ = compound_registry(bioactivity_routes(docs))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["summary"]["median_pchembl"] == 8.5
    assert data["medians_human"]["B"]["median_pchembl"] == 8.5
    assert data["medians_human"]["F"]["median_pchembl"] == 5.0
    assert any("kept separate" in statement for statement in data["statements"])
    assert any("never share a median" in note for note in data["notes"])


def test_a_non_human_only_target_gets_no_human_median_and_says_so(compound_registry, ctx):
    docs = [
        activity_doc(molecule_chembl_id="CHEMBL1", target_organism=RAT, pchembl_value="9.00"),
        activity_doc(molecule_chembl_id="CHEMBL2", target_organism=RAT, pchembl_value="9.50"),
    ]
    registry, _ = compound_registry(bioactivity_routes(docs))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data
    statements = " ".join(data["statements"])

    assert data["summary"]["median_pchembl"] is None
    assert data["medians_human"] == {}
    assert data["medians_non_human"]["B"]["median_pchembl"] == 9.25
    assert "No human binding (assay_type B) row" in statements
    assert "gap in the data, not a measurement" in statements
    assert "not usable for a human claim" in statements
    assert RAT in statements


def test_a_flagged_row_is_shown_with_its_comment_and_kept_out_of_the_median(compound_registry, ctx):
    docs = [
        activity_doc(molecule_chembl_id="CHEMBL1", pchembl_value="11.00",
                     data_validity_comment="Potential transcription error"),
        activity_doc(molecule_chembl_id="CHEMBL2", pchembl_value="6.00"),
    ]
    registry, _ = compound_registry(bioactivity_routes(docs))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["summary"]["median_pchembl"] == 6.0
    [flagged] = data["flagged_rows"]
    assert flagged["data_validity_comment"] == "Potential transcription error"
    assert flagged["usable_in_median"] is False
    assert data["exclusions"]["data_validity_comment"] == 1
    assert any("data_validity_comment" in statement for statement in data["statements"])


def test_the_assay_type_filter_changes_what_is_listed_and_never_what_is_counted(compound_registry, ctx):
    docs = [
        activity_doc(molecule_chembl_id="CHEMBL1", assay_type="B", pchembl_value="8.00"),
        activity_doc(molecule_chembl_id="CHEMBL2", assay_type="F", pchembl_value="5.00"),
    ]
    registry, _ = compound_registry(bioactivity_routes(docs))
    unfiltered = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data
    filtered = registry.execute(
        "target_bioactivity", {"target_chembl_id": SNCA_TARGET, "assay_type": "F"}, ctx
    ).data

    assert {row["assay_type"] for row in filtered["rows"]} == {"F"}
    assert filtered["rows_matching_filter"] == 1
    assert filtered["summary"] == unfiltered["summary"]
    assert filtered["medians_human"] == unfiltered["medians_human"]
    assert filtered["exclusions"] == unfiltered["exclusions"]


def test_a_partial_read_can_never_look_complete(compound_registry, ctx):
    docs = [activity_doc(molecule_chembl_id=f"CHEMBL{index}") for index in range(50)]
    registry, _ = compound_registry(bioactivity_routes(docs, total=10_772))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": 5}, ctx).data

    assert data["rows_read"] == 5
    assert data["rows_in_chembl"] == 10_772
    assert data["read_truncated"] is True
    assert any("not the whole set" in statement for statement in data["statements"])


def test_no_activity_row_at_all_is_not_found_and_not_an_absence_of_activity(compound_registry, ctx):
    registry, _ = compound_registry(bioactivity_routes([], total=0))
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["status"] == "not_found"
    assert data["rows_read"] == 0
    assert "not that nothing is active against it" in registry.get("target_bioactivity").description
    assert "not evidence of inactivity" in data["message"]


def test_the_row_budget_is_capped_by_settings(compound_registry):
    docs = [activity_doc(molecule_chembl_id=f"CHEMBL{index}") for index in range(50)]
    registry, _ = compound_registry(bioactivity_routes(docs, total=50))
    ctx = ToolContext(run_id="run-capped", settings=Settings(chembl_max_rows=5))

    data = registry.execute(
        "target_bioactivity", {"target_chembl_id": SNCA_TARGET, "max_rows": 10_000}, ctx
    ).data

    assert data["rows_read"] == 5
    assert data["provenance"]["parameters"]["max_rows"] == 5


# ------------------------------------------------------------------------------- the output budget


def test_a_large_result_trims_only_the_echoed_rows_and_flags_it(compound_registry, ctx):
    docs = big_activity_rows(2_000, censored_every=500, flagged_every=700, pad=300)
    registry, _ = compound_registry(bioactivity_routes(docs))

    result = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx)
    data = result.data

    assert result.ok is True
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content  # the tool fitted the budget itself
    assert data["rows_truncated"] is True
    assert 0 < len(data["rows"]) < MAX_ROWS_SHOWN
    # everything that cannot be lost is still there
    assert data["status"] == "ok"
    assert data["summary"]["n_activities"] == 2_000
    assert data["summary"]["censored_excluded"] == 4
    assert data["exclusions"]["rows"] == 2_000
    assert data["provenance"]["release"] == RELEASE
    assert data["licence"] and data["share_alike"] and data["evidence_tier"] == "database"
    assert data["statements"]
    assert "censored_rows_truncated" not in data
    assert "flagged_rows_truncated" not in data


def test_a_result_too_large_even_for_the_lists_keeps_the_status_and_the_exclusions(compound_registry, ctx):
    docs = big_activity_rows(2_000, pad=900)
    registry, _ = compound_registry(bioactivity_routes(docs))

    result = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx)
    data = result.data

    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content
    assert data["status"] == "ok"
    assert data["summary"]["censored_excluded"] == 100
    assert data["exclusions"]["data_validity_comment"] == 40
    assert data["provenance"]["tool_version"] == TOOL_VERSION
    assert data["statements"]
    # nothing is dropped without a flag saying so
    assert data["rows_truncated"] is True
    assert len(data["censored_rows"]) <= MAX_LISTED
    assert len(data["flagged_rows"]) <= MAX_LISTED


# ------------------------------------------------------------------------- step logging (rule 6)


def test_every_internal_step_is_logged_against_the_runs_own_id(compound_registry):
    loggers = RecordingLoggers()
    registry, _ = compound_registry(
        aspirin_routes(activities=activity_handler([activity_doc()])), logger_factory=loggers
    )
    registry.execute("resolve_compound", {"text": "aspirin"}, ToolContext(run_id="run-A"))
    registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ToolContext(run_id="run-B"))

    assert loggers.built == ["run-A", "run-B"]
    assert loggers.names("run-A") == ["chembl_release", "chembl_compound_candidates", "pubchem_identity"]
    assert loggers.names("run-B") == [
        "chembl_release", "chembl_activity_count", "chembl_activities_for_target"
    ]
    for run_id in ("run-A", "run-B"):
        for record in loggers.records(run_id):
            assert record.run_id == run_id
            assert record.kind == "tool"
            assert record.duration_ms >= 0
            assert record.error is None
    [release, candidates, pubchem] = loggers.records("run-A")
    assert candidates.inputs == {"text": "aspirin"}
    assert candidates.output["parts"][0] == {"items": 1}
    assert pubchem.inputs == {"inchikey": ASPIRIN_INCHIKEY}
    assert release.output == RELEASE


def test_one_step_logger_serves_every_call_of_one_run(compound_registry):
    loggers = RecordingLoggers()
    registry, _ = compound_registry(aspirin_routes(), logger_factory=loggers)
    ctx = ToolContext(run_id="run-same")

    registry.execute("resolve_compound", {"text": "aspirin"}, ctx)
    registry.execute("resolve_compound", {"text": "aspirin"}, ctx)

    assert loggers.built == ["run-same"]
    indexes = [record.step_index for record in loggers.records("run-same")]
    assert indexes == list(range(len(indexes)))  # one numbering per run, never restarted


def test_a_broken_step_logger_never_breaks_a_tool(compound_registry, ctx):
    def factory(run_id: str):
        raise RuntimeError("the sink is down")

    registry, _ = compound_registry(aspirin_routes(), logger_factory=factory)
    result = registry.execute("resolve_compound", {"text": "aspirin"}, ctx)

    assert result.ok is True
    assert result.data["status"] == "ok"


# ------------------------------------------------------------- failures are failures (rules 3, 16.0)


def test_a_source_that_will_not_answer_is_an_error_and_never_an_absence(compound_registry, ctx):
    registry, _ = compound_registry(
        chembl_routes(activities=httpx.Response(500, text="EBI is down")),
        retry=RetryPolicy(max_attempts=2),
    )
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["status"] == "error"
    assert "failure to read the source, not a result" in data["message"]
    assert data["evidence_tier"] == "database"
    assert "CC BY-SA 3.0" in data["licence"]
    assert "rows" not in data


def test_a_body_that_is_not_json_is_an_error_not_an_empty_result(compound_registry, ctx):
    registry, _ = compound_registry(
        chembl_routes(activities=httpx.Response(200, text="<html>maintenance</html>"))
    )
    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["status"] == "error"
    assert "not a result" in data["message"]


def test_a_transient_failure_is_retried_with_exponential_backoff(make_http, fake_time):
    """Rule 3: a retry waits longer after each failure. rng is fixed at 0.5, so jitter is exactly 1."""
    router = Router(
        {
            "chembl/api/data/status.json": [
                httpx.Response(500),
                httpx.Response(503),
                json_response(status_payload()),
            ]
        }
    )
    http, _ = make_http(router)

    assert chembl_release(http) == RELEASE
    assert fake_time.sleeps == [1.0, 2.0]


def test_retries_run_out_rather_than_forever(make_http, fake_time):
    router = Router({"chembl/api/data/status.json": httpx.Response(500)})
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=3))

    with pytest.raises(Exception):
        chembl_release(http)
    assert fake_time.sleeps == [1.0, 2.0]
    assert len(router.requests) == 3


def test_every_compound_request_is_spaced_politely(make_http, fake_time):
    router = Router({"chembl/api/data/status.json": json_response(status_payload())})
    http, _ = make_http(router, min_interval_s=0.34)

    chembl_release(http)
    chembl_release(http)

    assert fake_time.sleeps == [pytest.approx(0.34)]


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/chembl/api/data/status.json",
        "https://rest.uniprot.org/uniprotkb/P37840.json",
        "http://www.ebi.ac.uk/chembl/api/data/status.json",
        "https://gtexportal.org/api/v2/reference/gene",
    ],
)
def test_only_chembl_and_pubchem_can_be_reached_at_all(make_http, url):
    http, router = make_http(Router({"chembl": json_response(status_payload())}))

    with pytest.raises(ValueError):
        http.get_json(url)
    assert router.requests == []


def test_the_shared_client_is_restricted_to_the_two_compound_hosts(fake_time):
    router = Router({"chembl/api/data/status.json": json_response(status_payload())})
    client = compounds_http_client(
        Settings(),
        transport=httpx.MockTransport(router),
        sleep=fake_time.sleep,
        clock=fake_time.clock,
        rng=lambda: 0.5,
    )
    try:
        assert chembl_release(client) == RELEASE
        with pytest.raises(ValueError, match="host not allowed"):
            client.get_json("https://api.platform.opentargets.org/api/v4/graphql")
    finally:
        client.close()
