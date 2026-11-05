"""The three model-callable property tools of piece 6.2 (contract 16.0, 16.2, 16.9; rules 4, 6).

What is attacked here:

* bad arguments are rejected before any RDKit work happens (the property tools make no HTTP request at all,
  so "no computation" is the equivalent assertion, proved by a `standardise` that fails the test if called);
* an unparseable SMILES, or one with no heavy atoms, comes back as `status="refused"` with the reason and
  the tier, licence and provenance still in place - never as an empty molecule;
* a dropped counter-ion is always reported;
* `cns_mpo_approx` never invents a pKa, requires a source for one it is given, and marks it unverified;
* no string any of these tools produces can claim brain penetration, oral absorption, drug-likeness,
  potency, selectivity, activity or safety;
* every result carries `computational_prediction`, the RDKit licence and `commercial_use_ok`;
* every step is logged against the run's own id, including the refusals.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.compounds import property_tools as property_tools_module
from bioagents.compounds.properties import (
    COMMERCIAL_USE_OK,
    DEFINITIONS,
    LICENCE,
    MAX_SMILES_CHARS,
    PREDICTION_TIER,
    RDKIT_VERSION,
    TOOL_VERSION,
    InvalidSmilesError,
)
from bioagents.compounds.property_tools import (
    MAX_OUTPUT_CHARS,
    PKA_SOURCE_NOTE,
    TIER_NOTE,
    CnsMpoInput,
    SmilesInput,
    _fit,
    make_property_tools,
)
from bioagents.compounds.rules import (
    LIPINSKI_LIMITS,
    MPO_COMPONENTS_TOTAL,
    MPO_TPSA_HUMP,
    VEBER_LIMITS,
    assert_no_overclaim,
)
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from tests.compounds.conftest import FROZEN_NOW, RecordingLoggers
from tests.compounds.helpers import ASPIRIN_INCHIKEY, ASPIRIN_SMILES
from tests.tools.strict_helpers import assert_strict_within_budget

TOOL_NAMES = ["standardise_smiles", "compute_properties", "cns_mpo_approx"]
SODIUM_ASPIRIN = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
LONG_CHAIN = "C" * MAX_SMILES_CHARS


def every_call() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("standardise_smiles", {"smiles": ASPIRIN_SMILES}),
        ("compute_properties", {"smiles": ASPIRIN_SMILES}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES}),
    ]


def strings_in(value: Any) -> list[str]:
    """Every string anywhere in a tool result, so the wording rule can be checked on all of them."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in strings_in(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in strings_in(item)]
    return []


# ------------------------------------------------------------------------------------- registration


def test_the_three_tools_of_piece_62_are_built_in_order():
    assert [tool.name for tool in make_property_tools()] == TOOL_NAMES


def test_every_tool_registers_a_strict_schema_and_a_timeout(property_registry):
    registry = property_registry()
    specs = registry.specs()

    assert [spec.name for spec in specs] == TOOL_NAMES
    for spec in specs:
        assert spec.input_schema["additionalProperties"] is False
        assert spec.description.strip()
    # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
    assert_strict_within_budget(specs)
    for tool in make_property_tools():
        assert 0 < tool.timeout_s <= 60.0
        assert tool.input_model.model_config["extra"] == "forbid"
        assert tool.input_model.model_config["strict"] is True


def test_no_input_model_offers_a_way_to_rank_or_filter_for_toxicity():
    """Contract 16.0: no tool in this wave may rank, filter or optimise for toxicity, or expose the option."""
    fields = set(SmilesInput.model_fields) | set(CnsMpoInput.model_fields)

    assert fields == {"smiles", "pka_basic", "pka_source"}
    for forbidden in ("sort", "order", "rank", "filter", "threshold", "toxic", "worst", "maximise"):
        assert not any(forbidden in name for name in fields)


def test_the_output_budget_leaves_room_for_the_registry_limit():
    assert MAX_OUTPUT_CHARS < MAX_CONTENT_CHARS


# ------------------------------------------------------------------- argument validation (rule 4)


@pytest.fixture
def no_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if any RDKit work starts: the argument check must come first."""

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the tool body ran despite invalid arguments")

    monkeypatch.setattr(property_tools_module, "standardise", boom)


@pytest.mark.parametrize(
    "name, arguments",
    [
        # wrong type
        ("standardise_smiles", {"smiles": 42}),
        ("standardise_smiles", {"smiles": None}),
        ("standardise_smiles", {"smiles": [ASPIRIN_SMILES]}),
        ("compute_properties", {"smiles": True}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": "9.0", "pka_source": "PMID:1"}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": 9.0, "pka_source": 12345}),
        # a wildcard, whitespace or query syntax
        ("standardise_smiles", {"smiles": "*"}),
        ("standardise_smiles", {"smiles": "[*]"}),
        ("standardise_smiles", {"smiles": "C*C"}),
        ("compute_properties", {"smiles": "[C;H3]"}),
        ("compute_properties", {"smiles": "CC O"}),
        ("compute_properties", {"smiles": " "}),
        ("compute_properties", {"smiles": ""}),
        ("cns_mpo_approx", {"smiles": "CC~CC"}),
        # out of range
        ("standardise_smiles", {"smiles": "C" * (MAX_SMILES_CHARS + 1)}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": -5.1, "pka_source": "PMID:1"}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": 20.1, "pka_source": "PMID:1"}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": 1e9, "pka_source": "PMID:1"}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": 9.0, "pka_source": "ab"}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": 9.0, "pka_source": "x" * 201}),
        # an unsourced pKa, or a source with no pKa
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_basic": 9.0}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_source": "PMID:12345678"}),
        # extra fields
        ("standardise_smiles", {"smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_INCHIKEY}),
        ("compute_properties", {"smiles": ASPIRIN_SMILES, "rules": ["lipinski"]}),
        ("compute_properties", {"smiles": ASPIRIN_SMILES, "path": "/etc/passwd"}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "pka_estimate": 9.0}),
        ("cns_mpo_approx", {"smiles": ASPIRIN_SMILES, "mpo_score": 6.0}),
        # missing, or not an object at all
        ("standardise_smiles", {}),
        ("compute_properties", ASPIRIN_SMILES),
        ("cns_mpo_approx", None),
        ("cns_mpo_approx", [ASPIRIN_SMILES]),
    ],
)
def test_bad_arguments_are_rejected_before_any_molecule_is_built(
    property_registry, ctx, no_computation, name, arguments
):
    result = property_registry().execute(name, arguments, ctx)

    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert "Traceback" not in result.content


def test_a_pka_without_a_source_is_refused_by_the_model_itself():
    with pytest.raises(ValueError, match="together, or neither"):
        CnsMpoInput(smiles=ASPIRIN_SMILES, pka_basic=9.0)
    with pytest.raises(ValueError, match="together, or neither"):
        CnsMpoInput(smiles=ASPIRIN_SMILES, pka_source="PMID:12345678")
    assert CnsMpoInput(smiles=ASPIRIN_SMILES).pka_basic is None


def test_a_five_hundred_character_smiles_is_accepted_at_the_edge(property_registry, ctx):
    result = property_registry().execute("compute_properties", {"smiles": LONG_CHAIN}, ctx)

    assert result.ok is True
    assert result.data["status"] == "ok"
    assert result.data["descriptors"]["heavy_atoms"] == MAX_SMILES_CHARS
    # a huge, greasy molecule reports its misses; it never gets a verdict
    lipinski_view = next(view for view in result.data["rules"] if "Lipinski" in view["rule"])
    assert lipinski_view["total"] == 4
    assert lipinski_view["failures"]
    assert "Satisfies" in lipinski_view["summary"]


# ----------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("smiles", ["C1CC", "C(C", "[H][H]", "[H+]", ")CC", "N(C)(C)(C)(C)C"])
@pytest.mark.parametrize("name", TOOL_NAMES)
def test_a_refused_smiles_comes_back_as_a_refusal_with_its_reason(property_registry, ctx, name, smiles):
    result = property_registry().execute(name, {"smiles": smiles}, ctx)
    data = result.data

    assert result.ok is True  # a refusal is a result, not a crash
    assert data["status"] == "refused"
    assert data["refusal"] == "invalid_smiles"
    assert "nothing was computed" in data["message"]
    assert data["smiles_as_given"] == smiles
    assert data["evidence_tier"] == PREDICTION_TIER
    assert data["licence"] == LICENCE
    assert data["commercial_use_ok"] is COMMERCIAL_USE_OK
    assert data["provenance"]["rdkit_version"] == RDKIT_VERSION
    # nothing numeric escapes a refusal
    assert "descriptors" not in data
    assert "mpo_score" not in data
    assert "inchikey" not in data


def test_the_status_and_the_reason_are_the_first_keys_of_a_refusal(property_registry, ctx):
    result = property_registry().execute("compute_properties", {"smiles": "C1CC"}, ctx)

    assert list(result.data)[:2] == ["status", "message"]
    assert result.content.startswith('{"status":"refused"')


def test_a_molecule_with_no_heavy_atoms_is_refused_and_says_why(property_registry, ctx):
    data = property_registry().execute("standardise_smiles", {"smiles": "[H][H]"}, ctx).data

    assert data["status"] == "refused"
    assert "no heavy atoms left" in data["message"]
    assert "not an empty result" in data["message"]


# ----------------------------------------------------------------------------- standardise_smiles


def test_standardising_a_salt_reports_the_dropped_counter_ion(property_registry, ctx):
    data = property_registry().execute("standardise_smiles", {"smiles": SODIUM_ASPIRIN}, ctx).data

    assert data["status"] == "ok"
    assert data["inchikey"] == ASPIRIN_INCHIKEY
    assert data["standardised_smiles"] == ASPIRIN_SMILES
    assert data["smiles_as_given"] == SODIUM_ASPIRIN
    assert data["fragments_removed"] == 1
    assert data["removed_fragments"] == ["[Na+]"]
    assert data["neutralised"] is True
    assert any("were dropped" in warning for warning in data["warnings"])
    assert "Dropped counter-ions are listed" in data["note"]


def test_ammonium_chloride_reports_the_chloride_it_lost(property_registry, ctx):
    data = property_registry().execute("standardise_smiles", {"smiles": "[NH4+].[Cl-]"}, ctx).data

    assert data["standardised_smiles"] == "N"
    assert data["removed_fragments"] == ["[Cl-]"]
    assert data["fragments_removed"] == 1


def test_a_molecule_with_nothing_to_drop_says_so(property_registry, ctx):
    data = property_registry().execute("standardise_smiles", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert data["fragments_removed"] == 0
    assert data["removed_fragments"] == []
    assert data["neutralised"] is False
    assert data["warnings"] == []


# ----------------------------------------------------------------------------- compute_properties


def test_the_descriptors_ship_with_their_definitions_and_the_rules_with_their_thresholds(
    property_registry, ctx
):
    data = property_registry().execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert data["descriptors"]["hbd"] == 1
    assert data["descriptors"]["hba"] == 4  # Lipinski's definition, not ChEMBL's 3
    assert data["definitions"] == DEFINITIONS
    assert "Lipinski hydrogen-bond acceptors" in data["definitions"]["hba"]
    assert data["thresholds"] == {"lipinski": LIPINSKI_LIMITS, "veber": VEBER_LIMITS}
    assert len(data["thresholds"]["lipinski"]) == 4


def test_the_two_rule_sets_are_reported_separately_and_as_counts(property_registry, ctx):
    data = property_registry().execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx).data
    rules = {view["rule"]: view for view in data["rules"]}

    assert len(rules) == 2
    [lipinski_view] = [view for rule, view in rules.items() if "Lipinski" in rule]
    [veber_view] = [view for rule, view in rules.items() if "Veber" in rule]
    assert (lipinski_view["passes"], lipinski_view["total"]) == (4, 4)
    assert (veber_view["passes"], veber_view["total"]) == (3, 3)
    assert "Satisfies 4 of 4 criteria" in lipinski_view["summary"]
    assert "of 5 criteria" not in " ".join(data["rule_summaries"])
    for view in rules.values():
        assert "heuristic" in view["note"].lower()
        assert "approved-drug exception" in view["note"].lower()


def test_the_counts_survive_even_if_the_rule_bodies_had_to_be_trimmed(property_registry, ctx):
    """`rule_summaries` sits before `rules` for exactly this reason."""
    data = property_registry().execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx).data
    keys = list(data)

    assert keys.index("rule_summaries") < keys.index("rules")
    assert data["rule_summaries"] == [view["summary"] for view in data["rules"]]


def test_a_salt_and_its_free_acid_give_the_same_descriptors(property_registry, ctx):
    registry = property_registry()
    salt = registry.execute("compute_properties", {"smiles": SODIUM_ASPIRIN}, ctx).data
    free = registry.execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert salt["descriptors"] == free["descriptors"]
    assert salt["fragments_removed"] == 1 and free["fragments_removed"] == 0


# ----------------------------------------------------------------------------- cns_mpo_approx


def test_without_a_pka_the_tool_scores_five_of_six_and_names_the_missing_one(property_registry, ctx):
    data = property_registry().execute("cns_mpo_approx", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert data["status"] == "ok"
    assert data["max_score"] == 5.0
    assert data["components_computed"] == 5
    assert data["components_total"] == MPO_COMPONENTS_TOTAL == 6
    assert "pka_most_basic" not in data["components"]
    assert data["inputs"]["pka_basic"] is None
    assert data["provenance"]["parameters"]["pka_basic"] is None
    assert any("no pKa has been guessed or estimated" in flag for flag in data["flags"])
    assert "out of a possible 5.0" in data["message"]
    assert data["mpo_score"] <= data["max_score"]


def test_the_tool_never_invents_a_pka(property_registry, ctx):
    """Nothing in the result may carry a pKa the caller did not supply."""
    data = property_registry().execute("cns_mpo_approx", {"smiles": "CN1CCC[C@H]1c1cccnc1"}, ctx).data

    assert data["inputs"]["pka_basic"] is None
    assert data["provenance"]["parameters"]["pka_source"] is None
    assert "pka_most_basic" not in data["components"]
    assert data["components_computed"] == 5
    assert not any("estimated pKa" in flag for flag in data["flags"])


def test_a_supplied_pka_must_carry_a_source_and_is_marked_unverified(property_registry, ctx):
    data = property_registry().execute(
        "cns_mpo_approx",
        {"smiles": ASPIRIN_SMILES, "pka_basic": 9.0, "pka_source": "PMID:12345678"},
        ctx,
    ).data

    assert data["components_computed"] == 6
    assert data["max_score"] == 6.0
    assert data["components"]["pka_most_basic"] == 0.5
    assert any("PMID:12345678" in flag for flag in data["flags"])
    assert PKA_SOURCE_NOTE in data["flags"]
    assert "NOT checked here" in PKA_SOURCE_NOTE
    assert data["provenance"]["parameters"]["pka_source"] == "PMID:12345678"


def test_the_breakpoints_and_the_proxy_are_published_with_the_score(property_registry, ctx):
    data = property_registry().execute("cns_mpo_approx", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert tuple(data["breakpoints"]["tpsa_hump"]) == MPO_TPSA_HUMP == (20.0, 40.0, 90.0, 120.0)
    assert set(data["breakpoints"]) == {"clogp", "clogd", "mw", "tpsa_hump", "hbd", "pka_most_basic"}
    assert data["provenance"]["parameters"]["clogd_input"] == "crippen_logp_proxy"
    assert any("RDKit computes no logD" in flag for flag in data["flags"])
    assert "not a prediction of brain penetration" in data["note"]


def test_the_inputs_the_score_was_built_from_are_shown(property_registry, ctx):
    data = property_registry().execute("cns_mpo_approx", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert data["inputs"]["tpsa"] == pytest.approx(63.6, abs=0.05)
    assert data["inputs"]["hbd"] == 1
    assert data["inputs"]["mw"] == pytest.approx(180.16, abs=0.01)


# ----------------------------------------------------------- the wording rule on everything produced


@pytest.mark.parametrize("name, arguments", every_call())
@pytest.mark.parametrize(
    "smiles",
    [ASPIRIN_SMILES, SODIUM_ASPIRIN, "CCCCCCCCCCCCCCCC", "OCC(O)CO", "CN1CCC[C@H]1c1cccnc1", "C1CC"],
)
def test_no_string_any_property_tool_produces_can_overclaim(property_registry, ctx, name, arguments, smiles):
    result = property_registry().execute(name, {**arguments, "smiles": smiles}, ctx)

    assert result.ok is True
    for text in strings_in(result.data):
        assert_no_overclaim(text)


@pytest.mark.parametrize("name, arguments", every_call())
def test_every_result_is_a_computational_prediction_under_the_rdkit_licence(
    property_registry, ctx, name, arguments
):
    data = property_registry().execute(name, arguments, ctx).data

    assert data["evidence_tier"] == PREDICTION_TIER == "computational_prediction"
    assert data["licence"] == LICENCE == "RDKit: BSD-3-Clause"
    assert data["commercial_use_ok"] is True
    provenance = data["provenance"]
    assert provenance["tool_version"] == TOOL_VERSION
    assert provenance["rdkit_version"] == RDKIT_VERSION
    assert provenance["timestamp"] == FROZEN_NOW.isoformat()
    assert provenance["parameters"]["smiles"] == ASPIRIN_SMILES
    assert "RDKit" in provenance["source"]


@pytest.mark.parametrize("name", ["compute_properties", "cns_mpo_approx"])
def test_a_computed_number_always_says_it_is_not_a_measurement(property_registry, ctx, name):
    data = property_registry().execute(name, {"smiles": ASPIRIN_SMILES}, ctx).data

    assert TIER_NOTE in data["note"]
    assert "calculated properties, not" in data["note"]
    assert RDKIT_VERSION in data["note"]


def test_the_calculated_logp_is_never_offered_as_a_measured_one(property_registry, ctx):
    data = property_registry().execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert "an estimate, not a measured logP" in data["definitions"]["logp"]
    assert "Crippen" in data["definitions"]["logp"]


# ----------------------------------------------------------------------------- the output budget


def test_a_list_that_does_not_fit_is_cut_with_a_flag_and_a_count():
    output: dict[str, Any] = {"status": "ok", "padding": "x" * (MAX_OUTPUT_CHARS - 100)}

    fitted = _fit(dict(output), "warnings", ["a" * 500, "b" * 500, "c" * 500])

    assert fitted["warnings"] == []
    assert fitted["warnings_truncated"] is True
    assert fitted["warnings_omitted"] == 3
    assert fitted["status"] == "ok"


def test_a_list_that_fits_is_returned_whole_without_a_flag():
    fitted = _fit({"status": "ok"}, "warnings", ["one", "two"])

    assert fitted["warnings"] == ["one", "two"]
    assert "warnings_truncated" not in fitted
    assert "warnings_omitted" not in fitted


@pytest.mark.parametrize("name, arguments", every_call())
def test_the_biggest_accepted_input_still_fits_the_registry_budget(property_registry, ctx, name, arguments):
    salty = ".".join(["[Cl-]"] * 20 + ["C" * 300])
    assert len(salty) <= MAX_SMILES_CHARS

    result = property_registry().execute(name, {**arguments, "smiles": salty}, ctx)

    assert result.ok is True
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content
    assert result.data["status"] == "ok"
    assert result.data["fragments_removed"] == 20


# ------------------------------------------------------------------------- step logging (rule 6)


def test_every_step_is_logged_against_the_runs_own_id(property_registry):
    loggers = RecordingLoggers()
    registry = property_registry(logger_factory=loggers)

    registry.execute("standardise_smiles", {"smiles": ASPIRIN_SMILES}, ToolContext(run_id="run-A"))
    registry.execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ToolContext(run_id="run-B"))
    registry.execute("cns_mpo_approx", {"smiles": ASPIRIN_SMILES}, ToolContext(run_id="run-C"))

    assert loggers.built == ["run-A", "run-B", "run-C"]
    assert loggers.names("run-A") == ["standardise"]
    assert loggers.names("run-B") == ["standardise", "descriptors", "rule_sets"]
    assert loggers.names("run-C") == ["standardise", "descriptors", "cns_mpo"]
    for run_id in ("run-A", "run-B", "run-C"):
        for record in loggers.records(run_id):
            assert record.run_id == run_id
            assert record.kind == "tool"
            assert record.duration_ms >= 0
            assert record.error is None
    [standardise_step, descriptors_step, mpo_step] = loggers.records("run-C")
    assert standardise_step.inputs == {"smiles": ASPIRIN_SMILES}
    assert descriptors_step.inputs == {"inchikey": ASPIRIN_INCHIKEY}
    assert mpo_step.inputs == {"inchikey": ASPIRIN_INCHIKEY, "pka_basic": None}


def test_a_refusal_is_logged_as_its_own_guard_step_with_the_reason(property_registry):
    loggers = RecordingLoggers()
    registry = property_registry(logger_factory=loggers)

    registry.execute("compute_properties", {"smiles": "C1CC"}, ToolContext(run_id="run-refused"))

    records = loggers.records("run-refused")
    assert [record.kind for record in records] == ["tool", "guard"]
    failed_step, refusal = records
    assert failed_step.name == "standardise"
    assert failed_step.error is not None and "InvalidSmilesError" in failed_step.error
    assert refusal.name == "compute_properties"
    assert refusal.error is not None and "cannot parse" in refusal.error
    assert refusal.inputs == {"smiles": "C1CC"}


def test_one_step_logger_serves_every_call_of_one_run(property_registry):
    loggers = RecordingLoggers()
    registry = property_registry(logger_factory=loggers)
    ctx = ToolContext(run_id="run-same")

    registry.execute("standardise_smiles", {"smiles": ASPIRIN_SMILES}, ctx)
    registry.execute("standardise_smiles", {"smiles": ASPIRIN_SMILES}, ctx)

    assert loggers.built == ["run-same"]
    assert [record.step_index for record in loggers.records("run-same")] == [0, 1]


def test_a_broken_step_logger_never_breaks_a_property_tool(property_registry, ctx):
    def factory(run_id: str):
        raise RuntimeError("the sink is down")

    result = property_registry(logger_factory=factory).execute(
        "compute_properties", {"smiles": ASPIRIN_SMILES}, ctx
    )
    assert result.ok is True and result.data["status"] == "ok"


def test_nothing_in_these_tools_reaches_the_network(property_registry, ctx, monkeypatch):
    """Piece 6.2 is pure computation: the socket guard in conftest would already fail, and there is no
    HTTP client to hand one in."""
    import inspect

    source = inspect.getsource(property_tools_module)
    assert "httpx" not in source
    assert "requests" not in source
    assert "GenomicsHTTPClient" not in source
    assert property_registry().execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx).ok is True


def test_an_unexpected_rdkit_failure_is_not_silently_turned_into_a_result(
    property_registry, ctx, monkeypatch
):
    """Only `InvalidSmilesError` becomes a refusal. Anything else must surface, not be swallowed."""

    def boom(smiles: str) -> Any:
        raise RuntimeError("RDKit exploded")

    monkeypatch.setattr(property_tools_module, "standardise", boom)
    result = property_registry().execute("compute_properties", {"smiles": ASPIRIN_SMILES}, ctx)

    assert result.ok is False
    assert result.error_kind == "exception"
    assert "RuntimeError" in result.content


def test_an_invalid_smiles_error_raised_late_is_still_a_refusal(property_registry, ctx, monkeypatch):
    def boom(smiles: str) -> Any:
        raise InvalidSmilesError("a refusal from deeper down")

    monkeypatch.setattr(property_tools_module, "standardise", boom)
    data = property_registry().execute("standardise_smiles", {"smiles": ASPIRIN_SMILES}, ctx).data

    assert data["status"] == "refused"
    assert "a refusal from deeper down" in data["message"]
