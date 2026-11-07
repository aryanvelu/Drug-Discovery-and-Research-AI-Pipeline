"""Contract 18.40 item 2: the surfaces agent 6's strict-schema trim introduced, attacked directly.

The trim merged `wild_type_*` / `position_*` / `chain_*` into one residue string per side ("N409", or
"N409:A" for chain A only), dropped `kind` (now read from the identifier by `structure_kind`), dropped
`check_residue_numbering.isoform` (pass the isoform id as `uniprot_id`), `fetch_structure.uniprot_id`,
`find_structures.include_predicted` (AlphaFold DB is always asked) and `evaluate_claim.tolerance_a`
("about" uses `DEFAULT_TOLERANCE_A` in code). Each of those is a place where a wider or looser rule could
have slipped in, so each is tested in both directions: the refusal, and an accepted twin.

No network, no database, no model: the structure `Api` behind `httpx.MockTransport` (tests/structure/conftest.py).
"""
from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from bioagents.structure.tools import (
    EvaluateClaimInput,
    FetchStructureInput,
    MeasureGeometryInput,
    make_geometry_tools,
    make_structure_tools,
    structure_kind,
)
from bioagents.structure.verdict import DEFAULT_TOLERANCE_A
from bioagents.tools import ToolContext, ToolRegistry

from . import helpers as h
from .conftest import AFDB_GBA_ENTRY, content_of

FIXED_NOW = datetime(2026, 11, 7, 10, 0, 0, tzinfo=UTC)
GBA = h.GBA_ID  # P04062: canonical 409 is N, 370 is F (the fixture)

BASE = {"identifier": GBA, "uniprot_id": GBA, "residue_a": "N409", "residue_b": "F370"}
CLAIM = {
    **BASE,
    "claim_statement": "N409 lies within 8 A of F370.",
    "relation": "less_than",
    "claimed_distance_a": 8.0,
}
STRUCTURE_TOOLS = ("fetch_structure", "measure_geometry", "evaluate_claim", "interface_contacts",
                   "get_confidence")


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="trim-18-40")


@pytest.fixture
def registry(geo_http, tmp_path) -> ToolRegistry:
    """Agent 6's nine own tools, ungated (the tool layer's own checks only)."""
    reg = ToolRegistry()
    for tool in [
        *make_structure_tools(geo_http, tmp_path / "files", now=lambda: FIXED_NOW),
        *make_geometry_tools(geo_http, tmp_path / "files", now=lambda: FIXED_NOW),
    ]:
        reg.register(tool)
    return reg


def full_args(name: str) -> dict:
    """A valid call of each structure-taking tool, on the AlphaFold model of P04062."""
    return {
        "fetch_structure": {"identifier": GBA},
        "measure_geometry": dict(BASE),
        "evaluate_claim": dict(CLAIM),
        "interface_contacts": {"identifier": GBA, "chain_a": "A", "chain_b": "B"},
        "get_confidence": {"identifier": GBA},
    }[name]


# --------------------------------------------------------------------------------------------------
# The residue string: refused shapes, and the accepted twins
# --------------------------------------------------------------------------------------------------

REFUSED_RESIDUES = [
    "N0",              # position 0
    "N100000",         # position 100000: the bound is 99999
    "N0409",           # a leading zero is not a position
    "N-409",           # negative
    "Z1",              # Z is not a standard residue
    "B409", "X409", "U409", "O409", "J409",  # nor are B, X, U, O, J
    "N409:",           # a colon promises a chain and gives none
    "N409:ABCDEFGHI",  # a 9-character chain: author chain ids are at most 8
    "N409:A:B",        # two chains
    "N409:A/B",        # not a chain id
    "N409:A B",
    "409",             # no wild-type letter
    "NN409",           # two letters
    "ASN409",          # three-letter code
    "N",               # no position
    " N409", "N409 ", "N 409",  # whitespace is not trimmed into validity
    "N409\n",
    "",
    "N409A",           # a mutation name, not a residue
    "N4O9",            # letter O in the position
]


@pytest.mark.parametrize("residue", REFUSED_RESIDUES)
@pytest.mark.parametrize("side", ["residue_a", "residue_b"])
@pytest.mark.parametrize("tool", ["measure_geometry", "evaluate_claim"])
def test_a_malformed_residue_is_refused_before_anything_is_fetched(registry, ctx, geo_api, tool, side, residue):
    result = registry.execute(tool, {**full_args(tool), side: residue}, ctx)
    assert (result.ok, result.error_kind) == (False, "invalid_arguments"), result.content
    assert side in result.content, "the refusal must name the field"
    assert geo_api.requests == [], "the tool body ran on a malformed residue"


@pytest.mark.parametrize(
    "residue, parts",
    [
        ("N409", ("N", 409, None)),
        ("N409:A", ("N", 409, "A")),
        ("F1", ("F", 1, None)),               # the lower bound
        ("Y99999", ("Y", 99999, None)),       # the upper bound
        ("N409:ABCDEFGH", ("N", 409, "ABCDEFGH")),  # an 8-character chain is the limit, not over it
        ("N409:a", ("N", 409, "a")),          # chain ids are case-sensitive and kept as written
        ("N409:A_1", ("N", 409, "A_1")),
        ("n409", ("n", 409, None)),           # a lower-case letter is accepted (as the old field was)
    ],
)
def test_the_accepted_twins_parse_into_the_parts_the_gate_reads(residue, parts):
    """The accepted direction of every refusal above: same letters, legal shape."""
    args = MeasureGeometryInput.model_validate({**BASE, "residue_a": residue}, strict=True)
    assert (args.wild_type_a, args.position_a, args.chain_a) == parts
    assert (args.wild_type_b, args.position_b, args.chain_b) == ("F", 370, None)


def test_a_lower_case_residue_measures_exactly_what_the_upper_case_one_does(registry, ctx):
    """The code accepts "n409"; it must then be the same residue, recorded upper-case in provenance."""
    upper = content_of(registry.execute("measure_geometry", BASE, ctx))
    lower = content_of(registry.execute("measure_geometry", {**BASE, "residue_a": "n409"}, ctx))
    assert lower["status"] == upper["status"] == "ok"
    assert lower["measurements"][0]["distance_a"] == upper["measurements"][0]["distance_a"] == 5.0
    assert lower["provenance"]["parameters"]["residue_a"] == "N409"


def test_a_chain_suffix_pins_the_measurement_to_that_chain(registry, ctx):
    payload = content_of(registry.execute("measure_geometry", {**BASE, "residue_a": "N409:A"}, ctx))
    assert payload["status"] == "ok"
    assert payload["provenance"]["parameters"]["chain_a"] == "A"
    assert payload["provenance"]["parameters"]["chain_b"] is None


def test_a_chain_that_is_not_in_the_file_measures_nothing(registry, ctx):
    """The suffix is passed to the geometry as a chain filter: a chain the model invents yields no distance."""
    payload = content_of(registry.execute("measure_geometry", {**BASE, "residue_a": "N409:Q"}, ctx))
    assert payload["status"] != "ok"
    assert payload["measurements"] == []


def test_the_advertised_schemas_carry_the_strings_and_none_of_the_removed_arguments(registry):
    """Computed fields (kind, wild_type_a, ...) are outputs: they must not appear as inputs."""
    by_name = {spec.name: spec.input_schema for spec in registry.specs()}
    assert set(by_name["measure_geometry"]["properties"]) == {
        "identifier", "uniprot_id", "residue_a", "residue_b", "distance_type",
    }
    assert set(by_name["evaluate_claim"]["properties"]) == {
        "identifier", "uniprot_id", "residue_a", "residue_b", "distance_type", "claim_statement",
        "relation", "claimed_distance_a", "compares_wild_type_and_mutant", "independent_support",
    }
    assert set(by_name["fetch_structure"]["properties"]) == {"identifier"}
    assert set(by_name["find_structures"]["properties"]) == {"uniprot_id", "max_results"}
    assert set(by_name["check_residue_numbering"]["properties"]) == {"uniprot_id", "wild_type", "position"}
    removed = {"kind", "wild_type_a", "position_a", "chain_a", "wild_type_b", "position_b", "chain_b",
               "tolerance_a", "include_predicted", "isoform"}
    for name in ("measure_geometry", "evaluate_claim", "fetch_structure", "get_confidence"):
        assert not (removed & set(by_name[name]["properties"])), name


# --------------------------------------------------------------------------------------------------
# structure_kind: the kind is read from the identifier, and a UniProt id is never "experimental"
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "identifier, kind",
    [
        ("4EY7", "experimental"),
        ("4ey7", "experimental"),
        ("1OGS", "experimental"),
        ("pdb_00004ey7", "experimental"),
        ("AF-P04062-F1", "predicted"),
        ("P04062", "predicted"),
        ("P10636-8", "predicted"),     # an isoform id
        ("P10636", "predicted"),
        ("Q9NZC2", "predicted"),       # TREM2
        ("A0A024R161", "predicted"),   # a 10-character accession
        ("O15350", "predicted"),
        ("AF-Q9NZC2-F1", "predicted"),
        ("", "predicted"),
    ],
)
def test_structure_kind_reads_the_identifier(identifier, kind):
    assert structure_kind(identifier) == kind


@pytest.mark.parametrize(
    "identifier",
    ["P04062", "P10636-8", "Q9NZC2", "A0A024R161", "O15350", "P02649", "P37840", "Q5S007", "P05067"],
)
def test_a_uniprot_accession_is_never_classified_experimental(identifier):
    """A prediction presented as an experimental structure would be the worst way this can fail."""
    assert structure_kind(identifier) == "predicted"
    assert FetchStructureInput.model_validate({"identifier": identifier}, strict=True).kind == "predicted"


def test_the_computed_kind_is_the_same_on_every_structure_input():
    assert MeasureGeometryInput.model_validate({**BASE, "identifier": "1OGS"}, strict=True).kind == "experimental"
    assert EvaluateClaimInput.model_validate({**CLAIM, "identifier": "pdb_00001ogs"}, strict=True).kind == (
        "experimental"
    )
    assert EvaluateClaimInput.model_validate(CLAIM, strict=True).kind == "predicted"


@pytest.mark.parametrize("tool", STRUCTURE_TOOLS)
@pytest.mark.parametrize(
    "identifier, contradicting",
    [("1OGS", "predicted"), (GBA, "experimental"), (AFDB_GBA_ENTRY, "experimental"), ("1OGS", "experimental")],
)
def test_a_kind_can_no_longer_be_supplied_at_all(registry, ctx, geo_api, tool, identifier, contradicting):
    """Not even a matching one: a second argument that could disagree with the identifier is gone."""
    args = {**full_args(tool), "identifier": identifier, "kind": contradicting}
    result = registry.execute(tool, args, ctx)
    assert (result.ok, result.error_kind) == (False, "invalid_arguments")
    assert "kind" in result.content
    assert geo_api.requests == []


def test_fetch_structure_labels_by_the_identifier(registry, ctx):
    experimental = content_of(registry.execute("fetch_structure", {"identifier": "1OGS"}, ctx))
    predicted = content_of(registry.execute("fetch_structure", {"identifier": GBA}, ctx))
    assert experimental["kind"] == "experimental"
    assert experimental["provenance"]["source"] == "RCSB PDB file service"
    assert predicted["kind"] == "predicted"
    assert predicted["provenance"]["source"] == "AlphaFold DB"
    assert "computational predictions" in predicted["notes"]


# --------------------------------------------------------------------------------------------------
# "about" uses the code's tolerance, and the model cannot widen it
# --------------------------------------------------------------------------------------------------


def test_the_default_tolerance_is_half_an_angstrom():
    assert DEFAULT_TOLERANCE_A == 0.5


@pytest.mark.parametrize(
    "claimed, verdict",
    [
        (5.0, "consistent_with"),
        (5.4, "consistent_with"),     # 0.4 away: inside 0.5
        (4.6, "consistent_with"),
        (5.6, "inconsistent_with"),   # 0.6 away: outside 0.5
        (4.4, "inconsistent_with"),
        (6.0, "inconsistent_with"),
        (8.0, "inconsistent_with"),
    ],
)
def test_about_is_judged_with_the_fixed_tolerance(registry, ctx, claimed, verdict):
    """The fixture measures N409-F370 at 5.0 A."""
    payload = content_of(registry.execute(
        "evaluate_claim", {**CLAIM, "relation": "about", "claimed_distance_a": claimed}, ctx
    ))
    assert payload["verdict"] == verdict, payload["reasons"]
    assert payload["provenance"]["parameters"]["tolerance_a"] == DEFAULT_TOLERANCE_A
    assert "+/- 0.5 A" in payload["claim_as_tested"]


@pytest.mark.parametrize("tolerance", [0.5, 2.0, 100.0, 0.0])
def test_a_model_cannot_pass_a_tolerance_even_one_that_would_turn_the_verdict(registry, ctx, geo_api, tolerance):
    """6.0 A is inconsistent with "about 5"; tolerance 2.0 would have made it consistent. Refused outright."""
    args = {**CLAIM, "relation": "about", "claimed_distance_a": 6.0, "tolerance_a": tolerance}
    result = registry.execute("evaluate_claim", args, ctx)
    assert (result.ok, result.error_kind) == (False, "invalid_arguments")
    assert "tolerance_a" in result.content
    assert geo_api.requests == []


# --------------------------------------------------------------------------------------------------
# find_structures always asks AlphaFold DB
# --------------------------------------------------------------------------------------------------


def afdb_lookups(api) -> list[str]:
    return [url for url in api.urls if "alphafold.ebi.ac.uk/api/prediction/" in url]


def test_find_structures_always_asks_alphafold_db(registry, ctx, geo_api):
    payload = content_of(registry.execute("find_structures", {"uniprot_id": GBA}, ctx))
    assert afdb_lookups(geo_api), "AlphaFold DB was never asked"
    assert any(hit["is_prediction"] for hit in payload["structures"])
    assert payload["provenance"]["parameters"]["include_predicted"] is True


def test_with_no_experimental_entry_the_alphafold_model_is_still_found(registry, ctx, geo_api):
    """The failure the trim closes: predictions switched off would read count 0 and invite not_found."""
    geo_api.rcsb_search = h.rcsb_search_result()  # no PDB entry for this accession
    payload = content_of(registry.execute("find_structures", {"uniprot_id": GBA, "max_results": 3}, ctx))
    assert payload["count"] == 1
    assert payload["structures"][0]["kind"] == "predicted"
    assert payload["structures"][0]["identifier"] == AFDB_GBA_ENTRY
    assert afdb_lookups(geo_api)


def test_count_zero_still_means_nothing_anywhere(registry, ctx, geo_api):
    """The accepted twin: when AlphaFold DB has nothing either, count 0 is the honest answer."""
    geo_api.rcsb_search = h.rcsb_search_result()
    geo_api.afdb.clear()
    payload = content_of(registry.execute("find_structures", {"uniprot_id": GBA}, ctx))
    assert payload["count"] == 0
    assert afdb_lookups(geo_api), "count 0 must come from asking, not from not asking"


@pytest.mark.parametrize("value", [False, True])
def test_include_predicted_cannot_be_passed(registry, ctx, geo_api, value):
    result = registry.execute("find_structures", {"uniprot_id": GBA, "include_predicted": value}, ctx)
    assert (result.ok, result.error_kind) == (False, "invalid_arguments")
    assert geo_api.requests == []


# --------------------------------------------------------------------------------------------------
# The numbering guard still fires through the merged fields (the tool layer's own check)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "residue_a, residue_b",
    [
        ("N370", "W100"),     # canonical 370 is F: the legacy GBA1 name
        ("N370:A", "W100"),   # a chain suffix does not route around the guard
        ("n370", "W100"),     # nor does lower case
        ("N409", "W370"),     # the second residue is checked too
        ("N409", "F99999"),   # past the end of the sequence
    ],
)
@pytest.mark.parametrize("tool", ["measure_geometry", "evaluate_claim"])
def test_a_wrong_wild_type_still_stops_the_measurement(registry, ctx, geo_api, tool, residue_a, residue_b):
    result = registry.execute(tool, {**full_args(tool), "residue_a": residue_a, "residue_b": residue_b}, ctx)
    assert result.ok is True, result.content
    payload = content_of(result)
    if tool == "evaluate_claim":
        assert payload["verdict"] == "inconclusive"
        assert payload["geometry_status"] == "numbering_failed", payload
    else:
        assert payload["status"] == "numbering_failed", payload
        assert payload["stop"] is True
        assert payload["measurements"] == []
    assert not any("/files/" in url for url in geo_api.urls), "coordinates were read past the guard"


def test_the_isoform_frame_is_checked_through_uniprot_id(registry, ctx):
    """isoform= is gone: the frame is the isoform id itself. Tau P301 is F in canonical P10636, P in P10636-8."""
    canonical = content_of(registry.execute(
        "check_residue_numbering", {"uniprot_id": h.TAU_ID, "wild_type": "P", "position": 301}, ctx
    ))
    isoform = content_of(registry.execute(
        "check_residue_numbering", {"uniprot_id": h.TAU_ISOFORM_ID, "wild_type": "P", "position": 301}, ctx
    ))
    assert (canonical["ok"], canonical["stop"]) == (False, True)
    assert canonical["found"] == "F301"
    assert isoform["ok"] is True
    assert isoform["isoform_used"] == h.TAU_ISOFORM_ID


def test_a_missing_isoform_frame_is_an_error_not_a_pass(registry, ctx):
    result = registry.execute(
        "check_residue_numbering", {"uniprot_id": "P10636-9", "wild_type": "P", "position": 301}, ctx
    )
    assert result.ok is False or content_of(result)["ok"] is False


def test_measuring_on_the_canonical_frame_with_an_isoform_position_is_refused(registry, ctx, geo_api):
    """The isoform-frame refusal through the merged residue field: P301 on canonical tau is not P."""
    payload = content_of(registry.execute(
        "measure_geometry",
        {"identifier": h.TAU_ID, "uniprot_id": h.TAU_ID, "residue_a": "P301", "residue_b": "V337"},
        ctx,
    ))
    assert payload["status"] == "numbering_failed"
    assert payload["measurements"] == []
    assert not any("/files/" in url for url in geo_api.urls)
