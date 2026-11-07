"""Agent 6's geometry (contract 14.2): the guard first, the gate after, and a range not a number.

These tests attack the piece rather than demonstrate it. What is pinned here:

* the residue-numbering guard runs **before** anything is measured, and a wrong wild-type letter stops the
  run with no coordinate file even fetched;
* a measurement counts only when both residues have pLDDT >= 70; pLDDT below 50, or a missing confidence
  value, forces the whole claim to be inconclusive however good the other copies look;
* a distance across chains or across possible domains needs PAE <= 10 A and ipTM >= 0.6, which this
  version cannot obtain, so such a distance is never silently counted;
* every chain copy and every model is measured and the range is reported;
* an experimental entry's B-factor column is never relabelled pLDDT (two of the fixture's B-factors are
  below 50 on purpose: if they were read as pLDDT the measurement would be thrown away);
* coordinates are read only from a file the store fetched, never from a path anyone supplies.
"""
from __future__ import annotations

import logging

import pytest

from bioagents.llm.errors import LLMBadRequestError
from bioagents.structure.geometry import (
    AFDB_COMPLEX_NOTE,
    B_FACTOR_NOTE,
    DEFAULT_THRESHOLDS,
    MAX_MODELS,
    PAE_UNAVAILABLE_NOTE,
    PREDICTION_NOTE,
    ConfidenceThresholds,
    CoordinateFileError,
    ResidueTarget,
    StructureFileStore,
    gate_measurement,
    get_confidence,
    interface_contacts,
    load_structure,
    measure_geometry,
    summarise_range,
)
from bioagents.structure.sources import find_structures
from bioagents.structure.numbering import STOP_MESSAGE
from bioagents.steplog import MemorySink, StepLogger

from . import coords as c
from . import helpers as h
from .conftest import (
    AFDB_CHAIN_A,
    AFDB_GBA_ENTRY,
    AFDB_GBA_PDB_URL,
    PDB_CHAIN_A,
    RCSB_1OGS_FILE_URL,
    FakeStore,
    RefusingStore,
)

GBA = h.GBA_ID
N409 = ResidueTarget(wild_type="N", uniprot_position=409)
F370 = ResidueTarget(wild_type="F", uniprot_position=370)
W100 = ResidueTarget(wild_type="W", uniprot_position=100)
Y500 = ResidueTarget(wild_type="Y", uniprot_position=500)
# The same two residues, each pinned to one chain: that is how a cross-chain claim is asked for.
N409_A = ResidueTarget(wild_type="N", uniprot_position=409, chain="A")
F370_B = ResidueTarget(wild_type="F", uniprot_position=370, chain="B")

# Author numbering of 1OGS (UniProt position - 39).
AUTHOR = {409: 370, 370: 331, 100: 61, 500: 461}


def measure(http, store, **kwargs):
    """measure_geometry with the GBA1 defaults, so each test states only what it is attacking."""
    settings = {
        "uniprot_id": GBA,
        "kind": store.hit.kind,
        "identifier": store.hit.identifier,
        "target_a": N409,
        "target_b": F370,
    }
    settings.update(kwargs)
    return measure_geometry(http, store, **settings)


# --------------------------------------------------------------------------------------------------
# Reading a coordinate file: every refusal is a clean error, never a guess
# --------------------------------------------------------------------------------------------------


def test_a_missing_coordinate_file_is_refused_with_the_fix(tmp_path):
    with pytest.raises(CoordinateFileError) as excinfo:
        load_structure(tmp_path / "never-fetched.cif")
    assert "fetch the structure first" in str(excinfo.value)


def test_an_empty_coordinate_file_is_refused(tmp_path):
    path = tmp_path / "empty.cif"
    path.write_text("", encoding="utf-8")
    with pytest.raises(CoordinateFileError, match="empty"):
        load_structure(path)


def test_a_file_bigger_than_the_reader_limit_is_refused_before_parsing(tmp_path):
    path = tmp_path / "big.pdb"
    path.write_text(c.pdb_text([{"A": AFDB_CHAIN_A}]), encoding="utf-8")
    with pytest.raises(CoordinateFileError, match="reader limit"):
        load_structure(path, max_bytes=10)


def test_malformed_coordinates_are_a_bad_request_not_a_crash(tmp_path):
    path = tmp_path / "junk.cif"
    path.write_text("this is not a coordinate file at all\n", encoding="utf-8")
    with pytest.raises(CoordinateFileError) as excinfo:
        load_structure(path)
    message = str(excinfo.value)
    assert "junk.cif" in message
    assert "Traceback" not in message
    # A malformed file is the caller's problem, not something to retry against the server.
    assert isinstance(excinfo.value, LLMBadRequestError)


def test_a_file_whose_model_holds_nothing_is_refused(tmp_path):
    path = tmp_path / "nomodel.cif"
    path.write_text("data_EMPTY\n#\n_entry.id EMPTY\n", encoding="utf-8")
    with pytest.raises(CoordinateFileError, match="no model"):
        load_structure(path)


@pytest.mark.parametrize("file_format", ["pdb", "mmcif"])
def test_both_formats_round_trip_with_their_b_factor_column(tmp_path, file_format):
    """The fixture writer and gemmi agree, so a later assertion about pLDDT means what it says."""
    path = tmp_path / ("x.pdb" if file_format == "pdb" else "x.cif")
    path.write_text(c.text_for([{"A": AFDB_CHAIN_A}], file_format), encoding="utf-8")
    structure = load_structure(path)
    assert len(structure) == 1
    chain = structure[0]["A"]
    assert sorted(residue.seqid.num for residue in chain) == [100, 370, 409, 500]
    by_number = {residue.seqid.num: residue for residue in chain}
    assert by_number[409].name == "ASN"
    assert round(by_number[500][0].b_iso, 1) == 40.0


# --------------------------------------------------------------------------------------------------
# The numbering guard runs before anything is measured (contract 14.1 and 14.2)
# --------------------------------------------------------------------------------------------------


def test_a_wrong_wild_type_letter_stops_the_run_with_nothing_measured(geo_http):
    """Tau "P301L" is 2N4R numbering: canonical P10636 position 301 is F, so no measurement may happen."""
    refusing = RefusingStore()
    report = measure_geometry(
        geo_http, refusing,
        uniprot_id=h.TAU_ID, kind="predicted", identifier="AF-P10636-F1",
        target_a=ResidueTarget(wild_type="P", uniprot_position=301),
        target_b=ResidueTarget(wild_type="A", uniprot_position=350),
    )
    assert report.status == "numbering_failed"
    assert (report.stop, report.forces_inconclusive) == (True, True)
    assert report.message == STOP_MESSAGE
    assert report.measurements == []
    assert report.distance_range is None
    assert report.confidence is None
    assert refusing.calls == [], "the coordinate file was fetched before the guard passed"
    assert any("P301" in reason and "F301" in reason for reason in report.reasons)


def test_the_guard_failure_names_the_numbering_frame_that_would_work(geo_http):
    """GBA1 "N370S" is really N409S: the report must point at 409 instead of measuring 370."""
    report = measure_geometry(
        geo_http, RefusingStore(), uniprot_id=GBA, kind="predicted", identifier=AFDB_GBA_ENTRY,
        target_a=ResidueTarget(wild_type="N", uniprot_position=370), target_b=W100,
    )
    assert report.status == "numbering_failed"
    frames = [frame for check in report.numbering for frame in check.candidate_frames]
    assert any("position 409 is N (matches)" in frame for frame in frames)


def test_the_apoe_legacy_position_also_stops_the_run(geo_http):
    """APOE "C112R" is really C130R (an 18-residue signal peptide)."""
    report = measure_geometry(
        geo_http, RefusingStore(), uniprot_id=h.APOE_ID, kind="predicted", identifier="AF-P02649-F1",
        target_a=ResidueTarget(wild_type="C", uniprot_position=112),
        target_b=ResidueTarget(wild_type="S", uniprot_position=112 + 18),
    )
    assert report.status == "numbering_failed"
    frames = [frame for check in report.numbering for frame in check.candidate_frames]
    assert any("position 130 is C (matches)" in frame for frame in frames)


def test_the_same_claim_measures_once_the_right_isoform_is_named(geo_http, store):
    """P301 exists in P10636-8 (441 aa), so the identical claim is measurable in that frame.

    The model named here must be the isoform's own one: AlphaFold DB serves AF-P10636-8-F1 (441 aa,
    residue 301 = P) next to the canonical AF-P10636-F1 (758 aa, residue 301 = F), and only the first is
    numbered in the frame the guard checked.
    """
    tau = store(
        [{"A": [c.aa("P", 301, x=0.0, b=90.0), c.aa("A", 350, x=4.0, b=90.0)]}],
        identifier="AF-P10636-8-F1",
    )
    report = measure_geometry(
        geo_http, tau,
        uniprot_id=h.TAU_ISOFORM_ID, kind="predicted", identifier="AF-P10636-8-F1",
        target_a=ResidueTarget(wild_type="P", uniprot_position=301),
        target_b=ResidueTarget(wild_type="A", uniprot_position=350),
    )
    assert report.status == "ok"
    assert [check.ok for check in report.numbering] == [True, True]
    assert report.uniprot_id == h.TAU_ISOFORM_ID
    assert tau.calls == [
        {"kind": "predicted", "identifier": "AF-P10636-8-F1", "uniprot_id": h.TAU_ISOFORM_ID}
    ]
    assert report.usable_measurements == 1


def test_an_isoform_frame_measured_in_the_canonical_model_is_refused(geo_http, store):
    """The frame the guard checked must be the frame the coordinates use, letters or no letters.

    `P10636-8` is the 441-aa 2N4R frame; `AF-P10636-F1` is the 758-aa canonical model. Residues 350 and
    400 are filler in both sequences, so the coordinates' own residue letters cannot catch the swap: only
    comparing the frames can. Agent 7 hands MAPT over in exactly this isoform frame (contract 17.7).
    """
    tau = store(
        [{"A": [c.aa("A", 350, x=0.0, b=90.0), c.aa("A", 400, x=3.0, b=90.0)]}],
        identifier="AF-P10636-F1",
    )
    report = measure_geometry(
        geo_http, tau,
        uniprot_id=h.TAU_ISOFORM_ID, kind="predicted", identifier="AF-P10636-F1",
        target_a=ResidueTarget(wild_type="A", uniprot_position=350),
        target_b=ResidueTarget(wild_type="A", uniprot_position=400),
    )
    assert report.status == "frame_mismatch"
    assert report.forces_inconclusive is True
    assert report.measurements == []
    assert report.distance_range is None
    assert [check.ok for check in report.numbering] == [True, True], "the guard itself passed: 350/400 are A"
    reason = " ".join(report.reasons)
    assert h.TAU_ISOFORM_ID in reason and "AF-P10636-F1" in reason
    assert "AF-P10636-8-F1" in reason, "the refusal must name the model that would be right"


def test_the_canonical_frame_measured_in_an_isoform_model_is_refused(geo_http, store):
    """The mismatch is refused in both directions: canonical positions in an isoform model too."""
    tau = store(
        [{"A": [c.aa("A", 350, x=0.0, b=90.0), c.aa("A", 400, x=3.0, b=90.0)]}],
        identifier="AF-P10636-8-F1",
    )
    report = measure_geometry(
        geo_http, tau,
        uniprot_id=h.TAU_ID, kind="predicted", identifier="AF-P10636-8-F1",
        target_a=ResidueTarget(wild_type="A", uniprot_position=350),
        target_b=ResidueTarget(wild_type="A", uniprot_position=400),
    )
    assert report.status == "frame_mismatch"
    assert report.forces_inconclusive is True
    assert "AF-P10636-8-F1" in " ".join(report.reasons)


def test_a_predicted_identifier_that_is_not_an_entry_id_is_not_treated_as_a_frame(geo_http, store):
    """An identifier the frame rule cannot read must not crash the run or refuse it.

    `AF-ABC-F1` is shaped like an entry id but "ABC" is no UniProt accession, so it says nothing about
    any numbering frame: the existing "not named after P04062" warning is the right answer, not an
    exception out of `split_accession`.
    """
    predicted = store([{"A": AFDB_CHAIN_A}], identifier="AF-ABC-F1")
    report = measure(geo_http, predicted, identifier="AF-ABC-F1")
    assert report.status == "ok"
    assert any("is not named after P04062" in warning for warning in report.warnings)


def test_an_isoform_accession_is_refused_for_an_experimental_entry(geo_http, store):
    """SIFTS maps onto the canonical sequence, so an isoform position cannot be placed in a PDB entry."""
    entry = store(
        [{"A": [c.aa("A", 350, x=0.0, b=25.0), c.aa("A", 400, x=3.0, b=25.0)]}],
        kind="experimental", identifier="1OGS",
    )
    report = measure_geometry(
        geo_http, entry,
        uniprot_id=h.TAU_ISOFORM_ID, kind="experimental", identifier="1OGS",
        target_a=ResidueTarget(wild_type="A", uniprot_position=350),
        target_b=ResidueTarget(wild_type="A", uniprot_position=400),
    )
    assert report.status == "frame_mismatch"
    assert report.forces_inconclusive is True
    assert report.measurements == []
    reason = " ".join(report.reasons)
    assert "all_isoforms" in reason, "the refusal must say which endpoint is missing"
    assert h.TAU_ID in reason, "and which accession to ask with instead"


def test_the_model_find_structures_offers_for_an_isoform_is_the_one_that_measures(geo_http, geo_api, store):
    """The refusal above must not be a dead end: the listed model is the one the frame check accepts.

    `find_structures("P10636-8")` asks AlphaFold DB for that isoform's own entry (AF-P10636-8-F1, which
    the live API serves), so the caller can discover the model the refusal tells it to name.
    """
    geo_api.afdb[h.TAU_ISOFORM_ID] = [
        h.afdb_item(
            "AF-P10636-8-F1",
            pdb_url="https://alphafold.ebi.ac.uk/files/AF-P10636-8-F1-model_v6.pdb",
            latest_version=6,
        )
    ]
    listed = find_structures(geo_http, h.TAU_ISOFORM_ID, include_predicted=True, max_results=5)
    offered = [hit for hit in listed if hit.kind == "predicted"]
    assert [hit.identifier for hit in offered] == ["AF-P10636-8-F1"]

    tau = store(
        [{"A": [c.aa("P", 301, x=0.0, b=90.0), c.aa("A", 350, x=4.0, b=90.0)]}],
        identifier=offered[0].identifier,
    )
    report = measure_geometry(
        geo_http, tau,
        uniprot_id=h.TAU_ISOFORM_ID, kind="predicted", identifier=offered[0].identifier,
        target_a=ResidueTarget(wild_type="P", uniprot_position=301),
        target_b=ResidueTarget(wild_type="A", uniprot_position=350),
    )
    assert report.status == "ok", report.reasons
    assert report.usable_measurements == 1


def test_the_canonical_accession_still_measures_in_its_own_model(geo_http, store):
    """The accepted twin: naming the model of the checked frame measures exactly as before."""
    tau = store(
        [{"A": [c.aa("F", 301, x=0.0, b=90.0), c.aa("A", 350, x=4.0, b=90.0)]}],
        identifier="AF-P10636-F1",
    )
    report = measure_geometry(
        geo_http, tau,
        uniprot_id=h.TAU_ID, kind="predicted", identifier="AF-P10636-F1",
        target_a=ResidueTarget(wild_type="F", uniprot_position=301),
        target_b=ResidueTarget(wild_type="A", uniprot_position=350),
    )
    assert report.status == "ok"
    assert report.usable_measurements == 1
    assert report.distance_range is not None and report.distance_range.min_a == 4.0


def test_the_guard_is_logged_as_its_own_step_with_inputs_and_outcome(geo_http):
    """Rule 6: the guard is a step, with what it was asked and what it answered."""
    sink = MemorySink()
    logger = StepLogger("run-guard", [sink])
    measure_geometry(
        geo_http, RefusingStore(), uniprot_id=GBA, kind="predicted", identifier=AFDB_GBA_ENTRY,
        target_a=ResidueTarget(wild_type="N", uniprot_position=370), target_b=W100,
        step_logger=logger,
    )
    step = next(record for record in sink.records if record.name == "check_residue_numbering")
    assert step.kind == "guard"
    assert step.inputs["uniprot_id"] == GBA
    assert step.inputs["residues"] == ["N370", "W100"]
    assert step.inputs["release"] == h.UNIPROT_RELEASE
    assert step.output["ok"] is False
    assert step.output["failures"]
    assert step.duration_ms >= 0


def test_two_identical_residues_are_not_a_claim(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}])
    with pytest.raises(ValueError, match="different positions"):
        measure(geo_http, predicted, target_a=N409, target_b=N409)


@pytest.mark.parametrize("letter", ["Z", "X", "B", "J"])
def test_a_residue_target_must_be_a_standard_amino_acid(letter):
    with pytest.raises(ValueError, match="standard amino-acid"):
        ResidueTarget(wild_type=letter, uniprot_position=409)


@pytest.mark.parametrize("position", [0, -1, 100_001])
def test_a_residue_target_position_is_range_checked(position):
    with pytest.raises(ValueError):
        ResidueTarget(wild_type="N", uniprot_position=position)


# --------------------------------------------------------------------------------------------------
# The confidence gate, as a table (contract 14.2's numbers, exactly)
# --------------------------------------------------------------------------------------------------


def test_the_default_thresholds_are_the_numbers_the_contract_states():
    assert DEFAULT_THRESHOLDS.min_plddt == 70.0
    assert DEFAULT_THRESHOLDS.very_low_plddt == 50.0
    assert DEFAULT_THRESHOLDS.high_plddt == 90.0
    assert DEFAULT_THRESHOLDS.max_pae_a == 10.0
    assert DEFAULT_THRESHOLDS.min_iptm == 0.6
    assert DEFAULT_THRESHOLDS.high_iptm == 0.8


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"min_plddt": 40.0}, "very_low <= min <= high"),
        ({"high_plddt": 60.0}, "very_low <= min <= high"),
        ({"min_iptm": 0.9}, "min_iptm must not exceed"),
    ],
)
def test_incoherent_thresholds_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        ConfidenceThresholds(**overrides)


def test_thresholds_are_closed_and_frozen():
    with pytest.raises(ValueError):
        ConfidenceThresholds(min_pldt=70.0)  # a typo must not silently become a new field
    thresholds = ConfidenceThresholds()
    with pytest.raises(ValueError):
        thresholds.min_plddt = 10.0


@pytest.mark.parametrize(
    "case, kwargs, counts, forces",
    [
        ("both high, same chain", {"confidence_a": 95.0, "confidence_b": 92.0}, True, False),
        ("exactly at the 70 threshold", {"confidence_a": 70.0, "confidence_b": 70.0}, True, False),
        ("a hair below 70", {"confidence_a": 69.9, "confidence_b": 95.0}, False, False),
        ("exactly at 50", {"confidence_a": 50.0, "confidence_b": 95.0}, False, False),
        ("a hair below 50 forces", {"confidence_a": 49.9, "confidence_b": 95.0}, False, True),
        ("no pLDDT for A forces", {"confidence_a": None, "confidence_b": 95.0}, False, True),
        ("no pLDDT for B forces", {"confidence_a": 95.0, "confidence_b": None}, False, True),
    ],
)
def test_the_plddt_gate_on_one_distance(case, kwargs, counts, forces):
    passed, reasons, forced = gate_measurement(
        is_prediction=True, same_chain=True, sequence_separation=1, pae_a=None, iptm=None,
        thresholds=DEFAULT_THRESHOLDS, **kwargs,
    )
    assert (passed, forced) == (counts, forces), (case, reasons)
    assert counts or reasons, "a refusal must say why"


@pytest.mark.parametrize(
    "same_chain, separation, pae_a, iptm, counts",
    [
        (False, None, None, None, False),      # across chains with no PAE or ipTM: never counted
        (False, None, 5.0, 0.9, True),         # the numbers the contract asks for
        (False, None, 10.0, 0.6, True),        # exactly on both thresholds
        (False, None, 10.1, 0.9, False),       # PAE too high
        (False, None, 5.0, 0.59, False),       # ipTM too low
        (True, 51, None, None, False),         # far apart in sequence: possibly two domains
        (True, 50, None, None, True),          # just inside the same-domain window
        (True, 309, 5.0, 0.9, True),           # inter-domain is allowed once PAE and ipTM exist
    ],
)
def test_the_cross_chain_and_inter_domain_gate(same_chain, separation, pae_a, iptm, counts):
    passed, reasons, forced = gate_measurement(
        is_prediction=True, same_chain=same_chain, sequence_separation=separation,
        confidence_a=95.0, confidence_b=95.0, pae_a=pae_a, iptm=iptm, thresholds=DEFAULT_THRESHOLDS,
    )
    assert passed is counts, reasons
    assert forced is False
    if not counts and pae_a is None:
        assert any("PAE" in reason and "ipTM" in reason for reason in reasons)


def test_an_experimental_b_factor_never_goes_through_the_plddt_gate():
    """A B-factor of 12 is a well-ordered atom, not "very low confidence"; the gate must not read it."""
    passed, reasons, forced = gate_measurement(
        is_prediction=False, same_chain=False, sequence_separation=None,
        confidence_a=12.0, confidence_b=None, pae_a=None, iptm=None, thresholds=DEFAULT_THRESHOLDS,
    )
    assert (passed, reasons, forced) == (True, [], False)


def test_a_stricter_threshold_set_is_honoured():
    strict = ConfidenceThresholds(min_plddt=88.0)
    passed, reasons, _ = gate_measurement(
        is_prediction=True, same_chain=True, sequence_separation=1, confidence_a=85.0,
        confidence_b=99.0, pae_a=None, iptm=None, thresholds=strict,
    )
    assert passed is False
    assert any("88" in reason for reason in reasons)


def test_a_range_of_nothing_is_none_not_zero():
    assert summarise_range([]) is None
    one = summarise_range([5.0])
    assert (one.n, one.min_a, one.max_a, one.spread_a) == (1, 5.0, 5.0, 0.0)


# --------------------------------------------------------------------------------------------------
# measure_geometry on a predicted model
# --------------------------------------------------------------------------------------------------


def test_a_confident_intra_chain_distance_is_measured_with_its_plddt(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}])
    report = measure(geo_http, predicted)
    assert report.status == "ok"
    assert report.usable_measurements == 1
    assert report.forces_inconclusive is False
    measurement = report.measurements[0]
    assert measurement.distance_a == 5.0
    assert measurement.counts is True
    assert measurement.confidence_metric == "plddt"
    assert (measurement.confidence_a, measurement.confidence_b) == (95.0, 92.0)
    assert (measurement.pae_a, measurement.iptm) == (None, None)
    assert measurement.same_chain is True
    assert measurement.sequence_separation == 39
    assert report.distance_range.min_a == report.distance_range.max_a == 5.0
    assert report.evidence_tier == "computational_prediction"
    assert report.structure_identity_tier == "database"


def test_every_measured_distance_carries_both_residues_confidence(geo_http, store):
    """Contract 14: "report confidence next to every measured distance", including excluded ones."""
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=60.0)}])
    report = measure(geo_http, predicted, target_a=N409_A, target_b=F370_B)
    assert report.measurements
    for measurement in report.measurements:
        assert measurement.confidence_a is not None
        assert measurement.confidence_b is not None
        assert measurement.confidence_metric == "plddt"
    assert report.confidence.metric == "plddt"
    assert report.confidence.plddt_available is True


def test_a_predicted_models_confidence_block_says_pae_and_iptm_are_missing(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}])
    report = measure(geo_http, predicted)
    confidence = report.confidence
    assert (confidence.pae_available, confidence.iptm_available) == (False, False)
    assert (confidence.pae_a, confidence.iptm) == (None, None)
    assert PREDICTION_NOTE in confidence.notes
    assert PAE_UNAVAILABLE_NOTE in confidence.notes
    assert B_FACTOR_NOTE not in confidence.notes


def test_a_plddt_below_fifty_forces_inconclusive_however_good_the_other_copy(geo_http, store):
    """Chain A is pLDDT 95 and satisfies anything; chain B's residue is a pLDDT 40 tail."""
    chain_b = [c.aa("N", 409, x=100.0, b=95.0), c.aa("F", 370, x=105.0, b=40.0)]
    predicted = store([{"A": AFDB_CHAIN_A, "B": chain_b}])
    report = measure(geo_http, predicted)
    assert report.status == "ok"
    assert report.forces_inconclusive is True
    counted = [measurement for measurement in report.measurements if measurement.counts]
    assert len(counted) == 1, "chain A still counts, but the claim is forced inconclusive anyway"
    low = next(measurement for measurement in report.measurements if not measurement.counts)
    assert any("very low confidence" in reason for reason in low.excluded_because)


def test_a_plddt_between_fifty_and_seventy_is_not_evidence_but_does_not_force(geo_http, store):
    chain = [c.aa("N", 409, x=0.0, b=65.0), c.aa("F", 370, x=5.0, b=95.0)]
    report = measure(geo_http, store([{"A": chain}]))
    assert report.status == "ok"
    assert report.usable_measurements == 0
    assert report.forces_inconclusive is False
    assert any("below the required 70" in reason for reason in report.measurements[0].excluded_because)


def test_a_residue_with_no_heavy_atoms_yields_no_distance_at_all(geo_http, store):
    """A residue reduced to a hydrogen is not measurable: nothing is invented for it."""
    chain = [
        c.aa("N", 409, atoms=[c.Atom("H", 0.0, 0.0, 0.0, 90.0)]),
        c.aa("F", 370, x=5.0, b=95.0),
    ]
    report = measure(geo_http, store([{"A": chain}]))
    assert report.measurements == []
    assert report.distance_range is None
    assert report.distance_range_counted is None
    assert report.usable_measurements == 0


def test_an_inter_domain_distance_is_not_counted_without_pae(geo_http, store):
    """409 and 100 are 309 apart in sequence: a predicted model's relative placement needs PAE and ipTM."""
    report = measure(geo_http, store([{"A": AFDB_CHAIN_A}]), target_b=W100)
    assert report.status == "ok"
    assert report.usable_measurements == 0
    measurement = report.measurements[0]
    assert measurement.same_chain is True
    assert measurement.distance_a == 30.0, "the distance is still reported, it just is not evidence"
    assert measurement.counts is False
    assert any("PAE" in reason and "ipTM" in reason for reason in measurement.excluded_because)
    assert any("domains" in reason for reason in measurement.excluded_because)


def test_a_cross_chain_distance_is_never_silently_counted(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=60.0)}])
    report = measure(geo_http, predicted, target_a=N409_A, target_b=F370_B)
    assert report.status == "ok"
    assert report.usable_measurements == 0
    measurement = report.measurements[0]
    assert measurement.same_chain is False
    assert measurement.counts is False
    assert any("spans chains" in reason for reason in measurement.excluded_because)
    assert report.requires_independent_literature_support is True


def test_a_predicted_complex_carries_the_app_klk11_warning(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=60.0)}])
    report = measure(geo_http, predicted, target_a=N409_A, target_b=F370_B)
    assert AFDB_COMPLEX_NOTE in report.warnings
    assert any("not evidence on its own" in warning for warning in report.warnings)


def test_every_chain_copy_is_measured_and_the_range_is_reported(geo_http, store):
    """Two copies, 5 A and 20 A apart: one number would hide the disagreement."""
    chain_b = [c.aa("N", 409, x=100.0, b=95.0), c.aa("F", 370, x=120.0, b=92.0)]
    report = measure(geo_http, store([{"A": AFDB_CHAIN_A, "B": chain_b}]))
    assert len(report.measurements) == 2
    assert {measurement.chain_a for measurement in report.measurements} == {"A", "B"}
    assert (report.distance_range.min_a, report.distance_range.max_a) == (5.0, 20.0)
    assert report.distance_range.n == 2
    assert report.distance_range.spread_a == 15.0
    assert report.distance_range_counted.n == 2


def test_every_model_of_an_ensemble_is_measured(geo_http, store):
    models = [
        {"A": AFDB_CHAIN_A},
        {"A": [c.aa("N", 409, x=0.0, b=95.0), c.aa("F", 370, x=7.0, b=92.0)]},
        {"A": [c.aa("N", 409, x=0.0, b=95.0), c.aa("F", 370, x=9.0, b=92.0)]},
    ]
    report = measure(geo_http, store(models))
    assert report.models_measured == [1, 2, 3]
    assert report.distance_range.n == 3
    assert (report.distance_range.min_a, report.distance_range.max_a) == (5.0, 9.0)
    assert report.distance_range.mean_a == 7.0


def test_an_ensemble_past_the_model_cap_says_so(geo_http, store):
    models = [
        {"A": [c.aa("N", 409, x=0.0, b=95.0), c.aa("F", 370, x=5.0 + index / 10, b=92.0)]}
        for index in range(MAX_MODELS + 5)
    ]
    report = measure(geo_http, store(models))
    assert len(report.models_measured) == MAX_MODELS
    assert any(f"only the first {MAX_MODELS}" in warning for warning in report.warnings)


def test_a_position_missing_from_the_model_is_not_observed(geo_http, store):
    predicted = store([{"A": [c.aa("N", 409, x=0.0, b=95.0)]}])  # 370 is simply not there
    report = measure(geo_http, predicted)
    assert report.status == "not_observed"
    assert report.forces_inconclusive is True
    assert report.measurements == []
    assert any("not modelled" in reason for reason in report.reasons)


def test_a_file_holding_a_different_residue_than_uniprot_stops_the_measurement(geo_http, store):
    """UniProt says 409 is N and the guard passed; the model has S there, so nothing may be measured."""
    predicted = store([{"A": [c.aa("S", 409, x=0.0, b=95.0), c.aa("F", 370, x=5.0, b=92.0)]}])
    report = measure(geo_http, predicted)
    assert report.status == "residue_mismatch"
    assert report.forces_inconclusive is True
    assert report.measurements == []
    assert any("has S there, not N" in reason for reason in report.reasons)


def test_naming_a_chain_that_does_not_hold_the_pair_measures_nothing(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}])
    report = measure(
        geo_http, predicted,
        target_a=ResidueTarget(wild_type="N", uniprot_position=409, chain="A"),
        target_b=ResidueTarget(wild_type="F", uniprot_position=370, chain="Z"),
    )
    assert report.status in ("no_pair", "residue_not_in_structure")
    assert report.forces_inconclusive is True
    assert report.measurements == []


def test_a_model_named_after_another_protein_is_flagged(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}], identifier="AF-P10636-F1")
    report = measure(geo_http, predicted, identifier="AF-P10636-F1")
    assert any("is not named after P04062" in warning for warning in report.warnings)


@pytest.mark.parametrize(
    "distance_type, expected",
    [("ca", 10.0), ("closest_heavy_atom", 4.0), ("centroid", 7.0)],
)
def test_each_distance_type_measures_what_it_says(geo_http, store, distance_type, expected):
    chain = [
        c.side_chain("N", 409, ca=(0.0, 0.0, 0.0), cb=(3.0, 0.0, 0.0), b=95.0),
        c.side_chain("F", 370, ca=(10.0, 0.0, 0.0), cb=(7.0, 0.0, 0.0), b=92.0),
    ]
    report = measure(geo_http, store([{"A": chain}]), distance_type=distance_type)
    assert report.distance_type == distance_type
    assert report.measurements[0].distance_a == expected


def test_the_measurement_step_is_logged_with_its_inputs_and_what_it_returned(geo_http, store):
    sink = MemorySink()
    report = measure(geo_http, store([{"A": AFDB_CHAIN_A}]), step_logger=StepLogger("run-geo", [sink]))
    assert report.status == "ok"
    names = [record.name for record in sink.records]
    assert names == ["check_residue_numbering", "measure_distances"]
    step = sink.records[-1]
    assert step.kind == "tool"
    assert step.inputs == {"pairs": 1, "models": 1, "distance_type": "closest_heavy_atom"}
    assert step.output == {"measured": 1, "counted": 1}
    assert step.duration_ms >= 0


# --------------------------------------------------------------------------------------------------
# measure_geometry on an experimental structure: a B-factor is not a pLDDT
# --------------------------------------------------------------------------------------------------


def test_an_experimental_structure_is_measured_through_sifts_and_counts(geo_http, store):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert report.status == "ok"
    assert report.usable_measurements == 1
    measurement = report.measurements[0]
    assert measurement.distance_a == 5.0
    assert measurement.label_a == f"A:N{AUTHOR[409]}"
    assert measurement.label_b == f"A:F{AUTHOR[370]}"
    assert measurement.counts is True


def test_a_low_b_factor_is_not_a_low_plddt(geo_http, store):
    """Both fixture B-factors are below 50. Read as pLDDT they would force inconclusive; they must not be."""
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    measurement = report.measurements[0]
    assert measurement.confidence_metric == "b_factor"
    assert (measurement.confidence_a, measurement.confidence_b) == (25.0, 18.0)
    assert measurement.counts is True
    assert report.forces_inconclusive is False
    assert report.confidence.metric == "b_factor"
    assert report.confidence.plddt_available is False
    assert report.confidence.notes == [B_FACTOR_NOTE]
    assert "NOT" in B_FACTOR_NOTE and "pLDDT" in B_FACTOR_NOTE


def test_an_experimental_entrys_identity_and_resolution_travel_with_the_measurement(geo_http, store):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert report.identifier == "1OGS"
    assert report.kind == "experimental"
    assert report.confidence.resolution_a == 2.0
    assert report.confidence.method == "X-RAY DIFFRACTION"
    assert report.structure_identity_tier == "database"
    assert report.evidence_tier == "computational_prediction"


def test_an_experimental_result_never_claims_to_be_the_best_structure(geo_http, store):
    """Contract 14.5: one named entry is not "the best available structure"."""
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert any("not necessarily the best structure available" in warning for warning in report.warnings)
    assert any("find_structures" in warning for warning in report.warnings)


def test_an_entry_with_no_resolution_says_the_precision_is_unknown(geo_http, store):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental", resolution_a=None, method="EM")
    report = measure(geo_http, experimental)
    assert any("reports no resolution" in warning for warning in report.warnings)


def test_an_unobserved_residue_forces_inconclusive(geo_http, geo_api, store):
    geo_api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing(
        "1ogs", "A", [(370, "ASN", 0.0), (331, "PHE", 1.0)]
    )
    geo_api.pdbe_residues[("1ogs", "B")] = h.pdbe_residue_listing(
        "1ogs", "B", [(370, "ASN", 0.0), (331, "PHE", 1.0)]
    )
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert report.status == "not_observed"
    assert report.forces_inconclusive is True
    assert report.measurements == []
    assert any("not observed" in reason for reason in report.reasons)


def test_pdbe_silence_about_a_residue_is_inconclusive_not_trust(geo_http, geo_api, store):
    geo_api.pdbe_residues.clear()  # the residue listing 404s, so the identity is unconfirmed
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert report.forces_inconclusive is True
    assert report.measurements == []
    assert any("unconfirmed" in reason for reason in report.reasons)


def test_sifts_disagreeing_with_uniprot_stops_the_measurement(geo_http, geo_api, store):
    for chain in ("A", "B"):
        geo_api.pdbe_residues[("1ogs", chain)] = h.pdbe_residue_listing(
            "1ogs", chain, [(370, "SER", 1.0), (331, "PHE", 1.0)]
        )
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert report.forces_inconclusive is True
    assert report.measurements == []
    assert any("SIFTS reports S there, not N" in reason for reason in report.reasons)


def test_coordinates_disagreeing_with_sifts_stop_the_measurement(geo_http, store):
    swapped = [c.aa("S", AUTHOR[409], x=0.0, b=25.0), c.aa("F", AUTHOR[370], x=5.0, b=18.0)]
    experimental = store(
        [{"A": swapped, "B": c.shift(swapped, dx=40.0)}], kind="experimental"
    )
    report = measure(geo_http, experimental)
    assert report.status == "residue_mismatch"
    assert report.forces_inconclusive is True
    assert any("the coordinates have S" in reason for reason in report.reasons)


def test_a_position_outside_the_modelled_construct_is_not_in_the_structure(geo_http, geo_api, store):
    geo_api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", GBA, [])
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = measure(geo_http, experimental)
    assert report.status == "residue_not_in_structure"
    assert report.forces_inconclusive is True
    assert any("not present in this structure at all" in reason for reason in report.reasons)


def test_both_experimental_copies_are_measured(geo_http, store):
    experimental = store(
        [{"A": PDB_CHAIN_A, "B": c.shift(PDB_CHAIN_A, dx=40.0)}], kind="experimental"
    )
    report = measure(geo_http, experimental)
    assert len(report.measurements) == 2
    assert {measurement.chain_a for measurement in report.measurements} == {"A", "B"}
    assert report.distance_range.n == 2


# --------------------------------------------------------------------------------------------------
# The coordinate-file store: the only door coordinates come through
# --------------------------------------------------------------------------------------------------


def test_the_store_downloads_once_and_reuses_the_file(geo_http, geo_api, tmp_path):
    files = StructureFileStore(geo_http, tmp_path / "server-files")
    hit, path = files.resolve("predicted", GBA)
    again_hit, again_path = files.resolve("predicted", GBA)
    assert (hit.identifier, path) == (again_hit.identifier, again_path)
    assert path.read_text(encoding="utf-8").startswith("ATOM")
    assert geo_api.urls.count(AFDB_GBA_PDB_URL) == 1


def test_the_store_writes_only_inside_the_server_side_directory(geo_http, tmp_path):
    destination = tmp_path / "server-files"
    files = StructureFileStore(geo_http, destination)
    _hit, path = files.resolve("experimental", "1OGS", uniprot_id=GBA)
    assert path.parent == destination.resolve()
    assert path.name == "1OGS_v1.3.cif"


def test_the_store_refetches_a_file_that_vanished(geo_http, geo_api, tmp_path):
    files = StructureFileStore(geo_http, tmp_path / "server-files")
    _hit, path = files.resolve("predicted", GBA)
    path.unlink()
    _again, again_path = files.resolve("predicted", GBA)
    assert again_path.is_file()
    assert geo_api.urls.count(AFDB_GBA_PDB_URL) == 2


@pytest.mark.parametrize(
    "kind, identifier",
    [
        ("experimental", "../../etc/passwd"),
        ("experimental", "/etc/passwd"),
        ("predicted", "../../etc/passwd"),
        ("predicted", "file:///etc/passwd"),
        ("experimental", "1ogs.cif;rm -rf /"),
    ],
)
def test_no_identifier_can_become_a_path_of_its_own(geo_http, geo_api, tmp_path, kind, identifier):
    files = StructureFileStore(geo_http, tmp_path / "server-files")
    with pytest.raises((ValueError, LLMBadRequestError)):
        files.resolve(kind, identifier)
    assert not any("passwd" in url for url in geo_api.urls)
    assert not (tmp_path / "server-files").exists() or not list((tmp_path / "server-files").iterdir())


def test_an_unknown_predicted_model_is_an_error_not_an_invented_url(geo_http, geo_api, tmp_path):
    geo_api.afdb.clear()
    files = StructureFileStore(geo_http, tmp_path / "server-files")
    with pytest.raises(CoordinateFileError, match="no model"):
        files.resolve("predicted", GBA)
    assert not any("/files/" in url for url in geo_api.urls)


def test_measuring_through_the_real_store_fetches_only_the_url_the_api_gave(geo_http, geo_api, tmp_path):
    files = StructureFileStore(geo_http, tmp_path / "server-files")
    report = measure_geometry(
        geo_http, files, uniprot_id=GBA, kind="predicted", identifier=GBA,
        target_a=N409, target_b=F370,
    )
    assert report.status == "ok"
    assert report.identifier == AFDB_GBA_ENTRY
    file_urls = [url for url in geo_api.urls if "/files/" in url or "/download/" in url]
    assert file_urls == [AFDB_GBA_PDB_URL]
    assert geo_api.unexpected == []


def test_measuring_an_experimental_entry_through_the_real_store(geo_http, geo_api, tmp_path):
    files = StructureFileStore(geo_http, tmp_path / "server-files")
    report = measure_geometry(
        geo_http, files, uniprot_id=GBA, kind="experimental", identifier="1OGS",
        target_a=N409, target_b=F370,
    )
    assert report.status == "ok"
    assert report.kind == "experimental"
    assert len(report.measurements) == 2, "1OGS has two mapped chains in the fixture"
    file_urls = [url for url in geo_api.urls if "/download/" in url]
    assert file_urls == [RCSB_1OGS_FILE_URL]


# --------------------------------------------------------------------------------------------------
# interface_contacts
# --------------------------------------------------------------------------------------------------


def test_a_predicted_interface_is_reported_but_not_usable_as_evidence(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=4.0)}])
    report = interface_contacts(predicted, kind="predicted", identifier=AFDB_GBA_ENTRY, chain_a="A", chain_b="B")
    assert report.status == "ok"
    assert report.usable is False
    assert report.requires_independent_literature_support is True
    assert any("cannot pass the confidence gate" in reason for reason in report.reasons)
    assert PAE_UNAVAILABLE_NOTE in report.warnings
    assert AFDB_COMPLEX_NOTE in report.warnings
    assert report.contacts
    for contact in report.contacts:
        assert contact.confidence_a is not None and contact.confidence_b is not None
    assert report.evidence_tier == "computational_prediction"


def test_an_experimental_interface_is_usable_and_counted_per_model(geo_http, store):
    experimental = store(
        [{"A": PDB_CHAIN_A, "B": c.shift(PDB_CHAIN_A, dx=4.0)}], kind="experimental"
    )
    report = interface_contacts(
        experimental, kind="experimental", identifier="1OGS", chain_a="A", chain_b="B"
    )
    assert report.status == "ok"
    assert report.usable is True
    assert report.requires_independent_literature_support is False
    assert report.contacts_per_model == {"1": report.contact_count_max}
    assert report.cutoff_a == DEFAULT_THRESHOLDS.contact_cutoff_a


def test_an_interface_that_differs_between_models_is_flagged(geo_http, store):
    close = {"A": PDB_CHAIN_A, "B": c.shift(PDB_CHAIN_A, dx=4.0)}
    far = {"A": PDB_CHAIN_A, "B": c.shift(PDB_CHAIN_A, dx=40.0)}
    experimental = store([close, far], kind="experimental")
    report = interface_contacts(
        experimental, kind="experimental", identifier="1OGS", chain_a="A", chain_b="B"
    )
    assert report.contact_count_min != report.contact_count_max
    assert any("not identical in every copy" in warning for warning in report.warnings)


def test_chains_far_apart_have_no_contacts_and_say_so(geo_http, store):
    experimental = store(
        [{"A": PDB_CHAIN_A, "B": c.shift(PDB_CHAIN_A, dx=400.0)}], kind="experimental"
    )
    report = interface_contacts(
        experimental, kind="experimental", identifier="1OGS", chain_a="A", chain_b="B"
    )
    assert report.status == "no_contacts"
    assert report.usable is False
    assert report.contacts == []


def test_one_chain_is_not_an_interface(geo_http, store):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = interface_contacts(
        experimental, kind="experimental", identifier="1OGS", chain_a="A", chain_b="A"
    )
    assert report.status == "chain_not_found"
    assert any("must be different chains" in reason for reason in report.reasons)


def test_a_missing_chain_lists_the_chains_that_exist(geo_http, store):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    report = interface_contacts(
        experimental, kind="experimental", identifier="1OGS", chain_a="A", chain_b="Q"
    )
    assert report.status == "chain_not_found"
    assert any("no chain Q" in reason and "chains present: A" in reason for reason in report.reasons)


@pytest.mark.parametrize("cutoff", [0.5, 0.0, 25.0, -3.0])
def test_an_out_of_range_contact_cutoff_is_refused(geo_http, store, cutoff):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    with pytest.raises(ValueError, match="between 1 and 20"):
        interface_contacts(
            experimental, kind="experimental", identifier="1OGS", chain_a="A", chain_b="B",
            cutoff_a=cutoff,
        )


def test_the_interface_step_is_logged(geo_http, store):
    sink = MemorySink()
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=4.0)}])
    interface_contacts(
        predicted, kind="predicted", identifier=AFDB_GBA_ENTRY, chain_a="A", chain_b="B",
        step_logger=StepLogger("run-contacts", [sink]),
    )
    step = sink.records[-1]
    assert (step.kind, step.name) == ("tool", "interface_contacts")
    assert step.inputs["chain_a"] == "A" and step.inputs["chain_b"] == "B"
    assert step.output["contacts"] >= 1


# --------------------------------------------------------------------------------------------------
# get_confidence
# --------------------------------------------------------------------------------------------------


def test_get_confidence_on_a_prediction_reports_plddt_and_what_is_missing(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}])
    detail = get_confidence(predicted, kind="predicted", identifier=AFDB_GBA_ENTRY)
    assert detail.status == "ok"
    assert detail.metric == "plddt"
    chain = detail.chains[0]
    assert (chain.min_value, chain.max_value) == (40.0, 95.0)
    assert chain.n_residues == 4
    assert chain.fraction_at_or_above_min == 0.75
    assert chain.fraction_below_very_low == 0.25
    assert any(PAE_UNAVAILABLE_NOTE == reason for reason in detail.reasons)
    assert detail.thresholds == DEFAULT_THRESHOLDS


def test_get_confidence_on_a_predicted_complex_repeats_the_complex_warning(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=40.0)}])
    detail = get_confidence(predicted, kind="predicted", identifier=AFDB_GBA_ENTRY)
    assert AFDB_COMPLEX_NOTE in detail.reasons
    assert len(detail.chains) == 2


def test_get_confidence_on_an_experiment_refuses_to_call_b_factors_plddt(geo_http, store):
    experimental = store([{"A": PDB_CHAIN_A}], kind="experimental")
    detail = get_confidence(experimental, kind="experimental", identifier="1OGS")
    assert detail.metric == "b_factor"
    chain = detail.chains[0]
    assert chain.metric == "b_factor"
    assert chain.fraction_at_or_above_min is None
    assert chain.fraction_below_very_low is None
    assert B_FACTOR_NOTE in detail.reasons
    assert PAE_UNAVAILABLE_NOTE not in detail.reasons
    assert detail.confidence.metric == "b_factor"
    assert detail.confidence.plddt_available is False


def test_get_confidence_for_a_chain_that_is_not_there(geo_http, store):
    predicted = store([{"A": AFDB_CHAIN_A}])
    detail = get_confidence(predicted, kind="predicted", identifier=AFDB_GBA_ENTRY, chain="Z")
    assert detail.status == "chain_not_found"
    assert detail.chains == []
    assert any("no chain Z" in reason for reason in detail.reasons)


def test_get_confidence_is_logged_as_a_guard_step(geo_http, store):
    sink = MemorySink()
    predicted = store([{"A": AFDB_CHAIN_A}])
    get_confidence(
        predicted, kind="predicted", identifier=AFDB_GBA_ENTRY,
        step_logger=StepLogger("run-confidence", [sink]),
    )
    step = sink.records[-1]
    assert (step.kind, step.name) == ("guard", "get_confidence")
    assert step.output == {"chains": 1, "metric": "plddt"}


def test_nothing_in_the_geometry_module_logs_at_error_level_for_a_normal_refusal(geo_http, caplog):
    """A numbering stop is a warning with the protein in it, not an exception trace."""
    caplog.set_level(logging.WARNING, logger="bioagents.structure.geometry")
    measure_geometry(
        geo_http, RefusingStore(), uniprot_id=GBA, kind="predicted", identifier=AFDB_GBA_ENTRY,
        target_a=ResidueTarget(wild_type="N", uniprot_position=370), target_b=W100,
    )
    assert "numbering guard stopped a measurement of P04062" in caplog.text
    assert "Traceback" not in caplog.text


def test_a_fake_store_is_the_only_thing_that_ever_names_a_file(geo_http, store):
    """Geometry asks for a structure by kind and identifier; it never passes a path anywhere."""
    predicted = store([{"A": AFDB_CHAIN_A}])
    measure(geo_http, predicted)
    assert predicted.calls == [
        {"kind": "predicted", "identifier": AFDB_GBA_ENTRY, "uniprot_id": GBA}
    ]
    assert all(set(call) == {"kind", "identifier", "uniprot_id"} for call in predicted.calls)


def test_a_store_result_is_trusted_for_its_kind_not_the_callers_word(geo_http, store):
    """The report's kind comes from the hit the store returned, so a mislabelled call cannot promote a
    prediction to an experiment."""
    predicted = store([{"A": AFDB_CHAIN_A}])
    report = measure_geometry(
        geo_http, predicted, uniprot_id=GBA, kind="experimental", identifier=AFDB_GBA_ENTRY,
        target_a=N409, target_b=F370,
    )
    assert report.kind == "predicted"
    assert report.confidence.metric == "plddt"
    assert isinstance(FakeStore(predicted.hit, predicted.path), FakeStore)
