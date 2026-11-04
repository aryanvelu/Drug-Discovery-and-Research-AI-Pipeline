"""The verdict on a structural claim (contract 14 and 14.2): decided in code, in three words only.

Attacked here:

* `evaluate_claim` is code with no model in it, and returns only `consistent_with`, `inconsistent_with`
  or `inconclusive`;
* no sentence this module writes may contain "proves", "validated", "confirms", "establishes" or
  "demonstrates", even when the paper's own claim does;
* a measurement that failed the confidence gate is evidence in neither direction;
* copies that disagree, an unobserved residue, a pLDDT below 50 and a wild-type versus mutant comparison
  are all `inconclusive`, never "mostly consistent";
* a cross-chain measurement on a predicted model needs identifier-shaped independent support before any
  verdict (the AlphaFold DB APP/KLK11 "complex" at ipTM 0.78);
* the confidence that produced a number is reported next to it, and a B-factor is never called a pLDDT.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args

import pytest

from bioagents.structure.geometry import (
    DEFAULT_THRESHOLDS,
    ConfidenceSummary,
    ConfidenceThresholds,
    GeometryReport,
    Measurement,
    ResidueTarget,
    measure_geometry,
    summarise_range,
)
from bioagents.structure.numbering import STOP_MESSAGE
from bioagents.structure.verdict import (
    CONTACT_RELATIONS,
    MAX_STATEMENT_WORDS,
    NUMERIC_RELATIONS,
    OVERCLAIM_RE,
    VERDICTS,
    Claim,
    ClaimEvaluation,
    Verdict,
    _assert_no_overclaim,
    check_support,
    evaluate_claim,
    satisfies,
)

from . import coords as c
from . import helpers as h
from .conftest import AFDB_CHAIN_A, AFDB_GBA_ENTRY, PDB_CHAIN_A, RefusingStore

GBA = h.GBA_ID
N409 = ResidueTarget(wild_type="N", uniprot_position=409)
F370 = ResidueTarget(wild_type="F", uniprot_position=370)

BANNED_WORDS = ("prove", "proves", "proved", "proven", "proof", "validated", "validation",
                "confirms", "confirmed", "establishes", "established", "demonstrates", "demonstrated")

OVERCLAIMING_STATEMENT = (
    "This structure proves the contact, validated by docking, and confirms and establishes and "
    "demonstrates the interaction."
)


# --------------------------------------------------------------------------------------------------
# Builders: a GeometryReport the tests control completely, including numbers geometry cannot yet obtain
# --------------------------------------------------------------------------------------------------


def one_measurement(
    distance: float,
    *,
    counts: bool = True,
    same_chain: bool = True,
    model_num: int = 1,
    chain_b: str = "A",
    plddt: tuple[float | None, float | None] = (95.0, 92.0),
    pae_a: float | None = None,
    iptm: float | None = None,
    metric: str = "plddt",
    excluded: tuple[str, ...] = (),
) -> Measurement:
    return Measurement(
        model_num=model_num,
        label_a="A:N409",
        label_b=f"{chain_b}:F370",
        chain_a="A",
        chain_b=chain_b,
        same_chain=same_chain,
        sequence_separation=39 if same_chain else None,
        atom_a="CA",
        atom_b="CA",
        distance_a=distance,
        confidence_metric=metric,
        confidence_a=plddt[0],
        confidence_b=plddt[1],
        pae_a=pae_a,
        iptm=iptm,
        counts=counts,
        excluded_because=list(excluded),
    )


def report_for(
    *measurements: Measurement,
    status: str = "ok",
    kind: str = "predicted",
    forces: bool = False,
    stop: bool = False,
    message: str = "",
    resolution_a: float | None = None,
    iptm: float | None = None,
    reasons: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
) -> GeometryReport:
    counted = [m.distance_a for m in measurements if m.counts]
    values = [
        value for m in measurements for value in (m.confidence_a, m.confidence_b) if value is not None
    ]
    return GeometryReport(
        status=status,
        usable_measurements=len(counted),
        forces_inconclusive=forces,
        stop=stop,
        message=message,
        identifier="1OGS" if kind == "experimental" else AFDB_GBA_ENTRY,
        kind=kind,
        file_format="mmcif",
        uniprot_id=GBA,
        measurements=list(measurements),
        models_measured=sorted({m.model_num for m in measurements}),
        distance_range=summarise_range([m.distance_a for m in measurements]),
        distance_range_counted=summarise_range(counted),
        confidence=ConfidenceSummary(
            metric="plddt" if kind == "predicted" else "b_factor",
            plddt_available=kind == "predicted" and bool(values),
            iptm_available=iptm is not None,
            iptm=iptm,
            min_value=min(values) if values else None,
            max_value=max(values) if values else None,
            resolution_a=resolution_a,
        ),
        requires_independent_literature_support=kind == "predicted"
        and any(not m.same_chain for m in measurements),
        reasons=list(reasons),
        warnings=list(warnings),
    )


def claim_of(relation: str = "less_than", distance_a: float | None = 8.0, **kwargs) -> Claim:
    kwargs.setdefault("statement", "Residue N409 lies within 8 A of F370 in the folded enzyme.")
    return Claim(relation=relation, distance_a=distance_a, **kwargs)


def agent_text(evaluation: ClaimEvaluation) -> str:
    """Every sentence agent 6 wrote itself (the paper's own quoted statement is not ours)."""
    return " ".join([evaluation.wording, evaluation.claim_as_tested, *evaluation.reasons, *evaluation.warnings])


# --------------------------------------------------------------------------------------------------
# Three words, decided in code
# --------------------------------------------------------------------------------------------------


def test_only_three_verdicts_exist():
    assert VERDICTS == ("consistent_with", "inconsistent_with", "inconclusive")
    assert set(get_args(Verdict)) == set(VERDICTS)


def test_the_verdict_module_asks_no_model_anything():
    """Contract 14: the verdict is decided in code, never by the LLM."""
    source = Path(__import__("bioagents.structure.verdict", fromlist=["x"]).__file__)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(name.startswith(("anthropic", "openai", "httpx")) for name in imported), imported
    assert not any(name.startswith("bioagents.llm") for name in imported), imported
    assert not any(name.startswith("bioagents.agents") for name in imported), imported


def test_evaluate_claim_takes_no_model_and_no_free_text_verdict():
    import inspect

    parameters = inspect.signature(evaluate_claim).parameters
    assert list(parameters) == ["claim", "report", "independent_support", "thresholds"]


@pytest.mark.parametrize(
    "measurements, expected",
    [
        ((7.0,), "consistent_with"),
        ((7.0, 7.5), "consistent_with"),
        ((9.0,), "inconsistent_with"),
        ((9.0, 20.0), "inconsistent_with"),
        ((7.0, 20.0), "inconclusive"),
    ],
)
def test_the_verdict_follows_the_measurements(measurements, expected):
    report = report_for(*(one_measurement(value) for value in measurements))
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == expected
    assert evaluation.measurements_counted == len(measurements)


def test_copies_that_disagree_are_never_mostly_consistent():
    report = report_for(one_measurement(7.0), one_measurement(20.0, chain_b="A", model_num=2))
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert "1 of 2 copies satisfy the claim" in evaluation.reasons[0]
    assert "no verdict can be given" in evaluation.reasons[0]
    assert evaluation.measurements_counted == 2, "both copies were measured and both are shown"


def test_an_inconclusive_verdict_is_never_labelled_high_confidence():
    """Every other inconclusive path sets confidence "low" (`_inconclusive` hard-codes it), and
    `_confidence_level`'s docstring says it accounts for "whether copies agree". The copies-disagree
    path does not go through either, so it reports `verdict="inconclusive"` with `confidence="high"`,
    which reads as a strong result when the structure said nothing. Reported, not worked around.
    """
    disagreeing = report_for(one_measurement(7.0), one_measurement(20.0, model_num=2))
    evaluation = evaluate_claim(claim_of(), disagreeing)
    assert evaluation.verdict == "inconclusive"
    assert evaluation.confidence != "high"


@pytest.mark.parametrize("status", ["numbering_failed", "residue_not_in_structure", "residue_mismatch",
                                    "not_observed", "no_pair"])
def test_anything_but_a_clean_measurement_is_inconclusive(status):
    report = report_for(status=status, forces=True)
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert evaluation.reasons[0] == f"nothing could be measured: {status}"
    assert evaluation.measurements_counted == 0


def test_a_numbering_stop_puts_the_stop_message_first():
    report = report_for(status="numbering_failed", forces=True, stop=True, message=STOP_MESSAGE)
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert evaluation.reasons[0] == STOP_MESSAGE
    assert evaluation.confidence == "low"


def test_a_very_low_plddt_forces_inconclusive_even_with_a_counted_copy():
    """Contract 14.2: pLDDT < 50 anywhere forces inconclusive "however good the other copies look"."""
    report = report_for(
        one_measurement(7.0),
        one_measurement(7.1, counts=False, plddt=(40.0, 95.0), excluded=("pLDDT 40 is below 50",)),
        forces=True,
    )
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert "forces an inconclusive verdict" in evaluation.reasons[0]
    assert evaluation.measurements_counted == 0, "nothing may be presented as counted evidence"
    assert len(evaluation.measurements) == 2, "the numbers stay visible"


def test_a_measurement_that_failed_the_gate_is_evidence_in_neither_direction():
    report = report_for(
        one_measurement(7.0, counts=False, excluded=("pLDDT 65 is below the required 70",)),
    )
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert "no measurement passed the confidence gate" in evaluation.reasons[0]
    assert any("below the required 70" in reason for reason in evaluation.reasons)
    assert evaluation.measurements_counted == 0


def test_a_failed_gate_does_not_become_inconsistent_with():
    """The trap: a 20 A distance that failed the gate must not be reported as contradicting a 8 A claim."""
    report = report_for(one_measurement(20.0, counts=False, excluded=("no pLDDT",)))
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"


def test_a_wild_type_versus_mutant_claim_is_always_inconclusive():
    report = report_for(one_measurement(7.0))
    evaluation = evaluate_claim(
        claim_of(compares_wild_type_and_mutant=True), report,
        independent_support=["PMID:12345678", "10.1038/s41586-021-03819-2"],
    )
    assert evaluation.verdict == "inconclusive"
    assert "never evidence" in evaluation.reasons[0]
    assert "no tool here measures one" in evaluation.reasons[0]
    assert evaluation.measurements_counted == 0


# --------------------------------------------------------------------------------------------------
# A predicted complex is not evidence on its own
# --------------------------------------------------------------------------------------------------


def test_a_cross_chain_predicted_measurement_needs_independent_support():
    report = report_for(
        one_measurement(4.0, same_chain=False, chain_b="B", pae_a=5.0, iptm=0.9), iptm=0.9
    )
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert "predicted complex, which is not evidence on its own" in evaluation.reasons[0]
    assert "independent literature or experimental support" in evaluation.reasons[0]


def test_identifier_shaped_support_unblocks_a_cross_chain_predicted_verdict():
    report = report_for(
        one_measurement(4.0, same_chain=False, chain_b="B", pae_a=5.0, iptm=0.9), iptm=0.9
    )
    evaluation = evaluate_claim(claim_of(), report, independent_support=["PMID:12345678"])
    assert evaluation.verdict == "consistent_with"
    assert evaluation.independent_support == ["PMID:12345678"]
    assert evaluation.support_verified is False, "this piece does not verify a citation; agent 3 does"
    assert any("NOT verified in this piece" in reason for reason in evaluation.reasons)


def test_hand_waving_is_not_independent_support():
    report = report_for(
        one_measurement(4.0, same_chain=False, chain_b="B", pae_a=5.0, iptm=0.9), iptm=0.9
    )
    evaluation = evaluate_claim(
        report=report, claim=claim_of(), independent_support=["trust me", "Smith et al. 2024"]
    )
    assert evaluation.verdict == "inconclusive"
    assert evaluation.independent_support == []
    assert any("does not count as independent support" in reason for reason in evaluation.reasons)


def test_an_experimental_interface_needs_no_literature_support():
    report = report_for(one_measurement(4.0, same_chain=False, chain_b="B", metric="b_factor",
                                        plddt=(25.0, 18.0)), kind="experimental", resolution_a=2.0)
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "consistent_with"
    assert evaluation.confidence == "high"


@pytest.mark.parametrize(
    "item, kept",
    [
        ("PMID:12345678", True),
        ("PMID 12345678", True),
        ("PMC1234567", True),
        ("10.1038/s41586-021-03819-2", True),
        ("0123456789abcdef0123456789abcdef", True),  # a retrieved chunk id
        ("", False),
        ("trust me", False),
        ("Smith et al. 2024", False),
        ("PMID", False),
        ("the paper says so; PMID:12345678", False),
        ("12345678", False),
        ("doi.org/10.1038/x", False),
    ],
)
def test_support_must_look_like_an_identifier(item, kept):
    accepted, problems = check_support([item])
    assert (accepted == [item.strip()]) is kept
    assert (problems == []) is kept


def test_no_more_than_ten_pieces_of_support_are_considered():
    accepted, _ = check_support([f"PMID:{n:08d}" for n in range(25)])
    assert len(accepted) == 10


# --------------------------------------------------------------------------------------------------
# Wording: never proof, always the confidence beside the number
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("word", BANNED_WORDS)
def test_the_overclaim_guard_catches_every_banned_word(word):
    with pytest.raises(AssertionError, match="wording rule broken"):
        _assert_no_overclaim(f"the structure {word} the claim")
    assert OVERCLAIM_RE.search(word.upper()) is not None


def test_the_overclaim_guard_lets_normal_wording_through():
    text = "In AlphaFold DB model AF-P04062-F1, the distance measured 5 A; this is consistent with the claim."
    assert _assert_no_overclaim(text) == text


@pytest.mark.parametrize("kind", ["predicted", "experimental"])
def test_the_agents_own_sentences_stay_clean_when_the_paper_overclaims(kind):
    """The paper may say "proves"; nothing agent 6 writes may repeat it as its own finding."""
    report = report_for(
        one_measurement(7.0, metric="plddt" if kind == "predicted" else "b_factor"),
        kind=kind, resolution_a=None if kind == "predicted" else 2.0,
    )
    evaluation = evaluate_claim(claim_of(statement=OVERCLAIMING_STATEMENT), report)
    assert evaluation.verdict in VERDICTS
    assert OVERCLAIM_RE.search(agent_text(evaluation)) is None
    # The quoted claim is kept verbatim, and only inside the claim block, so a reader sees whose words
    # they are. It is still the one place a banned word can reach the model.
    assert evaluation.claim.statement == OVERCLAIMING_STATEMENT


@pytest.mark.parametrize(
    "verdict_case",
    [
        ((7.0,), "is consistent with"),
        ((9.0,), "is inconsistent with"),
        ((7.0, 20.0), "is inconclusive about"),
    ],
)
def test_the_wording_states_the_verdict_in_the_allowed_phrasing(verdict_case):
    distances, phrase = verdict_case
    report = report_for(*(one_measurement(value) for value in distances))
    evaluation = evaluate_claim(claim_of(), report)
    assert phrase in evaluation.wording
    assert "proves" not in evaluation.wording


def test_the_wording_puts_plddt_next_to_the_distance_for_a_prediction():
    report = report_for(one_measurement(7.0))
    evaluation = evaluate_claim(claim_of(), report)
    assert "pLDDT 92-95" in evaluation.wording
    assert "AlphaFold DB model AF-P04062-F1" in evaluation.wording
    assert "computational prediction about a structure, not a biological fact" in evaluation.wording


def test_the_wording_calls_an_experimental_b_factor_a_b_factor():
    report = report_for(
        one_measurement(7.0, metric="b_factor", plddt=(25.0, 18.0)),
        kind="experimental", resolution_a=2.0,
    )
    evaluation = evaluate_claim(claim_of(), report)
    assert "B-factor 18-25" in evaluation.wording
    assert "pLDDT" not in evaluation.wording
    assert "PDB entry 1OGS" in evaluation.wording
    assert "computational prediction about a structure" not in evaluation.wording


def test_the_wording_reports_a_range_when_the_copies_differ():
    report = report_for(one_measurement(4.0), one_measurement(6.0, model_num=2))
    evaluation = evaluate_claim(claim_of(), report)
    assert "measured 4-6 A across 2 copies" in evaluation.wording


def test_the_wording_says_how_many_copies_gave_one_number():
    report = report_for(one_measurement(4.0), one_measurement(4.0, model_num=2))
    evaluation = evaluate_claim(claim_of(), report)
    assert "measured 4 A in 2 copies" in evaluation.wording


def test_the_wording_admits_when_nothing_could_be_measured():
    evaluation = evaluate_claim(claim_of(), report_for(status="no_pair", forces=True))
    assert "no distance could be measured" in evaluation.wording
    assert "is inconclusive about" in evaluation.wording


# --------------------------------------------------------------------------------------------------
# How much weight the evidence carries
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resolution_a, expected",
    [(1.8, "high"), (2.5, "high"), (2.6, "moderate"), (3.5, "moderate"), (None, "low")],
)
def test_an_experimental_verdicts_confidence_follows_the_resolution(resolution_a, expected):
    report = report_for(
        one_measurement(7.0, metric="b_factor", plddt=(25.0, 18.0)),
        kind="experimental", resolution_a=resolution_a,
    )
    assert evaluate_claim(claim_of(), report).confidence == expected


@pytest.mark.parametrize(
    "plddt, expected", [((95.0, 92.0), "high"), ((90.0, 90.0), "high"), ((89.9, 95.0), "moderate")]
)
def test_a_predicted_verdicts_confidence_follows_the_lowest_plddt(plddt, expected):
    report = report_for(one_measurement(7.0, plddt=plddt))
    assert evaluate_claim(claim_of(), report).confidence == expected


def test_a_cross_chain_predicted_verdict_can_never_be_high_without_iptm():
    report = report_for(
        one_measurement(4.0, same_chain=False, chain_b="B", pae_a=5.0, iptm=0.9, plddt=(99.0, 99.0)),
        iptm=None,
    )
    evaluation = evaluate_claim(claim_of(), report, independent_support=["PMID:12345678"])
    assert evaluation.verdict == "consistent_with"
    assert evaluation.confidence == "low"


def test_a_cross_chain_predicted_verdict_needs_iptm_above_the_high_bar():
    low = report_for(
        one_measurement(4.0, same_chain=False, chain_b="B", pae_a=5.0, iptm=0.78, plddt=(99.0, 99.0)),
        iptm=0.78,  # the APP/KLK11 number from the research
    )
    high = report_for(
        one_measurement(4.0, same_chain=False, chain_b="B", pae_a=5.0, iptm=0.95, plddt=(99.0, 99.0)),
        iptm=0.95,
    )
    support = ["PMID:12345678"]
    assert evaluate_claim(claim_of(), low, independent_support=support).confidence == "low"
    assert evaluate_claim(claim_of(), high, independent_support=support).confidence == "high"


# --------------------------------------------------------------------------------------------------
# The claim itself (rule 4 at the model level)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relation, distance_a, measured, expected",
    [
        ("less_than", 8.0, 7.999, True),
        ("less_than", 8.0, 8.0, False),
        ("at_most", 8.0, 8.0, True),
        ("at_most", 8.0, 8.001, False),
        ("about", 8.0, 8.5, True),
        ("about", 8.0, 8.51, False),
        ("about", 8.0, 7.5, True),
        ("at_least", 8.0, 8.0, True),
        ("at_least", 8.0, 7.999, False),
        ("greater_than", 8.0, 8.001, True),
        ("greater_than", 8.0, 8.0, False),
        ("in_contact", None, 5.0, True),
        ("in_contact", None, 5.01, False),
        ("not_in_contact", None, 5.01, True),
        ("not_in_contact", None, 5.0, False),
    ],
)
def test_every_relation_is_tested_at_its_boundary(relation, distance_a, measured, expected):
    claim = claim_of(relation=relation, distance_a=distance_a)
    assert satisfies(measured, claim, DEFAULT_THRESHOLDS.contact_cutoff_a) is expected


@pytest.mark.parametrize("relation", NUMERIC_RELATIONS)
def test_a_numeric_claim_without_its_number_is_refused(relation):
    with pytest.raises(ValueError, match="needs distance_a"):
        claim_of(relation=relation, distance_a=None)


@pytest.mark.parametrize("relation", CONTACT_RELATIONS)
def test_a_contact_claim_carrying_a_distance_is_refused(relation):
    with pytest.raises(ValueError, match="takes no distance_a"):
        claim_of(relation=relation, distance_a=5.0)


@pytest.mark.parametrize("distance_a", [0.0, -1.0, 1000.1])
def test_an_impossible_claimed_distance_is_refused(distance_a):
    with pytest.raises(ValueError):
        claim_of(distance_a=distance_a)


@pytest.mark.parametrize("kwargs", [{"tolerance_a": -0.1}, {"tolerance_a": 101.0}, {"statement": ""},
                                    {"statement": "x" * 601}, {"relation": "roughly"}])
def test_a_malformed_claim_is_refused(kwargs):
    with pytest.raises(ValueError):
        claim_of(**kwargs)


def test_a_claim_may_not_carry_extra_fields():
    with pytest.raises(ValueError):
        Claim(statement="x", relation="in_contact", verdict="consistent_with")


def test_a_quoted_claim_stays_inside_the_forty_word_quote_limit():
    long_statement = " ".join(f"word{n}" for n in range(60))
    quoted = claim_of(statement=long_statement).quoted_statement()
    assert len(quoted.split()) == MAX_STATEMENT_WORDS + 1  # the words plus the "..." marker
    assert quoted.endswith(" ...")
    short = claim_of(statement="two words").quoted_statement()
    assert short == "two words"


@pytest.mark.parametrize(
    "relation, distance_a, expected",
    [
        ("less_than", 8.0, "the distance is less than 8 A"),
        ("at_most", 8.0, "the distance is at most 8 A"),
        ("about", 8.0, "the distance is about (+/- 0.5 A) 8 A"),
        ("at_least", 8.0, "the distance is at least 8 A"),
        ("greater_than", 8.0, "the distance is greater than 8 A"),
        ("in_contact", None, "the two residues are in contact (closest heavy atoms within 5 A)"),
        ("not_in_contact", None, "the two residues are not in contact (closest heavy atoms beyond 5 A)"),
    ],
)
def test_the_claim_is_restated_as_something_testable(relation, distance_a, expected):
    assert claim_of(relation=relation, distance_a=distance_a).describe(5.0) == expected


def test_a_contact_claim_uses_the_configured_cutoff():
    thresholds = ConfidenceThresholds(contact_cutoff_a=4.0)
    report = report_for(one_measurement(4.5))
    evaluation = evaluate_claim(claim_of(relation="in_contact", distance_a=None), report,
                               thresholds=thresholds)
    assert evaluation.verdict == "inconsistent_with"
    assert "within 4 A" in evaluation.claim_as_tested


# --------------------------------------------------------------------------------------------------
# The shape of the answer
# --------------------------------------------------------------------------------------------------


def test_the_verdict_is_the_first_field_so_a_cut_cannot_hide_it():
    evaluation = evaluate_claim(claim_of(), report_for(one_measurement(7.0)))
    keys = list(evaluation.model_dump())
    assert keys[0] == "verdict"
    assert keys[1] == "confidence"
    assert keys.index("verdict") < keys.index("measurements")


def test_the_tiers_are_fixed_on_every_evaluation():
    for report in (report_for(one_measurement(7.0)), report_for(status="no_pair", forces=True)):
        evaluation = evaluate_claim(claim_of(), report)
        assert evaluation.evidence_tier == "computational_prediction"
        assert evaluation.structure_identity_tier == "database"


def test_an_inconclusive_answer_still_shows_the_structure_and_its_confidence():
    report = report_for(one_measurement(7.0, counts=False, excluded=("no pLDDT",)))
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.structure_identifier == AFDB_GBA_ENTRY
    assert evaluation.structure_kind == "predicted"
    assert evaluation.structure_confidence.metric == "plddt"
    assert evaluation.measured_range_a is not None
    assert evaluation.measured_range_counted_a is None


def test_the_geometry_reasons_are_carried_into_the_verdict():
    report = report_for(one_measurement(7.0), reasons=("chain B was dropped: not observed",),
                        warnings=("this is a prediction",))
    evaluation = evaluate_claim(claim_of(), report)
    assert "chain B was dropped: not observed" in evaluation.reasons
    assert "this is a prediction" in evaluation.warnings


# --------------------------------------------------------------------------------------------------
# End to end: measure, then let code decide
# --------------------------------------------------------------------------------------------------


def evaluate_structure(http, store, claim, **kwargs):
    report = measure_geometry(
        http, store, uniprot_id=GBA, kind=store.hit.kind, identifier=store.hit.identifier,
        target_a=N409, target_b=F370, **kwargs,
    )
    return report, evaluate_claim(claim, report)


def test_a_confident_prediction_can_be_consistent_with_a_claim(geo_http, store):
    _report, evaluation = evaluate_structure(geo_http, store([{"A": AFDB_CHAIN_A}]), claim_of())
    assert evaluation.verdict == "consistent_with"
    assert evaluation.confidence == "high"
    assert evaluation.measurements_counted == 1
    assert OVERCLAIM_RE.search(agent_text(evaluation)) is None


def test_a_confident_prediction_can_contradict_a_claim(geo_http, store):
    _report, evaluation = evaluate_structure(
        geo_http, store([{"A": AFDB_CHAIN_A}]), claim_of(distance_a=3.0)
    )
    assert evaluation.verdict == "inconsistent_with"
    assert "is inconsistent with" in evaluation.wording


def test_a_failed_numbering_check_ends_in_inconclusive(geo_http):
    report = measure_geometry(
        geo_http, RefusingStore(), uniprot_id=GBA, kind="predicted", identifier=AFDB_GBA_ENTRY,
        target_a=ResidueTarget(wild_type="N", uniprot_position=370),
        target_b=ResidueTarget(wild_type="W", uniprot_position=100),
    )
    evaluation = evaluate_claim(claim_of(), report)
    assert evaluation.verdict == "inconclusive"
    assert evaluation.reasons[0] == STOP_MESSAGE
    assert evaluation.measurements == []


def test_copies_that_disagree_end_in_inconclusive(geo_http, store):
    chain_b = [c.aa("N", 409, x=100.0, b=95.0), c.aa("F", 370, x=120.0, b=92.0)]
    _report, evaluation = evaluate_structure(
        geo_http, store([{"A": AFDB_CHAIN_A, "B": chain_b}]), claim_of()
    )
    assert evaluation.verdict == "inconclusive"
    assert evaluation.measured_range_a.min_a == 5.0
    assert evaluation.measured_range_a.max_a == 20.0


def test_a_disordered_residue_ends_in_inconclusive(geo_http, store):
    chain = [c.aa("N", 409, x=0.0, b=95.0), c.aa("F", 370, x=5.0, b=40.0)]
    _report, evaluation = evaluate_structure(geo_http, store([{"A": chain}]), claim_of())
    assert evaluation.verdict == "inconclusive"
    assert "forces an inconclusive verdict" in evaluation.reasons[0]


def test_a_cross_chain_prediction_ends_in_inconclusive_in_this_version(geo_http, store):
    """Geometry cannot obtain PAE or ipTM, so no cross-chain predicted distance can count at all."""
    predicted = store([{"A": AFDB_CHAIN_A, "B": c.shift(AFDB_CHAIN_A, dx=4.0)}])
    report = measure_geometry(
        geo_http, predicted, uniprot_id=GBA, kind="predicted", identifier=AFDB_GBA_ENTRY,
        target_a=ResidueTarget(wild_type="N", uniprot_position=409, chain="A"),
        target_b=ResidueTarget(wild_type="F", uniprot_position=370, chain="B"),
    )
    evaluation = evaluate_claim(claim_of(), report, independent_support=["PMID:12345678"])
    assert evaluation.verdict == "inconclusive"
    assert all(measurement.counts is False for measurement in report.measurements)
    assert any("PAE" in reason for reason in evaluation.reasons)


def test_an_experimental_structure_can_be_consistent_with_a_claim(geo_http, store):
    _report, evaluation = evaluate_structure(
        geo_http, store([{"A": PDB_CHAIN_A}], kind="experimental"), claim_of()
    )
    assert evaluation.verdict == "consistent_with"
    assert evaluation.structure_kind == "experimental"
    assert "B-factor" in evaluation.wording
    assert "pLDDT" not in evaluation.wording
    assert any("not necessarily the best structure available" in warning
               for warning in evaluation.warnings)
