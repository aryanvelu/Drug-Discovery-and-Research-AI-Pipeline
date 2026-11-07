"""Agent 6's decision helpers, probed directly (docs/CONTRACT.md 18.14, 17.5-17.6, CLAUDE.md agent 6).

Two guards are attacked from both sides, because this project has shipped the failure twice already (the
gene `FTO` tripped a patent linter; the disease "Heart Failure" tripped a `fail` stem):

* `banned_wording` must reject the overclaim AND accept a legitimate word that merely contains the stem
  -- "improves", "approved", "provenance" and, the one that matters most here, "conformation";
* the number checks must reject a number the model invented AND accept one written at a coarser but
  honest precision, exactly as contract 17.6 defines it.
"""
from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from bioagents.agents.structure_validator import (
    SOURCE_AGENT,
    NumberingGate,
    ToolOutputs,
    ToolStatement,
    VerdictRecord,
    _backing_failures,
    _experimental_available,
    _number_in,
    _numbers,
    _same_at_precision,
    _significant_digits,
    _verdict_words,
    banned_wording,
    findings_from_verdicts,
    unsupported_reason,
)

FIXED_NOW = datetime(2026, 11, 6, 12, 0, 0, tzinfo=UTC)


# --------------------------------------------------------------------------------------------------
# Wording: the banned word is refused, the innocent word that contains it is not
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, word",
    [
        ("This proves the contact.", "proves"),
        ("The contact is proven.", "proven"),
        ("We proved the contact.", "proved"),
        ("That is proof of the contact.", "proof"),
        ("The claim was validated.", "validated"),
        ("Validation of the claim followed.", "Validation"),
        ("The structure confirms the claim.", "confirms"),
        ("This is a confirmation of the claim.", "confirmation"),
        ("The result establishes the claim.", "establishes"),
        ("The result demonstrates the claim.", "demonstrates"),
        ("The model shows the contact.", "shows"),
        ("The contact is shown in the model.", "shown"),
        ("The model showed the contact.", "showed"),
        ("The figure is showing the contact.", "showing"),
    ],
)
def test_an_overclaim_is_refused(text, word):
    assert banned_wording(text) == word


@pytest.mark.parametrize(
    "text",
    [
        # The stem sits inside an unrelated, legitimate word.
        "The newer model improves on the earlier one.",
        "The owner approved the anti-target panel.",
        "Every tool result carries its provenance.",
        "A provisional answer is still an answer.",
        "The tool provides the distance and its confidence.",
        # The word structural biology actually needs: "conformation" is not "confirmation".
        "The side chain adopts a different conformation in the second copy.",
        "A conformational difference between the copies was measured.",
        # The honest phrasings 18.14 deliberately leaves usable.
        "PAE and ipTM are not shown by AlphaFold DB in this version.",
        "The interaction has never been shown experimentally.",
        "This has not been shown for the mature-protein frame.",
        # Verdict vocabulary that IS allowed.
        "The measurement is consistent with the paper's claim.",
        "The measurement is inconsistent with the paper's claim.",
        "The structure is inconclusive about the paper's claim.",
    ],
)
def test_a_legitimate_word_that_contains_a_banned_stem_is_accepted(text):
    assert banned_wording(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "The N409S mutation shortens the distance.",
        "This substitution destabilises the fold.",
        "The mutant widens the interface.",
        "The variant disrupts the contact.",
        "The mutation alters the conformation.",
    ],
)
def test_a_mutation_asserted_to_change_a_structure_is_refused(text):
    assert banned_wording(text) is not None


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DEFECT (reported, not fixed): _MUTANT_EFFECT_RE only matches mutation-word -> verb -> "
        "structure-noun. The passive, structure-noun-first phrasing of the same forbidden claim is "
        "not caught, although the module docstring says the rule holds 'in either word order'. "
        "If this starts passing, the guard was widened: drop the xfail."
    ),
)
@pytest.mark.parametrize(
    "text",
    [
        "The distance is increased by the mutation.",
        "The interface is disrupted by the N409S variant.",
        "The fold is destabilised in the mutant.",
    ],
)
def test_a_reversed_mutation_effect_claim_is_also_refused(text):
    assert banned_wording(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        # Naming wild type and mutant is allowed; asserting a difference is not.
        "The mutation sits in the catalytic domain, 5 A from the interface.",
        "No mutant structure was read, so the claim is inconclusive about the interface.",
        "The wild-type residue is N409 and the mutant residue would be S409.",
    ],
)
def test_mentioning_a_mutation_without_asserting_an_effect_is_accepted(text):
    assert banned_wording(text) is None


def test_banned_wording_tolerates_empty_and_none(tmp_path):
    assert banned_wording("") is None
    assert banned_wording(None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text, words",
    [
        ("is consistent with the claim", ["consistent_with"]),
        ("is inconsistent with the claim", ["inconsistent_with"]),
        ("is inconclusive about the claim", ["inconclusive"]),
        ("consistent with one copy, inconsistent with the other", ["inconsistent_with", "consistent_with"]),
        ("no verdict word at all", []),
    ],
)
def test_the_verdict_words_are_read_longest_first(text, words):
    assert _verdict_words(text) == words


# --------------------------------------------------------------------------------------------------
# Numbers: names are not numbers, and precision is respected (contract 17.5 / 17.6)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, found",
    [
        ("1OGS holds 2 chains", ["2"]),
        ("P618 of P10636", []),
        ("AF-P10636-F1 was read", []),
        ("the 95th percentile", ["95"]),
        ("-1.25 A", ["-1.25"]),
        ("−2.5 A", ["-2.5"]),
        ("1,000 atoms", ["1000"]),
        ("5 A at pLDDT 95 and 92", ["5", "95", "92"]),
        ("pLDDT 92-95", ["92", "95"]),
        ("", []),
    ],
)
def test_only_real_numbers_count_as_numbers(text, found):
    assert _numbers(text) == found


@pytest.mark.parametrize(
    "written, digits",
    [("0.050", 2), ("100", 3), ("0.5", 1), ("5", 1), ("510.8", 4), ("0.00001", 1)],
)
def test_significant_digits_ignore_leading_zeros_and_keep_trailing_ones(written, digits):
    assert _significant_digits(Decimal(written)) == digits


@pytest.mark.parametrize(
    "written, value, same",
    [
        # A whole number matches only an equal value (17.6 tightened 17.5's +/-0.5 window).
        ("5", "5.0", True),
        ("5", "5.4", False),
        ("95", "95.0", True),
        ("0", "0.42", False),
        ("1", "1.25", False),
        # A decimal matches a value that rounds to it, with at least two significant digits.
        ("0.29", "0.29358", True),
        ("0.3", "0.29358", False),
        ("510.8", "510.81", True),
        ("0.13", "0.1347", True),
        ("5.0", "5.04", True),
        # Sign is part of the number.
        ("1.3", "-1.25", False),
        ("-1.3", "-1.25", True),
        # An exponent must be exact.
        ("1e-5", "0.00001", True),
        ("1.0e-5", "0.0000123", False),
        # A value too large to quantize at that precision is not the written number.
        ("1.5", "1e500", False),
    ],
)
def test_a_number_matches_only_at_the_precision_it_was_written(written, value, same):
    assert _same_at_precision(written, Decimal(value)) is same


def test_a_number_that_is_not_a_number_never_matches():
    assert _same_at_precision("five", Decimal("5")) is False


@pytest.mark.parametrize(
    "number, haystack, found",
    [
        ("536", '{"sequence_length":536}', True),
        ("5", '{"distance_a":5.0}', True),
        ("7", '{"distance_a":5.0,"confidence_a":95.0}', False),
        ("4", '{"position_a":409}', False),  # not a prefix of a longer token
        ("409", '{"position_a":409}', True),
        ("-10.6", '{"best_score":-10.6}', True),
        ("10.6", '{"best_score":-10.6}', False),  # the sign must agree
        ("-10.6", '{"best_score":10.6}', False),
        ("2.5", '{"resolution_a":2.5}', True),
        ("0.29", '{"fraction":0.29358}', True),
        ("0.3", '{"fraction":0.29358}', False),
    ],
)
def test_a_number_is_found_only_as_a_whole_token_with_the_same_sign(number, haystack, found):
    assert _number_in(number, haystack) is found


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DEFECT (reported, not fixed): the confidence check only asks whether SOME confidence word "
        "appears next to the number -- pLDDT, PAE, ipTM, resolution or B-factor -- never whether that "
        "metric is the one the structure carries. So a pLDDT taken from an AlphaFold model may be "
        "reported as a 'B-factor', which the system prompt itself forbids ('B-factors are not pLDDT'), "
        "and a resolution may be claimed for a predicted model. If this starts passing, drop the xfail."
    ),
)
def test_the_confidence_named_must_be_the_metric_the_structure_carries():
    item = ToolStatement(
        tool="measure_geometry",
        statement="measure_geometry puts N409 and F370 at 5 A with a B-factor of 95.",
        evidence_tier="computational_prediction",
    )
    predicted = {
        "kind": "predicted",
        "measurements": [{"distance_a": 5.0, "confidence_metric": "plddt", "confidence_a": 95.0}],
    }
    assert _backing_failures(item, predicted) != []


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DEFECT (reported, not fixed): _number_in matches the digits after a hyphen inside an "
        "identifier, so the isoform id 'P10636-8' that resolve_protein returns backs the number 8 in "
        "a statement. The sign heuristic decides '-' after a word character is not a minus and then "
        "matches the bare digits as a token of their own. If this starts passing, drop the xfail."
    ),
)
def test_a_number_is_not_taken_from_inside_an_identifier():
    assert _number_in("8", '{"isoforms":["P10636-8"]}') is False
    assert _number_in("6", '{"gene":"IL-6"}') is False


def test_provenance_is_excluded_when_a_statement_is_checked():
    """A number may not be taken from the parameters we sent, only from what the tool returned."""
    item = ToolStatement(
        tool="resolve_protein",
        statement="resolve_protein reports 536 residues.",
        evidence_tier="database",
    )
    assert _backing_failures(item, {"sequence_length": 536}) == []
    failures = _backing_failures(
        item, {"sequence_length": 317, "provenance": {"parameters": {"length": 536}}}
    )
    assert failures and "do not appear in the resolve_protein result" in failures[0]


# --------------------------------------------------------------------------------------------------
# What counts as a usable tool result
# --------------------------------------------------------------------------------------------------


def test_a_stopped_or_refused_result_is_not_a_usable_result():
    outputs = ToolOutputs()
    outputs.record("find_structures", {"uniprot_id": "P04062"}, {"status": "ok", "count": 0})
    outputs.record("find_structures", {"uniprot_id": "P04062"}, {"status": "stopped", "stop": True})
    outputs.record("find_structures", {"uniprot_id": "P04062"}, {"count": 1, "stop": True})
    usable = outputs.ok("find_structures")
    assert [output["status"] for _args, output in usable] == ["ok"]
    assert outputs.ok("measure_geometry") == []


def test_an_experimental_entry_is_recognised_only_when_one_was_listed():
    outputs = ToolOutputs()
    outputs.record(
        "find_structures",
        {"uniprot_id": "P04062"},
        {"uniprot_id": "P04062", "count": 1, "structures": [{"kind": "predicted"}]},
    )
    assert _experimental_available(outputs) == []
    outputs.record(
        "find_structures",
        {"uniprot_id": "P04062"},
        {
            "uniprot_id": "P04062",
            "count": 2,
            "structures": [{"kind": "experimental"}, {"kind": "predicted"}],
        },
    )
    assert _experimental_available(outputs) == ["P04062"]


# --------------------------------------------------------------------------------------------------
# Questions agent 6 refuses in code, before the loop
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "What is the ddG of N409S?",
        "What is the ΔΔG of N409S?",
        "Report the stability changes of the variant.",
        "Does it destabilize the protein?",
        "wild type vs mutant, please",
        "mutant compared with wild-type",
        "Predict the impact of this substitution.",
        "Generate a new structure prediction.",
        "Please predict the fold.",
        "Model this complex.",
    ],
)
def test_an_out_of_v1_request_is_named(question):
    assert unsupported_reason(question) is not None


@pytest.mark.parametrize(
    "question",
    [
        "Does N409 lie within 8 A of F370?",
        "Is the residue in the deposited construct of 1OGS?",
        "What confidence does the AlphaFold DB predicted model carry at N409?",
        "Which experimental structures exist for P04062?",
        "",
    ],
)
def test_a_supported_question_is_not_refused(question):
    assert unsupported_reason(question) is None


def test_unsupported_reason_tolerates_none():
    assert unsupported_reason(None) is None  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
# Findings built in code from the code-decided verdicts
# --------------------------------------------------------------------------------------------------


def verdict_record(**over):
    body = {
        "verdict": "consistent_with",
        "confidence": "high",
        "wording": "In AlphaFold DB model AF-P04062-F1 (pLDDT 92-95), the distance measured 5 A in 1 copy; "
        "this is consistent with the claim that the distance is less than 8 A.",
        "claim_as_tested": "the distance is less than 8 A",
        "structure_kind": "predicted",
        "structure_identifier": "AF-P04062-F1",
        "uniprot_id": "P04062",
        "residues": ["N409", "F370"],
        "numbering_frames": ["UniProt canonical"],
        "structure_confidence": {
            "metric": "plddt",
            "plddt_available": True,
            "pae_available": False,
            "min_value": 92.0,
            "max_value": 95.0,
        },
        "measurements_counted": 1,
        "measurements_total": 1,
    }
    body.update(over)
    return VerdictRecord(**body)


def test_a_finding_is_a_computational_prediction_with_its_confidence():
    findings = findings_from_verdicts(
        [verdict_record()], hgnc_id="HGNC:4177", run_id="run-1", now=lambda: FIXED_NOW
    )
    assert len(findings) == 1
    finding = findings[0]
    assert (finding.kind, finding.evidence_tier) == ("structure", "computational_prediction")
    assert finding.source_agent == SOURCE_AGENT
    assert finding.payload["confidence"] == {"plddt_min_value": 92.0, "plddt_max_value": 95.0}
    assert finding.payload["structure"] == {"kind": "predicted", "identifier": "AF-P04062-F1"}
    assert finding.provenance.timestamp == FIXED_NOW.isoformat()
    assert finding.provenance.source.startswith("AlphaFold DB")
    assert finding.statement.endswith("Residue numbering frame: UniProt canonical.")


def test_an_experimental_verdict_records_the_pdb_as_its_source():
    findings = findings_from_verdicts(
        [
            verdict_record(
                structure_kind="experimental",
                structure_identifier="1OGS",
                structure_confidence={
                    "metric": "b_factor",
                    "plddt_available": False,
                    "resolution_a": 2.0,
                },
            )
        ],
        hgnc_id="HGNC:4177",
        run_id="run-1",
        now=lambda: FIXED_NOW,
    )
    assert findings[0].provenance.source.startswith("RCSB PDB")
    assert findings[0].payload["confidence"] == {"resolution_a": 2.0}


def test_an_inconclusive_verdict_is_never_written_back():
    assert (
        findings_from_verdicts(
            [verdict_record(verdict="inconclusive", confidence="low")],
            hgnc_id="HGNC:4177",
            run_id="run-1",
        )
        == []
    )


def test_a_verdict_with_no_confidence_metric_is_never_written_back():
    """The curator rejects a structure finding with no pLDDT, PAE, ipTM or resolution (12.7)."""
    assert (
        findings_from_verdicts(
            [verdict_record(structure_confidence=None)], hgnc_id="HGNC:4177", run_id="run-1"
        )
        == []
    )
    # A flag is not a confidence value: plddt_available=False must not count as one.
    assert (
        findings_from_verdicts(
            [
                verdict_record(
                    structure_confidence={"metric": "b_factor", "plddt_available": False}
                )
            ],
            hgnc_id="HGNC:4177",
            run_id="run-1",
        )
        == []
    )


def test_a_verdict_with_no_structure_identifier_carries_no_edge():
    findings = findings_from_verdicts(
        [verdict_record(structure_identifier="")], hgnc_id="HGNC:4177", run_id="run-1"
    )
    assert findings[0].edges == []


def test_a_generated_statement_that_overclaims_fails_loudly():
    """The wording is built by code, so a banned word there is a bug, not a model error."""
    with pytest.raises(ValueError, match="banned wording"):
        findings_from_verdicts(
            [verdict_record(wording="This proves the claim.")],
            hgnc_id="HGNC:4177",
            run_id="run-1",
        )


def test_every_declared_frame_is_named_in_the_finding_statement():
    findings = findings_from_verdicts(
        [
            verdict_record(
                numbering_frames=["mature protein, offset +39", "UniProt canonical (not declared)"]
            )
        ],
        hgnc_id="HGNC:4177",
        run_id="run-1",
    )
    assert "mature protein, offset +39, UniProt canonical (not declared)" in findings[0].statement


# --------------------------------------------------------------------------------------------------
# The gate's own bookkeeping
# --------------------------------------------------------------------------------------------------


def test_an_undeclared_position_has_a_frame_that_says_so():
    gate = NumberingGate(object(), frames={("P04062", 409): "mature protein, offset +39"})
    assert gate.frame_for("p04062", 409) == "mature protein, offset +39"
    assert gate.frame_for("P04062", 370) == "UniProt canonical (not declared)"
    assert gate.frame_for("P10636", 409) == "UniProt canonical (not declared)"
    assert gate.stopped is None
    assert gate.records() == []
