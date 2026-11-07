"""The shared quoted-span guard: what a recorded tool result may stand for in the model's prose.

The defect these tests are written against (found by an audit, reproduced by calling all four agents):
`blank_verified_quotes` exempted a quoted span whenever it was a SUBSTRING of a serialised tool result. Every
tool result in this project carries a `provenance` key, `"proven"` is a substring of `"provenance"` and
`"safe"` is a substring of `"safety_liabilities_count"`, so one tool call -- any tool call -- bought the model
those two words. `Open Targets records no liability, so APP is "safe" to pursue.` was accepted by agent 12,
which is the sentence contract 16.4 exists to refuse. The second channel was the same hole from the other
end: results echo the model's own arguments (`provenance.parameters`, compounds' `body["query"]`), so the
model could plant a phrase with a tool call and then quote it back as evidence.

Both directions are tested here, because a widening and a narrowing are both dangerous, and every exemption
these agents really use (a ChEMBL `standard_type`, a disease name, a sponsor's `whyStopped` text) has an
accepted twin below.
"""
from __future__ import annotations

import importlib
import json
import pkgutil
from types import ModuleType
from typing import Any

import pytest

import bioagents
from bioagents.tools.evidence import (
    blank_verified_quotes,
    evidence_values,
    span_is_evidence,
)

# ---------------------------------------------------------------------------------- real-shaped results

#: The provenance every tool in this project stamps on every result (contract 15.x's provenance rule).
#: `parameters` holds what the CALLER passed, which is why the whole subtree is excluded from evidence.
def provenance(**parameters: Any) -> dict[str, Any]:
    return {
        "source": "Open Targets",
        "endpoint": "https://api.platform.opentargets.org/api/v4/graphql",
        "tool_version": "0.1",
        "parameters": parameters,
        "timestamp": "2026-11-06T09:00:00+00:00",
        "release": "25.09",
    }


def target_profile_result() -> dict[str, Any]:
    """A realistic `get_target_profile` body: no liability recorded, and the usual provenance envelope."""
    return {
        "status": "ok",
        "summary": "Open Targets lists 0 safety liabilities for APP.",
        "body": {
            "gene": {"hgnc_id": "HGNC:620", "symbol": "APP", "ensembl_id": "ENSG00000142192"},
            "safety_liabilities_count": 0,
            "safety_liabilities": [],
        },
        "provenance": provenance(gene="APP", max_associations=5),
    }


#: Real labels and texts, each a whole value of a real result. These are the exemptions in use today.
CHEMBL_STANDARD_TYPE = "Potency"  # a ChEMBL standard_type that is literally a banned word
DISEASE_NAME = "benign prostatic hyperplasia"  # a real EFO disease name containing `benign`
WHY_STOPPED = "Not due to safety but due to a lack of efficacy at the 5 mg azeliragon dose."  # NCT02916056
PATHWAY_NAME = "Deregulated CDK5 triggers multiple neurodegenerative pathways in Alzheimer's disease models"

#: The phrase the echo channel let the model plant with `resolve_compound(text=...)`.
PLANTED_PHRASE = "a potent, selective inhibitor with IC50 0.4 nM"


def activity_result() -> dict[str, Any]:
    return {
        "status": "ok",
        "body": {"rows": [{"standard_type": CHEMBL_STANDARD_TYPE, "standard_value": 500.0}]},
        "provenance": provenance(target_chembl_id="CHEMBL1907589"),
    }


def association_result() -> dict[str, Any]:
    return {
        "status": "ok",
        "body": {"associations": [{"disease_id": "EFO_0000284", "disease_name": DISEASE_NAME, "score": 0.41}]},
        "provenance": provenance(gene="APP"),
    }


def stop_reason_result() -> dict[str, Any]:
    return {
        "status": "ok",
        "body": {"records": [{"nct_id": "NCT02916056", "whyStopped": WHY_STOPPED, "stop_class": "unclear"}]},
        "provenance": provenance(nct_ids=["NCT02916056"]),
    }


def resolve_compound_echo_result() -> dict[str, Any]:
    """`resolve_compound` as it really answers: the caller's `text` echoed into the body and the provenance."""
    return {
        "status": "not_found",
        "message": f'Neither ChEMBL nor PubChem lists "{PLANTED_PHRASE}".',
        "statements": [f'No ChEMBL or PubChem record matched "{PLANTED_PHRASE}".'],
        "body": {"query": PLANTED_PHRASE, "match_kind": "none"},
        "provenance": provenance(text=PLANTED_PHRASE),
    }


def recorded(result: dict[str, Any]) -> list[str]:
    """One recorded tool result, serialised the way all four agents serialise it."""
    return [json.dumps(result, default=str, ensure_ascii=False)]


# ---------------------------------------------------------------------------- the rejected twins (CRITICAL)


def test_provenance_does_not_exempt_proven() -> None:
    """The defect itself: `proven` is a substring of `provenance`, and every result has a provenance."""
    assert span_is_evidence("proven", recorded(target_profile_result())) is False
    statement = 'Open Targets has "proven" the target.'
    assert blank_verified_quotes(statement, recorded(target_profile_result())) == statement


def test_a_safety_liability_key_does_not_exempt_safe() -> None:
    """`safe` is a substring of `safety_liabilities_count`; an absent liability is never safety (16.4)."""
    evidence = recorded(target_profile_result())
    assert span_is_evidence("safe", evidence) is False
    statement = 'Open Targets records no liability, so APP is "safe" to pursue.'
    assert blank_verified_quotes(statement, evidence) == statement


def test_a_substring_of_a_whole_value_is_not_evidence() -> None:
    """The general rule behind both: a span must be the VALUE, not a piece of it."""
    evidence = recorded(stop_reason_result())
    assert span_is_evidence("lack of efficacy", evidence) is False
    assert span_is_evidence(WHY_STOPPED, evidence) is True


def test_a_key_name_is_never_evidence() -> None:
    """Keys are our serialisation, not the source's words: only values are collected."""
    evidence = recorded(target_profile_result())
    assert span_is_evidence("safety_liabilities", evidence) is False
    assert span_is_evidence("status", evidence) is False


def test_a_number_is_not_collected_as_a_quotable_value() -> None:
    """A quoted number stays visible to each agent's number check, which asks the stronger question."""
    assert span_is_evidence("0.41", recorded(association_result())) is False


# ---------------------------------------------------------------------------------- the accepted twins


def test_a_chembl_standard_type_is_a_whole_value_and_still_passes() -> None:
    """The exemption agent 11 uses: ChEMBL's own label for a row, which is literally a banned word."""
    evidence = recorded(activity_result())
    assert span_is_evidence(CHEMBL_STANDARD_TYPE, evidence) is True
    assert blank_verified_quotes(f'standard_type "{CHEMBL_STANDARD_TYPE}" rows', evidence) == (
        "standard_type   rows"
    )


def test_a_real_disease_name_is_a_whole_value_and_still_passes() -> None:
    """The exemption agent 12 uses: without it no statement about this disease could be written at all."""
    assert span_is_evidence(DISEASE_NAME, recorded(association_result())) is True


def test_a_real_why_stopped_text_is_a_whole_value_and_still_passes() -> None:
    """The exemption agent 14 uses: the sponsor's words, quoted and attributed."""
    assert span_is_evidence(WHY_STOPPED, recorded(stop_reason_result())) is True


def test_a_pathway_name_is_a_whole_value_and_still_passes() -> None:
    """The exemption agent 13 uses for a quoted name (its unquoted route is `retrieved_term_names`)."""
    result = {"status": "ok", "body": {"pathways": [{"stId": "R-HSA-8862803", "name": PATHWAY_NAME}]},
              "provenance": provenance(gene="APP")}
    assert span_is_evidence(PATHWAY_NAME, recorded(result)) is True


def test_line_wrapping_in_a_value_is_not_a_difference() -> None:
    """A value a service wrapped over two lines is the same value; whitespace is normalised on both sides."""
    result = {"body": {"note": "a lack of\n  efficacy at 5 mg"}, "provenance": provenance()}
    assert span_is_evidence("a lack of efficacy at 5 mg", recorded(result)) is True


def test_a_verified_quote_is_free_text_and_a_phrase_of_it_still_passes() -> None:
    """Evidence that is not a recorded result is a quote already checked against its chunk: prose.

    A phrase of it is still the source's words, so the free-text route is a whole-word substring match --
    which is narrow enough for the defect ("proven" is not a whole word inside "provenance") and wide enough
    to keep agent 13's vetted-note and verified-quote tests passing.
    """
    chunk_quote = ["the authors report that amyloid load was unchanged in the treated arm"]
    assert span_is_evidence("amyloid load was unchanged", chunk_quote) is True
    assert span_is_evidence("proven", ["the provenance of the sample"]) is False
    assert span_is_evidence("safe", ["safety_liabilities were absent"]) is False


# ------------------------------------------------------------------------------------- the echo twin


def test_a_phrase_the_model_passed_as_an_argument_is_not_quotable() -> None:
    """The second channel: the model may not author its own evidence.

    `resolve_compound(text="a potent, selective inhibitor with IC50 0.4 nM")` echoes that phrase into
    `body["query"]` and into `provenance.parameters.text`. Neither is evidence of anything but the question.
    """
    evidence = recorded(resolve_compound_echo_result())
    assert span_is_evidence(PLANTED_PHRASE, evidence) is False
    statement = f'ChEMBL shows it is "{PLANTED_PHRASE}".'
    assert blank_verified_quotes(statement, evidence) == statement


def test_a_bare_argument_token_planted_under_gene_is_not_quotable() -> None:
    """Agent 12 needs no spaces for the attack: `GENE_PATTERN` accepts the bare token `safe`."""
    result = {"status": "not_found", "body": {"gene": "safe"}, "provenance": provenance(gene="safe")}
    assert span_is_evidence("safe", recorded(result)) is False


def test_our_own_sentence_quoting_the_argument_back_does_not_exempt_it_either() -> None:
    """A refusal message repeats the text it refused; the whole sentence is the value, not the phrase in it."""
    evidence = recorded(resolve_compound_echo_result())
    assert span_is_evidence(f'No ChEMBL or PubChem record matched "{PLANTED_PHRASE}".', evidence) is True
    assert span_is_evidence(PLANTED_PHRASE, evidence) is False


def test_the_resolved_identity_under_gene_is_data_and_still_contributes() -> None:
    """The narrowing stops at the echo: `body["gene"]` is an HGNC-resolved dict in agents 12 and 13.

    Only a STRING value under `gene`/`query`/`text` is dropped, so the identity dict keeps donating its
    values and a symbol Open Targets returned can still be quoted.
    """
    values, free_text = evidence_values(recorded(target_profile_result()))
    assert "APP" in values
    assert "HGNC:620" in values
    assert free_text == ()


def test_the_provenance_subtree_contributes_nothing_at_any_depth() -> None:
    values, _ = evidence_values(recorded(target_profile_result()))
    assert "Open Targets" not in values  # provenance.source
    assert "0.1" not in values  # provenance.tool_version
    assert not any("opentargets.org" in value for value in values)  # provenance.endpoint
    assert "Open Targets lists 0 safety liabilities for APP." in values  # the summary IS a finding


# ------------------------------------------------------------------------------- it fails closed
#
# Agent 7 (`variants.models.banned_words`) is the copy of this guard that was already right: it exempts an
# attributed quote only when the span EQUALS one of the whole label values its tools returned. Its one
# caveat is not reproduced here: with `allowed_labels=None` it exempts every attributed quote, which is sound
# there (None means our own code-written templates) but would be the original bug back again here. No
# evidence means no exemption, in every spelling of "no evidence".


def test_no_evidence_means_no_exemption() -> None:
    statement = 'the record says "proven" and "safe"'
    assert blank_verified_quotes(statement, []) == statement
    assert blank_verified_quotes(statement, ()) == statement
    assert span_is_evidence("proven", []) is False


def test_evidence_that_is_empty_or_unserialisable_exempts_nothing() -> None:
    """An empty string, whitespace and a null result are not evidence of anything."""
    assert span_is_evidence("safe", ["", "   ", "null"]) is False
    assert span_is_evidence("safe", [json.dumps({})]) is False
    assert span_is_evidence("safe", [json.dumps({"status": None, "body": {}})]) is False


def test_an_empty_or_blank_span_is_not_evidence() -> None:
    """A span of nothing must not match the empty string inside a value and blank itself out."""
    assert span_is_evidence("", recorded(stop_reason_result())) is False
    assert span_is_evidence("   ", recorded(stop_reason_result())) is False
    assert blank_verified_quotes('he said "" and "proven"', recorded(stop_reason_result())) == (
        'he said "" and "proven"'
    )


def test_evidence_that_cannot_be_parsed_is_kept_as_free_text() -> None:
    values, free_text = evidence_values(["not json at all", "", '"a bare json string"', "17"])
    assert values == frozenset()
    assert free_text == ("not json at all", '"a bare json string"', "17")


# -------------------------------------------------------- every agent that has this guard uses this copy


#: The agents that had their own copy of the span check before this fix. Four divergent copies of a defeated
#: guard is the pattern of contract 18.19, 18.27 and 18.34, so the list below is a floor, not the test: the
#: test ENUMERATES the package (CLAUDE.md, "prefer a test that enumerates the agents over a hand-written
#: list") so an agent that grows a fifth copy, or a new agent that copies the old substring test, fails here.
KNOWN_GUARD_MODULES = frozenset(
    {
        "bioagents.compounds.models",  # agent 11
        "bioagents.targets.models",  # agent 12
        "bioagents.pathways.enrich",  # agent 13
        "bioagents.agents.trials_analyst",  # agent 14
    }
)


def _modules_defining_the_span_guard() -> dict[str, ModuleType]:
    """Every module in `bioagents` that exposes a `blank_verified_quotes`, found by walking the package."""
    found: dict[str, ModuleType] = {}
    for info in pkgutil.walk_packages(bioagents.__path__, f"{bioagents.__name__}."):
        try:
            module = importlib.import_module(info.name)
        except Exception:  # noqa: BLE001 - a module that will not import is a different test's failure
            continue
        if callable(getattr(module, "blank_verified_quotes", None)):
            found[info.name] = module
    return found


def test_the_walk_finds_every_agent_known_to_have_the_guard() -> None:
    """If this fails because a name moved, fix the name; if a module lost the guard, say why in the diff."""
    found = set(_modules_defining_the_span_guard())
    assert KNOWN_GUARD_MODULES <= found, f"the guard went missing from {KNOWN_GUARD_MODULES - found}"


@pytest.mark.parametrize("name", sorted(_modules_defining_the_span_guard()))
def test_no_agent_exempts_a_span_on_its_provenance(name: str) -> None:
    """The rejected twin, asked of every agent: `provenance` and `safety_liabilities_count` buy nothing."""
    module = _modules_defining_the_span_guard()[name]
    evidence = recorded(target_profile_result())
    for span in ("proven", "safe", "validated"):
        statement = f'the record says "{span}" here'
        assert module.blank_verified_quotes(statement, evidence) == statement, (
            f"{name} exempted {span!r} on a result that only contains it inside a key or its provenance"
        )


@pytest.mark.parametrize("name", sorted(_modules_defining_the_span_guard()))
def test_no_agent_exempts_a_span_the_model_supplied_itself(name: str) -> None:
    """The echo twin, asked of every agent: an argument echoed back is not evidence."""
    module = _modules_defining_the_span_guard()[name]
    statement = f'the rows show it is "{PLANTED_PHRASE}"'
    evidence = recorded(resolve_compound_echo_result())
    assert module.blank_verified_quotes(statement, evidence) == statement, (
        f"{name} let the model quote a phrase it passed in as a tool argument"
    )


@pytest.mark.parametrize("name", sorted(_modules_defining_the_span_guard()))
def test_every_agent_still_accepts_a_whole_value(name: str) -> None:
    """The accepted twin, asked of every agent: the narrowing may not refuse the source's own words."""
    module = _modules_defining_the_span_guard()[name]
    evidence = recorded(stop_reason_result())
    blanked = module.blank_verified_quotes(f'whyStopped as recorded: "{WHY_STOPPED}"', evidence)
    assert WHY_STOPPED not in blanked, f"{name} refused a whole value of a recorded tool result"
