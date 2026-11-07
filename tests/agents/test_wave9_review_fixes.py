"""Wave 9 code-review fixes 3, 8, 10, 15 and 16, each with a refused case and its accepted twin (18.32).

3  `experiment_designer.numbers_in` (also agent 19's sentence guard): digits inside an identifier are not numbers.
8  agent 17: an RNA-seq fold change is literature-sourced only when a verified quote gives it next to "fold".
10 `citation.numbers_supported`: a bare allele "e4"/"ε4" is backed only by an allele, not by "E4 ligase".
15 `critic.audit`: "no doubt" does not negate an overclaim.
16 `hypothesis_critic._status_stated`: documents are named by whole tokens only.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.agents.citation import numbers_supported
from bioagents.agents.experiment_designer import numbers_in
from bioagents.agents.hypothesis_critic import CitedDocument, CritiqueItemInput, _status_stated
from bioagents.critic.audit import tier_and_wording_audit
from tests.agents.test_experiment_designer import (
    ASSUMED_LABEL,
    Run,
    accepted,
    any_failure,
    checklist,
    control,
    failures,
    plan,
    rnaseq,
    search,
    submit,
)
from tests.agents.wave6_fakes import done, turn
from tests.retrieval.helpers import make_chunk

# ------------------------------------------------------------------------- 3: identifier digits


class TestIdentifierDigits:
    @pytest.mark.parametrize("text", [
        "IL-6 levels rose", "(IL-6)", "isoform P10636-8", "HGNC:4177", "variant 19-44908684-T-C",
        "chr19:44908684:T:C", "run on 2026-11-07.", "an IL-6-dependent effect",
    ])
    def test_identifier_gives_no_number(self, text):
        assert numbers_in(text) == []

    def test_il6_backs_no_6(self):
        assert "6" not in numbers_in("IL-6 was raised in patients")

    def test_6_donors_with_evidence_il6_is_refused(self):
        evidence = numbers_in("IL-6 was raised in patients")
        assert [n for n in numbers_in("6 donors were sampled") if n not in evidence] == ["6"]

    def test_6_donors_with_evidence_6_donors_is_accepted(self):
        evidence = numbers_in("Serum IL-6 was measured in 6 donors")
        assert [n for n in numbers_in("6 donors were sampled") if n not in evidence] == []

    @pytest.mark.parametrize("text", ["-1.25 log2FC", "log2FC = -1.25", "log2FC: -1.25", "log2FC:-1.25"])
    def test_negative_value_still_parsed_negative(self, text):
        assert numbers_in(text) == ["-1.25"]

    def test_range_between_pure_numbers_is_two_numbers(self):
        assert numbers_in("ages 60-69") == ["60", "69"]

    def test_fold_and_plain_numbers_kept(self):
        assert numbers_in("a 1.5-fold change in 1,000 cells at ratio 3:1") == ["1.5", "1000", "3", "1"]


# ------------------------------------------------------------------------- 8: RNA-seq fold change source

GLUTAMATE_TEXT = "Cultured neurons were exposed to 1.5 mM glutamate for one day before RNA was sequenced."
FOLD_TEXT = "In the results, TREM2 expression showed a 1.5-fold increase in disease microglia over controls."


def _rnaseq_literature_plan(statement: str, quote: str) -> dict[str, Any]:
    return plan(
        assays=[{"assay": "qpcr", "other_reason": ""}],
        n_biological=20, n_technical=1, sample_size_ref="r1",
        effect_size={"basis": "literature", "result_ref": "",
                     "statement": "The fold change is taken from the cited literature claim."},
        controls=[control("positive", assay="qpcr"), control("negative", assay="qpcr")],
        analysis_plan="A per-gene test at alpha 0.05, fixed before any data are collected.",
        statements=[{"result_ref": "r1", "statement": "rnaseq_power_approx gives 20 per group."}],
        literature_claims=[{"statement": statement,
                            "citations": [{"kind": "quote", "chunk_id": 1, "quote": quote}]}],
        literature_status="found",
    )


def _rnaseq_run(monkeypatch, text: str, body: dict[str, Any]) -> Run:
    script = [turn(search()), turn(rnaseq(), checklist("qpcr")), turn(submit(body)), done()]
    return Run(monkeypatch, script, chunks=[make_chunk(1, text=text, section="results")])


class TestFoldChangeSource:
    def test_millimolar_number_is_not_a_fold_change(self, monkeypatch):
        body = _rnaseq_literature_plan("Neurons were exposed to 1.5 mM glutamate.", "exposed to 1.5 mM glutamate")
        reasons = failures(_rnaseq_run(monkeypatch, GLUTAMATE_TEXT, body))
        assert any_failure(reasons, "effect_size", "fold change 1.5", '"fold"')

    def test_quote_giving_the_fold_change_is_published(self, monkeypatch):
        body = _rnaseq_literature_plan("TREM2 expression showed a 1.5-fold increase.",
                                       "TREM2 expression showed a 1.5-fold increase")
        p = accepted(_rnaseq_run(monkeypatch, FOLD_TEXT, body))
        assert p.effect_size.basis == "literature"
        assert p.effect_size.label == "published, citation checked"

    def test_assumed_twin_still_accepted(self, monkeypatch):
        body = _rnaseq_literature_plan("Neurons were exposed to 1.5 mM glutamate.", "exposed to 1.5 mM glutamate")
        body["effect_size"] = {"basis": "assumed", "result_ref": "",
                               "statement": f"A fold change of 1.5 is {ASSUMED_LABEL}."}
        p = accepted(_rnaseq_run(monkeypatch, GLUTAMATE_TEXT, body))
        assert p.effect_size.basis == "assumed"


# ------------------------------------------------------------------------- 10: bare allele matching


class TestBareAllele:
    @pytest.mark.parametrize("statement", ["ε4 carriers", "e4 carriers"])
    def test_bare_allele_not_backed_by_uppercase_e4(self, statement):
        assert numbers_supported(statement, ["an E4 ligase was studied"]) is False

    @pytest.mark.parametrize("statement,evidence", [
        ("ε4 carriers", "APOE e4 carriers"), ("e4 carriers", "APOE ε4 carriers"), ("ε4 carriers", "ε4 carriers"),
        ("e4 carriers", "e4 carriers"),
    ])
    def test_bare_allele_backed_by_allele(self, statement, evidence):
        assert numbers_supported(statement, [evidence]) is True

    @pytest.mark.parametrize("evidence", ["APOE e4 carriers", "APOE ε4 carriers"])
    def test_apoe4_still_matches_allele_written_apart(self, evidence):
        assert numbers_supported("APOE4 carriers", [evidence]) is True

    def test_case_insensitive_identifiers_kept(self):
        assert numbers_supported("Trem2 variants", ["TREM-2 variants"]) is True
        assert numbers_supported("E4 ligase", ["an E4 ligase"]) is True


# ------------------------------------------------------------------------- 15: "no doubt" is not a negation


def _overclaims(text: str) -> list[str]:
    result = tier_and_wording_audit([{"text": text, "evidence_tier": "literature"}])
    return [w for f in result.flags if f.kind == "overclaim" for w in f.matched]


class TestNoDoubt:
    @pytest.mark.parametrize("text", [
        "There is no doubt this proves X.", "We do not doubt this proves X.", "Without doubt this proves X.",
    ])
    def test_doubt_negation_does_not_hide_overclaim(self, text):
        assert "proves" in _overclaims(text)

    def test_undoubtedly_flagged(self):
        assert "undoubtedly" in _overclaims("This undoubtedly links X to Y.")

    @pytest.mark.parametrize("text", ["We could not confirm X.", "This does not prove X."])
    def test_real_negation_still_accepted(self, text):
        assert _overclaims(text) == []


# ------------------------------------------------------------------------- 16: whole-token document names


def _item(finding: str) -> CritiqueItemInput:
    return CritiqueItemInput(statement_index=0, check="retraction", severity="minor", finding=finding,
                             required_fix="", evidence=[])


class TestStatusNamedWholeToken:
    def test_pmid_not_named_by_longer_document_number(self):
        doc = CitedDocument(document_id=7, pmid="123", retraction_status="unknown")
        assert _status_stated(doc, "unknown", [0], [_item("The retraction status of document 1234 is unknown.")]) \
            is False

    def test_pmid_named_whole(self):
        doc = CitedDocument(document_id=7, pmid="123", retraction_status="unknown")
        assert _status_stated(doc, "unknown", [0], [_item("Retraction status of PMID 123 is unknown.")]) is True

    def test_document_number_not_matched_inside_longer(self):
        doc = CitedDocument(document_id=12, retraction_status=None)
        assert _status_stated(doc, "unknown", [0], [_item("Document 123 has an unknown status.")]) is False
        assert _status_stated(doc, "unknown", [0], [_item("Document 12 has an unknown status.")]) is True

    def test_doi_not_matched_inside_longer_doi(self):
        doc = CitedDocument(document_id=7, doi="10.1000/abc", retraction_status="unknown")
        assert _status_stated(doc, "unknown", [0], [_item("Status of 10.1000/abc5 is unknown.")]) is False
        assert _status_stated(doc, "unknown", [0], [_item("Status of 10.1000/abc.5 is unknown.")]) is False
        assert _status_stated(doc, "unknown", [0], [_item("Status is unknown for 10.1000/ABC.")]) is True
