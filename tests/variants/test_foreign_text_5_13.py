"""Piece 5.13 (contract 17.8 items 1 and 3), attacked: foreign text is masked, our own text is still checked, and
ClinVar is quoted with one sentence everywhere.

Pinned:
* upstream text (ClinVar / gnomAD / VEP lookup errors, gnomAD GraphQL warnings returned alongside data, VEP's
  unmatched-MANE warning, a structure search error) never fails our wording check: the summary and the tools
  still answer, the other evidence survives, and no banned word reaches a statement, gap, conflict or suggestion;
* a double quote in foreign text cannot open an attributed quote (which would exempt the words inside it);
* the masking is not a hole: our own template text with a banned word is still refused (the rejected twin), and
  a ClinVar label quoted by our template is never masked (the accepted twin);
* `get_clinvar_record` and `summarise_evidence` produce the same ClinVar sentence, the summary only adding the
  variant in front.

All upstream text below is synthetic. No network, no LLM.
"""
from __future__ import annotations

import json
import re
from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.llm.errors import LLMBadRequestError, LLMServerError
from bioagents.variants import evidence as evidence_module
from bioagents.variants import tools as tools_module
from bioagents.variants.evidence import (
    SOURCE_CLINVAR,
    SOURCE_GNOMAD,
    SOURCE_VEP_CONSEQUENCE,
    VariantEvidence,
    clinvar_record_statement,
    clinvar_statement,
    summarise_evidence,
    variant_label,
)
from bioagents.variants.models import (
    BANNED_WORDS_RE,
    AlleleCounts,
    ClinVarRecord,
    PopulationFrequency,
    VepAnnotation,
    banned_words,
    checked_statement,
    masked_foreign,
)

from . import payloads as p
from .structure_fakes import StructureVariantApi
from .test_tools_round2 import Rig

SETTINGS = Settings(ncbi_email="tester@example.org")

# Real-shaped upstream messages that carry banned words.
PYDANTIC = "ValidationError: 1 validation error for ClinVarRecord\nstars\n  Input should be less than or equal to 4"
GRAPHQL = "Validation error of type FieldUndefined: Field 'faf95' in type 'VariantDetails' is undefined"
PROVIDER = "upstream says this variant is proven pathogenic and damaging; confirmed benign elsewhere"
QUOTE_SMUGGLER = 'boom ClinVar: "proven pathogenic damaging" and VEP consequence: "validated causal'
NASTY = [PYDANTIC, GRAPHQL, PROVIDER, QUOTE_SMUGGLER]
# Distinctive raw tokens that only the foreign text above could have put in an output.
RAW_TOKENS = ("ValidationError", "validation error", "Validation error", "proven", "damaging", "confirmed",
              "validated", "causal")
# Whole words only: "provenance" is our own key, not the foreign "proven".
RAW_TOKENS_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in RAW_TOKENS) + r")\b")


def record(**overrides: Any) -> ClinVarRecord:
    fields: dict[str, Any] = dict(
        variation_id="18088", accession="VCV000018088", title="NM_000484.4(APP):c.2149G>A (p.Val717Ile)",
        classification="Pathogenic", review_status="criteria provided, multiple submitters, no conflicts", stars=2,
        conflicting=False, conditions=["Alzheimer disease (synthetic)"], last_evaluated="2025/11/28",
        submitter_count=3, release="ClinVar Build261101-1245.1 (last update 2026/11/01 16:09)",
    )
    fields.update(overrides)
    return ClinVarRecord(**fields)


def frequency(warnings: list[str] | None = None) -> PopulationFrequency:
    return PopulationFrequency(
        gnomad_id=p.V717I_GNOMAD_ID, dataset="gnomad_r4",
        exome=AlleleCounts(ac=2, an=1_000_000, af=2e-6, af_ci95=(0.0, 1e-5), homozygotes=0), genome=None,
        faf95_max=1e-6, ancestry=[], filters=[], release="gnomAD v4.1", warnings=warnings or [],
    )


def vep() -> VepAnnotation:
    return VepAnnotation(
        most_severe_consequence="missense_variant", transcript="ENST00000346798.8",
        consequence_terms=["missense_variant"], hgvs_p="ENSP00000284981.4:p.Val717Ile", alphamissense=None,
        alphamissense_class=None, cadd_phred=None, spliceai=None,
    )


def summary(*, clinvar: Any = "default", freq: Any = "default", annotation: Any = "default",
            errors: dict[str, str] | None = None) -> VariantEvidence:
    return summarise_evidence(
        p.agreed_variant(), [record()] if clinvar == "default" else clinvar,
        frequency() if freq == "default" else freq, vep() if annotation == "default" else annotation,
        settings=SETTINGS, lookup_errors=errors, vep_release="116",
    )


def our_texts(evidence: VariantEvidence) -> list[str]:
    return ([i.statement for i in evidence.items] + evidence.acmg_code_suggestions + evidence.conflicts
            + evidence.gaps)


def assert_no_foreign_wording(texts: list[str]) -> None:
    for text in texts:
        assert banned_words(text) == [], text
        assert RAW_TOKENS_RE.search(text) is None, text


# =========================================================================== masked_foreign itself


@pytest.mark.parametrize("text", NASTY)
def test_masked_foreign_leaves_no_banned_word_even_inside_quotes(text):
    masked = masked_foreign(text)
    assert BANNED_WORDS_RE.search(masked) is None, masked  # stronger than banned_words: quotes are no refuge
    assert '"' not in masked
    assert checked_statement(f"Lookup failed ({masked}); nothing is concluded.")


def test_masked_foreign_keeps_the_informative_words():
    masked = masked_foreign(GRAPHQL)
    assert masked.startswith("[...] error of type FieldUndefined: Field 'faf95'")
    assert masked_foreign("LLMServerError: eutils.ncbi.nlm.nih.gov server error (HTTP 503)") == (
        "LLMServerError: eutils.ncbi.nlm.nih.gov server error (HTTP 503)")


@pytest.mark.parametrize("word", ["PROVEN", "Damaging", "pAtHoGeNiC", "Establishes", "confirmation", "proof"])
def test_masked_foreign_is_case_insensitive(word):
    assert masked_foreign(f"x {word} y") == "x [...] y"


@pytest.mark.parametrize("text", NASTY + ["", "plain text", 'a "quoted" b'])
def test_masked_foreign_is_idempotent(text):
    once = masked_foreign(text)
    assert masked_foreign(once) == once


def test_masked_foreign_accepts_an_exception_or_none():
    assert masked_foreign(ValueError("proven")) == "[...]"
    assert masked_foreign(None) == "None"


def test_masked_foreign_handles_a_huge_input():
    huge = ("proven pathogenic " * 20_000) + '"'
    masked = masked_foreign(huge)
    assert BANNED_WORDS_RE.search(masked) is None and '"' not in masked


# =========================================================================== the rejected twin: our own text


@pytest.mark.parametrize("statement", [
    "This variant is pathogenic.", "gnomAD warning: proven damaging", PYDANTIC, f"ClinVar lookup failed ({PROVIDER})",
])
def test_our_own_text_with_a_banned_word_is_still_refused(statement):
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(statement)


def test_an_evidence_item_written_with_a_banned_word_is_still_refused():
    with pytest.raises(ValueError, match="banned wording"):
        evidence_module._item(SOURCE_CLINVAR, "database", "This proves the variant is benign.", {}, "clinvar")


def test_a_tool_statement_with_a_banned_word_is_still_refused(env):
    support = tools_module._make_support(env.http, env.gnomad_http, env.settings, None, lambda: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="banned wording"):
        support.result("ok", "x", tier="database", licence=tools_module.combined_licence("clinvar"),
                       provenance={}, statements=["Our reading: the variant is damaging."])


def test_a_clinvar_label_quoted_by_our_template_is_never_masked():
    """Accepted twin: masking is for foreign text only; ClinVar's own label stays verbatim inside its quote."""
    evidence = summary(clinvar=[record(classification="Likely pathogenic")])
    statement = next(i.statement for i in evidence.items if i.source == SOURCE_CLINVAR)
    assert 'ClinVar classification: "Likely pathogenic"' in statement
    assert "[...]" not in statement


# =========================================================================== summarise_evidence (pure)


@pytest.mark.parametrize("text", NASTY)
@pytest.mark.parametrize("lookup", ["clinvar", "gnomad", "vep"])
def test_a_lookup_error_with_banned_words_is_a_masked_gap_and_the_rest_survives(lookup, text):
    kwargs: dict[str, Any] = {"errors": {lookup: f"ValueError: {text}"}}
    if lookup == "clinvar":
        kwargs["clinvar"] = []
    evidence = summary(**kwargs)
    assert_no_foreign_wording(our_texts(evidence))
    for gap in evidence.gaps:
        assert '"' not in gap, gap
    sources = {i.source for i in evidence.items}
    expected = {SOURCE_CLINVAR, SOURCE_GNOMAD, SOURCE_VEP_CONSEQUENCE, "normalisation"}
    expected -= {"clinvar": {SOURCE_CLINVAR}, "gnomad": {SOURCE_GNOMAD}, "vep": {SOURCE_VEP_CONSEQUENCE}}[lookup]
    assert sources == expected, sources
    label = {"clinvar": "ClinVar lookup failed", "gnomad": "gnomAD lookup failed", "vep": "VEP lookup failed"}[lookup]
    gap = next(g for g in evidence.gaps if g.startswith(label))
    assert "[...]" in gap


def test_all_three_lookups_failing_with_banned_words_still_gives_a_summary():
    evidence = summary(clinvar=[], freq=None, annotation=None,
                       errors={"clinvar": PYDANTIC, "gnomad": GRAPHQL, "vep": PROVIDER})
    assert [i.source for i in evidence.items] == ["normalisation"]
    assert_no_foreign_wording(our_texts(evidence))
    assert sum("[...]" in g for g in evidence.gaps) == 3


@pytest.mark.parametrize("text", NASTY)
def test_gnomad_data_plus_a_banned_word_warning_keeps_the_frequency_item(text):
    evidence = summary(freq=frequency(warnings=[f"gnomAD GraphQL error: {text}"]))
    assert evidence.frequency is not None
    gnomad_items = [i for i in evidence.items if i.source == SOURCE_GNOMAD]
    assert len(gnomad_items) == 1 and gnomad_items[0].value["exome"]["ac"] == 2
    warning_gaps = [g for g in evidence.gaps if g.startswith("gnomAD warning:")]
    assert len(warning_gaps) == 1 and "[...]" in warning_gaps[0]
    assert_no_foreign_wording(our_texts(evidence))
    assert {i.source for i in evidence.items} >= {SOURCE_CLINVAR, SOURCE_VEP_CONSEQUENCE}


def test_only_three_gnomad_warnings_are_listed_and_each_is_masked():
    evidence = summary(freq=frequency(warnings=[f"w{i} proven" for i in range(6)]))
    warning_gaps = [g for g in evidence.gaps if g.startswith("gnomAD warning:")]
    assert warning_gaps == ["gnomAD warning: w0 [...]", "gnomAD warning: w1 [...]", "gnomAD warning: w2 [...]"]


def test_a_foreign_double_quote_cannot_open_an_attributed_quote():
    """Unmasked, 'ClinVar: "proven pathogenic damaging"' would be an exempt attributed quote inside our gap."""
    evidence = summary(clinvar=[], errors={"clinvar": QUOTE_SMUGGLER})
    gap = next(g for g in evidence.gaps if g.startswith("ClinVar lookup failed"))
    assert '"' not in gap
    assert BANNED_WORDS_RE.search(gap) is None, gap


def test_a_foreign_quote_in_a_gnomad_warning_cannot_open_an_attributed_quote():
    evidence = summary(freq=frequency(warnings=[QUOTE_SMUGGLER]))
    gap = next(g for g in evidence.gaps if g.startswith("gnomAD warning:"))
    assert '"' not in gap and BANNED_WORDS_RE.search(gap) is None, gap


# =========================================================================== summarise_evidence tool


@pytest.fixture
def rig(make_env) -> Rig:
    return Rig(make_env(StructureVariantApi()))


def tool_texts(out: dict[str, Any]) -> list[str]:
    return out["statements"] + out["gaps"] + out["conflicts"] + out["acmg_code_suggestions"]


def assert_no_raw_tokens_anywhere(out: dict[str, Any]) -> None:
    found = RAW_TOKENS_RE.findall(json.dumps(out))
    assert found == [], found


def _raiser(exc: Exception):
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise exc
    return boom


@pytest.mark.parametrize(
    "target, exc, label",
    [
        ("clinvar_lookup", ValueError(PYDANTIC), "ClinVar lookup failed"),
        ("clinvar_lookup", LLMServerError(PROVIDER), "ClinVar lookup failed"),
        ("population_frequency", ValueError(f"gnomAD query failed: {GRAPHQL}"), "gnomAD lookup failed"),
        ("vep_lookup", LLMBadRequestError(QUOTE_SMUGGLER), "VEP lookup failed"),
    ],
    ids=["clinvar-pydantic", "clinvar-503", "gnomad-graphql", "vep-quote"],
)
def test_summarise_tool_survives_a_banned_word_lookup_error(rig, monkeypatch, target, exc, label):
    rig.api.seed_v717i()
    monkeypatch.setattr(tools_module, target, _raiser(exc))
    result, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok", out["message"]
    gap = next(g for g in out["gaps"] if g.startswith(label))
    assert "[...]" in gap and '"' not in gap
    for text in tool_texts(out):
        assert banned_words(text) == [], text
    assert_no_raw_tokens_anywhere(out)
    survivors = {i["source"] for i in out["items"]}
    lost = {"clinvar_lookup": SOURCE_CLINVAR, "population_frequency": SOURCE_GNOMAD,
            "vep_lookup": SOURCE_VEP_CONSEQUENCE}[target]
    assert survivors == {SOURCE_CLINVAR, SOURCE_GNOMAD, SOURCE_VEP_CONSEQUENCE, "normalisation",
                         "AlphaMissense", "CADD", "SpliceAI"} - ({lost, "AlphaMissense", "CADD", "SpliceAI"}
                                                                if lost == SOURCE_VEP_CONSEQUENCE else {lost})
    assert len(rig.sink) == 1


def test_summarise_tool_with_gnomad_data_and_a_graphql_warning_over_http_stays_a_success(rig):
    rig.api.seed_v717i()
    rig.api.gnomad[p.V717I_GNOMAD_ID]["errors"] = [{"message": GRAPHQL}, {"message": PROVIDER}]
    result, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok", out
    gnomad = [i for i in out["items"] if i["source"] == SOURCE_GNOMAD]
    assert len(gnomad) == 1 and gnomad[0]["value"]["exome"]["ac"] == 2
    warning_gaps = [g for g in out["gaps"] if g.startswith("gnomAD warning:")]
    assert len(warning_gaps) == 2 and all("[...]" in g for g in warning_gaps)
    assert "FieldUndefined" in warning_gaps[0]  # the informative part survives the masking
    for text in tool_texts(out):
        assert banned_words(text) == [], text
    assert_no_raw_tokens_anywhere(out)
    assert rig.sink and rig.sink[0].frequency is not None


def test_summarise_tool_with_a_gnomad_query_failure_over_http_is_a_masked_gap(rig):
    rig.api.seed_v717i()
    rig.api.gnomad[p.V717I_GNOMAD_ID] = {"errors": [{"message": GRAPHQL}], "data": {"variant": None}}
    result, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok", out
    assert not any(i["source"] == SOURCE_GNOMAD for i in out["items"])
    assert not any(s.startswith("PM2") for s in out["acmg_code_suggestions"])  # an error is never "not observed"
    gap = next(g for g in out["gaps"] if g.startswith("gnomAD lookup failed"))
    assert "[...]" in gap and "FieldUndefined" in gap
    assert_no_raw_tokens_anywhere(out)


def test_population_frequency_tool_with_a_banned_word_warning_answers_ok(rig):
    rig.api.seed_v717i()
    rig.api.gnomad[p.V717I_GNOMAD_ID]["errors"] = [{"message": GRAPHQL}]
    result, out = rig.run("get_population_frequency", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok", out
    assert out["exome"]["ac"] == 2
    for statement in out["statements"]:
        assert banned_words(statement) == [], statement


@pytest.mark.parametrize("exc", [ValueError(PYDANTIC), LLMServerError(PROVIDER)], ids=["pydantic", "503"])
def test_clinvar_tool_reports_a_banned_word_lookup_error_as_an_error_result(rig, monkeypatch, exc):
    rig.api.seed_v717i()
    monkeypatch.setattr(tools_module, "clinvar_lookup", _raiser(exc))
    result, out = rig.run("get_clinvar_record", {"variant": p.V717I_C})
    assert result.ok, out  # a tool result, never a bare exception from the registry
    assert out["status"] == "error" and "records" not in out
    assert "Nothing can be concluded" in out["message"]


# =========================================================================== get_vep_annotation unmatched MANE


def test_vep_tool_masks_a_banned_word_mane_warning_and_answers_ok(rig):
    # Wave 5c review: vep.py masks the provider values inside its own warning template (and the tool checks the
    # template), so the smuggled text enters through VEP's payload, the way it would live.
    rig.api.seed_v717i()
    stranger = p.vep_consequence(transcript_id="ENST00000999999", hgvsc="ENST00000999999.1:c.1A>G", hgvsp=None,
                                 terms=["missense_variant"], mane_select="NM_999999.1")
    stranger["gene_symbol"] = QUOTE_SMUGGLER
    payload = p.vep_v717i()
    payload[0]["transcript_consequences"] = [stranger]
    rig.api.vep[p.V717I_G] = payload
    result, out = rig.run("get_vep_annotation", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok", out
    masked = [s for s in out["statements"] if "could not be matched" in s]
    assert len(masked) == 1 and "[...]" in masked[0] and '"' not in masked[0]
    for statement in out["statements"]:
        assert BANNED_WORDS_RE.search(statement) is None, statement
    assert out["consequence"]["transcript_kind"] == "mane_select_unmatched"


def test_vep_tool_masks_a_banned_gene_symbol_from_a_real_unmatched_mane_payload(rig):
    """Over HTTP: VEP's MANE consequence names another gene whose (synthetic) symbol trips the banned list."""
    rig.api.seed_v717i()
    stranger = p.vep_consequence(transcript_id="ENST00000999999", hgvsc="ENST00000999999.1:c.1A>G", hgvsp=None,
                                 terms=["missense_variant"], mane_select="NM_999999.1")
    stranger["gene_symbol"] = "CONFIRM1"
    payload = p.vep_v717i()
    payload[0]["transcript_consequences"] = [stranger]
    rig.api.vep[p.V717I_G] = payload
    result, out = rig.run("get_vep_annotation", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok", out
    assert out["consequence"]["transcript_kind"] == "mane_select_unmatched"
    assert any("could not be matched" in s and "[...]" in s for s in out["statements"]), out["statements"]
    for statement in out["statements"]:
        assert banned_words(statement) == [], statement


# =========================================================================== link_variant_to_structure


def test_link_tool_masks_a_banned_word_structure_search_error(rig, monkeypatch):
    """Contract 17.8 item 1 covers 'any provider message' interpolated into our statements; the structure search
    error is one ("The structure search failed (...)")."""
    rig.api.seed_v717i().seed_app_protein()
    monkeypatch.setattr(tools_module, "find_structures",
                        _raiser(LLMBadRequestError('RCSB: "query validation failed" (proven malformed)')))
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok", (
        "a structure search error carrying a banned word turned the whole link result into an error: "
        f"{out.get('message')}")
    assert out["structures"] == [] and out["structures_error"]
    failed = [s for s in out["statements"] if s.startswith("The structure search failed")]
    assert len(failed) == 1 and '"' not in failed[0] and BANNED_WORDS_RE.search(failed[0]) is None, failed


# =========================================================================== one ClinVar sentence


RECORDS = [
    pytest.param(dict(stars=4, review_status="practice guideline"), id="4-stars"),
    pytest.param(dict(stars=3, review_status="reviewed by expert panel"), id="3-stars"),
    pytest.param(dict(stars=2), id="2-stars"),
    pytest.param(dict(stars=1, review_status="criteria provided, single submitter"), id="1-star"),
    pytest.param(dict(stars=1, review_status="criteria provided, conflicting classifications", conflicting=True,
                      classification="Conflicting classifications of pathogenicity"), id="1-star-conflicting"),
    pytest.param(dict(stars=0, review_status="no assertion criteria provided", classification="Benign"),
                 id="0-stars"),
    pytest.param(dict(classification='Pathogenic"; this proves it is benign "'), id="embedded-quotes"),
    pytest.param(dict(classification="  Likely\n pathogenic  "), id="whitespace"),
]


@pytest.mark.parametrize("fields", RECORDS)
def test_summary_item_is_the_shared_sentence_with_the_variant_in_front(fields):
    rec = record(**fields)
    variant = p.agreed_variant()
    shared = clinvar_record_statement(rec)
    assert clinvar_statement(variant, rec) == f"{variant_label(variant)}: {shared}"
    item = next(i for i in summary(clinvar=[rec]).items if i.source == SOURCE_CLINVAR)
    assert item.statement == f"{variant_label(variant)}: {shared}"
    assert tools_module._clinvar_view(rec)["statement"] == shared
    assert shared.startswith("ClinVar classification: \"") and shared.count('"') == 4
    assert banned_words(shared) == [] and banned_words(item.statement) == []
    assert ("Limited review (0-1 stars): not a settled classification." in shared) is (rec.stars <= 1)
    assert ("ClinVar reports conflicting submissions for this record." in shared) is rec.conflicting


def test_the_tool_uses_the_evidence_template_object():
    assert tools_module._clinvar_statement is evidence_module.clinvar_record_statement


TOOL_RECORDS = [
    pytest.param(dict(review_status="practice guideline"), 4, id="4-stars"),
    pytest.param(dict(review_status="reviewed by expert panel"), 3, id="3-stars"),
    pytest.param(dict(), 2, id="2-stars"),
    pytest.param(dict(review_status="criteria provided, single submitter"), 1, id="1-star"),
    pytest.param(dict(review_status="criteria provided, conflicting classifications",
                      classification="Conflicting classifications of pathogenicity"), 1, id="conflicting"),
    pytest.param(dict(review_status="no assertion criteria provided", classification="Benign"), 0, id="0-stars"),
    pytest.param(dict(classification='Pathogenic"; benign'), 2, id="embedded-quote"),
]


@pytest.mark.parametrize("doc, stars", TOOL_RECORDS)
def test_get_clinvar_record_and_summarise_evidence_give_the_same_sentence(rig, doc, stars):
    rig.api.seed_v717i()
    rig.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, **doc)
    _r1, clinvar_out = rig.run("get_clinvar_record", {"variant": p.V717I_C})
    _r2, summary_out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert clinvar_out["status"] == "ok" and summary_out["status"] == "ok", (clinvar_out, summary_out)
    (tool_record,) = clinvar_out["records"]
    assert tool_record["stars"] == stars
    tool_sentence = tool_record["statement"]
    assert clinvar_out["statements"] == [tool_sentence]
    (item,) = [i for i in summary_out["items"] if i["source"] == SOURCE_CLINVAR]
    prefix = item["statement"][: len(item["statement"]) - len(tool_sentence)]
    assert item["statement"].endswith(tool_sentence)
    assert prefix.endswith(": ") and p.V717I_G in prefix and p.V717I_C in prefix
    assert re.fullmatch(r"[^\"]*", prefix), "the variant prefix must not carry a quote"
    assert item["statement"] in summary_out["statements"]
