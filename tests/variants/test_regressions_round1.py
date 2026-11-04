"""Regression tests for the round 1 review fixes in `bioagents.variants` (contract 15.1, 15.10, 16.8 note).

Covered: the Mutalyzer tie-break counts only genomic alleles; the services and statements name only the
services that agreed; single-source wording; >= 50 bp single-position delins refused before any request;
URL-like variant text rejected by validation while Ensembl/chr inputs pass; the attributed-quote exemption is
narrow; VEP picks the variant's own MANE consequence and labels an unmatched one; expected errors after
normalisation become `status: "error"` results; gnomAD answers for another variant are refused; GraphQL errors
that come with data are surfaced as warnings.

All services are the in-memory `VariantApi` from conftest (httpx.MockTransport). No network, no LLM.
"""
from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.llm.errors import LLMServerError
from bioagents.variants import tools as variant_tools
from bioagents.variants.models import banned_words, checked_statement
from bioagents.variants.normalise import SERVICE_CLINGEN, SERVICE_MUTALYZER, SERVICE_VV
from bioagents.variants.tools import VariantInput

from . import payloads as p
from .conftest import GNOMAD, MUTALYZER, VariantApi, status

# --------------------------------------------------------------------------- helpers


def assert_error_result(result: Any, out: Any, *, tier: str) -> None:
    """A tool result in the fixed error shape: ok at the registry, status first, tier, licence, provenance."""
    assert result.ok, result.content
    assert isinstance(out, dict)
    assert list(out)[:2] == ["status", "message"]
    assert out["status"] == "error"
    assert out["evidence_tier"] == tier
    assert isinstance(out["licence"], str) and out["licence"]
    assert isinstance(out["commercial_use_ok"], bool)
    provenance = out["provenance"]
    assert provenance["tool_version"] == variant_tools.TOOL_VERSION
    assert provenance["timestamp"]
    assert provenance["parameters"]["variant"] == p.V717I_C


# --------------------------------------------------------------------------- Mutalyzer tie-break


@pytest.mark.parametrize(
    "mutalyzer",
    [
        p.mutalyzer_doc(p.V717I_C),  # only the echoed transcript c. description
        p.mutalyzer_doc(p.mutalyzer_key(p.V717I_C)),  # live shape with no `g` group: chromosome-selector c. only
        p.mutalyzer_doc(p.V717I_C, p.mutalyzer_key(p.V717I_C), "ENST00000346798.8:c.2149G>A"),  # c. forms only
    ],
    ids=["echo_only", "selector_c_only", "several_c_forms"],
)
def test_mutalyzer_with_only_transcript_descriptions_ends_in_disagree(make_env, mutalyzer):
    """An echoed c. description never counts as siding with anyone: only genomic alleles are compared."""
    api = VariantApi().seed_disagreement(mutalyzer=mutalyzer)
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "refused"
    assert out["refusal_kind"] == "disagree"
    assert out["may_continue"] is False
    assert out["variant"]["agreement"] == "disagree"
    assert out["variant"]["hgvs_g"] == ""
    assert len(api.on(MUTALYZER)) == 1
    # Mutalyzer is asked for the chromosomal mapping, never for the bare transcript description.
    assert api.on(MUTALYZER)[0].url.path == f"/api/normalize/{p.mutalyzer_key(p.V717I_C)}"


@pytest.mark.parametrize(
    "mutalyzer",
    [
        p.mutalyzer_selector_doc("NC_000021.9:g.99999C>T"),  # a third allele
        p.mutalyzer_selector_doc(p.V717I_G, p.ALT_G),  # both sides' alleles
        p.mutalyzer_selector_doc("NC_000021.8:g.27264096C>T"),  # a GRCh37 allele only: never compared
    ],
    ids=["neither", "both", "grch37_only"],
)
def test_transcript_tie_break_without_exactly_one_side_in_the_genomic_alleles_is_disagree(make_env, mutalyzer):
    api = VariantApi().seed_disagreement(mutalyzer=mutalyzer)
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "refused" and out["refusal_kind"] == "disagree"
    assert out["variant"]["hgvs_g"] == ""


def test_transcript_tie_break_counts_a_side_only_through_equivalent_g(make_env):
    """New rule (15.9): ClinGen's GRCh38 hgvs_g listed in Mutalyzer's `equivalent_descriptions.g` wins, even
    though `normalized_description` is still the c. form."""
    api = VariantApi().seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.V717I_G))
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    assert out["variant"]["agreement"] == "agree"
    assert out["variant"]["hgvs_g"] == p.V717I_G
    assert out["variant"]["services"] == [SERVICE_CLINGEN, SERVICE_MUTALYZER]


@pytest.mark.parametrize(
    "text, clingen_doc, vv_doc",
    [
        (  # Ensembl transcript input: Mutalyzer rejects an Ensembl selector (422 ENOSELECTORFOUND)
            "ENST00000346798.8:c.2149G>A",
            p.clingen_v717i(),
            p.vv_doc(p.ALT_G, p.ALT_C, vcf=("21", "25891785", "C", "T")),
        ),
        (  # RefSeqGene input: no chromosome-selector form exists for it
            "NG_007376.2:g.278283G>A",
            p.clingen_v717i(),
            p.vv_doc(p.ALT_G, p.ALT_C, vcf=("21", "25891785", "C", "T")),
        ),
    ],
    ids=["ENST", "NG"],
)
def test_ensembl_and_refseqgene_inputs_fail_safe_to_disagree(make_env, text, clingen_doc, vv_doc):
    """No Mutalyzer form can carry a genomic allele for these inputs, so the tie stays a disagreement. Even an
    answer siding with ClinGen, were one ever requested, must not be used."""
    api = VariantApi()
    api.clingen[text] = clingen_doc
    api.vv[text] = vv_doc
    api.mutalyzer[text] = p.mutalyzer_doc(p.V717I_G)  # would side with ClinGen if it were (wrongly) asked
    api.seed_gene(p.APP)
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": text})
    assert result.ok, out
    assert out["status"] == "refused" and out["refusal_kind"] == "disagree"
    assert out["variant"]["hgvs_g"] == ""
    assert api.on(MUTALYZER) == []


def test_clingen_winning_tie_break_names_only_clingen_and_mutalyzer(make_env):
    api = VariantApi().seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.V717I_G))
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    assert out["variant"]["agreement"] == "agree"
    assert out["variant"]["services"] == [SERVICE_CLINGEN, SERVICE_MUTALYZER]
    assert out["variant"]["hgvs_g"] == p.V717I_G
    assert out["statements"], out
    for statement in out["statements"]:
        assert SERVICE_VV not in statement
    assert SERVICE_CLINGEN in out["statements"][0]
    assert SERVICE_MUTALYZER in out["statements"][0]
    assert "variantvalidator" not in out["licence"].lower()


def test_variantvalidator_winning_tie_break_names_it_and_not_clingen(make_env):
    api = VariantApi().seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.ALT_G))
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    assert out["variant"]["services"] == [SERVICE_VV, SERVICE_MUTALYZER]
    assert out["variant"]["hgvs_g"] == p.ALT_G
    assert SERVICE_VV in out["statements"][0]
    for statement in out["statements"]:
        assert SERVICE_CLINGEN not in statement


def test_single_source_statement_says_not_cross_checked(make_env):
    api = VariantApi()
    api.clingen[p.V717I_C] = p.clingen_v717i()
    api.vv[p.V717I_C] = status(503)
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    assert out["variant"]["agreement"] == "single_source"
    assert out["variant"]["services"] == [SERVICE_CLINGEN]
    assert "not cross-checked" in out["statements"][0]
    assert SERVICE_VV not in out["statements"][0]


# --------------------------------------------------------------------------- >= 50 bp single-position delins


@pytest.mark.parametrize(
    "variant, numbering",
    [
        ("21-25891784-C-G" + "A" * 55, "genomic"),  # VCF-style: becomes 25891784delinsGAAA... (one position)
        ("NC_000021.9:g.25891784delins" + "A" * 55, "hgvs"),
    ],
    ids=["genomic_vcf", "genomic_hgvs"],
)
def test_single_position_delins_of_50bp_or_more_is_refused_with_no_request(env, variant, numbering):
    result, out = env.run("normalise_variant", {"variant": variant, "numbering": numbering})
    assert result.ok, out
    assert out["status"] == "unsupported"
    assert out["refusal_kind"] == "unsupported"
    assert out["may_continue"] is False
    assert env.api.requests == []


def test_single_position_delins_under_50bp_is_not_refused_as_structural(env):
    """Control: 49 inserted bases are not a structural variant (it goes on to the normalisers)."""
    variant = "NC_000021.9:g.25891784delins" + "A" * 49
    env.api.clingen[variant] = p.clingen_allele(None, None)
    env.api.vv[variant] = p.vv_doc(None, None, flag="warning", warnings=["synthetic: rejected"])
    _, out = env.run("normalise_variant", {"variant": variant})
    assert out["status"] != "unsupported"
    assert env.api.requests  # the normalisers were asked


# --------------------------------------------------------------------------- URL-like text vs legitimate text


@pytest.mark.parametrize(
    "text",
    ["//host/x", "HTTP://x", "data:text/plain;base64,QUJD", "https://evil.example.org/x", " ftp://x", "file:x"],
)
def test_url_like_variant_text_is_rejected_by_validation_before_any_request(env, text):
    with pytest.raises(ValidationError):
        VariantInput.model_validate({"variant": text}, strict=True)
    result = env.registry.execute("normalise_variant", {"variant": text}, env.ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert env.api.requests == []


@pytest.mark.parametrize(
    "args",
    [
        {"variant": "ENST00000346798.8:c.1A>G"},
        {"variant": "NM_000484.4:c.2149G>A"},
        {"variant": "chr21:25891784:C:T", "numbering": "genomic"},
        {"variant": "chr21-25891784-C-T", "numbering": "genomic"},
        {"variant": "21:25891784:C:T", "numbering": "genomic"},
    ],
)
def test_legitimate_variant_text_with_a_colon_still_passes_validation(args):
    parsed = VariantInput.model_validate(args, strict=True)
    assert parsed.variant == args["variant"]


# --------------------------------------------------------------------------- attributed-quote exemption


def test_clinvar_classification_quote_is_exempt():
    statement = 'ClinVar classification: "Pathogenic"'
    assert banned_words(statement) == []
    assert checked_statement(statement) == statement


def test_free_text_between_source_and_colon_is_not_exempt():
    statement = 'ClinVar now classification: "Pathogenic"'
    assert banned_words(statement) == ["pathogenic"]
    with pytest.raises(ValueError):
        checked_statement(statement)


# --------------------------------------------------------------------------- VEP transcript choice


def _mane(transcript_id: str, version: int, refseq: str, hgnc: str, symbol: str, terms: list[str],
          hgvsp: str | None = None) -> dict[str, Any]:
    item = p.vep_consequence(
        transcript_id=transcript_id, hgvsc=f"{transcript_id}.{version}:c.10G>A", hgvsp=hgvsp, terms=terms,
        mane_select=refseq,
    )
    item["hgnc_id"] = hgnc
    item["gene_symbol"] = symbol
    return item


def _vep_payload(consequences: list[dict[str, Any]], most_severe: str = "stop_gained") -> list[dict[str, Any]]:
    return [{
        "input": p.V717I_G,
        "assembly_name": "GRCh38",
        "most_severe_consequence": most_severe,
        "transcript_consequences": consequences,
    }]


OTHER_GENE = _mane("ENST00000999999", 1, "NM_999999.1", "HGNC:99999", "OTHERGENE", ["intron_variant"])
SECOND_OTHER = _mane("ENST00000888888", 2, "NM_888888.2", "HGNC:88888", "THIRDGENE", ["upstream_gene_variant"])
OWN = p.vep_consequence(
    transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
    hgvsp="ENSP00000284981.4:p.Val717Ile", terms=["missense_variant"], mane_select="NM_000484.4",
)


def test_vep_picks_the_variants_own_mane_consequence_when_another_gene_is_listed_first(make_env):
    api = VariantApi().seed_v717i()
    api.vep[p.V717I_G] = _vep_payload([OTHER_GENE, OWN])
    env = make_env(api)
    result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    consequence = out["consequence"]
    assert consequence["transcript"] == "ENST00000346798.8"
    assert consequence["transcript_kind"] == "mane_select"
    assert consequence["mane_select_refseq"] == "NM_000484.4"
    assert consequence["consequence_terms"] == ["missense_variant"]
    assert consequence["most_severe_across_all_transcripts"] == "stop_gained"
    assert "stop_gained" not in out["statements"][0]
    assert "OTHERGENE" not in " ".join(out["statements"])


def test_vep_with_no_matching_mane_consequence_is_labelled_unmatched_with_a_warning(make_env):
    api = VariantApi().seed_v717i()
    api.vep[p.V717I_G] = _vep_payload([OTHER_GENE, SECOND_OTHER])
    env = make_env(api)
    result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    consequence = out["consequence"]
    assert consequence["transcript_kind"] == "mane_select_unmatched"
    assert consequence["consequence_terms"] == ["intron_variant"]
    statements = out["statements"]
    assert "mane_select_unmatched" in statements[0]
    assert any("could not be matched" in s for s in statements), statements
    # The most severe consequence across all transcripts is never shown as this transcript's consequence.
    for statement in statements:
        assert "stop_gained" not in statement


def test_banned_word_reaching_a_vep_statement_becomes_an_error_result(make_env):
    api = VariantApi().seed_v717i()
    poisoned = dict(OWN, consequence_terms=["missense_variant", "pathogenic variant"])
    api.vep[p.V717I_G] = _vep_payload([poisoned])
    env = make_env(api)
    result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert_error_result(result, out, tier="computational_prediction")
    assert out["statements"] == []


def test_vep_server_error_after_normalisation_becomes_an_error_result(make_env):
    api = VariantApi().seed_v717i()
    api.vep[p.V717I_G] = status(503)
    env = make_env(api)
    result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert_error_result(result, out, tier="computational_prediction")
    assert "LLMServerError" in out["message"]


def test_llm_error_escaping_after_normalisation_becomes_an_error_result(make_env, monkeypatch):
    """An LLMError raised outside the tool's own try blocks is turned into a result by the guard."""
    api = VariantApi().seed_v717i()
    api.vep[p.V717I_G] = p.vep_v717i()
    env = make_env(api)

    def boom(_http: Any) -> str:
        raise LLMServerError("rest.ensembl.org server error (HTTP 503)")

    monkeypatch.setattr(variant_tools, "ensembl_release", boom)
    result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert_error_result(result, out, tier="computational_prediction")


def test_banned_word_in_a_clinvar_statement_becomes_an_error_result(make_env, monkeypatch):
    api = VariantApi().seed_v717i()
    env = make_env(api)
    monkeypatch.setattr(variant_tools, "_clinvar_statement", lambda record: "This proves the variant matters.")
    result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert_error_result(result, out, tier="database")


# --------------------------------------------------------------------------- gnomAD identity and errors


def _gnomad_block() -> dict[str, Any]:
    return p.gnomad_block(2, 1_000_000, populations=[{"id": "nfe", "ac": 2, "an": 500_000, "homozygote_count": 0}])


def test_gnomad_answer_for_a_different_variant_is_refused(make_env):
    api = VariantApi().seed_v717i()
    api.gnomad[p.V717I_GNOMAD_ID] = p.gnomad_variant(p.ALT_GNOMAD_ID, exome=_gnomad_block(), genome=None)
    env = make_env(api)
    result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "refused"
    assert out["refusal_kind"] == "not_queryable"
    assert "exome" not in out and "ancestry" not in out
    assert len(api.on(GNOMAD)) == 1


def test_gnomad_answer_with_no_variant_id_is_refused(make_env):
    api = VariantApi().seed_v717i()
    payload = p.gnomad_variant(p.V717I_GNOMAD_ID, exome=_gnomad_block(), genome=None)
    del payload["data"]["variant"]["variant_id"]
    api.gnomad[p.V717I_GNOMAD_ID] = payload
    env = make_env(api)
    result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "refused"
    assert out["refusal_kind"] == "not_queryable"
    assert "exome" not in out


def test_gnomad_graphql_errors_alongside_data_are_reported_as_warnings(make_env):
    api = VariantApi().seed_v717i()
    payload = p.gnomad_variant(p.V717I_GNOMAD_ID, exome=_gnomad_block(), genome=None)
    payload["errors"] = [{"message": "genome field temporarily unavailable"}]
    api.gnomad[p.V717I_GNOMAD_ID] = payload
    env = make_env(api)
    result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    assert out["exome"]["ac"] == 2
    assert any("genome field temporarily unavailable" in w for w in out["warnings"]), out["warnings"]
