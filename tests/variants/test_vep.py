"""Ensembl VEP: MANE Select choice, AlphaMissense scope, predictor licences (contract 15.1)."""
from __future__ import annotations

import pytest

from bioagents.variants import LICENCES, VEP_OPTIONS, vep_annotation, vep_lookup

from . import payloads as p
from .conftest import ENSEMBL, html


def _seed(env, consequences, most_severe="missense_variant"):
    env.api.vep[p.V717I_G] = [{"input": p.V717I_G, "assembly_name": "GRCh38",
                               "most_severe_consequence": most_severe, "transcript_consequences": consequences}]


def test_mane_select_is_chosen_even_when_listed_second(env):
    env.api.vep[p.V717I_G] = p.vep_v717i(mane_first=False)
    annotation, details = vep_lookup(env.http, p.agreed_variant())
    assert details["transcript_kind"] == "mane_select"
    assert annotation.transcript == "ENST00000346798.8"
    assert annotation.hgvs_p == "ENSP00000284981.4:p.Val717Ile"
    assert annotation.alphamissense == pytest.approx(0.1028)
    assert annotation.alphamissense_class == "likely_benign"
    assert annotation.cadd_phred == pytest.approx(26.8)
    assert annotation.spliceai is not None and "SYMBOL" not in annotation.spliceai
    assert annotation.spliceai["DP_AG"] == -24
    assert details["transcript_consequence_count"] == 2
    assert details["mane_select_refseq"] == "NM_000484.4"


def test_vep_is_asked_with_the_agreed_genomic_hgvs_and_contract_options(env):
    env.api.vep[p.V717I_G] = p.vep_v717i()
    vep_annotation(env.http, p.agreed_variant())
    (request,) = env.api.on(ENSEMBL)
    assert request.url.path == f"/vep/human/hgvs/{p.V717I_G}"
    assert b"NC_000021.9%3Ag.25891784C%3ET" in request.url.raw_path
    params = dict(request.url.params)
    for key, value in VEP_OPTIONS.items():
        assert params[key] == str(value)
    assert {"mane", "canonical", "AlphaMissense", "CADD", "SpliceAI"} <= set(params)
    assert params["SpliceAI"] == "2"


@pytest.mark.parametrize("terms", [["synonymous_variant"], ["stop_gained"], ["frameshift_variant"],
                                   ["splice_region_variant", "intron_variant"]])
def test_alphamissense_is_dropped_for_anything_but_missense(env, terms):
    _seed(env, [p.vep_consequence(transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
                                  hgvsp=None, terms=terms, mane_select="NM_000484.4",
                                  alphamissense={"am_pathogenicity": 0.99, "am_class": "likely_pathogenic"})],
          most_severe=terms[0])
    annotation = vep_annotation(env.http, p.agreed_variant())
    assert annotation.alphamissense is None
    assert annotation.alphamissense_class is None


def test_alphamissense_kept_when_missense_is_one_of_several_terms(env):
    _seed(env, [p.vep_consequence(transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
                                  hgvsp="ENSP00000284981.4:p.Val717Ile",
                                  terms=["missense_variant", "splice_region_variant"], mane_select="NM_000484.4",
                                  alphamissense={"am_pathogenicity": 0.5, "am_class": "ambiguous"})])
    assert vep_annotation(env.http, p.agreed_variant()).alphamissense == pytest.approx(0.5)


def test_canonical_fallback_is_labelled(env):
    _seed(env, [
        p.vep_consequence(transcript_id="ENST00000000009", hgvsc=None, hgvsp=None, terms=["intron_variant"]),
        p.vep_consequence(transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
                          hgvsp=None, terms=["missense_variant"], canonical=True),
    ])
    annotation, details = vep_lookup(env.http, p.agreed_variant())
    assert details["transcript_kind"] == "canonical"
    assert annotation.transcript == "ENST00000346798.8"


def test_no_transcript_consequence_is_reported_as_none_not_invented(env):
    env.api.vep[p.V717I_G] = [{"most_severe_consequence": "intergenic_variant",
                               "intergenic_consequences": [{"consequence_terms": ["intergenic_variant"]}]}]
    annotation, details = vep_lookup(env.http, p.agreed_variant())
    assert details["transcript_kind"] == "none"
    assert annotation.transcript == ""
    assert annotation.consequence_terms == ["intergenic_variant"]
    assert annotation.alphamissense is None and annotation.cadd_phred is None


def test_an_html_body_is_an_error_never_parsed(env):
    env.api.vep[p.V717I_G] = html()
    with pytest.raises(ValueError):
        vep_annotation(env.http, p.agreed_variant())


def test_contract_licences_for_predictors():
    assert LICENCES["spliceai"].licence == "CC BY-NC 4.0 / Illumina academic"
    assert LICENCES["spliceai"].commercial_use_ok is False
    assert LICENCES["cadd"].licence == "terms not verified"
    assert LICENCES["cadd"].commercial_use_ok is False


# =========================================================================== tool output


def test_tool_blocks_carry_tier_and_licence(env):
    env.api.seed_v717i()
    _result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert out["status"] == "ok"
    assert out["evidence_tier"] == "computational_prediction"
    assert out["commercial_use_ok"] is False  # CADD and SpliceAI are in the result
    consequence = out["consequence"]
    assert consequence["evidence_tier"] == "database"
    assert consequence["transcript_kind"] == "mane_select"
    assert consequence["protein_round_trip_matches"] is True
    scores = out["scores"]
    assert scores["spliceai"]["licence"] == "spliceai: CC BY-NC 4.0 / Illumina academic"
    assert scores["spliceai"]["commercial_use_ok"] is False
    assert scores["cadd"]["licence"] == "cadd: terms not verified"
    assert scores["cadd"]["commercial_use_ok"] is False
    assert scores["alphamissense"]["commercial_use_ok"] is True
    for block in scores.values():
        assert block["evidence_tier"] == "computational_prediction"
    assert out["provenance"]["release"] == "Ensembl 116"
    assert any(s.startswith('AlphaMissense: "likely_benign"') for s in out["statements"])


def test_tool_says_alphamissense_not_applied_for_non_missense(env):
    env.api.seed_v717i()
    _seed(env, [p.vep_consequence(transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
                                  hgvsp=None, terms=["synonymous_variant"], mane_select="NM_000484.4",
                                  alphamissense={"am_pathogenicity": 0.99, "am_class": "likely_pathogenic"})],
          most_severe="synonymous_variant")
    _result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert "alphamissense" not in out["scores"]
    assert "AlphaMissense not applied: it covers missense substitutions only." in out["statements"]
    assert "likely_pathogenic" not in _result.content


def test_tool_flags_a_canonical_fallback(env):
    env.api.seed_v717i()
    _seed(env, [p.vep_consequence(transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
                                  hgvsp=None, terms=["missense_variant"], canonical=True)])
    _result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert out["consequence"]["transcript_kind"] == "canonical"
    assert any("not the MANE reading" in s for s in out["statements"])


def test_tool_reports_ensembl_html_as_an_error(env):
    env.api.seed_v717i()
    env.api.vep[p.V717I_G] = html()
    _result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert out["status"] == "error"
    assert "Nothing can be concluded" in out["message"]


def test_tool_flags_a_protein_round_trip_mismatch(env):
    env.api.seed_v717i()
    _seed(env, [p.vep_consequence(transcript_id="ENST00000346798", hgvsc="ENST00000346798.8:c.2149G>A",
                                  hgvsp="ENSP00000284981.4:p.Val717Leu", terms=["missense_variant"],
                                  mane_select="NM_000484.4")])
    _result, out = env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert out["consequence"]["protein_round_trip_matches"] is False
    assert any("differs from the normaliser" in s for s in out["statements"])
