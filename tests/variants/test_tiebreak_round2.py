"""Piece 5.2's real Mutalyzer tie-break (contract 15.1, 15.9 Mutalyzer bullet), attacked.

Rule under test: when ClinGen and VariantValidator read different GRCh38 alleles, Mutalyzer is asked for the
chromosomal mapping (`NC_...(NM_...):c...`, percent-encoded) and a side wins only if exactly one side's GRCh38
hgvs_g is among Mutalyzer's genomic alleles. A wrong chromosome or Ensembl selector (422 ENOSELECTORFOUND), a
sequence mismatch (422 ESEQUENCEMISMATCH), both alleles listed, or only c. descriptions -> `disagree`. After a
win, `services` and the statement name exactly the winner and Mutalyzer.

All services are the in-memory `VariantApi` (httpx.MockTransport). No network, no LLM.
"""
from __future__ import annotations

import pytest

from bioagents.variants import VariantQuery, normalise_variant
from bioagents.variants.normalise import SERVICE_CLINGEN, SERVICE_MUTALYZER, SERVICE_VV

from . import payloads as p
from .conftest import MUTALYZER, VariantApi, status

CHR1 = "NC_000001.11"
CHR21 = "NC_000021.9"
CHR1_ALLELE = "NC_000001.11:g.155235843T>C"  # synthetic: a reading on the wrong chromosome
NO_SELECTOR = {"custom": {"errors": [{"code": "ENOSELECTORFOUND", "details": "selector not found"}]}}
SEQ_MISMATCH = {"custom": {"errors": [{"code": "ESEQUENCEMISMATCH", "details": "reference mismatch"}]}}


def norm(env, text: str):
    return normalise_variant(env.http, VariantQuery(text=text), structure_http=env.structure_http)


def seed_cross_chromosome(api: VariantApi) -> None:
    """ClinGen reads V717I on chromosome 21; VariantValidator (wrongly) reads an allele on chromosome 1."""
    api.clingen[p.V717I_C] = p.clingen_v717i()
    api.vv[p.V717I_C] = p.vv_doc(CHR1_ALLELE, p.ALT_C, vcf=("1", "155235843", "T", "C"))
    api.seed_gene(p.APP)


# --------------------------------------------------------------------------- 422s and fail-safe paths


def test_wrong_chromosome_422_for_every_request_is_disagree(env):
    """Both readings on chromosome 1, where the transcript does not lie: Mutalyzer answers 422 -> disagree."""
    env.api.clingen[p.V717I_C] = p.clingen_allele(p.V717I_CA, CHR1_ALLELE, hgvs_c=p.V717I_C)
    env.api.vv[p.V717I_C] = p.vv_doc("NC_000001.11:g.155235844T>C", p.ALT_C, vcf=("1", "155235844", "T", "C"))
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C, CHR1)] = status(422, NO_SELECTOR)
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert variant.hgvs_g == "" and variant.clingen_ca_id is None
    assert variant.services == [SERVICE_CLINGEN, SERVICE_VV, SERVICE_MUTALYZER]
    assert len(env.api.on(MUTALYZER)) == 1  # 422 is not retried


def test_cross_chromosome_readings_ask_both_chromosomes_and_count_only_the_one_that_maps(env):
    """The chromosome-1 request answers 422; the chromosome-21 one lists ClinGen's allele -> ClinGen wins."""
    seed_cross_chromosome(env.api)
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C, CHR1)] = status(422, NO_SELECTOR)
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C, CHR21)] = p.mutalyzer_selector_doc(p.V717I_G)
    variant = norm(env, p.V717I_C)
    asked = sorted(r.url.path for r in env.api.on(MUTALYZER))
    assert asked == sorted(f"/api/normalize/{p.mutalyzer_key(p.V717I_C, c)}" for c in (CHR1, CHR21))
    assert variant.agreement == "agree"
    assert variant.hgvs_g == p.V717I_G
    assert variant.services == [SERVICE_CLINGEN, SERVICE_MUTALYZER]


def test_cross_chromosome_readings_with_both_requests_422_is_disagree(env):
    seed_cross_chromosome(env.api)
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C, CHR1)] = status(422, NO_SELECTOR)
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C, CHR21)] = status(422, NO_SELECTOR)
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert variant.hgvs_g == ""


def test_sequence_mismatch_422_is_disagree(env):
    env.api.seed_disagreement(mutalyzer=status(422, SEQ_MISMATCH))
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert variant.hgvs_g == "" and variant.gnomad_id is None and variant.rsids == []
    assert any("Mutalyzer gave no GRCh38 genomic mapping" in w for w in variant.warnings), variant.warnings


def test_ensembl_transcript_input_never_reaches_mutalyzer_and_is_disagree(env):
    """An Ensembl selector answers 422 ENOSELECTORFOUND live, so no request is made and the tie fails safe."""
    text = "ENST00000346798.8:c.2149G>A"
    env.api.clingen[text] = p.clingen_v717i()
    env.api.vv[text] = p.vv_doc(p.ALT_G, p.ALT_C, vcf=("21", "25891785", "C", "T"))
    variant = norm(env, text)
    assert variant.agreement == "disagree"
    assert env.api.on(MUTALYZER) == []


def test_chromosome_selector_input_with_an_ensembl_selector_answering_422_is_disagree(env):
    """A user-supplied NC_(ENST) form goes to Mutalyzer as it is; its 422 leaves the disagreement standing."""
    text = "NC_000021.9(ENST00000346798.8):c.2149G>A"
    env.api.clingen[text] = p.clingen_v717i()
    env.api.vv[text] = p.vv_doc(p.ALT_G, p.ALT_C, vcf=("21", "25891785", "C", "T"))
    env.api.mutalyzer[text] = status(422, NO_SELECTOR)
    variant = norm(env, text)
    assert variant.agreement == "disagree"
    assert len(env.api.on(MUTALYZER)) == 1


def test_both_alleles_present_in_g_is_disagree_and_names_both_readings(env):
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.V717I_G, p.ALT_G))
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    joined = " ".join(variant.warnings)
    assert p.V717I_G in joined and p.ALT_G in joined
    assert "exactly one" in joined


def test_one_allele_in_normalized_and_the_other_in_g_is_still_both(env):
    """Alleles are gathered from normalized_description and the g list alike: two sides present -> disagree."""
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_doc(p.V717I_G, g=[p.ALT_G]))
    assert norm(env, p.V717I_C).agreement == "disagree"


def test_an_echoed_c_description_plus_a_third_allele_never_counts(env):
    doc = p.mutalyzer_doc(p.V717I_C, p.V717I_C, p.ALT_C, g=["NC_000021.9:g.1C>T"])
    env.api.seed_disagreement(mutalyzer=doc)
    assert norm(env, p.V717I_C).agreement == "disagree"


def test_a_side_with_no_genomic_reading_can_never_win(env):
    """VariantValidator rejected the description: even if Mutalyzer lists a third allele, nothing is handed on."""
    env.api.seed_v717i()
    env.api.vv[p.V717I_C] = p.vv_reference_mismatch()
    env.api.mutalyzer[p.mutalyzer_key(p.V717I_C)] = p.mutalyzer_selector_doc("NC_000021.9:g.2C>T")
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"


def test_malformed_mutalyzer_bodies_are_disagree(env):
    """A list, a g group that is not a list, or items that are not objects: no allele is read from them."""
    env.api.seed_disagreement(mutalyzer={"normalized_description": None,
                                         "equivalent_descriptions": {"g": "NC_000021.9:g.25891784C>T"}})
    assert norm(env, p.V717I_C).agreement == "disagree"


def test_mutalyzer_server_error_is_retried_then_disagree(env):
    env.api.seed_disagreement(mutalyzer=status(503))
    variant = norm(env, p.V717I_C)
    assert variant.agreement == "disagree"
    assert len(env.api.on(MUTALYZER)) >= 2, "a 5xx is retried with backoff before giving up"
    assert env.time.sleeps == sorted(env.time.sleeps), "waits must not shrink between retries"


# --------------------------------------------------------------------------- winners and naming


@pytest.mark.parametrize(
    "allele, winner, loser",
    [(p.V717I_G, SERVICE_CLINGEN, SERVICE_VV), (p.ALT_G, SERVICE_VV, SERVICE_CLINGEN)],
    ids=["clingen_wins", "variantvalidator_wins"],
)
def test_winner_and_mutalyzer_are_the_only_services_named(make_env, allele, winner, loser):
    api = VariantApi().seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(allele))
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok"
    assert out["variant"]["services"] == [winner, SERVICE_MUTALYZER]
    assert out["variant"]["hgvs_g"] == allele
    first = out["statements"][0]
    assert first.startswith(f"{winner} and {SERVICE_MUTALYZER} read this as {allele}"), first
    for statement in out["statements"]:
        assert loser not in statement
    tie_break = [w for w in out["variant"]["warnings"] if w.startswith("tie-break")]
    assert len(tie_break) == 1 and f"agrees with {winner}" in tie_break[0]
    licence = out["licence"].lower()
    assert "mutalyzer:" in licence
    assert ("clingen:" in licence) is (winner == SERVICE_CLINGEN)
    assert ("variantvalidator:" in licence) is (winner == SERVICE_VV)


def test_genomic_input_is_sent_to_mutalyzer_as_it_is(env):
    """A g. input needs no selector: its own normalised form is the genomic allele compared."""
    env.api.clingen[p.V717I_G] = p.clingen_v717i()
    env.api.vv[p.V717I_G] = p.vv_doc(p.ALT_G, p.ALT_C, vcf=("21", "25891785", "C", "T"))
    env.api.mutalyzer[p.V717I_G] = p.mutalyzer_doc(p.V717I_G)
    variant = norm(env, p.V717I_G)
    assert [r.url.path for r in env.api.on(MUTALYZER)] == [f"/api/normalize/{p.V717I_G}"]
    assert env.api.on(MUTALYZER)[0].url.raw_path == b"/api/normalize/NC_000021.9%3Ag.25891784C%3ET"
    assert variant.agreement == "agree" and variant.hgvs_g == p.V717I_G
    assert variant.services == [SERVICE_CLINGEN, SERVICE_MUTALYZER]


def test_winning_vv_reading_carries_no_clingen_identifiers(env):
    env.api.seed_disagreement(mutalyzer=p.mutalyzer_selector_doc(p.ALT_G))
    variant = norm(env, p.V717I_C)
    assert variant.clingen_ca_id is None and variant.clinvar_variation_ids == [] and variant.rsids == []
    assert variant.gnomad_id == p.ALT_GNOMAD_ID
