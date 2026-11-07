"""Wave 5c code-review fixes (contract 17.8 and its amendment), agent 8 side.

1. A stated "outside" for a version-changed GTEx isoform must also clear each exon's 2-base canonical splice window
   in BOTH models (a splice site is a hit by this tool's definition, and VEP only reads the current model).
3. `tissue_expression_ranking` rows say whether the dominant isoform's GTEx version differs from the current
   Ensembl version whose protein length is shown, and the description says the length is the current version's.
4. A null protein length means "non-coding or unknown", not just "non-coding".
5. The version note does not claim the models differ AT THE VARIANT when that comparison was not made.

No network, no LLM: every host is an httpx.MockTransport router.
"""
from __future__ import annotations

import json

import pytest

from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.variant_isoforms import ExonModel, IsoformHit, _version_note, variant_exon_matches
from tests.transcripts.piece59_helpers import GTEX_GENE, GTEX_REF, GTEX_TX, build_registry, gene_medians, gtex_ref, \
    transcript_medians

RANK = "tissue_expression_ranking"
ARGS = {"hgnc_id": "HGNC:1111", "dataset_id": "gtex_v10"}
GTEX_A = "ENST00000000001.2"  # GTEx's (older) version of the current ENST00000000001.3
GTEX_B = "ENST00000000012.1"  # not listed by the live Ensembl gene lookup


# ------------------------------------------------------------------------------ 1. splice window on "outside"

GTEX_MODEL = ExonModel(chromosome="1", strand=1, exons=((10, 98), (200, 300)))
CURRENT_MODEL = ExonModel(chromosome="1", strand=1, exons=((10, 96), (200, 300)))


@pytest.mark.parametrize("position", [97, 98, 99, 100])
def test_outside_is_withheld_when_the_variant_is_in_or_at_the_splice_donor_of_gtex_s_exon(position):
    # Current exon ends at 96, GTEx's at 98: 99 and 100 are GTEx's canonical donor (+1, +2), not exonic in either.
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", position, position), False) is False


@pytest.mark.parametrize("position", [198, 199])  # exon starts at 200 in both: acceptor -2, -1
def test_outside_is_withheld_at_an_acceptor_site(position):
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", position, position), False) is False


@pytest.mark.parametrize("position", [8, 9, 301, 302])
def test_outside_is_withheld_within_two_bases_of_any_exon_end_of_either_model(position):
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", position, position), False) is False


@pytest.mark.parametrize("position", [101, 150, 197, 7, 303])
def test_outside_is_stated_three_or_more_bases_from_every_exon_of_both_models(position):
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", position, position), False) is True


def test_a_multi_base_span_reaching_into_gtex_s_splice_window_is_withheld():
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", 101, 110), False) is True
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", 100, 110), False) is False


def test_inside_branch_still_needs_the_identical_exon_and_a_vep_hit():
    # Variant in the shared exon 200-300: stated; in the exon whose end differs (10-96 vs 10-98): withheld.
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", 250, 250), True) is True
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", 50, 50), True) is False
    assert variant_exon_matches(CURRENT_MODEL, GTEX_MODEL, ("1", 250, 250), False) is False


# ------------------------------------------------------------------------------ 5. version note wording

def _row(at_variant: bool | None) -> IsoformHit:
    return IsoformHit(transcript_id="ENST00000000001.3", biotype="protein_coding", is_mane_select=True,
                      is_canonical=True, reported_by_vep=True, hit=False, location="intron",
                      gtex_transcript_id=GTEX_A, version_differs=True, exon_model_identical=False,
                      variant_exon_identical=at_variant)


def test_note_does_not_claim_a_difference_at_the_variant_when_that_was_not_compared():
    note = _version_note(GTEX_A, "ENST00000000001.3", False, _row(None))
    assert "differs from the current one at the variant" not in note
    assert "could not be compared at the variant" in note
    assert "is not stated" in note


def test_note_says_the_models_differ_at_the_variant_when_that_was_checked():
    note = _version_note(GTEX_A, "ENST00000000001.3", False, _row(False))
    assert "differs from the current one at the variant" in note
    assert "could not be compared" not in note


# ------------------------------------------------------------------------------ 3 and 4. tissue ranking rows

@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-review-5c")


@pytest.fixture
def build(make_client, make_identity_client, background_dir):
    def _build(**kw):
        return build_registry(make_client, make_identity_client, background_dir, **kw)

    return _build


def _routes(medians: dict[str, float], isoforms: dict[str, dict[str, float]]) -> dict:
    return {GTEX_REF: gtex_ref(symbol="TST1"), GTEX_GENE: gene_medians(medians, symbol="TST1"),
            GTEX_TX: transcript_medians(isoforms, symbol="TST1")}


def test_ranked_rows_say_whether_the_dominant_version_differs_from_the_length_s_version(build, ctx):
    medians = {"Brain_Cortex": 5.0, "Liver": 3.0}
    isoforms = {"Brain_Cortex": {GTEX_A: 30.0, GTEX_B: 10.0}, "Liver": {GTEX_A: 1.0, GTEX_B: 8.0}}
    registry, _, _ = build(routes=_routes(medians, isoforms))
    result = registry.execute(RANK, ARGS, ctx)
    assert result.ok is True, result.content
    rows = {r["tissue"]: r for r in result.data["tissues"]}
    cortex, liver = rows["Brain_Cortex"], rows["Liver"]
    assert cortex["dominant_isoform"] == GTEX_A and cortex["dominant_ensembl_current_id"] == "ENST00000000001.3"
    assert cortex["dominant_version_differs"] is True
    assert liver["dominant_isoform"] == GTEX_B and liver["dominant_ensembl_current_id"] is None
    assert liver["dominant_version_differs"] is None  # no current transcript to compare with


def test_ranking_description_says_the_length_is_the_current_version_s_and_null_may_be_unknown(build):
    registry, _, _ = build(routes=_routes({"Liver": 1.0}, {"Liver": {GTEX_A: 1.0}}))
    description = registry.get(RANK).description
    assert "current Ensembl version" in description and "dominant_version_differs" in description
    assert "null if non-coding or unknown" in description


# GTEx's 54 tissue site detail ids (v8 / v10), so the budget is measured on real name lengths.
GTEX_54 = (
    "Adipose_Subcutaneous Adipose_Visceral_Omentum Adrenal_Gland Artery_Aorta Artery_Coronary Artery_Tibial Bladder "
    "Brain_Amygdala Brain_Anterior_cingulate_cortex_BA24 Brain_Caudate_basal_ganglia Brain_Cerebellar_Hemisphere "
    "Brain_Cerebellum Brain_Cortex Brain_Frontal_Cortex_BA9 Brain_Hippocampus Brain_Hypothalamus "
    "Brain_Nucleus_accumbens_basal_ganglia Brain_Putamen_basal_ganglia Brain_Spinal_cord_cervical_c-1 "
    "Brain_Substantia_nigra Breast_Mammary_Tissue Cells_Cultured_fibroblasts Cells_EBV-transformed_lymphocytes "
    "Cervix_Ectocervix Cervix_Endocervix Colon_Sigmoid Colon_Transverse Esophagus_Gastroesophageal_Junction "
    "Esophagus_Mucosa Esophagus_Muscularis Fallopian_Tube Heart_Atrial_Appendage Heart_Left_Ventricle Kidney_Cortex "
    "Kidney_Medulla Liver Lung Minor_Salivary_Gland Muscle_Skeletal Nerve_Tibial Ovary Pancreas Pituitary Prostate "
    "Skin_Not_Sun_Exposed_Suprapubic Skin_Sun_Exposed_Lower_leg Small_Intestine_Terminal_Ileum Spleen Stomach Testis "
    "Thyroid Uterus Vagina Whole_Blood"
).split()


def test_54_ranked_tissues_still_fit_whole_with_the_new_field(build, ctx):
    assert len(GTEX_54) == 54
    tissues = {name: 100.0 - i - 0.123 for i, name in enumerate(GTEX_54)}
    isoforms = {t: {GTEX_A: v, GTEX_B: v / 3} for t, v in tissues.items()}
    registry, _, _ = build(routes=_routes(tissues, isoforms))
    result = registry.execute(RANK, ARGS, ctx)
    assert result.ok is True and len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content
    parsed = json.loads(result.content)
    assert len(parsed["tissues"]) == 54 and "tissues_truncated" not in parsed
    assert all(row["dominant_version_differs"] is True for row in parsed["tissues"])


def test_null_protein_length_wording_says_non_coding_or_unknown():
    assert "null: non-coding or unknown" in tools_module.TISSUE_USE_NOTE
    assert "null: non-coding)" not in tools_module.TISSUE_USE_NOTE
    row = tools_module._isoform_row(IsoformHit(
        transcript_id="ENST00000000009.1", biotype="protein_coding", is_mane_select=False, is_canonical=False,
        reported_by_vep=True, hit=False, location="intron"))
    assert row["protein_length_aa"] is None
