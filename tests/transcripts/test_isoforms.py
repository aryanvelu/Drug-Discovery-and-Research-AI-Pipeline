"""Isoform usage across GTEx tissues (contract 15.4): fractions, dominant isoform, tau, entropy, brain switch.

Hand-built medians so every number can be checked by hand. GTEx is served by httpx.MockTransport. Attacked:
fractions that do not sum to 1; tau or entropy off by a convention; a tie named as dominant; an unversioned
gencodeId (GTEx answers an empty list with no error) read as anything but "not found"; paging; non-numeric medians.
"""
from __future__ import annotations

import pytest

from bioagents.transcripts.isoforms import (
    DONOR_NOTE,
    MAX_PAGES,
    TissueIsoforms,
    brain_switch,
    isoform_usage,
    median_transcript_rows,
    shannon_entropy,
    tau,
)
from tests.transcripts.helpers import Router, json_response

GENCODE = "ENSG00000142192.21"
URL_KEY = "gtexportal.org/api/v2/expression/medianTranscriptExpression"
TA, TB, TC = "ENST00000346798.8", "ENST00000348990.9", "ENST00000357903.7"


def row(transcript: str, tissue: str, median, symbol: str = "APP") -> dict:
    return {"median": median, "transcriptId": transcript, "tissueSiteDetailId": tissue, "ontologyId": "UBERON:1",
            "datasetId": "gtex_v10", "gencodeId": GENCODE, "geneSymbol": symbol, "unit": "TPM"}


def page(rows: list[dict], pages: int = 1, at: int = 0) -> dict:
    return {"data": rows, "paging_info": {"numberOfPages": pages, "page": at, "maxItemsPerPage": 1000,
                                          "totalNumberOfItems": len(rows)}}


def standard_rows() -> list[dict]:
    """A dominant in brain, B dominant elsewhere; C only in Liver; Muscle has A = B (a tie)."""
    return [
        row(TA, "Brain_Cortex", 30.0), row(TB, "Brain_Cortex", 10.0), row(TC, "Brain_Cortex", 0.0),
        row(TA, "Brain_Cerebellum", 20.0), row(TB, "Brain_Cerebellum", 5.0), row(TC, "Brain_Cerebellum", 0.0),
        row(TA, "Liver", 2.0), row(TB, "Liver", 12.0), row(TC, "Liver", 6.0),
        row(TA, "Lung", 1.0), row(TB, "Lung", 9.0),  # C missing in Lung: treated as 0 and counted
        row(TA, "Muscle_Skeletal", 4.0), row(TB, "Muscle_Skeletal", 4.0), row(TC, "Muscle_Skeletal", 0.0),
    ]


def usage_from(make_client, rows, *, pages: int = 1):
    http, router = make_client({URL_KEY: json_response(page(rows, pages))})
    return isoform_usage(http, GENCODE, "gtex_v10"), router


# ------------------------------------------------------------------------------ tau and entropy by hand


def test_tau_by_hand():
    # log2(TPM + 1) of [0, 1, 3, 7] = [0, 1, 2, 3]; sum(1 - x/3) = 1 + 2/3 + 1/3 + 0 = 2; / (4 - 1) = 0.6667
    assert tau([0.0, 1.0, 3.0, 7.0]) == pytest.approx(2 / 3)
    assert tau([5.0, 5.0, 5.0]) == pytest.approx(0.0)  # same everywhere
    assert tau([0.0, 0.0, 9.0, 0.0]) == pytest.approx(1.0)  # one tissue only
    assert tau([3.0]) is None  # fewer than two tissues
    assert tau([0.0, 0.0]) is None  # all zero: undefined, never 0 or 1


def test_shannon_entropy_by_hand():
    # p = 1/11, 3/11, 7/11 -> H = 0.31449 + 0.51122 + 0.41496 = 1.24067 bits; / log2(4) = 0.62034
    h, h_norm = shannon_entropy([0.0, 1.0, 3.0, 7.0])
    assert h == pytest.approx(1.24067, abs=1e-4)
    assert h_norm == pytest.approx(0.62034, abs=1e-4)
    h, h_norm = shannon_entropy([2.0, 2.0, 2.0, 2.0])
    assert h == pytest.approx(2.0) and h_norm == pytest.approx(1.0)
    h, h_norm = shannon_entropy([0.0, 4.0, 0.0])
    assert h == pytest.approx(0.0) and h_norm == pytest.approx(0.0)
    assert shannon_entropy([0.0, 0.0]) == (None, None)
    assert shannon_entropy([]) == (None, None)


# ------------------------------------------------------------------------------ fractions and dominance


def test_fractions_sum_to_one_in_every_expressed_tissue(make_client):
    usage, _ = usage_from(make_client, standard_rows())
    assert usage.found is True
    assert usage.transcripts == sorted([TA, TB, TC])
    assert usage.tissues == sorted(["Brain_Cortex", "Brain_Cerebellum", "Liver", "Lung", "Muscle_Skeletal"])
    for view in usage.per_tissue:
        assert sum(view.fractions.values()) == pytest.approx(1.0, abs=1e-3), view
        assert set(view.fractions) == {TA, TB, TC}
    cortex = next(v for v in usage.per_tissue if v.tissue == "Brain_Cortex")
    assert cortex.fractions == {TA: 0.75, TB: 0.25, TC: 0.0}  # ratio of medians, 30 / 40
    assert cortex.dominant == TA and cortex.dominant_fraction == 0.75 and cortex.brain is True
    assert cortex.total_median_tpm == 40.0
    assert usage.missing_cells == 1  # C in Lung


def test_a_tie_names_no_dominant_isoform(make_client):
    usage, _ = usage_from(make_client, standard_rows())
    muscle = next(v for v in usage.per_tissue if v.tissue == "Muscle_Skeletal")
    assert muscle.dominant is None and sorted(muscle.tied) == sorted([TA, TB])
    assert muscle.dominant_fraction == 0.5


def test_a_tissue_with_every_median_zero_has_no_dominant_isoform(make_client):
    rows = standard_rows() + [row(TA, "Kidney_Cortex", 0.0), row(TB, "Kidney_Cortex", 0.0)]
    usage, _ = usage_from(make_client, rows)
    kidney = next(v for v in usage.per_tissue if v.tissue == "Kidney_Cortex")
    assert kidney.dominant is None and kidney.fractions == {} and kidney.total_median_tpm == 0.0


def test_per_isoform_tau_entropy_and_dominance_counts(make_client):
    usage, _ = usage_from(make_client, standard_rows())
    by_id = {item.transcript_id: item for item in usage.per_isoform}
    tissues = usage.tissues  # sorted: Brain_Cerebellum, Brain_Cortex, Liver, Lung, Muscle_Skeletal
    a_series = [20.0, 30.0, 2.0, 1.0, 4.0]
    assert by_id[TA].tau == pytest.approx(round(tau(a_series), 4))
    h, h_norm = shannon_entropy(a_series)
    assert by_id[TA].entropy_bits == pytest.approx(round(h, 4))
    assert by_id[TA].entropy_normalised == pytest.approx(round(h_norm, 4))
    assert by_id[TA].max_tissue == "Brain_Cortex" and by_id[TA].max_median_tpm == 30.0
    assert by_id[TA].n_tissues_dominant == 2 and by_id[TB].n_tissues_dominant == 2
    assert by_id[TC].n_tissues_dominant == 0
    # C is in one tissue only (Liver): tau 1, entropy 0
    assert by_id[TC].tau == pytest.approx(1.0) and by_id[TC].entropy_bits == pytest.approx(0.0)
    assert tissues[2] == "Liver"


def test_the_brain_switch_is_flagged(make_client):
    usage, _ = usage_from(make_client, standard_rows())
    switch = usage.brain_switch
    assert switch is not None
    assert switch.switch is True
    assert switch.brain_dominant == TA and switch.brain_tissues_with_it == 2 and switch.brain_tissues_with_dominant == 2
    assert switch.other_dominant == TB and switch.other_tissues_with_it == 2  # Liver, Lung; Muscle is a tie


def _view(tissue: str, dominant: str | None) -> TissueIsoforms:
    return TissueIsoforms(tissue=tissue, brain=tissue.lower().startswith("brain_"), total_median_tpm=1.0,
                          dominant=dominant, dominant_fraction=1.0 if dominant else None, fractions={})


def test_a_brain_tie_between_isoforms_gives_switch_none():
    views = [_view("Brain_Cortex", TA), _view("Brain_Cerebellum", TB), _view("Liver", TB), _view("Lung", TB)]
    switch = brain_switch(views)
    assert switch is not None
    assert switch.brain_dominant is None and switch.switch is None


def test_an_other_tissue_tie_gives_switch_none_and_same_dominant_gives_false():
    tie = brain_switch([_view("Brain_Cortex", TA), _view("Liver", TA), _view("Lung", TB)])
    assert tie.other_dominant is None and tie.switch is None
    same = brain_switch([_view("Brain_Cortex", TA), _view("Liver", TA)])
    assert same.switch is False
    only_brain = brain_switch([_view("Brain_Cortex", TA)])
    assert only_brain.switch is None
    assert brain_switch([_view("Liver", None)]) is None


# ------------------------------------------------------------------------------ the GTEx id trap and paging


def test_an_unversioned_gencode_id_is_refused_before_any_request(make_client):
    http, router = make_client({URL_KEY: json_response(page(standard_rows()))})
    with pytest.raises(ValueError, match="versioned"):
        median_transcript_rows(http, "ENSG00000142192", "gtex_v10")
    with pytest.raises(ValueError):
        median_transcript_rows(http, "ENST00000346798.8", "gtex_v10")
    assert router.requests == []


def test_an_empty_gtex_answer_is_not_found_never_zero_expression(make_client):
    usage, _ = usage_from(make_client, [])
    assert usage.found is False
    assert usage.per_tissue == [] and usage.per_isoform == [] and usage.brain_switch is None
    assert usage.missing_cells == 0


def test_an_unknown_dataset_is_refused(make_client):
    http, router = make_client({URL_KEY: json_response(page(standard_rows()))})
    with pytest.raises(ValueError):
        median_transcript_rows(http, GENCODE, "gtex_v9")
    assert router.requests == []


def test_pages_are_all_read_and_combined(make_client):
    rows = standard_rows()
    answers = [json_response(page(rows[:7], pages=2, at=0)), json_response(page(rows[7:], pages=2, at=1))]
    http, router = make_client({URL_KEY: answers})
    combined = median_transcript_rows(http, GENCODE, "gtex_v10")
    assert combined == rows
    assert [p["page"] for p in router.params] == ["0", "1"]
    assert all(p["gencodeId"] == GENCODE and p["datasetId"] == "gtex_v10" for p in router.params)


def test_more_pages_than_the_cap_is_refused(make_client):
    http, _ = make_client({URL_KEY: lambda request: json_response(page([row(TA, "Liver", 1.0)], pages=MAX_PAGES + 5))})
    with pytest.raises(ValueError, match="pages"):
        median_transcript_rows(http, GENCODE, "gtex_v10")


@pytest.mark.parametrize("bad", [None, "12.0", True, float("nan"), float("inf"), [1.0]])
def test_non_numeric_medians_are_skipped_not_read_as_zero(make_client, bad):
    # json.dumps writes NaN/Infinity, which Python's json.loads (and so the client) reads back as floats
    rows = [row(TA, "Liver", 4.0), row(TB, "Liver", bad)]
    http, _ = make_client({URL_KEY: json_response(page(rows))})
    usage = isoform_usage(http, GENCODE, "gtex_v10")
    assert usage.transcripts == [TA]
    assert usage.missing_cells == 0


def test_negative_medians_are_clamped_and_gtex_symbol_is_recorded(make_client):
    usage, _ = usage_from(make_client, [row(TA, "Liver", -1.0, symbol="GBA"), row(TB, "Liver", 3.0, symbol="GBA")])
    liver = usage.per_tissue[0]
    assert liver.fractions[TA] == 0.0 and liver.dominant == TB
    assert usage.gtex_symbol == "GBA"


def test_the_result_is_labelled_descriptive_healthy_post_mortem_with_no_p_values(make_client):
    usage, _ = usage_from(make_client, standard_rows())
    assert usage.donors == DONOR_NOTE
    assert "healthy post-mortem donors" in DONOR_NOTE and "descriptive" in DONOR_NOTE
    assert "no p-values" in DONOR_NOTE
    dumped = usage.model_dump()
    text = str(dumped).lower()
    for word in ("p_value", "pvalue", "q_value", "'p':", "fdr", "significan"):
        assert word not in text
