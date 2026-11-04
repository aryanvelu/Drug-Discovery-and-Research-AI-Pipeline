"""Regions and the translation guard (contract 15.3): mismatches are errors, never warnings.

`transcript_regions` is driven through a fake Ensembl REST (httpx.MockTransport) and the MANE README;
`list_transcripts` also reads the MANE summary, since Ensembl's lookup carries no MANE flag.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.ids import GeneIdentity
from bioagents.transcripts.models import (
    TranscriptError,
    TranscriptNotFoundError,
    TranslationMismatchError,
    split_transcript_id,
)
from bioagents.transcripts.regions import (
    check_translation,
    list_transcripts,
    transcript_regions,
    translation_check,
)
from tests.transcripts.helpers import (
    GENE_MODEL_VERSION,
    T1_CDS,
    T1_UTR3,
    T1_UTR5,
    FakeEnsembl,
    FakeTranscript,
    mane_routes,
    mane_row,
    summary_text,
    t1,
)

# ----------------------------------------------------------------------- check_translation (pure)


def test_matching_translation_passes_with_or_without_the_terminal_stop():
    assert "translation check passed" in check_translation("ATGGCCAAATAA", "MAK", "ENST00000000001")
    assert "translation check passed" in check_translation("ATGGCCAAATAA", "MAK*", "ENST00000000001")
    assert "translation check passed" in check_translation("ATGGCCAAATAA", "mak", "ENST00000000001")


def test_an_internal_mismatch_raises_and_names_the_residue():
    with pytest.raises(TranslationMismatchError) as caught:
        check_translation("ATGGCCAAATAA", "MAR", "ENST00000000001")
    message = str(caught.value)
    assert "residue 3" in message
    assert "(K vs R)" in message
    assert "ENST00000000001" in message


def test_a_mismatch_at_the_first_residue_is_reported_as_residue_1():
    with pytest.raises(TranslationMismatchError, match=r"residue 1 \(M vs V\)"):
        check_translation("ATGGCCAAATAA", "VAK", "ENST00000000001")


def test_a_longer_ensembl_protein_is_a_mismatch_at_the_end():
    with pytest.raises(TranslationMismatchError, match=r"residue 4 \(\(end\) vs V\)"):
        check_translation("ATGGCCAAATAA", "MAKV", "ENST00000000001")


def test_a_shorter_ensembl_protein_is_a_mismatch():
    with pytest.raises(TranslationMismatchError, match=r"residue 3"):
        check_translation("ATGGCCAAATAA", "MA", "ENST00000000001")


def test_only_one_terminal_stop_is_tolerated():
    # MAK** : one stop is dropped, the second remains and differs from Ensembl's protein
    with pytest.raises(TranslationMismatchError):
        check_translation("ATGGCCAAATAATAA", "MAK", "ENST00000000001")


def test_an_internal_stop_is_a_mismatch():
    # M * K *: Ensembl's protein MK has no stop at residue 2
    with pytest.raises(TranslationMismatchError, match="residue 2"):
        check_translation("ATGTAAAAATAA", "MK", "ENST00000000001")


def test_an_n_codon_is_a_mismatch_not_a_wildcard():
    with pytest.raises(TranslationMismatchError, match=r"residue 2 \(X vs A\)"):
        check_translation("ATGNNNAAATAA", "MAK", "ENST00000000001")


def test_selenocysteine_is_accepted_only_where_the_protein_has_u():
    # Contract 15.9 (amends 15.3): a TGA translated `*` is Sec only where Ensembl's protein has U.
    line = check_translation("ATGTGAGCCTAA", "MUA", "ENST00000000004")
    assert "translation check passed" in line
    assert "selenocysteine" in line and "residue 2" in line
    assert translation_check("ATGTGAGCCTAA", "MUA", "ENST00000000004").sec_codons == [1]
    # the same TGA where the protein has anything else is still a mismatch, naming the residue
    for other in ("W", "C", "R", "X"):
        with pytest.raises(TranslationMismatchError) as caught:
            check_translation("ATGTGAGCCTAA", f"M{other}A", "ENST00000000004")
        assert f"residue 2 (* vs {other})" in str(caught.value)
        assert "selenocysteine" in str(caught.value).lower()  # names the accepted exception it is not


def test_a_cds_that_is_not_whole_codons_is_refused():
    with pytest.raises(TranscriptError, match="not a multiple of 3"):
        check_translation("ATGGCCAAATA", "MAK", "ENST00000000001")


def test_translation_mismatch_is_a_transcript_error():
    # callers that catch TranscriptError must also catch the guard
    assert issubclass(TranslationMismatchError, TranscriptError)
    assert issubclass(TranscriptNotFoundError, TranscriptError)


@pytest.mark.parametrize(
    "text, expected",
    [("ENST00000368373", ("ENST00000368373", None)), ("ENST00000368373.8", ("ENST00000368373", 8)),
     (" ENST00000368373.8 ", ("ENST00000368373", 8))],
)
def test_split_transcript_id(text, expected):
    assert split_transcript_id(text) == expected


@pytest.mark.parametrize(
    "text", ["ENST0000036837", "ENSG00000368373", "ENST00000368373.", "ENST00000368373.x", "enst00000368373", "",
             "ENST00000368373.8.1"]
)
def test_split_transcript_id_refuses_anything_else(text):
    with pytest.raises(TranscriptError):
        split_transcript_id(text)


# ---------------------------------------------------------------- transcript_regions via fake Ensembl


def routes_for(*transcripts: FakeTranscript, **mane: str) -> dict:
    routes = FakeEnsembl(*transcripts).routes()
    routes.update(mane_routes(**mane))
    return routes


def sequence_requests(router) -> list[str]:
    return [target for target in router.targets if "/sequence/" in target]


def test_regions_split_the_cdna_and_pass_the_guard(make_client):
    http, router = make_client(routes_for(t1()))
    regions = transcript_regions(http, "ENST00000000001.3")
    assert regions.transcript_id == "ENST00000000001.3"
    assert (regions.utr5, regions.cds, regions.utr3) == (T1_UTR5, T1_CDS, T1_UTR3)
    assert regions.protein == "MAKEL"
    assert regions.gene_model_version == GENE_MODEL_VERSION
    assert regions.checks[0] == "CDS located once in the cDNA at nt 17-34"
    assert any("translation check passed" in check for check in regions.checks)
    # the versioned id is never sent to Ensembl (it answers 400 for it); the stable id is
    assert all(".3" not in target for target in router.targets if "ensembl" in target)


def test_an_unversioned_request_gets_the_served_version(make_client):
    http, _ = make_client(routes_for(t1()))
    assert transcript_regions(http, "ENST00000000001").transcript_id == "ENST00000000001.3"


def test_a_requested_version_that_differs_from_the_served_one_is_refused_before_any_sequence(make_client):
    http, router = make_client(routes_for(t1()))
    with pytest.raises(TranscriptError) as caught:
        transcript_regions(http, "ENST00000000001.2")
    assert not isinstance(caught.value, TranslationMismatchError)
    assert "ENST00000000001.2" in str(caught.value) and "version 3" in str(caught.value)
    assert sequence_requests(router) == []


def test_a_transcript_ensembl_does_not_list_is_not_found(make_client):
    http, router = make_client(routes_for(t1()))
    with pytest.raises(TranscriptNotFoundError) as caught:
        transcript_regions(http, "ENST00000000077")
    assert "does not list" in str(caught.value)
    assert "absent" not in str(caught.value).lower()
    assert sequence_requests(router) == []


def test_a_non_coding_transcript_is_refused_before_any_sequence(make_client):
    noncoding = t1(stable_id="ENST00000000012", version=2, coding=False, biotype="retained_intron",
                   utr5="ACGTACGTAC", cds="", utr3="")
    http, router = make_client(routes_for(noncoding))
    with pytest.raises(TranscriptError, match="no annotated CDS") as caught:
        transcript_regions(http, "ENST00000000012")
    assert "retained_intron" in str(caught.value)
    assert sequence_requests(router) == []


def test_a_protein_mismatch_raises_translation_mismatch(make_client):
    http, _ = make_client(routes_for(t1(protein="MAKEV")))
    with pytest.raises(TranslationMismatchError, match=r"residue 5 \(L vs V\)"):
        transcript_regions(http, "ENST00000000001")


def test_a_selenoprotein_from_ensembl_is_accepted_only_where_its_protein_has_u(make_client):
    seleno = t1(stable_id="ENST00000000004", version=1, utr5="AAAAAA", cds="ATGTGAGCCTAA", utr3="A",
                protein="MUA")
    http, _ = make_client(routes_for(seleno))
    regions = transcript_regions(http, "ENST00000000004")
    assert regions.selenoprotein is True
    assert regions.sec_codons == [1]
    assert regions.non_atg_start is False
    assert (regions.utr5, regions.cds, regions.utr3) == ("AAAAAA", "ATGTGAGCCTAA", "A")
    assert any("selenocysteine" in check and "residue 2" in check for check in regions.checks)
    # the same transcript whose protein has W at that TGA is refused, never accepted as Sec
    not_sec = t1(stable_id="ENST00000000004", version=1, utr5="AAAAAA", cds="ATGTGAGCCTAA", utr3="A",
                 protein="MWA")
    http2, _ = make_client(routes_for(not_sec))
    with pytest.raises(TranslationMismatchError, match=r"residue 2 \(\* vs W\)"):
        transcript_regions(http2, "ENST00000000004")


def test_a_cds_absent_from_the_cdna_is_refused(make_client):
    http, _ = make_client(routes_for(t1(cdna_override=T1_UTR5 + "ATGGCCAAAGAACTGTAG" + T1_UTR3)))
    with pytest.raises(TranscriptError, match="not contained"):
        transcript_regions(http, "ENST00000000001")


def test_a_cds_occurring_twice_in_the_cdna_is_refused(make_client):
    http, _ = make_client(routes_for(t1(cdna_override=T1_UTR5 + T1_CDS + T1_CDS + T1_UTR3)))
    with pytest.raises(TranscriptError, match="more than once"):
        transcript_regions(http, "ENST00000000001")


def test_overlapping_occurrences_of_the_cds_are_also_ambiguous(make_client):
    # CDS ATGTAA starts and ends with A, so ATGTA|A|TGTAA holds it at 0 and again at 5 (sharing one base).
    transcript = t1(utr5="", cds="ATGTAA", utr3="TGTAA", cdna_override="ATGTAATGTAA")
    http, _ = make_client(routes_for(transcript))
    with pytest.raises(TranscriptError, match="more than once"):
        transcript_regions(http, "ENST00000000001")


def test_an_empty_cds_is_refused(make_client):
    http, _ = make_client(routes_for(t1(cds="", protein="")))
    with pytest.raises(TranscriptError):
        transcript_regions(http, "ENST00000000001")


def test_a_cds_not_whole_codons_is_refused(make_client):
    # 17 nt CDS (one base dropped from the stop): the record spans 17 nt too, so only translation can catch it
    transcript = t1(cds="ATGGCCAAAGAACTGTA", protein="MAKEL")
    http, _ = make_client(routes_for(transcript))
    with pytest.raises(TranscriptError, match="not a multiple of 3"):
        transcript_regions(http, "ENST00000000001")


def test_a_cdna_length_different_from_the_lookup_is_refused(make_client):
    http, _ = make_client(routes_for(t1(lookup_length=45)))
    with pytest.raises(TranscriptError, match="cDNA length 44"):
        transcript_regions(http, "ENST00000000001")


@pytest.mark.parametrize("seq_type", ["cdna", "cds"])
def test_a_sequence_of_another_version_is_refused(make_client, seq_type):
    http, _ = make_client(routes_for(t1(seq_versions={seq_type: 2})))
    with pytest.raises(TranscriptError, match=f"{seq_type} sequence is version 2"):
        transcript_regions(http, "ENST00000000001")


def test_a_mane_readme_that_is_not_v1_5_is_refused(make_client):
    http, _ = make_client(routes_for(t1(), readme="MANE Version\t1.4\nEnsembl Release\t112\n"))
    with pytest.raises(ValueError, match="1.4"):
        transcript_regions(http, "ENST00000000001")


# -------------------------------------------------------------------------------- list_transcripts


TST1 = GeneIdentity(hgnc_id="HGNC:1111", symbol="TST1", ensembl_id="ENSG00000000001")


def gene_routes(*transcripts: FakeTranscript, rows: list[str]) -> dict:
    routes = FakeEnsembl(*transcripts).routes()
    routes.update(mane_routes(summary=summary_text(*rows)))
    return routes


def other_transcripts() -> list[FakeTranscript]:
    return [
        t1(stable_id="ENST00000000012", version=2, coding=False, biotype="retained_intron", is_canonical=0,
           utr5="ACGT", cds="", utr3=""),
        t1(stable_id="ENST00000000011", version=1, is_canonical=0),  # MANE Plus Clinical
    ]


def test_mane_select_is_listed_first_and_flagged_from_the_mane_summary(make_client):
    rows = [mane_row("ENST00000000001.3"), mane_row("ENST00000000011.1", status="MANE Plus Clinical",
                                                    refseq="NM_000011.1")]
    http, _ = make_client(gene_routes(*other_transcripts(), t1(is_canonical=0), rows=rows))
    transcripts = list_transcripts(http, TST1)
    assert [t.transcript_id for t in transcripts][0] == "ENST00000000001"
    mane = transcripts[0]
    assert mane.is_mane_select is True
    assert mane.refseq_match == "NM_000001.1"
    assert mane.version == 3
    assert mane.length_nt == 44
    assert mane.cds_length_nt == 18  # translation span includes the stop codon
    assert mane.protein_id == "ENSP00000000001.1"
    by_id = {t.transcript_id: t for t in transcripts}
    assert by_id["ENST00000000011"].is_mane_select is False  # Plus Clinical is not MANE Select
    assert by_id["ENST00000000011"].refseq_match == "NM_000011.1"
    assert by_id["ENST00000000012"].cds_length_nt is None
    assert by_id["ENST00000000012"].protein_id is None


def test_mane_status_needs_the_same_transcript_version(make_client):
    rows = [mane_row("ENST00000000001.2")]  # MANE names version 2, Ensembl serves version 3
    http, _ = make_client(gene_routes(t1(), rows=rows))
    (only,) = list_transcripts(http, TST1)
    assert only.is_mane_select is False
    assert only.refseq_match is None


def test_a_gene_ensembl_does_not_list_gives_an_empty_list(make_client):
    http, _ = make_client(gene_routes(t1(), rows=[mane_row("ENST00000000001.3")]))
    identity = GeneIdentity(hgnc_id="HGNC:9999", symbol="NOPE", ensembl_id="ENSG00000000999")
    assert list_transcripts(http, identity) == []


def test_a_gene_without_an_ensembl_id_is_refused(make_client):
    http, router = make_client(gene_routes(t1(), rows=[mane_row("ENST00000000001.3")]))
    with pytest.raises(TranscriptError, match="no Ensembl gene id"):
        list_transcripts(http, GeneIdentity(hgnc_id="HGNC:1111", symbol="TST1", ensembl_id=""))
    assert router.requests == []
