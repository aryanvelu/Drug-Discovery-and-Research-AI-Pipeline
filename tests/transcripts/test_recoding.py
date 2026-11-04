"""Selenocysteine and non-ATG starts (contract 15.9, piece 5.4): the only two exceptions to the translation guard.

Attacked: U against a non-TGA codon; TGA (or TAA/TAG) against anything but U; Sec at the terminal stop; a
near-cognate start accepted only at codon 1 and only when Ensembl's protein starts with M; a two-base-off start;
Sec codons kept out of GC3, CAI, ENC and the uORF rule; the background admitting selenoproteins only with a
matching protein, and never admitting non-ATG starts.
"""
from __future__ import annotations

import pytest

from bioagents.transcripts.background import background_from_texts, selenocysteine_codons
from bioagents.transcripts.mane import GTF_FILE, RNA_FASTA_FILE, SUMMARY_FILE
from bioagents.transcripts.models import TranscriptRegions, TranslationMismatchError
from bioagents.transcripts.regions import is_near_cognate_start, transcript_regions, translation_check
from bioagents.transcripts.seqstats import (
    cai,
    cai_weights,
    codon_counts,
    codons,
    enc,
    gc3,
    sequence_stats,
    transcript_features,
    upstream_orfs,
)
from tests.transcripts.helpers import (
    MANE_ENSEMBL_RELEASE,
    EXPECTED_EXCLUSIONS,
    FakeEnsembl,
    fasta_text,
    gtf_text,
    mane_routes,
    protein_fasta_text,
    standard_entries,
    standard_proteins,
    standard_rows,
    summary_text,
    t1,
)

TID = "ENST00000000004"
NEAR_COGNATE = ["CTG", "GTG", "TTG", "ACG", "AGG", "AAG", "ATA", "ATC", "ATT"]  # one substitution from ATG
TWO_OFF = ["CTC", "GGG", "CCG", "AAA", "TTT", "GTC", "ACC", "TAG", "TGA", "CAT"]


# ------------------------------------------------------------------------------- selenocysteine


def test_one_and_several_sec_codons_are_listed_zero_based():
    check = translation_check("ATGTGAGCCTGATAA", "MUAU", TID)
    assert check.sec_codons == [1, 3]
    assert check.non_atg_start is False
    assert "2 TGA codon(s)" in check.line and "residue 2, 4" in check.line


@pytest.mark.parametrize("codon, aa", [("CGA", "R"), ("TGG", "W"), ("TGC", "C"), ("TGT", "C"), ("AGA", "R")])
def test_u_against_a_non_tga_codon_raises(codon, aa):
    with pytest.raises(TranslationMismatchError, match=rf"residue 2 \({aa} vs U\)"):
        translation_check(f"ATG{codon}GCCTAA", "MUA", TID)


@pytest.mark.parametrize("stop", ["TAA", "TAG"])
def test_u_against_another_stop_codon_raises(stop):
    # only TGA can be read as selenocysteine
    with pytest.raises(TranslationMismatchError, match=r"residue 2 \(\* vs U\)"):
        translation_check(f"ATG{stop}GCCTAA", "MUA", TID)


@pytest.mark.parametrize("residue", ["W", "C", "R", "X", "M", "A"])
def test_tga_against_anything_but_u_raises(residue):
    with pytest.raises(TranslationMismatchError, match=rf"residue 2 \(\* vs {residue}\)"):
        translation_check("ATGTGAGCCTAA", f"M{residue}A", TID)


def test_one_good_sec_does_not_excuse_a_second_tga_without_u():
    with pytest.raises(TranslationMismatchError) as caught:
        translation_check("ATGTGAGCCTGATAA", "MUAW", TID)
    # The refusal must name the residue that is actually wrong (4: * vs W), not the accepted Sec at residue 2;
    # "first at residue 2 (* vs U) ... this difference is neither" would tell the user the Sec is the problem.
    assert "residue 4 (* vs W)" in str(caught.value)


def test_sec_cannot_be_the_terminal_stop():
    # a protein ending in U against a CDS ending in TGA: the stop is dropped, so the lengths differ
    with pytest.raises(TranslationMismatchError):
        translation_check("ATGGCCTGA", "MAU", TID)


def test_u_in_the_protein_where_the_cds_has_no_codon_raises():
    with pytest.raises(TranslationMismatchError):
        translation_check("ATGGCCTAA", "MAU", TID)


# ------------------------------------------------------------------------------- non-ATG starts


@pytest.mark.parametrize("start", NEAR_COGNATE)
def test_a_near_cognate_first_codon_is_accepted_only_when_the_protein_starts_with_m(start):
    assert is_near_cognate_start(start)
    check = translation_check(f"{start}GCCAAATAA", "MAK", TID)
    assert check.non_atg_start is True
    assert check.sec_codons == []
    assert f"near-cognate start codon {start}" in check.line


@pytest.mark.parametrize("start", NEAR_COGNATE)
def test_a_near_cognate_first_codon_with_a_protein_not_starting_with_m_raises(start):
    with pytest.raises(TranslationMismatchError, match=r"residue 1"):
        translation_check(f"{start}GCCAAATAA", "VAK" if start != "GTG" else "LAK", TID)


@pytest.mark.parametrize("start", TWO_OFF)
def test_a_two_base_off_start_raises_even_with_m(start):
    assert not is_near_cognate_start(start)
    with pytest.raises(TranslationMismatchError, match=r"residue 1"):
        translation_check(f"{start}GCCAAATAA", "MAK", TID)


def test_atg_itself_is_not_flagged_and_is_not_near_cognate():
    assert not is_near_cognate_start("ATG")
    assert translation_check("ATGGCCAAATAA", "MAK", TID).non_atg_start is False


def test_a_near_cognate_codon_after_the_first_position_is_not_an_initiator():
    # CTG at codon 2 where the protein has M: only codon 1 may be a near-cognate initiator
    with pytest.raises(TranslationMismatchError, match=r"residue 2 \(L vs M\)"):
        translation_check("ATGCTGAAATAA", "MMK", TID)


def test_a_near_cognate_start_read_as_its_own_amino_acid_is_a_plain_match_not_a_flag():
    check = translation_check("CTGGCCAAATAA", "LAK", TID)
    assert check.non_atg_start is False


def test_both_exceptions_together():
    check = translation_check("CTGTGAGCCTAA", "MUA", TID)
    assert check.non_atg_start is True and check.sec_codons == [1]


def test_regions_flag_a_non_atg_start_from_ensembl(make_client):
    transcript = t1(cds="CTGGCCAAAGAACTGTAA", protein="MAKEL")
    routes = FakeEnsembl(transcript).routes()
    routes.update(mane_routes())
    http, _ = make_client(routes)
    regions = transcript_regions(http, "ENST00000000001")
    assert regions.non_atg_start is True
    assert regions.selenoprotein is False and regions.sec_codons == []
    assert any("near-cognate start codon CTG" in check for check in regions.checks)
    assert any("CDS starts with CTG, not ATG" in check for check in regions.checks)


def test_regions_refuse_a_two_base_off_start_from_ensembl(make_client):
    transcript = t1(cds="CTCGCCAAAGAACTGTAA", protein="MAKEL")
    routes = FakeEnsembl(transcript).routes()
    routes.update(mane_routes())
    http, _ = make_client(routes)
    with pytest.raises(TranslationMismatchError, match=r"residue 1 \(L vs M\)"):
        transcript_regions(http, "ENST00000000001")


# ------------------------------------------------------------------------- Sec in the statistics

SEC_CDS = "ATGTGAGCCTAA"  # ATG | TGA (Sec) | GCC | TAA
PLAIN_CDS = "ATGGCCTAA"  # the same CDS without the Sec codon


def test_gc3_excludes_sec_codons():
    # sense codons ATG TGA GCC: thirds G A C -> 2/3; without the Sec codon: G C -> 1
    assert gc3(SEC_CDS) == pytest.approx(2 / 3)
    assert gc3(SEC_CDS, [1]) == pytest.approx(1.0)
    assert gc3(SEC_CDS, [1]) == pytest.approx(gc3(PLAIN_CDS))


def test_codon_counts_cai_and_enc_with_sec_equal_those_without_the_codon():
    long_sec = "ATG" + "GCCGCAGCGGCT" * 3 + "TGA" + "AAAAAGCTGCTCTTA" * 2 + "TAA"
    split = codons(long_sec)
    sec_index = split.index("TGA")
    plain = "".join(c for i, c in enumerate(split) if i != sec_index)
    assert "TGA" not in codon_counts(long_sec, [sec_index])
    assert codon_counts(long_sec, [sec_index]) == codon_counts(plain)
    weights = cai_weights(codon_counts(plain))
    assert cai(long_sec, weights, [sec_index]) == pytest.approx(cai(plain, weights))
    assert enc(long_sec, [sec_index]) == enc(plain)


def test_a_uorf_ending_at_a_sec_codon_is_an_extension_of_the_cds_not_a_uorf():
    # ATG at 0 in frame with the CDS (starts at 6): ATG AAA ATG TGA -> ends at the Sec codon (end 12)
    utr5, cds = "ATGAAA", SEC_CDS
    cdna = utr5 + cds + "A"
    assert upstream_orfs(cdna, 6, 6 + len(cds)) == [(0, 12)]
    assert upstream_orfs(cdna, 6, 6 + len(cds), [1]) == []
    assert transcript_features(utr5, cds, "A", weights=None, pwm=None)["uorf_count"] == 1.0
    assert transcript_features(utr5, cds, "A", weights=None, pwm=None, sec_codons=[1])["uorf_count"] == 0.0


def test_sequence_stats_of_a_selenoprotein_exclude_sec_and_carry_the_flag(background):
    regions = TranscriptRegions(
        transcript_id=f"{TID}.1", utr5="GCCACC", cds=SEC_CDS, utr3="AAAA", protein="MUA",
        gene_model_version="test", checks=[], selenoprotein=True, sec_codons=[1],
    )
    stats = sequence_stats(regions, background)
    assert stats.selenoprotein is True
    assert stats.gc3 == pytest.approx(1.0)  # 2/3 if the TGA were counted
    plain = regions.model_copy(update={"cds": PLAIN_CDS, "selenoprotein": False, "sec_codons": []})
    assert stats.cai == pytest.approx(sequence_stats(plain, background).cai)


# ---------------------------------------------------------------- the background and selenoproteins


def _build(proteins: dict[str, str] | None, entries=None, rows=None):
    entries = entries if entries is not None else standard_entries()
    rows = rows if rows is not None else standard_rows()
    return background_from_texts(
        summary_text(*rows), fasta_text(entries), gtf_text(entries),
        source_files={SUMMARY_FILE: "a" * 64, RNA_FASTA_FILE: "b" * 64, GTF_FILE: "c" * 64},
        mane_ensembl_release=MANE_ENSEMBL_RELEASE,
        protein_text=protein_fasta_text(proteins) if proteins is not None else None,
    )


def test_a_selenoprotein_with_u_at_its_tga_joins_the_background_without_the_sec_codon():
    built = _build({**standard_proteins(), "ENST00000000004.1": "MUA"})
    assert built.n_transcripts == 3
    assert built.n_selenoproteins == 1
    expected = dict(EXPECTED_EXCLUSIONS)
    del expected["internal stop codon"]
    assert built.exclusions == expected
    # T4 adds ATG and GCC; the TGA is never counted as a codon
    assert built.codon_counts["ATG"] == 3 and built.codon_counts["GCC"] == 2
    assert "TGA" not in built.codon_counts
    assert 1.0 in built.features["gc3"]  # T4's GC3 without the Sec codon (2/3 if counted) ...
    assert built.features["gc3"].count(1.0) == 2  # ... alongside T2's 1.0


@pytest.mark.parametrize("protein", ["MWA", "MCA", "MUAK", "MU", "M*A", None])
def test_a_tga_without_a_matching_u_keeps_the_transcript_out(protein):
    proteins = dict(standard_proteins())
    if protein is not None:
        proteins["ENST00000000004.1"] = protein
    built = _build(proteins)
    assert built.exclusions == EXPECTED_EXCLUSIONS
    assert built.n_selenoproteins == 0
    assert built.n_transcripts == 2


def test_an_internal_tag_or_taa_is_never_sec_even_with_u():
    entries = [e for e in standard_entries() if e.versioned != "ENST00000000004.1"]
    from tests.transcripts.helpers import ManeEntry

    entries.append(ManeEntry("ENST00000000004.1", "AAAAAA", "ATGTAGGCCTAA", "A"))
    built = _build({**standard_proteins(), "ENST00000000004.1": "MUA"}, entries=entries)
    assert built.exclusions["internal stop codon"] == 1
    assert built.n_selenoproteins == 0


def test_a_non_atg_start_stays_out_of_the_background_even_with_a_protein_starting_with_m():
    built = _build({**standard_proteins(), "ENST00000000003.1": "MA"})
    assert built.exclusions["CDS does not start with ATG"] == 1


def test_without_a_protein_file_selenoproteins_are_excluded():
    built = _build(None)
    assert built.exclusions == EXPECTED_EXCLUSIONS
    assert built.n_selenoproteins == 0


@pytest.mark.parametrize(
    "split, protein, expected",
    [
        (["ATG", "GCC", "TAA"], None, []),  # no internal stop: nothing to decide, no protein needed
        (["ATG", "TGA", "GCC", "TAA"], "MUA", [1]),
        (["ATG", "TGA", "GCC", "TAA"], "MUA*", [1]),  # a terminal * in the protein file is tolerated
        (["ATG", "TGA", "GCC", "TAA"], None, None),
        (["ATG", "TGA", "GCC", "TAA"], "MWA", None),
        (["ATG", "TAG", "GCC", "TAA"], "MUA", None),
        (["ATG", "TGA", "GCC", "TAA"], "MUAA", None),  # length mismatch
        (["ATG", "TGA", "TGA", "TAA"], "MUW", None),  # one of two internal TGAs is not U
    ],
)
def test_selenocysteine_codons(split, protein, expected):
    assert selenocysteine_codons(split, protein) == expected
