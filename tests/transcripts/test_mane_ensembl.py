"""MANE v1.5 files and Ensembl REST reads (contract 15.3): refuse what does not match, never guess."""
from __future__ import annotations

import httpx
import pytest

from bioagents.llm.errors import LLMServerError
from bioagents.transcripts.ensembl import (
    TRANSCRIPT_HOSTS,
    cds_length_from_record,
    ensembl_release,
    fetch_sequence,
    lookup_gene,
    lookup_transcript,
)
from bioagents.transcripts.mane import (
    MANE_BASE,
    MANE_VERSION,
    README_FILE,
    CdsBounds,
    fetch_summary,
    fetch_versions,
    gunzip_text,
    mane_select_for_gene,
    parse_fasta,
    parse_gtf_cds_bounds,
    parse_summary,
    parse_versions,
    records_by_transcript,
    records_for_gene,
    url_for,
)
from tests.transcripts.helpers import (
    SUMMARY_HEADER,
    FakeEnsembl,
    bad_request,
    gz,
    json_response,
    mane_routes,
    mane_row,
    summary_text,
    t1,
    text_response,
)

# ------------------------------------------------------------------------------------- MANE summary


def test_parse_summary_reads_the_verified_columns():
    rows = parse_summary(summary_text(mane_row("ENST00000000001.3")))
    assert len(rows) == 1
    row = rows[0]
    assert row.ncbi_gene_id == "1"
    assert row.hgnc_id == "HGNC:1111"
    assert row.ensembl_nuc == "ENST00000000001.3"
    assert row.stable_transcript_id == "ENST00000000001"
    assert row.transcript_version == 3
    assert row.status == "MANE Select"
    assert row.refseq_nuc == "NM_000001.1"


@pytest.mark.parametrize(
    "header",
    [
        SUMMARY_HEADER.replace("Ensembl_nuc", "Ensembl_transcript"),
        SUMMARY_HEADER.replace("#NCBI_GeneID\tEnsembl_Gene", "#NCBI_GeneID\tHGNC_ID"),  # columns swapped
        "\t".join(SUMMARY_HEADER.split("\t")[:9]),  # MANE_status missing
        "symbol\tstatus",
    ],
)
def test_an_unexpected_summary_header_is_refused(header):
    with pytest.raises(ValueError, match="header"):
        parse_summary(summary_text(mane_row("ENST00000000001.3"), header=header))


def test_an_empty_summary_is_refused():
    with pytest.raises(ValueError):
        parse_summary("\n\n")


def test_short_rows_are_skipped_not_misread():
    text = summary_text(mane_row("ENST00000000001.3"), "GeneID:9\tENSG00000000009.1\tHGNC:9")
    assert [r.ensembl_nuc for r in parse_summary(text)] == ["ENST00000000001.3"]


def test_a_gene_with_two_mane_select_rows_is_refused():
    rows = parse_summary(summary_text(mane_row("ENST00000000001.3"), mane_row("ENST00000000021.1")))
    with pytest.raises(ValueError, match="2 MANE Select"):
        mane_select_for_gene(rows, "HGNC:1111")


def test_plus_clinical_is_never_taken_for_mane_select():
    rows = parse_summary(
        summary_text(
            mane_row("ENST00000000011.1", status="MANE Plus Clinical"),
            mane_row("ENST00000000001.3"),
        )
    )
    assert mane_select_for_gene(rows, "HGNC:1111").ensembl_nuc == "ENST00000000001.3"
    assert len(records_for_gene(rows, "HGNC:1111")) == 2
    only_clinical = parse_summary(summary_text(mane_row("ENST00000000011.1", status="MANE Plus Clinical")))
    assert mane_select_for_gene(only_clinical, "HGNC:1111") is None


def test_a_gene_mane_does_not_list_gives_none():
    rows = parse_summary(summary_text(mane_row("ENST00000000001.3")))
    assert mane_select_for_gene(rows, "HGNC:4177") is None


def test_records_by_transcript_key_on_the_stable_id():
    rows = parse_summary(summary_text(mane_row("ENST00000000001.3")))
    assert set(records_by_transcript(rows)) == {"ENST00000000001"}


def test_an_unversioned_mane_id_has_no_version():
    (row,) = parse_summary(summary_text(mane_row("ENST00000000001")))
    assert row.transcript_version is None


# ----------------------------------------------------------------------------------- MANE README


def test_parse_versions_reads_tab_separated_pairs():
    assert parse_versions("MANE Version\t1.5\nEnsembl Release\t113\n") == {
        "MANE Version": "1.5",
        "Ensembl Release": "113",
    }


@pytest.mark.parametrize(
    "readme",
    ["MANE Version\t1.4\nEnsembl Release\t112\n", "MANE Version\t1.50\n", "Ensembl Release\t113\n", "",
     "MANE Version 1.5\n"],
)
def test_a_readme_that_is_not_v1_5_is_refused(make_client, readme):
    http, _ = make_client(mane_routes(readme=readme))
    with pytest.raises(ValueError):
        fetch_versions(http)


def test_the_readme_of_the_pinned_release_is_read(make_client):
    http, router = make_client(mane_routes())
    assert fetch_versions(http)["Ensembl Release"] == "113"
    assert router.targets == ["ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/release_1.5/README_versions.txt"]


def test_mane_urls_are_pinned_to_release_1_5_and_only_known_files():
    assert MANE_VERSION == "1.5"
    assert url_for(README_FILE) == f"{MANE_BASE}/{README_FILE}"
    assert "/release_1.5/" in url_for(README_FILE) and "current" not in MANE_BASE
    for bad in ("../../etc/passwd", "MANE.GRCh38.v1.4.summary.txt.gz", ""):
        with pytest.raises(ValueError):
            url_for(bad)


def test_fetch_summary_reads_a_gzipped_body(make_client):
    http, _ = make_client(mane_routes())
    rows = fetch_summary(http)
    assert len([r for r in rows if r.status == "MANE Select"]) == 10


def test_gunzip_text_passes_plain_text_through():
    assert gunzip_text(b"plain") == "plain"
    assert gunzip_text(gz("zipped")) == "zipped"


# ----------------------------------------------------------------------------------- FASTA and GTF


def test_parse_fasta_joins_wrapped_lines_upper_cases_and_keys_on_the_versioned_id():
    text = ">ENST00000000001.3 cdna chromosome:x gene_symbol:TST1\nacg\nTTa\n>ENST00000000002.1 cdna\nGG\n"
    assert parse_fasta(text) == {"ENST00000000001.3": "ACGTTA", "ENST00000000002.1": "GG"}


def _gtf(feature: str, start: int, end: int, strand: str, transcript: str = "ENST00000000001.3") -> str:
    return "\t".join(["chr1", "MANE", feature, str(start), str(end), ".", strand, ".",
                      f'gene_id "G"; transcript_id "{transcript}";'])


def test_gtf_cds_bounds_on_the_plus_strand_include_the_separate_stop_codon():
    # exons 100-109 (cDNA 0..9) and 200-219 (10..29); CDS 105-109 + 200-206 (12 nt), stop 207-209.
    # CDS starts at cDNA 5; the stop's last base 209 is cDNA 10 + 9 = 19, so the end (exclusive) is 20.
    text = "\n".join([
        _gtf("exon", 100, 109, "+"), _gtf("exon", 200, 219, "+"),
        _gtf("CDS", 105, 109, "+"), _gtf("CDS", 200, 206, "+"), _gtf("stop_codon", 207, 209, "+"),
    ])
    assert parse_gtf_cds_bounds(text)["ENST00000000001.3"] == CdsBounds(30, 5, 20, True)


def test_gtf_cds_bounds_on_the_minus_strand_walk_exons_in_transcript_order():
    # transcript order: exon 300-319 (cDNA 0..19, 319 first), then exon 100-109 (cDNA 20..29, 109 first).
    # CDS 300-314: its first base is 314 -> cDNA 5. Stop 107-109 in exon 2: last base 107 -> cDNA 22 -> end 23.
    text = "\n".join([
        _gtf("exon", 100, 109, "-"), _gtf("exon", 300, 319, "-"),
        _gtf("CDS", 300, 314, "-"), _gtf("stop_codon", 107, 109, "-"),
    ])
    assert parse_gtf_cds_bounds(text)["ENST00000000001.3"] == CdsBounds(30, 5, 23, True)


def test_gtf_transcripts_without_cds_are_left_out():
    text = _gtf("exon", 100, 109, "+")
    assert parse_gtf_cds_bounds(text) == {}


def test_gtf_cds_outside_the_exons_is_skipped():
    text = "\n".join([_gtf("exon", 100, 109, "+"), _gtf("CDS", 150, 160, "+")])
    assert parse_gtf_cds_bounds(text) == {}


# ------------------------------------------------------------------------------------- Ensembl REST


def test_the_client_reaches_only_this_piece_s_hosts(make_client):
    assert TRANSCRIPT_HOSTS == {"rest.ensembl.org", "ftp.ncbi.nlm.nih.gov", "gtexportal.org"}
    http, router = make_client({})
    for url in ("https://rest.genenames.org/fetch/hgnc_id/HGNC:1", "https://evil.example.com/x",
                "http://rest.ensembl.org/info/software"):
        with pytest.raises(ValueError):
            http.get_bytes(url)
    assert router.requests == []


def test_ensembl_release_is_read_live_every_time(make_client, tmp_path):
    http, router = make_client(FakeEnsembl().routes(), cache_dir=tmp_path / "cache")
    assert ensembl_release(http) == 116
    assert ensembl_release(http) == 116
    assert router.targets.count("rest.ensembl.org/info/software") == 2  # never served from the cache


@pytest.mark.parametrize("payload", [{"release": "116"}, {"release": True}, {"release": 0}, {}, [116]])
def test_an_ensembl_release_that_is_not_a_positive_integer_is_refused(make_client, payload):
    http, _ = make_client({"rest.ensembl.org/info/software": json_response(payload)})
    with pytest.raises(ValueError):
        ensembl_release(http)


def test_an_id_ensembl_answers_400_for_is_none_never_an_empty_record(make_client):
    http, _ = make_client({"rest.ensembl.org/lookup/id/": bad_request()})
    assert lookup_transcript(http, "ENST00000000077") is None
    assert lookup_gene(http, "ENSG00000000077") is None


def test_a_500_is_retried_and_then_raised_not_reported_as_not_found(make_client, fake_time):
    http, router = make_client({"rest.ensembl.org/lookup/id/": httpx.Response(503)})
    with pytest.raises(LLMServerError):
        lookup_transcript(http, "ENST00000000001")
    assert len(router.requests) == 4  # default policy: 4 attempts
    retry_sleeps = [s for s in fake_time.sleeps if s >= 0.5]
    assert retry_sleeps == [1.0, 2.0, 4.0]  # exponential backoff, jitter neutral at rng 0.5


def test_a_lookup_of_the_wrong_object_type_is_refused(make_client):
    http, _ = make_client({"rest.ensembl.org/lookup/id/": json_response({"object_type": "Gene", "id": "X"})})
    with pytest.raises(ValueError):
        lookup_transcript(http, "ENST00000000001")


@pytest.mark.parametrize("bad", ["ENST00000000001", "GBA1", "", "ENSG", "ENSGabc"])
def test_lookup_gene_needs_an_ensg_id(make_client, bad):
    http, router = make_client({})
    with pytest.raises(ValueError):
        lookup_gene(http, bad)
    assert router.requests == []


def test_fetch_sequence_refuses_other_types_and_upper_cases(make_client):
    fake = FakeEnsembl(t1(utr5="ccatgacctagccacc"))
    http, _ = make_client(fake.routes())
    with pytest.raises(ValueError):
        fetch_sequence(http, "ENST00000000001", "genomic")  # type: ignore[arg-type]
    assert fetch_sequence(http, "ENST00000000001", "cdna")["seq"].startswith("CCATG")
    assert fetch_sequence(http, "ENST00000000077", "cdna") is None


def test_a_sequence_body_without_a_seq_string_is_refused(make_client):
    http, _ = make_client({"rest.ensembl.org/sequence/id/": json_response({"id": "ENST00000000001"})})
    with pytest.raises(ValueError):
        fetch_sequence(http, "ENST00000000001", "cds")


def test_cds_length_from_record_includes_the_stop_and_skips_introns():
    # GBA1-style: translation span 1611 nt = (536 + 1) x 3 split over exons; introns are not counted.
    record = {
        "Translation": {"start": 1000, "end": 3000},
        "Exon": [{"start": 900, "end": 1200}, {"start": 2000, "end": 2100}, {"start": 2900, "end": 3100}],
    }
    # 1000..1200 = 201, 2000..2100 = 101, 2900..3000 = 101 -> 403
    assert cds_length_from_record(record) == 403
    assert cds_length_from_record({"Exon": []}) is None
    assert cds_length_from_record({"Translation": {"start": "1", "end": 3}, "Exon": []}) is None


def test_a_plain_text_400_also_maps_to_not_found(make_client):
    http, _ = make_client({"rest.ensembl.org/lookup/id/": text_response("not found", status=400)})
    assert lookup_transcript(http, "ENST00000000001") is None
