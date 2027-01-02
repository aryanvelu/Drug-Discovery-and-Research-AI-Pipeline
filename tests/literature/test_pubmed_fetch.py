"""fetch_articles / parse_pubmed_xml against the real NCBI sample and synthetic edge cases."""
from __future__ import annotations

from datetime import date

import pytest

from bioagents.config import EARLIEST_PUB_YEAR, MIN_PUB_YEAR
from bioagents.llm.errors import LLMServerError
from bioagents.literature import Article, Author, fetch_articles
from bioagents.literature.pubmed import parse_pubmed_xml

from .conftest import Recorder, xml_response
from .helpers import pubmed_article, pubmed_set

# ------------------------------------------------------------------ the real sample


@pytest.fixture
def real_articles(load_fixture) -> dict[str, Article]:
    return {a.pmid: a for a in parse_pubmed_xml(load_fixture("sample_pubmed_efetch.xml"))}


def test_real_sample_yields_the_three_articles_in_document_order(load_fixture):
    articles = parse_pubmed_xml(load_fixture("sample_pubmed_efetch.xml"))
    assert [a.pmid for a in articles] == ["41351686", "38943188", "38701145"]
    assert all(isinstance(a, Article) for a in articles)


def test_real_sample_structured_abstract_keeps_each_label_verbatim(real_articles):
    art = real_articles["38701145"]
    assert [s.name for s in art.abstract_sections] == ["BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS"]
    assert art.abstract_sections[1].text == (
        "This study aimed to identify the genetic spectrum of sporadic AD and FTLD in the Chinese population.")
    assert art.abstract_sections[4].text.startswith("There was a high frequency of genetic variants")


def test_real_sample_year_only_date_gives_no_full_date(real_articles):
    art = real_articles["38701145"]
    assert art.pub_year == 2024
    assert art.pub_date is None
    assert art.doi == "10.3233/JAD-231361"  # ArticleId doi; the pii "JAD231361" must not be mistaken for it
    assert art.pmcid is None
    assert art.journal == "Journal of Alzheimer's disease : JAD"
    assert art.url == "https://pubmed.ncbi.nlm.nih.gov/38701145/"
    assert len(art.authors) == 10
    assert art.authors[0] == Author(family="Li", given="Yaoru")


def test_real_sample_correction_without_abstract(real_articles):
    art = real_articles["38943188"]
    assert art.abstract_sections == []
    assert art.pmcid == "PMC11214202"
    assert art.pub_date == date(2024, 6, 28)
    assert art.pub_year == 2024
    assert art.doi == "10.1186/s40478-024-01819-7"  # not the ELocationID pii "110"
    assert art.title.startswith("Correction to: Alzheimer's disease tau")
    assert [a.family for a in art.authors] == ["Henderson", "Sengupta", "Trojanowski", "Lee"]
    assert art.authors[3].given == "Virginia M Y"


def test_real_sample_collective_author_markup_and_unlabelled_abstract(real_articles):
    art = real_articles["41351686"]
    assert [s.name for s in art.abstract_sections] == ["abstract"]
    text = art.abstract_sections[0].text
    assert "Aβ42 levels" in text           # <sub>42</sub> flattened into the text
    assert "<sub>" not in text and "<" not in text
    assert "CopyrightInformation" not in text and "Springer Nature" not in text  # not part of the abstract
    assert art.pub_date == date(2025, 12, 6)
    collective = Author(family="Alzheimer’s Disease Neuroimaging Initiative", given="")
    assert collective in art.authors
    assert len(art.authors) == 11
    assert art.authors[-1] == Author(family="Lü", given="Yang")  # non-ASCII survives
    assert art.doi == "10.1007/s12035-025-05580-3"


def test_real_sample_models_full_text_fields_are_unset(real_articles):
    for art in real_articles.values():
        assert art.license is None
        assert art.has_full_text is False


def test_min_year_drops_older_records(load_fixture):
    xml = load_fixture("sample_pubmed_efetch.xml")
    assert [a.pmid for a in parse_pubmed_xml(xml, min_year=2025)] == ["41351686"]
    assert parse_pubmed_xml(xml, min_year=2026) == []
    assert len(parse_pubmed_xml(xml, min_year=2024)) == 3


# ------------------------------------------------------------------ fetch_articles over the mock transport


def test_fetch_sends_one_efetch_request_and_returns_articles(make_client, load_fixture):
    client, rec = make_client([xml_response(load_fixture("sample_pubmed_efetch.xml"))])
    articles = fetch_articles(client, ["41351686", "38943188", "38701145"])
    assert [a.pmid for a in articles] == ["41351686", "38943188", "38701145"]
    assert rec.paths == ["/entrez/eutils/efetch.fcgi"]
    assert rec.params[0]["db"] == "pubmed"
    assert rec.params[0]["id"] == "41351686,38943188,38701145"
    assert rec.params[0]["retmode"] == "xml"


def test_input_order_is_kept_not_response_order(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_pubmed_efetch.xml"))])
    articles = fetch_articles(client, ["38701145", "41351686"])
    assert [a.pmid for a in articles] == ["38701145", "41351686"]


def test_duplicate_pmids_are_requested_and_returned_once(make_client, load_fixture):
    client, rec = make_client([xml_response(load_fixture("sample_pubmed_efetch.xml"))])
    articles = fetch_articles(client, ["38701145", "38701145", "41351686", "38701145"])
    assert [a.pmid for a in articles] == ["38701145", "41351686"]
    assert rec.params[0]["id"] == "38701145,41351686"


def test_records_that_were_not_asked_for_are_ignored(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_pubmed_efetch.xml"))])
    assert [a.pmid for a in fetch_articles(client, ["38943188"])] == ["38943188"]


def test_pmid_missing_from_the_response_is_skipped(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_pubmed_efetch.xml"))])
    articles = fetch_articles(client, ["99999999", "38943188"])
    assert [a.pmid for a in articles] == ["38943188"]


def test_old_articles_are_dropped_by_fetch(make_client):
    xml = pubmed_set(pubmed_article("11", pub_date="<Year>2019</Year>"), pubmed_article("12", pub_date="<Year>2020</Year>"))
    client, _ = make_client([xml_response(xml)])
    assert [a.pmid for a in fetch_articles(client, ["11", "12"])] == ["12"]


def test_fetch_min_year_filters_with_a_stricter_year(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_pubmed_efetch.xml"))])
    assert [a.pmid for a in fetch_articles(client, ["41351686", "38701145"], min_year=2025)] == ["41351686"]


def test_empty_pmid_list_makes_no_request(make_client):
    client, rec = make_client([])
    assert fetch_articles(client, []) == []
    assert rec.requests == []


def test_requests_are_batched_in_fifties(make_client):
    pmids = [str(1000 + i) for i in range(120)]
    client, rec = make_client(Recorder(default=xml_response(pubmed_set())))
    assert fetch_articles(client, pmids) == []
    sizes = [len(p["id"].split(",")) for p in rec.params]
    assert sizes == [50, 50, 20]
    assert ",".join(p["id"] for p in rec.params).split(",") == pmids  # nothing lost or reordered


def test_batches_are_merged_in_input_order(make_client):
    pmids = [str(1000 + i) for i in range(60)]
    # answer in reverse order, per batch
    def respond(request):
        ids = dict(request.url.params)["id"].split(",")
        return xml_response(pubmed_set(*[pubmed_article(i) for i in reversed(ids)]))

    client, _ = make_client(Recorder(default=respond))
    assert [a.pmid for a in fetch_articles(client, pmids)] == pmids


@pytest.mark.parametrize("bad", ["abc", "", " 123", "123 ", "12345678901", "-1", "1.5", "12,34", "0x10", "PMC123",
                                 123, None, 1.0, b"123"])
def test_invalid_pmids_are_rejected_before_any_request(make_client, bad):
    client, rec = make_client([])
    with pytest.raises(ValueError):
        fetch_articles(client, ["123", bad])  # type: ignore[list-item]
    assert rec.requests == []


@pytest.mark.parametrize("bad", ["123\n", "123\n456", "٣٤٥", "１２３"])
def test_pmids_must_be_ascii_digits_only(make_client, bad):
    """Trailing newlines and non-ASCII digits are not PMIDs ('1..10 digits')."""
    client, rec = make_client([])
    with pytest.raises(ValueError):
        fetch_articles(client, [bad])
    assert rec.requests == []


@pytest.mark.parametrize("bad", [EARLIEST_PUB_YEAR - 1, 0, 3001, "2020", True, None, 2020.0])
def test_fetch_rejects_bad_min_year(make_client, bad):
    client, rec = make_client([])
    with pytest.raises(ValueError):
        fetch_articles(client, ["123"], min_year=bad)
    assert rec.requests == []


@pytest.mark.parametrize("ok", [EARLIEST_PUB_YEAR, 1999, 2019, MIN_PUB_YEAR, 3000])
def test_fetch_accepts_any_year_from_the_floor_upwards(make_client, ok):
    """A cutoff older than the default is what brings a gene's pre-2020 papers in."""
    client, rec = make_client([xml_response(pubmed_set(pubmed_article("11", pub_date="<Year>2019</Year>")))])
    articles = fetch_articles(client, ["11"], min_year=ok)
    assert [a.pmid for a in articles] == (["11"] if ok <= 2019 else [])
    assert rec.params[0]["id"] == "11"


def test_one_to_ten_digit_pmids_are_accepted(make_client):
    client, rec = make_client([xml_response(pubmed_set())])
    assert fetch_articles(client, ["1", "1234567890"]) == []
    assert rec.params[0]["id"] == "1,1234567890"


def test_server_failure_raises_typed_error(make_client):
    client, rec = make_client(Recorder(default=xml_response("x", status=500)))
    with pytest.raises(LLMServerError):
        fetch_articles(client, ["123"])
    assert len(rec.requests) == 4


def test_malformed_response_raises_value_error(make_client):
    client, _ = make_client([xml_response("<PubmedArticleSet><PubmedArticle>")])
    with pytest.raises(ValueError, match="malformed"):
        fetch_articles(client, ["123"])


def test_error_element_in_response_raises_value_error(make_client):
    client, _ = make_client([xml_response("<eFetchResult><ERROR>UID=1: cannot get document summary</ERROR></eFetchResult>")])
    with pytest.raises(ValueError, match="cannot get document summary"):
        fetch_articles(client, ["1"])


# ------------------------------------------------------------------ DOI


def doi_of(**kw) -> str | None:
    arts = parse_pubmed_xml(pubmed_set(pubmed_article(**kw)))
    assert len(arts) == 1
    return arts[0].doi


def test_no_doi_means_none_not_a_guess():
    assert doi_of() is None


def test_pii_that_looks_like_a_doi_is_not_used():
    ids = '<ArticleId IdType="pii">10.1234/abc</ArticleId><ArticleId IdType="pubmed">12345678</ArticleId>'
    assert doi_of(article_ids=ids) is None
    assert doi_of(elocation='<ELocationID EIdType="pii">10.1234/abc</ELocationID>') is None


def test_doi_from_article_id():
    assert doi_of(article_ids='<ArticleId IdType="doi">10.1234/abc.def</ArticleId>') == "10.1234/abc.def"


def test_doi_falls_back_to_elocation_id():
    assert doi_of(elocation='<ELocationID EIdType="doi" ValidYN="Y">10.5555/xyz-1</ELocationID>') == "10.5555/xyz-1"


def test_article_id_doi_wins_over_elocation():
    got = doi_of(article_ids='<ArticleId IdType="doi">10.1111/first</ArticleId>',
                 elocation='<ELocationID EIdType="doi">10.2222/second</ELocationID>')
    assert got == "10.1111/first"


def test_malformed_article_id_doi_falls_through_to_a_valid_elocation_doi():
    got = doi_of(article_ids='<ArticleId IdType="doi">garbage</ArticleId>',
                 elocation='<ELocationID EIdType="doi">10.2222/second</ELocationID>')
    assert got == "10.2222/second"


@pytest.mark.parametrize("raw", ["https://doi.org/10.1234/abc", "http://doi.org/10.1234/abc",
                                 "https://dx.doi.org/10.1234/abc", "HTTPS://DOI.ORG/10.1234/abc", "  10.1234/abc  "])
def test_doi_org_prefix_and_whitespace_are_stripped(raw):
    assert doi_of(article_ids=f'<ArticleId IdType="doi">{raw}</ArticleId>') == "10.1234/abc"


@pytest.mark.parametrize("raw", ["doi:10.1234/abc", "not-a-doi", "10.12/abc", "10.1234", "10.1234/", "10.1234/a b",
                                 "11.1234/abc", "https://example.com/10.1234/abc", "", "   "])
def test_malformed_doi_becomes_none(raw):
    assert doi_of(article_ids=f'<ArticleId IdType="doi">{raw}</ArticleId>') is None


def test_elocation_doi_marked_invalid_is_ignored():
    assert doi_of(elocation='<ELocationID EIdType="doi" ValidYN="N">10.1234/abc</ELocationID>') is None


# ------------------------------------------------------------------ abstract and text


def parse_one(**kw) -> Article:
    arts = parse_pubmed_xml(pubmed_set(pubmed_article(**kw)))
    assert len(arts) == 1
    return arts[0]


def test_missing_abstract_gives_empty_sections():
    assert parse_one().abstract_sections == []


@pytest.mark.parametrize("abstract", ["", "<AbstractText/>", "<AbstractText>   \n </AbstractText>",
                                      '<AbstractText Label="BACKGROUND"></AbstractText>'])
def test_empty_abstract_parts_are_skipped(abstract):
    assert parse_one(abstract=abstract).abstract_sections == []


def test_plain_abstract_is_one_section_named_abstract():
    sections = parse_one(abstract="<AbstractText>Some  text\n  here.</AbstractText>").abstract_sections
    assert [(s.name, s.text) for s in sections] == [("abstract", "Some text here.")]


def test_labels_are_verbatim_apart_from_whitespace_and_blank_labels_are_unlabelled():
    ab = ('<AbstractText Label="Background">a</AbstractText>'
          '<AbstractText Label="  MAIN   RESULTS ">b</AbstractText>'
          '<AbstractText Label="">c</AbstractText>'
          '<AbstractText Label="   ">d</AbstractText>'
          '<AbstractText NlmCategory="CONCLUSIONS">e</AbstractText>')
    assert [(s.name, s.text) for s in parse_one(abstract=ab).abstract_sections] == [
        ("Background", "a"), ("MAIN RESULTS", "b"), ("abstract", "c"), ("abstract", "d"), ("abstract", "e")]


def test_empty_part_between_real_parts_does_not_shift_the_rest():
    ab = '<AbstractText Label="A">one</AbstractText><AbstractText Label="B"/><AbstractText Label="C">three</AbstractText>'
    assert [s.name for s in parse_one(abstract=ab).abstract_sections] == ["A", "C"]


def test_inline_markup_is_flattened_in_title_and_abstract():
    art = parse_one(
        title="H<sub>2</sub>O<sub>2</sub> and <i>APOE</i> <b>ε4</b> in Ca<sup>2+</sup> signalling",
        abstract="<AbstractText>Level of <i>Tau</i> (p<sup>-3</sup>) and <b>Aβ</b><sub>42</sub>.</AbstractText>",
    )
    assert art.title == "H2O2 and APOE ε4 in Ca2+ signalling"
    assert art.abstract_sections[0].text == "Level of Tau (p-3) and Aβ42."


def test_xml_entities_are_decoded():
    art = parse_one(title="A &amp; B &lt; C &gt; D &#945;")
    assert art.title == "A & B < C > D α"


def test_title_whitespace_is_collapsed():
    assert parse_one(title="  Line one\n    line   two\t.").title == "Line one line two ."


def test_astral_plane_characters_survive():
    assert parse_one(title="Mouse \U0001f401 model of \U0001d6fd-amyloid").title == "Mouse \U0001f401 model of \U0001d6fd-amyloid"


# ------------------------------------------------------------------ authors


def test_no_author_list_gives_empty_authors():
    assert parse_one().authors == []
    assert parse_one(authors="").authors == []


def test_author_with_neither_family_nor_collective_name_is_dropped():
    authors = ("<Author><ForeName>Only</ForeName></Author><Author><Initials>X</Initials></Author><Author/>"
               "<Author><LastName>Kept</LastName><ForeName>Ann</ForeName></Author>")
    assert parse_one(authors=authors).authors == [Author(family="Kept", given="Ann")]


def test_initials_are_used_when_forename_is_missing():
    authors = "<Author><LastName>Smith</LastName><Initials>JK</Initials></Author>"
    assert parse_one(authors=authors).authors == [Author(family="Smith", given="JK")]


def test_family_name_without_given_name():
    assert parse_one(authors="<Author><LastName>Madonna</LastName></Author>").authors == [Author(family="Madonna", given="")]


def test_collective_author_keeps_whole_name_in_family():
    authors = "<Author><CollectiveName>The  ADNI\n Consortium</CollectiveName></Author>"
    assert parse_one(authors=authors).authors == [Author(family="The ADNI Consortium", given="")]


def test_markup_inside_names_is_flattened():
    authors = "<Author><LastName>O<i>Neil</i></LastName><ForeName>Pat</ForeName></Author>"
    assert parse_one(authors=authors).authors == [Author(family="ONeil", given="Pat")]


def test_many_authors_are_all_kept_in_order():
    authors = "".join(f"<Author><LastName>L{i}</LastName></Author>" for i in range(3000))
    got = parse_one(authors=authors).authors
    assert [a.family for a in got] == [f"L{i}" for i in range(3000)]


# ------------------------------------------------------------------ dates


def test_medline_date_uses_first_year_and_claims_no_full_date():
    art = parse_one(medline_date="2020 Nov-Dec")
    assert art.pub_year == 2020 and art.pub_date is None


@pytest.mark.parametrize("text, year", [("Winter 2021", 2021), ("2022 Jan-Feb", 2022), ("2023 Spring", 2023),
                                        ("2021-2022", 2021), ("Dec 2024-Jan 2025", 2024)])
def test_medline_date_variants(text, year):
    assert parse_one(medline_date=text).pub_year == year


def test_medline_date_without_a_year_skips_the_record():
    assert parse_pubmed_xml(pubmed_set(pubmed_article(medline_date="Spring"))) == []


def test_medline_date_before_min_year_is_dropped():
    assert parse_pubmed_xml(pubmed_set(pubmed_article(medline_date="1999 Dec"))) == []


def test_article_date_is_the_fallback_when_pubdate_is_missing():
    art = parse_one(pub_date=None, article_date="<Year>2022</Year><Month>04</Month><Day>09</Day>")
    assert art.pub_year == 2022 and art.pub_date == date(2022, 4, 9)


def test_no_date_at_all_skips_the_record():
    assert parse_pubmed_xml(pubmed_set(pubmed_article(pub_date=None))) == []


def test_unparseable_pubdate_year_falls_back_to_article_date_or_skips():
    assert parse_pubmed_xml(pubmed_set(pubmed_article(pub_date="<Year>abcd</Year>"))) == []
    art = parse_one(pub_date="<Year>abcd</Year>", article_date="<Year>2021</Year>")
    assert art.pub_year == 2021


@pytest.mark.parametrize("pub_date", [
    "<Year>2023</Year>",
    "<Year>2023</Year><Month>Mar</Month>",
    "<Year>2023</Year><Day>05</Day>",
    "<Year>2023</Year><Month>Foo</Month><Day>05</Day>",
    "<Year>2023</Year><Month>13</Month><Day>05</Day>",
    "<Year>2023</Year><Month>02</Month><Day>30</Day>",
    "<Year>2023</Year><Month>03</Month><Day>xx</Day>",
    "<Year>2023</Year><Month>0</Month><Day>5</Day>",
])
def test_incomplete_or_invalid_dates_give_a_year_but_no_full_date(pub_date):
    art = parse_one(pub_date=pub_date)
    assert art.pub_year == 2023
    assert art.pub_date is None


@pytest.mark.parametrize("pub_date, expected", [
    ("<Year>2023</Year><Month>Mar</Month><Day>05</Day>", date(2023, 3, 5)),
    ("<Year>2023</Year><Month>03</Month><Day>5</Day>", date(2023, 3, 5)),
    ("<Year>2023</Year><Month>3</Month><Day>31</Day>", date(2023, 3, 31)),
    ("<Year>2024</Year><Month>Feb</Month><Day>29</Day>", date(2024, 2, 29)),
    ("<Year>2023</Year><Month>december</Month><Day>31</Day>", date(2023, 12, 31)),
])
def test_complete_dates_are_parsed(pub_date, expected):
    assert parse_one(pub_date=pub_date).pub_date == expected


def test_leap_day_in_a_non_leap_year_is_not_invented():
    assert parse_one(pub_date="<Year>2023</Year><Month>Feb</Month><Day>29</Day>").pub_date is None


def test_electronic_date_completes_a_year_only_pubdate_of_the_same_year():
    art = parse_one(pub_date="<Year>2024</Year>", article_date="<Year>2024</Year><Month>03</Month><Day>05</Day>")
    assert art.pub_year == 2024 and art.pub_date == date(2024, 3, 5)


def test_electronic_date_of_another_year_does_not_change_year_or_fill_the_date():
    art = parse_one(pub_date="<Year>2024</Year>", article_date="<Year>2023</Year><Month>12</Month><Day>30</Day>")
    assert art.pub_year == 2024 and art.pub_date is None


# ------------------------------------------------------------------ other fields and skipped records


def test_pmcid_is_normalised_and_garbage_ignored():
    def pmc(value: str) -> str | None:
        return parse_one(article_ids=f'<ArticleId IdType="pmc">{value}</ArticleId>').pmcid

    assert pmc("PMC123456") == "PMC123456"
    assert pmc(" pmc123456 ") == "PMC123456"
    assert pmc("123456") is None
    assert pmc("PMCabc") is None
    assert pmc("") is None
    assert pmc("PMC12345678901") is None


def test_journal_falls_back_to_iso_abbreviation_then_none():
    assert parse_one(journal_title=None, iso_abbrev="J Test").journal == "J Test"
    assert parse_one(journal_title=None).journal is None
    assert parse_one(journal_title="Full Name", iso_abbrev="FN").journal == "Full Name"


def test_url_is_built_from_the_pmid():
    assert parse_one(pmid="987654").url == "https://pubmed.ncbi.nlm.nih.gov/987654/"


@pytest.mark.parametrize("kw", [
    {"pmid": None}, {"pmid": ""}, {"pmid": "abc"}, {"pmid": "12 34"},
    {"title": None}, {"title": ""}, {"title": "   "}, {"title": "<i></i>"},
])
def test_records_without_a_usable_pmid_or_title_are_skipped(kw):
    assert parse_pubmed_xml(pubmed_set(pubmed_article(**kw))) == []


def test_bad_records_do_not_stop_good_neighbours():
    xml = pubmed_set(pubmed_article("1", title=None), pubmed_article("2"), pubmed_article("3", pub_date=None),
                     "<PubmedArticle/>", "<PubmedArticle><MedlineCitation/></PubmedArticle>", pubmed_article("4"))
    assert [a.pmid for a in parse_pubmed_xml(xml)] == ["2", "4"]


def test_skipped_records_are_logged(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="bioagents.literature.pubmed")
    parse_pubmed_xml(pubmed_set(pubmed_article("1", title=None), pubmed_article("2", pub_date="<Year>2019</Year>")))
    text = caplog.text
    assert "skipping" in text and "dropping PMID 2" in text


# ------------------------------------------------------------------ unusual XML


def test_empty_article_set_gives_empty_list():
    assert parse_pubmed_xml("<PubmedArticleSet/>") == []
    assert parse_pubmed_xml("<PubmedArticleSet></PubmedArticleSet>") == []


def test_unexpected_root_gives_empty_list():
    assert parse_pubmed_xml("<html><body>maintenance</body></html>") == []


@pytest.mark.parametrize("xml", ["", "   ", "plain text", "<a>", "<a></b>", "\x00", "<a>&#0;</a>", "<a>&undefined;</a>",
                                 "<?xml version='1.0'?>\n<?xml version='1.0'?><a/>", "  <?xml version='1.0'?><a/>"])
def test_garbage_xml_raises_value_error_only(xml):
    with pytest.raises(ValueError):
        parse_pubmed_xml(xml)


@pytest.mark.parametrize("data", [b"", b"\xff\xfe\xfd garbage", b"<a>\xc3\x28</a>"])
def test_garbage_bytes_raise_value_error_only(data):
    with pytest.raises(ValueError):
        parse_pubmed_xml(data)


def test_unknown_elements_and_attributes_are_ignored():
    xml = ('<PubmedArticleSet foo="1"><PubmedBookArticle><Whatever/></PubmedBookArticle><NewThing/>'
           + pubmed_article("5", extra="<BrandNewElement x='1'><Nested/></BrandNewElement>")
           + "</PubmedArticleSet>")
    assert [a.pmid for a in parse_pubmed_xml(xml)] == ["5"]


def test_error_element_anywhere_raises_value_error():
    with pytest.raises(ValueError, match="NCBI reported an error"):
        parse_pubmed_xml(pubmed_set(pubmed_article("1")) .replace("</PubmedArticleSet>", "<ERROR>boom</ERROR></PubmedArticleSet>"))


def test_utf8_bom_in_bytes_is_tolerated():
    body = pubmed_set(pubmed_article("7", title="α-synuclein")).encode("utf-8")
    assert parse_pubmed_xml(b"\xef\xbb\xbf" + body)[0].title == "α-synuclein"


def test_bom_character_at_start_of_text_is_tolerated():
    assert parse_pubmed_xml("﻿" + pubmed_set(pubmed_article("7")))[0].pmid == "7"


def test_declared_latin1_encoding_is_honoured():
    xml = ('<?xml version="1.0" encoding="ISO-8859-1"?>' + pubmed_set(pubmed_article("8", title="Café Müller")).split("?>", 1)[1])
    assert parse_pubmed_xml(xml.encode("latin-1"))[0].title == "Café Müller"


def test_utf16_with_bom_is_tolerated():
    xml = pubmed_set(pubmed_article("9", title="β-amyloid"))
    assert parse_pubmed_xml(xml.encode("utf-16"))[0].title == "β-amyloid"


def test_declaration_with_encoding_in_text_input_is_tolerated():
    xml = '<?xml version="1.0" encoding="UTF-8" ?>' + pubmed_set(pubmed_article("10")).split("?>", 1)[1]
    assert parse_pubmed_xml(xml)[0].pmid == "10"


def test_doctype_with_external_dtd_does_not_trigger_a_fetch(load_fixture):
    # the real sample declares an external DTD URL; parsing must work offline (no resolver, no network)
    assert load_fixture("sample_pubmed_efetch.xml").startswith(b"<?xml")
    assert b"<!DOCTYPE" in load_fixture("sample_pubmed_efetch.xml")
    assert len(parse_pubmed_xml(load_fixture("sample_pubmed_efetch.xml"))) == 3
