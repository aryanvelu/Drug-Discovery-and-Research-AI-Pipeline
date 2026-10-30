"""PMC open-access gate, licence recognition and JATS section parsing (contract 9.3 as deviated: no oa.fcgi)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from bioagents.llm.errors import LLMServerError
from bioagents.literature import OAInfo, Section, fetch_pmc_fulltext, fetch_pmc_sections, pmc_open_access_info
from bioagents.literature.pmc import parse_jats_sections, parse_license

from .conftest import Recorder, xml_response
from .helpers import LICENSE_CC_BY, esearch_xml, jats_article, license_block

CC = "https://creativecommons.org"


def article_el(xml: str) -> ET.Element:
    el = ET.fromstring(xml).find("article")
    assert el is not None
    return el


def sec(title: str | None = None, text: str = "Some text.", sec_type: str | None = None, inner: str = "") -> str:
    attr = f' sec-type="{sec_type}"' if sec_type else ""
    head = f"<title>{title}</title>" if title is not None else ""
    return f"<sec{attr}>{head}<p>{text}</p>{inner}</sec>"


def sections_of(body: str) -> list[Section]:
    return parse_jats_sections(article_el(jats_article(body=body)))


def license_of(permissions: str | None, ns: str | None = None) -> OAInfo:
    kw = {"ns": ns} if ns else {}
    return parse_license(article_el(jats_article(permissions=permissions, **kw)), "PMC777")


# ------------------------------------------------------------------ licence parsing


def test_real_cc_by_article_licence(load_fixture):
    root = ET.fromstring(load_fixture("sample_pmc_jats.xml"))
    info = parse_license(root.find("article"), "PMC12467174")
    assert info == OAInfo(pmcid="PMC12467174", license="CC BY 4.0", license_url=f"{CC}/licenses/by/4.0/",
                          reuse_allowed=True, commercial_use_allowed=True)


def test_real_author_manuscript_with_prose_only_licence_is_not_reusable(load_fixture):
    root = ET.fromstring(load_fixture("sample_pmc_jats_author_manuscript_non_oa.xml"))
    info = parse_license(root.find("article"), "PMC10803068")
    assert info.license is None and info.license_url is None
    assert info.reuse_allowed is False and info.commercial_use_allowed is False


@pytest.mark.parametrize("url, label, commercial", [
    (f"{CC}/licenses/by/4.0/", "CC BY 4.0", True),
    (f"{CC}/licenses/by/3.0", "CC BY 3.0", True),
    ("http://creativecommons.org/licenses/by/4.0/legalcode", "CC BY 4.0", True),
    (f"{CC}/licenses/by/2.0/uk/", "CC BY 2.0", True),
    (f"{CC}/licenses/by-sa/4.0/", "CC BY-SA 4.0", True),
    (f"{CC}/licenses/by-nd/4.0/", "CC BY-ND 4.0", True),
    (f"{CC}/licenses/by-nc/4.0/", "CC BY-NC 4.0", False),
    (f"{CC}/licenses/by-nc-sa/4.0/", "CC BY-NC-SA 4.0", False),
    (f"{CC}/licenses/by-nc-nd/3.0/", "CC BY-NC-ND 3.0", False),
    (f"{CC}/publicdomain/zero/1.0/", "CC0 1.0", True),
    ("  https://creativecommons.org/licenses/by/4.0/  ", "CC BY 4.0", True),
    (f"{CC.upper()}/LICENSES/BY/4.0/", "CC BY 4.0", True),
])
def test_creative_commons_urls_are_recognised(url, label, commercial):
    info = license_of(license_block(url))
    assert info.license == label
    assert info.reuse_allowed is True
    assert info.commercial_use_allowed is commercial


@pytest.mark.parametrize("url", [
    "https://publisher.example/terms", f"{CC}/licenses/by-xx/4.0/", f"{CC}/licenses/publicdomain/", f"{CC}/licenses/by/",
    f"{CC}/licenses/by/x.y", f"{CC}/about/", "all rights reserved", "copyright", "", "https://example.org/cc/by/4.0",
])
def test_unrecognised_licences_do_not_allow_reuse(url):
    info = license_of(license_block(url or None))
    assert info.license is None
    assert info.reuse_allowed is False and info.commercial_use_allowed is False


@pytest.mark.parametrize("url", [
    "https://creativecommons.org.evil.example/licenses/by/4.0/",
    "https://notcreativecommons.org/licenses/by/4.0/",
    "https://evil.example/?u=creativecommons.org/licenses/by/4.0/",
])
def test_lookalike_hosts_are_not_treated_as_creative_commons(url):
    assert license_of(license_block(url)).reuse_allowed is False


def test_prose_only_licence_is_ignored_even_if_it_names_a_cc_licence():
    prose = (f"This is open access under CC BY 4.0, see {CC}/licenses/by/4.0/ and "
             f"{CC}/publicdomain/zero/1.0/ for the data.")
    info = license_of(f"<license><license-p>{prose}</license-p></license>")
    assert info.license is None and info.reuse_allowed is False


def test_ext_link_inside_licence_prose_does_not_count():
    perms = (f'<license><license-p>See <ext-link xlink:href="{CC}/licenses/by/4.0/">the licence</ext-link>.'
             "</license-p></license>")
    assert license_of(perms).reuse_allowed is False


def test_cc_by_article_quoting_the_cc0_waiver_is_cc_by():
    perms = license_block(LICENSE_CC_BY, prose=f"Data under the CC0 waiver {CC}/publicdomain/zero/1.0/ applies.")
    info = license_of(perms)
    assert info.license == "CC BY 4.0"


def test_nc_licence_is_reusable_but_not_commercially():
    info = license_of(license_block(f"{CC}/licenses/by-nc/4.0/"))
    assert (info.reuse_allowed, info.commercial_use_allowed) == (True, False)


def test_xlink_href_on_license_is_the_fallback():
    perms = f'<license xlink:href="{CC}/licenses/by-sa/4.0/"><license-p>Open.</license-p></license>'
    info = license_of(perms)
    assert info.license == "CC BY-SA 4.0" and info.license_url == f"{CC}/licenses/by-sa/4.0/"


def test_empty_license_ref_falls_back_to_href():
    perms = (f'<license xlink:href="{CC}/licenses/by/4.0/"><ali:license_ref>   </ali:license_ref>'
             "<license-p>x</license-p></license>")
    assert license_of(perms).license == "CC BY 4.0"


def test_license_ref_wins_over_href():
    perms = (f'<license xlink:href="{CC}/licenses/by/4.0/"><ali:license_ref>{CC}/licenses/by-nc/4.0/</ali:license_ref>'
             "</license>")
    info = license_of(perms)
    assert info.license == "CC BY-NC 4.0" and info.commercial_use_allowed is False


def test_any_namespace_prefix_for_license_ref_works():
    ns = 'xmlns:a="http://www.niso.org/schemas/ali/1.0/" xmlns:xlink="http://www.w3.org/1999/xlink"'
    perms = f"<license><a:license_ref>{LICENSE_CC_BY}</a:license_ref></license>"
    assert license_of(perms, ns=ns).license == "CC BY 4.0"


def test_no_permissions_element_means_no_licence():
    info = license_of(None)
    assert info.license is None and info.reuse_allowed is False
    assert license_of("").reuse_allowed is False  # permissions present but empty


def test_second_license_element_is_consulted():
    perms = "<license><license-p>prose only</license-p></license>" + license_block(f"{CC}/licenses/by/4.0/")
    assert license_of(perms).license == "CC BY 4.0"


def test_unrecognised_url_is_kept_as_license_url_for_the_record():
    info = license_of(license_block("https://publisher.example/terms"))
    assert info.license is None and info.license_url == "https://publisher.example/terms"


# ------------------------------------------------------------------ the open-access gate over the mock transport


def oa_responses(esearch_ids: list[str], jats: bytes | str) -> list:
    return [xml_response(esearch_xml(esearch_ids)), xml_response(jats)]


def test_open_access_article_with_cc_by_licence(make_client, load_fixture):
    hit = load_fixture("sample_pmc_oa_search_hit.xml").replace(b"11214202", b"12467174")
    client, rec = make_client([xml_response(hit), xml_response(load_fixture("sample_pmc_jats.xml"))])
    info = pmc_open_access_info(client, "PMC12467174")
    assert info == OAInfo(pmcid="PMC12467174", license="CC BY 4.0", license_url=f"{CC}/licenses/by/4.0/",
                          reuse_allowed=True, commercial_use_allowed=True)
    assert rec.paths == ["/entrez/eutils/esearch.fcgi", "/entrez/eutils/efetch.fcgi"]
    assert rec.params[0]["db"] == "pmc"
    assert rec.params[0]["term"] == "12467174[uid] AND open access[filter]"
    assert rec.params[0]["retmax"] == "1"
    assert rec.params[1]["db"] == "pmc" and rec.params[1]["id"] == "12467174" and rec.params[1]["retmode"] == "xml"


@pytest.mark.parametrize("given", ["PMC12467174", "12467174", "pmc12467174", "  PMC12467174  ", "Pmc12467174\n"])
def test_pmcid_spellings_are_normalised(make_client, load_fixture, given):
    client, rec = make_client(oa_responses(["12467174"], load_fixture("sample_pmc_jats.xml")))
    info = pmc_open_access_info(client, given)
    assert info is not None and info.pmcid == "PMC12467174"
    assert rec.params[0]["term"].startswith("12467174[uid]")


def test_not_in_the_open_access_subset_stops_after_one_request(make_client, load_fixture):
    client, rec = make_client([xml_response(load_fixture("sample_pmc_oa_search_miss.xml"))])
    assert pmc_open_access_info(client, "PMC10803068") is None
    assert len(rec.requests) == 1  # the efetch (which would return a full body anyway) is never made


def test_search_returning_another_id_counts_as_a_miss(make_client):
    client, rec = make_client([xml_response(esearch_xml(["999"]))])
    assert pmc_open_access_info(client, "PMC123") is None
    assert len(rec.requests) == 1


def test_non_oa_author_manuscript_yields_nothing_even_when_the_filter_wrongly_matches(make_client, load_fixture):
    """efetch returns a full body for author manuscripts; reuse must hinge on the licence, not on the body."""
    jats = load_fixture("sample_pmc_jats_author_manuscript_non_oa.xml")
    client, rec = make_client(oa_responses(["10803068"], jats))
    info, sections = fetch_pmc_fulltext(client, "PMC10803068")
    assert info is not None
    assert info.license is None and info.reuse_allowed is False and info.commercial_use_allowed is False
    assert sections == []
    assert len(rec.requests) == 2


def test_the_non_oa_body_really_is_there_so_the_gate_is_what_protects_us(load_fixture):
    article = article_el(load_fixture("sample_pmc_jats_author_manuscript_non_oa.xml").decode("utf-8"))
    assert [s.name for s in parse_jats_sections(article)] == ["introduction", "discussion"]


def test_oa_article_with_unrecognised_licence_gives_info_but_no_sections(make_client):
    jats = jats_article(pmcid="PMC5", permissions=license_block("https://publisher.example/terms"),
                        body=sec("Introduction", "Real text."))
    client, _ = make_client(oa_responses(["5"], jats))
    info, sections = fetch_pmc_fulltext(client, "5")
    assert info is not None and info.reuse_allowed is False
    assert sections == []


def test_fetch_pmc_sections_is_empty_for_a_miss_and_for_disallowed_licences(make_client, load_fixture):
    client, rec = make_client([xml_response(load_fixture("sample_pmc_oa_search_miss.xml"))])
    assert fetch_pmc_sections(client, "PMC10803068") == []
    assert len(rec.requests) == 1
    client, _ = make_client(oa_responses(["5"], jats_article(pmcid="PMC5", permissions=None, body=sec("Results"))))
    assert fetch_pmc_sections(client, "PMC5") == []


def test_info_only_call_does_not_need_sections_but_still_reads_the_licence(make_client, load_fixture):
    client, rec = make_client(oa_responses(["12467174"], load_fixture("sample_pmc_jats.xml")))
    assert pmc_open_access_info(client, "PMC12467174").reuse_allowed is True
    assert len(rec.requests) == 2


def test_fulltext_costs_one_esearch_and_one_efetch(make_client, load_fixture):
    client, rec = make_client(oa_responses(["12467174"], load_fixture("sample_pmc_jats.xml")))
    info, sections = fetch_pmc_fulltext(client, "PMC12467174")
    assert info is not None and info.reuse_allowed
    assert len(sections) == 5
    assert rec.paths == ["/entrez/eutils/esearch.fcgi", "/entrez/eutils/efetch.fcgi"]


def test_fulltext_miss_is_none_and_empty(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_pmc_oa_search_miss.xml"))])
    assert fetch_pmc_fulltext(client, "PMC10803068") == (None, [])


def test_nc_licensed_open_access_article_is_returned_with_commercial_flag_off(make_client):
    jats = jats_article(pmcid="PMC8", permissions=license_block(f"{CC}/licenses/by-nc/4.0/"),
                        body=sec("Methods", "We did things."))
    client, _ = make_client(oa_responses(["8"], jats))
    info, sections = fetch_pmc_fulltext(client, "PMC8")
    assert info.reuse_allowed and not info.commercial_use_allowed
    assert [s.name for s in sections] == ["methods"]


@pytest.mark.parametrize("bad", ["", " ", "PMC", "abc", "PMC12a", "PMC-1", "PMC 12", "12345678901", "PMC12345678901",
                                 "../etc", "12; DROP", "1,2", "12\n34", 123, None, b"PMC1", ["PMC1"]])
def test_bad_pmcid_is_rejected_before_any_request(make_client, bad):
    client, rec = make_client([])
    for fn in (pmc_open_access_info, fetch_pmc_sections, fetch_pmc_fulltext):
        with pytest.raises(ValueError):
            fn(client, bad)  # type: ignore[arg-type]
    assert rec.requests == []


def test_efetch_for_a_different_article_is_refused(make_client):
    jats = jats_article(pmcid="PMC999", permissions=license_block(), body=sec("Intro"))
    client, _ = make_client(oa_responses(["5"], jats))
    with pytest.raises(ValueError, match="different article"):
        pmc_open_access_info(client, "PMC5")


def test_efetch_without_an_article_is_an_error(make_client):
    client, _ = make_client(oa_responses(["5"], "<pmc-articleset/>"))
    with pytest.raises(ValueError, match="no <article>"):
        pmc_open_access_info(client, "PMC5")


@pytest.mark.parametrize("which", [0, 1])
def test_malformed_xml_from_either_call_raises_value_error(make_client, which):
    script = [xml_response(esearch_xml(["5"])), xml_response(jats_article(pmcid="PMC5", permissions=license_block()))]
    script[which] = xml_response("<eSearchResult><IdList>")
    client, _ = make_client(script)
    with pytest.raises(ValueError, match="malformed"):
        pmc_open_access_info(client, "PMC5")


def test_server_failure_is_a_typed_error_after_retries(make_client):
    client, rec = make_client(Recorder(default=xml_response("down", status=503)))
    with pytest.raises(LLMServerError):
        pmc_open_access_info(client, "PMC5")
    assert len(rec.requests) == 4


def test_empty_esearch_body_is_a_value_error_not_a_crash(make_client):
    client, _ = make_client([xml_response(b"")])
    with pytest.raises(ValueError):
        pmc_open_access_info(client, "PMC5")


def test_empty_idlist_is_a_miss_without_warning_element(make_client):
    client, _ = make_client([xml_response("<eSearchResult><Count>0</Count></eSearchResult>")])
    assert pmc_open_access_info(client, "PMC5") is None


# ------------------------------------------------------------------ real JATS body


@pytest.fixture
def real_sections(load_fixture) -> list[Section]:
    return parse_jats_sections(article_el(load_fixture("sample_pmc_jats.xml").decode("utf-8")))


def test_real_article_section_names(real_sections):
    assert [s.name for s in real_sections] == ["introduction", "methods", "results", "discussion", "discussion"]


def test_real_article_introduction(real_sections):
    intro = real_sections[0].text
    paragraphs = intro.split("\n\n")
    assert len(paragraphs) == 3
    assert paragraphs[0].startswith("Neuroinflammation is a cellular immune response")
    assert "1. Introduction" not in intro  # a top-level title is the section name, not text
    assert "<" not in intro and "Leucine-Rich Repeat Kinase 2 (LRRK2)" in intro  # <italic> flattened


def test_real_article_nested_subsections_are_folded_in_with_their_titles(real_sections):
    blocks = real_sections[1].text.split("\n\n")
    assert len(blocks) == 5  # title, 2 paragraphs, title, 1 paragraph
    assert blocks[0] == "2.1. Mixed Glial Primary Culture"
    assert blocks[1].startswith("C57BL/6J wild-type (WT) mice")
    assert blocks[2].startswith("Mixed glial primary cultures were obtained")
    assert blocks[3] == "2.2. Aβ1–42 Fibril and α-Syn Pff Generation"  # <sub> flattened
    assert "2mM l-Glutamine" in real_sections[1].text                    # <sc> flattened


def test_real_article_results_and_conclusions(real_sections):
    results = real_sections[2].text.split("\n\n")
    assert len(results) == 5  # title, 1 paragraph, title, 2 paragraphs
    assert results[0] == "3.1. Generation and Characterization of hiPSC-Derived Neurons"
    assert real_sections[3].text.startswith("The LRRK2 gene is clearly associated")
    assert real_sections[4].text.startswith("In conclusion, our study")  # "Conclusions" maps to discussion


def test_real_article_text_has_no_markup_or_figures(real_sections):
    for s in real_sections:
        assert "<" not in s.text and ">" not in s.text
        assert s.text == s.text.strip() and "  " not in s.text


# ------------------------------------------------------------------ section naming


@pytest.mark.parametrize("title, sec_type, expected", [
    ("Introduction", None, "introduction"),
    ("1. INTRODUCTION", None, "introduction"),
    ("Background", None, "introduction"),
    (None, "intro", "introduction"),
    ("Methods", None, "methods"),
    ("Materials and Methods", None, "methods"),
    ("2. Experimental Procedures", None, "methods"),
    (None, "methods", "methods"),
    (None, "materials|methods", "methods"),
    ("Results", None, "results"),
    ("Findings", None, "results"),
    ("Results and Discussion", None, "results"),
    (None, "results", "results"),
    ("Discussion", None, "discussion"),
    ("Conclusions", None, "discussion"),
    ("Conclusion", None, "discussion"),
    (None, "conclusions", "discussion"),
    ("Supplementary Materials", None, "other"),
    ("Supplemental Methods", None, "other"),
    (None, "supplementary-material", "other"),
    ("Acknowledgments", None, "other"),
    ("Limitations", None, "other"),
    ("Case report", None, "other"),
    (None, None, "other"),
    ("", None, "other"),
    ("Introduction", "results", "results"),       # sec-type is consulted before the title
    ("Results", "supplementary-material", "other"),
    ("Methods", "unknown-type", "methods"),       # unknown sec-type falls back to the title
])
def test_section_names(title, sec_type, expected):
    out = sections_of(sec(title, "Body.", sec_type))
    assert [s.name for s in out] == [expected]


def test_repeated_names_stay_separate_sections():
    out = sections_of(sec("Discussion", "a") + sec("Conclusions", "b") + sec("Discussion", "c"))
    assert [(s.name, s.text) for s in out] == [("discussion", "a"), ("discussion", "b"), ("discussion", "c")]


# ------------------------------------------------------------------ body structure


def test_no_body_or_empty_body_gives_no_sections():
    assert parse_jats_sections(article_el(jats_article(body=None))) == []
    assert sections_of("") == []
    assert sections_of("   ") == []


def test_loose_body_paragraphs_become_an_other_section():
    out = sections_of("<p>First.</p><p>Second <i>one</i>.</p>")
    assert out == [Section(name="other", text="First.\n\nSecond one.")]


def test_loose_paragraphs_are_grouped_around_real_sections():
    out = sections_of("<p>before</p>" + sec("Results", "mid") + "<p>after 1</p><p>after 2</p>")
    assert [(s.name, s.text) for s in out] == [("other", "before"), ("results", "mid"), ("other", "after 1\n\nafter 2")]


def test_empty_sections_and_paragraphs_are_dropped():
    out = sections_of("<sec><title>Results</title></sec><sec><title>Methods</title><p>  </p><p/></sec>" + sec("Intro", "kept"))
    assert [(s.name, s.text) for s in out] == [("introduction", "kept")]


def test_figures_tables_formulas_graphics_and_supplements_are_skipped():
    inner = (
        '<fig id="f1"><label>Figure 1</label><caption><p>FIGCAPTION</p></caption><graphic xlink:href="a.jpg"/></fig>'
        '<table-wrap><label>Table 1</label><caption><p>TABLECAPTION</p></caption><table><tr><td>CELL</td></tr></table></table-wrap>'
        "<disp-formula><mml>FORMULA</mml></disp-formula>"
        '<graphic xlink:href="b.jpg"/>'
        "<supplementary-material><p>SUPPL</p></supplementary-material>"
        "<media><p>MEDIA</p></media>"
        "<fig-group><fig><caption><p>GROUPCAP</p></caption></fig></fig-group>"
        "<table-wrap-group><table-wrap><caption><p>TWG</p></caption></table-wrap></table-wrap-group>"
    )
    out = sections_of(sec("Results", "Visible text.", inner=inner))
    assert [s.text for s in out] == ["Visible text."]


def test_figure_inside_a_paragraph_is_cut_out_but_surrounding_text_stays():
    p = ('<p>Before <fig><caption><p>FIGCAP</p></caption></fig> middle <disp-formula>E=mc2</disp-formula> after '
         '<alternatives><graphic/></alternatives>end.</p>')
    out = sections_of(f"<sec><title>Results</title>{p}</sec>")
    assert out[0].text == "Before middle after end."


def test_labels_and_section_metadata_are_not_content():
    out = sections_of("<sec><label>1</label><title>Methods</title><sec-meta>META</sec-meta><object-id>OID</object-id>"
                      "<p>Text.</p></sec>")
    assert out == [Section(name="methods", text="Text.")]


def test_deeply_nested_subsections_are_folded_with_titles_in_order():
    inner = "<sec><title>A</title><p>pa</p><sec><title>B</title><p>pb</p></sec><p>pa2</p></sec><sec><title>C</title><p>pc</p></sec>"
    out = sections_of(f"<sec><title>Methods</title><p>intro</p>{inner}</sec>")
    assert out[0].text.split("\n\n") == ["intro", "A", "pa", "B", "pb", "pa2", "C", "pc"]


def test_nested_subsection_without_title_contributes_only_its_text():
    out = sections_of("<sec><title>Results</title><sec><p>only text</p></sec></sec>")
    assert out[0].text == "only text"


def test_inline_markup_in_body_is_flattened_and_whitespace_collapsed():
    out = sections_of(sec("Results", "H<sub>2</sub>O is <italic>very</italic>\n   <bold>wet</bold> [<xref>1</xref>]."))
    assert out[0].text == "H2O is very wet [1]."


def test_sections_nested_in_other_elements_are_not_double_counted():
    out = sections_of(sec("Results", "x", inner="<boxed-text><p>boxed</p></boxed-text>"))
    assert out[0].text == "x\n\nboxed"
