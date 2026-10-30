"""Shared XML helpers, the plain data models and the package's public surface."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date

import pytest
from pydantic import ValidationError

import bioagents.literature as literature
from bioagents.literature import Article, Author, OAInfo, Section
from bioagents.literature.ncbi import local_name, xml_text


def el(xml: str) -> ET.Element:
    return ET.fromstring(xml)


# ------------------------------------------------------------------ helpers

@pytest.mark.parametrize("tag, expected", [
    ("{http://www.niso.org/schemas/ali/1.0/}license_ref", "license_ref"),
    ("plain", "plain"),
    ("{ns}a", "a"),
    ("", ""),
])
def test_local_name(tag, expected):
    assert local_name(tag) == expected


def test_xml_text_flattens_inline_markup():
    assert xml_text(el("<p>a <i>b</i> c<sub>1</sub><sup>2</sup>d</p>")) == "a b c12d"


def test_xml_text_collapses_whitespace():
    assert xml_text(el("<p>  a \n\t b   <b> c </b>  </p>")) == "a b c"


def test_xml_text_of_empty_element_is_empty_string():
    assert xml_text(el("<p/>")) == ""
    assert xml_text(el("<p>   </p>")) == ""


def test_xml_text_skips_listed_children_but_keeps_their_tail():
    node = el("<p>one <fig>GONE<x>GONE</x></fig>two <label>L</label>three</p>")
    assert xml_text(node, frozenset({"fig", "label"})) == "one two three"


def test_xml_text_skip_matches_namespaced_tags_by_local_name():
    node = el('<p xmlns:n="urn:x">keep <n:fig>drop</n:fig>this</p>')
    assert xml_text(node, frozenset({"fig"})) == "keep this"


def test_xml_text_skips_nested_matches_wherever_they_sit():
    node = el("<p>a <i>b <fig>drop</fig> c</i> d</p>")
    assert xml_text(node, frozenset({"fig"})) == "a b c d"


def test_xml_text_does_not_skip_the_root_itself():
    assert xml_text(el("<fig>text</fig>"), frozenset({"fig"})) == "text"


# ------------------------------------------------------------------ models

def test_author_defaults_given_to_empty():
    assert Author(family="Smith").given == ""


def test_article_requires_title_and_year():
    with pytest.raises(ValidationError):
        Article(pub_year=2024)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Article(title="T")  # type: ignore[call-arg]


def test_article_defaults_are_conservative():
    a = Article(title="T", pub_year=2024)
    assert a.pmid is None and a.pmcid is None and a.doi is None and a.journal is None and a.url is None
    assert a.authors == [] and a.abstract_sections == []
    assert a.pub_date is None and a.license is None and a.has_full_text is False


def test_article_defaults_are_not_shared_between_instances():
    a, b = Article(title="A", pub_year=2024), Article(title="B", pub_year=2024)
    a.authors.append(Author(family="X"))
    assert b.authors == []


def test_article_accepts_a_date_and_sections():
    a = Article(title="T", pub_year=2024, pub_date=date(2024, 1, 2), abstract_sections=[Section(name="abstract", text="t")])
    assert a.pub_date == date(2024, 1, 2) and a.abstract_sections[0].name == "abstract"


def test_oainfo_requires_both_flags():
    with pytest.raises(ValidationError):
        OAInfo(pmcid="PMC1")  # type: ignore[call-arg]
    info = OAInfo(pmcid="PMC1", reuse_allowed=False, commercial_use_allowed=False)
    assert info.license is None and info.license_url is None


# ------------------------------------------------------------------ public surface

def test_public_names_are_exported():
    expected = {"Article", "Author", "NCBIClient", "OAInfo", "Section", "fetch_articles", "fetch_pmc_fulltext",
                "fetch_pmc_sections", "pmc_open_access_info", "search_pubmed"}
    assert expected <= set(literature.__all__)
    for name in expected:
        assert hasattr(literature, name)


def test_importing_the_package_does_not_need_credentials_or_network():
    # no email/key is read at import; constructing a client is the only place the email is demanded
    with pytest.raises(ValueError):
        literature.NCBIClient("")
