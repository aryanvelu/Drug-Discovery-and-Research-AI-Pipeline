"""Hostile or oversized input must neither hang, leak local files, nor escape as a non-ValueError crash.

These are size/sanity tests, not real XML bombs: they are small enough to run in milliseconds even on a
parser with no protections, and they assert the outcome is bounded.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from bioagents.literature import search_pubmed
from bioagents.literature.pmc import parse_jats_sections
from bioagents.literature.pubmed import parse_pubmed_xml

from .conftest import xml_response
from .helpers import esearch_xml, jats_article, pubmed_article, pubmed_set

TIME_LIMIT_S = 10.0


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        assert time.perf_counter() - start < TIME_LIMIT_S, "parsing took suspiciously long"


def test_multi_megabyte_abstract_is_parsed_in_bounded_time():
    text = "word " * 1_000_000  # 5 MB
    xml = pubmed_set(pubmed_article("1", abstract=f"<AbstractText>{text}</AbstractText>"))
    (article,) = timed(parse_pubmed_xml, xml)
    assert len(article.abstract_sections[0].text) == len(text.strip())


def test_multi_megabyte_title_and_many_authors():
    xml = pubmed_set(pubmed_article("1", title="T" * 3_000_000,
                                    authors="".join(f"<Author><LastName>A{i}</LastName></Author>" for i in range(50_000))))
    (article,) = timed(parse_pubmed_xml, xml)
    assert len(article.title) == 3_000_000 and len(article.authors) == 50_000


def test_thousands_of_articles_are_parsed_quickly():
    xml = pubmed_set(*[pubmed_article(str(1000 + i)) for i in range(5000)])
    assert len(timed(parse_pubmed_xml, xml)) == 5000


@pytest.mark.parametrize("depth", [200, 5_000])
def test_deeply_nested_inline_markup_is_handled_or_rejected_cleanly(depth):
    nested = "<i>" * depth + "core" + "</i>" * depth
    xml = pubmed_set(pubmed_article("1", abstract=f"<AbstractText>{nested}</AbstractText>"))
    try:
        (article,) = timed(parse_pubmed_xml, xml)
    except ValueError:
        return  # a clean rejection is acceptable
    except RecursionError:
        pytest.fail(f"{depth} nested inline elements blew the recursion limit (expected a result or ValueError)")
    assert article.abstract_sections[0].text == "core"  # RecursionError would fail the test


def test_extremely_deep_document_is_handled_or_rejected_cleanly():
    depth = 20_000
    xml = "<PubmedArticleSet>" + "<x>" * depth + "</x>" * depth + "</PubmedArticleSet>"
    try:
        assert timed(parse_pubmed_xml, xml) == []
    except ValueError:
        pass


@pytest.mark.parametrize("depth", [100, 3_000])
def test_deeply_nested_jats_sections_are_handled_or_rejected_cleanly(depth):
    body = "<sec><title>Results</title>" * depth + "<p>core</p>" + "</sec>" * depth
    article = ET.fromstring(jats_article(body=body)).find("article")
    try:
        sections = timed(parse_jats_sections, article)
    except RecursionError:
        pytest.fail("deeply nested <sec> elements blew the recursion limit")
    assert sections and sections[0].name == "results" and "core" in sections[0].text


def test_huge_flat_jats_body():
    body = "".join(f"<sec><title>S{i}</title><p>{'x' * 100}</p></sec>" for i in range(20_000))
    article = ET.fromstring(jats_article(body=body)).find("article")
    assert len(timed(parse_jats_sections, article)) == 20_000


def test_modest_entity_expansion_is_bounded():
    """Nested entities (the 'billion laughs' shape, scaled down to 10^4 copies) must stay small and finite."""
    dtd = '<!DOCTYPE PubmedArticleSet [<!ENTITY a "ha">'
    previous = "a"
    for name in "bcde":
        dtd += f'<!ENTITY {name} "' + f"&{previous};" * 10 + '">'
        previous = name
    dtd += "]>"
    xml = dtd + pubmed_set(pubmed_article("1", title="&e;")).split("?>", 1)[1]
    try:
        (article,) = timed(parse_pubmed_xml, xml)
    except ValueError:
        return
    assert len(article.title) <= 100_000
    assert set(article.title) == {"h", "a"}


def test_external_entity_does_not_read_local_files(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET-MARKER-9f8e7d", encoding="utf-8")
    xml = (f'<?xml version="1.0"?><!DOCTYPE PubmedArticleSet [<!ENTITY xxe SYSTEM "{secret.as_uri()}">]>'
           + pubmed_set(pubmed_article("1", title="Before &xxe; After", abstract="<AbstractText>&xxe;</AbstractText>")
                        ).split("?>", 1)[1])
    try:
        articles = parse_pubmed_xml(xml)
    except ValueError:
        return
    blob = repr(articles)
    assert "TOPSECRET-MARKER" not in blob


def test_external_entity_in_jats_does_not_read_local_files(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET-MARKER-1a2b3c", encoding="utf-8")
    xml = (f'<?xml version="1.0"?><!DOCTYPE pmc-articleset [<!ENTITY xxe SYSTEM "{secret.as_uri()}">]>'
           + jats_article(body="<sec><title>Results</title><p>&xxe;</p></sec>").split("?>", 1)[1])
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return
    assert "TOPSECRET-MARKER" not in repr(parse_jats_sections(root.find("article")))


def test_search_survives_a_huge_junk_idlist(make_client):
    ids = ["x" * 50] * 20_000 + ["1" * 40] * 20_000 + ["12345"]
    client, _ = make_client([xml_response(esearch_xml(ids))])
    assert timed(search_pubmed, client, "tau") == ["12345"]


def test_search_survives_a_deeply_nested_response(make_client):
    body = "<eSearchResult>" + "<n>" * 20_000 + "</n>" * 20_000 + "<IdList><Id>7</Id></IdList></eSearchResult>"
    client, _ = make_client([xml_response(body)])
    try:
        assert timed(search_pubmed, client, "tau") == ["7"]
    except ValueError:
        pass


def test_response_with_embedded_nul_or_control_characters_is_a_value_error(make_client):
    client, _ = make_client([xml_response(b"<eSearchResult><IdList><Id>1\x00</Id></IdList></eSearchResult>")])
    with pytest.raises(ValueError):
        search_pubmed(client, "tau")
