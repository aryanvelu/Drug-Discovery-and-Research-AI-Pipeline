"""search_pubmed: the configured limits (MAX_RESULTS_CAP results, MIN_PUB_YEAR onwards) are enforced in the
query and on the answer."""
from __future__ import annotations

import pytest

from bioagents.config import EARLIEST_PUB_YEAR, MAX_RESULTS_CAP, MIN_PUB_YEAR
from bioagents.llm.errors import LLMBadRequestError, LLMServerError
from bioagents.literature import search_pubmed

from .conftest import Recorder, xml_response
from .helpers import esearch_xml

SAMPLE_IDS = ["42460153", "41867223", "41478196", "41351686", "41053017",
              "41008629", "39489380", "38943188", "38701145", "37406134"]


def test_returns_the_ids_of_the_real_sample_in_order(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_esearch_pubmed.xml"))])
    assert search_pubmed(client, "LRRK2 Alzheimer") == SAMPLE_IDS


def test_request_parameters(make_client, load_fixture):
    client, rec = make_client([xml_response(load_fixture("sample_esearch_pubmed.xml"))])
    search_pubmed(client, "  LRRK2 AND Alzheimer  ", max_results=7, min_year=2022)
    assert rec.paths == ["/entrez/eutils/esearch.fcgi"]
    sent = rec.params[0]
    assert sent["db"] == "pubmed"
    assert sent["term"] == "LRRK2 AND Alzheimer"  # stripped
    assert sent["retmax"] == "7"
    assert sent["datetype"] == "pdat"
    assert sent["mindate"] == "2022"
    assert sent["maxdate"] == "3000"
    assert sent["retmode"] == "xml"
    assert sent["tool"] == "bioagents-literature"


def test_defaults_are_ten_results_from_the_default_publication_year(make_client, load_fixture):
    client, rec = make_client([xml_response(load_fixture("sample_esearch_pubmed.xml"))])
    search_pubmed(client, "tau")
    assert rec.params[0]["retmax"] == "10"
    assert rec.params[0]["mindate"] == str(MIN_PUB_YEAR)


def test_result_is_capped_at_max_results_even_if_the_server_sends_more(make_client, load_fixture):
    client, _ = make_client([xml_response(load_fixture("sample_esearch_pubmed.xml"))])
    assert search_pubmed(client, "tau", max_results=3) == SAMPLE_IDS[:3]


def test_result_never_exceeds_ten_even_if_the_server_ignores_retmax(make_client):
    many = [str(30000000 + i) for i in range(500)]
    client, _ = make_client([xml_response(esearch_xml(many))])
    assert search_pubmed(client, "tau") == many[:10]


def test_huge_id_list_is_handled_quickly(make_client):
    many = [str(10000000 + i) for i in range(200_000)]
    client, _ = make_client([xml_response(esearch_xml(many))])
    assert len(search_pubmed(client, "tau", max_results=5)) == 5


def test_the_cap_is_the_largest_accepted_max_results(make_client):
    client, rec = make_client([xml_response(esearch_xml(["1"]))])
    assert search_pubmed(client, "tau", max_results=MAX_RESULTS_CAP) == ["1"]
    assert rec.params[0]["retmax"] == str(MAX_RESULTS_CAP)

    client, rec = make_client([])
    with pytest.raises(ValueError):
        search_pubmed(client, "tau", max_results=MAX_RESULTS_CAP + 1)
    assert rec.requests == []


@pytest.mark.parametrize("bad", [0, -1, MAX_RESULTS_CAP + 1, 10**9, "5", 5.0, 2.5, True, False, None])
def test_bad_max_results_is_rejected_without_a_request(make_client, bad):
    client, rec = make_client([])
    with pytest.raises(ValueError):
        search_pubmed(client, "tau", max_results=bad)
    assert rec.requests == []


@pytest.mark.parametrize("ok", [1, 5, 10, 11, 100, MAX_RESULTS_CAP])
def test_boundary_max_results_accepted(make_client, ok):
    client, rec = make_client([xml_response(esearch_xml(["1"]))])
    assert search_pubmed(client, "tau", max_results=ok) == ["1"]
    assert rec.params[0]["retmax"] == str(ok)


@pytest.mark.parametrize("bad", [EARLIEST_PUB_YEAR - 1, 0, -2020, 3001, "2020", 2020.0, True, None])
def test_bad_min_year_is_rejected_without_a_request(make_client, bad):
    client, rec = make_client([])
    with pytest.raises(ValueError):
        search_pubmed(client, "tau", min_year=bad)
    assert rec.requests == []


@pytest.mark.parametrize("ok", [EARLIEST_PUB_YEAR, 1999, 2019, MIN_PUB_YEAR, 2025, 3000])
def test_boundary_min_year_accepted(make_client, ok):
    client, rec = make_client([xml_response(esearch_xml([]))])
    assert search_pubmed(client, "tau", min_year=ok) == []
    assert rec.params[0]["mindate"] == str(ok)


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 123, ["tau"], b"tau", "x" * 1001])
def test_bad_query_is_rejected_without_a_request(make_client, bad):
    client, rec = make_client([])
    with pytest.raises(ValueError):
        search_pubmed(client, bad)  # type: ignore[arg-type]
    assert rec.requests == []


def test_query_of_exactly_the_limit_is_accepted(make_client):
    client, rec = make_client([xml_response(esearch_xml([]))])
    search_pubmed(client, "x" * 1000)
    assert len(rec.params[0]["term"]) == 1000


def test_query_with_url_special_characters_is_passed_intact(make_client):
    client, rec = make_client([xml_response(esearch_xml([]))])
    q = 'tau[Title] AND "a&b=c" #1 α-synuclein'
    search_pubmed(client, q)
    assert rec.params[0]["term"] == q
    assert "db" in rec.params[0] and rec.params[0]["db"] == "pubmed"


def test_empty_result_is_not_an_error(make_client):
    xml = ('<eSearchResult><Count>0</Count><RetMax>0</RetMax><RetStart>0</RetStart><IdList/>'
           '<WarningList><OutputMessage>No items found.</OutputMessage></WarningList></eSearchResult>')
    client, _ = make_client([xml_response(xml)])
    assert search_pubmed(client, "zzzzqqqq") == []


def test_missing_idlist_gives_empty_result(make_client):
    client, _ = make_client([xml_response("<eSearchResult><Count>0</Count></eSearchResult>")])
    assert search_pubmed(client, "tau") == []


def test_non_numeric_ids_are_dropped(make_client):
    xml = esearch_xml(["123", "abc", "", "12 3", "-5", "1.5", "99999999999", " 456 ", "789"])
    client, _ = make_client([xml_response(xml)])
    # " 456 " is trimmed, 11-digit and non-digit ids are not PMIDs
    assert search_pubmed(client, "tau") == ["123", "456", "789"]


@pytest.mark.parametrize("body", [b"", b"   ", b"not xml at all", b"<eSearchResult><IdList>", b"\x00\x01\x02",
                                  b"<a><b></a></b>"])
def test_malformed_xml_raises_value_error(make_client, body):
    client, _ = make_client([xml_response(body)])
    with pytest.raises(ValueError, match="malformed"):
        search_pubmed(client, "tau")


def test_error_element_with_status_200_raises_value_error(make_client):
    xml = "<eSearchResult><ERROR>Invalid db name specified: pubmedd</ERROR></eSearchResult>"
    client, _ = make_client([xml_response(xml)])
    with pytest.raises(ValueError, match="Invalid db name"):
        search_pubmed(client, "tau")


def test_error_element_message_is_bounded(make_client):
    xml = f"<eSearchResult><ERROR>{'x' * 100_000}</ERROR></eSearchResult>"
    client, _ = make_client([xml_response(xml)])
    with pytest.raises(ValueError) as info:
        search_pubmed(client, "tau")
    assert len(str(info.value)) < 400


def test_unexpected_elements_are_ignored(make_client):
    xml = ("<eSearchResult><Weird a='1'><Id>999</Id></Weird><IdList><Foo/><Id>111</Id><Id>222</Id></IdList>"
           "<Extra/></eSearchResult>")
    client, _ = make_client([xml_response(xml)])
    assert search_pubmed(client, "tau") == ["111", "222"]


def test_http_failures_propagate_as_typed_errors(make_client):
    client, _ = make_client(Recorder(default=xml_response("bad", status=400)))
    with pytest.raises(LLMBadRequestError):
        search_pubmed(client, "tau")
    client, rec = make_client(Recorder(default=xml_response("down", status=503)))
    with pytest.raises(LLMServerError):
        search_pubmed(client, "tau")
    assert len(rec.requests) == 4


def test_search_with_api_key_never_mentions_it_in_a_validation_error(make_client):
    from .conftest import FAKE_API_KEY

    client, _ = make_client([], api_key=FAKE_API_KEY)
    with pytest.raises(ValueError) as info:
        search_pubmed(client, "")
    assert FAKE_API_KEY not in str(info.value)
