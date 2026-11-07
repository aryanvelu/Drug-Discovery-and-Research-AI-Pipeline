"""Adversarial tests for `bioagents.critic.retraction` (contract 19.2).

The guarantee under attack: `none_found` only when BOTH Crossref and Europe PMC answered, both returned
the exact record, and neither lists a notice. Every failure path must give `unknown`. MockTransport only.
"""
from __future__ import annotations

from urllib.parse import unquote

import httpx
import pytest

from bioagents.config import Settings
from bioagents.critic import retraction as rt
from bioagents.critic.retraction import (
    CITE_CROSSREF,
    CITE_CROSSREF_RW,
    CITE_EUROPEPMC,
    CROSSREF_HOST,
    EUROPEPMC_HOST,
    RetractionChecker,
    check_retraction,
    normalise_doi,
    normalise_pmid,
)
from tests.critic.helpers import (
    DOI,
    MAILTO,
    PMID,
    Router,
    clean_router,
    crossref_body,
    crossref_entry,
    epmc_body,
    epmc_comment,
    epmc_record,
    json_response,
    make_checker,
)


def status_of(router: Router, **kw) -> rt.RetractionResult:
    return make_checker(router).check(**({"doi": DOI} | kw))


# ------------------------------------------------------------------------- the happy none_found


def test_none_found_needs_both_sources_holding_the_exact_record():
    router = clean_router()
    result = status_of(router)
    assert result.status == "none_found"
    assert result.crossref.found_record and result.europepmc.found_record
    assert result.notices == []
    assert result.cite_as == [CITE_CROSSREF, CITE_EUROPEPMC]
    assert result.evidence_tier == "database"
    assert len(router.to(CROSSREF_HOST)) == 1 and len(router.to(EUROPEPMC_HOST)) == 1


def test_crossref_with_no_updated_by_field_at_all_is_still_none_found():
    router = Router(crossref_body(DOI), epmc_body(epmc_record()))
    assert status_of(router).status == "none_found"


def test_non_validity_update_types_are_not_notices():
    router = Router(crossref_body(DOI, updated_by=[crossref_entry("addendum"), crossref_entry("new_version")]),
                    epmc_body(epmc_record(comments=[epmc_comment("Comment in")])))
    result = status_of(router)
    assert result.status == "none_found"
    assert result.notices == []


# ------------------------------------------------------------------------- every failure is unknown


def _status_404(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404, content=b"Resource not found.")


def _status_500(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, content=b"oops")


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def _connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def _html(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=b"<html>maintenance</html>")


FAILURES = {
    "http_404": _status_404,
    "http_500": _status_500,
    "timeout": _timeout,
    "connect_error": _connect_error,
    "malformed_json": _html,
    "json_array": lambda r: json_response([1, 2, 3]),
    "json_null": lambda r: json_response(None),
}


@pytest.mark.parametrize("failure", sorted(FAILURES))
def test_crossref_failure_with_clean_europepmc_is_unknown(failure):
    router = Router(FAILURES[failure], epmc_body(epmc_record()))
    result = status_of(router)
    assert result.status == "unknown", result.message
    assert result.crossref.answered is False
    assert result.crossref.error
    assert "none_found" not in result.message


@pytest.mark.parametrize("failure", sorted(FAILURES))
def test_europepmc_failure_with_clean_crossref_is_unknown(failure):
    router = Router(crossref_body(DOI, updated_by=[]), FAILURES[failure])
    result = status_of(router)
    assert result.status == "unknown", result.message
    assert result.europepmc.answered is False


def test_both_sources_down_is_unknown():
    router = Router(_status_500, _timeout)
    assert status_of(router).status == "unknown"


@pytest.mark.parametrize(
    "body",
    [
        {"status": "error", "message": {"DOI": DOI}},
        {"status": "ok"},
        {"status": "ok", "message": "not a work"},
        {"status": "ok", "message": {"DOI": DOI, "updated-by": "retraction"}},
        {"status": "ok", "message": {}},
    ],
    ids=["status_error", "no_message", "message_str", "updated_by_not_list", "no_doi"],
)
def test_malformed_crossref_bodies_are_unknown(body):
    router = Router(body, epmc_body(epmc_record()))
    assert status_of(router).status == "unknown"


def test_crossref_body_for_a_different_doi_is_unknown():
    router = Router(crossref_body("10.1177/0000000000000000", updated_by=[]), epmc_body(epmc_record()))
    result = status_of(router)
    assert result.status == "unknown"
    assert "different DOI" in result.crossref.detail


def test_europepmc_hitcount_zero_is_unknown():
    router = Router(crossref_body(DOI, updated_by=[]), epmc_body(hit_count=0))
    result = status_of(router)
    assert result.status == "unknown"
    assert result.europepmc.answered is True and result.europepmc.found_record is False


def test_europepmc_hits_without_an_exact_doi_match_are_unknown():
    router = Router(
        crossref_body(DOI, updated_by=[]),
        epmc_body(epmc_record("10.1177/17588359199999999"), epmc_record(None, "123"), hit_count=7),
    )
    result = status_of(router)
    assert result.status == "unknown"
    assert "none carries exactly this identifier" in result.europepmc.detail


@pytest.mark.parametrize(
    "body",
    [
        {"hitCount": "1", "resultList": {"result": []}},
        {"hitCount": True, "resultList": {"result": []}},
        {"hitCount": 1},
        {"hitCount": 1, "resultList": {"result": {"doi": DOI}}},
        [],
    ],
    ids=["hitcount_str", "hitcount_bool", "no_resultlist", "result_not_list", "array"],
)
def test_malformed_europepmc_bodies_are_unknown(body):
    router = Router(crossref_body(DOI, updated_by=[]), body)
    assert status_of(router).status == "unknown"


def test_server_errors_are_retried_with_exponential_backoff_then_unknown():
    sleeps: list[float] = []
    router = Router(_status_500, epmc_body(epmc_record()))
    result = make_checker(router, sleeps=sleeps).check(doi=DOI)
    assert result.status == "unknown"
    assert len(router.to(CROSSREF_HOST)) == 4  # RetryPolicy default: 4 attempts in total
    assert sleeps == pytest.approx([1.0, 2.0, 4.0])  # rng 0.5 removes the jitter


def test_a_429_then_success_is_retried_and_answers():
    sleeps: list[float] = []
    answers = iter([httpx.Response(429, headers={"retry-after": "3"}), json_response(crossref_body(DOI, updated_by=[]))])
    router = Router(lambda r: next(answers), epmc_body(epmc_record()))
    result = make_checker(router, sleeps=sleeps).check(doi=DOI)
    assert result.status == "none_found"
    assert sleeps == pytest.approx([3.0])  # Retry-After honoured over the 1 s base delay


def test_a_timeout_is_retried_then_unknown():
    sleeps: list[float] = []
    router = Router(crossref_body(DOI, updated_by=[]), _timeout)
    result = make_checker(router, sleeps=sleeps).check(doi=DOI)
    assert result.status == "unknown"
    assert result.europepmc.error == "LLMTimeoutError"
    assert sleeps == pytest.approx([1.0, 2.0, 4.0])


# ------------------------------------------------------------------------- notices and severity


@pytest.mark.parametrize("kind", ["retraction", "partial_retraction", "withdrawal", "removal"])
def test_retraction_like_crossref_types_count_as_retracted(kind):
    router = Router(crossref_body(DOI, updated_by=[crossref_entry(kind)]), epmc_body(epmc_record()))
    result = status_of(router)
    assert result.status == "retracted"
    assert result.notices[0].raw_type == kind  # the raw type stays visible


@pytest.mark.parametrize(
    "kind, expected",
    [("expression_of_concern", "expression_of_concern"), ("correction", "corrected"),
     ("erratum", "corrected"), ("corrigendum", "corrected")],
)
def test_other_crossref_notice_types(kind, expected):
    router = Router(crossref_body(DOI, updated_by=[crossref_entry(kind)]), epmc_body(epmc_record()))
    assert status_of(router).status == expected


def test_a_crossref_notice_suffices_even_when_europepmc_is_down():
    router = Router(crossref_body(DOI, updated_by=[crossref_entry("retraction")]), _status_500)
    result = status_of(router)
    assert result.status == "retracted"
    assert result.europepmc.answered is False


def test_a_europepmc_notice_suffices_even_when_crossref_is_down():
    router = Router(_status_404, epmc_body(epmc_record(pub_types=["Retracted Publication", "Journal Article"])))
    result = status_of(router)
    assert result.status == "retracted"
    assert result.cite_as == [CITE_EUROPEPMC]


@pytest.mark.parametrize(
    "comment, expected",
    [("Retraction in", "retracted"), ("Partial retraction in", "retracted"),
     ("Expression of concern in", "expression_of_concern"), ("Erratum in", "corrected")],
)
def test_europepmc_comment_corrections(comment, expected):
    router = Router(crossref_body(DOI, updated_by=[]), epmc_body(epmc_record(comments=[epmc_comment(comment)])))
    result = status_of(router)
    assert result.status == expected
    assert result.notices[0].notice_doi == "10.1177/17588359211061903"


def test_a_single_comment_correction_object_not_in_a_list_is_read():
    record = epmc_record()
    record["commentCorrectionList"] = {"commentCorrection": epmc_comment("Retraction in")}
    record["pubTypeList"] = {"pubType": "Journal Article"}
    router = Router(crossref_body(DOI, updated_by=[]), epmc_body(record))
    assert status_of(router).status == "retracted"


@pytest.mark.parametrize(
    "crossref_kinds, epmc_comments, expected",
    [
        (["correction", "expression_of_concern"], [], "expression_of_concern"),
        (["correction"], ["Retraction in"], "retracted"),
        (["expression_of_concern"], ["Erratum in"], "expression_of_concern"),
        (["correction", "retraction", "expression_of_concern"], [], "retracted"),
        ([], ["Erratum in", "Expression of concern in"], "expression_of_concern"),
    ],
)
def test_severity_precedence(crossref_kinds, epmc_comments, expected):
    router = Router(
        crossref_body(DOI, updated_by=[crossref_entry(k) for k in crossref_kinds]),
        epmc_body(epmc_record(comments=[epmc_comment(c) for c in epmc_comments])),
    )
    assert status_of(router).status == expected


def test_cite_as_retraction_watch_only_when_source_is_retraction_watch():
    rw = status_of(Router(crossref_body(DOI, updated_by=[crossref_entry("retraction", "retraction-watch")]),
                          epmc_body(epmc_record())))
    assert rw.cite_as == [CITE_CROSSREF_RW]
    assert rw.notices[0].notice_id == "34999"
    pub = status_of(Router(crossref_body(DOI, updated_by=[crossref_entry("retraction", "publisher")]),
                           epmc_body(epmc_record())))
    assert pub.cite_as == [CITE_CROSSREF]
    assert CITE_CROSSREF_RW not in pub.message
    clean = status_of(clean_router())
    assert CITE_CROSSREF_RW not in clean.cite_as


def test_update_to_on_the_queried_doi_is_a_note_not_a_status():
    """The queried DOI is itself a notice (Crossref `update-to`): reported, not taken as the paper's status."""
    router = Router(crossref_body(DOI, updated_by=[], update_to=[crossref_entry("retraction", doi="10.1000/target")]),
                    epmc_body(epmc_record()))
    result = status_of(router)
    assert result.status == "none_found"
    assert any("update notice" in note and "10.1000/target" in note for note in result.notes)


# ------------------------------------------------------------------------- PMID lookups


def test_pmid_only_takes_the_doi_from_europepmc_and_asks_crossref_for_it():
    router = clean_router()
    result = make_checker(router).check(pmid=PMID)
    assert result.status == "none_found"
    assert result.doi == DOI and result.pmid == PMID
    (epmc_request,) = router.to(EUROPEPMC_HOST)
    assert epmc_request.url.params["query"] == f"EXT_ID:{PMID} AND SRC:MED"
    (crossref_request,) = router.to(CROSSREF_HOST)
    assert unquote(crossref_request.url.path) == f"/v1/works/{DOI}"
    assert any(f"DOI {DOI} taken from the Europe PMC record" in n for n in result.notes)


def test_pmid_only_with_no_doi_in_europepmc_is_unknown_and_crossref_is_not_called():
    router = Router(crossref_body(DOI, updated_by=[]), epmc_body(epmc_record(doi=None)))
    result = make_checker(router).check(pmid=PMID)
    assert result.status == "unknown"
    assert result.crossref.error == "NoDOI"
    assert router.to(CROSSREF_HOST) == []


def test_pmid_only_where_europepmc_returns_another_pmid_is_unknown():
    router = Router(crossref_body(DOI, updated_by=[]), epmc_body(epmc_record(pmid="99999999")))
    assert make_checker(router).check(pmid=PMID).status == "unknown"


def test_doi_and_pmid_naming_different_records_forces_unknown():
    router = clean_router()  # Europe PMC's record for the DOI carries PMID 31579114
    result = make_checker(router).check(doi=DOI, pmid="12345678")
    assert result.status == "unknown"
    assert any("differs" in n for n in result.notes)
    assert "identifier mismatch" in result.europepmc.detail


def test_a_mismatch_discards_europepmc_notices_too():
    router = Router(crossref_body(DOI, updated_by=[]),
                    epmc_body(epmc_record(pub_types=["Retracted Publication"])))
    result = make_checker(router).check(doi=DOI, pmid="12345678")
    assert result.status == "unknown"
    assert result.notices == []


def test_pmid_normalisation():
    assert normalise_pmid("PMID: 31579114") == "31579114"
    assert normalise_pmid("pmid31579114") == "31579114"
    assert normalise_pmid(31579114) == "31579114"
    for bad in (None, "", "0", 0, "n/a", "unavailable", "abc", "0123", "1234567890", True, "-1"):
        assert normalise_pmid(bad) is None, bad


# ------------------------------------------------------------------------- DOI normalisation


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("10.1177/1758835919874651", DOI),
        ("  10.1177/1758835919874651  ", DOI),
        ("https://doi.org/10.1177/1758835919874651", DOI),
        ("http://dx.doi.org/10.1177/1758835919874651", DOI),
        ("DOI:10.1177/1758835919874651", DOI),
        ("doi: 10.1177/1758835919874651", DOI),
        ("HTTPS://DOI.ORG/10.1177/1758835919874651", DOI),
        ("10.1038/S41586-020-2308-7", "10.1038/s41586-020-2308-7"),
        ("10.1002/(SICI)1097-4636(199706)35:4<419::AID-JBM1>3.0.CO;2-K",
         "10.1002/(sici)1097-4636(199706)35:4<419::aid-jbm1>3.0.co;2-k"),
    ],
)
def test_doi_normalisation_accepts(raw, expected):
    assert normalise_doi(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [None, "", "   ", "unavailable", "Unavailable", "UNAVAILABLE", 0, "0", "n/a", "N/A", "na", "none", "null",
     "-", "not available", "unknown", True, False, 0.0, "10.1/abc", "doi", "11.1177/123", "10.1177/",
     '10.1177/abc"def', '10.1177/abc" OR "1"="1', "10.1177/abc def", "https://example.org/10.1177/x"],
)
def test_doi_normalisation_refuses(raw):
    assert normalise_doi(raw) is None


def test_a_doi_with_parentheses_is_sent_to_crossref_percent_encoded_and_round_trips():
    doi = normalise_doi("10.1002/(SICI)1097-4636(199706)35:4<419::AID-JBM1>3.0.CO;2-K")
    router = clean_router(doi=doi)
    result = make_checker(router).check(doi=doi)
    assert result.status == "none_found"
    (req,) = router.to(CROSSREF_HOST)
    assert unquote(req.url.path) == f"/v1/works/{doi}"
    assert "(" not in req.url.raw_path.decode("ascii").split("?")[0]  # encoded on the wire
    assert router.to(EUROPEPMC_HOST)[0].url.params["query"] == f'DOI:"{doi}"'


def test_a_doi_with_a_query_character_cannot_add_parameters_to_the_crossref_url():
    doi = "10.1000/abc?mailto=evil@example.org&x=1"
    assert normalise_doi(doi) == doi
    router = clean_router(doi=doi)
    make_checker(router).check(doi=doi)
    (req,) = router.to(CROSSREF_HOST)
    assert dict(req.url.params) == {"mailto": MAILTO}
    assert unquote(req.url.path) == f"/v1/works/{doi}"


def test_blank_doi_and_blank_pmid_raise_before_any_request():
    router = clean_router()
    checker = make_checker(router)
    for doi, pmid in [("unavailable", None), ("", ""), (0, "0"), ("n/a", "n/a"), (None, None)]:
        with pytest.raises(ValueError):
            checker.check(doi=doi, pmid=pmid)
    assert router.requests == []


def test_an_ignored_placeholder_doi_falls_back_to_the_pmid_with_a_note():
    router = clean_router()
    result = make_checker(router).check(doi="unavailable", pmid=PMID)
    assert result.status == "none_found"
    assert any("ignored" in n for n in result.notes)


# ------------------------------------------------------------------------- the cache


def test_a_cache_hit_makes_no_http_call():
    router = clean_router()
    checker = make_checker(router)
    first = checker.check(doi=DOI)
    count = len(router.requests)
    second = checker.check(doi="https://doi.org/" + DOI.upper())
    assert len(router.requests) == count
    assert second.status == first.status == "none_found"
    assert "served from this process's cache" in second.notes


def test_a_pmid_lookup_also_fills_the_doi_key():
    router = clean_router()
    checker = make_checker(router)
    checker.check(pmid=PMID)
    count = len(router.requests)
    assert checker.check(doi=DOI).status == "none_found"
    assert checker.check(pmid=PMID).status == "none_found"
    assert len(router.requests) == count


def test_unknown_is_never_cached():
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404) if calls["n"] == 1 else json_response(crossref_body(DOI, updated_by=[]))

    router = Router(flaky, epmc_body(epmc_record()))
    checker = make_checker(router)
    assert checker.check(doi=DOI).status == "unknown"
    second = checker.check(doi=DOI)
    assert second.status == "none_found"
    assert len(router.to(CROSSREF_HOST)) == 2
    assert "served from this process's cache" not in second.notes


def test_a_cached_result_expires_after_the_ttl():
    now = {"t": 0.0}
    router = clean_router()
    checker = make_checker(router, clock=lambda: now["t"], cache_ttl_s=100.0)
    checker.check(doi=DOI)
    now["t"] = 50.0
    checker.check(doi=DOI)
    assert len(router.to(CROSSREF_HOST)) == 1
    now["t"] = 101.0
    checker.check(doi=DOI)
    assert len(router.to(CROSSREF_HOST)) == 2


def test_a_cached_doi_result_is_not_served_for_a_conflicting_pmid():
    router = clean_router()
    checker = make_checker(router)
    checker.check(doi=DOI)
    result = checker.check(doi=DOI, pmid="12345678")
    assert result.status == "unknown"  # looked up afresh and the mismatch caught


def test_a_cached_result_with_no_pmid_is_not_served_for_a_call_that_gives_a_pmid():
    """Europe PMC's record has no PMID, so the cached answer never checked one; a later PMID is looked up."""
    router = Router(crossref_body(DOI, updated_by=[]), epmc_body(epmc_record(DOI, None)))
    checker = make_checker(router)
    first = checker.check(doi=DOI)
    assert first.pmid is None
    count = len(router.requests)
    second = checker.check(doi=DOI, pmid=PMID)
    assert len(router.requests) > count
    assert "served from this process's cache" not in second.notes
    assert second.pmid == PMID


def test_cache_ttl_must_be_positive():
    with pytest.raises(ValueError):
        make_checker(clean_router(), cache_ttl_s=0)


# ------------------------------------------------------------------------- the mailto


def test_mailto_goes_to_crossref_only_and_marks_the_polite_pool():
    router = clean_router()
    result = make_checker(router).check(doi=DOI)
    assert router.to(CROSSREF_HOST)[0].url.params.get("mailto") == MAILTO
    assert "mailto" not in router.to(EUROPEPMC_HOST)[0].url.params
    assert MAILTO not in str(router.to(EUROPEPMC_HOST)[0].url)
    assert result.polite_pool is True
    assert MAILTO not in result.model_dump_json()


def test_no_mailto_means_public_pool_and_no_mailto_parameter():
    router = clean_router()
    result = make_checker(router, mailto="  ").check(doi=DOI)
    assert "mailto" not in router.to(CROSSREF_HOST)[0].url.params
    assert result.polite_pool is False


def test_the_mailto_never_reaches_the_disk(tmp_path, monkeypatch):
    """The client built from settings has no disk cache at all; a lookup writes nothing under cwd."""
    monkeypatch.chdir(tmp_path)
    checker = RetractionChecker.from_settings(Settings(ncbi_email=MAILTO))
    assert checker._http._cache is None
    router = clean_router()
    checker._http = make_checker(router)._http  # same restricted client shape, mock transport
    checker.check(doi=DOI)
    assert list(tmp_path.rglob("*")) == []


def test_a_client_that_cannot_reach_the_critic_hosts_is_refused():
    from bioagents.genomics.cache import GenomicsHTTPClient

    with pytest.raises(ValueError):
        RetractionChecker(GenomicsHTTPClient(None), mailto=None)


def test_check_retraction_function_uses_a_shared_checker():
    router = clean_router()
    checker = make_checker(router)
    assert check_retraction(DOI, checker=checker).status == "none_found"
    assert check_retraction(DOI, checker=checker).status == "none_found"
    assert len(router.to(CROSSREF_HOST)) == 1


def test_messages_never_claim_wrongdoing_or_that_a_paper_is_sound():
    results = [
        status_of(clean_router()),
        status_of(Router(_status_500, _status_500)),
        status_of(Router(crossref_body(DOI, updated_by=[crossref_entry("retraction", "retraction-watch")]),
                         epmc_body(epmc_record()))),
    ]
    for result in results:
        lowered = result.message.lower()
        for word in ("misconduct", "fraud", "fabricat", "proves", "validated", "is sound", "is correct"):
            assert word not in lowered, (word, result.message)
