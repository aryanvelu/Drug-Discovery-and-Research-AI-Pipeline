"""ClinVar stars, limited review and quoting (contract 15.1, 15.8).

The star table below is written out by hand from ClinVar's review-status page as the contract summarises
it, not imported from the code, so a wrong entry in the code's table fails here.
"""
from __future__ import annotations

import json
import re

import pytest

from bioagents.variants import (
    REVIEW_STATUS_STARS,
    UnknownReviewStatus,
    clinvar_lookup,
    clinvar_records,
    is_limited_review,
    stars_for,
)
from bioagents.variants.models import banned_words

from . import payloads as p
from .conftest import EUTILS, CONTACT

EXPECTED_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, single submitter": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no assertion provided": 0,
    "no classification for the single variant": 0,
    "no interpretation for the single variant": 0,
    "no classifications from unflagged records": 0,
}


@pytest.mark.parametrize("review_status, stars", sorted(EXPECTED_STARS.items()))
def test_every_review_status_maps_to_its_stars(review_status, stars):
    assert stars_for(review_status) == stars


def test_the_table_holds_nothing_beyond_the_known_strings():
    assert REVIEW_STATUS_STARS == EXPECTED_STARS


@pytest.mark.parametrize(
    "variant_text, stars",
    [
        ("Criteria provided, multiple submitters, no conflicts", 2),
        ("  reviewed   by expert panel ", 3),
        ("PRACTICE GUIDELINE", 4),
    ],
)
def test_case_and_whitespace_do_not_change_the_stars(variant_text, stars):
    assert stars_for(variant_text) == stars


@pytest.mark.parametrize(
    "unknown",
    [
        "",
        "criteria provided",
        "criteria provided, multiple submitters",
        "reviewed by expert panels",
        "practice guidelines",
        "4 stars",
        "expert panel",
        "criteria provided, multiple submitters, no conflicts; extra",
    ],
)
def test_an_unknown_review_status_raises_and_never_guesses(unknown):
    with pytest.raises(UnknownReviewStatus):
        stars_for(unknown)


def test_unknown_review_status_is_a_value_error_so_tools_report_an_error():
    assert issubclass(UnknownReviewStatus, ValueError)


# =========================================================================== lookup


def test_v717i_record_is_quoted_with_stars_and_release(env):
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR)
    records, release, skipped = clinvar_lookup(env.http, p.agreed_variant())
    assert skipped == 0
    (record,) = records
    assert record.variation_id == "18088"
    assert record.classification == "Pathogenic"
    assert record.review_status == "criteria provided, multiple submitters, no conflicts"
    assert record.stars == 2
    assert record.conflicting is False
    assert not is_limited_review(record)
    assert record.last_evaluated == "2025-11-28"
    assert record.submitter_count == 3
    assert p.CLINVAR_BUILD in release and p.CLINVAR_BUILD in record.release


def test_eutils_requests_identify_the_tool_and_contact(env):
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR)
    clinvar_records(env.http, p.agreed_variant())
    eutils = env.api.on(EUTILS)
    assert {r.url.path.rsplit("/", 1)[-1] for r in eutils} == {"einfo.fcgi", "esummary.fcgi"}
    for request in eutils:
        assert request.url.params.get("tool")
        assert request.url.params.get("email") == CONTACT
        assert request.url.params.get("db") == "clinvar"


def test_release_is_read_uncached_on_every_lookup(env):
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR)
    clinvar_records(env.http, p.agreed_variant())
    env.api.einfo = p.einfo(build="Build999999-0000.1")
    records = clinvar_records(env.http, p.agreed_variant())
    assert "Build999999" in records[0].release


@pytest.mark.parametrize(
    "review_status, stars, conflicting",
    [
        ("criteria provided, single submitter", 1, False),
        ("no assertion criteria provided", 0, False),
        ("criteria provided, conflicting classifications", 1, True),
    ],
)
def test_zero_and_one_star_records_are_limited_review(env, review_status, stars, conflicting):
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, review_status=review_status)
    (record,) = clinvar_records(env.http, p.agreed_variant())
    assert record.stars == stars
    assert is_limited_review(record)
    assert record.conflicting is conflicting


def test_unknown_review_status_in_a_record_raises(env):
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, review_status="criteria provided, sort of")
    with pytest.raises(UnknownReviewStatus):
        clinvar_records(env.http, p.agreed_variant())


def test_searched_records_must_name_this_allele(env):
    """With no ClinVar id from ClinGen, an esearch hit for another allele is dropped, never reported."""
    variant = p.agreed_variant(clinvar_variation_ids=[], clingen_ca_id=None)
    env.api.esearch[p.V717I_C] = ["18088", "99999"]
    env.api.esummary["18088"] = p.clinvar_doc("18088", clingen_ca=None)
    env.api.esummary["99999"] = p.clinvar_doc("99999", title="NM_000484.4(APP):c.2150T>C (p.Val717Ala)",
                                              clingen_ca=None)
    records, _release, skipped = clinvar_lookup(env.http, variant)
    assert [r.variation_id for r in records] == ["18088"]
    assert skipped == 1


def test_a_record_with_no_germline_classification_is_skipped_not_invented(env):
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, classification=None)
    records, _release, skipped = clinvar_lookup(env.http, p.agreed_variant())
    assert records == [] and skipped == 1


# =========================================================================== tool output


def test_tool_quotes_the_classification_with_stars_and_release(env):
    env.api.seed_v717i()
    result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok"
    (record,) = out["records"]
    assert record["stars"] == 2
    assert record["review_label"] is None
    statement = record["statement"]
    # Contract 17.8 item 3: one shared ClinVar sentence (evidence.clinvar_record_statement).
    assert statement.startswith('ClinVar classification: "Pathogenic"; ')
    assert '"Pathogenic"' in statement and statement.count('"') == 4  # label and review status, each one quote
    assert "(2 stars)" in statement
    assert "not a classification made by this agent" in statement
    assert "limited review" not in statement.lower()
    assert p.CLINVAR_BUILD in out["provenance"]["release"]
    assert out["evidence_tier"] == "database"


@pytest.mark.parametrize(
    "review_status", ["criteria provided, single submitter", "no assertion criteria provided",
                      "criteria provided, conflicting classifications"],
)
def test_tool_labels_low_star_records_limited_review_never_established(env, review_status):
    env.api.seed_v717i()
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, review_status=review_status)
    _result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    (record,) = out["records"]
    assert record["review_label"] == "limited review"
    assert "Limited review (0-1 stars): not a settled classification." in record["statement"]
    text = json.dumps(out).lower()
    for word in ("established", "confirmed", "proven"):
        assert not re.search(rf"\b{word}\b", text), word


def test_tool_reports_an_unknown_review_status_as_an_error_with_no_star_count(env):
    env.api.seed_v717i()
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, review_status="criteria provided, sort of")
    result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert result.ok
    assert out["status"] == "error"
    assert "records" not in out
    assert '"stars"' not in result.content
    assert "review status" in out["message"].lower()


def test_tool_records_are_ordered_by_stars(env):
    env.api.seed_v717i()
    env.api.clingen[p.V717I_C] = p.clingen_allele(
        p.V717I_CA, p.V717I_G, hgvs_c=p.V717I_C, gene="APP", clinvar_ids=["1", "2"], rsids=[63750264],
        gnomad_ids=[p.V717I_GNOMAD_ID])
    env.api.esummary["1"] = p.clinvar_doc("1", review_status="criteria provided, single submitter")
    env.api.esummary["2"] = p.clinvar_doc("2", review_status="reviewed by expert panel")
    _result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert [r["stars"] for r in out["records"]] == [3, 1]


def test_tool_quotes_a_label_with_embedded_quotes_without_breaking_the_attribution(env):
    env.api.seed_v717i()
    env.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR, classification='Pathogenic"; benign')
    _result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert out["status"] == "ok"
    statement = out["records"][0]["statement"]
    # The embedded double quote becomes a single quote, so the label stays inside one attributed quote and the
    # word after it cannot escape into our own text (contract 17.8 item 3 wording).
    assert statement.startswith('ClinVar classification: "Pathogenic\'; benign"; ')
    assert statement.count('"') == 4
    assert banned_words(statement) == [], statement


def test_tool_not_found_is_not_evidence_either_way(env):
    env.api.seed_v717i()
    env.api.clingen[p.V717I_C] = p.clingen_allele(p.V717I_CA, p.V717I_G, hgvs_c=p.V717I_C, gene="APP",
                                                  gnomad_ids=[p.V717I_GNOMAD_ID])
    _result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert out["status"] == "not_found"
    assert "not evidence either way" in out["message"]
    assert "benign" not in json.dumps(out).lower()
