"""Piece 7.1, the Reactome Content Service client (contract 18.0, 18.1, 18.17 amendment 2).

What is attacked here, in the order the contract puts it:

* **absence is not failure, in both directions.** Reactome signals "no pathway for this protein" with an
  HTTP 404 carrying its own `{"code":404,"reason":"NOT_FOUND","messages":[...]}` body, and that must come
  back as `status="not_found"` with Reactome's message verbatim: a real answer. A *wrong path* answers
  Spring's `{"timestamp","status","error","path"}` 404 with no `reason`, and a 500, a timeout and a
  non-JSON 404 body must all raise. Reading one as the other is the bug class this project keeps finding,
  so both directions are tested, including the second (ancestors) request of `pathway_detail`;
* **an empty 200 array is also `not_found`**, never an error (contract 18.1);
* **`is_inferred` rows are kept, flagged and counted**, never dropped: an electronically inferred event is
  weaker evidence than a curated one, and dropping it would overstate coverage;
* **guards** (rule 4): a bad accession, an isoform accession (refused, not trimmed to the canonical
  protein - a different sequence), a non-human species, a malformed or non-human stable id, and path
  traversal, none of which may reach the transport;
* **provenance**: every row carries the Reactome release, tier `database`, the CC0 licence and
  `commercial_use_ok`, and the release is part of the cache key, so a release bump re-fetches;
* **field shapes verified live on 2026-11-05**: `displayName` arrives with trailing whitespace and must be
  stripped, and the flags are spelled `isInferred`/`isInDisease` on the mapping endpoint but
  `inferred`/`inDisease` on the ancestors endpoint, so both spellings are pinned;
* **wording**: membership only. "Reactome v98 lists ..." passes; a mechanism claim must not be
  constructible from the statement helpers.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.llm.errors import LLMBadRequestError, LLMConnectionError, LLMServerError, LLMTimeoutError
from bioagents.llm.retry import RetryPolicy
from bioagents.pathways.reactome import (
    DATABASE_TIER,
    DEFAULT_MIN_INTERVAL_S,
    DISEASE_NOTE,
    HUMAN_TAXON_ID,
    INFERRED_NOTE,
    MEMBERSHIP_NOTE,
    NOT_FOUND_NOTE,
    REACTOME_COMMERCIAL_USE_OK,
    REACTOME_HOSTS,
    REACTOME_LICENCE,
    RELEASE_NOTE,
    Pathway,
    ReactomeHTTPClient,
    check_species,
    check_stable_id,
    check_uniprot_accession,
    membership_statement,
    not_found_statement,
    pathway_detail,
    pathways_for_uniprot,
    reactome_absence_messages,
    reactome_version,
    uniprot_pathways,
)

from tests.genomics.helpers import Router, json_response, text_response
from tests.pathways.conftest import FakeTime

# Live-verified values (contract 18.0 "Verified live 2026-11-05", and the module's own header).
RELEASE = "98"
APP = "P05067"  # amyloid beta precursor protein
NO_PATHWAY_ACCESSION = "A6NFQ2"  # answered 404 NOT_FOUND live
PLATELET_ST_ID = "R-HSA-114608"
PLATELET_VERSIONED = "R-HSA-114608.5"
HEMOSTASIS_ST_ID = "R-HSA-109582"
MIDDLE_ST_ID = "R-HSA-76005"

VERSION_ROUTE = "/data/database/version"
MAPPING_ROUTE = "/data/mapping/UniProt"
QUERY_ROUTE = "/data/query/"
ANCESTORS_ROUTE = "/data/event/"

FIXED_NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)


def now_is_fixed() -> datetime:
    return FIXED_NOW


# --------------------------------------------------------------------------- live-shaped payloads


def pathway_record(
    *,
    st_id: str = PLATELET_ST_ID,
    display_name: str = "Platelet degranulation ",  # trailing space, exactly as the live service sends it
    is_inferred: bool = False,
    is_in_disease: bool = False,
    **over: Any,
) -> dict[str, Any]:
    """One record of the JSON array `/data/mapping/UniProt/{acc}/pathways` returns (camelCase, `isX` flags)."""
    record: dict[str, Any] = {
        "dbId": 114608,
        "displayName": display_name,
        "stId": st_id,
        "stIdVersion": f"{st_id}.5",
        "isInDisease": is_in_disease,
        "isInferred": is_inferred,
        "releaseDate": "2024-09-15",
        "speciesName": "Homo sapiens",
        "maxDepth": 3,
        "schemaClass": "Pathway",
        "name": [display_name, "Platelet degranulation (Reactome) "],
    }
    record.update(over)
    return record


def event_record(*, is_inferred: bool = False, is_in_disease: bool = False) -> dict[str, Any]:
    """The `/data/query/{stId}` record: the event itself plus summation, children, GO, references."""
    record = pathway_record(is_inferred=is_inferred, is_in_disease=is_in_disease)
    record.update(
        {
            "summation": [{"text": "Platelet activation leads to release of the contents of granules. "}],
            "hasEvent": [
                {"stId": "R-HSA-114654", "displayName": "Dense granule release ", "schemaClass": "Reaction"},
                {"stId": "R-HSA-114655", "displayName": "Alpha granule release", "schemaClass": "Reaction"},
            ],
            "goBiologicalProcess": {"accession": "0002576", "displayName": "platelet degranulation "},
            "literatureReference": [
                {"pubMedIdentifier": 12345678, "displayName": "A paper"},
                {"pubMedIdentifier": 12345678, "displayName": "the same paper again"},
                {"displayName": "a reference with no PMID"},
            ],
            "reviewStatus": {"displayName": "five stars", "definition": "externally reviewed"},
            "species": [{"taxId": "9606", "displayName": "Homo sapiens"}],
        }
    )
    return record


def ancestor_branch(*, inferred: bool = False, in_disease: bool = False) -> list[dict[str, Any]]:
    """One `/data/event/{stId}/ancestors` branch: event -> ... -> top-level pathway.

    The ancestors endpoint spells the flags `inferred` / `inDisease` (no `is` prefix), which is why both
    spellings have to be read (verified live 2026-11-05).
    """
    return [
        {
            "stId": PLATELET_ST_ID,
            "displayName": "Platelet degranulation ",
            "schemaClass": "Pathway",
            "inferred": inferred,
            "inDisease": in_disease,
            "speciesName": "Homo sapiens",
        },
        {"stId": MIDDLE_ST_ID, "displayName": "Response to elevated platelet cytosolic Ca2+",
         "schemaClass": "Pathway"},
        {"stId": HEMOSTASIS_ST_ID, "displayName": "Hemostasis", "schemaClass": "TopLevelPathway"},
    ]


def reactome_not_found(message: str = f"No pathways found for UniProt:{NO_PATHWAY_ACCESSION}") -> httpx.Response:
    """Reactome's own absence: HTTP 404 with its `reason: NOT_FOUND` body (verified live)."""
    return json_response(
        {
            "code": 404,
            "reason": "NOT_FOUND",
            "url": "https://reactome.org/ContentService/data/mapping/UniProt/A6NFQ2/pathways",
            "messages": [message],
            "targets": None,
        },
        status=404,
    )


def spring_not_found(path: str = "/ContentService/data/mapping/UniProt/P05067/bogus") -> httpx.Response:
    """A *wrong path*: Spring's own 404 body, which carries no `reason` (verified live). Must raise."""
    return json_response(
        {"timestamp": "2026-11-05T20:00:00.000+00:00", "status": 404, "error": "Not Found", "path": path},
        status=404,
    )


def routes(
    *,
    release: str = RELEASE,
    mapping: Any = None,
    query: Any = None,
    ancestors: Any = None,
) -> dict[str, Any]:
    """Routes for the four endpoints this client uses; the release is `text/plain`, as served live."""
    table: dict[str, Any] = {VERSION_ROUTE: text_response(release)}
    if mapping is not None:
        table[MAPPING_ROUTE] = mapping
    if query is not None:
        table[QUERY_ROUTE] = query
    if ancestors is not None:
        table[ANCESTORS_ROUTE] = ancestors
    return table


def pathways_router(records: Any, *, release: str = RELEASE) -> Router:
    return Router(routes(release=release, mapping=json_response(records)))


ReactomeFactory = Callable[..., tuple[ReactomeHTTPClient, Router]]


# ------------------------------------------------------- absence is a real answer (contract 18.1)


def test_reactomes_own_404_is_not_found_with_its_message_verbatim(
    make_reactome_http: ReactomeFactory,
) -> None:
    """"Reactome v98 lists no pathway for this protein" is an answer, and it arrives as HTTP 404."""
    message = f"No pathways found for UniProt:{NO_PATHWAY_ACCESSION}"
    http, router = make_reactome_http(routes(mapping=reactome_not_found(message)))

    lookup = uniprot_pathways(http, NO_PATHWAY_ACCESSION, now=now_is_fixed)

    assert lookup.status == "not_found"
    assert lookup.pathways == []
    assert message in lookup.reasons, "Reactome's own wording is kept verbatim"
    assert any("lists no pathway" in reason for reason in lookup.reasons)
    assert lookup.counts == {"pathways": 0, "inferred": 0, "in_disease": 0}
    assert NOT_FOUND_NOTE in " ".join(lookup.reasons + lookup.notes)
    # Still fully attributed: an absence is a Reactome statement about release 98, not a blank.
    assert lookup.reactome_release == RELEASE
    assert lookup.evidence_tier == DATABASE_TIER
    assert "CC0" in lookup.licence
    assert lookup.commercial_use_ok is REACTOME_COMMERCIAL_USE_OK is True
    assert lookup.retrieved_at == FIXED_NOW
    assert router.targets[-1].endswith("/pathways")


def test_an_empty_200_array_is_also_not_found(make_reactome_http: ReactomeFactory) -> None:
    """Contract 18.1: an empty list is `not_found`, never an error."""
    http, _router = make_reactome_http(routes(mapping=json_response([])))

    lookup = uniprot_pathways(http, APP, now=now_is_fixed)

    assert lookup.status == "not_found"
    assert lookup.counts["pathways"] == 0
    assert any("lists no pathway" in reason for reason in lookup.reasons)


def test_the_plain_list_helper_returns_an_empty_list_for_an_absence(
    make_reactome_http: ReactomeFactory,
) -> None:
    """`pathways_for_uniprot` is the 18.1 signature: [] means "no pathway", and it must not raise."""
    http, _router = make_reactome_http(routes(mapping=reactome_not_found()))
    assert pathways_for_uniprot(http, NO_PATHWAY_ACCESSION) == []


def test_an_absence_is_asked_again_rather_than_cached(
    make_reactome_http: ReactomeFactory, cache_dir: Any
) -> None:
    """A later release may list the record, so "not found" is never frozen on disk."""
    script = [reactome_not_found(), json_response([pathway_record()])]
    http, router = make_reactome_http(routes(mapping=script), cache=HttpCache(cache_dir))

    first = uniprot_pathways(http, APP, now=now_is_fixed)
    second = uniprot_pathways(http, APP, now=now_is_fixed)

    assert first.status == "not_found"
    assert second.status == "ok" and len(second.pathways) == 1
    assert router.targets.count(f"reactome.org/ContentService/data/mapping/UniProt/{APP}/pathways") == 2


def test_absence_body_reader_accepts_only_reactomes_own_shape() -> None:
    """The one function that decides absence-or-failure, tested directly on every body shape seen live."""
    assert reactome_absence_messages(b'{"reason":"NOT_FOUND","messages":["No pathways found"]}') == [
        "No pathways found"
    ]
    assert reactome_absence_messages(b'{"reason":"not_found","messages":[]}') == []
    # A wrong path (Spring), a different reason, HTML, an array and an empty body are all failures.
    assert reactome_absence_messages(b'{"timestamp":"t","status":404,"error":"Not Found","path":"/x"}') is None
    assert reactome_absence_messages(b'{"reason":"UNPROCESSABLE_ENTITY","messages":["bad id"]}') is None
    assert reactome_absence_messages(b"<html>404</html>") is None
    assert reactome_absence_messages(b'[{"reason":"NOT_FOUND"}]') is None
    assert reactome_absence_messages(b"") is None


# ------------------------------------------------------- failure is never read as absence (18.1)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (spring_not_found(), LLMBadRequestError),  # a wrong path: the API moved under us
        (httpx.Response(404, content=b"<html>Not Found</html>"), LLMBadRequestError),
        (json_response({"code": 404, "reason": "UNPROCESSABLE"}, status=404), LLMBadRequestError),
        (httpx.Response(400, content=b"{}"), LLMBadRequestError),
        (httpx.Response(500, content=b"boom"), LLMServerError),
        (httpx.Response(503, content=b"maintenance"), LLMServerError),
    ],
)
def test_an_http_failure_raises_and_never_reads_as_not_found(
    make_reactome_http: ReactomeFactory, response: httpx.Response, expected: type[Exception]
) -> None:
    http, _router = make_reactome_http(routes(mapping=response))
    with pytest.raises(expected):
        uniprot_pathways(http, APP, now=now_is_fixed)


def test_a_transport_failure_raises_after_exponential_backoff(
    make_reactome_http: ReactomeFactory, fake_time: FakeTime
) -> None:
    """Rule 3: a timeout is retried with waits that double, then raises; it is never an empty answer."""
    http, router = make_reactome_http(
        routes(mapping=httpx.TimeoutException("too slow")),
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0),
    )
    with pytest.raises(LLMTimeoutError):
        uniprot_pathways(http, APP, now=now_is_fixed)

    assert fake_time.sleeps == [1.0, 2.0], "exponential backoff, rng pinned so jitter is exactly 1"
    assert len([t for t in router.targets if t.endswith("/pathways")]) == 3


def test_a_connection_failure_raises(make_reactome_http: ReactomeFactory) -> None:
    http, _router = make_reactome_http(
        routes(mapping=httpx.ConnectError("no route")), retry=RetryPolicy(max_attempts=1)
    )
    with pytest.raises(LLMConnectionError):
        uniprot_pathways(http, APP, now=now_is_fixed)


def test_a_transient_server_error_recovers_without_losing_the_rows(
    make_reactome_http: ReactomeFactory, fake_time: FakeTime
) -> None:
    http, _router = make_reactome_http(
        routes(mapping=[httpx.Response(500, content=b"boom"), json_response([pathway_record()])])
    )
    lookup = uniprot_pathways(http, APP, now=now_is_fixed)
    assert lookup.status == "ok" and len(lookup.pathways) == 1
    assert fake_time.sleeps == [1.0]


@pytest.mark.parametrize(
    "body",
    [
        {"stId": PLATELET_ST_ID},  # an object where the array should be
        "a string",
    ],
)
def test_a_changed_response_shape_raises_instead_of_looking_empty(
    make_reactome_http: ReactomeFactory, body: Any
) -> None:
    http, _router = make_reactome_http(routes(mapping=json_response(body)))
    with pytest.raises(ValueError, match="not a JSON array"):
        uniprot_pathways(http, APP, now=now_is_fixed)


def test_unreadable_records_fail_rather_than_shrink_the_list(make_reactome_http: ReactomeFactory) -> None:
    """Rows arrived but one cannot be read: that is a changed shape, not a shorter answer."""
    http, _router = make_reactome_http(
        routes(mapping=json_response([pathway_record(), {"dbId": 1, "displayName": "no stable id"}]))
    )
    with pytest.raises(ValueError, match="silently shortened|readable"):
        uniprot_pathways(http, APP, now=now_is_fixed)


def test_a_body_that_is_not_json_raises(make_reactome_http: ReactomeFactory) -> None:
    http, _router = make_reactome_http(
        routes(mapping=httpx.Response(200, content=b"<html>hello</html>"))
    )
    with pytest.raises(ValueError, match="not valid JSON"):
        uniprot_pathways(http, APP, now=now_is_fixed)


# ------------------------------------------------- inferred rows are kept, flagged and counted (18.1)


def test_inferred_rows_are_kept_flagged_and_counted(make_reactome_http: ReactomeFactory) -> None:
    """An electronically inferred event is weaker evidence, so it is flagged - and never dropped."""
    http, _router = make_reactome_http(
        routes(
            mapping=json_response(
                [
                    pathway_record(st_id="R-HSA-114608", display_name="Platelet degranulation"),
                    pathway_record(st_id="R-HSA-114609", display_name="An inferred event", is_inferred=True),
                    pathway_record(
                        st_id="R-HSA-114610", display_name="A disease event", is_in_disease=True
                    ),
                ]
            )
        )
    )

    lookup = uniprot_pathways(http, APP, now=now_is_fixed)

    assert lookup.status == "ok"
    assert [p.st_id for p in lookup.pathways] == ["R-HSA-114608", "R-HSA-114609", "R-HSA-114610"]
    assert [p.is_inferred for p in lookup.pathways] == [False, True, False]
    assert [p.is_in_disease for p in lookup.pathways] == [False, False, True]
    assert lookup.counts == {"pathways": 3, "inferred": 1, "in_disease": 1}
    assert INFERRED_NOTE in lookup.notes, "the weaker-evidence caveat travels with the answer"
    assert DISEASE_NOTE in lookup.notes


def test_an_answer_with_no_inferred_row_does_not_carry_the_inferred_caveat(
    make_reactome_http: ReactomeFactory,
) -> None:
    http, _router = make_reactome_http(pathways_router([pathway_record()]))
    lookup = uniprot_pathways(http, APP, now=now_is_fixed)
    assert lookup.counts["inferred"] == 0
    assert INFERRED_NOTE not in lookup.notes
    assert MEMBERSHIP_NOTE in lookup.notes and RELEASE_NOTE in lookup.notes


def test_an_all_inferred_answer_is_still_ok_and_fully_flagged(make_reactome_http: ReactomeFactory) -> None:
    http, _router = make_reactome_http(
        pathways_router([pathway_record(is_inferred=True), pathway_record(st_id="R-HSA-2", is_inferred=True)])
    )
    lookup = uniprot_pathways(http, APP, now=now_is_fixed)
    assert lookup.status == "ok"
    assert lookup.counts == {"pathways": 2, "inferred": 2, "in_disease": 0}
    assert all(p.is_inferred for p in lookup.pathways)


# ----------------------------------------------------------------- provenance and the release (18.0)


def test_every_row_carries_the_release_and_the_database_tier(make_reactome_http: ReactomeFactory) -> None:
    http, router = make_reactome_http(pathways_router([pathway_record()]))

    lookup = uniprot_pathways(http, APP, now=now_is_fixed)

    assert lookup.reactome_release == RELEASE
    assert lookup.evidence_tier == DATABASE_TIER == "database"
    assert lookup.licence == REACTOME_LICENCE and "CC0" in lookup.licence
    assert lookup.commercial_use_ok is True
    assert lookup.source.startswith("Reactome Content Service")
    assert lookup.species == HUMAN_TAXON_ID
    for row in lookup.pathways:
        assert row.reactome_release == RELEASE
        assert row.evidence_tier == "database"
    # The release is a cache-key value, not a query parameter: it is never sent to Reactome.
    sent = router.params[-1]
    assert sent == {"species": "9606"}
    assert "reactome_release" not in sent


def test_the_retrieval_timestamp_is_timezone_aware(make_reactome_http: ReactomeFactory) -> None:
    """A naive timestamp in an answer read months later is ambiguous (18.17 amendment 4)."""
    http, _router = make_reactome_http(pathways_router([pathway_record()]))
    lookup = uniprot_pathways(http, APP)
    assert lookup.retrieved_at.tzinfo is not None
    assert lookup.retrieved_at.utcoffset() is not None


def test_a_release_bump_refetches_and_the_same_release_is_served_from_cache(
    make_reactome_http: ReactomeFactory, cache_dir: Any
) -> None:
    """The release is part of the cache key, so a cached body can never be relabelled with a new release."""
    cache = HttpCache(cache_dir)
    http_98, router_98 = make_reactome_http(pathways_router([pathway_record()], release="98"), cache=cache)

    first = uniprot_pathways(http_98, APP, now=now_is_fixed)
    again = uniprot_pathways(http_98, APP, now=now_is_fixed)

    assert first.reactome_release == again.reactome_release == "98"
    mapping_hits = [t for t in router_98.targets if t.endswith("/pathways")]
    assert len(mapping_hits) == 1, "the second read of the same release came from the cache"
    assert len([t for t in router_98.targets if t.endswith("/version")]) == 1, "release read once per run"

    http_99, router_99 = make_reactome_http(
        pathways_router([pathway_record(display_name="Platelet degranulation (v99)")], release="99"),
        cache=cache,
    )
    bumped = uniprot_pathways(http_99, APP, now=now_is_fixed)

    assert bumped.reactome_release == "99"
    assert [t for t in router_99.targets if t.endswith("/pathways")], "a release bump re-fetches"
    assert bumped.pathways[0].display_name == "Platelet degranulation (v99)"
    assert bumped.pathways[0].reactome_release == "99"


def test_the_release_is_read_once_per_client_and_only_refreshed_on_request(
    make_reactome_http: ReactomeFactory,
) -> None:
    http, router = make_reactome_http(Router(routes(mapping=json_response([pathway_record()]))))

    assert reactome_version(http) == RELEASE
    assert reactome_version(http) == RELEASE
    assert len([t for t in router.targets if t.endswith("/version")]) == 1

    assert reactome_version(http, refresh=True) == RELEASE
    assert len([t for t in router.targets if t.endswith("/version")]) == 2


@pytest.mark.parametrize("body", ["", "v98", "ninety-eight", "98; DROP TABLE", "<html/>"])
def test_a_release_that_is_not_a_number_raises(make_reactome_http: ReactomeFactory, body: str) -> None:
    http, _router = make_reactome_http({VERSION_ROUTE: text_response(body)})
    with pytest.raises(ValueError, match="did not report a release"):
        reactome_version(http)


def test_the_reads_refuse_a_client_that_is_not_the_reactome_one() -> None:
    """A plain genomics client cannot tell Reactome's absence from a failure, so it is a type error."""
    plain = GenomicsHTTPClient(None, transport=httpx.MockTransport(Router({})))
    try:
        with pytest.raises(TypeError, match="ReactomeHTTPClient"):
            reactome_version(plain)  # type: ignore[arg-type]
    finally:
        plain.close()


def test_one_request_per_second_is_enforced_in_the_client(
    make_reactome_http: ReactomeFactory, fake_time: FakeTime
) -> None:
    """Reactome publishes no limit, so the client self-imposes one request per second (18.0)."""
    http, _router = make_reactome_http(
        routes(mapping=json_response([pathway_record()]), query=json_response(event_record()),
               ancestors=json_response([ancestor_branch()])),
        min_interval_s=DEFAULT_MIN_INTERVAL_S,
    )
    assert DEFAULT_MIN_INTERVAL_S >= 1.0

    uniprot_pathways(http, APP, now=now_is_fixed)  # version + mapping
    pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)  # query + ancestors

    assert fake_time.sleeps == pytest.approx([DEFAULT_MIN_INTERVAL_S] * 3), "spacing between four requests"


# ------------------------------------------------------------------- field shapes verified live


def test_trailing_whitespace_in_reactome_strings_is_stripped(make_reactome_http: ReactomeFactory) -> None:
    """`displayName` arrives as "Platelet degranulation " (verified live); it must not travel that way."""
    http, _router = make_reactome_http(pathways_router([pathway_record()]))

    row = uniprot_pathways(http, APP, now=now_is_fixed).pathways[0]

    assert row.display_name == "Platelet degranulation"
    assert row.names == ["Platelet degranulation", "Platelet degranulation (Reactome)"]
    assert row.st_id == PLATELET_ST_ID
    assert row.st_id_version == PLATELET_VERSIONED
    assert row.db_id == 114608
    assert row.species_name == "Homo sapiens"
    assert row.release_date == "2024-09-15"
    assert row.schema_class == "Pathway"
    assert row.max_depth == 3


def test_both_spellings_of_the_flags_are_read(make_reactome_http: ReactomeFactory) -> None:
    """Mapping and `/data/query` send `isInferred`/`isInDisease`; `ancestors` sends `inferred`/`inDisease`."""
    mapping_spelling = pathway_record(is_inferred=True, is_in_disease=True)
    assert "isInferred" in mapping_spelling and "inferred" not in mapping_spelling

    http, _router = make_reactome_http(
        routes(
            mapping=json_response([mapping_spelling]),
            query=json_response(event_record()),
            ancestors=json_response([ancestor_branch(inferred=True, in_disease=True)]),
        )
    )

    row = uniprot_pathways(http, APP, now=now_is_fixed).pathways[0]
    assert row.is_inferred is True and row.is_in_disease is True, "isInferred / isInDisease"

    detail = pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)
    head = detail.ancestor_chains[0][0]
    assert head.is_inferred is True and head.is_in_disease is True, "inferred / inDisease"


def test_neither_endpoint_loses_a_flag_if_reactome_swaps_the_spellings(
    make_reactome_http: ReactomeFactory,
) -> None:
    """Both spellings are read on both endpoints, so a future rename cannot silently clear a flag."""
    bare_on_mapping = {
        "stId": PLATELET_ST_ID,
        "displayName": "Platelet degranulation ",
        "inferred": True,
        "inDisease": True,
    }
    prefixed_on_ancestors = [
        {
            "stId": PLATELET_ST_ID,
            "displayName": "Platelet degranulation",
            "isInferred": True,
            "isInDisease": True,
        },
        {"stId": HEMOSTASIS_ST_ID, "displayName": "Hemostasis", "schemaClass": "TopLevelPathway"},
    ]
    http, _router = make_reactome_http(
        routes(
            mapping=json_response([bare_on_mapping]),
            query=json_response(event_record()),
            ancestors=json_response([prefixed_on_ancestors]),
        )
    )

    row = uniprot_pathways(http, APP, now=now_is_fixed).pathways[0]
    assert (row.is_inferred, row.is_in_disease) == (True, True)

    head = pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed).ancestor_chains[0][0]
    assert (head.is_inferred, head.is_in_disease) == (True, True)


# --------------------------------------------------------------------------- guards (rule 4, 18.1)


@pytest.mark.parametrize(
    "accession",
    [
        "",
        "   ",
        "NOTANACC",
        "P0506",  # too short
        "P05067X",
        "12345",
        "P05067 OR 1=1",
        "P05067;DROP",
        "P05067/pathways",
        "../../etc/passwd",
        "P05067/../../data/query/R-HSA-114608",
        "%2E%2E%2Fsecret",
        "P05067\rA6NFQ2",  # a second accession smuggled in behind a separator
        "P05067\nA6NFQ2",
        "P05067 A6NFQ2",
    ],
)
def test_a_bad_accession_is_refused(accession: str) -> None:
    with pytest.raises(ValueError, match="not a UniProt accession"):
        check_uniprot_accession(accession)


@pytest.mark.parametrize("accession", ["P05067\n", " P05067 ", "\tP05067\r"])
def test_surrounding_whitespace_is_trimmed_before_the_pattern_is_applied(accession: str) -> None:
    """Whitespace around an accession is trimmed, which cannot smuggle a second accession in.

    The value that reaches the URL is the validated one, and anything *between* two accessions (the test
    above) is refused rather than repaired.
    """
    assert check_uniprot_accession(accession) == APP


@pytest.mark.parametrize("isoform", ["P05067-2", "P05067-1", "p05067-11"])
def test_an_isoform_accession_is_refused_not_trimmed(isoform: str) -> None:
    """P05067-2 is a different sequence, so Reactome's answer for P05067 is not an answer for it."""
    with pytest.raises(ValueError, match="isoforms are refused"):
        check_uniprot_accession(isoform)


def test_a_valid_accession_is_upper_cased_and_reaches_the_url_unchanged(
    make_reactome_http: ReactomeFactory,
) -> None:
    assert check_uniprot_accession("  p05067 ") == APP
    http, router = make_reactome_http(pathways_router([pathway_record()]))
    lookup = uniprot_pathways(http, "p05067", now=now_is_fixed)
    assert lookup.uniprot_accession == APP
    assert router.targets[-1] == f"reactome.org/ContentService/data/mapping/UniProt/{APP}/pathways"


@pytest.mark.parametrize("species", [10090, 7227, 0, -9606, True, False, None, "human", "9606; DROP"])
def test_a_non_human_species_is_refused(species: Any) -> None:
    with pytest.raises(ValueError, match="species must be"):
        check_species(species)


def test_human_is_the_only_species_accepted() -> None:
    assert check_species(9606) == HUMAN_TAXON_ID == 9606


@pytest.mark.parametrize(
    "st_id",
    [
        "",
        "R-MMU-114608",  # mouse: not human
        "R-RNO-114608",
        "R-ALL-114608",
        "R-HSA",
        "R-HSA-",
        "R-HSA-abc",
        "114608",
        "R-HSA-114608/../../data/query/R-MMU-1",
        "R-HSA-114608 OR 1=1",
        "../../etc/passwd",
        "R-HSA-114608.5.5",
    ],
)
def test_a_malformed_or_non_human_stable_id_is_refused(st_id: str) -> None:
    with pytest.raises(ValueError, match="not a human Reactome stable id"):
        check_stable_id(st_id)


def test_a_human_stable_id_is_accepted_versioned_or_not() -> None:
    assert check_stable_id("r-hsa-114608") == PLATELET_ST_ID
    assert check_stable_id(PLATELET_VERSIONED) == PLATELET_VERSIONED


@pytest.mark.parametrize(
    ("call", "argument"),
    [
        (uniprot_pathways, "P05067/../../data/query/R-MMU-1"),
        (pathway_detail, "R-HSA-114608/../../data/mapping/UniProt/P05067/pathways"),
    ],
)
def test_a_rejected_argument_never_reaches_the_transport(
    make_reactome_http: ReactomeFactory, call: Any, argument: str
) -> None:
    http, router = make_reactome_http(routes(mapping=json_response([]), query=json_response({})))
    with pytest.raises(ValueError):
        call(http, argument)
    assert router.requests == [], "the guard ran before any request, including the release read"


def test_only_reactome_org_can_be_reached(make_reactome_http: ReactomeFactory) -> None:
    assert REACTOME_HOSTS == frozenset({"reactome.org"})
    http, _router = make_reactome_http(routes(mapping=json_response([])))
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_json_or_absence("https://evil.example/ContentService/data/database/version")
    with pytest.raises(ValueError, match="only https"):
        http.get_json_or_absence("http://reactome.org/ContentService/data/database/version")


# ------------------------------------------------------------------ wording: membership only (18.0)

MECHANISM_CLAIM = re.compile(
    r"\b(drives?|driving|acts? through|responsible for|required for|proves?|proven|validates?|validated|"
    r"regulates?|activates?|inhibits?|causes?|mediates?|leads? to|is due to)\b",
    re.IGNORECASE,
)
NEGATIONS = ("not ", "never ", "no ", "cannot ", "rather than")


def mechanism_claims(text: str) -> list[str]:
    """Sentences that assert a mechanism without negating it (a caveat that *denies* one is fine)."""
    return [
        sentence
        for sentence in re.split(r"(?<=[.;:])\s+", text)
        if MECHANISM_CLAIM.search(sentence) and not any(n in sentence.lower() for n in NEGATIONS)
    ]


def test_the_wording_check_itself_catches_a_mechanism_claim() -> None:
    """Guard on the guard: the helper must flag the sentence the contract forbids."""
    assert mechanism_claims("Reactome v98 shows that APP drives platelet degranulation.")
    assert mechanism_claims("APP acts through Hemostasis.")
    assert mechanism_claims("The mutation causes the disease.")
    assert not mechanism_claims("Reactome v98 lists UniProt P05067 in R-HSA-114608.")


def test_a_membership_statement_states_membership_and_attaches_the_caveat() -> None:
    row = Pathway(
        st_id=PLATELET_ST_ID,
        st_id_version=PLATELET_VERSIONED,
        display_name="Platelet degranulation",
        reactome_release=RELEASE,
    )
    text = membership_statement(APP, row)

    assert text.startswith(f"Reactome v{RELEASE} lists UniProt {APP} in {PLATELET_ST_ID}")
    assert '"Platelet degranulation"' in text
    assert MEMBERSHIP_NOTE in text, "membership is not a mechanism, said in the sentence itself"
    assert mechanism_claims(text) == []


def test_a_membership_statement_carries_the_inferred_and_disease_caveats() -> None:
    row = Pathway(
        st_id=PLATELET_ST_ID,
        display_name="A disease event",
        is_inferred=True,
        is_in_disease=True,
        reactome_release=RELEASE,
    )
    text = membership_statement(APP, row)
    assert INFERRED_NOTE in text and DISEASE_NOTE in text
    assert mechanism_claims(text) == []


def test_the_absence_statement_is_about_reactome_not_about_the_biology() -> None:
    text = not_found_statement(NO_PATHWAY_ACCESSION, RELEASE)
    assert f"Reactome v{RELEASE} lists no pathway for UniProt {NO_PATHWAY_ACCESSION}" in text
    assert "not evidence" in text
    assert NOT_FOUND_NOTE in text
    assert mechanism_claims(text) == []


def test_no_note_or_answer_string_makes_a_mechanism_claim(make_reactome_http: ReactomeFactory) -> None:
    """Every fixed string this module can put in front of the model, swept in one place."""
    for note in (MEMBERSHIP_NOTE, INFERRED_NOTE, DISEASE_NOTE, RELEASE_NOTE, NOT_FOUND_NOTE):
        assert mechanism_claims(note) == [], note

    http, _router = make_reactome_http(
        routes(
            mapping=json_response([pathway_record(is_inferred=True, is_in_disease=True)]),
            query=json_response(event_record(is_inferred=True, is_in_disease=True)),
            ancestors=json_response([ancestor_branch()]),
        )
    )
    lookup = uniprot_pathways(http, APP, now=now_is_fixed)
    detail = pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)
    for text in [*lookup.notes, *lookup.reasons, *detail.notes, *detail.reasons]:
        assert mechanism_claims(text) == [], text


def test_the_module_offers_no_helper_that_asserts_a_mechanism() -> None:
    """Only two statement helpers exist, and neither can be made to say "drives" (contract 18.0)."""
    from bioagents.pathways import reactome

    helpers = sorted(
        name
        for name, value in vars(reactome).items()
        if callable(value) and name.endswith("_statement") and not name.startswith("_")
    )
    assert helpers == ["membership_statement", "not_found_statement"]


# ------------------------------------------------------------------- pathway_detail (contract 18.1)


def test_pathway_detail_reads_the_event_and_its_place_in_the_hierarchy(
    make_reactome_http: ReactomeFactory,
) -> None:
    http, router = make_reactome_http(
        routes(query=json_response(event_record()), ancestors=json_response([ancestor_branch()]))
    )

    detail = pathway_detail(http, PLATELET_VERSIONED, now=now_is_fixed)

    assert detail.status == "ok"
    assert detail.st_id == PLATELET_VERSIONED
    assert detail.pathway is not None and detail.pathway.display_name == "Platelet degranulation"
    assert [ref.st_id for ref in detail.ancestor_chains[0]] == [
        PLATELET_ST_ID, MIDDLE_ST_ID, HEMOSTASIS_ST_ID
    ]
    assert [ref.st_id for ref in detail.top_level_pathways] == [HEMOSTASIS_ST_ID]
    assert detail.top_level_pathways[0].schema_class == "TopLevelPathway"
    assert [ref.display_name for ref in detail.child_events] == [
        "Dense granule release", "Alpha granule release"
    ]
    assert detail.child_events_total == 2
    assert detail.summary_text == "Platelet activation leads to release of the contents of granules."
    assert detail.go_biological_process == "GO:0002576 platelet degranulation"
    assert detail.pubmed_ids == [12345678], "de-duplicated, and a reference with no PMID is skipped"
    assert detail.review_status == "five stars (externally reviewed)"
    assert detail.reactome_release == RELEASE
    assert detail.evidence_tier == "database"
    assert "CC0" in detail.licence and detail.commercial_use_ok is True
    assert detail.retrieved_at == FIXED_NOW
    assert [t.split("/ContentService")[1] for t in router.targets] == [
        "/data/database/version",
        f"/data/query/{PLATELET_VERSIONED}",
        f"/data/event/{PLATELET_VERSIONED}/ancestors",
    ]


def test_pathway_detail_for_an_unknown_id_is_not_found_not_an_error(
    make_reactome_http: ReactomeFactory,
) -> None:
    message = "Id not found: R-HSA-999999999"
    http, _router = make_reactome_http(routes(query=reactome_not_found(message)))

    detail = pathway_detail(http, "R-HSA-999999999", now=now_is_fixed)

    assert detail.status == "not_found"
    assert detail.pathway is None
    assert message in detail.reasons
    assert any("has no event" in reason for reason in detail.reasons)
    assert detail.reactome_release == RELEASE


def test_pathway_detail_treats_a_missing_hierarchy_as_a_note_not_a_failure(
    make_reactome_http: ReactomeFactory,
) -> None:
    http, _router = make_reactome_http(
        routes(query=json_response(event_record()), ancestors=reactome_not_found("No ancestors found"))
    )
    detail = pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)
    assert detail.status == "ok"
    assert detail.ancestor_chains == [] and detail.top_level_pathways == []
    assert any("no event hierarchy" in note for note in detail.notes)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (spring_not_found(), LLMBadRequestError),
        (httpx.Response(500, content=b"boom"), LLMServerError),
    ],
)
def test_a_failure_on_the_second_request_still_raises(
    make_reactome_http: ReactomeFactory, response: httpx.Response, expected: type[Exception]
) -> None:
    """The ancestors call is the easy place to lose the absence/failure distinction; it must not."""
    http, _router = make_reactome_http(
        routes(query=json_response(event_record()), ancestors=response),
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(expected):
        pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)


def test_pathway_detail_refuses_an_event_record_that_is_not_an_object(
    make_reactome_http: ReactomeFactory,
) -> None:
    http, _router = make_reactome_http(routes(query=json_response([event_record()])))
    with pytest.raises(ValueError, match="not a JSON object"):
        pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)


def test_pathway_detail_flags_a_record_that_is_not_human(make_reactome_http: ReactomeFactory) -> None:
    """R-HSA ids are human by construction, so a non-human record means the record moved under us."""
    record = event_record()
    record["speciesName"] = "Mus musculus"
    record["species"] = [{"taxId": "10090", "displayName": "Mus musculus"}]
    http, _router = make_reactome_http(
        routes(query=json_response(record), ancestors=json_response([ancestor_branch()]))
    )

    detail = pathway_detail(http, PLATELET_ST_ID, now=now_is_fixed)

    assert any("not Homo sapiens" in note for note in detail.notes)
