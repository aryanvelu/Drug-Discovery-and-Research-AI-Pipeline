"""Piece 7.2, the STRING 12.5 client (contract 18.0, 18.2, 18.17 amendments 1 and 6).

What is attacked here:

* **a combined score can never be obtained without its channel scores.** `Edge` cannot be constructed
  without all seven channels, no property or helper returns the combined number on its own, and a row that
  arrives without a channel fails the call instead of reading as 0 - a zero would make a text-mined edge
  look experimental, which is the whole failure this module exists to stop;
* **`text_mining_driven` and `dominant_channel` on the real shape**: the live-verified LRRK2/SNCA row
  (`score` 0.986, `escore` 0.802, `tscore` 0.93, `ascore` 0.085, the rest 0) must come out text-mining
  driven, plus the 0.7/0.4 rule, a tie (flagged, the cautious direction) and an all-zero edge;
* **the terms are kept in code, not by convention**: `caller_identity` on every request, and a caller can
  neither drop nor override it; the version-pinned host `version-12-5.string-db.org` and nothing else; one
  request per second, asserted from the recorded sleeps;
* **identifier resolution comes first**: unmapped inputs are recorded, more than 10% unmapped refuses and
  names them, and `GBA1` resolving to `GBA` is reported as a rename rather than hidden;
* **a network needs two ids** (one id makes STRING add ten interactors of its own, so it answers a
  different question), a symbol where a resolved id is required raises, `[]` at HTTP 200 is absence and an
  HTTP 404 raises;
* **guards** (rule 4): `required_score` outside 0-1000 or not an integer, `limit` over 50, a non-human
  species, and an identifier carrying the `\r` separator, which is refused rather than repaired because it
  could smuggle in a second identifier.
"""
from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Mapping
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from bioagents.genomics.cache import HttpCache
from bioagents.llm.errors import LLMBadRequestError, LLMServerError, LLMTimeoutError
from bioagents.llm.retry import RetryPolicy
from bioagents.pathways import string_db
from bioagents.pathways.string_db import (
    CALLER_IDENTITY,
    CHANNELS,
    DEFAULT_LIMIT,
    DEFAULT_MIN_INTERVAL_S,
    DEFAULT_REQUIRED_SCORE,
    HARD_EVIDENCE_CEILING,
    IDENTIFIER_SEPARATOR,
    MAX_LIMIT,
    MAX_REQUIRED_SCORE,
    MIN_NETWORK_IDENTIFIERS,
    STRING_API_BASE,
    STRING_HOST,
    STRING_HOSTS,
    STRING_LICENCE,
    STRING_VERSION,
    TEXT_MINING_SCORE_FLOOR,
    Edge,
    StringHTTPClient,
    StringIdentifierNotFound,
    UnmappedIdentifiers,
    channel_text,
    check_identifiers,
    check_limit,
    check_required_score,
    check_species,
    check_string_ids,
    edge_statement,
    experiments_only,
    interaction_partners,
    network,
    resolve_string_ids,
    string_version,
    text_mining_driven_edges,
)

from tests.genomics.helpers import Router, json_response
from tests.pathways.conftest import FakeTime

# Live-verified on 2026-11-05 against the pinned host (contract 18.0, module header).
LRRK2_ID = "9606.ENSP00000298910"
SNCA_ID = "9606.ENSP00000500990"
LIVE_SCORE = 0.986
LIVE_ESCORE = 0.802
LIVE_TSCORE = 0.93
LIVE_ASCORE = 0.085

VERSION_ROUTE = "/api/json/version"
RESOLVE_ROUTE = "/api/json/get_string_ids"
NETWORK_ROUTE = "/api/json/network"
PARTNERS_ROUTE = "/api/json/interaction_partners"

StringFactory = Callable[..., tuple[StringHTTPClient, Router]]


# --------------------------------------------------------------------------- live-shaped payloads


def version_payload(version: str = STRING_VERSION) -> httpx.Response:
    return json_response(
        [{"string_version": version, "stable_address": f"https://{STRING_HOST}"}]
    )


def live_row(**over: Any) -> dict[str, Any]:
    """The LRRK2-SNCA row exactly as the pinned host returned it (`ncbiTaxonId` as a string)."""
    row: dict[str, Any] = {
        "stringId_A": LRRK2_ID,
        "stringId_B": SNCA_ID,
        "preferredName_A": "LRRK2",
        "preferredName_B": "SNCA",
        "ncbiTaxonId": "9606",
        "score": LIVE_SCORE,
        "nscore": 0,
        "fscore": 0,
        "pscore": 0,
        "ascore": LIVE_ASCORE,
        "escore": LIVE_ESCORE,
        "dscore": 0,
        "tscore": LIVE_TSCORE,
    }
    row.update(over)
    return row


def make_edge(**over: Any) -> Edge:
    """An `Edge` built directly, for the pure-logic rules of 18.2."""
    fields: dict[str, Any] = {
        "string_id_a": LRRK2_ID,
        "string_id_b": SNCA_ID,
        "preferred_name_a": "LRRK2",
        "preferred_name_b": "SNCA",
        "score": LIVE_SCORE,
        "nscore": 0.0,
        "fscore": 0.0,
        "pscore": 0.0,
        "ascore": LIVE_ASCORE,
        "escore": LIVE_ESCORE,
        "dscore": 0.0,
        "tscore": LIVE_TSCORE,
        "string_version": STRING_VERSION,
    }
    fields.update(over)
    return Edge(**fields)


def string_ids_handler(
    mapped: Mapping[str, str], *, preferred: Mapping[str, str] | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    """`/get_string_ids` as the live service behaves: rows that mapped, 404 when nothing mapped.

    Unmapped inputs are simply **omitted** from a 200 answer, which is why `echo_query` is the only way to
    see what is missing; when nothing at all maps the answer is HTTP 404 with a JSON `Error` body.
    """
    names = dict(preferred or {})

    def handler(request: httpx.Request) -> httpx.Response:
        submitted = request.url.params.get("identifiers", "").split(IDENTIFIER_SEPARATOR)
        rows = [
            {
                "queryIndex": index,
                "queryItem": item,
                "stringId": mapped[item.upper()],
                "preferredName": names.get(item.upper(), item.upper()),
                "ncbiTaxonId": 9606,
                "annotation": "annotation text",
            }
            for index, item in enumerate(submitted)
            if item.upper() in mapped
        ]
        if not rows:
            return json_response(
                [{"Error": "nothing found", "ErrorMessage": "none of the identifiers were found"}],
                status=404,
            )
        return json_response(rows)

    return handler


def routes(
    *,
    version: str = STRING_VERSION,
    resolve: Any = None,
    network_answer: Any = None,
    partners: Any = None,
) -> dict[str, Any]:
    table: dict[str, Any] = {VERSION_ROUTE: version_payload(version)}
    if resolve is not None:
        table[RESOLVE_ROUTE] = resolve
    if network_answer is not None:
        table[NETWORK_ROUTE] = network_answer
    if partners is not None:
        table[PARTNERS_ROUTE] = partners
    return table


# ------------------------------------- a combined score never travels alone (contract 18.0, 18.2)


@pytest.mark.parametrize("channel", CHANNELS)
def test_an_edge_cannot_be_constructed_without_every_channel(channel: str) -> None:
    fields = {
        "string_id_a": LRRK2_ID,
        "string_id_b": SNCA_ID,
        "preferred_name_a": "LRRK2",
        "preferred_name_b": "SNCA",
        "score": LIVE_SCORE,
        "string_version": STRING_VERSION,
        **{name: 0.1 for name in CHANNELS},
    }
    del fields[channel]
    with pytest.raises(ValidationError, match=channel):
        Edge(**fields)


def test_every_channel_is_a_required_field_and_the_model_is_closed() -> None:
    """Seven channels, all required; no extra field, and the edge is frozen once built (18.2)."""
    assert CHANNELS == ("nscore", "fscore", "pscore", "ascore", "escore", "dscore", "tscore")
    for channel in CHANNELS:
        assert Edge.model_fields[channel].is_required(), channel
    assert Edge.model_config.get("extra") == "forbid"
    assert Edge.model_config.get("frozen") is True
    floats = {name for name, field in Edge.model_fields.items() if field.annotation is float}
    assert floats == {"score", *CHANNELS}, "the only numbers on an edge are the score and its channels"

    edge = make_edge()
    with pytest.raises(ValidationError):
        Edge(**{**edge.model_dump(), "combined_only": 0.9})


def test_the_channels_travel_in_strings_own_order() -> None:
    edge = make_edge()
    assert list(edge.channels) == list(CHANNELS)
    assert edge.channels == {
        "nscore": 0.0,
        "fscore": 0.0,
        "pscore": 0.0,
        "ascore": LIVE_ASCORE,
        "escore": LIVE_ESCORE,
        "dscore": 0.0,
        "tscore": LIVE_TSCORE,
    }


def test_edge_exposes_no_property_that_hands_back_a_bare_number() -> None:
    """`score` is a field that always sits beside its channels; no accessor returns it on its own."""
    properties = {name for name, value in vars(Edge).items() if isinstance(value, property)}
    assert properties == {
        "channels", "dominant_channel", "text_mining_driven", "has_experimental_channel", "pair"
    }, "a new accessor on Edge must be reviewed against contract 18.2"
    edge = make_edge()
    for name in sorted(properties):
        value = getattr(edge, name)
        assert isinstance(value, bool) or not isinstance(value, (int, float)), name


def _single_edge_helpers() -> list[tuple[str, Any, bool]]:
    """Every public module function whose one required argument is an Edge or a sequence of Edges."""
    found: list[tuple[str, Any, bool]] = []
    for name, value in vars(string_db).items():
        if name.startswith("_") or not inspect.isfunction(value):
            continue
        if value.__module__ != string_db.__name__:
            continue
        required = [
            parameter
            for parameter in inspect.signature(value).parameters.values()
            if parameter.default is inspect.Parameter.empty
            and parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(required) != 1 or "Edge" not in str(required[0].annotation):
            continue
        found.append((name, value, "Sequence" in str(required[0].annotation)))
    return found


def test_no_module_helper_hands_back_the_combined_score_alone() -> None:
    helpers = _single_edge_helpers()
    assert {name for name, _fn, _seq in helpers} == {
        "channel_text", "edge_statement", "experiments_only", "text_mining_driven_edges"
    }, "a new edge helper must be reviewed against contract 18.2"

    edge = make_edge()
    for name, function, takes_sequence in helpers:
        result = function([edge]) if takes_sequence else function(edge)
        assert not isinstance(result, (int, float)), f"{name} returns a bare number"
        if isinstance(result, str) and f"{edge.score:.3g}" in result:
            for channel, value in edge.channels.items():
                if value > 0.0:
                    assert f"{value:.3g}" in result, f"{name} printed the score without {channel}"


def test_the_one_statement_helper_cannot_print_the_score_without_the_breakdown() -> None:
    text = edge_statement(make_edge())
    assert "0.986" in text
    assert "experiments 0.802" in text and "text mining 0.93" in text and "co-expression 0.085" in text
    assert "text-mining driven" in text
    assert "not of physical binding" in text
    assert channel_text(make_edge()) in text


def test_an_edge_with_no_channel_above_zero_says_so() -> None:
    assert channel_text(make_edge(**{name: 0.0 for name in CHANNELS})) == "no channel score above zero"


# ------------------------------------------- the text-mining label on the real shape (18.0, 18.2)


def test_the_live_lrrk2_snca_row_is_text_mining_driven(make_string_http: StringFactory) -> None:
    """The row the contract records live: 0.986 combined, but text mining is its largest channel."""
    http, router = make_string_http(routes(network_answer=json_response([live_row()])))

    edges = network(http, [LRRK2_ID, SNCA_ID])

    assert len(edges) == 1
    edge = edges[0]
    assert edge.pair == ("LRRK2", "SNCA")
    assert (edge.string_id_a, edge.string_id_b) == (LRRK2_ID, SNCA_ID)
    assert edge.score == LIVE_SCORE
    assert edge.escore == LIVE_ESCORE and edge.tscore == LIVE_TSCORE and edge.ascore == LIVE_ASCORE
    assert edge.nscore == edge.fscore == edge.pscore == edge.dscore == 0.0
    assert edge.dominant_channel == "tscore"
    assert edge.text_mining_driven is True, "0.986 is not measured binding"
    assert edge.has_experimental_channel is True, "it also has experimental support, which is kept"
    assert edge.string_version == STRING_VERSION == "12.5"
    assert edge.ncbi_taxon_id == 9606, "ncbiTaxonId arrives as the string '9606' from /network"
    assert text_mining_driven_edges(edges) == edges
    assert router.targets[-1] == f"{STRING_HOST}/api/json/network"


@pytest.mark.parametrize(
    ("name", "channels", "dominant", "driven"),
    [
        (
            "live LRRK2/SNCA row: tscore is the largest channel",
            {"ascore": LIVE_ASCORE, "escore": LIVE_ESCORE, "tscore": LIVE_TSCORE},
            "tscore",
            True,
        ),
        (
            "a tie with experiments is called text-mining driven (the cautious direction)",
            {"escore": 0.5, "tscore": 0.5},
            "escore",
            True,
        ),
        (
            "the 0.7/0.4 rule: another channel is larger, but escore+dscore stay under 0.4",
            {"ascore": 0.75, "escore": 0.2, "dscore": 0.1, "tscore": 0.7},
            "ascore",
            True,
        ),
        (
            "tscore at the floor exactly, with little hard evidence",
            {"ascore": 0.8, "escore": 0.39, "tscore": TEXT_MINING_SCORE_FLOOR},
            "ascore",
            True,
        ),
        (
            "experiments plus databases exactly at the ceiling is not text-mining driven",
            {"ascore": 0.8, "escore": 0.2, "dscore": 0.2, "tscore": 0.75},
            "ascore",
            False,
        ),
        (
            "clear hard evidence above the ceiling is not text-mining driven",
            {"ascore": 0.9, "escore": 0.5, "dscore": 0.1, "tscore": 0.8},
            "ascore",
            False,
        ),
        (
            "text mining below the floor and not the largest channel",
            {"escore": 0.9, "tscore": 0.65},
            "escore",
            False,
        ),
        (
            "an experiments-only edge",
            {"escore": 0.9},
            "escore",
            False,
        ),
        (
            "an all-zero edge has no text mining to be driven by",
            {},
            "none",
            False,
        ),
    ],
)
def test_the_text_mining_rule_of_18_2(
    name: str, channels: Mapping[str, float], dominant: str, driven: bool
) -> None:
    edge = make_edge(**{**{channel: 0.0 for channel in CHANNELS}, **channels})
    assert edge.dominant_channel == dominant, name
    assert edge.text_mining_driven is driven, name


def test_the_thresholds_are_the_ones_the_contract_names() -> None:
    assert TEXT_MINING_SCORE_FLOOR == 0.7
    assert HARD_EVIDENCE_CEILING == 0.4
    assert DEFAULT_REQUIRED_SCORE == 700
    assert MAX_LIMIT == 50 and DEFAULT_LIMIT == 20
    assert MAX_REQUIRED_SCORE == 1000


def test_a_text_mining_driven_edge_says_so_in_its_sentence() -> None:
    text = edge_statement(make_edge(**{**{c: 0.0 for c in CHANNELS}, "tscore": 0.9}))
    assert "text-mining driven (co-mention in the literature, not measured interaction)" in text
    text = edge_statement(make_edge(**{**{c: 0.0 for c in CHANNELS}, "escore": 0.9}))
    assert "largest channel: experiments" in text


# ------------------------------- a missing channel fails the call, it never reads as 0 (18.2)


@pytest.mark.parametrize("channel", CHANNELS)
def test_a_row_missing_a_channel_fails_the_call(
    make_string_http: StringFactory, channel: str
) -> None:
    """A channel read as 0 would make a text-mined edge look experimental, so the call fails instead."""
    row = live_row()
    del row[channel]
    http, _router = make_string_http(routes(network_answer=json_response([row])))
    with pytest.raises(ValueError, match="without its channel score"):
        network(http, [LRRK2_ID, SNCA_ID])


@pytest.mark.parametrize("bad", ["0.8", None, True, [0.8], {"value": 0.8}])
def test_a_channel_that_is_not_a_number_fails_the_call(
    make_string_http: StringFactory, bad: Any
) -> None:
    http, _router = make_string_http(routes(network_answer=json_response([live_row(tscore=bad)])))
    with pytest.raises(ValueError, match="tscore"):
        network(http, [LRRK2_ID, SNCA_ID])


def test_a_missing_channel_also_fails_the_partners_call(make_string_http: StringFactory) -> None:
    row = live_row()
    del row["escore"]
    http, _router = make_string_http(routes(partners=json_response([row])))
    with pytest.raises(ValueError, match="without its channel score"):
        interaction_partners(http, [LRRK2_ID])


MISSING = object()


@pytest.mark.parametrize("score", [MISSING, "0.9", None, True, [0.9]])
def test_a_row_without_a_usable_combined_score_fails(
    make_string_http: StringFactory, score: Any
) -> None:
    row = live_row()
    if score is MISSING:
        del row["score"]
    else:
        row["score"] = score
    http, _router = make_string_http(routes(network_answer=json_response([row])))
    with pytest.raises(ValueError, match="combined score"):
        network(http, [LRRK2_ID, SNCA_ID])


def test_a_network_body_that_is_not_an_array_fails(make_string_http: StringFactory) -> None:
    http, _router = make_string_http(routes(network_answer=json_response({"edges": []})))
    with pytest.raises(ValueError, match="not a JSON array"):
        network(http, [LRRK2_ID, SNCA_ID])


# ------------------------------------------------- caller identity, pinned host, one call a second


def test_caller_identity_is_attached_to_every_request(make_string_http: StringFactory) -> None:
    """STRING's terms require it on every call, so the client attaches it, not each caller (18.0)."""
    http, router = make_string_http(
        routes(
            resolve=string_ids_handler({"LRRK2": LRRK2_ID, "SNCA": SNCA_ID}),
            network_answer=json_response([live_row()]),
            partners=json_response([live_row()]),
        )
    )

    string_version(http)
    resolve_string_ids(http, ["LRRK2", "SNCA"])
    network(http, [LRRK2_ID, SNCA_ID])
    interaction_partners(http, [LRRK2_ID])

    assert len(router.requests) == 4
    assert CALLER_IDENTITY == "bioagents_research"
    for sent in router.params:
        assert sent["caller_identity"] == CALLER_IDENTITY


def test_a_caller_cannot_drop_or_override_the_caller_identity(make_string_http: StringFactory) -> None:
    http, router = make_string_http(routes(network_answer=json_response([])))

    http.get_json_or_not_found(
        f"{STRING_API_BASE}/network", {"caller_identity": "somebody_else", "identifiers": LRRK2_ID}
    )

    assert router.params[-1]["caller_identity"] == CALLER_IDENTITY


def test_only_the_version_pinned_host_can_be_reached(make_string_http: StringFactory) -> None:
    """Never bare string-db.org: an upstream version bump must not change our numbers (18.0)."""
    assert STRING_HOSTS == frozenset({"version-12-5.string-db.org"})
    assert STRING_API_BASE == "https://version-12-5.string-db.org/api/json"
    http, _router = make_string_http(routes())
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_json_or_not_found("https://string-db.org/api/json/version")
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_json_or_not_found("https://evil.example/api/json/network")
    with pytest.raises(ValueError, match="only https"):
        http.get_json_or_not_found("http://version-12-5.string-db.org/api/json/version")


def test_one_request_per_second_is_enforced_in_the_client(
    make_string_http: StringFactory, fake_time: FakeTime
) -> None:
    """STRING's documentation asks for one second between calls; the recorded sleeps prove it (18.0)."""
    assert DEFAULT_MIN_INTERVAL_S >= 1.0
    http, _router = make_string_http(
        routes(
            resolve=string_ids_handler({"LRRK2": LRRK2_ID, "SNCA": SNCA_ID}),
            network_answer=json_response([live_row()]),
        ),
        min_interval_s=DEFAULT_MIN_INTERVAL_S,
    )

    resolve_string_ids(http, ["LRRK2", "SNCA"])
    network(http, [LRRK2_ID, SNCA_ID])
    network(http, [LRRK2_ID, SNCA_ID])

    assert fake_time.sleeps == pytest.approx([DEFAULT_MIN_INTERVAL_S] * 2)


def test_a_transient_failure_is_retried_with_exponential_backoff(
    make_string_http: StringFactory, fake_time: FakeTime
) -> None:
    http, _router = make_string_http(
        routes(network_answer=[httpx.Response(500, content=b"boom"), json_response([live_row()])])
    )
    assert len(network(http, [LRRK2_ID, SNCA_ID])) == 1
    assert fake_time.sleeps == [1.0]


def test_a_persistent_server_error_raises_after_the_waits_double(
    make_string_http: StringFactory, fake_time: FakeTime
) -> None:
    http, _router = make_string_http(
        routes(network_answer=httpx.Response(500, content=b"boom")),
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0),
    )
    with pytest.raises(LLMServerError):
        network(http, [LRRK2_ID, SNCA_ID])
    assert fake_time.sleeps == [1.0, 2.0]


def test_a_timeout_raises(make_string_http: StringFactory) -> None:
    http, _router = make_string_http(
        routes(network_answer=httpx.TimeoutException("too slow")), retry=RetryPolicy(max_attempts=1)
    )
    with pytest.raises(LLMTimeoutError):
        network(http, [LRRK2_ID, SNCA_ID])


# ------------------------------------------------- the version is pinned and checked (18.0)


def test_the_version_endpoint_is_read_and_reported(make_string_http: StringFactory) -> None:
    http, _router = make_string_http(routes())
    reported = string_version(http)
    assert reported.string_version == "12.5"
    assert reported.stable_address == f"https://{STRING_HOST}"


def test_version_drift_on_the_pinned_host_raises(make_string_http: StringFactory) -> None:
    """Open Targets 26.09 is built on STRING 12.0; edges from two versions are never combined."""
    http, _router = make_string_http(routes(version="12.0"))
    with pytest.raises(ValueError, match="not 12.5"):
        string_version(http)


def test_the_version_check_is_not_answered_from_disk(
    make_string_http: StringFactory, cache_dir: Any
) -> None:
    http, router = make_string_http(routes(), cache=HttpCache(cache_dir))
    string_version(http)
    string_version(http)
    assert len([target for target in router.targets if target.endswith("/version")]) == 2


def test_the_licence_is_recorded_with_attribution_required() -> None:
    assert "CC BY 4.0" in STRING_LICENCE.licence
    assert "attribution required" in STRING_LICENCE.licence
    assert STRING_LICENCE.commercial_use_ok is True
    assert string_db.DATABASE_TIER == "database"


# --------------------------------------------- identifier resolution comes first (18.0, 18.2)


def test_resolution_records_what_mapped_and_what_did_not(make_string_http: StringFactory) -> None:
    http, router = make_string_http(
        routes(resolve=string_ids_handler({"LRRK2": LRRK2_ID, "SNCA": SNCA_ID}))
    )

    mapping = resolve_string_ids(
        http, ["LRRK2", "SNCA", "NOTAGENE"], max_unmapped_fraction=1.0
    )

    assert mapping.string_ids == [LRRK2_ID, SNCA_ID]
    assert mapping.unmapped == ("NOTAGENE",)
    assert mapping.queried == ("LRRK2", "SNCA", "NOTAGENE")
    assert mapping.string_version == STRING_VERSION
    assert mapping.unmapped_fraction == pytest.approx(1 / 3)
    sent = router.params[-1]
    assert sent["echo_query"] == "1", "the only way to see which input is missing"
    assert sent["limit"] == "1", "one best match per input"
    assert sent["species"] == "9606"
    assert sent["identifiers"] == "LRRK2\rSNCA\rNOTAGENE"


def test_resolution_refuses_above_ten_percent_unmapped_and_names_them(
    make_string_http: StringFactory,
) -> None:
    """Analysing a list that quietly shrank would read as an answer about the genes that were asked for."""
    mapped = {f"GENE{index}": f"9606.ENSP{index:011d}" for index in range(8)}
    symbols = [*mapped, "NOTAGENE"]  # 1 of 9 unmapped = 11%
    http, _router = make_string_http(routes(resolve=string_ids_handler(mapped)))

    with pytest.raises(UnmappedIdentifiers) as caught:
        resolve_string_ids(http, symbols)

    message = str(caught.value)
    assert "NOTAGENE" in message, "the refusal names what did not map"
    assert "not analysed" in message
    assert caught.value.mapping.unmapped == ("NOTAGENE",)
    assert len(caught.value.mapping.mapped) == 8, "the partial mapping travels with the refusal"


def test_exactly_ten_percent_unmapped_is_still_analysed(make_string_http: StringFactory) -> None:
    mapped = {f"GENE{index}": f"9606.ENSP{index:011d}" for index in range(9)}
    http, _router = make_string_http(routes(resolve=string_ids_handler(mapped)))

    mapping = resolve_string_ids(http, [*mapped, "NOTAGENE"])  # 1 of 10 = exactly 10%

    assert mapping.unmapped == ("NOTAGENE",)
    assert mapping.unmapped_fraction == pytest.approx(0.1)


def test_gba1_resolving_to_gba_is_reported_as_a_rename(make_string_http: StringFactory) -> None:
    """Verified live: STRING answers the query GBA1 with preferredName GBA. That must be visible."""
    http, _router = make_string_http(
        routes(
            resolve=string_ids_handler(
                {"GBA1": "9606.ENSP00000327247", "LRRK2": LRRK2_ID}, preferred={"GBA1": "GBA"}
            )
        )
    )

    mapping = resolve_string_ids(http, ["GBA1", "LRRK2"])

    renamed = mapping.renamed
    assert [entry.query_item for entry in renamed] == ["GBA1"]
    assert renamed[0].preferred_name == "GBA"
    assert renamed[0].renamed is True
    assert mapping.unmapped == (), "a rename is not an unmapped input"
    lrrk2 = [entry for entry in mapping.mapped if entry.query_item == "LRRK2"][0]
    assert lrrk2.renamed is False


def test_when_nothing_maps_the_404_is_absence_and_the_refusal_names_every_input(
    make_string_http: StringFactory,
) -> None:
    """STRING answers HTTP 404 when no identifier maps; that is absence, and it still refuses to analyse."""
    http, _router = make_string_http(routes(resolve=string_ids_handler({})))

    with pytest.raises(UnmappedIdentifiers) as caught:
        resolve_string_ids(http, ["NOPE1", "NOPE2"])

    assert "NOPE1" in str(caught.value) and "NOPE2" in str(caught.value)
    assert caught.value.mapping.mapped == ()
    assert caught.value.mapping.unmapped == ("NOPE1", "NOPE2")


def test_a_wrong_path_404_during_resolution_is_a_failure_not_an_absence(
    make_string_http: StringFactory,
) -> None:
    http, _router = make_string_http(
        routes(resolve=httpx.Response(404, content=b"<html>Not Found</html>")),
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(LLMBadRequestError):
        resolve_string_ids(http, ["LRRK2", "SNCA"])


def test_resolution_keeps_the_submitted_order_and_the_query_index(
    make_string_http: StringFactory,
) -> None:
    http, _router = make_string_http(
        routes(resolve=string_ids_handler({"LRRK2": LRRK2_ID, "SNCA": SNCA_ID}))
    )
    mapping = resolve_string_ids(http, ["SNCA", "LRRK2"])
    assert [entry.query_item for entry in mapping.mapped] == ["SNCA", "LRRK2"]
    assert [entry.query_index for entry in mapping.mapped] == [0, 1]
    assert mapping.string_ids == [SNCA_ID, LRRK2_ID]


# ----------------------------------------------- a network needs two resolved ids (18.17 amendment 6)


def test_a_network_of_one_id_is_refused(make_string_http: StringFactory) -> None:
    """Given one identifier STRING adds ten interactors of its own, which answers a different question."""
    assert MIN_NETWORK_IDENTIFIERS == 2
    http, router = make_string_http(routes(network_answer=json_response([live_row()])))

    with pytest.raises(ValueError, match="at least 2 STRING ids"):
        network(http, [LRRK2_ID])

    assert router.requests == [], "the refusal happens before any request"


def test_the_single_protein_path_is_interaction_partners(make_string_http: StringFactory) -> None:
    http, router = make_string_http(routes(partners=json_response([live_row()])))

    edges = interaction_partners(http, [LRRK2_ID])

    assert [edge.pair for edge in edges] == [("LRRK2", "SNCA")]
    sent = router.params[-1]
    assert sent["identifiers"] == LRRK2_ID
    assert sent["limit"] == str(DEFAULT_LIMIT)
    assert sent["required_score"] == str(DEFAULT_REQUIRED_SCORE)
    assert sent["species"] == "9606"


@pytest.mark.parametrize(
    "ids",
    [
        ["LRRK2", "SNCA"],  # symbols, not resolved ids
        [LRRK2_ID, "SNCA"],
        ["ENSP00000298910", SNCA_ID],  # no taxon prefix
        ["10090.ENSP00000298910", SNCA_ID],  # mouse
        ["9606.ENSG00000188906", SNCA_ID],  # a gene id, not a protein id
    ],
)
def test_a_symbol_where_a_resolved_id_is_required_raises(
    make_string_http: StringFactory, ids: list[str]
) -> None:
    http, router = make_string_http(routes(network_answer=json_response([]), partners=json_response([])))
    for call in (network, interaction_partners):
        with pytest.raises(ValueError, match="not resolved STRING protein ids"):
            call(http, ids)
    assert router.requests == []


def test_an_empty_network_at_http_200_is_an_answer(make_string_http: StringFactory) -> None:
    """"No edge at or above this threshold" is a real answer, never a failure (18.0)."""
    http, _router = make_string_http(routes(network_answer=json_response([])))
    assert network(http, [LRRK2_ID, SNCA_ID], required_score=900) == []
    assert experiments_only([]) == []


def test_an_empty_partner_list_at_http_200_is_an_answer(make_string_http: StringFactory) -> None:
    http, _router = make_string_http(routes(partners=json_response([])))
    assert interaction_partners(http, [LRRK2_ID]) == []


@pytest.mark.parametrize("route_key", [NETWORK_ROUTE, PARTNERS_ROUTE])
def test_strings_not_found_404_on_a_network_call_raises(
    make_string_http: StringFactory, route_key: str
) -> None:
    """An id STRING does not know is not "no interaction": the ids must come from resolution first."""
    http, _router = make_string_http(
        {**routes(), route_key: json_response({"Error": "not found"}, status=404)}
    )
    call = network if route_key == NETWORK_ROUTE else interaction_partners
    ids = [LRRK2_ID, SNCA_ID] if route_key == NETWORK_ROUTE else [LRRK2_ID]
    with pytest.raises(StringIdentifierNotFound, match="does not know"):
        call(http, ids)


def test_a_404_that_is_not_strings_own_shape_raises_a_request_failure(
    make_string_http: StringFactory,
) -> None:
    http, _router = make_string_http(
        routes(network_answer=httpx.Response(404, content=b"<html>Not Found</html>")),
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(LLMBadRequestError):
        network(http, [LRRK2_ID, SNCA_ID])


def test_the_network_call_sends_the_carriage_return_separator(make_string_http: StringFactory) -> None:
    http, router = make_string_http(routes(network_answer=json_response([live_row()])))

    network(http, [LRRK2_ID, SNCA_ID], required_score=400)

    sent = router.params[-1]
    assert sent["identifiers"] == f"{LRRK2_ID}\r{SNCA_ID}"
    assert sent["required_score"] == "400"
    assert sent["species"] == "9606"
    assert "%0D" in router.requests[-1].url.query.decode().upper()


def test_an_id_that_appears_in_no_edge_is_reported(
    make_string_http: StringFactory, caplog: pytest.LogCaptureFixture
) -> None:
    """"No edge at this threshold" and "STRING never looked at this protein" are different facts."""
    third = "9606.ENSP00000000233"
    http, _router = make_string_http(routes(network_answer=json_response([live_row()])))

    with caplog.at_level(logging.INFO, logger="bioagents.pathways.string_db"):
        network(http, [LRRK2_ID, SNCA_ID, third])

    assert any(third in record.getMessage() for record in caplog.records)


# ------------------------------------------------------ the experiments-only view (contract 18.2)


def test_experiments_only_keeps_escore_above_zero_and_keeps_the_text_mining_channel() -> None:
    """It filters, it does not re-score: a surviving edge still carries its tscore and its label."""
    zeros = {channel: 0.0 for channel in CHANNELS}
    text_mined = make_edge(**{**zeros, "tscore": 0.9}, score=0.9)
    mixed = make_edge()  # the live row: escore 0.802 and tscore 0.93
    experimental = make_edge(**{**zeros, "escore": 0.8}, score=0.8)

    kept = experiments_only([text_mined, mixed, experimental])

    assert kept == [mixed, experimental]
    assert kept[0].tscore == LIVE_TSCORE, "the text-mining channel is not stripped"
    assert kept[0].text_mining_driven is True, "and the label survives the filter"
    assert kept[0].channels == mixed.channels
    assert experiments_only([text_mined]) == []


def test_an_experiments_only_view_of_an_empty_or_all_zero_list() -> None:
    zeros = {channel: 0.0 for channel in CHANNELS}
    assert experiments_only([]) == []
    assert experiments_only([make_edge(**zeros, score=0.0)]) == []


# ------------------------------------------------------------------------ guards (rule 4, 18.2)


@pytest.mark.parametrize(
    "value", [-1, 1001, 10_000, 700.0, 0.5, True, False, "700", None, [700]]
)
def test_a_required_score_outside_0_1000_or_not_an_integer_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="required_score"):
        check_required_score(value)


@pytest.mark.parametrize("value", [0, 1, 400, 700, 1000])
def test_a_required_score_inside_the_range_is_accepted(value: int) -> None:
    assert check_required_score(value) == value


@pytest.mark.parametrize("value", [0, -1, 51, 1000, 20.5, True, "20", None])
def test_a_limit_over_50_or_not_an_integer_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="limit"):
        check_limit(value)


@pytest.mark.parametrize("value", [1, 20, 50])
def test_a_limit_inside_the_range_is_accepted(value: int) -> None:
    assert check_limit(value) == value


@pytest.mark.parametrize("value", [10090, 7227, 0, -9606, True, False, None, "9606", 9606.0])
def test_a_non_human_species_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="species must be 9606"):
        check_species(value)


def test_human_is_accepted() -> None:
    assert check_species(9606) == 9606


@pytest.mark.parametrize(
    "identifier",
    [
        "LRRK2\rSNCA",  # the separator itself: it would smuggle in a second identifier
        "LRRK2\nSNCA",
        "LRRK2%0DSNCA",  # the encoded separator
        "LRRK2 SNCA",
        "LRRK2&species=10090",  # a second query parameter
        "LRRK2?limit=50",
        "LRRK2#frag",
        "LRRK2,SNCA",
        "-LRRK2",
        "",  # nothing left after stripping: no identifier was given
        "x" * 101,
    ],
)
def test_an_identifier_that_could_smuggle_a_second_one_is_refused_not_repaired(
    identifier: str,
) -> None:
    with pytest.raises(ValueError, match="not a usable identifier|no identifier was given"):
        check_identifiers([identifier])


@pytest.mark.parametrize("identifier", ["LRRK2\r", "\rLRRK2", " LRRK2 ", "\tLRRK2\n"])
def test_a_separator_around_an_identifier_is_trimmed_and_cannot_add_a_second_one(
    identifier: str,
) -> None:
    """Whitespace at the ends is trimmed; what is refused is a separator *between* two identifiers.

    The result is still a single identifier, so nothing can be smuggled in; the test above covers the
    interior case, which is the one that could.
    """
    assert check_identifiers([identifier]) == ["LRRK2"]


def test_the_separator_never_reaches_the_wire(make_string_http: StringFactory) -> None:
    http, router = make_string_http(
        routes(resolve=string_ids_handler({"LRRK2": LRRK2_ID}), network_answer=json_response([]))
    )
    with pytest.raises(ValueError, match="not a usable identifier"):
        resolve_string_ids(http, ["LRRK2\rSNCA"])
    with pytest.raises(ValueError, match="not a usable identifier"):
        network(http, [f"{LRRK2_ID}\r{SNCA_ID}", SNCA_ID])
    assert router.requests == []


@pytest.mark.parametrize("values", ["LRRK2", 7, None, {"a": 1}])
def test_a_single_string_is_not_a_list_of_identifiers(values: Any) -> None:
    with pytest.raises(ValueError, match="must be a sequence of strings|no identifier was given"):
        check_identifiers(values)


def test_a_non_string_identifier_is_refused() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        check_identifiers([LRRK2_ID, 9606])


def test_identifiers_are_de_duplicated_and_capped() -> None:
    assert check_identifiers([LRRK2_ID, LRRK2_ID, SNCA_ID]) == [LRRK2_ID, SNCA_ID]
    with pytest.raises(ValueError, match="at most 100"):
        check_identifiers([f"9606.ENSP{index:08d}" for index in range(101)])


def test_resolved_ids_pass_the_id_check() -> None:
    assert check_string_ids([LRRK2_ID, SNCA_ID]) == [LRRK2_ID, SNCA_ID]


def test_a_rejected_argument_never_reaches_the_transport(make_string_http: StringFactory) -> None:
    http, router = make_string_http(
        routes(network_answer=json_response([live_row()]), partners=json_response([live_row()]))
    )
    with pytest.raises(ValueError, match="required_score"):
        network(http, [LRRK2_ID, SNCA_ID], required_score=1001)
    with pytest.raises(ValueError, match="limit"):
        interaction_partners(http, [LRRK2_ID], limit=51)
    with pytest.raises(ValueError, match="required_score"):
        interaction_partners(http, [LRRK2_ID], required_score=-5)
    assert router.requests == []
