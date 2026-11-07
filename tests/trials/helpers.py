"""Offline doubles for agent 14's pieces 7.7-7.9 (contract 18.0, 18.7, 18.8, 18.9).

Nothing here touches the network, a database, a model or a key:

* `CtApi` is an in-memory ClinicalTrials.gov API v2 behind `httpx.MockTransport`, faithful to the three
  live behaviours the contract turns into rules (`countTotal` on the first page only, a `nextPageToken`
  even on the last page, `pageSize` capped at 1000) and with `/studies/{nct}` as a trap, because contract
  18.17 item 5 forbids that path.
* `record(...)` builds one raw registry record nested exactly as the API nests it, so the rows these
  tests drive the tools with go through the **real** parser. A fixture with the wrong keys would drop
  every row and make "no bad row survived" true and worthless (the wave 6 trap), so
  `tests/trials/test_landscape.py::TestTheFixtureIsReal` asserts the round trip.
* `study(...)` builds a parsed `Study` directly, for the arithmetic tests in piece 7.7 that have no
  business going through HTTP. pydantic rejects a misspelled field here, which is the same protection.

The timestamp and the enum values are the ones verified live on 2026-11-05 (contract 18.0, 18.6).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import httpx

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.retry import RetryPolicy
from bioagents.trials.ctgov import (
    DEFAULT_PAGE_SIZE,
    PAGE_SIZE_LIMIT,
    CtProvenance,
    CtVersion,
    Outcome,
    SecondaryId,
    Study,
    ctgov_http_client,
    parse_study,
)
from tests.genomics.helpers import Router, json_response

# --------------------------------------------------------------- facts verified live (contract 18.0/18.6)

API_VERSION = "2.0.5"
DATA_TIMESTAMP = "2026-11-04T10:00:04"
VERSION = CtVersion(api_version=API_VERSION, data_timestamp=DATA_TIMESTAMP)

AD_CONDITION = "Alzheimer Disease"
HEART_FAILURE = "Heart Failure"  # legitimate, in scope, and holds the `fail` stem (contract 18.21 item 2)

# Azeliragon's real `whyStopped`: it names safety only to deny it, and records an efficacy readout.
AZELIRAGON_WHY_STOPPED = "Not due to safety but due to a lack of efficacy at the 5 mg azeliragon dose."
# NCT00667810's real text; the safety sentence is negated.
NO_BENEFIT_WHY_STOPPED = (
    "The study showed no clinical benefit. This decision was not based on any new safety concerns."
)
# NCT03444870's real text; "safety" names what was measured, not what was found.
PREPLANNED_WHY_STOPPED = (
    "Terminated following results of a pre-planned analysis of the safety and efficacy of Gantenerumab."
)
SPONSOR_DECISION = "Sponsor Decision"

LIVE_STATUSES: tuple[tuple[str, str], ...] = (
    ("ACTIVE_NOT_RECRUITING", "Active, not recruiting"),
    ("COMPLETED", "Completed"),
    ("ENROLLING_BY_INVITATION", "Enrolling by invitation"),
    ("NOT_YET_RECRUITING", "Not yet recruiting"),
    ("RECRUITING", "Recruiting"),
    ("SUSPENDED", "Suspended"),
    ("TERMINATED", "Terminated"),
    ("WITHDRAWN", "Withdrawn"),
    ("AVAILABLE", "Available"),
    ("NO_LONGER_AVAILABLE", "No longer available"),
    ("TEMPORARILY_NOT_AVAILABLE", "Temporarily not available"),
    ("APPROVED_FOR_MARKETING", "Approved for marketing"),
    ("WITHHELD", "Withheld"),
    ("UNKNOWN", "Unknown status"),
)
LIVE_PHASES: tuple[tuple[str, str], ...] = (
    ("NA", "Not Applicable"),
    ("EARLY_PHASE1", "Early Phase 1"),
    ("PHASE1", "Phase 1"),
    ("PHASE2", "Phase 2"),
    ("PHASE3", "Phase 3"),
    ("PHASE4", "Phase 4"),
)
LIVE_AGENCY_CLASSES: tuple[tuple[str, str], ...] = (("INDUSTRY", "Industry"), ("NIH", "NIH"))
LIVE_STUDY_TYPES: tuple[tuple[str, str], ...] = (
    ("INTERVENTIONAL", "Interventional"),
    ("OBSERVATIONAL", "Observational"),
)


def enum_blocks(
    *,
    statuses: Sequence[tuple[str, str]] = LIVE_STATUSES,
    phases: Sequence[tuple[str, str]] = LIVE_PHASES,
) -> list[dict[str, Any]]:
    """The `/studies/enums` body: `{type, pieces, values: [{value, legacyValue}]}` blocks."""

    def block(name: str, pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
        return {
            "type": name,
            "pieces": [name],
            "values": [{"value": value, "legacyValue": label} for value, label in pairs],
        }

    return [
        block("Status", statuses),
        block("Phase", phases),
        block("AgencyClass", LIVE_AGENCY_CLASSES),
        block("StudyType", LIVE_STUDY_TYPES),
    ]


# --------------------------------------------------------------------------------- raw registry records


def record(
    nct_id: str,
    *,
    brief_title: str = "A Study of an Investigational Drug",
    overall_status: str = "COMPLETED",
    last_known_status: str | None = None,
    why_stopped: str | None = None,
    phases: Sequence[str] | None = ("PHASE2",),
    enrollment: tuple[int, str] | None = None,
    lead_sponsor: tuple[str, str] = ("Biogen", "INDUSTRY"),
    conditions: Sequence[str] = (AD_CONDITION,),
    interventions: Sequence[tuple[str, str]] = (("DRUG", "lecanemab"),),
    secondary_ids: Sequence[tuple[str, str]] = (),
    primary_outcomes: Sequence[Mapping[str, str]] = (),
    secondary_outcomes: Sequence[Mapping[str, str]] = (),
    has_results: bool = False,
    results_first_post_date: str | None = None,
) -> dict[str, Any]:
    """One raw `/studies` record, nested as the live API nests it (`hasResults` is top level)."""
    identification: dict[str, Any] = {
        "nctId": nct_id,
        "briefTitle": brief_title,
        "orgStudyIdInfo": {"id": "331-201"},
    }
    if secondary_ids:
        identification["secondaryIdInfos"] = [{"id": value, "type": kind} for value, kind in secondary_ids]
    status: dict[str, Any] = {
        "overallStatus": overall_status,
        "startDateStruct": {"date": "2021-06-28", "type": "ACTUAL"},
        "completionDateStruct": {"date": "2024-03-31", "type": "ACTUAL"},
    }
    if last_known_status is not None:
        status["lastKnownStatus"] = last_known_status
    if why_stopped is not None:
        status["whyStopped"] = why_stopped
    if results_first_post_date is not None:
        status["resultsFirstPostDateStruct"] = {"date": results_first_post_date}
    design: dict[str, Any] = {
        "studyType": "INTERVENTIONAL",
        "designInfo": {"primaryPurpose": "TREATMENT", "allocation": "RANDOMIZED"},
    }
    if phases is not None:
        design["phases"] = list(phases)
    if enrollment is not None:
        design["enrollmentInfo"] = {"count": enrollment[0], "type": enrollment[1]}
    protocol: dict[str, Any] = {
        "identificationModule": identification,
        "statusModule": status,
        "designModule": design,
        "sponsorCollaboratorsModule": {
            "leadSponsor": {"name": lead_sponsor[0], "class": lead_sponsor[1]},
        },
        "armsInterventionsModule": {
            "interventions": [{"type": kind, "name": name} for kind, name in interventions]
        },
        "outcomesModule": {
            "primaryOutcomes": [dict(row) for row in primary_outcomes],
            "secondaryOutcomes": [dict(row) for row in secondary_outcomes],
        },
        "conditionsModule": {"conditions": list(conditions)},
    }
    return {"protocolSection": protocol, "hasResults": has_results}


def nct_of(raw: Mapping[str, Any]) -> str:
    """The NCT id of a raw record, for the in-memory `filter.ids` lookup."""
    section = raw.get("protocolSection") or {}
    return str((section.get("identificationModule") or {}).get("nctId") or "")


def status_of(raw: Mapping[str, Any]) -> str:
    """The registry status of a raw record, for the in-memory `filter.overallStatus`."""
    section = raw.get("protocolSection") or {}
    return str((section.get("statusModule") or {}).get("overallStatus") or "").upper()


def phases_of(raw: Mapping[str, Any]) -> set[str]:
    """The structured phases of a raw record, for the in-memory `filter.advanced=AREA[Phase]X`."""
    section = raw.get("protocolSection") or {}
    phases = (section.get("designModule") or {}).get("phases") or []
    return {str(phase).upper() for phase in phases}


def parsed(raw: Mapping[str, Any]) -> Study:
    """`parse_study` with the None case asserted away."""
    out = parse_study(raw, VERSION)
    assert out is not None, "the fixture record was rejected by the real parser"
    return out


# ------------------------------------------------------------------- parsed records for the arithmetic


def study(
    nct_id: str = "NCT10000001",
    *,
    overall_status: str = "COMPLETED",
    why_stopped: str | None = None,
    last_known_status: str | None = None,
    phases: Sequence[str] = ("PHASE2",),
    has_results: bool = False,
    enrollment_count: int | None = None,
    enrollment_type: str | None = None,
    lead_sponsor: str = "Biogen",
    lead_sponsor_class: str | None = "INDUSTRY",
    secondary_ids: Sequence[str] = (),
    brief_title: str = "A Study of an Investigational Drug",
    primary_outcomes: Sequence[tuple[str, str]] = (),
    data_timestamp: str = DATA_TIMESTAMP,
) -> Study:
    """One parsed `Study`, for the piece 7.7 arithmetic (no HTTP, every field name type-checked)."""
    return Study(
        nct_id=nct_id,
        brief_title=brief_title,
        overall_status=overall_status,
        last_known_status=last_known_status,
        why_stopped=why_stopped,
        phases=tuple(phases),
        has_results=has_results,
        enrollment_count=enrollment_count,
        enrollment_type=enrollment_type,
        lead_sponsor=lead_sponsor,
        lead_sponsor_class=lead_sponsor_class,
        secondary_ids=tuple(SecondaryId(id=value, type="OTHER") for value in secondary_ids),
        primary_outcomes=tuple(
            Outcome(measure=measure, time_frame=frame) for measure, frame in primary_outcomes
        ),
        data_timestamp=data_timestamp,
        api_version=API_VERSION,
    )


def provenance(
    *,
    condition: str = AD_CONDITION,
    total_count: int | None = 4336,
    returned: int = 4,
    truncated: bool = False,
    data_timestamp: str = DATA_TIMESTAMP,
) -> CtProvenance:
    """A `CtProvenance` as `_search` builds one, for the coverage sentence."""
    return CtProvenance(
        url="https://clinicaltrials.gov/api/v2/studies",
        query={"query.cond": condition, "fields": "NCTId,OverallStatus"},
        total_count=total_count,
        returned=returned,
        truncated=truncated,
        pages_read=1,
        api_version=API_VERSION,
        data_timestamp=data_timestamp,
        retrieved_at="2026-11-06T09:00:00+00:00",
    )


# --------------------------------------------------------------------------------- the in-memory API

_AUTO = object()


class CtApi:
    """An in-memory ClinicalTrials.gov API v2: `/version`, `/studies/enums` and `/studies` with paging.

    `countTotal=true` is honoured on the first page only, a `nextPageToken` comes back even on the last
    page, and `pageSize` is capped: all three are live behaviours (contract 18.6). `/studies/{nct}` fails
    the test, because contract 18.17 item 5 forbids that route.
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]] = (),
        *,
        by_condition: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        total: Any = _AUTO,
        version: Mapping[str, Any] | None = None,
        enums: Any = None,
        token_on_last_page: bool = True,
        page_size_cap: int = PAGE_SIZE_LIMIT,
    ) -> None:
        self.rows = [dict(row) for row in rows]
        self.by_condition = {
            name: [dict(row) for row in group] for name, group in (by_condition or {}).items()
        }
        self.total = total
        self.version = (
            dict(version)
            if version is not None
            else {"apiVersion": API_VERSION, "dataTimestamp": DATA_TIMESTAMP}
        )
        self.enums = enum_blocks() if enums is None else enums
        self.token_on_last_page = token_on_last_page
        self.page_size_cap = page_size_cap
        self.studies_params: list[dict[str, str]] = []
        self.version_calls = 0
        self.enum_calls = 0
        self._offsets: dict[str | None, int] = {None: 0}

    @property
    def all_rows(self) -> list[dict[str, Any]]:
        """Every record the registry holds, whatever condition it is filed under."""
        out = list(self.rows)
        for group in self.by_condition.values():
            out.extend(group)
        return out

    def _version(self, _request: httpx.Request) -> httpx.Response:
        self.version_calls += 1
        return json_response(self.version)

    def _enums(self, _request: httpx.Request) -> httpx.Response:
        self.enum_calls += 1
        return json_response(self.enums)

    def _studies(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.studies_params.append(params)
        wanted = params.get("filter.ids")
        if wanted:
            ids = set(wanted.split("|"))
            rows = [row for row in self.all_rows if nct_of(row) in ids]
        else:
            condition = params.get("query.cond")
            rows = (
                list(self.by_condition[condition])
                if condition is not None and condition in self.by_condition
                else list(self.rows)
            )
        statuses = params.get("filter.overallStatus")
        if statuses:
            wanted_statuses = {token.strip().upper() for token in statuses.split("|") if token.strip()}
            rows = [row for row in rows if status_of(row) in wanted_statuses]
        advanced = params.get("filter.advanced") or ""
        if advanced.startswith("AREA[Phase]"):
            phase = advanced.removeprefix("AREA[Phase]").strip().upper()
            rows = [row for row in rows if phase in phases_of(row)]
        size = min(int(params.get("pageSize", DEFAULT_PAGE_SIZE)), self.page_size_cap)
        start = self._offsets.get(params.get("pageToken"), 0)
        page = rows[start : start + size]
        body: dict[str, Any] = {"studies": page}
        if params.get("countTotal") == "true":
            total = len(rows) if self.total is _AUTO else self.total
            if total is not None:
                body["totalCount"] = total
        if self.token_on_last_page or start + len(page) < len(rows):
            token = f"token-{start + len(page)}"
            self._offsets[token] = start + len(page)
            body["nextPageToken"] = token
        return json_response(body)

    @staticmethod
    def _single_study(_request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            "GET /api/v2/studies/{nct} answers HTTP 404 with a plain-text body for an unknown id, which "
            "cannot be told apart from a failure; contract 18.17 item 5 requires filter.ids instead"
        )

    def router(self, **kwargs: Any) -> Router:
        """A Router over the three endpoints plus the `/studies/{nct}` trap, in match order."""
        return Router(
            {
                "clinicaltrials.gov/api/v2/version": self._version,
                "clinicaltrials.gov/api/v2/studies/enums": self._enums,
                "clinicaltrials.gov/api/v2/studies/NCT": self._single_study,
                "clinicaltrials.gov/api/v2/studies": self._studies,
            },
            **kwargs,
        )


def ct_client(handler: Any, **kwargs: Any) -> GenomicsHTTPClient:
    """A ctgov client wired to a MockTransport: no cache, no spacing, no real sleeping."""
    kwargs.setdefault("min_interval_s", 0.0)
    kwargs.setdefault("retry", RetryPolicy(max_attempts=2, base_delay_s=1.0))
    return ctgov_http_client(
        None,
        transport=httpx.MockTransport(handler),
        sleep=lambda _seconds: None,
        clock=lambda: 0.0,
        rng=lambda: 0.5,
        **kwargs,
    )


def clients(handler: Any, **kwargs: Any) -> Iterator[GenomicsHTTPClient]:
    """`ct_client` as a generator, so a fixture can close the pool afterwards."""
    client = ct_client(handler, **kwargs)
    try:
        yield client
    finally:
        client.close()


def deny_network(monkeypatch: Any) -> None:
    """Safety net: a real socket in a trials test fails instead of reaching clinicaltrials.gov."""
    import socket

    def deny(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a trials test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


Handler = Callable[[httpx.Request], httpx.Response]
