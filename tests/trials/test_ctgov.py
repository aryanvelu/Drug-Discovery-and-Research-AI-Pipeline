"""Agent 14's data layer: **a registry record is not a result** (contract 18.0, 18.6, 18.17 item 5).

Written from the contract and `research/04-targets-pathways-trials-patents.md` (agent 14), not from the
implementation's wording. What is attacked here, in order of what it would cost if it broke:

1. **No statement helper may turn a registry field into a result.** "failed", "ineffective", "was safe",
   "succeeded", "worked", "proved" are refused in prose this code writes, while the registry's *own*
   `whyStopped` text survives as an attributed quote. That exemption-versus-claim boundary is the shape of
   the bug wave 6 fixed (contract 16.14: a double-quote exemption let a fabricated claim through a guard),
   so it is probed from both sides here.
2. **An abbreviation is refused as a condition**, with the full term named, because `query.cond=ALS` answers
   with records about other diseases while looking like a successful search (`research/04`, verified live).
   `HIV`, `AIDS` and `COVID-19` *are* the full name and are accepted, and `check_intervention` must not
   apply the rule at all: drug codes legitimately read as `BIIB122`.
3. **`status` and `phase` are validated against the enums fetched live from `/studies/enums`**, never a
   hand-written list, and a refusal names the registry's current values.
4. **`NA` is a recorded value, not a phase**, read only from `designModule.phases` and never from a title; a
   record with no phases at all is a different answer from one recording `NA`.
5. **Absence is an answer, not a failure**: `totalCount` 0 is a page with a not-found note, `get_study` on an
   unknown id is `None`, and `/studies/{nct}` is never called (it answers 404 with a plain-text body, which
   cannot be told from a real failure -- contract 18.17 item 5). A trap route fails any test that calls it.
6. **Paging truncation is decided by the total, not by the token**: the registry hands out a
   `nextPageToken` even on the last page. The builder hit this as a real bug; it is pinned here.
7. **Provenance carries the exact query sent, `totalCount`, `dataTimestamp`, `api_version` and tier
   `database`** -- and the version and the enums are never served from the disk cache, because a cached
   timestamp would be a lie about how old the data is.

No network: every request goes through `httpx.MockTransport`, a socket guard makes a real connection fail
loudly, and the clock and sleep are injected so the one-request-per-second spacing and the exponential
backoff can be asserted exactly. There is no LLM and no database in this layer, so neither is mocked.
"""
from __future__ import annotations

import re
import socket
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache, cache_key
from bioagents.llm.errors import LLMServerError, LLMTimeoutError
from bioagents.llm.retry import RetryPolicy
from bioagents.trials import (
    ACCEPTED_CONDITION_ACRONYMS,
    BANNED_WORDS_RE,
    CONDITION_ABBREVIATIONS,
    COVERAGE_NOTE,
    CTGOV_HOSTS,
    CTGOV_LICENCE,
    CTGOV_MIN_INTERVAL_S,
    CTGOV_NOTES,
    CTGOV_SOURCE,
    DATABASE_TIER,
    DEFAULT_PAGE_SIZE,
    ENUMS_URL,
    MAX_STUDIES,
    NOT_FOUND_NOTE,
    PAGE_SIZE_LIMIT,
    PARTIAL_LIST_NOTE,
    PHASE_NOTE,
    REGISTRY_NOTE,
    SEARCH_FIELDS,
    STUDIES_URL,
    STUDY_FIELDS,
    VERSION_URL,
    CtVersion,
    Study,
    StudyEnums,
    TrialsQueryError,
    banned_words,
    check_condition,
    check_intervention,
    check_max_studies,
    check_nct_id,
    check_phase,
    check_status,
    checked_statement,
    coverage_statement,
    ct_data_version,
    ctgov_http_client,
    enrolment_statement,
    get_study,
    get_study_page,
    parse_study,
    phase_statement,
    quoted,
    registry_status_statement,
    results_statement,
    search_studies,
    study_enums,
)

from tests.genomics.helpers import Router, json_response

# --------------------------------------------------------------------- facts verified live (contract 18.6)

API_VERSION = "2.0.5"
DATA_TIMESTAMP = "2026-11-04T10:00:04"
AD_CONDITION = "Alzheimer Disease"

# BIIB122 / LRRK2: a real terminated record whose `whyStopped` says nothing (`research/04`, verified live).
BIIB122_NCT = "NCT05418673"
SPONSOR_DECISION = "Sponsor Decision"
# Azeliragon's real `whyStopped` text. It contains "efficacy": it must survive as a quotation and must not
# be sayable as our own sentence (contract 18.0, "a registry record is not a result").
AZELIRAGON_NCT = "NCT02080364"
AZELIRAGON_WHY_STOPPED = "Not due to safety but due to a lack of efficacy at the 5 mg azeliragon dose."

FIXED_NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)

#: `/studies/enums` as the registry publishes it: 14 Status values, 6 Phase values (contract 18.6).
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
    ("EXPANDED_ACCESS", "Expanded Access"),
)


def enum_blocks(
    *,
    statuses: Sequence[tuple[str, str]] = LIVE_STATUSES,
    phases: Sequence[tuple[str, str]] = LIVE_PHASES,
    agency: Sequence[tuple[str, str]] = LIVE_AGENCY_CLASSES,
    study_types: Sequence[tuple[str, str]] = LIVE_STUDY_TYPES,
) -> list[dict[str, Any]]:
    """The `/studies/enums` body: a list of `{type, pieces, values: [{value, legacyValue}]}` blocks."""

    def block(name: str, pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
        return {
            "type": name,
            "pieces": [name],
            "values": [{"value": value, "legacyValue": label} for value, label in pairs],
        }

    return [
        block("Status", statuses),
        block("Phase", phases),
        block("AgencyClass", agency),
        block("StudyType", study_types),
    ]


# ------------------------------------------------------------------------------------- raw registry records


def raw_study(
    nct_id: str = BIIB122_NCT,
    *,
    brief_title: str = "A Study of BIIB122 in Participants With Parkinson Disease",
    overall_status: str = "TERMINATED",
    last_known_status: str | None = None,
    why_stopped: str | None = SPONSOR_DECISION,
    phases: Sequence[str] | None = ("PHASE3",),
    study_type: str = "INTERVENTIONAL",
    enrollment: tuple[int, str] | None = (640, "ACTUAL"),
    lead_sponsor: tuple[str, str] = ("Biogen", "INDUSTRY"),
    collaborators: Sequence[tuple[str, str]] = (),
    conditions: Sequence[str] = ("Parkinson Disease",),
    interventions: Sequence[tuple[str, str]] = (("DRUG", "BIIB122"),),
    primary_outcomes: Sequence[Mapping[str, str]] = (),
    secondary_ids: Sequence[tuple[str, str]] = (),
    has_results: bool | None = False,
    results_first_post_date: str | None = None,
    has_results_inside_protocol: bool = False,
) -> dict[str, Any]:
    """One raw `/studies` record, nested exactly as the API nests it (contract 18.6, verified live).

    `hasResults` is a **top-level** field of each study, not part of `protocolSection`;
    `has_results_inside_protocol` puts it in the wrong place on purpose, to prove the parser reads the
    right one.
    """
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
        "primaryCompletionDateStruct": {"date": "2024-01-15", "type": "ACTUAL"},
        "completionDateStruct": {"date": "2024-03-31", "type": "ACTUAL"},
        "studyFirstPostDateStruct": {"date": "2022-06-14"},
        "lastUpdatePostDateStruct": {"date": "2026-10-02"},
    }
    if last_known_status is not None:
        status["lastKnownStatus"] = last_known_status
    if why_stopped is not None:
        status["whyStopped"] = why_stopped
    if results_first_post_date is not None:
        status["resultsFirstPostDateStruct"] = {"date": results_first_post_date}
    design: dict[str, Any] = {
        "studyType": study_type,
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
            "collaborators": [{"name": name, "class": kind} for name, kind in collaborators],
        },
        "armsInterventionsModule": {
            "interventions": [{"type": kind, "name": name} for kind, name in interventions]
        },
        "outcomesModule": {"primaryOutcomes": [dict(row) for row in primary_outcomes]},
        "conditionsModule": {"conditions": list(conditions)},
    }
    record: dict[str, Any] = {"protocolSection": protocol}
    if has_results_inside_protocol:
        protocol["hasResults"] = True
    elif has_results is not None:
        record["hasResults"] = has_results
    return record


def nct_of(record: Mapping[str, Any]) -> str:
    """The NCT id of a raw record, for the in-memory `filter.ids` lookup."""
    section = record.get("protocolSection") or {}
    return str((section.get("identificationModule") or {}).get("nctId") or "")


def ad_rows(count: int, *, phases: Sequence[str] = ("NA",)) -> list[dict[str, Any]]:
    """`count` Alzheimer records, numbered so a page boundary is visible in the ids."""
    return [
        raw_study(
            f"NCT{10_000_000 + index:08d}",
            brief_title=f"Alzheimer study {index}",
            overall_status="COMPLETED",
            why_stopped=None,
            phases=phases,
            conditions=(AD_CONDITION,),
        )
        for index in range(count)
    ]


# ------------------------------------------------------------------------------------- the in-memory API

_AUTO = object()


class CtGovApi:
    """An in-memory ClinicalTrials.gov API v2: `/version`, `/studies/enums` and `/studies` with paging.

    Deliberately faithful to the three live behaviours the contract turns into rules:

    * `countTotal=true` is honoured on the **first page only** (page 2 carries no `totalCount`);
    * a `nextPageToken` comes back **even on the last page**;
    * `pageSize` is silently capped at 1000.

    `/studies/{nct}` is a trap: any request to it fails the test, because contract 18.17 item 5 forbids
    that path (it answers 404 with a plain-text body, indistinguishable from a real failure).
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]] = (),
        *,
        total: Any = _AUTO,
        version: Mapping[str, Any] | None = None,
        enums: Any = None,
        token_on_last_page: bool = True,
        page_size_cap: int = PAGE_SIZE_LIMIT,
    ) -> None:
        self.rows = [dict(row) for row in rows]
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

    def _version(self, request: httpx.Request) -> httpx.Response:
        self.version_calls += 1
        return json_response(self.version)

    def _enums(self, request: httpx.Request) -> httpx.Response:
        self.enum_calls += 1
        return json_response(self.enums)

    def _studies(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.studies_params.append(params)
        rows = list(self.rows)
        wanted = params.get("filter.ids")
        if wanted:
            ids = set(wanted.split("|"))
            rows = [row for row in rows if nct_of(row) in ids]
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
    def _single_study(request: httpx.Request) -> httpx.Response:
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


class FakeTime:
    """Injectable clock and sleep: sleeping advances the clock instantly and is recorded."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket in a trials test fails instead of reaching clinicaltrials.gov."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a trials test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def make_http(fake_time: FakeTime) -> Iterator[Callable[..., GenomicsHTTPClient]]:
    """Factory: make_http(handler, **kwargs) -> a ctgov client that can only talk to that handler."""
    created: list[GenomicsHTTPClient] = []

    def _make(handler: Any, **kwargs: Any) -> GenomicsHTTPClient:
        kwargs.setdefault("min_interval_s", 0.0)
        kwargs.setdefault("retry", RetryPolicy(max_attempts=2, base_delay_s=1.0))
        client = ctgov_http_client(
            kwargs.pop("cache", None),
            transport=httpx.MockTransport(handler),
            sleep=fake_time.sleep,
            clock=fake_time.clock,
            rng=lambda: 0.5,  # jitter factor exactly 1.0, so a delay is base * 2 ** (retry - 1)
            **kwargs,
        )
        created.append(client)
        return client

    yield _make
    for client in created:
        client.close()


@pytest.fixture
def api() -> CtGovApi:
    """The registry seeded with three Alzheimer records and the BIIB122 record."""
    return CtGovApi([*ad_rows(3), raw_study()])


@pytest.fixture
def router(api: CtGovApi) -> Router:
    return api.router()


@pytest.fixture
def http(make_http: Callable[..., GenomicsHTTPClient], router: Router) -> GenomicsHTTPClient:
    return make_http(router)


@pytest.fixture
def enums(http: GenomicsHTTPClient) -> StudyEnums:
    return study_enums(http)


@pytest.fixture
def version() -> CtVersion:
    return CtVersion(api_version=API_VERSION, data_timestamp=DATA_TIMESTAMP)


def study_from(record: Mapping[str, Any], version: CtVersion) -> Study:
    """`parse_study` with the None case asserted away, so a test body stays readable."""
    study = parse_study(record, version)
    assert study is not None
    return study


def quoted_spans(text: str) -> list[str]:
    """The double-quoted spans of a statement: the only places registry text may be copied verbatim."""
    return [match[1:-1] for match in re.findall(r'"[^"\n]*"', text)]


# =====================================================================================================
# 1. A registry record is not a result (contract 18.0)
# =====================================================================================================

JUDGEMENTS = [
    "The drug failed in this trial.",
    "The treatment was ineffective.",
    "The drug was safe at every dose.",
    "The trial succeeded.",
    "The intervention worked.",
    "This proved the hypothesis.",
    "The readout is proof of benefit.",
    "The result was validated by the sponsor.",
    "The trial confirmed the mechanism.",
    "The drug is effective in early disease.",
    "A terminated status establishes that the compound is unsafe.",
    "The dose caused the stop.",
    "The compound is non-toxic.",
    "It was well-tolerated across the cohort.",
    "The programme is a success.",
    "Recruitment failure stopped the study.",
]


@pytest.mark.parametrize("statement", JUDGEMENTS)
def test_a_judgement_about_a_trial_is_refused(statement: str) -> None:
    """Contract 18.0: never "the drug failed", "was ineffective", "was safe", "the trial succeeded"."""
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(statement)
    assert banned_words(statement), "the check must be able to name what it refused"


def test_the_refusal_names_the_word_it_found() -> None:
    """A refusal a human cannot act on gets switched off, so the offending word is named (rule 6)."""
    with pytest.raises(ValueError) as caught:
        checked_statement("The sponsor says the drug failed and was ineffective.")
    message = str(caught.value)
    assert "'failed'" in message and "'ineffective'" in message


def test_the_registry_statuses_stay_sayable() -> None:
    """TERMINATED, WITHDRAWN and SUSPENDED are the registry's own values and must not be banned."""
    for status in ("TERMINATED", "WITHDRAWN", "SUSPENDED", "UNKNOWN"):
        sentence = f"ClinicalTrials.gov record {BIIB122_NCT}: registry status {status}."
        assert checked_statement(sentence) == sentence


def test_the_whystopped_text_survives_as_an_attributed_quote(version: CtVersion) -> None:
    """The sponsor's own words are quoted and attributed, so a `whyStopped` may say "failed" (18.0)."""
    study = study_from(raw_study(why_stopped="Study failed to meet its primary endpoint."), version)
    sentence = registry_status_statement(study)
    assert "Study failed to meet its primary endpoint." in sentence
    assert "registry status TERMINATED" in sentence
    assert banned_words(sentence) == [], "a quoted registry field is the sponsor's claim, not ours"


def test_the_same_words_outside_the_quote_are_still_refused() -> None:
    """The exemption covers the quoted span only. This is the wave 6 bug shape (contract 16.14)."""
    attributed_claim = (
        f"ClinicalTrials.gov record {BIIB122_NCT} shows the drug failed; whyStopped text as "
        f'recorded: "Sponsor Decision".'
    )
    assert banned_words(attributed_claim) == ["failed"]
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(attributed_claim)


def test_a_quote_with_no_attribution_is_not_exempt() -> None:
    """Double quotes alone do not launder a judgement: the sentence must attribute itself to the registry."""
    assert banned_words('the sponsor wrote "Study failed to enrol"') == ["failed"]


def test_a_quote_may_not_span_a_newline() -> None:
    """A span broken across lines is not a quotation, so its words are read as ours."""
    text = f'ClinicalTrials.gov record {BIIB122_NCT}: "Study\nfailed to enrol".'
    assert banned_words(text) == ["failed"]


def test_the_azeliragon_whystopped_survives_verbatim(version: CtVersion) -> None:
    """The real text contains "efficacy" and must come through unaltered, attributed to the registry."""
    study = study_from(raw_study(AZELIRAGON_NCT, why_stopped=AZELIRAGON_WHY_STOPPED), version)
    sentence = registry_status_statement(study)
    assert AZELIRAGON_WHY_STOPPED in sentence
    assert quoted_spans(sentence) == [AZELIRAGON_WHY_STOPPED]
    assert "whyStopped text as recorded" in sentence
    assert "it is not a statement about what the trial showed" in sentence


def test_the_azeliragon_sentence_is_not_sayable_as_our_own() -> None:
    """Contract 18.0: a registry record is not a result, so this sentence may not be *ours*.

    Quoted and attributed it is the sponsor's words (the test above). Unquoted it is us reporting an
    efficacy readout out of a registry field, which is exactly what 18.0 forbids.
    """
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(AZELIRAGON_WHY_STOPPED)


def test_every_quoted_span_a_statement_emits_comes_from_the_record(
    version: CtVersion, enums: StudyEnums
) -> None:
    """The exemption is only honest if the quoted text really was copied out of a response.

    `banned_words` exempts any quoted span once the sentence attributes itself to the registry, so the
    guarantee that has to hold is that this module never quotes anything but a registry value.
    """
    study = study_from(
        raw_study(
            AZELIRAGON_NCT,
            why_stopped=AZELIRAGON_WHY_STOPPED,
            phases=("PHASE3", "NA"),
            enrollment=(880, "ESTIMATED"),
            has_results=True,
            results_first_post_date="2019-02-01",
        ),
        version,
    )
    from_record = {AZELIRAGON_WHY_STOPPED, *study.phases, *enums.labels.values()}
    for sentence in (
        registry_status_statement(study),
        phase_statement(study, enums),
        results_statement(study),
        enrolment_statement(study),
    ):
        for span in quoted_spans(sentence):
            assert span in from_record, f"{span!r} is not a value this record carries"


def test_the_banned_word_pattern_is_case_insensitive() -> None:
    assert banned_words("The drug FAILED.") == ["failed"]
    assert BANNED_WORDS_RE.search("Ineffective") is not None


# =====================================================================================================
# 2. Abbreviations are refused as a condition (contract 18.6)
# =====================================================================================================

CONTRACT_ABBREVIATIONS = ["ALS", "PD", "HD", "AD", "MS", "FTD"]


@pytest.mark.parametrize("abbreviation", sorted(CONDITION_ABBREVIATIONS))
def test_every_known_abbreviation_is_refused_and_names_its_full_term(abbreviation: str) -> None:
    """`query.cond=ALS` answers with other diseases while looking successful (`research/04`, live)."""
    with pytest.raises(TrialsQueryError) as caught:
        check_condition(abbreviation)
    message = str(caught.value)
    assert CONDITION_ABBREVIATIONS[abbreviation] in message, "the message must name the full term"
    assert "abbreviation" in message


@pytest.mark.parametrize("abbreviation", CONTRACT_ABBREVIATIONS)
def test_the_abbreviations_the_contract_names_are_refused(abbreviation: str) -> None:
    """Contract 18.6 names ALS, PD, HD, AD, MS "and friends" explicitly."""
    assert abbreviation in CONDITION_ABBREVIATIONS
    with pytest.raises(TrialsQueryError):
        check_condition(abbreviation)


@pytest.mark.parametrize(
    "value", ["als", "Als", "aLS", " ALS ", "ALS and frontotemporal dementia", "Early AD"]
)
def test_an_abbreviation_is_refused_wherever_it_sits(value: str) -> None:
    """Case and position do not change what the registry does with the token."""
    with pytest.raises(TrialsQueryError):
        check_condition(value)


@pytest.mark.parametrize("full_term", sorted(set(CONDITION_ABBREVIATIONS.values())))
def test_the_full_term_the_refusal_recommends_is_itself_accepted(full_term: str) -> None:
    """A refusal that sends the caller straight into a second refusal is not a usable guard."""
    assert check_condition(full_term) == full_term


@pytest.mark.parametrize("acronym", sorted(ACCEPTED_CONDITION_ACRONYMS))
def test_an_acronym_that_is_the_full_name_is_accepted(acronym: str) -> None:
    """HIV, AIDS and COVID-19 *are* the accepted name: there is no longer term to ask for (18.6)."""
    assert check_condition(acronym) == acronym


def test_the_three_the_contract_names_are_accepted() -> None:
    for acronym in ("HIV", "AIDS", "COVID-19"):
        assert acronym in ACCEPTED_CONDITION_ACRONYMS
        assert check_condition(acronym) == acronym
    assert check_condition("HIV-associated neurocognitive disorder") == (
        "HIV-associated neurocognitive disorder"
    )


@pytest.mark.parametrize("value", ["XYZ", "PSP2", "NDD"])
def test_an_unknown_short_all_caps_condition_is_refused(value: str) -> None:
    """A short all-caps condition is ambiguous in the condition search whether we know it or not."""
    with pytest.raises(TrialsQueryError, match="abbreviation"):
        check_condition(value)


@pytest.mark.parametrize(
    "value",
    [
        "AREA[Phase]PHASE3",
        '"Alzheimer Disease"',
        "Alzheimer*",
        "cond:Alzheimer",
        "Alzheimer~2",
        "Alzheimer AND <script>",
        "Alzheimer; drop",
        "EXPAND[Concept]Alzheimer",
    ],
)
def test_essie_syntax_and_quotes_are_refused_as_a_condition(value: str) -> None:
    """The model searches; it does not write query expressions (contract 18.6)."""
    with pytest.raises(TrialsQueryError):
        check_condition(value)


@pytest.mark.parametrize("value", ["", "   ", None, "\t\n"])
def test_an_empty_condition_is_refused(value: Any) -> None:
    with pytest.raises(TrialsQueryError, match="empty"):
        check_condition(value)


def test_an_over_long_condition_is_refused() -> None:
    with pytest.raises(TrialsQueryError, match="longer than"):
        check_condition("Alzheimer " * 40)


def test_whitespace_in_a_condition_is_collapsed() -> None:
    assert check_condition("  Alzheimer   Disease \n") == AD_CONDITION


@pytest.mark.parametrize(
    "value",
    [
        "Alzheimer Disease",
        "Parkinson's Disease",
        "Amyotrophic Lateral Sclerosis",
        "Dementia, Vascular",
        "Non-alcoholic Fatty Liver Disease",
        "Diabetes Mellitus, Type 2",
        "Lewy Body Disease (Diffuse)",
        "Alpha 1-Antitrypsin Deficiency",
    ],
)
def test_a_real_disease_name_is_accepted(value: str) -> None:
    """A guard that refuses honest disease names gets switched off."""
    assert check_condition(value) == value


# --------------------------------------------------------------- the rule does NOT apply to interventions


@pytest.mark.parametrize(
    "value", ["BIIB122", "LY3372689", "AD", "ALS", "PD", "ABBV-951", "Donepezil", "T2D"]
)
def test_an_intervention_may_look_like_an_abbreviation(value: str) -> None:
    """Drug codes really are short and upper-case, so the condition rule must not be shared (18.6)."""
    assert check_intervention(value) == value


def test_the_two_guards_disagree_on_purpose() -> None:
    """The same token is refused as a condition and accepted as an intervention."""
    with pytest.raises(TrialsQueryError):
        check_condition("PD")
    assert check_intervention("PD") == "PD"


@pytest.mark.parametrize("value", ["", "   ", None])
def test_an_empty_intervention_is_refused(value: Any) -> None:
    with pytest.raises(TrialsQueryError, match="empty"):
        check_intervention(value)


@pytest.mark.parametrize("value", ["AREA[Phase]PHASE3", '"BIIB122"', "BIIB122*", "intr:BIIB122"])
def test_essie_syntax_is_refused_as_an_intervention(value: str) -> None:
    with pytest.raises(TrialsQueryError):
        check_intervention(value)


def test_an_over_long_intervention_is_refused() -> None:
    with pytest.raises(TrialsQueryError, match="longer than"):
        check_intervention("BIIB122 " * 40)


# =====================================================================================================
# 3. status and phase come from the live enums (contract 18.6)
# =====================================================================================================


def test_the_enums_are_fetched_from_the_registry(http: GenomicsHTTPClient, api: CtGovApi) -> None:
    loaded = study_enums(http)
    assert api.enum_calls == 1
    assert loaded.statuses == tuple(value for value, _ in LIVE_STATUSES)
    assert loaded.phases == tuple(value for value, _ in LIVE_PHASES)
    assert loaded.labels["NA"] == "Not Applicable"
    assert loaded.labels["PHASE3"] == "Phase 3"


def test_the_enums_are_fetched_once_per_client(http: GenomicsHTTPClient, api: CtGovApi) -> None:
    study_enums(http)
    study_enums(http)
    assert api.enum_calls == 1
    study_enums(http, refresh=True)
    assert api.enum_calls == 2


def test_the_allowed_values_are_whatever_the_registry_publishes_today(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """The proof that no list is hard-coded: a drifted enum response changes what is accepted.

    `SUSPENDED` and `PHASE4` are real values today. Serve a registry that no longer publishes them and
    publishes `PAUSED` and `PHASE5` instead, and the validation must follow the registry, not us.
    """
    drifted = enum_blocks(
        statuses=(("PAUSED", "Paused"), ("COMPLETED", "Completed")),
        phases=(("NA", "Not Applicable"), ("PHASE5", "Phase 5")),
    )
    http = make_http(CtGovApi(enums=drifted).router())
    loaded = study_enums(http)
    assert check_status("PAUSED", loaded) == ("PAUSED",)
    assert check_phase("PHASE5", loaded) == "PHASE5"
    with pytest.raises(TrialsQueryError, match="not a ClinicalTrials.gov status"):
        check_status("SUSPENDED", loaded)
    with pytest.raises(TrialsQueryError, match="not a ClinicalTrials.gov phase"):
        check_phase("PHASE4", loaded)


@pytest.mark.parametrize(
    "payload", [[], {"not": "a list"}, "enums", None]
)
def test_an_unreadable_enum_response_stops_the_query(
    make_http: Callable[..., GenomicsHTTPClient], payload: Any
) -> None:
    """Falling back to a hand-written list is the drift the contract forbids, so this is an error."""
    http = make_http(CtGovApi(enums=payload if payload is not None else []).router())
    with pytest.raises(ValueError, match="refusing to validate"):
        study_enums(http)


@pytest.mark.parametrize("blocks", [enum_blocks(statuses=()), enum_blocks(phases=())])
def test_an_enum_block_with_no_values_stops_the_query(
    make_http: Callable[..., GenomicsHTTPClient], blocks: Any
) -> None:
    http = make_http(CtGovApi(enums=blocks).router())
    with pytest.raises(ValueError, match="refusing to validate"):
        study_enums(http)


def test_a_bad_status_refusal_lists_the_registrys_current_values(enums: StudyEnums) -> None:
    with pytest.raises(TrialsQueryError) as caught:
        check_status("NOPE", enums)
    message = str(caught.value)
    for value in enums.statuses:
        assert value in message


def test_a_bad_phase_refusal_lists_the_registrys_current_values(enums: StudyEnums) -> None:
    with pytest.raises(TrialsQueryError) as caught:
        check_phase("PHASE7", enums)
    message = str(caught.value)
    for value in enums.phases:
        assert value in message


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("TERMINATED", ("TERMINATED",)),
        ("terminated", ("TERMINATED",)),
        ("Active, not recruiting", ("ACTIVE_NOT_RECRUITING",)),
        ("active_not_recruiting", ("ACTIVE_NOT_RECRUITING",)),
        (["TERMINATED", "WITHDRAWN"], ("TERMINATED", "WITHDRAWN")),
        (["TERMINATED", "terminated"], ("TERMINATED",)),
        ((), ()),
        (None, ()),
    ],
)
def test_status_normalisation(given: Any, expected: tuple[str, ...], enums: StudyEnums) -> None:
    """The registry's legacy label and its enum token mean the same thing; duplicates collapse."""
    assert check_status(given, enums) == expected


@pytest.mark.parametrize(
    ("given", "expected"),
    [("PHASE3", "PHASE3"), ("phase3", "PHASE3"), ("Phase 3", "PHASE3"), ("NA", "NA"), (None, None)],
)
def test_phase_normalisation(given: Any, expected: str | None, enums: StudyEnums) -> None:
    assert check_phase(given, enums) == expected


def test_a_phase_filter_takes_one_value(enums: StudyEnums) -> None:
    with pytest.raises(TrialsQueryError, match="one value"):
        check_phase(["PHASE2", "PHASE3"], enums)


def test_only_an_enum_token_can_reach_the_essie_phase_expression(
    http: GenomicsHTTPClient, api: CtGovApi, enums: StudyEnums
) -> None:
    """`filter.advanced` is the one Essie expression we send, so nothing unvalidated may enter it."""
    search_studies(http, condition=AD_CONDITION, phase="Phase 3", now=lambda: FIXED_NOW)
    assert api.studies_params[0]["filter.advanced"] == "AREA[Phase]PHASE3"
    with pytest.raises(TrialsQueryError):
        search_studies(http, condition=AD_CONDITION, phase="PHASE3]OR[AREA[Phase]PHASE1")


# =====================================================================================================
# 4. NA is a recorded value, never a phase; phases come only from designModule.phases
# =====================================================================================================


def test_na_is_accepted_as_a_filter(http: GenomicsHTTPClient, api: CtGovApi) -> None:
    """1,602 of 4,336 Alzheimer records record `NA`, so filtering for it is a real question (18.6)."""
    search_studies(http, condition=AD_CONDITION, phase="NA", now=lambda: FIXED_NOW)
    assert api.studies_params[0]["filter.advanced"] == "AREA[Phase]NA"


def test_na_is_never_reported_as_a_phase(version: CtVersion, enums: StudyEnums) -> None:
    study = study_from(raw_study(phases=("NA",)), version)
    assert study.phases == ("NA",)
    assert study.phase_not_applicable is True
    assert study.declared_phases == ()
    sentence = phase_statement(study, enums)
    assert "Not Applicable" in sentence
    assert "it is not a phase" in sentence
    assert "declares" not in sentence
    for phase in ("PHASE1", "PHASE3", "Phase 1", "Phase 3"):
        assert phase not in sentence


def test_no_phases_at_all_is_a_different_answer_from_na(
    version: CtVersion, enums: StudyEnums
) -> None:
    """PHASE_NOTE: `NA` is a recorded value, not missing data. The two answers must not merge."""
    recorded_na = study_from(raw_study(phases=("NA",)), version)
    nothing = study_from(raw_study(phases=None), version)
    assert nothing.phases == ()
    assert nothing.phase_not_applicable is False
    na_sentence = phase_statement(recorded_na, enums)
    empty_sentence = phase_statement(nothing, enums)
    assert na_sentence != empty_sentence
    assert "no value in its structured phase field" in empty_sentence
    assert "recorded value, not missing data" in na_sentence
    assert "recorded value, not missing data" not in empty_sentence


def test_a_declared_phase_is_reported_with_the_registrys_own_label(
    version: CtVersion, enums: StudyEnums
) -> None:
    study = study_from(raw_study(phases=("PHASE2", "PHASE3")), version)
    assert study.declared_phases == ("PHASE2", "PHASE3")
    sentence = phase_statement(study, enums)
    assert '"Phase 2"' in sentence and '"Phase 3"' in sentence
    assert "designModule.phases" in sentence


def test_a_declared_phase_beside_na_mentions_the_placeholder(
    version: CtVersion, enums: StudyEnums
) -> None:
    study = study_from(raw_study(phases=("PHASE1", "NA")), version)
    assert study.declared_phases == ("PHASE1",)
    assert "placeholder 'NA'" in phase_statement(study, enums)


def test_the_phase_is_never_read_from_the_title(version: CtVersion, enums: StudyEnums) -> None:
    """PHASE_NOTE: "never from a title". A title saying Phase 3 over an `NA` record proves it."""
    record = raw_study(brief_title="A Phase 3, Randomized, Double-Blind Study of BIIB122", phases=("NA",))
    study = study_from(record, version)
    assert study.phases == ("NA",)
    assert study.declared_phases == ()
    assert "Phase 3" not in phase_statement(study, enums)


def test_a_title_cannot_supply_a_phase_when_the_field_is_absent(
    version: CtVersion, enums: StudyEnums
) -> None:
    study = study_from(raw_study(brief_title="A Phase 2 Study of Azeliragon", phases=None), version)
    assert study.phases == ()
    assert "Phase 2" not in phase_statement(study, enums)


def test_phase_note_states_the_rule() -> None:
    """Every page carries the note, so a caller cannot report a phase without the caveat (18.0)."""
    assert PHASE_NOTE in CTGOV_NOTES
    assert "designModule.phases" in PHASE_NOTE
    assert "never from a title" in PHASE_NOTE


# =====================================================================================================
# 5. Absence is an answer, not a failure (contract 18.1's rule, 18.6, 18.17 item 5)
# =====================================================================================================


def test_total_count_zero_is_a_real_answer(make_http: Callable[..., GenomicsHTTPClient]) -> None:
    http = make_http(CtGovApi([]).router())
    page = search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert page.studies == ()
    assert page.found is False
    assert page.total_count == 0
    assert page.truncated is False
    assert NOT_FOUND_NOTE in page.provenance.notes
    assert "not evidence that no such trial exists" in NOT_FOUND_NOTE


def test_a_found_page_carries_no_not_found_note(http: GenomicsHTTPClient) -> None:
    page = search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert page.found is True
    assert NOT_FOUND_NOTE not in page.provenance.notes


def test_get_study_returns_none_for_an_id_the_registry_does_not_hold(
    http: GenomicsHTTPClient, api: CtGovApi
) -> None:
    assert get_study(http, "NCT99999999") is None
    assert api.studies_params[-1]["filter.ids"] == "NCT99999999"


def test_get_study_never_uses_the_single_study_path(
    http: GenomicsHTTPClient, api: CtGovApi, router: Router
) -> None:
    """`/studies/{nct}` answers 404 with a plain-text body for an unknown id (contract 18.17 item 5)."""
    assert get_study(http, BIIB122_NCT) is not None
    assert get_study(http, "NCT99999999") is None
    for target in router.targets:
        assert not target.startswith("clinicaltrials.gov/api/v2/studies/NCT")
    assert all("filter.ids" in params for params in api.studies_params)


def test_the_single_study_path_is_a_trap(
    make_http: Callable[..., GenomicsHTTPClient], api: CtGovApi
) -> None:
    """Proof the trap works: reaching `/studies/{nct}` is an immediate failure, not a 404 we interpret."""
    http = make_http(api.router())
    with pytest.raises(AssertionError, match="filter.ids"):
        http.get_json(f"{STUDIES_URL}/{BIIB122_NCT}")


def test_get_study_page_for_an_unknown_id_is_an_empty_page(http: GenomicsHTTPClient) -> None:
    page = get_study_page(http, "NCT99999999", now=lambda: FIXED_NOW)
    assert page.studies == ()
    assert page.total_count == 0
    assert NOT_FOUND_NOTE in page.provenance.notes
    assert page.provenance.evidence_tier == DATABASE_TIER


def test_get_study_returns_the_whole_record(http: GenomicsHTTPClient, api: CtGovApi) -> None:
    study = get_study(http, BIIB122_NCT)
    assert study is not None
    assert study.nct_id == BIIB122_NCT
    assert study.overall_status == "TERMINATED"
    assert study.why_stopped == SPONSOR_DECISION
    assert study.data_timestamp == DATA_TIMESTAMP
    assert study.api_version == API_VERSION
    assert api.studies_params[-1]["fields"] == ",".join(STUDY_FIELDS)


def test_the_study_field_list_extends_the_search_field_list() -> None:
    """One record may be richer than a page of them, but never poorer (contract 18.6, `fields=`)."""
    assert set(SEARCH_FIELDS) <= set(STUDY_FIELDS)
    assert "PrimaryOutcomeMeasure" in STUDY_FIELDS
    assert "PrimaryOutcomeMeasure" not in SEARCH_FIELDS


def test_a_search_asks_only_for_the_compact_field_set(http: GenomicsHTTPClient, api: CtGovApi) -> None:
    """`fields=` is how the payload stays small (contract 18.6)."""
    search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert api.studies_params[0]["fields"] == ",".join(SEARCH_FIELDS)
    assert "WhyStopped" in SEARCH_FIELDS and "HasResults" in SEARCH_FIELDS


# =====================================================================================================
# 6. Paging: a nextPageToken even on the last page (the builder's real bug)
# =====================================================================================================


def test_a_token_on_the_last_page_does_not_mean_truncated(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """The registry hands out a `nextPageToken` even on the last page, so the total decides (18.6)."""
    http = make_http(CtGovApi(ad_rows(150), token_on_last_page=True).router())
    page = search_studies(http, condition=AD_CONDITION, max_studies=MAX_STUDIES, now=lambda: FIXED_NOW)
    assert len(page.studies) == 150
    assert page.total_count == 150
    assert page.truncated is False, "a token is not evidence that anything was left behind"
    assert PARTIAL_LIST_NOTE not in page.provenance.notes
    assert page.provenance.pages_read >= 2, "150 rows at 100 per page must really page"


def test_truncation_is_decided_by_the_total(make_http: Callable[..., GenomicsHTTPClient]) -> None:
    http = make_http(CtGovApi(ad_rows(150)).router())
    page = search_studies(http, condition=AD_CONDITION, max_studies=5, now=lambda: FIXED_NOW)
    assert len(page.studies) == 5
    assert page.total_count == 150
    assert page.truncated is True
    assert PARTIAL_LIST_NOTE in page.provenance.notes
    assert "not ruled out" in PARTIAL_LIST_NOTE


def test_count_total_is_asked_on_the_first_page_only(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """`countTotal=true` is honoured on the first page only (verified live), so it is sent once."""
    api = CtGovApi(ad_rows(150))
    http = make_http(api.router())
    search_studies(http, condition=AD_CONDITION, max_studies=MAX_STUDIES, now=lambda: FIXED_NOW)
    first, *rest = api.studies_params
    assert first["countTotal"] == "true"
    assert "pageToken" not in first
    assert rest, "150 rows must take more than one page"
    for params in rest:
        assert "countTotal" not in params
        assert params["pageToken"], "every page after the first is reached by pageToken"


def test_the_page_size_never_exceeds_what_is_still_wanted(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    api = CtGovApi(ad_rows(150))
    http = make_http(api.router())
    search_studies(http, condition=AD_CONDITION, max_studies=3, now=lambda: FIXED_NOW)
    assert api.studies_params[0]["pageSize"] == "3"


def test_the_page_size_stays_within_the_apis_own_cap(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """Asking for 1001 returns 1000 (verified live), so the client never asks for more."""
    api = CtGovApi(ad_rows(5))
    http = make_http(api.router())
    search_studies(http, condition=AD_CONDITION, max_studies=MAX_STUDIES, now=lambda: FIXED_NOW)
    for params in api.studies_params:
        assert int(params["pageSize"]) <= PAGE_SIZE_LIMIT


def test_max_studies_is_honoured_exactly(make_http: Callable[..., GenomicsHTTPClient]) -> None:
    http = make_http(CtGovApi(ad_rows(150)).router())
    page = search_studies(http, condition=AD_CONDITION, max_studies=7, now=lambda: FIXED_NOW)
    assert page.provenance.returned == 7
    assert len(page.studies) == 7


def test_without_a_total_the_token_is_the_only_signal_left(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """When the registry reports no `totalCount` the token decides, and errs towards "more exists"."""
    http = make_http(CtGovApi(ad_rows(150), total=None).router())
    page = search_studies(http, condition=AD_CONDITION, max_studies=MAX_STUDIES, now=lambda: FIXED_NOW)
    assert page.total_count is None
    assert page.truncated is True
    assert PARTIAL_LIST_NOTE in page.provenance.notes


def test_a_token_with_no_rows_does_not_loop_forever(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """An endless token is a registry bug we have to survive, not hang on."""
    http = make_http(CtGovApi(ad_rows(1), token_on_last_page=True).router())
    page = search_studies(http, condition=AD_CONDITION, max_studies=MAX_STUDIES, now=lambda: FIXED_NOW)
    assert len(page.studies) == 1
    assert page.provenance.pages_read <= 3


def test_a_last_page_token_costs_one_extra_empty_request(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """Behaviour worth knowing: because the token always comes back, a short page is followed by an
    empty one. At one request per second that is a wasted second per search; it is recorded here so a
    change in either direction is visible.
    """
    api = CtGovApi(ad_rows(2))
    http = make_http(api.router())
    page = search_studies(http, condition=AD_CONDITION, max_studies=MAX_STUDIES, now=lambda: FIXED_NOW)
    assert page.provenance.pages_read == 2
    assert len(api.studies_params) == 2


# =====================================================================================================
# 7. Provenance (contract 18.0, 18.6)
# =====================================================================================================


def test_provenance_carries_the_exact_query_that_was_sent(
    http: GenomicsHTTPClient, api: CtGovApi
) -> None:
    page = search_studies(
        http,
        condition=AD_CONDITION,
        intervention="BIIB122",
        status=["TERMINATED", "WITHDRAWN"],
        phase="PHASE3",
        now=lambda: FIXED_NOW,
    )
    recorded = page.provenance.query
    assert recorded == {
        "query.cond": AD_CONDITION,
        "fields": ",".join(SEARCH_FIELDS),
        "query.intr": "BIIB122",
        "filter.overallStatus": "TERMINATED|WITHDRAWN",
        "filter.advanced": "AREA[Phase]PHASE3",
    }
    sent = api.studies_params[0]
    for key, value in recorded.items():
        assert sent[key] == value, f"{key} in provenance differs from what was sent"


def test_provenance_carries_the_snapshot_the_licence_and_the_tier(http: GenomicsHTTPClient) -> None:
    page = search_studies(http, condition=AD_CONDITION, max_studies=4, now=lambda: FIXED_NOW)
    provenance = page.provenance
    assert provenance.source == CTGOV_SOURCE
    assert provenance.url == STUDIES_URL
    assert provenance.api_version == API_VERSION
    assert provenance.data_timestamp == DATA_TIMESTAMP
    assert provenance.retrieved_at == FIXED_NOW.isoformat()
    assert provenance.total_count == 4
    assert provenance.returned == 4
    assert provenance.pages_read == 1
    assert provenance.truncated is False
    assert provenance.evidence_tier == DATABASE_TIER
    assert provenance.licence == CTGOV_LICENCE.licence
    assert provenance.commercial_use_ok is True
    for note in CTGOV_NOTES:
        assert note in provenance.notes
    assert REGISTRY_NOTE in provenance.notes
    assert COVERAGE_NOTE in provenance.notes


def test_every_study_carries_the_snapshot_it_was_read_from(http: GenomicsHTTPClient) -> None:
    page = search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert page.studies
    for study in page.studies:
        assert study.data_timestamp == DATA_TIMESTAMP
        assert study.api_version == API_VERSION


def test_the_licence_is_us_government_data() -> None:
    """Contract 18.0: ClinicalTrials.gov is US government data, `commercial_use_ok=True`, tier `database`."""
    assert CTGOV_LICENCE.commercial_use_ok is True
    assert "government" in CTGOV_LICENCE.licence.lower()
    assert DATABASE_TIER == "database"


def test_the_version_is_read_live_and_cached_per_client(
    http: GenomicsHTTPClient, api: CtGovApi
) -> None:
    first = ct_data_version(http)
    assert ct_data_version(http) == first
    assert first.api_version == API_VERSION
    assert first.data_timestamp == DATA_TIMESTAMP
    assert api.version_calls == 1
    ct_data_version(http, refresh=True)
    assert api.version_calls == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"apiVersion": API_VERSION},
        {"dataTimestamp": DATA_TIMESTAMP},
        {"apiVersion": "", "dataTimestamp": ""},
        {},
    ],
)
def test_a_version_response_without_a_timestamp_is_a_failure(
    make_http: Callable[..., GenomicsHTTPClient], payload: dict[str, Any]
) -> None:
    """Every result has to carry the snapshot timestamp (18.0), so an unknown one stops the run."""
    http = make_http(CtGovApi(version=payload).router())
    with pytest.raises(ValueError, match="apiVersion and dataTimestamp"):
        ct_data_version(http)


def test_the_version_is_never_served_from_the_disk_cache(
    make_http: Callable[..., GenomicsHTTPClient], tmp_path: Path
) -> None:
    """A cached `dataTimestamp` would be a lie about how old the data is (contract 18.0)."""
    cache = HttpCache(tmp_path)
    stale = b'{"apiVersion": "1.0.0", "dataTimestamp": "2019-01-01T00:00:00"}'
    cache.write(cache_key(VERSION_URL), stale)
    api = CtGovApi(ad_rows(1))
    http = make_http(api.router(), cache=cache)
    assert ct_data_version(http).data_timestamp == DATA_TIMESTAMP
    assert api.version_calls == 1
    assert cache.read(cache_key(VERSION_URL)) == stale, "nor is the live answer written back"


def test_the_enums_are_never_served_from_the_disk_cache(
    make_http: Callable[..., GenomicsHTTPClient], tmp_path: Path
) -> None:
    """A cached enum list is a hand-written list with extra steps (contract 18.6)."""
    cache = HttpCache(tmp_path)
    stale = b'[{"type": "Status", "values": [{"value": "GONE"}]}, {"type": "Phase", "values": []}]'
    cache.write(cache_key(ENUMS_URL), stale)
    api = CtGovApi()
    http = make_http(api.router(), cache=cache)
    assert "GONE" not in study_enums(http).statuses
    assert api.enum_calls == 1
    assert cache.read(cache_key(ENUMS_URL)) == stale


# =====================================================================================================
# 8. Guards on the arguments the model supplies (CLAUDE.md rule 4, contract 18.6)
# =====================================================================================================


@pytest.mark.parametrize("value", ["NCT05418673", "nct05418673", " NCT05418673 ", "Nct05418673"])
def test_a_well_formed_nct_id_is_accepted(value: str) -> None:
    assert check_nct_id(value) == BIIB122_NCT


@pytest.mark.parametrize(
    "value",
    [
        "NCT1234567",
        "NCT123456789",
        "05418673",
        "NCT0541867a",
        "NCT-05418673",
        "NCT 05418673",
        "NCT05418673x",
        "",
        "   ",
        None,
        "NCT05418673|NCT05418674",
        "NCT05418673' OR 1=1",
    ],
)
def test_a_malformed_nct_id_is_refused(value: Any) -> None:
    with pytest.raises(TrialsQueryError, match="not an NCT id"):
        check_nct_id(value)


@pytest.mark.parametrize("value", [1, 10, 999, MAX_STUDIES])
def test_max_studies_inside_the_range_is_accepted(value: int) -> None:
    assert check_max_studies(value) == value


@pytest.mark.parametrize("value", [0, -1, MAX_STUDIES + 1, 10_000])
def test_max_studies_outside_the_range_is_refused(value: int) -> None:
    with pytest.raises(TrialsQueryError, match="between 1 and 1000"):
        check_max_studies(value)


@pytest.mark.parametrize("value", [True, False, "5", 2.0, 2.5, None, [5], {"n": 5}])
def test_max_studies_must_be_an_integer(value: Any) -> None:
    """`True` is an `int` in Python; a model that sends `true` must not get one study (rule 4)."""
    with pytest.raises(TrialsQueryError, match="must be an integer"):
        check_max_studies(value)


def test_the_contract_cap_is_one_thousand() -> None:
    assert MAX_STUDIES == 1_000


def test_a_refused_argument_never_reaches_the_api(
    make_http: Callable[..., GenomicsHTTPClient], api: CtGovApi
) -> None:
    """The guards run before the first request, so a bad argument costs the registry nothing."""
    router = api.router()
    http = make_http(router)
    with pytest.raises(TrialsQueryError):
        search_studies(http, condition="ALS")
    with pytest.raises(TrialsQueryError):
        search_studies(http, condition=AD_CONDITION, max_studies=0)
    with pytest.raises(TrialsQueryError):
        search_studies(http, condition=AD_CONDITION, intervention='"BIIB122"')
    with pytest.raises(TrialsQueryError):
        get_study(http, "NCT123")
    assert router.requests == [], "no request may be made for an argument we refuse"


def test_a_bad_status_or_phase_is_refused_before_the_studies_call(
    make_http: Callable[..., GenomicsHTTPClient], api: CtGovApi
) -> None:
    """The enums have to be fetched to check against, but `/studies` is never asked."""
    http = make_http(api.router())
    with pytest.raises(TrialsQueryError):
        search_studies(http, condition=AD_CONDITION, status="NOPE")
    with pytest.raises(TrialsQueryError):
        search_studies(http, condition=AD_CONDITION, phase="PHASE9")
    assert api.studies_params == []


def test_only_clinicaltrials_gov_over_https_can_be_reached(http: GenomicsHTTPClient) -> None:
    """The model never supplies a URL: one host, https only (contract 18.6)."""
    assert CTGOV_HOSTS == frozenset({"clinicaltrials.gov"})
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_json("https://evil.example/api/v2/studies")
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_json("https://clinicaltrials.gov.evil.example/api/v2/studies")
    with pytest.raises(ValueError, match="only https"):
        http.get_json("http://clinicaltrials.gov/api/v2/studies")
    for url in (STUDIES_URL, VERSION_URL, ENUMS_URL):
        assert url.startswith("https://clinicaltrials.gov/api/v2")


def test_a_body_that_is_not_a_json_object_is_an_error_not_an_empty_result(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    http = make_http(Router({"clinicaltrials.gov": json_response(["unexpected"])}))
    with pytest.raises(ValueError, match="not a JSON object"):
        ct_data_version(http)


# ------------------------------------------------------------------ rate limit and backoff (rule 3)


def test_requests_to_the_registry_are_spaced_one_second_apart(
    make_http: Callable[..., GenomicsHTTPClient], api: CtGovApi, fake_time: FakeTime
) -> None:
    """The official limit is unconfirmed, so the client stays far below the third-party figure (18.0)."""
    assert CTGOV_MIN_INTERVAL_S == 1.0
    http = make_http(api.router(), min_interval_s=CTGOV_MIN_INTERVAL_S)
    ct_data_version(http)
    study_enums(http)
    assert fake_time.sleeps == [pytest.approx(1.0)]


def test_a_transient_failure_is_retried_with_exponential_backoff(
    make_http: Callable[..., GenomicsHTTPClient], fake_time: FakeTime
) -> None:
    """Rule 3: every API call retries, waiting longer after each failure."""
    router = Router(
        {
            "clinicaltrials.gov/api/v2/version": [
                httpx.Response(503),
                httpx.Response(500),
                json_response({"apiVersion": API_VERSION, "dataTimestamp": DATA_TIMESTAMP}),
            ]
        }
    )
    http = make_http(router, retry=RetryPolicy(max_attempts=4, base_delay_s=1.0))
    assert ct_data_version(http).api_version == API_VERSION
    assert fake_time.sleeps == [pytest.approx(1.0), pytest.approx(2.0)]


def test_the_retries_are_finite(
    make_http: Callable[..., GenomicsHTTPClient], fake_time: FakeTime
) -> None:
    http = make_http(
        Router({"clinicaltrials.gov": lambda request: httpx.Response(500)}),
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0),
    )
    with pytest.raises(LLMServerError):
        ct_data_version(http)
    assert fake_time.sleeps == [pytest.approx(1.0), pytest.approx(2.0)]


def test_a_timeout_is_a_failure_not_an_empty_answer(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """A per-call timeout that read as "no trials found" would be the worst possible answer here."""
    http = make_http(
        Router({"clinicaltrials.gov": httpx.ReadTimeout("too slow")}),
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(LLMTimeoutError, match="timed out"):
        search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)


# =====================================================================================================
# 9. Parsing (contract 18.6)
# =====================================================================================================


def test_has_results_is_read_from_the_top_level(version: CtVersion) -> None:
    """`hasResults` is a top-level field of each study, not part of `protocolSection` (verified live)."""
    assert study_from(raw_study(has_results=True), version).has_results is True
    assert study_from(raw_study(has_results=False), version).has_results is False
    misplaced = study_from(raw_study(has_results=None, has_results_inside_protocol=True), version)
    assert misplaced.has_results is False, "a value in the wrong place is not read"


def test_a_record_with_no_usable_nct_id_is_skipped(version: CtVersion) -> None:
    assert parse_study({}, version) is None
    assert parse_study({"protocolSection": {}}, version) is None
    broken = raw_study()
    broken["protocolSection"]["identificationModule"]["nctId"] = "NCT123"
    assert parse_study(broken, version) is None


def test_a_broken_record_in_a_page_does_not_hide_the_denominator(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    broken = raw_study()
    broken["protocolSection"]["identificationModule"].pop("nctId")
    http = make_http(CtGovApi([raw_study(), broken, *ad_rows(1)]).router())
    page = search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert page.provenance.returned == 2
    assert page.total_count == 3
    assert page.truncated is True, "a row the registry counted but we could not read is not hidden"


def test_the_structured_fields_are_copied_not_summarised(version: CtVersion) -> None:
    record = raw_study(
        AZELIRAGON_NCT,
        overall_status="TERMINATED",
        last_known_status="ACTIVE_NOT_RECRUITING",
        why_stopped=AZELIRAGON_WHY_STOPPED,
        phases=("PHASE3",),
        enrollment=(880, "ESTIMATED"),
        lead_sponsor=("vTv Therapeutics", "INDUSTRY"),
        collaborators=(("NIA", "NIH"),),
        conditions=("Alzheimer Disease", "Dementia"),
        interventions=(("DRUG", "azeliragon"), ("OTHER", "placebo")),
        primary_outcomes=(
            {
                "measure": "Change from baseline in ADAS-cog",
                "description": "Alzheimer's Disease Assessment Scale, cognitive subscale",
                "timeFrame": "18 months",
            },
        ),
        secondary_ids=(("2013-004523-32", "EUDRACT_NUMBER"),),
    )
    study = study_from(record, version)
    assert study.last_known_status == "ACTIVE_NOT_RECRUITING"
    assert study.why_stopped == AZELIRAGON_WHY_STOPPED
    assert study.enrollment_count == 880
    assert study.enrollment_type == "ESTIMATED"
    assert study.lead_sponsor == "vTv Therapeutics"
    assert study.lead_sponsor_class == "INDUSTRY"
    assert study.collaborators == ("NIA",)
    assert study.conditions == ("Alzheimer Disease", "Dementia")
    assert [item.name for item in study.interventions] == ["azeliragon", "placebo"]
    assert study.primary_outcomes[0].measure == "Change from baseline in ADAS-cog"
    assert study.primary_outcomes[0].time_frame == "18 months"
    assert study.secondary_ids[0].id == "2013-004523-32"
    assert study.secondary_ids[0].type == "EUDRACT_NUMBER"
    assert study.start_date == "2021-06-28"
    assert study.org_study_id == "331-201"


def test_an_unknown_status_is_flagged(version: CtVersion) -> None:
    """About 9.4% of records carried an "unknown" status in 2018 (`research/04`); it is not absence."""
    assert study_from(raw_study(overall_status="UNKNOWN"), version).status_is_unknown is True
    assert study_from(raw_study(overall_status="unknown"), version).status_is_unknown is True
    assert study_from(raw_study(overall_status="COMPLETED"), version).status_is_unknown is False


def test_a_missing_enrolment_is_none_not_zero(version: CtVersion) -> None:
    study = study_from(raw_study(enrollment=None), version)
    assert study.enrollment_count is None
    assert study.enrollment_type is None


# =====================================================================================================
# 10. The fixed-template statements (contract 18.0)
# =====================================================================================================


def test_the_status_statement_is_the_contracts_wording(version: CtVersion) -> None:
    """Contract 18.0: "registry status TERMINATED; `whyStopped` text as recorded"."""
    study = study_from(raw_study(why_stopped=SPONSOR_DECISION), version)
    sentence = registry_status_statement(study)
    assert "registry status TERMINATED" in sentence
    assert f'whyStopped text as recorded: "{SPONSOR_DECISION}"' in sentence
    assert DATA_TIMESTAMP in sentence
    assert checked_statement(sentence) == sentence


def test_an_uninformative_whystopped_is_never_called_a_failure(version: CtVersion) -> None:
    """"Sponsor Decision" says nothing; contract 18.0 forbids reading a failure into it."""
    study = study_from(raw_study(why_stopped=SPONSOR_DECISION), version)
    sentence = registry_status_statement(study).lower()
    for word in ("failed", "failure", "ineffective", "unsuccessful", "abandoned"):
        assert word not in sentence


def test_a_record_with_no_whystopped_says_so(version: CtVersion) -> None:
    study = study_from(raw_study(why_stopped=None), version)
    assert "the record states no whyStopped text" in registry_status_statement(study)


def test_a_record_with_no_status_says_not_stated(version: CtVersion) -> None:
    study = study_from(raw_study(overall_status=""), version)
    assert "registry status not stated" in registry_status_statement(study)


def test_no_posted_results_is_not_a_result(version: CtVersion) -> None:
    study = study_from(raw_study(has_results=False), version)
    sentence = results_statement(study)
    assert "carries no posted results" in sentence
    assert "the absence says nothing about what the trial found" in sentence
    assert checked_statement(sentence) == sentence


def test_posted_results_are_the_sponsors_own_submission(version: CtVersion) -> None:
    study = study_from(raw_study(has_results=True, results_first_post_date="2019-02-01"), version)
    sentence = results_statement(study)
    assert "carries posted results, first posted 2019-02-01" in sentence
    assert "the sponsor's own submission" in sentence


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("ESTIMATED", "the number the sponsor planned"), ("ACTUAL", "the number the sponsor recorded")],
)
def test_enrolment_keeps_its_type(version: CtVersion, kind: str, expected: str) -> None:
    """ESTIMATED and ACTUAL are never added together or compared as the same quantity (18.0)."""
    study = study_from(raw_study(enrollment=(640, kind)), version)
    sentence = enrolment_statement(study)
    assert "640" in sentence and kind in sentence and expected in sentence


def test_an_enrolment_with_no_type_says_the_type_is_unknown(version: CtVersion) -> None:
    record = raw_study()
    record["protocolSection"]["designModule"]["enrollmentInfo"] = {"count": 640}
    sentence = enrolment_statement(study_from(record, version))
    assert "unknown whether this is planned or recorded" in sentence


def test_no_enrolment_number_says_so(version: CtVersion) -> None:
    study = study_from(raw_study(enrollment=None), version)
    assert "states no enrolment number" in enrolment_statement(study)


def test_the_enrolment_note_is_attached_to_every_page(http: GenomicsHTTPClient) -> None:
    page = search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert any(
        "ESTIMATED is the number the sponsor planned" in note for note in page.provenance.notes
    )


def test_the_coverage_statement_says_what_was_asked_and_what_was_found(
    http: GenomicsHTTPClient
) -> None:
    """Contract 18.0: coverage is stated, always."""
    page = search_studies(http, condition=AD_CONDITION, max_studies=2, now=lambda: FIXED_NOW)
    sentence = coverage_statement(page.provenance)
    # The echoed query value is quoted: it is a value we repeat, not a word we assert, which is what
    # lets a legitimate condition like "Heart Failure" through the wording guard (see the test below).
    assert f'query.cond="{AD_CONDITION}"' in sentence
    assert "totalCount 4" in sentence
    assert "2 record(s) read" in sentence
    assert "more match than were read" in sentence
    assert DATA_TIMESTAMP in sentence
    assert f"API {API_VERSION}" in sentence
    assert COVERAGE_NOTE in sentence
    assert "fields=" not in sentence, "the field list is noise, not a question a human asked"


def test_the_coverage_statement_reports_a_missing_total_honestly(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    http = make_http(CtGovApi(ad_rows(2), total=None).router())
    page = search_studies(http, condition=AD_CONDITION, now=lambda: FIXED_NOW)
    assert "totalCount not reported" in coverage_statement(page.provenance)


def test_the_coverage_statement_survives_a_disease_whose_name_carries_a_banned_stem(
    make_http: Callable[..., GenomicsHTTPClient]
) -> None:
    """Contract 18.0: "coverage is stated, always" -- including for Heart Failure.

    "Heart Failure" is a chronic disease inside this project's scope (CLAUDE.md) and `check_condition`
    accepts it, so `coverage_statement` must be able to state the query that was sent. This is the same
    false positive contract 18.17 item 3 recorded for the gene FTO in agent 16's linter: a word-stem ban
    applied to text that is not a claim.
    """
    http = make_http(CtGovApi(ad_rows(1)).router())
    page = search_studies(http, condition="Heart Failure", now=lambda: FIXED_NOW)
    assert 'query.cond="Heart Failure"' in coverage_statement(page.provenance)


def test_quoted_flattens_inner_double_quotes() -> None:
    """A registry value carrying a double quote must not be able to close our quoted span."""
    assert quoted('He said "stop"') == "\"He said 'stop'\""
    assert quoted(640) == '"640"'


def test_every_statement_helper_passes_its_own_wording_check(
    version: CtVersion, enums: StudyEnums
) -> None:
    """A helper that cannot survive `checked_statement` would raise in production, not in a test."""
    for record in (
        raw_study(),
        raw_study(why_stopped=AZELIRAGON_WHY_STOPPED, phases=("NA",), enrollment=(1, "ESTIMATED")),
        raw_study(why_stopped=None, phases=None, enrollment=None, overall_status="COMPLETED"),
        raw_study(phases=("PHASE1", "NA"), has_results=True, results_first_post_date="2020-01-01"),
    ):
        study = study_from(record, version)
        for sentence in (
            registry_status_statement(study),
            phase_statement(study),
            phase_statement(study, enums),
            results_statement(study),
            enrolment_statement(study),
        ):
            assert checked_statement(sentence) == sentence
