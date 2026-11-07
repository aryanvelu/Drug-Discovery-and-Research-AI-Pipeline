"""Agent 14 piece 7.8, `trials/tools.py`: the six model-callable tools (contract 18.8, 18.0, 18.7).

Every argument the model could send is validated by the real pydantic model through the real
`ToolRegistry.execute`, so rule 4 is exercised by the code the live tools use. What is attacked:

1. **Coverage is stated, always, and the guard never raises** (18.0). A search for "Heart Failure" -- a
   chronic disease in scope whose name holds the `fail` stem -- states coverage, and when
   `coverage_statement` is *made* to raise, `_coverage` falls back to the fixed note instead of letting
   the failure escape. That defect happened once (18.21 item 2).
2. **A registry record is not a result.** Every sentence the tools write goes through `checked_statement`;
   the sponsor's own `whyStopped` and outcome measures travel in body fields as data.
3. **Counts come from a recorded search.** `ct_landscape_counts`/`ct_stop_reasons` take a `search_id` the
   run produced, so a count is always over rows the agent really read; an id this run never produced is a
   refusal, and a count over one search never borrows the other's rows.
4. **The denominator rule.** `percent_with_results` is over COMPLETED records only and travels with
   `percent_with_results_denominator`; stop-reason rows are capped for display while
   `stop_reasons_total` keeps the count whole.
5. **Abbreviations are refused as conditions**, naming the full term, before anything is sent; `status`
   and `phase` are checked against the values fetched from `/studies/enums`, never a hand-written list;
   `phase` is never read from a title.
6. **The output budget.** Rows drop whole from the least important body, the `*_shown` counters are
   rewritten, and status/message/statements/notes are never trimmable.

No network, no database, no model: `httpx.MockTransport` plus a socket guard.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Iterator

import pytest

from bioagents.config import Settings
from bioagents.genomics.cache import ALLOWED_HOSTS, GenomicsHTTPClient
from bioagents.llm.errors import LLMServerError
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry, ToolResult
from bioagents.trials import tools as tt
from bioagents.trials.ctgov import (
    CTGOV_NOTES,
    MAX_STUDIES,
    NOT_FOUND_NOTE,
    PARTIAL_LIST_NOTE,
    banned_words,
)
from bioagents.trials.landscape import LANDSCAPE_CAVEATS, STOP_CLASS_CAVEAT
from bioagents.trials.tools import (
    COVERAGE_FALLBACK,
    MAX_OUTPUT_CHARS,
    MAX_STOP_ROWS_SHOWN,
    MAX_STUDY_ROWS_SHOWN,
    TrialsLedger,
    make_trials_tools,
)
from tests.genomics.helpers import Router
from tests.trials.helpers import (
    AD_CONDITION,
    API_VERSION,
    AZELIRAGON_WHY_STOPPED,
    DATA_TIMESTAMP,
    HEART_FAILURE,
    SPONSOR_DECISION,
    CtApi,
    ct_client,
    deny_network,
    enum_blocks,
    record,
)

RUN_ID = "7a1c9a70-0000-4000-8000-00000000014e"
FIXED_NOW = datetime(2026, 11, 6, 9, 0, tzinfo=UTC)

TOOL_NAMES = {
    "ct_data_version",
    "ct_search_studies",
    "ct_get_study",
    "ct_landscape_counts",
    "ct_stop_reasons",
    "ct_primary_endpoints",
}

ADAS_COG = "Change From Baseline in ADAS-Cog 13 Score at Week 78"
ADAS_DESCRIPTION = (
    "The Alzheimer's Disease Assessment Scale - Cognitive Subscale (13 items). Higher scores indicate "
    "greater impairment. Analysed for efficacy in the modified intention-to-treat population."
)
CDR_SB = "Change From Baseline in CDR-SB at Week 78"


def ad_records() -> list[dict[str, Any]]:
    """Four Alzheimer records: two COMPLETED (one with results), two TERMINATED with different texts."""
    return [
        record(
            "NCT10000001",
            overall_status="COMPLETED",
            phases=("PHASE2",),
            enrollment=(505, "ACTUAL"),
            has_results=True,
            results_first_post_date="2025-02-01",
            primary_outcomes=(
                {"measure": ADAS_COG, "description": ADAS_DESCRIPTION, "timeFrame": "Baseline to week 78"},
            ),
            secondary_outcomes=({"measure": CDR_SB, "timeFrame": "Baseline to week 78"},),
        ),
        record("NCT10000002", overall_status="COMPLETED", phases=("PHASE3",), enrollment=(300, "ESTIMATED")),
        record(
            "NCT10000003",
            overall_status="TERMINATED",
            why_stopped=SPONSOR_DECISION,
            phases=("PHASE2", "PHASE3"),
            lead_sponsor=("National Institute on Aging", "NIH"),
        ),
        record(
            "NCT10000004",
            overall_status="TERMINATED",
            why_stopped=AZELIRAGON_WHY_STOPPED,
            phases=("PHASE3",),
            last_known_status="ACTIVE_NOT_RECRUITING",
        ),
    ]


def pd_records() -> list[dict[str, Any]]:
    """One Parkinson record, with an enrolment number that appears in no Alzheimer result."""
    return [
        record(
            "NCT20000001",
            overall_status="RECRUITING",
            conditions=("Parkinson Disease",),
            interventions=(("DRUG", "BIIB122"),),
            phases=("PHASE3",),
            enrollment=(777, "ACTUAL"),
        )
    ]


def fat_records(count: int = 40) -> list[dict[str, Any]]:
    """Records whose rows are long enough that the output budget has to drop some."""
    title = "A Randomised Double-Blind Placebo-Controlled Study of an Investigational Antibody " * 4
    conditions = tuple(
        f"Alzheimer Disease Subtype {index} With A Long Descriptive Registry Condition Name" for index in range(6)
    )
    interventions = tuple(
        ("DRUG", f"Investigational Compound {index} With A Very Long Registered Intervention Name Indeed")
        for index in range(8)
    )
    return [
        record(
            f"NCT9{index:07d}",
            brief_title=title,
            overall_status="COMPLETED",
            conditions=conditions,
            interventions=interventions,
            phases=("PHASE2", "PHASE3"),
            enrollment=(100 + index, "ACTUAL"),
        )
        for index in range(count)
    ]


def stopped_records(count: int = 35) -> list[dict[str, Any]]:
    """More stopped records than `MAX_STOP_ROWS_SHOWN`, so shown and total must differ."""
    return [
        record(
            f"NCT8{index:07d}",
            overall_status="TERMINATED",
            why_stopped=SPONSOR_DECISION if index % 2 else "Slow recruitment of eligible participants.",
        )
        for index in range(count)
    ]


# ------------------------------------------------------------------------------------- the harness


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    deny_network(monkeypatch)


class Tools:
    """Agent 14's six tools behind a real `ToolRegistry`, with one step logger and no network."""

    def __init__(self, api: CtApi, *, router: Router | None = None, settings: Settings | None = None) -> None:
        self.api = api
        self.router = router if router is not None else api.router()
        self.http = ct_client(self.router)
        self.sink = MemorySink()
        self.logger = StepLogger(RUN_ID, [self.sink])
        self.ledger = TrialsLedger()
        self.tools, returned = make_trials_tools(
            self.http,
            ledger=self.ledger,
            settings=settings or Settings(),
            logger_factory=lambda _run_id: self.logger,
            now=lambda: FIXED_NOW,
        )
        assert returned is self.ledger
        self.registry = ToolRegistry()
        for tool in self.tools:
            self.registry.register(tool)
        self.ctx = ToolContext(run_id=RUN_ID)

    def close(self) -> None:
        self.http.close()

    def run(self, name: str, **arguments: Any) -> ToolResult:
        return self.registry.execute(name, arguments, self.ctx)

    def ok(self, name: str, **arguments: Any) -> dict[str, Any]:
        """Run a tool, assert the registry accepted the arguments, and return the result body."""
        result = self.run(name, **arguments)
        assert result.ok, result.content
        assert isinstance(result.data, dict)
        return result.data

    def search(self, condition: str = AD_CONDITION, **overrides: Any) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "condition": condition,
            "intervention": "",
            "status": "",
            "phase": "",
            "max_studies": 100,
        }
        arguments.update(overrides)
        return self.ok("ct_search_studies", **arguments)

    def tool_steps(self, name: str) -> list[Any]:
        return [item for item in self.sink.records if item.name == name]


@pytest.fixture
def api() -> CtApi:
    return CtApi(ad_records(), by_condition={"Parkinson Disease": pd_records(), "Nothing At All": []})


@pytest.fixture
def tools(api: CtApi) -> Iterator[Tools]:
    harness = Tools(api)
    try:
        yield harness
    finally:
        harness.close()


def statements(body: dict[str, Any]) -> list[str]:
    return [str(item) for item in body.get("statements") or []]


# =====================================================================================================
# 0. The fixture is real, and the tools are the six the contract names
# =====================================================================================================


class TestTheFixtureAndTheRegistry:
    def test_a_search_really_reads_the_four_fixture_rows(self, tools: Tools) -> None:
        body = tools.search()
        assert body["status"] == "ok"
        assert body["returned"] == 4 and body["total_count"] == 4
        assert [row["nct_id"] for row in body["studies"]] == [
            "NCT10000001",
            "NCT10000002",
            "NCT10000003",
            "NCT10000004",
        ]
        assert body["studies"][0]["has_results"] is True
        assert body["studies"][2]["why_stopped_as_recorded"] == SPONSOR_DECISION

    def test_the_registry_holds_exactly_the_six_tools_of_the_contract(self, tools: Tools) -> None:
        assert {spec.name for spec in tools.registry.specs()} == TOOL_NAMES

    def test_every_tool_has_a_positive_timeout(self, tools: Tools) -> None:
        for tool in tools.tools:
            assert tool.timeout_s > 0, tool.name

    def test_every_advertised_schema_forbids_unknown_properties(self, tools: Tools) -> None:
        for spec in tools.registry.specs():
            assert spec.input_schema.get("additionalProperties") is False, spec.name

    def test_ct_data_version_advertises_an_empty_input_schema(self, tools: Tools) -> None:
        spec = next(item for item in tools.registry.specs() if item.name == "ct_data_version")
        assert spec.input_schema.get("properties") == {}
        assert spec.input_schema.get("additionalProperties") is False
        assert "Takes no arguments" in spec.description

    def test_a_client_that_cannot_reach_the_registry_is_refused_at_build_time(self) -> None:
        wrong = GenomicsHTTPClient(None, allowed_hosts=ALLOWED_HOSTS)
        try:
            with pytest.raises(ValueError, match="cannot reach clinicaltrials.gov"):
                make_trials_tools(wrong)
        finally:
            wrong.close()

    def test_something_that_is_not_an_http_client_is_refused(self) -> None:
        with pytest.raises(TypeError, match="GenomicsHTTPClient"):
            make_trials_tools(object())  # type: ignore[arg-type]


# =====================================================================================================
# 1. Coverage is stated, always (contract 18.0, 18.21 item 2)
# =====================================================================================================


class TestCoverageIsAlwaysStated:
    def test_a_heart_failure_search_states_coverage_and_does_not_raise(self, tools: Tools) -> None:
        body = tools.search(HEART_FAILURE)
        first = statements(body)[0]
        assert f'"{HEART_FAILURE}"' in first
        assert first != COVERAGE_FALLBACK
        assert DATA_TIMESTAMP in first
        assert "not all trials are registered" in first.lower()
        assert "results are often absent" in first.lower()

    def test_the_fallback_is_used_when_the_sentence_cannot_be_written(
        self, tools: Tools, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The teeth of the test above: made to raise, `_coverage` states coverage anyway (18.0)."""

        def explode(_provenance: Any) -> str:
            raise ValueError("generated statement uses banned wording ['failure']")

        monkeypatch.setattr(tt, "coverage_statement", explode)
        body = tools.search(HEART_FAILURE)
        assert statements(body)[0] == COVERAGE_FALLBACK
        assert "not all trials are registered" in COVERAGE_FALLBACK.lower()
        assert body["status"] == "ok", "a coverage failure must not fail the read"

    def test_every_answer_carries_the_snapshot_timestamp_and_the_registry_notes(self, tools: Tools) -> None:
        for body in (
            tools.ok("ct_data_version"),
            tools.search(),
            tools.ok("ct_get_study", nct_id="NCT10000001"),
        ):
            assert body["data_timestamp"] == DATA_TIMESTAMP
            assert body["api_version"] == API_VERSION
            assert set(CTGOV_NOTES) <= set(body["notes"])
            assert body["commercial_use_ok"] is True
            assert "US government data" in body["licence"]

    def test_the_counting_tools_also_state_coverage(self, tools: Tools) -> None:
        tools.search()
        for name in ("ct_landscape_counts", "ct_stop_reasons"):
            body = tools.ok(name, search_id="s1")
            assert DATA_TIMESTAMP in statements(body)[0]
            assert "not all trials are registered" in statements(body)[0].lower()


# =====================================================================================================
# 2. A registry record is not a result
# =====================================================================================================


class TestARegistryRecordIsNotAResult:
    def test_no_sentence_any_tool_writes_uses_a_judgement_word(self, tools: Tools) -> None:
        tools.search()
        bodies = [
            tools.ok("ct_data_version"),
            tools.ok("ct_get_study", nct_id="NCT10000004"),
            tools.ok("ct_landscape_counts", search_id="s1"),
            tools.ok("ct_stop_reasons", search_id="s1"),
            tools.ok("ct_primary_endpoints", nct_id="NCT10000001"),
        ]
        for body in bodies:
            assert banned_words(str(body["message"])) == [], body["message"]
            for sentence in statements(body):
                assert banned_words(sentence) == [], sentence

    def test_the_sponsor_s_own_words_travel_as_data_and_are_not_word_checked(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_stop_reasons", search_id="s1")
        rows = {row["nct_id"]: row for row in body["stop_reasons"]}
        assert rows["NCT10000004"]["why_stopped_as_recorded"] == AZELIRAGON_WHY_STOPPED
        assert "efficacy" in rows["NCT10000004"]["why_stopped_as_recorded"]
        assert rows["NCT10000004"]["why_stopped_tier"] == "database"

    def test_a_terminated_record_is_reported_as_a_registry_status(self, tools: Tools) -> None:
        body = tools.ok("ct_get_study", nct_id="NCT10000004")
        joined = " ".join(statements(body))
        assert "registry status TERMINATED" in joined
        assert "whyStopped text as recorded" in joined
        assert "last known status ACTIVE_NOT_RECRUITING" in joined
        assert "it is not a statement about what the trial showed" in joined

    def test_an_absent_result_is_not_a_finding_about_the_trial(self, tools: Tools) -> None:
        body = tools.ok("ct_get_study", nct_id="NCT10000002")
        joined = " ".join(statements(body))
        assert "carries no posted results" in joined
        assert "the absence says nothing about what the trial found" in joined


# =====================================================================================================
# 3. Abbreviations, enums, and the phase that never comes from a title (contract 18.6, 18.8)
# =====================================================================================================


class TestArgumentGuards:
    @pytest.mark.parametrize(
        "abbreviation,full",
        [
            ("ALS", "Amyotrophic Lateral Sclerosis"),
            ("PD", "Parkinson Disease"),
            ("HD", "Huntington Disease"),
            ("AD", "Alzheimer Disease"),
            ("MS", "Multiple Sclerosis"),
        ],
    )
    def test_an_abbreviation_is_refused_and_the_full_term_is_named(
        self, tools: Tools, abbreviation: str, full: str
    ) -> None:
        body = tools.search(abbreviation)
        assert body["status"] == "refused"
        assert body["nothing_was_sent"] is True
        assert full in body["error_detail"], body["error_detail"]
        assert body["rejected_value"] == abbreviation
        assert tools.router.requests == [], "nothing may be sent to the registry for a refused condition"

    def test_the_full_term_is_accepted(self, tools: Tools) -> None:
        """The accepted twin: one word different and the same call goes through."""
        body = tools.search("Amyotrophic Lateral Sclerosis")
        assert body["status"] in {"ok", "not_found"}
        assert tools.router.requests, "the registry really was asked this time"

    def test_an_abbreviation_inside_a_longer_name_is_still_refused(self, tools: Tools) -> None:
        body = tools.search("Early AD Dementia")
        assert body["status"] == "refused"
        assert "Alzheimer Disease" in body["error_detail"]

    @pytest.mark.parametrize("acronym", ["HIV", "AIDS", "COVID-19"])
    def test_an_acronym_that_is_the_full_name_is_accepted(self, tools: Tools, acronym: str) -> None:
        assert tools.search(acronym)["status"] in {"ok", "not_found"}

    def test_a_status_the_live_enums_do_not_list_is_refused(self, tools: Tools) -> None:
        body = tools.search(status="NOPE")
        assert body["status"] == "refused"
        assert tools.api.enum_calls == 1, "the values must come from /studies/enums"
        assert "TERMINATED" in body["error_detail"], "the refusal names the registry's current values"

    def test_the_live_enums_decide_and_not_a_hand_written_list(self) -> None:
        """A registry that stopped publishing TERMINATED must refuse TERMINATED, or the list is ours."""
        api = CtApi(ad_records(), enums=enum_blocks(statuses=(("COMPLETED", "Completed"),)))
        harness = Tools(api)
        try:
            body = harness.search(status="TERMINATED")
            assert body["status"] == "refused"
            assert "COMPLETED" in body["error_detail"]
            assert harness.search(status="COMPLETED")["status"] == "ok"
        finally:
            harness.close()

    def test_a_valid_status_and_phase_are_sent_as_the_registry_s_own_filters(self, tools: Tools) -> None:
        tools.search(status="TERMINATED|WITHDRAWN", phase="PHASE3")
        first = tools.api.studies_params[0]  # countTotal is honoured on the first page only
        assert first["filter.overallStatus"] == "TERMINATED|WITHDRAWN"
        assert first["filter.advanced"] == "AREA[Phase]PHASE3"
        assert "pageSize" in first and first["countTotal"] == "true"
        assert "pageToken" not in first

    def test_a_phase_the_enums_do_not_list_is_refused(self, tools: Tools) -> None:
        body = tools.search(phase="PHASE5")
        assert body["status"] == "refused"
        assert "PHASE4" in body["error_detail"]

    def test_the_na_phase_is_a_value_the_registry_really_stores(self, tools: Tools) -> None:
        assert tools.search(phase="NA")["status"] != "refused"

    def test_a_phase_in_a_title_never_becomes_a_phase(self) -> None:
        api = CtApi([record("NCT10000011", brief_title="A Phase 3 Study of Lecanemab", phases=None)])
        harness = Tools(api)
        try:
            body = harness.search()
            assert body["studies"][0]["phases"] == []
            assert "Phase 3" in body["studies"][0]["brief_title"]
            counts = harness.ok("ct_landscape_counts", search_id="s1")
            assert counts["by_phase"] == []
            assert counts["n_phase_not_stated"] == 1
            assert "PHASE3" not in str(counts["by_phase"])
        finally:
            harness.close()

    @pytest.mark.parametrize(
        "arguments",
        [
            {"condition": "", "intervention": "", "status": "", "phase": "", "max_studies": 10},
            {"condition": "   ", "intervention": "", "status": "", "phase": "", "max_studies": 10},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 0},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 1001},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": -1},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 10.0},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": True},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": "10"},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": None},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": ""},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "max_studies": 10},
            {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 10, "extra": 1},
            {"condition": ["ALS"], "intervention": "", "status": "", "phase": "", "max_studies": 10},
            {"condition": "z" * 201, "intervention": "", "status": "", "phase": "", "max_studies": 10},
        ],
    )
    def test_a_bad_search_argument_never_reaches_the_tool_body(
        self, tools: Tools, arguments: dict[str, Any]
    ) -> None:
        result = tools.run("ct_search_studies", **arguments)
        assert result.ok is False
        assert result.error_kind == "invalid_arguments"
        assert "Invalid arguments" in result.content
        assert tools.router.requests == []

    @pytest.mark.parametrize("max_studies", [1, 1000, 100])
    def test_both_edges_of_the_row_count_are_accepted(self, tools: Tools, max_studies: int) -> None:
        """The accepted twins of the range rejections above (contract 18.6: max_studies <= 1000)."""
        body = tools.search(max_studies=max_studies)
        assert body["status"] == "ok"
        assert body["returned"] <= max_studies
        assert max_studies <= MAX_STUDIES

    @pytest.mark.parametrize(
        "nct_id",
        ["NCT1234567", "NCT123456789", "nct12345678", "NCT 1234567", "", "12345678", "NCT0000000a", None, 12345678],
    )
    def test_a_bad_nct_id_never_reaches_the_tool_body(self, tools: Tools, nct_id: Any) -> None:
        for name in ("ct_get_study", "ct_primary_endpoints"):
            result = tools.run(name, nct_id=nct_id)
            assert result.ok is False and result.error_kind == "invalid_arguments", (name, nct_id)
        assert tools.router.requests == []

    def test_a_well_formed_unknown_nct_id_is_an_absence_not_an_error(self, tools: Tools) -> None:
        """The accepted twin: eight digits, so the registry is asked and answers that it holds nothing."""
        body = tools.ok("ct_get_study", nct_id="NCT99999999")
        assert body["status"] == "not_found"
        assert NOT_FOUND_NOTE in body["notes"]
        assert body["nct_id"] == "NCT99999999"

    @pytest.mark.parametrize("search_id", ["", "x1", "s", "s1234", "S1", "s-1", "s1 ", 1, None, "s01x"])
    def test_a_bad_search_id_never_reaches_the_tool_body(self, tools: Tools, search_id: Any) -> None:
        for name in ("ct_landscape_counts", "ct_stop_reasons"):
            result = tools.run(name, search_id=search_id)
            assert result.ok is False and result.error_kind == "invalid_arguments", (name, search_id)

    def test_a_well_formed_search_id_is_accepted(self, tools: Tools) -> None:
        tools.search()
        for name in ("ct_landscape_counts", "ct_stop_reasons"):
            assert tools.ok(name, search_id="s1")["status"] == "ok"

    def test_an_extra_property_is_refused_on_every_tool(self, tools: Tools) -> None:
        calls = {
            "ct_data_version": {"refresh": True},
            "ct_get_study": {"nct_id": "NCT10000001", "fields": "NCTId"},
            "ct_primary_endpoints": {"nct_id": "NCT10000001", "summarise": True},
            "ct_landscape_counts": {"search_id": "s1", "limit": 5},
            "ct_stop_reasons": {"search_id": "s1", "limit": 5},
        }
        for name, arguments in calls.items():
            result = tools.run(name, **arguments)
            assert result.ok is False and result.error_kind == "invalid_arguments", name

    def test_ct_data_version_takes_no_arguments_at_all(self, tools: Tools) -> None:
        assert tools.ok("ct_data_version")["status"] == "ok"


# =====================================================================================================
# 4. Counts are over a recorded search (contract 18.8)
# =====================================================================================================


class TestCountsComeFromARecordedSearch:
    def test_a_search_is_recorded_under_the_id_the_model_then_counts_over(self, tools: Tools) -> None:
        body = tools.search()
        assert body["search_id"] == "s1"
        assert '"s1"' in body["message"]
        assert tools.ledger.search(RUN_ID, "s1") is not None
        assert tools.ledger.search(RUN_ID, "s2") is None

    @pytest.mark.parametrize("name", ["ct_landscape_counts", "ct_stop_reasons"])
    def test_an_id_this_run_never_produced_is_refused(self, tools: Tools, name: str) -> None:
        tools.search()
        body = tools.ok(name, search_id="s9")
        assert body["status"] == "refused"
        assert body["nothing_was_sent"] is True
        assert body["searches_in_this_run"] == ["s1"]
        assert body["rejected_value"] == "s9"
        assert NOT_FOUND_NOTE not in body["notes"], "a refusal is not a statement about the registry"

    def test_counts_are_over_the_named_search_only(self, tools: Tools) -> None:
        tools.search(AD_CONDITION)
        tools.search("Parkinson Disease")
        first = tools.ok("ct_landscape_counts", search_id="s1")
        second = tools.ok("ct_landscape_counts", search_id="s2")
        assert first["n_trials"] == 4 and second["n_trials"] == 1
        assert first["enrolment"]["total_actual"] == 505
        assert second["enrolment"]["total_actual"] == 777
        assert "777" not in str(first["enrolment"]), "one search's rows never enter another's counts"
        assert second["query_sent"]["query.cond"] == "Parkinson Disease"

    def test_a_search_that_read_nothing_counts_nothing_and_says_so(self, tools: Tools) -> None:
        tools.search("Nothing At All")
        body = tools.ok("ct_landscape_counts", search_id="s1")
        assert body["status"] == "not_found"
        assert body["n_trials"] == 0
        assert NOT_FOUND_NOTE in body["notes"]
        assert statements(body), "coverage is stated even when nothing was read"

    def test_an_empty_search_is_an_answer_about_the_registry(self, tools: Tools) -> None:
        body = tools.search("Nothing At All")
        assert body["status"] == "not_found"
        assert body["returned"] == 0
        assert NOT_FOUND_NOTE in body["notes"]
        joined = " ".join(statements(body))
        assert "not evidence that no such trial was run" in joined

    def test_the_query_actually_sent_and_the_total_travel_in_provenance(self, tools: Tools) -> None:
        body = tools.search()
        provenance = body["provenance"]
        assert provenance["query_sent"]["query.cond"] == AD_CONDITION
        assert provenance["total_count"] == 4
        assert provenance["returned"] == 4
        assert provenance["data_timestamp"] == DATA_TIMESTAMP
        assert provenance["source"].startswith("ClinicalTrials.gov API v2")
        assert provenance["tool_version"] == tt.TOOL_VERSION
        assert provenance["timestamp"] == FIXED_NOW.isoformat()

    def test_a_truncated_read_carries_the_partial_list_note(self, tools: Tools) -> None:
        body = tools.search(max_studies=2)
        assert body["truncated"] is True
        assert PARTIAL_LIST_NOTE in body["notes"]
        assert body["returned"] == 2 and body["total_count"] == 4


# =====================================================================================================
# 5. The denominator rules (contract 18.7, the wave 6 bug)
# =====================================================================================================


class TestDenominators:
    def test_the_percentage_travels_with_the_count_it_was_computed_over(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_landscape_counts", search_id="s1")
        assert body["n_completed"] == 2
        assert body["n_with_results"] == 1
        assert body["percent_with_results"] == 50.0
        assert body["percent_with_results_denominator"] == 2
        assert "50.0% of 2 completed trial(s)" in " ".join(statements(body))

    def test_with_no_completed_record_there_is_no_percentage(self, tools: Tools) -> None:
        tools.search(status="TERMINATED")
        body = tools.ok("ct_landscape_counts", search_id="s1")
        assert body["percent_with_results"] is None
        assert body["percent_with_results_denominator"] == 0
        assert "no proportion of completed trials with posted results is reported" in " ".join(statements(body))

    def test_the_counts_say_how_many_records_were_read_and_how_many_trials_they_are(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_landscape_counts", search_id="s1")
        assert body["n_records_read"] - body["n_duplicates_removed"] == body["n_trials"]
        assert "4 ClinicalTrials.gov record(s) were read" in statements(body)[1]

    def test_phase_double_counting_is_disclosed_with_the_arithmetic(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_landscape_counts", search_id="s1")
        by_phase = {row["key"]: row["n"] for row in body["by_phase"]}
        assert by_phase == {"PHASE3": 3, "PHASE2": 2}
        assert sum(by_phase.values()) > body["n_trials"]
        assert any("more than one phase" in caveat for caveat in body["notes"])
        assert set(LANDSCAPE_CAVEATS) <= set(body["notes"])

    def test_enrolment_is_split_by_type_and_never_summed(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_landscape_counts", search_id="s1")
        enrolment = body["enrolment"]
        assert enrolment["total_actual"] == 505 and enrolment["total_estimated"] == 300
        assert 805 not in enrolment.values()
        assert "805" not in str(body)

    def test_a_capped_row_list_reports_fewer_shown_than_total(self) -> None:
        api = CtApi(stopped_records(35))
        harness = Tools(api)
        try:
            harness.search()
            body = harness.ok("ct_stop_reasons", search_id="s1")
            assert body["stop_reasons_total"] == 35
            assert body["stop_reasons_shown"] == len(body["stop_reasons"]) <= MAX_STOP_ROWS_SHOWN
            assert body["stop_reasons_shown"] < body["stop_reasons_total"]
            counts = body["stop_class_counts"]
            assert sum(counts.values()) == 35, "the counts are over every stopped record, not the shown rows"
            assert counts["unclear"] == 17 and counts["recruitment"] == 18
            assert "35 record(s)" in " ".join(statements(body))
        finally:
            harness.close()

    def test_the_landscape_counts_are_database_facts(self, tools: Tools) -> None:
        # Contract 18.41 / 18.43 item 2: counts read off curated registry records are database facts.
        tools.search()
        body = tools.ok("ct_landscape_counts", search_id="s1")
        assert body["evidence_tier"] == "database"
        assert "derived_from" not in body, "a database fact is not 'derived from' the database"

    def test_the_stop_reasons_result_stays_a_prediction_because_its_headline_is_our_class(
        self, tools: Tools
    ) -> None:
        tools.search()
        body = tools.ok("ct_stop_reasons", search_id="s1")
        assert body["evidence_tier"] == "computational_prediction"
        assert body["derived_from"] == "database"

    def test_stop_reasons_carry_a_tier_per_field(self, tools: Tools) -> None:
        # The number of stopped records is a count of registry records (database); a count BY CLASS is a
        # count of our labels, so it stays a prediction. The class must never reach the database tier
        # by way of a count.
        tools.search()
        body = tools.ok("ct_stop_reasons", search_id="s1")
        assert body["stop_reasons_total"] == 2
        assert body["stop_reasons_total_tier"] == "database"
        assert body["stop_class_counts_tier"] == "computational_prediction"
        for row in body["stop_reasons"]:
            assert row["why_stopped_tier"] == "database"
            assert row["stop_class_tier"] == "computational_prediction"

    def test_the_stop_reasons_summary_separates_the_count_tier_from_the_class_tier(self, tools: Tools) -> None:
        tools.search()
        text = " ".join(statements(tools.ok("ct_stop_reasons", search_id="s1")))
        assert "The number of records is a database-tier count" in text
        assert "each count by class, is a label over the sponsor's words (tier computational_prediction)" in text

    def test_a_plain_registry_read_stays_database_tier(self, tools: Tools) -> None:
        for body in (tools.search(), tools.ok("ct_get_study", nct_id="NCT10000001")):
            assert body["evidence_tier"] == "database"


# =====================================================================================================
# 6. Stop reasons: the class comes from the rules, not from the model
# =====================================================================================================


class TestStopReasons:
    def test_every_row_carries_the_text_the_rule_and_both_tiers(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_stop_reasons", search_id="s1")
        rows = {row["nct_id"]: row for row in body["stop_reasons"]}
        assert set(rows) == {"NCT10000003", "NCT10000004"}
        unclear = rows["NCT10000003"]
        assert unclear["stop_class"] == "unclear"
        assert unclear["stop_class_rule"] == "uninformative_text"
        assert unclear["why_stopped_as_recorded"] == SPONSOR_DECISION
        assert unclear["why_stopped_tier"] == "database"
        assert unclear["stop_class_tier"] == "computational_prediction"
        readout = rows["NCT10000004"]
        assert readout["stop_class"] == "efficacy_readout_recorded"
        assert readout["discounted_safety_phrases"] == ["safety"]

    def test_the_summary_names_every_class_and_the_default(self, tools: Tools) -> None:
        tools.search()
        body = tools.ok("ct_stop_reasons", search_id="s1")
        summary = statements(body)[1]
        for name in ("unclear", "administrative", "recruitment", "safety_signal_recorded"):
            assert f"`{name}`" in summary
        assert "`unclear` is the default" in summary
        assert STOP_CLASS_CAVEAT in body["notes"]

    def test_a_search_with_no_stopped_record_is_a_not_found(self, tools: Tools) -> None:
        tools.search(status="COMPLETED")
        body = tools.ok("ct_stop_reasons", search_id="s1")
        assert body["status"] == "not_found"
        assert body["stop_reasons"] == [] and body["stop_reasons_shown"] == 0
        assert NOT_FOUND_NOTE in body["notes"]

    def test_the_tool_description_forbids_the_model_choosing_a_class(self, tools: Tools) -> None:
        description = tools.registry.get("ct_stop_reasons").description
        assert "not yours to choose" in description
        assert "Sponsor Decision" in description and "unclear" in description
        assert "Never write that a trial or a drug failed" in description


# =====================================================================================================
# 7. ct_primary_endpoints copies the structured fields only (contract 18.8)
# =====================================================================================================


class TestPrimaryEndpoints:
    def test_the_measures_are_copied_word_for_word(self, tools: Tools) -> None:
        body = tools.ok("ct_primary_endpoints", nct_id="NCT10000001")
        assert body["status"] == "ok"
        assert body["n_primary_outcomes"] == 1 and body["n_secondary_outcomes"] == 1
        primary = body["primary_outcomes"][0]
        assert primary["measure"] == ADAS_COG
        assert primary["description"] == ADAS_DESCRIPTION
        assert primary["time_frame"] == "Baseline to week 78"
        assert body["secondary_outcomes"][0]["measure"] == CDR_SB
        assert body["secondary_outcomes"][0]["description"] is None

    def test_the_sponsor_s_own_wording_survives_in_the_body(self, tools: Tools) -> None:
        """"efficacy" in a registered measure is the sponsor's text, not a sentence this code wrote."""
        body = tools.ok("ct_primary_endpoints", nct_id="NCT10000001")
        assert "efficacy" in body["primary_outcomes"][0]["description"]
        for sentence in statements(body):
            assert banned_words(sentence) == [], sentence

    def test_nothing_is_summarised_and_the_sentence_says_so(self, tools: Tools) -> None:
        body = tools.ok("ct_primary_endpoints", nct_id="NCT10000001")
        joined = " ".join(statements(body))
        assert "copied word for word and not summarised here" in joined
        assert "a registered endpoint is not a reported outcome" in joined
        assert "Nothing is summarised, ranked or interpreted here" in (
            tools.registry.get("ct_primary_endpoints").description
        )

    def test_a_record_with_no_outcome_field_is_a_gap_in_the_record(self, tools: Tools) -> None:
        body = tools.ok("ct_primary_endpoints", nct_id="NCT10000002")
        assert body["status"] == "not_found"
        assert body["primary_outcomes"] == [] and body["secondary_outcomes"] == []
        assert "That is a gap in the record, not an absence of endpoints in the trial." in body["message"]

    def test_a_record_already_read_is_not_fetched_twice(self, tools: Tools) -> None:
        tools.ok("ct_get_study", nct_id="NCT10000001")
        before = len(tools.api.studies_params)
        tools.ok("ct_primary_endpoints", nct_id="NCT10000001")
        assert len(tools.api.studies_params) == before, "the ledger already held the record"


# =====================================================================================================
# 8. The output budget (contract 18.8, 15.13)
# =====================================================================================================


class TestOutputBudget:
    def test_a_trimmed_list_reports_fewer_shown_than_were_read(self) -> None:
        api = CtApi(fat_records(40))
        harness = Tools(api)
        try:
            body = harness.search(max_studies=40)
            assert body["returned"] == 40
            assert body["studies_truncated"] is True
            assert body["studies_shown"] == len(body["studies"]) < 40
            assert body["studies_omitted"] == 40 - body["studies_shown"]
            assert tt._json_chars(body) <= MAX_OUTPUT_CHARS
            assert "40 ClinicalTrials.gov record(s) were read" in " ".join(statements(body))
        finally:
            harness.close()

    def test_the_status_the_message_the_sentences_and_the_notes_come_first(self) -> None:
        api = CtApi(fat_records(40))
        harness = Tools(api)
        try:
            body = harness.search(max_studies=40)
            keys = list(body)
            assert keys[:4] == ["status", "message", "statements", "notes"]
            after_the_rows = keys[keys.index("studies") + 1 :]
            assert set(after_the_rows) <= {"studies_truncated", "studies_omitted", "budget_note"}
            assert keys.index("studies") > keys.index("provenance")
            assert body["statements"] and body["notes"]
        finally:
            harness.close()

    def test_no_refusal_or_caveat_field_is_trimmable(self) -> None:
        assert set(tt._TRIMMABLE_KEYS).isdisjoint(
            {"status", "message", "statements", "notes", "error_detail", "rejected_value", "provenance"}
        )
        for key in ("status", "message", "statements", "notes", "error_detail", "rejected_value"):
            assert key in tt._HEAD_KEYS

    def test_rows_are_dropped_whole_rather_than_cut_in_half(self) -> None:
        api = CtApi(fat_records(40))
        harness = Tools(api)
        try:
            body = harness.search(max_studies=40)
            for row in body["studies"]:
                assert set(row) >= {"nct_id", "overall_status", "phases", "has_results"}
                assert row["nct_id"].startswith("NCT9")
        finally:
            harness.close()

    def test_a_refusal_is_small_and_complete(self, tools: Tools) -> None:
        body = tools.search("ALS")
        assert tt._json_chars(body) <= MAX_OUTPUT_CHARS
        assert list(body)[0] == "status"
        assert body["error_detail"] and body["rejected_value"] == "ALS"

    def test_the_row_cap_bounds_what_a_search_shows(self, tools: Tools) -> None:
        assert MAX_STUDY_ROWS_SHOWN == 40
        body = tools.search()
        assert body["studies_shown"] == len(body["studies"]) == 4


# =====================================================================================================
# 9. Failures are failures, and every step is logged (rules 3, 6)
# =====================================================================================================


#: Found by this test file, fixed 2026-11-06. `_Support.failure()` used to write its own message -- "The
#: ClinicalTrials.gov read failed. Nothing follows from this: it is a failed request, ..." -- and pass it
#: through `checked_statement`, whose `fail(s|ed|ing|ure)?` stem refused it. So the one code path that
#: exists to turn an HTTP failure into a result raised `ValueError` instead, and the registry reported
#: `error_kind="exception"` with the guard's internal text in place of the tool's own error shape (status,
#: message, notes, provenance, `error_type`). Every read tool was affected: `ct_data_version`,
#: `ct_search_studies`, `ct_get_study` and `ct_primary_endpoints` all call `failure()`.
#: This was the same shape as contract 18.17 item 3 (`FTO`) and 18.21 item 2 ("Heart Failure"): a guard
#: wide enough to refuse correct output -- here, our own error wording. The owner's decision was to reword
#: the message ("The ClinicalTrials.gov read did not complete") and NOT to widen the guard, so the two
#: tests below are live and the one after them checks both directions of the guard.


class TestFailuresAndLogging:
    def test_a_failed_read_is_an_error_and_never_a_not_found(self, api: CtApi) -> None:
        router = api.router()
        router.add("clinicaltrials.gov/api/v2/version", LLMServerError("ClinicalTrials.gov server error"))
        harness = Tools(api, router=router)
        try:
            body = harness.ok("ct_data_version")
            assert body["status"] == "error"
            assert body["error_type"] == "LLMServerError"
            assert "not an absence of records and not a result" in body["message"]
        finally:
            harness.close()

    def test_a_search_failure_is_an_error_with_the_type_named(self, api: CtApi) -> None:
        router = api.router()
        router.add("clinicaltrials.gov/api/v2/studies", LLMServerError("ClinicalTrials.gov server error"))
        harness = Tools(api, router=router)
        try:
            body = harness.search()
            assert body["status"] == "error"
            assert body["error_type"] == "LLMServerError"
            # The not-found note used to be attached here too, which said the registry holds no matching
            # record while the message said the opposite (owner's decision 2026-11-06: an error states
            # nothing about what the registry holds; contract 18.1 keeps absence and failure apart).
            assert NOT_FOUND_NOTE not in body["notes"]
            assert set(CTGOV_NOTES) <= set(body["notes"])
        finally:
            harness.close()

    def test_the_failure_message_the_code_writes_passes_its_own_guard(self, api: CtApi) -> None:
        """The accepted twin: our own error wording passes, and the banned stem is still refused.

        Both directions are asserted on purpose. The fix for the defect above was to reword the message,
        NOT to widen `banned_words`, so this test fails if someone loosens the guard instead.
        """
        router = api.router()
        router.add("clinicaltrials.gov/api/v2/version", LLMServerError("ClinicalTrials.gov server error"))
        harness = Tools(api, router=router)
        try:
            message = harness.ok("ct_data_version")["message"]
        finally:
            harness.close()
        assert "did not complete" in message and "not a result" in message
        assert banned_words(message) == [], "the message the code writes must pass the guard it is checked by"
        refused = (
            "The ClinicalTrials.gov read failed. Nothing follows from this: it is a failed request, not an "
            "absence of records and not a result. See error_type and error_detail."
        )
        assert banned_words(refused) == ["failed"], "the guard must still refuse `failed` in our own voice"

    def test_every_tool_logs_its_name_its_inputs_its_duration_and_its_output(self, tools: Tools) -> None:
        tools.ok("ct_data_version")
        tools.search()
        tools.ok("ct_landscape_counts", search_id="s1")
        tools.ok("ct_stop_reasons", search_id="s1")
        names = {item.name for item in tools.sink.records}
        assert {"ctgov_version", "ctgov_search", "ctgov_landscape", "ctgov_stop_reasons"} <= names
        assert {"ct_search_studies:read", "ct_landscape_counts:computed", "ct_stop_reasons:classified"} <= names
        for item in tools.sink.records:
            assert item.run_id == RUN_ID
            assert item.duration_ms >= 0
            assert isinstance(item.inputs, dict)
        read = tools.tool_steps("ct_search_studies:read")[0]
        assert read.inputs["condition"] == AD_CONDITION
        assert read.output == {"search_id": "s1", "returned": 4, "total_count": 4}
        computed = tools.tool_steps("ct_landscape_counts:computed")[0]
        assert computed.output["percent_with_results"] == 50.0
        assert computed.output["percent_with_results_denominator"] == 2

    def test_a_refusal_is_logged_as_a_guard_step(self, tools: Tools) -> None:
        tools.search("ALS")
        refused = tools.tool_steps("ct_search_studies:refused")
        assert refused and refused[0].kind == "guard"
        assert refused[0].inputs["reason"] == "TrialsQueryError"

    def test_the_tools_work_with_no_step_logger_at_all(self, api: CtApi) -> None:
        http = ct_client(api.router())
        try:
            tools, _ledger = make_trials_tools(http, now=lambda: FIXED_NOW)
            registry = ToolRegistry()
            for tool in tools:
                registry.register(tool)
            result = registry.execute("ct_data_version", {}, ToolContext(run_id=RUN_ID))
            assert result.ok and result.data["status"] == "ok"
        finally:
            http.close()

    def test_the_run_id_keys_the_ledger_so_two_runs_never_mix(self, tools: Tools) -> None:
        tools.search()
        other = ToolContext(run_id="other-run")
        body = tools.registry.execute("ct_landscape_counts", {"search_id": "s1"}, other).data
        assert body["status"] == "refused"
        assert body["searches_in_this_run"] == []
