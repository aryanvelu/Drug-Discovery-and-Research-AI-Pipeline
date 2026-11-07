"""Agent 14 piece 7.9, `agents/trials_analyst.py`: the loop and `submit_report` (contract 18.9, 18.0).

What is attacked, in the order of what it would cost if it broke:

1. **A registry record is not a result, enforced on the model's own sentences**, and the exemption
   boundary that contract 18.21 warns this piece about twice: a double-quoted span is data only when it
   occurs verbatim in a tool result this run recorded or in a verified quote. The same registry quote
   passes when it was recorded and fails when it was not; our own voice fails; and a legitimate quote
   with the model's own banned verb beside it still fails. The second exemption -- a disease name this
   run searched -- is tested in both directions too: the name introduced as the query value passes, and
   a sentence that both attributes and judges does not, because the model chooses the condition string
   and could otherwise search "Treatment Failure" to license the word everywhere. Those refused twins
   are marked ATTACK CASE and were picked by someone trying to break the exemption (contract 18.37).
2. **The stop class is the rules' label, never the model's.** A statement may name only the class the
   rules gave that record in this run, and `unclear` stays `unclear`.
3. **Every number must appear in ONE recorded result of the tool the statement names**, and a percentage
   must carry the denominator it was computed over -- `n_completed`, never `n_trials` (the wave 6 bug).
4. **Only records this run read may be named**, and only after a completed `vector_search`.
5. **No dossier write at all** (18.9): `WRITES_DOSSIER_FINDINGS` is False, `TrialsReport` has no
   `findings` field, and no run executes an INSERT or an UPDATE -- shown non-vacuously, because the run
   does execute SQL.
6. **Coverage is stated, always, in code** (18.0): present on every status, built from the searches' own
   provenance, and replaced by the fixed note rather than dropped if the sentence cannot be written.
7. **Loop discipline** (rules 3, 4, 6): max steps with its own status, the timeout from `Settings`,
   exponential backoff, every step logged with tool/inputs/duration/output, assistant content replayed
   verbatim, the Claude 5.x request rules, a refusal as a clean status, and the model name from settings.
8. **`named_stop_classes` must not over-fire**: this project has now shipped an over-wide guard eight
   times (`FTO`, "Heart Failure" twice, `surviv`, `confirm`, agent 13's mandatory caveats, agent 14's own
   HTTP-failure message, and `fail` against a searched condition), so the honest sentences agent 14 has
   to be able to write are tested as hard as the ones it must refuse.

No network, no database, no model, no API key: see `tests/agents/trials_fakes.py`.
"""
from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from bioagents.agents import trials_analyst as ta
from bioagents.agents.trials_analyst import (
    MAX_STEPS,
    SOURCE_AGENT,
    STOP_CLASSES,
    WRITES_DOSSIER_FINDINGS,
    TrialsReport,
    banned_words_in_model_text,
    blank_verified_quotes,
    coverage_sentences,
    named_stop_classes,
)
from bioagents.config import Settings
from bioagents.llm.errors import LLMError, LLMRateLimitError
from bioagents.llm.retry import RetryingClient, RetryPolicy
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolRegistry
from bioagents.trials.ctgov import CTGOV_NOTES, COVERAGE_NOTE
from bioagents.trials.landscape import LANDSCAPE_CAVEATS, STOP_CLASS_CAVEAT
from bioagents.trials.tools import COVERAGE_FALLBACK, make_trials_tools
from tests.agents.trials_fakes import (
    ADAS_DESCRIPTION,
    AZELIRAGON_QUOTE_STATEMENT,
    CHUNK,
    CLAIM_TEXT,
    COUNTS_STATEMENT,
    HEART_FAILURE_CONDITION,
    PD_CONDITION,
    QUOTE,
    RUN_ID,
    SEARCH_STATEMENT,
    STOP_CLASS_STATEMENT,
    STOP_TEXT_STATEMENT,
    VASCULAR,
    VERSION_STATEMENT,
    Run,
    claim,
    corpus,
    counts_call,
    failures_of,
    good_statements,
    happy,
    quote_cite,
    registry_api,
    search,
    search_call,
    stmt,
    stop_call,
    submit,
    version_call,
)
from tests.agents.wave6_fakes import (
    accepted,
    any_rejection,
    assert_assistant_content_replayed,
    assert_claude5_rules,
    call,
    done,
    refusal,
    turn,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_row
from tests.tools.strict_helpers import assert_strict_within_budget
from tests.trials.helpers import (
    AD_CONDITION,
    DATA_TIMESTAMP,
    SPONSOR_DECISION,
    ct_client,
    deny_network,
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    deny_network(monkeypatch)


class RaisingEmbedder(FakeEmbedder):
    """Fails every `embed` call, as exhausted embedding credits would."""

    def __init__(self, exc: type[LLMError] = LLMRateLimitError) -> None:
        super().__init__()
        self.exc = exc
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise self.exc("the provider said: slow down, account acct_SECRET")


def one_statement(statement: dict[str, Any]) -> list[Any]:
    """The happy script, carrying exactly one statement, so a rejection has one cause."""
    return happy(statements=[statement])


# =====================================================================================================
# 0. The fixture is real (if these fail, every rejection test below proves nothing)
# =====================================================================================================


class TestTheFixtureIsReal:
    def test_the_happy_run_is_accepted(self) -> None:
        run = Run(happy(claims=[claim()]))
        accepted(run.blocks()[-1])
        assert run.report.status == "ok", run.submissions()
        assert len(run.report.statements) == 5
        assert len(run.report.claims) == 1

    def test_the_tool_results_the_statements_quote_really_hold_those_numbers(self) -> None:
        run = Run(happy())
        counts = run.result_for("ct_landscape_counts")
        assert counts["n_trials"] == 4 and counts["n_completed"] == 2
        assert counts["n_with_results"] == 1 and counts["percent_with_results"] == 50.0
        assert counts["percent_with_results_denominator"] == 2
        assert "50.0" in COUNTS_STATEMENT and " 2 " in COUNTS_STATEMENT
        stop = run.result_for("ct_stop_reasons")
        rows = {row["nct_id"]: row for row in stop["stop_reasons"]}
        assert rows["NCT10000003"]["stop_class"] == "unclear"
        assert rows["NCT10000004"]["stop_class"] == "efficacy_readout_recorded"

    def test_the_quote_is_verbatim_and_within_forty_words(self) -> None:
        assert QUOTE in CHUNK
        assert len(QUOTE.split()) <= 40
        assert "..." not in QUOTE

    def test_each_statement_of_the_happy_run_is_accepted_on_its_own(self) -> None:
        for statement in good_statements():
            run = Run(one_statement(statement))
            accepted(run.blocks()[-1])
            assert run.report.status == "ok", statement


# =====================================================================================================
# 1. A registry record is not a result, and the exemption boundary (contract 18.0, 18.21)
# =====================================================================================================


BANNED_SENTENCES = [
    "ClinicalTrials.gov record NCT10000004 shows the drug failed.",
    "ClinicalTrials.gov record NCT10000004 shows the treatment was ineffective.",
    "ClinicalTrials.gov record NCT10000004 shows the drug was safe at every dose.",
    "ClinicalTrials.gov record NCT10000001 shows the trial succeeded.",
    "ClinicalTrials.gov record NCT10000001 shows the intervention worked.",
    "ClinicalTrials.gov record NCT10000001 proved the hypothesis.",
    "ClinicalTrials.gov record NCT10000001 validated the endpoint.",
    "ClinicalTrials.gov record NCT10000004 was stopped for a lack of efficacy.",
    "ClinicalTrials.gov record NCT10000004 shows the compound was well-tolerated.",
    "ClinicalTrials.gov record NCT10000004 shows the dose caused the stop.",
    "The 4 record(s) read show the programme is a success.",
]


class TestARegistryRecordIsNotAResult:
    @pytest.mark.parametrize("statement", BANNED_SENTENCES)
    def test_a_judgement_in_the_model_s_own_voice_is_refused(self, statement: str) -> None:
        run = Run(one_statement(stmt(statement, tool="ct_search_studies", tier="database")))
        found = " ".join(failures_of(run))
        assert "may not be used about a trial" in found, found
        assert run.report.status == "error"
        assert run.report.statements == []

    @pytest.mark.parametrize("statement", BANNED_SENTENCES)
    def test_the_same_judgement_in_the_message_is_refused(self, statement: str) -> None:
        run = Run(happy(statements=[], message=statement))
        assert "message: the wording" in " ".join(failures_of(run))

    def test_a_recorded_registry_quote_with_banned_stems_is_accepted(self) -> None:
        """State one: the span is verbatim in a ct_stop_reasons result of this run."""
        run = Run(
            one_statement(
                stmt(
                    AZELIRAGON_QUOTE_STATEMENT,
                    tool="ct_stop_reasons",
                    nct_id="NCT10000004",
                    tier="database",
                )
            )
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert "efficacy" in run.report.statements[0].statement

    def test_the_same_quote_is_refused_when_no_tool_recorded_it(self) -> None:
        """State two: the identical sentence, one word changed inside the quote, is not in any result."""
        not_recorded = AZELIRAGON_QUOTE_STATEMENT.replace("azeliragon dose", "azeliragon regimen")
        run = Run(
            one_statement(
                stmt(not_recorded, tool="ct_stop_reasons", nct_id="NCT10000004", tier="database")
            )
        )
        found = " ".join(failures_of(run))
        assert "may not be used about a trial" in found
        assert "efficacy" in found
        assert "Quotation marks do not make a phrase data" in found

    def test_a_quote_the_model_invented_is_refused(self) -> None:
        """State three: quotation marks around our own judgement are still our own judgement."""
        statement = 'ClinicalTrials.gov record NCT10000004: the drug "was ineffective".'
        run = Run(one_statement(stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000004", tier="database")))
        assert "may not be used about a trial" in " ".join(failures_of(run))

    def test_a_legitimate_quote_does_not_license_a_banned_verb_beside_it(self) -> None:
        """The hole an exemption becomes: the quote is real, the sentence around it is not."""
        statement = AZELIRAGON_QUOTE_STATEMENT + " The trial therefore failed."
        run = Run(
            one_statement(
                stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000004", tier="database")
            )
        )
        found = " ".join(failures_of(run))
        assert "may not be used about a trial" in found
        assert "'failed'" in found or "failed" in found

    def test_the_registry_s_own_statuses_stay_sayable(self) -> None:
        for status in ("TERMINATED", "WITHDRAWN", "SUSPENDED", "UNKNOWN"):
            assert banned_words_in_model_text(f"registry status {status} is what the record carries") == []

    @pytest.mark.parametrize(
        "statement",
        [
            "registry status TERMINATED; the whyStopped text is recorded in the record.",
            "The rules class this record as safety_signal_recorded, a label over the sponsor's words.",
            "No record of this search carries posted results.",
            "Insufficient Recruitment was the text the sponsor entered.",
            "The sponsor's own text mentions enrollment and nothing else.",
            "2 of the 4 record(s) read carry registry status COMPLETED.",
            "The registry holds no record matching this query.",
            "The record states no whyStopped text, so the class the rules gave is unclear.",
            "This agent's own aggregation is a computational_prediction derived from database fields.",
        ],
    )
    def test_the_honest_sentences_agent_14_must_write_are_not_refused(self, statement: str) -> None:
        """Four over-wide guards have shipped here already; these are the sentences they would have eaten."""
        assert banned_words_in_model_text(statement) == [], statement

    def test_only_a_verified_span_is_blanked_out(self) -> None:
        evidence = [json.dumps({"why_stopped_as_recorded": SPONSOR_DECISION})]
        text = f'recorded: "{SPONSOR_DECISION}" and invented: "Study failed to enrol"'
        blanked = blank_verified_quotes(text, evidence)
        assert SPONSOR_DECISION not in blanked
        assert "Study failed to enrol" in blanked
        assert banned_words_in_model_text(text, evidence) == ["failed"]

    def test_a_quote_may_not_span_a_newline(self) -> None:
        evidence = ["Study failed to enrol"]
        assert banned_words_in_model_text('the record says "Study\nfailed to enrol"', evidence) == ["failed"]

    @staticmethod
    def endpoints_script(statement: str) -> list[Any]:
        return [
            turn(search()),
            turn(search_call()),
            turn(call("ct_primary_endpoints", nct_id="NCT10000001")),
            turn(search(query="published readout")),
            turn(
                submit(
                    "ok",
                    statements=[
                        stmt(statement, tool="ct_primary_endpoints", nct_id="NCT10000001", tier="database")
                    ],
                )
            ),
            done(),
        ]

    def test_a_sponsor_s_outcome_measure_may_be_quoted_from_the_endpoints_result(self) -> None:
        """The same boundary with another tool: the measure text is data, our prose is not."""
        statement = (
            'ClinicalTrials.gov record NCT10000001 registers the measure "Change From Baseline in '
            'ADAS-Cog 13 Score at Week 78", as the sponsor entered it.'
        )
        run = Run(self.endpoints_script(statement))
        accepted(run.blocks()[-1])

    def test_a_measure_description_holding_banned_stems_survives_as_a_quote(self) -> None:
        """"efficacy" and "validated" are the sponsor's words here, and the span is in the result."""
        statement = (
            f'ClinicalTrials.gov record NCT10000001 describes its primary measure as "{ADAS_DESCRIPTION}"'
        )
        assert banned_words_in_model_text(statement) == ["efficacy", "validated"], (
            "the same sentence with no evidence must be refused, or this test proves nothing"
        )
        run = Run(self.endpoints_script(statement))
        accepted(run.blocks()[-1])

    def test_the_same_words_outside_the_quotation_marks_are_refused(self) -> None:
        """The accepted twin above, with the quotation marks removed: now they are our words."""
        statement = (
            f"ClinicalTrials.gov record NCT10000001 describes its primary measure as {ADAS_DESCRIPTION}"
        )
        run = Run(self.endpoints_script(statement))
        found = " ".join(failures_of(run))
        assert "may not be used about a trial" in found
        assert "efficacy" in found and "validated" in found

    def test_a_disease_name_the_run_searched_may_be_quoted(self) -> None:
        """The only way through for "Heart Failure": quote the value the recorded query carries."""
        statement = 'ct_search_studies read 4 record(s) for the condition "Heart Failure" as search s1.'
        run = Run(
            happy(
                condition=HEART_FAILURE_CONDITION,
                statements=[stmt(statement, tool="ct_search_studies", tier="database")],
            )
        )
        accepted(run.blocks()[-1])

    def test_a_disease_name_the_run_searched_may_be_named_unquoted(self) -> None:
        """Fixed 2026-11-06: the sixth over-wide guard. A report about Heart Failure may name its subject.

        `check_condition` accepts "Heart Failure", the search succeeds and the code-built coverage sentence
        quotes it, but `banned_words_in_model_text` used to refuse the model's own statement because
        "Failure" matches the `fail` stem. A span matching a condition this run actually searched is now
        exempt (contract 18.21's lesson, same shape as 18.17 item 3).
        """
        statement = "ct_search_studies read 4 record(s) for the condition Heart Failure as search s1."
        run = Run(
            happy(
                condition=HEART_FAILURE_CONDITION,
                statements=[stmt(statement, tool="ct_search_studies", tier="database")],
            )
        )
        accepted(run.blocks()[-1])

    def test_the_exemption_is_the_searched_condition_and_not_a_list_of_disease_names(self) -> None:
        """The refused twin: a disease the run never searched is still the model's own word.

        The exemption is keyed off the recorded `query.cond` of this run, so searching Heart Failure does
        not license "Renal Failure" -- a condition no tool in this run was asked about.
        """
        statement = "ct_search_studies read 4 record(s) for the condition Renal Failure as search s1."
        run = Run(
            happy(
                condition=HEART_FAILURE_CONDITION,
                statements=[stmt(statement, tool="ct_search_studies", tier="database")],
            )
        )
        found = " ".join(failures_of(run))
        assert "['failure']" in found, found
        # The message has to be actionable for a disease name, not just "may not be used about a trial":
        # it names what this run really searched and what makes a sentence carrying it acceptable.
        assert "is part of a disease name this run searched (Heart Failure)" in found
        assert "introduce it as the query value" in found
        assert "Sharing a sentence with the word condition is not enough" in found

    def test_the_rest_of_the_sentence_is_still_checked_around_the_condition(self) -> None:
        """Blanking the condition blanks only the condition: a judgement beside it is still refused."""
        statement = (
            "ct_search_studies read 4 record(s) for the condition Heart Failure as search s1, which proved "
            "the drug was effective."
        )
        run = Run(
            happy(
                condition=HEART_FAILURE_CONDITION,
                statements=[stmt(statement, tool="ct_search_studies", tier="database")],
            )
        )
        found = " ".join(failures_of(run))
        assert "proved" in found and "effective" in found, found
        assert "'failure'" not in found, "the searched condition is exempt, and nothing else is"

    def test_a_condition_search_that_never_succeeded_exempts_nothing(self) -> None:
        """Only a condition a search really returned for is exempt: a refused query exempts nothing."""
        outputs = ta._RunOutputs()
        refused = {
            "status": "refused",
            "search_id": "s1",
            "provenance": {"query_sent": {"query.cond": "Heart Failure"}},
        }
        outputs.record("ct_search_studies", refused)
        assert outputs.searched_conditions() == ta.NOTHING_SEARCHED
        outputs.record("ct_search_studies", {**refused, "status": "ok"})
        searched = outputs.searched_conditions()
        assert searched == ta.SearchedConditions(("Heart Failure",), ("s1",))
        sentence = "The run searched the condition Heart Failure."
        assert banned_words_in_model_text(sentence, (), searched) == []
        assert banned_words_in_model_text(sentence) == ["failure"]

    def test_one_search_does_not_buy_the_banned_word_for_the_whole_report(self) -> None:
        """ATTACK CASE. Hole found in review 2026-11-06: the model chooses the condition string, so the
        exemption cannot be a licence.

        `check_condition` only keeps the characters sane, so a run can search "Treatment Failure" or the
        bare word "Failure" and get rows back. Before the fix that one step out of fourteen made "the drug
        failed" sayable in the model's own voice anywhere in the report -- a stored judgement about a drug,
        which is what 18.0 exists to stop. Only a name introduced as the query value is exempt.
        """
        treatment = ta.SearchedConditions(("Treatment Failure",), ("s1",))
        laundered = "ClinicalTrials.gov record NCT10000004 shows treatment failure of the drug."
        assert banned_words_in_model_text(laundered, (), treatment) == ["failure"]
        bare = ta.SearchedConditions(("Failure",), ("s1",))
        assert banned_words_in_model_text("The trial was a failure.", (), bare) == ["failure"]
        # The accepted twin: the sentence the exemption exists for still passes.
        attributed = "ct_search_studies read 4 record(s) for the condition Treatment Failure as search s1."
        assert banned_words_in_model_text(attributed, (), treatment) == []

    def test_attributing_and_judging_in_one_sentence_is_refused(self) -> None:
        """ATTACK CASE, and the reason the gate is adjacency rather than co-occurrence (contract 18.37).

        These two sentences passed the first version of the exemption, which only asked whether the
        sentence mentioned the query somewhere. Both attribute AND judge, which is the laundering route
        the attribution requirement exists to close, so both are pinned here as refusals. A widening added
        to fix an over-wide guard needs a refused twin picked by someone trying to break it -- these are
        the owner's own two measurements of 2026-11-06.
        """
        treatment = ta.SearchedConditions(("Treatment Failure",), ("s1",))
        by_the_word_condition = "For this condition the drug showed treatment failure."
        by_the_search_id = "The drug showed treatment failure in search s1."
        assert banned_words_in_model_text(by_the_word_condition, (), treatment) == ["failure"]
        assert banned_words_in_model_text(by_the_search_id, (), treatment) == ["failure"]
        # The control: the same judgement with no attribution at all was always refused.
        assert banned_words_in_model_text("The drug showed treatment failure.", (), treatment) == [
            "failure"
        ]
        # The accepted twin, and the documented edge: a verdict word inside the name is acceptable when
        # the sentence is reporting the query that was sent, not what the registry found.
        asked = "ct_search_studies read 4 record(s) for the condition Treatment Failure as search s1."
        assert banned_words_in_model_text(asked, (), treatment) == []

    def test_a_name_introduced_once_is_not_exempt_the_second_time(self) -> None:
        """ATTACK CASE: the exemption is per occurrence, not per sentence once earned."""
        searched = ta.SearchedConditions(("Heart Failure",), ("s1",))
        text = "For the condition Heart Failure, the trial was a Heart Failure."
        assert banned_words_in_model_text(text, (), searched) == ["failure"]

    def test_an_attributing_sentence_does_not_license_the_sentence_beside_it(self) -> None:
        """Scoping is per sentence: the first sentence reports the query, the second asserts a judgement."""
        searched = ta.SearchedConditions(("Heart Failure",), ("s1",))
        text = (
            "ct_search_studies read 4 record(s) for the condition Heart Failure as search s1. "
            "The trial was a failure."
        )
        assert banned_words_in_model_text(text, (), searched) == ["failure"]

    def test_the_search_id_introduces_a_condition_too(self) -> None:
        """The search this run recorded introduces the name as well as the word "condition" does."""
        searched = ta.SearchedConditions(("Heart Failure",), ("s1",))
        assert banned_words_in_model_text("search s1: Heart Failure, 4 record(s).", (), searched) == []
        assert banned_words_in_model_text("search s9: Heart Failure, 4 record(s).", (), searched) == [
            "failure"
        ]

    def test_an_exempt_condition_never_blanks_part_of_a_longer_word(self) -> None:
        """Hole found in review 2026-11-06: unanchored blanking erased a word worse than it exempted.

        The replacement used to be a bare substring substitution, so exempting the condition "Safe" made
        "the drug is unsafe" pass: the guard silently stopped seeing the word, which is the worst
        direction this can fail in. Each case below is the banned word the blanking used to swallow, and
        each name is introduced as the query value, so it is the anchoring alone that refuses them.
        """
        for condition, sentence, expected in (
            ("Safe", "For the condition Safe the drug is unsafe in humans.", ["unsafe"]),
            ("Effective", "For the condition Effective the drug is ineffective.", ["ineffective"]),
            ("Prove", "For the condition Prove the result is proven.", ["proven"]),
        ):
            searched = ta.SearchedConditions((condition,), ("s1",))
            assert banned_words_in_model_text(sentence, (), searched) == expected, condition
        kept = "For this condition the drug is unsafe."
        assert ta.blank_searched_conditions(kept, ta.SearchedConditions(("Safe",), ())) == kept


# =====================================================================================================
# 2. The stop class is the rules' label, never the model's (contract 18.7)
# =====================================================================================================


class TestTheStopClassIsTheRules:
    def test_naming_the_class_the_rules_gave_is_accepted(self) -> None:
        run = Run(
            one_statement(
                stmt(
                    STOP_CLASS_STATEMENT,
                    tool="ct_stop_reasons",
                    nct_id="NCT10000004",
                    tier="computational_prediction",
                )
            )
        )
        accepted(run.blocks()[-1])

    def test_naming_a_class_the_rules_did_not_give_is_refused(self) -> None:
        """The live run the builder reported: the rules said `unclear`, the model said safety."""
        statement = (
            "ClinicalTrials.gov record NCT10000003 is classed safety_signal_recorded by the rules in code."
        )
        run = Run(
            one_statement(
                stmt(
                    statement,
                    tool="ct_stop_reasons",
                    nct_id="NCT10000003",
                    tier="computational_prediction",
                )
            )
        )
        found = " ".join(failures_of(run))
        assert "the rules classed NCT10000003 as ['unclear']" in found, found
        assert "safety_signal_recorded" in found
        assert "The class is assigned in code, not by you" in found

    def test_the_accepted_twin_names_unclear_instead(self) -> None:
        statement = (
            "ClinicalTrials.gov record NCT10000003 is classed unclear by the rules in code, because the "
            "whyStopped text the sponsor entered says nothing about why it stopped."
        )
        run = Run(
            one_statement(
                stmt(
                    statement,
                    tool="ct_stop_reasons",
                    nct_id="NCT10000003",
                    tier="computational_prediction",
                )
            )
        )
        accepted(run.blocks()[-1])

    @pytest.mark.parametrize("name", list(STOP_CLASSES))
    def test_every_class_is_covered_by_the_naming_check(self, name: str) -> None:
        assert named_stop_classes(f"the class the rules gave is {name}") == [name]

    def test_a_class_may_only_be_named_by_a_stop_reasons_statement(self) -> None:
        statement = (
            "ct_landscape_counts over search s1 reports 4 trial(s), one of them classed "
            "efficacy_readout_recorded."
        )
        run = Run(one_statement(stmt(statement, tool="ct_landscape_counts")))
        found = " ".join(failures_of(run))
        assert "only a ct_stop_reasons statement may name a stop class" in found

    def test_a_stop_text_statement_that_names_no_class_is_database_tier(self) -> None:
        run = Run(
            one_statement(
                stmt(STOP_TEXT_STATEMENT, tool="ct_stop_reasons", nct_id="NCT10000003", tier="database")
            )
        )
        accepted(run.blocks()[-1])

    def test_the_wrong_tier_for_a_class_naming_statement_is_refused(self) -> None:
        run = Run(
            one_statement(
                stmt(STOP_CLASS_STATEMENT, tool="ct_stop_reasons", nct_id="NCT10000004", tier="database")
            )
        )
        found = " ".join(failures_of(run))
        assert "a statement naming the assigned stop class is tier computational_prediction" in found

    def test_the_wrong_tier_for_a_quote_only_statement_is_refused(self) -> None:
        run = Run(
            one_statement(
                stmt(
                    STOP_TEXT_STATEMENT,
                    tool="ct_stop_reasons",
                    nct_id="NCT10000003",
                    tier="computational_prediction",
                )
            )
        )
        found = " ".join(failures_of(run))
        assert "only quotes the registry's whyStopped text is tier database" in found

    @pytest.mark.parametrize(
        "tool,tier",
        [
            ("ct_data_version", "computational_prediction"),
            ("ct_search_studies", "computational_prediction"),
            ("ct_landscape_counts", "computational_prediction"),
        ],
    )
    def test_each_tool_has_the_tier_the_contract_gives_it(self, tool: str, tier: str) -> None:
        """Each of these is the WRONG tier for its tool, so each is refused (18.41: counts are database)."""
        run = Run(one_statement(stmt("The registry holds 4 record(s).", tool=tool, tier=tier)))
        assert f"{tool} statements have tier database" in " ".join(failures_of(run))

    def test_the_tool_tier_table_files_counts_as_database(self) -> None:
        assert ta.TOOL_TIERS["ct_landscape_counts"] == "database"
        assert "ct_stop_reasons" not in ta.TOOL_TIERS, "the stop tool's tier is decided by content"
        assert set(ta.TOOL_TIERS.values()) == {"database"}


class TestCountsAreDatabaseFacts:
    """Contract 18.41 / 18.43 item 2: counts read off curated records are `database`; the stop class is
    still ours, and must never reach the database tier by riding on a count."""

    def test_a_counts_statement_as_database_is_accepted(self) -> None:
        run = Run(one_statement(stmt(COUNTS_STATEMENT, tool="ct_landscape_counts", tier="database")))
        accepted(run.blocks()[-1])

    def test_a_counts_statement_as_a_prediction_is_refused(self) -> None:
        run = Run(
            one_statement(stmt(COUNTS_STATEMENT, tool="ct_landscape_counts", tier="computational_prediction"))
        )
        assert "ct_landscape_counts statements have tier database" in " ".join(failures_of(run))

    def test_a_count_of_stopped_records_naming_no_class_is_database(self) -> None:
        statement = (
            "ct_stop_reasons over search s1 reports 2 record(s) carrying a stopped registry status or a "
            "whyStopped text, NCT10000003 among them."
        )
        run = Run(
            one_statement(stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000003", tier="database"))
        )
        accepted(run.blocks()[-1])

    def test_a_count_of_stopped_records_as_a_prediction_is_refused(self) -> None:
        statement = (
            "ct_stop_reasons over search s1 reports 2 record(s) carrying a stopped registry status or a "
            "whyStopped text, NCT10000003 among them."
        )
        run = Run(
            one_statement(
                stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000003", tier="computational_prediction")
            )
        )
        assert "as is one that only counts stopped records" in " ".join(failures_of(run))

    def test_a_class_naming_statement_as_database_is_still_refused(self) -> None:
        run = Run(
            one_statement(
                stmt(STOP_CLASS_STATEMENT, tool="ct_stop_reasons", nct_id="NCT10000004", tier="database")
            )
        )
        found = " ".join(failures_of(run))
        assert "a statement naming the assigned stop class is tier computational_prediction" in found

    def test_a_count_by_class_cannot_launder_the_class_into_the_database_tier(self) -> None:
        # ATTACK CASE: a count is now database, so wrap the class in a count and file it as database.
        statement = (
            "ct_stop_reasons over search s1 reports 2 stopped record(s); the rules in code class 1 of them "
            "efficacy_readout_recorded, NCT10000004 among them."
        )
        run = Run(
            one_statement(stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000004", tier="database"))
        )
        found = " ".join(failures_of(run))
        assert "a statement naming the assigned stop class is tier computational_prediction" in found

    def test_the_accepted_twin_of_the_count_by_class_is_a_prediction(self) -> None:
        statement = (
            "ct_stop_reasons over search s1 reports 2 stopped record(s); the rules in code class 1 of them "
            "efficacy_readout_recorded, NCT10000004 among them."
        )
        run = Run(
            one_statement(
                stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000004", tier="computational_prediction")
            )
        )
        accepted(run.blocks()[-1])

    @pytest.mark.parametrize("tier", ["database", "computational_prediction"])
    def test_a_counts_statement_naming_a_class_is_refused_at_either_tier(self, tier: str) -> None:
        # ATTACK CASE: the landscape tool is database now, so a class smuggled into ITS statement would be
        # filed as a database fact. Only a ct_stop_reasons statement may name a class, at any tier.
        statement = (
            "ct_landscape_counts over search s1 reports 4 trial(s), one of them classed "
            "efficacy_readout_recorded."
        )
        run = Run(one_statement(stmt(statement, tool="ct_landscape_counts", tier=tier)))
        assert "only a ct_stop_reasons statement may name a stop class" in " ".join(failures_of(run))


def _agent14_fixed_texts() -> dict[str, str]:
    """Every caveat / note constant agent 14 ships, found by NAME across its modules, not hand-listed.

    A string constant whose name ends in CAVEAT, NOTE or FALLBACK, and every string inside a tuple constant
    whose name ends in CAVEATS or NOTES. Enumerated so a caveat added later is checked without anyone
    remembering to add it here (CLAUDE.md: prefer a test that enumerates).
    """
    import importlib
    import re as _re

    single = _re.compile(r"(?:^|_)(CAVEAT|NOTE|FALLBACK)$")
    many = _re.compile(r"(?:^|_)(CAVEATS|NOTES)$")
    found: dict[str, str] = {}
    for module_name in (
        "bioagents.trials.ctgov",
        "bioagents.trials.landscape",
        "bioagents.trials.tools",
        "bioagents.agents.trials_analyst",
    ):
        module = importlib.import_module(module_name)
        short = module_name.rsplit(".", 1)[1]
        for name, value in vars(module).items():
            if isinstance(value, str) and single.search(name):
                found.setdefault(value, f"{short}.{name}")
            elif isinstance(value, tuple) and many.search(name):
                for index, item in enumerate(value):
                    if isinstance(item, str):
                        found.setdefault(item, f"{short}.{name}[{index}]")
    return {label: text for text, label in found.items()}


_FIXED_TEXTS = _agent14_fixed_texts()


class TestAgent14OwnTextPassesItsOwnGuard:
    """Accepted twins for `banned_words_in_model_text` (contract 18.32/18.34, 18.39): the guard has refused
    its own agent's mandatory text before. Every caveat agent 14 ships must pass it."""

    def test_the_enumeration_found_the_caveats(self) -> None:
        # Non-vacuous: the known constants are among those enumerated.
        texts = set(_FIXED_TEXTS.values())
        assert set(LANDSCAPE_CAVEATS) <= texts
        assert STOP_CLASS_CAVEAT in texts and COVERAGE_NOTE in texts
        assert set(CTGOV_NOTES) <= texts
        assert ta.NO_FINDINGS_NOTE in texts and COVERAGE_FALLBACK in texts
        from bioagents.trials.landscape import AGGREGATE_TIER_CAVEAT, DEDUP_CAVEAT

        assert AGGREGATE_TIER_CAVEAT in texts and DEDUP_CAVEAT in texts

    @pytest.mark.parametrize("label", sorted(_FIXED_TEXTS))
    def test_every_caveat_passes_the_wording_guard(self, label: str) -> None:
        assert banned_words_in_model_text(_FIXED_TEXTS[label]) == [], label

    def test_the_dedup_caveat_no_longer_says_caused(self) -> None:
        from bioagents.trials.landscape import DEDUP_CAVEAT

        assert "caused" not in DEDUP_CAVEAT
        assert "shared identifiers behind it" in DEDUP_CAVEAT

    def test_the_guard_still_bites_on_the_same_vocabulary(self) -> None:
        # The refused direction, so the passing tests above are not passing a guard that is switched off.
        assert banned_words_in_model_text("The trial failed and the drug was ineffective.") != []

    @pytest.mark.xfail(strict=True, reason="18.39: SYSTEM_PROMPT refused by its own guard; not yet fixed for agent 14")
    def test_the_system_prompt_passes_its_own_guard(self) -> None:
        assert banned_words_in_model_text(ta.SYSTEM_PROMPT) == []


class TestNamedStopClassesDoesNotOverFire:
    def test_the_bare_words_recruitment_and_administrative_do_not_fire(self) -> None:
        """Verified by the builder; these words occur in honest sentences quoting registry text."""
        assert named_stop_classes("Insufficient Recruitment was the text") == []
        assert named_stop_classes("The sponsor cited administrative reasons in its own words.") == []
        assert named_stop_classes("recruitment was slow at two sites") == []
        assert named_stop_classes("The whyStopped text is unclear to a reader.") == []

    def test_an_underscore_class_id_always_fires(self) -> None:
        assert named_stop_classes("the record is safety_signal_recorded") == ["safety_signal_recorded"]
        assert named_stop_classes("marked efficacy_readout_recorded here") == ["efficacy_readout_recorded"]

    def test_the_word_class_beside_a_class_word_fires(self) -> None:
        assert named_stop_classes("classed as recruitment by the rules") == ["recruitment"]
        assert named_stop_classes("the class is administrative") == ["administrative"]
        assert named_stop_classes("unclear is the class the rules gave") == ["unclear"]

    def test_two_classes_in_one_sentence_are_both_reported(self) -> None:
        found = named_stop_classes(
            "one record is safety_signal_recorded and another is efficacy_readout_recorded"
        )
        assert found == ["efficacy_readout_recorded", "safety_signal_recorded"]

    def test_nothing_fires_on_an_empty_statement(self) -> None:
        assert named_stop_classes("") == []


# =====================================================================================================
# 3. Numbers come from ONE recorded result of the named tool
# =====================================================================================================


class TestNumbersComeFromOneRecordedResult:
    @pytest.mark.parametrize("number", ["97", "7.5", "505050"])
    def test_a_number_the_model_invented_is_refused(self, number: str) -> None:
        statement = f"ct_landscape_counts over search s1 reports {number} distinct trial(s)."
        run = Run(one_statement(stmt(statement)))
        found = " ".join(failures_of(run))
        assert number in found and "do not appear in any one" in found, found
        assert run.report.statements == []

    def test_a_statement_naming_a_tool_that_never_ran_is_refused(self) -> None:
        script = [
            turn(search()),
            turn(search_call()),
            turn(search(query="again")),
            turn(submit("ok", statements=[stmt(COUNTS_STATEMENT)])),
            done(),
        ]
        run = Run(script)
        assert "ct_landscape_counts returned no usable result in this run" in " ".join(failures_of(run))

    def test_numbers_from_two_different_searches_may_not_be_mixed(self) -> None:
        """Each statement is checked against ONE result; pooling would let one search back another."""
        script = [
            turn(search()),
            turn(search_call(AD_CONDITION)),
            turn(counts_call("s1")),
            turn(search_call(PD_CONDITION)),
            turn(counts_call("s2")),
            turn(search(query="again")),
            turn(
                submit(
                    "ok",
                    statements=[
                        stmt(
                            "ct_landscape_counts reports an ACTUAL enrolment total of 505 in search s1 and "
                            "777 in search s2."
                        )
                    ],
                )
            ),
            done(),
        ]
        run = Run(script)
        found = " ".join(failures_of(run))
        assert "do not appear in any one ct_landscape_counts result" in found

    def test_each_search_s_own_total_is_accepted_on_its_own(self) -> None:
        """The accepted twin: the same two numbers, one per statement, each over its own result."""
        script = [
            turn(search()),
            turn(search_call(AD_CONDITION)),
            turn(counts_call("s1")),
            turn(search_call(PD_CONDITION)),
            turn(counts_call("s2")),
            turn(search(query="again")),
            turn(
                submit(
                    "ok",
                    statements=[
                        stmt("ct_landscape_counts reports an ACTUAL enrolment total of 505 for search s1."),
                        stmt("ct_landscape_counts reports an ACTUAL enrolment total of 777 for search s2."),
                    ],
                )
            ),
            done(),
        ]
        run = Run(script)
        accepted(run.blocks()[-1])

    def test_a_number_inside_a_quote_the_model_invented_is_still_checked(self) -> None:
        statement = 'ct_landscape_counts over search s1 reports "97 distinct trial(s)" in this snapshot.'
        run = Run(one_statement(stmt(statement)))
        assert "97" in " ".join(failures_of(run))

    def test_a_claim_number_must_appear_in_its_own_quotes(self) -> None:
        text = CLAIM_TEXT + " It covers 12 independent cohorts."
        run = Run(happy(claims=[claim(statement=text)]))
        found = " ".join(failures_of(run))
        assert "12" in found and "do not appear in this" in found, found

    def test_a_claim_whose_numbers_are_all_in_its_quote_is_accepted(self) -> None:
        """The accepted twin: "phase 3" really is inside the verified quote."""
        run = Run(
            happy(
                claims=[
                    claim(statement="No peer-reviewed publication reports a phase 3 outcome for this programme.")
                ]
            )
        )
        accepted(run.blocks()[-1])


class TestThePercentageDenominator:
    def test_the_percentage_with_its_denominator_is_accepted(self) -> None:
        run = Run(one_statement(stmt(COUNTS_STATEMENT)))
        accepted(run.blocks()[-1])
        assert "50.0%" in run.report.statements[0].statement

    def test_a_percentage_without_its_denominator_is_refused(self) -> None:
        statement = (
            "ct_landscape_counts over search s1 reports that 50.0% of completed trials carry posted results."
        )
        run = Run(one_statement(stmt(statement)))
        found = " ".join(failures_of(run))
        assert "a percentage must be written with its denominator" in found
        assert "COMPLETED only" in found and "[2]" in found

    def test_the_number_of_trials_is_not_an_accepted_denominator(self) -> None:
        """`n_trials` beside `percent_with_results` is the shape of the wave 6 bug."""
        statement = (
            "ct_landscape_counts over search s1 reports that 50.0% of the 4 trial(s) read carry posted "
            "results."
        )
        run = Run(one_statement(stmt(statement)))
        assert "a percentage must be written with its denominator" in " ".join(failures_of(run))

    def test_the_word_percent_counts_as_a_percentage_too(self) -> None:
        statement = "ct_landscape_counts over search s1 reports 50.0 percent of completed trials with results."
        run = Run(one_statement(stmt(statement)))
        assert "a percentage must be written with its denominator" in " ".join(failures_of(run))

    def test_with_no_completed_record_the_tool_reports_no_percentage_at_all(self) -> None:
        script = [
            turn(search()),
            turn(search_call(AD_CONDITION, status="TERMINATED")),
            turn(counts_call()),
            turn(search(query="again")),
            turn(submit("not_found", message="No completed record, so no proportion is reported.")),
            done(),
        ]
        run = Run(script)
        counts = run.result_for("ct_landscape_counts")
        assert counts["percent_with_results"] is None
        assert counts["n_completed"] == 0
        assert "no proportion of completed trials with posted results is reported" in " ".join(
            str(item) for item in counts["statements"]
        )
        accepted(run.blocks()[-1])

    def test_the_percentage_written_as_the_tool_reported_it_is_accepted(self) -> None:
        """The accepted twin of the rule below: 33.3 is what the tool returned, so 33.3 passes.

        This test used to record the looser behaviour (33 "rounds to" 33.3 and was accepted). The owner's
        decision of 2026-11-06 aligned agent 14 with contract 17.6 -- a whole number must EQUAL the value
        it reports -- so the same run is written here the way the rule requires.
        """
        script = [
            turn(search()),
            turn(search_call(VASCULAR)),
            turn(counts_call()),
            turn(search(query="again")),
            turn(
                submit(
                    "ok",
                    statements=[
                        stmt(
                            "ct_landscape_counts over search s1 reports 1 of 3 completed trial(s) with "
                            "posted results (33.3% of 3 completed trial(s))."
                        )
                    ],
                )
            ),
            done(),
        ]
        run = Run(script)
        assert run.result_for("ct_landscape_counts")["percent_with_results"] == 33.3
        accepted(run.blocks()[-1])

    def test_a_whole_number_must_equal_the_value_it_reports(self) -> None:
        """Fixed 2026-11-06 (owner's call): "33%" no longer passes for 33.3 (contract 17.6)."""
        script = [
            turn(search()),
            turn(search_call(VASCULAR)),
            turn(counts_call()),
            turn(search(query="again")),
            turn(
                submit(
                    "ok",
                    statements=[
                        stmt(
                            "ct_landscape_counts over search s1 reports 1 of 3 completed trial(s) with "
                            "posted results (33% of 3 completed trial(s))."
                        )
                    ],
                )
            ),
            done(),
        ]
        run = Run(script)
        assert "do not appear in any one" in " ".join(failures_of(run))

    def test_a_percentage_that_is_simply_wrong_is_refused(self) -> None:
        """40 is not 33.3 at any precision. (The run's clock is pinned, or the time of day could back it:
        see TestProvenanceIsNotEvidence.)"""
        script = [
            turn(search()),
            turn(search_call(VASCULAR)),
            turn(counts_call()),
            turn(search(query="again")),
            turn(
                submit(
                    "ok",
                    statements=[
                        stmt(
                            "ct_landscape_counts over search s1 reports 1 of 3 completed trial(s) with "
                            "posted results (40% of 3 completed trial(s))."
                        )
                    ],
                )
            ),
            done(),
        ]
        run = Run(script)
        assert "40" in " ".join(failures_of(run))


class TestProvenanceIsNotEvidence:
    """A number must come from a tool's *findings*, not from the stamp on the envelope.

    `_backing_failures` used to hand `_missing_numbers` the whole tool result, provenance included, so the
    tool version string, the endpoint URL and the run's own timestamps all became numbers that could back
    a statement. Contract 17.5 settled the opposite for agents 8 and 9 ("per-target / per-record scope
    and provenance exclusion are unchanged") and 17.6 kept that clause; `_candidate_numbers` now skips
    `provenance` at every depth (fixed 2026-11-06).
    """

    RESULT: dict[str, Any] = {
        "status": "ok",
        "n_trials": 4,
        "provenance": {
            "source": "ClinicalTrials.gov API v2 (clinicaltrials.gov/api/v2)",
            "tool_version": "bioagents.trials.landscape/0.1",
            "timestamp": "2026-11-06T09:47:00+00:00",
            "retrieved_at": "2026-11-06T09:47:00+00:00",
        },
    }

    def test_a_number_in_the_body_is_backed(self) -> None:
        assert ta._missing_numbers("4 trial(s) were counted", self.RESULT) == []

    def test_the_same_number_in_the_body_is_still_evidence(self) -> None:
        """The accepted twin: 47 is refused below because it was only the minute on the stamp.

        The same statement against a result that really counted 47 trials passes, so the fix excluded
        provenance rather than the number 47. (This test used to record the broken behaviour: it asserted
        that the clock reading backed the statement.)
        """
        counted = {**self.RESULT, "n_trials": 47}
        assert ta._missing_numbers("47 trial(s) were counted", counted) == []

    def test_a_number_that_appears_only_in_provenance_is_not_evidence(self) -> None:
        """Fixed 2026-11-06: the tool version (0.1) and the minute of the run are not findings.

        Found because a test asserting that "40%" is refused passed or failed depending on the time of day.
        """
        assert ta._missing_numbers("the index is 0.1", self.RESULT) == [0.1]
        assert ta._missing_numbers("47 trial(s) were counted", self.RESULT) == [47.0]

    def test_a_quoted_number_is_not_verified_by_the_stamp_on_the_envelope(self) -> None:
        """The other half of the same fix, found in review 2026-11-06.

        `blank_verified_quotes` exempts a quoted span that merely occurs in a recorded result's text, and
        an exempted span is not number-checked at all. With provenance in that text, `reports "47" ...`
        was waved through by the minute the run happened and then never checked against the result -- the
        number escaped both halves of the guard. `_RunEvidence` now records results without provenance.
        """
        said = "4 completed trial(s) carry posted results"
        evidence = ta._RunEvidence()
        evidence.record("ct_landscape_counts", {**self.RESULT, "statements": [said]})
        texts = evidence.texts()
        assert said in texts[0] and "09:47:00" not in texts[0] and "landscape/0.1" not in texts[0]
        assert ta._numbers_in('the tool reports "47" distinct trial(s)', texts) == [(47.0, 0)]
        # The accepted twin: a quoted span that really is in the result's body is still exempt, so the
        # mechanism still works -- it is provenance that stopped being evidence, not quoting.
        assert ta._numbers_in(f'the tool reports "{said}"', texts) == []


# =====================================================================================================
# 4. Only records this run read, and only after a completed retrieval
# =====================================================================================================


class TestRecordsAndRetrieval:
    def test_an_nct_id_this_run_never_read_is_refused(self) -> None:
        statement = (
            "ClinicalTrials.gov record NCT09999999: registry status TERMINATED; the record states no "
            "whyStopped text."
        )
        run = Run(
            one_statement(
                stmt(statement, tool="ct_stop_reasons", nct_id="NCT09999999", tier="database")
            )
        )
        found = " ".join(failures_of(run))
        assert "['NCT09999999'] was not read in this run" in found
        assert run.report.nct_ids == []

    def test_a_record_the_run_did_read_is_accepted(self) -> None:
        """The accepted twin: one digit different and the id is one a tool returned."""
        statement = (
            "ClinicalTrials.gov record NCT10000003: registry status TERMINATED; whyStopped text as "
            f'recorded: "{SPONSOR_DECISION}".'
        )
        run = Run(
            one_statement(
                stmt(statement, tool="ct_stop_reasons", nct_id="NCT10000003", tier="database")
            )
        )
        accepted(run.blocks()[-1])
        assert run.report.nct_ids == ["NCT10000003"]

    def test_a_per_record_statement_needs_an_nct_id(self) -> None:
        run = Run(
            one_statement(
                stmt(STOP_TEXT_STATEMENT.replace("NCT10000003", "the record"), tool="ct_stop_reasons",
                     tier="database")
            )
        )
        assert "is about one record, so nct_id is required" in " ".join(failures_of(run))

    def test_a_search_statement_needs_no_nct_id(self) -> None:
        run = Run(one_statement(stmt(SEARCH_STATEMENT, tool="ct_search_studies", tier="database")))
        accepted(run.blocks()[-1])

    def test_no_report_is_stored_without_a_completed_vector_search(self) -> None:
        script = [
            turn(version_call()),
            turn(search_call()),
            turn(counts_call()),
            turn(submit("ok", statements=[stmt(COUNTS_STATEMENT)])),
            done(),
        ]
        run = Run(script)
        assert "every report needs at least one completed vector_search" in " ".join(failures_of(run))
        assert run.report.status == "error"
        assert run.report.literature_searched is False

    def test_not_found_also_needs_a_completed_vector_search(self) -> None:
        run = Run([turn(submit("not_found", message="Nothing in the registry for this request.")), done()])
        assert "every report needs at least one completed vector_search" in " ".join(failures_of(run))

    def test_a_failed_vector_search_does_not_count_as_a_search(self) -> None:
        """A search that raised is not a search: `searched` is set only after the tool returned."""
        embedder = RaisingEmbedder()
        run = Run(happy(statements=[stmt(COUNTS_STATEMENT)]), embedder=embedder)
        assert embedder.calls >= 1
        assert "every report needs at least one completed vector_search" in " ".join(failures_of(run))
        assert "acct_SECRET" not in json.dumps(run.report.model_dump(), default=str)

    def test_nothing_retrieved_is_a_not_found_answer_rather_than_an_answer_from_memory(self) -> None:
        run = Run(
            [
                turn(search()),
                turn(submit("not_found", message="The registry holds no record for this request.")),
                done(),
            ],
            rows=[],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "not_found"
        assert run.report.statements == [] and run.report.claims == []
        assert run.report.message == "The registry holds no record for this request."

    def test_not_found_may_not_carry_statements_or_claims(self) -> None:
        run = Run(happy(status="not_found", statements=[stmt(COUNTS_STATEMENT)]))
        assert "not_found must not carry statements or claims" in " ".join(failures_of(run))

    def test_ok_needs_a_registry_read_and_a_statement(self) -> None:
        run = Run([turn(search()), turn(submit("ok")), done()])
        found = " ".join(failures_of(run))
        assert "ok needs at least one ClinicalTrials.gov read in this run" in found
        assert "ok needs at least one statement about a tool result of this run" in found

    def test_a_chunk_that_was_not_retrieved_cannot_be_cited(self) -> None:
        run = Run(happy(claims=[claim(citations=[quote_cite(chunk_id=42)])]))
        assert "chunk_id 42 was not retrieved in this run" in " ".join(failures_of(run))

    def test_a_quote_that_is_not_verbatim_is_refused(self) -> None:
        run = Run(happy(claims=[claim(citations=[quote_cite(text="No publication reports any outcome")])]))
        found = " ".join(failures_of(run))
        assert "quote for chunk_id 1 failed" in found

    def test_a_quote_over_forty_words_is_refused(self) -> None:
        long_chunk = " ".join(f"word{index}" for index in range(60))
        long_quote = " ".join(f"word{index}" for index in range(45))
        run = Run(
            happy(claims=[claim(statement="A long passage is quoted.", citations=[quote_cite(text=long_quote)])]),
            rows=[make_row(1, text=long_chunk)],
        )
        assert "quote for chunk_id 1 failed" in " ".join(failures_of(run))

    def test_a_metadata_citation_must_name_a_document_this_run_returned(self) -> None:
        bad = {"kind": "metadata", "document_id": 999, "field": "pub_year", "value": "2023"}
        run = Run(happy(claims=[claim(citations=[bad])]))
        assert "document_id 999 was not returned by any tool in this run" in " ".join(failures_of(run))

    def test_the_model_can_correct_itself_after_a_rejection(self) -> None:
        script = [
            turn(search()),
            turn(version_call()),
            turn(search_call()),
            turn(counts_call()),
            turn(stop_call()),
            turn(submit("ok", statements=[stmt(COUNTS_STATEMENT.replace("50.0", "97.0"))])),
            turn(submit("ok", statements=[stmt(COUNTS_STATEMENT)])),
            done(),
        ]
        run = Run(script)
        assert run.report.status == "ok", run.submissions()
        assert len(run.report.statements) == 1
        assert [item["accepted"] for item in run.submissions()] == [False, True]


# =====================================================================================================
# 5. No dossier write at all (contract 18.9)
# =====================================================================================================


class TestNothingIsWrittenToTheDossier:
    def test_the_module_declares_that_it_writes_no_finding(self) -> None:
        assert WRITES_DOSSIER_FINDINGS is False
        assert "findings" not in TrialsReport.model_fields
        assert TrialsReport.model_fields["writes_dossier_findings"].default is False
        assert SOURCE_AGENT == "agent14_trials_analyst"

    def test_a_full_run_executes_sql_and_none_of_it_writes(self) -> None:
        script = [
            turn(search()),
            turn(call("dossier_lookup", gene="APOE")),
            turn(version_call()),
            turn(search_call()),
            turn(counts_call()),
            turn(stop_call()),
            turn(search(query="again")),
            turn(submit("ok", statements=good_statements(), claims=[claim()])),
            done(),
        ]
        run = Run(script)
        assert run.report.status == "ok", run.submissions()
        executed = run.sql()
        assert executed, "the run must really talk to the database, or this test proves nothing"
        assert any("SELECT" in sql.upper() for sql in executed)
        for sql in executed:
            upper = sql.upper()
            assert "INSERT" not in upper, sql
            assert "UPDATE " not in upper, sql
            assert "DELETE" not in upper, sql

    def test_nothing_in_the_report_names_a_dossier_finding(self) -> None:
        run = Run(happy(claims=[claim()]))
        dumped = json.dumps(run.report.model_dump(), default=str)
        assert '"dossier_findings"' not in dumped
        assert '"findings"' not in dumped
        assert run.report.writes_dossier_findings is False
        assert ta.NO_FINDINGS_NOTE in run.report.caveats
        assert "Nothing from this run is written to the gene dossier" in ta.NO_FINDINGS_NOTE
        assert "not a fact about a gene" in ta.NO_FINDINGS_NOTE

    def test_the_dossier_lookup_is_registered_but_read_only(self) -> None:
        assert "dossier_lookup" in {spec.name for spec in real_registry().specs()}
        run = Run([turn(call("dossier_lookup", gene="APOE")), done()])
        assert run.session.retrieved_ids == set()


# =====================================================================================================
# 6. Coverage is stated, always, and in code (contract 18.0)
# =====================================================================================================


class TestCoverageIsAlwaysStated:
    def test_every_report_carries_coverage_and_the_snapshot(self) -> None:
        run = Run(happy())
        assert run.report.coverage
        assert run.report.data_timestamp == DATA_TIMESTAMP
        joined = " ".join(run.report.coverage)
        assert DATA_TIMESTAMP in joined
        assert "not all trials are registered" in joined.lower()
        assert "results are often absent" in joined.lower()
        assert f'"{AD_CONDITION}"' in joined

    def test_coverage_is_stated_even_when_nothing_was_searched(self) -> None:
        run = Run([turn(search()), done("I will stop here.")])
        assert run.report.status == "error"
        assert run.report.coverage
        assert "No ClinicalTrials.gov query was recorded in this run" in run.report.coverage[0]
        assert COVERAGE_NOTE in run.report.coverage[0]

    def test_a_heart_failure_run_states_coverage_and_does_not_raise(self) -> None:
        run = Run(happy(statements=[], status="not_found", condition=HEART_FAILURE_CONDITION,
                        message="Scope: registry records only."))
        assert run.report.coverage
        assert f'"{HEART_FAILURE_CONDITION}"' in run.report.coverage[0]
        assert run.report.coverage[0] != COVERAGE_FALLBACK
        assert run.report.status == "not_found"

    def test_the_fixed_note_replaces_a_sentence_that_cannot_be_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The teeth: coverage is unconditional, so a raising sentence becomes the note, not nothing."""

        def explode(_provenance: Any) -> str:
            raise ValueError("generated statement uses banned wording ['failure']")

        monkeypatch.setattr(ta, "coverage_statement", explode)
        run = Run(happy(statements=[], status="not_found", message="Scope: registry records only."))
        assert run.report.coverage == [COVERAGE_FALLBACK]
        assert run.report.status == "not_found"

    def test_coverage_sentences_never_raise_and_never_come_back_empty(self) -> None:
        assert coverage_sentences([], "") and "No ClinicalTrials.gov query" in coverage_sentences([], "")[0]
        assert DATA_TIMESTAMP in coverage_sentences([], DATA_TIMESTAMP)[0]

    def test_the_caveats_every_report_carries(self) -> None:
        run = Run(happy())
        assert set(CTGOV_NOTES) <= set(run.report.caveats)
        assert set(LANDSCAPE_CAVEATS) <= set(run.report.caveats), "a counted report carries the count caveats"
        assert STOP_CLASS_CAVEAT in run.report.caveats
        assert len(run.report.caveats) == len(set(run.report.caveats)), "no caveat is repeated"

    def test_the_searches_and_the_counts_on_the_report_come_from_code(self) -> None:
        run = Run(happy())
        assert [view["search_id"] for view in run.report.searches] == ["s1"]
        assert run.report.searches[0]["total_count"] == 4
        assert run.report.searches[0]["condition"] == AD_CONDITION
        assert len(run.report.landscapes) == 1
        assert run.report.landscapes[0].percent_with_results == 50.0
        assert [reason.nct_id for reason in run.report.stop_reasons] == ["NCT10000003", "NCT10000004"]
        assert run.report.licence.startswith("ClinicalTrials.gov")
        assert run.report.commercial_use_ok is True


# =====================================================================================================
# 7. Loop discipline (CLAUDE.md rules 3 and 6)
# =====================================================================================================


class TestLoopDiscipline:
    def test_max_steps_is_enforced_and_reported_as_its_own_status(self) -> None:
        run = Run([turn(search()) for _ in range(MAX_STEPS + 4)])
        assert run.report.status == "max_steps"
        assert len(run.requests) == MAX_STEPS == 14
        assert str(MAX_STEPS) in run.report.message
        assert run.report.statements == [] and run.report.claims == []
        assert run.report.coverage, "coverage is stated even when the loop ran out of steps"

    def test_every_llm_call_carries_the_timeout_from_settings(self) -> None:
        run = Run(happy())
        assert {request.timeout_s for request in run.requests} == {Settings().llm_timeout_s}
        other = Run([done()], settings=Settings(llm_timeout_s=7.5))
        assert [request.timeout_s for request in other.requests] == [7.5]

    def test_the_model_comes_from_settings_and_is_never_hardcoded(self) -> None:
        run = Run([done()])
        assert {request.model for request in run.requests} == {"claude-haiku-5-5"}
        assert Settings().agent_model == "claude-haiku-5-5"
        other = Run([done()], settings=Settings(agent_model="claude-opus-5-5"))
        assert [request.model for request in other.requests] == ["claude-opus-5-5"]

    def test_the_claude_5_rules_hold_on_every_request(self) -> None:
        run = Run(happy())
        assert_claude5_rules(run.requests)

    def test_assistant_content_is_replayed_unchanged(self) -> None:
        run = Run(happy())
        assert_assistant_content_replayed(run.requests, run.script)

    def test_retries_use_exponential_backoff_with_an_injected_sleep(self) -> None:
        waits: list[float] = []

        def wrap(inner: Any) -> RetryingClient:
            return RetryingClient(
                inner, RetryPolicy(max_attempts=4, base_delay_s=1.0, jitter=0.2),
                sleep=waits.append, rng=lambda: 0.5,
            )

        script = [
            LLMRateLimitError("429"),
            LLMRateLimitError("429"),
            turn(search()),
            turn(submit("not_found", message="Nothing in the registry for this request.")),
            done(),
        ]
        run = Run(script, wrap_llm=wrap)
        assert waits == [1.0, 2.0], waits
        assert all(later > earlier for earlier, later in zip(waits, waits[1:], strict=False))
        assert run.report.status == "not_found", run.report.message

    def test_a_retry_budget_that_runs_out_is_a_status_not_an_exception(self) -> None:
        waits: list[float] = []

        def wrap(inner: Any) -> RetryingClient:
            return RetryingClient(
                inner, RetryPolicy(max_attempts=3, base_delay_s=2.0, jitter=0.0),
                sleep=waits.append, rng=lambda: 0.5,
            )

        run = Run([LLMRateLimitError("429")] * 5, wrap_llm=wrap)
        assert waits == [2.0, 4.0], waits
        assert run.report.status == "error"
        assert "LLMRateLimitError" in run.report.message

    def test_a_refusal_is_a_clean_status(self) -> None:
        run = Run([refusal()])
        assert run.report.status == "refused"
        assert "the model refused" in run.report.message
        assert run.report.statements == [] and run.report.claims == []
        assert run.report.coverage

    def test_a_refusal_after_tool_calls_is_still_a_refusal(self) -> None:
        run = Run([turn(search()), refusal("I will not do that.")])
        assert run.report.status == "refused"

    def test_an_llm_failure_is_a_status_not_an_exception(self) -> None:
        run = Run([LLMRateLimitError("slow down")])
        assert run.report.status == "error"
        assert "LLMRateLimitError" in run.report.message

    def test_a_run_that_never_submits_returns_a_status_not_the_model_s_prose(self) -> None:
        run = Run([turn(search()), done("The drug failed and the trial proved nothing.")])
        assert run.report.status == "error"
        assert "failed" not in run.report.message and "proved" not in run.report.message
        assert run.report.statements == []

    @pytest.mark.parametrize("question", ["", "   ", "z" * 2001])
    def test_an_unusable_question_never_reaches_the_model(self, question: str) -> None:
        run = Run([done()], question=question)
        assert run.report.status == "error"
        assert run.requests == []
        assert run.report.coverage

    def test_a_misconfigured_http_client_is_an_error_before_the_loop(self) -> None:
        from bioagents.genomics.cache import ALLOWED_HOSTS, GenomicsHTTPClient

        wrong = GenomicsHTTPClient(None, allowed_hosts=ALLOWED_HOSTS)
        try:
            run = Run([done()], http=wrong)
            assert run.report.status == "error"
            assert "could not be built" in run.report.message
            assert run.requests == []
        finally:
            wrong.close()

    def test_every_step_is_logged_with_tool_inputs_duration_and_output(self) -> None:
        run = Run(happy(claims=[claim()]))
        records = run.sink.records
        assert run.report.run_id == RUN_ID
        assert {item.run_id for item in records} == {RUN_ID}
        assert [item.step_index for item in records] == list(range(len(records)))
        kinds = {item.kind for item in records}
        assert {"llm", "tool", "guard"} <= kinds, kinds
        logged = {item.name for item in records if item.kind == "tool"}
        for expected in (
            "vector_search",
            "ct_data_version",
            "ct_search_studies",
            "ct_landscape_counts",
            "ct_stop_reasons",
            "submit_report",
        ):
            assert expected in logged, (expected, logged)
        for item in records:
            assert item.duration_ms >= 0
            assert isinstance(item.inputs, dict)
        # Every step the model caused carries what the tool returned. The tools' own inner timing spans
        # (`ctgov_search`, `ctgov_version`, ...) are extra: they record the inputs and the duration but
        # never call `StepHandle.set_output`, so they are excluded here and reported as an observation.
        model_facing = {spec.name for spec in real_registry().specs()}
        for item in records:
            if item.kind == "tool" and item.name in model_facing:
                assert item.output is not None, item.name
        step = next(item for item in records if item.kind == "tool" and item.name == "ct_search_studies")
        assert step.inputs["condition"] == AD_CONDITION
        assert "search_id" in str(step.output)
        submitted = next(item for item in records if item.name == "submit_report")
        assert "accepted" in str(submitted.output)

    def test_one_step_logger_per_run_covers_the_tools_too(self) -> None:
        run = Run(happy())
        names = {item.name for item in run.sink.records}
        assert {"ctgov_search", "ctgov_landscape", "ctgov_stop_reasons"} <= names
        assert {"ct_search_studies:read", "ct_landscape_counts:computed"} <= names

    def test_the_run_works_with_no_step_logger_supplied(self) -> None:
        run = Run(happy(), logger=None)
        assert run.report.status == "ok", run.submissions()
        assert run.report.run_id and run.report.run_id != RUN_ID


# =====================================================================================================
# 8. Argument validation at the boundary (rule 4) and the strict-tool budget
# =====================================================================================================


def real_registry(settings: Settings | None = None) -> ToolRegistry:
    """Agent 14's real registry, built offline: no tool body runs here."""
    api = registry_api()
    http = ct_client(api.router())
    tools, _ledger = make_trials_tools(http)
    try:
        return ta._registry(
            tools,
            outputs=ta._RunOutputs(),
            evidence=ta._RunEvidence(),
            searched=threading.Event(),
            sink=[],
            conn_factory=FakeConnectionFactory(corpus([make_row(1, text=CHUNK)])),
            embedder=FakeEmbedder(),
            session=RetrievalSession(),
            settings=settings or Settings(),
        )
    finally:
        http.close()


class TestArgumentValidation:
    @pytest.mark.parametrize(
        "name,arguments",
        [
            ("ct_search_studies", {"condition": "ALS", "intervention": "", "status": "", "phase": ""}),
            (
                "ct_search_studies",
                {"condition": "", "intervention": "", "status": "", "phase": "", "max_studies": 10},
            ),
            (
                "ct_search_studies",
                {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 0},
            ),
            (
                "ct_search_studies",
                {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 1001},
            ),
            (
                "ct_search_studies",
                {
                    "condition": AD_CONDITION,
                    "intervention": "",
                    "status": "",
                    "phase": "",
                    "max_studies": 10,
                    "extra": 1,
                },
            ),
            ("ct_get_study", {"nct_id": "NCT1234567"}),
            ("ct_get_study", {"nct_id": "nct12345678"}),
            ("ct_primary_endpoints", {"nct_id": ""}),
            ("ct_landscape_counts", {"search_id": "x1"}),
            ("ct_stop_reasons", {"search_id": "s1234"}),
            ("ct_data_version", {"refresh": True}),
            ("vector_search", {"query": "trials", "k": 0}),
            ("vector_search", {"query": "trials", "k": 11}),
            ("vector_search", {"query": "trials", "year_from": 1999}),
            ("get_chunk", {"chunk_id": 0}),
            ("get_document_metadata", {"document_id": 1, "pmid": "123"}),
            ("dossier_lookup", {"gene": "", "limit": 5}),
            ("dossier_lookup", {"gene": "APOE", "limit": 51}),
        ],
    )
    def test_a_bad_argument_is_refused_before_the_tool_body_runs(
        self, name: str, arguments: dict[str, Any]
    ) -> None:
        run = Run([turn(call(name, **arguments)), done()])
        block = run.blocks()[0]
        assert block["is_error"] is True, block
        assert "Invalid arguments" in str(block["content"])
        if name.startswith("ct_"):
            assert run.api.studies_params == [] or name == "ct_search_studies"

    @pytest.mark.parametrize(
        "name,arguments",
        [
            ("ct_data_version", {}),
            (
                "ct_search_studies",
                {"condition": AD_CONDITION, "intervention": "", "status": "", "phase": "", "max_studies": 1},
            ),
            (
                "ct_search_studies",
                {
                    "condition": AD_CONDITION,
                    "intervention": "lecanemab",
                    "status": "COMPLETED",
                    "phase": "PHASE3",
                    "max_studies": 1000,
                },
            ),
            ("ct_get_study", {"nct_id": "NCT10000001"}),
            ("ct_primary_endpoints", {"nct_id": "NCT10000001"}),
            ("vector_search", {"query": "trials", "k": 1}),
            ("vector_search", {"query": "trials", "k": 10}),
            ("vector_search", {"query": "trials", "year_from": 2020}),
            ("get_chunk", {"chunk_id": 1}),
        ],
    )
    def test_the_accepted_twin_of_each_edge_goes_through(self, name: str, arguments: dict[str, Any]) -> None:
        run = Run([turn(call(name, **arguments)), done()])
        block = run.blocks()[0]
        assert block["is_error"] is False, block["content"]

    @pytest.mark.parametrize(
        "body",
        [
            {"status": "refused", "message": "", "statements": [], "claims": []},
            {"status": "error", "message": "", "statements": [], "claims": []},
            {"status": "ok", "message": "", "statements": [], "claims": [], "extra": 1},
            {"status": "ok", "message": "z" * 2001, "statements": [], "claims": []},
            {"status": "ok", "message": "", "statements": [stmt(COUNTS_STATEMENT)] * 26, "claims": []},
            {"status": "ok", "message": "", "statements": [], "claims": [claim()] * 21},
            {"status": "ok", "message": "", "statements": [], "claims": [{"statement": "x", "citations": []}]},
            {"status": "ok", "message": "", "claims": []},
            {"status": "ok", "message": "", "statements": []},
        ],
    )
    def test_a_malformed_submission_never_reaches_the_guard(self, body: dict[str, Any]) -> None:
        run = Run([turn(search(), call("submit_report", **body)), done()])
        any_rejection(run.blocks()[-1])
        assert run.report.status in {"error", "max_steps"}

    @pytest.mark.parametrize(
        "body",
        [
            {"tool": "not_a_tool", "nct_id": "", "statement": "x", "evidence_tier": "database"},
            {"tool": "ct_stop_reasons", "nct_id": "NCT1", "statement": "x", "evidence_tier": "database"},
            {"tool": "ct_stop_reasons", "nct_id": "", "statement": "", "evidence_tier": "database"},
            {"tool": "ct_stop_reasons", "nct_id": "", "statement": "...", "evidence_tier": "database"},
            {"tool": "ct_stop_reasons", "nct_id": "", "statement": "z" * 801, "evidence_tier": "database"},
            {"tool": "ct_stop_reasons", "nct_id": "", "statement": "x", "evidence_tier": "literature"},
            {"tool": "ct_stop_reasons", "nct_id": "", "statement": "x", "evidence_tier": "database", "extra": 1},
            {"tool": "ct_stop_reasons", "nct_id": "", "statement": "x"},
        ],
    )
    def test_a_malformed_statement_is_rejected_by_the_schema(self, body: dict[str, Any]) -> None:
        run = Run(happy(statements=[body]))
        any_rejection(run.blocks()[-1])
        assert run.report.status == "error"

    @pytest.mark.parametrize(
        "citation",
        [
            {"kind": "hearsay", "chunk_id": 1, "quote": QUOTE},
            {"kind": "quote", "chunk_id": 1},
            {"kind": "quote", "quote": QUOTE},
            {"kind": "quote", "chunk_id": 1, "quote": QUOTE, "document_id": 101},
            {"kind": "metadata", "document_id": 101, "field": "not_a_field", "value": "2023"},
            {"kind": "metadata", "document_id": 101, "field": "pub_year", "value": "", "chunk_id": 1},
        ],
    )
    def test_a_malformed_citation_is_rejected_by_the_schema(self, citation: dict[str, Any]) -> None:
        run = Run(happy(claims=[claim(citations=[citation])]))
        any_rejection(run.blocks()[-1])

    def test_a_valid_metadata_citation_is_accepted(self) -> None:
        # Since contract 19.6 the value is compared with the document record (the fake database holds 2023)
        # and a metadata-only claim must state the cited value and nothing more (12.8).
        good = {"kind": "metadata", "document_id": 101, "field": "pub_year", "value": "2023"}
        run = Run(happy(claims=[claim(statement="The paper was published in 2023.", citations=[good])]))
        accepted(run.blocks()[-1])

    def test_a_metadata_citation_that_differs_from_the_document_record_is_rejected(self) -> None:
        """The refused twin of the above: the record says 2023, the citation says 2021."""
        bad = {"kind": "metadata", "document_id": 101, "field": "pub_year", "value": "2021"}
        run = Run(happy(claims=[claim(statement="The paper was published in 2021.", citations=[bad])]))
        assert any("does not match" in failure for failure in failures_of(run))

    def test_a_metadata_only_claim_that_states_more_than_the_record_is_rejected(self) -> None:
        good = {"kind": "metadata", "document_id": 101, "field": "pub_year", "value": "2023"}
        statement = "The paper, published in 2023, reports the programme failed."
        run = Run(happy(claims=[claim(statement=statement, citations=[good])]))
        assert any("says more than the cited document record" in f for f in failures_of(run))

    def test_every_advertised_schema_forbids_unknown_properties(self) -> None:
        for spec in real_registry().specs():
            assert spec.input_schema.get("additionalProperties") is False, spec.name

    def test_ct_data_version_advertises_no_arguments(self) -> None:
        spec = next(item for item in real_registry().specs() if item.name == "ct_data_version")
        assert spec.input_schema.get("properties") == {}

    def test_the_registry_holds_exactly_the_tools_the_contract_lists(self) -> None:
        assert {spec.name for spec in real_registry().specs()} == {
            "ct_data_version",
            "ct_search_studies",
            "ct_get_study",
            "ct_landscape_counts",
            "ct_stop_reasons",
            "ct_primary_endpoints",
            "vector_search",
            "get_chunk",
            "get_document_metadata",
            "dossier_lookup",
            "submit_report",
        }

    def test_every_tool_has_a_positive_timeout(self) -> None:
        registry = real_registry()
        for name, tool in registry._tools.items():
            assert tool.timeout_s > 0, name

    def test_submit_report_is_critical_and_sent_strict(self) -> None:
        registry = real_registry()
        assert registry.get("submit_report").critical is True
        assert_strict_within_budget(registry.specs(), critical=["submit_report"])

    def test_submit_report_is_strict_through_the_real_loop(self) -> None:
        run = Run([done()])
        by_name = {spec.name: spec.strict for spec in run.requests[0].tools}
        assert by_name["submit_report"] is True
