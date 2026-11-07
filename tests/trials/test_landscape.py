"""Agent 14 piece 7.7, `trials/landscape.py`: counts and stop classes (contract 18.7, binding 18.0).

Written from the contract, not from the implementation's wording. What is attacked, in the order of what
it would cost if it broke:

1. **A registry record is not a result.** No sentence this module writes may say a trial or a drug failed,
   was ineffective, was safe, worked, succeeded or proved anything, and `efficac(y|ies)` is banned in our
   own voice (contract 18.21 item 1). The sponsor's own `whyStopped` survives as an attributed quote.
2. **The stop class is assigned by rule in code and `unclear` is the default.** "Sponsor Decision",
   "Sponsor's Decision" and "Business reasons" are `unclear`, never a failure, and the uninformative
   pattern names only the *rule*, so a text that also records a readout is still classed by the
   informative rule.
3. **Rule order is the decision.** The table is safety -> recruitment-futility -> efficacy -> recruitment
   -> administrative; a text matching two rules gets the earlier one, and re-ordering the table changes
   the answer. That is what makes the order load-bearing rather than incidental.
4. **The safety rules are negation- and context-aware, but not eager.** Three real texts that mention
   safety without recording one are discounted; a real safety text, and a safety text that *also* names
   what was measured, still class `safety_signal_recorded`. A classifier that discounts too easily would
   hide a safety signal, so that direction is tested hardest.
5. **Every count is over the de-duplicated list and every percentage states its denominator.**
   `percent_with_results` is over COMPLETED records only; with no completed record it is None and says so,
   with no division by zero. `n_records_read - n_duplicates_removed == len(records)` always holds.
6. **Coverage is stated, always** (18.0), including for the disease "Heart Failure", which tripped the
   `fail` stem once (18.21 item 2).

No network, no database, no model: records are built by `tests/trials/helpers.py` and parsed by the real
parser or constructed as real `Study` models, so a misspelled field fails loudly instead of silently
dropping a row.
"""
from __future__ import annotations

import re
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.trials import landscape as ls
from bioagents.trials.ctgov import COVERAGE_NOTE, Study, banned_words, coverage_statement, parse_study
from bioagents.trials.landscape import (
    DEFAULT_STOP_CLASS,
    LANDSCAPE_CAVEATS,
    PHASE_COUNT_CAVEAT,
    STOP_RULES,
    UNINFORMATIVE_RE,
    Enrolment,
    Landscape,
    classify_why_stopped,
    deduplicate_by_secondary_ids,
    landscape_counts,
    landscape_numbers,
    normalise_secondary_id,
    stop_class_counts,
    stop_reason_statement,
    stop_reasons,
)
from tests.trials.helpers import (
    AZELIRAGON_WHY_STOPPED,
    DATA_TIMESTAMP,
    HEART_FAILURE,
    NO_BENEFIT_WHY_STOPPED,
    PREPLANNED_WHY_STOPPED,
    SPONSOR_DECISION,
    VERSION,
    parsed,
    provenance,
    record,
    study,
)

ALL_CLASSES = {
    "unclear",
    "administrative",
    "recruitment",
    "safety_signal_recorded",
    "efficacy_readout_recorded",
}


def ad_set() -> list[Study]:
    """Four records: two COMPLETED (one with results), two TERMINATED with different stop texts."""
    return [
        study(
            "NCT10000001",
            overall_status="COMPLETED",
            phases=("PHASE2",),
            has_results=True,
            enrollment_count=505,
            enrollment_type="ACTUAL",
        ),
        study(
            "NCT10000002",
            overall_status="COMPLETED",
            phases=("PHASE3",),
            enrollment_count=300,
            enrollment_type="ESTIMATED",
        ),
        study(
            "NCT10000003",
            overall_status="TERMINATED",
            why_stopped=SPONSOR_DECISION,
            phases=("PHASE2", "PHASE3"),
            lead_sponsor_class="NIH",
        ),
        study("NCT10000004", overall_status="TERMINATED", why_stopped=AZELIRAGON_WHY_STOPPED, phases=("PHASE3",)),
    ]


# =====================================================================================================
# 0. The fixture is real (the wave 6 "wrong payload keys" trap)
# =====================================================================================================


class TestTheFixtureIsReal:
    """If these fail, every test below is measuring nothing."""

    def test_a_raw_record_round_trips_through_the_real_parser(self) -> None:
        raw = record(
            "NCT10000009",
            overall_status="TERMINATED",
            why_stopped=AZELIRAGON_WHY_STOPPED,
            phases=("PHASE2", "PHASE3"),
            enrollment=(505, "ACTUAL"),
            secondary_ids=(("2015-000123-45", "EUDRACT"),),
            has_results=True,
        )
        parsed_study = parsed(raw)
        assert parsed_study.nct_id == "NCT10000009"
        assert parsed_study.overall_status == "TERMINATED"
        assert parsed_study.why_stopped == AZELIRAGON_WHY_STOPPED
        assert parsed_study.phases == ("PHASE2", "PHASE3")
        assert (parsed_study.enrollment_count, parsed_study.enrollment_type) == (505, "ACTUAL")
        assert [item.id for item in parsed_study.secondary_ids] == ["2015-000123-45"]
        assert parsed_study.has_results is True
        assert parsed_study.data_timestamp == DATA_TIMESTAMP

    def test_a_record_with_the_wrong_keys_is_dropped_not_silently_counted(self) -> None:
        """The trap this guards: a fixture whose keys are wrong yields no rows, so a count of 0 "passes"."""
        assert parse_study({"protocol": {"nctId": "NCT10000009"}}, VERSION) is None
        assert landscape_counts([]).n_trials == 0, (
            "so a fixture typo would make every 'no bad row survived' assertion vacuous"
        )

    def test_the_built_study_model_rejects_a_misspelled_field(self) -> None:
        with pytest.raises(ValidationError):
            Study(nct_id="NCT10000001", data_timestamp=DATA_TIMESTAMP, overal_status="COMPLETED")  # type: ignore[call-arg]

    def test_the_landscape_fixture_really_holds_the_numbers_the_tests_quote(self) -> None:
        found = landscape_counts(ad_set())
        assert (found.n_trials, found.n_completed, found.n_with_results) == (4, 2, 1)
        assert found.percent_with_results == 50.0


# =====================================================================================================
# 1. A registry record is not a result (contract 18.0, 18.21 item 1)
# =====================================================================================================


class TestARegistryRecordIsNotAResult:
    @pytest.mark.parametrize(
        "why_stopped",
        [SPONSOR_DECISION, AZELIRAGON_WHY_STOPPED, NO_BENEFIT_WHY_STOPPED, PREPLANNED_WHY_STOPPED],
    )
    def test_no_generated_stop_sentence_uses_a_judgement_word(self, why_stopped: str) -> None:
        subject = study("NCT10000004", overall_status="TERMINATED", why_stopped=why_stopped)
        sentence = stop_reason_statement(subject, classify_why_stopped(why_stopped))
        assert banned_words(sentence) == [], sentence
        assert "registry status TERMINATED" in sentence
        assert f'"{why_stopped}"' in sentence, "the sponsor's text must be quoted verbatim"

    def test_a_terminated_record_is_reported_as_a_registry_status(self) -> None:
        subject = study("NCT10000003", overall_status="TERMINATED", why_stopped=SPONSOR_DECISION)
        sentence = stop_reason_statement(subject, classify_why_stopped(SPONSOR_DECISION))
        assert "whyStopped text as recorded" in sentence
        assert "it is not a verdict on the treatment or on anyone who" in sentence
        assert DATA_TIMESTAMP in sentence

    def test_the_class_id_is_written_as_an_identifier_not_as_a_claim(self) -> None:
        """`efficacy_readout_recorded` must stay sayable: an identifier is not a statement (18.21)."""
        subject = study("NCT10000004", overall_status="TERMINATED", why_stopped=AZELIRAGON_WHY_STOPPED)
        sentence = stop_reason_statement(subject, classify_why_stopped(AZELIRAGON_WHY_STOPPED))
        assert "`efficacy_readout_recorded`" in sentence
        assert banned_words(sentence) == []
        # and the bare word is still refused in our own voice, so the exemption is the underscore id only
        assert banned_words("The readout showed poor efficacy.") == ["efficacy"]

    def test_every_statement_a_landscape_emits_is_wording_checked(self) -> None:
        found = landscape_counts(ad_set(), provenance=provenance())
        assert len(found.statements) == 5
        for sentence in found.statements:
            assert banned_words(sentence) == [], sentence
        for reason in stop_reasons(ad_set()):
            assert banned_words(reason.statement) == [], reason.statement


# =====================================================================================================
# 2. Uninformative text is `unclear`, never a failure (contract 18.7)
# =====================================================================================================


class TestUninformativeTextIsUnclear:
    @pytest.mark.parametrize(
        "text",
        [
            "Sponsor Decision",
            "Sponsor's Decision",
            "Business reasons",
            "Business decision",
            "Other",
            "N/A",
            "No reason given",
            "Strategic review",
            "Terminated by the sponsor",
        ],
    )
    def test_an_uninformative_text_classifies_unclear_and_names_the_rule(self, text: str) -> None:
        found = classify_why_stopped(text)
        assert found.stop_class == "unclear" == DEFAULT_STOP_CLASS
        assert found.rule == "uninformative_text", found
        assert found.matched_phrase
        assert found.evidence_tier == "computational_prediction"

    def test_an_unrecognised_text_is_unclear_but_says_no_rule_matched(self) -> None:
        found = classify_why_stopped("The study moved to a different measurement platform entirely.")
        assert found.stop_class == "unclear"
        assert found.rule == "no_rule_matched"
        assert found.matched_phrase is None

    def test_no_text_at_all_is_unclear_with_its_own_rule_name(self) -> None:
        for empty in (None, "", "   "):
            found = classify_why_stopped(empty)
            assert (found.stop_class, found.rule) == ("unclear", "no_text")

    def test_the_uninformative_pattern_never_sets_the_class_itself(self) -> None:
        """Exactly the string the contract warns about: uninformative wording plus a real readout."""
        text = "Sponsor Decision; terminated after a lack of efficacy at the top dose."
        assert UNINFORMATIVE_RE.search(text), "the uninformative pattern does match this text"
        found = classify_why_stopped(text)
        assert found.stop_class == "efficacy_readout_recorded"
        assert found.rule != "uninformative_text"
        assert found.rule == "efficacy_mention"

    @pytest.mark.parametrize(
        "text,expected",
        [
            (SPONSOR_DECISION, "unclear"),
            ("Study stopped because funding ran out.", "administrative"),
            ("Slow recruitment of eligible participants.", "recruitment"),
            ("Terminated early due to safety concerns (hepatotoxicity)", "safety_signal_recorded"),
            (AZELIRAGON_WHY_STOPPED, "efficacy_readout_recorded"),
        ],
    )
    def test_all_five_classes_are_reachable_by_rule(self, text: str, expected: str) -> None:
        assert classify_why_stopped(text).stop_class == expected
        assert expected in ALL_CLASSES

    def test_the_five_classes_are_the_contract_s_five(self) -> None:
        assert set(stop_class_counts([])) == ALL_CLASSES


# =====================================================================================================
# 3. Rule order is the decision (contract 18.7)
# =====================================================================================================


def reordered(first: str) -> tuple[Any, ...]:
    """`STOP_RULES` with one named rule moved to the front, order otherwise unchanged."""
    return tuple(sorted(STOP_RULES, key=lambda rule: rule.rule != first))


class TestRuleOrderIsLoadBearing:
    def test_safety_wins_over_efficacy_when_a_text_records_both(self) -> None:
        text = "Terminated for safety concerns and a lack of efficacy."
        found = classify_why_stopped(text)
        assert (found.stop_class, found.rule) == ("safety_signal_recorded", "safety_mention")

    def test_reordering_the_table_changes_that_answer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The teeth of the test above: the order decides, so moving the efficacy rule first flips it."""
        text = "Terminated for safety concerns and a lack of efficacy."
        monkeypatch.setattr(ls, "STOP_RULES", reordered("efficacy_mention"))
        found = classify_why_stopped(text)
        assert (found.stop_class, found.rule) == ("efficacy_readout_recorded", "efficacy_mention")

    def test_enrolment_futility_is_recruitment_not_an_efficacy_readout(self) -> None:
        found = classify_why_stopped("Stopped for enrollment futility.")
        assert (found.stop_class, found.rule) == ("recruitment", "recruitment_futility")

    def test_reordering_makes_the_same_text_an_efficacy_readout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ls, "STOP_RULES", reordered("futility_mention"))
        found = classify_why_stopped("Stopped for enrollment futility.")
        assert (found.stop_class, found.rule) == ("efficacy_readout_recorded", "futility_mention")

    def test_the_declared_order_is_safety_then_recruitment_futility_then_efficacy(self) -> None:
        names = [rule.rule for rule in STOP_RULES]
        classes = [rule.stop_class for rule in STOP_RULES]
        assert classes[0] == "safety_signal_recorded"
        assert names.index("recruitment_futility") < names.index("efficacy_mention")
        assert names.index("efficacy_mention") < names.index("recruitment_mention")
        assert names.index("recruitment_mention") < names.index("funding")

    def test_the_rule_name_travels_with_the_class(self) -> None:
        found = classify_why_stopped("The DSMB identified increased adverse events in the treated arm.")
        assert found.rule == "safety_mention"
        assert found.matched_phrase and found.matched_phrase.lower() == "adverse events"


# =====================================================================================================
# 4. Negation and neutral context, and the direction that would hide a signal
# =====================================================================================================


class TestNegationAndNeutralContext:
    def test_the_negated_safety_sentence_is_not_a_safety_signal(self) -> None:
        found = classify_why_stopped(NO_BENEFIT_WHY_STOPPED)
        assert found.stop_class == "efficacy_readout_recorded"
        assert found.discounted_safety_phrases == ("safety",)

    def test_safety_as_what_was_measured_is_not_a_safety_signal(self) -> None:
        found = classify_why_stopped(PREPLANNED_WHY_STOPPED)
        assert found.stop_class == "efficacy_readout_recorded"
        assert found.discounted_safety_phrases == ("safety",)

    def test_the_azeliragon_text_is_an_efficacy_readout_with_safety_discounted(self) -> None:
        found = classify_why_stopped(AZELIRAGON_WHY_STOPPED)
        assert found.stop_class == "efficacy_readout_recorded"
        assert found.discounted_safety_phrases == ("safety",)

    @pytest.mark.parametrize(
        "text",
        [
            "Terminated early due to safety concerns (hepatotoxicity)",
            "DSMB review identified increased adverse events in the treatment arm.",
            "Stopped after two deaths in the high-dose group.",
            "Unacceptable toxicity at the 300 mg dose.",
            "Halted for a safety signal seen in the open-label extension.",
        ],
    )
    def test_a_genuine_safety_text_still_classes_as_a_safety_signal(self, text: str) -> None:
        """The dangerous direction: a classifier that discounts too eagerly hides a real signal."""
        found = classify_why_stopped(text)
        assert found.stop_class == "safety_signal_recorded", found

    def test_a_text_that_both_names_what_was_measured_and_reports_harm_is_a_safety_signal(self) -> None:
        text = "DSMB review of the safety data showed increased adverse events in the treated arm."
        found = classify_why_stopped(text)
        assert found.stop_class == "safety_signal_recorded"
        assert "safety" in found.discounted_safety_phrases, "the discount is visible, not invisible"
        assert found.matched_phrase and "adverse" in found.matched_phrase.lower()

    def test_a_discounted_phrase_is_reported_in_the_sentence(self) -> None:
        subject = study("NCT10000004", overall_status="TERMINATED", why_stopped=AZELIRAGON_WHY_STOPPED)
        sentence = stop_reason_statement(subject, classify_why_stopped(AZELIRAGON_WHY_STOPPED))
        assert "discounted" in sentence
        assert "no safety signal is recorded" in sentence

    def test_negation_does_not_reach_across_a_whole_paragraph(self) -> None:
        """A negator far from the mention must not void it (the window is deliberately short)."""
        text = (
            "No eligible participants were screened at two sites in the first year of the study, which the "
            "sponsor reported separately. The trial was then halted for hepatotoxicity."
        )
        assert classify_why_stopped(text).stop_class == "safety_signal_recorded"


# =====================================================================================================
# 5. Coverage is stated, always (contract 18.0, 18.21 item 2)
# =====================================================================================================


class TestCoverageIsAlwaysStated:
    def test_a_heart_failure_query_states_coverage_and_does_not_raise(self) -> None:
        sentence = coverage_statement(provenance(condition=HEART_FAILURE))
        assert f'"{HEART_FAILURE}"' in sentence
        assert "totalCount 4336" in sentence
        assert DATA_TIMESTAMP in sentence
        assert "not all trials are registered" in sentence.lower()
        assert re.search(r"results are often (absent|missing)", sentence, re.IGNORECASE)

    def test_the_stem_is_still_banned_in_our_own_voice(self) -> None:
        """Contract 18.21: `banned_words("Heart Failure")` still reports `failure`, by design."""
        assert banned_words(HEART_FAILURE) == ["failure"]

    def test_every_landscape_carries_the_coverage_caveats_and_the_timestamp(self) -> None:
        found = landscape_counts(ad_set(), provenance=provenance())
        assert set(LANDSCAPE_CAVEATS) <= set(found.caveats)
        joined = " ".join(found.caveats)
        assert COVERAGE_NOTE in joined
        assert "Not all trials are registered" in joined
        assert "Results are often absent" in joined
        assert found.data_timestamp == DATA_TIMESTAMP
        assert DATA_TIMESTAMP in found.statements[0]

    def test_a_truncated_read_says_so_in_the_count_sentence(self) -> None:
        found = landscape_counts(ad_set(), provenance=provenance(total_count=4336, truncated=True))
        assert found.truncated is True
        assert found.registry_total_count == 4336
        assert "More records match the query than were read" in found.statements[0]


# =====================================================================================================
# 6. percent_with_results and its denominator (the wave 6 denominator bug)
# =====================================================================================================


class TestPercentWithResults:
    def test_the_percentage_is_over_completed_records_only_and_carries_its_denominator(self) -> None:
        found = landscape_counts(ad_set())
        assert found.n_completed == 2
        assert found.n_with_results == 1
        assert found.percent_with_results == 50.0
        assert found.percent_with_results_denominator == 2
        sentence = found.statements[1]
        assert "50.0% of 2 completed trial(s)" in sentence
        assert "the denominator is completed trials only, not every trial in this set" in sentence

    def test_a_result_on_a_record_that_is_not_completed_does_not_enter_the_percentage(self) -> None:
        records = [*ad_set(), study("NCT10000005", overall_status="TERMINATED", has_results=True)]
        found = landscape_counts(records)
        assert found.n_trials == 5
        assert found.n_completed == 2, "the denominator stays the completed records"
        assert found.n_with_results == 1
        assert found.n_with_results_any_status == 2
        assert found.percent_with_results == 50.0

    def test_no_completed_record_means_no_percentage_and_no_division_by_zero(self) -> None:
        records = [item for item in ad_set() if item.overall_status == "TERMINATED"]
        found = landscape_counts(records)
        assert found.n_completed == 0
        assert found.percent_with_results is None
        assert found.percent_with_results_denominator == 0
        sentence = found.statements[1]
        assert "No record in this set carries registry status COMPLETED" in sentence
        assert "no proportion of completed trials with posted results is reported" in sentence
        assert "a percentage without a denominator would be meaningless" in sentence

    def test_the_numbers_view_names_the_denominator_beside_the_percentage(self) -> None:
        numbers = landscape_numbers(landscape_counts(ad_set()))
        assert numbers["percent_with_results"] == 50.0
        assert numbers["percent_with_results_denominator"] == 2
        assert numbers["n_completed"] == 2
        assert numbers["n_trials"] == 4

    def test_a_list_capped_before_it_is_counted_is_the_bug_the_default_avoids(self) -> None:
        """`stop_reasons` has no limit by default; a caller that caps first undercounts (18.7)."""
        records = ad_set()
        every = stop_reasons(records)
        capped = stop_reasons(records, limit=1)
        assert len(every) == 2 and len(capped) == 1
        assert stop_class_counts(every)["efficacy_readout_recorded"] == 1
        assert stop_class_counts(capped)["efficacy_readout_recorded"] == 0, (
            "counting a capped list loses a whole class: this is why the cap belongs beside the total"
        )


# =====================================================================================================
# 7. De-duplication arithmetic (contract 18.7)
# =====================================================================================================


def pair_sharing_a_eudract_id() -> list[Study]:
    """Two records of one trial: the later NCT id carries the results, the earlier one is TERMINATED."""
    return [
        study(
            "NCT20000002",
            overall_status="COMPLETED",
            has_results=True,
            secondary_ids=("2015-000123-45",),
        ),
        study(
            "NCT20000001",
            overall_status="TERMINATED",
            why_stopped=SPONSOR_DECISION,
            has_results=False,
            secondary_ids=("2015 000123 45",),
        ),
    ]


class TestDeduplication:
    @pytest.mark.parametrize(
        "records",
        [
            ad_set(),
            pair_sharing_a_eudract_id(),
            [*ad_set(), *ad_set()],
            [study("NCT30000001"), study("NCT30000001")],
            [],
        ],
    )
    def test_the_arithmetic_always_adds_up(self, records: list[Study]) -> None:
        dedup = deduplicate_by_secondary_ids(records)
        assert dedup.n_records_read - dedup.n_duplicates_removed == len(dedup.records)
        assert dedup.n_records_read == len(records)
        found = landscape_counts(records)
        assert found.n_records_read - found.n_duplicates_removed == found.n_trials

    def test_two_records_sharing_a_secondary_id_count_as_one_trial(self) -> None:
        dedup = deduplicate_by_secondary_ids(pair_sharing_a_eudract_id())
        assert len(dedup.records) == 1
        assert dedup.n_duplicates_removed == 1
        assert dedup.n_repeated_ids_removed == 0
        group = dedup.groups[0]
        assert group.nct_ids == ("NCT20000001", "NCT20000002")
        assert group.shared_ids == ("201500012345",), "punctuation must not keep one trial apart"

    def test_the_representative_is_the_lowest_nct_id_not_the_one_with_results(self) -> None:
        dedup = deduplicate_by_secondary_ids(pair_sharing_a_eudract_id())
        kept = dedup.records[0]
        assert kept.nct_id == "NCT20000001"
        assert kept.overall_status == "TERMINATED", "the status is the representative's"
        assert dedup.groups[0].representative == "NCT20000001"

    def test_choosing_the_record_with_results_would_have_inflated_the_percentage(self) -> None:
        """Why the lowest id is the rule: the alternative pushes percent_with_results up by construction."""
        merged = landscape_counts(pair_sharing_a_eudract_id())
        assert merged.n_completed == 0 and merged.percent_with_results is None
        if_results_record_won = landscape_counts([pair_sharing_a_eudract_id()[0]])
        assert if_results_record_won.n_completed == 1
        assert if_results_record_won.percent_with_results == 100.0

    def test_a_group_carries_results_when_any_member_does(self) -> None:
        dedup = deduplicate_by_secondary_ids(pair_sharing_a_eudract_id())
        assert dedup.records[0].has_results is True
        assert dedup.records[0].merged_nct_ids == ("NCT20000002",)

    def test_a_status_disagreement_is_flagged_not_averaged(self) -> None:
        dedup = deduplicate_by_secondary_ids(pair_sharing_a_eudract_id())
        assert dedup.records[0].status_conflict is True
        assert dedup.groups[0].status_conflict is True
        assert set(dedup.groups[0].statuses) == {"TERMINATED", "COMPLETED"}

    def test_two_records_that_agree_are_not_flagged(self) -> None:
        both = [
            study("NCT20000001", overall_status="COMPLETED", secondary_ids=("2015-000123-45",)),
            study("NCT20000002", overall_status="COMPLETED", secondary_ids=("2015-000123-45",)),
        ]
        dedup = deduplicate_by_secondary_ids(both)
        assert dedup.records[0].status_conflict is False
        assert dedup.groups[0].status_conflict is False

    def test_the_same_nct_id_twice_counts_once_and_is_counted_as_a_duplicate(self) -> None:
        dedup = deduplicate_by_secondary_ids([study("NCT30000001"), study("NCT30000001")])
        assert len(dedup.records) == 1
        assert (dedup.n_duplicates_removed, dedup.n_repeated_ids_removed) == (1, 1)
        assert dedup.groups == (), "a repeated id is not a merge of two trials"

    def test_a_record_listing_its_own_nct_id_as_a_secondary_id_merges_nothing(self) -> None:
        records = [
            study("NCT30000001", secondary_ids=("NCT30000001",)),
            study("NCT30000002", secondary_ids=("NCT30000002",)),
        ]
        dedup = deduplicate_by_secondary_ids(records)
        assert len(dedup.records) == 2 and dedup.n_duplicates_removed == 0

    @pytest.mark.parametrize(
        "value", ["", "   ", "NA", "N/A", "none", "NOT APPLICABLE", "TBD", "-", "--", "0", "0000", "0-0-0", "001", "ABC"]
    )
    def test_a_placeholder_or_short_id_identifies_nothing(self, value: str) -> None:
        assert normalise_secondary_id(value) is None

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("ABCD", "ABCD"),
            ("0012", "0012"),
            ("2015-000123-45", "201500012345"),
            ("2015 000123 45", "201500012345"),
            ("2015000123-45", "201500012345"),
            ("eudract 2015-000123-45", "EUDRACT201500012345"),
        ],
    )
    def test_a_real_id_is_kept_in_a_comparable_form(self, value: str, expected: str) -> None:
        assert normalise_secondary_id(value) == expected

    def test_two_unrelated_trials_sharing_a_short_numeric_id_are_not_merged(self) -> None:
        """What the four-character floor exists for: "001" must never merge two trials."""
        records = [
            study("NCT40000001", secondary_ids=("001",)),
            study("NCT40000002", secondary_ids=("001",)),
        ]
        dedup = deduplicate_by_secondary_ids(records)
        assert len(dedup.records) == 2
        assert dedup.n_duplicates_removed == 0
        assert dedup.groups == ()

    def test_one_more_character_and_the_same_pair_does_merge(self) -> None:
        """The accepted twin of the test above: the floor is the only difference."""
        records = [
            study("NCT40000001", secondary_ids=("0012",)),
            study("NCT40000002", secondary_ids=("0012",)),
        ]
        dedup = deduplicate_by_secondary_ids(records)
        assert len(dedup.records) == 1
        assert dedup.n_duplicates_removed == 1

    def test_a_chain_of_shared_ids_becomes_one_trial(self) -> None:
        records = [
            study("NCT50000001", secondary_ids=("AAAA1111",)),
            study("NCT50000002", secondary_ids=("AAAA1111", "BBBB2222")),
            study("NCT50000003", secondary_ids=("BBBB2222",)),
        ]
        dedup = deduplicate_by_secondary_ids(records)
        assert len(dedup.records) == 1
        assert dedup.n_records_read - dedup.n_duplicates_removed == 1
        assert dedup.groups[0].nct_ids == ("NCT50000001", "NCT50000002", "NCT50000003")

    def test_the_dedup_caveat_says_what_it_cannot_see(self) -> None:
        found = landscape_counts(pair_sharing_a_eudract_id())
        joined = " ".join(found.caveats)
        assert "counted as one trial" in joined
        assert "is still counted twice" in joined
        assert found.duplicate_groups and found.duplicate_groups[0].shared_ids == ("201500012345",)


# =====================================================================================================
# 8. Phases: structured field only, double counting disclosed
# =====================================================================================================


class TestPhases:
    def test_phase_counts_may_exceed_the_trial_count_and_say_so(self) -> None:
        found = landscape_counts(ad_set())
        by_phase = {count.key: count.n for count in found.by_phase}
        assert by_phase == {"PHASE3": 3, "PHASE2": 2}
        assert sum(by_phase.values()) == 5 > found.n_trials == 4
        sentence = found.statements[3]
        assert "A record may declare more than one phase" in sentence
        assert "can add up to more than the number of trials" in sentence
        assert PHASE_COUNT_CAVEAT in found.caveats

    def test_the_na_placeholder_is_counted_apart_and_never_reported_as_a_phase(self) -> None:
        found = landscape_counts([study("NCT10000001", phases=("NA",))])
        assert found.by_phase == ()
        assert found.n_phase_not_applicable == 1
        assert found.n_phase_not_stated == 0
        assert '"NA"' in found.statements[3] and "Not Applicable" in found.statements[3]

    def test_a_record_with_no_phase_is_a_different_answer_from_na(self) -> None:
        found = landscape_counts([study("NCT10000001", phases=())])
        assert found.n_phase_not_stated == 1
        assert found.n_phase_not_applicable == 0
        assert "none declared" in found.statements[3]

    def test_a_phase_in_the_title_never_becomes_a_phase(self) -> None:
        raw = record("NCT10000007", brief_title="A Phase 3 Study of Lecanemab in Phase 2 Patients", phases=())
        subject = parsed(raw)
        assert subject.phases == ()
        found = landscape_counts([subject])
        assert found.by_phase == ()
        assert "PHASE3" not in {count.key for count in found.by_phase}
        assert "phase is never read from a title" in found.statements[3]


# =====================================================================================================
# 9. Enrolment: ESTIMATED and ACTUAL never added
# =====================================================================================================


class TestEnrolment:
    def test_the_two_totals_are_kept_apart(self) -> None:
        found = landscape_counts(ad_set())
        assert found.enrolment.n_actual == 1 and found.enrolment.total_actual == 505
        assert found.enrolment.n_estimated == 1 and found.enrolment.total_estimated == 300
        assert found.enrolment.n_no_number == 2
        assert found.enrolment.n_type_not_stated == 0

    def test_no_field_and_no_sentence_ever_holds_the_sum(self) -> None:
        found = landscape_counts(ad_set())
        assert 505 + 300 == 805
        assert 805 not in found.enrolment.model_dump().values()
        assert "805" not in " ".join(found.statements)
        assert "805" not in str(found.model_dump())

    def test_the_enrolment_model_has_no_combined_total(self) -> None:
        assert set(Enrolment.model_fields) == {
            "n_actual",
            "n_estimated",
            "n_type_not_stated",
            "n_no_number",
            "total_actual",
            "total_estimated",
        }

    def test_the_sentence_says_the_two_are_never_added(self) -> None:
        sentence = landscape_counts(ad_set()).statements[4]
        assert "reported apart and are never added" in sentence
        assert "a planned number is not a number of participants" in sentence
        assert "505" in sentence and "300" in sentence

    def test_an_enrolment_number_with_no_type_is_counted_but_never_totalled(self) -> None:
        found = landscape_counts([study("NCT10000001", enrollment_count=77, enrollment_type=None)])
        assert found.enrolment.n_type_not_stated == 1
        assert found.enrolment.n_actual == 0 and found.enrolment.n_estimated == 0
        assert found.enrolment.total_actual == 0 and found.enrolment.total_estimated == 0
        assert "77" not in found.statements[4], "a number of unknown type enters no total"


# =====================================================================================================
# 10. Status counts, tiers and the stop-reason rows
# =====================================================================================================


class TestCountsAndTiers:
    def test_counts_by_status_and_sponsor_class_are_over_the_deduplicated_records(self) -> None:
        found = landscape_counts(ad_set())
        assert {count.key: count.n for count in found.by_status} == {"COMPLETED": 2, "TERMINATED": 2}
        assert {count.key: count.n for count in found.by_sponsor_class} == {"INDUSTRY": 3, "NIH": 1}
        assert sum(count.n for count in found.by_status) == found.n_trials

    def test_the_registry_s_own_unknown_status_is_counted_with_its_denominator(self) -> None:
        found = landscape_counts([*ad_set(), study("NCT10000006", overall_status="UNKNOWN")])
        assert found.n_unknown_status == 1
        assert "1 of 5 trial(s) carry the registry's own status" in found.statements[2]
        assert "9.4%" in found.statements[2]

    def test_counts_read_off_registry_records_are_database_facts(self) -> None:
        # Contract 18.41 / 18.43 item 2: a count of curated records by phase, status or sponsor class is
        # read off the records, not inferred, so it is filed as `database`.
        found = landscape_counts(ad_set())
        assert found.evidence_tier == "database"
        assert Landscape.model_fields["evidence_tier"].default == "database"
        assert "derived_from" not in Landscape.model_fields, "a database fact is not derived from itself"

    def test_the_landscape_tier_cannot_be_set_to_a_prediction(self) -> None:
        # The field is a one-value Literal: the old tier is refused, not silently accepted.
        with pytest.raises(ValidationError):
            Landscape.model_validate(
                {**landscape_counts(ad_set()).model_dump(), "evidence_tier": "computational_prediction"}
            )

    def test_the_tier_caveat_says_counts_are_database_and_the_stop_class_is_ours(self) -> None:
        caveat = ls.AGGREGATE_TIER_CAVEAT
        assert caveat in LANDSCAPE_CAVEATS
        assert "filed as a database fact" in caveat
        assert "stop class" in caveat and "computational_prediction" in caveat
        assert "derived from" not in caveat, "the old wording (counts derived from database) is gone"

    def test_the_raw_stop_text_is_database_tier_and_the_class_is_ours(self) -> None:
        reasons = stop_reasons(ad_set())
        assert [reason.nct_id for reason in reasons] == ["NCT10000003", "NCT10000004"]
        for reason in reasons:
            assert reason.why_stopped_tier == "database"
            assert reason.stop_class_tier == "computational_prediction"
        assert reasons[0].stop_class == "unclear"
        assert reasons[1].stop_class == "efficacy_readout_recorded"

    def test_a_stopped_record_with_no_text_is_reported_not_dropped(self) -> None:
        reasons = stop_reasons([study("NCT10000008", overall_status="WITHDRAWN")])
        assert len(reasons) == 1
        assert reasons[0].classification.rule == "no_text"
        assert reasons[0].stop_class == "unclear"
        assert "the record states no whyStopped text" in reasons[0].statement

    def test_a_completed_record_with_no_stop_text_is_not_a_stop_reason(self) -> None:
        assert stop_reasons([study("NCT10000001", overall_status="COMPLETED")]) == []

    def test_every_class_appears_in_the_counts_even_at_zero(self) -> None:
        counts = stop_class_counts(stop_reasons(ad_set()))
        assert counts == {
            "unclear": 1,
            "administrative": 0,
            "recruitment": 0,
            "safety_signal_recorded": 0,
            "efficacy_readout_recorded": 1,
        }

    def test_an_empty_set_counts_to_nothing_rather_than_failing(self) -> None:
        found = landscape_counts([])
        assert (found.n_trials, found.n_records_read, found.n_duplicates_removed) == (0, 0, 0)
        assert found.percent_with_results is None
        assert found.by_phase == () and found.by_status == ()
        assert found.statements and all(banned_words(sentence) == [] for sentence in found.statements)
