"""The analysis ledger and the denominator (contract 13.2).

The ledger exists so that one positive dataset can never be shown without the number of datasets that were
TRIED. The tests attack exactly that: a refusal must not disappear, a refused dataset must not count as a
negative result, two runs must not borrow each other's numbers, and nothing may update or delete an entry.

`combine_results` is tested here too, because its only job is to put effects beside that denominator.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bioagents.genomics.ledger import (
    MAX_DETAIL_CHARS,
    MAX_DETAIL_ITEMS,
    AnalysisLedger,
    GeneEffect,
)
from bioagents.genomics.stats import TIER_NOTE, combine_results

RUN = "run-a"
OTHER = "run-b"


def effect(dataset_id: str, *, gene: str = "APOE", direction: str = "up", significant: bool = True,
           p_value: float | None = 0.001, measured: bool = True, log2: float | None = 1.5) -> GeneEffect:
    return GeneEffect(
        dataset_id=dataset_id,
        gene=gene,
        method="pydeseq2_wald",
        n_case=10,
        n_control=10,
        log2_fold_change=log2,
        p_value=p_value,
        fdr=0.01 if significant else 0.4,
        direction=direction,  # type: ignore[arg-type]
        significant=significant,
        measured=measured,
    )


@pytest.fixture
def ledger() -> AnalysisLedger:
    return AnalysisLedger()


# --------------------------------------------------------------------------- append only


def test_the_ledger_offers_no_way_to_change_or_remove_an_entry(ledger):
    public = {name for name in dir(ledger) if not name.startswith("_")}
    assert public == {"path", "record", "entries_for", "effects_for", "datasets_tried", "summary"}
    for forbidden in ("update", "delete", "remove", "clear", "pop", "set", "edit", "replace"):
        assert not hasattr(ledger, forbidden)


def test_the_entry_list_a_caller_gets_is_a_copy_so_history_cannot_be_rewritten(ledger):
    ledger.record(RUN, "dataset_considered", "run_qc", "GSE1")
    stolen = ledger.entries_for(RUN)
    stolen.clear()
    stolen.append("not an entry")  # type: ignore[arg-type]
    assert len(ledger.entries_for(RUN)) == 1
    assert ledger.summary(RUN).datasets_tried == 1


def test_sequence_numbers_only_ever_grow_and_earlier_entries_keep_their_place(ledger):
    first = ledger.record(RUN, "dataset_considered", "run_qc", "GSE1", outcome="considered")
    second = ledger.record(RUN, "refusal", "de_rank_test", "GSE1", detail=["refused"])
    third = ledger.record(RUN, "result", "de_rank_test", "GSE2", outcome="ok")
    assert [entry.sequence for entry in ledger.entries_for(RUN)] == [0, 1, 2]
    assert first.sequence == 0 and second.sequence == 1 and third.sequence == 2
    assert ledger.entries_for(RUN)[0].outcome == "considered"


def test_the_jsonl_file_is_only_ever_appended_to(tmp_path: Path):
    path = tmp_path / "nested" / "ledger.jsonl"
    ledger = AnalysisLedger(path=path)
    ledger.record(RUN, "dataset_considered", "run_qc", "GSE1", outcome="first")
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    ledger.record(RUN, "refusal", "de_rank_test", "GSE1", detail=["nope"])
    ledger.record(OTHER, "result", "de_rank_test", "GSE2", outcome="other run")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0] == first_line  # the earlier line is untouched
    assert json.loads(lines[0])["outcome"] == "first"
    assert json.loads(lines[2])["run_id"] == OTHER


def test_a_disk_failure_never_breaks_the_run(tmp_path: Path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    ledger = AnalysisLedger(path=blocker / "ledger.jsonl")
    ledger.record(RUN, "result", "de_rank_test", "GSE1", outcome="ok")
    assert ledger.summary(RUN).datasets_analysed == 1  # still counted in memory


def test_an_entry_without_a_run_id_is_rejected_rather_than_filed_anywhere(ledger):
    for bad in ("", "   ", None, 7):
        with pytest.raises(ValueError, match="run_id"):
            ledger.record(bad, "result", "de_rank_test", "GSE1")  # type: ignore[arg-type]
    assert ledger.entries_for("") == []


def test_a_ledger_cannot_be_built_with_a_zero_entry_budget():
    with pytest.raises(ValueError, match="max_entries_per_run"):
        AnalysisLedger(max_entries_per_run=0)


def test_a_loop_cannot_grow_the_ledger_without_bound_and_the_cut_is_declared():
    ledger = AnalysisLedger(max_entries_per_run=3)
    ledger.record(RUN, "refusal", "de_rank_test", "GSE1", detail=["the refusal must survive"])
    for index in range(10):
        ledger.record(RUN, "result", "de_rank_test", f"GSE{index + 2}", outcome="ok")
    summary = ledger.summary(RUN)
    assert summary.truncated is True
    assert summary.entries == 3
    assert summary.refusals == ["GSE1 (de_rank_test): the refusal must survive"]  # the oldest is kept


def test_long_details_are_clipped_but_never_dropped_silently(ledger):
    entry = ledger.record(
        RUN,
        "refusal",
        "de_rank_test",
        "GSE1",
        detail=[f"reason {index} " + "x" * 400 for index in range(25)],
    )
    assert len(entry.detail) == MAX_DETAIL_ITEMS
    assert all(len(line) <= MAX_DETAIL_CHARS for line in entry.detail)
    assert entry.detail[0].startswith("reason 0 ")


# --------------------------------------------------------------------------- the denominator


def test_the_summary_states_how_many_datasets_were_tried_and_how_many_produced_a_result(ledger):
    for index in range(4):
        accession = f"GSE{index}"
        ledger.record(RUN, "dataset_considered", "run_qc", accession)
        if index == 0:
            ledger.record(RUN, "result", "de_rank_test", accession, outcome="1 of 100 genes")
        else:
            ledger.record(RUN, "refusal", "de_rank_test", accession, detail=["no NCBI counts"])
    summary = ledger.summary(RUN)
    assert summary.datasets_tried == 4
    assert summary.datasets_analysed == 1
    assert summary.datasets_refused == 3
    assert "4 dataset(s) were tried in this run and 1 produced a statistical result" in summary.denominator_note
    assert "a refused dataset is not a negative result" in summary.denominator_note
    assert len(summary.refusals) == 3


def test_a_refusal_before_a_dataset_was_identified_is_reported_but_never_counted(ledger):
    """An unknown proposal id has no dataset: it must not inflate the number of datasets tried."""
    ledger.record(RUN, "refusal", "run_qc", "", detail=["no confirmed group split is on file"])
    summary = ledger.summary(RUN)
    assert summary.datasets_tried == 0
    assert summary.datasets_analysed == 0
    assert summary.refusals == ["run_qc: no confirmed group split is on file"]
    assert "0 dataset(s) were tried" in summary.denominator_note


def test_a_dataset_that_later_produced_a_result_is_not_counted_as_refused(ledger):
    ledger.record(RUN, "refusal", "de_rnaseq_counts", "GSE1", detail=["not integer counts"])
    ledger.record(RUN, "result", "de_rank_test", "GSE1", outcome="ok")
    summary = ledger.summary(RUN)
    assert summary.datasets_tried == 1
    assert summary.datasets_analysed == 1
    assert summary.datasets_refused == 0
    assert summary.refusals == ["GSE1 (de_rnaseq_counts): not integer counts"]  # still visible


def test_datasets_are_listed_in_first_seen_order(ledger):
    for accession in ("GSE9", "GSE1", "GSE9", "GSE5"):
        ledger.record(RUN, "dataset_considered", "run_qc", accession)
    assert ledger.datasets_tried(RUN) == ["GSE9", "GSE1", "GSE5"]


def test_reading_the_summary_changes_nothing(ledger):
    ledger.record(RUN, "result", "de_rank_test", "GSE1", effects=[effect("GSE1")])
    first = ledger.summary(RUN)
    second = ledger.summary(RUN)
    assert first.model_dump() == second.model_dump()
    assert len(ledger.entries_for(RUN)) == 1


# --------------------------------------------------------------------------- two runs never mix


def test_two_runs_never_borrow_each_other_s_numbers(ledger):
    ledger.record(RUN, "result", "de_rank_test", "GSE1", effects=[effect("GSE1")])
    for index in range(5):
        ledger.record(OTHER, "result", "de_rank_test", f"GSE{index + 10}", effects=[effect(f"GSE{index + 10}")])
    assert ledger.summary(RUN).datasets_tried == 1
    assert ledger.summary(OTHER).datasets_tried == 5
    assert [e.dataset_id for e in ledger.effects_for(RUN)] == ["GSE1"]
    assert len(ledger.effects_for(OTHER)) == 5
    assert all(entry.run_id == RUN for entry in ledger.entries_for(RUN))


def test_a_run_that_recorded_nothing_has_an_empty_denominator_not_another_run_s(ledger):
    ledger.record(OTHER, "result", "de_rank_test", "GSE1", effects=[effect("GSE1")])
    summary = ledger.summary("run-never-used")
    assert summary.datasets_tried == 0
    assert summary.entries == 0
    assert summary.effects == []
    assert summary.truncated is False


def test_the_entry_cap_of_one_run_does_not_mark_another_run_truncated():
    ledger = AnalysisLedger(max_entries_per_run=2)
    for index in range(5):
        ledger.record(RUN, "result", "de_rank_test", f"GSE{index}")
    ledger.record(OTHER, "result", "de_rank_test", "GSE99")
    assert ledger.summary(RUN).truncated is True
    assert ledger.summary(OTHER).truncated is False


def test_effects_are_filtered_by_gene_exactly_and_case_insensitively(ledger):
    ledger.record(
        RUN,
        "result",
        "de_rank_test",
        "GSE1",
        effects=[effect("GSE1", gene="APOE"), effect("GSE1", gene="APOE2"), effect("GSE1", gene="TREM2")],
    )
    assert [e.gene for e in ledger.effects_for(RUN, "apoe")] == ["APOE"]
    assert [e.gene for e in ledger.effects_for(RUN, " APOE ")] == ["APOE"]
    assert len(ledger.effects_for(RUN, "")) == 3


# --------------------------------------------------------------------------- combine_results


def test_combining_states_the_denominator_and_refuses_to_be_called_a_meta_analysis():
    effects = [effect("GSE1").model_dump(), effect("GSE2", significant=False, p_value=0.4).model_dump()]
    combined = combine_results("APOE", effects, datasets_tried=9)
    assert combined.datasets_tried == 9
    assert combined.datasets_with_result == 2
    assert combined.datasets_significant == 1
    assert "9 dataset(s) were tried, 2 measured the gene and 1 called it significant" in combined.caveats[0]
    assert any("not independent replications" in caveat for caveat in combined.caveats)
    assert any("not a published meta-analysis" in caveat for caveat in combined.caveats)
    assert TIER_NOTE in combined.caveats
    assert combined.evidence_tier == "computational_prediction"
    assert combined.derived_from == "database"


def test_the_denominator_can_never_be_smaller_than_the_datasets_actually_shown():
    """`datasets_tried` is corrected upwards so it can never under-report; the caveat sentence must agree.

    FAILING ON PURPOSE (reported, not worked around): the field is `max(datasets_tried, distinct ids)` = 2,
    but `caveats[0]` is formatted from the raw argument and says "0 dataset(s) were tried, 2 measured the
    gene", which is the sentence a model would quote. The prose denominator and the structured denominator
    disagree.
    """
    effects = [effect("GSE1").model_dump(), effect("GSE2").model_dump()]
    combined = combine_results("APOE", effects, datasets_tried=0)
    assert combined.datasets_tried == 2
    assert "2 dataset(s) were tried" in combined.caveats[0]


def test_disagreeing_directions_are_called_mixed_and_nothing_consistent_is_claimed():
    effects = [effect("GSE1", direction="up").model_dump(), effect("GSE2", direction="down").model_dump()]
    combined = combine_results("APOE", effects, datasets_tried=2)
    assert combined.direction_agreement == "mixed: 1 dataset(s) up, 1 down"
    assert any("directions disagree" in caveat for caveat in combined.caveats)


def test_one_dataset_alone_is_never_combined_into_a_summary_statistic():
    combined = combine_results("APOE", [effect("GSE1").model_dump()], datasets_tried=7)
    assert combined.combined_z is None and combined.combined_p is None
    assert any("Fewer than two datasets measured this gene" in caveat for caveat in combined.caveats)
    assert combined.datasets_tried == 7


def test_nothing_measured_at_all_says_so_rather_than_reporting_no_effect():
    effects = [effect("GSE1", measured=False).model_dump(), effect("GSE2", measured=False).model_dump()]
    combined = combine_results("APOE", effects, datasets_tried=2)
    assert combined.datasets_with_result == 0
    assert combined.direction_agreement == "no dataset shows a direction"
    assert combined.combined_z is None
    assert len(combined.effects) == 2  # the unmeasured datasets are still listed
    assert combined.source_datasets == ["GSE1", "GSE2"]


def test_no_effects_at_all_still_reports_the_datasets_that_were_tried():
    combined = combine_results("APOE", [], datasets_tried=12)
    assert combined.datasets_tried == 12
    assert combined.datasets_with_result == 0
    assert "12 dataset(s) were tried, 0 measured the gene" in combined.caveats[0]


def test_two_agreeing_datasets_combine_into_a_signed_z():
    effects = [effect("GSE1").model_dump(), effect("GSE2").model_dump()]
    combined = combine_results("APOE", effects, datasets_tried=2)
    assert combined.combined_z is not None and combined.combined_z > 0
    assert combined.combined_p is not None and 0 < combined.combined_p < 0.05
    assert combined.direction_agreement == "all 2 measured dataset(s) point up (higher in the case group)"


@pytest.mark.parametrize("p_value", [None, 0.0, 1.5, -0.1])
def test_an_unusable_p_value_is_left_out_of_the_combination_not_treated_as_one(p_value):
    effects = [
        effect("GSE1", p_value=p_value).model_dump(),
        effect("GSE2", p_value=p_value).model_dump(),
    ]
    combined = combine_results("APOE", effects, datasets_tried=2)
    assert combined.combined_z is None
    assert combined.datasets_with_result == 2  # they were measured, they just cannot be combined
