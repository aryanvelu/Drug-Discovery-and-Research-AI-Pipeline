"""Two data-honesty defects of `bioagents.viz.data`, and the twins that keep their fixes honest.

Review finding 13(a): one docking report can hold several screens, and a compound is usually in all
of them. `docking_score_spec` draws **one** screen, but it used to list the rows of the screens it
did not draw as excluded, so the same compound was simultaneously a bar and "excluded and not
plotted" in the footer -- a chart that misdescribes itself.

Review finding 13(b): `notes[:MAX_NOTES]` cut whichever note came last, and in this module that is
usually a mandatory caveat (a source's own `caveats`, the count of rows not drawn, a sentence saying
a drawn number is not what it looks like). Those are now never the notes that get cut.

Both fixes could be faked by refusing to say anything, so each has its accepted twin here: a report
whose every screen is unusable still excludes every row it read, and a spec that fits inside the cap
still carries every note it had, in order, with the optional ones still droppable when it does not.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.viz import (
    MAX_NOTES,
    cell_type_expression_spec,
    docking_score_spec,
    pathway_enrichment_spec,
    volcano_spec,
)
from bioagents.viz.data import MAX_MANDATORY_NOTES, _capped_notes
from tests.viz.samples import (
    ASPIRIN_INCHIKEY,
    DONEPEZIL_INCHIKEY,
    cell_type_result,
    de_result,
    enrichment,
    excluded_labels,
    plotted_labels,
)

# ------------------------------------------------------------------ finding 13(a): several screens


def _screen(*, meaningful: bool, receptor: str, caveats: list[str] | None = None) -> dict[str, Any]:
    """One screen of a `DockingReport`, over the same two compounds as every other screen."""
    return {
        "receptor": receptor,
        "evidence_tier": "computational_prediction",
        "rankings_meaningful": meaningful,
        "wording": "Scores rank compounds against this receptor and box only.",
        "caveats": caveats if caveats is not None else ["The redock control makes an ordering worth reading."],
        "ranked": [
            {"inchikey": ASPIRIN_INCHIKEY, "score_kcal_mol": -9.2, "vina_version": "AutoDock Vina 1.2.5"},
            {"inchikey": DONEPEZIL_INCHIKEY, "score_kcal_mol": -7.4, "vina_version": "AutoDock Vina 1.2.5"},
        ],
    }


def _report(*screens: dict[str, Any]) -> dict[str, Any]:
    return {"evidence_tier": "computational_prediction", "scores": [], "screens": list(screens)}


@pytest.mark.parametrize(
    "report",
    [
        pytest.param(
            _report(_screen(meaningful=False, receptor="7AAA"), _screen(meaningful=True, receptor="7BBB")),
            id="unusable-screen-first",
        ),
        pytest.param(
            _report(_screen(meaningful=True, receptor="7BBB"), _screen(meaningful=False, receptor="7AAA")),
            id="usable-screen-first",
        ),
        pytest.param(
            _report(
                _screen(meaningful=False, receptor="7AAA"),
                _screen(meaningful=False, receptor="7CCC"),
                _screen(meaningful=True, receptor="7BBB"),
            ),
            id="two-unusable-screens",
        ),
    ],
)
def test_a_compound_drawn_from_one_screen_is_not_excluded_because_of_another(report: dict[str, Any]) -> None:
    """The invariant the suite checks for every builder, over a report with more than one screen."""
    spec = docking_score_spec(report)
    drawn = plotted_labels(spec)
    assert drawn == {ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY}
    assert not (excluded_labels(spec) & drawn), (
        f"excluded and plotted the same compound(s): {sorted(excluded_labels(spec) & drawn)}"
    )
    assert spec.excluded == []


def test_the_screens_that_are_not_drawn_are_counted_in_a_note() -> None:
    """Dropping their rows from `excluded` must not drop the fact that they exist."""
    spec = docking_score_spec(
        _report(
            _screen(meaningful=False, receptor="7AAA"),
            _screen(meaningful=False, receptor="7CCC"),
            _screen(meaningful=True, receptor="7BBB"),
        )
    )
    note = next((note for note in spec.notes if "other screen(s)" in note), "")
    assert note, spec.notes
    assert note.startswith("2 other screen(s)"), note
    assert "not meaningful" in note


def test_the_drawn_screen_is_the_one_the_caption_and_the_tier_come_from() -> None:
    spec = docking_score_spec(
        _report(_screen(meaningful=False, receptor="7AAA"), _screen(meaningful=True, receptor="7BBB"))
    )
    assert "7BBB" in spec.caption and "7AAA" not in spec.caption, spec.caption
    assert spec.evidence_tier == "computational_prediction"


@pytest.mark.parametrize("count", [1, 2, 3])
def test_a_report_whose_every_screen_is_unusable_still_excludes_every_row_it_read(count: int) -> None:
    """The accepted twin for 13(a): dropping other screens' rows must not drop them when nothing is drawn.

    With no screen worth drawing there is no bar for any of these compounds, so listing them as
    excluded cannot contradict the chart -- and saying nothing about them would be the worse failure.
    """
    spec = docking_score_spec(_report(*[_screen(meaningful=False, receptor=f"7A{i}") for i in range(count)]))
    assert spec.has_data is False
    assert plotted_labels(spec) == set()
    assert excluded_labels(spec) == {ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY}
    assert len(spec.excluded) == 2 * count, "every row of every screen that was read is accounted for"
    assert all("redock control did not pass" in point.reason for point in spec.excluded)
    assert "not meaningful" in spec.empty_reason


def test_an_unusable_screen_with_no_rows_at_all_is_not_counted_as_one_that_was_left_out() -> None:
    """A screen with no `ranked` rows was never a candidate, so it is not in the note's count."""
    spec = docking_score_spec(
        _report({"receptor": "7AAA", "rankings_meaningful": False, "ranked": []},
                _screen(meaningful=True, receptor="7BBB"))
    )
    assert plotted_labels(spec) == {ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY}
    assert not any("other screen(s)" in note for note in spec.notes), spec.notes


def test_a_compound_with_no_score_in_the_drawn_screen_is_still_excluded() -> None:
    """The exclusion mechanism itself is untouched: a row of the drawn screen with no score goes."""
    screen = _screen(meaningful=True, receptor="7BBB")
    screen["ranked"].append({"inchikey": "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N", "score_kcal_mol": None,
                             "vina_version": "AutoDock Vina 1.2.5"})
    spec = docking_score_spec(_report(_screen(meaningful=False, receptor="7AAA"), screen))
    assert excluded_labels(spec) == {"ZZZZZZZZZZZZZZ-UHFFFAOYSA-N"}
    assert not (excluded_labels(spec) & plotted_labels(spec))


# --------------------------------------------------------- finding 13(b): the notes cap and caveats


def test_a_mandatory_caveat_is_not_cut_when_a_spec_has_more_notes_than_the_cap() -> None:
    """Agent 13's own caveats are mandatory: all eight survive, though that is past `MAX_NOTES`."""
    caveats = [f"Mandatory caveat {index} from the enrichment service." for index in range(8)]
    terms = [
        *enrichment()["terms"],
        {"term_id": "R-HSA-000003", "name": "FDR exactly zero", "p_value": 0.0, "fdr": 0.0,
         "genes_found": 2, "genes_in_term": 8},
    ]
    spec = pathway_enrichment_spec(enrichment(terms=terms, caveats=caveats), top_n=1)
    assert len(spec.notes) > MAX_NOTES, "the cap must have been reached for this test to mean anything"
    for caveat in caveats:
        assert caveat in spec.notes, f"a mandatory caveat was cut: {caveat!r}"
    assert any("further term(s) are not shown" in note for note in spec.notes), spec.notes
    assert any("below double precision" in note for note in spec.notes), spec.notes


def test_a_screens_own_caveats_all_reach_the_chart_they_describe() -> None:
    caveats = [f"Screen caveat {index}." for index in range(8)]
    spec = docking_score_spec(_report(_screen(meaningful=True, receptor="7BBB", caveats=caveats)))
    for caveat in caveats:
        assert caveat in spec.notes, f"a screen's mandatory caveat was cut: {caveat!r}"
    assert any("not a measured affinity" in note for note in spec.notes), spec.notes


def test_a_source_that_requires_more_caveats_than_the_ceiling_is_clipped_not_silently_grown() -> None:
    """The ceiling is generous but real: unbounded tool output must not become unbounded chart text."""
    caveats = [f"Caveat {index}." for index in range(MAX_MANDATORY_NOTES + 5)]
    spec = pathway_enrichment_spec(enrichment(caveats=caveats))
    assert len([note for note in spec.notes if note.startswith("Caveat ")]) == MAX_MANDATORY_NOTES


def test_an_optional_note_is_the_one_dropped_when_the_cap_is_reached() -> None:
    """The twin for 13(b): protecting mandatory notes must not mean keeping every note forever."""
    warnings = [f"Warning {index} from the DE run." for index in range(10)]
    spec = volcano_spec(de_result(warnings=warnings))
    assert len(spec.notes) == MAX_NOTES
    kept = [note for note in spec.notes if note.startswith("Warning ")]
    assert kept and len(kept) < len(warnings), "source warnings are droppable; some were dropped"
    assert any("NOT shown as non-significant" in note for note in spec.notes), spec.notes
    assert any("carried no usable numbers" in note for note in spec.notes), spec.notes


def test_the_presentation_note_is_the_one_that_goes_when_a_bar_chart_overflows() -> None:
    result = cell_type_result(
        primary_note=[f"Dataset caveat {index}." for index in range(6)],
        summary={"rows": [
            {"gene": "APOE", "cell_type": "Astrocyte", "n_cells": 10, "n_donors": 1, "mean_log_norm": 1.0},
        ], "downsampled": True},
    )
    spec = cell_type_expression_spec(result, gene="APOE")
    assert not any(note.startswith("Bars are ordered by cell-type label") for note in spec.notes), spec.notes
    for index in range(6):
        assert f"Dataset caveat {index}." in spec.notes
    assert any("downsampled" in note for note in spec.notes), spec.notes


def test_a_spec_inside_the_cap_keeps_every_note_it_had_in_order() -> None:
    """The second twin: for an ordinary result the cap changes nothing at all."""
    spec = cell_type_expression_spec(cell_type_result(), gene="APOE")
    assert len(spec.notes) <= MAX_NOTES
    assert spec.notes[0].startswith("Bars are ordered by cell-type label")
    assert any("authors' own" in note for note in spec.notes), spec.notes
    assert any("fewer than two donors has none" in note for note in spec.notes), spec.notes


def test_capped_notes_keeps_order_and_only_cuts_what_is_named_optional() -> None:
    mandatory = [f"m{index}" for index in range(4)]
    optional = [f"o{index}" for index in range(4)]
    mixed = [mandatory[0], optional[0], mandatory[1], optional[1], mandatory[2], optional[2],
             mandatory[3], optional[3]]
    kept = _capped_notes(mixed, optional=optional)
    assert kept == [mandatory[0], optional[0], mandatory[1], optional[1], mandatory[2], mandatory[3]]
    assert len(kept) == MAX_NOTES
    assert _capped_notes(mixed[:3], optional=optional) == mixed[:3], "nothing is cut inside the cap"
    assert _capped_notes(mandatory * 3) == mandatory * 3, "mandatory notes are never cut"
