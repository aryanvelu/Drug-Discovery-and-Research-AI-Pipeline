"""Censored ChEMBL rows, assay types and organism scope (contract 16.1, 16.10).

The rule this file exists for: `standard_relation` is part of the value. `Kd > 10000 nM` means the compound
did **not** bind measurably at the highest concentration tested, so reading 10000 as a measurement turns a
non-binder into a weak binder - the finding inverted into its opposite. Every assertion here is an attempt
to get a censored number into something that looks like a measurement: a median, a mean, a "best value", a
computed pChEMBL, or a reported absence of activity.

Fixture shape is the one verified live on 2026-11-03: target CHEMBL4361's first activity row has
`standard_relation` ">", `standard_value` the **string** "10000.0", `pchembl_value` null, `assay_type` "B".
"""
from __future__ import annotations

import inspect
import statistics
from typing import Any

import pytest

from bioagents.compounds import chembl as chembl_module
from bioagents.compounds import models as models_module
from bioagents.compounds.chembl import (
    MAX_ROWS_HARD_CAP,
    activities_for_target,
    activity_count,
    censored_rows,
    exclusion_counts,
    flagged_rows,
    medians_by_assay_type,
    standard_type_counts,
    summarise_bioactivity,
)
from bioagents.compounds.models import (
    CENSORED_RELATIONS,
    USABLE_RELATIONS,
    Activity,
)
from tests.compounds.helpers import (
    CENSORED_DOC,
    HUMAN,
    RAT,
    SNCA_TARGET,
    activity_doc,
    activity_handler,
    chembl_routes,
)

# ----------------------------------------------------------------------------- local builders


def row(**overrides: Any) -> Activity:
    """One Activity, measured, human, binding, uncensored and unflagged unless a test says otherwise."""
    base: dict[str, Any] = {
        "molecule_chembl_id": "CHEMBL1",
        "target_chembl_id": SNCA_TARGET,
        "standard_type": "Kd",
        "standard_relation": "=",
        "standard_value": 100.0,
        "standard_units": "nM",
        "pchembl_value": 7.0,
        "assay_type": "B",
        "assay_description": "Binding affinity towards human alpha-synuclein",
        "target_organism": HUMAN,
        "data_validity_comment": None,
        "document_chembl_id": "CHEMBL1148466",
    }
    base.update(overrides)
    return Activity(**base)


def read_rows(make_http: Any, docs: list[dict[str, Any]], **kwargs: Any) -> list[Activity]:
    """Parse activity docs the way the client does, through MockTransport."""
    http, _ = make_http(chembl_routes(activities=activity_handler(docs)))
    return activities_for_target(http, SNCA_TARGET, **kwargs)


# ----------------------------------------------------------------------------- parsing the live shape


def test_a_censored_value_arrives_as_a_string_and_stays_a_limit(make_http):
    """ChEMBL sends "10000.0" as JSON text; the parser must give a float and keep the relation with it."""
    [parsed] = read_rows(make_http, [CENSORED_DOC])

    assert parsed.standard_value == 10_000.0
    assert isinstance(parsed.standard_value, float)
    assert parsed.standard_relation == ">"
    assert parsed.standard_units == "nM"
    assert parsed.pchembl_value is None
    assert parsed.assay_type == "B"
    assert parsed.censored is True
    assert parsed.usable_pchembl is None


@pytest.mark.parametrize("relation", sorted(CENSORED_RELATIONS))
def test_every_bounded_relation_is_censored(relation):
    assert row(standard_relation=relation).censored is True
    assert row(standard_relation=relation).usable_pchembl is None


@pytest.mark.parametrize("relation", sorted(USABLE_RELATIONS))
def test_only_an_equality_or_an_approximation_carries_a_value(relation):
    measured = row(standard_relation=relation)
    assert measured.censored is False
    assert measured.usable_pchembl == 7.0


def test_a_blank_relation_is_not_usable_even_when_chembl_gave_a_pchembl_value():
    """`standard_relation__isnull=true` rows exist. No relation means no claim about the number."""
    blank = row(standard_relation="", pchembl_value=9.5)
    assert blank.censored is False
    assert blank.usable_pchembl is None
    assert exclusion_counts([blank])["no_relation"] == 1


# ----------------------------------------------------------------------------- medians


def test_a_censored_row_never_enters_a_median_even_when_it_carries_a_pchembl_value():
    """The attack: ChEMBL occasionally leaves a pChEMBL value on a censored row. It must still be ignored."""
    rows = [
        row(standard_relation=">", standard_value=10_000.0, pchembl_value=5.0),
        row(pchembl_value=8.0),
        row(pchembl_value=9.0),
    ]
    summary = summarise_bioactivity(rows)
    binding = medians_by_assay_type(rows)["B"]

    assert summary.median_pchembl == 8.5 == statistics.median([8.0, 9.0])
    assert binding["n_usable_rows"] == 2
    assert (binding["min_pchembl"], binding["max_pchembl"]) == (8.0, 9.0)
    assert 5.0 not in (binding["min_pchembl"], binding["max_pchembl"], binding["median_pchembl"])
    assert exclusion_counts(rows)["censored_with_pchembl_value_ignored"] == 1


def test_a_censored_row_is_counted_and_retrievable_not_silently_dropped():
    rows = [row(standard_relation=">", standard_value=10_000.0, pchembl_value=None), row()]
    summary = summarise_bioactivity(rows)

    assert summary.n_activities == 2  # the censored row is still part of what was read
    assert summary.censored_excluded == 1
    assert censored_rows(rows) == [rows[0]]
    assert exclusion_counts(rows)["censored"] == 1


def test_an_all_censored_result_set_reports_a_gap_and_not_a_median():
    rows = [
        row(standard_relation=">", standard_value=10_000.0, pchembl_value=None),
        row(standard_relation=">", standard_value=50_000.0, pchembl_value=None),
    ]
    summary = summarise_bioactivity(rows)

    assert summary.median_pchembl is None
    assert summary.censored_excluded == 2
    assert medians_by_assay_type(rows) == {}  # no median of any assay type exists
    assert medians_by_assay_type(rows, human=False) == {}


def test_no_mean_or_best_value_is_derived_from_a_censored_row():
    """There is no "best value" anywhere in the summary surface: only medians with their spread."""
    rows = [row(standard_relation=">", standard_value=1.0, pchembl_value=12.0), row(pchembl_value=6.0)]
    summary = summarise_bioactivity(rows).model_dump()
    medians = medians_by_assay_type(rows)

    assert 12.0 not in summary.values()
    assert all(12.0 not in part.values() for part in medians.values())
    assert not any("best" in key or "mean" in key or "max_potency" in key for key in summary)


def test_pchembl_is_never_computed_from_a_censored_value(make_http):
    """-log10(10000 nM) is 5.0. If any code derived it, that number would appear; it must not."""
    [parsed] = read_rows(make_http, [CENSORED_DOC])
    summary = summarise_bioactivity([parsed])

    assert parsed.pchembl_value is None
    assert summary.median_pchembl is None
    assert exclusion_counts([parsed])["no_pchembl_value"] == 1
    assert 5.0 not in summary.model_dump().values()


def test_no_compound_module_converts_a_concentration_into_a_pchembl_value():
    """Structural guard: `pchembl_value` is ChEMBL's own field, so no module may take a logarithm.

    The modules may *mention* -log10 in prose (that is what the field means); neither may call it.
    """
    for module in (chembl_module, models_module):
        source = inspect.getsource(module)
        assert "log10(" not in source
        assert "import math" not in source


# ----------------------------------------------------------------------------- assay types


def test_binding_and_functional_values_never_share_a_median():
    rows = [
        row(assay_type="B", pchembl_value=8.0),
        row(assay_type="B", pchembl_value=9.0),
        row(assay_type="F", pchembl_value=5.0),
        row(assay_type="F", pchembl_value=5.5),
    ]
    summary = summarise_bioactivity(rows)
    medians = medians_by_assay_type(rows)

    assert summary.median_pchembl == 8.5  # binding only
    assert medians["B"]["median_pchembl"] == 8.5
    assert medians["F"]["median_pchembl"] == 5.25
    assert medians["B"]["n_usable_rows"] == medians["F"]["n_usable_rows"] == 2
    assert summary.by_type == {"B": 2, "F": 2}
    assert summary.median_pchembl != statistics.median([8.0, 9.0, 5.0, 5.5])


def test_an_admet_a_toxicity_and_a_physicochemical_row_each_keep_their_own_median():
    rows = [
        row(assay_type="B", pchembl_value=7.0),
        row(assay_type="A", pchembl_value=3.0),
        row(assay_type="T", pchembl_value=4.0),
        row(assay_type="P", pchembl_value=2.0),
    ]
    medians = medians_by_assay_type(rows)

    assert sorted(medians) == ["A", "B", "P", "T"]
    assert summarise_bioactivity(rows).median_pchembl == 7.0
    assert {key: part["n_usable_rows"] for key, part in medians.items()} == {"A": 1, "B": 1, "P": 1, "T": 1}


def test_a_row_without_an_assay_type_becomes_unassigned_and_is_labelled(make_http):
    rows = read_rows(make_http, [activity_doc(assay_type=None), activity_doc(assay_type="X")])

    assert [parsed.assay_type for parsed in rows] == ["U", "X"]
    summary = summarise_bioactivity(rows)
    assert summary.by_type == {"U": 1, "X": 1}
    assert summary.median_pchembl is None  # neither is a binding row
    assert medians_by_assay_type(rows)["X"]["label"] == "not in ChEMBL's documented set"


def test_a_median_always_travels_with_its_count_and_its_range():
    rows = [row(pchembl_value=value) for value in (6.0, 7.0, 11.0)]
    binding = medians_by_assay_type(rows)["B"]

    assert set(binding) == {
        "label", "n_usable_rows", "median_pchembl", "min_pchembl", "max_pchembl", "organism_scope"
    }
    assert binding["median_pchembl"] == 7.0
    assert (binding["min_pchembl"], binding["max_pchembl"]) == (6.0, 11.0)


# ----------------------------------------------------------------------------- flagged rows


def test_a_row_chembl_itself_flags_is_surfaced_and_excluded():
    rows = [
        row(pchembl_value=11.0, data_validity_comment="Potential transcription error"),
        row(pchembl_value=6.0),
    ]
    summary = summarise_bioactivity(rows)

    assert summary.median_pchembl == 6.0
    assert rows[0].flagged is True
    assert rows[0].usable_pchembl is None
    assert flagged_rows(rows) == [rows[0]]
    assert exclusion_counts(rows)["data_validity_comment"] == 1


def test_a_whitespace_only_validity_comment_is_not_a_flag():
    assert row(data_validity_comment="   ").flagged is False
    assert row(data_validity_comment=None).flagged is False


# ----------------------------------------------------------------------------- organism


def test_a_non_human_target_yields_no_human_median():
    rows = [row(target_organism=RAT, pchembl_value=9.0), row(target_organism=RAT, pchembl_value=9.5)]
    summary = summarise_bioactivity(rows)

    assert summary.median_pchembl is None  # and None is a gap, not "no activity"
    assert summary.organisms == {RAT: 2}
    assert medians_by_assay_type(rows, human=True) == {}
    assert medians_by_assay_type(rows, human=False)["B"]["median_pchembl"] == 9.25


def test_a_human_median_never_absorbs_a_non_human_row():
    rows = [
        row(target_organism=HUMAN, pchembl_value=6.0),
        row(target_organism=RAT, pchembl_value=10.0),
        row(target_organism="Mus musculus", pchembl_value=10.0),
    ]
    summary = summarise_bioactivity(rows)

    assert summary.median_pchembl == 6.0
    assert summary.organisms == {HUMAN: 1, RAT: 1, "Mus musculus": 1}
    assert exclusion_counts(rows)["non_human"] == 2
    assert exclusion_counts(rows)["usable_human"] == 1
    assert exclusion_counts(rows)["usable_non_human"] == 2


def test_the_organism_test_is_case_insensitive_but_not_a_substring_match():
    assert row(target_organism="homo sapiens").human is True
    assert row(target_organism=" Homo sapiens ").human is True
    assert row(target_organism="Homo sapiens neanderthalensis").human is False
    assert row(target_organism=None).human is False


def test_a_missing_organism_is_counted_as_unspecified_not_as_human():
    rows = [row(target_organism=None, pchembl_value=8.0)]
    summary = summarise_bioactivity(rows)

    assert summary.organisms == {"unspecified": 1}
    assert summary.median_pchembl is None


# ----------------------------------------------------------------------------- summaries and reading


def test_summarising_two_targets_at_once_is_refused():
    rows = [row(target_chembl_id=SNCA_TARGET), row(target_chembl_id="CHEMBL203")]
    with pytest.raises(ValueError, match="summarise one target at a time"):
        summarise_bioactivity(rows)


def test_an_empty_row_set_summarises_to_zero_with_no_median():
    summary = summarise_bioactivity([])

    assert summary.n_activities == 0
    assert summary.n_compounds == 0
    assert summary.median_pchembl is None
    assert summary.censored_excluded == 0
    assert summary.by_type == {} and summary.organisms == {}


def test_distinct_compounds_are_counted_not_rows():
    rows = [row(molecule_chembl_id="CHEMBL1"), row(molecule_chembl_id="CHEMBL1"), row(molecule_chembl_id="CHEMBL2")]
    summary = summarise_bioactivity(rows)

    assert (summary.n_activities, summary.n_compounds) == (3, 2)


@pytest.mark.parametrize("value", ["abc", "", None, True, float("nan"), float("inf"), "-inf"])
def test_an_unusable_number_becomes_none_rather_than_a_wrong_measurement(make_http, value):
    [parsed] = read_rows(make_http, [activity_doc(standard_value=value, pchembl_value=value)])

    assert parsed.standard_value is None
    assert parsed.pchembl_value is None
    assert parsed.usable_pchembl is None


def test_a_row_that_names_no_molecule_or_no_target_is_not_turned_into_an_activity(make_http):
    rows = read_rows(
        make_http,
        [activity_doc(molecule_chembl_id=None), activity_doc(target_chembl_id=None), activity_doc()],
    )
    assert len(rows) == 1


def test_standard_type_counts_name_the_quantity_that_was_measured():
    rows = [row(standard_type="Ki"), row(standard_type="Ki"), row(standard_type="IC50"), row(standard_type="")]
    assert standard_type_counts(rows) == {"Ki": 2, "IC50": 1, "unspecified": 1}


def test_censored_meaning_explains_which_side_of_the_limit_the_truth_is_on():
    above = row(standard_relation=">", standard_value=10_000.0).censored_meaning
    below = row(standard_relation="<", standard_value=0.5).censored_meaning

    assert above is not None and "no measurable effect up to that concentration" in above
    assert "10000 nM" in above and "limit, not a measurement" in above
    assert below is not None and "below that limit and was not measured" in below
    assert row().censored_meaning is None


def test_a_censored_row_with_no_number_still_says_it_is_a_limit():
    meaning = row(standard_relation=">", standard_value=None).censored_meaning
    assert meaning is not None and "the tested limit" in meaning


# ----------------------------------------------------------------------------- reading rows


def test_rows_are_paged_until_the_requested_budget_is_met(make_http):
    docs = [activity_doc(molecule_chembl_id=f"CHEMBL{index}") for index in range(2_500)]
    http, router = make_http(chembl_routes(activities=activity_handler(docs)))

    rows = activities_for_target(http, SNCA_TARGET, max_rows=2_000)

    assert len(rows) == 2_000
    limits = [params.get("limit") for params in router.params]
    offsets = [params.get("offset") for params in router.params]
    assert limits == ["1000", "1000"]
    assert offsets == ["0", "1000"]


def test_a_read_that_stops_short_is_a_sample_and_the_total_is_still_available(make_http):
    docs = [activity_doc(molecule_chembl_id=f"CHEMBL{index}") for index in range(50)]
    http, _ = make_http(chembl_routes(activities=activity_handler(docs, total=10_772)))

    rows = activities_for_target(http, SNCA_TARGET, max_rows=5)
    assert len(rows) == 5
    assert activity_count(http, SNCA_TARGET) == 10_772


def test_paging_stops_when_chembl_runs_out_of_rows(make_http):
    docs = [activity_doc(molecule_chembl_id=f"CHEMBL{index}") for index in range(3)]
    http, router = make_http(chembl_routes(activities=activity_handler(docs)))

    assert len(activities_for_target(http, SNCA_TARGET, max_rows=1_000)) == 3
    assert len(router.requests) == 1


@pytest.mark.parametrize("max_rows", [0, -1, True, 2.5, "100", None, MAX_ROWS_HARD_CAP + 1])
def test_a_bad_row_budget_is_refused_before_any_request(make_http, max_rows):
    http, router = make_http(chembl_routes(activities=activity_handler([activity_doc()])))

    with pytest.raises(ValueError):
        activities_for_target(http, SNCA_TARGET, max_rows=max_rows)
    assert router.requests == []


@pytest.mark.parametrize("target", ["", "CHEMBL", "CHEMBL 4361", "CHEMBL4361x", "SNCA", "P37840", None])
def test_a_bad_target_id_never_reaches_a_url(make_http, target):
    http, router = make_http(chembl_routes(activities=activity_handler([activity_doc()])))

    with pytest.raises(ValueError, match="not a ChEMBL id"):
        activities_for_target(http, target)
    assert router.requests == []
