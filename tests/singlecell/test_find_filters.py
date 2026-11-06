"""find_sc_datasets' required filters (agent 9 live fixes; contract 15.13, rule 4).

tissue, disease and cell_type are REQUIRED. Each takes an allow-listed label or "any", and "any" means no filter on
that field; null is not accepted. Omitting a filter, or sending null, is rejected before the body runs (no request
to the CELLxGENE index). When no filter is given and more datasets match than are shown, the output carries `hint`.
No network: every host is a mocked router.
"""
from __future__ import annotations

import pytest

from bioagents.singlecell.tools import ANY_LABEL, FindScDatasetsInput
from tests.singlecell.harness import ScEnv
from tests.singlecell.helpers import cxg_record

ANY = {"tissue": "any", "disease": "any", "cell_type": "any", "max_results": 10}
FILTERS = ("tissue", "disease", "cell_type")


def uid(i: int, salt: int) -> str:
    return f"{i:08x}-{salt:04x}-4000-8000-000000000000"


# Three datasets that differ in every filtered field, so each filter selects a known subset.
RECORDS = [
    cxg_record(dataset_id=uid(1, 1), version_id=uid(1, 2), title="MTG dementia microglia",
               tissues=("middle temporal gyrus",), diseases=("dementia", "normal"), cell_types=("microglial cell",)),
    cxg_record(dataset_id=uid(2, 1), version_id=uid(2, 2), title="Nigra Parkinson astrocytes",
               tissues=("substantia nigra",), diseases=("Parkinson disease", "normal"), cell_types=("astrocyte",)),
    cxg_record(dataset_id=uid(3, 1), version_id=uid(3, 2), title="Cortex normal neurons",
               tissues=("cerebral cortex",), diseases=("normal",), cell_types=("neuron", "astrocyte")),
]


@pytest.fixture
def env(tmp_path):
    env = ScEnv(tmp_path, records=list(RECORDS))
    yield env
    env.close()


def titles(out: dict) -> set[str]:
    return {row["title"] for row in out["datasets"]}


# --------------------------------------------------------------------------- "any" means no filter


def test_any_label_constant_is_any():
    assert ANY_LABEL == "any"


def test_all_any_matches_every_dataset(env):
    _, out = env.run_json("find_sc_datasets", ANY)
    assert out["status"] == "ok"
    assert out["n_matched"] == 3 and out["returned"] == 3
    assert titles(out) == {r["title"] for r in RECORDS}


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("tissue", "substantia nigra", {"Nigra Parkinson astrocytes"}),
        ("disease", "normal", {"MTG dementia microglia", "Nigra Parkinson astrocytes", "Cortex normal neurons"}),
        ("disease", "dementia", {"MTG dementia microglia"}),
        ("cell_type", "astrocyte", {"Nigra Parkinson astrocytes", "Cortex normal neurons"}),
    ],
)
def test_one_specific_filter_with_the_others_any_filters_only_that_field(env, field, value, expected):
    _, out = env.run_json("find_sc_datasets", {**ANY, field: value})
    assert titles(out) == expected
    assert out["n_matched"] == len(expected)


def test_specific_filters_combine(env):
    _, out = env.run_json("find_sc_datasets", {**ANY, "disease": "normal", "cell_type": "astrocyte"})
    assert titles(out) == {"Nigra Parkinson astrocytes", "Cortex normal neurons"}
    _, out = env.run_json("find_sc_datasets", {"tissue": "cerebral cortex", "disease": "normal",
                                               "cell_type": "astrocyte", "max_results": 10})
    assert titles(out) == {"Cortex normal neurons"}


def test_a_specific_filter_that_matches_nothing_is_none_found_without_a_hint(env):
    _, out = env.run_json("find_sc_datasets", {**ANY, "disease": "Huntington disease"})
    assert out["status"] == "none_found"
    assert out["datasets"] == [] and out["n_matched"] == 0
    assert "hint" not in out


def test_any_is_not_matched_as_a_literal_label(tmp_path):
    # "any" is translated to "no filter" in code; it must not be looked up as a label (which would match nothing).
    env = ScEnv(tmp_path, records=[cxg_record()])
    try:
        _, out = env.run_json("find_sc_datasets", ANY)
    finally:
        env.close()
    assert out["n_matched"] == 1


# --------------------------------------------------------------------------- rejected before the body runs


@pytest.mark.parametrize("missing", FILTERS)
def test_omitting_a_filter_is_rejected_before_any_request(env, missing):
    args = {k: v for k, v in ANY.items() if k != missing}
    result = env.run("find_sc_datasets", args)
    assert result.ok is False and result.error_kind == "invalid_arguments"
    assert f"{missing}: Field required" in result.content
    assert env.cxg.requests == [] and env.asset.requests == [] and env.api.requests == []


def test_omitting_every_filter_is_rejected_naming_all_three(env):
    result = env.run("find_sc_datasets", {"max_results": 10})
    assert result.ok is False and result.error_kind == "invalid_arguments"
    for field in FILTERS:
        assert f"{field}: Field required" in result.content
    assert env.cxg.requests == []


@pytest.mark.parametrize("field", FILTERS)
def test_a_null_filter_is_rejected_before_any_request(env, field):
    result = env.run("find_sc_datasets", {**ANY, field: None})
    assert result.ok is False and result.error_kind == "invalid_arguments"
    assert field in result.content
    assert env.cxg.requests == []


@pytest.mark.parametrize("value", ["Any", "ANY", " any", "", "all", "*", "none"])
def test_near_misses_of_any_are_rejected(env, value):
    result = env.run("find_sc_datasets", {**ANY, "tissue": value})
    assert result.ok is False and result.error_kind == "invalid_arguments"
    assert env.cxg.requests == []


@pytest.mark.parametrize("field", FILTERS)
def test_model_level_rejects_null_and_missing(field):
    with pytest.raises(ValueError):
        FindScDatasetsInput.model_validate({**ANY, field: None})
    with pytest.raises(ValueError):
        FindScDatasetsInput.model_validate({k: v for k, v in ANY.items() if k != field})


def test_advertised_schema_requires_the_filters_offers_any_and_no_null(env):
    (spec,) = [s for s in env.registry.specs() if s.name == "find_sc_datasets"]
    schema = spec.input_schema
    assert set(FILTERS) <= set(schema["required"])
    for field in FILTERS:
        prop = schema["properties"][field]
        text = str(prop)
        assert "'any'" in text, field
        assert "null" not in text, f"{field} still advertises null"
        assert '"any" = no' in prop["description"]
    assert "Always pass tissue, disease and cell_type" in spec.description


# --------------------------------------------------------------------------- the no-filter hint


def test_hint_appears_with_no_filter_and_more_matches_than_shown(env):
    _, out = env.run_json("find_sc_datasets", {**ANY, "max_results": 2})
    assert out["returned"] == 2 and out["n_matched"] == 3
    assert "hint" in out
    assert "3 datasets matched" in out["hint"]
    assert "tissue/disease/cell_type" in out["hint"]


def test_no_hint_with_no_filter_when_everything_matched_is_shown(env):
    _, out = env.run_json("find_sc_datasets", {**ANY, "max_results": 3})
    assert out["returned"] == out["n_matched"] == 3
    assert "hint" not in out


@pytest.mark.parametrize("narrowed", [{"disease": "normal"}, {"cell_type": "astrocyte"}])
def test_no_hint_when_any_filter_is_given_even_with_more_matches_than_shown(env, narrowed):
    _, out = env.run_json("find_sc_datasets", {**ANY, **narrowed, "max_results": 1})
    assert out["returned"] == 1
    assert out["n_matched"] > out["returned"]  # the hint's other condition holds; only "no filter" is missing
    assert "hint" not in out


def test_no_hint_when_only_the_tissue_filter_is_given(tmp_path):
    same_tissue = [cxg_record(dataset_id=uid(i, 1), version_id=uid(i, 2), title=f"MTG {i}") for i in range(3)]
    env = ScEnv(tmp_path, records=same_tissue)
    try:
        _, out = env.run_json("find_sc_datasets", {**ANY, "tissue": "middle temporal gyrus", "max_results": 1})
    finally:
        env.close()
    assert out["n_matched"] == 3 and out["returned"] == 1
    assert "hint" not in out


def test_no_hint_on_an_empty_index(tmp_path):
    env = ScEnv(tmp_path, records=[])
    try:
        _, out = env.run_json("find_sc_datasets", {**ANY, "max_results": 1})
    finally:
        env.close()
    assert out["status"] == "none_found"
    assert "hint" not in out
