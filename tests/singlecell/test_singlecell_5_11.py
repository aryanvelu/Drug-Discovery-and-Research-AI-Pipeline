"""Piece 5.11 (contract 17.8) in the single-cell data layer: `round_for_display`, the caveat fields of
`composition_guard`, "computed" wording in tool text, the explained age-covariate skip, and `within_tissue` in the
`expression_across_body` tool output. Adversarial.

Synthetic H5AD files in tmp_path and httpx.MockTransport for every host. No network, LLM, database or API key.
"""
from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bioagents.config import Settings
from bioagents.singlecell import tools as sc_tools
from bioagents.singlecell.composition import CompositionResult, CompositionRow, composition_from_file
from bioagents.singlecell.pseudobulk import (
    CAVEAT_ABSENT,
    CAVEAT_EXPLORATORY,
    CAVEAT_MOVED,
    CAVEAT_NO_P_VALUE,
    COMPOSITION_CAVEAT_WORD,
    COMPUTED_WORDING,
    COVARIATE_FIELDS,
    GUARD_BOTH_MOVE,
    caveat_example,
    composition_caveat_reason,
    composition_guard,
    pseudobulk_counts,
    pseudobulk_de,
)
from bioagents.singlecell.tools import round_for_display
from tests.singlecell.harness import RUN_ID, ScEnv
from tests.singlecell.helpers import APOE_ENSEMBL, DATASET_ID, VERSION_ID, cxg_record
from tests.singlecell.pb_helpers import Donor, standard_donors, write_donor_file
from tests.singlecell.test_expression_atlas import (
    BRAIN,
    MICROGLIA,
    AtlasToolEnv,
    Wmg,
    default_labels,
    label,
    query_payload,
)

MG, AS = "microglial cell", "astrocyte"
AGE_KEY = COVARIATE_FIELDS["development_stage"]


def four_figures(value: float) -> bool:
    return not math.isfinite(value) or float(f"{value:.4g}") == value


def floats_in(value: Any):
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from floats_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from floats_in(item)


# ================================================================== round_for_display (17.8 item 3)


@pytest.mark.parametrize(("value", "expected"), [
    (0.22270862517510506, 0.2227),
    (-0.22270862517510506, -0.2227),
    (1.8812345e-25, 1.881e-25),
    (1.88e-25, 1.88e-25),
    (-0.000123456, -0.0001235),
    (123456.789, 123500.0),
    (99999.5, 100000.0),
    (1.2345e16, 1.234e16),
    (0.5, 0.5),
    (95.0, 95.0),
    (0.0, 0.0),
    (-0.0, -0.0),
])
def test_finite_floats_are_rounded_to_four_significant_figures(value, expected):
    shown = round_for_display(value)
    assert shown == expected and isinstance(shown, float)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_left_as_they_are(value):
    shown = round_for_display(value)
    assert isinstance(shown, float)
    assert (math.isnan(shown) and math.isnan(value)) or shown == value


@pytest.mark.parametrize("value", [0, 7, -3, 10**20, 123456789])
def test_integers_are_exact(value):
    shown = round_for_display(value)
    assert shown == value and type(shown) is int


@pytest.mark.parametrize("value", [True, False])
def test_booleans_stay_booleans(value):
    assert round_for_display(value) is value


@pytest.mark.parametrize("value", ["0.22270862517510506", None, "", b"0.123456"])
def test_strings_bytes_and_none_are_untouched(value):
    assert round_for_display(value) == value


@pytest.mark.parametrize(("value", "expected"), [
    (np.float64(0.22270862517510506), 0.2227),
    (np.float32(0.123456), 0.1235),
    (np.float64(-1.8812345e-25), -1.881e-25),
])
def test_numpy_floats_are_rounded_and_become_python_floats(value, expected):
    shown = round_for_display(value)
    assert shown == expected and type(shown) is float


def test_numpy_float_nan_is_kept_non_finite():
    assert math.isnan(round_for_display(np.float64("nan")))


def test_nested_dicts_lists_and_tuples_are_rounded_all_the_way_down():
    value = {"a": [1.23456, {"b": (2.34567, 3, True)}], "c": "x", "d": {"e": {"f": [-0.000987654]}}}
    assert round_for_display(value) == {"a": [1.235, {"b": [2.346, 3, True]}], "c": "x",
                                        "d": {"e": {"f": [-0.0009877]}}}


def test_the_input_is_never_mutated_and_shares_no_containers():
    row = {"log2_fold_change": 0.22270862517510506, "n": 12, "flags": ["low counts"], "nested": {"p": 1.8812345e-25}}
    ledger = {"genes": [row], "n_case": 9}
    before = copy.deepcopy(ledger)
    shown = round_for_display(ledger)
    assert ledger == before
    assert shown["genes"] is not ledger["genes"] and shown["genes"][0] is not row
    assert shown["genes"][0]["nested"] is not row["nested"]
    shown["genes"][0]["flags"].append("edited")
    assert row["flags"] == ["low counts"]


def test_a_custom_number_of_significant_figures():
    assert round_for_display(0.22270862517510506, 2) == 0.22
    assert round_for_display({"x": 123.456}, sig_figs=6) == {"x": 123.456}


def test_a_huge_nested_input_is_handled():
    value = [{"v": i / 7, "n": i} for i in range(20_000)]
    shown = round_for_display(value)
    assert len(shown) == 20_000 and shown[1]["v"] == 0.1429 and shown[1]["n"] == 1
    assert value[1]["v"] == 1 / 7


# ================================================================== composition_caveat_reason / composition_guard


@pytest.mark.parametrize(("available", "exploratory", "moved", "tested", "expected"), [
    (False, False, False, False, CAVEAT_ABSENT),
    (False, False, False, True, CAVEAT_ABSENT),  # absent wins over anything else
    (True, True, False, False, CAVEAT_EXPLORATORY),
    (True, True, True, True, CAVEAT_EXPLORATORY),  # inconsistent flags still need a caveat
    (True, False, False, False, CAVEAT_NO_P_VALUE),
    (True, False, True, True, CAVEAT_MOVED),
    (True, False, False, True, ""),  # the one lifted case
])
def test_composition_caveat_reason(available, exploratory, moved, tested, expected):
    assert composition_caveat_reason(available=available, exploratory=exploratory, moved=moved,
                                     tested=tested) == expected


@pytest.mark.parametrize("reason", [CAVEAT_ABSENT, CAVEAT_EXPLORATORY, CAVEAT_NO_P_VALUE, CAVEAT_MOVED])
def test_every_caveat_example_names_composition_and_its_reason(reason):
    example = caveat_example(reason)
    assert COMPOSITION_CAVEAT_WORD in example.lower() and reason in example and GUARD_BOTH_MOVE in example


def _row(*, exploratory: bool = False, fdr: float | None = 0.4, moved: bool = False) -> CompositionRow:
    return CompositionRow(cell_type=MG, n_case_donors=9, n_control_donors=9, case_median_fraction=0.3,
                          control_median_fraction=0.3, case_mean_fraction=0.3, control_mean_fraction=0.3,
                          p_value=fdr, fdr=fdr, exploratory=exploratory, moved=moved)


def _composition(row: CompositionRow | None) -> CompositionResult:
    return CompositionResult(dataset_id="ds", case_label="dementia", control_label="normal", n_case=9, n_control=9,
                             primary_data=True, primary_note="", rows=[row] if row else [])


def _de(significant: bool = True) -> Any:
    gene = SimpleNamespace(row_id=APOE_ENSEMBL, symbol="APOE", measured=True, significant=significant)
    return SimpleNamespace(genes=[gene])


@pytest.mark.parametrize(("composition", "reason"), [
    (None, CAVEAT_ABSENT),
    (_composition(None), CAVEAT_ABSENT),
    (_composition(_row(exploratory=True, fdr=None)), CAVEAT_EXPLORATORY),
    (_composition(_row(exploratory=False, fdr=None)), CAVEAT_NO_P_VALUE),
    (_composition(_row(exploratory=False, fdr=0.001, moved=True)), CAVEAT_MOVED),
])
def test_the_guard_requires_a_caveat_and_gives_wording_that_contains_composition(composition, reason):
    guard = composition_guard(_de(), MG, composition, "this file holds a single cell type")
    assert guard["caveat_required"] is True and guard["caveat_reason"] == reason
    assert guard["caveat_wording"] == caveat_example(reason)
    for key in ("composition_available", "composition_exploratory", "composition_tested", "composition_moved"):
        assert isinstance(guard[key], bool), key  # the submit guard reads these as booleans


def test_the_guard_lifts_the_caveat_only_for_a_tested_unshifted_row():
    guard = composition_guard(_de(), MG, _composition(_row(exploratory=False, fdr=0.4)))
    assert guard["caveat_required"] is False and guard["caveat_reason"] == "" and guard["caveat_wording"] == ""
    assert guard["composition_tested"] is True and guard["genes"] == {}


def test_a_moved_row_marks_significant_genes_for_the_exact_wording_and_not_the_others():
    guard = composition_guard(_de(significant=True), MG, _composition(_row(fdr=0.001, moved=True)))
    assert guard["genes"] == {APOE_ENSEMBL: GUARD_BOTH_MOVE}
    guard = composition_guard(_de(significant=False), MG, _composition(_row(fdr=0.001, moved=True)))
    assert guard["genes"] == {} and guard["caveat_required"] is True


@pytest.mark.xfail(strict=True, reason=(
    "Reported gap: composition_guard treats a row as tested when fdr is not None, so a NaN FDR (a test that "
    "produced no number) lifts the caveat. A NaN is not a p-value; the caveat should stay."))
def test_a_nan_fdr_does_not_lift_the_caveat():
    guard = composition_guard(_de(significant=False), MG, _composition(_row(exploratory=False, fdr=float("nan"))))
    assert guard["caveat_required"] is True


# ================================================================== through the sc_pseudobulk_de tool


def pseudobulk_run(tmp_path, donors: list[Donor], genes: tuple[str, ...] = ("APOE", "TREM2")):
    body = write_donor_file(tmp_path / "src" / "f.h5ad", donors).read_bytes()
    env = ScEnv(tmp_path / "env", records=[cxg_record(filesize=len(body), primary_cell_count=100)],
                files={VERSION_ID: body})
    try:
        _, loaded = env.run_json("load_sc_dataset", {"dataset_id": DATASET_ID, "genes": list(genes)})
        assert loaded["status"] == "ok", loaded
        _, out = env.run_json("sc_pseudobulk_de", {"handle_id": loaded["handle_id"], "cell_type": MG,
                                                   "case_label": "dementia", "control_label": "normal",
                                                   "genes": []})
        records = env.support.ledger.for_run(RUN_ID)
    finally:
        env.close()
    assert out["status"] == "ok", out.get("reasons")
    return out, [r for r in records if r.tool == "sc_pseudobulk_de"][-1]


def test_the_tool_shows_four_figures_while_the_ledger_keeps_full_precision(tmp_path):
    out, record = pseudobulk_run(tmp_path, standard_donors(4, 4, cells={MG: 15, AS: 12}))
    shown = [x for k, v in out.items() if k != "provenance" for x in floats_in(v)]
    assert shown and all(four_figures(x) for x in shown), [x for x in shown if not four_figures(x)]
    stored = list(floats_in(record.summary["genes"]))
    assert any(not four_figures(x) for x in stored), stored  # the ledger was not rounded through a shared dict
    by_id = {g["ensembl_id"]: g for g in record.summary["genes"]}
    for gene in out["genes"]:
        full = by_id[gene["ensembl_id"]]["log2_fold_change"]
        assert gene["log2_fold_change"] == round_for_display(full)


def test_the_tool_carries_the_computed_wording(tmp_path):
    out, _ = pseudobulk_run(tmp_path, standard_donors(4, 4, cells={MG: 15, AS: 12}))
    assert out["wording"] == COMPUTED_WORDING
    assert "computed" in COMPUTED_WORDING and "never predicted" in COMPUTED_WORDING


def test_four_donors_per_group_is_exploratory_and_requires_the_caveat(tmp_path):
    out, record = pseudobulk_run(tmp_path, standard_donors(4, 4, cells={MG: 15, AS: 12}))
    guard = out["composition"]
    assert guard["composition_exploratory"] is True and guard["caveat_required"] is True
    assert guard["caveat_reason"] == CAVEAT_EXPLORATORY and "composition" in guard["caveat_wording"]
    assert record.summary["composition_exploratory"] is True and record.summary["composition_tested"] is False
    assert record.summary["composition_caveat"] == CAVEAT_EXPLORATORY


@pytest.mark.parametrize("n", [3, 7])
def test_three_and_seven_donors_per_group_are_both_exploratory(tmp_path, n):
    out, record = pseudobulk_run(tmp_path, standard_donors(n, n, cells={MG: 15, AS: 12}))
    assert out["composition"]["caveat_reason"] == CAVEAT_EXPLORATORY
    assert record.summary["composition_exploratory"] is True


def test_a_single_cell_type_file_has_no_composition_and_requires_the_caveat(tmp_path):
    out, record = pseudobulk_run(tmp_path, standard_donors(4, 4, cells={MG: 20}))
    guard = out["composition"]
    assert guard["composition_available"] is False and guard["caveat_required"] is True
    assert guard["caveat_reason"] == CAVEAT_ABSENT
    assert record.summary["composition_available"] is False and record.summary["composition_caveat"] == CAVEAT_ABSENT


def _balanced(n: int = 8) -> list[Donor]:
    cells = [{MG: 14 + i, AS: 10 + (3 * i) % 7} for i in range(n)]
    return ([Donor(f"C{i:02d}", "dementia", cells[i], sex="female" if i % 2 else "male") for i in range(n)]
            + [Donor(f"N{i:02d}", "normal", cells[i], sex="male" if i % 2 else "female") for i in range(n)])


def _shifted(n: int = 8) -> list[Donor]:
    case = [Donor(f"C{i:02d}", "dementia", {MG: 40 + i, AS: 8 + i % 3}, sex="female" if i % 2 else "male")
            for i in range(n)]
    control = [Donor(f"N{i:02d}", "normal", {MG: 12 + i % 3, AS: 30 + i}, sex="male" if i % 2 else "female")
               for i in range(n)]
    return case + control


def test_eight_balanced_donors_per_group_lift_the_caveat(tmp_path):
    out, record = pseudobulk_run(tmp_path, _balanced())
    guard = out["composition"]
    assert guard["composition_exploratory"] is False and guard["composition_tested"] is True
    assert guard["composition_moved"] is False and guard["caveat_required"] is False
    assert record.summary["composition_caveat"] == ""


def test_a_moved_cell_type_requires_the_caveat(tmp_path):
    out, record = pseudobulk_run(tmp_path, _shifted())
    guard = out["composition"]
    assert guard["composition_moved"] is True, guard
    assert guard["caveat_required"] is True and guard["caveat_reason"] == CAVEAT_MOVED
    assert record.summary["composition_moved"] is True


def test_identical_fractions_in_every_donor_never_lift_the_caveat_with_a_non_number(tmp_path):
    # Every donor holds exactly the same shares (all ties): whatever the test returns, the caveat may be lifted
    # only on a real, finite FDR.
    path = write_donor_file(tmp_path / "f.h5ad", standard_donors(8, 8, cells={MG: 15, AS: 12}))
    composition = composition_from_file(path, case_label="dementia", control_label="normal", dataset_id="ds",
                                        settings=Settings())
    row = composition.row_for(MG)
    assert row is not None
    guard = composition_guard(_de(significant=False), MG, composition)
    if not guard["caveat_required"]:
        assert row.fdr is not None and math.isfinite(row.fdr), row


# ================================================================== tool descriptions: computed (17.8 item 4)


def _descriptions(tmp_path) -> dict[str, str]:
    env = ScEnv(tmp_path, records=[])
    try:
        return {t.name: t.description for t in env.tools}
    finally:
        env.close()


def test_the_statistics_tool_descriptions_say_computed_never_predicted(tmp_path):
    descriptions = _descriptions(tmp_path)
    for name in ("sc_pseudobulk_de", "sc_composition"):
        text = descriptions[name].lower()
        assert "computed" in text and "never predicted" in text, name


def test_the_statistics_tools_mark_their_floats_as_four_figures(tmp_path):
    descriptions = _descriptions(tmp_path)
    for name in ("sc_pseudobulk_de", "gene_by_celltype"):
        assert "4 significant figures" in descriptions[name], name


# ================================================================== age skip reason (17.8 item 5)


def _with_stages(stages: list[str]) -> list[Donor]:
    donors = standard_donors(4, 4, cells={MG: 20})
    return [Donor(d.donor_id, d.disease, d.cells, sex=d.sex, stage=s) for d, s in zip(donors, stages, strict=True)]


def _de_for(tmp_path, stages: list[str]):
    pb = pseudobulk_counts(write_donor_file(tmp_path / "f.h5ad", _with_stages(stages)), cell_type=MG,
                           dataset_id="ds", settings=Settings())
    bands_before = dict(pb.covariates.get(AGE_KEY, {}))
    de, _ = pseudobulk_de(pb, case_label="dementia", control_label="normal", genes=[APOE_ENSEMBL],
                          settings=Settings())
    return pb, de, bands_before


def _age_skip(de: Any) -> str:
    skips = [s for s in de.covariates_skipped if s.startswith(f"{AGE_KEY}:")]
    assert len(skips) == 1, de.covariates_skipped
    return skips[0]


def test_every_donor_at_adult_stage_states_the_count_and_the_label(tmp_path):
    pb, de, bands_before = _de_for(tmp_path, ["adult stage"] * 8)
    skip = _age_skip(de)
    assert "8 of 8 donors had a development_stage that gives no age band" in skip, skip
    assert "8 donor(s) with 'adult stage'" in skip and "not used rather than imputed" in skip
    assert not any(c.startswith("cov_age") for c in de.covariates_used)
    assert set(pb.covariates[AGE_KEY].values()) == {""} == set(bands_before.values())  # nothing imputed


def test_some_unreadable_stages_are_counted_by_label_most_common_first(tmp_path):
    stages = ["adult stage", "65-year-old stage", "adult stage", "75-year-old stage",
              "unknown", "66-year-old stage", "adult stage", "76-year-old stage"]
    pb, de, _ = _de_for(tmp_path, stages)
    skips = [s for s in de.covariates_skipped if s.startswith(f"{AGE_KEY}:")]
    if not skips:  # genomics.stats used age despite the blanks: then nothing may have been imputed either
        pytest.fail(f"age was used with 4 unreadable stages: {de.covariates_used}")
    skip = skips[0]
    assert "4 of 8 donors" in skip, skip
    assert skip.index("3 donor(s) with 'adult stage'") < skip.index("1 donor(s) with 'unknown'"), skip
    assert pb.covariates[AGE_KEY]["C00"] == "" and pb.covariates[AGE_KEY]["C02"] == ""


def test_more_than_five_unreadable_labels_are_capped_and_the_rest_counted(tmp_path):
    stages = ["adult stage", "late adult stage", "unknown", "human adult stage", "eleventh decade stage",
              "80-month-old stage", "55-65 year-old stage", "70-year-old stage"]
    _, de, _ = _de_for(tmp_path, stages)
    skip = _age_skip(de)
    assert "7 of 8 donors" in skip and "; and 2 more label(s)" in skip, skip


def test_a_very_long_stage_label_is_clipped(tmp_path):
    long_label = "a stage label that goes on " * 10
    _, de, _ = _de_for(tmp_path, [long_label] * 8)
    skip = _age_skip(de)
    assert long_label.strip() not in skip and repr(long_label[:60]) in skip


def test_all_readable_stages_keep_the_original_skip_reason_with_no_imputation_text(tmp_path):
    _, de, _ = _de_for(tmp_path, ["80 year-old and over stage"] * 8)  # one band: skipped for one value
    skip = _age_skip(de)
    assert "one value" in skip and "imputed" not in skip and "gives no age band" not in skip


def test_the_explained_age_skip_reaches_the_tool_output(tmp_path):
    donors = [Donor(d.donor_id, d.disease, d.cells, sex=d.sex, stage="adult stage")
              for d in standard_donors(4, 4, cells={MG: 15, AS: 12})]
    out, _ = pseudobulk_run(tmp_path, donors, genes=("APOE",))
    skips = [s for s in out["covariates_skipped"] if s.startswith(f"{AGE_KEY}:")]
    assert skips and "8 donor(s) with 'adult stage'" in skips[0], out["covariates_skipped"]


# ================================================================== within_tissue in expression_across_body


def _atlas_out(tmp_path, wmg: Wmg | None = None) -> dict[str, Any]:
    result = AtlasToolEnv(tmp_path, wmg).run({"gene": "TREM2", "top_n": 10})
    assert result.ok, result.content[:500]
    return json.loads(result.content)


def test_within_tissue_is_in_the_tool_output(tmp_path):
    out = _atlas_out(tmp_path)
    assert out["status"] == "ok"
    assert isinstance(out["within_tissue"], list) and out["within_tissue"]
    brain = next(t for t in out["within_tissue"] if t["tissue_id"] == BRAIN)
    assert brain["status"] == "ok" and any(c["cell_type_id"] == MICROGLIA for c in brain["cell_types"])
    assert "within_tissue_truncated" not in out


def test_within_tissue_floats_are_rounded_like_everything_else(tmp_path):
    labels = default_labels()
    labels[BRAIN][MICROGLIA] = label("microglial cell", 7777)  # 3000 / 7777 = 0.385753...
    out = _atlas_out(tmp_path, Wmg(query_payload(labels=labels)))
    brain = next(t for t in out["within_tissue"] if t["tissue_id"] == BRAIN)
    microglia = next(c for c in brain["cell_types"] if c["cell_type_id"] == MICROGLIA)
    assert microglia["frac_expressing"] == 0.3858
    assert microglia["n_expressing"] == 3000 and microglia["n_cells"] == 7777
    body = {k: v for k, v in out.items() if k != "provenance"}
    floats = list(floats_in(body))
    assert floats and all(four_figures(x) for x in floats), [x for x in floats if not four_figures(x)]
    assert "0.38575" not in json.dumps(body)


def test_within_tissue_is_trimmed_with_a_stated_flag_when_over_budget(tmp_path, monkeypatch):
    full = _atlas_out(tmp_path / "full")
    assert full["within_tissue"] and full["statements"]
    measure = sc_tools._json_chars
    budget = (measure(full) - measure(full["statements"]) - measure(full["within_tissue"]) // 2)
    monkeypatch.setattr(sc_tools, "MAX_OUTPUT_CHARS", budget)
    out = _atlas_out(tmp_path / "tight")
    assert out["statements_truncated"] is True  # statements go first
    assert out["within_tissue_truncated"] is True, sorted(out)
    assert out["within_tissue_omitted"] >= 1
    assert len(out["within_tissue"]) == len(full["within_tissue"]) - out["within_tissue_omitted"]
    assert out["top_tissues"] == full["top_tissues"]  # trimmed before the tissue ranking is touched
