"""Cell-type composition per donor and the biology guard (contract 15.6, 15.9; 15.0 statistics rules).

Attacks: cells used as replicates; fractions taken from the down-sampled slice; no BH across cell types; a p-value
reported below 8 donors per group; a single-cell-type file tested (every fraction is 1); the "sampled fractions
are not tissue fractions" warning dropped; composition folded into the DE result; the guard wording missing when
both moved, present when only one moved, or composition silently assumed when it was not available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests

from bioagents.config import Settings
from bioagents.genomics.stats import DEResult, GeneResult
from bioagents.singlecell.composition import (
    CompositionRefused,
    CompositionResult,
    CompositionRow,
    composition_from_file,
    composition_from_obs,
)
from bioagents.singlecell.pseudobulk import composition_guard
from tests.singlecell.pb_helpers import NON_PRIMARY_NOTE, Donor, build, obs_rows, write

MG, AS, OL = "microglial cell", "astrocyte", "oligodendrocyte"
GUARD = "may reflect composition or cell-state shift"
TISSUE_WARNING_PART = "sampled fractions, not tissue fractions"


def obs_frame(donors) -> pd.DataFrame:
    rows = obs_rows(donors)
    frame = pd.DataFrame(rows)
    frame["is_primary_data"] = frame["is_primary_data"].astype(bool)
    for column in ("donor_id", "cell_type", "disease", "sex", "development_stage"):
        frame[column] = pd.Categorical(frame[column].astype(str))
    return frame


def shifted_donors(n_case: int, n_control: int) -> list[Donor]:
    """Case donors carry more microglia (and the same astrocytes and oligodendrocytes counts vary)."""
    donors = []
    for i in range(n_case):
        donors.append(Donor(f"C{i:02d}", "dementia", {MG: 30 + i, AS: 20 + (i % 3), OL: 25 - (i % 4)}))
    for i in range(n_control):
        donors.append(Donor(f"N{i:02d}", "normal", {MG: 8 + (i % 3), AS: 21 + (i % 2), OL: 24 + (i % 5)}))
    return donors


def run(donors, settings=None, case="dementia", control="normal"):
    return composition_from_obs(obs_frame(donors), case_label=case, control_label=control, dataset_id="ds-1",
                                settings=settings or Settings())


# --------------------------------------------------------------------------- the test


def test_mann_whitney_on_donor_fractions_with_bh_across_cell_types():
    donors = shifted_donors(9, 9)
    result = run(donors)
    assert result.exploratory is False
    assert (result.n_case, result.n_control) == (9, 9)  # donors, never cells
    fractions = {}
    for d in donors:
        total = sum(d.cells.values())
        fractions[d.donor_id] = {ct: n / total for ct, n in d.cells.items()}
    case = [d.donor_id for d in donors if d.disease == "dementia"]
    control = [d.donor_id for d in donors if d.disease == "normal"]
    raw = {}
    for ct in (MG, AS, OL):
        expected = sp_stats.mannwhitneyu([fractions[d][ct] for d in case], [fractions[d][ct] for d in control],
                                         alternative="two-sided")
        row = result.row_for(ct)
        assert row is not None
        assert row.p_value == pytest.approx(expected.pvalue)
        assert row.n_case_donors == 9 and row.n_control_donors == 9
        assert row.case_median_fraction == pytest.approx(np.median([fractions[d][ct] for d in case]))
        raw[ct] = expected.pvalue
    adjusted = multipletests([raw[ct] for ct in (MG, AS, OL)], method="fdr_bh")[1]
    for ct, q in zip((MG, AS, OL), adjusted, strict=True):
        assert result.row_for(ct).fdr == pytest.approx(q)
    assert result.row_for(MG).moved is True
    assert result.evidence_tier == "computational_prediction" and result.derived_from == "database"


def test_fewer_than_eight_donors_in_a_group_is_exploratory_with_no_p_value():
    result = run(shifted_donors(7, 9))
    assert result.exploratory is True
    for row in result.rows:
        assert row.p_value is None and row.fdr is None and row.statistic is None
        assert row.moved is False and row.exploratory is True
    assert any("exploratory" in w for w in result.warnings)
    # Medians are still shown, descriptively.
    assert result.row_for(MG).case_median_fraction > result.row_for(MG).control_median_fraction


def test_below_the_donor_floor_nothing_is_computed():
    with pytest.raises(CompositionRefused):
        run(shifted_donors(2, 9))


def test_a_single_cell_type_file_is_refused_with_the_reason():
    donors = [Donor(f"D{i}", "dementia" if i < 9 else "normal", {MG: 20}) for i in range(18)]
    with pytest.raises(CompositionRefused) as info:
        run(donors)
    message = str(info.value)
    assert "one author cell type" in message and MG in message
    assert "fraction is 1" in message


def test_the_sampled_fraction_warning_is_always_present():
    for result in (run(shifted_donors(9, 9)), run(shifted_donors(4, 4))):
        assert any(TISSUE_WARNING_PART in w for w in result.warnings)


def test_composition_is_reported_separately_from_expression():
    result = run(shifted_donors(9, 9))
    assert any("separately" in n for n in result.notes)
    dumped = result.model_dump()
    assert not any(k in dumped for k in ("genes", "log2_fold_change", "de"))


def test_a_label_absent_from_the_data_is_refused_not_remapped():
    with pytest.raises(CompositionRefused) as info:
        run(shifted_donors(9, 9), case="Alzheimer disease")
    assert "'Alzheimer disease'" in str(info.value)


def test_mixed_label_and_small_donors_are_left_out_and_counted():
    donors = shifted_donors(9, 9)
    donors.append(Donor("MIXED", "dementia", {MG: 10, AS: 10}, cell_diseases=["dementia"] * 10 + ["normal"] * 10))
    donors.append(Donor("TINY", "normal", {MG: 2, AS: 3}))
    result = run(donors)
    assert "MIXED" in result.excluded_donors and "TINY" in result.excluded_donors
    assert (result.n_case, result.n_control) == (9, 9)
    assert {row["donor_id"] for row in result.per_donor}.isdisjoint({"MIXED", "TINY"})


def test_primary_cells_only_when_present_and_the_non_primary_note_otherwise():
    donors = shifted_donors(9, 9)
    frame = obs_frame(donors)
    copies = frame.copy()
    copies["is_primary_data"] = False
    copies["cell_type"] = pd.Categorical([OL] * len(copies))  # copies that would swamp oligodendrocytes
    mixed = pd.concat([frame, copies], ignore_index=True)
    for column in ("donor_id", "cell_type", "disease"):
        mixed[column] = pd.Categorical(mixed[column].astype(str))
    with_primary = composition_from_obs(mixed, case_label="dementia", control_label="normal", dataset_id="d",
                                        settings=Settings())
    assert with_primary.primary_data is True
    assert with_primary.primary_note != NON_PRIMARY_NOTE
    assert with_primary.row_for(OL).case_median_fraction == pytest.approx(run(donors).row_for(OL).case_median_fraction)
    none_primary = frame.copy()
    none_primary["is_primary_data"] = False
    result = composition_from_obs(none_primary, case_label="dementia", control_label="normal", dataset_id="d",
                                  settings=Settings())
    assert result.primary_data is False
    assert result.primary_note == NON_PRIMARY_NOTE


def test_from_file_reads_every_cell_of_the_file(tmp_path):
    donors = shifted_donors(8, 8)
    obs = obs_rows(donors)
    counts = np.ones((len(obs), 40), dtype=np.float32)
    path = write(tmp_path / "f.h5ad", build(counts, obs))
    result = composition_from_file(path, case_label="dementia", control_label="normal", dataset_id="d",
                                   settings=Settings())
    by_donor = {row["donor_id"]: row["n_cells"] for row in result.per_donor}
    for d in donors:
        assert by_donor[d.donor_id] == sum(d.cells.values())


# --------------------------------------------------------------------------- the biology guard


def de_result(*genes: GeneResult) -> DEResult:
    return DEResult(method="pydeseq2_wald", dataset_id="d", contrast="condition: case vs control",
                    case_label="dementia", control_label="normal", n_case=8, n_control=8,
                    genes_tested=40, significant_genes=sum(g.significant for g in genes), alpha=0.05,
                    genes=list(genes))


def comp_result(moved: bool, cell_type: str = MG) -> CompositionResult:
    row = CompositionRow(cell_type=cell_type, n_case_donors=8, n_control_donors=8, case_median_fraction=0.4,
                         control_median_fraction=0.2, case_mean_fraction=0.4, control_mean_fraction=0.2,
                         p_value=0.001 if moved else 0.6, fdr=0.003 if moved else 0.6, moved=moved)
    return CompositionResult(dataset_id="d", case_label="dementia", control_label="normal", n_case=8, n_control=8,
                             primary_data=True, primary_note="x", rows=[row])


SIG = GeneResult(symbol="APOE", row_id="ENSG00000130203", significant=True, log2_fold_change=1.5, fdr=0.01)
NULL = GeneResult(symbol="TREM2", row_id="ENSG00000095970", significant=False, log2_fold_change=0.1, fdr=0.8)


def test_guard_adds_the_wording_only_for_a_gene_that_moved_while_composition_moved():
    guard = composition_guard(de_result(SIG, NULL), MG, comp_result(moved=True))
    assert guard["composition_available"] is True
    assert guard["genes"].get("ENSG00000130203") == GUARD
    assert "ENSG00000095970" not in guard["genes"]
    assert GUARD in guard["note"]
    assert guard["composition_row"]["cell_type"] == MG


def test_guard_has_no_wording_when_composition_did_not_move():
    guard = composition_guard(de_result(SIG), MG, comp_result(moved=False))
    assert guard["composition_available"] is True
    assert guard["genes"] == {}
    assert GUARD not in guard["note"]


def test_guard_has_no_wording_when_only_composition_moved():
    guard = composition_guard(de_result(NULL), MG, comp_result(moved=True))
    assert guard["genes"] == {}


@pytest.mark.parametrize("composition", [None, "other_type"])
def test_guard_says_composition_is_unavailable_rather_than_assuming_it(composition):
    comp = comp_result(True, cell_type=AS) if composition == "other_type" else None
    guard = composition_guard(de_result(SIG), MG, comp, "Refused: this file holds one author cell type")
    assert guard["composition_available"] is False
    assert guard["genes"] == {}
    assert "could not be tested" in guard["note"]
    assert guard["reason"]
    if composition is None:
        assert "one author cell type" in guard["reason"]


def test_guard_ignores_an_unmeasured_gene():
    unmeasured = GeneResult(symbol="MAPT", row_id="ENSG00000186868", measured=False, significant=False)
    guard = composition_guard(de_result(unmeasured), MG, comp_result(moved=True))
    assert guard["genes"] == {}
