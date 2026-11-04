"""Donor-level pseudobulk DE (contract 15.6, 15.9; 13.2 floors; 15.0 statistics rules).

Attacks: summing the down-sampled display slice instead of every QC-passing cell of the donor; summing normalised
X instead of raw counts; size factors from only the requested genes; a donor below the cell floor or with mixed
disease labels kept; sampling instead of refusing above the cell cap; covariates imputed when a donor's cells
disagree; a disease label remapped ("Alzheimer disease" -> "dementia"); a group below the donor floor tested;
cells counted as replicates; the contrast reversed; a planted effect missed or a null gene called.
"""
from __future__ import annotations

import numpy as np
import pytest

from bioagents.config import Settings
from bioagents.singlecell.load import load_slice
from bioagents.singlecell.pseudobulk import (
    PseudobulkRefused,
    build_assignment,
    pseudobulk_counts,
    pseudobulk_de,
)
from tests.singlecell.helpers import APOE_ENSEMBL, MAPT_ENSEMBL, TREM2_ENSEMBL
from tests.singlecell.pb_helpers import (
    GENE_IDS,
    NON_PRIMARY_NOTE,
    Donor,
    build,
    obs_rows,
    permuted_counts,
    poisson_counts,
    standard_donors,
    write,
    write_donor_file,
)

MG = "microglial cell"
AS = "astrocyte"
DS = "ds-version-1"


def counts_for(path, cell_type=MG, settings=None):
    return pseudobulk_counts(path, cell_type=cell_type, dataset_id=DS, settings=settings or Settings())


# --------------------------------------------------------------------------- what is summed


def test_sums_raw_counts_of_every_cell_of_each_donor_not_the_down_sampled_display_slice(tmp_path):
    donors = [Donor(f"D{i}", "dementia" if i < 3 else "normal", {MG: 40, AS: 10}) for i in range(6)]
    counts, obs = permuted_counts(donors)
    path = write(tmp_path / "f.h5ad", build(counts, obs))
    pb = counts_for(path)
    assert pb.n_cells_qc_flagged == 0  # constant totals: nothing is flagged, so the expectation below is exact
    assert pb.counts_source == "raw.X"
    donor_ids = np.asarray([row["donor_id"] for row in obs])
    types = np.asarray([row["cell_type"] for row in obs])
    for donor in pb.frame.columns:
        mask = (donor_ids == donor) & (types == MG)
        expected = counts[mask].sum(axis=0).astype(np.int64)
        assert pb.frame[donor].to_numpy().tolist() == expected.tolist(), donor
        assert pb.donor_cells[donor] == 40
    # The display slice (seeded, down-sampled per donor) gives a different APOE total for the same donors.
    sliced = load_slice(path, genes=[APOE_ENSEMBL], cell_types=[MG], max_cells=60, seed=0)
    assert sliced.uns["singlecell"]["downsampled"] is True
    slice_donors = sliced.obs["donor_id"].astype(str).to_numpy()
    slice_apoe = np.asarray(sliced.layers["counts"][:, 0].todense()).ravel()
    differs = [d for d in pb.frame.columns if int(slice_apoe[slice_donors == d].sum()) != int(pb.frame.loc[APOE_ENSEMBL, d])]
    assert differs, "the pseudobulk equals the display sample: it was built from the down-sampled slice"


def test_the_sum_is_integer_raw_counts_never_the_authors_normalised_x(tmp_path):
    donors = [Donor(f"D{i}", "dementia" if i < 3 else "normal", {MG: 12}) for i in range(6)]
    counts, obs = permuted_counts(donors)
    path = write(tmp_path / "f.h5ad", build(counts, obs))  # X = 0.37 * counts, a float
    pb = counts_for(path)
    values = pb.frame.to_numpy()
    assert np.issubdtype(values.dtype, np.integer)
    assert int(values.sum()) == int(counts.sum())


def test_qc_flagged_cells_are_left_out_of_the_sum(tmp_path):
    donors = [Donor(f"D{i}", "dementia" if i < 3 else "normal", {MG: 15}) for i in range(6)]
    counts, obs = permuted_counts(donors)
    counts[0] = counts[0] * 50  # one huge cell of D0: outside 5 MADs on log total counts
    path = write(tmp_path / "f.h5ad", build(counts, obs))
    pb = counts_for(path)
    assert pb.n_cells_qc_flagged == 1
    assert pb.donor_cells["D0"] == 14
    expected = counts[1:15].sum(axis=0).astype(np.int64)
    assert pb.frame["D0"].to_numpy().tolist() == expected.tolist()


def test_every_gene_of_the_file_is_kept_in_the_matrix_whatever_genes_are_reported(tmp_path):
    path = write_donor_file(tmp_path / "f.h5ad", standard_donors(3, 3))
    pb = counts_for(path)
    assert sorted(pb.frame.index) == sorted(GENE_IDS)


def test_primary_cells_only_when_the_file_has_some(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12})
    counts, obs = permuted_counts(donors)
    extra_obs = [dict(row, is_primary_data=False) for row in obs]
    extra = np.full_like(counts, 1000.0)  # non-primary copies with an obvious signature
    path = write(tmp_path / "f.h5ad", build(np.vstack([counts, extra]), [*obs, *extra_obs]))
    pb = counts_for(path)
    assert pb.primary_data is True
    assert pb.primary_note != NON_PRIMARY_NOTE
    assert pb.n_cells_selected == len(obs)
    assert int(pb.frame.to_numpy().sum()) == int(counts.sum())


def test_a_file_with_no_primary_cells_is_used_and_marked_non_primary_with_the_exact_note(tmp_path):
    donors = [Donor(d.donor_id, d.disease, d.cells, primary=False) for d in standard_donors(3, 3)]
    path = write_donor_file(tmp_path / "f.h5ad", donors)
    pb = counts_for(path)
    assert pb.primary_data is False
    assert pb.primary_note == NON_PRIMARY_NOTE


# --------------------------------------------------------------------------- who is left out, and said so


def test_donor_below_the_cell_floor_is_dropped_and_listed(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12})
    donors.append(Donor("SMALL", "dementia", {MG: 5}))
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    assert "SMALL" not in pb.frame.columns
    assert "SMALL" not in pb.donor_disease
    assert pb.excluded_too_few_cells.get("SMALL") == 5


def test_the_cell_floor_comes_from_settings_and_refuses_when_no_donor_is_left(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12})
    path = write_donor_file(tmp_path / "f.h5ad", donors)
    with pytest.raises(PseudobulkRefused) as info:
        counts_for(path, settings=Settings(sc_min_cells_per_pseudobulk=13))
    assert "13" in str(info.value)


def test_donor_with_mixed_disease_labels_is_dropped_and_listed(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12})
    donors.append(Donor("MIXED", "dementia", {MG: 12}, cell_diseases=["dementia"] * 6 + ["normal"] * 6))
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    assert "MIXED" in pb.excluded_mixed_labels
    assert "MIXED" not in pb.frame.columns
    assert "MIXED" not in pb.donor_disease


def test_above_the_cell_cap_is_refused_never_sampled(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12})  # 72 microglia
    path = write_donor_file(tmp_path / "f.h5ad", donors)
    with pytest.raises(PseudobulkRefused) as info:
        counts_for(path, settings=Settings(sc_max_cells=50))
    message = str(info.value)
    assert "72" in message and "sc_max_cells" in message
    # At the cap exactly it runs, on every cell.
    pb = counts_for(path, settings=Settings(sc_max_cells=72))
    assert pb.n_cells_selected == 72


def test_a_cell_type_not_in_the_file_is_refused_with_the_labels_present(tmp_path):
    path = write_donor_file(tmp_path / "f.h5ad", standard_donors(3, 3))
    with pytest.raises(PseudobulkRefused) as info:
        counts_for(path, cell_type="neuron")
    assert "neuron" in str(info.value) and MG in str(info.value)


# --------------------------------------------------------------------------- covariates


def test_covariates_are_left_blank_not_imputed_when_a_donors_cells_disagree(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12})
    donors[0] = Donor(donors[0].donor_id, "dementia", {MG: 12}, cell_sexes=["female"] * 6 + ["male"] * 6)
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    sex = next(values for name, values in pb.covariates.items() if "sex" in name)
    assert sex[donors[0].donor_id] == ""
    assert sex[donors[1].donor_id] in ("female", "male")
    age = next(values for name, values in pb.covariates.items() if "development_stage" in name)
    assert all(age[d] for d in pb.frame.columns)
    assignment = build_assignment(pb, case_label="dementia", control_label="normal", settings=Settings())
    sex_list = next(values for name, values in assignment.covariates.items() if "sex" in name)
    assert sex_list[assignment.samples.index(donors[0].donor_id)] == ""


# --------------------------------------------------------------------------- groups


def test_a_disease_label_absent_from_the_data_is_refused_verbatim_never_remapped(tmp_path):
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", standard_donors(3, 3)))
    for label in ("Alzheimer disease", "Dementia", "dementia "):
        with pytest.raises(PseudobulkRefused) as info:
            build_assignment(pb, case_label=label, control_label="normal", settings=Settings())
        assert repr(label) in str(info.value)
        assert "dementia" in str(info.value)  # the labels as stated are listed


def test_case_and_control_labels_must_differ(tmp_path):
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", standard_donors(3, 3)))
    with pytest.raises(PseudobulkRefused):
        build_assignment(pb, case_label="normal", control_label="normal", settings=Settings())


def test_a_group_below_the_donor_floor_is_refused(tmp_path):
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", standard_donors(2, 4)))
    with pytest.raises(PseudobulkRefused) as info:
        build_assignment(pb, case_label="dementia", control_label="normal", settings=Settings())
    assert "case" in str(info.value) and "2 donor" in str(info.value)
    with pytest.raises(PseudobulkRefused):
        pseudobulk_de(pb, case_label="dementia", control_label="normal", genes=[APOE_ENSEMBL], settings=Settings())


def test_cells_never_rescue_a_group_below_the_donor_floor(tmp_path):
    # Two case donors with 200 cells each: 400 case cells, still 2 replicates.
    donors = [Donor("C0", "dementia", {MG: 200}), Donor("C1", "dementia", {MG: 200})]
    donors += [Donor(f"N{i}", "normal", {MG: 12}) for i in range(4)]
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    with pytest.raises(PseudobulkRefused):
        build_assignment(pb, case_label="dementia", control_label="normal", settings=Settings())


def test_the_donor_floor_comes_from_settings(tmp_path):
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", standard_donors(4, 4)))
    with pytest.raises(PseudobulkRefused):
        build_assignment(pb, case_label="dementia", control_label="normal",
                         settings=Settings(sc_min_donors_per_group=5))


def test_genes_must_be_ensembl_ids(tmp_path):
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", standard_donors(3, 3)))
    with pytest.raises(PseudobulkRefused):
        pseudobulk_de(pb, case_label="dementia", control_label="normal", genes=["APOE"], settings=Settings())


# --------------------------------------------------------------------------- the test itself (seeded)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """6 + 6 donors, 20 microglia each; APOE 4x higher in every case donor, TREM2 and MAPT unchanged."""
    path = tmp_path_factory.mktemp("planted") / "f.h5ad"
    write_donor_file(path, standard_donors(6, 6, cells={MG: 20, AS: 8}), effects={APOE_ENSEMBL: 4.0}, seed=11)
    return counts_for(path)


def gene(result, ensembl):
    return next(g for g in result.genes if (g.row_id or "").split(".")[0] == ensembl)


def test_a_planted_effect_is_detected_higher_in_case_and_a_null_gene_is_not(planted):
    de, assignment = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                                   genes=[APOE_ENSEMBL, TREM2_ENSEMBL, MAPT_ENSEMBL], settings=Settings())
    apoe, trem2, mapt = gene(de, APOE_ENSEMBL), gene(de, TREM2_ENSEMBL), gene(de, MAPT_ENSEMBL)
    assert apoe.significant is True
    assert apoe.log2_fold_change == pytest.approx(2.0, abs=0.5)
    assert apoe.p_value is not None and apoe.fdr is not None
    assert trem2.significant is False and mapt.significant is False
    assert de.evidence_tier == "computational_prediction" and de.derived_from == "database"
    assert de.method == "pydeseq2_wald"


def test_reported_n_are_donors_never_cells(planted):
    de, assignment = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                                   genes=[APOE_ENSEMBL], settings=Settings())
    assert (de.n_case, de.n_control) == (6, 6)
    assert (assignment.n_case, assignment.n_control) == (6, 6)
    assert sorted(assignment.samples) == sorted(planted.frame.columns)
    assert sum(planted.donor_cells.values()) > 12 * 10  # many more cells than the 12 replicates reported


def test_the_contrast_is_case_versus_control_and_swapping_labels_flips_the_sign(planted):
    forward, _ = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                               genes=[APOE_ENSEMBL], settings=Settings())
    reverse, _ = pseudobulk_de(planted, case_label="normal", control_label="dementia",
                               genes=[APOE_ENSEMBL], settings=Settings())
    assert gene(forward, APOE_ENSEMBL).log2_fold_change > 0
    assert gene(reverse, APOE_ENSEMBL).log2_fold_change < 0
    assert gene(forward, APOE_ENSEMBL).log2_fold_change == pytest.approx(
        -gene(reverse, APOE_ENSEMBL).log2_fold_change, abs=0.05)
    assert "dementia" in forward.contrast or forward.case_label == "dementia"


def test_size_factors_come_from_all_genes_so_the_reported_list_does_not_change_a_result(planted):
    alone, _ = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                             genes=[APOE_ENSEMBL], settings=Settings())
    together, _ = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                                genes=[APOE_ENSEMBL, TREM2_ENSEMBL], settings=Settings())
    a, b = gene(alone, APOE_ENSEMBL), gene(together, APOE_ENSEMBL)
    assert a.log2_fold_change == pytest.approx(b.log2_fold_change)
    assert a.base_mean == pytest.approx(b.base_mean)
    assert alone.genes_tested == together.genes_tested == len(GENE_IDS)


def test_the_same_input_gives_the_same_result(planted):
    first, _ = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                             genes=[APOE_ENSEMBL], settings=Settings())
    second, _ = pseudobulk_de(planted, case_label="dementia", control_label="normal",
                              genes=[APOE_ENSEMBL], settings=Settings())
    assert gene(first, APOE_ENSEMBL).p_value == gene(second, APOE_ENSEMBL).p_value


def test_no_effect_planted_means_nothing_significant(tmp_path):
    path = write_donor_file(tmp_path / "f.h5ad", standard_donors(6, 6, cells={MG: 20}), seed=23)
    de, _ = pseudobulk_de(counts_for(path), case_label="dementia", control_label="normal",
                          genes=[APOE_ENSEMBL, TREM2_ENSEMBL, MAPT_ENSEMBL], settings=Settings())
    assert de.significant_genes == 0
    assert all(not g.significant for g in de.genes)


def test_the_donor_obs_builder_matches_the_counts_layout():
    # Guard on the test helper itself: poisson_counts and obs_rows lay cells out in the same order.
    donors = standard_donors(2, 2, cells={MG: 3, AS: 2})
    _, from_counts = poisson_counts(donors)
    assert from_counts == obs_rows(donors)
