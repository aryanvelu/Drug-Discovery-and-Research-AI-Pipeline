"""Loading a bounded slice of an H5AD file (contract 15.5 "Memory", "Counts", "Labels").

Attacks: non-primary cells slipping in; a file with no primary cells loading anyway; non-integer, negative
or infinite counts accepted; normalised X read as counts when raw.X exists; down-sampling that is not seeded
or not proportional per donor; a missing cell-type label silently returning nothing; cells without a donor
id silently dropped (or kept); a gene matched by its symbol instead of its Ensembl id.
"""
from __future__ import annotations

import numpy as np
import pytest

from bioagents.singlecell import LoadRefused, NotIntegerCounts, downsample_per_donor, load_slice
from bioagents.singlecell.load import NORMALISATION_LABEL, normalise_gene_ids
from tests.singlecell.helpers import (
    APOE_ENSEMBL,
    DECOY_ENSEMBL,
    DEFAULT_GENES,
    DEFAULT_SYMBOLS,
    MAPT_ENSEMBL,
    TREM2_ENSEMBL,
    build_adata,
    donors_of,
    write_h5ad,
)


def load(path, genes=(APOE_ENSEMBL,), cell_types=None, max_cells=100_000, seed=0):
    return load_slice(path, genes=list(genes), cell_types=cell_types, max_cells=max_cells, seed=seed)


# --------------------------------------------------------------------------- primary cells only


NON_PRIMARY_NOTE = "cells are a subset of a larger primary dataset; not combinable with other datasets"


def test_no_primary_cells_loads_on_its_own_marked_non_primary_with_the_note(tmp_path):
    # Contract 15.9 (owner's decision, amends 15.5): a single dataset with no primary cells may be analysed on
    # its own; every result then carries primary_data False and the exact note.
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 5, "D2": 5}), primary=[False] * 10)
    sliced = load(path)
    info = sliced.uns["singlecell"]
    assert sliced.n_obs == 10
    assert info["primary_data"] is False
    assert info["primary_note"] == NON_PRIMARY_NOTE
    assert info["n_primary_cells"] == 0
    assert info["n_cells_matching"] == 10


def test_a_file_with_primary_cells_is_marked_primary_and_never_carries_the_non_primary_note(tmp_path):
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 5, "D2": 5}))
    info = load(path).uns["singlecell"]
    assert info["primary_data"] is True
    assert info["primary_note"] != NON_PRIMARY_NOTE


def test_combining_datasets_is_refused_when_any_lacks_primary_cells():
    from bioagents.singlecell.load import combination_refusal

    reason = combination_refusal([("ds-a", True), ("ds-b", False)])
    assert reason is not None and reason.startswith("Refused")
    assert NON_PRIMARY_NOTE in reason and "ds-b" in reason
    assert combination_refusal([("ds-a", False), ("ds-b", False)]) is not None
    # One dataset on its own is not a combination, whatever its cells; two all-primary datasets may combine.
    assert combination_refusal([("ds-a", False)]) is None
    assert combination_refusal([("ds-a", False), ("ds-a", False)]) is None
    assert combination_refusal([("ds-a", True), ("ds-b", True)]) is None


def test_only_primary_cells_are_loaded(tmp_path):
    primary = [i % 3 != 0 for i in range(30)]
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 15, "D2": 15}), primary=primary)
    sliced = load(path)
    assert sliced.n_obs == sum(primary)
    assert bool(sliced.obs["is_primary_data"].all())
    info = sliced.uns["singlecell"]
    assert info["n_cells_in_file"] == 30
    assert info["n_primary_cells"] == sum(primary)


def test_is_primary_data_that_is_not_boolean_is_refused(tmp_path):
    adata = build_adata(donors=donors_of({"D1": 4}))
    adata.obs["is_primary_data"] = ["True", "True", "False", "True"]
    adata.write_h5ad(tmp_path / "a.h5ad")
    with pytest.raises(LoadRefused):
        load(tmp_path / "a.h5ad")


@pytest.mark.parametrize("missing", ["donor_id", "cell_type", "disease", "is_primary_data"])
def test_a_missing_required_obs_field_is_refused(tmp_path, missing):
    adata = build_adata(donors=donors_of({"D1": 4}))
    del adata.obs[missing]
    adata.write_h5ad(tmp_path / "a.h5ad")
    with pytest.raises(LoadRefused) as info:
        load(tmp_path / "a.h5ad")
    assert missing in str(info.value)


# --------------------------------------------------------------------------- counts


def test_counts_come_from_raw_x_when_present(tmp_path):
    donors = donors_of({"D1": 6, "D2": 6})
    counts = np.arange(12 * len(DEFAULT_GENES), dtype=np.float32).reshape(12, -1) % 7
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors, counts=counts)  # X holds counts*0.37+0.11
    sliced = load(path, genes=[APOE_ENSEMBL, TREM2_ENSEMBL])
    assert sliced.uns["singlecell"]["counts_source"] == "raw.X"
    assert np.array_equal(sliced.layers["counts"].toarray(), counts[:, :2].astype(np.int64))


def test_counts_come_from_x_when_there_is_no_raw(tmp_path):
    donors = donors_of({"D1": 6})
    counts = np.full((6, len(DEFAULT_GENES)), 2, dtype=np.float32)
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors, counts=counts, use_raw=False)
    sliced = load(path)
    assert sliced.uns["singlecell"]["counts_source"] == "X"
    assert np.array_equal(sliced.layers["counts"].toarray().ravel(), np.full(6, 2))


def test_non_integer_raw_counts_are_refused_even_when_x_is_integer(tmp_path):
    donors = donors_of({"D1": 4})
    raw = np.ones((4, len(DEFAULT_GENES)), dtype=np.float32)
    raw[2, 5] = 1.5  # a gene that was NOT requested: normalisation still reads the whole row
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors, counts=raw,
                      x_values=np.ones((4, len(DEFAULT_GENES)), dtype=np.float32))
    with pytest.raises(NotIntegerCounts):
        load(path)


@pytest.mark.parametrize("bad", [0.5, -1.0, np.inf, np.nan])
def test_non_integer_negative_or_non_finite_counts_in_x_are_refused(tmp_path, bad):
    counts = np.ones((4, len(DEFAULT_GENES)), dtype=np.float32)
    counts[1, 0] = bad
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 4}), counts=counts, use_raw=False)
    with pytest.raises(NotIntegerCounts):
        load(path)


def test_authors_normalised_x_is_never_mistaken_for_counts(tmp_path):
    # No raw, and X is log-normalised floats: this must be refused, not normalised again.
    rng = np.random.default_rng(0)
    x = np.log1p(rng.random((8, len(DEFAULT_GENES))) * 10).astype(np.float32)
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 8}), use_raw=False, x_values=x)
    with pytest.raises(NotIntegerCounts):
        load(path)


def test_normalisation_uses_all_genes_of_each_cell_and_is_labelled(tmp_path):
    counts = np.zeros((2, len(DEFAULT_GENES)), dtype=np.float32)
    counts[0, :] = [4, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    counts[1, :] = [1, 1, 0, 0, 0, 0, 0, 0, 3, 5]
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1", "D2"], counts=counts)
    sliced = load(path, genes=[APOE_ENSEMBL])
    totals = counts.sum(axis=1)
    expected = np.log1p(counts[:, 0] / totals * 1e4)
    assert np.allclose(sliced.X.toarray().ravel(), expected, rtol=1e-5)
    assert np.allclose(sliced.obs["total_counts"].to_numpy(), totals)
    assert np.allclose(sliced.obs["pct_counts_mt"].to_numpy(), 100 * counts[:, 8:].sum(axis=1) / totals)
    assert sliced.uns["singlecell"]["normalisation"] == NORMALISATION_LABEL
    assert sliced.uns["singlecell"]["n_mito_genes"] == 2


# --------------------------------------------------------------------------- down-sampling


def test_downsampling_is_proportional_per_donor():
    donors = donors_of({"D1": 600, "D2": 300, "D3": 100})
    picked = downsample_per_donor(donors, 100, seed=0)
    chosen = np.asarray(donors)[picked]
    assert len(picked) == 100
    assert {d: int((chosen == d).sum()) for d in ("D1", "D2", "D3")} == {"D1": 60, "D2": 30, "D3": 10}
    assert len(set(picked.tolist())) == 100


def test_downsampling_largest_remainder_keeps_exact_total_and_floor_ceil_shares():
    sizes = {"A": 7, "B": 5, "C": 3, "D": 1}
    donors = donors_of(sizes)
    for cap in range(1, 16):
        picked = downsample_per_donor(donors, cap, seed=3)
        chosen = np.asarray(donors)[picked]
        assert len(picked) == cap
        for donor, size in sizes.items():
            share = size * cap / len(donors)
            assert int(np.floor(share)) <= int((chosen == donor).sum()) <= int(np.ceil(share))


def test_downsampling_is_seeded_and_deterministic():
    donors = donors_of({"D1": 500, "D2": 500})
    a = downsample_per_donor(donors, 50, seed=7)
    b = downsample_per_donor(donors, 50, seed=7)
    c = downsample_per_donor(donors, 50, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_downsampling_does_not_depend_on_row_order_of_donor_names():
    # The donor order in the file must not change which quota each donor gets.
    d1 = donors_of({"Z": 70, "A": 30})
    d2 = donors_of({"A": 30, "Z": 70})
    for donors in (d1, d2):
        chosen = np.asarray(donors)[downsample_per_donor(donors, 10, seed=0)]
        assert int((chosen == "Z").sum()) == 7 and int((chosen == "A").sum()) == 3


def test_no_downsampling_when_cells_fit():
    assert np.array_equal(downsample_per_donor(["a", "b", "c"], 3, seed=0), np.arange(3))


@pytest.mark.parametrize("bad", [0, -5, True, 2.5, "10"])
def test_bad_max_cells_is_refused(bad):
    with pytest.raises(LoadRefused):
        downsample_per_donor(["a", "b"], bad, seed=0)


def test_load_slice_downsampling_is_reproducible_and_reported(tmp_path):
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 40, "D2": 20}))
    a = load(path, max_cells=12, seed=0)
    b = load(path, max_cells=12, seed=0)
    assert list(a.obs_names) == list(b.obs_names)
    counts = a.obs["donor_id"].astype(str).value_counts().to_dict()
    assert counts == {"D1": 8, "D2": 4}
    info = a.uns["singlecell"]
    assert info["downsampled"] is True and info["n_cells_loaded"] == 12 and info["n_cells_matching"] == 60
    assert info["seed"] == 0 and info["max_cells"] == 12


# --------------------------------------------------------------------------- labels and donors


def test_absent_cell_type_is_refused_and_lists_present_labels(tmp_path):
    cell_types = ["astrocyte"] * 5 + ["microglial cell"] * 5
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 10}), cell_types=cell_types)
    with pytest.raises(LoadRefused) as info:
        load(path, cell_types=["oligodendrocyte"])
    message = str(info.value)
    assert "oligodendrocyte" in message
    assert "astrocyte" in message and "microglial cell" in message


def test_cell_type_present_only_in_non_primary_cells_counts_as_absent(tmp_path):
    cell_types = ["astrocyte"] * 5 + ["neuron"] * 5
    primary = [True] * 5 + [False] * 5
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 10}), cell_types=cell_types, primary=primary)
    with pytest.raises(LoadRefused) as info:
        load(path, cell_types=["neuron"])
    assert "astrocyte" in str(info.value)


def test_cell_type_filter_is_exact(tmp_path):
    cell_types = ["astrocyte"] * 4 + ["Astrocyte"] * 3 + ["astrocyte of the cerebral cortex"] * 3
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors_of({"D1": 10}), cell_types=cell_types)
    sliced = load(path, cell_types=["astrocyte"])
    assert set(sliced.obs["cell_type"].astype(str)) == {"astrocyte"}
    assert sliced.n_obs == 4


def test_cells_without_a_donor_id_are_excluded_and_counted(tmp_path):
    donors = ["D1", "D1", np.nan, "D2", np.nan, "D2", "D2", np.nan]
    path = write_h5ad(tmp_path / "a.h5ad", donors=donors)
    sliced = load(path)
    info = sliced.uns["singlecell"]
    assert info["n_cells_without_donor_excluded"] == 3
    assert sliced.n_obs == 5
    assert "" not in set(sliced.obs["donor_id"].astype(str))
    assert "nan" not in set(sliced.obs["donor_id"].astype(str))


def test_disease_labels_are_kept_exactly_as_stated(tmp_path):
    diseases = ["dementia", "normal", "dementia || Alzheimer disease", "normal"]
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1", "D2", "D3", "D4"], diseases=diseases)
    sliced = load(path)
    assert sorted(sliced.obs["disease"].astype(str)) == sorted(diseases)


@pytest.mark.parametrize("cell_types", ["astrocyte", [1, 2], [None]])
def test_cell_types_must_be_a_list_of_strings(tmp_path, cell_types):
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1"])
    with pytest.raises(LoadRefused):
        load(path, cell_types=cell_types)


# --------------------------------------------------------------------------- genes by Ensembl id only


@pytest.mark.parametrize("genes", [["APOE"], ["HGNC:613"], [f"{APOE_ENSEMBL}x"], ["ENSG123"], [""], [None]])
def test_genes_must_be_ensembl_ids(tmp_path, genes):
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1"])
    with pytest.raises(LoadRefused):
        load(path, genes=genes)


def test_genes_as_one_string_is_refused():
    with pytest.raises(LoadRefused):
        normalise_gene_ids(APOE_ENSEMBL)


def test_more_than_fifty_genes_is_refused():
    with pytest.raises(LoadRefused):
        normalise_gene_ids([f"ENSG{i:011d}" for i in range(51)])


def test_gene_versions_are_ignored_both_ways(tmp_path):
    versioned = [f"{g}.9" for g in DEFAULT_GENES]
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1", "D2"], var_ids=versioned)
    sliced = load(path, genes=[f"{APOE_ENSEMBL}.10", TREM2_ENSEMBL])
    assert list(sliced.var_names) == [APOE_ENSEMBL, TREM2_ENSEMBL]
    assert sliced.uns["singlecell"]["genes_not_found_in_this_source"] == []


def test_symbol_decoy_is_never_matched(tmp_path):
    # The file lists feature_name "APOE" on another Ensembl id and does not list APOE's real id.
    var_ids = [DECOY_ENSEMBL, *DEFAULT_GENES[1:]]
    symbols = ["APOE", *DEFAULT_SYMBOLS[1:]]
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1", "D2"], var_ids=var_ids, symbols=symbols)
    sliced = load(path, genes=[APOE_ENSEMBL])
    assert sliced.n_vars == 0
    assert sliced.uns["singlecell"]["genes_found"] == []
    assert sliced.uns["singlecell"]["genes_not_found_in_this_source"] == [APOE_ENSEMBL]


def test_gene_not_in_file_is_reported_not_found_never_zero_filled(tmp_path):
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1", "D2"])
    sliced = load(path, genes=[APOE_ENSEMBL, MAPT_ENSEMBL])
    assert list(sliced.var_names) == [APOE_ENSEMBL]
    assert sliced.uns["singlecell"]["genes_not_found_in_this_source"] == [MAPT_ENSEMBL]


def test_duplicate_genes_are_loaded_once(tmp_path):
    path = write_h5ad(tmp_path / "a.h5ad", donors=["D1", "D2"])
    sliced = load(path, genes=[APOE_ENSEMBL, f"{APOE_ENSEMBL}.3", APOE_ENSEMBL])
    assert list(sliced.var_names) == [APOE_ENSEMBL]
