"""Gene expression per author cell type, and GTEx single-nucleus values (contract 15.5 "Cells are not
replicates", "Labels"; 15.0 "not found in this source").

Attacks: a gene matched by symbol; a versioned id missed; a missing gene reported as zero expression; a row
without n_donors or per-donor values; QC-flagged cells counted; GTEx's empty answer turned into a value.
"""
from __future__ import annotations

import anndata
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity
from bioagents.singlecell import gene_by_celltype, gtex_single_nucleus_expression
from bioagents.singlecell.celltype import find_gene_column
from tests.genomics.helpers import Router
from tests.singlecell.helpers import APOE_ENSEMBL, DECOY_ENSEMBL, TREM2_ENSEMBL, gtex_sn_payload, json_response

APOE = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=APOE_ENSEMBL)


def slice_adata(
    *,
    counts,
    cell_types,
    donors,
    var_ids=(APOE_ENSEMBL, TREM2_ENSEMBL),
    symbols=("APOE", "TREM2"),
    qc_pass=None,
) -> anndata.AnnData:
    counts = np.asarray(counts, dtype=float)
    obs = pd.DataFrame({"cell_type": list(cell_types), "donor_id": list(donors)},
                       index=[f"c{i}" for i in range(len(donors))])
    if qc_pass is not None:
        obs["qc_pass"] = np.asarray(qc_pass, dtype=bool)
    var = pd.DataFrame({"feature_name": list(symbols)}, index=pd.Index(list(var_ids), dtype=str))
    adata = anndata.AnnData(X=sp.csr_matrix(np.log1p(counts)), obs=obs, var=var)
    adata.layers["counts"] = sp.csr_matrix(counts.astype(np.int64))
    return adata


def simple():
    counts = [[1, 0], [0, 0], [3, 1], [0, 2], [2, 0], [5, 5]]
    cell_types = ["astrocyte", "astrocyte", "astrocyte", "microglial cell", "microglial cell", "microglial cell"]
    donors = ["D1", "D2", "D2", "D1", "D1", "D3"]
    return counts, cell_types, donors


# --------------------------------------------------------------------------- per cell type, per donor


def test_every_row_has_n_donors_and_matching_per_donor_values():
    counts, cell_types, donors = simple()
    rows = gene_by_celltype(slice_adata(counts=counts, cell_types=cell_types, donors=donors), APOE)
    by_type = {r.cell_type: r for r in rows}
    astro = by_type["astrocyte"]
    assert astro.n_cells == 3 and astro.n_donors == 2
    assert astro.per_donor_frac == {"D1": 1.0, "D2": 0.5}
    assert astro.per_donor_n_cells == {"D1": 1, "D2": 2}
    assert astro.frac_expressing == pytest.approx(2 / 3)
    micro = by_type["microglial cell"]
    assert micro.n_donors == 2
    assert micro.per_donor_frac == {"D1": 0.5, "D3": 1.0}
    for row in rows:
        assert row.n_donors == len(row.per_donor_frac) == len(row.per_donor_n_cells) == len(row.per_donor_mean_log_norm)
        assert sum(row.per_donor_n_cells.values()) == row.n_cells
        assert row.gene == "APOE"


def test_per_donor_mean_uses_normalised_values_and_frac_uses_raw_counts():
    counts = [[0, 0], [4, 0]]
    adata = slice_adata(counts=counts, cell_types=["astrocyte"] * 2, donors=["D1", "D1"])
    adata.X = sp.csr_matrix(np.array([[0.25, 0.0], [0.75, 0.0]]))  # X nonzero where counts are zero
    (row,) = gene_by_celltype(adata, APOE)
    assert row.frac_expressing == 0.5  # from counts, not X
    assert row.mean_log_norm == pytest.approx(0.5)
    assert row.per_donor_mean_log_norm == {"D1": pytest.approx(0.5)}


def test_qc_flagged_cells_are_excluded_from_every_number():
    counts, cell_types, donors = simple()
    qc = [True, True, False, True, True, False]
    rows = gene_by_celltype(slice_adata(counts=counts, cell_types=cell_types, donors=donors, qc_pass=qc), APOE)
    by_type = {r.cell_type: r for r in rows}
    assert by_type["astrocyte"].n_cells == 2
    assert by_type["microglial cell"].n_cells == 2
    assert "D3" not in by_type["microglial cell"].per_donor_frac  # D3's only cell was flagged


def test_cell_type_labels_are_used_as_stated():
    labels = ["L2/3 IT_1", "Micro-PVM_2", "L2/3 IT_1"]
    rows = gene_by_celltype(slice_adata(counts=[[1, 0]] * 3, cell_types=labels, donors=["D1", "D2", "D3"]), APOE)
    assert sorted(r.cell_type for r in rows) == ["L2/3 IT_1", "Micro-PVM_2"]


# --------------------------------------------------------------------------- gene identity: Ensembl only


def test_gene_matched_by_ensembl_id_ignoring_versions():
    counts, cell_types, donors = simple()
    adata = slice_adata(counts=counts, cell_types=cell_types, donors=donors,
                        var_ids=(f"{APOE_ENSEMBL}.9", f"{TREM2_ENSEMBL}.4"))
    versioned = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=f"{APOE_ENSEMBL}.10")
    assert gene_by_celltype(adata, versioned)
    assert find_gene_column(adata, APOE_ENSEMBL.lower()) == 0


def test_symbol_alone_never_matches():
    counts, cell_types, donors = simple()
    # feature_name says APOE, but on another gene id; the var index even contains the symbol itself.
    adata = slice_adata(counts=counts, cell_types=cell_types, donors=donors,
                        var_ids=(DECOY_ENSEMBL, "APOE"), symbols=("APOE", "APOE"))
    assert gene_by_celltype(adata, APOE) == []
    assert find_gene_column(adata, "APOE") is None


def test_identity_without_ensembl_id_never_falls_back_to_symbol():
    counts, cell_types, donors = simple()
    adata = slice_adata(counts=counts, cell_types=cell_types, donors=donors, var_ids=("APOE", TREM2_ENSEMBL))
    no_ensembl = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id="")
    assert gene_by_celltype(adata, no_ensembl) == []


def test_gene_not_in_slice_returns_empty_not_zero_rows():
    counts, cell_types, donors = simple()
    adata = slice_adata(counts=counts, cell_types=cell_types, donors=donors, var_ids=(TREM2_ENSEMBL, DECOY_ENSEMBL))
    assert gene_by_celltype(adata, APOE) == []


def test_unexpressed_gene_that_is_listed_gives_zero_rows_with_donors():
    # Listed but all zero is a real measurement (fraction 0), distinct from "not found in this source".
    adata = slice_adata(counts=[[0, 1]] * 4, cell_types=["astrocyte"] * 4, donors=["D1", "D2", "D1", "D2"])
    (row,) = gene_by_celltype(adata, APOE)
    assert row.frac_expressing == 0.0 and row.n_donors == 2


def test_missing_label_field_or_counts_layer_is_refused():
    counts, cell_types, donors = simple()
    adata = slice_adata(counts=counts, cell_types=cell_types, donors=donors)
    with pytest.raises(ValueError):
        gene_by_celltype(adata, APOE, label_field="subclass")
    del adata.layers["counts"]
    with pytest.raises(ValueError):
        gene_by_celltype(adata, APOE)


# --------------------------------------------------------------------------- GTEx single nucleus


@pytest.fixture
def gtex_http(fake_time):
    clients = []

    def make(router: Router) -> GenomicsHTTPClient:
        client = GenomicsHTTPClient(None, transport=httpx.MockTransport(router), min_interval_s=0.0,
                                    sleep=fake_time.sleep, clock=fake_time.clock, rng=lambda: 0.5)
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.close()


def test_gtex_rows_report_nuclei_counts_and_fraction(gtex_http):
    payload = gtex_sn_payload([("Lung", "Macrophage", 30, 70), ("Heart_Left_Ventricle", "Cardiomyocyte", 0, 50)])
    router = Router({"gtexportal.org/api/v2/expression/singleNucleusGeneExpression": json_response(payload)})
    rows = gtex_single_nucleus_expression(gtex_http(router), "ENSG00000130203.9")
    by_type = {r.cell_type: r for r in rows}
    assert by_type["Macrophage"].n_nuclei == 100 and by_type["Macrophage"].frac_nonzero == pytest.approx(0.3)
    assert by_type["Cardiomyocyte"].frac_nonzero == 0.0
    assert all(r.unit == "log(CP10K)" for r in rows)
    params = router.params[0]
    assert params["gencodeId"] == "ENSG00000130203.9" and params["datasetId"] == "gtex_snrnaseq_pilot"


def test_gtex_empty_answer_is_an_empty_list(gtex_http):
    router = Router({"gtexportal.org": json_response({"data": []})})
    assert gtex_single_nucleus_expression(gtex_http(router), "ENSG00000130203.9") == []


def test_gtex_rows_missing_a_field_are_dropped_not_filled(gtex_http):
    payload = {"data": [{"tissueSiteDetailId": "Lung", "unit": "log(CP10K)", "cellTypes": [
        {"cellType": "Macrophage", "count": 3, "numZeros": None, "meanWithZeros": 0.1, "medianWithoutZeros": 1.0},
        {"cellType": "T cell", "count": True, "numZeros": 2, "meanWithZeros": 0.1, "medianWithoutZeros": 1.0},
    ]}]}
    router = Router({"gtexportal.org": json_response(payload)})
    assert gtex_single_nucleus_expression(gtex_http(router), "ENSG00000130203.9") == []


@pytest.mark.parametrize("gene_id", ["ENSG00000130203", "APOE", "", "ENST00000252486.9"])
def test_gtex_requires_a_versioned_gencode_gene_id(gtex_http, gene_id):
    router = Router()
    with pytest.raises(ValueError):
        gtex_single_nucleus_expression(gtex_http(router), gene_id)
    assert router.requests == []
