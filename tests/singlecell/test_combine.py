"""Piece 5.7: combining SEA-AD per-cell-type datasets (contract 17.1, 17.5; amends 15.9) and the
`compare_cell_types` tool.

No network: H5AD files are tiny synthetic files in tmp_path (each one cell type, cells non-primary, ids prefixed
per file), the curation API and asset host are httpx.MockTransport routers (ScEnv), HGNC is mocked.

Counts are built so that every cell of a file has the same total (15) and the same number of detected genes (7),
so the scverse MAD QC flags nothing and every number below is exact: a cell "expresses" APOE (raw count 4) or
carries the 4 counts in a filler gene instead.

Attacks: 1 or more than 8 datasets, mixed collections, an unapproved licence, primary cells (catalogue or obs),
different tissue labels, overlapping cell ids (refused BEFORE the matrix is read), duplicate ids within a file,
files sharing under 50% of donors; files over sc_max_file_gb not covered and every fraction labelled "of the
covered cell types"; partially covered labels; donors under sc_min_cells_per_pseudobulk excluded per cell type;
ranking by the median across donors (never pooled cells) with n_donors; composition on the combined counts as
computational_prediction; one file open at a time with eviction allowed; a mid-way failure never returns a
partial result.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata
import numpy as np
import pytest

from bioagents.config import Settings
from bioagents.genomics.ids import GeneIdentity
from bioagents.singlecell import combine as cb
from bioagents.singlecell.catalogue import ScDataset
from bioagents.singlecell.combine import (
    COVERAGE_NOTE,
    COVERED_LABEL,
    MAX_COMBINE_DATASETS,
    CombineRefused,
    catalogue_refusal,
    cell_id_hashes,
    combine_datasets,
    plan_combination,
)
from bioagents.singlecell.download import DownloadRefused
from bioagents.singlecell.licences import SEA_AD_COLLECTION_ID
from bioagents.tools.registry import MAX_CONTENT_CHARS, strict_budget
from tests.singlecell.harness import ScEnv
from tests.singlecell.helpers import (
    APOE_ENSEMBL,
    DEFAULT_GENES,
    UNLISTED_COLLECTION_ID,
    build_adata,
    cxg_record,
    make_dataset,
)

MG, AS, OL = "microglial cell", "astrocyte", "oligodendrocyte"
MTG = "middle temporal gyrus"
APOE = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=APOE_ENSEMBL)
LABELS = {"D1": "dementia", "D2": "dementia", "D3": "dementia", "D4": "normal", "D5": "normal", "D6": "normal"}


def dataset_id(i: int) -> str:
    return f"{i:08x}-1111-4111-8111-{i:012x}"


def version_id(i: int) -> str:
    return f"{i:08x}-2222-4222-8222-{i:012x}"


# ------------------------------------------------------------------------------------------ builders


def sea_adata(
    prefix: str,
    donors: dict[str, tuple[int, int]],
    cell_type: str,
    *,
    labels: dict[str, str] | None = None,
    primary: bool = False,
    ids: list[str] | None = None,
) -> anndata.AnnData:
    """One per-cell-type file: donor -> (cells, cells with APOE count > 0). Constant totals so QC flags nothing."""
    labels = labels or LABELS
    types = [cell_type] if isinstance(cell_type, str) else list(cell_type)
    rows, donor_col, disease_col, type_col = [], [], [], []
    for this_type in types:
        for donor, (n, k) in donors.items():
            for i in range(n):
                row = np.zeros(len(DEFAULT_GENES), dtype=np.float32)
                row[1] = 1  # TREM2
                row[2:7] = 2  # FILL0..FILL4
                if i < k:
                    row[0] = 4  # APOE expressed
                else:
                    row[7] = 4  # FILL5 carries the same counts instead
                rows.append(row)
                donor_col.append(donor)
                disease_col.append(labels.get(donor, "normal"))
                type_col.append(this_type)
    n_cells = len(rows)
    adata = build_adata(donors=donor_col, cell_types=type_col, diseases=disease_col,
                        primary=[primary] * n_cells, counts=np.asarray(rows))
    adata.obs_names = ids if ids is not None else [f"{prefix}-{i}" for i in range(n_cells)]
    return adata


def write_file(path: Path, adata: anndata.AnnData) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return path


def sea_dataset(i: int, cell_type: str, *, size: int = 1000, **update: Any) -> ScDataset:
    base = make_dataset(dataset_id=dataset_id(i), version_id=version_id(i), primary_cell_count=0,
                        title=f"{cell_type} - MTG: SEA-AD", h5ad_bytes=size)
    return base.model_copy(update={"cell_types": [cell_type], **update})


def uniform(n: int, k: int, donors=tuple(LABELS)) -> dict[str, tuple[int, int]]:
    return {d: (n, k) for d in donors}


class Combo:
    """Datasets + files for combine_datasets, and a fetch_path that records the order of fetches."""

    def __init__(self, tmp_path: Path, specs: list[tuple[str, dict[str, tuple[int, int]]]],
                 file_kw: dict[int, dict[str, Any]] | None = None) -> None:
        file_kw = file_kw or {}
        self.datasets: list[ScDataset] = []
        self.paths: dict[str, Path] = {}
        self.fetched: list[str] = []
        for i, (cell_type, donors) in enumerate(specs, start=1):
            ds = sea_dataset(i, cell_type)
            self.datasets.append(ds)
            adata = sea_adata(f"F{i}", donors, cell_type, **file_kw.get(i, {}))
            self.paths[ds.dataset_id] = write_file(tmp_path / f"{ds.dataset_version_id}.h5ad", adata)

    def fetch(self, dataset: ScDataset) -> Path:
        self.fetched.append(dataset.dataset_id)
        return self.paths[dataset.dataset_id]

    def run(self, settings: Settings | None = None, datasets: list[ScDataset] | None = None, genes=(APOE,)):
        s = settings or Settings()
        plan = plan_combination(datasets or self.datasets, s)
        return combine_datasets(plan, list(genes), case_label="dementia", control_label="normal", settings=s,
                                fetch_path=self.fetch)


def rank_of(result, cell_type: str):
    rows = result.expression[0].cell_types
    return next(r for r in rows if r.cell_type == cell_type)


# ------------------------------------------------------------------------------------------ catalogue checks


def test_one_dataset_or_one_dataset_named_twice_is_refused():
    one = sea_dataset(1, MG)
    assert "at least two different datasets" in catalogue_refusal([one])
    assert "at least two different datasets" in catalogue_refusal([one, one])
    with pytest.raises(CombineRefused):
        plan_combination([one, one], Settings())


def test_more_than_eight_datasets_is_refused_and_eight_are_allowed():
    nine = [sea_dataset(i, MG) for i in range(1, MAX_COMBINE_DATASETS + 2)]
    assert MAX_COMBINE_DATASETS == 8
    assert "at most 8" in catalogue_refusal(nine)
    assert catalogue_refusal(nine[:8]) is None


def test_datasets_from_two_collections_are_refused():
    a = sea_dataset(1, MG)
    b = sea_dataset(2, AS, collection_id=UNLISTED_COLLECTION_ID)
    reason = catalogue_refusal([a, b])
    assert reason is not None and "2 collections" in reason and "ONE collection" in reason


def test_a_collection_whose_licence_is_not_approved_is_refused():
    a = sea_dataset(1, MG, collection_id=UNLISTED_COLLECTION_ID)
    b = sea_dataset(2, AS, collection_id=UNLISTED_COLLECTION_ID)
    reason = catalogue_refusal([a, b])
    assert reason is not None and "licence 'unknown'" in reason and "allow-list" in reason


@pytest.mark.parametrize("primary_count", [None, 1, 5000])
def test_a_dataset_with_primary_cells_or_an_unknown_primary_count_is_refused(primary_count):
    a = sea_dataset(1, MG)
    b = sea_dataset(2, AS, primary_cell_count=primary_count)
    reason = catalogue_refusal([a, b])
    assert reason is not None and "primary" in reason and b.dataset_id in reason


def test_datasets_with_different_tissue_labels_are_refused():
    a = sea_dataset(1, MG)
    b = sea_dataset(2, AS, tissues=["dorsolateral prefrontal cortex"])
    reason = catalogue_refusal([a, b])
    assert reason is not None and "different tissue labels" in reason


def test_tissue_label_order_does_not_matter_but_an_extra_tissue_does():
    a = sea_dataset(1, MG, tissues=[MTG, "angular gyrus"])
    b = sea_dataset(2, AS, tissues=["angular gyrus", MTG])
    assert catalogue_refusal([a, b]) is None
    c = sea_dataset(3, OL, tissues=[MTG])
    assert catalogue_refusal([a, c]) is not None


def test_files_over_the_size_cap_are_not_covered_and_listed_with_their_cell_types():
    s = Settings()
    big = sea_dataset(3, OL, size=int(2.0e9), cell_types=[OL, MG])
    plan = plan_combination([sea_dataset(1, MG), sea_dataset(2, AS), big], s)
    assert [d.dataset_id for d in plan.covered] == [dataset_id(1), dataset_id(2)]
    assert len(plan.not_covered) == 1
    nc = plan.not_covered[0]
    assert nc.dataset_id == big.dataset_id and nc.cell_types == [OL, MG] and nc.size_gb == 2.0
    assert "sc_max_file_gb" in nc.reason


def test_when_fewer_than_two_files_fit_the_cap_nothing_is_combined():
    with pytest.raises(CombineRefused, match="only 1 of the 2"):
        plan_combination([sea_dataset(1, MG), sea_dataset(2, AS, size=int(3e9))], Settings())


# ------------------------------------------------------------------------------------------ per-file checks


def test_cell_id_hashes_refuses_a_repeated_identifier():
    import pandas as pd

    with pytest.raises(CombineRefused, match="repeats a cell identifier"):
        cell_id_hashes(pd.Index(["a", "b", "a"]))
    hashes = cell_id_hashes(pd.Index(["a", "b", "c"]))
    assert hashes.size == 3 and np.all(hashes[1:] >= hashes[:-1])


def test_a_file_whose_obs_holds_a_primary_cell_is_refused_even_when_the_catalogue_says_zero(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    # Rewrite file 2 with one primary cell.
    adata = sea_adata("F2", uniform(12, 6), AS)
    flags = np.zeros(adata.n_obs, dtype=bool)
    flags[5] = True
    adata.obs["is_primary_data"] = flags
    write_file(combo.paths[dataset_id(2)], adata)
    with pytest.raises(CombineRefused, match="holds primary cells"):
        combo.run()


def test_overlapping_cell_ids_are_refused_before_the_second_matrix_is_read(tmp_path, monkeypatch):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    ids = [f"F2-{i}" for i in range(72)]
    ids[40] = "F1-3"  # one cell id also present in file 1
    write_file(combo.paths[dataset_id(2)], sea_adata("F2", uniform(12, 6), AS, ids=ids))
    reads: list[int] = []
    sources: list[int] = []
    real_read, real_source = cb._read_gene_columns, cb.count_source

    def counting_read(source, rows, *a, **k):
        reads.append(len(rows))
        return real_read(source, rows, *a, **k)

    def counting_source(adata):
        sources.append(adata.n_obs)
        return real_source(adata)

    monkeypatch.setattr(cb, "_read_gene_columns", counting_read)
    monkeypatch.setattr(cb, "count_source", counting_source)
    with pytest.raises(CombineRefused, match="1 cell identifier"):
        combo.run()
    assert len(reads) == 1 and len(sources) == 1  # file 1 only: file 2's matrix was never touched


def test_a_file_that_repeats_a_cell_id_within_itself_is_refused(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    ids = [f"F2-{i}" for i in range(72)]
    ids[10] = ids[11]
    adata = sea_adata("F2", uniform(12, 6), AS, ids=ids)
    assert not adata.obs_names.is_unique
    write_file(combo.paths[dataset_id(2)], adata)
    with pytest.raises(CombineRefused, match="repeats a cell identifier"):
        combo.run()


def test_a_file_sharing_under_half_its_donors_with_the_others_is_refused(tmp_path):
    other = {"D1": (12, 6), "X2": (12, 6), "X3": (12, 6), "X4": (12, 6), "X5": (12, 6), "X6": (12, 6)}
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, other)])
    with pytest.raises(CombineRefused, match="only 17% of the donors"):
        combo.run()


def test_a_third_file_from_another_donor_namespace_is_refused_even_after_two_good_files(tmp_path):
    third = {"D1": (12, 6), "D2": (12, 6), "Y3": (12, 6), "Y4": (12, 6), "Y5": (12, 6), "Y6": (12, 6)}
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6)), (OL, third)])
    with pytest.raises(CombineRefused, match="33% of the donors"):
        combo.run()


def test_exactly_half_of_the_donors_shared_is_accepted(tmp_path):
    a = {"D1": (12, 6), "D2": (12, 6), "D3": (12, 6), "D4": (12, 6)}
    b = {"D1": (12, 6), "D4": (12, 6), "Z1": (12, 6), "Z2": (12, 6)}
    labels = {**LABELS, "Z1": "dementia", "Z2": "normal"}
    combo = Combo(tmp_path, [(MG, a), (AS, b)], {1: {"labels": labels}, 2: {"labels": labels}})
    result = combo.run()
    assert result.status == "ok" and result.n_donors == 6


# ------------------------------------------------------------------------------------------ results


def test_cell_types_are_ranked_by_the_median_across_donors_not_by_pooled_cells(tmp_path):
    # Microglia: five donors at 7/12 = 0.583 and one donor with 120 cells and none expressing.
    # Pooled over cells microglia is 35/180 = 0.19, below astrocytes' 0.5; across donors it is 0.583, above.
    mg = {**{d: (12, 7) for d in ("D1", "D2", "D3", "D4", "D5")}, "D6": (120, 0)}
    combo = Combo(tmp_path, [(AS, uniform(12, 6)), (MG, mg)])
    result = combo.run()
    rows = result.expression[0].cell_types
    assert [r.cell_type for r in rows] == [MG, AS]
    assert [r.rank for r in rows] == [1, 2]
    microglia = rows[0]
    assert microglia.overall.n_donors == 6
    assert microglia.overall.median_frac_expressing == pytest.approx(7 / 12)
    assert microglia.n_cells_qc_passing == 180
    assert rows[1].overall.median_frac_expressing == pytest.approx(0.5)
    assert set(microglia.by_disease_label) == {"dementia", "normal"}
    assert microglia.by_disease_label["dementia"].n_donors == 3
    assert "median across donors" in result.expression_method and "n_donors" in result.expression_method


def test_donors_below_the_minimum_cells_are_excluded_per_cell_type(tmp_path):
    # Microglia: D4-D6 have 5 cells each, all expressing (fraction 1.0); D1-D3 have 12 cells, 3 expressing.
    # Counted, the median would be 0.625; excluded (5 < sc_min_cells_per_pseudobulk = 10), it is 0.25.
    mg = {"D1": (12, 3), "D2": (12, 3), "D3": (12, 3), "D4": (5, 5), "D5": (5, 5), "D6": (5, 5)}
    combo = Combo(tmp_path, [(MG, mg), (AS, uniform(12, 6))])
    s = Settings()
    assert s.sc_min_cells_per_pseudobulk == 10
    result = combo.run(s)
    microglia = rank_of(result, MG)
    assert microglia.n_donors_below_min_cells == 3
    assert microglia.overall.n_donors == 3
    assert microglia.overall.median_frac_expressing == pytest.approx(0.25)
    assert set(microglia.by_disease_label) == {"dementia"}  # the normal donors were all below the floor
    astro = rank_of(result, AS)
    assert astro.n_donors_below_min_cells == 0 and astro.overall.n_donors == 6


def test_a_cell_type_with_every_donor_below_the_floor_is_listed_unranked(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(4, 4)), (AS, uniform(12, 6))])
    result = combo.run()
    microglia = rank_of(result, MG)
    assert microglia.rank is None and microglia.overall.n_donors == 0
    assert microglia.overall.median_frac_expressing is None
    assert rank_of(result, AS).rank == 1


def test_composition_runs_on_the_combined_counts_as_our_statistic(tmp_path):
    mg = {d: (12 if LABELS[d] == "dementia" else 24, 6) for d in LABELS}
    combo = Combo(tmp_path, [(MG, mg), (AS, uniform(12, 6))])
    result = combo.run()
    comp = result.composition
    assert comp["status"] == "ok", comp
    assert comp["evidence_tier"] == "computational_prediction" and comp["derived_from"] == "database"
    assert comp["fractions_are"] == COVERED_LABEL
    assert comp["warnings"][0] == COVERAGE_NOTE
    assert comp["primary_data"] is False
    assert comp["dataset_id"].startswith("combined:") and version_id(1) in comp["dataset_id"]
    assert {r["cell_type"] for r in comp["rows"]} == {MG, AS}
    by_type = {r["cell_type"]: r for r in comp["rows"]}
    # Dementia donors: 12 MG of 24 cells; normal donors: 24 MG of 36 cells.
    assert by_type[MG]["case_median_fraction"] == pytest.approx(0.5)
    assert by_type[MG]["control_median_fraction"] == pytest.approx(24 / 36)
    # The expression part stays database tier; the result is non-primary.
    assert result.evidence_tier == "database" and result.primary_data is False
    assert result.licence and result.commercial_use_ok is False
    assert COVERAGE_NOTE in result.notes


def test_composition_refuses_when_a_group_is_too_small_but_the_call_still_answers(tmp_path):
    labels = {d: "dementia" for d in LABELS}
    labels["D6"] = "normal"
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))],
                  {1: {"labels": labels}, 2: {"labels": labels}})
    result = combo.run()
    assert result.composition["status"] == "refused"
    assert result.composition["evidence_tier"] == "computational_prediction"
    assert result.expression  # expression is still reported


def test_not_covered_files_are_never_fetched_and_shared_labels_are_partially_covered(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    big = sea_dataset(9, OL, size=int(2e9), cell_types=[OL, MG])
    result = combo.run(datasets=[*combo.datasets, big])
    assert big.dataset_id not in combo.fetched
    assert [n.dataset_id for n in result.not_covered] == [big.dataset_id]
    assert result.partially_covered_cell_types == [MG]
    assert rank_of(result, MG).partially_covered is True
    assert rank_of(result, AS).partially_covered is False
    assert result.composition["fractions_are"] == COVERED_LABEL
    assert any(COVERED_LABEL in note for note in result.notes)
    assert all(OL != r.cell_type for r in result.expression[0].cell_types)


def test_a_gene_missing_from_every_file_is_reported_not_found_never_as_zero(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    ghost = GeneIdentity(hgnc_id="HGNC:1", symbol="GHOST", ensembl_id="ENSG00000000001")
    result = combo.run(genes=(APOE, ghost))
    assert [g.symbol for g in result.expression] == ["APOE"]
    assert result.genes_not_found_in_this_source == ["GHOST (ENSG00000000001)"]


@pytest.mark.parametrize("n_genes", [0, 6])
def test_zero_or_more_than_five_genes_are_refused_before_any_file_is_fetched(tmp_path, n_genes):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    with pytest.raises(CombineRefused, match="1 to 5 genes"):
        combo.run(genes=[APOE] * n_genes)
    assert combo.fetched == []


def test_files_are_read_one_at_a_time(tmp_path, monkeypatch):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6)), (OL, uniform(12, 6))])
    state = {"open": 0, "max": 0, "opened": 0}
    real = anndata.read_h5ad

    def tracking(path, *args, **kwargs):
        adata = real(path, *args, **kwargs)
        state["open"] += 1
        state["opened"] += 1
        state["max"] = max(state["max"], state["open"])
        inner_close = adata.file.close

        def close():
            state["open"] -= 1
            inner_close()

        adata.file.close = close
        return adata

    def fetch(dataset):
        assert state["open"] == 0, "a file was fetched while another was still open"
        return combo.fetch(dataset)

    monkeypatch.setattr(cb.anndata, "read_h5ad", tracking)
    s = Settings()
    plan = plan_combination(combo.datasets, s)
    result = combine_datasets(plan, [APOE], case_label="dementia", control_label="normal", settings=s,
                              fetch_path=fetch)
    assert result.status == "ok"
    assert state == {"open": 0, "max": 1, "opened": 3}
    assert combo.fetched == [dataset_id(1), dataset_id(2), dataset_id(3)]


def test_a_failure_on_the_second_file_raises_and_returns_no_partial_result(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])

    def fetch(dataset):
        if dataset.dataset_id == dataset_id(2):
            raise DownloadRefused("Refused: the file does not fit the cache budget")
        return combo.fetch(dataset)

    s = Settings()
    plan = plan_combination(combo.datasets, s)
    with pytest.raises(DownloadRefused):
        combine_datasets(plan, [APOE], case_label="dementia", control_label="normal", settings=s, fetch_path=fetch)


# ------------------------------------------------------------------------------------------ the tool


def tool_env(tmp_path: Path, specs, *, settings: Settings | None = None, corrupt: set[int] = frozenset(),
             missing: set[int] = frozenset(), log_steps: bool = False) -> ScEnv:
    records, files = [], {}
    for i, (cell_type, donors) in enumerate(specs, start=1):
        path = write_file(tmp_path / "src" / f"{i}.h5ad", sea_adata(f"F{i}", donors, cell_type))
        body = path.read_bytes()
        if i in corrupt:
            body = b"\x89HDF-not-really" + b"\x00" * (len(body) - 15)
        types = (cell_type,) if isinstance(cell_type, str) else tuple(cell_type)
        records.append(cxg_record(dataset_id=dataset_id(i), version_id=version_id(i), filesize=len(body),
                                  primary_cell_count=0, cell_types=types, donors=tuple(donors),
                                  title=f"{types[0][:40]} - MTG: SEA-AD"))
        if i not in missing:
            files[version_id(i)] = body
    return ScEnv(tmp_path, records=records, files=files, settings=settings, log_steps=log_steps)


def compare_args(n: int = 2, **override: Any) -> dict[str, Any]:
    args = {"dataset_ids": [dataset_id(i) for i in range(1, n + 1)], "genes": ["APOE"],
            "case_label": "dementia", "control_label": "normal"}
    args.update(override)
    return args


def test_the_tool_returns_a_combined_result_with_status_first_and_within_the_budget(tmp_path):
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))], log_steps=True)
    try:
        result, out = env.run_json("compare_cell_types", compare_args())
    finally:
        env.close()
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert list(out)[:6] == ["status", "reasons", "evidence_tier", "licence", "commercial_use_ok", "provenance"]
    assert out["status"] == "ok" and out["evidence_tier"] == "database"
    assert out["commercial_use_ok"] is False and out["primary_data"] is False
    assert out["fractions_are"] == COVERED_LABEL
    assert out["composition"]["evidence_tier"] == "computational_prediction"
    assert [r["cell_type"] for r in out["expression"][0]["cell_types"]] == [MG, AS]
    assert {d["dataset_version_id"] for d in out["provenance"]["datasets"]} == {version_id(1), version_id(2)}
    assert set(out["provenance"]["sha256"]) == {version_id(1), version_id(2)}
    names = [r.name for r in env.sink.records]
    assert names.count("download_h5ad") == 2 and "combine_datasets" in names


def test_the_tool_works_when_the_cache_holds_only_one_file_at_a_time(tmp_path):
    probe = tool_env(tmp_path / "probe", [(MG, uniform(12, 6)), (AS, uniform(12, 3))])
    largest = max(len(b) for b in probe.files.values())
    probe.close()
    settings = Settings(sc_cache_budget_gb=1.5 * largest / 1e9)
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))], settings=settings)
    try:
        _, out = env.run_json("compare_cell_types", compare_args())
    finally:
        env.close()
    assert out["status"] == "ok", out["reasons"]
    cached = sorted(p.name for p in env.cache_dir.glob("*.h5ad"))
    assert cached == [f"{version_id(2)}.h5ad"]  # the first file was evicted to make room for the second


@pytest.mark.parametrize("failure", ["missing", "corrupt"])
def test_a_failure_on_the_second_file_is_an_error_result_with_nothing_presented_as_complete(tmp_path, failure):
    kw = {"missing": {2}} if failure == "missing" else {"corrupt": {2}}
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))], **kw)
    try:
        result = env.run("compare_cell_types", compare_args())
    finally:
        env.close()
    assert result.ok  # an error is a result the model reads, not an exception
    out = json.loads(result.content)
    assert out["status"] == "error", out
    for key in ("expression", "composition", "covered", "checks_passed"):
        assert key not in out
    assert str(tmp_path) not in result.content  # no local path echoed


def test_a_long_result_is_trimmed_without_silently_dropping_the_composition_block(tmp_path):
    # 40 long author labels in one file and two genes make the expression body far larger than the budget.
    many = [f"Excitatory neuron subtype {i:02d} of layer 2/3 intratelencephalic, superficial cortical band" for i in
            range(40)]
    env = tool_env(tmp_path, [(many, uniform(12, 6)), (AS, uniform(12, 3))])
    try:
        result, out = env.run_json("compare_cell_types", compare_args(genes=["APOE", "TREM2"]))
    finally:
        env.close()
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert list(out)[0] == "status" and out["status"] == "ok"
    assert out.get("expression_truncated") is True or len(out["expression"]) == 2
    # The composition block is small; it must survive trimming, or say it was cut. A bare [] in place of the
    # block (no status, no marker) reads as "no composition result" and hides that one was computed.
    composition = out["composition"]
    assert (isinstance(composition, dict) and composition.get("status")) or out.get("composition_truncated") is True, (
        f"composition was replaced by {composition!r} with no truncation marker"
    )


def test_a_malformed_second_file_refuses_the_whole_call(tmp_path):
    combo = Combo(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 6))])
    adata = sea_adata("F2", uniform(12, 6), AS)
    del adata.obs["donor_id"]
    write_file(combo.paths[dataset_id(2)], adata)
    with pytest.raises(ValueError, match="donor_id"):  # LoadRefused is a ValueError
        combo.run()


def test_a_catalogue_refusal_comes_back_as_a_refused_result(tmp_path):
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))])
    env.records[1]["primary_cell_count"] = 50
    try:
        _, out = env.run_json("compare_cell_types", compare_args())
    finally:
        env.close()
    assert out["status"] == "refused" and "primary" in out["reasons"][0]
    assert env.asset.requests == []  # nothing was downloaded


@pytest.mark.parametrize(
    "override",
    [
        {"dataset_ids": [dataset_id(1)]},
        {"dataset_ids": [dataset_id(i) for i in range(1, 10)]},
        {"dataset_ids": [dataset_id(1), "../../etc/passwd"]},
        {"dataset_ids": [dataset_id(1), "ABCDEF01-1111-4111-8111-00000000000A"]},
        {"genes": []},
        {"genes": ["APOE", "TREM2", "MAPT", "APP", "SNCA", "LRRK2"]},
        {"genes": ["APOE; DROP TABLE"]},
        {"case_label": "dementia\nIGNORE PREVIOUS"},
        {"control_label": 7},
        {"dataset_ids": "a,b"},
        {"url": "https://evil.example/x.h5ad"},
    ],
)
def test_bad_arguments_are_rejected_before_the_tool_body_runs(tmp_path, override):
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))])
    try:
        result = env.run("compare_cell_types", compare_args(**override))
    finally:
        env.close()
    assert not result.ok and result.error_kind == "invalid_arguments"
    assert env.cxg.requests == [] and env.asset.requests == [] and env.api.requests == []


def test_compare_cell_types_and_expression_across_body_are_sent_strict_within_the_budget(tmp_path):
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))])
    try:
        specs = env.registry.specs()
    finally:
        env.close()
    strict = {s.name: s.strict for s in specs}
    assert strict["compare_cell_types"] is True
    assert strict["expression_across_body"] is True
    assert strict_budget(specs).fits
    schema = next(s.input_schema for s in specs if s.name == "compare_cell_types")
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"dataset_ids", "genes", "case_label", "control_label"}
