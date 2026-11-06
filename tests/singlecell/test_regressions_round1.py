"""Regression tests for the round 1 review fixes in `bioagents.singlecell` (contract 15.5, 15.10).

Covered: alias matching among loaded genes (stable names first, an alias only when it names exactly one
gene); every expected failure path returns a parseable `status: "error"` result with tier, licence,
commercial_use_ok and provenance, and never echoes a cache path; the step-logger factory is called once per run
under concurrency; mitochondrial symbols are taken from `var` by gene id when `raw.var` has none and lists genes
in another order; the H5AD cache re-checks contents by SHA-256 when the mtime changes, and never deletes or
overwrites a file that is not its own.

All hosts go through httpx.MockTransport; H5AD files are tiny synthetic files in tmp_path. No network, no LLM.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import anndata
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bioagents.config import Settings
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell import download as download_module
from bioagents.singlecell import tools as sc_tools
from bioagents.singlecell.download import MANIFEST_NAME, DownloadRefused, download_h5ad, read_manifest
from bioagents.singlecell.load import load_slice
from bioagents.singlecell.tools import SingleCellSupport, _pick_loaded_gene
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from tests.singlecell.conftest import FakeTime, Stamp
from tests.singlecell.harness import ScEnv
from tests.singlecell.helpers import (
    API_HOST,
    APOE_ENSEMBL,
    DATASET_ID,
    MT_CO1_ENSEMBL,
    OTHER_VERSION_ID,
    TREM2_ENSEMBL,
    VERSION_ID,
    cxg_record,
    donors_of,
    gtex_sn_payload,
    json_response,
    make_dataset,
    write_h5ad,
)

INDEX_KEY = f"{API_HOST}/curation/v1/datasets"
GTEX_REF = "gtexportal.org/api/v2/reference/gene"
GTEX_SN = "gtexportal.org/api/v2/expression/singleNucleusGeneExpression"

# --------------------------------------------------------------------------- shared builders


def make_file(tmp_path: Path, **kwargs: Any) -> bytes:
    kwargs.setdefault("donors", donors_of({"D1": 12, "D2": 12, "D3": 12}))
    kwargs.setdefault("cell_types", ["astrocyte", "microglial cell"] * 18)
    return write_h5ad(tmp_path / "src" / "file.h5ad", **kwargs).read_bytes()


@pytest.fixture
def env_factory(tmp_path):
    envs: list[ScEnv] = []

    def make(**kwargs: Any) -> ScEnv:
        env = ScEnv(tmp_path, **kwargs)
        envs.append(env)
        return env

    yield make
    for env in envs:
        env.close()


def unavailable(request: httpx.Request) -> httpx.Response:
    return json_response({"error": "unavailable"}, 500)


# --------------------------------------------------------------------------- alias matching

# APOE and TREM2 both carry the alias SHARED; TREM2 also carries "APOE" (APOE's approved symbol) and the unique
# alias TREMX. All synthetic.
ALIAS_GENES: dict[str, tuple[str, str, list[str]]] = {
    "APOE": ("HGNC:613", APOE_ENSEMBL, ["SHARED"]),
    "TREM2": ("HGNC:17761", TREM2_ENSEMBL, ["SHARED", "APOE", "TREMX"]),
}


def alias_hgnc(request: httpx.Request) -> httpx.Response:
    parts = [unquote(p) for p in request.url.path.strip("/").split("/")]
    docs: list[dict[str, Any]] = []
    if len(parts) == 3 and parts[0] == "fetch":
        field, value = parts[1], parts[2]
        for symbol, (hgnc_id, ensembl, aliases) in ALIAS_GENES.items():
            if (field, value) in {("symbol", symbol), ("hgnc_id", hgnc_id), ("ensembl_gene_id", ensembl)}:
                docs.append({"hgnc_id": hgnc_id, "symbol": symbol, "ensembl_gene_id": ensembl,
                             "prev_symbol": [], "alias_symbol": list(aliases)})
    return json_response({"responseHeader": {"status": 0}, "response": {"numFound": len(docs), "docs": docs}})


@pytest.fixture
def alias_env(tmp_path, env_factory) -> tuple[ScEnv, str]:
    body = make_file(tmp_path)
    env = env_factory(records=[cxg_record(filesize=len(body))], files={VERSION_ID: body})
    env.api.routes["rest.genenames.org"] = alias_hgnc
    _, out = env.run_json("load_sc_dataset", {"dataset_id": DATASET_ID, "genes": ["APOE", "TREM2"]})
    assert out["status"] == "ok", out["reasons"]
    assert {g["symbol"] for g in out["genes"]} == {"APOE", "TREM2"}
    return env, out["handle_id"]


def test_alias_shared_by_two_loaded_genes_is_refused_naming_both(alias_env):
    env, handle = alias_env
    _, out = env.run_json("gene_by_celltype", {"handle_id": handle, "gene": "SHARED"})
    assert out["status"] == "refused"
    reason = out["reasons"][0]
    assert "APOE (HGNC:613)" in reason and "TREM2 (HGNC:17761)" in reason
    assert "cell_types" not in out


def test_approved_symbol_beats_another_genes_alias(alias_env):
    env, handle = alias_env
    _, by_symbol = env.run_json("gene_by_celltype", {"handle_id": handle, "gene": "APOE"})
    _, by_id = env.run_json("gene_by_celltype", {"handle_id": handle, "gene": APOE_ENSEMBL})
    assert by_symbol["status"] == "ok"
    assert by_symbol["gene"]["ensembl_id"] == APOE_ENSEMBL
    assert by_symbol["cell_types"] == by_id["cell_types"]


@pytest.mark.parametrize("term", ["TREMX", "tremx"])
def test_unique_alias_resolves_to_its_gene(alias_env, term):
    env, handle = alias_env
    _, out = env.run_json("gene_by_celltype", {"handle_id": handle, "gene": term})
    assert out["status"] == "ok"
    assert out["gene"]["ensembl_id"] == TREM2_ENSEMBL


def test_pick_loaded_gene_rules_directly():
    a = GeneIdentity(hgnc_id="HGNC:1", symbol="AAA", ensembl_id="ENSG00000000001", aliases=["SHARED", "BBB"])
    b = GeneIdentity(hgnc_id="HGNC:2", symbol="BBB", ensembl_id="ENSG00000000002", aliases=["SHARED", "ONLYB"])
    assert _pick_loaded_gene("SHARED", [a, b]) == (None, [a, b])
    assert _pick_loaded_gene("BBB", [a, b]) == (b, [])
    assert _pick_loaded_gene("ONLYB", [a, b]) == (b, [])
    assert _pick_loaded_gene("ENSG00000000001.7", [a, b]) == (a, [])
    assert _pick_loaded_gene("NOPE", [a, b]) == (None, [])


# --------------------------------------------------------------------------- errors are results


def assert_error(env: ScEnv, result: Any) -> dict[str, Any]:
    assert result.ok, result.content
    out = json.loads(result.content)  # parseable: complete JSON, not a truncated string
    assert list(out)[:6] == ["status", "reasons", "evidence_tier", "licence", "commercial_use_ok", "provenance"]
    assert out["status"] == "error", out
    assert out["reasons"] and all(isinstance(r, str) for r in out["reasons"])
    assert out["evidence_tier"] in ("database", "computational_prediction")
    assert isinstance(out["licence"], str) and out["licence"]
    assert isinstance(out["commercial_use_ok"], bool)
    assert out["provenance"]["tool_version"] == sc_tools.TOOL_VERSION
    assert out["provenance"]["timestamp"]
    assert str(env.cache_dir) not in result.content
    assert str(env.tmp_path) not in result.content
    assert "sc-cache" not in result.content
    return out


LOAD_ARGS = {"dataset_id": DATASET_ID, "genes": ["APOE"]}
FIND_ARGS = {"tissue": "any", "disease": "any", "cell_type": "any", "max_results": 10}
GTEX_OK = {
    GTEX_REF: lambda r: json_response({"data": [{"gencodeId": f"{APOE_ENSEMBL}.9", "geneSymbol": "APOE"}]}),
    GTEX_SN: lambda r: json_response(gtex_sn_payload([("Lung", "Macrophage", 30, 70)])),
}


@pytest.mark.parametrize("tool, args", [("find_sc_datasets", FIND_ARGS), ("load_sc_dataset", LOAD_ARGS)])
@pytest.mark.parametrize(
    "index_answer",
    [unavailable, lambda r: json_response({"datasets": []})],
    ids=["index_500", "index_not_a_list"],
)
def test_dataset_index_failures_are_error_results(tmp_path, env_factory, tool, args, index_answer):
    env = env_factory(records=[cxg_record()])
    env.cxg.routes[INDEX_KEY] = index_answer
    out = assert_error(env, env.run(tool, args))
    assert env.asset.requests == []
    assert not out.get("handle_id")


def test_hgnc_500_in_load_is_an_error_result(tmp_path, env_factory):
    body = make_file(tmp_path)
    env = env_factory(records=[cxg_record(filesize=len(body))], files={VERSION_ID: body})
    env.api.routes["rest.genenames.org"] = unavailable
    assert_error(env, env.run("load_sc_dataset", LOAD_ARGS))
    assert env.asset.requests == []


def test_hgnc_500_in_gtex_single_nucleus_is_an_error_result(tmp_path, env_factory):
    env = env_factory(records=[cxg_record()], gtex_routes=GTEX_OK)
    env.api.routes["rest.genenames.org"] = unavailable
    out = assert_error(env, env.run("gtex_single_nucleus", {"gene": "APOE"}))
    assert out["n_donors"] is None


@pytest.mark.parametrize("failing", [GTEX_REF, GTEX_SN], ids=["reference_gene_500", "single_nucleus_500"])
def test_gtex_500_is_an_error_result(tmp_path, env_factory, failing):
    routes = dict(GTEX_OK)
    routes[failing] = unavailable
    env = env_factory(records=[cxg_record()], gtex_routes=routes)
    out = assert_error(env, env.run("gtex_single_nucleus", {"gene": "APOE"}))
    assert "cell_types" not in out or out["cell_types"] == []


def test_corrupt_h5ad_bytes_are_an_error_result(tmp_path, env_factory):
    body = b"\x89HDF\r\n\x1a\n" + b"this is not an HDF5 file " * 40
    env = env_factory(records=[cxg_record(filesize=len(body))], files={VERSION_ID: body})
    out = assert_error(env, env.run("load_sc_dataset", LOAD_ARGS))
    assert "handle_id" not in out


def test_file_deleted_between_download_and_load_is_an_error_result(tmp_path, env_factory, monkeypatch):
    body = make_file(tmp_path)
    env = env_factory(records=[cxg_record(filesize=len(body))], files={VERSION_ID: body})

    def vanished(path: Path, **kwargs: Any) -> Any:
        raise FileNotFoundError(2, "No such file or directory", str(path))

    monkeypatch.setattr(sc_tools, "load_slice", vanished)
    out = assert_error(env, env.run("load_sc_dataset", LOAD_ARGS))
    assert "handle_id" not in out
    assert len(env.asset.requests) == 1


# --------------------------------------------------------------------------- one step logger per run


def test_many_threads_build_one_step_logger_per_run(tmp_path):
    calls: list[str] = []
    lock = threading.Lock()

    def factory(run_id: str) -> StepLogger:
        with lock:
            calls.append(run_id)
        time.sleep(0.05)
        return StepLogger(run_id, [MemorySink()])

    support = SingleCellSupport(None, None, tmp_path, Settings(), logger_factory=factory)  # type: ignore[arg-type]
    n = 16
    barrier = threading.Barrier(n)
    got: list[Any] = [None] * n

    def worker(i: int) -> None:
        barrier.wait()
        got[i] = support.step_logger(ToolContext(run_id="one-run"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert calls == ["one-run"]
    assert got[0] is not None and all(g is got[0] for g in got)


# --------------------------------------------------------------------------- mito fraction with reordered raw.var


def test_mito_percentage_correct_when_raw_var_is_reordered_and_has_no_symbols(tmp_path):
    gene_a, gene_b = "ENSG00000100001", "ENSG00000100002"
    n = 6
    obs = pd.DataFrame(
        {
            "donor_id": pd.Categorical(["D1", "D2", "D3"] * 2),
            "cell_type": pd.Categorical(["astrocyte"] * n),
            "disease": pd.Categorical(["normal"] * n),
            "is_primary_data": np.ones(n, dtype=bool),
        },
        index=[f"cell{i}" for i in range(n)],
    )
    var = pd.DataFrame({"feature_name": ["GENEA", "MT-CO1", "GENEB"]}, index=[gene_a, MT_CO1_ENSEMBL, gene_b])
    raw_var = pd.DataFrame(index=[gene_b, gene_a, MT_CO1_ENSEMBL])  # another order, no feature_name
    # raw counts in raw.var order: GENEB 5, GENEA 3, MT-CO1 2 -> total 10, mito 20 %. Matching symbols by
    # position instead of by id would call GENEA (3) mitochondrial and give 30 %.
    raw_counts = np.tile(np.array([5, 3, 2], dtype=np.float32), (n, 1))
    adata = anndata.AnnData(X=sp.csr_matrix(np.ones((n, 3), dtype=np.float32)), obs=obs, var=var)
    adata.raw = anndata.AnnData(X=sp.csr_matrix(raw_counts), obs=obs, var=raw_var)
    path = tmp_path / "reordered.h5ad"
    adata.write_h5ad(path)

    sliced = load_slice(path, genes=[gene_a], cell_types=None, max_cells=100, seed=0)
    assert sliced.uns["singlecell"]["counts_source"] == "raw.X"
    assert sliced.uns["singlecell"]["n_mito_genes"] == 1
    np.testing.assert_allclose(sliced.obs["pct_counts_mt"].to_numpy(dtype=float), 20.0)
    np.testing.assert_allclose(sliced.obs["total_counts"].to_numpy(dtype=float), 10.0)
    np.testing.assert_array_equal(np.asarray(sliced.layers["counts"].todense()).ravel(), [3] * n)


# --------------------------------------------------------------------------- H5AD cache re-checks


class Asset:
    """The asset host: serves bodies in order (the last one repeats) and records every request."""

    def __init__(self, *bodies: bytes) -> None:
        self.bodies = list(bodies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = self.bodies.pop(0) if len(self.bodies) > 1 else self.bodies[0]
        return httpx.Response(200, content=body)


def fetch(dataset: Any, cache_dir: Path, asset: Asset, *, settings: Settings | None = None) -> Path:
    fake = FakeTime()
    return download_h5ad(
        dataset, cache_dir, settings=settings or Settings(), transport=httpx.MockTransport(asset),
        retry=RetryPolicy(max_attempts=2), sleep=fake.sleep, clock=fake.clock, rng=lambda: 0.5, now=Stamp(),
    )


def bump_mtime(path: Path, seconds: int = 5) -> int:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))
    return path.stat().st_mtime_ns


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


BODY_1 = b"A" * 1000
BODY_2 = b"B" * 1000


def test_same_size_content_change_with_new_mtime_triggers_redownload(tmp_path):
    cache_dir = tmp_path / "cache"
    dataset = make_dataset(h5ad_bytes=len(BODY_1))
    asset = Asset(BODY_1, BODY_2)
    path = fetch(dataset, cache_dir, asset)
    assert read_manifest(cache_dir)[path.name]["sha256"] == sha(BODY_1)

    path.write_bytes(b"C" * 1000)  # same size, different contents
    bump_mtime(path)

    again = fetch(dataset, cache_dir, asset)
    assert len(asset.requests) == 2
    assert again.read_bytes() == BODY_2
    entry = read_manifest(cache_dir)[again.name]
    assert entry["sha256"] == sha(BODY_2)
    assert entry["mtime_ns"] == again.stat().st_mtime_ns


def test_new_mtime_with_unchanged_contents_is_not_redownloaded(tmp_path):
    cache_dir = tmp_path / "cache"
    dataset = make_dataset(h5ad_bytes=len(BODY_1))
    asset = Asset(BODY_1)
    path = fetch(dataset, cache_dir, asset)
    new_mtime = bump_mtime(path)

    again = fetch(dataset, cache_dir, asset)
    assert len(asset.requests) == 1
    assert again.read_bytes() == BODY_1
    entry = read_manifest(cache_dir)[again.name]
    assert entry["sha256"] == sha(BODY_1)
    assert entry["mtime_ns"] == new_mtime


def test_manifest_without_mtime_is_verified_once(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    dataset = make_dataset(h5ad_bytes=len(BODY_1))
    asset = Asset(BODY_1)
    path = fetch(dataset, cache_dir, asset)
    manifest_path = cache_dir / MANIFEST_NAME
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    del raw["files"][path.name]["mtime_ns"]
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    hashed: list[Path] = []
    real = download_module._file_sha256

    def counting(p: Path) -> str:
        hashed.append(p)
        return real(p)

    monkeypatch.setattr(download_module, "_file_sha256", counting)
    fetch(dataset, cache_dir, asset)
    fetch(dataset, cache_dir, asset)
    assert len(hashed) == 1
    assert len(asset.requests) == 1
    assert read_manifest(cache_dir)[path.name]["mtime_ns"] == path.stat().st_mtime_ns


def test_size_change_is_refused_and_the_file_left_untouched(tmp_path):
    cache_dir = tmp_path / "cache"
    dataset = make_dataset(h5ad_bytes=len(BODY_1))
    asset = Asset(BODY_1)
    path = fetch(dataset, cache_dir, asset)
    changed = BODY_1 + b"extra"
    path.write_bytes(changed)

    with pytest.raises(DownloadRefused):
        fetch(dataset, cache_dir, asset)
    assert path.read_bytes() == changed
    assert len(asset.requests) == 1


def test_eviction_never_deletes_a_file_missing_from_the_manifest(tmp_path):
    cache_dir = tmp_path / "cache"
    settings = Settings(sc_cache_budget_gb=2500 / 1e9)  # 2,500 bytes
    first = make_dataset(h5ad_bytes=1000)
    path_first = fetch(first, cache_dir, Asset(BODY_1), settings=settings)
    foreign = cache_dir / "someone-elses-file.h5ad"  # counted against the budget, never ours
    foreign.write_bytes(b"F" * 1000)

    second = make_dataset(dataset_id="22222222-3333-4444-8555-666666666666", version_id=OTHER_VERSION_ID,
                          h5ad_bytes=1000)
    path_second = fetch(second, cache_dir, Asset(BODY_2), settings=settings)

    assert foreign.read_bytes() == b"F" * 1000  # untouched
    assert not path_first.exists()  # our own least-recently-used file made the room
    assert path_second.read_bytes() == BODY_2
    assert set(read_manifest(cache_dir)) == {path_second.name}


def test_budget_full_of_foreign_files_refuses_instead_of_deleting(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    foreign = cache_dir / f"{OTHER_VERSION_ID}.h5ad"  # a valid cache name, but not in our manifest
    foreign.write_bytes(b"F" * 2000)
    settings = Settings(sc_cache_budget_gb=2500 / 1e9)
    asset = Asset(BODY_1)

    with pytest.raises(DownloadRefused):
        fetch(make_dataset(h5ad_bytes=1000), cache_dir, asset, settings=settings)
    assert foreign.read_bytes() == b"F" * 2000
    assert asset.requests == []


def test_same_name_file_not_in_manifest_with_other_size_is_refused_untouched(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    squatter = cache_dir / f"{VERSION_ID}.h5ad"
    squatter.write_bytes(b"S" * 700)
    asset = Asset(BODY_1)

    with pytest.raises(DownloadRefused):
        fetch(make_dataset(h5ad_bytes=1000), cache_dir, asset)
    assert squatter.read_bytes() == b"S" * 700
    assert asset.requests == []
