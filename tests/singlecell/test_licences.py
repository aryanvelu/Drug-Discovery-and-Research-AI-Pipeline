"""Licence gate (contract 15.5 "Licence gate", 15.8 "an unknown-licence dataset loaded").

Attacks: a collection that is not on the owner's allow-list must be refused by every download/load path
BEFORE any request for the asset and BEFORE the cache directory is written; the licence cannot be smuggled
in through the API record or a hand-built ScDataset; SEA-AD always carries commercial_use_ok=False and its
licence text.
"""
from __future__ import annotations

import hashlib

import httpx
import pytest

from bioagents.singlecell import (
    APPROVED_COLLECTIONS,
    UNKNOWN_LICENCE,
    LicenceRefused,
    download_h5ad,
    is_approved,
    licence_for,
    require_approved,
)
from bioagents.singlecell.catalogue import dataset_from_record
from bioagents.singlecell.download import cached_file_name
from bioagents.singlecell.licences import SEA_AD_COLLECTION_ID
from tests.genomics.helpers import Router
from tests.singlecell.harness import ScEnv
from tests.singlecell.helpers import (
    ASSET_HOST,
    UNLISTED_COLLECTION_ID,
    VERSION_ID,
    cxg_record,
    donors_of,
    make_dataset,
    write_h5ad,
)

SEA_AD_LICENCE = "Allen Institute terms, noncommercial"


# --------------------------------------------------------------------------- the allow-list itself


def test_sea_ad_is_listed_noncommercial_with_its_licence_text():
    entry = APPROVED_COLLECTIONS[SEA_AD_COLLECTION_ID]
    assert SEA_AD_COLLECTION_ID == "1ca90a2d-2943-483d-b678-b809bf464c30"
    assert entry.licence == SEA_AD_LICENCE
    assert entry.commercial_use_ok is False
    assert licence_for(SEA_AD_COLLECTION_ID) == (SEA_AD_LICENCE, False)


def test_no_listed_collection_claims_commercial_use_without_saying_so():
    # Owner's decision: research-only for now. If an entry ever allows commercial use, this must be deliberate.
    for entry in APPROVED_COLLECTIONS.values():
        assert entry.licence and entry.terms_url.startswith("https://")
        assert entry.commercial_use_ok is False


@pytest.mark.parametrize(
    "collection_id",
    [UNLISTED_COLLECTION_ID, "", None, SEA_AD_COLLECTION_ID.upper(), f" {SEA_AD_COLLECTION_ID}",
     f"{SEA_AD_COLLECTION_ID}\n", SEA_AD_COLLECTION_ID[:-1]],
)
def test_anything_but_an_exact_listed_id_is_unknown_and_refused(collection_id):
    assert licence_for(collection_id) == (UNKNOWN_LICENCE, False)
    assert is_approved(collection_id) is False
    with pytest.raises(LicenceRefused) as info:
        require_approved(collection_id)
    assert "unknown" in str(info.value)


def test_licence_refused_is_a_permission_error():
    assert issubclass(LicenceRefused, PermissionError)


# --------------------------------------------------------------------------- catalogue: licence comes from us


def test_api_record_cannot_smuggle_in_a_licence():
    record = cxg_record(
        collection_id=UNLISTED_COLLECTION_ID,
        extra={"licence": "CC0", "license": "CC-BY-4.0", "commercial_use_ok": True},
    )
    dataset = dataset_from_record(record)
    assert dataset is not None
    assert dataset.licence == UNKNOWN_LICENCE
    assert dataset.commercial_use_ok is False


def test_sea_ad_record_carries_the_allow_list_licence():
    dataset = dataset_from_record(cxg_record(extra={"licence": "CC0", "commercial_use_ok": True}))
    assert dataset is not None
    assert (dataset.licence, dataset.commercial_use_ok) == (SEA_AD_LICENCE, False)


# --------------------------------------------------------------------------- download path


def test_download_refuses_unlisted_collection_before_any_request_or_disk_write(tmp_path, settings):
    router = Router(default=httpx.Response(200, content=b"x" * 1000))
    cache_dir = tmp_path / "sc-cache"
    with pytest.raises(LicenceRefused):
        download_h5ad(make_dataset(collection_id=UNLISTED_COLLECTION_ID), cache_dir, settings=settings,
                      transport=httpx.MockTransport(router))
    assert router.requests == []
    assert not cache_dir.exists()


def test_download_licence_check_comes_before_every_other_check(tmp_path, settings):
    # Bad URL AND oversize AND unlisted: the licence is the reason given, and nothing is touched.
    dataset = make_dataset(collection_id=UNLISTED_COLLECTION_ID, url="http://evil.example/x.h5ad",
                           h5ad_bytes=50_000_000_000)
    router = Router(default=httpx.Response(200))
    with pytest.raises(LicenceRefused):
        download_h5ad(dataset, tmp_path / "c", settings=settings, transport=httpx.MockTransport(router))
    assert router.requests == []
    assert not (tmp_path / "c").exists()


def test_download_ignores_a_spoofed_licence_on_the_dataset_object(tmp_path, settings):
    # The gate is keyed on collection_id, never on the dataset's own licence field.
    dataset = make_dataset(collection_id=UNLISTED_COLLECTION_ID, licence="CC0 public domain", commercial_use_ok=True)
    router = Router(default=httpx.Response(200, content=b"x" * 1000))
    with pytest.raises(LicenceRefused):
        download_h5ad(dataset, tmp_path / "c", settings=settings, transport=httpx.MockTransport(router))
    assert router.requests == []


def test_download_refuses_unlisted_even_when_the_file_is_already_cached(tmp_path, settings):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    cached = cache_dir / cached_file_name(VERSION_ID)
    cached.write_bytes(b"y" * 1000)
    with pytest.raises(LicenceRefused):
        download_h5ad(make_dataset(collection_id=UNLISTED_COLLECTION_ID), cache_dir, settings=settings,
                      transport=httpx.MockTransport(Router()))
    assert cached.read_bytes() == b"y" * 1000


# --------------------------------------------------------------------------- tool path


@pytest.fixture
def h5ad_bytes(tmp_path) -> bytes:
    path = write_h5ad(tmp_path / "src" / "file.h5ad", donors=donors_of({"D1": 10, "D2": 10, "D3": 10}))
    return path.read_bytes()


def test_load_tool_refuses_unlisted_collection_before_asset_request(tmp_path, h5ad_bytes):
    record = cxg_record(collection_id=UNLISTED_COLLECTION_ID, filesize=len(h5ad_bytes),
                        extra={"licence": "CC-BY-4.0"})
    env = ScEnv(tmp_path, records=[record], files={VERSION_ID: h5ad_bytes})
    try:
        _, out = env.run_json("load_sc_dataset", {"dataset_id": record["dataset_id"], "genes": ["APOE"]})
    finally:
        env.close()
    assert out["status"] == "refused"
    assert out["licence"] == UNKNOWN_LICENCE
    assert out["commercial_use_ok"] is False
    assert any("unknown" in reason for reason in out["reasons"])
    assert env.asset.requests == []
    assert not env.cache_dir.exists()
    assert "handle_id" not in out


def test_load_tool_refuses_unlisted_even_with_the_file_already_in_the_cache(tmp_path, h5ad_bytes):
    record = cxg_record(collection_id=UNLISTED_COLLECTION_ID, filesize=len(h5ad_bytes))
    env = ScEnv(tmp_path, records=[record], files={VERSION_ID: h5ad_bytes})
    env.cache_dir.mkdir()
    planted = env.cache_dir / cached_file_name(VERSION_ID)
    planted.write_bytes(h5ad_bytes)
    try:
        _, out = env.run_json("load_sc_dataset", {"dataset_id": record["dataset_id"], "genes": ["APOE"]})
    finally:
        env.close()
    assert out["status"] == "refused"
    assert env.asset.requests == []
    assert hashlib.sha256(planted.read_bytes()).digest() == hashlib.sha256(h5ad_bytes).digest()


def test_load_tool_sea_ad_result_carries_licence_and_noncommercial_flag(tmp_path, h5ad_bytes):
    record = cxg_record(filesize=len(h5ad_bytes))
    env = ScEnv(tmp_path, records=[record], files={VERSION_ID: h5ad_bytes})
    try:
        _, out = env.run_json("load_sc_dataset", {"dataset_id": record["dataset_id"], "genes": ["APOE"]})
        assert out["status"] == "ok", out["reasons"]
        handle = out["handle_id"]
        _, qc = env.run_json("sc_qc_report", {"handle_id": handle})
        _, expr = env.run_json("gene_by_celltype", {"handle_id": handle, "gene": "APOE"})
    finally:
        env.close()
    for result in (out, qc, expr):
        assert result["licence"] == SEA_AD_LICENCE
        assert result["commercial_use_ok"] is False


def test_find_tool_reports_licence_per_row_and_unlisted_rows_not_loadable(tmp_path):
    approved = cxg_record(title="B approved")
    unlisted = cxg_record(dataset_id="22222222-2222-4222-8222-222222222222",
                          version_id="33333333-3333-4333-8333-333333333333",
                          collection_id=UNLISTED_COLLECTION_ID, title="A unlisted")
    env = ScEnv(tmp_path, records=[unlisted, approved])
    try:
        _, out = env.run_json("find_sc_datasets",
                              {"tissue": "any", "disease": "any", "cell_type": "any", "max_results": 10})
    finally:
        env.close()
    rows = out["datasets"]
    assert [r["title"] for r in rows] == ["B approved", "A unlisted"]  # approved first, despite the title order
    by_title = {r["title"]: r for r in rows}
    assert by_title["B approved"]["licence"] == SEA_AD_LICENCE
    assert by_title["B approved"]["commercial_use_ok"] is False
    assert by_title["A unlisted"]["licence"] == UNKNOWN_LICENCE
    assert by_title["A unlisted"]["loadable"] is False
    assert any("unknown" in reason for reason in by_title["A unlisted"]["not_loadable_reasons"])
    assert out["commercial_use_ok"] is False
    assert env.asset.requests == []
