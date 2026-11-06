"""Regression tests for the wave 5b review fixes in the single-cell tools (commit 24962bb).

1. A combined `compare_cell_types` run where downloading file 2 evicts file 1 from the cache still reports BOTH
   files' sha256 in provenance (each hash is taken right after its own download, not after the run).
2. The CELLxGENE filters check retries with `refresh=True`: a stale cached answer is bypassed, the fresh answer is
   written over it, and the next call reads the fresh answer from the cache without asking the API again.

No network: tiny synthetic H5AD files behind httpx.MockTransport (tests/singlecell/harness.py), an in-memory router
for the Gene Expression API. No LLM.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.singlecell import expression_atlas as ea
from bioagents.singlecell import tools as sc_tools
from tests.genomics.helpers import Router
from tests.singlecell.test_combine import AS, MG, compare_args, tool_env, uniform, version_id

# ------------------------------------------------------------------------------ 1. hashes survive eviction


def test_a_two_file_combine_where_file_2_evicts_file_1_keeps_both_sha256_values(tmp_path):
    probe = tool_env(tmp_path / "probe", [(MG, uniform(12, 6)), (AS, uniform(12, 3))])
    largest = max(len(b) for b in probe.files.values())
    probe.close()
    settings = Settings(sc_cache_budget_gb=1.5 * largest / 1e9)  # room for one file at a time
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))], settings=settings)
    try:
        _, out = env.run_json("compare_cell_types", compare_args())
        expected = {v: hashlib.sha256(body).hexdigest() for v, body in env.files.items()}
    finally:
        env.close()
    assert out["status"] == "ok", out["reasons"]
    # the eviction really happened: file 1 is gone from the cache and its manifest row with it
    assert sorted(p.name for p in env.cache_dir.glob("*.h5ad")) == [f"{version_id(2)}.h5ad"]
    assert sc_tools.cached_sha256(env.cache_dir, version_id(1)) is None
    # ...yet provenance still names both files with their real hashes
    assert out["provenance"]["sha256"] == {version_id(1): expected[version_id(1)],
                                           version_id(2): expected[version_id(2)]}
    assert all(out["provenance"]["sha256"].values())


def test_without_eviction_both_hashes_are_also_the_cached_ones(tmp_path):
    env = tool_env(tmp_path, [(MG, uniform(12, 6)), (AS, uniform(12, 3))])
    try:
        _, out = env.run_json("compare_cell_types", compare_args())
    finally:
        env.close()
    assert out["status"] == "ok"
    for v in (version_id(1), version_id(2)):
        assert out["provenance"]["sha256"][v] == sc_tools.cached_sha256(env.cache_dir, v) is not None


# ------------------------------------------------------------------------------ 2. filters retry refreshes the cache


ENSG = "ENSG00000130203"
TISSUE = "UBERON:0000955"
FILTERS_KEY = ea.WMG_FILTERS_URL.split("://", 1)[1]


def filters_answer(snapshot: str, *cell_types: str) -> dict[str, Any]:
    return {"snapshot_id": snapshot, "filter_dims": {"cell_type_terms": [{c: c} for c in cell_types]}}


class FiltersApi:
    """Answers each filters POST with the next scripted body (the last one repeats); counts the POSTs."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.router = Router({FILTERS_KEY: self._answer})

    def _answer(self, request: httpx.Request) -> httpx.Response:
        body = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return httpx.Response(200, content=json.dumps(body).encode(), headers={"content-type": "application/json"})

    @property
    def posts(self) -> int:
        return len(self.router.requests)


@pytest.fixture
def atlas(tmp_path):
    def make(api: FiltersApi) -> ea.AtlasHTTPClient:
        return ea.make_atlas_client(tmp_path / "atlas-cache", transport=httpx.MockTransport(api.router),
                                    sleep=lambda s: None)
    return make


def test_a_stale_cached_filters_answer_is_refreshed_and_the_fresh_one_is_cached(atlas):
    api = FiltersApi(filters_answer("old", "CL:0000001"), filters_answer("new", "CL:0000127", "CL:0000129"))
    http = atlas(api)
    try:
        # seed the cache with the stale snapshot's answer
        http.post_json(ea.WMG_FILTERS_URL, ea.filters_body(ENSG, TISSUE))
        assert api.posts == 1
        # the cached copy is "old": the retry bypasses it and asks the API once more
        assert ea.fetch_annotated_cell_types(http, ENSG, TISSUE, "new") == {"CL:0000127", "CL:0000129"}
        assert api.posts == 2
        # the fresh answer was written over the stale one: the next call is served from the cache
        assert ea.fetch_annotated_cell_types(http, ENSG, TISSUE, "new") == {"CL:0000127", "CL:0000129"}
        assert api.posts == 2
    finally:
        http.close()


def test_a_fresh_cached_filters_answer_is_used_without_a_second_request(atlas):
    api = FiltersApi(filters_answer("new", "CL:0000127"))
    http = atlas(api)
    try:
        assert ea.fetch_annotated_cell_types(http, ENSG, TISSUE, "new") == {"CL:0000127"}
        assert ea.fetch_annotated_cell_types(http, ENSG, TISSUE, "new") == {"CL:0000127"}
        assert api.posts == 1
    finally:
        http.close()


def test_a_snapshot_that_still_differs_after_the_refresh_is_refused(atlas):
    api = FiltersApi(filters_answer("old", "CL:0000001"))
    http = atlas(api)
    try:
        with pytest.raises(ea.AtlasSnapshotMismatch):
            ea.fetch_annotated_cell_types(http, ENSG, TISSUE, "new")
        assert api.posts == 2  # cached-or-fetched, then one refresh; never a loop
    finally:
        http.close()


def test_the_retry_asks_post_json_with_refresh_not_with_the_cache_switched_off(monkeypatch):
    calls: list[dict[str, Any]] = []
    answers = iter([filters_answer("old"), filters_answer("new", "CL:0000127")])

    class Recorder:
        def post_json(self, url: str, payload: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return next(answers)

    assert ea.fetch_annotated_cell_types(Recorder(), ENSG, TISSUE, "new") == {"CL:0000127"}  # type: ignore[arg-type]
    assert calls == [{"refresh": False}, {"refresh": True}]
