"""Regression tests for the round 1 review fixes in `bioagents.transcripts` (contract 15.3, 15.10).

Covered: the Ensembl cache is keyed by the live release, so release-116 bodies are never served under a
release-117 label and nothing is cached before the release is known; HTTP failures and malformed answers from
every upstream become a `status: "error"` result with tier, licence and provenance; a banned word inside an
exception's text is withheld rather than crashing the error path; the step-logger factory is called once per
run even under concurrent tool calls.

Ensembl, MANE and HGNC are served by httpx.MockTransport (conftest blocks real sockets). No LLM.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.llm.errors import LLMServerError
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.mane import RNA_FASTA_FILE, SUMMARY_FILE
from bioagents.transcripts.models import COMBINED_LICENCE, COMMERCIAL_USE_OK
from bioagents.transcripts.tools import make_transcript_tools
from tests.transcripts.helpers import (
    MANE_DIR,
    FakeEnsembl,
    Router,
    hgnc_routes,
    json_response,
    mane_routes,
    t1,
    tst1_hgnc,
)

T1_ID = "ENST00000000001"


def unavailable(request: httpx.Request) -> httpx.Response:
    return json_response({"error": "Service Unavailable"}, status=503)


def html_page(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=b"<html><body>maintenance</body></html>", headers={"content-type": "text/html"})


def build_registry(http: Any, identity_http: Any, background_dir: Path, **kwargs: Any) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in make_transcript_tools(http, identity_http, background_dir, **kwargs):
        registry.register(tool)
    return registry


def content(result: Any) -> dict[str, Any]:
    assert result.ok, result.content
    return json.loads(result.content)


def ok_output(registry: ToolRegistry, name: str, args: dict[str, Any], run_id: str = "run-r1") -> dict[str, Any]:
    out = content(registry.execute(name, args, ToolContext(run_id=run_id)))
    assert out["status"] == "ok", out
    return out


def assert_error_shape(out: dict[str, Any]) -> None:
    """status/message first, then tier, licence, commercial flag, provenance and gene_model_version present."""
    assert list(out)[:2] == ["status", "message"], list(out)
    assert out["status"] == "error", out
    assert out["evidence_tier"] in ("database", "computational_prediction")
    assert out["licence"] == COMBINED_LICENCE
    assert out["commercial_use_ok"] is COMMERCIAL_USE_OK
    assert isinstance(out["gene_model_version"], str) and out["gene_model_version"]
    provenance = out["provenance"]
    assert provenance["tool_version"] == tools_module.TOOL_VERSION
    assert provenance["timestamp"]
    assert "parameters" in provenance
    assert provenance["data_release"] == out["gene_model_version"]


# --------------------------------------------------------------------------- release-keyed cache


def test_release_change_serves_the_new_version_under_the_new_release(
    make_client, make_identity_client, background_dir, tmp_path
):
    cache_dir = tmp_path / "ensembl-cache"
    fake = FakeEnsembl(t1(version=3), release=116)
    routes = fake.routes()
    routes.update(mane_routes())
    http, _ = make_client(Router(routes), cache_dir=cache_dir)
    identity_http, _ = make_identity_client(Router({}))  # not used for transcript ids
    registry = build_registry(http, identity_http, background_dir)

    first = ok_output(registry, "get_transcript_regions", {"transcript_id": T1_ID})
    assert first["transcript_id"] == f"{T1_ID}.3"
    assert first["gene_model_version"].startswith("Ensembl release 116;")

    # Ensembl moves to release 117, which serves version 4 of the same transcript.
    fake.release = 117
    fake.transcripts.clear()
    fake.add(t1(version=4))

    second = ok_output(registry, "get_transcript_regions", {"transcript_id": T1_ID})
    assert second["transcript_id"] == f"{T1_ID}.4"
    assert second["gene_model_version"].startswith("Ensembl release 117;")
    assert "Ensembl release 116" not in second["gene_model_version"]
    assert second["provenance"]["data_release"] == second["gene_model_version"]

    third = ok_output(registry, "get_transcript_regions", {"transcript_id": f"{T1_ID}.4"})
    assert third["transcript_id"] == f"{T1_ID}.4"

    assert (cache_dir / "ensembl_116").is_dir()
    assert (cache_dir / "ensembl_117").is_dir()
    assert list((cache_dir / "ensembl_116").glob("*.body"))
    assert list((cache_dir / "ensembl_117").glob("*.body"))
    assert [p for p in cache_dir.iterdir() if p.is_file()] == []  # nothing in the bare root


def test_restarted_client_on_the_same_cache_dir_uses_the_live_release(
    make_client, make_identity_client, background_dir, tmp_path
):
    cache_dir = tmp_path / "ensembl-cache"
    old = FakeEnsembl(t1(version=3), release=116)
    routes = old.routes()
    routes.update(mane_routes())
    http, _ = make_client(Router(routes), cache_dir=cache_dir)
    identity_http, _ = make_identity_client(Router({}))
    ok_output(build_registry(http, identity_http, background_dir), "get_transcript_regions", {"transcript_id": T1_ID})

    new = FakeEnsembl(t1(version=4), release=117)
    routes = new.routes()
    routes.update(mane_routes())
    http2, _ = make_client(Router(routes), cache_dir=cache_dir)
    out = ok_output(build_registry(http2, identity_http, background_dir), "get_transcript_regions",
                    {"transcript_id": f"{T1_ID}.4"})
    assert out["transcript_id"] == f"{T1_ID}.4"
    assert out["gene_model_version"].startswith("Ensembl release 117;")


def test_release_lookup_failure_writes_nothing_to_the_bare_cache_root(
    make_client, make_identity_client, background_dir, tmp_path
):
    cache_dir = tmp_path / "ensembl-cache"
    routes = FakeEnsembl(t1()).routes()
    routes["rest.ensembl.org/info/software"] = unavailable
    routes.update(mane_routes())
    http, router = make_client(Router(routes), cache_dir=cache_dir)
    identity_http, _ = make_identity_client(Router({}))
    registry = build_registry(http, identity_http, background_dir)

    out = content(registry.execute("get_transcript_regions", {"transcript_id": T1_ID}, ToolContext(run_id="r")))
    assert_error_shape(out)
    assert any("info/software" in target for target in router.targets)
    written = [p for p in cache_dir.rglob("*") if p.is_file()] if cache_dir.exists() else []
    assert written == []


# --------------------------------------------------------------------------- errors are results


def _registry_with(make_client, make_identity_client, background_dir, *, ensembl_overrides=None,
                   hgnc=None) -> ToolRegistry:
    routes = FakeEnsembl(t1()).routes()
    routes.update(mane_routes())
    routes.update(ensembl_overrides or {})
    http, _ = make_client(Router(routes))
    identity_http, _ = make_identity_client(Router(hgnc if hgnc is not None else hgnc_routes(tst1_hgnc())))
    return build_registry(http, identity_http, background_dir)


ERROR_CASES = [
    # (id, tool, args, ensembl/MANE overrides, HGNC routes, empty background dir)
    ("hgnc_503_regions", "get_transcript_regions", {"hgnc_id": "HGNC:1111"}, {},
     {"rest.genenames.org": unavailable}, False),
    ("hgnc_503_list", "list_transcripts", {"hgnc_id": "HGNC:1111"}, {},
     {"rest.genenames.org": unavailable}, False),
    ("mane_summary_503", "get_transcript_regions", {"hgnc_id": "HGNC:1111"},
     {MANE_DIR + SUMMARY_FILE: unavailable}, None, False),
    ("ensembl_lookup_503_regions", "get_transcript_regions", {"transcript_id": T1_ID},
     {"rest.ensembl.org/lookup/id/": unavailable}, None, False),
    ("ensembl_lookup_503_list", "list_transcripts", {"hgnc_id": "HGNC:1111"},
     {"rest.ensembl.org/lookup/id/": unavailable}, None, False),
    ("mane_fasta_503_stats", "transcript_sequence_stats", {"transcript_id": T1_ID},
     {MANE_DIR + RNA_FASTA_FILE: unavailable}, None, True),
    # find_orfs options are required since contract 15.13; the stated defaults are sent.
    ("mane_fasta_503_orfs", "find_orfs",
     {"transcript_id": T1_ID, "min_aa": 10, "start_codons": ["ATG"], "region": "all", "max_orfs": 50},
     {MANE_DIR + RNA_FASTA_FILE: unavailable}, None, True),
]


@pytest.mark.parametrize(("tool", "args", "overrides", "hgnc", "empty_background"),
                         [case[1:] for case in ERROR_CASES], ids=[case[0] for case in ERROR_CASES])
def test_upstream_503_returns_an_error_result_not_an_exception(
    make_client, make_identity_client, background_dir, tmp_path, tool, args, overrides, hgnc, empty_background
):
    bg = tmp_path / "empty-background" if empty_background else background_dir
    if empty_background:
        bg.mkdir()
    registry = _registry_with(make_client, make_identity_client, bg, ensembl_overrides=overrides, hgnc=hgnc)
    result = registry.execute(tool, args, ToolContext(run_id="r"))
    out = content(result)
    assert_error_shape(out)
    assert "LLMServerError" in out["message"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"rest.ensembl.org/lookup/id/": html_page},
        {"rest.ensembl.org/sequence/id/": lambda request: json_response({"id": T1_ID, "version": 3})},
        {"rest.ensembl.org/info/software": lambda request: json_response({"release": "one hundred"})},
    ],
    ids=["lookup_html_200", "sequence_without_seq", "release_not_a_number"],
)
def test_malformed_ensembl_answer_returns_an_error_result(make_client, make_identity_client, background_dir, overrides):
    registry = _registry_with(make_client, make_identity_client, background_dir, ensembl_overrides=overrides)
    out = content(registry.execute("get_transcript_regions", {"transcript_id": T1_ID}, ToolContext(run_id="r")))
    assert_error_shape(out)


def test_banned_word_in_exception_text_is_withheld(make_client, make_identity_client, background_dir, monkeypatch):
    def poisoned(http: Any, term: str, **kwargs: Any) -> Any:
        raise ValueError("upstream says this proves the gene is real")

    monkeypatch.setattr(tools_module, "resolve_gene_identity", poisoned)
    registry = _registry_with(make_client, make_identity_client, background_dir)
    for tool in ("get_transcript_regions", "list_transcripts"):
        result = registry.execute(tool, {"hgnc_id": "HGNC:1111"}, ToolContext(run_id="r"))
        out = content(result)
        assert_error_shape(out)
        assert "details withheld" in out["message"]
        assert "proves" not in result.content


def test_error_output_withholds_banned_wording_directly():
    out = tools_module._error_output(LLMServerError("this confirms nothing"))
    assert out["status"] == "error"
    assert "details withheld" in out["message"]
    assert "confirms" not in out["message"]


# --------------------------------------------------------------------------- one step logger per run


def test_concurrent_calls_for_one_run_build_one_step_logger(make_client, make_identity_client, background_dir):
    calls: list[str] = []
    calls_lock = threading.Lock()
    sink = MemorySink()

    def factory(run_id: str) -> StepLogger:
        with calls_lock:
            calls.append(run_id)
        time.sleep(0.05)  # widen the window in which a second thread could also call the factory
        return StepLogger(run_id, [sink])

    routes = FakeEnsembl(t1()).routes()
    routes.update(mane_routes())
    http, _ = make_client(Router(routes))
    identity_http, _ = make_identity_client(Router({}))
    registry = build_registry(http, identity_http, background_dir, logger_factory=factory)

    n = 8
    barrier = threading.Barrier(n)
    results: list[Any] = [None] * n

    def worker(i: int) -> None:
        barrier.wait()
        results[i] = registry.execute("get_transcript_regions", {"transcript_id": T1_ID},
                                      ToolContext(run_id="shared-run"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert calls == ["shared-run"]
    for result in results:
        assert result is not None and result.ok, result
        assert json.loads(result.content)["status"] == "ok"
