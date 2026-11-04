"""A wired-up set of the five single-cell tools behind a ToolRegistry, with every host mocked.

Four separate recording routers, so a test can say exactly which host was (or was not) contacted:
`cxg` (curation API index), `asset` (H5AD file host), `api` (HGNC + GTEx).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell.catalogue import make_cellxgene_client
from bioagents.singlecell.tools import HandleStore, SingleCellSupport, make_singlecell_tools
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry
from tests.genomics.helpers import Router
from tests.singlecell.conftest import FakeTime, Stamp
from tests.singlecell.helpers import API_HOST, ASSET_HOST, hgnc_handler, json_response

FROZEN_NOW = datetime(2026, 11, 3, 12, 0, 0, tzinfo=UTC)
RUN_ID = "run-sc-1"


class ScEnv:
    """Registry + support + routers for one test."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        records: list[dict[str, Any]],
        files: Mapping[str, bytes] | None = None,
        settings: Settings | None = None,
        gtex_routes: Mapping[str, Any] | None = None,
        log_steps: bool = False,
    ) -> None:
        self.tmp_path = tmp_path
        self.records = records
        self.files = dict(files or {})
        self.settings = settings or Settings()
        self.fake = FakeTime()
        self.stamp = Stamp()
        self.cache_dir = tmp_path / "sc-cache"
        self.cxg = Router({f"{API_HOST}/curation/v1/datasets": lambda r: json_response(self.records)})
        self.asset = Router({ASSET_HOST: self._serve_asset})
        api_routes: dict[str, Any] = {"rest.genenames.org": hgnc_handler}
        api_routes.update(gtex_routes or {})
        self.api = Router(api_routes)
        self.http = GenomicsHTTPClient(
            None, transport=httpx.MockTransport(self.api), min_interval_s=0.0, retry=RetryPolicy(max_attempts=2),
            sleep=self.fake.sleep, clock=self.fake.clock, rng=lambda: 0.5,
        )
        self.cxg_http = make_cellxgene_client(
            tmp_path / "cxg-index", transport=httpx.MockTransport(self.cxg), retry=RetryPolicy(max_attempts=2),
            sleep=self.fake.sleep,
        )
        self.sink = MemorySink()
        logger_factory: Callable[[str], StepLogger] | None = None
        if log_steps:
            logger_factory = lambda run_id: StepLogger(run_id, [self.sink])  # noqa: E731
        self.store = HandleStore()
        self.support = SingleCellSupport(
            self.http, self.cxg_http, self.cache_dir, self.settings, store=self.store,
            logger_factory=logger_factory,
            download_kwargs={
                "transport": httpx.MockTransport(self.asset), "sleep": self.fake.sleep, "clock": self.fake.clock,
                "rng": lambda: 0.5, "now": self.stamp, "retry": RetryPolicy(max_attempts=2),
            },
            now=lambda: FROZEN_NOW,
        )
        self.tools = make_singlecell_tools(self.support)
        self.registry = ToolRegistry()
        for tool in self.tools:
            self.registry.register(tool)

    def _serve_asset(self, request: httpx.Request) -> httpx.Response:
        name = request.url.path.strip("/")
        version = name.removesuffix(".h5ad")
        if version not in self.files:
            return httpx.Response(404)
        return httpx.Response(200, content=self.files[version])

    def run(self, name: str, args: Any):
        return self.registry.execute(name, args, ToolContext(run_id=RUN_ID))

    def run_json(self, name: str, args: Any) -> tuple[Any, dict[str, Any]]:
        """(ToolResult, parsed content). Fails the test if the content is not complete JSON."""
        result = self.run(name, args)
        assert result.ok, f"{name} failed: {result.error_kind} {result.content[:500]}"
        return result, json.loads(result.content)

    def close(self) -> None:
        self.http.close()
        self.cxg_http.close()
