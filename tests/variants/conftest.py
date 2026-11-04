"""Fixtures for the bioagents.variants tests: no network, no API key, no real sleeping.

`VariantApi` is one in-memory stand-in for ClinGen Allele Registry, VariantValidator, Mutalyzer, NCBI
E-utilities, gnomAD (GraphQL POST), Ensembl (VEP, lookup, sequence, info), dbSNP, HGNC and UniProt. It is
handed to every client as an `httpx.MockTransport`, records every request (thread-safely) together with the
fake clock of the client that sent it, and raises AssertionError for any request it was not seeded for, so
an unexpected call fails the test loudly instead of being answered with a guess.

Time is fake: sleeping advances the clock instantly. The gnomAD client has its own clock so its spacing can
be asserted exactly even while the other clients sleep.
"""
from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.structure.sources import StructureHttp
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.variants import gnomad_http_client, make_variant_tools, variant_http_client
from bioagents.variants.gnomad import GnomadHTTPClient

from . import payloads as p

CONTACT = "tester@example.org"
FIXED_NOW = datetime(2026, 11, 3, 9, 0, 0, tzinfo=UTC)
UNIPROT_RELEASE = "2026_04"

CLINGEN = "reg.genome.network"
VV = "rest.variantvalidator.org"
MUTALYZER = "mutalyzer.nl"
EUTILS = "eutils.ncbi.nlm.nih.gov"
GNOMAD = "gnomad.broadinstitute.org"
ENSEMBL = "rest.ensembl.org"
DBSNP = "api.ncbi.nlm.nih.gov"
HGNC = "rest.genenames.org"
UNIPROT = "rest.uniprot.org"

VV_PREFIX = "/VariantValidator/variantvalidator/GRCh38/"


class FakeTime:
    """Injectable clock and sleep; thread-safe so concurrent tool calls cannot corrupt it."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def clock(self) -> float:
        with self._lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.now += seconds


def json_response(payload: Any, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
    head = {"content-type": "application/json"}
    head.update(headers or {})
    return httpx.Response(status, content=json.dumps(payload).encode("utf-8"), headers=head)


def status(code: int, payload: Any = None, headers: dict[str, str] | None = None) -> Callable[[httpx.Request], httpx.Response]:
    """A seeded answer with a given status (a fresh Response per request)."""
    return lambda request: json_response(payload if payload is not None else {"error": code}, code, headers)


def html(body: str = "<html><body>Service temporarily unavailable</body></html>") -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, content=body.encode(), headers={"content-type": "text/html"})


class Script:
    """Answers given in order, one per request (the last one repeats)."""

    def __init__(self, *items: Any) -> None:
        self.items = list(items)
        self._lock = threading.Lock()

    def next(self) -> Any:
        with self._lock:
            return self.items.pop(0) if len(self.items) > 1 else self.items[0]


class VariantApi:
    """In-memory variant services behind httpx.MockTransport."""

    def __init__(self, gnomad_time: FakeTime | None = None) -> None:
        self.clingen: dict[str, Any] = {}
        self.vv: dict[str, Any] = {}
        self.mutalyzer: dict[str, Any] = {}
        self.einfo: Any = p.einfo()
        self.esearch: dict[str, list[str]] = {}
        self.esummary: dict[str, Any] = {}
        self.gnomad: dict[str, Any] = {}
        self.vep: dict[str, Any] = {}
        self.ensembl_info: Any = {"releases": [116]}
        self.ensembl_lookup: dict[str, Any] = {}
        self.ensembl_seq: dict[str, Any] = {}
        self.refsnp: dict[str, Any] = {}
        self.hgnc: dict[str, dict[str, Any]] = {}
        self.uniprot: dict[str, Any] = {}
        self.requests: list[httpx.Request] = []
        self.gnomad_post_times: list[float] = []
        self.gnomad_time = gnomad_time
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- inspection
    def on(self, host: str) -> list[httpx.Request]:
        with self._lock:
            return [r for r in self.requests if r.url.host == host]

    @property
    def hosts(self) -> list[str]:
        with self._lock:
            return [r.url.host for r in self.requests]

    def raw_urls(self) -> list[bytes]:
        """Every request's raw (encoded) path + query, exactly as it went on the wire."""
        with self._lock:
            return [r.url.raw_path for r in self.requests]

    # ----------------------------------------------------------------- seeding
    def seed_gene(self, gene: dict[str, Any]) -> VariantApi:
        doc = {"hgnc_id": gene["hgnc_id"], "symbol": gene["symbol"], "ensembl_gene_id": gene["ensembl_gene_id"],
               "uniprot_ids": list(gene["uniprot_ids"]), "prev_symbol": [], "alias_symbol": []}
        self.hgnc[gene["symbol"].upper()] = doc
        self.hgnc[gene["hgnc_id"].upper()] = doc
        return self

    def seed_v717i(self) -> VariantApi:
        """APP V717I through both normalisers, ClinVar 18088, VEP, and synthetic gnomAD counts."""
        self.clingen[p.V717I_C] = p.clingen_v717i()
        self.clingen[p.V717I_G] = p.clingen_v717i()
        self.vv[p.V717I_C] = p.vv_v717i()
        self.vv[p.V717I_G] = p.vv_v717i()
        self.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR)
        self.vep[p.V717I_G] = p.vep_v717i()
        # SYNTHETIC counts for V717I (the contract's gnomAD numbers belong to a different variant).
        self.gnomad[p.V717I_GNOMAD_ID] = p.gnomad_variant(
            p.V717I_GNOMAD_ID,
            exome=p.gnomad_block(2, 1_000_000, populations=[{"id": "nfe", "ac": 2, "an": 500_000, "homozygote_count": 0}]),
            genome=None,
        )
        self.seed_gene(p.APP)
        return self

    def seed_disagreement(self, text: str = p.V717I_C, mutalyzer: Any = None) -> VariantApi:
        """ClinGen reads V717I_G, VariantValidator reads ALT_G; Mutalyzer answers `mutalyzer`.

        Both readings are on chromosome 21, so the tie-break sends Mutalyzer exactly one request, keyed here on
        the chromosome-as-reference form (`p.mutalyzer_key`). The default answer maps to neither reading.
        """
        self.clingen[text] = p.clingen_v717i()
        self.vv[text] = p.vv_doc(p.ALT_G, p.ALT_C, tlr="NP_000475.1:p.(Val716Ile)", vcf=("21", "25891785", "C", "T"))
        self.mutalyzer[p.mutalyzer_key(text)] = (
            mutalyzer if mutalyzer is not None else p.mutalyzer_selector_doc("NC_000021.9:g.99999C>T")
        )
        self.seed_gene(p.APP)
        return self

    # ----------------------------------------------------------------- transport
    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append(request)
            if request.url.host == GNOMAD and self.gnomad_time is not None:
                self.gnomad_post_times.append(self.gnomad_time.now)
        return self._route(request)

    def _answer(self, item: Any, request: httpx.Request) -> httpx.Response:
        if isinstance(item, Script):
            return self._answer(item.next(), request)
        if callable(item):
            return item(request)
        return json_response(item)

    def _missing(self, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request in a variant test: {request.method} {request.url}")

    def _route(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        host, path = url.host, url.path
        if host == CLINGEN and path == "/allele":
            hgvs = url.params.get("hgvs", "")
            if hgvs in self.clingen:
                return self._answer(self.clingen[hgvs], request)
            return self._missing(request)
        if host == VV and path.startswith(VV_PREFIX) and path.endswith("/mane_select"):
            hgvs = path[len(VV_PREFIX): -len("/mane_select")]
            if hgvs in self.vv:
                return self._answer(self.vv[hgvs], request)
            return self._missing(request)
        if host == MUTALYZER and path.startswith("/api/normalize/"):
            # `url.path` is percent-decoded, so keys are plain descriptions such as
            # NC_000021.9(NM_000484.4):c.2149G>A; the raw path is asserted separately where it matters.
            hgvs = path[len("/api/normalize/"):]
            if hgvs in self.mutalyzer:
                return self._answer(self.mutalyzer[hgvs], request)
            return self._missing(request)
        if host == EUTILS:
            if path.endswith("/einfo.fcgi"):
                return self._answer(self.einfo, request)
            if path.endswith("/esearch.fcgi"):
                term = url.params.get("term", "")
                return json_response({"esearchresult": {"count": str(len(self.esearch.get(term, []))),
                                                        "idlist": list(self.esearch.get(term, []))}})
            if path.endswith("/esummary.fcgi"):
                ids = [i for i in url.params.get("id", "").split(",") if i]
                result: dict[str, Any] = {"uids": ids}
                for i in ids:
                    if i in self.esummary:
                        result[i] = self.esummary[i]
                return json_response({"result": result})
            return self._missing(request)
        if host == GNOMAD and path == "/api" and request.method == "POST":
            body = json.loads(request.content)
            variant_id = body.get("variables", {}).get("variantId")
            if variant_id in self.gnomad:
                return self._answer(self.gnomad[variant_id], request)
            return json_response(p.gnomad_not_found())
        if host == ENSEMBL:
            if path.startswith("/vep/human/hgvs/"):
                hgvs = path[len("/vep/human/hgvs/"):]
                if hgvs in self.vep:
                    return self._answer(self.vep[hgvs], request)
                return self._missing(request)
            if path == "/info/data":
                return self._answer(self.ensembl_info, request)
            if path.startswith("/lookup/id/"):
                key = path[len("/lookup/id/"):]
                return self._answer(self.ensembl_lookup[key], request) if key in self.ensembl_lookup else self._missing(request)
            if path.startswith("/sequence/id/"):
                key = path[len("/sequence/id/"):]
                return self._answer(self.ensembl_seq[key], request) if key in self.ensembl_seq else self._missing(request)
            return self._missing(request)
        if host == DBSNP and path.startswith("/variation/v0/refsnp/"):
            number = path.rsplit("/", 1)[-1]
            if number in self.refsnp:
                return self._answer(self.refsnp[number], request)
            return json_response({"error": {"code": 404, "message": "RefSNP not found"}}, 404)
        if host == HGNC:
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] in {"fetch", "search"}:
                doc = None
                if parts[0] == "fetch" and parts[1] in {"symbol", "hgnc_id"}:
                    doc = self.hgnc.get(parts[2].upper())
                docs = [doc] if doc else []
                return json_response({"responseHeader": {"status": 0}, "response": {"numFound": len(docs), "docs": docs}})
            return self._missing(request)
        if host == UNIPROT and path.startswith("/uniprotkb/") and path.endswith(".json"):
            acc = path[len("/uniprotkb/"): -len(".json")].upper()
            if acc in self.uniprot:
                return json_response(self.uniprot[acc], headers={"x-uniprot-release": UNIPROT_RELEASE})
            return json_response({"messages": ["not found"]}, 404)
        return self._missing(request)


@dataclass
class Env:
    """Everything a variant test needs: the fake services, the clients, a registry, the clocks."""

    api: VariantApi
    http: GenomicsHTTPClient
    gnomad_http: GnomadHTTPClient
    structure_http: StructureHttp
    settings: Settings
    registry: ToolRegistry
    ctx: ToolContext
    time: FakeTime
    gnomad_time: FakeTime

    def run(self, name: str, args: Any) -> tuple[Any, Any]:
        """Execute a tool through the registry: (result, parsed content or error text)."""
        result = self.registry.execute(name, args, self.ctx)
        return result, (json.loads(result.content) if result.ok else result.content)


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket fails instead of reaching any variant service."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a variant test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def make_env() -> Iterator[Callable[..., Env]]:
    """Factory: make_env(api=None, settings=None) -> Env wired to the fake services."""
    created: list[Env] = []

    def _make(api: VariantApi | None = None, settings: Settings | None = None) -> Env:
        gnomad_time = FakeTime(start=5000.0)
        fake = FakeTime()
        api = api if api is not None else VariantApi()
        api.gnomad_time = gnomad_time
        settings = settings or Settings(ncbi_email=CONTACT)
        transport = httpx.MockTransport(api)
        http = variant_http_client(settings, transport=transport, sleep=fake.sleep, clock=fake.clock, rng=lambda: 0.5)
        gnomad = gnomad_http_client(
            settings, transport=transport, sleep=gnomad_time.sleep, clock=gnomad_time.clock, rng=lambda: 0.5
        )
        structure = StructureHttp(
            CONTACT, transport=transport, min_interval_s=0.0, sleep=fake.sleep, clock=fake.clock, rng=lambda: 0.5
        )
        registry = ToolRegistry()
        for tool in make_variant_tools(http, gnomad, settings=settings, structure_http=structure, now=lambda: FIXED_NOW):
            registry.register(tool)
        env = Env(api, http, gnomad, structure, settings, registry, ToolContext(run_id="variant-test-run"),
                  fake, gnomad_time)
        created.append(env)
        return env

    yield _make
    for env in created:
        env.http.close()
        env.gnomad_http.close()
        env.structure_http.close()


@pytest.fixture
def api() -> VariantApi:
    return VariantApi()


@pytest.fixture
def env(make_env: Callable[..., Env], api: VariantApi) -> Env:
    return make_env(api)
