"""Fixtures for the bioagents.structure tests: no network, no API key, no database, no real sleeping.

Every request goes through `httpx.MockTransport` handed to `StructureHttp(transport=...)`, and a socket
guard makes a real connection attempt fail loudly. Time is a fake clock that only moves when the code
under test sleeps, so the backoff and rate-limit schedules of contract 9.3 can be asserted exactly.

`Api` is an in-memory stand-in for UniProt, PDBe, AlphaFold DB and RCSB. It answers only URLs it has been
given: an unknown URL returns HTTP 599 and is recorded in `api.unexpected`, which is how the tests prove
that no file URL was ever *constructed* (contract 14.1).
"""
from __future__ import annotations

import json
import socket
from collections.abc import Callable, Sequence
from itertools import count
from typing import Any

import httpx
import pytest

from bioagents.structure import ResponseCache, StructureHit, StructureHttp

# The clean process-wide request throttle this package needs per test is autouse for the whole suite,
# registered in tests/conftest.py (see tests/throttle_isolation.py). Nothing to import here.

from . import coords as c
from . import helpers as h

CONTACT = "tester@example.org"

AFDB_GBA_FILE_URL = "https://alphafold.ebi.ac.uk/files/AF-P04062-F1-model_v6.cif"
AFDB_GBA_ENTRY = "AF-P04062-F1"
RCSB_1OGS_FILE_URL = "https://files.rcsb.org/download/1ogs.cif"
RCSB_2NT0_FILE_URL = "https://files.rcsb.org/download/2nt0.cif"

CIF_BODY = b"data_1OGS\n#\n_entry.id 1OGS\n"


class FakeTime:
    """Injectable clock and sleep: sleeping advances the clock instantly and is recorded."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Api:
    """In-memory UniProt / PDBe / AlphaFold DB / RCSB, served through httpx.MockTransport."""

    def __init__(self) -> None:
        self.uniprot_json: dict[str, dict[str, Any]] = {}
        self.uniprot_fasta: dict[str, str] = {}
        self.uniprot_release: str | None = h.UNIPROT_RELEASE
        self.afdb: dict[str, Any] = {}
        self.rcsb_search: Any = h.rcsb_search_result()
        self.rcsb_entries: dict[str, dict[str, Any]] = {}
        self.pdbe_mappings: dict[str, Any] = {}
        self.pdbe_residues: dict[tuple[str, str], Any] = {}
        self.files: dict[str, bytes] = {}
        # Items popped before routing: an httpx.Response, an Exception to raise, or a callable.
        self.script: list[Any] = []
        self.requests: list[httpx.Request] = []
        self.unexpected: list[str] = []
        self.bodies: list[bytes] = []

    # --- recording helpers --------------------------------------------------------------------
    @property
    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]

    @property
    def user_agents(self) -> list[str]:
        return [r.headers.get("user-agent", "") for r in self.requests]

    def urls_on(self, host: str) -> list[str]:
        return [str(r.url) for r in self.requests if r.url.host == host]

    # --- the transport handler ----------------------------------------------------------------
    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(request.content)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(request)
            return item
        return self.route(request)

    def route(self, request: httpx.Request) -> httpx.Response:
        """Answer one request from the seeded data (public so a scripted handler can delegate to it)."""
        url = request.url
        host, path = url.host, url.path
        tail = path.rsplit("/", 1)[-1]

        if host == "rest.uniprot.org" and path.startswith("/uniprotkb/"):
            if tail.endswith(".json"):
                entry = self.uniprot_json.get(tail[: -len(".json")].upper())
                if entry is None:
                    return self._missing(url)
                headers = {"content-type": "application/json"}
                if self.uniprot_release is not None:
                    headers["x-uniprot-release"] = self.uniprot_release
                return httpx.Response(200, json=entry, headers=headers)
            if tail.endswith(".fasta"):
                seq = self.uniprot_fasta.get(tail[: -len(".fasta")].upper())
                if seq is None:
                    return self._missing(url)
                return httpx.Response(200, text=h.fasta(tail[: -len(".fasta")], seq))

        if host == "alphafold.ebi.ac.uk" and path.startswith("/api/prediction/"):
            payload = self.afdb.get(tail.upper())
            return httpx.Response(200, json=payload) if payload is not None else self._missing(url)

        if host == "search.rcsb.org" and path == "/rcsbsearch/v2/query":
            return httpx.Response(200, json=self.rcsb_search)

        if host == "data.rcsb.org" and path.startswith("/rest/v1/core/entry/"):
            entry = self.rcsb_entries.get(tail.lower())
            return httpx.Response(200, json=entry) if entry is not None else self._missing(url)

        if host == "www.ebi.ac.uk" and "/mappings/uniprot/" in path:
            payload = self.pdbe_mappings.get(tail.lower())
            return httpx.Response(200, json=payload) if payload is not None else self._missing(url)

        if host == "www.ebi.ac.uk" and "/residue_listing/" in path:
            parts = path.strip("/").split("/")
            payload = self.pdbe_residues.get((parts[-3].lower(), parts[-1]))
            return httpx.Response(200, json=payload) if payload is not None else self._missing(url)

        if host in ("alphafold.ebi.ac.uk", "files.rcsb.org", "www.ebi.ac.uk"):
            body = self.files.get(str(url))
            if body is not None:
                return httpx.Response(200, content=body, headers={"content-type": "chemical/x-cif"})
            return self._missing(url)

        self.unexpected.append(str(url))
        return httpx.Response(599, text="no route in the test Api for this URL")

    def _missing(self, url: httpx.URL) -> httpx.Response:
        """A real 404 from one of the modelled services (recorded, so tests can assert on it)."""
        self.unexpected.append(str(url))
        return httpx.Response(404, text="Not found")

    # --- seeding ------------------------------------------------------------------------------
    def seed_proteins(self) -> Api:
        """The three numbering fixtures of contract 14.1, plus the 2N4R tau isoform."""
        self.uniprot_json[h.TAU_ID] = h.uniprot_entry(
            h.TAU_SEQUENCE,
            version=5,
            isoforms=[h.TAU_ISOFORM_ID],
            displayed_isoform=f"{h.TAU_ID}-1",
        )
        self.uniprot_fasta[h.TAU_ISOFORM_ID] = h.TAU_ISOFORM_SEQUENCE
        self.uniprot_json[h.GBA_ID] = h.uniprot_entry(
            h.GBA_SEQUENCE, version=3, signal_peptide=h.GBA_SIGNAL_PEPTIDE
        )
        self.uniprot_json[h.APOE_ID] = h.uniprot_entry(
            h.APOE_SEQUENCE, version=1, signal_peptide=h.APOE_SIGNAL_PEPTIDE
        )
        return self

    def seed_gba_structures(self) -> Api:
        """Two experimental GBA1 entries, one AlphaFold model, their SIFTS mapping and their files."""
        self.rcsb_search = h.rcsb_search_result("1OGS", "2NT0", total=2)
        self.rcsb_entries["1ogs"] = h.rcsb_entry(
            "Acid-beta-glucosidase", resolution=2.0, major_revision=1, minor_revision=3
        )
        self.rcsb_entries["2nt0"] = h.rcsb_entry("Glucocerebrosidase", resolution=1.8, major_revision=1)
        # chain A is a gap-free segment; chain B's author span is one residue short, so it must be dropped.
        good = h.sifts_segment("A", unp_start=40, unp_end=536, pdb_start=1, author_start=1)
        bad = h.sifts_segment("B", unp_start=40, unp_end=536, pdb_start=1, author_start=1, author_end=400)
        self.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, [good, bad])
        self.pdbe_mappings["2nt0"] = h.pdbe_mappings("2nt0", h.GBA_ID, [])
        # UniProt 409 maps to author residue 370 of chain A (delta 369 from unp_start 40 / author_start 1).
        self.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, "ASN", 1.0)])
        self.afdb[h.GBA_ID] = [
            h.afdb_item(
                AFDB_GBA_ENTRY,
                cif_url=AFDB_GBA_FILE_URL,
                latest_version=6,
                description="glucosylceramidase",
            ),
            h.afdb_item("AF-P04062-F2", latest_version=6),  # no file URL: skipped, never constructed
        ]
        self.afdb[AFDB_GBA_ENTRY] = self.afdb[h.GBA_ID]
        self.files[AFDB_GBA_FILE_URL] = CIF_BODY
        self.files[RCSB_1OGS_FILE_URL] = CIF_BODY
        self.files[RCSB_2NT0_FILE_URL] = CIF_BODY
        return self


# --------------------------------------------------------------------------------------------------
# Piece 14.2: coordinates. The same GBA1 fixtures, now with atoms behind them.
# --------------------------------------------------------------------------------------------------

# UniProt 100 = W and 500 = Y are added to the 14.1 GBA1 fixture so a geometry test has an inter-domain
# pair (409 vs 100, 309 apart) and a low-confidence tail residue without using the filler alanine.
GBA_SEQUENCE_PLUS = h.sequence(536, {100: "W", 370: "F", 409: "N", 500: "Y"})

AFDB_GBA_PDB_URL = "https://alphafold.ebi.ac.uk/files/AF-P04062-F1-model_v6.pdb"

# The predicted model is in UniProt numbering (AlphaFold numbering *is* UniProt numbering) and its
# B-factor column holds pLDDT. Residue 500 is a disordered tail at pLDDT 40.
AFDB_CHAIN_A = [
    c.aa("N", 409, x=0.0, b=95.0),
    c.aa("F", 370, x=5.0, b=92.0),
    c.aa("W", 100, y=30.0, b=88.0),
    c.aa("Y", 500, z=12.0, b=40.0),
]
# 1OGS is numbered from the mature protein: author number = UniProt position - 39. Its B-factor column
# holds real B-factors, two of which are below 50 on purpose: if anything reads them as pLDDT, the
# measurement would be thrown away as "very low confidence".
PDB_CHAIN_A = [
    c.aa("N", 370, x=0.0, b=25.0),
    c.aa("F", 331, x=5.0, b=18.0),
    c.aa("W", 61, y=30.0, b=40.0),
    c.aa("Y", 461, z=12.0, b=12.0),
]


def predicted_hit(
    identifier: str = AFDB_GBA_ENTRY, *, file_format: str = "pdb", version: str | None = "6"
) -> StructureHit:
    """An AlphaFold DB hit, as `afdb_predictions` would have built it from the API response."""
    return StructureHit(
        kind="predicted",
        identifier=identifier,
        method="AlphaFold prediction",
        resolution_a=None,
        chains=[],
        title="AlphaFold DB predicted model of glucosylceramidase",
        url=AFDB_GBA_PDB_URL if file_format == "pdb" else AFDB_GBA_FILE_URL,
        file_format=file_format,
        version=version,
    )


def experimental_hit(
    identifier: str = "1OGS",
    *,
    resolution_a: float | None = 2.0,
    method: str | None = "X-RAY DIFFRACTION",
    file_format: str = "mmcif",
    version: str | None = "1.3",
) -> StructureHit:
    """A PDB entry hit, as `pdb_entry_hit` would have built it from the RCSB Data API."""
    return StructureHit(
        kind="experimental",
        identifier=identifier,
        method=method,
        resolution_a=resolution_a,
        chains=["A"],
        title=f"PDB entry {identifier}",
        url=RCSB_1OGS_FILE_URL,
        file_format=file_format,
        version=version,
    )


class FakeStore:
    """Stand-in for `StructureFileStore`: hands back a file the test wrote, and records every call.

    Geometry never gets to choose a path with this either: the test fixes the file, the code under test
    still asks for it by `kind` + `identifier`, and `calls` proves what it asked for.
    """

    def __init__(self, hit: StructureHit, path: Any) -> None:
        self.hit = hit
        self.path = path
        self.calls: list[dict[str, Any]] = []

    def resolve(
        self, kind: str, identifier: str, *, uniprot_id: str | None = None
    ) -> tuple[StructureHit, Any]:
        self.calls.append({"kind": kind, "identifier": identifier, "uniprot_id": uniprot_id})
        return self.hit, self.path


class RefusingStore:
    """A store that fails the test if anything asks it for coordinates (nothing may be measured)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def resolve(
        self, kind: str, identifier: str, *, uniprot_id: str | None = None
    ) -> tuple[StructureHit, Any]:
        self.calls.append({"kind": kind, "identifier": identifier, "uniprot_id": uniprot_id})
        raise AssertionError("a coordinate file was fetched when nothing should have been measured")


@pytest.fixture
def store(tmp_path: Any) -> Callable[..., FakeStore]:
    """Factory: store(models, kind=..., **hit_kwargs) -> FakeStore holding a written coordinate file."""
    counter = count()

    def _make(models: Sequence[c.Model], *, kind: str = "predicted", **hit_kwargs: Any) -> FakeStore:
        hit = predicted_hit(**hit_kwargs) if kind == "predicted" else experimental_hit(**hit_kwargs)
        suffix = ".pdb" if hit.file_format == "pdb" else ".cif"
        path = tmp_path / f"coords{next(counter)}{suffix}"
        path.write_text(c.text_for(models, hit.file_format), encoding="utf-8")
        return FakeStore(hit, path)

    return _make


def seed_geometry(api: Api) -> Api:
    """Give the seeded GBA1 fixtures real atoms: an AlphaFold PDB file and a two-chain 1OGS mmCIF."""
    api.uniprot_json[h.GBA_ID] = h.uniprot_entry(
        GBA_SEQUENCE_PLUS, version=3, signal_peptide=h.GBA_SIGNAL_PEPTIDE
    )
    # Both chains are gap-free now, so an experimental claim has two copies to measure.
    segments = [
        h.sifts_segment(chain, unp_start=40, unp_end=536, pdb_start=1, author_start=1)
        for chain in ("A", "B")
    ]
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, segments)
    listing = [(61, "TRP", 1.0), (331, "PHE", 1.0), (370, "ASN", 1.0), (461, "TYR", 1.0)]
    for chain in ("A", "B"):
        api.pdbe_residues[("1ogs", chain)] = h.pdbe_residue_listing("1ogs", chain, listing)
    api.afdb[h.GBA_ID] = [
        h.afdb_item(
            AFDB_GBA_ENTRY, pdb_url=AFDB_GBA_PDB_URL, latest_version=6, description="glucosylceramidase"
        )
    ]
    api.afdb[AFDB_GBA_ENTRY] = api.afdb[h.GBA_ID]
    api.files[AFDB_GBA_PDB_URL] = c.pdb_text([{"A": AFDB_CHAIN_A}]).encode("utf-8")
    api.files[RCSB_1OGS_FILE_URL] = c.mmcif_text(
        [{"A": PDB_CHAIN_A, "B": c.shift(PDB_CHAIN_A, dx=40.0)}], block="1OGS"
    ).encode("utf-8")
    return api


@pytest.fixture
def geo_api() -> Api:
    """The `api` fixture plus coordinate files for the AlphaFold model and for 1OGS."""
    return seed_geometry(Api().seed_proteins().seed_gba_structures())


@pytest.fixture
def geo_http(make_http: Callable[..., tuple[StructureHttp, Api]], geo_api: Api) -> StructureHttp:
    """A StructureHttp talking to the seeded Api that also serves coordinates."""
    client, _ = make_http(geo_api)
    return client


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a real socket in these tests fails instead of reaching UniProt, PDBe, AFDB or RCSB."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in a structure test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def make_http(fake_time: FakeTime) -> Callable[..., tuple[StructureHttp, Api]]:
    """Factory: make_http(api=None, **kwargs) -> (StructureHttp, Api).

    Defaults: fake clock and sleep, rng fixed at 0.5 (jitter factor exactly 1, so the backoff schedule is
    the bare exponential), `min_interval_s=0` so only the spacing tests see the rate limiter, no cache.
    """
    created: list[StructureHttp] = []

    def _make(api: Api | None = None, **kwargs: Any) -> tuple[StructureHttp, Api]:
        api = api if api is not None else Api()
        kwargs.setdefault("min_interval_s", 0.0)
        kwargs.setdefault("sleep", fake_time.sleep)
        kwargs.setdefault("clock", fake_time.clock)
        kwargs.setdefault("rng", lambda: 0.5)
        http = StructureHttp(CONTACT, transport=httpx.MockTransport(api), **kwargs)
        created.append(http)
        return http, api

    yield _make
    for client in created:
        client.close()


@pytest.fixture
def api() -> Api:
    """An Api seeded with the three numbering fixtures and the GBA1 structures."""
    return Api().seed_proteins().seed_gba_structures()


@pytest.fixture
def http(make_http: Callable[..., tuple[StructureHttp, Api]], api: Api) -> StructureHttp:
    """A StructureHttp talking to the seeded Api."""
    client, _ = make_http(api)
    return client


@pytest.fixture
def cache(tmp_path: Any) -> ResponseCache:
    return ResponseCache(tmp_path / "api-cache")


def content_of(result: Any) -> Any:
    """The parsed JSON a tool put in front of the model."""
    return json.loads(result.content)
