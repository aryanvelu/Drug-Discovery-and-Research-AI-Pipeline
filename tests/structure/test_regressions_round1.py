"""Regression tests for the wave 5 round 1 review fix in `structure.sources` (UniProt double gzip).

UniProt answers a request whose Accept-Encoding is exactly "gzip" with a body gzipped TWICE while declaring
`content-encoding: gzip` once (seen live 2026-11-03), so httpx decodes one layer and is left with gzip bytes
where JSON or FASTA should be. The fix lets httpx send its own Accept-Encoding. The mock below reproduces
UniProt's behaviour exactly, so if anyone puts a bare `Accept-Encoding: gzip` back, these tests fail.

No network: every request goes through httpx.MockTransport (the conftest also blocks real sockets).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.llm.errors import LLMBadRequestError
from bioagents.structure.sources import StructureHttp, fetch_protein

from . import helpers as h
from .conftest import CONTACT

UNIPROT_HOST = "rest.uniprot.org"
RELEASE = "2026_04"
AFDB_FILE_URL = "https://alphafold.ebi.ac.uk/files/AF-P02649-F1-model_v6.cif"
CIF = b"data_AF-P02649-F1\n#\n"


def _bare_gzip(request: httpx.Request) -> bool:
    """True when the request's Accept-Encoding is exactly "gzip" (stripped, lower-cased)."""
    value = request.headers.get("accept-encoding")
    return value is not None and value.strip().lower() == "gzip"


class DoubleGzipUniProt:
    """UniProt as seen live: a bare "gzip" Accept-Encoding gets a doubly gzipped body, anything else once."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {
            h.APOE_ID: h.uniprot_entry(h.APOE_SEQUENCE, version=1, signal_peptide=h.APOE_SIGNAL_PEPTIDE),
            h.TAU_ID: h.uniprot_entry(
                h.TAU_SEQUENCE, version=5, isoforms=[h.TAU_ISOFORM_ID], displayed_isoform=f"{h.TAU_ID}-1"
            ),
        }
        self.fastas: dict[str, str] = {h.TAU_ISOFORM_ID: h.TAU_ISOFORM_SEQUENCE}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host, tail = request.url.host, request.url.path.rsplit("/", 1)[-1]
        if host == UNIPROT_HOST and tail.endswith(".json") and tail[:-5].upper() in self.entries:
            body = json.dumps(self.entries[tail[:-5].upper()]).encode("utf-8")
            content_type = "application/json"
        elif host == UNIPROT_HOST and tail.endswith(".fasta") and tail[:-6].upper() in self.fastas:
            body = h.fasta(tail[:-6], self.fastas[tail[:-6].upper()]).encode("utf-8")
            content_type = "text/plain"
        elif str(request.url) == AFDB_FILE_URL:
            return httpx.Response(200, content=CIF, headers={"content-type": "chemical/x-cif"})
        else:
            return httpx.Response(404, text="Not found")
        payload = gzip.compress(gzip.compress(body)) if _bare_gzip(request) else gzip.compress(body)
        return httpx.Response(
            200,
            content=payload,
            headers={"content-encoding": "gzip", "content-type": content_type, "x-uniprot-release": RELEASE},
        )

    def uniprot_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == UNIPROT_HOST]


@pytest.fixture
def uniprot() -> DoubleGzipUniProt:
    return DoubleGzipUniProt()


def test_canonical_entry_parses_despite_double_gzip_server(make_http, uniprot):
    http, _ = make_http(uniprot)
    protein = fetch_protein(http, "P02649")
    assert protein.uniprot_id == "P02649"
    assert protein.sequence == h.APOE_SEQUENCE
    assert protein.release == RELEASE
    assert protein.sequence_version == 1
    assert protein.signal_peptide_end == h.APOE_SIGNAL_PEPTIDE


def test_isoform_fasta_path_parses_despite_double_gzip_server(make_http, uniprot):
    http, _ = make_http(uniprot)
    protein = fetch_protein(http, "P10636-8")
    assert protein.uniprot_id == "P10636-8"
    assert protein.sequence == h.TAU_ISOFORM_SEQUENCE
    assert len(protein.sequence) == 441 and protein.sequence[300] == "P"
    assert protein.release == RELEASE
    assert protein.signal_peptide_end is None
    paths = [r.url.path for r in uniprot.uniprot_requests()]
    assert paths == ["/uniprotkb/P10636.json", "/uniprotkb/P10636-8.fasta"]


def test_outgoing_uniprot_requests_never_send_bare_gzip_accept_encoding(make_http, uniprot):
    http, _ = make_http(uniprot)
    fetch_protein(http, "P02649")
    fetch_protein(http, "P10636-8")
    sent = uniprot.uniprot_requests()
    assert len(sent) == 3  # P02649.json, P10636.json, P10636-8.fasta
    for request in sent:
        assert not _bare_gzip(request), request.headers.get("accept-encoding")


def test_the_mock_really_breaks_a_bare_gzip_client(uniprot):
    """Control: a client that does send exactly "Accept-Encoding: gzip" gets gzip bytes instead of JSON.

    This shows the mock discriminates, so the tests above are not passing by accident.
    """
    client = httpx.Client(transport=httpx.MockTransport(uniprot), headers={"Accept-Encoding": "gzip"})
    http = StructureHttp(CONTACT, client=client, min_interval_s=0.0, sleep=lambda s: None)
    try:
        with pytest.raises(LLMBadRequestError):
            fetch_protein(http, "P02649")
    finally:
        http.close()


def test_descriptive_user_agent_still_sent_to_alphafold_file_url(make_http, uniprot, tmp_path: Path):
    http, _ = make_http(uniprot)
    written = http.download(AFDB_FILE_URL, tmp_path / "model.cif")
    assert written == len(CIF)
    afdb = [r for r in uniprot.requests if str(r.url) == AFDB_FILE_URL]
    assert len(afdb) == 1
    agent = afdb[0].headers.get("user-agent", "")
    assert f"mailto:{CONTACT}" in agent
    assert agent == http.user_agent
    assert not agent.lower().startswith("python-httpx")


def test_descriptive_user_agent_also_sent_to_uniprot(make_http, uniprot):
    http, _ = make_http(uniprot)
    fetch_protein(http, "P02649")
    for request in uniprot.uniprot_requests():
        assert f"mailto:{CONTACT}" in request.headers.get("user-agent", "")
