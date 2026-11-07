"""Offline doubles for agent 13's agentic layer (`agents/pathway_analyst.py`, contract 18.5).

Nothing here touches the network, a database, a real model or a real key. The edges are:

* `FakeLLMClient` for the model (scripted; every request recorded) - from `tests.agents.wave6_fakes`;
* `FakeConnectionFactory` from `tests.retrieval.helpers` for Postgres, so every statement the run executes
  is recorded and can be asserted *against* (no INSERT, nothing naming `dossier_findings`);
* `httpx.MockTransport` behind the **real** Reactome and STRING clients, so the host allow-lists, the
  version pinning, the rate spacing and the 404 handling are the live code paths;
* HGNC identity is monkeypatched (`pathways.tools.resolve_gene_identity`), because resolution itself is
  tested in `tests/genomics/test_ids.py`.

The tool bodies are the real ones: what is under test here is the layer above them - the citation guard,
the number check, the tiers, the wording rules, the findings and the loop.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
import pytest

from bioagents.agents import pathway_analyst as pa
from bioagents.config import Settings
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.fake import FakeLLMClient
from bioagents.pathways import tools as pt
from bioagents.pathways.enrich import reactome_analysis_client
from bioagents.pathways.string_db import string_http_client
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger

from tests.agents.wave6_fakes import call, done, turn
from tests.genomics.helpers import Router, json_response, text_response
from tests.pathways.payloads import (
    ANALYSIS_ROUTE,
    ENRICHMENT_ROUTE,
    MAPPING_ROUTE,
    PARTNERS_ROUTE,
    PLATELET_NAME,
    PLATELET_ST_ID,
    RELEASE,
    RESOLVE_ROUTE,
    VERSION_ROUTE,
    analysis_body,
    analysis_pathway,
    mixed_enrichment_body,
)
from tests.pathways.test_reactome import pathway_record
from tests.pathways.test_string_db import LRRK2_ID, SNCA_ID, live_row, string_ids_handler
from tests.retrieval.helpers import FakeConnectionFactory, make_row, search_responder

QUESTION = "What pathway and network context does Reactome and STRING hold for APP?"

APP_UNIPROT = "P05067"
APP_HGNC = "HGNC:620"

IDENTITIES: dict[str, GeneIdentity] = {
    "APP": GeneIdentity(hgnc_id=APP_HGNC, symbol="APP", ensembl_id="ENSG00000142192",
                        uniprot_ids=[APP_UNIPROT], entrez_id="351"),
    "LRRK2": GeneIdentity(hgnc_id="HGNC:18618", symbol="LRRK2", ensembl_id="ENSG00000188906",
                          uniprot_ids=["Q5S007"], entrez_id="120892"),
    "SNCA": GeneIdentity(hgnc_id="HGNC:11138", symbol="SNCA", ensembl_id="ENSG00000145335",
                         uniprot_ids=["P37840"], entrez_id="6622"),
    "MAPT": GeneIdentity(hgnc_id="HGNC:6893", symbol="MAPT", ensembl_id="ENSG00000186868",
                         uniprot_ids=["P10636"], entrez_id="4137"),
}
STRING_MAP = {"APP": "9606.ENSP00000284981", "LRRK2": LRRK2_ID, "SNCA": SNCA_ID,
              "MAPT": "9606.ENSP00000340820"}

# One retrieved chunk, with a quotable sentence that carries no banned word.
CHUNK_TEXT = (
    "Microglial expression of this receptor was measured in post-mortem cortex from thirty donors, and the "
    "authors report an association with disease stage in their cohort."
)
QUOTE = "an association with disease stage in their cohort"


def reactome_routes(**extra: Any) -> dict[str, Any]:
    """Reactome's release, the UniProt pathway mapping and the analysis POST."""
    table: dict[str, Any] = {
        VERSION_ROUTE: text_response(RELEASE),
        MAPPING_ROUTE: json_response(
            [
                pathway_record(),
                pathway_record(st_id="R-HSA-109582", display_name="Hemostasis"),
            ]
        ),
        ANALYSIS_ROUTE: json_response(analysis_body([analysis_pathway(fdr=0.001)], pathways_found=125)),
    }
    table.update(extra)
    return table


def string_routes(**extra: Any) -> dict[str, Any]:
    """STRING's id resolution, its partners (the live LRRK2-SNCA row) and its enrichment."""
    table: dict[str, Any] = {
        RESOLVE_ROUTE: string_ids_handler(STRING_MAP),
        PARTNERS_ROUTE: json_response([live_row()]),
        ENRICHMENT_ROUTE: json_response(mixed_enrichment_body()),
    }
    table.update(extra)
    return table


class Run:
    """One `analyse_pathways` call with a scripted model, canned Reactome/STRING and a fake database."""

    def __init__(
        self,
        script: Sequence[Any],
        *,
        monkeypatch: pytest.MonkeyPatch,
        reactome: Mapping[str, Any] | None = None,
        string: Mapping[str, Any] | None = None,
        identities: Mapping[str, GeneIdentity] | None = None,
        rows: list[dict[str, Any]] | None = None,
        query: str = QUESTION,
        settings: Settings | None = None,
        logger: Any = "default",
        llm: Any = None,
        conn_error: BaseException | None = None,
    ) -> None:
        table = dict(IDENTITIES if identities is None else identities)
        self.resolved: list[str] = []

        def resolve(_http: Any, term: str, **_kw: Any) -> GeneIdentity | None:
            self.resolved.append(str(term))
            return table.get(str(term).upper())

        monkeypatch.setattr(pt, "resolve_gene_identity", resolve)

        self.reactome_router = Router(dict(reactome) if reactome is not None else reactome_routes())
        self.string_router = Router(dict(string) if string is not None else string_routes())
        self.reactome_http = reactome_analysis_client(
            None, transport=httpx.MockTransport(self.reactome_router), min_interval_s=0.0,
            sleep=lambda _seconds: None, rng=lambda: 0.5,
        )
        self.string_http = string_http_client(
            None, transport=httpx.MockTransport(self.string_router), min_interval_s=0.0,
            sleep=lambda _seconds: None, rng=lambda: 0.5,
        )
        self.script = list(script)
        self.fake = FakeLLMClient(list(script))
        self.llm = llm if llm is not None else self.fake
        hits = [make_row(1, text=CHUNK_TEXT)] if rows is None else rows
        self.factory = FakeConnectionFactory(
            search_responder(vector_rows=list(hits)), execute_error=conn_error
        )
        self.session = RetrievalSession()
        self.sink = MemorySink()
        # `logger=None` is passed through on purpose, so the "no logger given" path can be tested.
        self.logger = StepLogger("agent13-run", [self.sink]) if logger == "default" else logger
        try:
            self.report = pa.analyse_pathways(
                self.llm,
                self.factory,
                FakeEmbedder(),
                self.reactome_http,
                self.string_http,
                object(),
                query,
                settings=settings or Settings(),
                session=self.session,
                logger=self.logger,
            )
        finally:
            self.reactome_http.close()
            self.string_http.close()

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    @property
    def statements_executed(self) -> list[str]:
        """Every SQL statement the whole run executed, in order."""
        return [sql for conn in self.factory.connections for sql, _ in conn.executed]

    def blocks(self) -> list[dict[str, Any]]:
        """The tool_result blocks the model was sent (needs one LLM call after the last tool call)."""
        found: list[dict[str, Any]] = []
        for request in self.requests:
            for message in request.messages:
                if message.role == "user" and isinstance(message.content, list):
                    found.extend(b for b in message.content if b.get("type") == "tool_result")
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for block in found:
            key = str(block.get("tool_use_id"))
            if key not in seen:
                seen.add(key)
                unique.append(block)
        return unique

    def last_submission(self) -> dict[str, Any]:
        """The payload of the last `submit_report` result the model was handed."""
        submissions = [
            json.loads(block["content"])
            for block in self.blocks()
            if block["is_error"] is False and "accepted" in block["content"]
        ]
        assert submissions, "the run never got a submit_report result"
        return submissions[-1]

    def failures(self) -> list[str]:
        """The guard's complaints about the last submission (asserting it was rejected)."""
        payload = self.last_submission()
        assert payload["accepted"] is False, payload
        assert payload["failures"]
        return [str(failure) for failure in payload["failures"]]


# ------------------------------------------------------------------ the model's turns, as helpers


def search(query: str = "APP pathway roles", **extra: Any) -> Any:
    return call("vector_search", query=query, **extra)


def memberships(gene: str = "APP") -> Any:
    return call("reactome_pathways_for_gene", gene=gene)


def neighbours(genes: Sequence[str] = ("LRRK2", "SNCA"), score: int = 700, limit: int = 20) -> Any:
    return call("string_neighbours", genes=list(genes), required_score=score, limit=limit)


def resolve(genes: Sequence[str] = ("LRRK2", "SNCA")) -> Any:
    return call("string_resolve", genes=list(genes))


def string_enrichment(
    genes: Sequence[str] = ("APP", "LRRK2", "SNCA"),
    background: Sequence[str] = (),
    from_de: bool = False,
) -> Any:
    return call(
        "string_enrichment", genes=list(genes), background_genes=list(background),
        genes_from_differential_expression=from_de,
    )


def reactome_enrichment(genes: Sequence[str] = ("APP", "LRRK2", "SNCA"), from_de: bool = False) -> Any:
    return call(
        "reactome_overrepresentation", genes=list(genes), genes_from_differential_expression=from_de
    )


def metrics(top_n: int = 10) -> Any:
    return call("network_metrics", top_n=top_n)


def statement(
    text: str,
    *,
    tool: str = "reactome_pathways_for_gene",
    reference_id: str = PLATELET_ST_ID,
    tier: str = "database",
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "statement": text,
        "source_tool": tool,
        "reference_id": reference_id,
        "evidence_tier": tier,
    }
    if citations is not None:
        body["citations"] = citations
    return body


def submit(
    status: str = "ok",
    *,
    pathway_statements: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    message: str = "Scope: Reactome and STRING only, research use.",
) -> Any:
    return call(
        "submit_report",
        status=status,
        message=message,
        claims=claims or [],
        pathway_statements=pathway_statements if pathway_statements is not None else [MEMBERSHIP_STATEMENT],
    )


def quote_cite(chunk_id: int = 1, quote: str = QUOTE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": quote}


def metadata_cite(document_id: int = 101, field: str = "pub_year", value: str = "2023") -> dict[str, Any]:
    return {"kind": "metadata", "document_id": document_id, "field": field, "value": value}


# --------------------------------------------------------------------- statements that must pass

MEMBERSHIP_TEXT = (
    f"Reactome v{RELEASE} lists UniProt {APP_UNIPROT} in {PLATELET_ST_ID} (\"{PLATELET_NAME}\"). A "
    "membership is not a mechanism."
)
MEMBERSHIP_STATEMENT = statement(MEMBERSHIP_TEXT)

EDGE_TEXT = (
    "STRING v12.5 scores the LRRK2-SNCA association at 0.986 combined, from experiments 0.802 and text "
    "mining 0.93; STRING carries it mainly by text mining (co-mention in papers), so it is not a "
    "probability of physical binding."
)
EDGE_STATEMENT = statement(
    EDGE_TEXT, tool="string_neighbours", reference_id="LRRK2", tier="database"
)

ENRICHMENT_TEXT = (
    "STRING v12.5 reports GO:0061900 as enriched in the submitted gene list at FDR 0.00031 (raw p "
    "1.07e-06); this is a statistic over the list that was submitted."
)
ENRICHMENT_STATEMENT = statement(
    ENRICHMENT_TEXT, tool="string_enrichment", reference_id="GO:0061900",
    tier="computational_prediction",
)

METRIC_TEXT = (
    "In the STRING v12.5 subgraph this run retrieved, LRRK2 has degree 1 with weighted degree 0.986 and "
    "local clustering 0; STRING has hub and literature bias, so degree partly measures how well studied a "
    "protein is."
)
METRIC_STATEMENT = statement(
    METRIC_TEXT, tool="network_metrics", reference_id="LRRK2", tier="computational_prediction"
)

CLAIM_TEXT = "One retrieved paper describes an association between microglial expression and disease stage."
CLAIM = {"statement": CLAIM_TEXT, "citations": [quote_cite()]}


def full_script(
    *,
    status: str = "ok",
    pathway_statements: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    message: str = "Scope: Reactome and STRING only, research use.",
) -> list[Any]:
    """Retrieve, read the dossier, list memberships, pull edges, enrich, measure, retrieve again, submit."""
    return [
        turn(search()),
        turn(memberships()),
        turn(neighbours()),
        turn(string_enrichment()),
        turn(metrics()),
        turn(search("papers on the top pathways")),
        turn(
            submit(
                status,
                pathway_statements=pathway_statements,
                claims=claims,
                message=message,
            )
        ),
        done(),
    ]


def accepted_run(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> Run:
    """The happy path: four checked statements, one cited literature claim, accepted."""
    return Run(
        full_script(
            pathway_statements=[
                MEMBERSHIP_STATEMENT, EDGE_STATEMENT, ENRICHMENT_STATEMENT, METRIC_STATEMENT
            ],
            claims=[CLAIM],
        ),
        monkeypatch=monkeypatch,
        **kwargs,
    )


def rejecting_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pathway_statements: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    status: str = "ok",
    message: str = "Scope: Reactome and STRING only, research use.",
    **kwargs: Any,
) -> Run:
    """A run whose single submission is expected to be refused by the guard."""
    return Run(
        full_script(
            status=status, pathway_statements=pathway_statements, claims=claims, message=message
        ),
        monkeypatch=monkeypatch,
        **kwargs,
    )
