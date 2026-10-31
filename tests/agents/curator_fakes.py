"""An in-memory stand-in for the dossier side of Postgres, for curator tests that need no database.

It understands only the statements `bioagents.agents.curator` and `bioagents.dossier.store` issue,
recognised by a distinctive fragment of each one, and it models transactions, so
"the finding, its chunk and its edges commit together or not at all" can be checked without Postgres.
An unexpected statement is an AssertionError, so the fake cannot silently drift from the real SQL
(the real SQL is covered by the `db`-marked tests in tests/dossier/ and tests/agents/test_curator.py).

It also enforces the few database rules the curator depends on, so a test cannot "pass" on a row
Postgres would refuse: run ids must be UUIDs, the gene must exist, cited rows must exist, a literature
finding has citations and no chunk, and any other tier has a chunk.

Nothing here touches the network, a database or an API key.
"""
from __future__ import annotations

import copy
import uuid
from typing import Any

# A copy of the three genes these tests need, as migration 0002/0003 seed them.
GENES: dict[str, dict[str, Any]] = {
    "HGNC:613": {
        "hgnc_id": "HGNC:613", "symbol": "APOE", "ensembl_id": "ENSG00000130203", "uniprot_id": "P02649",
        "name": "apolipoprotein E", "aliases": ["ApoE", "apolipoprotein E", "APOE4", "ApoE4"],
    },
    "HGNC:11138": {
        "hgnc_id": "HGNC:11138", "symbol": "SNCA", "ensembl_id": "ENSG00000145335", "uniprot_id": "P37840",
        "name": "synuclein alpha", "aliases": ["alpha-synuclein", "α-synuclein"],
    },
    "HGNC:6893": {
        "hgnc_id": "HGNC:6893", "symbol": "MAPT", "ensembl_id": "ENSG00000186868", "uniprot_id": "P10636",
        "name": "microtubule associated protein tau", "aliases": ["tau protein"],
    },
}

APOE = "HGNC:613"
SNCA = "HGNC:11138"
MAPT = "HGNC:6893"


class FakeDBError(Exception):
    """Stands in for a psycopg error: the curator must turn it into a rejection, not let it escape."""


def _unwrap(value: Any) -> Any:
    """psycopg wraps JSON in Jsonb and vectors in Vector; the fake stores the plain Python value."""
    if hasattr(value, "obj"):
        return value.obj
    if hasattr(value, "to_list"):
        return list(value.to_list())
    return value


class FakeDossierDB:
    """The rows the curator can see and write."""

    def __init__(self) -> None:
        self.genes: dict[str, dict[str, Any]] = copy.deepcopy(GENES)
        self.runs: list[str] = []
        self.documents: dict[int, dict[str, Any]] = {}
        self.chunks: dict[int, dict[str, Any]] = {}
        self.citations: dict[int, dict[str, Any]] = {}
        self.findings: dict[int, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self._next: dict[str, int] = {"document": 1, "chunk": 1, "citation": 1, "finding": 1, "edge": 1}

    # -- seeding -----------------------------------------------------------
    def next_id(self, kind: str) -> int:
        value = self._next[kind]
        self._next[kind] = value + 1
        return value

    def add_run(self) -> str:
        run_id = str(uuid.uuid4())
        self.runs.append(run_id)
        return run_id

    def add_document(self, *, source: str = "pubmed", title: str = "A paper", pub_year: int = 2023) -> int:
        document_id = self.next_id("document")
        self.documents[document_id] = {"id": document_id, "source": source, "title": title, "pub_year": pub_year}
        return document_id

    def add_chunk(
        self,
        document_id: int,
        *,
        evidence_tier: str = "literature",
        gene_ids: tuple[str, ...] = (APOE,),
        text: str = "APOE is expressed in astrocytes throughout the cortex.",
        chunk_index: int | None = None,
        section: str = "abstract",
        embedding: Any = None,
        token_count: int | None = None,
    ) -> int:
        chunk_id = self.next_id("chunk")
        if chunk_index is None:
            siblings = [c["chunk_index"] for c in self.chunks.values() if c["document_id"] == document_id]
            chunk_index = max(siblings, default=-1) + 1
        self.chunks[chunk_id] = {
            "id": chunk_id, "document_id": document_id, "chunk_index": chunk_index, "section": section,
            "text": text, "evidence_tier": evidence_tier, "gene_ids": list(gene_ids),
            "embedding": embedding, "token_count": token_count,
        }
        return chunk_id

    def add_citation(
        self,
        run_id: str,
        document_id: int,
        *,
        chunk_id: int | None = None,
        kind: str = "quote",
        claim: str = "APOE is expressed in astrocytes.",
        quote: str | None = "expressed in astrocytes",
    ) -> int:
        citation_id = self.next_id("citation")
        self.citations[citation_id] = {
            "id": citation_id, "run_id": run_id, "document_id": document_id, "chunk_id": chunk_id,
            "kind": kind, "claim": claim, "quote": quote,
        }
        return citation_id

    # -- transaction model -------------------------------------------------
    def snapshot(self) -> Any:
        return copy.deepcopy((self.documents, self.chunks, self.citations, self.findings, self.edges, self._next))

    def restore(self, snap: Any) -> None:
        documents, chunks, citations, findings, edges, next_ids = copy.deepcopy(snap)
        self.documents = documents
        self.chunks = chunks
        self.citations = citations
        self.findings = findings
        self.edges = edges
        self._next = next_ids

    # -- what the tests look at --------------------------------------------
    def agent_documents(self) -> list[dict[str, Any]]:
        return [doc for doc in self.documents.values() if doc["source"] == "agent"]

    def chunks_of(self, document_id: int) -> list[dict[str, Any]]:
        return sorted(
            (c for c in self.chunks.values() if c["document_id"] == document_id),
            key=lambda c: c["chunk_index"],
        )

    def edges_of(self, finding_id: int) -> list[dict[str, Any]]:
        return [edge for edge in self.edges if edge["finding_id"] == finding_id]


class _Transaction:
    def __init__(self, conn: FakeDossierConn) -> None:
        self._conn = conn

    def __enter__(self) -> _Transaction:
        self._conn._snapshots.append(self._conn.db.snapshot())
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        snapshot = self._conn._snapshots.pop()
        if exc_type is not None:
            self._conn.db.restore(snapshot)
            self._conn.events.append("rollback")
        else:
            self._conn.events.append("commit")
        return False


class FakeCursor:
    def __init__(self, conn: FakeDossierConn) -> None:
        self._conn = conn
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: Any, params: Any = None) -> None:
        self._rows = self._conn._run(sql, params)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class FakeDossierConn:
    """A connection shaped like psycopg's: `cursor()`, `transaction()`, `commit()`, `closed`, `broken`.

    `fail_on` is a fragment of a statement that must fail with `error`; with `break_connection` the
    failure also marks the connection broken, which is the one case `curate` is allowed to re-raise.
    """

    def __init__(
        self,
        db: FakeDossierDB,
        *,
        fail_on: str | None = None,
        error: BaseException | None = None,
        break_connection: bool = False,
    ) -> None:
        self.db = db
        self.closed = False
        self.broken = False
        self.events: list[str] = []
        self.statements: list[str] = []
        self.fail_on = fail_on
        self.error = error or FakeDBError("simulated database failure")
        self.break_connection = break_connection
        self._snapshots: list[Any] = []

    # -- psycopg surface ---------------------------------------------------
    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def transaction(self) -> _Transaction:
        return _Transaction(self)

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")

    def close(self) -> None:
        self.closed = True

    # -- statement handling ------------------------------------------------
    def _run(self, sql: Any, params: Any) -> list[dict[str, Any]]:
        text = " ".join(str(sql).split())
        self.statements.append(text)
        if self.fail_on is not None and self.fail_on in text:
            if self.break_connection:
                self.broken = True
            raise self.error
        return self._dispatch(text, params)

    def _dispatch(self, text: str, params: Any) -> list[dict[str, Any]]:  # noqa: C901, PLR0911, PLR0912
        db = self.db
        if "pg_advisory_xact_lock" in text:
            return [{"pg_advisory_xact_lock": None}]

        if "match_rank" in text and "FROM genes" in text:
            term = params["term"]
            rows = []
            for gene in db.genes.values():
                if gene["hgnc_id"] == term:
                    rank = 0
                elif gene["ensembl_id"] == term:
                    rank = 1
                elif gene["symbol"] == term:
                    rank = 2
                elif term in gene["aliases"]:
                    rank = 3
                else:
                    continue
                rows.append({**gene, "match_rank": rank})
            rows.sort(key=lambda row: (row["match_rank"], row["hgnc_id"]))
            return rows

        if "FROM runs WHERE id" in text:
            return [{"found": 1}] if str(params["id"]) in db.runs else []

        if "FROM citations c" in text:
            rows = []
            for citation_id in params["ids"]:
                citation = db.citations.get(citation_id)
                if citation is None:
                    continue
                chunk = db.chunks.get(citation["chunk_id"]) if citation["chunk_id"] else None
                rows.append({
                    "id": citation_id,
                    "evidence_tier": chunk["evidence_tier"] if chunk else None,
                    # The curator reads the cited chunk's gene tags, to refuse a finding filed under a gene its
                    # evidence never mentions (contract 12.7). A metadata citation has no chunk, so no tags.
                    "gene_ids": list(chunk["gene_ids"]) if chunk else None,
                    "source": db.documents[citation["document_id"]]["source"],
                })
            return rows

        if "SELECT hgnc_id FROM genes WHERE hgnc_id = ANY" in text:
            return [{"hgnc_id": gene_id} for gene_id in params["ids"] if gene_id in db.genes]

        if "SELECT citation_ids FROM dossier_findings" in text:
            return [
                {"citation_ids": list(finding["citation_ids"])}
                for finding in db.findings.values()
                if finding["hgnc_id"] == params["hgnc_id"]
                and finding["statement"] == params["statement"]
                and finding["source_agent"] == params["agent"]
            ]

        if text.startswith("SELECT id FROM documents WHERE source = 'agent'"):
            return [{"id": doc["id"]} for doc in db.agent_documents() if doc["title"] == params["title"]]

        if text.startswith("INSERT INTO documents"):
            title = params["title"]
            if any(doc["title"] == title for doc in db.agent_documents()):
                raise FakeDBError("duplicate key value violates documents_agent_one_per_title")
            return [{"id": db.add_document(source="agent", title=title, pub_year=params["year"])}]

        if text.startswith("INSERT INTO chunks"):
            if params["tier"] == "literature":
                raise FakeDBError("a dossier document cannot hold literature chunks")
            chunk_id = db.add_chunk(
                params["doc"], evidence_tier=params["tier"], gene_ids=tuple(params["genes"]),
                text=params["text"], section="other", embedding=_unwrap(params["embedding"]),
                token_count=params["tokens"],
            )
            return [{"id": chunk_id}]

        if text.startswith("INSERT INTO dossier_findings"):
            return [{"id": self._insert_finding(params)}]

        if text.startswith("INSERT INTO graph_edges"):
            subject_type, subject_id, predicate, object_type, object_id, finding_id = params
            if finding_id not in db.findings:
                raise FakeDBError("graph_edges.finding_id violates its foreign key")
            db.edges.append({
                "id": db.next_id("edge"), "subject_type": subject_type, "subject_id": subject_id,
                "predicate": predicate, "object_type": object_type, "object_id": object_id,
                "finding_id": finding_id,
            })
            return []

        raise AssertionError(f"FakeDossierConn got an unexpected statement: {text}")

    def _insert_finding(self, params: Any) -> int:
        db = self.db
        (hgnc_id, kind, evidence_tier, statement, payload, source_agent, run_id,
         provenance, citation_ids, chunk_id) = params
        try:
            uuid.UUID(str(run_id))
        except (ValueError, AttributeError, TypeError):
            raise FakeDBError(f"invalid input syntax for type uuid: {run_id!r}") from None
        if hgnc_id not in db.genes:
            raise FakeDBError("dossier_findings.hgnc_id violates its foreign key")
        if str(run_id) not in db.runs:
            raise FakeDBError("dossier_findings.run_id violates its foreign key")
        if evidence_tier == "literature":
            if chunk_id is not None or not citation_ids:
                raise FakeDBError("dossier_findings_tier_evidence violated")
        elif chunk_id is None:
            raise FakeDBError("dossier_findings_tier_evidence violated")
        if chunk_id is not None:
            chunk = db.chunks.get(chunk_id)
            document = db.documents.get(chunk["document_id"]) if chunk else None
            if chunk is None or chunk["evidence_tier"] != evidence_tier or document["source"] != "agent":
                raise FakeDBError("finding chunk must be a write-back chunk of the same evidence tier")
        for citation_id in citation_ids:
            if citation_id not in db.citations:
                raise FakeDBError("citation_ids must exist")
        finding_id = db.next_id("finding")
        db.findings[finding_id] = {
            "id": finding_id, "hgnc_id": hgnc_id, "kind": kind, "evidence_tier": evidence_tier,
            "statement": statement, "payload": _unwrap(payload), "source_agent": source_agent,
            "run_id": str(run_id), "provenance": _unwrap(provenance),
            "citation_ids": list(citation_ids), "chunk_id": chunk_id,
        }
        return finding_id
