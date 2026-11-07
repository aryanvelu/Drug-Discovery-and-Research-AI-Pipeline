"""Agent 4, the dossier curator: code, no LLM, and the only writer of the dossier (docs/CONTRACT.md section 12.5)."""
from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pgvector import Vector
from psycopg import Connection
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bioagents.agents.claims import CitedAnswer, Edge, Entity, Finding, Provenance, VerifiedClaim
from bioagents.config import EMBEDDING_DIM
from bioagents.dossier.store import insert_edges, insert_finding, insert_gene, resolve_gene
from bioagents.genomics.ids import UNIPROT_PATTERN
from bioagents.retrieval.embedder import Embedder
from bioagents.tools.evidence import QUOTED_SPAN_RE, span_is_evidence

logger = logging.getLogger(__name__)

_MAX_BIGINT = 2**63 - 1
_HGNC_RE = re.compile(r"^HGNC:[0-9]+$")
# Gene registration (contract 18.43.4). Unversioned Ensembl gene id: the genes table never holds a version.
_ENSEMBL_GENE_RE = re.compile(r"^ENSG[0-9]{11}$")
_ENSEMBL_VERSION_RE = re.compile(r"^(ENSG[0-9]{11})\.[0-9]+$")
_UNIPROT_RE = re.compile(UNIPROT_PATTERN)  # UniProtKB accession, imported from genomics/ids.py (18.45)
# HGNC symbols are letters, digits, hyphens and the odd '@', '.' or '_'; anything else is not a symbol.
_SYMBOL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9@._-]{0,63}$")
_MAX_GENE_NAME_CHARS = 400
# Contract 12.7: word stems, so "confirmed", "proven" and "validation" cannot present a prediction as fact.
_FORBIDDEN_CLAIM_RE = re.compile(
    r"\b(?:prov(?:e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*)\b", re.IGNORECASE
)
_UNPROVEN_TIERS = frozenset({"computational_prediction", "database"})  # neither tier is established fact (12.7)
_PUBMED_URL_RE = re.compile(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/([0-9]+)/?$")
_KEY_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Payload key words that count as a structure confidence metric (research/01-structure-and-variants.md).
_PREDICTION_METRICS = frozenset({"plddt", "iplddt", "pae", "iptm", "ptm", "ipsae", "pdockq"})
_EXPERIMENTAL_METRICS = frozenset({"resolution"})  # says nothing about a predicted model, so not for that tier

_APOSTROPHE_S = r"(?:['’]?s)?"
_SCOPE_DISEASES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("alzheimers_disease", re.compile(rf"(?<!non-)\bAlzheimer{_APOSTROPHE_S}\b", re.IGNORECASE)),
    ("parkinsons_disease", re.compile(rf"(?<!non-)\bParkinson{_APOSTROPHE_S}\b", re.IGNORECASE)),
    ("huntingtons_disease", re.compile(rf"(?<!non-)\bHuntington{_APOSTROPHE_S}\b", re.IGNORECASE)),
    # "ALS" is case-sensitive so that the word "als" in a name or foreign phrase does not count.
    ("amyotrophic_lateral_sclerosis", re.compile(r"\bALS\b|(?i:\bamyotrophic lateral sclerosis\b)")),
)


class CurationResult(BaseModel):
    """What one curate call did: IDs of new findings, rejections with reasons, and rows written."""

    accepted: list[int]
    rejected: list[tuple[Finding, str]]
    edges: int
    chunks: int


class VerifiedGene(BaseModel):
    """A gene identity read from HGNC: the only thing that may register a gene in `genes` (contract 18.43.4).

    Built by the caller from a `genomics.ids.GeneIdentity` that HGNC itself returned (never from a symbol in
    model text, never from `Finding.hgnc_id` alone). `source` records where it came from; only "hgnc" exists.
    It carries no aliases: an automatically registered gene is stored symbol only (contract 18.45.1), because
    aliases tag literature chunks and HGNC's are often shared or word-like. Aliases are added only by hand.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["hgnc"]
    hgnc_id: str = Field(pattern=_HGNC_RE.pattern)
    symbol: str = Field(pattern=_SYMBOL_RE.pattern)
    ensembl_id: str
    uniprot_ids: list[str] = []
    # GeneIdentity carries no full name, and `genes.name` is NOT NULL: "" means "not recorded", never a guess.
    name: str = Field(default="", max_length=_MAX_GENE_NAME_CHARS)

    @field_validator("ensembl_id")
    @classmethod
    def _unversioned_ensembl(cls, value: str) -> str:
        """HGNC gives an unversioned id; a versioned one (ENSG...15) is cut to its stable part, anything else refused."""
        text = value.strip()
        versioned = _ENSEMBL_VERSION_RE.fullmatch(text)
        text = versioned.group(1) if versioned else text
        if not _ENSEMBL_GENE_RE.fullmatch(text):
            raise ValueError("ensembl_id must be an Ensembl gene id such as ENSG00000130203")
        return text


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _single_accession(gene: VerifiedGene) -> str | None:
    """The one UniProt accession HGNC lists, or None when it lists none or several (the column holds one)."""
    accessions = {text.strip().upper() for text in gene.uniprot_ids if text and text.strip()}
    if len(accessions) != 1:
        return None
    accession = accessions.pop()
    return accession if _UNIPROT_RE.fullmatch(accession) else None


def _holder_problem(conn: Connection[Any], gene: VerifiedGene) -> str | None:
    """After an insert that did nothing: None when the HGNC id is present, else which other row holds a key."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT hgnc_id, symbol, ensembl_id FROM genes "
            "WHERE hgnc_id = %(id)s OR symbol = %(symbol)s OR ensembl_id = %(ensembl)s ORDER BY hgnc_id",
            {"id": gene.hgnc_id, "symbol": gene.symbol, "ensembl": gene.ensembl_id},
        )
        rows = cur.fetchall()
    if any(row["hgnc_id"] == gene.hgnc_id for row in rows):
        return None
    for row in rows:
        if row["symbol"] == gene.symbol:
            return f"symbol {gene.symbol} already belongs to {row['hgnc_id']} in the gene table"
        if row["ensembl_id"] == gene.ensembl_id:
            return f"Ensembl id {gene.ensembl_id} already belongs to {row['hgnc_id']} in the gene table"
    return "the gene row could not be inserted"


def _insert_verified_gene(conn: Connection[Any], gene: VerifiedGene) -> tuple[str, str | None]:
    """Insert-only registration in its own commit: ("inserted" | "already present", None) or ("refused", why).

    The row is symbol only, `aliases = []` (contract 18.45.1).
    """
    with conn.transaction():
        inserted = insert_gene(
            conn, hgnc_id=gene.hgnc_id, symbol=gene.symbol, ensembl_id=gene.ensembl_id,
            uniprot_id=_single_accession(gene), name=gene.name, aliases=[],
        )
        if inserted:
            return "inserted", None
        problem = _holder_problem(conn, gene)
    return ("refused", problem) if problem else ("already present", None)


def _registration_outcome(
    conn: Connection[Any], hgnc_id: str, offered: VerifiedGene | str | None
) -> tuple[str, str | None]:
    """What registering `hgnc_id` from what the caller offered did: (outcome, reason if refused)."""
    if offered is None:
        return "refused", "no HGNC-verified identity was supplied for it"
    if isinstance(offered, str):
        return "refused", offered  # the caller's own account of why HGNC could not verify it
    if not isinstance(offered, VerifiedGene):
        return "refused", "what was supplied is not an HGNC-verified identity"
    if offered.hgnc_id != hgnc_id:
        return "refused", f"the identity supplied is for {offered.hgnc_id}, not {hgnc_id}"
    return _insert_verified_gene(conn, offered)


def _register_gene(
    conn: Connection[Any], hgnc_id: str, offered: VerifiedGene | str | None, step_logger: Any
) -> str | None:
    """Register one finding's gene if it is unknown and an HGNC identity was offered; None, or why it was not.

    A gene already in the table needs nothing unless a VerifiedGene was offered for it, which is then logged
    as "already present" (the insert never updates a row). Every attempt is logged as a `guard:register_gene` step.
    """
    with conn.transaction():
        known = resolve_gene(conn, hgnc_id)
    if known is not None and known["hgnc_id"] == hgnc_id and not isinstance(offered, VerifiedGene):
        return None  # already registered; a failed lookup elsewhere does not unregister it
    source = offered.source if isinstance(offered, VerifiedGene) else None
    inputs = {"hgnc_id": hgnc_id, "identity_source": source,
              "symbol": offered.symbol if isinstance(offered, VerifiedGene) else None}
    if step_logger is None:
        outcome, reason = _registration_outcome(conn, hgnc_id, offered)
    else:
        with step_logger.timed("guard", "register_gene", inputs) as step:
            outcome, reason = _registration_outcome(conn, hgnc_id, offered)
            step.set_output({"outcome": outcome, "reason": reason})
    logger.info("gene registration %s: %s (source %s)%s", hgnc_id, outcome, source, f": {reason}" if reason else "")
    return reason if outcome == "refused" else None


def _visible(text: str) -> str:
    """The text with invisible format characters removed and look-alikes folded (NFKC)."""
    return unicodedata.normalize("NFKC", "".join(ch for ch in text if unicodedata.category(ch) != "Cf"))


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _folded(value: Any) -> Any:
    """A payload with every string folded by `_visible`, so it compares like the folded statement (18.42.3)."""
    if isinstance(value, str):
        return _visible(value)
    if isinstance(value, dict):
        return {key: _folded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_folded(item) for item in value]
    return value


def _blank_source_labels(statement: str, payload: Any) -> str:
    """The statement with each double-quoted span that is a whole payload string value blanked (contract 18.42.3).

    A verbatim source label (a Reactome pathway name, a ClinVar classification) is the source's wording, not ours.
    The span must EQUAL a string value the producer recorded in the payload, by the one rule of 18.38
    (`span_is_evidence`): no substring, no partial value, provenance and echoed arguments excluded. A quote glued
    to a letter on either side is not blanked, so `"Establish"ed` cannot smuggle `Established` past the check.
    """
    try:
        # Folded like the statement: an unfolded `Ca²⁺` label would no longer equal its own folded span.
        evidence = [json.dumps(_folded(payload), default=str)]
    except (TypeError, ValueError):
        return statement  # an unreadable payload exempts nothing

    def replace(match: re.Match[str]) -> str:
        before = statement[match.start() - 1] if match.start() > 0 else ""
        after = statement[match.end()] if match.end() < len(statement) else ""
        if (before and _is_word_char(before)) or (after and _is_word_char(after)):
            return match.group(0)
        return " " if span_is_evidence(match.group(0)[1:-1], evidence) else match.group(0)

    return QUOTED_SPAN_RE.sub(replace, statement)


def _forbidden_word(statement: str, *, source_payload: Any = None) -> str | None:
    """The first banned word in a statement; invisible characters and look-alikes cannot hide it.

    With `source_payload` (database tier only), a quoted span that is a whole string value of that payload is not
    read as our wording; everything outside such a span is checked as before.
    """
    visible = _visible(statement)
    if source_payload is not None:
        visible = _blank_source_labels(visible, source_payload)
    match = _FORBIDDEN_CLAIM_RE.search(visible)
    return match.group(0) if match else None


def _is_metric_value(value: Any) -> bool:
    """A finite non-negative number, or a non-empty list of them (a PAE matrix); null or text is no metric."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value) and value >= 0
    if isinstance(value, list):
        return bool(value) and all(_is_metric_value(item) for item in value)
    return False


def _has_confidence_metric(payload: Any, metrics: frozenset[str]) -> bool:
    """Search the payload, at any depth, for a key naming a metric with a usable value."""
    if isinstance(payload, list):
        return any(_has_confidence_metric(item, metrics) for item in payload)
    if not isinstance(payload, dict):
        return False
    for key, value in payload.items():
        if metrics & set(_KEY_TOKEN_RE.findall(str(key).lower())) and _is_metric_value(value):
            return True
        if _has_confidence_metric(value, metrics):
            return True
    return False


def _is_duplicate(conn: Connection[Any], finding: Finding) -> bool:
    """Same gene, statement, agent and set of citation ids already stored."""
    sql = (
        "SELECT citation_ids FROM dossier_findings "
        "WHERE hgnc_id = %(hgnc_id)s AND statement = %(statement)s AND source_agent = %(agent)s"
    )
    params = {"hgnc_id": finding.hgnc_id, "statement": finding.statement, "agent": finding.source_agent}
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return any(set(row["citation_ids"]) == set(finding.citation_ids) for row in rows)


def _run_problem(conn: Connection[Any], run_id: str) -> str | None:
    """dossier_findings.run_id references runs(id), so the run must exist."""
    try:
        parsed = uuid.UUID(run_id)
    except ValueError:
        return f"invalid run id: {run_id!r}"
    with conn.cursor() as cur:
        cur.execute("SELECT 1 AS found FROM runs WHERE id = %(id)s", {"id": parsed})
        return None if cur.fetchone() is not None else f"unknown run: {run_id}"


def _literature_evidence_problem(rows: Sequence[Any], hgnc_id: str) -> str | None:
    """A literature finding's citations must point at literature and at a chunk tagged with its gene (12.7).

    Without the gene check a real quote about one gene could be filed as evidence about another.
    """
    for row in rows:
        # A prediction must not become "literature" by being cited; 12.1: the system must not cite itself.
        if row["source"] == "agent" or row["evidence_tier"] not in (None, "literature"):
            return f"citation {row['id']} does not point at literature"
    if not any(hgnc_id in (row["gene_ids"] or []) for row in rows):
        return f"gene {hgnc_id} is not tagged on any cited chunk"
    return None


def _citation_problem(conn: Connection[Any], finding: Finding) -> str | None:
    """Every citation id must exist; a literature finding's must come from literature, never from our own write-back."""
    ids = sorted(set(finding.citation_ids))
    usable = [cid for cid in ids if 1 <= cid <= _MAX_BIGINT]
    sql = (
        "SELECT c.id, ch.evidence_tier, ch.gene_ids, d.source FROM citations c "
        "JOIN documents d ON d.id = c.document_id LEFT JOIN chunks ch ON ch.id = c.chunk_id "
        "WHERE c.id = ANY(%(ids)s::bigint[])"
    )
    with conn.cursor() as cur:
        cur.execute(sql, {"ids": usable})
        rows = cur.fetchall()
    missing = sorted(set(ids) - {row["id"] for row in rows})
    if missing:
        return f"citation id does not exist: {missing}"
    if finding.evidence_tier == "literature":
        return _literature_evidence_problem(rows, finding.hgnc_id)
    return None


def _edge_problem(conn: Connection[Any], edges: Sequence[Edge]) -> str | None:
    """A gene node must be a known HGNC ID, or the graph would split one gene into several nodes."""
    ids = {e.id for edge in edges for e in (edge.subject, edge.object) if e.type == "gene"}
    if not ids:
        return None
    with conn.cursor() as cur:
        cur.execute("SELECT hgnc_id FROM genes WHERE hgnc_id = ANY(%(ids)s::text[])", {"ids": sorted(ids)})
        known = {row["hgnc_id"] for row in cur.fetchall()}
    unknown = sorted(ids - known)
    return f"edge names unknown gene: {unknown}" if unknown else None


def _content_problem(finding: Finding) -> str | None:
    """The rules that need no database."""
    if not finding.statement.strip():
        return "blank statement"
    if finding.kind == "literature_claim" and finding.evidence_tier != "literature":
        return "literature_claim from a non-literature tier"
    if finding.evidence_tier == "literature" and not finding.citation_ids:
        return "literature finding without citation ids"
    if finding.evidence_tier in _UNPROVEN_TIERS:
        # Only a database fact quotes a source's own label; a prediction's statement is ours throughout (12.7).
        payload = finding.payload if finding.evidence_tier == "database" else None
        word = _forbidden_word(finding.statement, source_payload=payload)
        if word is not None:
            return f"{finding.evidence_tier} finding uses forbidden wording: {word!r}"
    if finding.kind == "structure":
        metrics = _PREDICTION_METRICS
        if finding.evidence_tier != "computational_prediction":
            metrics = _PREDICTION_METRICS | _EXPERIMENTAL_METRICS
        if not _has_confidence_metric(finding.payload, metrics):
            return "structure finding has no confidence metric in its payload"
    return None


def _rejection_reason(conn: Connection[Any], finding: Finding) -> str | None:
    """Every check, cheapest first; None means the finding may be written."""
    gene = resolve_gene(conn, finding.hgnc_id)
    if gene is None or gene["hgnc_id"] != finding.hgnc_id:
        return f"unknown gene: {finding.hgnc_id}"
    problem = _content_problem(finding) or _run_problem(conn, finding.run_id)
    problem = problem or _citation_problem(conn, finding) or _edge_problem(conn, finding.edges)
    if problem:
        return problem
    return "duplicate" if _is_duplicate(conn, finding) else None


def _precheck_problem(conn: Connection[Any], finding: Finding) -> str | None:
    """The checks that do not depend on the gene table (content, then the run row); None when both pass."""
    problem = _content_problem(finding)
    if problem:
        return problem
    with conn.transaction():
        return _run_problem(conn, finding.run_id)


def _any_finding_passes(conn: Connection[Any], hgnc_id: str, findings: Sequence[Finding]) -> bool:
    """True when at least one of the gene's findings passes `_precheck_problem` (contract 18.45)."""
    return any(f.hgnc_id == hgnc_id and _precheck_problem(conn, f) is None for f in findings)


def _skip_registration(hgnc_id: str, offered: VerifiedGene | str | None, step_logger: Any) -> None:
    """Log that a gene was not registered because every one of its findings would be refused anyway."""
    reason = "no finding for this gene passes the content and run checks"
    logger.info("gene registration %s: skipped: %s", hgnc_id, reason)
    if step_logger is not None and isinstance(offered, VerifiedGene):
        step_logger.log("guard", "register_gene",
                        {"hgnc_id": hgnc_id, "identity_source": offered.source, "symbol": offered.symbol},
                        output={"outcome": "skipped", "reason": reason})


def _dossier_document_id(conn: Connection[Any], gene: dict[str, Any], now: datetime) -> int:
    """The gene's one synthetic document, created on first use. The caller holds the gene lock."""
    title = f"Gene dossier: {gene['symbol']} ({gene['hgnc_id']})"
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM documents WHERE source = 'agent' AND title = %(title)s", {"title": title})
        row = cur.fetchone()
        if row is None:
            cur.execute(
                "INSERT INTO documents (source, title, pub_year) VALUES ('agent', %(title)s, %(year)s) RETURNING id",
                {"title": title, "year": now.year},
            )
            row = cur.fetchone()
    return int(row["id"])


def _insert_write_back_chunk(conn: Connection[Any], finding: Finding, embedding: list[float], now: datetime) -> int:
    """Store a non-literature statement as a chunk with its own tier, so RAG finds it but never as literature."""
    gene = resolve_gene(conn, finding.hgnc_id)
    document_id = _dossier_document_id(conn, gene, now)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids, embedding, token_count) "
            "SELECT %(doc)s, COALESCE(MAX(chunk_index), -1) + 1, 'other', %(text)s, %(tier)s, %(genes)s::text[], "
            "%(embedding)s, %(tokens)s FROM chunks WHERE document_id = %(doc)s RETURNING id",
            {
                "doc": document_id, "text": finding.statement, "tier": finding.evidence_tier,
                "genes": [finding.hgnc_id], "embedding": Vector(embedding),
                "tokens": round(len(finding.statement.split()) * 1.3),
            },
        )
        return int(cur.fetchone()["id"])


def _embed_statement(embedder: Embedder, statement: str) -> list[float]:
    vector = embedder.embed([statement])[0]
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(f"embedding has {len(vector)} dimensions, expected {EMBEDDING_DIM}")
    return vector


def _unique_edges(edges: Sequence[Edge]) -> list[Edge]:
    """The same relation listed twice in one finding is one edge."""
    return list({edge.model_dump_json(): edge for edge in edges}.values())


def _write_finding(
    conn: Connection[Any], finding: Finding, embedding: list[float] | None, now: datetime
) -> tuple[int, int, int] | str:
    """Commit a finding, its chunk and its edges together; returns (finding id, edges, chunks) or a rejection reason."""
    with conn.transaction():
        # Serialises writers per gene: the table has no unique key for duplicates, nor a sequence for chunk_index.
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%(key)s, 0))", {"key": f"dossier:{finding.hgnc_id}"})
        reason = _rejection_reason(conn, finding)
        if reason:
            return reason
        chunk_id = None if embedding is None else _insert_write_back_chunk(conn, finding, embedding, now)
        finding_id = insert_finding(conn, finding, chunk_id)
        edges = _unique_edges(finding.edges)
        insert_edges(conn, finding_id, edges)
    return finding_id, len(edges), 0 if chunk_id is None else 1


def _curate_one(
    conn: Connection[Any], embedder: Embedder, finding: Finding, now: Callable[[], datetime]
) -> tuple[int, int, int] | str:
    """Check, then embed with no transaction open (slow, and rejected findings cost nothing), then re-check and write."""
    with conn.transaction():
        reason = _rejection_reason(conn, finding)
    if reason:
        return reason
    embedding = None
    if finding.evidence_tier != "literature":
        try:
            embedding = _embed_statement(embedder, finding.statement)
        except Exception as exc:
            logger.warning("embedding a finding failed: %s", type(exc).__name__)
            return f"embedding failed: {type(exc).__name__}"
    return _write_finding(conn, finding, embedding, now())


_SKIPPED: Any = object()  # registration not attempted (a unique object, so no reason string can equal it)


def _registration(conn: Connection[Any], hgnc_id: str, findings: Sequence[Finding],
                  genes: Mapping[str, VerifiedGene | str], step_logger: Any) -> Any:
    """Register one gene for this call: None (usable), `_SKIPPED` (no finding could pass), or why it was refused."""
    offered = genes.get(hgnc_id)
    if not _any_finding_passes(conn, hgnc_id, findings):
        _skip_registration(hgnc_id, offered, step_logger)
        return _SKIPPED
    return _register_gene(conn, hgnc_id, offered, step_logger)


def curate(
    conn: Connection[Any],
    embedder: Embedder,
    findings: Sequence[Finding],
    *,
    now: Callable[[], datetime] = _utcnow,
    genes: Mapping[str, VerifiedGene | str] | None = None,
    step_logger: Any = None,
) -> CurationResult:
    """Validate each finding and append the good ones, each in its own commit; bad ones are returned with a reason.

    Any transaction already open on `conn` is committed first, so that a failure here cannot undo the caller's work
    and each finding really commits. Raises only if the connection itself is lost.

    With `genes` (contract 18.43.4), a finding whose gene is not yet in the gene table is first registered from
    the HGNC-verified identity offered for its HGNC id (a value that is a string is the caller's reason why HGNC
    could not verify it). Registration is insert-only, once per gene per call, and logged as a step on
    `step_logger` when one is given. A gene that cannot be registered leaves its findings refused as
    `unknown gene`, with the reason. A gene is registered only when at least one of its findings passes the
    content and run checks (contract 18.45); otherwise nothing is inserted and each finding is refused with its
    own reason. Without `genes`, nothing is registered (the behaviour before 18.43).
    """
    conn.commit()
    result = CurationResult(accepted=[], rejected=[], edges=0, chunks=0)
    registration: dict[str, Any] = {}  # hgnc_id -> None (usable), _SKIPPED, or why it was not registered
    for finding in findings:
        try:
            if genes is not None:
                if finding.hgnc_id not in registration:
                    registration[finding.hgnc_id] = _registration(conn, finding.hgnc_id, findings, genes, step_logger)
                state = registration[finding.hgnc_id]
                if state is _SKIPPED:
                    # Every finding of this gene failed a check that needs no gene row: refuse it with that reason.
                    # (Should it pass now, the full check below decides, unknown gene included.)
                    problem = _precheck_problem(conn, finding)
                    if problem is not None:
                        result.rejected.append((finding, problem))
                        continue
                elif state is not None:
                    result.rejected.append((finding, f"unknown gene: {finding.hgnc_id} (not registered: {state})"))
                    continue
            outcome = _curate_one(conn, embedder, finding, now)
        except Exception as exc:
            if conn.closed or conn.broken:
                raise
            # The type only: a driver message can contain data or the DSN.
            logger.warning("writing a finding failed: %s", type(exc).__name__)
            outcome = f"write failed: {type(exc).__name__}"
        if isinstance(outcome, str):
            result.rejected.append((finding, outcome))
            continue
        finding_id, edges, chunks = outcome
        result.accepted.append(finding_id)
        result.edges += edges
        result.chunks += chunks
    return result


def _paper_id(document_id: int, url: str | None) -> str:
    """PMID when the reference shows one, else doc:<id>. Reference carries no PMID field, only its URL."""
    match = _PUBMED_URL_RE.match(url or "")
    return match.group(1) if match else f"doc:{document_id}"


def _claim_edges(claim: VerifiedClaim, hgnc_id: str, answer: CitedAnswer) -> list[Edge]:
    """gene --mentioned_in--> each cited paper, plus gene --mentioned_with--> each scope disease the statement names."""
    gene = Entity(type="gene", id=hgnc_id)
    by_number = {ref.number: ref for ref in answer.references}
    urls = {ref.document_id: ref.url for ref in answer.references}
    document_ids = [*claim.document_ids, *(by_number[n].document_id for n in claim.ref_numbers if n in by_number)]
    edges = [
        Edge(subject=gene, predicate="mentioned_in", object=Entity(type="paper", id=_paper_id(doc, urls.get(doc))))
        for doc in dict.fromkeys(document_ids)
    ]
    # "mentioned_with", not "associated_with": a statement can name a disease to say there is no link.
    edges.extend(
        Edge(subject=gene, predicate="mentioned_with", object=Entity(type="disease", id=disease))
        for disease, pattern in _SCOPE_DISEASES
        if pattern.search(claim.statement)
    )
    return edges


def findings_from_answer(answer: CitedAnswer, *, provenance: Provenance) -> list[Finding]:
    """One literature_claim per verified claim per tagged gene; an answer that is not `answered` gives none."""
    if answer.status != "answered":
        return []
    findings: list[Finding] = []
    for claim in answer.claims:
        for hgnc_id in dict.fromkeys(claim.gene_ids):
            if not _HGNC_RE.fullmatch(hgnc_id):
                logger.warning("skipping a gene tag that is not an HGNC ID")
                continue
            findings.append(
                Finding(
                    hgnc_id=hgnc_id,
                    kind="literature_claim",
                    evidence_tier="literature",
                    statement=claim.statement,
                    payload={
                        "question": answer.question,
                        "ref_numbers": claim.ref_numbers,
                        "document_ids": claim.document_ids,
                    },
                    source_agent=provenance.source,
                    run_id=answer.run_id,
                    provenance=provenance,
                    citation_ids=claim.citation_ids,
                    edges=_claim_edges(claim, hgnc_id, answer),
                )
            )
    return findings
