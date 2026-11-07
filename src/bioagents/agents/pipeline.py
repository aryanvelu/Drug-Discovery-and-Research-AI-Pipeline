"""Piece 2.2: one run that joins agents 1 to 4 (docs/CONTRACT.md section 12.6 restated).

Order matters twice. The run row is created and committed before anything else, because agent 3 stores citations that
reference it. And one single `RetrievalSession` is shared by agent 2 and agent 3: it is the record of what the model
actually saw, so a chunk is citable only if that same session recorded it.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Literal

import psycopg
from psycopg import Connection
from pydantic import BaseModel

from bioagents.agents.citation import cite
from bioagents.agents.claims import CitedAnswer, Provenance
from bioagents.agents.curator import CurationResult, curate, findings_from_answer
from bioagents.agents.ingestion import CoverageReport, run_ingestion_agent
from bioagents.agents.literature_qa import QAOutput, answer_question
from bioagents.config import Settings, load_settings
from bioagents.db import connect
from bioagents.dossier.store import resolve_gene
from bioagents.literature import NCBIClient
from bioagents.llm import AnthropicClient, LLMAuthError, RetryingClient
from bioagents.llm.types import LLMClient
from bioagents.retrieval import Embedder, RetrievalSession, make_embedder
from bioagents.steplog import PostgresSink, StepLogger, create_run, finish_run
from bioagents.steplog.runs import RunStatus

_log = logging.getLogger(__name__)

ConnFactory = Callable[[], Connection[Any]]

AGENT_NAME = "pipeline"  # the `agent` column of the runs row
FINDING_SOURCE = "literature_qa"  # the agent whose verified claims become dossier findings
TOOL_VERSION = "agents.pipeline/1"

# Coverage is two counts for the gene (or for the whole index if no gene was named), fetched in one round trip:
# DISTINCT literature documents and literature chunks. Both must reach their thresholds (contract 18.44 item 1).
#
# History, so the next change does not repeat it. These were once `SELECT 1 ... LIMIT 1`, so the index counted
# as covered the moment ONE literature chunk existed (18.23): after any one ingest `--ingest` became a silent
# no-op for that gene. Counting documents alone fixed that, but a paper that merely mentions the gene is
# tagged with it: SNCA held 5 documents / 12 chunks, all passing mentions in tau/amyloid papers, and retrieval
# returned nothing relevant. The chunk count is what tells "five papers about SNCA" from "five papers that
# name SNCA once".
_ANY_LITERATURE_SQL = (
    "SELECT count(DISTINCT document_id) AS documents, count(*) AS chunks "
    "FROM chunks WHERE evidence_tier = 'literature'"
)
_GENE_LITERATURE_SQL = (
    "SELECT count(DISTINCT document_id) AS documents, count(*) AS chunks FROM chunks "
    "WHERE evidence_tier = 'literature' AND gene_ids @> %s::text[]"
)

_RESULT_STATUS: dict[str, Literal["ok", "not_found", "refused", "error"]] = {
    "answered": "ok",
    "not_found": "not_found",
    "refused": "refused",
    "error": "error",
    "max_steps": "error",
}


class PipelineResult(BaseModel):
    """Everything one `ask` run produced: the cited answer plus what ingestion and the curator did."""

    run_id: str
    question: str
    answer: CitedAnswer
    coverage: CoverageReport | None = None
    curation: CurationResult | None = None
    status: Literal["ok", "not_found", "refused", "error"]


def _utcnow() -> datetime:
    return datetime.now(UTC)


@contextmanager
def _open(conn_factory: ConnFactory) -> Iterator[Connection[Any]]:
    """One connection, always closed. A driver message is never passed on: it can name the DSN."""
    try:
        conn = conn_factory()
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        _log.warning("database connection failed: %s", type(exc).__name__)
        raise RuntimeError("database connection failed") from None
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            _log.warning("closing the database connection failed")


def _clean_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return question.strip()


def _gene_scope(conn: Connection[Any], gene: str | None) -> str | None:
    """The HGNC id the run is scoped to, or None when no gene was named.

    Retrieval filters on HGNC ids, so a symbol must be resolved first; an unknown term would silently scope the
    whole run to nothing, which is why it raises instead.
    """
    if gene is None:
        return None
    if not isinstance(gene, str) or not gene.strip():
        raise ValueError("gene must be a non-empty string or None")
    resolved = resolve_gene(conn, gene.strip())
    if resolved is None:
        raise ValueError(f"unknown gene: {gene!r}")
    return str(resolved["hgnc_id"])


def _literature_coverage(conn: Connection[Any], hgnc_id: str | None) -> tuple[int, int]:
    """(distinct literature documents, literature chunks) tagged with the gene, or in total if none was named."""
    sql, params = (_ANY_LITERATURE_SQL, ()) if hgnc_id is None else (_GENE_LITERATURE_SQL, ([hgnc_id],))
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
    if row is None:
        return 0, 0
    if isinstance(row, dict):
        return int(row.get("documents") or 0), int(row.get("chunks") or 0)
    return int(row[0] or 0), int(row[1] or 0)


def _literature_documents(conn: Connection[Any], hgnc_id: str | None) -> int:
    """How many distinct literature documents the index holds for the gene (or in total if none was named)."""
    return _literature_coverage(conn, hgnc_id)[0]


def _counts_are_thin(documents: int, chunks: int, settings: Settings) -> bool:
    """True unless BOTH counts reach their thresholds: >= min_literature_documents AND >= min_literature_chunks."""
    return documents < settings.min_literature_documents or chunks < settings.min_literature_chunks


def _index_is_thin(conn: Connection[Any], hgnc_id: str | None, settings: Settings) -> bool:
    """True when the gene has fewer documents or fewer chunks than the two `Settings` thresholds require.

    A threshold, not "any evidence at all": see the comment on the SQL above. The run itself logs both counts
    and both thresholds beside the verdict, so a skipped ingestion shows how much evidence was held.
    """
    documents, chunks = _literature_coverage(conn, hgnc_id)
    return _counts_are_thin(documents, chunks, settings)


def _ingest_subject(question: str, gene: str | None) -> str:
    """What the ingestion agent builds coverage for: the gene when there is one, with the question for focus."""
    return question if gene is None else f"{gene}\n\nQuestion to cover: {question}"


def _run_ingestion(
    llm: LLMClient,
    conn_factory: ConnFactory,
    ncbi: NCBIClient,
    embedder: Embedder,
    question: str,
    gene: str | None,
    hgnc_id: str | None,
    settings: Settings,
    logger: StepLogger,
) -> CoverageReport:
    """Agent 1 on a thin index. A failure here is reported, never fatal: the question can still be answered."""
    subject = _ingest_subject(question, gene)
    try:
        return run_ingestion_agent(
            llm, conn_factory, ncbi, embedder, subject, settings=settings, logger=logger, gene_id=hgnc_id
        )
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        _log.warning("ingestion failed: %s", type(exc).__name__)
        return CoverageReport(
            status="error",
            subject=subject,
            queries=[],
            reports=[],
            gaps=[],
            message=f"ingestion failed: {type(exc).__name__}",
        )


def _curate_answer(
    conn: Connection[Any],
    embedder: Embedder,
    answer: CitedAnswer,
    gene: str | None,
    logger: StepLogger,
    now: Callable[[], datetime],
) -> CurationResult | None:
    """Hand the verified claims to agent 4. A rejection is reported; it never changes the answer."""
    provenance = Provenance(
        source=FINDING_SOURCE,
        tool_version=TOOL_VERSION,
        parameters={"gene": gene},
        timestamp=now().isoformat(),
    )
    try:
        findings = findings_from_answer(answer, provenance=provenance)
        with logger.timed("guard", "curate", {"findings": len(findings)}) as step:
            result = curate(conn, embedder, findings)
            step.set_output({
                "accepted": len(result.accepted),
                "rejected": [reason for _, reason in result.rejected],
                "edges": result.edges,
                "chunks": result.chunks,
            })
        return result
    except Exception as exc:  # noqa: BLE001 - the answer stands even if the dossier write-back does not
        _log.warning("curation failed: %s", type(exc).__name__)
        return None


def _run_status(qa_status: str, answer_status: str) -> RunStatus:
    """The runs row's final status: how the run itself ended, not whether an answer was found."""
    if answer_status in ("answered", "not_found"):
        return "ok"  # a run that found nothing relevant still ran correctly (rule 5)
    if answer_status == "refused":
        return "refused"
    if "max_steps" in (qa_status, answer_status):
        return "max_steps"
    return "error"


def _run_output(
    answer: CitedAnswer,
    coverage: CoverageReport | None,
    curation: CurationResult | None,
    status: str,
) -> dict[str, Any]:
    """A small JSON summary for the runs row: counts and statuses, never whole texts."""
    output: dict[str, Any] = {
        "status": status,
        "answer_status": answer.status,
        "message": answer.message,
        "claims": len(answer.claims),
        "dropped": len(answer.dropped),
        "references": len(answer.references),
    }
    if coverage is not None:
        output["coverage"] = {
            "status": coverage.status,
            "queries": len(coverage.queries),
            "new_documents": sum(report.new_documents for report in coverage.reports),
            "gaps": coverage.gaps,
        }
    if curation is not None:
        output["curation"] = {
            "accepted": len(curation.accepted),
            "rejected": [reason for _, reason in curation.rejected],
            "edges": curation.edges,
            "chunks": curation.chunks,
        }
    return output


def _finish(conn: Connection[Any], run_id: str, status: RunStatus, output: dict[str, Any]) -> None:
    """Close the runs row. A failure is logged, not raised: the citations are already stored and verified."""
    try:
        finish_run(conn, run_id, status, output)
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        _log.warning("could not finish the run row: %s", type(exc).__name__)


def _finish_on_own_connection(
    conn_factory: ConnFactory, run_id: str, status: RunStatus, output: dict[str, Any]
) -> None:
    """Close the runs row on the error path, where the run's own connection may be gone."""
    try:
        with _open(conn_factory) as conn:
            _finish(conn, run_id, status, output)
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        _log.warning("could not open a connection to finish the run row: %s", type(exc).__name__)


def _logger_for_run(
    run_id: str, logger: StepLogger | None, conn_factory: ConnFactory
) -> tuple[StepLogger, PostgresSink | None]:
    """The logger every stage of this run writes to, plus the sink `ask` owns and has to close.

    Rule 6 asks for every step to be logged. `run_steps.run_id` references `runs(id)`, and a sink that raises is
    swallowed by `StepLogger` by design, so a logger still pointing at another run id would lose every step of this
    run to a foreign-key error without anyone noticing. A caller's logger therefore keeps its own sinks, which is
    what the caller passed it for, but is re-pointed at the run row this run actually created.
    """
    if logger is None:
        sink = PostgresSink(conn_factory)
        return StepLogger(run_id, [sink]), sink
    if logger.run_id != run_id:
        _log.info("the given step logger pointed at run %s; re-pointing it at this run %s", logger.run_id, run_id)
        logger.run_id = run_id
    return logger, None


def ask(
    llm: LLMClient,
    conn_factory: ConnFactory,
    ncbi: NCBIClient,
    embedder: Embedder,
    question: str,
    *,
    settings: Settings,
    gene: str | None = None,
    ingest_if_thin: bool = False,
    logger: StepLogger | None = None,
    now: Callable[[], datetime] = _utcnow,
) -> PipelineResult:
    """Answer one question end to end on a single run id: ingest if asked, answer, cite, curate, finish the run.

    `llm` should already carry retries. Everything after the run row is created comes back as a status, so a failure
    in one stage never leaves the run row open.
    """
    question = _clean_question(question)
    with _open(conn_factory) as conn:
        hgnc_id = _gene_scope(conn, gene)
        config = {"gene": gene, "hgnc_id": hgnc_id, "ingest_if_thin": bool(ingest_if_thin)}
        # Committed here, before anything else: agent 3's citations reference this row (12.7).
        run_id = create_run(conn, AGENT_NAME, settings.agent_model, config, {"question": question, "gene": gene})

    step_logger, sink = _logger_for_run(run_id, logger, conn_factory)

    coverage: CoverageReport | None = None
    try:
        # Inside the try, because the run row now exists: a failure here has to finish that row, not escape.
        thin = False
        documents: int | None = None
        chunks: int | None = None
        if ingest_if_thin:
            with _open(conn_factory) as conn:
                documents, chunks = _literature_coverage(conn, hgnc_id)
            thin = _counts_are_thin(documents, chunks, settings)
        step_logger.log(
            "guard",
            "index_check",
            {"gene": gene, "hgnc_id": hgnc_id, "ingest_if_thin": bool(ingest_if_thin)},
            # Both counts and both thresholds are logged, not just the verdict: when ingestion is skipped
            # the owner needs to see how much evidence was already held and what the bars were.
            output={
                "thin": thin,
                "literature_documents": documents,
                "literature_chunks": chunks,
                "min_literature_documents": settings.min_literature_documents,
                "min_literature_chunks": settings.min_literature_chunks,
            },
        )
        if thin:
            coverage = _run_ingestion(
                llm, conn_factory, ncbi, embedder, question, gene, hgnc_id, settings, step_logger
            )
        # One session for agent 2 and agent 3: what the model saw is what may be cited.
        session = RetrievalSession()
        qa: QAOutput = answer_question(
            llm,
            conn_factory,
            embedder,
            question,
            settings=settings,
            session=session,
            logger=step_logger,
            gene_id=hgnc_id,
        )
        with _open(conn_factory) as conn:
            answer = cite(conn, llm, run_id, question, qa, session, settings=settings, logger=step_logger)
            # The curator runs only on an answer; a rejection is reported, it does not change the answer's status.
            curation = (
                _curate_answer(conn, embedder, answer, gene, step_logger, now)
                if answer.status == "answered"
                else None
            )
            status = _RESULT_STATUS.get(answer.status, "error")
            output = _run_output(answer, coverage, curation, status)
            _finish(conn, run_id, _run_status(qa.status, answer.status), output)
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        _log.warning("the pipeline run failed: %s", type(exc).__name__)
        message = f"the pipeline run failed: {type(exc).__name__}"
        answer = CitedAnswer(run_id=run_id, question=question, status="error", message=message)
        _finish_on_own_connection(conn_factory, run_id, "error", _run_output(answer, coverage, None, "error"))
        return PipelineResult(
            run_id=run_id, question=question, answer=answer, coverage=coverage, curation=None, status="error"
        )
    finally:
        if sink is not None:
            sink.close()

    return PipelineResult(
        run_id=run_id, question=question, answer=answer, coverage=coverage, curation=curation, status=status
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bioagents.agents.pipeline",
        description="Answer one question over the literature index, with citations and dossier write-back.",
    )
    parser.add_argument("question", help="the question to answer")
    parser.add_argument("--gene", help="gene symbol, HGNC ID, Ensembl ID or alias to scope the run to")
    parser.add_argument(
        "--ingest", action="store_true", help="ingest from PubMed first if the index holds nothing for the gene"
    )
    return parser


def _build_clients(settings: Settings) -> tuple[LLMClient, ConnFactory, Embedder]:
    """The real clients for the command line: retrying Claude client, connection factory, configured embedder."""
    api_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    llm = RetryingClient(AnthropicClient(api_key=api_key))
    embedder = make_embedder(settings)  # Settings.embedder decides: local bge or OpenAI
    return llm, lambda: connect(settings), embedder


def _format_result(result: PipelineResult) -> str:
    """The cited answer, its references and what went into the dossier, as plain text."""
    lines = [f"run {result.run_id}", f"status: {result.status}", f"question: {result.question}"]
    if result.answer.message:
        lines.append(f"note: {result.answer.message}")
    if result.coverage is not None:
        new_documents = sum(report.new_documents for report in result.coverage.reports)
        lines.append(
            f"ingestion: {result.coverage.status}, {len(result.coverage.queries)} queries, "
            f"{new_documents} new papers"
        )
        lines.extend(f"  gap: {gap}" for gap in result.coverage.gaps)
    if result.answer.claims:
        lines.append("")
        lines.append("claims:")
        for claim in result.answer.claims:
            refs = ",".join(str(number) for number in claim.ref_numbers)
            lines.append(f"  {claim.statement} [{refs}]")
    if result.answer.dropped:
        lines.append("")
        lines.append("dropped claims:")
        lines.extend(f"  {item.reason}: {item.claim.statement}" for item in result.answer.dropped)
    if result.answer.references:
        lines.append("")
        lines.append("references:")
        for reference in result.answer.references:
            lines.append(f"  {reference.number}. {reference.text}")
            if reference.url:
                lines.append(f"     {reference.url}")
    lines.append("")
    if result.curation is None:
        lines.append("dossier: nothing written")
    else:
        lines.append(
            f"dossier: {len(result.curation.accepted)} findings written "
            f"({result.curation.edges} edges, {result.curation.chunks} chunks)"
        )
        lines.extend(f"  rejected: {reason}" for _, reason in result.curation.rejected)
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run one pipeline question from the command line; returns 0 when the run completed, 1 otherwise."""
    args = _parser().parse_args(argv)
    settings = load_settings()
    ncbi_key = settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None
    try:
        llm, conn_factory, embedder = _build_clients(settings)
        with NCBIClient(settings.ncbi_email or "", api_key=ncbi_key) as ncbi:
            result = ask(
                llm,
                conn_factory,
                ncbi,
                embedder,
                args.question,
                settings=settings,
                gene=args.gene,
                ingest_if_thin=args.ingest,
            )
    except psycopg.Error as exc:  # the driver's message can name the connection details
        sys.stderr.write(f"database error ({type(exc).__name__})\n")
        return 1
    except (ValueError, RuntimeError, LLMAuthError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(_format_result(result))
    return 0 if result.status in ("ok", "not_found") else 1


if __name__ == "__main__":
    raise SystemExit(main())
