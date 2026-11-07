"""Agent 19's evidence ledger: append an entry, verify it in code, read a run's entries (contract 19.3).

The table is append-only (migration 0007): an entry is inserted unverified, and `verify` sets `verified` and
`verification` exactly once, recording a failed check as well as a passed one. None of these functions
commits: the caller owns the transaction, so an adapter can write all of one specialist's entries or none.

What `verify` checks, per kind, using only code and the database:
- `chunk_ref`: the chunk exists, its evidence tier equals the entry's, and the quote is a verbatim piece of
  its text of at most 40 words (the same `verify_quote` the citation guard uses);
- `metadata` from a document (`literature`): the document exists, is not an agent-written dossier document,
  and its field equals the recorded value;
- `metadata` from a database, and `computation`: the tool named in `source_ref` has a successful step in
  this run (`ran_tools`, read by the caller from the step log). The specialist's own guard already checked
  the statement's numbers and identity against that tool's output; the ledger cannot re-read the output,
  and its verification text says so;
- `critique`: no check exists yet (agent 18's adapter is a later piece), so it is recorded as unverified.
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import Collection
from typing import Any

from psycopg import sql

from bioagents.agents.citation import MAX_QUOTE_WORDS, SYNTHETIC_SOURCE
from bioagents.orchestrator.models import (
    CHUNK_REF_PATTERN,
    DOCUMENT_REF_PATTERN,
    TOOL_REF_PATTERN,
    LedgerEntry,
    NewLedgerEntry,
)
from bioagents.retrieval.guard import normalize_text, verify_quote

logger = logging.getLogger(__name__)

_COLUMNS = (
    "id, run_id::text AS run_id, kind, source_ref, claim_text, quote, evidence_tier, produced_by, verified, "
    "verification, parent_ids, created_at"
)


class LedgerError(Exception):
    """A ledger write the rules do not allow (bad run id, foreign parent, unknown or already-verified entry)."""


def _run_uuid(run_id: str) -> str:
    """The run id as a canonical UUID string, or LedgerError."""
    try:
        return str(uuid.UUID(str(run_id)))
    except ValueError as exc:
        raise LedgerError(f"invalid run id: {run_id!r}") from exc


def _check_parents(conn: Any, run_id: str, parent_ids: list[int]) -> None:
    """Every parent must be an existing entry of the same run."""
    if not parent_ids:
        return
    wanted = sorted(set(parent_ids))
    rows = conn.execute(
        "SELECT id FROM ledger_entries WHERE id = ANY(%s) AND run_id = %s::uuid", (wanted, run_id)
    ).fetchall()
    found = {row["id"] for row in rows}
    missing = [item for item in wanted if item not in found]
    if missing:
        raise LedgerError(f"parent_ids {missing} are not entries of run {run_id}")


def append(conn: Any, run_id: str, entry: NewLedgerEntry) -> int:
    """Insert one unverified entry for `run_id` and return its id (no commit)."""
    run = _run_uuid(run_id)
    entry = NewLedgerEntry.model_validate(entry.model_dump())  # re-run the write rules on a possibly mutated model
    _check_parents(conn, run, entry.parent_ids)
    row = conn.execute(
        "INSERT INTO ledger_entries (run_id, kind, source_ref, claim_text, quote, evidence_tier, produced_by, "
        "parent_ids) VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (run, entry.kind, entry.source_ref, entry.claim_text, entry.quote, entry.evidence_tier,
         entry.produced_by, entry.parent_ids),
    ).fetchone()
    return int(row["id"])


def _check_chunk_ref(conn: Any, entry: LedgerEntry) -> tuple[bool, str]:
    match = CHUNK_REF_PATTERN.fullmatch(entry.source_ref)
    if match is None or entry.quote is None:
        return False, "chunk_ref needs source_ref chunk:<id> and a quote"
    chunk_id = int(match.group(1))
    chunk = conn.execute("SELECT text, evidence_tier FROM chunks WHERE id = %s", (chunk_id,)).fetchone()
    if chunk is None:
        return False, f"chunk {chunk_id} not found"
    if chunk["evidence_tier"] != entry.evidence_tier:
        return False, f"chunk {chunk_id} is {chunk['evidence_tier']}-tier, not {entry.evidence_tier}"
    check = verify_quote(entry.quote, chunk["text"], max_words=MAX_QUOTE_WORDS)
    if not check.ok:
        return False, f"quote failed against chunk {chunk_id}: {check.reason}"
    return True, f"quote found verbatim in chunk {chunk_id} ({check.word_count} words, {entry.evidence_tier}-tier)"


def _check_document(conn: Any, entry: LedgerEntry) -> tuple[bool, str]:
    match = DOCUMENT_REF_PATTERN.fullmatch(entry.source_ref)
    if match is None or entry.quote is None:
        return False, "literature metadata needs source_ref document:<id>#<field> and the value in quote"
    document_id, field = int(match.group(1)), match.group(2)
    query = sql.SQL("SELECT source, {} AS value FROM documents WHERE id = %s").format(sql.Identifier(field))
    document = conn.execute(query, (document_id,)).fetchone()
    if document is None:
        return False, f"document {document_id} not found"
    if document["source"] == SYNTHETIC_SOURCE:
        return False, f"document {document_id} is an agent-written document, not literature"
    if document["value"] is None:
        return False, f"document {document_id} has no {field}"
    claimed = normalize_text(entry.quote)
    if not claimed or claimed != normalize_text(str(document["value"])):
        return False, f"value does not match document {document_id} {field}"
    return True, f"value matches document {document_id} {field}"


def _check_tool(entry: LedgerEntry, ran_tools: Collection[str]) -> tuple[bool, str]:
    match = TOOL_REF_PATTERN.fullmatch(entry.source_ref)
    if match is None:
        return False, "source_ref must be tool:<name>[:<detail>]"
    tool = match.group(1)
    if tool not in ran_tools:
        return False, f"tool {tool} has no successful step in this run"
    return True, (
        f"tool {tool} returned without error in this run; the statement was accepted by the {entry.produced_by} agent's "
        f"in-run guard against that output (the ledger does not re-read the output)"
    )


def _check(conn: Any, entry: LedgerEntry, ran_tools: Collection[str]) -> tuple[bool, str]:
    """(passed, what was checked or why it failed) for one entry."""
    if entry.kind == "chunk_ref":
        return _check_chunk_ref(conn, entry)
    if entry.kind == "metadata" and entry.evidence_tier == "literature":
        return _check_document(conn, entry)
    if entry.kind in ("metadata", "computation"):
        return _check_tool(entry, ran_tools)
    return False, "no code check exists for critique entries yet"


def _entry(row: Any) -> LedgerEntry:
    return LedgerEntry.model_validate({**row, "parent_ids": list(row["parent_ids"] or [])})


def verify(conn: Any, entry_id: int, *, ran_tools: Collection[str] = ()) -> LedgerEntry:
    """Check one unverified entry in code, record the outcome once, and return the updated entry (no commit).

    `ran_tools` names the tools that returned without error in this run; it is used for `metadata`
    (database) and `computation` entries only.
    """
    row = conn.execute(
        f"SELECT {_COLUMNS} FROM ledger_entries WHERE id = %s FOR UPDATE", (entry_id,)  # noqa: S608 - fixed columns
    ).fetchone()
    if row is None:
        raise LedgerError(f"ledger entry {entry_id} not found")
    entry = _entry(row)
    if entry.verified or entry.verification is not None:
        raise LedgerError(f"ledger entry {entry_id} already has its verification")
    passed, verification = _check(conn, entry, ran_tools)
    updated = conn.execute(
        f"UPDATE ledger_entries SET verified = %s, verification = %s WHERE id = %s RETURNING {_COLUMNS}",  # noqa: S608
        (passed, verification, entry_id),
    ).fetchone()
    if not passed:
        logger.info("ledger entry %s failed verification: %s", entry_id, verification)
    return _entry(updated)


def entries_for_run(conn: Any, run_id: str, *, verified_only: bool = False) -> list[LedgerEntry]:
    """Every entry of one run in insertion order, or only the verified ones."""
    run = _run_uuid(run_id)
    query = f"SELECT {_COLUMNS} FROM ledger_entries WHERE run_id = %s::uuid"  # noqa: S608 - fixed columns
    if verified_only:
        query += " AND verified"
    rows = conn.execute(query + " ORDER BY id", (run,)).fetchall()
    return [_entry(row) for row in rows]
