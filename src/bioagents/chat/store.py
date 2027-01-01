"""Reading a finished run's evidence and appending conversation turns (contract 21.3, migration 0009).

Every database access a follow-up turn makes lives here, so `context.py` can assemble a prompt from plain
objects and `answer.py` can be tested without Postgres. The reads are deliberately narrow: a run row, that
run's `citations` rows, and that run's 0007 ledger rows (through `orchestrator.ledger.entries_for_run`).
Nothing here searches, embeds or fetches -- a follow-up may expand on what the run retrieved, never add to it
(contract 21.2).

Writes are append-only, as migration 0009's trigger enforces: `append_turn` inserts and nothing updates or
deletes. It does not commit, as `orchestrator.ledger` does not: the caller owns the transaction.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bioagents.orchestrator.ledger import entries_for_run
from bioagents.orchestrator.models import CHUNK_REF_PATTERN, LedgerEntry

logger = logging.getLogger(__name__)

TurnStatus = Literal["answered", "refused", "failed"]

_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")

_RUN_SQL = (
    "SELECT id::text AS id, agent, model, status, input, output, started_at, finished_at "
    "FROM runs WHERE id = %s::uuid"
)
_CITATIONS_SQL = (
    "SELECT id, document_id, chunk_id, kind, claim, quote, ref_number FROM citations "
    "WHERE run_id = %s::uuid ORDER BY ref_number, id"
)
_TURNS_SQL = (
    "SELECT id, run_id::text AS run_id, turn_index, question, answer, status, refusal_reason, "
    "cited_chunk_ids, cited_document_ids, cited_ledger_ids, model, input_tokens, output_tokens, "
    "cache_read_tokens, cache_write_tokens, cost_usd, created_at FROM conversation_turns "
    "WHERE run_id = %s::uuid ORDER BY turn_index"
)
_CHUNK_TEXT_SQL = "SELECT id, text FROM chunks WHERE id = ANY(%s)"
_NEXT_INDEX_SQL = (
    "SELECT coalesce(max(turn_index) + 1, 0) AS next FROM conversation_turns WHERE run_id = %s::uuid"
)
_COUNT_SQL = "SELECT count(*) AS n FROM conversation_turns WHERE run_id = %s::uuid"
_INSERT_SQL = (
    "INSERT INTO conversation_turns (run_id, turn_index, question, answer, status, refusal_reason, "
    "cited_chunk_ids, cited_document_ids, cited_ledger_ids, model, input_tokens, output_tokens, "
    "cache_read_tokens, cache_write_tokens, cost_usd) "
    "VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, turn_index"
)


class ChatStoreError(Exception):
    """A read or write the conversation rules do not allow (an unusable run id, a turn that cannot be stored)."""


def run_uuid(run_id: Any) -> str:
    """The run id as a canonical UUID string, or ChatStoreError (never an SQL error from a bad id)."""
    try:
        return str(uuid.UUID(str(run_id)))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ChatStoreError(f"invalid run id: {run_id!r}") from exc


class RunRecord(BaseModel):
    """The finished run a conversation is about, as the row holds it."""

    run_id: str
    agent: str
    model: str
    status: str
    input: dict[str, Any] = {}
    output: dict[str, Any] | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def is_finished(self) -> bool:
        """True once the run has a final status; a still-running run has no settled evidence to expand on."""
        return self.status != "running"


class CitationRecord(BaseModel):
    """One citation the run stored: a verbatim quote from a chunk, or a fact from a document record."""

    id: int
    document_id: int
    chunk_id: int | None = None
    kind: str
    claim: str
    quote: str | None = None
    ref_number: int


class NewTurn(BaseModel):
    """One turn to append. Validated here so a malformed turn never reaches the table (project rule 4)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=20000)
    status: TurnStatus
    refusal_reason: str | None = Field(default=None, max_length=200)
    cited_chunk_ids: list[int] = Field(default=[], max_length=50)
    cited_document_ids: list[int] = Field(default=[], max_length=50)
    cited_ledger_ids: list[int] = Field(default=[], max_length=50)
    model: str | None = Field(default=None, max_length=120)
    # None, never 0: a turn refused before any call was sent did not spend nothing-that-was-measured, it was
    # never measured at all (the rule migration 0008 states for runs.cost_usd).
    usage: dict[str, int] | None = None
    cost_usd: float | None = Field(default=None, ge=0)

    @field_validator("cited_chunk_ids", "cited_document_ids", "cited_ledger_ids")
    @classmethod
    def _positive_ids(cls, value: list[int]) -> list[int]:
        if any(not isinstance(item, int) or isinstance(item, bool) or item < 1 for item in value):
            raise ValueError("cited ids must be positive integers")
        return value

    @field_validator("usage")
    @classmethod
    def _known_usage_keys(cls, value: dict[str, int] | None) -> dict[str, int] | None:
        if value is None:
            return None
        unknown = sorted(set(value) - set(_USAGE_KEYS))
        if unknown:
            raise ValueError(f"unknown usage keys: {unknown}")
        if any(int(count) < 0 for count in value.values()):
            raise ValueError("token counts cannot be negative")
        return value


class ConversationTurn(BaseModel):
    """A stored turn, read back as it is."""

    id: int
    run_id: str
    turn_index: int
    question: str
    answer: str
    status: str
    refusal_reason: str | None = None
    cited_chunk_ids: list[int] = []
    cited_document_ids: list[int] = []
    cited_ledger_ids: list[int] = []
    model: str | None = None
    usage: dict[str, int] = {}
    cost_usd: float | None = None
    created_at: datetime | None = None


def read_run(conn: Any, run_id: str) -> RunRecord | None:
    """The run row a conversation is about, or None when there is no such run."""
    row = conn.execute(_RUN_SQL, (run_uuid(run_id),)).fetchone()
    if row is None:
        return None
    return RunRecord(
        run_id=str(row["id"]),
        agent=str(row["agent"]),
        model=str(row["model"]),
        status=str(row["status"]),
        input=row["input"] if isinstance(row["input"], dict) else {},
        output=row["output"] if isinstance(row["output"], dict) else None,
        started_at=row.get("started_at"),
        finished_at=row.get("finished_at"),
    )


def citations_for_run(conn: Any, run_id: str) -> list[CitationRecord]:
    """Every citation the run stored, in reference order (agent 3 stores only the claims that passed)."""
    rows = conn.execute(_CITATIONS_SQL, (run_uuid(run_id),)).fetchall()
    return [CitationRecord.model_validate(dict(row)) for row in rows]


def ledger_for_run(conn: Any, run_id: str, *, verified_only: bool = True) -> list[LedgerEntry]:
    """The run's 0007 ledger rows, verified ones only by default (a row that failed its check is not evidence)."""
    return entries_for_run(conn, run_uuid(run_id), verified_only=verified_only)


def retrieved_chunk_ids(citations: list[CitationRecord], ledger: list[LedgerEntry]) -> list[int]:
    """Every chunk id this run is on record as having retrieved and verified, sorted and without repeats.

    Taken from the two places that record one: a `citations` row with a `chunk_id`, and a `chunk_ref` ledger
    entry whose `source_ref` is `chunk:<id>`. Nothing else may be cited by a follow-up.
    """
    ids: set[int] = {c.chunk_id for c in citations if isinstance(c.chunk_id, int)}
    for entry in ledger:
        match = CHUNK_REF_PATTERN.fullmatch(entry.source_ref)
        if entry.kind == "chunk_ref" and match is not None:
            ids.add(int(match.group(1)))
    return sorted(ids)


def chunk_texts(conn: Any, chunk_ids: Sequence[int]) -> dict[int, str]:
    """The full body of each named chunk, keyed by chunk id (owner approved 2026-12-30).

    A follow-up previously saw only the run's verified *quotes* -- at most 40 words each, by agent 3's
    rule -- which is enough to re-state a claim and too little to expand on it. This reads the bodies of
    chunks **the run already retrieved**, so it widens what the model may *read* without widening what it
    may *cite*: the citable id sets in `RunContext` are still built from the evidence items, and the
    citation guard still refuses any id outside them. CONTRACT 21.2's rule is intact -- no new vector
    search, no new fetch, nothing the run did not already earn.

    Ids are coerced to `int` before they reach SQL, so a caller cannot smuggle anything else into the
    query, and an empty list short-circuits rather than issuing `= ANY('{}')`.
    """
    wanted = sorted({int(chunk_id) for chunk_id in chunk_ids})
    if not wanted:
        return {}
    rows = conn.execute(_CHUNK_TEXT_SQL, (wanted,)).fetchall()
    texts: dict[int, str] = {}
    for row in rows:
        record = dict(row)
        text = record.get("text")
        if isinstance(text, str) and text.strip():
            texts[int(record["id"])] = text
    missing = [chunk_id for chunk_id in wanted if chunk_id not in texts]
    if missing:
        # Not an error: a chunk can be deleted with its document long after a run cited it. The follow-up
        # simply falls back to the stored quote for that id, which is what it had before this existed.
        logger.warning("chat: %d of %d cited chunks have no readable body (ids %s)",
                       len(missing), len(wanted), missing[:10])
    return texts


def turns_for_run(conn: Any, run_id: str) -> list[ConversationTurn]:
    """Every stored turn of this run's conversation, oldest first."""
    rows = conn.execute(_TURNS_SQL, (run_uuid(run_id),)).fetchall()
    return [_turn(row) for row in rows]


def turn_count(conn: Any, run_id: str) -> int:
    """How many turns this run's conversation already holds (what `chat_max_turns` caps)."""
    row = conn.execute(_COUNT_SQL, (run_uuid(run_id),)).fetchone()
    return int(row["n"]) if row is not None else 0


def next_turn_index(conn: Any, run_id: str) -> int:
    """The index the next turn takes (0 for the first). The table's UNIQUE (run_id, turn_index) settles races."""
    row = conn.execute(_NEXT_INDEX_SQL, (run_uuid(run_id),)).fetchone()
    return int(row["next"]) if row is not None else 0


def append_turn(conn: Any, run_id: str, turn: NewTurn) -> tuple[int, int]:
    """Insert one turn and return (id, turn_index). No commit: the caller owns the transaction.

    The write rules run again here on a possibly mutated model, the way `ledger.append` re-validates its entry.
    """
    run = run_uuid(run_id)
    turn = NewTurn.model_validate(turn.model_dump())
    usage = turn.usage or {}
    row = conn.execute(
        _INSERT_SQL,
        (
            run,
            next_turn_index(conn, run),
            turn.question,
            turn.answer,
            turn.status,
            turn.refusal_reason,
            sorted(set(turn.cited_chunk_ids)),
            sorted(set(turn.cited_document_ids)),
            sorted(set(turn.cited_ledger_ids)),
            turn.model,
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            usage.get("cache_read_tokens"),
            usage.get("cache_write_tokens"),
            turn.cost_usd,
        ),
    ).fetchone()
    if row is None:  # an INSERT ... RETURNING that returns nothing cannot be reported as stored
        raise ChatStoreError(f"the turn for run {run} was not stored")
    logger.info("stored conversation turn %s (index %s) for run %s, status %s",
                row["id"], row["turn_index"], run, turn.status)
    return int(row["id"]), int(row["turn_index"])


def _turn(row: Any) -> ConversationTurn:
    """One stored row as a ConversationTurn, with the four token columns folded back into `usage`."""
    usage = {key: int(row[key]) for key in _USAGE_KEYS if row.get(key) is not None}
    return ConversationTurn(
        id=int(row["id"]),
        run_id=str(row["run_id"]),
        turn_index=int(row["turn_index"]),
        question=str(row["question"]),
        answer=str(row["answer"]),
        status=str(row["status"]),
        refusal_reason=row.get("refusal_reason"),
        cited_chunk_ids=[int(i) for i in (row.get("cited_chunk_ids") or [])],
        cited_document_ids=[int(i) for i in (row.get("cited_document_ids") or [])],
        cited_ledger_ids=[int(i) for i in (row.get("cited_ledger_ids") or [])],
        model=row.get("model"),
        usage=usage,
        cost_usd=None if row.get("cost_usd") is None else float(row["cost_usd"]),
        created_at=row.get("created_at"),
    )
