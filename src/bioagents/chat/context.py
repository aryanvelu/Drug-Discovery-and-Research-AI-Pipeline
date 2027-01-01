"""Assembling a follow-up's context out of a finished run (contract 21.3 item 2).

The context is **re-read, never re-earned**: the run row's `output`, the `citations` rows the run stored and
its verified 0007 ledger rows, plus the earlier turns of this conversation. There is no vector search, no
external fetch and no agent dispatch here, and there is nowhere in this module that could add one -- the only
database access it makes is through `chat.store`, whose reads are by run id alone.

Two consequences are deliberate:

- the set of ids a follow-up may cite is fixed by the run. `RunContext.chunk_ids`, `.document_ids` and
  `.ledger_ids` hold exactly the ids of the evidence items that were **shown** to the model, so an id the run never
  retrieved, and an id dropped because the context was too long, both fail the turn rather than being
  answered from text the model never saw;
- an empty context refuses. A run with no citations and no verified ledger rows holds nothing to expand on,
  and the honest answer is to say so (contract 21.2), not to let the model answer from its own memory.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from bioagents.chat import store
from bioagents.chat.store import CitationRecord, ConversationTurn, RunRecord
from bioagents.orchestrator.models import LedgerEntry

logger = logging.getLogger(__name__)

# Bounds on the prompt, not thresholds on the science: they cap what one turn sends, and whatever they leave
# out is counted in `omitted_items` and stated in the prompt, never dropped silently.
DEFAULT_MAX_CONTEXT_CHARS = 60_000
DEFAULT_HISTORY_TURNS = 6
_MAX_SUMMARY_LINES = 40
_MAX_LINE_CHARS = 1000
_MAX_HISTORY_ANSWER_CHARS = 2000

# Text fields an agent's `runs.output` may hold. Read by name and type-checked: an output of an unexpected
# shape contributes nothing rather than being dumped into the prompt whole.
_OUTPUT_TEXT_FIELDS = ("message", "summary", "answer", "conclusion")
_OUTPUT_LIST_FIELDS = (("claims", "statement"), ("specialist_results", "summary"), ("references", "text"))


class EvidenceItem(BaseModel):
    """One piece of evidence the run already earned, as the follow-up may cite it.

    A quote from a retrieved chunk is cited by `chunk_id`, a fact from a document record by `document_id`,
    and a verified 0007 ledger row by `ledger_id`. `cite_as` names which of the three this item is, so the
    model is never left to guess, and code checks the ids it returns against that same set.
    """

    kind: Literal["citation", "ledger"]
    chunk_id: int | None = None
    ledger_id: int | None = None
    document_id: int | None = None
    source_ref: str | None = None
    claim: str = ""
    quote: str | None = None
    #: The full body of the retrieved chunk this item quotes, when the run retrieved one (owner approved
    #: 2026-12-30). The quote stays alongside it: the quote is what agent 3 verified verbatim and what the
    #: run stands behind, while the body is context for expanding on it. Showing a body never makes a new
    #: id citable -- the citable sets are built from the items' ids, exactly as before.
    chunk_text: str | None = None
    evidence_tier: str | None = None
    produced_by: str | None = None

    def cite_as(self) -> str:
        """Which id the model must cite this item by: "chunk", "document", "ledger", or "none" when it has none."""
        if self.chunk_id is not None:
            return "chunk"
        if self.ledger_id is not None:
            return "ledger"
        if self.document_id is not None:
            return "document"
        return "none"

    def char_cost(self) -> int:
        """Roughly how much of the context budget this item takes (its text, which is nearly all of it)."""
        return (len(self.claim) + len(self.quote or "") + len(self.source_ref or "")
                + len(self.chunk_text or ""))

    def as_prompt_dict(self) -> dict[str, Any]:
        """The item as it goes into the prompt JSON, with the id the model must cite it by."""
        item: dict[str, Any] = {"cite_as": self.cite_as()}
        if self.chunk_id is not None:
            item["chunk_id"] = self.chunk_id
        if self.ledger_id is not None:
            item["ledger_id"] = self.ledger_id
        if self.document_id is not None:
            item["document_id"] = self.document_id
        if self.source_ref:
            item["source_ref"] = self.source_ref
        if self.claim:
            item["claim"] = self.claim
        if self.quote:
            item["quote"] = self.quote
        if self.chunk_text:
            # Named `chunk_text`, distinct from `quote`, so the model can tell the two apart: the quote is
            # the verbatim span agent 3 verified, the body is the passage it came from. The system prompt
            # says the same thing in words.
            item["chunk_text"] = self.chunk_text
        if self.evidence_tier:
            item["evidence_tier"] = self.evidence_tier
        if self.produced_by:
            item["produced_by"] = self.produced_by
        return item


class HistoryTurn(BaseModel):
    """An earlier turn of this conversation, as the prompt shows it back."""

    question: str
    answer: str


class RunContext(BaseModel):
    """Everything one follow-up turn may draw on, and nothing else."""

    run_id: str
    agent: str = ""
    run_status: str = ""
    run_question: str = ""
    run_answer_lines: list[str] = []
    items: list[EvidenceItem] = []
    chunk_ids: list[int] = []     # the chunk ids SHOWN above: the only chunk ids this turn may cite
    document_ids: list[int] = []  # likewise for the document records whose facts were shown
    ledger_ids: list[int] = []    # likewise for verified ledger rows
    omitted_items: int = 0      # evidence that did not fit the character budget (stated in the prompt)
    unverified_ledger_rows: int = 0  # rows whose check failed or never ran; never shown, counted so a refusal can say so
    history: list[HistoryTurn] = Field(default=[])

    def is_empty(self) -> bool:
        """True when the run holds nothing a follow-up could cite, so the turn must refuse (contract 21.3 item 2).

        The run's own prose is not enough on its own: an answer has to cite an id, and with no evidence item
        there is no id to cite.
        """
        return not self.items

    def prompt_payload(self, question: str) -> dict[str, Any]:
        """The user message as a plain dict: the run, its evidence, this conversation so far, and the question."""
        return {
            "run": {
                "run_id": self.run_id,
                "agent": self.agent,
                "status": self.run_status,
                "original_question": self.run_question,
            },
            "run_answer": self.run_answer_lines,
            "evidence": [item.as_prompt_dict() for item in self.items],
            "evidence_shown": len(self.items),
            "evidence_omitted": self.omitted_items,
            "citable_chunk_ids": self.chunk_ids,
            "citable_document_ids": self.document_ids,
            "citable_ledger_ids": self.ledger_ids,
            "earlier_turns": [turn.model_dump() for turn in self.history],
            "follow_up_question": question,
        }

    def prompt_json(self, question: str) -> str:
        """`prompt_payload` as JSON, so evidence text cannot break out of its field."""
        return json.dumps(self.prompt_payload(question), ensure_ascii=False, sort_keys=False)


def _clean_line(value: Any) -> str | None:
    """One readable line of text from a value of unknown type, or None."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not any(ch.isalnum() for ch in text):
        return None
    return text[:_MAX_LINE_CHARS]


def summarise_output(output: Mapping[str, Any] | None) -> list[str]:
    """What the run itself said, as lines, read from the text fields an agent's output is known to hold.

    Deliberately narrow and type-checked: an output shaped in a way this does not recognise contributes no
    lines, which shows up as a short context, rather than putting arbitrary JSON into the prompt.
    """
    if not isinstance(output, Mapping):
        return []
    lines: list[str] = []
    for field in _OUTPUT_TEXT_FIELDS:
        line = _clean_line(output.get(field))
        if line:
            lines.append(line)
    for field, inner in _OUTPUT_LIST_FIELDS:
        values = output.get(field)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            continue
        for value in values:
            line = _clean_line(value.get(inner)) if isinstance(value, Mapping) else None
            if line:
                lines.append(line)
    # dict.fromkeys keeps the first occurrence and drops repeats (a message repeated as a claim).
    return list(dict.fromkeys(lines))[:_MAX_SUMMARY_LINES]


def _citation_item(citation: CitationRecord) -> EvidenceItem:
    """One stored citation as an evidence item (a quote carries its chunk id; a metadata fact carries none)."""
    return EvidenceItem(
        kind="citation",
        chunk_id=citation.chunk_id if citation.kind == "quote" else None,
        document_id=citation.document_id,
        claim=citation.claim,
        quote=citation.quote,
        evidence_tier="literature",
    )


def _ledger_item(entry: LedgerEntry) -> EvidenceItem:
    """One verified ledger row as an evidence item, cited by its ledger id."""
    return EvidenceItem(
        kind="ledger",
        ledger_id=entry.id,
        source_ref=entry.source_ref,
        claim=entry.claim_text,
        quote=entry.quote,
        evidence_tier=entry.evidence_tier,
        produced_by=entry.produced_by,
    )


def _history(turns: Sequence[ConversationTurn], history_turns: int) -> list[HistoryTurn]:
    """The last `history_turns` answered turns, oldest first, each answer bounded.

    Only answered turns: replaying a refusal would invite the model to argue with it, and a refusal holds no
    evidence to expand on.
    """
    if history_turns <= 0:
        return []
    answered = [turn for turn in turns if turn.status == "answered"]
    return [
        HistoryTurn(question=turn.question[:_MAX_LINE_CHARS],
                    answer=turn.answer[:_MAX_HISTORY_ANSWER_CHARS])
        for turn in answered[-history_turns:]
    ]


def _run_question(run: RunRecord) -> str:
    """The question the run itself was given, from its recorded input (empty when it recorded none)."""
    for field in ("question", "query", "claim", "hypothesis"):
        line = _clean_line(run.input.get(field)) if isinstance(run.input, Mapping) else None
        if line:
            return line
    return ""


def build_context(
    run: RunRecord,
    citations: Sequence[CitationRecord],
    ledger: Sequence[LedgerEntry],
    turns: Sequence[ConversationTurn] = (),
    *,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    history_turns: int = DEFAULT_HISTORY_TURNS,
    unverified_ledger_rows: int = 0,
    chunk_texts: Mapping[int, str] | None = None,
) -> RunContext:
    """Assemble one run's evidence into the context a follow-up turn may use. Pure: no database, no network.

    `ledger` is expected to hold verified rows only (`store.ledger_for_run` reads them that way); any row
    marked unverified is skipped here as well, so a failed check cannot be laundered into evidence by a
    caller that passed the wrong list.

    Items past `max_chars` are left out and counted in `omitted_items`; they are not citable, because the
    model is never shown them.
    """
    items: list[EvidenceItem] = []
    budget = max(0, int(max_chars))
    used = 0
    omitted = 0
    candidates = [_citation_item(c) for c in citations]
    candidates += [_ledger_item(e) for e in ledger if e.verified]
    # Attach the retrieved chunk bodies, if the caller read them. Only to items that already carry that
    # chunk id, so a body can never introduce an id the run did not retrieve: the citable sets below are
    # still built from the items, and the citation guard still checks against those sets.
    if chunk_texts:
        for item in candidates:
            if item.chunk_id is not None:
                body = chunk_texts.get(item.chunk_id)
                if body:
                    item.chunk_text = body
    skipped_unverified = sum(1 for e in ledger if not e.verified)
    for item in candidates:
        cost = item.char_cost()
        if used + cost > budget and items:  # always show at least one item, however long it is
            omitted += 1
            continue
        used += cost
        items.append(item)
    if omitted:
        logger.warning("run %s: %d of %d evidence items did not fit the %d-character context budget",
                       run.run_id, omitted, len(candidates), budget)
    return RunContext(
        run_id=run.run_id,
        agent=run.agent,
        run_status=run.status,
        run_question=_run_question(run),
        run_answer_lines=summarise_output(run.output),
        items=items,
        chunk_ids=sorted({item.chunk_id for item in items if item.chunk_id is not None}),
        # Every document shown, including the ones a quote came from: a document the run cited is a document a
        # follow-up may cite, and refusing the id of a paper the run quoted would be a guard refusing correct output.
        document_ids=sorted({item.document_id for item in items if item.document_id is not None}),
        ledger_ids=sorted({item.ledger_id for item in items if item.ledger_id is not None}),
        omitted_items=omitted,
        unverified_ledger_rows=unverified_ledger_rows + skipped_unverified,
        history=_history(turns, history_turns),
    )


def load_context(
    conn: Any,
    run_id: str,
    *,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    history_turns: int = DEFAULT_HISTORY_TURNS,
) -> RunContext | None:
    """Read one run's evidence and conversation from the database and assemble it; None when the run is unknown.

    The only reads are by run id: the run row, its citations, its verified ledger rows and its turns.
    """
    run = store.read_run(conn, run_id)
    if run is None:
        return None
    citations = store.citations_for_run(conn, run_id)
    all_rows = store.ledger_for_run(conn, run_id, verified_only=False)
    verified = [entry for entry in all_rows if entry.verified]
    unverified = len(all_rows) - len(verified)
    turns = store.turns_for_run(conn, run_id)
    # The bodies of the chunks this run retrieved, for the ids it is on record as having retrieved and
    # nothing else (owner approved 2026-12-30). `retrieved_chunk_ids` is the same function the citation
    # guard's allowed set is derived from, so reading can never reach past citing.
    bodies = store.chunk_texts(conn, store.retrieved_chunk_ids(citations, verified))
    logger.info("run %s: %d citations, %d verified ledger rows (%d unverified), %d earlier turns, "
                "%d chunk bodies", run.run_id, len(citations), len(verified), unverified, len(turns),
                len(bodies))
    return build_context(run, citations, verified, turns, max_chars=max_chars,
                         history_turns=history_turns, unverified_ledger_rows=unverified,
                         chunk_texts=bodies)
