"""Conversation over a finished run (contract 21.3, ticket C1).

A follow-up question about run R is answered from R's own evidence: the run row's `output`, the `citations`
rows it stored and its verified 0007 ledger rows. A turn may **expand on** what the run retrieved and may not
**add** to it (contract 21.2) -- no vector search, no external fetch, no agent dispatch -- so a question the
run's evidence does not cover is refused, with an offer of a run that would cover it.

- `store`: the only database access (read a run's evidence, append an append-only turn; migration 0009);
- `context`: assembles one prompt from what was read, and refuses by being empty when the run holds nothing;
- `answer`: one model call, validated tool arguments, the existing citation guard, the per-turn budget.
"""
from __future__ import annotations

from bioagents.chat.answer import FollowUpAnswer, answer_followup
from bioagents.chat.context import RunContext, build_context, load_context
from bioagents.chat.store import ConversationTurn, NewTurn, append_turn, turns_for_run

__all__ = [
    "ConversationTurn",
    "FollowUpAnswer",
    "NewTurn",
    "RunContext",
    "answer_followup",
    "append_turn",
    "build_context",
    "load_context",
    "turns_for_run",
]
