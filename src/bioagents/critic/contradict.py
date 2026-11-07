"""Search the indexed corpus for evidence that might contradict a claim (contract 19.2).

`find_contradicting_evidence` builds **opposing** queries (the claim with its direction words flipped, and
"evidence against ...") and **null-result** queries ("no significant association ...", "failed to
replicate ...") from the claim text in code, runs each over the existing hybrid search
(`retrieval.search.hybrid_search`) across all three evidence tiers, and returns the de-duplicated candidate
chunks with their tier shown. Deciding whether a candidate really opposes the claim is the model's job;
any counter-claim it keeps must still pass the shared citation check, so every returned candidate is
recorded in the run's `RetrievalSession` by the tool layer (only candidates actually shown, full text);
`ContradictionSearch.retrieved` holds the full chunks for that, excluded from serialisation.

With nothing found the wording is "no contradicting evidence found in the indexed corpus of N documents"
-- a statement about this index, never "none exists". Results are tier `computational_prediction`
(a search outcome); each candidate keeps its own chunk tier, and a `computational_prediction` chunk is
never presented as literature.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from psycopg import Connection
from pydantic import BaseModel, Field

from bioagents.config import MIN_PUB_YEAR
from bioagents.retrieval.embedder import Embedder
from bioagents.retrieval.search import ALLOWED_TIERS, MAX_K, RetrievedChunk, hybrid_search

logger = logging.getLogger(__name__)

PREDICTION_TIER = "computational_prediction"
TOOL_VERSION = "bioagents.critic.contradict/0.1"
SEARCH_TIERS: tuple[str, ...] = tuple(sorted(ALLOWED_TIERS))
MAX_CLAIM_CHARS = 500
DEFAULT_K = 5
MAX_CANDIDATES = 30

NOTHING_FOUND = "no contradicting evidence found in the indexed corpus of {n} documents"

# Direction words and their opposites; applied both ways, whole words, case kept loosely (lower-cased).
_OPPOSITES: tuple[tuple[str, str], ...] = (
    ("increases", "decreases"), ("increased", "decreased"), ("increase", "decrease"),
    ("upregulated", "downregulated"), ("up-regulated", "down-regulated"), ("upregulates", "downregulates"),
    ("higher", "lower"), ("elevated", "reduced"), ("enhances", "impairs"), ("enhanced", "impaired"),
    ("promotes", "inhibits"), ("promoted", "inhibited"), ("activates", "suppresses"),
    ("activated", "suppressed"), ("protective", "harmful"), ("protects", "worsens"),
    ("gain", "loss"), ("more", "less"), ("positive", "negative"), ("risk", "protection"),
)
_SWAP: dict[str, str] = {**{a: b for a, b in _OPPOSITES}, **{b: a for a, b in _OPPOSITES}}
_SWAP_RE = re.compile(r"\b(" + "|".join(re.escape(word) for word in sorted(_SWAP, key=len, reverse=True)) + r")\b",
                      re.IGNORECASE)
# Lexical hints shown beside a candidate. They are not a stance: a chunk saying "did not" may still agree.
_NULL_CUES_RE = re.compile(
    r"\b(no significant|not significant(?:ly)?|did not|does not|no association|not associated|no difference|"
    r"no effect|failed to (?:replicate|reproduce|detect)|not replicated|no evidence|null result|"
    r"was not observed|were not observed|inconsistent with|contrary to|in contrast)\b",
    re.IGNORECASE,
)


class ContradictionQuery(BaseModel):
    """One query sent to the hybrid search, with why it was built."""

    kind: str  # "opposing" or "null_result"
    query: str
    hits: int = 0


class ContradictionCandidate(BaseModel):
    """One chunk that might oppose the claim: its citation fields, tier, text and which queries found it."""

    chunk_id: int
    document_id: int
    title: str
    pmid: str | None
    doi: str | None
    pub_year: int
    section: str
    evidence_tier: str
    score: float
    text: str
    found_by: list[str]
    null_result_cues: list[str]


class ContradictionSearch(BaseModel):
    """All candidates for one claim, the queries that found them, and the corpus size searched."""

    status: str  # "candidates" or "nothing_found"
    message: str
    claim_text: str
    queries: list[ContradictionQuery]
    candidates: list[ContradictionCandidate]
    n_documents_indexed: int
    tiers_searched: list[str]
    min_score: float | None
    notes: list[str] = Field(default_factory=list)
    evidence_tier: str = PREDICTION_TIER
    tool_version: str = TOOL_VERSION
    # The full chunks behind `candidates`, same order, for recording in a RetrievalSession; never serialised.
    retrieved: list[RetrievedChunk] = Field(default_factory=list, exclude=True)


def _clean_claim(claim_text: str) -> str:
    """The claim with whitespace collapsed and trailing punctuation removed; raises on blank or too long."""
    if not isinstance(claim_text, str):
        raise ValueError("claim_text must be text")
    text = " ".join(claim_text.split()).rstrip(".;:!? ")
    if not text:
        raise ValueError("claim_text must not be blank")
    if len(text) > MAX_CLAIM_CHARS:
        raise ValueError(f"claim_text must be at most {MAX_CLAIM_CHARS} characters")
    return text


def flip_direction(text: str) -> str | None:
    """The text with its first direction word replaced by its opposite, or None when it has none.

    Only one word is flipped: flipping two ("increases ... risk" -> "decreases ... protection") would
    restore the original meaning.
    """
    if not _SWAP_RE.search(text):
        return None
    return _SWAP_RE.sub(lambda match: _SWAP[match.group(0).lower()], text, count=1)


def build_contradiction_queries(claim_text: str) -> list[ContradictionQuery]:
    """Opposing and null-result search queries for a claim, built by fixed templates (no model)."""
    claim = _clean_claim(claim_text)
    queries: list[ContradictionQuery] = []
    flipped = flip_direction(claim)
    if flipped is not None and flipped.lower() != claim.lower():
        queries.append(ContradictionQuery(kind="opposing", query=flipped))
    queries.append(ContradictionQuery(kind="opposing", query=f"evidence against {claim}"))
    queries.append(ContradictionQuery(kind="null_result", query=f"no significant association {claim}"))
    queries.append(ContradictionQuery(kind="null_result", query=f"{claim} not replicated failed to replicate"))
    return queries


_COUNT_DOCUMENTS_SQL = """
    SELECT count(DISTINCT c.document_id) AS n
    FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE c.evidence_tier = ANY(%(tiers)s::text[]) AND d.pub_year >= %(min_year)s
"""


def count_indexed_documents(conn: Connection[Any], tiers: Sequence[str] = SEARCH_TIERS) -> int:
    """How many distinct documents the searched tiers hold (the N in the nothing-found sentence)."""
    with conn.cursor() as cur:
        cur.execute(_COUNT_DOCUMENTS_SQL, {"tiers": list(tiers), "min_year": MIN_PUB_YEAR})
        row = cur.fetchone()
    if row is None:
        return 0
    value = row["n"] if isinstance(row, dict) else row[0]
    return int(value or 0)


def _candidate(chunk: RetrievedChunk, found_by: list[str]) -> ContradictionCandidate:
    """A retrieved chunk as a candidate, with the lexical null-result cues found in its text."""
    cues: list[str] = []
    for match in _NULL_CUES_RE.finditer(chunk.text):
        cue = match.group(0).lower()
        if cue not in cues:
            cues.append(cue)
    return ContradictionCandidate(
        chunk_id=chunk.chunk_id, document_id=chunk.document_id, title=chunk.title, pmid=chunk.pmid,
        doi=chunk.doi, pub_year=chunk.pub_year, section=chunk.section, evidence_tier=chunk.evidence_tier,
        score=chunk.score, text=chunk.text, found_by=found_by, null_result_cues=cues[:8],
    )


def find_contradicting_evidence(
    claim_text: str,
    *,
    conn: Connection[Any],
    embedder: Embedder,
    k: int = DEFAULT_K,
    min_score: float | None = None,
    gene_id: str | None = None,
) -> ContradictionSearch:
    """Run opposing and null-result queries over hybrid search (all tiers) and return candidate chunks.

    The caller records the candidates it shows in its `RetrievalSession` (from `.retrieved`) so that a
    counter-claim citing them can pass the shared citation check. `min_score` is the retrieval floor
    (pass `Settings.retrieval_min_score`).
    """
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_K}")
    claim = _clean_claim(claim_text)
    queries = build_contradiction_queries(claim)
    found: dict[int, RetrievedChunk] = {}
    found_by: dict[int, list[str]] = {}
    best: dict[int, float] = {}
    for index, query in enumerate(queries):
        hits = hybrid_search(
            conn, embedder, query.query, k=k, evidence_tiers=SEARCH_TIERS, gene_id=gene_id, min_score=min_score
        )
        query.hits = len(hits)
        label = f"{query.kind}#{index}"
        for chunk in hits:
            found.setdefault(chunk.chunk_id, chunk)
            found_by.setdefault(chunk.chunk_id, []).append(label)
            best[chunk.chunk_id] = max(best.get(chunk.chunk_id, chunk.score), chunk.score)
    # Most queries first, then best fused score, then chunk id: deterministic.
    order = sorted(found, key=lambda cid: (-len(found_by[cid]), -best[cid], cid))[:MAX_CANDIDATES]
    retrieved = [found[cid].model_copy(update={"score": best[cid]}) for cid in order]
    candidates = [_candidate(chunk, found_by[chunk.chunk_id]) for chunk in retrieved]
    n_documents = count_indexed_documents(conn)
    notes = [
        "Candidates are retrieved passages, not counter-evidence: whether each one opposes the claim is for "
        "the reader to judge, and any counter-claim must cite a chunk_id with a verbatim quote.",
        "Each candidate carries its own evidence_tier; a computational_prediction chunk is not literature.",
    ]
    if candidates:
        status = "candidates"
        message = (f"{len(candidates)} candidate passage(s) from {len({c.document_id for c in candidates})} "
                   f"document(s) to read for possible contradiction (indexed corpus: {n_documents} documents).")
    else:
        status = "nothing_found"
        message = NOTHING_FOUND.format(n=n_documents) + "."
    return ContradictionSearch(
        status=status, message=message, claim_text=claim, queries=queries, candidates=candidates,
        n_documents_indexed=n_documents, tiers_searched=list(SEARCH_TIERS), min_score=min_score, notes=notes,
        retrieved=retrieved,
    )

