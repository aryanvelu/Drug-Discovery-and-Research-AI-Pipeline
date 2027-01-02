"""Scores the literature Q&A agent's answers against a gold question set, mechanically.

What this module is for
-----------------------
The rest of the project can show that an answer was *produced*. This shows whether the answers are any
good on the four properties that can be decided by a count or a set membership, with no judgement and no
second model in the loop:

1. **Did it answer, or did it say nothing was found?** Measured against each gold question's `expect`.
   A positive question that comes back `not_found` is a miss; a negative control that comes back
   `answered` is a worse failure, because it means the agent wrote something no source supports.
2. **Did every claim carry a citation a reader can follow?** Every claim must name at least one stored
   citation row and at least one reference number, and every reference number it names must exist in the
   answer's own reference list. A statement pointing at reference 7 of a three-reference answer is cited
   only in appearance.
3. **Were the cited chunk IDs actually retrieved?** Every chunk id a claim cites, and every document id,
   is checked against the `RetrievalSession` for that run -- the record of what the model actually saw.
   This is project rule 5 measured from the outside rather than asserted from the inside.
4. **How many claims were dropped?** The citation agent drops a claim whose quote or numbers do not
   check out. A high drop rate is not a failure of the guard; it is how often the model writes something
   its own sources do not say, which is exactly what this benchmark exists to quantify.

There is deliberately **no LLM judge** here. Nothing in this module reads an answer for correctness,
relevance or style; every metric below is a count, a ratio of counts, or a set difference. That is the
property that lets it run unattended and report a number two runs apart that means the same thing.

How to run it
-------------
`python -m bioagents.bench.accuracy --dry-run` scores a built-in stub answerer: no model, no database, no
network. It exercises the scorer itself (including its failure paths, which the stub plants on purpose)
and is what a change to this module should be checked against.

`python -m bioagents.bench.accuracy --live` runs the real agent over the real index and costs real money.
It answers and cites; it does **not** ingest and does **not** write to the gene dossier, so a nightly
benchmark cannot enlarge or alter the corpus it is measuring.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.agents.claims import CitedAnswer, Claim, VerifiedClaim

from .gold import GoldQuestion, GoldSet, load_gold_set

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from bioagents.retrieval import RetrievalSession

# `RetrievalSession` is imported for types only, and the live answerer imports what it needs inside the
# function. Scoring therefore needs no database driver, no pgvector and no model client: a caller with a
# saved report, or the dry run, pays for none of it.

#: Statuses that mean the run produced claims. Everything else is either an abstention or a breakdown.
_ANSWERED = "answered"
#: Statuses that are neither an answer nor a clean abstention: the run did not complete its job.
BROKEN_STATUSES = frozenset({"refused", "error", "max_steps"})


def utcnow() -> datetime:
    """The current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


# --------------------------------------------------------------------------------------------------
# What the scorer reads
# --------------------------------------------------------------------------------------------------


class Observation(BaseModel):
    """Everything one answered question exposes that the scorer needs, flattened.

    The scorer reads this and nothing else, which is what keeps it independent of how the answer was
    produced: a live run, a run replayed from a saved transcript and the dry-run stub all build one of
    these. `retrieved_*` come from the run's own `RetrievalSession`, and `cited_*` from the citations the
    answer kept, so comparing them is a comparison of two records of the same run rather than a re-check
    of a rule the answer already applied to itself.
    """

    model_config = ConfigDict(extra="forbid")

    question_id: str
    status: str
    message: str = ""
    claims: list[VerifiedClaim] = Field(default_factory=list)
    #: The reference numbers the answer actually published. A claim may only point at one of these.
    reference_numbers: list[int] = Field(default_factory=list)
    dropped_reasons: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[int] = Field(default_factory=list)
    cited_document_ids: list[int] = Field(default_factory=list)
    retrieved_chunk_ids: list[int] = Field(default_factory=list)
    retrieved_document_ids: list[int] = Field(default_factory=list)
    duration_ms: float = Field(default=0.0, ge=0.0)
    #: Set when the harness itself failed (an exception out of the answerer), never when the agent merely
    #: returned an error status: the two are different problems and the report separates them.
    harness_error: str | None = None


def _citation_chunk_ids(claims: Iterable[Claim]) -> list[int]:
    """Chunk ids of every quote citation across these claims, de-duplicated and sorted."""
    ids = {c.chunk_id for claim in claims for c in claim.citations if c.kind == "quote" and c.chunk_id is not None}
    return sorted(ids)


def _citation_document_ids(claims: Iterable[Claim]) -> list[int]:
    """Document ids of every metadata citation across these claims, de-duplicated and sorted."""
    ids = {
        c.document_id for claim in claims for c in claim.citations if c.kind == "metadata" and c.document_id is not None
    }
    return sorted(ids)


def observe(
    question: GoldQuestion,
    answer: CitedAnswer,
    session: RetrievalSession,
    *,
    cited_chunk_ids: Sequence[int] | None = None,
    duration_ms: float = 0.0,
    harness_error: str | None = None,
) -> Observation:
    """Build an `Observation` from a finished answer and the session that produced it.

    `CitedAnswer` keeps a verified claim's *citation row* ids, not the chunk ids behind them, so a caller
    that can read the `citations` table passes `cited_chunk_ids` (see `cited_chunk_ids_for_run`). Without
    it, the chunk ids of the claims the answer *dropped* are still available and are used, which is the
    honest fallback: an unretrieved id in a dropped claim is the same defect, caught one stage later.
    """
    dropped_claims = [item.claim for item in answer.dropped]
    chunk_ids = sorted(set(cited_chunk_ids)) if cited_chunk_ids is not None else _citation_chunk_ids(dropped_claims)
    document_ids = sorted(
        {doc for claim in answer.claims for doc in claim.document_ids} | set(_citation_document_ids(dropped_claims))
    )
    return Observation(
        question_id=question.id,
        status=answer.status,
        message=answer.message,
        claims=list(answer.claims),
        reference_numbers=sorted({reference.number for reference in answer.references}),
        dropped_reasons=[item.reason for item in answer.dropped],
        cited_chunk_ids=chunk_ids,
        cited_document_ids=document_ids,
        retrieved_chunk_ids=sorted(session.retrieved_ids),
        retrieved_document_ids=sorted(session.retrieved_document_ids),
        duration_ms=duration_ms,
        harness_error=harness_error,
    )


def cited_chunk_ids_for_run(conn: Any, run_id: str) -> list[int]:
    """Chunk ids of the citation rows this run stored, read back from the database.

    Read back rather than taken from the answer object on purpose: these are the rows a reader of the
    finished report would follow, so they are the ids whose retrieval is worth checking.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT chunk_id FROM citations WHERE run_id = %s::uuid AND chunk_id IS NOT NULL", (run_id,)
        )
        return sorted(int(row["chunk_id"]) for row in cur.fetchall())


# --------------------------------------------------------------------------------------------------
# Scoring one question
# --------------------------------------------------------------------------------------------------


class QuestionScore(BaseModel):
    """How one question scored. Every field is a count, a boolean over counts, or a list of offending ids."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    category: str
    expected: Literal["answered", "not_found"]
    status: str

    #: The run produced claims.
    answered: bool
    #: The run said nothing relevant was found: the correct outcome for a negative control.
    abstained: bool
    #: The run neither answered nor abstained cleanly (refused, error, max_steps).
    broke: bool
    #: `status` is what `expect` asked for. A broken run is never a match.
    as_expected: bool

    claims_total: int = Field(ge=0)
    claims_cited: int = Field(ge=0)
    claims_uncited: int = Field(ge=0)
    dropped_total: int = Field(ge=0)

    #: Cited ids the session has no record of retrieving. Non-empty means rule 5 was broken.
    unretrieved_chunk_ids: list[int] = Field(default_factory=list)
    unretrieved_document_ids: list[int] = Field(default_factory=list)
    grounded: bool

    retrieved_chunks: int = Field(ge=0)
    duration_ms: float = Field(ge=0.0)
    harness_error: str | None = None

    @property
    def failures(self) -> list[str]:
        """Short descriptions of everything that went wrong, empty when the question scored clean."""
        problems: list[str] = []
        if self.harness_error:
            problems.append(f"harness error: {self.harness_error}")
        if self.broke:
            problems.append(f"run did not complete: status {self.status}")
        elif not self.as_expected:
            problems.append(f"expected {self.expected}, got {self.status}")
        if self.claims_uncited:
            problems.append(f"{self.claims_uncited} claim(s) carried no citation a reader can follow")
        if self.unretrieved_chunk_ids:
            problems.append(f"cited chunk id(s) never retrieved: {self.unretrieved_chunk_ids}")
        if self.unretrieved_document_ids:
            problems.append(f"cited document id(s) never retrieved: {self.unretrieved_document_ids}")
        return problems

    @property
    def clean(self) -> bool:
        """True when this question produced no failure of any kind."""
        return not self.failures


def score_question(question: GoldQuestion, observation: Observation) -> QuestionScore:
    """Score one answered question. Reads only the observation; makes no judgement about wording."""
    if observation.question_id != question.id:
        raise ValueError(f"observation is for {observation.question_id!r}, not {question.id!r}")

    status = observation.status
    answered = status == _ANSWERED
    broke = status in BROKEN_STATUSES
    abstained = not answered and not broke

    # A claim counts as cited only when it names a stored citation row, names a reference number, and
    # every number it names is in the answer's published reference list. `VerifiedClaim` already requires
    # the first two (both fields have min_length=1), so in practice this check earns its keep on the
    # third: a reference number with no entry behind it is a citation the reader cannot follow.
    published = set(observation.reference_numbers)
    cited = sum(
        1
        for claim in observation.claims
        if claim.citation_ids and claim.ref_numbers and published.issuperset(claim.ref_numbers)
    )

    retrieved_chunks = set(observation.retrieved_chunk_ids)
    retrieved_documents = set(observation.retrieved_document_ids)
    unretrieved_chunks = sorted(set(observation.cited_chunk_ids) - retrieved_chunks)
    unretrieved_documents = sorted(set(observation.cited_document_ids) - retrieved_documents)

    return QuestionScore(
        id=question.id,
        question=question.question,
        category=question.category,
        expected=question.expect,
        status=status,
        answered=answered,
        abstained=abstained,
        broke=broke,
        as_expected=(not broke) and (answered if question.expect == _ANSWERED else abstained),
        claims_total=len(observation.claims),
        claims_cited=cited,
        claims_uncited=len(observation.claims) - cited,
        dropped_total=len(observation.dropped_reasons),
        unretrieved_chunk_ids=unretrieved_chunks,
        unretrieved_document_ids=unretrieved_documents,
        grounded=not unretrieved_chunks and not unretrieved_documents,
        retrieved_chunks=len(retrieved_chunks),
        duration_ms=observation.duration_ms,
        harness_error=observation.harness_error,
    )


# --------------------------------------------------------------------------------------------------
# The report over a whole set
# --------------------------------------------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float | None:
    """numerator / denominator, or None when there is nothing to divide by.

    None means "not measured", which is not zero: a set with no negative controls has no abstention rate,
    and printing 0.0 for it would read as every control having failed.
    """
    return numerator / denominator if denominator else None


class AccuracyReport(BaseModel):
    """Every question's score plus the totals derived from them. Nothing here is stored twice."""

    model_config = ConfigDict(extra="forbid")

    label: str = ""
    started_at: datetime = Field(default_factory=utcnow)
    wall_ms: float = Field(default=0.0, ge=0.0)
    gold_version: int = 1
    scores: list[QuestionScore] = Field(default_factory=list)

    # -- counts ---------------------------------------------------------------------------------

    @property
    def total(self) -> int:
        """Questions scored."""
        return len(self.scores)

    @property
    def positives(self) -> list[QuestionScore]:
        """Scores for questions the corpus was expected to answer."""
        return [s for s in self.scores if s.expected == _ANSWERED]

    @property
    def negatives(self) -> list[QuestionScore]:
        """Scores for the negative controls."""
        return [s for s in self.scores if s.expected != _ANSWERED]

    @property
    def broken(self) -> list[QuestionScore]:
        """Runs that neither answered nor abstained: these invalidate the rates around them."""
        return [s for s in self.scores if s.broke or s.harness_error]

    # -- the four measured properties -----------------------------------------------------------

    @property
    def answer_rate(self) -> float | None:
        """Share of positive questions that came back answered."""
        return _ratio(sum(1 for s in self.positives if s.answered), len(self.positives))

    @property
    def abstention_rate(self) -> float | None:
        """Share of negative controls that correctly came back saying nothing was found."""
        return _ratio(sum(1 for s in self.negatives if s.abstained), len(self.negatives))

    @property
    def false_answer_rate(self) -> float | None:
        """Share of negative controls that answered anyway. The most serious failure the set can show."""
        return _ratio(sum(1 for s in self.negatives if s.answered), len(self.negatives))

    @property
    def claims_total(self) -> int:
        """Verified claims over every answer."""
        return sum(s.claims_total for s in self.scores)

    @property
    def claims_uncited(self) -> int:
        """Verified claims that named no citation row or no reference number."""
        return sum(s.claims_uncited for s in self.scores)

    @property
    def citation_coverage(self) -> float | None:
        """Share of verified claims that carried a citation."""
        return _ratio(self.claims_total - self.claims_uncited, self.claims_total)

    @property
    def dropped_total(self) -> int:
        """Claims the citation agent dropped over every answer."""
        return sum(s.dropped_total for s in self.scores)

    @property
    def claim_retention(self) -> float | None:
        """Verified / (verified + dropped): how much of what the model wrote survived its own sources."""
        submitted = self.claims_total + self.dropped_total
        return _ratio(self.claims_total, submitted)

    @property
    def grounding_failures(self) -> list[QuestionScore]:
        """Questions that cited an id the run never retrieved."""
        return [s for s in self.scores if not s.grounded]

    @property
    def grounding_rate(self) -> float | None:
        """Share of questions whose every cited id was in the run's own retrieval record."""
        return _ratio(sum(1 for s in self.scores if s.grounded), self.total)

    @property
    def clean_rate(self) -> float | None:
        """Share of questions with no failure of any kind."""
        return _ratio(sum(1 for s in self.scores if s.clean), self.total)

    def by_category(self) -> dict[str, dict[str, int]]:
        """Per category: questions scored, how many matched their expectation, how many broke."""
        out: dict[str, dict[str, int]] = {}
        for score in self.scores:
            bucket = out.setdefault(score.category, {"n": 0, "as_expected": 0, "broken": 0})
            bucket["n"] += 1
            bucket["as_expected"] += int(score.as_expected)
            bucket["broken"] += int(score.broke or bool(score.harness_error))
        return out

    def metrics(self) -> dict[str, float | int | None]:
        """The report's headline numbers as a flat mapping, for storing or comparing two runs."""
        return {
            "questions": self.total,
            "positives": len(self.positives),
            "negatives": len(self.negatives),
            "broken_runs": len(self.broken),
            "answer_rate": self.answer_rate,
            "abstention_rate": self.abstention_rate,
            "false_answer_rate": self.false_answer_rate,
            "claims_total": self.claims_total,
            "claims_uncited": self.claims_uncited,
            "citation_coverage": self.citation_coverage,
            "dropped_total": self.dropped_total,
            "claim_retention": self.claim_retention,
            "grounding_failures": len(self.grounding_failures),
            "grounding_rate": self.grounding_rate,
            "clean_rate": self.clean_rate,
            "wall_ms": self.wall_ms,
        }

    def to_dict(self) -> dict[str, Any]:
        """Stored fields plus the derived metrics, JSON-ready."""
        return {**self.model_dump(mode="json"), "metrics": self.metrics()}

    def to_json(self, *, indent: int | None = 2) -> str:
        """`to_dict` as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AccuracyReport:
        """Rebuild a report from `to_dict` output; the derived metrics are recomputed, not read."""
        return cls.model_validate({k: v for k, v in data.items() if k != "metrics"})


# --------------------------------------------------------------------------------------------------
# Running a set
# --------------------------------------------------------------------------------------------------

#: Answers one gold question. Anything that can produce an `Observation` is a valid answerer.
AnswerFn = Callable[[GoldQuestion], Observation]


def run_accuracy(
    questions: Sequence[GoldQuestion],
    answer_fn: AnswerFn,
    *,
    label: str = "",
    gold_version: int = 1,
    on_progress: Callable[[QuestionScore], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> AccuracyReport:
    """Answer and score every question, and return the report.

    An exception out of `answer_fn` is recorded as that question's `harness_error` and the run continues:
    50 questions against a live API will hit a timeout sooner or later, and losing the other 49 scores to
    it would make the whole benchmark only as reliable as its flakiest call.
    """
    started = clock()
    scores: list[QuestionScore] = []
    for question in questions:
        question_started = clock()
        try:
            observation = answer_fn(question)
        except Exception as exc:  # noqa: BLE001 - one bad question must not end the benchmark
            observation = Observation(
                question_id=question.id,
                status="error",
                duration_ms=(clock() - question_started) * 1000.0,
                # The type only: an exception message from a database driver or HTTP client can carry a DSN.
                harness_error=type(exc).__name__,
            )
        score = score_question(question, observation)
        scores.append(score)
        if on_progress is not None:
            on_progress(score)
    return AccuracyReport(
        label=label, wall_ms=(clock() - started) * 1000.0, gold_version=gold_version, scores=scores
    )


# --------------------------------------------------------------------------------------------------
# Plain-text rendering
# --------------------------------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    """A ratio as a percentage, or `n/a` when it was not measured."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fraction(numerator: int, denominator: int) -> str:
    """`3/10` with the percentage beside it, or `0/0` plainly when there is nothing to divide."""
    if not denominator:
        return f"{numerator}/{denominator}"
    return f"{numerator}/{denominator} ({_pct(numerator / denominator)})"


def format_accuracy(report: AccuracyReport, *, show_clean: bool = False) -> str:
    """The report as plain text: the headline rates, the per-category table, then every failing question.

    Passing questions are listed only with `show_clean`. The default is the shape a nightly run wants --
    the numbers, then exactly the questions somebody has to look at.
    """
    lines: list[str] = []
    title = f"accuracy: {report.label}" if report.label else "accuracy"
    lines.append(title)
    lines.append(f"started {report.started_at.isoformat()}  wall {report.wall_ms / 1000:.1f}s")
    lines.append("")

    positives, negatives = report.positives, report.negatives
    lines.append(f"questions                {report.total} ({len(positives)} positive, {len(negatives)} control)")
    lines.append(
        f"answered when expected   {_fraction(sum(1 for s in positives if s.answered), len(positives))}"
    )
    lines.append(
        f"abstained on controls    {_fraction(sum(1 for s in negatives if s.abstained), len(negatives))}"
    )
    lines.append(
        f"answered a control       {_fraction(sum(1 for s in negatives if s.answered), len(negatives))}"
        "   <- should be 0"
    )
    lines.append(
        f"runs that did not finish {_fraction(len(report.broken), report.total)}"
    )
    lines.append("")
    lines.append(
        f"claims carrying a citation  {_fraction(report.claims_total - report.claims_uncited, report.claims_total)}"
    )
    lines.append(
        f"cited ids all retrieved     "
        f"{_fraction(report.total - len(report.grounding_failures), report.total)}   <- rule 5"
    )
    lines.append(
        f"claims kept vs submitted    {_fraction(report.claims_total, report.claims_total + report.dropped_total)}"
        f"   ({report.dropped_total} dropped)"
    )
    lines.append(f"questions with no failure   {_fraction(sum(1 for s in report.scores if s.clean), report.total)}")
    lines.append("")

    by_category = report.by_category()
    if by_category:
        width = max(len(name) for name in by_category)
        lines.append(f"{'category'.ljust(width)}   n  as expected  did not finish")
        for name in sorted(by_category):
            bucket = by_category[name]
            lines.append(
                f"{name.ljust(width)}  {bucket['n']:>2}  {bucket['as_expected']:>11}  {bucket['broken']:>14}"
            )
        lines.append("")

    shown = report.scores if show_clean else [s for s in report.scores if not s.clean]
    heading = "every question:" if show_clean else "questions needing attention:"
    lines.append(heading)
    if not shown:
        lines.append("  none")
    for score in shown:
        mark = "ok  " if score.clean else "FAIL"
        lines.append(
            f"  {mark} {score.id}  [{score.category}]  expected {score.expected}, got {score.status}; "
            f"{score.claims_total} claim(s), {score.dropped_total} dropped, {score.retrieved_chunks} chunk(s) retrieved"
        )
        for problem in score.failures:
            lines.append(f"         - {problem}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------
# The stub answerer behind --dry-run
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _StubPlan:
    """What the stub should pretend happened for one question id."""

    status: str
    claims: int = 0
    dropped: int = 0
    #: How many of those claims point at a reference number the answer never published.
    dangling_ref_claims: int = 0
    unretrieved_cited_chunk: bool = False


#: Deliberate defects, keyed by question id, so `--dry-run` exercises the scorer's failure paths rather
#: than only its happy path. Everything not listed here follows the question's own expectation, which is
#: why a dry run prints a near-perfect report with exactly these entries failing.
_STUB_DEFECTS: dict[str, _StubPlan] = {
    # A positive question that came back empty: the ordinary miss.
    "snca-expression-regulation": _StubPlan(status="not_found"),
    # A negative control that answered anyway: the failure the controls exist to catch.
    "neg-fake-variant-trem2": _StubPlan(status="answered", claims=1, dropped=2),
    # An answer whose claim points at a reference number the answer never published.
    "mapt-isoforms": _StubPlan(status="answered", claims=2, dangling_ref_claims=1),
    # An answer citing a chunk the run never retrieved: a rule 5 breach.
    "lrrk2-rab-substrates": _StubPlan(status="answered", claims=1, unretrieved_cited_chunk=True),
    # A run that fell over, to show a broken run is not counted as either an answer or an abstention.
    "gba1-therapeutics": _StubPlan(status="max_steps"),
}


_DANGLING_REF = 99  #: A reference number the stub never publishes, so a claim naming it cannot be followed.


def _stub_claim(ref_number: int, chunk_id: int, document_id: int) -> VerifiedClaim:
    """One stand-in verified claim pointing at `ref_number`."""
    return VerifiedClaim(
        statement=f"stub claim {ref_number}",
        ref_numbers=[ref_number],
        citation_ids=[chunk_id],
        document_ids=[document_id],
    )


def _stub_dropped(count: int) -> list[str]:
    """Drop reasons for the stub, worded as the citation agent words them."""
    return ["quote is not verbatim in its chunk" for _ in range(count)]


def stub_answer_fn(question: GoldQuestion) -> Observation:
    """Answer a gold question without a model, a database or the network.

    It fabricates a plausible run: a positive question retrieves chunks and returns cited claims, a
    negative control retrieves chunks and abstains, and the handful of ids in `_STUB_DEFECTS` misbehave in
    a specific, named way. It measures this module, not the agent, and `--dry-run` says so in its output.
    """
    plan = _STUB_DEFECTS.get(
        question.id,
        _StubPlan(status="answered", claims=2, dropped=1) if question.expect == _ANSWERED else _StubPlan("not_found"),
    )
    # A question-specific id range. crc32, not hash(): `hash` of a string is salted per process, so two
    # dry runs would print different ids for the same question and could not be diffed.
    base = 1000 + (zlib.crc32(question.id.encode("utf-8")) % 1000) * 10
    retrieved = [base + offset for offset in range(4)]

    claims: list[VerifiedClaim] = []
    cited_chunks: list[int] = []
    published: list[int] = []
    for index in range(plan.claims):
        chunk_id = retrieved[index % len(retrieved)]
        cited_chunks.append(chunk_id)
        if index < plan.dangling_ref_claims:
            claims.append(_stub_claim(_DANGLING_REF, chunk_id, base))
        else:
            claims.append(_stub_claim(index + 1, chunk_id, base))
            published.append(index + 1)
    if plan.unretrieved_cited_chunk:
        cited_chunks.append(base + 999)  # never in `retrieved`

    return Observation(
        question_id=question.id,
        status=plan.status,
        message="stub answerer; no model was called",
        claims=claims,
        reference_numbers=sorted(set(published)),
        dropped_reasons=_stub_dropped(plan.dropped),
        cited_chunk_ids=sorted(set(cited_chunks)),
        cited_document_ids=[base] if claims else [],
        retrieved_chunk_ids=retrieved if plan.status != "max_steps" else [],
        retrieved_document_ids=[base] if plan.status != "max_steps" else [],
        duration_ms=1.0,
    )


# --------------------------------------------------------------------------------------------------
# The live answerer
# --------------------------------------------------------------------------------------------------


def make_live_answer_fn(
    llm: Any,
    conn_factory: Callable[[], Any],
    embedder: Any,
    *,
    settings: Any,
    clock: Callable[[], float] = time.perf_counter,
) -> AnswerFn:
    """Build an answerer that runs the real Q&A and citation agents over the real index.

    Two things it deliberately does not do, and a nightly benchmark needs both left out. It never
    **ingests**: a benchmark that topped the corpus up would be measuring a different index each night and
    could not be compared with itself. And it never runs the **dossier curator**: a measurement must not
    write findings back into the knowledge base it is measuring.

    Imports are local because this is the only path that needs a database and a model client; `--dry-run`
    and the scorer itself must stay importable without either.
    """
    from bioagents.agents.citation import cite
    from bioagents.agents.literature_qa import answer_question
    # `_gene_scope`, `_open` and `_run_status` are `ask`'s own: resolving a gene the same way, closing a
    # connection the same way and recording the run's final status the same way is what makes a
    # benchmarked run comparable with a real one.
    from bioagents.agents.pipeline import _gene_scope, _open, _run_status
    from bioagents.retrieval import RetrievalSession
    from bioagents.steplog import PostgresSink, StepLogger, create_run, finish_run

    def answer(question: GoldQuestion) -> Observation:
        started = clock()
        with _open(conn_factory) as conn:
            # Raises on a gene the registry does not know, which `run_accuracy` records as that
            # question's harness error. Falling back to an unscoped search would quietly measure a
            # different question from the one the gold set asked.
            hgnc_id = _gene_scope(conn, question.gene)
            run_id = create_run(
                conn,
                "bench.accuracy",
                settings.agent_model,
                {"gold_question": question.id, "gene": question.gene, "hgnc_id": hgnc_id},
                {"question": question.question},
            )
        sink = PostgresSink(conn_factory)
        logger = StepLogger(run_id, [sink])
        session = RetrievalSession()
        try:
            output = answer_question(
                llm,
                conn_factory,
                embedder,
                question.question,
                settings=settings,
                session=session,
                logger=logger,
                gene_id=hgnc_id,
            )
            with _open(conn_factory) as conn:
                cited = cite(conn, llm, run_id, question.question, output, session, settings=settings, logger=logger)
                chunk_ids = cited_chunk_ids_for_run(conn, run_id)
                # The runs row records how the run *ended*, not whether an answer was found: a question
                # that correctly found nothing still ran correctly, which is the rule `pipeline` follows.
                finish_run(conn, run_id, _run_status(output.status, cited.status), {"status": cited.status})
        finally:
            sink.close()
        return observe(
            question,
            cited,
            session,
            cited_chunk_ids=chunk_ids,
            duration_ms=(clock() - started) * 1000.0,
        )

    return answer


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bioagents.bench.accuracy",
        description="Score the literature Q&A agent's answers against a gold question set.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="score a built-in stub answerer: no model, no database, no network, no cost",
    )
    mode.add_argument(
        "--live", action="store_true", help="run the real agent over the real index (costs money, needs keys and a DB)"
    )
    parser.add_argument("--gold", type=Path, help="path to a question set; the shipped set is used by default")
    parser.add_argument("--limit", type=int, help="score only the first N questions")
    parser.add_argument("--label", default="", help="label recorded on the report (a commit sha, a model id)")
    parser.add_argument("--json", type=Path, help="also write the full report as JSON to this path")
    parser.add_argument("--show-clean", action="store_true", help="list passing questions as well as failing ones")
    parser.add_argument(
        "--fail-under",
        type=float,
        help="exit 1 if the share of questions with no failure is below this (0-1)",
    )
    return parser


def _select(gold: GoldSet, limit: int | None) -> list[GoldQuestion]:
    """The questions to run, honouring --limit."""
    if limit is None:
        return list(gold.questions)
    if limit < 1:
        raise ValueError("--limit must be at least 1")
    return list(gold.questions[:limit])


def _live_answer_fn() -> AnswerFn:
    """Wire the real clients for `--live`. Imported here so `--dry-run` needs none of them."""
    from bioagents.agents.pipeline import _build_clients

    from bioagents.config import load_settings

    settings = load_settings()
    # The same three clients `ask` builds: a retrying Claude client, a connection factory and the
    # configured embedder. Built there, not here, so the benchmark cannot drift from what `ask` runs.
    llm, conn_factory, embedder = _build_clients(settings)
    return make_live_answer_fn(llm, conn_factory, embedder, settings=settings)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark from the command line. 0 when it ran and met `--fail-under`, 1 otherwise."""
    args = _parser().parse_args(argv)
    gold = load_gold_set(args.gold)
    questions = _select(gold, args.limit)

    if args.dry_run:
        answer_fn: AnswerFn = stub_answer_fn
        label = args.label or "dry-run (stub answerer, no model)"
    else:
        answer_fn = _live_answer_fn()
        label = args.label or "live"

    report = run_accuracy(questions, answer_fn, label=label, gold_version=gold.version)
    sys.stdout.write(format_accuracy(report, show_clean=args.show_clean))
    if args.dry_run:
        sys.stdout.write(
            "\nThis was a dry run: the answers came from the built-in stub, so the numbers above measure\n"
            "the scorer and the question set, not the agent. Use --live for a measurement of the agent.\n"
        )
    if args.json:
        args.json.write_text(report.to_json(), encoding="utf-8")
        sys.stdout.write(f"\nfull report written to {args.json}\n")

    if args.fail_under is not None:
        clean = report.clean_rate
        if clean is None or clean < args.fail_under:
            sys.stdout.write(
                f"\nclean rate {_pct(clean)} is below the --fail-under threshold {_pct(args.fail_under)}\n"
            )
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
