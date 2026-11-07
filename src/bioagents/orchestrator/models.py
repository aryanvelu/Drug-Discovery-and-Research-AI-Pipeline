"""Data models for agent 19's ledger and specialist adapters (contract 19.3)."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LedgerKind = Literal["chunk_ref", "computation", "metadata", "critique"]
EvidenceTier = Literal["literature", "database", "computational_prediction"]

# The specialists that have an adapter. Names are the CLI subcommands (and the `runs.agent` values the CLI
# writes), except agent 2, whose CLI command `ask` runs the whole agents 1-4 pipeline rather than agent 2.
SpecialistName = Literal[
    "literature_qa",  # agent 2
    "genomics",       # agent 5
    "structure",      # agent 6
    "variant",        # agent 7
    "transcripts",    # agent 8
    "singlecell",     # agent 9
    "dock",           # agent 10, local Vina only
    "compound",       # agent 11
    "targets",        # agent 12
    "pathways",       # agent 13
    "trials",         # agent 14
]

CHUNK_REF_PATTERN = re.compile(r"^chunk:([1-9][0-9]*)$")
DOCUMENT_REF_PATTERN = re.compile(r"^document:([1-9][0-9]*)#(title|journal|pub_year|doi|pmid|pmcid)$")
TOOL_REF_PATTERN = re.compile(r"^tool:([a-z][a-z0-9_]{0,63})(?::.*)?$")
_PRODUCER_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_SITE_PATTERN = r"^[A-Za-z0-9-]{6,16}:[A-Za-z][0-9]{1,6}(:.{1,200})?$"
_MAX_TEXT = 4000


def _has_text(value: str) -> bool:
    """False for empty, whitespace-only or punctuation-only text."""
    return any(ch.isalnum() for ch in value)


class NewLedgerEntry(BaseModel):
    """One entry to append: what is claimed, where it comes from, its tier and which agent produced it.

    `source_ref` formats (checked here, and again by `ledger.verify`):
    - `chunk_ref`: `chunk:<chunk id>`, with the verbatim `quote` (at most 40 words, checked at verify time);
    - `metadata` from a document record: `document:<document id>#<field>`, tier `literature`, with the
      record's value in `quote`;
    - `metadata` from a curated database, and `computation`: `tool:<tool name>[:<detail>]`, naming the tool
      whose result in this run the statement rests on;
    - `critique`: free-form (agent 18's adapter will define it).
    """

    model_config = ConfigDict(extra="forbid")

    kind: LedgerKind
    source_ref: str = Field(min_length=1, max_length=500)
    claim_text: str = Field(min_length=1, max_length=_MAX_TEXT)
    quote: str | None = Field(default=None, max_length=_MAX_TEXT)
    evidence_tier: EvidenceTier
    produced_by: str = Field(pattern=_PRODUCER_PATTERN)
    parent_ids: list[int] = Field(default=[], max_length=50)

    @field_validator("claim_text")
    @classmethod
    def _claim_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("claim_text must contain text")
        return value

    @field_validator("parent_ids")
    @classmethod
    def _positive_ids(cls, value: list[int]) -> list[int]:
        if any(item < 1 for item in value):
            raise ValueError("parent_ids must be positive ledger ids")
        return value

    @model_validator(mode="after")
    def _kind_matches_source(self) -> NewLedgerEntry:
        """Rule 4 for ledger writes: each kind carries the evidence its tier needs, and nothing else."""
        if self.kind == "chunk_ref":
            if not CHUNK_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a chunk_ref source_ref must be chunk:<id>")
            if self.quote is None or not _has_text(self.quote):
                raise ValueError("a chunk_ref needs the verbatim quote")
        elif self.kind == "computation":
            if self.evidence_tier != "computational_prediction":
                raise ValueError("a computation is always computational_prediction")
            if not TOOL_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a computation source_ref must be tool:<name>[:<detail>]")
            if self.quote is not None:
                raise ValueError("a computation carries no quote")
        elif self.kind == "metadata":
            self._check_metadata()
        return self

    def _check_metadata(self) -> None:
        if self.evidence_tier == "literature":
            if not DOCUMENT_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a literature metadata source_ref must be document:<id>#<field>")
            if self.quote is None or not _has_text(self.quote):
                raise ValueError("a literature metadata entry needs the record's value in quote")
        elif self.evidence_tier == "database":
            if not TOOL_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a database metadata source_ref must be tool:<name>[:<detail>]")
            if self.quote is not None:
                raise ValueError("a database metadata entry carries no quote")
        else:
            raise ValueError("a computational_prediction is a computation, not metadata")


class LedgerEntry(BaseModel):
    """A stored ledger row, read back as it is (the write-time rules ran when it was appended)."""

    id: int
    run_id: str
    kind: LedgerKind
    source_ref: str
    claim_text: str
    quote: str | None
    evidence_tier: EvidenceTier
    produced_by: str
    verified: bool
    verification: str | None
    parent_ids: list[int]
    created_at: datetime


class AgentResult(BaseModel):
    """What one specialist call returns to the orchestrator (contract 19.3).

    `status` is the specialist's own status (`ok`, `answered`, `not_found`, `refused`, ...); a refusal is a
    normal result. `error` is set only when the adapter could not run the specialist or record its ledger
    entries, or when the specialist itself reported `error`. `cost_usd` is None: no token prices exist in
    code or configuration, so no dollar figure is computed (token counts are in the step log). `steps` is the
    number of model calls the specialist made.
    """

    agent: SpecialistName
    status: str
    summary: str
    ledger_ids: list[int] = []
    cost_usd: float | None = None
    steps: int = 0
    error: str | None = None


class SpecialistTask(BaseModel):
    """The arguments one specialist call takes, checked before anything runs (rule 4).

    `question` is the request text every specialist needs (agent 7's query, agent 11's request, ...).
    The other fields apply to some agents only; `adapters.run_specialist` refuses a task that sets a field
    its agent does not take, or misses one it needs.
    """

    model_config = ConfigDict(extra="forbid")

    agent: SpecialistName
    question: str = Field(min_length=1, max_length=4000)
    gene: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9:._-]+$")
    hgnc_id: str | None = Field(default=None, pattern=r"^HGNC:[0-9]+$")
    uniprot_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{6,16}$")
    sites: list[str] = Field(default=[], max_length=10)
    smiles: list[str] = Field(default=[], max_length=200)
    confirm_as: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("question")
    @classmethod
    def _question_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("question must contain text")
        return value

    @field_validator("sites")
    @classmethod
    def _site_shape(cls, value: list[str]) -> list[str]:
        for site in value:
            if not re.fullmatch(_SITE_PATTERN, site):
                raise ValueError(f"site {site!r} must be ACCESSION:W123 or ACCESSION:W123:frame")
        return value

    @field_validator("smiles")
    @classmethod
    def _smiles_shape(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip() or len(item) > 500 or any(ch.isspace() for ch in item):
                raise ValueError("each SMILES must be one non-empty token of at most 500 characters")
        return value

    @model_validator(mode="after")
    def _fields_fit_agent(self) -> SpecialistTask:
        allowed = _TASK_FIELDS[self.agent]
        for name in ("gene", "hgnc_id", "uniprot_id", "confirm_as"):
            if getattr(self, name) is not None and name not in allowed:
                raise ValueError(f"{self.agent} does not take {name}")
        for name in ("sites", "smiles"):
            if getattr(self, name) and name not in allowed:
                raise ValueError(f"{self.agent} does not take {name}")
        if self.agent in _GENE_REQUIRED and self.gene is None:
            raise ValueError(f"{self.agent} needs gene")
        return self


# Which optional fields each specialist's entry point takes (mirrors the CLI subcommands' arguments).
_TASK_FIELDS: dict[str, frozenset[str]] = {
    "literature_qa": frozenset({"hgnc_id"}),  # passed as answer_question's gene_id (the search scope)
    "genomics": frozenset({"gene", "confirm_as"}),
    "structure": frozenset({"hgnc_id", "sites"}),
    "variant": frozenset(),
    "transcripts": frozenset({"gene"}),
    "singlecell": frozenset(),
    "dock": frozenset({"hgnc_id", "uniprot_id", "smiles"}),
    "compound": frozenset({"hgnc_id", "uniprot_id"}),
    "targets": frozenset(),
    "pathways": frozenset(),
    "trials": frozenset(),
}
_GENE_REQUIRED = frozenset({"genomics", "transcripts"})
