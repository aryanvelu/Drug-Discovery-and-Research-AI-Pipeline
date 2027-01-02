"""Data passed between agents: cited claims and dossier findings (docs/CONTRACT.md section 12.1)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MetadataField = Literal["title", "journal", "pub_year", "doi", "pmid", "pmcid"]
EvidenceTier = Literal["literature", "database", "computational_prediction"]
FindingKind = Literal[
    "literature_claim", "expression_result", "structure", "variant", "compound", "target", "pathway", "other"
]
EntityType = Literal["gene", "disease", "variant", "paper", "dataset", "structure", "compound", "pathway"]


def _has_text(value: str) -> bool:
    """False for empty, whitespace-only, invisible-only or punctuation-only text."""
    return any(ch.isalnum() for ch in value)


class Citation(BaseModel):
    """Either a verbatim quote from a retrieved chunk, or a fact from a document's record, never a mix: a field
    of the other kind would be evidence that no check looks at."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["quote", "metadata"]
    chunk_id: int | None = None
    quote: str | None = None
    document_id: int | None = None
    field: MetadataField | None = None
    value: str | None = None

    @model_validator(mode="after")
    def _matches_kind(self) -> Citation:
        if self.kind == "quote":
            if self.chunk_id is None or self.quote is None or not _has_text(self.quote):
                raise ValueError("a quote citation needs chunk_id and quote")
            if self.document_id is not None or self.field is not None or self.value is not None:
                raise ValueError("a quote citation must not set document_id, field or value")
        else:
            if self.document_id is None or self.field is None or self.value is None or not _has_text(self.value):
                raise ValueError("a metadata citation needs document_id, field and value")
            if self.chunk_id is not None or self.quote is not None:
                raise ValueError("a metadata citation must not set chunk_id or quote")
        return self


class RecordCitation(BaseModel):
    """A database-tier record a report statement rests on (contract 19.13): one verified agent 19 ledger entry
    from a curated database or registry tool, named by its ledger id and `source_ref`, with the entry's stored
    `claim_text` verbatim. Database evidence only: it is never literature support, so it is kept apart from
    `Citation` and checked by agent 18 against the ledger row itself."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["record"] = "record"
    ledger_id: int = Field(ge=1)
    source_ref: str = Field(min_length=1, max_length=500, pattern=r"^tool:[a-z][a-z0-9_]{0,63}(?::.*)?$")
    claim_text: str = Field(min_length=1, max_length=4000)
    evidence_tier: Literal["database"] = "database"

    @field_validator("claim_text")
    @classmethod
    def _claim_text_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("claim_text must contain text")
        return value


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=1000)
    citations: list[Citation] = Field(min_length=1, max_length=5)

    @field_validator("statement")
    @classmethod
    def _statement_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("statement must contain text")
        return value


class DroppedClaim(BaseModel):
    claim: Claim
    reason: str


class Reference(BaseModel):
    number: int
    document_id: int
    text: str  # Nature-style reference
    url: str | None = None


class VerifiedClaim(BaseModel):
    statement: str
    ref_numbers: list[int] = Field(min_length=1)
    citation_ids: list[int] = Field(min_length=1)
    gene_ids: list[str] = []  # HGNC IDs tagged on the cited chunks
    document_ids: list[int] = []


class CitedAnswer(BaseModel):
    run_id: str
    question: str
    status: Literal["answered", "not_found", "refused", "error", "max_steps"]
    message: str = ""
    claims: list[VerifiedClaim] = []
    dropped: list[DroppedClaim] = []
    references: list[Reference] = []
    #: The answer as prose, built in code from `claims` alone by `bioagents.agents.compose`.
    answer_markdown: str = ""


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: EntityType
    id: str = Field(min_length=1)


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: Entity
    predicate: str = Field(pattern=r"^[a-z][a-z_]{0,63}$")
    object: Entity


class Provenance(BaseModel):
    source: str
    tool_version: str
    parameters: dict[str, Any] = {}
    timestamp: str  # ISO 8601, UTC


class Finding(BaseModel):
    """What an agent emits. Only the curator (agent 4) turns it into a dossier row."""

    hgnc_id: str = Field(pattern=r"^HGNC:[0-9]+$")
    kind: FindingKind
    evidence_tier: EvidenceTier
    statement: str = Field(min_length=1)
    payload: dict[str, Any] = {}
    source_agent: str
    run_id: str
    provenance: Provenance
    citation_ids: list[int] = []
    edges: list[Edge] = []

    @field_validator("statement")
    @classmethod
    def _statement_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("statement must contain text")
        return value
