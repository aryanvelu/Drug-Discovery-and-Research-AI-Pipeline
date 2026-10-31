"""Data passed between agents: cited claims and dossier findings (docs/CONTRACT.md section 12.1)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetadataField = Literal["title", "journal", "pub_year", "doi", "pmid", "pmcid"]
EvidenceTier = Literal["literature", "database", "computational_prediction"]
FindingKind = Literal["literature_claim", "expression_result", "structure", "variant", "other"]
EntityType = Literal["gene", "disease", "variant", "paper", "dataset", "structure", "compound", "pathway"]


class Citation(BaseModel):
    """Either a verbatim quote from a retrieved chunk, or a fact from a document's record."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["quote", "metadata"]
    chunk_id: int | None = None
    quote: str | None = None
    document_id: int | None = None
    field: MetadataField | None = None
    value: str | None = None

    @model_validator(mode="after")
    def _matches_kind(self) -> Citation:
        if self.kind == "quote" and (self.chunk_id is None or not self.quote):
            raise ValueError("a quote citation needs chunk_id and quote")
        if self.kind == "metadata" and (self.document_id is None or self.field is None or self.value is None):
            raise ValueError("a metadata citation needs document_id, field and value")
        return self


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=1000)
    citations: list[Citation] = Field(min_length=1, max_length=5)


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
    ref_numbers: list[int]
    citation_ids: list[int]
    gene_ids: list[str] = []  # HGNC IDs tagged on the cited chunks
    document_ids: list[int] = []


class CitedAnswer(BaseModel):
    run_id: str
    question: str
    status: Literal["answered", "not_found", "refused", "error"]
    message: str = ""
    claims: list[VerifiedClaim] = []
    dropped: list[DroppedClaim] = []
    references: list[Reference] = []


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
