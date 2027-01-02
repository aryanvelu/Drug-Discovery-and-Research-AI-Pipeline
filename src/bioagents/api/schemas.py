"""Request and response models for the HTTP API: the versioned contract the UI codes against.

Until now the agents' JSON shape was whatever `--json` happened to print. Nothing promised it would stay
that way, and nothing told a caller what a request may contain. This module is that promise:

* **One response envelope** (`RunEnvelope`) carrying `api_version`, the agent's own `status`, the agent
  payload under `result`, the token `usage` and the `run_id`. The payload inside `result` is the agent
  report's `model_dump(mode="json")`, untouched, so it is exactly what the CLI's `--json` prints today.
  The envelope is what is versioned; the inner shape stays the agents' own.
* **One request model per endpoint**, with `extra="forbid"` and every field length-capped, because this
  API is reachable from the internet while the CLI only ever had a person at a keyboard in front of it.

Every limit here is **imported from the agent that enforces it**, never copied: if an agent raises its
own cap, this layer follows automatically and cannot drift into refusing what the agent would accept (or,
worse, accepting what the agent refuses after the money has been spent). That is why this module imports
the agent modules at import time, which costs a few seconds and pulls in their heavy dependencies
(torch, rdkit, scanpy); an API process runs the agents anyway, so it pays that cost either way.

Two gaps are stated rather than papered over: agents 1-4 (`ask`) and agents 8 and 9 have no free-text
length constant of their own, so they use `orchestrator.MAX_QUESTION_CHARS` -- the fleet's shared
question cap, the same object, not a copy of its value.
"""
from __future__ import annotations

from typing import Annotated, Any, Final, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

# The agents' own validation limits. Private names (a leading underscore) are imported deliberately:
# a copied number would be a second source of truth, and these modules are this repo's, not a library's.
from bioagents.agents.docking_agent import _MAX_QUERY_CHARS as DOCK_MAX_QUERY_CHARS
from bioagents.agents.experiment_designer import _GENE_PATTERN
from bioagents.agents.experiment_designer import _MAX_QUESTION_CHARS as DESIGN_MAX_QUESTION_CHARS
from bioagents.agents.genomic_analyst import _MAX_QUESTION_CHARS as GENOMICS_MAX_QUESTION_CHARS
from bioagents.agents.hypothesis_critic import MAX_STATEMENT_CHARS
from bioagents.agents.medchem import _HGNC_PATTERN, _UNIPROT_PATTERN
from bioagents.agents.medchem import _MAX_REQUEST_CHARS as COMPOUND_MAX_REQUEST_CHARS
from bioagents.agents.orchestrator import MAX_QUESTION_CHARS
from bioagents.agents.pathway_analyst import _MAX_REQUEST_CHARS as PATHWAYS_MAX_REQUEST_CHARS
from bioagents.agents.structure_validator import ClaimSite
from bioagents.agents.structure_validator import _MAX_QUESTION_CHARS as STRUCTURE_MAX_QUESTION_CHARS
from bioagents.agents.structure_validator import _MAX_SITES as STRUCTURE_MAX_SITES
from bioagents.agents.target_prioritiser import _MAX_QUERY_CHARS as TARGETS_MAX_QUERY_CHARS
from bioagents.agents.trials_analyst import _MAX_QUESTION_CHARS as TRIALS_MAX_QUESTION_CHARS
from bioagents.agents.variant_interpreter import _MAX_QUERY_CHARS as VARIANT_MAX_QUERY_CHARS
from bioagents.compounds.properties import MAX_SMILES_CHARS

API_VERSION: Final = "1"

# Caps this layer sets because no agent sets one, each for a reason that is about the HTTP body, not the
# science. They are deliberately generous; the request-body size limit in `app.py` is the real backstop.
MAX_LIBRARY_COMPOUNDS: Final = 200   # a bigger library belongs in a file, not in a JSON request body
MAX_CONFIRMED_BY_CHARS: Final = 120  # a person's name (agent 5 only requires it to be non-empty)

AgentName = Literal[
    "ask", "variant", "transcripts", "singlecell", "genomics", "structure", "dock",
    "compound", "targets", "pathways", "trials", "design", "critique", "report",
]


def _require_alnum(value: str) -> str:
    """Refuse text with no letter or digit in it, the way the CLI's own argument check does."""
    if not any(ch.isalnum() for ch in value):
        raise ValueError("must contain at least one letter or digit")
    return value


def _text(limit: int) -> Any:
    """A free-text field type: whitespace stripped, non-empty, alphanumeric somewhere, capped at `limit`.

    `StringConstraints` strips before it measures, so trailing spaces can neither pass an empty string
    nor push a legitimate question over the cap.
    """
    return Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=limit),
        AfterValidator(_require_alnum),
    ]


# A gene symbol or identifier, exactly as agent 17 defines one (letters, digits, . : -, at most 32).
GeneSymbol = Annotated[str, StringConstraints(strip_whitespace=True, pattern=_GENE_PATTERN.pattern)]
# "HGNC:620" and "P05067", as agents 6, 10 and 11 require them.
HgncId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=_HGNC_PATTERN)]
UniprotId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=_UNIPROT_PATTERN)]
Smiles = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_SMILES_CHARS)]


class StrictModel(BaseModel):
    """Base for every request model: an unknown field is an error, never ignored."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- one request model per agent


class AskRequest(StrictModel):
    """Agents 1-4: a literature question, optionally scoped to a gene, ingesting first when the index is thin."""

    question: _text(MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description="The question to answer from the indexed literature."
    )
    gene: GeneSymbol | None = Field(default=None, description="Gene the question is about, e.g. APOE.")
    # On by default: a gene the index barely holds is answered with "nothing relevant was found" otherwise, and
    # the papers that would answer it are one PubMed search away. Send false to answer from the index alone.
    ingest: bool = Field(default=True, description="Pull papers from PubMed/PMC first if the index is thin.")


class VariantRequest(StrictModel):
    """Agent 7: one variant's evidence summary."""

    query: _text(VARIANT_MAX_QUERY_CHARS) = Field(  # type: ignore[valid-type]
        description='The variant question, e.g. "What is known about APOE C130R?"'
    )


class TranscriptsRequest(StrictModel):
    """Agent 8: isoforms, UTRs, codon usage and folding for one gene."""

    gene: GeneSymbol = Field(description="The gene, e.g. MAPT.")
    question: _text(MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description="What to analyse about its transcripts."
    )


class SinglecellRequest(StrictModel):
    """Agent 9: per-cell-type expression and composition from published atlases."""

    query: _text(MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description='e.g. "Which cortical cell types express TREM2 in Alzheimer donors?"'
    )


class GenomicsRequest(StrictModel):
    """Agent 5: differential expression on public data.

    `confirm_as` names the person taking responsibility for the case/control split the model proposed.
    Without it the agent returns the proposals and runs no statistics, which is the correct default
    (contract 13.1): nobody has checked the split. Over HTTP the name is whatever the caller claims, so
    the authenticated API key's name is recorded next to it on the run row.
    """

    gene: GeneSymbol = Field(description="The gene, e.g. SNCA.")
    question: _text(GENOMICS_MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description="The differential-expression question."
    )
    confirm_as: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CONFIRMED_BY_CHARS)
    ] | None = Field(default=None, description="Confirm the proposed split as this person; omit to only propose.")


class StructureRequest(StrictModel):
    """Agent 6: check a paper's structural claim against an experimental or predicted structure."""

    question: _text(STRUCTURE_MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description="The structural claim to check."
    )
    sites: list[ClaimSite] = Field(
        default_factory=list, max_length=STRUCTURE_MAX_SITES,
        description="Residues the claim is about, in UniProt CANONICAL numbering. A legacy position is "
                    "refused by the numbering guard, never silently measured.",
    )
    hgnc_id: HgncId | None = Field(
        default=None, description="Gene the verdicts would be filed under, e.g. HGNC:4177."
    )


class DockRequest(StrictModel):
    """Agent 10: dock a compound library into a box on a real structure."""

    query: _text(DOCK_MAX_QUERY_CHARS) = Field(description="What to dock, and where.")  # type: ignore[valid-type]
    smiles: list[Smiles] = Field(
        default_factory=list, max_length=MAX_LIBRARY_COMPOUNDS, description="Compounds to screen, as SMILES."
    )
    hgnc_id: HgncId | None = Field(default=None, description="Gene the scores would be filed under.")
    uniprot_id: UniprotId | None = Field(default=None, description="Its protein; needs hgnc_id with it.")

    @model_validator(mode="after")
    def _uniprot_needs_gene(self) -> DockRequest:
        # Agent 10's own rule: an accession alone cannot place a finding, so it refuses this pair itself.
        if self.uniprot_id is not None and self.hgnc_id is None:
            raise ValueError("uniprot_id is only used to place a finding, so it needs hgnc_id with it")
        return self


class CompoundRequest(StrictModel):
    """Agent 11: ChEMBL bioactivity, property rules and CNS heuristics."""

    request: _text(COMPOUND_MAX_REQUEST_CHARS) = Field(  # type: ignore[valid-type]
        description='e.g. "What does ChEMBL record for donepezil?"'
    )
    hgnc_id: HgncId | None = Field(default=None, description="Gene for a compound-target pairing.")
    uniprot_id: UniprotId | None = Field(default=None, description="Its protein; the pair is verified first.")

    @model_validator(mode="after")
    def _pair_together(self) -> CompoundRequest:
        # Agent 11's own rule, checked here so a half-given pair costs no model call.
        if (self.hgnc_id is None) != (self.uniprot_id is None):
            raise ValueError("give hgnc_id and uniprot_id together, or neither")
        return self


class TargetsRequest(StrictModel):
    """Agent 12: Open Targets evidence ranking."""

    query: _text(TARGETS_MAX_QUERY_CHARS) = Field(  # type: ignore[valid-type]
        description='e.g. "Rank targets for Parkinson disease".'
    )


class PathwaysRequest(StrictModel):
    """Agent 13: Reactome membership and STRING network context."""

    query: _text(PATHWAYS_MAX_REQUEST_CHARS) = Field(  # type: ignore[valid-type]
        description='e.g. "Which pathways is LRRK2 listed in?"'
    )


class TrialsRequest(StrictModel):
    """Agent 14: the registered-trial landscape for a condition."""

    question: _text(TRIALS_MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description="The trials question. Use the condition's full name, not an abbreviation."
    )


class DesignRequest(StrictModel):
    """Agent 17: propose an experiment for one hypothesis. A proposal only; nothing is run or filed."""

    question: _text(DESIGN_MAX_QUESTION_CHARS) = Field(description="The hypothesis.")  # type: ignore[valid-type]
    gene: GeneSymbol | None = Field(default=None, description="Gene the hypothesis is about.")


class CritiqueRequest(StrictModel):
    """Agent 18: challenge one claim; a retracted or failing citation blocks it."""

    claim: _text(MAX_STATEMENT_CHARS) = Field(description="The claim to challenge.")  # type: ignore[valid-type]


class ReportRequest(StrictModel):
    """Agent 19: a cited, reviewed report across the agents (budget about $1, 40 steps, 8 calls)."""

    question: _text(MAX_QUESTION_CHARS) = Field(  # type: ignore[valid-type]
        description='e.g. "Is TREM2 a good therapeutic target for Alzheimer\'s disease?"'
    )


# The one place the agent names, their request models and their one-line descriptions live. `/v1/agents`
# is generated from this, so a UI can build its forms without a second list to keep in step.
REQUEST_MODELS: Final[dict[str, type[StrictModel]]] = {
    "ask": AskRequest,
    "variant": VariantRequest,
    "transcripts": TranscriptsRequest,
    "singlecell": SinglecellRequest,
    "genomics": GenomicsRequest,
    "structure": StructureRequest,
    "dock": DockRequest,
    "compound": CompoundRequest,
    "targets": TargetsRequest,
    "pathways": PathwaysRequest,
    "trials": TrialsRequest,
    "design": DesignRequest,
    "critique": CritiqueRequest,
    "report": ReportRequest,
}

AGENT_DESCRIPTIONS: Final[dict[str, str]] = {
    "ask": "Agents 1-4: answer a question from the indexed literature, with verified citations.",
    "variant": "Agent 7: a variant's evidence summary; ClinVar's own classification is quoted, never ours.",
    "transcripts": "Agent 8: isoforms, UTRs, codon usage and RNA folding for one gene.",
    "singlecell": "Agent 9: per-cell-type expression and composition, using the dataset authors' labels.",
    "genomics": "Agent 5: differential expression on public data; statistics need a human-confirmed split.",
    "structure": "Agent 6: check a paper's structural claim against PDB or AlphaFold DB.",
    "dock": "Agent 10: dock a compound library into a box on a real structure, with a redock control.",
    "compound": "Agent 11: ChEMBL bioactivity, property rules and brain-penetration heuristics.",
    "targets": "Agent 12: Open Targets evidence ranking, every association with its datatype breakdown.",
    "pathways": "Agent 13: Reactome membership and STRING network context for a gene.",
    "trials": "Agent 14: the ClinicalTrials.gov landscape for a condition (registry records, not results).",
    "design": "Agent 17: propose an experiment for a hypothesis; every number traced to a calculation.",
    "critique": "Agent 18: challenge a claim; a retracted or failing citation blocks it.",
    "report": "Agent 19: a cited, reviewed report across the agents (budget about $1, 40 steps, 8 calls).",
}

assert set(REQUEST_MODELS) == set(AGENT_DESCRIPTIONS), "every agent needs a request model and a description"


# --------------------------------------------------------------------------------------- responses


class UsageSummary(BaseModel):
    """What one run spent, summed from its own step log (the `llm` steps' recorded token counts).

    `estimated_usd` is an estimate at `Settings.model_prices_usd_per_mtok` and is None when a model that
    was used has no price on file -- an unknown cost is never reported as zero.
    """

    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    by_model: dict[str, dict[str, int]] = Field(default_factory=dict)
    estimated_usd: float | None = None


class RunEnvelope(BaseModel):
    """The versioned wrapper around every successful response.

    `status` is the agent's own status word (`ok`, `not_found`, `refused`, ...), never a new vocabulary
    invented here. `result` holds the agent's report exactly as `model_dump(mode="json")` produced it, or
    the body of a non-run endpoint. `usage` and `run_id` are null where the endpoint ran no agent.
    """

    api_version: Literal["1"] = API_VERSION
    status: str
    result: dict[str, Any] | None = None
    usage: UsageSummary | None = None
    run_id: str | None = None


class ProblemDetail(BaseModel):
    """An API-level error (auth, validation, rate limit, timeout), in the shape of RFC 9457.

    `detail` is always a sentence this code wrote. A driver message, a stack trace, a DSN, an API key or a
    filesystem path never reaches it: the repo already reports database failures by exception type alone
    (see `cli._open_run`) precisely so the Postgres password cannot leak, and this follows that standard.
    """

    api_version: Literal["1"] = API_VERSION
    type: str = Field(description="A short machine-readable error code, e.g. 'rate_limited'.")
    title: str = Field(description="A one-line summary of the problem.")
    status: int = Field(description="The HTTP status code.")
    detail: str = Field(description="What went wrong, in a sentence. Never carries internal detail.")
    errors: list[dict[str, Any]] | None = Field(
        default=None, description="Field-level validation problems: location, message and type only."
    )


class AgentInfo(BaseModel):
    """One agent as `/v1/agents` describes it, so a UI can build its own form.

    `available` and `unavailable_reason` are **additive**: a client written before they existed reads the
    same `name`, `description`, `path` and `input_schema` it always did, and their defaults say
    "runnable" so a caller that ignores them behaves exactly as it did before. They answer the question a
    form cannot: whether this particular deployment is configured for this agent at all. Every agent is
    listed either way -- a capability that exists but is not configured here is a different thing from an
    agent that does not exist, and a researcher needs to be able to tell them apart.
    """

    name: str
    description: str
    path: str
    input_schema: dict[str, Any]
    available: bool = Field(
        default=True, description="False when this deployment cannot run the agent at all; a run would "
                                  "be refused before it started."
    )
    unavailable_reason: str | None = Field(
        default=None,
        description="Why it cannot run here, in a sentence: the missing capability and the environment "
                    "variable that supplies it. Never a path, a hostname or any configured value.",
    )


class RunStepInfo(BaseModel):
    """One recorded step, summarised: enough to see what a run did, without replaying its payloads."""

    step_index: int
    kind: str
    name: str
    duration_ms: int
    failed: bool


class RunInfo(BaseModel):
    """A recorded run read back from the `runs` and `run_steps` tables."""

    run_id: str
    agent: str
    model: str
    status: str
    started_at: str
    finished_at: str | None = None
    output: dict[str, Any] | None = None
    steps: list[RunStepInfo] = Field(default_factory=list)
    steps_total: int = 0


__all__ = [
    "AGENT_DESCRIPTIONS",
    "API_VERSION",
    "AgentInfo",
    "AgentName",
    "AskRequest",
    "CompoundRequest",
    "CritiqueRequest",
    "DesignRequest",
    "DockRequest",
    "GenomicsRequest",
    "PathwaysRequest",
    "ProblemDetail",
    "REQUEST_MODELS",
    "ReportRequest",
    "RunEnvelope",
    "RunInfo",
    "RunStepInfo",
    "SinglecellRequest",
    "StrictModel",
    "StructureRequest",
    "TargetsRequest",
    "TranscriptsRequest",
    "TrialsRequest",
    "UsageSummary",
    "VariantRequest",
]
