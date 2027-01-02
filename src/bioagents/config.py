"""Settings loaded from the environment (and .env). Secrets never appear in repr()."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from dotenv import dotenv_values
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, ValidationInfo, field_validator

# The length of every vector in the index: 1536, the native size of OpenAI text-embedding-3-small, the
# default embedder. Must match vector(1536) in the schema (migration 0010). Per-run overrides go through
# Settings.embedding_dim (env EMBEDDING_DIM), which the embedder and the column both have to agree with.
EMBEDDING_DIM = 1536
MIN_PUB_YEAR = 2020   # default literature scope: 2020-01-01 onwards; `Settings.min_pub_year` moves it
# The oldest cutoff `Settings.min_pub_year` may be set to. PubMed's own coverage starts in the 1800s; this is
# simply a floor that keeps an obvious typo (year 20) out of a search.
EARLIEST_PUB_YEAR = 1900
# Papers one ingest call may fetch, PubMed's `retmax` for that call. One gene's literature usually runs to a few
# hundred papers in scope, so this is the size of a per-gene sweep, not of a whole corpus.
MAX_RESULTS_CAP = 200
# Measured for BAAI/bge-large-en-v1.5; NOT re-measured for text-embedding-3-small. See Settings.retrieval_min_score.
DEFAULT_RETRIEVAL_MIN_SCORE = 0.68

# One model's price in USD per million tokens, in either of two shapes:
#   (input, output)                                              - one rate whatever the prompt size;
#   (input, output, threshold_tokens, input_above, output_above) - the upper pair applies once the prompt
#   passes `threshold_tokens`, which is how Anthropic prices Claude Haiku 5.5 (model docs checked
#   2026-12-29: $0.10 / $0.50 per MTok for prompts of 100K tokens or fewer, $0.50 / $2.50 above that).
# `orchestrator.models.call_cost_usd` reads both shapes and picks the tier from the call's whole prompt.
# The first two items are the base rates in both shapes, so code that reads price[0] / price[1] (the
# orchestrator's projected_cost) keeps working unchanged.
ModelPrice = tuple[float, float] | tuple[float, float, int, float, float]

# `output_config.effort` on the Messages API: the five documented levels (Anthropic's API reference checked
# 2026-12-29, `claude-api/python/claude-api/README.md` -> Extended Thinking). It is NOT a thinking config:
# CLAUDE.md's rule against `thinking: disabled` / `budget_tokens` is untouched by setting effort.
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
# Each routing role's effort setting and the environment variable that pins it, so the error message can name
# the variable an operator has to fix. One mapping feeds both the validator and load_settings' override list.
EFFORT_ENV_VARS: dict[str, str] = {
    "agent_effort": "AGENT_EFFORT",
    "reasoning_effort": "REASONING_EFFORT",
    "report_effort": "REPORT_EFFORT",
    "critic_effort": "CRITIC_EFFORT",
}


class Settings(BaseModel):
    """Everything configurable. Models are named here, never inside agent logic."""

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    ncbi_email: str | None = None
    ncbi_api_key: SecretStr | None = None

    database_url: str = "postgresql://postgres@127.0.0.1:5432/bioagents"
    postgres_password: SecretStr | None = Field(default=None, repr=False)

    # Owner approved the generation upgrade on 2026-12-29: Claude Opus 5.6 and Claude Sonnet 5.6 are the
    # current generation at identical prices ($4 / $20 and $2 / $10 per MTok; Anthropic's model table checked
    # 2026-12-29). Claude Haiku 5.5 is still the current Haiku, so `agent_model` does not move. To pin the
    # previous ids without a code change, set REASONING_MODEL / REPORT_MODEL / CRITIC_MODEL in the
    # environment; the 5-5 prices stay in `model_prices_usd_per_mtok` so a pinned id still prices correctly.
    agent_model: str = "claude-haiku-5-5"       # loops and bulk steps
    reasoning_model: str = "claude-opus-5-6"    # hard reasoning only
    # Agent 19's planner and writer (contract 19.11, owner 2026-11-07: "Change it to sonnet").
    report_model: str = "claude-sonnet-5-6"
    # Agent 18, the hypothesis critic, everywhere it runs (standalone and inside reports): contract 19.12, owner
    # 2026-11-07: "Put the crtici on Sonnet".
    critic_model: str = "claude-sonnet-5-6"
    # A follow-up turn over a finished run (contract 21.3 item 5): Haiku by default, because the hard reasoning
    # already happened during the run and the turn only expands on what the run retrieved. Pinned with CHAT_MODEL,
    # as every other route is pinned; it is read here and never chosen in chat logic.
    chat_model: str = "claude-haiku-5-5"

    # Reasoning effort per routing role (env AGENT_EFFORT / REASONING_EFFORT / REPORT_EFFORT / CRITIC_EFFORT).
    # `None` means "send no `output_config`", so the model runs at its own default effort and the request is
    # byte-for-byte what it was before this setting existed. None is the default on purpose: nobody has measured
    # this project's output quality against effort, so the lever is reachable but unmoved. A level set here goes
    # to `LoopConfig.effort` / `LLMRequest.effort` for that role's calls only, and is never read in agent logic.
    # Effort is part of a cached prefix: changing one mid-run would make the next call a cache write, which is
    # why these are read once when a run's config is built, not per call.
    agent_effort: EffortLevel | None = None      # loops and bulk steps (agent_model)
    reasoning_effort: EffortLevel | None = None  # agent 5's statistics-method choice (reasoning_model)
    report_effort: EffortLevel | None = None     # agent 19's planner and writer (report_model)
    critic_effort: EffortLevel | None = None     # agent 18, standalone and inside reports (critic_model)

    # 'openai' calls the hosted embedding API; 'local' runs BAAI/bge-large-en-v1.5 on this machine (still
    # supported, and then EMBEDDING_DIM has to be set to that model's 1024 dims).
    embedder: Literal["local", "openai"] = "openai"
    embedding_model: str = "text-embedding-3-small"  # only used when embedder == 'openai'
    # gt=0 because without it EMBEDDING_DIM=0 or -1024 loaded happily and only failed much later, at an
    # embedder's own dim check or at Postgres rejecting the vector -- far from the setting that caused it.
    embedding_dim: int = Field(default=EMBEDDING_DIM, gt=0)

    # `ask --ingest` treats a gene as covered, and skips ingestion, only when BOTH counts are reached: distinct
    # literature documents tagged with the gene >= min_literature_documents AND literature chunks tagged with it
    # >= min_literature_chunks (contract 18.44 item 1). A JUDGEMENT bracketed by measurement, not a fit: on
    # 2026-11-07 SNCA at 5 documents / 12 chunks (all passing mentions) gave 0 relevant hits, while APP 17/116,
    # TREM2 18/342, MAPT 21/293 and APOE 34/566 answered well. 10/50 sits between those; nothing was measured
    # between 5 and 17 documents. The chunk floor is what stops five papers that merely NAME a gene counting
    # as coverage of it. This replaced a test for "any literature chunk at all" (18.23).
    min_literature_documents: int = Field(default=10, gt=0)
    min_literature_chunks: int = Field(default=50, gt=0)

    # Publication-date floor for ingestion (env MIN_PUB_YEAR): PubMed searches and the parser both drop anything
    # older. 2020 is the owner's literature scope and stays the default; lowering it is how a gene whose
    # foundational papers predate 2020 gets them. Retrieval applies its own floor of MIN_PUB_YEAR, so chunks
    # ingested below this default are stored but not yet searchable.
    min_pub_year: int = Field(default=MIN_PUB_YEAR, ge=EARLIEST_PUB_YEAR, le=3000)

    # Relevance floor for vector hits (cosine similarity), contract 18.43 item 1. The 0.68 was measured
    # against the live index built with BAAI/bge-large-en-v1.5 (n=45 questions, one labeller: 0% of 900
    # junk/question pairs pass, 7 of 10 unanswerable in-domain questions return empty, 100% of 139 labelled
    # relevant hits kept, lowest seen 0.711). It has NOT been re-measured for text-embedding-3-small, whose
    # similarity scale is its own, so on the default embedder this figure is unvalidated: re-measure it.
    # Keyword hits in hybrid_search bypass this floor (unchanged, recorded).
    retrieval_min_score: float = DEFAULT_RETRIEVAL_MIN_SCORE

    max_steps: int = 12
    llm_timeout_s: float = 120.0

    # Agent 19, the report writer (contract 19, owner's choice "$1, 40 steps, 8 calls"). Enforced in code from
    # measured usage before every model call and every specialist call; steps count every model call of the
    # report (the orchestrator's own and every specialist's), and agent 18's review counts as a specialist call.
    report_max_usd: float = Field(default=1.0, gt=0)
    report_max_steps: int = Field(default=40, gt=0)
    report_max_specialist_calls: int = Field(default=8, gt=0)
    # UNCALIBRATED placeholder: once the estimated spend passes report_max_usd minus this, agent 19 dispatches no
    # further planned specialist (they are listed under "Not completed"), so drafting and agent 18's review keep
    # room inside the cap. Set from one live run (one Opus critique call cost about $0.8), not measured over many.
    report_review_reserve_usd: float = Field(default=0.35, ge=0)
    # UNCALIBRATED placeholder: model calls kept for drafting (about 2) and agent 18's review (about 8-10). A planned
    # specialist does not start once the steps used, plus the most any specialist of this report has used, would
    # pass report_max_steps minus this (set from run 0a93da76, which hit 40 steps before drafting started).
    report_review_reserve_steps: int = Field(default=12, ge=0)
    # Conversation over a finished run (contract 21.3, ticket C1). A follow-up re-reads what the run already
    # earned -- its output, its citations and its ledger rows -- so one turn is one model call over a context
    # the run paid for, and these caps are an order of magnitude below a report's.
    # UNCALIBRATED placeholder: $0.10 is the coordinator's per-turn ceiling, not a measured figure; no
    # follow-up turn has been run live. A turn whose projected cost passes it is refused before anything is sent.
    chat_max_usd: float = Field(default=0.10, gt=0)
    # UNCALIBRATED placeholder: 20 turns per run is a stop so one conversation cannot cost twenty reports;
    # nobody has measured how many follow-ups a researcher actually asks.
    chat_max_turns: int = Field(default=20, gt=0)

    # USD per million tokens, keyed by model id; each value is a `ModelPrice` (flat pair, or tiered by prompt
    # size). FROM CLAUDE.md AND ANTHROPIC'S MODEL DOCS, CHECK AGAINST CURRENT PRICING before relying on a dollar
    # figure. A model id missing here makes the cost unknown, and agent 19 treats an unknown cost as the budget
    # exceeded (fail closed), so the superseded 5-5 ids stay listed: pinning one through REASONING_MODEL /
    # REPORT_MODEL / CRITIC_MODEL must still price, not fail the run. Cache tokens are priced in code from
    # Anthropic's caching docs (orchestrator.models: reads 0.1x the input price, 5-minute writes 1.25x;
    # contract 19.10) against whichever tier the call's prompt size selects.
    model_prices_usd_per_mtok: dict[str, ModelPrice] = Field(
        default_factory=lambda: {
            # Tiered (model docs checked 2026-12-29): $0.10 / $0.50 for a prompt of 100,000 tokens or fewer,
            # $0.50 / $2.50 above it. A flat pair here under-priced long-prompt loop calls fivefold.
            "claude-haiku-5-5": (0.10, 0.50, 100_000, 0.50, 2.50),
            # From Anthropic's model docs (checked 2026-11-07), also recorded in CLAUDE.md's model routing: $2 / $10.
            "claude-sonnet-5-5": (2.0, 10.0),
            # Claude Sonnet 5.6 and Claude Opus 5.6: the current generation at the same prices as the 5-5 pair
            # (model docs checked 2026-12-29). Owner approved the upgrade 2026-12-29.
            "claude-sonnet-5-6": (2.0, 10.0),
            "claude-opus-5-5": (4.0, 20.0),
            "claude-opus-5-6": (4.0, 20.0),
            "claude-fable-5-1": (10.0, 50.0),
        }
    )

    # Wave 5 thresholds (contract 15.7). Proposals from the research, none calibrated.
    random_seed: int = 0
    # agent 7: variant interpretation
    variant_common_af: float = 0.01
    variant_spliceai_cutoffs: tuple[float, float, float] = (0.2, 0.5, 0.8)
    variant_cadd_phred_cutoffs: tuple[float, float] = (10.0, 20.0)
    gnomad_min_interval_s: float = 6.5  # gnomAD allows 10 requests per IP per 60 s
    # agent 8: transcripts
    fold_window_max_nt: int = 800
    fold_shuffles: int = 200
    mirna_fdr: float = 0.05
    mirna_shuffles: int = 1000  # contract 15.11: shuffles for the seed-family null model
    background_flag_percentiles: tuple[float, float] = (5.0, 95.0)
    # agent 9: single cell
    sc_max_cells: int = 100_000
    sc_max_file_gb: float = 1.5
    sc_cache_budget_gb: float = 4.0  # owner's disk budget for single-cell files, 2026-11-03
    sc_qc_nmads: float = 5.0
    sc_mito_nmads: float = 3.0
    sc_mito_pct_max: float = 8.0
    sc_min_cells_per_pseudobulk: int = 10
    sc_min_donors_per_group: int = 3
    # CELLxGENE body-wide tissue ranking (contract 19.7): a tissue with fewer cells in total than this is not
    # ranked (counted and stated). UNCALIBRATED: 5,000 is the coordinator's floor, not a fitted value.
    atlas_min_tissue_cells: int = Field(default=5000, gt=0)

    # Wave 6 (contract 16.8). AutoDock Vina is a binary, not a Python package: the `vina` PyPI wheel needs
    # Boost headers and fails to build here. `vina_binary` is the full path to the official release build
    # (on this machine, `vina_1.2.7_mac_aarch64`), installed by hand and never committed or downloaded
    # automatically. While it is None every docking tool refuses.
    vina_binary: Path | None = None
    vina_exhaustiveness: int = 8
    vina_seed: int = 0                 # fixed and recorded on every result: a score without it is not reproducible
    vina_timeout_s: float = 300.0      # per ligand
    vina_box_padding_a: float = 4.0
    # A redocking control that misses this RMSD at *every* seed refuses the setup: a box that cannot
    # reproduce a known pose cannot rank unknown compounds. 2.0 A is the field convention (Trott & Olson
    # 2010; PoseBusters 2024), measured on our setup 2026-11-07: 6 of 7 complexes pass, 0.42-1.74 A. The
    # RMSD it is compared against is symmetry-aware and the best of two seeds (contract 18.44 item 2).
    redock_rmsd_max_a: float = 2.0
    screen_max_ligands: int = 5000
    screen_total_budget_s: float = 36000.0
    # agent 11: ChEMBL
    chembl_max_rows: int = 2000
    # agent 12: Open Targets. Owner's decision 2026-11-03: roll up evidence from descendant diseases
    # (indirect), matching the Open Targets website's default. Direct-only misses subtype evidence --
    # APP scores 0.815 against "Alzheimer disease" direct and 0.874 indirect, the gap being evidence
    # filed under familial and early-onset subtypes. Every result says which mode produced it.
    ot_enable_indirect: bool = True
    ot_max_associations: int = 25
    target_rank_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "genetic_association": 0.6, "animal_model": 0.15, "affected_pathway": 0.1,
            "expression": 0.1, "literature": 0.05, "clinical": 0.0,
        }
    )  # owner's "Genetics-first" choice (contract 18.43 item 3), UNCALIBRATED: never fitted to any outcome.
    # `clinical` is the Open Targets 26.09 datatype id for drugs and clinical candidates (there is no
    # `known_drug` datatype). Its weight of 0 keeps its score visible on every row, labelled unweighted.

    @field_validator(*EFFORT_ENV_VARS, mode="before")
    @classmethod
    def _check_effort(cls, value: Any, info: ValidationInfo) -> Any:
        """Refuse an effort level the API does not document, naming the variable to fix and the valid levels."""
        if value is None:
            return None
        text = value.strip() if isinstance(value, str) else value
        if text == "":  # an env var set to nothing means "unset", as it does for every other setting here
            return None
        if text not in EFFORT_LEVELS:
            env = EFFORT_ENV_VARS.get(info.field_name or "", info.field_name or "effort")
            raise ValueError(
                f"{env}={value!r} is not a valid effort level; set it to one of "
                f"{', '.join(EFFORT_LEVELS)} (lower case), or leave it unset to use the model's own default"
            )
        return text

    def dsn(self) -> str:
        """Connection string including the password (never log this)."""
        url = self.database_url
        if self.postgres_password and "@" in url and "://postgres@" in url:
            pw = quote(self.postgres_password.get_secret_value(), safe="")  # keep "/", ":", "@" from breaking the URL
            url = url.replace("://postgres@", f"://postgres:{pw}@", 1)
        return url


def load_settings(env_file: str | os.PathLike[str] | None = ".env", environ: dict[str, str] | None = None) -> Settings:
    """Read `env_file` (if it exists), let real environment variables override it, build Settings."""
    values: dict[str, str | None] = {}
    if env_file and Path(env_file).is_file():
        values.update(dotenv_values(env_file))
    values.update(os.environ if environ is None else environ)

    def get(name: str) -> str | None:
        v = values.get(name)
        return v if v else None

    overrides: dict[str, object] = {}
    for field, env in [
        ("anthropic_api_key", "ANTHROPIC_API_KEY"),
        ("openai_api_key", "OPENAI_API_KEY"),
        ("ncbi_email", "NCBI_EMAIL"),
        ("ncbi_api_key", "NCBI_API_KEY"),
        ("postgres_password", "POSTGRES_PASSWORD"),
        ("database_url", "DATABASE_URL"),
        ("agent_model", "AGENT_MODEL"),
        ("reasoning_model", "REASONING_MODEL"),
        ("report_model", "REPORT_MODEL"),
        ("critic_model", "CRITIC_MODEL"),
        ("chat_model", "CHAT_MODEL"),       # follow-up turns over a finished run (contract 21.3)
        ("chat_max_usd", "CHAT_MAX_USD"),
        ("chat_max_turns", "CHAT_MAX_TURNS"),
        # Per-role effort; unset (the default) sends no output_config at all. Listed from EFFORT_ENV_VARS so a
        # role cannot gain a setting without its override.
        *EFFORT_ENV_VARS.items(),
        ("embedder", "EMBEDDER"),             # 'local' or 'openai'
        ("embedding_dim", "EMBEDDING_DIM"),   # must match the chunks.embedding column
        ("min_literature_documents", "MIN_LITERATURE_DOCUMENTS"),  # ingest threshold for `ask --ingest`
        ("min_literature_chunks", "MIN_LITERATURE_CHUNKS"),        # second ingest threshold, both must be met
        ("min_pub_year", "MIN_PUB_YEAR"),     # publication-date floor for ingestion
        ("vina_binary", "VINA_BINARY"),   # path to the hand-installed AutoDock Vina binary (never in git)
    ]:
        if (v := get(env)) is not None:
            overrides[field] = v
    return Settings(**overrides)


def is_usable_contact_email(value: str | None) -> bool:
    """Whether `value` is an address the hosts that demand a contact will accept.

    NCBI E-utilities and AlphaFold DB both refuse anonymous clients, both read this project's one
    `NCBI_EMAIL` setting, and both applied this test as their own inline copy -- as did the API's
    availability gate, making three byte-identical copies of one rule.

    It has to agree in BOTH directions. A looser test in the gate lists an agent as available and
    then lets a `ValueError` out of its wiring (T20 finding 1, which is how four agents came to
    answer 500). A stricter one refuses runs the clients would have accepted. CONTRACT 18.19, 18.27
    and 18.34 each record a guard duplicated across files being fixed in one copy and left wrong in
    the others, so the rule lives here once and the three callers ask it.

    This is deliberately a cheap shape check, not address validation: the hosts want someone to
    contact, and the only way to know an address works is to send to it.
    """
    email = (value or "").strip()
    return bool(email) and "@" in email and not any(character.isspace() for character in email)
