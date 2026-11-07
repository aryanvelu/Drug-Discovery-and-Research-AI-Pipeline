# Drug Discovery and Research AI Pipeline

A fleet of 17 planned deployable AI agents (14 built; 15 and 16 cut 2026-11-06; 17-19 not started) (Claude API + RAG over Postgres/pgvector) that speed up biotech research and drug discovery, starting with **neurodegenerative and other chronic diseases**: literature mining, genomic analysis, structure-based claim validation, compound screening and more. Findings from every agent flow back into one shared knowledge base, so knowledge about each gene **compounds over time**.

Two tracks:
- **Track A, the platform:** the agents, shared core, API and UI below.
- **Track B, the model lab:** training our own models for the computation and discovery agents (6-19): tokenizers, supervised and unsupervised models, LSTM/Transformer SMILES generators, reinforcement learning, and a fine-tuned open-source LLM. Research first, training only after the approvals listed under "Track B".

**Status (2026-11-07):** shared core plus **agents 1-14 all have a full agentic layer** (loop, tools, guards, mocked-LLM tests) and a CLI subcommand. Waves 5-7 done (agents 7-12, contracts 15-16, and contract 17's tissue/cell-type expression). **Wave 8 done 2026-11-06** (contract 18.27-18.35): agents 5 and 6 got the tests they had shipped without, agents 13 (Reactome + STRING) and 14 (ClinicalTrials.gov) got pieces 7.3-7.5 and 7.7-7.9 — enrichment, tools and loops — and eleven defects were fixed. Agents 13 and 14 have both been run live. **Agents 15 and 16 were cut on 2026-11-06** (CONTRACT 18.36) — their code and tests are deleted, since both were guard layers whose data layers were blocked on owner-only approvals and accounts; **Wave 9 done 2026-11-07** (CONTRACT 19): agents **17** (experiment designer: proposals only, every number traced to a calculation), **18** (hypothesis critic: Crossref + Europe PMC retraction checks, a retracted or failing citation blocks) and **19** (report writer / orchestrator: budget $1 / 40 steps / 8 calls, traced `[L<id>]` sentences, agent 18 review, evidence ledger in migration 0007) are built, tested, reviewed and run live; one shared citation check replaces eight copies; body-wide tissue ranking uses healthy donors and a Wilson lower bound. The fleet is **17 agents** (15 and 16 cut). **Open owner decision:** with Opus planning, writing and critiquing and no prompt caching, a full reviewed report does not fit the $1 cap (live runs stop before or during review; see 19.9). Suite on `origin/main`: **15,152 passed, 3 skipped, 2 xfailed** (RUN_DB_TESTS=1).

**What wave 8 taught, worth reading before adding a guard (18.32, 18.34):** a wording pattern chosen for one sense has matched another **six** times now — `FTO` the gene, "Heart Failure" the disease, `surviv` in "surviving neurons", `confirm` in "confirmed by a human" (which agent 5's own prompt used five times while its guard banned it), agent 13's own mandatory caveats, and agent 14's HTTP-failure message being refused by its own guard. An over-wide guard **refuses correct output**, so it looks like the agent being useless rather than wrong. **Every wording guard needs an accepted twin in its tests** — a legitimate sentence with the same letters, asserted to pass. And a guard duplicated across agents is fixed in one place and left wrong in the others: see 18.19, 18.27 and 18.34. Prefer a test that *enumerates* the agents over a hand-written list.

**Run the agents:** `python -m bioagents doctor` checks keys, Postgres, migrations, embedder and Vina; then `ask`, `variant`, `transcripts`, `singlecell`, `genomics`, `structure`, `dock`, `compound`, `targets`, `pathways`, `trials` run agents 1-14, and `tools <GENE>` exercises the data layers with no database and no model call (contract 18.22). Needs `PYTHONPATH=src` (or an editable install).

**Not yet calibrated** — labelled as such in code, and the numbers are placeholders until someone with the domain judgement sets them: agent 12's ranking weights, agent 10's 2.0 Å redock threshold, the retrieval relevance floor, and `min_literature_documents = 5`. No thousand-compound screen has run.

**Embeddings are local since 2026-11-05:** `BAAI/bge-large-en-v1.5`, **1024 dims** (migration 0005), selected by `Settings.embedder`. OpenAI is still supported but no longer the default. Its token window is **512**, a sixteenth of OpenAI's, so chunk sizes are derived by calling the embedder's tokenizer, never from a words-per-token constant (18.18), and any unbroken run the tokenizer discards as `[UNK]` is refused rather than silently embedded (18.20).

Then 1.5-1.6 (API, UI). The files in `.claude/` are helpers for *building* the project, not part of the app. `docs/CONTRACT.md` is the source of truth for interfaces and the DB schema.

## Project rules (apply to every task)

1. Build one small piece at a time. Before writing code, list the design choices with tradeoffs and **wait for my approval**. Do not add features, frameworks, or files I did not ask for.
   **Amendment 2026-10-29 (I approved this): autonomous mode.** Design choices for a phase are written once in `docs/CONTRACT.md` and I review them there. Subagents then build, test, review and fix without waiting for per-piece approval. They must stop and ask me when: a change would break the contract; a new dependency, framework, data source, or any cloud spend is needed; a rule cannot be met; or a destructive action is needed.
2. After each piece, explain every function in plain language, and tell me what could break.
3. The agent loop must have a maximum number of steps, a timeout on every API call, and retries with exponential backoff (waiting longer after each failure).
4. Validate every argument the LLM passes to a tool before running it (types, allowed ranges, allowed values).
5. Answers must come only from retrieved sources. Every claim cites a chunk ID, code must check that each cited ID was actually retrieved, and if nothing relevant is found the agent says so instead of guessing.
6. Log every step: which tool, what inputs, how long it took, and what it returned.
7. Write pytest tests with a mocked LLM, run them, and fix failures before moving on.
8. Never hardcode secrets. Keys live in `.env` and load with python-dotenv. Never print or commit them.
9. Never delete files or run destructive commands without asking me first.
10. If unsure about a library's current API or a model name, say so and check the docs instead of guessing.

## How work is done (autonomous waves)

The main session is the coordinator. Work runs in **waves** of independent pieces, each built by subagents in their own git worktrees:

1. **Builders** (`builder` subagents, in parallel) each build one piece exactly as `docs/CONTRACT.md` specifies and commit on their worktree branch.
2. The coordinator merges the branches into `main`.
3. **`test-writer`** subagents write mocked-LLM pytest tests for each piece (separate from the builder so tests are not written to fit the code) and run them.
4. Failures go to **`debugger`** (diagnose first). The coordinator approves fixes that stay inside the contract and escalates anything else to me.
5. **`code-reviewer`** reviews the wave's diff (read-only). Findings are fixed or reported to me.
6. Full test suite passes, then the coordinator commits and pushes. I review the diffs on GitHub and can revert any wave.

Subagents cannot ask me questions or spawn other subagents; they return a report and the coordinator relays it.

Subagents in `.claude/agents/`, skills in `.claude/skills/`, guard hook in `.claude/hooks/guard.py`:
- `builder`: writes application code, only under `src/` (hook-enforced). No new dependencies.
- `test-writer`: writes pytest tests with a mocked LLM, only under `tests/` (hook-enforced).
- `debugger`: reproduces a failing test, finds the root cause, **explains the smallest fix before editing anything**, edits only after approval, then recommends `code-reviewer`.
- `code-reviewer`: read-only; reviews a git diff for bugs, security problems, clarity and violations of these rules.
- `ml-experimenter`: Track B; runs structured model experiments, only under `ml/` (hook-enforced). Not run until the Track B approvals below.
- Editing agents use `isolation: worktree`: a second checkout of this repo in `.claude/worktrees/<name>/` on its own branch, sharing the same git history, so parallel agents cannot overwrite each other. `.claude/settings.json` sets `worktree.baseRef: "head"` so worktrees start from the current local commit (not the remote default branch). Uncommitted work is never visible to a worktree: commit before spawning. `.env` is never copied into worktrees; DB tests are skipped there (`RUN_DB_TESTS=1` is set only in the main checkout).

## Git and GitHub

- Remote: `github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline` (private; GitHub names cannot contain spaces).
- Commit after every merged piece or wave, with a message saying what changed and why. Push after each wave goes green. Never force-push, never commit `.env`, keys, data, or model weights (see `.gitignore`).
- **Commits are authored by me alone.** Never add `Co-Authored-By`, "Generated with Claude", or any Claude/AI attribution or contributor line to a commit message or pull-request description, in any agent or session. Commit author is `aryanvelu`.
- Before every commit run `git status` and check no secret or large file is staged.
- `LOCAL_NOTES.md` is my private explainer; it is gitignored.

## Architecture

**Shared core (built first, reused by every agent):**
- **Agent loop**: max steps, per-call timeout, exponential-backoff retries (rule 3).
- **LLM client**: provider-neutral interface; Claude API implementation; fake LLM for tests.
- **Tool registry**: each tool declares an argument schema; arguments are validated before the tool runs (rule 4). Tool results carry provenance (source, tool version, parameters, timestamp).
- **Retrieval + citation guard**: vector search over pgvector exposed as `vector_tool`; code rejects any answer citing a chunk ID that was not retrieved, or a quote that is not verbatim in its chunk (rule 5).
- **Step logger**: tool, inputs, duration, output (rule 6).

**Storage:** Postgres 16 + pgvector (`docker-compose.yml`, localhost only). Documents, chunks, embeddings, citations, run logs live in database `bioagents` (`bioagents_test` for tests).

**Providers:** reasoning and agent loops use the **Claude API** (SDK `anthropic`, pinned to the 1.x line that this repo's docs cover). The Claude API reference I checked lists no embedding model, so embeddings use OpenAI `text-embedding-3-large` shortened to 1536 dims behind an `Embedder` interface that can be swapped for a local open-source model.

**Model routing (set in config per agent, never hardcoded in logic):**
- loops and bulk steps: `claude-haiku-5-5` ($0.10 / $0.50 per M tokens)
- hard reasoning (stats method choice, conflicting evidence): `claude-opus-5-5` ($4 / $20)
- agent 19's report planner and writer, and agent 18 the critic (standalone and inside reports): `claude-sonnet-5-5` ($2 / $10), owner 2026-11-07 (CONTRACT 19.11, 19.12)
- `claude-fable-5-1` ($10 / $50) only if I ask for it.
Claude 5.x rules the code must respect: no `temperature`/`top_p`/`top_k`, no assistant prefill, no forced `tool_choice` (use `auto` + `strict: true` on tools within the API's strict limits, with every argument always validated in code; see CONTRACT 15.13), thinking left on/adaptive (never `budget_tokens`), always append the full assistant content back unchanged in tool loops, handle `stop_reason == "refusal"`.

**Compounding gene knowledge ("gene dossier"):** one record per gene (stable IDs such as HGNC / Ensembl, never just the symbol). Any agent that learns something about a gene writes it back as chunks with provenance, embedded into the same RAG index. Agents never write to the dossier directly; they emit structured findings and the dossier curator (agent 4) validates the evidence tier and appends them (append-only).

**RAG in every agent loop.** Every agent gets `vector_tool` and a read-only dossier lookup, and retrieves at its decision points, not only at the end.

**Evidence tiers are mandatory.** Every chunk is `literature` (published, cited), `database` (curated external DB), or `computational_prediction` (AlphaFold, docking, model output). Predictions are never presented as established fact and never retrieved as if they were literature.

## Agent roadmap

| # | Agent | Job |
|---|-------|-----|
| 1 | Literature ingestion | Pull PubMed abstracts + PMC open-access full text (2020+) into Postgres, chunk, embed |
| 2 | Literature Q&A | Answers over the RAG index via `vector_tool`; returns claims with the chunk IDs it used |
| 3 | Citation & quote | Verifies chunk IDs and verbatim quotes (<= 40 words) in code, stores citations, returns Nature-style DOI-linked references; drops claims that fail |
| 4 | Gene dossier curator | Append-only per-gene record; merges findings from all agents |
| 5 | Genomic analysis | "Is gene X differentially expressed in disease Y?" on public data; vetted analysis menu; loops on results |
| 6 | Structure & claim validation | Checks a paper's structural claim (e.g. a mutation distance) against PDB / AlphaFold DB / cloud-GPU predictions; reports "consistent with" / "inconsistent with" |
| 7 | Variant interpretation | ClinVar / gnomAD style variant effect reasoning |
| 8 | mRNA / transcript analyst | UTRs, isoforms, codon usage, secondary structure |
| 9 | Single-cell analyst | QC, clustering, annotation |
| 10 | Docking / virtual screening | Dock compounds to predicted or experimental structures (cloud GPU) |
| 11 | Compound / medchem | ChEMBL bioactivity, ADMET, brain-penetration (CNS) properties |
| 12 | Target prioritisation | Open Targets style evidence ranking |
| 13 | Pathway / network | Reactome, STRING context for a gene |
| 14 | Clinical trials landscape | ClinicalTrials.gov mining |
| ~~15~~ | ~~Safety / off-target~~ | **Cut 2026-11-06** (CONTRACT 18.36). Its Track B reward-sign check must be rebuilt in `ml/` before RL runs |
| ~~16~~ | ~~Patent / IP landscape~~ | **Cut 2026-11-06** (CONTRACT 18.36) — blocked on EPO/USPTO accounts only the owner can register |
| 17 | Experiment designer | Assays, controls, sample sizes |
| 18 | Hypothesis critic | Challenges claims; checks evidence tier and citations |
| 19 | Report writer / orchestrator | Routes tasks between agents, synthesises cited reports |

Agents 6-19 are researched in `research/` (see below) before their tool specs are written.

**Structure & claim validation notes (agent 6):**
- Structure source priority: experimental PDB structure, then AlphaFold DB (precomputed), then AlphaFold-Multimer / similar on cloud GPU only for complexes with no existing structure.
- Always report confidence (pLDDT, PAE, ipTM) next to every measured distance. Wording is "consistent with" or "inconsistent with" the paper, never "proves" or "validated". Results are stored as `computational_prediction`.
- Residue-numbering guard in code: before measuring, check that the paper's wild-type residue (e.g. R273) is actually that residue at that position in the reference sequence. A mismatch stops the run.
- AlphaFold-type models are weak at the structural effect of single point mutations; do not use a predicted wild-type vs mutant difference as evidence without a purpose-built tool (research and approval first).

## Track B: model lab

Goal: models trained by us for the computation and discovery agents, aimed at neurodegenerative and chronic disease drug discovery. Planned ladder, each rung a fixed benchmark with seeds, config and metrics logged under `ml/`:
1. Tokenizers for molecules and proteins (SMILES regex, SELFIES, BPE).
2. Supervised baselines (fingerprints + classical models, then graph/sequence models) for bioactivity, ADMET and brain-penetration prediction.
3. Unsupervised and self-supervised: SMILES language-model pretraining, autoencoders/VAEs, clustering.
4. Generative models: LSTM baseline, then Transformer, producing SMILES.
5. **Reinforcement learning** (the main one): policy-gradient fine-tuning of the generator against a reward built from predicted activity, ADMET/brain-penetration, drug-likeness and synthesizability. Reward design is reviewed by me; rewards that maximise toxicity are never allowed. **The code that enforced that lived in the deleted `safety/guards.py`** (`check_reward_signs`, which failed any config carrying a positive sign on a toxicity or off-target term — the Urbina 2022 inversion made impossible rather than discouraged). It must be rebuilt inside `ml/`, beside the reward, **before this rung runs**. See CONTRACT 18.36.
6. Fine-tuning an open-source LLM (LoRA/QLoRA). **Legal blocker:** Anthropic's Commercial Terms D.4(a) (effective 2025-06-17, checked 2026-10-29) forbid using the Services "to train competing AI models" and make no exception for outputs. Until Anthropic clarifies in writing, never train on text written by Claude (including our agent traces). Allowed: the open model's own outputs scored by the citation verifier as a programmatic reward, human-written data, and public data with a checked licence. Only after the question is answered, enough verified data exists, and the open model's licence is checked.

Rules: research is in `research/06-model-lab.md` (read it first); no cloud GPU spend, large downloads, or dataset licence assumptions without my approval; generated molecules are computational predictions only, never claims of efficacy; weights and datasets are never committed.

## Decided vs open

**Decided:**
- Python, Claude API for LLM work, OpenAI only for embeddings, python-dotenv + `.env`, Postgres 16 + pgvector via Docker (127.0.0.1 only, password in `.env`), pytest (CI runs the whole suite including the Postgres tests, owner 2026-11-07), FastAPI backend, UI (framework still open: default FastAPI-served simple HTML).
- **Scope:** human biology only; public datasets only; disease focus neurodegenerative and chronic diseases (starting with Alzheimer's, Parkinson's, ALS, Huntington's); literature = PubMed abstracts + PMC open-access full text, 2020-01-01 onwards, at most ~10 papers per ingest call per subject (no paywalled Nature text).
- **NCBI:** contact email in `.env` as `NCBI_EMAIL`; API key in `.env` as `NCBI_API_KEY` (also covers ClinVar, which is E-utilities). Code uses 10 req/s with the key, 3 req/s without.
- **Use is research-only for now (2026-11-03).** Non-commercial resources (SpliceAI, SEA-AD, ViennaRNA, TargetScan, CADD) are allowed, but every output carries its licence and a `commercial_use_ok` flag.
- **Agent 7** gives evidence summaries only: ClinVar's classification is quoted, never our own pathogenic/benign or ACMG label. Public variant strings may go to external normalisers (VariantValidator, Mutalyzer, ClinGen); never patient data.
- **Agents 8 and 9** write only database-tier facts to the gene dossier; our own statistics are returned but not written back. **Owner 2026-11-07:** counts agent 8 computes directly from database records (number of Ensembl transcripts, MANE UTR/CDS lengths, the number of GTEx tissues in which an isoform is dominant) are filed in the dossier as `database` facts; statistical results (percentiles, enrichment, DE) are still not written back. Agent 9 v1 uses the dataset authors' cell-type labels, no clustering (avoids GPL Leiden). Single-cell cache budget 4 GB; laptop 24 GB RAM.
- **Citations (agent 3):** numbered, Nature style, linked by DOI (PMID link if no DOI). Quotes <= 40 words, verbatim. A claim whose quote fails is dropped. Metadata facts (e.g. publication year) cite the document record.
- **Gene dossier:** append-only. Findings stored: expression results, structures, variants.
- **Agent 5:** differential expression on GEO processed matrices, GTEx, TCGA via GDC. Controlled-access data (e.g. ROSMAP) out of scope. Python only to start.
- **Compute:** laptop for everything except structure prediction, docking and model training, which run on cloud GPU (provider not chosen).
- **Test questions for agent 2:** for ~10 ingested papers: what year was it published, plain-language abstract summary, key results in plain language.
- Starter genes: APOE, TREM2, MAPT, APP, SNCA, LRRK2, GBA1.

**Open (need my approval before use):**
- Whether embeddings should stay on OpenAI or move to a local open-source model.
- Chunking strategy; UI framework; cloud GPU provider; which structure-prediction tools are allowed (licences and terms of use).
- Whether to use Claude's built-in citations feature for agent 3 (evaluated in piece 1.4; our own verification stays either way).
- Which open-source LLM to fine-tune (licence check required).
- Whether the LLM may propose case/control sample groups from messy GEO metadata, with a confirmation step before stats run (proposal: yes).

## Needed from me per agent

Before building an agent beyond the first five, ask me for: the exact data sources and licences, expected input/output, example queries, and any tool or database I want used. `research/` holds the groundwork so these questions can be short.
