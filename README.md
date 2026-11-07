# Drug Discovery and Research AI Pipeline

AI agents that speed up biotech research and drug discovery, starting with neurodegenerative and other chronic diseases (Alzheimer's, Parkinson's, ALS, Huntington's). Each agent answers one kind of question from public data and cites where every claim came from. Everything the agents learn about a gene goes into one shared knowledge base, so what the system knows about each gene grows over time.

There is no web UI. You run the agents from the command line.

## Status (2026-11-07)

**17 agents are built and tested; all 17 can be run from the command line.** The full test suite passes: 15,152 tests, run with a fake model so no API calls are made.

| # | Agent | Command | What you get |
|---|---|---|---|
| 1-4 | Literature ingestion, Q&A, citations, gene dossier | `ask` | An answer from ingested PubMed/PMC papers, with numbered Nature-style references and verbatim quotes. Claims whose quote can't be verified are dropped |
| 5 | Genomic analysis | `genomics` | Differential expression on public datasets (GEO, GTEx, TCGA) |
| 6 | Structure and claim validation | `structure` | Whether a paper's structural claim is "consistent with" or "inconsistent with" PDB / AlphaFold structures, with confidence scores |
| 7 | Variant interpretation | `variant` | A ClinVar / gnomAD evidence summary. ClinVar's classification is quoted, never replaced with our own |
| 8 | Transcript analyst | `transcripts` | Isoforms, UTRs, codon usage, RNA folding |
| 9 | Single-cell analyst | `singlecell` | Expression and composition per cell type, using the dataset authors' labels |
| 10 | Docking | `dock` | AutoDock Vina docking into a pocket on a real structure |
| 11 | Compound / medchem | `compound` | ChEMBL bioactivity, drug-likeness and brain-penetration rules |
| 12 | Target prioritisation | `targets` | An Open Targets style evidence ranking |
| 13 | Pathway / network | `pathways` | Reactome pathways and STRING interaction partners |
| 14 | Clinical trials | `trials` | The ClinicalTrials.gov landscape for a condition |
| 17 | Experiment designer | `design` | A proposed experiment (assay, controls, sample size, plate layout); every number traced to a calculation. A proposal only: nothing runs |
| 18 | Hypothesis critic | `critique` | A verdict and itemised issues for a claim: retraction checks (Crossref + Europe PMC), citation, wording and statistics checks. A retracted or failing citation blocks |
| 19 | Report writer / orchestrator | `report` | A cited markdown report across the agents, reviewed by agent 18, saved under `reports/`. Budget about $1, 40 steps, 8 specialist calls per report |

Agents 15 (safety / off-target) and 16 (patent landscape) were cut on 2026-11-06.

**Limits to know about:**
- **Research use only.** Some data sources and tools are non-commercial (e.g. ViennaRNA). Every output carries its licence and a `commercial_use_ok` flag.
- **Judgement values set by the owner, not fitted to data.** The retrieval relevance floor (0.68), agent 10's 2.0 Å redock threshold, agent 12's ranking weights (genetics-first) and the minimum literature for an answer (10 papers / 50 chunks) were each chosen by the owner from options with their consequences shown (contract 18.46). They are not fitted to outcome data, and the code labels them uncalibrated for that reason.
- **Computational predictions are labelled.** Docking scores, AlphaFold models and similar outputs are marked `computational_prediction` and never presented as established fact.
- **Not medical advice.** Nothing here is for clinical decisions or for patient data.

## Installation

The repository is private. To get access, ask the owner to add your GitHub account as a collaborator.

### What you need

| Need | Why | Notes |
|---|---|---|
| Python 3.12 or newer | Runs the agents | Developed on 3.14 |
| Docker | Runs the local Postgres + pgvector database | The database listens on `127.0.0.1` only |
| Git | To clone the repo | |
| Anthropic API key | The agents' reasoning model (Claude) | Required. Runs cost money; agent 19 has a $1 per-report budget cap |
| NCBI email (and ideally an API key) | PubMed, PMC and ClinVar | Free at [ncbi.nlm.nih.gov/account](https://www.ncbi.nlm.nih.gov/account/). Without a key you're limited to 3 requests a second |
| About 2 GB of disk | The local embedding model `BAAI/bge-large-en-v1.5`, downloaded on first use | |
| AutoDock Vina 1.2.x binary | Only for `dock` (agent 10) | Download the release for your platform from [github.com/ccsb-scripps/AutoDock-Vina/releases](https://github.com/ccsb-scripps/AutoDock-Vina/releases) |
| OpenAI API key | Optional | Only if you switch embeddings back to OpenAI with `EMBEDDER=openai` |

### Steps

**1. Clone and install.**

```bash
git clone https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline.git
cd Drug-Discovery-and-Research-AI-Pipeline
python3 -m venv .venv
source .venv/bin/activate         # do this in every new terminal
pip install -e .
pip install pytest                # only if you want to run the tests
```

All commands below assume the venv is active.

**2. Add your keys.** Copy the template and fill it in. `.env` is gitignored: never commit it or paste its contents anywhere.

```bash
cp .env.example .env
```

| Variable | What to put |
|---|---|
| `ANTHROPIC_API_KEY` | Your Anthropic key |
| `POSTGRES_PASSWORD` | Any password you choose for the local database. The code connects to `bioagents` on `127.0.0.1:5432` with it; set `DATABASE_URL` only to use a different database |
| `NCBI_EMAIL` | Your email (NCBI asks every client for a contact) |
| `NCBI_API_KEY` | Your NCBI key, if you have one |
| `OPENAI_API_KEY` | Leave empty unless you set `EMBEDDER=openai` |
| `VINA_BINARY` | Full path to the `vina` binary, only if you'll use `dock` |

**3. Start the database and create its tables.**

```bash
docker compose up -d
docker compose exec db createdb -U postgres bioagents
python -c "from bioagents.db import connect, apply_migrations; print(apply_migrations(connect()))"
```

The last command prints the migrations it applied. Running it again is safe and prints `[]`.

**4. Check everything is ready.**

```bash
python -m bioagents doctor
```

`doctor` checks your keys, the database, migrations, the embedding model and Vina, and prints `[ok]` or what's missing. It runs no agent and makes no model call. The first run downloads the embedding model.

To try the data sources without a database or any model cost:

```bash
python -m bioagents tools APOE
```

### Using the agents

**Literature (agents 1-4).** Ingest papers about a gene first (at most 10 per call), then ask:

```bash
python -m bioagents.ingest --gene APOE --max-results 10
python -m bioagents ask --gene APOE "What does the literature say about APOE4 and amyloid clearance?"
```

`ask --ingest` fetches papers as part of the question. Papers are PubMed abstracts and PMC open-access full text from 2020 onwards.

**The other agents:**

```bash
python -m bioagents variant "What is known about APOE C130R?"
python -m bioagents transcripts SNCA "Which isoforms are expressed in brain?"
python -m bioagents singlecell "Which brain cell types express TREM2?"
python -m bioagents genomics TREM2 "Is TREM2 differentially expressed in Alzheimer's disease?"
python -m bioagents structure "Is LRRK2 G2019S near the kinase active site?"
python -m bioagents dock --smiles "CC(=O)Oc1ccccc1C(=O)O" "Dock aspirin into GBA1"
python -m bioagents compound "What does ChEMBL record for donepezil?"
python -m bioagents targets "Rank targets for Parkinson's disease"
python -m bioagents pathways "What pathways and interaction partners does MAPT have?"
python -m bioagents trials "Alzheimer's disease"
python -m bioagents design --gene TREM2 "TREM2 agonism increases microglial phagocytosis of amyloid-beta in human iPSC-derived microglia"
python -m bioagents critique "TREM2 variants such as R47H increase the risk of Alzheimer's disease"
python -m bioagents report "Is TREM2 a good therapeutic target for Alzheimer's disease?"
```

`report` writes `reports/<run_id>.md` (or `.BLOCKED.md` when agent 18 finds a blocker; `--out-dir` changes the folder), prints agent 18's review items, and stops at about $1 of model usage (live reviewed reports have cost about $0.40). It exits 1 when the report is blocked, budget-stopped, refused or failed.

### What you'll see

A run prints one progress line, then the answer as plain sentences with numbered references. Claims that failed the citation check come after the references, each with the reason it was dropped. An `ask` run ends with what the gene dossier curator (agent 4) accepted. This is a real run, unedited (your terminal wraps the long lines):

```text
running ask ... (this can take a minute; -v shows progress)

status: ok
run_id: 041669c8-de87-4218-ba24-8d285942592e
question: How does APOE4 affect amyloid clearance?

answer:
  status: answered
  message: 2 of 4 claims verified; 2 dropped.

  claims (2):
    - APOE ε4 has been linked to impaired β-amyloid clearance, as one of several mechanisms in Alzheimer's pathophysiology; this is a review-level statement, not a direct kinetic measurement. [1]
    - A review proposes that apoE4 has reduced stability and is more prone to proteolytic cleavage, producing neurotoxic fragments. [2]

  references (2):
    - [1] Shi, R. et al. Clinical utility of plasma APOE proteotyping for Alzheimer's disease risk and prognosis. medRxiv : the preprint server for health sciences (2026).
      https://doi.org/10.64898/2026.10.08.26364972
    - [2] Orellana, P. et al. Association of apolipoprotein E variants on Alzheimer's disease in Latin America: A systematic review and meta-analysis. Alzheimer's & dementia : the journal of the Alzheimer's Association (2026).
      https://doi.org/10.1002/alz.71224

  dropped (2):
    - In littermate-controlled mice, APOE3/4 animals showed increased amyloid-β deposition, maladaptive microglial activation, and reduced microglial interaction with plaques.
      dropped: support check did not confirm that the evidence supports the statement
    - In xenografted human microglia in amyloid-model mice, APOE4 microglia showed fewer cells acquiring the HLA phenotype and failed to transition toward the HLA state, which the authors interpret as a loss-of-function phenotype limiting the response to amyloid plaques.
      dropped: support check did not confirm that the evidence supports the statement

curation:
  edges: 3
  chunks: 0

  accepted (2):
    - 21
    - 22

curation (agent 4): 2 accepted, 0 rejected
```

Dropped claims are the citation guard doing its job: the agent keeps only what its sources support. Dropped claims are printed with their quotes when they have them, so you can see what failed.

### Options

Run any command with `--help` to see its options. Options shared by every command go **before** the agent name:

| Option | Effect |
|---|---|
| `-v` | Also print progress logging as it happens: each tool call with its timing, each model API request. `-vv` adds debug logging |
| `--json` | Print the complete result as JSON, including internal ids, for scripts |
| `--quiet` | Leave out the progress line. Warnings, errors and the result still print |
| `--log-file run.jsonl` | Also save the full step log (every tool, input, output and duration) |
| `--env-file PATH` | Use a different `.env` (default: the repo's own, so commands work from any folder) |
| `--no-curate` | (after the agent name) Don't write the findings into the gene dossier |

Every agent run is also saved in the database (`runs` and `run_steps` tables) with its steps and token usage, whatever you print. `doctor` and `tools` don't create runs.

To see everything the system has collected on a gene:

```bash
python -m bioagents.dossier APOE
```

### Running the tests

```bash
python -m pytest                  # everything; no database, network or API key needed
python -m pytest tests/llm        # one folder
RUN_DB_TESTS=1 python -m pytest   # also the database tests (needs step 3)
```

The tests use a fake model, so they never call the Claude API.

## How it works

- **Every agent runs the same loop:** a capped number of steps, a timeout on every API call, and retries that wait longer after each failure.
- **Every tool argument the model passes is validated** before the tool runs.
- **Answers come only from retrieved sources.** Each claim cites a chunk ID, and code checks that the ID was actually retrieved and that any quote is verbatim. If nothing relevant is found, the agent says so instead of guessing.
- **Every result carries an evidence tier:** `literature`, `database` or `computational_prediction`.
- **The gene dossier is append-only.** Agents never write to it directly; the curator checks each finding's evidence first.
- **Every step is logged:** which tool, its inputs, how long it took, and what it returned.

## What is in this repo

| Path | What it holds |
|---|---|
| `src/bioagents/` | All application code |
| `tests/` | The test suite |
| `docs/CONTRACT.md` | The source of truth for interfaces and the database schema |
| `research/` | Background research behind each agent and the model lab |
| `CLAUDE.md` | Project rules, roadmap and decisions |
| `.claude/` | Helpers used while building the project (subagents, skills, a safety hook); not part of the app |
| `docker-compose.yml` | The local database |
| `.env.example` | Template for your private `.env` |
