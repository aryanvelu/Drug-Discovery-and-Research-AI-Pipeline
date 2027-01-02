# Drug Discovery and Research AI Pipeline

[![tests](https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline/actions/workflows/tests.yml)

AI research agents for neurodegenerative-disease drug discovery (Alzheimer's, Parkinson's, ALS, Huntington's), built on Claude with retrieval over Postgres + pgvector. The researcher-facing app is called **Evidence Engine**.

## What it is

Deciding whether a gene is worth pursuing as a drug target means pulling evidence from a dozen places: papers, variant databases, expression atlases, protein structures, compound databases, pathway maps and the clinical-trial registry. By hand that takes days, and a general chatbot is fast but makes up citations.

This project splits the job into **14 specialist agents**, each answering one kind of question from public data, plus an orchestrator that combines them into a reviewed report. Three rules hold everywhere:

- **Cited or dropped.** Every claim cites a retrieved source. Code checks that the source was really retrieved and that the quote is word-for-word; anything that fails is removed before you see it.
- **Evidence is labelled.** Every fact is tagged `literature`, `database` or `computational_prediction`, so a docking score is never presented as established fact.
- **Knowledge compounds.** Verified findings go into an append-only record per gene (the *gene dossier*), which every later run can search.

Research use only. Not medical advice.

## What it does

| Command | Agent | Answers | Data sources |
|---|---|---|---|
| `ask` | 1-4 | What does the literature say about X? | PubMed, PMC open access (2020+) |
| `genomics` | 5 | Is gene X differentially expressed in disease Y? | GEO, GTEx, TCGA |
| `structure` | 6 | Is a paper's structural claim consistent with the 3D structure? | PDB, AlphaFold DB |
| `variant` | 7 | What is known about this variant? | ClinVar, gnomAD |
| `transcripts` | 8 | Isoforms, UTRs, codon usage, RNA folding | Ensembl, GTEx, ViennaRNA |
| `singlecell` | 9 | Which brain cell types express X? | CELLxGENE |
| `dock` | 10 | How does a compound dock into a protein pocket? | PDB, AutoDock Vina |
| `compound` | 11 | Bioactivity, drug-likeness, brain penetration | ChEMBL, PubChem, RDKit |
| `targets` | 12 | Which targets have the strongest evidence for a disease? | Open Targets |
| `pathways` | 13 | Pathways and interaction partners | Reactome, STRING |
| `trials` | 14 | The clinical-trial landscape for a condition | ClinicalTrials.gov |
| `design` | 17 | How to test a hypothesis: controls, sample size, plate layout | Power calculations |
| `critique` | 18 | Does a claim hold up? Retractions, citations, wording | Crossref, Europe PMC |
| `report` | 19 | A cited report across the agents above, reviewed by agent 18 | All of the above |

## Evidence Engine, the web app

`web/` is the app a researcher uses. It is a question box: you type a question, the router in
`src/bioagents/router/` decides which agent answers it, that agent runs, and the answer comes back
written out, with its figures, its numbered citations and the claims the pipeline dropped. Nobody has
to know the fleet exists to use it.

`/advanced` is the same fleet with the agent chosen by hand, for a question that needs an input the
box will not invent — a gene symbol alongside the question, for instance. `/gallery` holds runs that
were recorded against a working deployment, and `/about` explains the pipeline. See
[`web/README.md`](web/README.md) for how it is configured and deployed.

## Installation

**Requirements:** Python 3.12+ (tested on 3.14), Docker, an [Anthropic API key](https://console.anthropic.com/), and an email address for NCBI ([an NCBI API key](https://www.ncbi.nlm.nih.gov/account/) is optional and raises the rate limit). About 2 GB of disk. No GPU.

```bash
git clone https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline.git
cd Drug-Discovery-and-Research-AI-Pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .        # exact tested versions (Linux: see the note below first)

cp .env.example .env                        # fill in ANTHROPIC_API_KEY, NCBI_EMAIL, POSTGRES_PASSWORD
docker compose up -d                        # starts Postgres 16 + pgvector on 127.0.0.1
python -c "from bioagents.db import connect, apply_migrations; print(apply_migrations(connect()))"
python -m bioagents doctor                  # checks keys, database and embedder; prints [ok] or what is missing
```

On **Linux**, run `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` before the `requirements.txt` line: the default Linux build of torch adds several GB of GPU libraries this project never uses.

Docker runs only the database; the Python code runs directly on your machine. Embeddings are an OpenAI API call (`text-embedding-3-small`), so `OPENAI_API_KEY` must be set in `.env`; nothing is downloaded for them. Setting `EMBEDDER=local` instead uses `BAAI/bge-large-en-v1.5`, which the first run then downloads (about 1.3 GB). Everything is configured through `.env`, with no machine-specific paths. `doctor` shows `[XX] VINA_BINARY` until you set it up, which only matters for `dock`: to use it, install the [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina/releases) binary and set `VINA_BINARY` in `.env`.

## Usage

Try the public data sources first, with no database and no model cost:

```bash
python -m bioagents tools APOE
```

Literature questions need papers ingested first (at most 10 per call):

```bash
python -m bioagents.ingest --gene APOE --max-results 10
python -m bioagents ask --gene APOE "How does APOE4 affect amyloid clearance?"
```

Every other agent takes a plain-English question:

```bash
python -m bioagents variant "What is known about APOE C130R?"
python -m bioagents singlecell "Which brain cell types express TREM2?"
python -m bioagents trials "Alzheimer's disease"
python -m bioagents critique "TREM2 variants such as R47H increase the risk of Alzheimer's disease"
python -m bioagents report "Is TREM2 a good therapeutic target for Alzheimer's disease?"
```

Each command has `--help`. Put `--json` before the command for machine-readable output, or `-v` to watch each tool call. `report` saves a markdown file under `reports/`.

**Input:** a question, sometimes with a gene symbol (`--gene APOE`) or a SMILES string (`dock --smiles ...`).
**Output:** claims with numbered, DOI-linked references, followed by any dropped claims and why. A real run, shortened:

```text
question: How does APOE4 affect amyloid clearance?
  message: 2 of 4 claims verified; 2 dropped.
  claims (2):
    - APOE ε4 has been linked to impaired β-amyloid clearance, as one of several mechanisms in
      Alzheimer's pathophysiology; this is a review-level statement, not a direct kinetic measurement. [1]
    - A review proposes that apoE4 has reduced stability and is more prone to proteolytic cleavage,
      producing neurotoxic fragments. [2]
  references (2):
    - [1] Shi, R. et al. Clinical utility of plasma APOE proteotyping for Alzheimer's disease risk
      and prognosis. medRxiv (2026). https://doi.org/10.64898/2026.10.08.26364972
    - [2] Orellana, P. et al. Association of apolipoprotein E variants on Alzheimer's disease in
      Latin America. Alzheimer's & Dementia (2026). https://doi.org/10.1002/alz.71224
  dropped (2):
    - In littermate-controlled mice, APOE3/4 animals showed increased amyloid-β deposition, ...
      dropped: support check did not confirm that the evidence supports the statement
```

Every run is also stored in Postgres (`runs`, `run_steps`) with each step's tool, inputs, duration, output and token usage.

## Cost and speed

Measured on live runs, with prompt caching on for every agent:

| Run | Typical cost | Typical time |
|---|---|---|
| One agent | a few cents | 30 s to 3 min |
| Full reviewed `report` | $0.30-0.44 (hard cap $1) | about 4 min |

Most of the time is spent waiting on public databases, which are queried at about one request per second to respect their rate limits. Steps, run time, per-call timeouts and report cost are all capped in code.

## Tests

```bash
python -m pytest                    # ~15,900 tests with a fake model: no API key, network or database
RUN_DB_TESTS=1 python -m pytest     # also the Postgres tests (needs the database from Installation)
```

GitHub Actions runs the full suite, database tests included, on every push.

## Folder structure

```text
.
├── src/bioagents/          application code (module map in src/bioagents/README.md)
│   ├── agent/              agent loop: step limit, timeouts, retries
│   ├── llm/                Claude client and a fake model for tests
│   ├── tools/              tool registry with argument validation
│   ├── retrieval/          embeddings, search and the citation guard
│   ├── steplog/            per-step logging with secret redaction
│   ├── dossier/            append-only gene dossier
│   ├── db/                 Postgres connection and SQL migrations
│   ├── agents/             the agent loops (one module per agent)
│   ├── router/             which agent a question needs, before anything is spent
│   ├── api/                the FastAPI service the web app calls
│   ├── literature/ ingest/ genomics/ structure/ variants/ transcripts/ singlecell/
│   ├── docking/ compounds/ targets/ pathways/ trials/ design/ critic/ orchestrator/
│   │                       one data layer per agent
│   ├── cli.py              the `python -m bioagents` commands
│   └── config.py           settings loaded from .env
├── tests/                  pytest suite, mirroring src/
├── web/                    Evidence Engine: the Next.js app (see web/README.md)
├── docs/CONTRACT.md        interfaces, database schema and design decisions
├── research/               background research on data sources and licences
├── .github/workflows/      CI: the test suite on every push
├── docker-compose.yml      local Postgres + pgvector
├── requirements.txt        exact dependency versions
├── pyproject.toml          package metadata and minimum versions
├── .env.example            configuration template
└── CLAUDE.md, .claude/     rules and helpers used to build the project with Claude Code (not part of the app)
```
