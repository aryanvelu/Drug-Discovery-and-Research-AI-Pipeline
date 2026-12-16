# Drug Discovery and Research AI Pipeline

[![tests](https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline/actions/workflows/tests.yml)

**The problem.** Deciding whether a gene is worth pursuing as a drug target for a disease like Alzheimer's or Parkinson's means pulling evidence from a dozen places: the literature, variant databases, expression atlases, protein structures, compound databases, pathway maps and the clinical-trial registry. Doing that by hand takes days. Asking a general chatbot is fast, but it makes up citations.

**This project** is a set of AI agents (built on Claude) that each answer one kind of research question from public data. Every claim must cite a source the code has checked: a citation that was not actually retrieved, or a quote that is not word-for-word in its source, is dropped before you see it. Findings about each gene go into one shared, append-only record, so what the system knows about a gene grows with every run. The focus is neurodegenerative disease (Alzheimer's, Parkinson's, ALS, Huntington's).

Research use only. Not medical advice.

## What it can answer

| Command | Agent | Question it answers | Data sources |
|---|---|---|---|
| `ask` | 1-4 | What does the literature say about X? | PubMed, PMC open access (2020+) |
| `genomics` | 5 | Is gene X differentially expressed in disease Y? | GEO, GTEx, TCGA |
| `structure` | 6 | Is a paper's structural claim consistent with the 3D structure? | PDB, AlphaFold DB |
| `variant` | 7 | What is known about this variant? | ClinVar, gnomAD |
| `transcripts` | 8 | Which isoforms, UTRs, codon usage and RNA folds? | Ensembl, GTEx, ViennaRNA |
| `singlecell` | 9 | Which brain cell types express X? | CELLxGENE |
| `dock` | 10 | How does a compound dock into a protein pocket? | PDB, AutoDock Vina |
| `compound` | 11 | Bioactivity, drug-likeness, brain penetration? | ChEMBL, PubChem, RDKit |
| `targets` | 12 | Which targets have the strongest evidence for a disease? | Open Targets |
| `pathways` | 13 | Which pathways and interaction partners? | Reactome, STRING |
| `trials` | 14 | What is the clinical-trial landscape? | ClinicalTrials.gov |
| `design` | 17 | How would I test this hypothesis (controls, sample size)? | Power calculations |
| `critique` | 18 | Does this claim hold up (retractions, citations, wording)? | Crossref, Europe PMC |
| `report` | 19 | A full cited report that calls the agents above, reviewed by agent 18 | All of the above |

## Install

**You need:** Python 3.12+ (tested on 3.14), Docker, an [Anthropic API key](https://console.anthropic.com/), and an email address for NCBI (an [NCBI API key](https://www.ncbi.nlm.nih.gov/account/) is optional but raises the rate limit). About 2 GB of disk for the local embedding model. No GPU.

```bash
git clone https://github.com/aryanvelu/Drug-Discovery-and-Research-AI-Pipeline.git
cd Drug-Discovery-and-Research-AI-Pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .       # exact tested versions (pyproject.toml has the minimums)

cp .env.example .env                        # then fill in ANTHROPIC_API_KEY, NCBI_EMAIL, POSTGRES_PASSWORD
docker compose up -d                        # Postgres 16 + pgvector, on 127.0.0.1 only
python -c "from bioagents.db import connect, apply_migrations; print(apply_migrations(connect()))"
python -m bioagents doctor                  # checks keys, database, migrations and embedder; prints [ok] or what is missing
```

The first `doctor` run downloads the embedding model (`BAAI/bge-large-en-v1.5`). No paths are machine-specific: everything is configured through `.env`. The only optional extra is the [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina/releases) binary for `dock`; set `VINA_BINARY` in `.env` to its path.

## Run it

To try the public data sources with no database and no model cost:

```bash
python -m bioagents tools APOE
```

To ask the literature, ingest papers about a gene first (at most 10 per call), then ask:

```bash
python -m bioagents.ingest --gene APOE --max-results 10
python -m bioagents ask --gene APOE "How does APOE4 affect amyloid clearance?"
```

The other agents take a question as plain text:

```bash
python -m bioagents variant "What is known about APOE C130R?"
python -m bioagents singlecell "Which brain cell types express TREM2?"
python -m bioagents trials "Alzheimer's disease"
python -m bioagents critique "TREM2 variants such as R47H increase the risk of Alzheimer's disease"
python -m bioagents report "Is TREM2 a good therapeutic target for Alzheimer's disease?"
```

Every command has `--help`. Put `--json` before the command name for machine-readable output, or `-v` to watch each tool call as it happens. `report` saves a markdown file under `reports/`.

## Input and output

**Input:** a question in plain English, sometimes with a gene symbol (`--gene APOE`) or a SMILES string (`dock --smiles ...`).

**Output:** an answer whose claims carry numbered, DOI-linked references. Claims that failed the citation check are listed separately, each with the reason. A real `ask` run, shortened:

```text
status: ok
question: How does APOE4 affect amyloid clearance?

answer:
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

curation (agent 4): 2 accepted, 0 rejected
```

Dropped claims are the citation check doing its job: the agent keeps only what its sources support. Every run, with each step's tool, inputs, duration, output and token usage, is also saved in the database (`runs` and `run_steps` tables).

## Cost and speed

Measured on live runs. Prompt caching is on for every agent.

| Run | Typical cost | Typical time |
|---|---|---|
| One agent (`ask`, `variant`, `trials`, ...) | a few cents | 30 s to 3 min |
| Full reviewed `report` | $0.30-0.44 (hard cap $1) | about 4 min |

Most of the time goes to the public databases, which are queried at about one request per second to stay inside their rate limits. Steps, run time, per-call timeouts and report cost are all capped in code.

## Tests

```bash
python -m pytest                    # about 16,000 tests; fake model, no API key, no network, no database
RUN_DB_TESTS=1 python -m pytest     # also the Postgres tests (needs the database from Install)
```

GitHub Actions runs the whole suite, the database tests included, on every push.

## How it stays trustworthy

- **Cited or dropped.** Each claim cites a retrieved chunk. Code checks that the chunk was really retrieved and that the quote is word-for-word (at most 40 words). If nothing relevant is found, the agent says so instead of guessing.
- **Evidence tiers.** Every fact is labelled `literature`, `database` or `computational_prediction`. Docking scores and AlphaFold models are never presented as established fact.
- **Validated tools.** Every argument the model passes to a tool is checked (type, range, allowed values) before the tool runs.
- **Bounded agents.** Every agent loop has a step limit, a timeout on every API call, and retries that wait longer after each failure.
- **Licences travel with results.** Some sources are non-commercial (for example ViennaRNA), so every output carries its licence and a `commercial_use_ok` flag.

## Repository layout

| Path | Contents |
|---|---|
| `src/bioagents/` | Application code: shared agent loop, LLM client, tool registry, retrieval and citation guard, one package per data domain, `agents/` for the agents themselves |
| `tests/` | The test suite (mocked model) |
| `docs/CONTRACT.md` | Interfaces, database schema, and every design decision with its reasoning |
| `research/` | Background research on data sources and licences for each agent |
| `docker-compose.yml`, `.env.example` | Local database and configuration template |
| `CLAUDE.md`, `.claude/` | Rules and helpers used to build the project with Claude Code; not part of the app |
