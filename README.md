# Drug Discovery and Research AI Pipeline

This project is building about 20 AI agents that speed up biotech research and drug discovery, starting with neurodegenerative and other chronic diseases. The agents will mine papers, analyse genomic data, check structural claims and screen compounds. Everything they find goes into one shared knowledge base, so what we know about each gene grows over time.

## Status

**No agent is usable yet.** The shared parts that agents will run on are built and tested, but you cannot ask the system a question today.

| Stage | What | Notes |
|---|---|---|
| Built | Shared core | Database, model client, tool checks, step logging, search with citation checks, agent loop |
| Built | PubMed/PMC fetcher | Pulls and parses papers. Nothing chunks or stores them yet |
| In progress | Agents 1-4 | 1 literature ingestion, 2 literature Q&A, 3 citation and quote, 4 gene dossier curator. Only their shared data models and database tables exist so far |
| Next | Agent 5 | Genomic analysis |
| Next | Agent 6 | Structure validation |
| Later | Agents 7-19 | Built one at a time |
| Later | Track B model lab | Training our own models. Needs approvals first |
| Later | API and UI | Not started |

## What is in this repo

"App" means the product itself or what it needs to run. "Build helper" means it supports building the project and is not part of the running app.

| Path | What it holds | Type |
|---|---|---|
| `src/` | All application code, in the `bioagents` package | App |
| `docker-compose.yml` | The local Postgres database with pgvector | App |
| `pyproject.toml` | Package dependencies and test settings | App |
| `.env.example` | Template for your private `.env` file: keys, database password, NCBI email | App |
| `tests/` | Automated tests for `src/` | Build helper |
| `docs/` | The contract: exact interfaces and database schema that the code must follow | Build helper |
| `research/` | Background notes on agents 5-19 and the model lab. Nothing here runs | Build helper |
| `.claude/` | Helper roles, skills and a safety hook used while building | Build helper |
| `CLAUDE.md` | Project rules, plan, agent roadmap and decisions. Read this for the full picture | Build helper |
| `.gitignore` | Files git must never track, such as secrets, data and model weights | Build helper |
| `README.md` | This page | Build helper |

These exist only on your machine and are not in git: `.env`, `.venv/` and `LOCAL_NOTES.md`.

## How to run the tests

Run these from the repo root. The project uses Python 3.14 in a virtual environment at `.venv` (`docs/CONTRACT.md` section 1). `pyproject.toml` allows Python 3.12 or newer. It also does not list pytest, so a new `.venv` needs pytest installed separately.

Run everything:

```
.venv/bin/python -m pytest
```

Run one folder:

```
.venv/bin/python -m pytest tests/llm
```

No database, network or API key is needed. `pyproject.toml` already tells pytest where the code and tests are. Tests that need the database are skipped by default.

To include the database tests, fill in `.env` from `.env.example`, start the database, and set `RUN_DB_TESTS=1`:

```
docker compose up -d
RUN_DB_TESTS=1 .venv/bin/python -m pytest
```
