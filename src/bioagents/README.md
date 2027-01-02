# src/bioagents

The application code. Run it with `python -m bioagents <command>` (see the top-level README).

**Shared core** (used by every agent)

| Package | What it does |
|---|---|
| `agent/` | The agent loop: step limit, timeout on every API call, retries with exponential backoff |
| `llm/` | Claude client, retry wrapper, and a fake model for tests |
| `tools/` | Tool registry; validates every argument the model passes before a tool runs |
| `retrieval/` | Local embeddings, vector and keyword search, and the citation guard |
| `steplog/` | Logs every step (tool, inputs, duration, output) and hides secrets in the log |
| `dossier/` | The append-only gene dossier and per-gene evidence graph |
| `db/` | Postgres connection and SQL migrations |
| `sources/` | The Postgres cache of external source responses, and per-gene prefetch |
| `router/` | Which kind of work a question needs, and which specialists a report needs |
| `config.py`, `cli.py` | Settings from `.env`; the command-line interface |

**Agents** (`agents/` holds each agent's loop; the data layer it calls is its own package)

| Agent | Loop in `agents/` | Data layer |
|---|---|---|
| 1-4 Literature, Q&A, citations, dossier curator | `ingestion.py`, `literature_qa.py`, `citation.py`, `curator.py`, `pipeline.py` | `literature/`, `ingest/` |
| 5 Genomic analysis | `genomic_analyst.py` | `genomics/` |
| 6 Structure claim validation | `structure_validator.py` | `structure/` |
| 7 Variant interpretation | `variant_interpreter.py` | `variants/` |
| 8 Transcripts | `transcript_analyst.py` | `transcripts/` |
| 9 Single-cell | `singlecell_analyst.py` | `singlecell/` |
| 10 Docking | `docking_agent.py` | `docking/` |
| 11 Compound / medchem | `medchem.py` | `compounds/` |
| 12 Target prioritisation | `target_prioritiser.py` | `targets/` |
| 13 Pathways / network | `pathway_analyst.py` | `pathways/` |
| 14 Clinical trials | `trials_analyst.py` | `trials/` |
| 17 Experiment designer | `experiment_designer.py` | `design/` |
| 18 Hypothesis critic | `hypothesis_critic.py` | `critic/` |
| 19 Report writer / orchestrator | `orchestrator.py` | `orchestrator/` |

`agents/claims.py` holds the claim and finding models every agent shares. `agents/pipeline.py` chains agents 1-4 into one `ask` run, and `agents/gene_profile.py` chains agents 7, 8 and 9 for one gene in code.
