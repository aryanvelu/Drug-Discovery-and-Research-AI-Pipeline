# src/bioagents

The application code. No agent is usable yet.

- `__init__.py`: marks this folder as the `bioagents` package.
- `config.py`: loads settings such as model names and database details.
- `agent/`: the agent loop, with step limits, timeouts and retries.
- `agents/`: the agents themselves. So far it holds only their shared data models, in `claims.py`.
- `db/`: database connection, migration runner and the SQL files in `migrations/`.
- `literature/`: fetches and parses papers from PubMed and PMC.
- `llm/`: the client for calling a language model, plus a fake one for tests.
- `retrieval/`: embeddings, vector search and the citation guard.
- `steplog/`: records every step an agent takes and hides secrets in those records.
- `tools/`: registers tools and checks their arguments before they run.
