# tests

Automated tests for `src/bioagents`. They use a fake model client, so they never call a real model. Run them from the repo root with `.venv/bin/python -m pytest`.

- `__init__.py`: lets tests import helpers from each other.
- `agent/`: tests for the agent loop.
- `config/`: tests for building the database address from settings.
- `db/`: tests for the connection and migrations. Some need the real database.
- `literature/`: tests for the PubMed and PMC fetcher, using saved sample files in `fixtures/`.
- `llm/`: tests for the model clients and retries.
- `retrieval/`: tests for embeddings, search and the citation guard. Some need the real database.
- `steplog/`: tests for step logging and secret hiding.
- `tools/`: tests for the tool registry and argument checks.
