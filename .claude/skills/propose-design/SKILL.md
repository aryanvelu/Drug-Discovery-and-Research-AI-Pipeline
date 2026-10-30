---
name: propose-design
description: Use before writing any code for a new piece of the biotech agents project. Lists design options with tradeoffs and waits for the user's approval. Triggers on "build X", "add X", "next piece".
---

# Propose a design before building

Rule 1 of this project: build one small piece at a time, and never write code before the user approves the design.

1. **State the piece** in one sentence: what it does and what it deliberately does not do.
2. **List the design choices.** For each real decision (libraries, schema, function boundaries, error handling, how it will be tested), give 2-3 options with tradeoffs. Mark your recommendation and say why. Skip decisions that have an obvious conventional answer; mention them in one line.
3. **Check the facts.** If a decision depends on a library's current API or a model name, look it up in the docs instead of relying on memory, and say what you checked (rule 10).
4. **Check the rules.** Say how the piece will meet rules 3-8 in CLAUDE.md (step cap, timeouts and backoff, argument validation, citations, logging, mocked-LLM tests, secrets).
5. **List what you need from the user** (data sources, examples, credentials to put in `.env`). Do not guess.
6. **Stop or record.** In autonomous mode (the rule 1 amendment in CLAUDE.md), write the chosen design and its tradeoff into `docs/CONTRACT.md` and continue, unless a stop condition applies (new dependency, framework, data source or cloud spend; a rule cannot be met; a destructive action). If one applies, stop: do not create files, install packages, or write code, and wait for approval.
