# .claude/skills

Short playbooks Claude loads when the matching situation comes up. They hold the rules and traps this project has already paid for, so they are not re-derived or forgotten. They are build-time helpers; the app never reads them.

Each folder holds one `SKILL.md` whose `description` decides when it is used. They can also be invoked by name, for example `/write-a-tool`.

- `propose-design/`: list design options with tradeoffs and wait for approval, before writing code for a new piece.
- `build-an-agent/`: the whole arc of building one agent — spec, split, brief the builder, adversarial tests, review rounds, live run. Start here for a new agent.
- `run-a-wave/`: how the coordinator spawns builders, merges, tests, reviews and pushes — and what must stop and ask the owner.
- `write-a-tool/`: argument validation, provenance, step logging, and keeping tool output inside the budget so a refusal is never truncated away.
- `evidence-and-citations/`: evidence tiers, the citation guard, quote limits, and what a claim or finding is allowed to assert.
- `bio-identifiers/`: gene symbol renames, versioned Ensembl ids, isoform-dependent residue numbering, and donors versus samples.
- `claude-5-api/`: the Claude 5.x calling rules and which model to route a step to.
- `finish-piece/`: run tests, get a review, explain every function, commit only after the diff has been seen.
