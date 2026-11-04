---
name: write-a-tool
description: How to add a model-callable tool in this project — argument validation, provenance, step logging, and keeping the output inside the budget so a refusal is never truncated away. Use when adding or changing anything registered in the tool registry.
---

# Adding a model-callable tool

## 1. Validate every argument before running (rule 4)

Types, ranges, allowed values, declared in the tool's schema and enforced in code. `extra="forbid"` on the input model. Reject contradictory combinations with a validator rather than letting the tool half-run.

**The model never supplies a URL, a file path, a formula or code.** It supplies identifiers and enumerated choices; the tool builds the URL or resolves the path itself, server-side. A tool that opens a model-supplied path is a bug, not a convenience.

## 2. Fail closed

When something needed is missing — a mapping, a confidence number, a confirmed proposal — the tool refuses or returns the inconclusive outcome. It never guesses and never proceeds on a default that happens to look reasonable. An empty external result means "not found in this source", never "absent in reality".

## 3. Provenance on every result

Source, tool version, parameters, timestamp, and the evidence tier. For anything computed here, the tier is `computational_prediction` — see the `evidence-and-citations` skill.

## 4. Log every step (rule 6)

Tool, inputs, duration, result, through `steplog`. Secrets are redacted by the logger; never bypass it. Log against a real run id — a step logged against a run that does not exist is silently dropped, which has already happened once.

## 5. Keep the output inside the budget

This caused a real failure: one result quoted fifty long values, overflowed, and the JSON was cut off **before** the field saying the request had been refused. The model saw a truncated blob with no status and no reason.

Three rules, all of them load-bearing:

- **`status` / `verdict` and the reasons serialise first**, before any long body. If the output is cut, the refusal survives.
- **Cap every echoed value**: clip long strings by words and characters, and when listing values from the data, name the first few and **count the rest** rather than printing all of them.
- **Fit the budget after counting notes and provenance**, not before, so trimming can never push provenance or a refusal off the end.

## 6. Test it with a fake model

Mocked LLM, never the real API. Tests live under `tests/` and are written by a different subagent than the one that wrote the code, so they are not shaped to fit it.

## Checking a test run

`pytest | tail` returns **tail's** exit code, so a failing suite looks green. This has caused two bad commits. Run it as:

```
.venv/bin/python -m pytest -q >/dev/null 2>&1; echo $?
```

and report that number.
