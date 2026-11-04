---
name: build-an-agent
description: The end-to-end method for building one AI agent in this project — writing its spec, splitting it, handing it to builder/test-writer/debugger/code-reviewer subagents, iterating on review findings, and proving it works on real data. Use when starting a new agent, resuming a half-built one, or deciding whether an agent is actually finished.
---

# Building an agent, end to end

One agent is not one task. It is a spec, two or three builds, an adversarial test pass, a review round or two, and a live run. Skipping a stage does not save time; it moves the failure later, where it is more expensive and harder to see.

Related: `run-a-wave` is the mechanics of spawning and merging. `write-a-tool` is how each tool must behave. `evidence-and-citations` is what the agent is allowed to claim. This skill is the arc over all three.

## 1. Spec it in the contract before any code

Write the agent into `docs/CONTRACT.md` first: file paths, the exact model signatures, the tools it exposes, and — most importantly — **the rules that must hold in code rather than in the prompt**. A rule that lives only in a system prompt is a suggestion. A rule in code is a guarantee.

A good agent spec answers:

- What it refuses to do, and what it returns when it refuses.
- Which decisions are made by code and which by the model. Verdicts, thresholds and validation are always code.
- What evidence tier its outputs carry.
- What it does when a source returns nothing — which is never the same as "the answer is no".

## 2. Split it so nothing is blocked on nothing

Split at the dependency line, not by size. In this project agents 5 and 6 were each split so the half needing no new library shipped immediately and the half needing approval waited. The first half then earned its tests while the approval was pending.

If a piece is blocked, build **everything that isn't** and say precisely what is left. Never report the agent as done with a quiet hole in it.

## 3. Brief the builder like it knows nothing

A `builder` subagent sees only the prompt. Give it:

- the contract section numbers to read, in full
- the already-built files to read first and match in style
- the exact dependencies it may use, and the ones it may not
- every non-negotiable guard, restated in the prompt — not referenced
- the reminder that it writes only under `src/` and commits on its own branch

Anything you leave to inference will be inferred wrong a fraction of the time, and that fraction is where the bugs live.

## 4. Test with a different subagent, adversarially

The `test-writer` must not be the builder, or the tests encode the same misunderstanding as the code. Tell it to **attack the guarantees**, not confirm the happy path. For each rule in the spec, ask for the test that would catch its absence:

- the refusal that must happen, and must stay visible even when output is truncated
- the forced-inconclusive / forced-drop paths
- bad arguments rejected *before* the body runs
- the empty-result case distinguished from the negative-result case
- values that are large, duplicated, contradictory, or just outside a bound

Tell it that if a test reveals a real bug it must leave the test failing and report it, never edit the code to match.

## 5. Read the review findings as a category, not a list

Every review round in this project found at least one real defect, and they clustered:

- a finding attached to the wrong entity (filed under a gene its evidence never mentioned)
- a claim licensed by evidence that did not support it (a journal name asserting a result)
- a unit confusion (samples treated as people)
- a log or write silently dropped (steps logged against a run id that did not exist)
- output that overflowed and truncated away its own refusal

When reviewing a new agent, check those five categories explicitly. They recur because they are all the same mistake: something being accepted without the code checking that it means what it appears to mean.

## 6. Verify, do not relay

A subagent's report is model output. Before repeating a number to the owner, run it:

```
.venv/bin/python -m pytest -q >/dev/null 2>&1; echo $?
```

`pytest | tail` returns tail's exit code and makes a red suite look green. If a subagent says a data source or capability is unavailable, **check it yourself before accepting it** — one piece here was built around PAE being unobtainable when it was a free download behind a user-agent header, and that wrong belief reached the owner because it was relayed instead of tested.

## 7. Prove it on real data

Mocked tests prove the code does what the tests say. They prove nothing about whether the agent is useful. Before calling an agent finished, run it against the real sources on a real question — for this project, the starter genes — and read the output yourself. Check that citations resolve, quotes are verbatim in the source, identifiers survived the round trip, and refusals happen where they should.

## 8. Finishing

An agent is done when: the full suite is green by exit code, a reviewer has seen the diff, every function has a plain-language explanation and a "what could break" note, it has run on real data, and the contract matches what was actually built. Then commit, push, and tell the owner what is working, what is not, and what you decided on their behalf.
