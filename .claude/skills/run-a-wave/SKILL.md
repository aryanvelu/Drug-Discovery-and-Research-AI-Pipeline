---
name: run-a-wave
description: How the coordinator runs an autonomous wave in this project — spawning builders in worktrees, merging, testing, reviewing, pushing, and what must stop and ask the owner. Use when starting a batch of pieces, merging a subagent's branch, or deciding whether something needs the owner's approval.
---

# Running a wave

The main session is the coordinator. Subagents cannot ask the owner questions and cannot spawn other subagents; they report back and the coordinator relays.

## The loop

1. **Commit first.** Worktrees start from the current local commit (`worktree.baseRef: "head"`), so uncommitted work is invisible to them.
2. **Builders in parallel**, one piece each, in their own worktree, writing only under `src/`. Each commits on its own branch.
3. **Coordinator merges** the branches into `main`.
4. **Test-writers** write mocked-LLM tests, separately from the builder so tests are not shaped to fit the code.
5. **Failures go to `debugger`** — it diagnoses and explains the smallest fix *before* editing.
6. **`code-reviewer`** reads the wave's diff, read-only.
7. **Full suite green, then commit and push.**

## Briefing a builder

Give it the contract section numbers to read, the already-built files to match the style of, the dependencies it may use, and the non-negotiable guards restated in full. A builder that has to infer a rule will miss it.

## Stop and ask the owner when

- a change would break `docs/CONTRACT.md`
- a new dependency, framework or data source is needed
- any cloud spend is involved
- a project rule cannot be met
- a destructive action is needed

Everything else proceeds without per-piece approval. Design decisions are written into `CONTRACT.md` once and reviewed there.

## Commits

Author is `aryanvelu` alone. **Never** add `Co-Authored-By`, "Generated with Claude", or any AI attribution to a commit message or pull request, in any session or subagent. Run `git status` before every commit and check no secret or large file is staged. Never force-push. Never commit `.env`, keys, data or model weights.

## Reporting honestly

- `pytest | tail` returns tail's exit code — a failing suite looks green. Run `pytest -q >/dev/null 2>&1; echo $?` and report that number. This has already caused two commits with failing tests.
- A subagent's report is model output, not ground truth. Verify the test count and the exit code yourself before relaying it.
- If a step was skipped or a piece was left out, say so plainly rather than describing the wave as complete.
- Never print or echo a secret's value, not even its length or prefix. Report only that it is present or absent.

## Expected noise

DB tests skip inside a worktree — `RUN_DB_TESTS=1` is set only in the main checkout, and `.env` is never copied into a worktree. That is correct, not a failure.
