---
name: finish-piece
description: Use after finishing an approved piece of the biotech agents project. Runs tests, gets a code review, explains every function, and commits only after the user has seen the diff.
---

# Finish a piece

Run these steps in order. In autonomous mode the next wave may start once this one is green; otherwise do not start the next piece until the user approves.

1. **Tests.** Use the `test-writer` subagent for mocked-LLM pytest tests if they do not exist yet. Run `pytest`. If anything fails, use the `debugger` subagent and fix before continuing. Report the real pass/fail output.
2. **Review.** Use the `code-reviewer` subagent on the diff. Show the user its findings. Fix only what the user approves.
3. **Explain.** For every function added or changed, give a plain-language explanation: what it does, what goes in, what comes out. Then list what could break (bad input, network failure, API changes, empty results, concurrency).
4. **Commit.** Commit the task with a clear message that says what changed and why. Do not commit `.env` or any secret.
5. **Show the diff.** In autonomous mode, push once the wave is green and summarise the diff for the user, who reviews it on GitHub and can revert any wave. Otherwise show `git diff HEAD~1` (or `git show`) and wait for explicit approval. If the user rejects a change, revert only with their go-ahead (rule 9).
