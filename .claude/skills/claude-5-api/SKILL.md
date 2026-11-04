---
name: claude-5-api
description: The Claude 5.x calling rules this project must respect, and which model to route a step to. Use before writing or changing any code that calls the Anthropic API, builds a tool loop, picks a model id, or handles a refusal or a stop reason.
---

# Calling Claude 5.x in this project

Check these before writing the call, not after a test fails. Several are silent: the API accepts the wrong thing and the behaviour degrades.

## Parameters that are gone

Claude 5.x does **not** take `temperature`, `top_p` or `top_k`. Do not pass them and do not add a "sampling" setting to `Settings`.

Thinking is on and adaptive. Never set `budget_tokens`; never turn thinking off to save money. The model decides.

## Things that look harmless and are not

- **No assistant prefill.** Do not seed the start of the reply to force a format. Ask for the format, or use a tool with a schema.
- **No forced `tool_choice`.** Use `auto` with `strict: true`. Forcing a tool makes the model call it even when the honest answer is "nothing here", which is exactly the failure this project's rule 5 exists to prevent.
- **Append the full assistant content back unchanged** in a tool loop, every block, in order. Dropping or reordering blocks (including thinking blocks) corrupts the next turn.
- **Handle `stop_reason == "refusal"`.** It is a normal outcome, not an exception. Surface it to the caller; never retry it as if it were a network error and never present the empty result as "no evidence found".

## Model routing

Set per agent in config, never hardcoded in logic:

| Step | Model | Cost per M tokens |
|---|---|---|
| Loops, bulk steps, extraction | `claude-haiku-5-5` | $0.10 / $0.50 |
| Hard reasoning: statistics method choice, conflicting evidence, the critic | `claude-opus-5-5` | $4 / $20 |
| `claude-fable-5-1` | only if the owner asks | $10 / $50 |

## Reliability (rule 3)

Every call needs a timeout, retries with exponential backoff, and the loop needs a maximum step count. `llm/retry.py` already implements this — use it rather than writing a new retry.

## When unsure

Model ids and SDK surfaces change. If a detail is not written here or in `docs/CONTRACT.md`, say so and check the current docs (rule 10). Do not answer from memory about pricing, parameter names or model availability.
