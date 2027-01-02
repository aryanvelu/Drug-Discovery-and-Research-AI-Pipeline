"""Record real runs for the gallery the UI serves at `/gallery`.

Each entry this writes is a run that actually happened: a question posted to a deployment that has a
database, an embedder and keys, waited on until the agent finished, and stored with the run's own
response exactly as the API returned it. Nothing is composed here, nothing is summarised and nothing
is written by hand -- a run that fails is reported and left out, so the file can only ever hold runs
that really ran.

    BIOAGENTS_API_KEY=... python -m bioagents.bench.record_gallery \\
        --api-base https://bioagents-api.fly.dev --out web/gallery/runs.json

**It spends money**, once per question, on the deployment whose key it is given: these are live agent
runs. `--dry-run` prints the questions and the route each would take without running anything.

The agent for each question comes from the deployment's own router (`POST /v1/route`), which is the
path the question box takes, so the recording is of the product and not of a hand-picked agent. A
deployment that does not serve that endpoint falls back to the literature agent, which is where the
router itself falls back to.

The key is read from the environment and is sent in one header. It is never printed, never written
into the output file and never logged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

#: The questions recorded when none are given. Ten, each answerable from public data by one agent.
DEFAULT_QUESTIONS: tuple[str, ...] = (
    "What does the literature say about TREM2 variants and microglial function in Alzheimer's disease?",
    "What is known about APOE4 and amyloid clearance?",
    "What does the literature report about LRRK2 kinase activity in Parkinson's disease?",
    "What is known about C9orf72 repeat expansions in amyotrophic lateral sclerosis?",
    "What does the literature say about GBA1 mutations and Parkinson's disease risk?",
    "What is reported about tau propagation between neurons?",
    "What does the literature say about SNCA multiplication and synuclein pathology?",
    "What is known about progranulin deficiency in frontotemporal dementia?",
    "What does the literature report about huntingtin lowering as a therapeutic strategy?",
    "What is known about MAPT haplotypes and neurodegeneration?",
)

#: Where a question goes when the deployment does not route: the agent that answers from the index.
FLOOR_AGENT = "ask"
FLOOR_QUESTION_FIELD = "question"


def _client(base: str, key: str, timeout_s: float) -> httpx.Client:
    """One HTTP client for the whole recording, carrying the bearer key on every request."""
    return httpx.Client(
        base_url=base.rstrip("/"),
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        timeout=timeout_s,
    )


def route_for(client: httpx.Client, question: str) -> tuple[str, str]:
    """The agent that answers this question and the property to put it in, from the deployment.

    Falls back to the literature agent when the deployment serves no routing endpoint, which is the
    same direction the router itself falls back in: down, never up.
    """
    response = client.post("/v1/route", json={"question": question})
    if response.status_code in (404, 405):
        return FLOOR_AGENT, FLOOR_QUESTION_FIELD
    response.raise_for_status()
    result = response.json().get("result") or {}
    agent = result.get("agent")
    field = result.get("question_field")
    if not isinstance(agent, str) or not isinstance(field, str) or not field:
        return FLOOR_AGENT, FLOOR_QUESTION_FIELD
    return agent, field


def record_one(client: httpx.Client, question: str, agent: str, field: str) -> dict[str, Any]:
    """Run one question to completion and return the gallery entry for it.

    `wait=true`: the recorder is not a browser and has no progress stream to follow, so it holds the
    request open until the agent is done and stores the answer it is handed.
    """
    response = client.post(f"/v1/agents/{agent}/run", params={"wait": "true"}, json={field: question})
    response.raise_for_status()
    envelope = response.json()
    run_id = envelope.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise RuntimeError(f"the run of {agent!r} returned no run id, so there is nothing to record")
    return {
        "run_id": run_id,
        "agent": agent,
        "question": question,
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "envelope": envelope,
    }


def read_questions(path: Path | None) -> list[str]:
    """The questions to record: a JSON list of strings, or the built-in ten."""
    if path is None:
        return list(DEFAULT_QUESTIONS)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, list) or not all(isinstance(item, str) for item in loaded):
        raise SystemExit(f"{path} must hold a JSON list of question strings")
    return [item for item in loaded if item.strip()]


def merge(existing: dict[str, Any], entries: list[dict[str, Any]], base: str) -> dict[str, Any]:
    """The output file: the runs already recorded, plus the new ones, keyed by run id."""
    kept = [run for run in existing.get("runs", []) if isinstance(run, dict)]
    by_id = {run.get("run_id"): run for run in kept}
    for entry in entries:
        by_id[entry["run_id"]] = entry
    return {
        "recorded_by": "python -m bioagents.bench.record_gallery",
        "recorded_from": base.rstrip("/"),
        "runs": list(by_id.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record real agent runs for the UI's gallery.")
    parser.add_argument("--api-base", required=True, help="The agent API's base URL.")
    parser.add_argument("--out", type=Path, default=Path("web/gallery/runs.json"),
                        help="Where to write the recordings (default: web/gallery/runs.json).")
    parser.add_argument("--questions", type=Path, default=None,
                        help="A JSON list of questions to record (default: the built-in ten).")
    parser.add_argument("--limit", type=int, default=0, help="Record only the first N questions.")
    parser.add_argument("--timeout-s", type=float, default=900.0,
                        help="How long to wait for one run (default: 900).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print each question and the agent it would go to; run nothing.")
    args = parser.parse_args(argv)

    key = os.environ.get("BIOAGENTS_API_KEY", "").strip()
    if not key:
        print("BIOAGENTS_API_KEY is not set: there is no credential to record with.", file=sys.stderr)
        return 2

    questions = read_questions(args.questions)
    if args.limit > 0:
        questions = questions[: args.limit]

    existing: dict[str, Any] = {}
    if args.out.is_file():
        existing = json.loads(args.out.read_text(encoding="utf-8"))

    recorded: list[dict[str, Any]] = []
    failed = 0
    with _client(args.api_base, key, args.timeout_s) as client:
        for number, question in enumerate(questions, start=1):
            try:
                agent, field = route_for(client, question)
            except Exception as exc:  # noqa: BLE001 - one question's failure is not the run's
                print(f"[{number}/{len(questions)}] routing failed ({type(exc).__name__}): {question}")
                failed += 1
                continue
            if args.dry_run:
                print(f"[{number}/{len(questions)}] would run {agent}: {question}")
                continue
            print(f"[{number}/{len(questions)}] running {agent}: {question}")
            try:
                recorded.append(record_one(client, question, agent, field))
            except Exception as exc:  # noqa: BLE001
                print(f"    failed ({type(exc).__name__}); not recorded")
                failed += 1

    if args.dry_run:
        return 0
    if recorded:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(merge(existing, recorded, args.api_base), indent=2) + "\n",
                            encoding="utf-8")
    print(f"recorded {len(recorded)} run(s) into {args.out}; {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":  # pragma: no cover - a command, exercised by running it
    raise SystemExit(main())
