"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ACCEPTED_STATUS,
  fetchRun,
  readRoute,
  routeQuestion,
  runAgent,
  submittedRunId,
  type Route,
} from "@/lib/client-api";
import type { ApiEnvelope, UiError } from "@/lib/types";
import { ErrorPanel } from "./ErrorPanel";
import { ResultView } from "./ResultView";
import { RunProgress, useRunFeed } from "./RunProgress";

/**
 * The front door: one box, one question, one answer.
 *
 * What happens when the button is pressed, in order:
 *
 *  1. `POST /api/ask` asks the agent API which agent answers this question. The person is not asked
 *     to choose one and is not shown a catalogue; they are told afterwards which agent answered and
 *     why, because an answer whose source nobody can name is not worth more than a guess.
 *  2. If that agent takes a bare question, its run is submitted — the same `POST /api/agents/{agent}/run`
 *     the agent rail uses, through the same helpers.
 *  3. The run's progress is followed on its event stream, and the finished result is read back from
 *     its own permalink and rendered by `ResultView`: the written answer, its figures, its citations
 *     and the claims the pipeline dropped.
 *
 * Two agents of the fleet need a gene symbol as well as a question. For those the route is shown
 * with what it is missing and a link to that agent's own form — this component never invents an
 * input for an agent, and a gene it guessed would be the worst thing on the page.
 */

type Phase =
  | { state: "idle" }
  | { state: "routing" }
  | { state: "needs-more"; route: Route }
  | { state: "running"; route: Route; startedAt: number; runId: string }
  | { state: "done"; route: Route; envelope: ApiEnvelope }
  | { state: "failed"; route: Route | null; error: UiError };

/** How a question is phrased for each of the example chips. Not sent until one is clicked. */
const EXAMPLE_QUESTIONS: readonly string[] = [
  "What does the literature say about TREM2 variants in Alzheimer's disease?",
  "What is the clinical-trial landscape for alpha-synuclein in Parkinson's disease?",
  "Which targets have the strongest evidence for amyotrophic lateral sclerosis?",
];

export function AskBox() {
  const [question, setQuestion] = useState("");
  const [phase, setPhase] = useState<Phase>({ state: "idle" });
  const abortRef = useRef<AbortController | null>(null);

  const runningRunId = phase.state === "running" ? phase.runId : "";
  const feed = useRunFeed(runningRunId);

  /** When the stream says the run has finished, read the record and show it. */
  useEffect(() => {
    if (runningRunId.length === 0 || feed.finished.length === 0) return;
    const controller = new AbortController();
    void (async () => {
      const result = await fetchRun(runningRunId, controller.signal);
      if (controller.signal.aborted) return;
      setPhase((current) => {
        if (current.state !== "running" || current.runId !== runningRunId) return current;
        return result.ok
          ? { state: "done", route: current.route, envelope: result.envelope }
          : { state: "failed", route: current.route, error: result.error };
      });
    })();
    return () => controller.abort();
  }, [runningRunId, feed.finished]);

  async function ask(event: React.FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const asked = question.trim();
    if (asked.length === 0 || phase.state === "routing" || phase.state === "running") return;

    const controller = new AbortController();
    abortRef.current = controller;
    setPhase({ state: "routing" });

    const routed = await routeQuestion(asked, controller.signal);
    if (controller.signal.aborted) return;
    if (!routed.ok) {
      abortRef.current = null;
      setPhase({ state: "failed", route: null, error: routed.error });
      return;
    }
    const route = readRoute(routed.envelope.result);
    if (!route) {
      abortRef.current = null;
      setPhase({
        state: "failed",
        route: null,
        error: { message: "The routing call answered with no agent to run.", status: 502 },
      });
      return;
    }
    if (route.questionField.length === 0) {
      abortRef.current = null;
      setPhase({ state: "needs-more", route });
      return;
    }

    const submitted = await runAgent(route.agent, { [route.questionField]: asked }, controller.signal);
    abortRef.current = null;
    if (controller.signal.aborted) return;
    if (!submitted.ok) {
      setPhase({ state: "failed", route, error: submitted.error });
      return;
    }
    const runId = submittedRunId(submitted.envelope);
    if (submitted.envelope.status === ACCEPTED_STATUS && runId.length > 0) {
      setPhase({ state: "running", route, startedAt: Date.now(), runId });
    } else {
      setPhase({ state: "done", route, envelope: submitted.envelope });
    }
  }

  function cancel(): void {
    abortRef.current?.abort();
    abortRef.current = null;
    setPhase({ state: "idle" });
  }

  const busy = phase.state === "routing" || phase.state === "running";
  const route = phase.state === "idle" || phase.state === "routing" ? null : phase.route;

  return (
    <div className="flex flex-col gap-8">
      <form onSubmit={ask} className="card p-5 sm:p-6">
        <label htmlFor="question" className="block text-lg font-semibold text-ink">
          Ask a research question
        </label>
        <p className="m-0 mt-1 max-w-2xl text-sm text-muted">
          Type it as you would ask a colleague. The answer comes back with the sources it cites, the
          evidence tier of every fact, and the claims that failed verification.
        </p>
        <textarea
          id="question"
          name="question"
          rows={3}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          disabled={busy}
          placeholder="What does the literature say about TREM2 variants in Alzheimer's disease?"
          className="field mt-4 min-h-[5.5rem] text-base"
        />
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button type="submit" className="btn btn-primary" disabled={busy || question.trim().length === 0}>
            {phase.state === "routing" ? "Finding the right agent…" : "Answer this"}
          </button>
          {busy ? (
            <button type="button" className="btn btn-ghost" onClick={cancel}>
              Stop
            </button>
          ) : null}
          <span className="text-[0.8125rem] text-muted">
            A run takes a few minutes and spends this deployment&apos;s model budget.
          </span>
        </div>

        {phase.state === "idle" ? (
          <div className="mt-5 border-t border-line pt-4">
            <p className="eyebrow m-0">Or start from one of these</p>
            <ul className="m-0 mt-2 flex list-none flex-col gap-2 p-0">
              {EXAMPLE_QUESTIONS.map((example) => (
                <li key={example}>
                  <button
                    type="button"
                    onClick={() => setQuestion(example)}
                    className="link text-left text-sm"
                  >
                    {example}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </form>

      {route ? <RouteNote route={route} /> : null}

      {phase.state === "needs-more" ? (
        <section aria-labelledby="needs-more-heading" className="card-flush p-5">
          <h2 id="needs-more-heading" className="m-0 text-base font-semibold text-ink">
            That agent needs one more thing
          </h2>
          <p className="m-0 mt-2 max-w-prose text-sm text-muted">
            The {phase.route.agent} agent asks for {phase.route.requiredInputs.join(" and ")} before it
            can run. Open its own form and fill in the rest — nothing here will guess a value for it.
          </p>
          <p className="m-0 mt-4">
            <Link
              href={`/advanced?agent=${encodeURIComponent(phase.route.agent)}`}
              className="btn btn-secondary no-underline"
            >
              Open the {phase.route.agent} form
            </Link>
          </p>
        </section>
      ) : null}

      {phase.state === "running" ? (
        <RunProgress
          agent={phase.route.agent}
          startedAt={phase.startedAt}
          runId={phase.runId}
          feed={feed}
          onCancel={cancel}
        />
      ) : null}

      {phase.state === "failed" ? <ErrorPanel error={phase.error} title="That question could not be answered" /> : null}

      {phase.state === "done" ? <ResultView agent={phase.route.agent} envelope={phase.envelope} /> : null}
    </div>
  );
}

/** Which agent is answering, and the reason the router gave. Shown after the routing, never before. */
function RouteNote({ route }: { route: Route }) {
  return (
    <section aria-labelledby="route-heading" className="card-flush p-4">
      <p id="route-heading" className="eyebrow m-0">
        Routed to the {route.agent} agent
      </p>
      <p className="m-0 mt-1.5 max-w-prose text-sm text-ink">{route.reason}</p>
      <p className="m-0 mt-2 text-[0.8125rem] text-muted">
        <Link href="/advanced" className="link">
          Pick an agent yourself
        </Link>{" "}
        if this is not the one you wanted.
      </p>
    </section>
  );
}
