"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { runEventsPath } from "@/lib/client-api";
import { isRecord } from "@/lib/types";

/**
 * What a run is doing right now, read from the run's own step log.
 *
 * **There is still no progress bar, and that is still the point.** Nothing knows how many steps a
 * run will take, so a bar that fills on a timer would say "60% done" about something nobody has
 * measured. What is shown instead is all true and all recorded: the steps the agent has actually
 * logged, newest first, each with the tool or model call it was and how long it took, plus the
 * seconds elapsed and which agent is running.
 *
 * Where the steps come from: `GET /api/runs/{id}/events`, which passes through the agent API's own
 * event stream over `run_steps` — the log every agent writes as it works (project rule 6). No second
 * account of the run is constructed here; this component renders what the run recorded.
 *
 * Reconnection is the browser's job and is expected, not exceptional. A platform function cannot
 * hold one response for a four-minute run, so the server closes each stream before it is cut and an
 * `EventSource` reopens it, resending `Last-Event-ID` so only unseen steps arrive. The run is
 * unaffected either way: it lives on the agent API, keyed by its run id.
 */

/** One step as the stream reports it. */
export interface RunStep {
  stepIndex: number;
  kind: string;
  name: string;
  durationMs: number;
  failed: boolean;
}

/** What the stream has said so far about a run. */
export interface RunFeed {
  steps: RunStep[];
  /** The run's final status once a `done` event has arrived, otherwise an empty string. */
  finished: string;
  /** A terminal problem the stream reported, e.g. the run store could not be read. */
  problem: string;
  /** How many times this feed has had to reopen the connection. */
  reconnects: number;
}

const EMPTY_FEED: RunFeed = { steps: [], finished: "", problem: "", reconnects: 0 };

function readStep(payload: unknown): RunStep | undefined {
  if (!isRecord(payload) || typeof payload["step_index"] !== "number") return undefined;
  return {
    stepIndex: payload["step_index"],
    kind: typeof payload["kind"] === "string" ? payload["kind"] : "",
    name: typeof payload["name"] === "string" ? payload["name"] : "",
    durationMs: typeof payload["duration_ms"] === "number" ? payload["duration_ms"] : 0,
    failed: payload["failed"] === true,
  };
}

function readText(payload: unknown, key: string): string {
  return isRecord(payload) && typeof payload[key] === "string" ? (payload[key] as string) : "";
}

/**
 * Follow one run's progress. Returns what the stream has said so far.
 *
 * `runId` empty means there is nothing to follow (the demo, or a submission that named no id), and
 * the hook does nothing at all rather than opening a connection to a path it knows is not a run.
 */
export function useRunFeed(runId: string): RunFeed {
  const [feed, setFeed] = useState<RunFeed>(EMPTY_FEED);
  const seen = useRef<Set<number>>(new Set());

  useEffect(() => {
    seen.current = new Set();
    setFeed(EMPTY_FEED);
    if (runId.length === 0 || typeof EventSource === "undefined") return;

    const source = new EventSource(runEventsPath(runId));

    source.addEventListener("step", (event) => {
      let payload: unknown;
      try {
        payload = JSON.parse((event as MessageEvent<string>).data);
      } catch {
        return;
      }
      const step = readStep(payload);
      // A reconnection can replay a step the page already has (the server resumes from the last id
      // it sent, and that id only moves once a frame has left). De-duplicating by index keeps the
      // list honest without the server having to guarantee exactly-once delivery.
      if (!step || seen.current.has(step.stepIndex)) return;
      seen.current.add(step.stepIndex);
      setFeed((current) => ({
        ...current,
        steps: [...current.steps, step].sort((left, right) => left.stepIndex - right.stepIndex),
      }));
    });

    source.addEventListener("done", (event) => {
      let status = "";
      try {
        status = readText(JSON.parse((event as MessageEvent<string>).data), "status");
      } catch {
        status = "";
      }
      setFeed((current) => ({ ...current, finished: status.length > 0 ? status : "finished" }));
      source.close();
    });

    source.addEventListener("stream_error", (event) => {
      let detail = "";
      try {
        detail = readText(JSON.parse((event as MessageEvent<string>).data), "detail");
      } catch {
        detail = "";
      }
      setFeed((current) => ({
        ...current,
        problem:
          detail.length > 0 ? detail : "the progress of this run could not be read",
      }));
      source.close();
    });

    // A closed stream is the normal end of a connection, not of a run: the server ends one before a
    // platform can cut it, and the browser reopens it by itself. Counted so the page can say so.
    source.onerror = () => {
      setFeed((current) =>
        current.finished.length > 0 || current.problem.length > 0
          ? current
          : { ...current, reconnects: current.reconnects + 1 },
      );
    };

    return () => source.close();
  }, [runId]);

  return feed;
}

function clockText(elapsed: number): string {
  const minutes = Math.floor(elapsed / 60);
  const seconds = elapsed % 60;
  return minutes > 0 ? `${minutes} min ${seconds} s` : `${seconds} s`;
}

/** The plain-language line under the heading: what is happening, said from what is known. */
function statusLine(feed: RunFeed, runId: string): string {
  if (feed.problem.length > 0) {
    return `Progress cannot be followed: ${feed.problem}. The run itself may still be going — open its permalink to check.`;
  }
  if (runId.length === 0) {
    return "Request sent. Waiting for the agent API to accept it and report a run id.";
  }
  if (feed.steps.length === 0) {
    return "Accepted. The run has started and has not recorded a step yet.";
  }
  const latest = feed.steps[feed.steps.length - 1];
  return `Step ${latest!.stepIndex + 1}: ${latest!.kind} ${latest!.name}.`;
}

/**
 * The feed is a prop rather than this component's own hook call: the page it sits on is the thing
 * that has to act when a run finishes (fetch the report and show it), so the state machine owns the
 * subscription and this renders it.
 */
export function RunProgress({
  agent,
  startedAt,
  runId = "",
  feed = EMPTY_FEED,
  onCancel,
}: {
  agent: string;
  startedAt: number;
  /** The submitted run's id. Empty until the submission has answered with one. */
  runId?: string;
  feed?: RunFeed;
  onCancel: () => void;
}) {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const tick = () => setElapsed(Math.floor((Date.now() - startedAt) / 1000));
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [startedAt]);

  const clock = clockText(elapsed);

  return (
    <section aria-labelledby="progress-heading" className="card p-5 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex items-center gap-2.5">
            <span
              aria-hidden="true"
              className="inline-block size-2.5 shrink-0 animate-pulse rounded-full bg-brand-600"
            />
            <h2 id="progress-heading" className="m-0 text-base font-semibold text-ink">
              Running <span className="font-mono text-brand-700">{agent}</span> — no result yet
            </h2>
          </div>
          {/* role="status" announces changes politely; the clock itself is not announced every second. */}
          <p className="m-0 mt-2.5 max-w-xl text-sm text-muted" role="status">
            {statusLine(feed, runId)}
          </p>
          {runId.length > 0 ? (
            // A link, not plain text: the run outlives this page, so its id is the only way back to
            // an answer that is still being paid for. Opened in a new tab so following it does not
            // itself stop the watching.
            <p className="m-0 mt-1.5 text-xs break-all text-faint">
              <Link
                href={`/runs/${encodeURIComponent(runId)}`}
                target="_blank"
                rel="noopener"
                className="font-mono underline underline-offset-2"
              >
                {runId}
              </Link>
            </p>
          ) : null}
        </div>

        <p
          className="m-0 shrink-0 text-3xl font-semibold tabular-nums text-ink"
          aria-hidden="true"
        >
          {clock}
        </p>
      </div>

      <p className="visually-hidden">Elapsed time: {clock}.</p>

      {feed.steps.length > 0 ? (
        <ol
          aria-label="Steps this run has recorded"
          className="m-0 mt-5 grid list-none gap-px overflow-hidden rounded-lg border border-[color:var(--color-line)] bg-[color:var(--color-line)] p-0"
        >
          {[...feed.steps].reverse().map((step) => (
            <li
              key={step.stepIndex}
              className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 bg-surface px-3.5 py-2"
            >
              <span className="min-w-0 text-sm text-ink">
                <span className="eyebrow mr-2 text-muted">{step.kind}</span>
                <span className="font-mono break-all">{step.name}</span>
                {step.failed ? (
                  <span className="ml-2 text-xs font-medium text-[color:var(--color-warn-ink,#9a3412)]">
                    failed
                  </span>
                ) : null}
              </span>
              <span className="shrink-0 text-xs tabular-nums text-muted">
                {(step.durationMs / 1000).toFixed(1)} s
              </span>
            </li>
          ))}
        </ol>
      ) : null}

      <div className="mt-5 flex flex-wrap items-center gap-4 border-t border-[color:var(--color-line)] pt-4">
        {/* Nothing to stop until the submission has come back: clicking in that window would drop a
            run that may have been accepted a moment later, leaving its id only in the server log. */}
        <button
          type="button"
          onClick={onCancel}
          disabled={runId.length === 0}
          className="btn btn-secondary"
        >
          Stop watching
        </button>
        <span className="max-w-xl text-xs text-muted">
          Runs normally take between 30 seconds and 4 minutes. The run is on the server, not in this
          tab: closing this page stops the progress feed and nothing else, and its permalink above has
          the answer once it is done.
        </span>
      </div>
    </section>
  );
}
