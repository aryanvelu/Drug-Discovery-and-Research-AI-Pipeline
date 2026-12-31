"use client";

import { useEffect, useState } from "react";

/**
 * Honest progress for a run that takes 30 s to 4 minutes.
 *
 * **There is still no progress bar, and that is the point.** The API gives no completion fraction,
 * so a bar that fills on a timer is a lie — it would say "60% done" about something nobody has
 * measured. What is shown instead is all true: the seconds elapsed, which agent is running, and
 * what the UI is waiting for. The expected range is named so a 90-second wait reads as normal
 * rather than as a hang, and nothing resembling a result appears until one exists.
 *
 * The one moving part is a dot that pulses, which claims nothing about progress — only that this
 * page is still alive. `globals.css` already neutralises animation under
 * `prefers-reduced-motion: reduce`, so it stops for anyone who asked for that, and the dot still
 * reads as a dot.
 */

const PHASES: readonly { until: number; text: string }[] = [
  { until: 10, text: "Request sent. Waiting for the agent API to accept it." },
  { until: 35, text: "The agent is running: retrieving sources and calling its tools." },
  { until: 120, text: "Still running. Tool calls and model steps take most of the time." },
  { until: 240, text: "Still running, and still within the normal 30 s to 4 minute range." },
  {
    until: Number.POSITIVE_INFINITY,
    text:
      "Past 4 minutes, which is longer than a usual run. This page gives up at 5 minutes and says so; " +
      "it will not keep counting forever.",
  },
];

function phaseFor(seconds: number): string {
  for (const phase of PHASES) {
    if (seconds < phase.until) return phase.text;
  }
  return PHASES[PHASES.length - 1]?.text ?? "";
}

export function RunProgress({
  agent,
  startedAt,
  onCancel,
}: {
  agent: string;
  startedAt: number;
  onCancel: () => void;
}) {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const tick = () => setElapsed(Math.floor((Date.now() - startedAt) / 1000));
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [startedAt]);

  const minutes = Math.floor(elapsed / 60);
  const seconds = elapsed % 60;
  const clock = minutes > 0 ? `${minutes} min ${seconds} s` : `${seconds} s`;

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
            {phaseFor(elapsed)}
          </p>
        </div>

        <p
          className="m-0 shrink-0 text-3xl font-semibold tabular-nums text-ink"
          aria-hidden="true"
        >
          {clock}
        </p>
      </div>

      <p className="visually-hidden">Elapsed time: {clock}.</p>

      <div className="mt-5 flex flex-wrap items-center gap-4 border-t border-[color:var(--color-line)] pt-4">
        <button type="button" onClick={onCancel} className="btn btn-secondary">
          Stop waiting
        </button>
        <span className="max-w-xl text-xs text-muted">
          Runs normally take between 30 seconds and 4 minutes. Leave this tab open; closing it
          abandons the request from this side, though the server may finish the run anyway.
        </span>
      </div>
    </section>
  );
}
