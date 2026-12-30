"use client";

import { useEffect, useState } from "react";

/**
 * Honest progress for a run that takes 30 s to 4 minutes.
 *
 * There is no progress *bar*, because the API gives no completion fraction and a bar that fills on
 * a timer is a lie. What is shown instead is true: the seconds elapsed, which agent is running, and
 * what the UI is waiting for. The expected range is named so a 90-second wait reads as normal
 * rather than as a hang, and nothing resembling a result appears until one exists.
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
    <section
      aria-labelledby="progress-heading"
      className="rounded border-2 border-blue-800 bg-blue-50 p-4"
    >
      <h2 id="progress-heading" className="m-0 text-base font-semibold">
        Running <span className="font-mono">{agent}</span> — no result yet
      </h2>
      {/* role="status" announces changes politely; the clock itself is not announced every second. */}
      <p className="m-0 mt-2 text-sm" role="status">
        {phaseFor(elapsed)}
      </p>
      <p className="m-0 mt-1 text-2xl font-semibold tabular-nums" aria-hidden="true">
        {clock}
      </p>
      <p className="visually-hidden">Elapsed time: {clock}.</p>
      <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
        Runs normally take between 30 seconds and 4 minutes. Leave this tab open; closing it
        abandons the request from this side, though the server may finish the run anyway.
      </p>
      <button
        type="button"
        onClick={onCancel}
        className="mt-3 rounded border border-slate-700 bg-white px-3 py-1.5 text-sm font-medium hover:bg-slate-100"
      >
        Stop waiting
      </button>
    </section>
  );
}
