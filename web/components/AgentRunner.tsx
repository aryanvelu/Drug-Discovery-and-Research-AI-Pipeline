"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { fetchAgents, runAgent } from "@/lib/client-api";
import { buildBody, fieldsFor, type FormField } from "@/lib/schema";
import {
  agentAvailability,
  isAgentDescriptor,
  isArray,
  isRecord,
  type AgentDescriptor,
  type ApiEnvelope,
  type UiError,
} from "@/lib/types";
import { AgentForm } from "./AgentForm";
import { DemoNotice } from "./DemoNotice";
import { ErrorPanel } from "./ErrorPanel";
import { ResultView } from "./ResultView";
import { RunProgress } from "./RunProgress";

/**
 * The agent runner: pick an agent, fill the form the API described, run it, read the result.
 *
 * The agent list and every form field come from `GET /v1/agents` at runtime. There is no hardcoded
 * list of agents anywhere in this app, so a new agent on the API shows up here with no UI change.
 *
 * An agent this deployment cannot run (no NCBI contact address, no docking binary) is listed like any
 * other but marked unrunnable, with its form and its run button disabled and the service's own reason
 * shown. It is never hidden: "this capability exists and is not configured here" is a different fact
 * from "there is no such agent", and only the first one is worth asking an administrator about.
 *
 * **In demo mode nothing is run.** `demo` is decided on the server (see `app/page.tsx`) and passed
 * down, so the browser never has its own opinion about it. Every sentence that would be a lie in a
 * demo is replaced rather than hidden: the button says it is showing a sample, the "costs real money"
 * warning is replaced by what is actually happening, and the sample's notice is rendered directly
 * above the result where someone reading a chart is actually looking.
 */

type Phase =
  | { state: "idle" }
  | { state: "running"; startedAt: number }
  | { state: "done"; envelope: ApiEnvelope }
  | { state: "failed"; error: UiError };

/** `result` of `GET /v1/agents` may be a bare list or `{agents: [...]}`; accept both. */
function readAgents(result: unknown): AgentDescriptor[] {
  const list = isArray(result)
    ? result
    : isRecord(result) && isArray(result["agents"])
      ? result["agents"]
      : [];
  return list.filter(isAgentDescriptor).sort((left, right) => left.name.localeCompare(right.name));
}

export function AgentRunner({
  initialAgent,
  demo = false,
  sampleRuns = [],
}: {
  initialAgent?: string;
  /** True when this deployment serves committed sample outputs and runs nothing. */
  demo?: boolean;
  /** The sample runs, as permalinks to offer. Empty when not in demo mode. */
  sampleRuns?: readonly { runId: string; agent: string }[];
}) {
  const router = useRouter();
  const [agents, setAgents] = useState<AgentDescriptor[]>([]);
  const [listError, setListError] = useState<UiError | null>(null);
  const [loadingList, setLoadingList] = useState(true);
  const [selected, setSelected] = useState<string>(initialAgent ?? "");
  const [values, setValues] = useState<Record<string, string>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [phase, setPhase] = useState<Phase>({ state: "idle" });
  const [lookupId, setLookupId] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      const result = await fetchAgents(controller.signal);
      if (controller.signal.aborted) return;
      if (result.ok) {
        const list = readAgents(result.envelope.result);
        setAgents(list);
        setSelected((current) => (current.length > 0 ? current : (list[0]?.name ?? "")));
        setListError(null);
      } else {
        setListError(result.error);
      }
      setLoadingList(false);
    })();
    return () => controller.abort();
  }, []);

  const agent = useMemo(
    () => agents.find((candidate) => candidate.name === selected),
    [agents, selected],
  );

  const fields: FormField[] = useMemo(() => (agent ? fieldsFor(agent) : []), [agent]);

  // Absent on an API that predates the field, which `agentAvailability` reads as runnable.
  const availability = useMemo(
    () => (agent ? agentAvailability(agent) : { available: true, reason: "" }),
    [agent],
  );
  const blocked = !availability.available;

  // A new agent means a new form: start from the schema's defaults, not the last agent's answers.
  useEffect(() => {
    const next: Record<string, string> = {};
    for (const field of fields) next[field.name] = field.initial;
    setValues(next);
    setErrors({});
  }, [fields]);

  const setValue = useCallback((name: string, value: string) => {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => {
      if (!(name in current)) return current;
      const next = { ...current };
      delete next[name];
      return next;
    });
  }, []);

  async function submit(event: React.FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    // `blocked` is checked here as well as on the button: a form can also be submitted by pressing
    // Enter in a field, and the API would only refuse this with a 503 after the round trip.
    if (!agent || phase.state === "running" || blocked) return;

    const built = buildBody(fields, values);
    if (Object.keys(built.errors).length > 0) {
      setErrors(built.errors);
      return;
    }
    setErrors({});

    const controller = new AbortController();
    abortRef.current = controller;
    setPhase({ state: "running", startedAt: Date.now() });

    const result = await runAgent(agent.name, built.body, controller.signal);
    abortRef.current = null;
    if (controller.signal.aborted) {
      setPhase({ state: "idle" });
      return;
    }
    if (result.ok) setPhase({ state: "done", envelope: result.envelope });
    else setPhase({ state: "failed", error: result.error });
  }

  function cancel(): void {
    abortRef.current?.abort();
    abortRef.current = null;
    setPhase({ state: "idle" });
  }

  return (
    <div className="flex flex-col gap-6">
      <section aria-labelledby="run-heading" className="rounded border border-[color:var(--line)] bg-white p-4">
        <h2 id="run-heading" className="m-0 text-lg font-semibold">
          Run an agent
        </h2>

        {loadingList ? (
          <p className="m-0 mt-2 text-sm" role="status">
            Loading the agent list from the API…
          </p>
        ) : listError ? (
          <div className="mt-3">
            <ErrorPanel error={listError} title="The agent list could not be loaded" />
          </div>
        ) : agents.length === 0 ? (
          <p className="m-0 mt-2 text-sm">The API returned an empty agent list.</p>
        ) : (
          <form onSubmit={(event) => void submit(event)} className="mt-3 flex flex-col gap-4">
            <div>
              <label htmlFor="agent" className="block text-sm font-medium">
                Agent
              </label>
              <select
                id="agent"
                name="agent"
                className="mt-1 w-full rounded border border-slate-400 bg-white px-2 py-1.5 text-sm"
                value={selected}
                disabled={phase.state === "running"}
                onChange={(event) => setSelected(event.target.value)}
                aria-describedby={blocked ? "agent-description agent-unavailable" : "agent-description"}
              >
                {agents.map((candidate) => (
                  <option key={candidate.name} value={candidate.name}>
                    {/* The marker is in the text, not only in a colour: the list is a native <select>,
                        and a researcher reading it with a screen reader hears "not available here". */}
                    {agentAvailability(candidate).available
                      ? candidate.name
                      : `${candidate.name} — not available here`}
                  </option>
                ))}
              </select>
              <p id="agent-description" className="m-0 mt-1 text-sm text-[color:var(--muted)]">
                {agent?.description || "This agent published no description."}
              </p>
              {blocked ? (
                <p
                  id="agent-unavailable"
                  role="status"
                  className="m-0 mt-2 rounded border border-amber-700 bg-amber-50 px-2 py-1.5 text-sm text-amber-950"
                >
                  <strong className="font-semibold">Not available in this deployment.</strong>{" "}
                  {availability.reason} Nothing you enter below can be run until an administrator
                  configures it; the agent itself is part of the fleet and works where it is configured.
                </p>
              ) : null}
            </div>

            <AgentForm
              fields={fields}
              values={values}
              errors={errors}
              disabled={phase.state === "running" || blocked}
              onChange={setValue}
            />

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="submit"
                disabled={phase.state === "running" || !agent || blocked}
                aria-describedby={blocked ? "agent-unavailable" : undefined}
                className="rounded bg-slate-900 px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:bg-slate-400"
              >
                {phase.state === "running"
                  ? demo
                    ? "Loading the sample…"
                    : "Running…"
                  : blocked
                    ? `${agent?.name ?? "This agent"} cannot run here`
                    : demo
                      ? `Show the sample output for ${agent?.name ?? "agent"}`
                      : `Run ${agent?.name ?? "agent"}`}
              </button>
              <span className="text-sm text-[color:var(--muted)]">
                {blocked
                  ? "Pick another agent, or ask whoever runs this deployment to configure this one."
                  : demo
                    ? "No agent is run here and nothing is charged: this returns a committed sample " +
                      "output. Agents with no sample say so instead of pretending."
                    : "A run takes 30 seconds to 4 minutes and costs real money. The cost is shown with the result."}
              </span>
            </div>
          </form>
        )}
      </section>

      {phase.state === "running" ? (
        <RunProgress agent={selected} startedAt={phase.startedAt} onCancel={cancel} />
      ) : null}

      {phase.state === "failed" ? (
        <ErrorPanel
          error={phase.error}
          title={demo ? "There is no sample for that agent" : "The run failed"}
        />
      ) : null}

      {phase.state === "done" ? (
        <div className="flex flex-col gap-3">
          {demo ? <DemoNotice variant="inline" /> : null}
          <ResultView agent={selected} envelope={phase.envelope} />
        </div>
      ) : null}

      {demo && sampleRuns.length > 0 ? (
        <section
          aria-labelledby="samples-heading"
          className="rounded border border-[color:var(--line)] bg-white p-4"
        >
          <h2 id="samples-heading" className="m-0 text-lg font-semibold">
            The sample outputs, by permalink
          </h2>
          <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
            One per chart the pipeline can draw. Each opens the same page a real run's permalink would,
            with the same notice on it.
          </p>
          <ul className="m-0 mt-2 list-disc pl-5 text-sm">
            {sampleRuns.map((sample) => (
              <li key={sample.runId}>
                <Link href={`/runs/${sample.runId}`} className="text-blue-800 underline">
                  {sample.runId}
                </Link>{" "}
                <span className="text-[color:var(--muted)]">— agent {sample.agent}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <section
        aria-labelledby="lookup-heading"
        className="rounded border border-[color:var(--line)] bg-white p-4"
      >
        <h2 id="lookup-heading" className="m-0 text-lg font-semibold">
          Open a recorded run
        </h2>
        <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
          {demo
            ? "Every run has a permalink. In this demonstration the only ids that resolve are the " +
              "sample ones listed above; any other id says plainly that there is no such sample."
            : "Every run has a permalink. Paste a run id to open the result a colleague shared, or to " +
              "pick up a run whose request timed out in the browser while the server kept going."}
        </p>
        <form
          className="mt-2 flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            const id = lookupId.trim();
            if (id.length > 0) router.push(`/runs/${encodeURIComponent(id)}`);
          }}
        >
          <div className="flex-1">
            <label htmlFor="run-id" className="block text-sm font-medium">
              Run id
            </label>
            <input
              id="run-id"
              name="run-id"
              type="text"
              value={lookupId}
              onChange={(event) => setLookupId(event.target.value)}
              className="mt-1 w-full min-w-[14rem] rounded border border-slate-400 bg-white px-2 py-1.5 font-mono text-sm"
            />
          </div>
          <button
            type="submit"
            className="rounded border border-slate-700 bg-white px-3 py-1.5 text-sm font-medium hover:bg-slate-100"
          >
            Open run
          </button>
        </form>
      </section>
    </div>
  );
}
