"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { fetchAgents, runAgent } from "@/lib/client-api";
import { useRouter } from "next/navigation";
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
import { AgentRail } from "./workbench/AgentRail";
import { EmptyState } from "./workbench/EmptyState";
import { agentNumbers, agentPurpose, groupIdFor, groupLabel } from "./workbench/catalogue";
import { examplesFor, type FormExample } from "./workbench/examples";

/**
 * The workbench: the agent catalogue on the left, one agent's form and its result on the right.
 *
 * The agent list and every form field come from `GET /api/agents` at runtime. There is no hardcoded
 * list of agents anywhere in this app, so a new agent on the API shows up here with no UI change —
 * including in the rail, which groups by the number each description declares about itself rather
 * than by any name this file knows (see `workbench/catalogue.ts`).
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
 *
 * **No number on this page is one the API did not send.** The agent count is the length of the list
 * it returned, the input count is the size of the schema it published, and there is no "papers
 * analysed" anywhere: a figure nobody measured has no place beside figures that were.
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

  /**
   * Fill the form from an example chip. It rebuilds from the schema's defaults first, so clicking
   * the same chip twice always lands on the same form rather than on the leftovers of whatever was
   * typed in between. Nothing is submitted: the person still presses the run button.
   */
  const applyExample = useCallback(
    (example: FormExample) => {
      const next: Record<string, string> = {};
      for (const field of fields) next[field.name] = field.initial;
      for (const [name, value] of Object.entries(example.values)) next[name] = value;
      setValues(next);
      setErrors({});
    },
    [fields],
  );

  const examples = useMemo(() => examplesFor(fields), [fields]);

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

  const describedBy = blocked ? "agent-description agent-unavailable" : "agent-description";
  const description = agent?.description ?? "";
  const purpose = agentPurpose(description);
  // Only an agent whose own description declares its number gets a group pill; otherwise the pill
  // would assert a grouping this UI inferred from nothing.
  const declaresNumber = agentNumbers(description).length > 0;
  const groupPill = agent !== undefined && declaresNumber ? groupLabel(groupIdFor(agent)) : "";

  const pills: string[] = [];
  if (groupPill.length > 0) pills.push(groupPill);
  if (fields.length > 0) pills.push(`${fields.length} ${fields.length === 1 ? "input" : "inputs"}`);
  if (blocked) pills.push("Not configured here");

  return (
    <div className="mx-auto grid max-w-[84rem] grid-cols-1 gap-8 px-5 py-8 lg:grid-cols-[17rem_1fr] lg:gap-10">
      {/* --------------------------------------------------------------------------- left rail */}
      {agents.length > 0 ? (
        <AgentRail
          agents={agents}
          selected={selected}
          disabled={phase.state === "running"}
          describedBy={describedBy}
          onSelect={setSelected}
        />
      ) : (
        <div className="lg:sticky lg:top-[4.5rem] lg:self-start">
          <p className="eyebrow m-0 lg:px-3">The fleet</p>
          <p className="m-0 mt-1 text-sm text-muted lg:px-3" role="status">
            {loadingList
              ? "Loading the agent list from the API…"
              : listError
                ? "The agent list could not be loaded."
                : "The API returned an empty agent list."}
          </p>
        </div>
      )}

      {/* ------------------------------------------------------------------------- right canvas */}
      <div className="flex min-w-0 flex-col gap-6">
        <header>
          <p className="eyebrow m-0">Workbench</p>
          <h1 className="m-0 mt-1.5 text-3xl font-semibold tracking-tight text-ink">
            {agent ? agent.name : "Run a research agent"}
          </h1>
          {/* Verbatim, header and all: the rail shows the shortened form, this shows what the
              service actually published. */}
          <p id="agent-description" className="m-0 mt-2.5 max-w-3xl text-[0.9375rem] text-muted">
            {agent
              ? description.length > 0
                ? description
                : "This agent published no description."
              : "Pick an agent from the catalogue. Its form is built from the input schema the service publishes, so this page never guesses what an agent takes."}
          </p>

          <ul className="m-0 mt-4 flex list-none flex-wrap gap-2 p-0">
            {pills.length > 0 ? (
              pills.map((pill) => (
                <li key={pill}>
                  <span className="pill border-[color:var(--color-line-strong)] bg-page text-muted">
                    {pill}
                  </span>
                </li>
              ))
            ) : (
              // `SiteHeader` already carries this pill in the chrome, so it appears here only when
              // the row would otherwise be empty and the alignment would break.
              <li>
                <span className="pill border-[color:var(--color-line-strong)] bg-page text-muted">
                  Research use only
                </span>
              </li>
            )}
          </ul>
        </header>

        {blocked ? (
          <p id="agent-unavailable" role="status" className="notice notice-warn m-0">
            <strong className="font-semibold">Not available in this deployment.</strong>{" "}
            {availability.reason} Nothing you enter below can be run until an administrator
            configures it; the agent itself is part of the fleet and works where it is configured.
          </p>
        ) : null}

        {listError ? <ErrorPanel error={listError} title="The agent list could not be loaded" /> : null}

        {agents.length > 0 ? (
          <form onSubmit={(event) => void submit(event)} className="flex flex-col gap-6">
            <section aria-labelledby="inputs-heading" className="card p-6 sm:p-7">
              <h2 id="inputs-heading" className="m-0 text-base font-semibold text-ink">
                Inputs
              </h2>
              <p className="m-0 mt-1 text-sm text-muted">
                Generated from this agent&apos;s published schema and checked here before anything is
                sent.
              </p>
              <div className="mt-5">
                <AgentForm
                  fields={fields}
                  values={values}
                  errors={errors}
                  disabled={phase.state === "running" || blocked}
                  onChange={setValue}
                />
              </div>
            </section>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
              <button
                type="submit"
                disabled={phase.state === "running" || !agent || blocked}
                aria-describedby={blocked ? "agent-unavailable" : undefined}
                className="btn btn-primary"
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
              <span className="max-w-xl text-sm text-muted">
                {blocked
                  ? "Pick another agent, or ask whoever runs this deployment to configure this one."
                  : demo
                    ? "No agent is run here and nothing is charged: this returns a committed sample " +
                      "output. Agents with no sample say so instead of pretending."
                    : "A run takes 30 seconds to 4 minutes and costs real money. The cost is shown with the result."}
              </span>
            </div>
          </form>
        ) : null}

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
          <div className="flex flex-col gap-4">
            {demo ? <DemoNotice variant="inline" /> : null}
            <ResultView agent={selected} envelope={phase.envelope} />
          </div>
        ) : null}

        {phase.state === "idle" && agent ? (
          <EmptyState
            agentName={agent.name}
            purpose={purpose}
            examples={examples}
            disabled={blocked}
            onApply={applyExample}
          />
        ) : null}

        {demo && sampleRuns.length > 0 ? (
          <section aria-labelledby="samples-heading" className="card p-6">
            <h2 id="samples-heading" className="m-0 text-base font-semibold text-ink">
              The sample outputs, by permalink
            </h2>
            <p className="m-0 mt-1 text-sm text-muted">
              One per chart the pipeline can draw. Each opens the same page a real run&apos;s
              permalink would, with the same notice on it.
            </p>
            <ul className="m-0 mt-3 list-none space-y-1.5 p-0 text-sm">
              {sampleRuns.map((sample) => (
                <li key={sample.runId}>
                  <Link href={`/runs/${sample.runId}`} className="link font-mono">
                    {sample.runId}
                  </Link>{" "}
                  <span className="text-muted">— agent {sample.agent}</span>
                </li>
              ))}
            </ul>
          </section>
        ) : null}

        <section aria-labelledby="lookup-heading" className="card-flush p-6">
          <h2 id="lookup-heading" className="m-0 text-base font-semibold text-ink">
            Open a recorded run
          </h2>
          <p className="m-0 mt-1 max-w-2xl text-sm text-muted">
            {demo
              ? "Every run has a permalink. In this demonstration the only ids that resolve are the " +
                "sample ones listed above; any other id says plainly that there is no such sample."
              : "Every run has a permalink. Paste a run id to open the result a colleague shared, or to " +
                "pick up a run whose request timed out in the browser while the server kept going."}
          </p>
          <form
            className="mt-4 flex flex-wrap items-end gap-3"
            onSubmit={(event) => {
              event.preventDefault();
              const id = lookupId.trim();
              if (id.length > 0) router.push(`/runs/${encodeURIComponent(id)}`);
            }}
          >
            <div className="min-w-[14rem] flex-1">
              <label htmlFor="run-id" className="block text-sm font-medium text-ink">
                Run id
              </label>
              <input
                id="run-id"
                name="run-id"
                type="text"
                value={lookupId}
                onChange={(event) => setLookupId(event.target.value)}
                className="field mt-1.5 font-mono"
              />
            </div>
            <button type="submit" className="btn btn-secondary">
              Open run
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
