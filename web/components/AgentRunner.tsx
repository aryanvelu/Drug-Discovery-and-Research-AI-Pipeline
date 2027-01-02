"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  ACCEPTED_STATUS,
  fetchAgents,
  fetchRun,
  runAgent,
  submittedRunId,
} from "@/lib/client-api";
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
import { RunProgress, useRunFeed } from "./RunProgress";
import { AgentRail } from "./workbench/AgentRail";
import { EmptyState } from "./workbench/EmptyState";
import { agentNumbers, groupIdFor, groupLabel } from "./workbench/catalogue";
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
 * **The demo serves fewer samples than the API lists agents, and the UI now says so up front.** The
 * demo agent list is the real published list; the recorded samples cover only some of it. Until
 * 2026-12-30 the page opened on the alphabetically first agent, offered a primary button reading
 * "Show the sample output for <agent>", and answered the click with "there is no sample for that
 * agent" — the first thing a visitor did was watch it fail. Two changes, both driven by the
 * `sampleRuns` the server already passes down and neither of them a hardcoded name: the opening
 * selection is the first listed agent that *has* a sample, and an agent that has none is marked in
 * the catalogue and explained above the button instead of after it. The agents with no sample stay
 * listed, selectable, described and schema-formed — hiding them would misrepresent the fleet, and
 * the generated form is worth reading whether or not this deployment can answer it.
 *
 * **No number on this page is one the API did not send.** The agent count is the length of the list
 * it returned, the input count is the size of the schema it published, the agents named as having a
 * sample are the ones the fixtures actually hold, and there is no "papers analysed" anywhere: a
 * figure nobody measured has no place beside figures that were.
 */

/**
 * A run is submitted, not awaited. `running` therefore carries the run id the API issued, which is
 * what the progress feed and the final read are both keyed on; it is empty for the moment between
 * the click and the submission coming back.
 */
type Phase =
  | { state: "idle" }
  | { state: "running"; startedAt: number; runId: string }
  | { state: "stopped"; runId: string }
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

/** The descriptor's own `path`, when it published one. Never constructed from the name. */
function publishedPath(agent: AgentDescriptor | undefined): string {
  const value = agent?.["path"];
  return typeof value === "string" ? value.trim() : "";
}

export function AgentRunner({
  initialAgent,
  demo = false,
  sampleRuns = [],
}: {
  initialAgent?: string;
  /** True when this deployment serves committed sample outputs and runs nothing. */
  demo?: boolean;
  /**
   * The sample runs, as permalinks to offer, each with the question it was built to answer. Empty
   * when not in demo mode. `question` is the fixture's own recorded question — it is used to fill
   * the form, so nothing here is a sentence this UI invented.
   */
  sampleRuns?: readonly { runId: string; agent: string; question?: string }[];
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
        setAgents(readAgents(result.envelope.result));
        setListError(null);
      } else {
        setListError(result.error);
      }
      setLoadingList(false);
    })();
    return () => controller.abort();
  }, []);

  /** The agents this deployment holds a sample for. Empty outside demo mode. */
  const sampleAgents = useMemo(
    () => new Set(sampleRuns.map((sample) => sample.agent).filter((name) => name.length > 0)),
    [sampleRuns],
  );
  /** Those names, for the sentence that tells someone where to go instead. Read from the fixtures. */
  const sampledNames = useMemo(() => [...sampleAgents].sort(), [sampleAgents]);

  /** Each sampled agent's own recorded question, by agent name. Empty outside demo mode. */
  const sampleQuestions = useMemo(() => {
    const byAgent = new Map<string, string>();
    for (const sample of sampleRuns) {
      const question = (sample.question ?? "").trim();
      if (sample.agent.length > 0 && question.length > 0 && !byAgent.has(sample.agent)) {
        byAgent.set(sample.agent, question);
      }
    }
    return byAgent;
  }, [sampleRuns]);

  /**
   * Which agent the page opens on, once the list has arrived.
   *
   * In demo mode this is the first listed agent that has a recorded sample, so the first thing a
   * visitor sees is an agent whose button works. It is a *preference*, not a filter: if no listed
   * agent has a sample (or this is not a demo), it falls back to the first of the list exactly as
   * before. A `selected` already chosen — by the caller's `initialAgent`, or by a click — wins.
   */
  useEffect(() => {
    if (agents.length === 0) return;
    setSelected((current) => {
      if (current.length > 0) return current;
      const sampled = demo ? agents.find((candidate) => sampleAgents.has(candidate.name)) : undefined;
      return sampled?.name ?? agents[0]?.name ?? "";
    });
  }, [agents, demo, sampleAgents]);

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

  /**
   * True when this is the demo, the fixtures are known, and this agent is not among them.
   *
   * Guarded on `sampleAgents.size > 0` so a demo that somehow shipped no fixtures at all does not
   * mark every agent unsampled and disable the whole page: with nothing known, the request is left
   * to the API to answer, which is what happened before.
   */
  const noSample = demo && sampleAgents.size > 0 && agent !== undefined && !sampleAgents.has(agent.name);

  /**
   * The one field that holds a natural-language question, when the schema has exactly one.
   *
   * Used only to fill in a sample's recorded question. It is matched on the property **name** the
   * service published — `question`, `query`, `request` or `claim` are the four the fleet uses — and
   * only when exactly one required text field is named one of them. If an agent has two, or none,
   * this returns undefined and nothing is filled: putting a question into a field that wanted a gene
   * symbol or an accession would be this UI inventing an input, which is the one thing it may never
   * do. `genomics` is the live example — it requires `gene` **and** `question`, so its form is left
   * for the visitor rather than half-guessed.
   */
  const questionField = useMemo((): FormField | undefined => {
    const QUESTION_NAMES = ["question", "query", "request", "claim"];
    // Both kinds: `fieldsFor` renders a long free-text property as a `textarea` rather than a
    // `text` input (`dock`'s `query` has `maxLength: 2000` and lands there), and either one holds a
    // sentence perfectly well.
    const candidates = fields.filter(
      (field) =>
        field.required &&
        (field.kind === "text" || field.kind === "textarea") &&
        QUESTION_NAMES.includes(field.name),
    );
    const onlyOne = fields.filter((field) => field.required).length === 1 && candidates.length === 1;
    return onlyOne ? candidates[0] : undefined;
  }, [fields]);

  /**
   * A new agent means a new form: start from the schema's defaults, not the last agent's answers.
   *
   * **In demo mode the sample's own recorded question is filled in**, which is why this is not just
   * a reset. Without it the demo's whole first interaction failed: the page opened on an agent with
   * a sample, the primary button said "Show the sample output for dock", and clicking it answered
   * "This field is required" over an empty form with no example chip to fill — because `dock`'s
   * published schema carries no `e.g.` clause for `examplesFor` to read. A visitor's first act was
   * to watch the thing refuse them.
   *
   * The value is the question the recorded output actually answers, read off the fixture. Nothing is
   * asserted by filling it: the demo route ignores the request body entirely and returns the sample
   * for the agent, so the form now says what the sample is a sample *of* rather than sitting blank.
   * A visitor is free to type over it, and on a live deployment none of this runs at all.
   */
  useEffect(() => {
    const next: Record<string, string> = {};
    for (const field of fields) next[field.name] = field.initial;

    if (demo && agent !== undefined && questionField !== undefined) {
      const recorded = sampleQuestions.get(agent.name);
      if (recorded !== undefined) next[questionField.name] = recorded;
    }

    setValues(next);
    setErrors({});
  }, [fields, demo, agent, questionField, sampleQuestions]);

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

  /** The rail's extra marker: the demo's own "no sample here", in words, on the row itself. */
  const railMarker = useCallback(
    (candidate: AgentDescriptor): string =>
      demo && sampleAgents.size > 0 && !sampleAgents.has(candidate.name) ? "No sample here" : "",
    [demo, sampleAgents],
  );

  const examples = useMemo(() => examplesFor(fields), [fields]);

  /** The run being followed, or an empty string when nothing is. Drives the progress subscription. */
  const runningRunId = phase.state === "running" ? phase.runId : "";
  const feed = useRunFeed(runningRunId);

  /**
   * When the stream says the run has finished, read its record and show it.
   *
   * The report is on the run row: the API writes the agent's own payload there when the run ends,
   * precisely so a caller who did not hold a connection open for four minutes can still read the
   * same answer. So this is one request for a row, not a second run.
   */
  useEffect(() => {
    if (runningRunId.length === 0 || feed.finished.length === 0) return;
    const controller = new AbortController();
    void (async () => {
      const result = await fetchRun(runningRunId, controller.signal);
      if (controller.signal.aborted) return;
      setPhase((current) => {
        // A person who pressed "Stop watching", or started another run meanwhile, is not overruled.
        if (current.state !== "running" || current.runId !== runningRunId) return current;
        return result.ok
          ? { state: "done", envelope: result.envelope }
          : { state: "failed", error: result.error };
      });
    })();
    return () => controller.abort();
  }, [runningRunId, feed.finished]);

  async function submit(event: React.FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    // `blocked` and `noSample` are checked here as well as on the button: a form can also be
    // submitted by pressing Enter in a field, and the API would only refuse this after the round
    // trip — with a 503 for the first and a 404 for the second.
    if (!agent || phase.state === "running" || blocked || noSample) return;

    const built = buildBody(fields, values);
    if (Object.keys(built.errors).length > 0) {
      setErrors(built.errors);
      return;
    }
    setErrors({});

    const controller = new AbortController();
    abortRef.current = controller;
    setPhase({ state: "running", startedAt: Date.now(), runId: "" });

    const result = await runAgent(agent.name, built.body, controller.signal);
    abortRef.current = null;
    if (controller.signal.aborted) {
      setPhase({ state: "idle" });
      return;
    }
    if (!result.ok) {
      setPhase({ state: "failed", error: result.error });
      return;
    }
    // `accepted` means the run was taken and is going: the answer comes from its permalink once the
    // progress feed says it is finished. Any other status is a finished answer in hand already —
    // which is what demo mode returns, since it runs nothing and has the sample to hand.
    const runId = submittedRunId(result.envelope);
    if (result.envelope.status === ACCEPTED_STATUS && runId.length > 0) {
      setPhase({ state: "running", startedAt: Date.now(), runId });
    } else {
      setPhase({ state: "done", envelope: result.envelope });
    }
  }

  function cancel(): void {
    abortRef.current?.abort();
    abortRef.current = null;
    // Stopping the watching does not stop the run: nothing here can, and the agent goes on to its
    // answer and its bill either way. Dropping straight to `idle` would throw away the one thing
    // that leads back to that answer, so a run that was really started keeps its id on screen.
    const started = phase.state === "running" ? phase.runId : "";
    setPhase(started.length > 0 ? { state: "stopped", runId: started } : { state: "idle" });
  }

  const describedBy = ["agent-description"]
    .concat(blocked ? ["agent-unavailable"] : [])
    .concat(noSample ? ["agent-no-sample"] : [])
    .join(" ");
  const description = agent?.description ?? "";
  // Only an agent whose own description declares its number gets a group line; otherwise it would
  // assert a grouping this UI inferred from nothing.
  const declaresNumber = agentNumbers(description).length > 0;
  const group = agent !== undefined && declaresNumber ? groupLabel(groupIdFor(agent)) : "";
  const endpoint = publishedPath(agent);

  /**
   * The header's metadata row. Every entry is a fact the service published about this agent — the
   * group its own declared number falls in, the size of its own schema, its own route — or a state
   * of this deployment, said in words. Nothing is inferred and nothing is decorative.
   */
  const metadata: { term: string; value: React.ReactNode }[] = [];
  if (group.length > 0) metadata.push({ term: "Catalogue", value: group });
  if (agent !== undefined) {
    metadata.push({
      term: "Inputs",
      value: `${fields.length} ${fields.length === 1 ? "input" : "inputs"}`,
    });
  }
  if (endpoint.length > 0) {
    metadata.push({
      term: "Endpoint",
      value: <span className="font-mono text-xs break-all">{endpoint}</span>,
    });
  }
  if (blocked) metadata.push({ term: "Availability", value: "Not configured here" });
  else if (noSample) metadata.push({ term: "Sample output", value: "None recorded here" });

  const runDisabled = phase.state === "running" || !agent || blocked || noSample;

  return (
    <div className="mx-auto grid max-w-[84rem] grid-cols-1 gap-8 px-5 py-8 lg:grid-cols-[17rem_1fr] lg:gap-10">
      {/* --------------------------------------------------------------------------- left rail */}
      {agents.length > 0 ? (
        <AgentRail
          agents={agents}
          selected={selected}
          disabled={phase.state === "running"}
          describedBy={describedBy}
          marker={railMarker}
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
        <header className="min-w-0">
          <p className="eyebrow m-0">{agent ? "Selected agent" : "Workbench"}</p>

          {/* The slug, as the slug. It is the identifier `python -m bioagents <name>` and the API's
              own route use, so it is set in monospace at display size rather than prettified into a
              title this UI invented. The sentence under it is the agent's own description. */}
          <h1 className="m-0 mt-2 text-[1.75rem] leading-[1.15] font-semibold tracking-tight text-ink sm:text-4xl">
            {agent ? (
              <span className="font-mono break-words text-brand-700">{agent.name}</span>
            ) : (
              "Run a research agent"
            )}
          </h1>

          {/* Verbatim, header and all: the rail shows the shortened form, this shows what the
              service actually published. */}
          <p
            id="agent-description"
            className="m-0 mt-3.5 max-w-3xl text-lg leading-relaxed text-pretty text-ink"
          >
            {agent
              ? description.length > 0
                ? description
                : "This agent published no description."
              : "Pick an agent from the catalogue. Its form is built from the input schema the service publishes, so this page never guesses what an agent takes."}
          </p>

          {metadata.length > 0 ? (
            <dl className="m-0 mt-6 flex flex-wrap gap-x-8 gap-y-4 border-t border-[color:var(--color-line)] pt-4">
              {metadata.map((item) => (
                <div key={item.term} className="min-w-0">
                  <dt className="eyebrow m-0 text-muted">{item.term}</dt>
                  <dd className="m-0 mt-1 text-sm text-ink">{item.value}</dd>
                </div>
              ))}
            </dl>
          ) : null}
        </header>

        {blocked ? (
          <p id="agent-unavailable" role="status" className="notice notice-warn m-0">
            <strong className="font-semibold">Not available in this deployment.</strong>{" "}
            {availability.reason} Nothing you enter below can be run until an administrator
            configures it; the agent itself is part of the fleet and works where it is configured.
          </p>
        ) : null}

        {noSample ? (
          // Not a warning and not an error: the agent is real, the form below is its real schema,
          // and this deployment simply recorded no output for it. Said before the click, with the
          // agents that do have one named from the fixtures rather than from a sentence.
          <p id="agent-no-sample" role="status" className="notice notice-info m-0">
            <strong className="font-semibold">
              No sample output was recorded for {agent?.name} here.
            </strong>{" "}
            This demonstration runs nothing, so it can only show outputs that were generated in
            advance, and this agent is not one of them. The form below is still this agent&apos;s own
            published schema. The agents with a sample are:{" "}
            {sampledNames.map((name, index) => (
              <span key={name}>
                {index > 0 ? ", " : ""}
                <button
                  type="button"
                  onClick={() => setSelected(name)}
                  className="link font-mono text-[0.8125rem]"
                >
                  {name}
                </button>
              </span>
            ))}
            .
          </p>
        ) : null}

        {listError ? (
          <ErrorPanel error={listError} title="The agent list could not be loaded" />
        ) : null}

        {agents.length > 0 ? (
          <form onSubmit={(event) => void submit(event)} className="flex flex-col gap-6">
            <section aria-labelledby="inputs-heading" className="card overflow-hidden">
              <div className="p-6 sm:p-7">
                <h2 id="inputs-heading" className="m-0 text-base font-semibold text-ink">
                  Inputs
                </h2>
                <p className="m-0 mt-1 text-sm text-muted">
                  Generated from this agent&apos;s published schema and checked here before anything
                  is sent.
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
              </div>

              {/* The action bar sits inside the form's own card, on the page tint, so the button
                  that sends the form is attached to the form rather than floating under it. */}
              <div className="flex flex-col gap-3 border-t border-[color:var(--color-line)] bg-page px-6 py-5 sm:flex-row sm:items-center sm:justify-between sm:gap-6 sm:px-7">
                <button
                  type="submit"
                  disabled={runDisabled}
                  aria-describedby={
                    blocked ? "agent-unavailable" : noSample ? "agent-no-sample" : undefined
                  }
                  className="btn btn-primary w-full sm:w-auto"
                >
                  {phase.state === "running"
                    ? demo
                      ? "Loading the sample…"
                      : "Running…"
                    : blocked
                      ? `${agent?.name ?? "This agent"} cannot run here`
                      : noSample
                        ? `No sample for ${agent?.name ?? "this agent"}`
                        : demo
                          ? `Show the sample output for ${agent?.name ?? "agent"}`
                          : `Run ${agent?.name ?? "agent"}`}
                </button>
                <span className="text-sm leading-relaxed text-muted sm:max-w-md sm:text-right">
                  {blocked
                    ? "Pick another agent, or ask whoever runs this deployment to configure this one."
                    : noSample
                      ? "Pick one of the agents named above, or open a sample by permalink further down this page."
                      : demo
                        ? "No agent is run here and nothing is charged: this returns a committed sample " +
                          "output."
                        : "A run takes 30 seconds to 4 minutes and costs real money. The cost is shown with the result."}
                </span>
              </div>
            </section>
          </form>
        ) : null}

        {phase.state === "running" ? (
          <RunProgress
            agent={selected}
            startedAt={phase.startedAt}
            runId={phase.runId}
            feed={feed}
            onCancel={cancel}
          />
        ) : null}

        {phase.state === "stopped" ? (
          <section aria-labelledby="stopped-heading" className="card p-6">
            <h2 id="stopped-heading" className="m-0 text-base font-semibold text-ink">
              You stopped watching this run
            </h2>
            <p className="m-0 mt-2.5 max-w-xl text-sm text-muted">
              It is still running on the server, and its answer is stored on its own page when it
              finishes.
            </p>
            <p className="m-0 mt-2.5 text-sm break-all">
              <Link
                href={`/runs/${encodeURIComponent(phase.runId)}`}
                className="font-mono underline underline-offset-2"
              >
                {phase.runId}
              </Link>
            </p>
          </section>
        ) : null}

        {phase.state === "failed" ? (
          <ErrorPanel
            error={phase.error}
            // In the demo the "no sample" case is now caught before the click, so a failure here
            // is something else — a network error, a route that refused — and the old title named
            // the one cause this panel can no longer be showing.
            title={demo ? "The sample could not be loaded" : "The run failed"}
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
            examples={examples}
            disabled={blocked || noSample}
            onApply={applyExample}
          />
        ) : null}

        {demo && sampleRuns.length > 0 ? (
          <section aria-labelledby="samples-heading" className="card p-6">
            <h2 id="samples-heading" className="m-0 text-base font-semibold text-ink">
              The sample outputs, by permalink
            </h2>
            <p className="m-0 mt-1 max-w-2xl text-sm text-muted">
              One per chart the pipeline can draw. Each opens the same page a real run&apos;s
              permalink would, with the same notice on it.
            </p>
            <ul className="m-0 mt-4 grid list-none gap-px overflow-hidden rounded-lg border border-[color:var(--color-line)] bg-[color:var(--color-line)] p-0 sm:grid-cols-2">
              {sampleRuns.map((sample) => (
                <li key={sample.runId} className="bg-surface">
                  <Link
                    href={`/runs/${sample.runId}`}
                    className="block px-4 py-3 no-underline hover:bg-brand-50"
                  >
                    <span className="block font-mono text-sm font-medium text-brand-700">
                      {sample.agent}
                    </span>
                    <span className="mt-0.5 block font-mono text-xs text-muted">
                      {sample.runId}
                    </span>
                  </Link>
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
            className="mt-4 flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-end"
            onSubmit={(event) => {
              event.preventDefault();
              const id = lookupId.trim();
              if (id.length > 0) router.push(`/runs/${encodeURIComponent(id)}`);
            }}
          >
            <div className="min-w-0 sm:min-w-[14rem] sm:flex-1">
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
            <button type="submit" className="btn btn-secondary w-full sm:w-auto">
              Open run
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
