import Link from "next/link";
import { DemoNotice } from "@/components/DemoNotice";
import { ErrorPanel } from "@/components/ErrorPanel";
import { ResultView } from "@/components/ResultView";
import { DEMO_NOTICE, demoMode, demoRunById, demoRunIds } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";
import { callApi } from "@/lib/server-api";
import { isRecord, type ApiEnvelope, type ProxyResult } from "@/lib/types";

/**
 * The permalink for one run: `/runs/<run_id>`.
 *
 * Rendered on the server, so the fetch to `GET /v1/runs/{run_id}` happens with the API key in the
 * server's environment and the page the browser receives contains the result and no credential.
 *
 * In demo mode it reads the committed sample of that id instead and calls nothing. The charts on this
 * page are drawn by `components/Figure.tsx` from the spec in the fixture, which means an employer looking
 * at this page is looking at the real chart layer over real `src/bioagents/viz/` output — not a picture
 * of one. The notice above the result says, in the page itself, that the numbers are fixture-derived
 * samples and not a live run.
 */
export const dynamic = "force-dynamic";

/**
 * The agent's name if the run carries one; the API's envelope does not promise it, so this returns
 * an empty string when the payload is silent rather than guessing. The header then omits the Agent
 * row instead of printing a placeholder beside a real run id.
 */
function agentNameFrom(result: unknown): string {
  if (isRecord(result)) {
    for (const key of ["agent", "agent_name", "route"]) {
      const value = result[key];
      if (typeof value === "string" && value.length > 0) return value;
    }
  }
  return "";
}

/** The demo's answer for one run id: the sample, or a refusal that names the ids that do exist. */
function demoOutcome(runId: string): ProxyResult<unknown> {
  const recorded: ApiEnvelope | undefined = demoRunById(DEMO_RUNS, runId);
  if (recorded) return { ok: true, envelope: recorded };
  return {
    ok: false,
    error: {
      message:
        `There is no sample run with the id "${runId}". The sample runs are: ` +
        `${demoRunIds(DEMO_RUNS).join(", ")}. ${DEMO_NOTICE}`,
      status: 404,
    },
  };
}

export default async function RunPage({ params }: { params: Promise<{ runId: string }> }) {
  const { runId } = await params;
  const demo = demoMode().demo;
  const outcome = demo
    ? demoOutcome(runId)
    : await callApi({
        method: "GET",
        path: `/v1/runs/${encodeURIComponent(runId)}`,
        timeoutMs: 30_000,
      });

  const agent = outcome.ok ? agentNameFrom(outcome.envelope.result) : "";
  const status = outcome.ok ? outcome.envelope.status : "";

  return (
    <div className="mx-auto flex max-w-[84rem] flex-col gap-8 px-5 py-10">
      {/* A document header, not a page title: the run id is the identifier, so it is set in mono and
          the agent and status stand beside it as the other two facts that identify the record. */}
      <header className="border-b border-line pb-6">
        <p className="eyebrow m-0">{demo ? "Sample run" : "Recorded run"}</p>
        <h1 className="m-0 mt-1.5 font-mono text-xl font-semibold break-all text-ink">{runId}</h1>
        <dl className="m-0 mt-3 flex flex-wrap items-center gap-x-6 gap-y-1 text-[0.8125rem]">
          {agent ? (
            <div className="flex items-baseline gap-2">
              <dt className="text-muted">Agent</dt>
              <dd className="m-0 font-medium text-ink">{agent}</dd>
            </div>
          ) : null}
          {status ? (
            <div className="flex items-baseline gap-2">
              <dt className="text-muted">Status</dt>
              <dd className="m-0 font-medium text-ink">{status}</dd>
            </div>
          ) : null}
        </dl>
        <p className="m-0 mt-3 max-w-prose text-[0.8125rem] leading-relaxed text-muted">
          {demo
            ? "A sample output, shown with its citations, dropped claims, evidence tiers and figures. "
            : "A recorded run, shown with its citations, dropped claims, evidence tiers and cost. "}
          <Link href="/" className="link">
            {demo ? "Back to the sample list" : "Run another agent"}
          </Link>
          .
        </p>
      </header>

      {demo ? <DemoNotice variant="inline" /> : null}

      {outcome.ok ? (
        <ResultView agent={agent || "recorded run"} envelope={outcome.envelope} />
      ) : (
        <ErrorPanel
          error={outcome.error}
          title={demo ? "There is no sample with that id" : "That run could not be loaded"}
        />
      )}
    </div>
  );
}
