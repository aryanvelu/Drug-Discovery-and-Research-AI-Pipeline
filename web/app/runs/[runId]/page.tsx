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
 * page are drawn by `components/Chart.tsx` from the spec in the fixture, which means an employer looking
 * at this page is looking at the real chart layer over real `src/bioagents/viz/` output — not a picture
 * of one. The notice above the result says, in the page itself, that the numbers are fixture-derived
 * samples and not a live run.
 */
export const dynamic = "force-dynamic";

/** The agent's name if the run carries one; the API's envelope does not promise it. */
function agentNameFrom(result: unknown): string {
  if (isRecord(result)) {
    for (const key of ["agent", "agent_name", "route"]) {
      const value = result[key];
      if (typeof value === "string" && value.length > 0) return value;
    }
  }
  return "recorded run";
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

  return (
    <div className="flex flex-col gap-6">
      <section>
        <h1 className="m-0 text-xl font-semibold">Run {runId}</h1>
        <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
          {demo
            ? "A sample output, shown with its citations, dropped claims, evidence tiers and charts. "
            : "A recorded run, shown with its citations, dropped claims, evidence tiers and cost. "}
          <Link href="/" className="text-blue-800 underline">
            {demo ? "Back to the sample list" : "Run another agent"}
          </Link>
          .
        </p>
      </section>

      {demo ? <DemoNotice variant="inline" /> : null}

      {outcome.ok ? (
        <ResultView agent={agentNameFrom(outcome.envelope.result)} envelope={outcome.envelope} />
      ) : (
        <ErrorPanel
          error={outcome.error}
          title={demo ? "There is no sample with that id" : "That run could not be loaded"}
        />
      )}
    </div>
  );
}
