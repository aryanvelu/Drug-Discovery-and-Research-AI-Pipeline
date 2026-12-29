import Link from "next/link";
import { ErrorPanel } from "@/components/ErrorPanel";
import { ResultView } from "@/components/ResultView";
import { callApi } from "@/lib/server-api";
import { isRecord } from "@/lib/types";

/**
 * The permalink for one recorded run: `/runs/<run_id>`.
 *
 * Rendered on the server, so the fetch to `GET /v1/runs/{run_id}` happens with the API key in the
 * server's environment and the page the browser receives contains the result and no credential.
 */
export const dynamic = "force-dynamic";

/** The agent's name if the recorded run carries one; the API's envelope does not promise it. */
function agentNameFrom(result: unknown): string {
  if (isRecord(result)) {
    for (const key of ["agent", "agent_name", "route"]) {
      const value = result[key];
      if (typeof value === "string" && value.length > 0) return value;
    }
  }
  return "recorded run";
}

export default async function RunPage({ params }: { params: Promise<{ runId: string }> }) {
  const { runId } = await params;
  const outcome = await callApi({
    method: "GET",
    path: `/v1/runs/${encodeURIComponent(runId)}`,
    timeoutMs: 30_000,
  });

  return (
    <div className="flex flex-col gap-6">
      <section>
        <h1 className="m-0 text-xl font-semibold">Run {runId}</h1>
        <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
          A recorded run, shown with its citations, dropped claims, evidence tiers and cost.{" "}
          <Link href="/" className="text-blue-800 underline">
            Run another agent
          </Link>
          .
        </p>
      </section>

      {outcome.ok ? (
        <ResultView agent={agentNameFrom(outcome.envelope.result)} envelope={outcome.envelope} />
      ) : (
        <ErrorPanel error={outcome.error} title="That run could not be loaded" />
      )}
    </div>
  );
}
