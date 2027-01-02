import { auth } from "@clerk/nextjs/server";
import Link from "next/link";
import { ErrorPanel } from "@/components/ErrorPanel";
import { ResultView } from "@/components/ResultView";
import { callApi } from "@/lib/server-api";
import { isRecord } from "@/lib/types";

/**
 * The permalink for one run: `/runs/<run_id>`.
 *
 * Rendered on the server, so the fetch to `GET /v1/runs/{run_id}` happens with the API key in the
 * server's environment and the page the browser receives contains the result and no credential.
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

export default async function RunPage({ params }: { params: Promise<{ runId: string }> }) {
  const { runId } = await params;

  // The caller's own token, or the page finds nothing. A run started from the UI is filed under the
  // person who started it, and the API's machine key on its own only matches runs with no owner, so
  // a read without the token answers "no such run" for every run this permalink is ever given. The
  // path requires an account (`lib/routes.ts`), so there is a session here; if Clerk will not mint a
  // token the call still goes out and the API's own refusal is what the page shows.
  const { getToken } = await auth();
  const userToken = await getToken();

  const outcome = await callApi({
    method: "GET",
    path: `/v1/runs/${encodeURIComponent(runId)}`,
    timeoutMs: 30_000,
    userToken,
  });

  const agent = outcome.ok ? agentNameFrom(outcome.envelope.result) : "";
  const status = outcome.ok ? outcome.envelope.status : "";

  return (
    <div className="mx-auto flex max-w-[84rem] flex-col gap-8 px-5 py-10">
      {/* A document header, not a page title: the run id is the identifier, so it is set in mono and
          the agent and status stand beside it as the other two facts that identify the record. */}
      <header className="border-b border-line pb-6">
        <p className="eyebrow m-0">Recorded run</p>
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
          A recorded run, shown with its citations, dropped claims, evidence tiers and cost.{" "}
          <Link href="/" className="link">
            Ask another question
          </Link>
          .
        </p>
      </header>

      {outcome.ok ? (
        <ResultView agent={agent || "recorded run"} envelope={outcome.envelope} />
      ) : (
        <ErrorPanel
          error={outcome.error}
          title="That run could not be loaded"
        />
      )}
    </div>
  );
}
