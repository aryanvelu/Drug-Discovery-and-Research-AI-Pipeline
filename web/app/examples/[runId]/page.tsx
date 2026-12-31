import Link from "next/link";
import { DemoNotice } from "@/components/DemoNotice";
import { ResultView } from "@/components/ResultView";
import { demoGalleryEntries, demoRunById, demoRunIds } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";
import { isRecord } from "@/lib/types";

/**
 * One sample, rendered by the same result view a live run uses.
 *
 * Like `/examples` itself this never asks `demoMode()`: the id it is given either names a committed
 * fixture or it does not, and that answer is the same in every deployment. It reaches no API and
 * attaches no key.
 *
 * The charts below are drawn by `components/Chart.tsx` from the spec in the fixture, so what a
 * visitor sees is the production chart layer over real `src/bioagents/viz/` output — not a picture of
 * a chart. That is also why the `excluded[]` discipline is visible here as behaviour rather than as
 * pixels: a withheld row gets no position and no series, and is listed with its reason instead.
 */

/** The agent's own name for the run, used as the result heading. */
function agentNameFrom(result: unknown): string {
  if (isRecord(result)) {
    const value = result["agent"];
    if (typeof value === "string" && value.length > 0) return value;
  }
  return "sample run";
}

/**
 * An id that is not one of the six.
 *
 * It lists the ids that do exist rather than calling `notFound()`. A 404 page would be correct and
 * useless: the person following a stale or mistyped link wants the gallery, and the gallery is six
 * links long, so showing them is cheaper than making them navigate back to find out.
 */
function UnknownExample({ runId }: { runId: string }) {
  const entries = demoGalleryEntries(DEMO_RUNS);

  return (
    <div className="mx-auto max-w-3xl px-5 py-12">
      <p className="eyebrow m-0">Examples</p>
      <h1 className="m-0 mt-2 text-2xl font-semibold">No example has that id</h1>

      <div className="notice notice-warn mt-6">
        <p className="m-0">
          There is no example run with the id <code className="font-mono text-[0.8125rem]">{runId}</code>.
          Nothing was looked up and nothing failed — this gallery holds exactly the{" "}
          {entries.length} fixtures below.
        </p>
      </div>

      <h2 className="m-0 mt-8 text-lg font-semibold">The examples that do exist</h2>
      <ul className="mt-4 list-none space-y-3 p-0">
        {entries.map((entry) => (
          <li key={entry.runId} className="card-flush p-4">
            <p className="m-0">
              <Link href={`/examples/${entry.runId}`} className="link font-medium">
                {entry.question || entry.runId}
              </Link>
            </p>
            <p className="m-0 mt-1 font-mono text-xs text-muted">{entry.runId}</p>
          </li>
        ))}
      </ul>

      <p className="m-0 mt-8">
        <Link href="/examples" className="link text-sm">
          Back to all examples
        </Link>
      </p>
    </div>
  );
}

export default async function ExampleRunPage({ params }: { params: Promise<{ runId: string }> }) {
  const { runId } = await params;
  const envelope = demoRunById(DEMO_RUNS, runId);

  if (!envelope) return <UnknownExample runId={runId} />;

  const agent = agentNameFrom(envelope.result);
  const question = isRecord(envelope.result) ? envelope.result["question"] : undefined;

  return (
    <div className="mx-auto max-w-5xl px-5 py-12">
      <header className="max-w-3xl">
        <p className="eyebrow m-0">Example &middot; {agent}</p>
        <h1 className="m-0 mt-2 text-2xl font-semibold tracking-tight sm:text-3xl">
          {typeof question === "string" && question.length > 0 ? question : runId}
        </h1>
        <p className="m-0 mt-3 text-sm text-muted">
          <Link href="/examples" className="link">
            All {demoRunIds(DEMO_RUNS).length} examples
          </Link>
        </p>
      </header>

      <div className="mt-6 max-w-3xl">
        <DemoNotice variant="inline" />
      </div>

      <div className="mt-8">
        <ResultView agent={agent} envelope={envelope} />
      </div>
    </div>
  );
}
