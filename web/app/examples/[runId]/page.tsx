import Link from "next/link";
import { DemoNotice } from "@/components/DemoNotice";
import { ResultView } from "@/components/ResultView";
import { demoGalleryEntries, demoRunById, type DemoGalleryEntry } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";
import { isRecord } from "@/lib/types";

/**
 * One sample, rendered by the same result view a live run uses.
 *
 * Like `/examples` itself this never asks `demoMode()`: the id it is given either names a committed
 * fixture or it does not, and that answer is the same in every deployment. It reaches no API and
 * attaches no key.
 *
 * The charts below are drawn by `components/Figure.tsx` from the spec in the fixture, so what a
 * visitor sees is the production chart layer over real `src/bioagents/viz/` output — not a picture of
 * a chart. That is also why the `excluded[]` discipline is visible here as behaviour rather than as
 * pixels: a withheld row gets no position and no series, and is listed with its reason instead.
 *
 * **The page reads as one figure in a set, not as an isolated permalink.** A reader who opens the
 * third example should be able to reach the fourth without going back to the index, so the header
 * carries a switcher across every example and the foot carries previous/next. Both are built from
 * `demoGalleryEntries(DEMO_RUNS)` — the same ordered list the gallery renders — so this page can
 * never offer a neighbour that does not exist or label one with a question it does not ask.
 */

/** The agent's own name for the run, used as the result heading. */
function agentNameFrom(result: unknown): string {
  if (isRecord(result)) {
    const value = result["agent"];
    if (typeof value === "string" && value.length > 0) return value;
  }
  return "sample run";
}

/** The label a neighbour link shows: the question the run was built to answer, else its id. */
function titleOf(entry: DemoGalleryEntry): string {
  return entry.question || entry.runId;
}

/**
 * The row of every example, with this one marked.
 *
 * The current entry is a `span`, not a self-link: a link to the page you are already on is a tab
 * stop that goes nowhere. It carries `aria-current="page"` and a visually hidden "current example",
 * so the marking survives both greyscale and a screen reader — the fill is never the only signal.
 */
function ExampleSwitcher({
  entries,
  currentRunId,
}: {
  entries: readonly DemoGalleryEntry[];
  currentRunId: string;
}) {
  return (
    <nav aria-label="All examples">
      <ul className="m-0 flex list-none flex-wrap gap-2 p-0">
        {entries.map((entry) => {
          const label = entry.agent || entry.runId;
          if (entry.runId === currentRunId) {
            return (
              <li key={entry.runId}>
                <span
                  aria-current="page"
                  className="pill border-brand-600 bg-brand-600 text-white"
                >
                  {label}
                  <span className="visually-hidden"> (current example)</span>
                </span>
              </li>
            );
          }
          return (
            <li key={entry.runId}>
              <Link
                href={`/examples/${entry.runId}`}
                className="pill border-[color:var(--color-line-strong)] bg-surface text-muted no-underline hover:border-brand-300 hover:bg-brand-50 hover:text-brand-700"
              >
                {label}
                <span className="visually-hidden">: {titleOf(entry)}</span>
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

/** Previous and next, by the gallery's own order. Absent at the ends rather than disabled. */
function NeighbourNav({
  previous,
  next,
}: {
  previous: DemoGalleryEntry | undefined;
  next: DemoGalleryEntry | undefined;
}) {
  if (!previous && !next) return null;

  return (
    <nav aria-label="Other examples" className="mt-12 border-t border-[color:var(--color-line)] pt-8">
      <ul className="m-0 grid list-none gap-4 p-0 sm:grid-cols-2">
        {previous ? (
          <li className="min-w-0">
            <Link
              href={`/examples/${previous.runId}`}
              className="card-flush block h-full p-4 no-underline transition-colors duration-150 hover:border-brand-300 hover:bg-brand-50"
            >
              <span className="eyebrow block">
                <span aria-hidden="true">&larr; </span>Previous example
              </span>
              <span className="mt-1.5 block text-sm font-semibold text-ink text-balance">
                {titleOf(previous)}
              </span>
            </Link>
          </li>
        ) : null}

        {next ? (
          <li className={`min-w-0 sm:text-right ${previous ? "" : "sm:col-start-2"}`}>
            <Link
              href={`/examples/${next.runId}`}
              className="card-flush block h-full p-4 no-underline transition-colors duration-150 hover:border-brand-300 hover:bg-brand-50"
            >
              <span className="eyebrow block">
                Next example<span aria-hidden="true"> &rarr;</span>
              </span>
              <span className="mt-1.5 block text-sm font-semibold text-ink text-balance">
                {titleOf(next)}
              </span>
            </Link>
          </li>
        ) : null}
      </ul>
    </nav>
  );
}

/**
 * An id that names no fixture.
 *
 * It lists the ids that do exist rather than calling `notFound()`. A 404 page would be correct and
 * useless: the person following a stale or mistyped link wants the gallery, and the gallery is a
 * handful of links long, so showing them is cheaper than making them navigate back to find out.
 */
function UnknownExample({ runId }: { runId: string }) {
  const entries = demoGalleryEntries(DEMO_RUNS);

  return (
    <div className="mx-auto max-w-3xl px-5 py-12">
      <p className="eyebrow m-0">Examples</p>
      <h1 className="m-0 mt-2 text-2xl font-semibold tracking-tight">No example has that id</h1>

      <div className="notice notice-warn mt-6">
        <p className="m-0">
          There is no example run with the id{" "}
          <code className="font-mono text-[0.8125rem] break-all">{runId}</code>. Nothing was looked
          up and nothing failed — this gallery holds exactly the {entries.length} fixtures below.
        </p>
      </div>

      <h2 className="m-0 mt-10 text-lg font-semibold">The examples that do exist</h2>
      <ul className="mt-4 list-none space-y-3 p-0">
        {entries.map((entry) => (
          <li key={entry.runId} className="card-flush p-4">
            <p className="m-0">
              <Link href={`/examples/${entry.runId}`} className="link font-medium">
                {titleOf(entry)}
              </Link>
            </p>
            <p className="m-0 mt-1 font-mono text-xs break-all text-muted">{entry.runId}</p>
          </li>
        ))}
      </ul>

      <div className="mt-8">
        <DemoNotice variant="inline" />
      </div>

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
  const heading = typeof question === "string" && question.length > 0 ? question : runId;

  // The gallery's own order, so "example 3 of 6" and the neighbours agree with the index page.
  const entries = demoGalleryEntries(DEMO_RUNS);
  const position = entries.findIndex((entry) => entry.runId === runId);
  const previous = position > 0 ? entries[position - 1] : undefined;
  const next = position >= 0 ? entries[position + 1] : undefined;

  return (
    <div>
      {/* ------------------------------------------------------------------ header */}
      <header className="grid-backdrop border-b border-[color:var(--color-line)]">
        <div className="mx-auto max-w-5xl px-5 py-10 sm:py-14">
          <p className="m-0">
            <Link href="/examples" className="link text-sm">
              <span aria-hidden="true">&larr; </span>All examples
            </Link>
          </p>

          <p className="eyebrow m-0 mt-5">
            {agent}
            {position >= 0 ? (
              <>
                {" "}
                &middot; Example {position + 1} of {entries.length}
              </>
            ) : null}
          </p>
          <h1 className="m-0 mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">{heading}</h1>
          <p className="m-0 mt-4 font-mono text-xs break-all text-muted">
            <span className="visually-hidden">Run id: </span>
            {runId}
          </p>

          <div className="mt-7">
            <ExampleSwitcher entries={entries} currentRunId={runId} />
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-5xl px-5 py-10 sm:py-12">
        <div className="max-w-3xl">
          <DemoNotice variant="inline" />
        </div>

        <div className="mt-8">
          <ResultView agent={agent} envelope={envelope} />
        </div>

        <NeighbourNav previous={previous} next={next} />
      </div>
    </div>
  );
}
