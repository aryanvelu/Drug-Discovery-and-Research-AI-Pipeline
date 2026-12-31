import Link from "next/link";
import { DemoNotice } from "@/components/DemoNotice";
import { demoGalleryEntries, type DemoGalleryEntry } from "@/lib/demo";
import { DEMO_AGENTS, DEMO_RUNS } from "@/lib/demo-data";

/**
 * `/examples` — the sample gallery, and the only place in this app that mentions samples.
 *
 * **It deliberately never calls `demoMode()`.** That is not an omission; it is the design. The page
 * renders committed JSON that ships in the bundle, so it works identically on the $0 deployment and
 * on a deployment with a live backend, and neither visitor is shown the other's framing: an employer
 * following a link gets the gallery, a researcher at the workbench never sees a word about fixtures.
 * A `demoMode()` call here could only make the page lie in one of the two modes.
 *
 * It reaches no API, attaches no key and can spend nothing, which is why `lib/session.ts` lists it as
 * an open path alongside `/api/health`. `tests/routes-guarded.test.ts` asserts the no-`callApi`,
 * no-`BIOAGENTS_API_KEY` half of that claim structurally, so it stays true rather than being merely
 * stated here.
 */

// No counts in the description: the page itself counts the fixtures it renders, and a number
// hardcoded here would be the first thing to go stale when a seventh builder is added.
export const metadata = {
  title: "Examples — Evidence Engine",
  description:
    "Fixture-derived examples of the pipeline's output shape, with their claims, their dropped " +
    "claims and the rows the chart builders refused to plot.",
};

/** The agent descriptions as the API itself publishes them, so no description is written twice. */
function describeAgent(name: string): string {
  for (const agent of DEMO_AGENTS.agents) {
    if (agent.name === name) return typeof agent.description === "string" ? agent.description : "";
  }
  return "";
}

/** `stacked_bar` is the spec's own word for the kind; a reader wants it spelled as English. */
function kindLabel(kind: string): string {
  return kind.replace(/_/g, " ");
}

function ExampleCard({ entry }: { entry: DemoGalleryEntry }) {
  const description = describeAgent(entry.agent);

  return (
    <li className="card flex flex-col p-5">
      <p className="eyebrow m-0">{entry.agent}</p>

      <h3 className="m-0 mt-1.5 text-base font-semibold text-balance">
        <Link
          href={`/examples/${entry.runId}`}
          className="text-ink no-underline hover:text-brand-700 hover:underline"
        >
          {/* The question is the honest title: it is what the sample was built to answer. */}
          {entry.question || entry.runId}
        </Link>
      </h3>

      {description ? <p className="m-0 mt-2 text-sm text-muted">{description}</p> : null}

      <dl className="m-0 mt-4 flex flex-col gap-3 border-t border-[color:var(--color-line)] pt-4">
        {entry.charts.map((chart) => (
          <div key={chart.title}>
            <dt className="m-0 text-sm font-medium text-ink">{chart.title}</dt>
            <dd className="m-0 mt-0.5 text-xs text-muted">
              {kindLabel(chart.kind)} &middot; {chart.plotted} plotted{" "}
              {chart.plotted === 1 ? "point" : "points"} &middot;{" "}
              {chart.excluded === 0 ? "nothing excluded" : `${chart.excluded} excluded`}
            </dd>
          </div>
        ))}
      </dl>

      <p className="m-0 mt-4 flex flex-wrap gap-2 pt-1">
        <span className="pill border-[color:var(--color-line-strong)] bg-page text-muted">
          {entry.claims} verified {entry.claims === 1 ? "claim" : "claims"}
        </span>
        <span className="pill border-[color:var(--color-line-strong)] bg-page text-muted">
          {entry.dropped} dropped
        </span>
      </p>

      <p className="m-0 mt-4 pt-1">
        <Link href={`/examples/${entry.runId}`} className="link text-sm font-medium">
          Open this example
        </Link>
      </p>
    </li>
  );
}

export default function ExamplesPage() {
  const entries = demoGalleryEntries(DEMO_RUNS);
  const chartCount = entries.reduce((total, entry) => total + entry.charts.length, 0);

  return (
    <div className="mx-auto max-w-[84rem] px-5 py-12">
      <header className="max-w-3xl">
        <p className="eyebrow m-0">Examples</p>
        <h1 className="m-0 mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
          What the pipeline&rsquo;s output looks like
        </h1>
        {/* Both counts are derived from the fixture file, never written down: this is the one page
            whose whole purpose is to say truthfully what these outputs are, so a number that could
            go stale has no business on it. */}
        <p className="m-0 mt-4 text-base text-muted">
          There are {entries.length} examples here, carrying {chartCount} charts between them — each
          with the claims that were verified, the claims that were dropped, and the rows the chart
          builders refused to plot. Nothing here was run on demand.
        </p>
      </header>

      <div className="mt-8 max-w-3xl">
        <DemoNotice variant="banner" />
      </div>

      {/* h2 is here so the heading levels run 1-2-3 and never skip: each card's title is an h3. */}
      <section aria-labelledby="examples-list-heading" className="mt-12">
        <h2 id="examples-list-heading" className="m-0 text-lg font-semibold">
          The examples
        </h2>
        <ul className="mt-5 grid list-none grid-cols-1 gap-5 p-0 md:grid-cols-2 xl:grid-cols-3">
          {entries.map((entry) => (
            <ExampleCard key={entry.runId} entry={entry} />
          ))}
        </ul>
      </section>

      <p className="m-0 mt-10 max-w-3xl text-sm text-muted">
        To see how the pipeline produces this,{" "}
        <Link href="/about" className="link">
          read how it works
        </Link>
        .
      </p>
    </div>
  );
}
