import Link from "next/link";
import { DemoNotice } from "@/components/DemoNotice";
import { TierBadge } from "@/components/TierBadge";
import { demoGalleryEntries, demoRunById, type DemoGalleryEntry } from "@/lib/demo";
import { DEMO_AGENTS, DEMO_RUNS } from "@/lib/demo-data";
import { isArray, isClaim, isRecord } from "@/lib/types";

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
 *
 * **Every number on this page is counted from `web/demo/runs.json` at render time.** Nothing is
 * written down, not in the copy, not in the metadata and not in a constant — this is the one page
 * whose whole purpose is to say truthfully what these outputs are, so a figure that could go stale
 * has no business on it. That rule is what shapes the layout: the hero's figures and each card's
 * metric row are the counts themselves, promoted out of the small grey text they used to hide in.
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

/**
 * The evidence tiers carried by the claims this run **kept**, de-duplicated, in payload order.
 *
 * Read from the same `result.claims` array `demoGalleryEntries` counts, so the badge and the "claims
 * kept" figure on a card can never describe different sets of claims. Deliberately not read from the
 * whole payload: every fixture's *dropped* claim is literature-tier, so a walk of the payload would
 * put a "Literature" badge on cards whose only literature claim was the one that failed.
 */
function keptTiers(runId: string): string[] {
  const envelope = demoRunById(DEMO_RUNS, runId);
  const result = envelope?.result;
  if (!isRecord(result)) return [];
  const raw = result["claims"];
  const tiers: string[] = [];
  for (const claim of isArray(raw) ? raw : []) {
    if (!isClaim(claim)) continue;
    const tier = claim["evidence_tier"];
    if (typeof tier === "string" && tier.trim().length > 0 && !tiers.includes(tier)) {
      tiers.push(tier);
    }
  }
  return tiers;
}

/**
 * A 20x20 mark for a chart kind, drawn here rather than imported from an icon set.
 *
 * It exists for one reason: a reader scanning six cards could not tell a trials landscape from a
 * docking run at a glance. The mark is a picture of the chart kind the fixture itself declares — a
 * run with two charts shows two marks — so it carries no information the data did not send. It is
 * `aria-hidden` and purely redundant: every card also spells the kind out in words underneath, so
 * nothing here is the only carrier of its meaning.
 */
function ChartKindMark({ kind }: { kind: string }) {
  const shape = (() => {
    switch (kind) {
      case "bar":
        return (
          <>
            <rect x="3" y="11" width="3.5" height="6" />
            <rect x="8.25" y="6" width="3.5" height="11" />
            <rect x="13.5" y="8.5" width="3.5" height="8.5" />
          </>
        );
      case "barh":
        return (
          <>
            <rect x="3" y="4" width="11" height="3.5" />
            <rect x="3" y="9.25" width="14" height="3.5" />
            <rect x="3" y="14.5" width="7" height="3.5" />
          </>
        );
      case "stacked_bar":
        return (
          <>
            <rect x="4" y="9" width="4.5" height="8" />
            <rect x="4" y="4.5" width="4.5" height="3.5" fillOpacity="0.45" />
            <rect x="11.5" y="11.5" width="4.5" height="5.5" />
            <rect x="11.5" y="6" width="4.5" height="4.5" fillOpacity="0.45" />
          </>
        );
      case "scatter":
        return (
          <>
            <circle cx="5" cy="14.5" r="1.9" />
            <circle cx="9.5" cy="8.5" r="1.9" />
            <circle cx="14.5" cy="11.5" r="1.9" />
            <circle cx="16" cy="5" r="1.9" />
          </>
        );
      case "dot":
        return (
          <>
            <rect x="3" y="9.4" width="14" height="1.2" fillOpacity="0.5" />
            <circle cx="6" cy="10" r="2.2" />
            <circle cx="11.5" cy="10" r="2.2" />
            <circle cx="16" cy="10" r="2.2" />
          </>
        );
      default:
        return <rect x="3.5" y="3.5" width="13" height="13" rx="2.5" fillOpacity="0.35" />;
    }
  })();

  return (
    <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false" className="size-5 fill-current">
      {shape}
    </svg>
  );
}

/**
 * One counted figure. The number renders above its label (`flex-col-reverse`) while the DOM keeps
 * `dt` before `dd`, so the reading order a screen reader gets is still label-then-value.
 */
function Figure({
  label,
  value,
  size = "card",
}: {
  label: string;
  value: number;
  size?: "card" | "hero";
}) {
  return (
    <div className="flex min-w-0 flex-col-reverse">
      <dt className="m-0 text-[0.6875rem] font-semibold uppercase tracking-[0.07em] text-muted">
        {label}
      </dt>
      <dd
        className={`m-0 font-semibold tabular-nums text-ink ${
          size === "hero" ? "text-3xl tracking-tight" : "text-xl"
        }`}
      >
        {value}
      </dd>
    </div>
  );
}

/**
 * One card.
 *
 * The whole card is one link, not three. It used to carry the title and an "Open this example" line
 * pointing at the same href, which gave a keyboard user two tab stops to one destination and a
 * screen-reader user the same page announced twice. The title's anchor is stretched over the card
 * with `after:absolute after:inset-0`, so the click target is the card and the tab stop is one.
 */
function ExampleCard({ entry }: { entry: DemoGalleryEntry }) {
  const description = describeAgent(entry.agent);
  const tiers = keptTiers(entry.runId);
  const withheld = entry.charts.reduce((total, chart) => total + chart.excluded, 0);

  return (
    <li className="card relative flex flex-col p-5 transition-shadow duration-150 hover:shadow-lift">
      <div className="flex items-start justify-between gap-3">
        <p className="eyebrow m-0">{entry.agent}</p>
        <span className="flex shrink-0 gap-1.5 text-faint">
          {entry.charts.map((chart, index) => (
            <ChartKindMark key={`${chart.title}-${index}`} kind={chart.kind} />
          ))}
        </span>
      </div>

      <h3 className="m-0 mt-2 text-[1.0625rem] font-semibold leading-snug text-balance">
        <Link
          href={`/examples/${entry.runId}`}
          className="text-ink no-underline after:absolute after:inset-0 hover:text-brand-700 hover:underline"
        >
          {/* The question is the honest title: it is what the sample was built to answer. */}
          {entry.question || entry.runId}
        </Link>
      </h3>

      {description ? (
        <p className="m-0 mt-2 text-sm leading-relaxed text-muted">{description}</p>
      ) : null}

      {tiers.length > 0 ? (
        <p className="m-0 mt-3 flex flex-wrap gap-1.5">
          {tiers.map((tier) => (
            <TierBadge key={tier} tier={tier} />
          ))}
        </p>
      ) : null}

      <ul className="m-0 mt-4 mb-4 list-none space-y-2 border-t border-[color:var(--color-line)] p-0 pt-4">
        {entry.charts.map((chart) => (
          <li key={chart.title} className="min-w-0">
            <p className="m-0 text-sm font-medium text-ink">{chart.title}</p>
            <p className="m-0 mt-0.5 text-xs text-muted">
              {kindLabel(chart.kind)} &middot; {chart.plotted} plotted{" "}
              {chart.plotted === 1 ? "point" : "points"}
            </p>
          </li>
        ))}
      </ul>

      {/* The metric row sits last and is pushed to the bottom, so it lines up across the grid and a
          reader can compare cards down a column instead of hunting for the numbers in each. */}
      <dl className="m-0 mt-auto grid grid-cols-3 gap-x-3 gap-y-1 border-t border-[color:var(--color-line)] pt-4">
        <Figure label="Kept" value={entry.claims} />
        <Figure label="Dropped" value={entry.dropped} />
        <Figure label="Withheld" value={withheld} />
      </dl>

      <p className="m-0 mt-3 font-mono text-xs break-all text-muted">{entry.runId}</p>
    </li>
  );
}

export default function ExamplesPage() {
  const entries = demoGalleryEntries(DEMO_RUNS);

  // Every figure in the hero is a sum over the cards below it, computed here, from the file.
  const chartCount = entries.reduce((total, entry) => total + entry.charts.length, 0);
  const keptCount = entries.reduce((total, entry) => total + entry.claims, 0);
  const droppedCount = entries.reduce((total, entry) => total + entry.dropped, 0);
  const withheldCount = entries.reduce(
    (total, entry) => total + entry.charts.reduce((sum, chart) => sum + chart.excluded, 0),
    0,
  );

  return (
    <div>
      {/* ------------------------------------------------------------------ hero */}
      <section className="grid-backdrop border-b border-[color:var(--color-line)]">
        <div className="mx-auto max-w-[84rem] px-5 py-14 sm:py-20">
          <div className="max-w-3xl">
            <p className="eyebrow m-0">Example output</p>
            <h1 className="m-0 mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">
              Finished results, and what the pipeline refused to keep
            </h1>
            <p className="m-0 mt-5 text-lg leading-relaxed text-muted">
              Each example below is one agent&rsquo;s output, opened in the same view a live run
              uses. It carries the claims that passed verification with the numbered references each
              one cites, the claims that were dropped with the reason each failed, and the rows the
              chart builders refused to plot. Nothing here was run on demand.
            </p>
            <p className="m-0 mt-6">
              <Link href="/about" className="btn btn-secondary no-underline">
                How a result is produced
              </Link>
            </p>
          </div>

          <dl className="m-0 mt-10 grid max-w-4xl grid-cols-2 gap-x-5 gap-y-6 border-t border-[color:var(--color-line-strong)] pt-7 sm:grid-cols-3 lg:grid-cols-5">
            <Figure label="Examples" value={entries.length} size="hero" />
            <Figure label="Charts" value={chartCount} size="hero" />
            <Figure label="Claims kept" value={keptCount} size="hero" />
            <Figure label="Claims dropped" value={droppedCount} size="hero" />
            <Figure label="Rows withheld" value={withheldCount} size="hero" />
          </dl>
          <p className="m-0 mt-4 max-w-3xl text-sm text-muted">
            Counted from the committed fixture file when this page rendered, never written down. A
            dropped claim and a withheld row are results in their own right: they are what the
            verification and the chart builders would not let through.
          </p>
        </div>
      </section>

      <div className="mx-auto max-w-[84rem] px-5">
        <div className="mt-10 max-w-3xl">
          <DemoNotice variant="banner" />
        </div>

        {/* h2 is here so the heading levels run 1-2-3 and never skip: each card's title is an h3. */}
        <section aria-labelledby="examples-list-heading" className="py-14">
          <h2 id="examples-list-heading" className="m-0 text-2xl font-semibold tracking-tight">
            The examples
          </h2>
          <p className="m-0 mt-3 max-w-2xl text-base text-muted">
            One card per run. The mark beside each agent&rsquo;s name draws the kind of chart that
            run produced, and the figures along the bottom are its kept claims, its dropped claims
            and the chart rows it withheld.
          </p>

          <ul className="mt-8 grid list-none grid-cols-1 gap-5 p-0 md:grid-cols-2 xl:grid-cols-3">
            {entries.map((entry) => (
              <ExampleCard key={entry.runId} entry={entry} />
            ))}
          </ul>

          <p className="m-0 mt-10 max-w-3xl text-sm text-muted">
            To see how the pipeline produces this,{" "}
            <Link href="/about" className="link">
              read how it works
            </Link>
            .
          </p>
        </section>
      </div>
    </div>
  );
}
