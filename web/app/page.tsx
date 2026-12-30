import { AgentRunner } from "@/components/AgentRunner";
import { DemoNotice } from "@/components/DemoNotice";
import { demoMode, demoRunIndex } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";

/** The runner page. Nothing is prerendered from the API, so a new agent needs no redeploy. */
export const dynamic = "force-dynamic";

/**
 * The runner.
 *
 * It is a server component so the demo decision is made once, on the server, and handed down as a
 * prop: there is no `NEXT_PUBLIC_DEMO_MODE` for the browser to disagree with the server about. In demo
 * mode it also hands down the sample runs, so the page can offer them as permalinks instead of
 * pretending a run is about to happen.
 */
export default function HomePage() {
  const demo = demoMode().demo;
  const sampleRuns = demo ? demoRunIndex(DEMO_RUNS) : [];

  return (
    <div className="flex flex-col gap-6">
      <section>
        <h1 className="m-0 text-xl font-semibold">Run a research agent</h1>
        <p className="m-0 mt-1 max-w-3xl text-sm text-[color:var(--muted)]">
          The agents answer from retrieved sources only. Each claim is shown with the numbered
          references it cites, each fact with its evidence tier, and every claim the pipeline
          discarded is listed with the reason it was discarded.
        </p>
      </section>
      {demo ? <DemoNotice variant="inline" /> : null}
      <AgentRunner demo={demo} sampleRuns={sampleRuns} />
    </div>
  );
}
