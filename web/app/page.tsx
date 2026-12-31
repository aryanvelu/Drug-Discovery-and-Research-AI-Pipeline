import { AgentRunner } from "@/components/AgentRunner";
import { DemoNotice } from "@/components/DemoNotice";
import { demoMode, demoRunIndex } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";

/** The workbench page. Nothing is prerendered from the API, so a new agent needs no redeploy. */
export const dynamic = "force-dynamic";

/**
 * The workbench: a two-column working surface, catalogue on the left and canvas on the right.
 *
 * It is a server component so the demo decision is made once, on the server, and handed down as a
 * prop: there is no `NEXT_PUBLIC_DEMO_MODE` for the browser to disagree with the server about. In demo
 * mode it also hands down the sample runs, so the page can offer them as permalinks instead of
 * pretending a run is about to happen.
 *
 * The grid itself lives in `AgentRunner`, because the rail's contents come from the client-side
 * fetch of `GET /api/agents` and the two columns have to agree about which agent is selected. This
 * file keeps only what is a server decision: demo mode, and the page's `<h1>`-less chrome (the
 * heading belongs to the selected agent, so the canvas owns it).
 */
export default function HomePage() {
  const demo = demoMode().demo;
  const sampleRuns = demo ? demoRunIndex(DEMO_RUNS) : [];

  return (
    <>
      {demo ? (
        <div className="mx-auto max-w-[84rem] px-5 pt-6">
          <DemoNotice variant="inline" />
        </div>
      ) : null}
      <AgentRunner demo={demo} sampleRuns={sampleRuns} />
    </>
  );
}
