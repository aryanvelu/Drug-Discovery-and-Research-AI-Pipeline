import Link from "next/link";
import { AgentRunner } from "@/components/AgentRunner";
import { DemoNotice } from "@/components/DemoNotice";
import { demoGalleryEntries, demoMode } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";

/** The workbench page. Nothing is prerendered from the API, so a new agent needs no redeploy. */
export const dynamic = "force-dynamic";

/**
 * The workbench: a two-column working surface, catalogue on the left and canvas on the right.
 *
 * It is a server component so the demo decision is made once, on the server, and handed down as a
 * prop: there is no `NEXT_PUBLIC_DEMO_MODE` for the browser to disagree with the server about. In demo
 * mode it also hands down the sample runs, so the page can offer them as permalinks instead of
 * pretending a run is about to happen — and so the canvas can open on an agent that actually has one.
 *
 * The grid itself lives in `AgentRunner`, because the rail's contents come from the client-side
 * fetch of `GET /api/agents` and the two columns have to agree about which agent is selected. This
 * file keeps only what is a server decision: demo mode, and the page's `<h1>`-less chrome (the
 * heading belongs to the selected agent, so the canvas owns it).
 *
 * ---
 *
 * **Who sees this page with no session, and what they are shown.**
 *
 * This was decided by reading `middleware.ts` and `lib/session.ts` rather than by guessing, because
 * the answer is narrower than it looks:
 *
 *  * `middleware.ts` matches everything except Next's static output, so a browser navigation to `/`
 *    goes through it.
 *  * With demo mode **off**, the middleware calls `authorize({pathname: "/"})`. `isOpenPath("/")` is
 *    false — `/` is not in `OPEN_PATHS`, which holds `/api/health`, the two auth routes, `/login`,
 *    `/about` and `/examples` — so a request with no valid session cookie is **redirected to
 *    `/login`** (the non-API branch of the refusal). Whether the deployment is unconfigured or merely
 *    unauthenticated, the visitor never reaches this component.
 *  * With demo mode **on**, the middleware returns `NextResponse.next()` before it asks anything, so
 *    every visitor reaches this page, and none of them is signed in: `app/layout.tsx` hands the header
 *    `signedIn: false` unconditionally in demo mode, because there is nothing to sign in to.
 *
 * So "a visitor with no session" and "a visitor to the demo deployment" are the same person, and the
 * live deployment has no signed-out state for `/` at all. The landing introduction below is therefore
 * keyed on demo mode, and `/` is **not** given a session check of its own: on a live deployment such a
 * check could only ever read "signed in", and a branch that cannot run is a branch nobody maintains.
 * The introduction is what a stranger needs — what this surface is, that it costs nothing, and the two
 * other places worth going — and a researcher who signed in to do work is not made to scroll past it.
 */
export default function HomePage() {
  const demo = demoMode().demo;
  /**
   * The sample runs, each carrying the question it was built to answer.
   *
   * The question comes along because the canvas uses it to fill the form, so the demo's primary
   * button works on the first click instead of answering with "This field is required" — see
   * `AgentRunner`. It is read from `demoGalleryEntries`, which reads it off the fixture, so the value
   * shown in the form is the one the recorded output actually answers and not a plausible sentence
   * this UI wrote.
   */
  const sampleRuns = demo
    ? demoGalleryEntries(DEMO_RUNS).map((entry) => ({
        runId: entry.runId,
        agent: entry.agent,
        question: entry.question,
      }))
    : [];

  return (
    <>
      {demo ? (
        // No heading element: the page's one `<h1>` is the selected agent's, down in the canvas, and
        // a second one here would put two competing titles on the screen. An `aria-label` names the
        // region instead, so it is still reachable as a landmark.
        <section
          aria-label="About this demonstration"
          className="grid-backdrop border-b border-[color:var(--color-line)]"
        >
          <div className="mx-auto max-w-[84rem] px-5 py-10 sm:py-12">
            <div className="max-w-3xl">
              <p className="eyebrow m-0">Open demonstration · nothing is charged</p>
              <p className="m-0 mt-3 text-xl leading-relaxed text-pretty text-ink sm:text-2xl sm:leading-relaxed">
                This is the working surface. Pick a research agent, read the form its own published
                schema generates, and open its output — with the sources every claim cites, the
                evidence tier on every fact, and the claims the pipeline threw away.
              </p>
              <p className="m-0 mt-5 flex flex-wrap gap-3">
                <Link href="/examples" className="btn btn-secondary no-underline">
                  Browse every sample output
                </Link>
                <Link href="/about" className="btn btn-ghost no-underline">
                  How it works
                </Link>
              </p>
              <div className="mt-6 max-w-2xl">
                <DemoNotice variant="inline" />
              </div>
            </div>
          </div>
        </section>
      ) : null}
      <AgentRunner demo={demo} sampleRuns={sampleRuns} />
    </>
  );
}
