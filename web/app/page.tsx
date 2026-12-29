import { AgentRunner } from "@/components/AgentRunner";

/** The runner page. Nothing is prerendered from the API, so a new agent needs no redeploy. */
export const dynamic = "force-dynamic";

export default function HomePage() {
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
      <AgentRunner />
    </div>
  );
}
