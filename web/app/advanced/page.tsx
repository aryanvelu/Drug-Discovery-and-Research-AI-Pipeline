import type { Metadata } from "next";
import Link from "next/link";
import { AgentRunner } from "@/components/AgentRunner";

/** Nothing is prerendered from the API, so a new agent needs no redeploy. */
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "Pick an agent — Evidence Engine",
  description:
    "Choose one agent of the fleet by hand and fill in the form its own published schema generates.",
};

/**
 * The agent rail: every agent, its form built from the schema the API publishes, and its result.
 *
 * This is the surface for someone who already knows which agent they want — or whose question needs
 * an input the question box will not invent, such as a gene symbol alongside the question. The front
 * door is `/`, where nobody has to know that the fleet exists.
 *
 * `?agent=<name>` opens on that agent. It is passed to `AgentRunner` as its initial selection and
 * checked there against the list the API returns, so a name that is not an agent simply leaves the
 * rail on its first entry.
 */
export default async function AdvancedPage({
  searchParams,
}: {
  searchParams: Promise<{ agent?: string | string[] }>;
}) {
  const { agent } = await searchParams;
  const initialAgent = Array.isArray(agent) ? agent[0] : agent;

  return (
    <>
      <section className="border-b border-[color:var(--color-line)]">
        <div className="mx-auto max-w-[84rem] px-5 py-8">
          <h1 className="m-0 text-2xl font-semibold tracking-tight text-ink">Pick an agent</h1>
          <p className="m-0 mt-2 max-w-2xl text-sm leading-relaxed text-muted">
            One agent at a time, with the inputs its own published schema asks for. If you would
            rather just ask a question,{" "}
            <Link href="/" className="link">
              start there instead
            </Link>
            .
          </p>
        </div>
      </section>
      <AgentRunner {...(initialAgent ? { initialAgent } : {})} />
    </>
  );
}
