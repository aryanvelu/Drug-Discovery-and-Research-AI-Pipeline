import Link from "next/link";
import { AskBox } from "@/components/AskBox";

/** Nothing is prerendered: the question box talks to the live API on every visit. */
export const dynamic = "force-dynamic";

/**
 * The front door: a box to type a question into.
 *
 * There is no catalogue of agents here and no list of features. A researcher arrives with a question,
 * types it, and is answered; which of the agents did the work is something they are told afterwards,
 * not something they are made to decide first. The rail that lets someone pick an agent by hand is
 * still there, at `/advanced`, for the person who wants it.
 *
 * Who reaches this page: `/` is not an open path (see `lib/routes.ts`), so a visitor with no session
 * is sent to `/sign-in` by `proxy.ts` and never renders this component. Everyone who does reach it is
 * signed in, which is why there is no signed-out introduction to scroll past.
 */
export default function HomePage() {
  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-10 px-5 py-12 sm:py-16">
      <header>
        <h1 className="m-0 text-3xl font-semibold tracking-tight text-balance text-ink sm:text-4xl">
          What do you want to know?
        </h1>
        <p className="m-0 mt-3 max-w-2xl text-base leading-relaxed text-pretty text-muted">
          Ask about a gene, a variant, a target, a compound or a trial landscape. The question is
          routed to the agent that answers it from public biomedical data, and every claim comes back
          with the sources it cites.
        </p>
      </header>

      <AskBox />

      <nav aria-label="Elsewhere in Evidence Engine" className="border-t border-line pt-6">
        <ul className="m-0 flex list-none flex-wrap gap-x-6 gap-y-2 p-0 text-sm">
          <li>
            <Link href="/gallery" className="link">
              Recorded runs
            </Link>
          </li>
          <li>
            <Link href="/advanced" className="link">
              Pick an agent yourself
            </Link>
          </li>
          <li>
            <Link href="/about" className="link">
              How it works
            </Link>
          </li>
        </ul>
      </nav>
    </div>
  );
}
