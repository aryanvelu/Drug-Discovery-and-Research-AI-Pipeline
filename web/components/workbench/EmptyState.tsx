"use client";

import type { FormExample } from "./examples";

/**
 * What the canvas holds before anything has been run — which is what a first-time visitor spends
 * most of their time looking at, so it says what will appear here rather than sitting blank.
 *
 * **It no longer repeats the agent's purpose.** The canvas header directly above now renders the
 * agent's published description at full size, and the same sentence twice on one screen read as a
 * page that had nothing to say. What is left is the part the header cannot carry: the three things
 * every result comes back with. Each is behaviour this pipeline enforces in code (verified citations,
 * a mandatory evidence tier, dropped claims shown with their reason), not a marketing claim, and no
 * number appears here at all — the counts on a result are counted from the result.
 *
 * The example chips come from `examplesFor`, which reads the `e.g.` clauses out of the schema the
 * service published. When that yields nothing, **this renders no example block at all.** Inventing
 * a plausible-looking gene/disease pair to fill the space would be making a biological claim, and a
 * wrong example is worse than none. Each chip is labelled with the field it fills and the value it
 * fills it with, so clicking it can hold no surprise.
 */

/** The three guarantees a result carries. Prose only: there is not a number in this list. */
const WHAT_A_RESULT_CARRIES: readonly { term: string; detail: React.ReactNode }[] = [
  {
    term: "Claims, with their references",
    detail:
      "Every claim that survives verification is shown with the numbered sources it cites, linked by DOI where there is one.",
  },
  {
    term: "An evidence tier on every fact",
    detail: (
      <>
        <span className="font-mono text-xs">literature</span>,{" "}
        <span className="font-mono text-xs">database</span> or{" "}
        <span className="font-mono text-xs">computational_prediction</span> — a prediction is never
        presented as an established result.
      </>
    ),
  },
  {
    term: "The claims that were dropped",
    detail:
      "A claim that fails a citation or quote check is discarded, and listed under the kept ones with the check it failed.",
  },
];

export function EmptyState({
  agentName,
  examples,
  disabled,
  onApply,
}: {
  agentName: string;
  examples: readonly FormExample[];
  /** True when nothing can be run for this agent here, so filling the form would be a dead end. */
  disabled: boolean;
  onApply: (example: FormExample) => void;
}) {
  return (
    <section aria-labelledby="empty-heading" className="card p-6 sm:p-8">
      <p className="eyebrow m-0">No run yet</p>
      <h2
        id="empty-heading"
        className="m-0 mt-2 text-xl font-semibold tracking-tight text-ink sm:text-2xl"
      >
        What comes back, and what it carries
      </h2>
      <p className="m-0 mt-2.5 max-w-2xl text-sm leading-relaxed text-muted">
        A run answers only from retrieved sources; if nothing relevant is retrieved it says so instead
        of guessing. The result for <span className="font-mono text-[0.8125rem]">{agentName}</span>{" "}
        will appear in this column.
      </p>

      <dl className="m-0 mt-6 grid gap-5 border-t border-[color:var(--color-line)] pt-5 sm:grid-cols-3 sm:gap-6">
        {WHAT_A_RESULT_CARRIES.map((item) => (
          <div key={item.term} className="min-w-0">
            <dt className="m-0 text-sm font-semibold text-ink">{item.term}</dt>
            <dd className="m-0 mt-1.5 text-sm leading-relaxed text-muted">{item.detail}</dd>
          </div>
        ))}
      </dl>

      {examples.length > 0 ? (
        <div className="mt-7 border-t border-[color:var(--color-line)] pt-5">
          <p className="eyebrow m-0">
            {examples.length === 1
              ? "Example input, from this agent's schema"
              : "Example inputs, from this agent's schema"}
          </p>
          <ul className="m-0 mt-3 flex list-none flex-wrap gap-2 p-0">
            {examples.map((example) => (
              <li key={example.label} className="max-w-full">
                <button
                  type="button"
                  onClick={() => onApply(example)}
                  disabled={disabled}
                  className="btn btn-secondary max-w-full"
                >
                  <span className="truncate font-normal">{example.label}</span>
                </button>
              </li>
            ))}
          </ul>
          <p className="m-0 mt-3 max-w-2xl text-xs leading-relaxed text-muted">
            Each is the value this agent&apos;s own schema gives as an example for that field.
            Clicking one fills the form; nothing runs until you press the run button.
          </p>
        </div>
      ) : null}
    </section>
  );
}
