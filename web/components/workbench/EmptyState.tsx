"use client";

import type { FormExample } from "./examples";

/**
 * What the canvas holds before anything has been run — which is what a first-time visitor spends
 * most of their time looking at, so it says what will appear here rather than sitting blank.
 *
 * The example chips come from `examplesFor`, which reads the `e.g.` clauses out of the schema the
 * service published. When that yields nothing, **this renders no example block at all.** Inventing
 * a plausible-looking gene/disease pair to fill the space would be making a biological claim, and a
 * wrong example is worse than none. Each chip is labelled with the field it fills and the value it
 * fills it with, so clicking it can hold no surprise.
 */
export function EmptyState({
  agentName,
  purpose,
  examples,
  disabled,
  onApply,
}: {
  agentName: string;
  /** The agent's own one-line purpose, header stripped. Never written here. */
  purpose: string;
  examples: readonly FormExample[];
  disabled: boolean;
  onApply: (example: FormExample) => void;
}) {
  return (
    <section aria-labelledby="empty-heading" className="card p-6 sm:p-8">
      <p className="eyebrow m-0">No run yet</p>
      <h2 id="empty-heading" className="m-0 mt-2 text-xl font-semibold text-ink">
        Results appear here, with their sources attached
      </h2>
      <p className="m-0 mt-2 max-w-2xl text-sm text-muted">
        {purpose.length > 0
          ? purpose
          : `${agentName} published no description, so this page cannot summarise what it does.`}
      </p>
      <p className="m-0 mt-3 max-w-2xl text-sm text-muted">
        A run answers only from retrieved sources. Every claim is shown with the numbered references
        it cites, every fact with its evidence tier, and every claim the pipeline discarded is listed
        with the reason it was discarded.
      </p>

      {examples.length > 0 ? (
        <div className="mt-6 border-t border-[color:var(--color-line)] pt-5">
          <p className="eyebrow m-0">
            {examples.length === 1 ? "Example input, from this agent's schema" : "Example inputs, from this agent's schema"}
          </p>
          <ul className="m-0 mt-2.5 flex list-none flex-wrap gap-2 p-0">
            {examples.map((example) => (
              <li key={example.label}>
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
          <p className="m-0 mt-2.5 text-xs text-muted">
            Each is the value this agent&apos;s own schema gives as an example for that field.
            Clicking one fills the form; nothing runs until you press the run button.
          </p>
        </div>
      ) : null}
    </section>
  );
}
