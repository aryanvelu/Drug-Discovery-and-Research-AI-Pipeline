"use client";

import { agentAvailability, type AgentDescriptor } from "@/lib/types";
import { agentPurpose, groupAgents } from "./catalogue";

/**
 * The agent catalogue, as a left rail on a wide screen and as a grouped `<select>` below `lg`.
 *
 * Both halves are built from the same `groupAgents`, so the `<optgroup>` labels on a phone and the
 * headings on a laptop can never drift apart. The small-screen half is a real `<select>` rather
 * than a re-skinned listbox: native grouping, native keyboard handling and the platform's own
 * picker beat anything hand-rolled here, and only one of the two is in the accessibility tree at a
 * time because the other is `hidden`.
 *
 * Nothing in this file knows an agent's name. The rows come from `GET /api/agents`; the grouping
 * comes from the number each description declares about itself (see `catalogue.ts`).
 *
 * **The group labels are not headings.** They used to be `<h2>`, which put several `<h2>`s in front
 * of the canvas's `<h1>` in document order — a reader tabbing the heading outline met the groups
 * before the thing they group. Each group is already a `<section>` with an `aria-label`, so it is
 * named for assistive technology without claiming a level in the document's outline.
 *
 * A row can carry **markers**: short phrases, in words rather than in colour, for a state that would
 * otherwise only be discovered by clicking. One comes from the service itself (`available: false`);
 * any other is supplied by the caller through `marker`, which is how the demo deployment says "this
 * agent is real, and no sample output for it was recorded here". Marked is not hidden: an agent this
 * deployment cannot serve is still listed, still selectable and still described.
 */
export function AgentRail({
  agents,
  selected,
  disabled,
  describedBy,
  marker,
  onSelect,
}: {
  agents: readonly AgentDescriptor[];
  selected: string;
  /** True while a run is in flight: changing agent mid-run would orphan the result. */
  disabled: boolean;
  /** The ids of the canvas text that explains the current choice, for the `<select>`. */
  describedBy: string;
  /** An extra marker phrase for one agent, or `""` for none. Never a colour, always words. */
  marker?: (agent: AgentDescriptor) => string;
  onSelect: (name: string) => void;
}) {
  const sections = groupAgents(agents);

  /** Everything this rail has to say about one agent's state, in words. Empty for the usual case. */
  function markersFor(agent: AgentDescriptor): string[] {
    const found: string[] = [];
    if (!agentAvailability(agent).available) found.push("Not configured here");
    const extra = marker?.(agent) ?? "";
    if (extra.length > 0) found.push(extra);
    return found;
  }

  const count = `${agents.length} ${agents.length === 1 ? "agent" : "agents"}, as this deployment lists them.`;

  return (
    <div className="lg:sticky lg:top-[4.5rem] lg:self-start">
      {/* ------------------------------------------------------------ below lg: one native select */}
      <div className="card-flush p-4 lg:hidden">
        <p className="eyebrow m-0">The fleet</p>
        <label htmlFor="agent" className="mt-2.5 block text-sm font-medium text-ink">
          Agent
        </label>
        <select
          id="agent"
          name="agent"
          className="field mt-1.5"
          value={selected}
          disabled={disabled}
          aria-describedby={describedBy.length > 0 ? describedBy : undefined}
          onChange={(event) => onSelect(event.target.value)}
        >
          {sections.map((section) => (
            <optgroup key={section.id} label={section.label}>
              {section.agents.map((candidate) => {
                const markers = markersFor(candidate);
                return (
                  <option key={candidate.name} value={candidate.name}>
                    {/* The marker is in the text, never only a colour: this is a native select, and
                        a researcher using a screen reader hears "not configured here" read out. */}
                    {markers.length > 0
                      ? `${candidate.name} — ${markers.join(", ")}`
                      : candidate.name}
                  </option>
                );
              })}
            </optgroup>
          ))}
        </select>
        <p className="m-0 mt-2.5 text-xs text-muted">{count} Grouped by what they work on.</p>
      </div>

      {/* ----------------------------------------------------------------- lg and up: the rail */}
      <nav aria-label="Agent catalogue" className="hidden lg:block">
        <p className="eyebrow m-0 px-3">The fleet</p>
        <p className="m-0 mt-1 px-3 text-xs leading-snug text-muted">{count}</p>

        <div className="mt-5 space-y-5">
          {sections.map((section) => (
            <section key={section.id} aria-label={section.label}>
              {/* `--color-faint` is for decoration only, so this label uses `muted` (6.44:1). */}
              <p className="eyebrow m-0 px-3 text-muted">{section.label}</p>
              <ul className="m-0 mt-2 list-none space-y-0.5 p-0">
                {section.agents.map((candidate) => (
                  <li key={candidate.name}>
                    <AgentRow
                      agent={candidate}
                      current={candidate.name === selected}
                      disabled={disabled}
                      markers={markersFor(candidate)}
                      onSelect={onSelect}
                    />
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </nav>
    </div>
  );
}

function AgentRow({
  agent,
  current,
  disabled,
  markers,
  onSelect,
}: {
  agent: AgentDescriptor;
  current: boolean;
  disabled: boolean;
  /** Short state phrases, already in words. Rendered as pills, never as a bare dot. */
  markers: readonly string[];
  onSelect: (name: string) => void;
}) {
  const purpose = agentPurpose(typeof agent.description === "string" ? agent.description : "");

  // The selected row is marked three ways, because colour alone is not a signal: `aria-current` for
  // a screen reader, a 3 px teal left bar for shape, and a weight change for anyone who sees the
  // page in greyscale. The unselected row carries the same 3 px border in transparent, so selecting
  // one does not shunt the text sideways.
  return (
    <button
      type="button"
      onClick={() => onSelect(agent.name)}
      disabled={disabled}
      aria-current={current ? "true" : undefined}
      className={`block w-full rounded-l-sm rounded-r-lg border-l-[3px] px-3 py-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${
        current
          ? "border-brand-600 bg-brand-50"
          : "border-transparent hover:border-brand-200 hover:bg-brand-50/70"
      }`}
    >
      {/* The slug is the identifier the CLI and the API use, so it is set as one here too. */}
      <span
        className={`block truncate font-mono text-[0.8125rem] ${current ? "font-semibold text-brand-700" : "font-medium text-ink"}`}
      >
        {agent.name}
      </span>
      {purpose.length > 0 ? (
        <span className="mt-1 line-clamp-2 block text-xs leading-snug text-muted">{purpose}</span>
      ) : null}
      {markers.length > 0 ? (
        // The words, not a dot. "Not configured here" is a different fact from "no such agent", and
        // only one of the two is worth asking an administrator about.
        <span className="mt-1.5 flex flex-wrap gap-1">
          {markers.map((phrase) => (
            <span
              key={phrase}
              className="pill border-[color:var(--color-line-strong)] bg-page text-muted"
            >
              {phrase}
            </span>
          ))}
        </span>
      ) : null}
    </button>
  );
}
