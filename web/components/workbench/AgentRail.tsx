"use client";

import { agentAvailability, type AgentDescriptor } from "@/lib/types";
import { agentPurpose, groupAgents, groupIdFor, groupLabel } from "./catalogue";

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
 */
export function AgentRail({
  agents,
  selected,
  disabled,
  describedBy,
  onSelect,
}: {
  agents: readonly AgentDescriptor[];
  selected: string;
  /** True while a run is in flight: changing agent mid-run would orphan the result. */
  disabled: boolean;
  /** The ids of the canvas text that explains the current choice, for the `<select>`. */
  describedBy: string;
  onSelect: (name: string) => void;
}) {
  const sections = groupAgents(agents);

  return (
    <div className="lg:sticky lg:top-[4.5rem] lg:self-start">
      {/* ------------------------------------------------------------ below lg: one native select */}
      <div className="lg:hidden">
        <label htmlFor="agent" className="block text-sm font-medium text-ink">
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
              {section.agents.map((candidate) => (
                <option key={candidate.name} value={candidate.name}>
                  {/* The marker is in the text, never only a colour: this is a native select, and a
                      researcher using a screen reader hears "not configured here" read out. */}
                  {agentAvailability(candidate).available
                    ? candidate.name
                    : `${candidate.name} — not configured here`}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
      </div>

      {/* ----------------------------------------------------------------- lg and up: the rail */}
      <nav aria-label="Agent catalogue" className="hidden lg:block">
        <p className="eyebrow m-0 px-3">The fleet</p>
        <p className="m-0 mt-1 px-3 text-xs text-muted">
          {agents.length} {agents.length === 1 ? "agent" : "agents"}, as this deployment lists them.
        </p>

        <div className="mt-4 space-y-5">
          {sections.map((section) => (
            <section key={section.id} aria-label={section.label}>
              {/* `--color-faint` is for decoration only, so a heading uses `muted` (6.44:1). */}
              <h2 className="eyebrow m-0 px-3 text-muted">{section.label}</h2>
              <ul className="m-0 mt-1.5 list-none space-y-0.5 p-0">
                {section.agents.map((candidate) => (
                  <li key={candidate.name}>
                    <AgentRow
                      agent={candidate}
                      current={candidate.name === selected}
                      disabled={disabled}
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
  onSelect,
}: {
  agent: AgentDescriptor;
  current: boolean;
  disabled: boolean;
  onSelect: (name: string) => void;
}) {
  const availability = agentAvailability(agent);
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
      className={`block w-full rounded-r-lg rounded-l-sm border-l-[3px] px-3 py-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${
        current
          ? "border-brand-600 bg-brand-50"
          : "border-transparent hover:bg-brand-50/70 hover:border-brand-200"
      }`}
    >
      <span
        className={`block truncate text-sm ${current ? "font-semibold text-brand-700" : "font-medium text-ink"}`}
      >
        {agent.name}
      </span>
      {purpose.length > 0 ? (
        <span className="mt-0.5 line-clamp-2 block text-xs leading-snug text-muted">{purpose}</span>
      ) : null}
      {!availability.available ? (
        // The words, not a dot. "Not configured here" is a different fact from "no such agent", and
        // only one of the two is worth asking an administrator about.
        <span className="pill mt-1.5 border-[color:var(--color-line-strong)] bg-page text-muted">
          Not configured here
        </span>
      ) : null}
    </button>
  );
}
