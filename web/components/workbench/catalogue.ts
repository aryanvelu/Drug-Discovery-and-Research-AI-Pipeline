/**
 * Grouping the agent catalogue for the workbench rail — **without knowing a single agent's name.**
 *
 * The rule this file exists to keep: there is no hardcoded agent list anywhere in this app. The
 * names, descriptions and forms all come from `GET /api/agents` at runtime. So the only thing this
 * module may key off is a fact the service itself publishes, and the one it publishes is the number
 * in each description's own header — `"Agents 1-4: answer a question…"`, `"Agent 7: a variant's
 * evidence summary…"`. The groups below are therefore lists of *numbers*, never of names.
 *
 * Two consequences, both deliberate:
 *
 *  - A twentieth agent the service adds tomorrow still appears, in the documented `ungrouped`
 *    bucket, rather than vanishing from a UI that only knew about nineteen.
 *  - A description whose header this file cannot parse is not an error. It falls to `ungrouped`
 *    too, and its row reads exactly like any other.
 *
 * **The header pattern is anchored at the start of the string on purpose.** This repo has been
 * bitten twelve times by a wording guard matching a sense it was not written for (`FTO` the gene,
 * `surviv` in "surviving neurons", agent 14's own failure message refused by its own guard). A
 * description that merely *mentions* another agent mid-sentence — "hands the claim to agent 18" —
 * must not be read as declaring itself agent 18. Anchoring is what makes "mentions" and "declares"
 * two different things here. The accepted twin for that is in this module's own doc examples: the
 * same letters, mid-sentence, must yield no number.
 */

import type { AgentDescriptor } from "@/lib/types";

/**
 * The declaration a description opens with: `Agent 7:`, `Agents 1-4:`, `Agent 19 —`.
 *
 * Anchored (`^`), so only a header counts. The number run allows digits, spaces, commas and the
 * three dash characters that show up in real prose (hyphen, en dash, em dash), and is lazy so it
 * stops at the first separator rather than swallowing half the sentence.
 */
const HEADER = /^\s*agents?\s+([0-9][0-9\s,–—-]*?)\s*[:.—]/i;

/** A range wider than this is a parse accident, not a declaration, and is ignored rather than expanded. */
const MAX_RANGE_SPAN = 32;

/**
 * The agent numbers a description declares in its header, in the order written.
 *
 * `"Agents 1-4: …"` → `[1, 2, 3, 4]`. `"Agent 7: …"` → `[7]`. `"…hands it to agent 18."` → `[]`,
 * because the pattern is anchored and that is a mention, not a declaration.
 */
export function agentNumbers(description: string): number[] {
  const match = HEADER.exec(description);
  if (match === null) return [];
  const numbers: number[] = [];
  for (const part of (match[1] ?? "").split(/[,\s]+/)) {
    if (part.length === 0) continue;
    const range = /^([0-9]+)\s*[–—-]\s*([0-9]+)$/.exec(part);
    if (range !== null) {
      const from = Number(range[1]);
      const to = Number(range[2]);
      if (from <= to && to - from <= MAX_RANGE_SPAN) {
        for (let n = from; n <= to; n += 1) numbers.push(n);
      }
      continue;
    }
    if (/^[0-9]+$/.test(part)) numbers.push(Number(part));
  }
  return numbers;
}

/**
 * The one-line purpose for a rail row: the description with its `Agent 7:` header removed.
 *
 * The canvas header shows the description **verbatim**; only the cramped row uses this. Nothing is
 * added — the first letter is capitalised, which is typography, not content.
 */
export function agentPurpose(description: string): string {
  const match = HEADER.exec(description);
  const rest = match === null ? description.trim() : description.slice(match[0].length).trim();
  const text = rest.length > 0 ? rest : description.trim();
  return text.length > 0 ? text.charAt(0).toUpperCase() + text.slice(1) : text;
}

export type GroupId =
  | "literature"
  | "expression"
  | "variants"
  | "chemistry"
  | "translation"
  | "design"
  | "ungrouped";

export interface CatalogueGroup {
  id: GroupId;
  label: string;
  /** The declared agent numbers that land in this group. Numbers only — never names. */
  numbers: readonly number[];
}

/**
 * The buckets, in the order the rail shows them. `ungrouped` is last and matches nothing by number:
 * it is where an agent whose header this file cannot place ends up, so it is still reachable.
 */
export const CATALOGUE_GROUPS: readonly CatalogueGroup[] = [
  { id: "literature", label: "Literature & evidence", numbers: [1, 2, 3, 4, 18] },
  { id: "expression", label: "Genomics & expression", numbers: [5, 8, 9] },
  { id: "variants", label: "Variants & structure", numbers: [6, 7] },
  { id: "chemistry", label: "Chemistry & screening", numbers: [10, 11] },
  { id: "translation", label: "Targets, pathways & trials", numbers: [12, 13, 14] },
  { id: "design", label: "Design & synthesis", numbers: [17, 19] },
  { id: "ungrouped", label: "Other agents", numbers: [] },
];

/**
 * Which bucket an agent belongs in. **The first declared number that matches a group wins**, so
 * `"Agents 1-4"` is filed under the group holding 1, and an agent declaring an unknown number
 * alongside a known one still lands somewhere sensible.
 */
export function groupIdFor(agent: AgentDescriptor): GroupId {
  const description = typeof agent.description === "string" ? agent.description : "";
  for (const number of agentNumbers(description)) {
    const group = CATALOGUE_GROUPS.find((candidate) => candidate.numbers.includes(number));
    if (group !== undefined) return group.id;
  }
  return "ungrouped";
}

/** The human label for a bucket. Falls back to the `ungrouped` label, which always exists. */
export function groupLabel(id: GroupId): string {
  return (
    CATALOGUE_GROUPS.find((group) => group.id === id)?.label ??
    CATALOGUE_GROUPS[CATALOGUE_GROUPS.length - 1]?.label ??
    "Other agents"
  );
}

export interface CatalogueSection {
  id: GroupId;
  label: string;
  agents: readonly AgentDescriptor[];
}

/**
 * The catalogue as sections, in group order, with empty groups dropped.
 *
 * The rail and the small-screen `<select>` both call this, so the two can never drift into
 * different groupings — the `<optgroup>` labels and the rail headings are the same strings.
 */
export function groupAgents(agents: readonly AgentDescriptor[]): CatalogueSection[] {
  const sections: CatalogueSection[] = [];
  for (const group of CATALOGUE_GROUPS) {
    const members = agents.filter((agent) => groupIdFor(agent) === group.id);
    if (members.length > 0) sections.push({ id: group.id, label: group.label, agents: members });
  }
  return sections;
}
