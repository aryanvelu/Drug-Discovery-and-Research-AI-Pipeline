/**
 * Getting a result out of the browser and into a notebook or a reference manager.
 *
 * Four formats: the raw JSON envelope, citation-ready Markdown, BibTeX and RIS. The reference
 * managers (Zotero, EndNote, Mendeley) read the last two.
 *
 * **What is and is not invented.** The API's `Reference` carries a number, a document id, a
 * Nature-style `text` and a `url`. Structured bibliographic fields (title, journal, year, authors,
 * DOI) are used when the API sends them and are otherwise left out, except for a year, which is
 * taken only from an unambiguous four-digit match in the reference text. The whole reference string
 * always travels in BibTeX's `note` and RIS's `N1`, so nothing is lost even when the fields are
 * thin — and no DOI, title or author list is ever guessed, because a guessed citation is a
 * fabricated one.
 */

import { referenceUrl } from "./result";
import { type ApiEnvelope, type Claim, type DroppedClaim, type Reference, type Usage } from "./types";

export interface ExportInput {
  agent: string;
  runId: string;
  envelope: ApiEnvelope;
  claims: readonly Claim[];
  dropped: readonly DroppedClaim[];
  references: readonly Reference[];
  usage: Usage | null | undefined;
}

/** A filename-safe stem for a downloaded file. */
export function fileStem(input: ExportInput): string {
  const run = input.runId.replace(/[^a-zA-Z0-9_-]+/g, "").slice(0, 32);
  const agent = input.agent.replace(/[^a-zA-Z0-9_-]+/g, "") || "run";
  return run.length > 0 ? `bioagents-${agent}-${run}` : `bioagents-${agent}`;
}

export function toJson(input: ExportInput): string {
  return JSON.stringify(input.envelope, null, 2);
}

function usageLine(usage: Usage | null | undefined): string {
  if (!usage) return "";
  const parts: string[] = [];
  if (typeof usage.cost_usd === "number") parts.push(`estimated cost $${usage.cost_usd.toFixed(4)}`);
  if (typeof usage.input_tokens === "number") parts.push(`${usage.input_tokens} input tokens`);
  if (typeof usage.output_tokens === "number") parts.push(`${usage.output_tokens} output tokens`);
  if (typeof usage.cache_read_tokens === "number") parts.push(`${usage.cache_read_tokens} cache-read tokens`);
  if (typeof usage.cache_write_tokens === "number") parts.push(`${usage.cache_write_tokens} cache-write tokens`);
  return parts.join(", ");
}

/**
 * Citation-ready Markdown: each kept claim with its `[n]` markers, then the dropped claims with
 * their reasons, then the numbered reference list. The dropped section is part of the export for
 * the same reason it is part of the page — it is a result, not an error log.
 */
export function toMarkdown(input: ExportInput): string {
  const lines: string[] = [];
  lines.push(`# ${input.agent} — run ${input.runId || "(no run id)"}`);
  lines.push("");
  lines.push(`Status: ${input.envelope.status}. API version ${input.envelope.api_version}.`);
  const usage = usageLine(input.usage);
  if (usage.length > 0) lines.push(`Usage: ${usage}.`);
  lines.push("");

  lines.push("## Claims");
  lines.push("");
  if (input.claims.length === 0) {
    lines.push("_No verified claims in this result._");
  } else {
    for (const claim of input.claims) {
      const refs = Array.isArray(claim.ref_numbers) && claim.ref_numbers.length > 0
        ? ` [${[...claim.ref_numbers].sort((a, b) => a - b).join(",")}]`
        : "";
      const tier = typeof claim.evidence_tier === "string" && claim.evidence_tier.length > 0
        ? ` (evidence tier: ${claim.evidence_tier})`
        : "";
      lines.push(`- ${claim.statement}${refs}${tier}`);
    }
  }
  lines.push("");

  lines.push("## Dropped claims (shown deliberately)");
  lines.push("");
  if (input.dropped.length === 0) {
    lines.push("_Nothing was dropped._");
  } else {
    lines.push(
      "These claims were discarded by the pipeline's citation and quote checks. They are listed " +
        "so the discard is visible, and must not be cited.",
    );
    lines.push("");
    for (const item of input.dropped) {
      lines.push(`- ~~${item.claim.statement}~~`);
      lines.push(`  - Dropped because: ${item.reason}`);
    }
  }
  lines.push("");

  lines.push("## References");
  lines.push("");
  if (input.references.length === 0) {
    lines.push("_No references in this result._");
  } else {
    for (const reference of input.references) {
      const url = referenceUrl(reference);
      lines.push(`${reference.number}. ${reference.text}${url ? ` ${url}` : ""}`);
    }
  }
  lines.push("");
  return lines.join("\n");
}

// ------------------------------------------------------------------ reference-manager formats

/** A four-digit year from the reference text, only when exactly one plausible year is present. */
function yearFrom(reference: Reference): string {
  if (typeof reference.pub_year === "number" && Number.isInteger(reference.pub_year)) {
    return String(reference.pub_year);
  }
  if (typeof reference.pub_year === "string" && /^\d{4}$/.test(reference.pub_year.trim())) {
    return reference.pub_year.trim();
  }
  const matches = reference.text.match(/\b(19|20)\d{2}\b/g);
  const unique = matches ? Array.from(new Set(matches)) : [];
  return unique.length === 1 ? (unique[0] ?? "") : "";
}

function doiFrom(reference: Reference): string {
  if (typeof reference.doi === "string") {
    const doi = reference.doi.trim().replace(/^doi:\s*/i, "");
    if (/^10\.\d{4,9}\//.test(doi)) return doi;
  }
  const url = typeof reference.url === "string" ? reference.url : "";
  const match = url.match(/(?:doi\.org\/)(10\.\d{4,9}\/\S+)/i);
  return match?.[1] ?? "";
}

/** BibTeX escaping: the characters that would otherwise break an entry. */
function bibEscape(value: string): string {
  return value.replace(/([{}\\])/g, "\\$1").replace(/[\r\n]+/g, " ").trim();
}

function citeKey(reference: Reference, year: string): string {
  const docId = typeof reference.document_id === "number" ? reference.document_id : reference.number;
  return `bioagents${docId}${year ? `_${year}` : ""}`;
}

/**
 * BibTeX. The entry type is `@misc` unless the API gave a journal, because calling an unknown
 * record an `@article` asserts something about it that we have not been told.
 */
export function toBibTeX(input: ExportInput): string {
  if (input.references.length === 0) {
    return "% No references in this result.\n";
  }
  const header = [
    "% Exported from the drug-discovery agent platform UI.",
    `% Agent: ${input.agent}. Run: ${input.runId || "(no run id)"}.`,
    "% Fields come from the API's reference records. Where the API sent only a formatted reference",
    "% string, that whole string is in `note` and no title/author/DOI has been inferred from it.",
    "",
  ].join("\n");

  const entries = input.references.map((reference) => {
    const year = yearFrom(reference);
    const doi = doiFrom(reference);
    const url = referenceUrl(reference) ?? "";
    const journal = typeof reference.journal === "string" ? reference.journal.trim() : "";
    const title = typeof reference.title === "string" ? reference.title.trim() : "";
    const authors = Array.isArray(reference.authors) ? reference.authors.join(" and ") : "";
    const type = journal.length > 0 ? "article" : "misc";

    const fields: [string, string][] = [];
    if (title.length > 0) fields.push(["title", title]);
    if (authors.length > 0) fields.push(["author", authors]);
    if (journal.length > 0) fields.push(["journal", journal]);
    if (year.length > 0) fields.push(["year", year]);
    if (doi.length > 0) fields.push(["doi", doi]);
    if (url.length > 0) fields.push(["url", url]);
    if (typeof reference.pmid === "string" && reference.pmid.trim().length > 0) {
      fields.push(["pmid", reference.pmid.trim()]);
    }
    fields.push(["note", reference.text]);

    const body = fields
      .map(([key, value]) => `  ${key} = {${bibEscape(value)}}`)
      .join(",\n");
    return `@${type}{${citeKey(reference, year)},\n${body}\n}`;
  });

  return `${header}${entries.join("\n\n")}\n`;
}

/**
 * RIS. `TY  - JOUR` when a journal is known, `GEN` otherwise, for the same reason as BibTeX's
 * `@misc`. Every line is `TAG  - value`; the record ends with `ER  -`.
 */
export function toRis(input: ExportInput): string {
  if (input.references.length === 0) {
    return "";
  }
  const records = input.references.map((reference) => {
    const year = yearFrom(reference);
    const doi = doiFrom(reference);
    const url = referenceUrl(reference) ?? "";
    const journal = typeof reference.journal === "string" ? reference.journal.trim() : "";
    const title = typeof reference.title === "string" ? reference.title.trim() : "";
    const authors = Array.isArray(reference.authors) ? reference.authors : [];

    const lines: string[] = [];
    lines.push(`TY  - ${journal.length > 0 ? "JOUR" : "GEN"}`);
    for (const author of authors) {
      const clean = String(author).replace(/[\r\n]+/g, " ").trim();
      if (clean.length > 0) lines.push(`AU  - ${clean}`);
    }
    if (title.length > 0) lines.push(`TI  - ${title}`);
    if (journal.length > 0) lines.push(`JO  - ${journal}`);
    if (year.length > 0) lines.push(`PY  - ${year}`);
    if (doi.length > 0) lines.push(`DO  - ${doi}`);
    if (url.length > 0) lines.push(`UR  - ${url}`);
    if (typeof reference.pmid === "string" && reference.pmid.trim().length > 0) {
      lines.push(`AN  - ${reference.pmid.trim()}`);
    }
    lines.push(`N1  - ${reference.text.replace(/[\r\n]+/g, " ").trim()}`);
    lines.push(`N1  - Exported from the drug-discovery agent platform UI; agent ${input.agent}, run ${input.runId || "unknown"}.`);
    lines.push("ER  - ");
    return lines.join("\n");
  });
  return `${records.join("\n\n")}\n`;
}

/** The four exports, each with the MIME type and extension a download needs. */
export interface ExportFormat {
  id: "json" | "markdown" | "bibtex" | "ris";
  label: string;
  hint: string;
  extension: string;
  mime: string;
  build: (input: ExportInput) => string;
}

export const EXPORT_FORMATS: readonly ExportFormat[] = [
  {
    id: "json",
    label: "JSON",
    hint: "The whole response envelope, exactly as the API sent it.",
    extension: "json",
    mime: "application/json",
    build: toJson,
  },
  {
    id: "markdown",
    label: "Markdown",
    hint: "Claims with [n] citations, the dropped claims, and the reference list.",
    extension: "md",
    mime: "text/markdown",
    build: toMarkdown,
  },
  {
    id: "bibtex",
    label: "BibTeX",
    hint: "References for Zotero, Mendeley or a LaTeX bibliography.",
    extension: "bib",
    mime: "application/x-bibtex",
    build: toBibTeX,
  },
  {
    id: "ris",
    label: "RIS",
    hint: "References for EndNote, Zotero or Mendeley.",
    extension: "ris",
    mime: "application/x-research-info-systems",
    build: toRis,
  },
] as const;
