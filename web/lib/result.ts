/**
 * Reading one agent's `result` payload without knowing which agent produced it.
 *
 * `result` is per-agent by contract, so this module walks it and picks out the four things the
 * platform's discipline requires be shown wherever they appear: verified claims with their
 * citations, dropped claims with their reasons, numbered references, and chart specs. Everything it
 * does not recognise is still shown, as a JSON tree — nothing is silently discarded, because a
 * result the UI quietly dropped looks the same to a researcher as a result the pipeline never had.
 */

import {
  isArray,
  isChartSpec,
  isClaim,
  isDroppedClaim,
  isRecord,
  isReference,
  type ChartSpec,
  type Claim,
  type DroppedClaim,
  type Reference,
} from "./types";

/** Depth cap: a payload is data, and a cyclic or absurdly deep one must not hang the browser. */
const MAX_DEPTH = 8;

export interface ExtractedResult {
  claims: Claim[];
  dropped: DroppedClaim[];
  references: Reference[];
  charts: ChartSpec[];
  /** `evidence_tier` values seen anywhere in the payload, de-duplicated, in first-seen order. */
  tiers: string[];
  /** A one-line status/message the payload carried, if any. */
  message: string;
  /**
   * The written answer the pipeline composed, as markdown, when the payload carries one.
   *
   * It is `CitedAnswer.answer_markdown`, which sits wherever the agent's own result model puts its
   * answer — at the top level for some, under `answer` for the literature pipeline. The walk picks
   * up the first one it meets rather than reaching into a named path, so an agent that composes an
   * answer gets it rendered without this module knowing the agent's shape.
   */
  answerMarkdown: string;
}

const CLAIM_KEYS = new Set(["claims", "verified_claims", "statements"]);
const DROPPED_KEYS = new Set(["dropped", "dropped_claims", "rejected", "rejected_claims"]);
const REFERENCE_KEYS = new Set(["references", "bibliography"]);

/**
 * Walk the payload once, collecting what we recognise. Keys are checked as well as shapes: a
 * `dropped` array is read as dropped claims so a claim can never be promoted into the verified list
 * by accident, which would be the worst bug this UI could have.
 */
export function extractResult(result: unknown): ExtractedResult {
  const out: ExtractedResult = {
    claims: [],
    dropped: [],
    references: [],
    charts: [],
    tiers: [],
    message: "",
    answerMarkdown: "",
  };
  const seen = new Set<object>();
  const seenClaims = new Set<string>();

  function note(tier: unknown): void {
    if (typeof tier === "string" && tier.trim().length > 0 && !out.tiers.includes(tier)) {
      out.tiers.push(tier);
    }
  }

  function walk(node: unknown, depth: number, key: string): void {
    if (depth > MAX_DEPTH) return;
    if (isChartSpec(node)) {
      out.charts.push(node);
      return;
    }
    if (isArray(node)) {
      for (const item of node) walk(item, depth + 1, key);
      return;
    }
    if (!isRecord(node)) return;
    if (seen.has(node)) return;
    seen.add(node);

    note(node["evidence_tier"]);

    if (DROPPED_KEYS.has(key) && isDroppedClaim(node)) {
      out.dropped.push(node);
      return;
    }
    if (CLAIM_KEYS.has(key) && isClaim(node)) {
      const fingerprint = node.statement;
      if (!seenClaims.has(fingerprint)) {
        seenClaims.add(fingerprint);
        out.claims.push(node);
      }
      return;
    }
    if (REFERENCE_KEYS.has(key) && isReference(node)) {
      if (!out.references.some((existing) => existing.number === node.number)) {
        out.references.push(node);
      }
      return;
    }

    // A dropped claim can also arrive outside a `dropped` key (some agents nest it under a
    // per-section object). Shape alone is enough here because `isDroppedClaim` requires a reason.
    if (isDroppedClaim(node)) {
      out.dropped.push(node);
      return;
    }

    for (const [childKey, child] of Object.entries(node)) {
      if (childKey === "message" && typeof child === "string" && out.message === "") {
        out.message = child;
      }
      if (
        childKey === "answer_markdown" &&
        typeof child === "string" &&
        child.trim().length > 0 &&
        out.answerMarkdown === ""
      ) {
        out.answerMarkdown = child;
      }
      walk(child, depth + 1, childKey);
    }
  }

  walk(result, 0, "");
  out.references.sort((left, right) => left.number - right.number);
  return out;
}

/** The reference numbers a claim points at, from either of the two citation shapes. */
export function refNumbersOf(claim: Claim): number[] {
  if (Array.isArray(claim.ref_numbers) && claim.ref_numbers.length > 0) {
    return [...claim.ref_numbers].sort((a, b) => a - b);
  }
  return [];
}

/** The reference whose number a claim cites, when the payload carried the reference list. */
export function referenceFor(references: readonly Reference[], number: number): Reference | undefined {
  return references.find((reference) => reference.number === number);
}

/**
 * The DOI link for a reference. The service sends a `url` already (DOI, or a PMID link when there
 * is no DOI); a bare DOI in a `doi` field is turned into a link here. Nothing is constructed from
 * the free-text reference string — a guessed DOI would be a fabricated citation.
 */
export function referenceUrl(reference: Reference): string | undefined {
  if (typeof reference.url === "string" && /^https?:\/\//i.test(reference.url)) return reference.url;
  if (typeof reference.doi === "string" && reference.doi.trim().length > 0) {
    const doi = reference.doi.trim().replace(/^doi:\s*/i, "");
    if (/^10\.\d{4,9}\//.test(doi)) return `https://doi.org/${doi}`;
  }
  if (typeof reference.pmid === "string" && /^\d+$/.test(reference.pmid.trim())) {
    return `https://pubmed.ncbi.nlm.nih.gov/${reference.pmid.trim()}/`;
  }
  return undefined;
}

/** A compact, readable summary of how many claims were kept and how many were discarded. */
export function claimCounts(extracted: ExtractedResult): string {
  const kept = extracted.claims.length;
  const dropped = extracted.dropped.length;
  if (kept === 0 && dropped === 0) return "No claims in this result.";
  const keptText = `${kept} claim${kept === 1 ? "" : "s"} kept`;
  const droppedText = `${dropped} dropped`;
  return `${keptText}, ${droppedText}.`;
}
