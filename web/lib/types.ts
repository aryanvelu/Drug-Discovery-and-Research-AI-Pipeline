/**
 * Every shape that crosses the boundary between this UI and the Python service.
 *
 * Nothing here is `any`. Where the service's payload is genuinely per-agent and not fixed by the
 * contract (the inside of `result`), the type is `unknown` and the code narrows it with the type
 * guards at the bottom of this file. `unknown` forces a check; `any` would skip one.
 *
 * Source of truth for the envelope and the error object: the T7 API contract. Source of truth for
 * `ChartSpec`: `src/bioagents/viz/data.py` in this repo (pydantic models `ChartSpec`,
 * `ChartSeries`, `ChartPoint`, `ThresholdLine`).
 */

/** The three tiers the pipeline uses. A value outside this set is shown as "tier not stated". */
export type EvidenceTier = "literature" | "database" | "computational_prediction";

export const EVIDENCE_TIERS: readonly EvidenceTier[] = [
  "literature",
  "database",
  "computational_prediction",
] as const;

export function isEvidenceTier(value: unknown): value is EvidenceTier {
  return typeof value === "string" && (EVIDENCE_TIERS as readonly string[]).includes(value);
}

// ---------------------------------------------------------------------------- the envelope

/** Token and cost accounting for one run (migration 0008 column names). */
export interface Usage {
  input_tokens?: number | null;
  output_tokens?: number | null;
  cache_read_tokens?: number | null;
  cache_write_tokens?: number | null;
  cost_usd?: number | null;
  steps_used?: number | null;
  calls_used?: number | null;
  /** Anything the service adds later. Unknown, so it must be narrowed before use. */
  [key: string]: unknown;
}

/**
 * Every response the service sends: `{"api_version", "status", "result", "usage", "run_id"}`.
 * `result` is per-agent, so it stays `unknown` until a reader narrows it.
 */
export interface ApiEnvelope<TResult = unknown> {
  api_version: string;
  status: string;
  result: TResult;
  usage?: Usage | null;
  run_id?: string | null;
}

/**
 * The problem-detail object errors come back as (RFC 9457 shape). The contract promises it never
 * carries a stack trace, so every field here is safe to show the researcher as written.
 */
export interface ProblemDetail {
  type?: string;
  title?: string;
  status?: number;
  detail?: string;
  instance?: string;
  [key: string]: unknown;
}

/** What this UI's own proxy routes hand back: either the envelope or a plain message. */
export type ProxyResult<TResult = unknown> =
  | { ok: true; envelope: ApiEnvelope<TResult> }
  | { ok: false; error: UiError };

/** An error reduced to what a person needs to read. Never a stack trace, never a bare status code. */
export interface UiError {
  /** One sentence, plain language. */
  message: string;
  /** HTTP status when there was a response; 0 when the request never completed. */
  status: number;
  /** The service's own problem detail, when it sent one. */
  problem?: ProblemDetail;
}

// ---------------------------------------------------------------------------- /v1/agents

/**
 * One property of an agent's input schema. The service describes inputs as JSON Schema; this covers
 * the subset a form can render. An unrecognised property falls back to a text field, and an
 * unrecognised *schema* falls back to a raw JSON editor (see `lib/schema.ts`).
 */
export interface SchemaProperty {
  type?: string | string[];
  title?: string;
  description?: string;
  enum?: readonly (string | number)[];
  default?: unknown;
  items?: SchemaProperty;
  /**
   * Pydantic renders an optional field (`str | None`) as `anyOf: [{type: "string", ...}, {type:
   * "null"}]` with no `type` of its own, so the constraints live one level down. See
   * `resolveOptional` in `schema.ts`.
   */
  anyOf?: readonly SchemaProperty[];
  minimum?: number;
  maximum?: number;
  minLength?: number;
  maxLength?: number;
  pattern?: string;
  examples?: readonly unknown[];
  [key: string]: unknown;
}

export interface InputSchema {
  type?: string;
  properties?: Record<string, SchemaProperty>;
  required?: readonly string[];
  [key: string]: unknown;
}

/** One entry of `GET /v1/agents`. The UI builds its forms from these, never from a hardcoded list. */
export interface AgentDescriptor {
  name: string;
  description?: string;
  input_schema?: InputSchema | null;
  /**
   * False when this deployment cannot run the agent at all — a missing NCBI contact address, no Vina
   * binary — so a run would be refused with 503 before it started. Optional on purpose: an API that
   * predates this field sends neither, and `agentAvailability` then treats the agent as runnable.
   */
  available?: boolean;
  /** The service's own sentence for why, naming the capability and its environment variable. */
  unavailable_reason?: string | null;
  [key: string]: unknown;
}

/** An agent's availability as the UI needs it: a definite boolean and a sentence that is never empty. */
export interface AgentAvailability {
  available: boolean;
  /** Empty when available. Otherwise always something a person can read, even if the API sent no reason. */
  reason: string;
}

/**
 * Whether this deployment can run the agent, read defensively.
 *
 * Only an explicit `available: false` marks an agent as unrunnable. An absent field, a null, or
 * anything that is not a boolean means "the API did not say", and the UI must then behave exactly as it
 * did before this field existed: show the form and let the run decide. Refusing to run an agent because
 * an older API did not describe it would break the UI against the very deployments it has to keep
 * working with.
 */
export function agentAvailability(agent: AgentDescriptor): AgentAvailability {
  if (agent.available !== false) return { available: true, reason: "" };
  const given = typeof agent.unavailable_reason === "string" ? agent.unavailable_reason.trim() : "";
  return {
    available: false,
    reason:
      given.length > 0
        ? given
        : "This deployment is not configured to run this agent, and gave no further detail.",
  };
}

// ---------------------------------------------------------------------------- claims

export type CitationKind = "quote" | "metadata" | "record";

/** A quote citation, a document-metadata citation, or a database-record citation. */
export interface Citation {
  kind?: CitationKind;
  chunk_id?: number | null;
  quote?: string | null;
  document_id?: number | null;
  field?: string | null;
  value?: string | null;
  ledger_id?: number | null;
  source_ref?: string | null;
  claim_text?: string | null;
  evidence_tier?: string | null;
  [key: string]: unknown;
}

/**
 * A claim that survived verification. `ref_numbers` are the numbered references; `citation_ids` are
 * the stored citation rows. Agents that have not stored citations yet send `citations` inline, so
 * both shapes are accepted.
 */
export interface Claim {
  statement: string;
  ref_numbers?: readonly number[];
  citation_ids?: readonly number[];
  citations?: readonly Citation[];
  gene_ids?: readonly string[];
  document_ids?: readonly number[];
  evidence_tier?: string | null;
  [key: string]: unknown;
}

/** A claim the pipeline discarded, with the reason. Shown, never hidden: it is the discipline. */
export interface DroppedClaim {
  claim: Claim;
  reason: string;
  [key: string]: unknown;
}

/** A numbered, Nature-style reference. Extra bibliographic fields are used when present. */
export interface Reference {
  number: number;
  document_id?: number | null;
  text: string;
  url?: string | null;
  /** Optional richer fields: used by the BibTeX/RIS export when the service sends them. */
  title?: string | null;
  journal?: string | null;
  pub_year?: number | string | null;
  doi?: string | null;
  pmid?: string | null;
  pmcid?: string | null;
  authors?: readonly string[] | null;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------- ChartSpec

export type ChartKind =
  | "bar"
  | "barh"
  | "stacked_bar"
  | "scatter"
  | "dot"
  | "lollipop"
  | "structure"
  | "none";

export const CHART_KINDS: readonly ChartKind[] = [
  "bar",
  "barh",
  "stacked_bar",
  "scatter",
  "dot",
  "lollipop",
  "structure",
  "none",
] as const;

export type MarkerShape = "circle" | "square" | "triangle" | "diamond" | "cross";

export interface ChartPoint {
  label: string;
  value?: number | null;
  x?: number | null;
  y?: number | null;
  error?: number | null;
  size?: number | null;
  colour_value?: number | null;
  note?: string;
  /** Why this point is in `excluded`. Never drawn; always listed. */
  reason?: string;
}

export interface ChartSeries {
  name: string;
  points: readonly ChartPoint[];
  marker?: MarkerShape;
  hatch?: string;
  filled?: boolean;
}

export interface ThresholdLine {
  axis: "x" | "y";
  value: number;
  label?: string;
}

/**
 * Which coordinate file a three-dimensional viewer loads for a `structure` figure, and the
 * confidence its source states for it (`StructureView` in `src/bioagents/viz/data.py`).
 *
 * `url` is the structure source's own URL, which the Python side refuses to construct and requires
 * to be `https://`. The confidence fields are whichever of pLDDT, PAE and ipTM the source gives, so
 * a distance measured on a predicted model is never shown without what qualifies it.
 */
export interface StructureView {
  identifier: string;
  kind: "experimental" | "predicted";
  url: string;
  /** The source's own format name: mmcif, pdb or bcif. Passed straight to the viewer. */
  file_format: string;
  version?: string;
  method?: string;
  resolution_a?: number | null;
  confidence_metric?: string;
  plddt_min?: number | null;
  plddt_max?: number | null;
  pae_a?: number | null;
  iptm?: number | null;
}

/**
 * The neutral chart spec `src/bioagents/viz/data.py` produces. `caption` is mandatory there and is
 * always rendered here: it names the data source and the evidence tier.
 */
export interface ChartSpec {
  kind: ChartKind;
  title: string;
  caption: string;
  x_label?: string;
  y_label?: string;
  series?: readonly ChartSeries[];
  thresholds?: readonly ThresholdLine[];
  /** Data that exists and must not be plotted. Counted and explained beside the chart. */
  excluded?: readonly ChartPoint[];
  notes?: readonly string[];
  data_source?: string;
  evidence_tier?: string;
  x_unit?: string;
  y_unit?: string;
  size_legend?: string;
  colour_legend?: string;
  /**
   * The verified claims this figure was named as evidence for, by database `citations.id`. Empty
   * means no claim was named for it, which is not a statement that no claim rests on the numbers.
   */
  supports_claim_ids?: readonly number[];
  /** Set on a `structure` figure: what the viewer loads. Null or absent on every other kind. */
  structure?: StructureView | null;
  /** Non-empty means there is nothing to draw and this text says why. */
  empty_reason?: string;
  /** Computed server-side by pydantic. Recomputed here if the field is absent. */
  has_data?: boolean;
}

// ---------------------------------------------------------------------------- type guards

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isArray(value: unknown): value is unknown[] {
  return Array.isArray(value);
}

function asString(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

export function isApiEnvelope(value: unknown): value is ApiEnvelope {
  return isRecord(value) && typeof value["api_version"] === "string" && "status" in value;
}

export function isProblemDetail(value: unknown): value is ProblemDetail {
  if (!isRecord(value)) return false;
  return (
    typeof value["detail"] === "string" ||
    typeof value["title"] === "string" ||
    typeof value["type"] === "string"
  );
}

export function isAgentDescriptor(value: unknown): value is AgentDescriptor {
  return isRecord(value) && typeof value["name"] === "string" && value["name"].length > 0;
}

export function isClaim(value: unknown): value is Claim {
  return isRecord(value) && typeof value["statement"] === "string" && value["statement"].length > 0;
}

export function isDroppedClaim(value: unknown): value is DroppedClaim {
  return isRecord(value) && isClaim(value["claim"]) && typeof value["reason"] === "string";
}

export function isReference(value: unknown): value is Reference {
  return isRecord(value) && typeof value["number"] === "number" && typeof value["text"] === "string";
}

export function isChartPoint(value: unknown): value is ChartPoint {
  return isRecord(value) && typeof value["label"] === "string";
}

/**
 * A `ChartSpec` is recognised by its mandatory trio: a known `kind`, a title and a caption. The
 * caption is part of the test on purpose — a spec without one is not a spec this UI will draw,
 * because the caption is what carries the source and the tier.
 */
export function isChartSpec(value: unknown): value is ChartSpec {
  if (!isRecord(value)) return false;
  const kind = asString(value["kind"]);
  return (
    kind !== undefined &&
    (CHART_KINDS as readonly string[]).includes(kind) &&
    typeof value["title"] === "string" &&
    typeof value["caption"] === "string" &&
    value["caption"].length > 0
  );
}

/** A finite number, or undefined. Mirrors `_number()` in `viz/data.py`: booleans are not numbers. */
export function finiteNumber(value: unknown): number | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  return value;
}
