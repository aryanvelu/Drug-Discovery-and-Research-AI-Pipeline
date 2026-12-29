/**
 * Turning an agent's declared input schema into form fields, and the filled form back into a
 * request body.
 *
 * The agent list and every form come from `GET /v1/agents` at runtime, so a nineteenth agent
 * appears in this UI the moment the API lists it, with no change here. Nothing in this file knows
 * the name of a single agent.
 */

import { isRecord, type AgentDescriptor, type InputSchema, type SchemaProperty } from "./types";

/** How one property is rendered. `json` is the honest fallback for a shape a form cannot express. */
export type FieldKind = "text" | "textarea" | "number" | "integer" | "boolean" | "select" | "list" | "json";

export interface FormField {
  name: string;
  label: string;
  description: string;
  kind: FieldKind;
  required: boolean;
  options: readonly string[];
  /** Pre-filled from the schema's `default`, so a default is visible rather than implicit. */
  initial: string;
  min?: number;
  max?: number;
  maxLength?: number;
  minLength?: number;
  /** The schema's `pattern`, so a malformed id is caught here and not by a 422 a round trip later. */
  pattern?: string;
  /** For `list`: what one entry is, so the hint can say "one SMILES per line". */
  itemLabel: string;
}

/** A readable label from a property name: `smiles_list` -> `Smiles list`. */
function humanise(name: string): string {
  const spaced = name.replace(/[_-]+/g, " ").trim();
  if (spaced.length === 0) return name;
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

/**
 * Flatten pydantic's optional shape so a field's own constraints are visible.
 *
 * An optional field (`gene: str | None`) arrives as `{anyOf: [{type: "string", pattern: ...},
 * {type: "null"}], title, description, default}` — with no `type` and no `pattern` at the top
 * level. Read naively, such a field still renders (no `type` falls through to a text box), but its
 * `pattern`, `minLength` and `maxLength` are silently dropped, so the browser accepts input the API
 * will reject with a 422 a round trip later. Measured against the live API: 8 of 27 properties
 * across 6 of the 14 agents are this shape, `ask`'s `gene` among them.
 *
 * The parent's own keys win, because `title`, `description` and `default` sit at the parent level
 * and are the authored ones. Only a single non-null branch is merged: a true union of two real
 * types (`str | int`) is left alone for `fieldKind` to fall back on, since a form cannot express it.
 */
function resolveOptional(property: SchemaProperty): SchemaProperty {
  if (!Array.isArray(property.anyOf)) return property;
  const real = property.anyOf.filter((branch) => isRecord(branch) && branch.type !== "null");
  if (real.length !== 1) return property;
  return { ...real[0], ...property };
}

function typeNames(property: SchemaProperty): string[] {
  const raw = property.type;
  if (typeof raw === "string") return [raw];
  if (Array.isArray(raw)) return raw.filter((item): item is string => typeof item === "string");
  return [];
}

function stringifyDefault(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return value.map((item) => String(item)).join("\n");
  return "";
}

/** Long free text (a question, a claim, a request) deserves a textarea, not a one-line input. */
function wantsTextarea(name: string, property: SchemaProperty): boolean {
  const maxLength = typeof property.maxLength === "number" ? property.maxLength : 0;
  if (maxLength >= 200) return true;
  return /question|claim|request|query|prompt|text|statement|description/i.test(name);
}

function fieldKind(name: string, property: SchemaProperty): FieldKind {
  if (Array.isArray(property.enum) && property.enum.length > 0) return "select";
  const types = typeNames(property);
  if (types.includes("array")) {
    const itemTypes = property.items ? typeNames(property.items) : [];
    // Only a list of scalars can be a textarea of lines; a list of objects needs raw JSON.
    const scalar =
      itemTypes.length === 0 ||
      itemTypes.every((item) => ["string", "number", "integer", "boolean"].includes(item));
    return scalar ? "list" : "json";
  }
  if (types.includes("object")) return "json";
  if (types.includes("boolean")) return "boolean";
  if (types.includes("integer")) return "integer";
  if (types.includes("number")) return "number";
  if (types.includes("string") || types.length === 0) {
    return wantsTextarea(name, property) ? "textarea" : "text";
  }
  return "json";
}

/**
 * The fields for one agent. An agent with no usable schema gets a single `json` field, which is
 * honest: the UI says it does not know this agent's inputs rather than inventing them.
 */
export function fieldsFor(agent: AgentDescriptor): FormField[] {
  const schema: InputSchema | null | undefined = agent.input_schema;
  const properties = schema && isRecord(schema.properties) ? schema.properties : undefined;

  if (!properties || Object.keys(properties).length === 0) {
    return [
      {
        name: "__body__",
        label: "Request body (JSON)",
        description:
          "The API did not publish an input schema for this agent, so this UI cannot build its " +
          "form. Send the body as JSON.",
        kind: "json",
        required: true,
        options: [],
        initial: "{\n  \n}",
        itemLabel: "",
      },
    ];
  }

  const required = new Set<string>(
    Array.isArray(schema?.required)
      ? schema.required.filter((item): item is string => typeof item === "string")
      : [],
  );

  return Object.entries(properties).map(([name, property]) => {
    const prop: SchemaProperty = resolveOptional(isRecord(property) ? property : {});
    const kind = fieldKind(name, prop);
    const field: FormField = {
      name,
      label: typeof prop.title === "string" && prop.title.length > 0 ? prop.title : humanise(name),
      description: typeof prop.description === "string" ? prop.description : "",
      kind,
      required: required.has(name),
      options: Array.isArray(prop.enum) ? prop.enum.map((item) => String(item)) : [],
      initial: kind === "json" ? stringifyDefault(prop.default) || "" : stringifyDefault(prop.default),
      itemLabel: prop.items && typeof prop.items.title === "string" ? prop.items.title : "",
    };
    if (typeof prop.minimum === "number") field.min = prop.minimum;
    if (typeof prop.maximum === "number") field.max = prop.maximum;
    if (typeof prop.maxLength === "number") field.maxLength = prop.maxLength;
    if (typeof prop.minLength === "number") field.minLength = prop.minLength;
    if (typeof prop.pattern === "string" && prop.pattern.length > 0) field.pattern = prop.pattern;
    return field;
  });
}

export interface BuiltBody {
  body: Record<string, unknown>;
  /** Per-field problems, keyed by field name. Empty means the body is ready to send. */
  errors: Record<string, string>;
}

/**
 * The request body from the form's raw string values, with every value validated here before it
 * leaves the browser. The API validates again — this is so a mistake is caught in front of the
 * person who made it, not after a 60-second round trip.
 */
export function buildBody(fields: readonly FormField[], values: Record<string, string>): BuiltBody {
  const body: Record<string, unknown> = {};
  const errors: Record<string, string> = {};

  for (const field of fields) {
    const raw = (values[field.name] ?? "").trim();

    if (field.kind === "json") {
      if (raw.length === 0) {
        if (field.required) errors[field.name] = "This field is required.";
        continue;
      }
      try {
        const parsed: unknown = JSON.parse(raw);
        if (field.name === "__body__") {
          if (!isRecord(parsed)) {
            errors[field.name] = "The request body must be a JSON object.";
            continue;
          }
          for (const [key, value] of Object.entries(parsed)) body[key] = value;
        } else {
          body[field.name] = parsed;
        }
      } catch {
        errors[field.name] = "This is not valid JSON.";
      }
      continue;
    }

    if (field.kind === "boolean") {
      if (raw.length === 0) {
        if (field.required) errors[field.name] = "This field is required.";
        continue;
      }
      body[field.name] = raw === "true";
      continue;
    }

    if (field.kind === "number" || field.kind === "integer") {
      if (raw.length === 0) {
        if (field.required) errors[field.name] = "This field is required.";
        continue;
      }
      const parsed = Number(raw);
      if (!Number.isFinite(parsed)) {
        errors[field.name] = "Enter a number.";
        continue;
      }
      if (field.kind === "integer" && !Number.isInteger(parsed)) {
        errors[field.name] = "Enter a whole number.";
        continue;
      }
      if (field.min !== undefined && parsed < field.min) {
        errors[field.name] = `Must be ${field.min} or more.`;
        continue;
      }
      if (field.max !== undefined && parsed > field.max) {
        errors[field.name] = `Must be ${field.max} or less.`;
        continue;
      }
      body[field.name] = parsed;
      continue;
    }

    if (field.kind === "list") {
      const items = raw
        .split("\n")
        .map((line) => line.trim())
        .filter((line) => line.length > 0);
      if (items.length === 0) {
        if (field.required) errors[field.name] = "Enter at least one entry, one per line.";
        continue;
      }
      body[field.name] = items;
      continue;
    }

    // text, textarea, select
    if (raw.length === 0) {
      if (field.required) errors[field.name] = "This field is required.";
      continue;
    }
    if (field.maxLength !== undefined && raw.length > field.maxLength) {
      errors[field.name] = `At most ${field.maxLength} characters (this is ${raw.length}).`;
      continue;
    }
    if (field.minLength !== undefined && raw.length < field.minLength) {
      errors[field.name] = `At least ${field.minLength} characters (this is ${raw.length}).`;
      continue;
    }
    if (field.pattern !== undefined) {
      // A bad pattern from the API must never block a form: if it will not compile, skip the check
      // and let the API be the judge, rather than refusing input the API would have accepted.
      let allowed = true;
      try {
        allowed = new RegExp(field.pattern).test(raw);
      } catch {
        allowed = true;
      }
      if (!allowed) {
        errors[field.name] =
          `This does not look like a valid ${field.label.toLowerCase()}. ` +
          `It must match ${field.pattern}.`;
        continue;
      }
    }
    body[field.name] = raw;
  }

  return { body, errors };
}
