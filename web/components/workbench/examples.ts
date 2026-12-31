/**
 * Example inputs for the empty state, read out of the schema the service published — and **nothing
 * else**.
 *
 * The live-shaped schemas carry no `examples` array. What they do carry is an `e.g.` clause inside
 * several field descriptions: `"Gene the question is about, e.g. APOE."`, `'The variant question,
 * e.g. "What is known about APOE C130R?"'`. Those are the service's own words about its own field,
 * so quoting them back is reporting, not inventing.
 *
 * **When the schema offers nothing, this returns an empty array and the caller renders no example
 * block.** That is the whole point. Pairing a gene with a disease to make a fuller-looking example
 * would be a biological claim this UI is in no position to make — "APOE in Parkinson's" is not a
 * neutral placeholder, it is wrong — and a wrong example is worse than no example. The same rule
 * bans composing a question out of a one-field hint: a chip is labelled `Gene: APOE`, so what it
 * will put in the form is exactly what it says, never dressed up as a whole query.
 *
 * Most agents honestly yield one example. Some yield none.
 */

import type { FormField } from "@/lib/schema";

export interface FormExample {
  /** Field name → value, ready to write straight into the form. Only fields the schema described. */
  values: Readonly<Record<string, string>>;
  /** What the chip reads: `Gene: APOE`. Always the field's own label and the schema's own value. */
  label: string;
}

/**
 * Opening quote characters whose span is taken whole. The straight apostrophe is deliberately not
 * one of them: `"Alzheimer's disease"` would otherwise close at the apostrophe and the example
 * would be cut to "Alzheimer". A closing quote is looked up from its opener, not guessed.
 */
const QUOTE_PAIRS: readonly (readonly [string, string])[] = [
  ['"', '"'],
  ["\u201c", "\u201d"],
  ["\u2018", "\u2019"],
];

/** Longer than this is a sentence of prose that happened to follow an `e.g.`, not a field value. */
const MAX_EXAMPLE_LENGTH = 160;

/**
 * Every value a field description offers after an `e.g.`, in the order written.
 *
 * A quoted span is preferred, because the service quotes whole questions. Otherwise the text runs
 * up to the final period, which is what strips the sentence-ending full stop from `e.g. APOE.`
 */
export function exampleValues(description: string): string[] {
  const found: string[] = [];
  const marker = /\be\.\s?g\.[,:]?\s*/gi;
  let match: RegExpExecArray | null = marker.exec(description);
  while (match !== null) {
    const rest = description.slice(match.index + match[0].length);
    const value = readOneValue(rest);
    if (value !== undefined) found.push(value);
    match = marker.exec(description);
  }
  return found;
}

function readOneValue(rest: string): string | undefined {
  const pair = QUOTE_PAIRS.find(([open]) => rest.startsWith(open));
  if (pair !== undefined) {
    const end = rest.indexOf(pair[1], pair[0].length);
    if (end > pair[0].length) return clean(rest.slice(pair[0].length, end));
    return undefined;
  }
  const trimmed = rest.trim();
  const lastPeriod = trimmed.lastIndexOf(".");
  return clean(lastPeriod > 0 ? trimmed.slice(0, lastPeriod) : trimmed);
}

function clean(raw: string): string | undefined {
  const value = raw.trim().replace(/[,;:]+$/, "").trim();
  if (value.length === 0 || value.length > MAX_EXAMPLE_LENGTH) return undefined;
  return value;
}

/**
 * The examples to offer for one agent's form, at most three.
 *
 * Values are paired across fields **index-wise**: the first value of every field that has one makes
 * the first example, the second values make the second, and a field that ran out simply does not
 * appear in the later examples. A field rendered as a raw JSON editor is skipped, because writing a
 * bare string into it would produce a body the form itself would then reject as invalid JSON.
 */
export function examplesFor(fields: readonly FormField[]): FormExample[] {
  const offers = fields
    .filter((field) => field.kind !== "json")
    .map((field) => ({ field, values: exampleValues(field.description) }))
    .filter((offer) => offer.values.length > 0);

  if (offers.length === 0) return [];

  const depth = Math.min(3, Math.max(...offers.map((offer) => offer.values.length)));
  const examples: FormExample[] = [];
  for (let index = 0; index < depth; index += 1) {
    const values: Record<string, string> = {};
    const parts: string[] = [];
    for (const offer of offers) {
      const value = offer.values[index];
      if (value === undefined) continue;
      values[offer.field.name] = value;
      parts.push(`${offer.field.label}: ${value}`);
    }
    if (parts.length > 0) examples.push({ values, label: parts.join("  ·  ") });
  }
  return examples;
}
