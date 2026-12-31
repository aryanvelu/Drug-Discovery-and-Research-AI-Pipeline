"use client";

import type { FormField } from "@/lib/schema";

/**
 * The form for one agent, generated from the input schema `GET /v1/agents` published.
 *
 * Every control has a real `<label>` tied to it by `id`, its description is linked with
 * `aria-describedby`, and an invalid field is marked `aria-invalid` with its message in the same
 * described-by chain — so a screen reader reads the label, the hint and the error together.
 *
 * The visual layer is the shared design system: `.field` and `.field-invalid` from `globals.css`,
 * whose focus ring and invalid colours were measured there. Nothing is restyled locally, so a
 * change to the field treatment happens in one place rather than fourteen.
 */
export function AgentForm({
  fields,
  values,
  errors,
  disabled,
  onChange,
}: {
  fields: readonly FormField[];
  values: Record<string, string>;
  errors: Record<string, string>;
  disabled: boolean;
  onChange: (name: string, value: string) => void;
}) {
  return (
    <div className="flex flex-col gap-5">
      {fields.map((field) => {
        const id = `field-${field.name}`;
        const hintId = `${id}-hint`;
        const errorId = `${id}-error`;
        const error = errors[field.name];
        const hasHint =
          field.description.length > 0 || field.kind === "list" || field.kind === "json";
        const described = [hasHint ? hintId : "", error ? errorId : ""]
          .filter((part) => part.length > 0)
          .join(" ");
        const common = {
          id,
          name: field.name,
          disabled,
          "aria-invalid": error ? true : undefined,
          "aria-describedby": described.length > 0 ? described : undefined,
          "aria-required": field.required || undefined,
          className: `field${error ? " field-invalid" : ""}`,
          value: values[field.name] ?? "",
          onChange: (
            event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>,
          ) => onChange(field.name, event.target.value),
        };

        return (
          <div key={field.name}>
            <div className="flex items-baseline justify-between gap-3">
              <label htmlFor={id} className="text-sm font-medium text-ink">
                {field.label}
              </label>
              {/* Required/optional is a word, not a red asterisk nobody can hear. */}
              <span className="text-xs font-medium text-muted">
                {field.required ? "Required" : "Optional"}
              </span>
            </div>

            <div className="mt-1.5">
              {field.kind === "textarea" ? (
                <textarea {...common} rows={3} />
              ) : field.kind === "json" ? (
                <textarea
                  {...common}
                  rows={6}
                  spellCheck={false}
                  className={`${common.className} font-mono`}
                />
              ) : field.kind === "list" ? (
                <textarea
                  {...common}
                  rows={4}
                  spellCheck={false}
                  className={`${common.className} font-mono`}
                />
              ) : field.kind === "select" ? (
                <select {...common}>
                  <option value="">— choose —</option>
                  {field.options.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              ) : field.kind === "boolean" ? (
                <select {...common}>
                  <option value="">— not set —</option>
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </select>
              ) : field.kind === "number" || field.kind === "integer" ? (
                <input
                  {...common}
                  type="number"
                  step={field.kind === "integer" ? 1 : "any"}
                  min={field.min}
                  max={field.max}
                />
              ) : (
                <input {...common} type="text" maxLength={field.maxLength} />
              )}
            </div>

            {hasHint ? (
              <p id={hintId} className="m-0 mt-1.5 text-xs leading-relaxed text-muted">
                {field.description}
                {field.kind === "list"
                  ? `${field.description ? " " : ""}One ${field.itemLabel || "entry"} per line.`
                  : ""}
                {field.kind === "json" ? `${field.description ? " " : ""}Enter valid JSON.` : ""}
              </p>
            ) : null}

            {error ? (
              // Utilities sit above `@layer components`, so the tighter padding wins without `!`.
              <p id={errorId} className="notice notice-error m-0 mt-1.5 px-3 py-1.5 text-xs font-medium">
                {error}
              </p>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}
