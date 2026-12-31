import type { UiError } from "@/lib/types";

/**
 * An error, shown as a sentence. The API's problem-detail objects never carry a stack trace, so the
 * message is printed as written; the extra fields are listed as a definition list rather than as
 * raw JSON, and nothing is dressed up as a crash.
 *
 * The panel uses the shared `.notice-error` treatment, whose text/tint pair was measured in
 * `globals.css` (7.30:1). The leading glyph is `aria-hidden`: `role="alert"` already tells a screen
 * reader this is an error, so the mark is for eyes only and carries no meaning of its own.
 *
 * **The title is an `h2`, not an `h3`.** Every place this panel is rendered — the workbench canvas
 * below its `h1`, `/runs/<id>` and `/examples/<id>` below theirs — put an `h3` directly under an
 * `h1`, which is a skipped level and breaks heading navigation exactly when something has already
 * gone wrong. `h2` is correct at all three call sites and needed no change at any of them. It stays
 * visually the same size: a heading's level is its position in the outline, not its type scale.
 */
export function ErrorPanel({ error, title = "That did not work" }: { error: UiError; title?: string }) {
  const extras = Object.entries(error.problem ?? {}).filter(
    ([key, value]) =>
      !["detail", "title", "type", "status", "instance"].includes(key) &&
      (typeof value === "string" || typeof value === "number" || typeof value === "boolean"),
  );

  return (
    <div role="alert" className="notice notice-error p-5">
      <h2 className="m-0 flex items-baseline gap-2 text-sm font-semibold">
        <span aria-hidden="true">✕</span>
        <span>
          {title}
          {error.status > 0 ? ` (HTTP ${error.status})` : ""}
        </span>
      </h2>
      <p className="m-0 mt-1.5 pl-5">{error.message}</p>
      {error.problem?.title && error.problem.title !== error.message ? (
        <p className="m-0 mt-1 pl-5">{error.problem.title}</p>
      ) : null}
      {extras.length > 0 ? (
        <dl className="m-0 mt-2.5 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 pl-5">
          {extras.map(([key, value]) => (
            <div key={key} className="contents">
              {/* No opacity here: fading the measured 7.30:1 text would quietly undo the measurement. */}
              <dt className="font-mono text-xs font-semibold">{key}</dt>
              <dd className="m-0 font-mono text-xs">{String(value)}</dd>
            </div>
          ))}
        </dl>
      ) : null}
    </div>
  );
}
