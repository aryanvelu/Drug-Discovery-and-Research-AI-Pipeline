import type { UiError } from "@/lib/types";

/**
 * An error, shown as a sentence. The API's problem-detail objects never carry a stack trace, so the
 * message is printed as written; the extra fields are listed as a definition list rather than as
 * raw JSON, and nothing is dressed up as a crash.
 */
export function ErrorPanel({ error, title = "That did not work" }: { error: UiError; title?: string }) {
  const extras = Object.entries(error.problem ?? {}).filter(
    ([key, value]) =>
      !["detail", "title", "type", "status", "instance"].includes(key) &&
      (typeof value === "string" || typeof value === "number" || typeof value === "boolean"),
  );

  return (
    <div
      role="alert"
      className="rounded border-2 border-rose-800 bg-rose-50 p-4 text-sm text-rose-950"
    >
      <h3 className="m-0 mb-1 text-sm font-semibold">
        <span aria-hidden="true">✕ </span>
        {title}
        {error.status > 0 ? ` (HTTP ${error.status})` : ""}
      </h3>
      <p className="m-0">{error.message}</p>
      {error.problem?.title && error.problem.title !== error.message ? (
        <p className="m-0 mt-1">{error.problem.title}</p>
      ) : null}
      {extras.length > 0 ? (
        <dl className="m-0 mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
          {extras.map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="font-mono text-xs text-rose-900">{key}</dt>
              <dd className="m-0 font-mono text-xs">{String(value)}</dd>
            </div>
          ))}
        </dl>
      ) : null}
    </div>
  );
}
