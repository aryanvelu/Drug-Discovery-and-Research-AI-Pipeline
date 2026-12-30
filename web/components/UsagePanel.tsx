import { finiteNumber, type Usage } from "@/lib/types";

/**
 * Tokens and cost for the run, shown next to the result so the bill is never a surprise.
 *
 * When the API reports no cost the panel says so, rather than printing `$0.00` — a zero would read
 * as "this run was free", which is exactly the claim migration 0008 refuses to make for rows it
 * does not know.
 */

const LABELS: [keyof Usage, string][] = [
  ["input_tokens", "Input tokens"],
  ["output_tokens", "Output tokens"],
  ["cache_read_tokens", "Cache-read tokens"],
  ["cache_write_tokens", "Cache-write tokens"],
  ["steps_used", "Agent steps"],
  ["calls_used", "Model calls"],
];

function formatTokens(value: number): string {
  return value.toLocaleString("en-US");
}

export function UsagePanel({ usage }: { usage: Usage | null | undefined }) {
  const cost = finiteNumber(usage?.cost_usd);
  const rows = LABELS.map(([key, label]) => {
    const value = finiteNumber(usage?.[key]);
    return value === undefined ? null : { label, value };
  }).filter((row): row is { label: string; value: number } => row !== null);

  return (
    <section
      aria-labelledby="usage-heading"
      className="rounded border border-[color:var(--line)] bg-white p-4"
    >
      <h3 id="usage-heading" className="m-0 text-sm font-semibold">
        What this run cost
      </h3>
      <p className="m-0 mt-1 text-2xl font-semibold tabular-nums">
        {cost === undefined ? (
          <span className="text-base font-normal text-[color:var(--muted)]">
            The API reported no cost for this run.
          </span>
        ) : (
          <>
            ${cost.toFixed(4)}
            <span className="ml-2 text-xs font-normal text-[color:var(--muted)]">estimated</span>
          </>
        )}
      </p>
      {rows.length > 0 ? (
        <dl className="m-0 mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-sm sm:grid-cols-3">
          {rows.map((row) => (
            <div key={row.label}>
              <dt className="text-[color:var(--muted)]">{row.label}</dt>
              <dd className="m-0 font-medium tabular-nums">{formatTokens(row.value)}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="m-0 mt-2 text-sm text-[color:var(--muted)]">No token counts were reported.</p>
      )}
    </section>
  );
}
