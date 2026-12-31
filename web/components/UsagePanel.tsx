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
    <section aria-labelledby="usage-heading" className="card p-5">
      <p className="eyebrow m-0">Cost</p>
      <h3 id="usage-heading" className="visually-hidden">
        What this run cost
      </h3>
      <p className="m-0 mt-1 text-2xl font-semibold tabular-nums text-ink">
        {cost === undefined ? (
          /* Never `$0.00`: a zero would read as "this run was free", a claim the API did not make. */
          <span className="text-base font-normal text-muted">
            The API reported no cost for this run.
          </span>
        ) : (
          <>
            ${cost.toFixed(4)}
            <span className="ml-2 text-xs font-normal text-muted">estimated</span>
          </>
        )}
      </p>
      {rows.length > 0 ? (
        <dl className="m-0 mt-4 grid grid-cols-2 gap-x-6 gap-y-3 border-t border-line pt-4 sm:grid-cols-3">
          {rows.map((row) => (
            <div key={row.label}>
              <dt className="text-[0.6875rem] font-semibold tracking-wide text-muted uppercase">
                {row.label}
              </dt>
              <dd className="m-0 mt-0.5 text-sm font-medium tabular-nums text-ink">
                {formatTokens(row.value)}
              </dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="m-0 mt-3 text-sm text-muted">No token counts were reported.</p>
      )}
    </section>
  );
}
