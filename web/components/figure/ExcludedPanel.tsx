import type { ChartPoint } from "@/lib/types";

/**
 * The rows that exist in the data and are deliberately not plotted: counted, grouped by reason,
 * listed beside the figure.
 *
 * This panel is the reason `excluded[]` is in the spec at all instead of the points being deleted
 * upstream. On a volcano plot they are genes whose FDR was withheld; drawn at y = 0 they would read
 * as "measured, and not significant", which asserts a measurement nobody made. Counting them beside
 * the plot says the true thing: the rows are there, and this figure cannot place them.
 *
 * Styled as a bordered aside rather than a warning. A withheld number is not an error.
 */
export function ExcludedPanel({ points }: { points: readonly ChartPoint[] }) {
  const grouped = new Map<string, string[]>();
  for (const point of points) {
    const reason = point.reason && point.reason.trim().length > 0 ? point.reason : "no reason given";
    const existing = grouped.get(reason);
    if (existing) existing.push(point.label);
    else grouped.set(reason, [point.label]);
  }

  return (
    <aside className="rounded-lg border border-dashed border-line-strong bg-page p-3">
      <p className="eyebrow m-0">Not plotted</p>
      <p className="m-0 mt-1.5 text-[0.8125rem] font-semibold text-ink">
        {points.length} row{points.length === 1 ? "" : "s"} excluded
      </p>
      <p className="m-0 mt-1 text-[0.75rem] leading-relaxed text-muted">
        Present in the data. Left out because the number this figure would need was not measured or
        was withheld — plotting them would assert a measurement that was never made.
      </p>
      <ul className="m-0 mt-2.5 list-none space-y-2 p-0 text-[0.75rem]">
        {[...grouped.entries()].map(([reason, labels]) => (
          <li key={reason}>
            <span className="font-semibold tabular-nums text-ink">{labels.length}</span>{" "}
            <span className="text-ink">{reason}</span>
            <span className="block text-muted">
              {labels.slice(0, 8).join(", ")}
              {labels.length > 8 ? `, and ${labels.length - 8} more` : ""}
            </span>
          </li>
        ))}
      </ul>
    </aside>
  );
}
