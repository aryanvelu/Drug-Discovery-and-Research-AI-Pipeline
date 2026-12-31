import { formatNumber } from "@/lib/chart";
import { finiteNumber, type ChartSpec } from "@/lib/types";

/**
 * The figure's numbers as a table — the same numbers, in the same order, from the same spec.
 *
 * It exists so that nothing in the picture is available only as a picture: a reader using a screen
 * reader, reading a text browser, or checking a value they half-read off an axis gets the figure
 * itself rather than a description of it. It is built from the **unfolded** series, so when a point
 * plot has folded several series into one colour slot, the per-series numbers are still here.
 *
 * The excluded rows get their own table, captioned as excluded, and are never mixed into the first
 * one. A table that listed them together would undo the whole point of the exclusion rule.
 */
export function FigureTable({ spec }: { spec: ChartSpec }) {
  const series = spec.series ?? [];
  const isPointKind = spec.kind === "scatter" || spec.kind === "dot";
  const excluded = spec.excluded ?? [];

  const headCell = "py-1.5 pr-3 text-left font-semibold text-ink";
  const bodyCell = "py-1.5 pr-3 align-top";

  return (
    <div className="mt-3 overflow-x-auto">
      <table className="w-full border-collapse text-[0.8125rem]">
        <caption className="visually-hidden text-left">
          {spec.title} — every plotted value.
          {excluded.length > 0
            ? ` ${excluded.length} excluded row(s) are listed in the second table and are not plotted.`
            : ""}
        </caption>
        <thead>
          <tr className="border-b border-line-strong">
            <th scope="col" className={headCell}>
              Series
            </th>
            <th scope="col" className={headCell}>
              Label
            </th>
            {isPointKind ? (
              <>
                <th scope="col" className={headCell}>
                  {spec.x_label || "x"}
                </th>
                <th scope="col" className={headCell}>
                  {spec.kind === "dot" ? spec.size_legend || "size" : spec.y_label || "y"}
                </th>
              </>
            ) : (
              <>
                <th scope="col" className={headCell}>
                  Value{spec.y_unit ? ` (${spec.y_unit})` : spec.x_unit ? ` (${spec.x_unit})` : ""}
                </th>
                <th scope="col" className={headCell}>
                  Error
                </th>
              </>
            )}
            <th scope="col" className={headCell}>
              Note
            </th>
          </tr>
        </thead>
        <tbody>
          {series.flatMap((group, seriesIndex) =>
            group.points.map((point, pointIndex) => (
              <tr key={`${seriesIndex}-${pointIndex}-${point.label}`} className="border-b border-line">
                <td className={`${bodyCell} text-muted`}>{group.name}</td>
                <td className={`${bodyCell} text-ink`}>{point.label}</td>
                {isPointKind ? (
                  <>
                    <td className={`${bodyCell} tabular-nums`}>{formatNumber(point.x)}</td>
                    <td className={`${bodyCell} tabular-nums`}>
                      {formatNumber(spec.kind === "dot" ? point.size : point.y)}
                    </td>
                  </>
                ) : (
                  <>
                    <td className={`${bodyCell} tabular-nums`}>{formatNumber(point.value)}</td>
                    <td className={`${bodyCell} tabular-nums`}>
                      {finiteNumber(point.error) === undefined ? "—" : formatNumber(point.error)}
                    </td>
                  </>
                )}
                <td className={`${bodyCell} text-muted`}>{point.note || "—"}</td>
              </tr>
            )),
          )}
        </tbody>
      </table>

      {excluded.length > 0 ? (
        <table className="mt-4 w-full border-collapse text-[0.8125rem]">
          <caption className="pb-1 text-left text-[0.75rem] font-semibold text-ink">
            Excluded rows — present in the data, deliberately not plotted
          </caption>
          <thead>
            <tr className="border-b border-line-strong">
              <th scope="col" className={headCell}>
                Label
              </th>
              <th scope="col" className={headCell}>
                Reason it is not plotted
              </th>
            </tr>
          </thead>
          <tbody>
            {excluded.map((point, index) => (
              <tr key={`${index}-${point.label}`} className="border-b border-line">
                <td className={`${bodyCell} text-ink`}>{point.label}</td>
                <td className={`${bodyCell} text-muted`}>{point.reason || "no reason given"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </div>
  );
}
