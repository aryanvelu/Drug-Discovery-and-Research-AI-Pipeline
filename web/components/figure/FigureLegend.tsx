import { seriesColour, seriesHatch, seriesMarker } from "@/lib/chart";
import type { ChartSpec } from "@/lib/types";
import { Hatch, Marker, hatchWord, markerWord } from "./marks";

/**
 * The key, shown whenever there are two or more series.
 *
 * Each entry **names its mark in text** — "circle marker", "diagonal hatch" — beside the swatch.
 * That is the rule this renderer keeps everywhere: colour never carries meaning on its own, so a
 * reader who cannot separate two hues can still read which series is which off the legend and match
 * it to the shape in the plot. The swatch itself is drawn by the same `Marker` the plot uses.
 *
 * A single-series chart gets no legend: the axis title already says what is plotted, and a one-row
 * key is furniture.
 */
export function FigureLegend({ spec, uid }: { spec: ChartSpec; uid: string }) {
  const series = spec.series ?? [];
  if (series.length < 2) return null;
  const isPointKind =
    spec.kind === "scatter" || spec.kind === "dot" || spec.kind === "lollipop";

  const channels: string[] = [];
  if (spec.size_legend) channels.push(spec.size_legend);
  if (spec.colour_legend) channels.push(spec.colour_legend);

  return (
    <div className="rounded-lg border border-line bg-page p-3">
      <p className="eyebrow m-0">Series</p>
      <ul className="m-0 mt-2 list-none space-y-2 p-0 text-[0.75rem]">
        {series.map((group, index) => (
          <li key={`${group.name}-${index}`} className="flex items-start gap-2">
            <svg width={16} height={16} aria-hidden="true" className="mt-0.5 shrink-0">
              <defs>
                <Hatch id={`${uid}-legend-${index}`} kind={seriesHatch(group, index)} />
              </defs>
              <Marker
                shape={seriesMarker(group, index)}
                cx={8}
                cy={8}
                r={5}
                colour={seriesColour(index)}
                hatchId={`${uid}-legend-${index}`}
              />
            </svg>
            <span className="min-w-0">
              <span className="block font-medium text-ink">{group.name}</span>
              <span className="block text-muted">
                {isPointKind
                  ? markerWord(seriesMarker(group, index))
                  : hatchWord(seriesHatch(group, index))}
                {", "}
                <span className="tabular-nums">{group.points.length}</span>{" "}
                point{group.points.length === 1 ? "" : "s"}
              </span>
            </span>
          </li>
        ))}
      </ul>
      {channels.length > 0 ? (
        <ul className="m-0 mt-2.5 list-none space-y-1 border-t border-line p-0 pt-2 text-[0.6875rem] text-muted">
          {channels.map((channel) => (
            <li key={channel}>{channel}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
