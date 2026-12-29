/**
 * The arithmetic behind a chart, kept out of the component so it can be read (and reasoned about)
 * on its own.
 *
 * Two rules from `src/bioagents/viz/data.py` are enforced here rather than left to the renderer:
 *
 *  * `excluded[]` points are **never** given a position. They are not in the domain, not in the
 *    series, not in the table. A gene whose FDR was withheld, drawn at y = 0, would read as
 *    "measured and not significant" — a scientific misstatement. They are counted and explained
 *    beside the chart instead.
 *  * A series is told apart by **marker shape and fill pattern as well as colour**, and every value
 *    is also available as text, so no meaning rests on colour.
 */

import {
  finiteNumber,
  type ChartPoint,
  type ChartSeries,
  type ChartSpec,
  type MarkerShape,
} from "./types";

/**
 * A colourblind-safe qualitative palette (Okabe-Ito, minus the pure red/green pairing). Colour is
 * the *last* channel: shape and hatch carry the same information.
 */
export const SERIES_COLOURS: readonly string[] = [
  "#0072b2",
  "#e69f00",
  "#009e73",
  "#cc79a7",
  "#56b4e9",
  "#d55e00",
  "#525252",
] as const;

export const SERIES_MARKERS: readonly MarkerShape[] = [
  "circle",
  "square",
  "triangle",
  "diamond",
  "cross",
] as const;

/** Repeating CSS-ish hatch names, applied as SVG patterns in the component. */
export const SERIES_HATCHES: readonly string[] = ["none", "diagonal", "dots", "cross", "vertical"] as const;

export function seriesColour(index: number): string {
  return SERIES_COLOURS[index % SERIES_COLOURS.length] ?? "#0072b2";
}

export function seriesMarker(series: ChartSeries, index: number): MarkerShape {
  return series.marker ?? SERIES_MARKERS[index % SERIES_MARKERS.length] ?? "circle";
}

export function seriesHatch(series: ChartSeries, index: number): string {
  if (series.hatch && series.hatch.trim().length > 0) return "diagonal";
  return SERIES_HATCHES[index % SERIES_HATCHES.length] ?? "none";
}

/** True when there is at least one drawable point. Mirrors the pydantic computed field. */
export function hasData(spec: ChartSpec): boolean {
  if (typeof spec.has_data === "boolean") return spec.has_data;
  return (spec.series ?? []).some((series) => series.points.length > 0);
}

/** Non-empty when there is nothing to draw and this text says why. */
export function emptyMessage(spec: ChartSpec): string {
  const reason = (spec.empty_reason ?? "").trim();
  if (reason.length > 0) return reason;
  if (spec.kind === "none") return "This result has no chart.";
  if (!hasData(spec)) return "No data to plot.";
  return "";
}

export interface Range {
  min: number;
  max: number;
}

/** A range padded away from a single repeated value, so one point is not drawn on an axis line. */
function padded(values: readonly number[], includeZero: boolean): Range {
  const finite = values.filter((value) => Number.isFinite(value));
  if (finite.length === 0) return { min: 0, max: 1 };
  let min = Math.min(...finite);
  let max = Math.max(...finite);
  if (includeZero) {
    min = Math.min(min, 0);
    max = Math.max(max, 0);
  }
  if (min === max) {
    const step = Math.abs(min) > 0 ? Math.abs(min) * 0.1 : 1;
    return { min: min - step, max: max + step };
  }
  const pad = (max - min) * 0.06;
  return { min: min - pad, max: max + pad };
}

/** Linear interpolation onto a pixel span. */
export function scale(value: number, range: Range, from: number, to: number): number {
  if (range.max === range.min) return (from + to) / 2;
  const t = (value - range.min) / (range.max - range.min);
  return from + t * (to - from);
}

/** Tick values across a range: a small fixed count, rounded for legibility. */
export function ticks(range: Range, count = 5): number[] {
  if (range.max === range.min) return [range.min];
  const step = (range.max - range.min) / (count - 1);
  const out: number[] = [];
  for (let index = 0; index < count; index += 1) out.push(range.min + step * index);
  return out;
}

/** A number as a researcher would read it: no 17-digit floats, no scientific notation for 0.5. */
export function formatNumber(value: number | null | undefined): string {
  const number = finiteNumber(value);
  if (number === undefined) return "not reported";
  const magnitude = Math.abs(number);
  if (number === 0) return "0";
  if (magnitude >= 1e6 || magnitude < 1e-3) return number.toExponential(2);
  if (magnitude >= 100) return number.toFixed(1);
  if (magnitude >= 1) return number.toFixed(2);
  return number.toFixed(3);
}

export interface BarDatum {
  seriesIndex: number;
  seriesName: string;
  point: ChartPoint;
  value: number;
}

/** Bar categories in the order the spec gives them, with each series' value per category. */
export interface BarLayout {
  categories: string[];
  /** `cells[categoryIndex][seriesIndex]` — undefined where a series has no bar for a category. */
  cells: (BarDatum | undefined)[][];
  range: Range;
}

export function barLayout(spec: ChartSpec): BarLayout {
  const series = spec.series ?? [];
  const categories: string[] = [];
  for (const group of series) {
    for (const point of group.points) {
      if (!categories.includes(point.label)) categories.push(point.label);
    }
  }
  const cells: (BarDatum | undefined)[][] = categories.map(() => series.map(() => undefined));
  const values: number[] = [];
  const stacked = spec.kind === "stacked_bar";
  const stackTotals = categories.map(() => 0);

  series.forEach((group, seriesIndex) => {
    for (const point of group.points) {
      const value = finiteNumber(point.value);
      if (value === undefined) continue;
      const categoryIndex = categories.indexOf(point.label);
      if (categoryIndex < 0) continue;
      const row = cells[categoryIndex];
      if (row) row[seriesIndex] = { seriesIndex, seriesName: group.name, point, value };
      values.push(value);
      stackTotals[categoryIndex] = (stackTotals[categoryIndex] ?? 0) + value;
      const error = finiteNumber(point.error);
      if (error !== undefined) {
        values.push(value + error, value - error);
      }
    }
  });

  const range = padded(stacked ? stackTotals : values, true);
  return { categories, cells, range };
}

export interface PointDatum {
  seriesIndex: number;
  seriesName: string;
  point: ChartPoint;
  x: number;
  y: number;
}

export interface ScatterLayout {
  points: PointDatum[];
  xRange: Range;
  yRange: Range;
  sizeRange: Range | undefined;
}

/**
 * Scatter and dot layouts. A dot plot puts the category in `label` and the enrichment in `x`, so
 * its y position is the category index — that is the documented shape, not a guess.
 */
export function scatterLayout(spec: ChartSpec, categories?: readonly string[]): ScatterLayout {
  const series = spec.series ?? [];
  const points: PointDatum[] = [];
  const xs: number[] = [];
  const ys: number[] = [];
  const sizes: number[] = [];
  const isDot = spec.kind === "dot";

  series.forEach((group, seriesIndex) => {
    group.points.forEach((point) => {
      const x = finiteNumber(point.x);
      if (x === undefined) return;
      let y: number | undefined;
      if (isDot) {
        const categoryIndex = categories ? categories.indexOf(point.label) : -1;
        y = categoryIndex >= 0 ? categoryIndex : undefined;
      } else {
        y = finiteNumber(point.y);
      }
      if (y === undefined) return;
      points.push({ seriesIndex, seriesName: group.name, point, x, y });
      xs.push(x);
      ys.push(y);
      const size = finiteNumber(point.size);
      if (size !== undefined) sizes.push(size);
    });
  });

  for (const threshold of spec.thresholds ?? []) {
    const value = finiteNumber(threshold.value);
    if (value === undefined) continue;
    if (threshold.axis === "x") xs.push(value);
    else ys.push(value);
  }

  return {
    points,
    xRange: padded(xs, false),
    yRange: isDot ? { min: -0.5, max: Math.max(0.5, (categories?.length ?? 1) - 0.5) } : padded(ys, false),
    sizeRange: sizes.length > 0 ? { min: Math.min(...sizes), max: Math.max(...sizes) } : undefined,
  };
}

/** Dot-plot categories, in the order the spec lists them. */
export function dotCategories(spec: ChartSpec): string[] {
  const categories: string[] = [];
  for (const group of spec.series ?? []) {
    for (const point of group.points) {
      if (!categories.includes(point.label)) categories.push(point.label);
    }
  }
  return categories;
}

/** Marker radius for a dot plot's size channel, in pixels. */
export function markerRadius(size: number | null | undefined, range: Range | undefined): number {
  const value = finiteNumber(size);
  if (value === undefined || range === undefined) return 4.5;
  if (range.max === range.min) return 7;
  const t = (value - range.min) / (range.max - range.min);
  return 3.5 + t * 8.5;
}

/**
 * The chart in words: the same information the picture carries, for a screen reader, a text
 * browser, or anybody who would rather read it. Excluded points are described as excluded, with
 * their reasons — never as data.
 */
export function textAlternative(spec: ChartSpec): string {
  const lines: string[] = [];
  lines.push(`${spec.title} — ${spec.kind} chart.`);
  const empty = emptyMessage(spec);
  if (empty.length > 0) {
    lines.push(`Nothing is plotted: ${empty}`);
  } else {
    const series = spec.series ?? [];
    for (const group of series) {
      const described = group.points.map((point) => describePoint(spec, point)).join("; ");
      lines.push(`Series "${group.name}" (${group.points.length} point(s)): ${described}.`);
    }
  }
  for (const threshold of spec.thresholds ?? []) {
    const label = threshold.label && threshold.label.length > 0 ? ` (${threshold.label})` : "";
    lines.push(`Reference line on the ${threshold.axis} axis at ${formatNumber(threshold.value)}${label}.`);
  }
  const excluded = spec.excluded ?? [];
  if (excluded.length > 0) {
    lines.push(
      `${excluded.length} row(s) exist in the data and are deliberately not plotted: ` +
        excluded
          .slice(0, 10)
          .map((point) => `${point.label} (${point.reason || "no reason given"})`)
          .join("; ") +
        (excluded.length > 10 ? `; and ${excluded.length - 10} more.` : "."),
    );
  }
  for (const note of spec.notes ?? []) lines.push(note);
  lines.push(spec.caption);
  return lines.join(" ");
}

function describePoint(spec: ChartSpec, point: ChartPoint): string {
  const parts: string[] = [point.label];
  if (spec.kind === "scatter") {
    parts.push(`x ${formatNumber(point.x)}${unit(spec.x_unit)}, y ${formatNumber(point.y)}${unit(spec.y_unit)}`);
  } else if (spec.kind === "dot") {
    parts.push(`${formatNumber(point.x)}${unit(spec.x_unit)}`);
    const size = finiteNumber(point.size);
    if (size !== undefined) parts.push(`${spec.size_legend || "size"} ${formatNumber(size)}`);
    const colour = finiteNumber(point.colour_value);
    if (colour !== undefined) parts.push(`${spec.colour_legend || "colour"} ${formatNumber(colour)}`);
  } else {
    parts.push(`${formatNumber(point.value)}${unit(spec.y_unit || spec.x_unit)}`);
    const error = finiteNumber(point.error);
    if (error !== undefined) parts.push(`±${formatNumber(error)}`);
  }
  if (point.note && point.note.length > 0) parts.push(point.note);
  return parts.join(" ");
}

function unit(value: string | undefined): string {
  return value && value.length > 0 ? ` ${value}` : "";
}
