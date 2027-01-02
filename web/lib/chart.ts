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
  type StructureView,
} from "./types";

/**
 * The series palette: six hues led by a deep teal a step away from the brand accent, so a figure
 * sits inside the app's own colour world instead of importing a generic chart look.
 *
 * **Every value here was measured, and the exact numbers are below. Do not "tidy" a hex.** The teal
 * is one thousandth of a chroma unit above the floor: `#008a80` measures chroma 0.0999 and fails.
 *
 * Measured with `dataviz/scripts/validate_palette.js ... --mode light` (surface #ffffff,
 * categorical), 2026-12-30:
 *
 *   All six, adjacent pairs (bars, stacked bars) -> exit 0, ALL CHECKS PASS
 *     Lightness band      all 6 inside L 0.43-0.78
 *     Chroma floor        all 6 >= 0.1
 *     CVD separation      worst adjacent #5e7a00<->#a01a5c dE 11.7 (deutan) - tritan 7.9
 *     Normal-vision floor worst adjacent #00688f<->#5e7a00 dE 19.8 (normal)
 *     Contrast vs surface all 6 >= 3:1
 *
 *   First four, ALL pairs (`--pairs all`; scatter and dot, where any two series can touch)
 *     -> exit 0, ALL CHECKS PASS
 *     CVD separation      worst all-pairs #a01a5c<->#018d82 dE 9.9 (deutan) - tritan 8.8
 *     Normal-vision floor worst all-pairs #a01a5c<->#b4530a dE 16.5 (normal)
 *
 *   Five, ALL pairs -> exit 1, FAILED
 *     CVD separation      worst all-pairs #5e7a00<->#b4530a dE 2.8 (deutan)
 *     Normal-vision floor worst all-pairs #5e7a00<->#018d82 dE 12.9 (normal), below 15
 *
 * That last line is why `POINT_SERIES_CAP` exists: slots 5 and 6 may appear only where series are
 * laid out side by side and never adjacent in the colour sense (bars), never scattered among each
 * other. The CVD figures sit in the 6-8 "legal only with secondary encoding" band, which this
 * renderer satisfies by construction: marker shape, fill pattern, a named legend and a data table.
 *
 * The palette the previous version shipped (Okabe-Ito plus a grey) measured exit 1: chroma floor
 * FAIL on #525252 (chroma 0), CVD WARN #cc79a7<->#009e73 dE 7.6 deutan, contrast WARN #e69f00 2.25
 * and #56b4e9 2.31.
 */
export const SERIES_COLOURS: readonly string[] = [
  "#018d82",
  "#b4530a",
  "#6a4ce2",
  "#a01a5c",
  "#5e7a00",
  "#00688f",
] as const;

/**
 * How many series a scatter or dot plot may colour before folding the rest together.
 *
 * Four, because only the first four slots clear the all-pairs check above. In a point cloud any two
 * series can end up side by side, so the adjacent-pairs result does not apply.
 */
export const POINT_SERIES_CAP = 4;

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
  return SERIES_COLOURS[index % SERIES_COLOURS.length] ?? "#018d82";
}

/**
 * Point series, capped at `POINT_SERIES_CAP`. Past the cap the tail is folded into one "Other"
 * series that keeps **every** point — nothing is dropped, only the colour slot is shared — and the
 * folded series' name lists the series it merged, so the reader can still see what went in. The
 * data table and the text alternative are built from the unfolded spec, so the exact per-series
 * numbers remain available.
 */
export function foldPointSeries(series: readonly ChartSeries[]): {
  series: ChartSeries[];
  note: string;
} {
  if (series.length <= POINT_SERIES_CAP) return { series: [...series], note: "" };
  const kept = series.slice(0, POINT_SERIES_CAP - 1);
  const tail = series.slice(POINT_SERIES_CAP - 1);
  const names = tail.map((group) => group.name);
  const folded: ChartSeries = {
    name: `Other (${tail.length} series: ${names.join(", ")})`,
    points: tail.flatMap((group) => [...group.points]),
  };
  return {
    series: [...kept, folded],
    note:
      `${tail.length} series share one colour here (${names.join(", ")}). A point plot can only ` +
      `tell ${POINT_SERIES_CAP} colours apart under colour-vision deficiency; every point is still ` +
      `drawn, and the data table below lists each series separately.`,
  };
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

/**
 * Tick values across a range, at nice round numbers.
 *
 * The old version walked `range.min + step * i`, and because `range` is **padded** (see `padded`)
 * its minimum is an arbitrary float — the volcano plot's x axis read -0.09, 0.31, 0.71, 1.11. A
 * reader cannot locate a value on an axis whose labels are not round, so the step is snapped to
 * 1, 2, 2.5 or 5 times a power of ten and the first tick to a multiple of that step. Ticks are only
 * emitted inside the range, so a gridline is never drawn outside the plot box.
 *
 * `count` is a *target*: a nice step rarely divides the range into exactly that many intervals.
 */
export function ticks(range: Range, count = 5): number[] {
  if (!Number.isFinite(range.min) || !Number.isFinite(range.max)) return [];
  if (range.max === range.min) return [range.min];
  const span = range.max - range.min;
  const rough = span / Math.max(1, count - 1);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const normalised = rough / magnitude;
  // Snap to 1, 2, 5 or 10 at the *geometric* midpoints (sqrt 2, sqrt 10, sqrt 50) rather than at the
  // values themselves. Rounding up at 2 and 5 instead pushed the docking axis from a 2-wide step to
  // a 5-wide one and left it labelled "-5, 0" across a span of ten — two ticks for the whole plot.
  const nice =
    normalised < Math.SQRT2 ? 1 : normalised < Math.sqrt(10) ? 2 : normalised < Math.sqrt(50) ? 5 : 10;
  const step = nice * magnitude;

  const first = Math.ceil(range.min / step - 1e-9) * step;
  const out: number[] = [];
  // Accumulating `first + index * step` rather than `value += step` keeps float error from growing.
  for (let index = 0; index < 64; index += 1) {
    const value = first + index * step;
    if (value > range.max + step * 1e-9) break;
    // -0 and 1.0000000000000002 both read as noise on an axis; snap to the step's own precision.
    const snapped = Number((Math.abs(value) < step * 1e-9 ? 0 : value).toPrecision(12));
    out.push(snapped === 0 ? 0 : snapped);
  }
  // A range narrower than one nice step would otherwise label a single edge, or nothing at all.
  if (out.length < 2) return [range.min, range.max];
  return out;
}

/** How many decimals it takes to write `step` exactly, capped at six. */
function decimalsFor(step: number): number {
  const text = step.toPrecision(12).replace(/0+$/, "");
  const dot = text.indexOf(".");
  if (dot < 0) return 0;
  return Math.min(6, text.length - dot - 1);
}

/**
 * Tick labels for one axis, all at the same precision.
 *
 * `formatNumber` picks its precision per value, which on an axis produces "0.500, 1.00, 1.50" —
 * three different precisions in one column — and turns a count axis into "5.00 trials, 10.00
 * trials". An axis is read as a column of numbers, so the precision comes from the **step**, once,
 * and every label on the axis uses it.
 */
export function tickLabels(values: readonly number[]): string[] {
  if (values.length === 0) return [];
  const first = values[0];
  if (first === undefined) return [];
  if (values.length === 1) return [formatNumber(first)];
  const second = values[1];
  const step = second === undefined ? 0 : Math.abs(second - first);
  if (!Number.isFinite(step) || step === 0) return values.map((value) => formatNumber(value));
  const largest = Math.max(...values.map((value) => Math.abs(value)));
  // Outside this band a fixed-decimal label is unreadable; fall back to exponents, still uniform.
  if (largest >= 1e6 || (largest > 0 && largest < 1e-3)) {
    return values.map((value) => value.toExponential(2));
  }
  const decimals = decimalsFor(step);
  return values.map((value) => (Object.is(value, -0) ? 0 : value).toFixed(decimals));
}

/**
 * Mark geometry, in pixels, kept beside the arithmetic because these are measurements rather than
 * styling: a figure whose bars are 60px wide and whose markers are 9px across is a dashboard.
 */
/** No bar is thicker than this, however few categories there are. */
export const BAR_MAX_THICKNESS = 24;
/** The gap between adjacent bars, and between stacked segments. Painted as the surface colour. */
export const BAR_GAP = 2;
/** The corner radius on a bar's data end. The baseline end stays square. */
export const BAR_RADIUS = 4;
/** The smallest scatter marker radius: 4px radius is an 8px mark, the floor for a hit target. */
export const MARKER_MIN_RADIUS = 4;
/** The surface-coloured ring that separates overlapping markers. */
export const MARKER_RING = 2;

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

/**
 * How thick one bar is, and how wide the group of bars for one category is.
 *
 * `bandSize * 0.72` on its own gives a 120px bar when there are three categories, which reads as a
 * dashboard tile rather than a measurement — so the thickness is capped at `BAR_MAX_THICKNESS` and
 * the group is re-centred in its band at that width.
 */
export function barThickness(
  bandSize: number,
  seriesCount: number,
  stacked: boolean,
): { thickness: number; slot: number } {
  const count = Math.max(1, seriesCount);
  const available = bandSize * 0.72;
  const raw = stacked ? available : available / count;
  const thickness = Math.max(1, Math.min(raw, BAR_MAX_THICKNESS));
  return { thickness, slot: stacked ? thickness : thickness * count };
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

export interface LollipopDatum {
  seriesIndex: number;
  seriesName: string;
  point: ChartPoint;
  /** The sequence coordinate the lollipop stands at. */
  x: number;
  /** The stem's height. */
  value: number;
}

export interface LollipopLayout {
  points: LollipopDatum[];
  xRange: Range;
  valueRange: Range;
}

/**
 * Lollipop layout: a coordinate on x and a stem of height `value`.
 *
 * The value range always includes zero, because a stem is drawn from the baseline and a range that
 * floated above zero would make a one-star record look as tall as a four-star one. A point missing
 * either number is not placed at all — the same rule as everywhere else here.
 */
export function lollipopLayout(spec: ChartSpec): LollipopLayout {
  const points: LollipopDatum[] = [];
  const xs: number[] = [];
  const values: number[] = [];
  (spec.series ?? []).forEach((group, seriesIndex) => {
    for (const point of group.points) {
      const x = finiteNumber(point.x);
      const value = finiteNumber(point.value);
      if (x === undefined || value === undefined) continue;
      points.push({ seriesIndex, seriesName: group.name, point, x, value });
      xs.push(x);
      values.push(value);
    }
  });
  for (const threshold of spec.thresholds ?? []) {
    const value = finiteNumber(threshold.value);
    if (value === undefined) continue;
    if (threshold.axis === "x") xs.push(value);
    else values.push(value);
  }
  return { points, xRange: padded(xs, false), valueRange: padded(values, true) };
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

/**
 * Marker radius for a dot plot's size channel, in pixels. The floor is `MARKER_MIN_RADIUS`, so the
 * smallest dot is still an 8px mark that can be hit with a pointer and seen on a printout.
 */
export function markerRadius(size: number | null | undefined, range: Range | undefined): number {
  const value = finiteNumber(size);
  if (value === undefined || range === undefined) return MARKER_MIN_RADIUS + 1;
  if (range.max === range.min) return 7;
  const t = (value - range.min) / (range.max - range.min);
  return MARKER_MIN_RADIUS + t * 8;
}

/** Which end of a bar carries the data, and therefore the rounded corners. */
export type BarEnd = "top" | "bottom" | "left" | "right" | "none";

/**
 * A bar as an SVG path: square at the baseline, rounded at the data end.
 *
 * A rectangle with all four corners rounded reads as a pill and loses the baseline; a rectangle
 * with none reads as a dashboard. The radius is clamped against the bar's own size so a one-pixel
 * bar is not bent into an arc.
 */
export function barPath(
  x: number,
  y: number,
  width: number,
  height: number,
  end: BarEnd,
  radius = BAR_RADIUS,
): string {
  const w = Math.max(0, width);
  const h = Math.max(0, height);
  const r = Math.max(0, Math.min(radius, w / 2, h / 2));
  if (r === 0 || end === "none") return `M${x},${y} h${w} v${h} h${-w} Z`;
  const right = x + w;
  const bottom = y + h;
  if (end === "top") {
    return `M${x},${bottom} V${y + r} Q${x},${y} ${x + r},${y} H${right - r} Q${right},${y} ${right},${y + r} V${bottom} Z`;
  }
  if (end === "bottom") {
    return `M${x},${y} V${bottom - r} Q${x},${bottom} ${x + r},${bottom} H${right - r} Q${right},${bottom} ${right},${bottom - r} V${y} Z`;
  }
  if (end === "right") {
    return `M${x},${y} H${right - r} Q${right},${y} ${right},${y + r} V${bottom - r} Q${right},${bottom} ${right - r},${bottom} H${x} Z`;
  }
  return `M${right},${y} H${x + r} Q${x},${y} ${x},${y + r} V${bottom - r} Q${x},${bottom} ${x + r},${bottom} H${right} Z`;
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
  if (spec.structure) lines.push(structureSentence(spec.structure));
  for (const note of spec.notes ?? []) lines.push(note);
  lines.push(spec.caption);
  return lines.join(" ");
}

/**
 * The structure and its confidence in one sentence, for the text alternative and for the panel
 * beside the viewer. Only the numbers the source stated are mentioned; nothing is filled in.
 */
export function structureSentence(view: StructureView): string {
  const parts: string[] = [
    `Structure ${view.identifier}, ${
      view.kind === "experimental" ? "an experimental entry" : "a predicted model"
    }${view.method ? ` (${view.method})` : ""}, shown in a three-dimensional viewer.`,
  ];
  const resolution = finiteNumber(view.resolution_a);
  if (resolution !== undefined) parts.push(`Resolution ${formatNumber(resolution)} \u00c5.`);
  const low = finiteNumber(view.plddt_min);
  const high = finiteNumber(view.plddt_max);
  if (low !== undefined && high !== undefined) {
    parts.push(
      `${view.confidence_metric || "pLDDT"} over the residues measured: ${formatNumber(low)} to ${formatNumber(high)}.`,
    );
  }
  const pae = finiteNumber(view.pae_a);
  if (pae !== undefined) parts.push(`Predicted aligned error ${formatNumber(pae)} \u00c5.`);
  const iptm = finiteNumber(view.iptm);
  if (iptm !== undefined) parts.push(`ipTM ${formatNumber(iptm)}.`);
  return parts.join(" ");
}

function describePoint(spec: ChartSpec, point: ChartPoint): string {
  const parts: string[] = [point.label];
  if (spec.kind === "scatter") {
    parts.push(`x ${formatNumber(point.x)}${unit(spec.x_unit)}, y ${formatNumber(point.y)}${unit(spec.y_unit)}`);
  } else if (spec.kind === "lollipop") {
    parts.push(
      `${spec.x_label || "position"} ${formatNumber(point.x)}${unit(spec.x_unit)}, ` +
        `${spec.y_label || "value"} ${formatNumber(point.value)}${unit(spec.y_unit)}`,
    );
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
