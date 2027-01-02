"use client";

import { useId, useMemo, useState } from "react";
import {
  BAR_GAP,
  MARKER_MIN_RADIUS,
  barLayout,
  barPath,
  barThickness,
  dotCategories,
  emptyMessage,
  foldPointSeries,
  formatNumber,
  lollipopLayout,
  markerRadius,
  scale,
  scatterLayout,
  seriesColour,
  seriesHatch,
  seriesMarker,
  textAlternative,
  tickLabels,
  ticks,
  type BarEnd,
  type Range,
} from "@/lib/chart";
import { finiteNumber, type ChartPoint, type ChartSpec, type MarkerShape } from "@/lib/types";
import { ExcludedPanel } from "./figure/ExcludedPanel";
import { FigureFrame } from "./figure/FigureFrame";
import { FigureLegend } from "./figure/FigureLegend";
import { FigureTable } from "./figure/FigureTable";
import { Hatch, Marker } from "./figure/marks";
import { StructureViewer } from "./figure/StructureViewer";

/**
 * One `ChartSpec`, drawn as the figure its kind calls for. No charting library: a spec this narrow
 * needs about four hundred lines of arithmetic, and a library would bring its own visual language
 * along with its own idea of what an axis looks like.
 *
 * Six of the kinds are SVG drawn here — bars, grouped bars, stacked bars, a scatter, a categorical
 * dot plot and a lollipop along a sequence coordinate. The seventh, `structure`, is not a plot at
 * all: it is a molecule, so the plot area holds a Mol* viewer (`figure/StructureViewer`) and the
 * distances measured on it are drawn underneath as bars, each carrying the confidence of the two
 * residues it was taken between.
 *
 * What this component will not do, in the spec's own words:
 *  - it never draws a point from `excluded[]`. Those rows are counted and their reasons listed
 *    beside the figure. For a volcano plot they are genes whose FDR was withheld: drawn as ordinary
 *    non-significant points they would assert a measurement that was never made.
 *  - it never omits `caption`, which names the data source and the evidence tier.
 *  - it never shows an empty axis. `empty_reason`, or a spec with no drawable point, becomes a
 *    sentence saying why there is nothing to draw.
 *  - it never carries meaning in colour alone: every series has a marker shape and a fill pattern,
 *    the shape is named in the legend, every point is keyboard-focusable with its value as its
 *    accessible name, the `<desc>` holds the whole text alternative, and a table holds the numbers.
 *  - it never renders a number the spec did not send, and never invents a unit or an axis.
 */

const WIDTH = 760;
const HEIGHT = 420;
/** Top padding leaves room for a threshold label sitting above the plot box. */
const TOP = 34;
const RIGHT = 28;

/**
 * The left gutter on the two kinds that put a text label on the y axis. 232px fits a 27-character
 * InChIKey at 11px beside the rotated axis title; the old 196px cut the first characters off one,
 * which for an identifier is worse than no label.
 */
const CATEGORY_GUTTER = 232;
/** The column the rotated axis title occupies on the left. */
const AXIS_TITLE_GUTTER = 26;

/** Recessive, solid, 1px. A dashed gridline competes with a dashed threshold line. */
const GRID = "var(--color-line)";
const FRAME = "var(--color-line-strong)";
const TICK_TEXT = "var(--color-muted)";
const AXIS_TEXT = "var(--color-ink)";

interface Hover {
  label: string;
  series: string;
  detail: string;
}

export function Figure({
  spec,
  number,
  anchorId,
}: {
  spec: ChartSpec;
  /** The figure's number in the result, 1-based, assigned by the page. */
  number: number;
  /** The `id` the figure gets, so a link elsewhere on the page can reach it. */
  anchorId: string;
}) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, "");
  const [hover, setHover] = useState<Hover | null>(null);
  const empty = emptyMessage(spec);
  const alternative = useMemo(() => textAlternative(spec), [spec]);
  const excluded = spec.excluded ?? [];

  // Folding happens for the *drawing* only; the legend, table and text alternative below are built
  // from the spec as it arrived, so no series disappears from the record.
  const folded = useMemo(() => foldPointSeries(spec.series ?? []), [spec.series]);
  // Scatter, dot and lollipop marks can all end up side by side in the colour sense, so they share
  // the four-colour cap and the folding that goes with it.
  const isPointKind =
    spec.kind === "scatter" || spec.kind === "dot" || spec.kind === "lollipop";
  const drawnSpec: ChartSpec = isPointKind ? { ...spec, series: folded.series } : spec;
  const legendSpec: ChartSpec = isPointKind ? drawnSpec : spec;

  // A structure figure is a molecule first. The viewer is rendered whether or not a distance was
  // measured on it, because the structure is the figure; "nothing is plotted" would otherwise hide
  // the one thing this figure is of.
  const viewer = spec.structure ? <StructureViewer view={spec.structure} uid={uid} /> : null;

  const drawn =
    empty.length > 0 ? (
      <p className="notice notice-info m-0">
        <strong className="font-semibold">Nothing is plotted.</strong> {empty}
      </p>
    ) : (
      <>
        <div className="overflow-x-auto">
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            width="100%"
            role="img"
            aria-labelledby={`${uid}-title ${uid}-desc`}
            className="h-auto w-full min-w-[480px]"
          >
            <title id={`${uid}-title`}>{`Figure ${number}. ${spec.title}`}</title>
            <desc id={`${uid}-desc`}>{alternative}</desc>
            <defs>
              {(drawnSpec.series ?? []).map((group, index) => (
                <Hatch
                  key={group.name + String(index)}
                  id={`${uid}-hatch-${index}`}
                  kind={seriesHatch(group, index)}
                />
              ))}
            </defs>
            <Plot spec={drawnSpec} uid={uid} onHover={setHover} />
          </svg>
        </div>

        <p
          aria-live="polite"
          className="m-0 mt-1 min-h-[1.5rem] text-[0.8125rem] text-muted"
        >
          {hover ? (
            <span className="text-ink">
              <strong className="font-semibold">{hover.label}</strong>
              {hover.series ? ` · ${hover.series}` : ""} — {hover.detail}
            </span>
          ) : (
            <span>Hover or tab through the figure to read a value.</span>
          )}
        </p>

        {folded.note.length > 0 ? (
          <p className="m-0 mt-1 text-[0.75rem] text-muted">{folded.note}</p>
        ) : null}
      </>
    );

  const plot = viewer ? (
    <div className="flex flex-col gap-4">
      {viewer}
      {drawn}
    </div>
  ) : (
    drawn
  );

  // The legend describes marks that were drawn, so it is omitted when nothing was. The excluded
  // rows are shown either way: they are the one thing an empty figure still has to account for.
  const legend = empty.length > 0 ? null : <FigureLegend spec={legendSpec} uid={uid} />;
  const excludedPanel = excluded.length > 0 ? <ExcludedPanel points={excluded} /> : null;
  const aside =
    legend || excludedPanel ? (
      <div className="flex flex-col gap-3">
        {legend}
        {excludedPanel}
      </div>
    ) : undefined;

  return (
    <FigureFrame
      spec={spec}
      anchorId={anchorId}
      number={number}
      plot={plot}
      aside={aside}
      footer={
        <details className="mt-3 border-t border-line pt-3">
          <summary className="cursor-pointer text-[0.8125rem] font-medium text-brand-700">
            The numbers behind Figure {number} ({countPoints(spec)} plotted
            {excluded.length > 0 ? `, ${excluded.length} excluded` : ""})
          </summary>
          <FigureTable spec={spec} />
          <p className="m-0 mt-3 text-[0.8125rem] leading-relaxed text-muted">{alternative}</p>
        </details>
      }
    />
  );
}

function countPoints(spec: ChartSpec): number {
  return (spec.series ?? []).reduce((total, group) => total + group.points.length, 0);
}

// ----------------------------------------------------------------------------- the plot area

function Plot({
  spec,
  uid,
  onHover,
}: {
  spec: ChartSpec;
  uid: string;
  onHover: (hover: Hover | null) => void;
}) {
  if (spec.kind === "bar" || spec.kind === "stacked_bar") {
    return <Bars spec={spec} uid={uid} onHover={onHover} horizontal={false} />;
  }
  if (spec.kind === "barh" || spec.kind === "structure") {
    return <Bars spec={spec} uid={uid} onHover={onHover} horizontal />;
  }
  if (spec.kind === "lollipop") {
    return <Lollipops spec={spec} uid={uid} onHover={onHover} />;
  }
  return <Points spec={spec} uid={uid} onHover={onHover} />;
}

function Bars({
  spec,
  uid,
  onHover,
  horizontal,
}: {
  spec: ChartSpec;
  uid: string;
  onHover: (hover: Hover | null) => void;
  horizontal: boolean;
}) {
  const layout = barLayout(spec);
  const stacked = spec.kind === "stacked_bar";
  const seriesCount = Math.max(1, (spec.series ?? []).length);
  const left = horizontal ? CATEGORY_GUTTER : 76;
  const bottom = horizontal ? 56 : 108;
  const plot = { x0: left, x1: WIDTH - RIGHT, y0: TOP, y1: HEIGHT - bottom };

  const valueRange = layout.range;
  const bandCount = Math.max(1, layout.categories.length);
  const bandSize = horizontal
    ? (plot.y1 - plot.y0) / bandCount
    : (plot.x1 - plot.x0) / bandCount;
  const { thickness, slot } = barThickness(bandSize, seriesCount, stacked);

  const valueToPx = (value: number): number =>
    horizontal
      ? scale(value, valueRange, plot.x0, plot.x1)
      : scale(value, valueRange, plot.y1, plot.y0);

  const zero = valueToPx(0);

  return (
    <g>
      <Axes
        spec={spec}
        plot={plot}
        valueRange={valueRange}
        horizontal={horizontal}
        categories={layout.categories}
        bandSize={bandSize}
      />
      {layout.categories.map((category, categoryIndex) => {
        const bandStart = (horizontal ? plot.y0 : plot.x0) + categoryIndex * bandSize;
        const slotStart = bandStart + (bandSize - slot) / 2;
        const row = layout.cells[categoryIndex] ?? [];
        // In a stack, only the outermost segment in each direction carries the rounded data end;
        // the ones underneath it butt up against their neighbour and stay square.
        const lastUp = lastIndexWhere(row, (datum) => datum.value >= 0);
        const lastDown = lastIndexWhere(row, (datum) => datum.value < 0);
        let positiveStack = 0;
        let negativeStack = 0;

        return (
          <g key={`${category}-${categoryIndex}`}>
            {row.map((datum, seriesIndex) => {
              if (!datum) return null;
              const colour = seriesColour(seriesIndex);
              const up = datum.value >= 0;
              let start = datum.value;
              let base = 0;
              if (stacked) {
                if (up) {
                  base = positiveStack;
                  start = positiveStack + datum.value;
                  positiveStack = start;
                } else {
                  base = negativeStack;
                  start = negativeStack + datum.value;
                  negativeStack = start;
                }
              }
              const outer = valueToPx(start);
              const rawInner = stacked ? valueToPx(base) : zero;
              // The 2px gap between stacked segments is taken off the segment's *baseline* side, so
              // the outer edge — the one that encodes the cumulative total — stays exactly placed.
              const atBaseline = !stacked || base === 0;
              const inner = atBaseline
                ? rawInner
                : rawInner + Math.sign(outer - rawInner) * BAR_GAP;
              const length = Math.max(1, Math.abs(outer - inner));
              const offset = stacked ? 0 : seriesIndex * thickness;
              // A real gap between adjacent bars, not a stroke pretending to be one.
              const width = Math.max(1, thickness - (stacked ? 0 : BAR_GAP));
              const roundedEnd: BarEnd = stacked
                ? (up ? seriesIndex === lastUp : seriesIndex === lastDown)
                  ? barEnd(horizontal, up)
                  : "none"
                : barEnd(horizontal, up);

              const box = horizontal
                ? { x: Math.min(outer, inner), y: slotStart + offset, width: length, height: width }
                : { x: slotStart + offset, y: Math.min(outer, inner), width, height: length };

              const detail = `${formatNumber(datum.value)}${unitSuffix(spec, horizontal)}${
                finiteNumber(datum.point.error) === undefined
                  ? ""
                  : ` ± ${formatNumber(datum.point.error)}`
              }${datum.point.note ? ` — ${datum.point.note}` : ""}`;
              const name = `${category}, ${datum.seriesName}: ${detail}`;
              const path = barPath(box.x, box.y, box.width, box.height, roundedEnd);

              return (
                <g
                  key={`${datum.seriesName}-${seriesIndex}`}
                  tabIndex={0}
                  role="group"
                  aria-label={name}
                  onMouseEnter={() =>
                    onHover({ label: category, series: datum.seriesName, detail })
                  }
                  onMouseLeave={() => onHover(null)}
                  onFocus={() => onHover({ label: category, series: datum.seriesName, detail })}
                  onBlur={() => onHover(null)}
                >
                  <title>{name}</title>
                  <path d={path} fill={colour} />
                  <path d={path} fill={`url(#${uid}-hatch-${seriesIndex})`} />
                  <ErrorBar
                    point={datum.point}
                    centre={horizontal ? box.y + box.height / 2 : box.x + box.width / 2}
                    value={datum.value}
                    valueToPx={valueToPx}
                    horizontal={horizontal}
                  />
                </g>
              );
            })}
          </g>
        );
      })}
      <Thresholds spec={spec} plot={plot} valueRange={valueRange} horizontal={horizontal} />
    </g>
  );
}

/** Which end of the bar the data is at, given the orientation and the sign of the value. */
function barEnd(horizontal: boolean, positive: boolean): BarEnd {
  if (horizontal) return positive ? "right" : "left";
  return positive ? "top" : "bottom";
}

function lastIndexWhere<T>(
  row: readonly (T | undefined)[],
  test: (value: T) => boolean,
): number {
  let found = -1;
  row.forEach((value, index) => {
    if (value !== undefined && test(value)) found = index;
  });
  return found;
}

function ErrorBar({
  point,
  centre,
  value,
  valueToPx,
  horizontal,
}: {
  point: ChartPoint;
  centre: number;
  value: number;
  valueToPx: (value: number) => number;
  horizontal: boolean;
}) {
  const error = finiteNumber(point.error);
  if (error === undefined || error === 0) return null;
  const low = valueToPx(value - error);
  const high = valueToPx(value + error);
  const cap = 4;
  if (horizontal) {
    return (
      <g stroke={AXIS_TEXT} strokeWidth={1.25} fill="none">
        <line x1={low} y1={centre} x2={high} y2={centre} />
        <line x1={low} y1={centre - cap} x2={low} y2={centre + cap} />
        <line x1={high} y1={centre - cap} x2={high} y2={centre + cap} />
      </g>
    );
  }
  return (
    <g stroke={AXIS_TEXT} strokeWidth={1.25} fill="none">
      <line x1={centre} y1={low} x2={centre} y2={high} />
      <line x1={centre - cap} y1={low} x2={centre + cap} y2={low} />
      <line x1={centre - cap} y1={high} x2={centre + cap} y2={high} />
    </g>
  );
}

function Points({
  spec,
  uid,
  onHover,
}: {
  spec: ChartSpec;
  uid: string;
  onHover: (hover: Hover | null) => void;
}) {
  const isDot = spec.kind === "dot";
  const categories = isDot ? dotCategories(spec) : [];
  const layout = scatterLayout(spec, categories);
  const left = isDot ? CATEGORY_GUTTER : 76;
  const plot = { x0: left, x1: WIDTH - RIGHT, y0: TOP, y1: HEIGHT - (isDot ? 56 : 64) };

  const xAt = (value: number) => scale(value, layout.xRange, plot.x0, plot.x1);
  // A dot plot's y is a category index, and a reader expects the first row at the top — an
  // enrichment plot with its leading term at the bottom reads backwards. A scatter's y is a
  // measured quantity, where larger must go up.
  const yAt = (value: number) =>
    isDot
      ? scale(value, layout.yRange, plot.y0, plot.y1)
      : scale(value, layout.yRange, plot.y1, plot.y0);

  return (
    <g>
      <ScatterAxes
        spec={spec}
        plot={plot}
        xRange={layout.xRange}
        yRange={layout.yRange}
        categories={isDot ? categories : undefined}
        yAt={yAt}
        xAt={xAt}
      />
      {layout.points.map((datum, index) => {
        const colour = seriesColour(datum.seriesIndex);
        const group = (spec.series ?? [])[datum.seriesIndex] ?? { name: "", points: [] };
        const marker: MarkerShape = seriesMarker(group, datum.seriesIndex);
        const radius = isDot
          ? markerRadius(datum.point.size, layout.sizeRange)
          : MARKER_MIN_RADIUS + 1;
        const bits: string[] = [];
        bits.push(`${spec.x_label || "x"} ${formatNumber(datum.x)}${unitSuffix(spec, true)}`);
        if (isDot) {
          const size = finiteNumber(datum.point.size);
          if (size !== undefined) bits.push(`${spec.size_legend || "size"} ${formatNumber(size)}`);
          const colourValue = finiteNumber(datum.point.colour_value);
          if (colourValue !== undefined) {
            bits.push(`${spec.colour_legend || "colour"} ${formatNumber(colourValue)}`);
          }
        } else {
          bits.push(
            `${spec.y_label || "y"} ${formatNumber(datum.point.y)}${spec.y_unit ? ` ${spec.y_unit}` : ""}`,
          );
        }
        if (datum.point.note) bits.push(datum.point.note);
        const detail = bits.join(", ");
        const name = `${datum.point.label}, ${datum.seriesName}: ${detail}`;

        return (
          <g
            key={`${datum.point.label}-${index}`}
            tabIndex={0}
            role="group"
            aria-label={name}
            onMouseEnter={() =>
              onHover({ label: datum.point.label, series: datum.seriesName, detail })
            }
            onMouseLeave={() => onHover(null)}
            onFocus={() => onHover({ label: datum.point.label, series: datum.seriesName, detail })}
            onBlur={() => onHover(null)}
          >
            <title>{name}</title>
            <Marker
              shape={marker}
              cx={xAt(datum.x)}
              cy={yAt(datum.y)}
              r={radius}
              colour={colour}
              hatchId={`${uid}-hatch-${datum.seriesIndex}`}
            />
          </g>
        );
      })}
      <Thresholds spec={spec} plot={plot} xAt={xAt} yAt={yAt} />
    </g>
  );
}

function Lollipops({
  spec,
  uid,
  onHover,
}: {
  spec: ChartSpec;
  uid: string;
  onHover: (hover: Hover | null) => void;
}) {
  const layout = lollipopLayout(spec);
  const plot = { x0: 76, x1: WIDTH - RIGHT, y0: TOP, y1: HEIGHT - 64 };
  const xAt = (value: number) => scale(value, layout.xRange, plot.x0, plot.x1);
  const yAt = (value: number) => scale(value, layout.valueRange, plot.y1, plot.y0);
  const baseline = yAt(0);

  return (
    <g>
      <ScatterAxes
        spec={spec}
        plot={plot}
        xRange={layout.xRange}
        yRange={layout.valueRange}
        categories={undefined}
        yAt={yAt}
        xAt={xAt}
      />
      {layout.points.map((datum, index) => {
        const colour = seriesColour(datum.seriesIndex);
        const group = (spec.series ?? [])[datum.seriesIndex] ?? { name: "", points: [] };
        const marker: MarkerShape = seriesMarker(group, datum.seriesIndex);
        const x = xAt(datum.x);
        const y = yAt(datum.value);
        const detail =
          `${spec.x_label || "position"} ${formatNumber(datum.x)}` +
          `${spec.x_unit ? ` ${spec.x_unit}` : ""}, ` +
          `${spec.y_label || "value"} ${formatNumber(datum.value)}` +
          `${spec.y_unit ? ` ${spec.y_unit}` : ""}` +
          `${datum.point.note ? ` — ${datum.point.note}` : ""}`;
        const name = `${datum.point.label}, ${datum.seriesName}: ${detail}`;

        return (
          <g
            key={`${datum.point.label}-${index}`}
            tabIndex={0}
            role="group"
            aria-label={name}
            onMouseEnter={() =>
              onHover({ label: datum.point.label, series: datum.seriesName, detail })
            }
            onMouseLeave={() => onHover(null)}
            onFocus={() => onHover({ label: datum.point.label, series: datum.seriesName, detail })}
            onBlur={() => onHover(null)}
          >
            <title>{name}</title>
            {/* The stem runs from the baseline, so its height is read against the axis. */}
            <line x1={x} y1={baseline} x2={x} y2={y} stroke={colour} strokeWidth={1.25} />
            <Marker
              shape={marker}
              cx={x}
              cy={y}
              r={MARKER_MIN_RADIUS + 1}
              colour={colour}
              hatchId={`${uid}-hatch-${datum.seriesIndex}`}
            />
          </g>
        );
      })}
      <Thresholds spec={spec} plot={plot} xAt={xAt} yAt={yAt} />
    </g>
  );
}

// ----------------------------------------------------------------------------- axes

interface Plot {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/** The plot box: a hairline frame and nothing else. No fill tint, no shadow, no rounded corners. */
function PlotFrame({ plot }: { plot: Plot }) {
  return (
    <rect
      x={plot.x0}
      y={plot.y0}
      width={plot.x1 - plot.x0}
      height={plot.y1 - plot.y0}
      fill="var(--color-surface)"
      stroke={FRAME}
      strokeWidth={1}
    />
  );
}

function Axes({
  spec,
  plot,
  valueRange,
  horizontal,
  categories,
  bandSize,
}: {
  spec: ChartSpec;
  plot: Plot;
  valueRange: Range;
  horizontal: boolean;
  categories: readonly string[];
  bandSize: number;
}) {
  const valueTicks = ticks(valueRange);
  const valueTickLabels = tickLabels(valueTicks);
  const valueLabel = horizontal ? spec.x_label : spec.y_label;
  const categoryLabel = horizontal ? spec.y_label : spec.x_label;
  const unit = horizontal ? spec.x_unit : spec.y_unit;

  return (
    <g>
      <PlotFrame plot={plot} />
      {valueTicks.map((tick, index) => {
        const position = horizontal
          ? scale(tick, valueRange, plot.x0, plot.x1)
          : scale(tick, valueRange, plot.y1, plot.y0);
        return (
          <g key={`${index}-${tick}`}>
            {horizontal ? (
              <>
                <line x1={position} y1={plot.y0} x2={position} y2={plot.y1} stroke={GRID} strokeWidth={1} />
                <text
                  x={position}
                  y={plot.y1 + 17}
                  textAnchor="middle"
                  fontSize={11}
                  fill={TICK_TEXT}
                  className="tabular-nums"
                >
                  {valueTickLabels[index]}
                </text>
              </>
            ) : (
              <>
                <line x1={plot.x0} y1={position} x2={plot.x1} y2={position} stroke={GRID} strokeWidth={1} />
                <text
                  x={plot.x0 - 9}
                  y={position + 4}
                  textAnchor="end"
                  fontSize={11}
                  fill={TICK_TEXT}
                  className="tabular-nums"
                >
                  {valueTickLabels[index]}
                </text>
              </>
            )}
          </g>
        );
      })}
      {categories.map((category, index) => {
        const centre = (horizontal ? plot.y0 : plot.x0) + bandSize * (index + 0.5);
        return horizontal ? (
          <text
            key={`${category}-${index}`}
            x={plot.x0 - 9}
            y={centre + 4}
            textAnchor="end"
            fontSize={11}
            fill={AXIS_TEXT}
          >
            {clip(category, fitChars(plot.x0 - 9 - AXIS_TITLE_GUTTER, 11))}
          </text>
        ) : (
          <text
            key={`${category}-${index}`}
            x={centre}
            y={plot.y1 + 15}
            textAnchor="end"
            fontSize={11}
            fill={AXIS_TEXT}
            transform={`rotate(-35 ${centre} ${plot.y1 + 15})`}
          >
            {/* Rotated -35°, so the room is the diagonal between the axis and the axis title. */}
            {clip(category, fitChars((HEIGHT - 20 - (plot.y1 + 15)) / Math.sin(Math.PI / 180 * 35), 11))}
          </text>
        );
      })}
      {valueLabel ? (
        <AxisTitle
          text={axisTitle(valueLabel, unit)}
          plot={plot}
          side={horizontal ? "bottom" : "left"}
        />
      ) : null}
      {categoryLabel ? (
        <AxisTitle text={categoryLabel} plot={plot} side={horizontal ? "left" : "bottom"} />
      ) : null}
    </g>
  );
}

function ScatterAxes({
  spec,
  plot,
  xRange,
  yRange,
  categories,
  yAt,
  xAt,
}: {
  spec: ChartSpec;
  plot: Plot;
  xRange: Range;
  yRange: Range;
  categories: readonly string[] | undefined;
  yAt: (value: number) => number;
  xAt: (value: number) => number;
}) {
  const xTicks = ticks(xRange);
  const xTickLabels = tickLabels(xTicks);
  const yTicks = categories ? [] : ticks(yRange);
  const yTickLabels = tickLabels(yTicks);

  return (
    <g>
      <PlotFrame plot={plot} />
      {xTicks.map((tick, index) => (
        <g key={`x-${index}-${tick}`}>
          <line x1={xAt(tick)} y1={plot.y0} x2={xAt(tick)} y2={plot.y1} stroke={GRID} strokeWidth={1} />
          <text
            x={xAt(tick)}
            y={plot.y1 + 17}
            textAnchor="middle"
            fontSize={11}
            fill={TICK_TEXT}
            className="tabular-nums"
          >
            {xTickLabels[index]}
          </text>
        </g>
      ))}
      {categories
        ? categories.map((category, index) => (
            <g key={`cat-${category}-${index}`}>
              <line x1={plot.x0} y1={yAt(index)} x2={plot.x1} y2={yAt(index)} stroke={GRID} strokeWidth={1} />
              <text x={plot.x0 - 9} y={yAt(index) + 4} textAnchor="end" fontSize={11} fill={AXIS_TEXT}>
                {clip(category, fitChars(plot.x0 - 9 - AXIS_TITLE_GUTTER, 11))}
              </text>
            </g>
          ))
        : yTicks.map((tick, index) => (
            <g key={`y-${index}-${tick}`}>
              <line x1={plot.x0} y1={yAt(tick)} x2={plot.x1} y2={yAt(tick)} stroke={GRID} strokeWidth={1} />
              <text
                x={plot.x0 - 9}
                y={yAt(tick) + 4}
                textAnchor="end"
                fontSize={11}
                fill={TICK_TEXT}
                className="tabular-nums"
              >
                {yTickLabels[index]}
              </text>
            </g>
          ))}
      {spec.x_label ? (
        <AxisTitle text={axisTitle(spec.x_label, spec.x_unit)} plot={plot} side="bottom" />
      ) : null}
      {spec.y_label ? (
        <AxisTitle text={axisTitle(spec.y_label, spec.y_unit)} plot={plot} side="left" />
      ) : null}
    </g>
  );
}

function AxisTitle({ text, plot, side }: { text: string; plot: Plot; side: "bottom" | "left" }) {
  if (side === "bottom") {
    return (
      <text
        x={(plot.x0 + plot.x1) / 2}
        y={HEIGHT - 8}
        textAnchor="middle"
        fontSize={11.5}
        fontWeight={600}
        fill={AXIS_TEXT}
      >
        {clip(text, 96)}
      </text>
    );
  }
  const y = (plot.y0 + plot.y1) / 2;
  return (
    <text
      x={15}
      y={y}
      textAnchor="middle"
      fontSize={11.5}
      fontWeight={600}
      fill={AXIS_TEXT}
      transform={`rotate(-90 15 ${y})`}
    >
      {clip(text, 54)}
    </text>
  );
}

/**
 * Reference lines: 1.5px dashed, labelled **at the end of the line** with the spec's own name for it
 * and the number. The label used to be pinned 12px below the top of the plot box, where it landed on
 * the first gridline; at the line's end it sits in the margin and collides with nothing.
 */
function Thresholds({
  spec,
  plot,
  valueRange,
  horizontal,
  xAt,
  yAt,
}: {
  spec: ChartSpec;
  plot: Plot;
  valueRange?: Range;
  horizontal?: boolean;
  xAt?: (value: number) => number;
  yAt?: (value: number) => number;
}) {
  const lines = spec.thresholds ?? [];
  if (lines.length === 0) return null;
  return (
    <g>
      {lines.map((threshold, index) => {
        const value = finiteNumber(threshold.value);
        if (value === undefined) return null;
        let position: number | undefined;
        let vertical: boolean;
        if (xAt && yAt) {
          vertical = threshold.axis === "x";
          position = vertical ? xAt(value) : yAt(value);
        } else if (valueRange) {
          // On a bar chart the value axis is x when horizontal, y otherwise.
          const onValueAxis = horizontal ? threshold.axis === "x" : threshold.axis === "y";
          if (!onValueAxis) return null;
          vertical = Boolean(horizontal);
          position = vertical
            ? scale(value, valueRange, plot.x0, plot.x1)
            : scale(value, valueRange, plot.y1, plot.y0);
        } else {
          return null;
        }
        if (position === undefined) return null;

        // The spec's own name plus the number it sits at. Neither is invented: a threshold with no
        // label is described by its axis, which is what the spec gives us.
        const name = threshold.label && threshold.label.length > 0 ? threshold.label : threshold.axis;
        const label = `${name} · ${formatNumber(value)}`;
        const stroke = { stroke: "var(--color-muted)", strokeWidth: 1.5, strokeDasharray: "5 4" };

        if (vertical) {
          // Anchor flips near an edge so the label stays inside the figure.
          const anchor =
            position < plot.x0 + 44 ? "start" : position > plot.x1 - 44 ? "end" : "middle";
          return (
            <g key={`t-${index}`}>
              <line x1={position} y1={plot.y0} x2={position} y2={plot.y1} {...stroke} />
              <text
                x={position}
                y={plot.y0 - 6}
                textAnchor={anchor}
                fontSize={10}
                fontWeight={600}
                fill={AXIS_TEXT}
              >
                {label}
              </text>
            </g>
          );
        }
        // Below the line when it is close to the top edge, above it otherwise.
        const textY = position < plot.y0 + 16 ? position + 13 : position - 5;
        return (
          <g key={`t-${index}`}>
            <line x1={plot.x0} y1={position} x2={plot.x1} y2={position} {...stroke} />
            <text
              x={plot.x1 - 2}
              y={textY}
              textAnchor="end"
              fontSize={10}
              fontWeight={600}
              fill={AXIS_TEXT}
            >
              {label}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function unitSuffix(spec: ChartSpec, horizontal: boolean): string {
  const unit = horizontal ? spec.x_unit : spec.y_unit;
  return unit && unit.length > 0 ? ` ${unit}` : "";
}

function clip(value: string, limit: number): string {
  if (limit < 2) return "…";
  return value.length <= limit ? value : `${value.slice(0, limit - 1)}…`;
}

/**
 * How many characters fit in `pixels` at `fontSize`. 0.62em per character is the measured average
 * for Inter at these sizes across mixed-case label text; it errs on the wide side, which is the
 * right way to err — a label that stops short is readable, a label that runs off the figure is not.
 */
function fitChars(pixels: number, fontSize: number): number {
  return Math.max(2, Math.floor(pixels / (fontSize * 0.62)));
}

/**
 * The axis title with its unit, unless the label already says it. `x_label` is free text from the
 * agent and often carries the unit inline ("Vina score (kcal/mol, lower is better)"), which the
 * naive join turned into "... (kcal/mol, lower is better) (kcal/mol)".
 */
function axisTitle(label: string, unit: string | undefined): string {
  const trimmed = (unit ?? "").trim();
  if (trimmed.length === 0) return label;
  if (label.toLowerCase().includes(trimmed.toLowerCase())) return label;
  return `${label} (${trimmed})`;
}
