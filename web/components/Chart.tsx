"use client";

import { useId, useMemo, useState } from "react";
import {
  barLayout,
  dotCategories,
  emptyMessage,
  formatNumber,
  markerRadius,
  scale,
  scatterLayout,
  seriesColour,
  seriesHatch,
  seriesMarker,
  textAlternative,
  ticks,
  type Range,
} from "@/lib/chart";
import { finiteNumber, type ChartPoint, type ChartSpec, type MarkerShape } from "@/lib/types";
import { TierBadge } from "./TierBadge";

/**
 * One `ChartSpec`, drawn as interactive SVG.
 *
 * What this component will not do, in the spec's own words:
 *  - it never draws a point from `excluded[]`. Those rows are counted and their reasons listed
 *    beside the chart. For a volcano plot they are genes whose FDR was withheld: drawn as ordinary
 *    non-significant points they would assert a measurement that was never made.
 *  - it never omits `caption`, which names the data source and the evidence tier.
 *  - it never shows an empty axis. `empty_reason`, or a spec with no drawable point, becomes a
 *    sentence saying why there is nothing to draw.
 *  - it never carries meaning in colour alone: every series has a marker shape and a fill pattern,
 *    the values are in a data table, and the whole chart has a text alternative.
 */

const WIDTH = 760;
const HEIGHT = 420;

interface Hover {
  label: string;
  series: string;
  detail: string;
}

export function Chart({ spec }: { spec: ChartSpec }) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, "");
  const [hover, setHover] = useState<Hover | null>(null);
  const empty = emptyMessage(spec);
  const alternative = useMemo(() => textAlternative(spec), [spec]);
  const excluded = spec.excluded ?? [];
  const series = spec.series ?? [];

  return (
    <figure className="m-0 rounded border border-[color:var(--line)] bg-white p-4">
      <figcaption className="mb-3">
        <h3 className="m-0 text-base font-semibold">{spec.title}</h3>
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <TierBadge tier={spec.evidence_tier} />
          {spec.data_source ? (
            <span className="text-xs text-[color:var(--muted)]">Source: {spec.data_source}</span>
          ) : null}
        </div>
      </figcaption>

      {empty.length > 0 ? (
        <p className="m-0 rounded border-2 border-dashed border-slate-400 bg-slate-50 p-4 text-sm">
          <strong>Nothing is plotted.</strong> {empty}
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
              <title id={`${uid}-title`}>{spec.title}</title>
              <desc id={`${uid}-desc`}>{alternative}</desc>
              <defs>
                {series.map((group, index) => (
                  <Hatch
                    key={group.name + String(index)}
                    id={`${uid}-hatch-${index}`}
                    kind={seriesHatch(group, index)}
                    colour={seriesColour(index)}
                  />
                ))}
              </defs>
              <Plot spec={spec} uid={uid} onHover={setHover} />
            </svg>
          </div>

          <p aria-live="polite" className="m-0 mt-1 min-h-[1.5rem] text-sm">
            {hover ? (
              <span>
                <strong>{hover.label}</strong>
                {hover.series ? ` · ${hover.series}` : ""} — {hover.detail}
              </span>
            ) : (
              <span className="text-[color:var(--muted)]">
                Hover or tab through the chart to read a value.
              </span>
            )}
          </p>

          <Legend spec={spec} uid={uid} />
        </>
      )}

      {excluded.length > 0 ? <ExcludedPanel points={excluded} /> : null}

      {(spec.notes ?? []).length > 0 ? (
        <ul className="m-0 mt-3 list-disc pl-5 text-sm text-[color:var(--muted)]">
          {(spec.notes ?? []).map((note, index) => (
            <li key={`${index}-${note.slice(0, 16)}`}>{note}</li>
          ))}
        </ul>
      ) : null}

      {/* Always rendered: the caption names the data source and the evidence tier. */}
      <p className="m-0 mt-3 border-t border-[color:var(--line)] pt-2 text-sm text-[color:var(--muted)]">
        {spec.caption}
      </p>

      <details className="mt-2 text-sm">
        <summary className="cursor-pointer font-medium">
          Data table and text description ({countPoints(spec)} plotted
          {excluded.length > 0 ? `, ${excluded.length} excluded` : ""})
        </summary>
        <DataTable spec={spec} />
        <p className="mt-2 text-[color:var(--muted)]">{alternative}</p>
      </details>
    </figure>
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
  if (spec.kind === "barh") {
    return <Bars spec={spec} uid={uid} onHover={onHover} horizontal />;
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
  const left = horizontal ? 190 : 72;
  const bottom = horizontal ? 56 : 108;
  const plot = { x0: left, x1: WIDTH - 24, y0: 24, y1: HEIGHT - bottom };

  const valueRange = layout.range;
  const bandCount = Math.max(1, layout.categories.length);
  const bandSize = horizontal
    ? (plot.y1 - plot.y0) / bandCount
    : (plot.x1 - plot.x0) / bandCount;
  const barSlot = bandSize * 0.72;
  const barWidth = stacked ? barSlot : barSlot / seriesCount;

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
        const slotStart = bandStart + (bandSize - barSlot) / 2;
        let positiveStack = 0;
        let negativeStack = 0;
        const row = layout.cells[categoryIndex] ?? [];
        return (
          <g key={`${category}-${categoryIndex}`}>
            {row.map((datum, seriesIndex) => {
              if (!datum) return null;
              const colour = seriesColour(seriesIndex);
              let start = datum.value;
              let end = 0;
              if (stacked) {
                if (datum.value >= 0) {
                  end = positiveStack;
                  start = positiveStack + datum.value;
                  positiveStack = start;
                } else {
                  end = negativeStack;
                  start = negativeStack + datum.value;
                  negativeStack = start;
                }
              }
              const a = valueToPx(start);
              const b = stacked ? valueToPx(end) : zero;
              const offset = stacked ? 0 : seriesIndex * barWidth;
              const detail = `${formatNumber(datum.value)}${unitSuffix(spec, horizontal)}${
                finiteNumber(datum.point.error) === undefined
                  ? ""
                  : ` ± ${formatNumber(datum.point.error)}`
              }${datum.point.note ? ` — ${datum.point.note}` : ""}`;

              const rect = horizontal
                ? {
                    x: Math.min(a, b),
                    y: slotStart + offset,
                    width: Math.max(1, Math.abs(a - b)),
                    height: Math.max(1, barWidth - 2),
                  }
                : {
                    x: slotStart + offset,
                    y: Math.min(a, b),
                    width: Math.max(1, barWidth - 2),
                    height: Math.max(1, Math.abs(a - b)),
                  };

              return (
                <g
                  key={`${datum.seriesName}-${seriesIndex}`}
                  tabIndex={0}
                  role="group"
                  aria-label={`${category}, ${datum.seriesName}: ${detail}`}
                  onMouseEnter={() =>
                    onHover({ label: category, series: datum.seriesName, detail })
                  }
                  onMouseLeave={() => onHover(null)}
                  onFocus={() => onHover({ label: category, series: datum.seriesName, detail })}
                  onBlur={() => onHover(null)}
                >
                  <title>{`${category}, ${datum.seriesName}: ${detail}`}</title>
                  <rect {...rect} fill={colour} stroke="#1f2937" strokeWidth={0.75} />
                  <rect {...rect} fill={`url(#${uid}-hatch-${seriesIndex})`} />
                  <ErrorBar
                    point={datum.point}
                    centre={
                      horizontal ? rect.y + rect.height / 2 : rect.x + rect.width / 2
                    }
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
      <g stroke="#111827" strokeWidth={1.25} fill="none">
        <line x1={low} y1={centre} x2={high} y2={centre} />
        <line x1={low} y1={centre - cap} x2={low} y2={centre + cap} />
        <line x1={high} y1={centre - cap} x2={high} y2={centre + cap} />
      </g>
    );
  }
  return (
    <g stroke="#111827" strokeWidth={1.25} fill="none">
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
  const left = isDot ? 190 : 72;
  const plot = { x0: left, x1: WIDTH - 24, y0: 24, y1: HEIGHT - (isDot ? 56 : 64) };

  const xAt = (value: number) => scale(value, layout.xRange, plot.x0, plot.x1);
  const yAt = (value: number) => scale(value, layout.yRange, plot.y1, plot.y0);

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
        const marker = seriesMarker((spec.series ?? [])[datum.seriesIndex] ?? { name: "", points: [] }, datum.seriesIndex);
        const radius = isDot ? markerRadius(datum.point.size, layout.sizeRange) : 4.5;
        const bits: string[] = [];
        if (isDot) {
          bits.push(`${spec.x_label || "x"} ${formatNumber(datum.x)}${unitSuffix(spec, true)}`);
          const size = finiteNumber(datum.point.size);
          if (size !== undefined) bits.push(`${spec.size_legend || "size"} ${formatNumber(size)}`);
          const colourValue = finiteNumber(datum.point.colour_value);
          if (colourValue !== undefined) {
            bits.push(`${spec.colour_legend || "colour"} ${formatNumber(colourValue)}`);
          }
        } else {
          bits.push(`${spec.x_label || "x"} ${formatNumber(datum.x)}${unitSuffix(spec, true)}`);
          bits.push(`${spec.y_label || "y"} ${formatNumber(datum.point.y)}${spec.y_unit ? ` ${spec.y_unit}` : ""}`);
        }
        if (datum.point.note) bits.push(datum.point.note);
        const detail = bits.join(", ");
        return (
          <g
            key={`${datum.point.label}-${index}`}
            tabIndex={0}
            role="group"
            aria-label={`${datum.point.label}, ${datum.seriesName}: ${detail}`}
            onMouseEnter={() => onHover({ label: datum.point.label, series: datum.seriesName, detail })}
            onMouseLeave={() => onHover(null)}
            onFocus={() => onHover({ label: datum.point.label, series: datum.seriesName, detail })}
            onBlur={() => onHover(null)}
          >
            <title>{`${datum.point.label}, ${datum.seriesName}: ${detail}`}</title>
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

function Marker({
  shape,
  cx,
  cy,
  r,
  colour,
  hatchId,
}: {
  shape: MarkerShape;
  cx: number;
  cy: number;
  r: number;
  colour: string;
  hatchId: string;
}) {
  const common = { fill: colour, stroke: "#1f2937", strokeWidth: 0.75 };
  if (shape === "square") {
    return (
      <>
        <rect x={cx - r} y={cy - r} width={r * 2} height={r * 2} {...common} />
        <rect x={cx - r} y={cy - r} width={r * 2} height={r * 2} fill={`url(#${hatchId})`} />
      </>
    );
  }
  if (shape === "triangle") {
    const points = `${cx},${cy - r} ${cx + r},${cy + r} ${cx - r},${cy + r}`;
    return (
      <>
        <polygon points={points} {...common} />
        <polygon points={points} fill={`url(#${hatchId})`} />
      </>
    );
  }
  if (shape === "diamond") {
    const points = `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`;
    return (
      <>
        <polygon points={points} {...common} />
        <polygon points={points} fill={`url(#${hatchId})`} />
      </>
    );
  }
  if (shape === "cross") {
    return (
      <g stroke={colour} strokeWidth={2.25} strokeLinecap="round">
        <line x1={cx - r} y1={cy - r} x2={cx + r} y2={cy + r} />
        <line x1={cx - r} y1={cy + r} x2={cx + r} y2={cy - r} />
      </g>
    );
  }
  return (
    <>
      <circle cx={cx} cy={cy} r={r} {...common} />
      <circle cx={cx} cy={cy} r={r} fill={`url(#${hatchId})`} />
    </>
  );
}

// ----------------------------------------------------------------------------- axes

interface Plot {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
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
  const valueLabel = horizontal ? spec.x_label : spec.y_label;
  const categoryLabel = horizontal ? spec.y_label : spec.x_label;
  const unit = horizontal ? spec.x_unit : spec.y_unit;

  return (
    <g>
      <rect
        x={plot.x0}
        y={plot.y0}
        width={plot.x1 - plot.x0}
        height={plot.y1 - plot.y0}
        fill="#fcfcfd"
        stroke="#e5e7eb"
      />
      {valueTicks.map((tick, index) => {
        const position = horizontal
          ? scale(tick, valueRange, plot.x0, plot.x1)
          : scale(tick, valueRange, plot.y1, plot.y0);
        return (
          <g key={`${index}-${tick}`}>
            {horizontal ? (
              <>
                <line x1={position} y1={plot.y0} x2={position} y2={plot.y1} stroke="#e5e7eb" />
                <text x={position} y={plot.y1 + 16} textAnchor="middle" fontSize={11} fill="#4b5563">
                  {formatNumber(tick)}
                </text>
              </>
            ) : (
              <>
                <line x1={plot.x0} y1={position} x2={plot.x1} y2={position} stroke="#e5e7eb" />
                <text x={plot.x0 - 8} y={position + 4} textAnchor="end" fontSize={11} fill="#4b5563">
                  {formatNumber(tick)}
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
            x={plot.x0 - 8}
            y={centre + 4}
            textAnchor="end"
            fontSize={11}
            fill="#111827"
          >
            {clip(category, 28)}
          </text>
        ) : (
          <text
            key={`${category}-${index}`}
            x={centre}
            y={plot.y1 + 14}
            textAnchor="end"
            fontSize={11}
            fill="#111827"
            transform={`rotate(-35 ${centre} ${plot.y1 + 14})`}
          >
            {clip(category, 24)}
          </text>
        );
      })}
      {valueLabel ? (
        <AxisTitle
          text={`${valueLabel}${unit ? ` (${unit})` : ""}`}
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
  return (
    <g>
      <rect
        x={plot.x0}
        y={plot.y0}
        width={plot.x1 - plot.x0}
        height={plot.y1 - plot.y0}
        fill="#fcfcfd"
        stroke="#e5e7eb"
      />
      {ticks(xRange).map((tick, index) => (
        <g key={`x-${index}-${tick}`}>
          <line x1={xAt(tick)} y1={plot.y0} x2={xAt(tick)} y2={plot.y1} stroke="#e5e7eb" />
          <text x={xAt(tick)} y={plot.y1 + 16} textAnchor="middle" fontSize={11} fill="#4b5563">
            {formatNumber(tick)}
          </text>
        </g>
      ))}
      {categories
        ? categories.map((category, index) => (
            <g key={`cat-${category}-${index}`}>
              <line x1={plot.x0} y1={yAt(index)} x2={plot.x1} y2={yAt(index)} stroke="#f1f5f9" />
              <text x={plot.x0 - 8} y={yAt(index) + 4} textAnchor="end" fontSize={11} fill="#111827">
                {clip(category, 28)}
              </text>
            </g>
          ))
        : ticks(yRange).map((tick, index) => (
            <g key={`y-${index}-${tick}`}>
              <line x1={plot.x0} y1={yAt(tick)} x2={plot.x1} y2={yAt(tick)} stroke="#e5e7eb" />
              <text x={plot.x0 - 8} y={yAt(tick) + 4} textAnchor="end" fontSize={11} fill="#4b5563">
                {formatNumber(tick)}
              </text>
            </g>
          ))}
      {spec.x_label ? (
        <AxisTitle
          text={`${spec.x_label}${spec.x_unit ? ` (${spec.x_unit})` : ""}`}
          plot={plot}
          side="bottom"
        />
      ) : null}
      {spec.y_label ? (
        <AxisTitle
          text={`${spec.y_label}${spec.y_unit ? ` (${spec.y_unit})` : ""}`}
          plot={plot}
          side="left"
        />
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
        fontSize={12}
        fontWeight={600}
        fill="#111827"
      >
        {text}
      </text>
    );
  }
  const y = (plot.y0 + plot.y1) / 2;
  return (
    <text
      x={14}
      y={y}
      textAnchor="middle"
      fontSize={12}
      fontWeight={600}
      fill="#111827"
      transform={`rotate(-90 14 ${y})`}
    >
      {text}
    </text>
  );
}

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
        const label = threshold.label || `${threshold.axis} = ${formatNumber(value)}`;
        return vertical ? (
          <g key={`t-${index}`}>
            <line
              x1={position}
              y1={plot.y0}
              x2={position}
              y2={plot.y1}
              stroke="#111827"
              strokeWidth={1.25}
              strokeDasharray="6 4"
            />
            <text x={position + 4} y={plot.y0 + 12} fontSize={10} fill="#111827">
              {label}
            </text>
          </g>
        ) : (
          <g key={`t-${index}`}>
            <line
              x1={plot.x0}
              y1={position}
              x2={plot.x1}
              y2={position}
              stroke="#111827"
              strokeWidth={1.25}
              strokeDasharray="6 4"
            />
            <text x={plot.x1 - 4} y={position - 4} textAnchor="end" fontSize={10} fill="#111827">
              {label}
            </text>
          </g>
        );
      })}
    </g>
  );
}

/** SVG fill patterns, so two series differ by texture as well as hue. */
function Hatch({ id, kind, colour }: { id: string; kind: string; colour: string }) {
  if (kind === "none") {
    return (
      <pattern id={id} width={1} height={1} patternUnits="userSpaceOnUse">
        <rect width={1} height={1} fill="transparent" />
      </pattern>
    );
  }
  const stroke = "rgba(17, 24, 39, 0.55)";
  return (
    <pattern id={id} width={6} height={6} patternUnits="userSpaceOnUse">
      <rect width={6} height={6} fill="transparent" />
      {kind === "diagonal" ? <path d="M0,6 L6,0" stroke={stroke} strokeWidth={1.1} /> : null}
      {kind === "vertical" ? <path d="M3,0 L3,6" stroke={stroke} strokeWidth={1.1} /> : null}
      {kind === "cross" ? (
        <path d="M0,6 L6,0 M0,0 L6,6" stroke={stroke} strokeWidth={0.9} />
      ) : null}
      {kind === "dots" ? <circle cx={3} cy={3} r={1.1} fill={stroke} /> : null}
      {kind === "none" ? <rect width={6} height={6} fill={colour} opacity={0} /> : null}
    </pattern>
  );
}

function Legend({ spec, uid }: { spec: ChartSpec; uid: string }) {
  const series = spec.series ?? [];
  if (series.length === 0) return null;
  const channels: string[] = [];
  if (spec.size_legend) channels.push(`Marker size: ${spec.size_legend}.`);
  if (spec.colour_legend) channels.push(`Colour value: ${spec.colour_legend}.`);

  return (
    <div className="mt-2">
      <ul className="m-0 flex list-none flex-wrap gap-x-4 gap-y-1 p-0 text-sm">
        {series.map((group, index) => (
          <li key={`${group.name}-${index}`} className="flex items-center gap-2">
            <svg width={18} height={18} aria-hidden="true" className="shrink-0">
              <defs>
                <Hatch
                  id={`${uid}-legend-${index}`}
                  kind={seriesHatch(group, index)}
                  colour={seriesColour(index)}
                />
              </defs>
              <Marker
                shape={seriesMarker(group, index)}
                cx={9}
                cy={9}
                r={6}
                colour={seriesColour(index)}
                hatchId={`${uid}-legend-${index}`}
              />
            </svg>
            <span>
              {group.name}{" "}
              <span className="text-[color:var(--muted)]">
                ({seriesMarker(group, index)}, {group.points.length})
              </span>
            </span>
          </li>
        ))}
      </ul>
      {channels.length > 0 ? (
        <p className="m-0 mt-1 text-xs text-[color:var(--muted)]">{channels.join(" ")}</p>
      ) : null}
    </div>
  );
}

/**
 * The excluded rows: counted, grouped by reason, and never drawn. This panel is the whole point of
 * `excluded[]` existing in the spec rather than the points being deleted upstream.
 */
function ExcludedPanel({ points }: { points: readonly ChartPoint[] }) {
  const grouped = new Map<string, string[]>();
  for (const point of points) {
    const reason = point.reason && point.reason.trim().length > 0 ? point.reason : "no reason given";
    const existing = grouped.get(reason);
    if (existing) existing.push(point.label);
    else grouped.set(reason, [point.label]);
  }

  return (
    <div className="mt-3 rounded border-2 border-dashed border-slate-500 bg-slate-50 p-3 text-sm">
      <h4 className="m-0 text-sm font-semibold">
        {points.length} row{points.length === 1 ? "" : "s"} excluded from this chart, not plotted
      </h4>
      <p className="m-0 mt-1 text-[color:var(--muted)]">
        These exist in the data. They are left out because the number they would need was not
        measured or was withheld — plotting them would assert a measurement that was never made.
      </p>
      <ul className="m-0 mt-2 list-disc pl-5">
        {[...grouped.entries()].map(([reason, labels]) => (
          <li key={reason}>
            <strong>{labels.length}</strong> — {reason}
            <span className="text-[color:var(--muted)]">
              {" "}
              ({labels.slice(0, 8).join(", ")}
              {labels.length > 8 ? `, and ${labels.length - 8} more` : ""})
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** The same numbers as a table, which is the chart's text alternative for a screen reader. */
function DataTable({ spec }: { spec: ChartSpec }) {
  const series = spec.series ?? [];
  const isPointKind = spec.kind === "scatter" || spec.kind === "dot";
  const excluded = spec.excluded ?? [];

  return (
    <div className="mt-2 overflow-x-auto">
      <table className="w-full border-collapse text-left text-sm">
        <caption className="sr-only text-left">
          {spec.title} — every plotted value. {excluded.length} excluded row(s) are listed in the
          second table and are not plotted.
        </caption>
        <thead>
          <tr className="border-b border-slate-400">
            <th scope="col" className="py-1 pr-3 font-semibold">
              Series
            </th>
            <th scope="col" className="py-1 pr-3 font-semibold">
              Label
            </th>
            {isPointKind ? (
              <>
                <th scope="col" className="py-1 pr-3 font-semibold">
                  {spec.x_label || "x"}
                </th>
                <th scope="col" className="py-1 pr-3 font-semibold">
                  {spec.kind === "dot" ? spec.size_legend || "size" : spec.y_label || "y"}
                </th>
              </>
            ) : (
              <>
                <th scope="col" className="py-1 pr-3 font-semibold">
                  Value
                </th>
                <th scope="col" className="py-1 pr-3 font-semibold">
                  Error
                </th>
              </>
            )}
            <th scope="col" className="py-1 font-semibold">
              Note
            </th>
          </tr>
        </thead>
        <tbody>
          {series.flatMap((group, seriesIndex) =>
            group.points.map((point, pointIndex) => (
              <tr key={`${seriesIndex}-${pointIndex}-${point.label}`} className="border-b border-slate-200">
                <td className="py-1 pr-3">{group.name}</td>
                <td className="py-1 pr-3">{point.label}</td>
                {isPointKind ? (
                  <>
                    <td className="py-1 pr-3 tabular-nums">{formatNumber(point.x)}</td>
                    <td className="py-1 pr-3 tabular-nums">
                      {formatNumber(spec.kind === "dot" ? point.size : point.y)}
                    </td>
                  </>
                ) : (
                  <>
                    <td className="py-1 pr-3 tabular-nums">{formatNumber(point.value)}</td>
                    <td className="py-1 pr-3 tabular-nums">
                      {finiteNumber(point.error) === undefined ? "—" : formatNumber(point.error)}
                    </td>
                  </>
                )}
                <td className="py-1">{point.note || "—"}</td>
              </tr>
            )),
          )}
        </tbody>
      </table>

      {excluded.length > 0 ? (
        <table className="mt-3 w-full border-collapse text-left text-sm">
          <caption className="text-left font-semibold">
            Excluded rows — present in the data, deliberately not plotted
          </caption>
          <thead>
            <tr className="border-b border-slate-400">
              <th scope="col" className="py-1 pr-3 font-semibold">
                Label
              </th>
              <th scope="col" className="py-1 font-semibold">
                Reason it is not plotted
              </th>
            </tr>
          </thead>
          <tbody>
            {excluded.map((point, index) => (
              <tr key={`${index}-${point.label}`} className="border-b border-slate-200">
                <td className="py-1 pr-3">{point.label}</td>
                <td className="py-1">{point.reason || "no reason given"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </div>
  );
}

function unitSuffix(spec: ChartSpec, horizontal: boolean): string {
  const unit = horizontal ? spec.x_unit : spec.y_unit;
  return unit && unit.length > 0 ? ` ${unit}` : "";
}

function clip(value: string, limit: number): string {
  return value.length <= limit ? value : `${value.slice(0, limit - 1)}…`;
}
