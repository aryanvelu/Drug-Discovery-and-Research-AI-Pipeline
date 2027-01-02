import { MARKER_RING } from "@/lib/chart";
import type { MarkerShape } from "@/lib/types";

/**
 * The marks a figure is drawn with: the five marker shapes, and the fill patterns that let two
 * series be told apart in greyscale, on a printout, and by a reader with colour-vision deficiency.
 *
 * They live here rather than inside `Figure.tsx` because the legend draws the same marks as the plot
 * does, from the same code. A legend swatch that was drawn separately would eventually stop
 * matching the plot, and the legend is where the shape is *named in text* — so the two must agree.
 *
 * Markers carry a 2px ring in the surface colour, painted *behind* the fill (`paintOrder="stroke"`,
 * so the fill keeps its full radius). The ring is what separates two overlapping points in a dense
 * scatter; a dark hairline instead would read as part of the data.
 */

/** SVG fill patterns, so two series differ by texture as well as hue. */
export function Hatch({ id, kind }: { id: string; kind: string }) {
  if (kind === "none") {
    return (
      <pattern id={id} width={1} height={1} patternUnits="userSpaceOnUse">
        <rect width={1} height={1} fill="transparent" />
      </pattern>
    );
  }
  // Dark enough to read on any palette slot, light enough not to become the dominant texture.
  const stroke = "rgba(15, 27, 26, 0.5)";
  return (
    <pattern id={id} width={6} height={6} patternUnits="userSpaceOnUse">
      <rect width={6} height={6} fill="transparent" />
      {kind === "diagonal" ? <path d="M0,6 L6,0" stroke={stroke} strokeWidth={1.1} /> : null}
      {kind === "vertical" ? <path d="M3,0 L3,6" stroke={stroke} strokeWidth={1.1} /> : null}
      {kind === "cross" ? <path d="M0,6 L6,0 M0,0 L6,6" stroke={stroke} strokeWidth={0.9} /> : null}
      {kind === "dots" ? <circle cx={3} cy={3} r={1.1} fill={stroke} /> : null}
    </pattern>
  );
}

export function Marker({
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
  const ring = {
    fill: colour,
    stroke: "var(--color-surface)",
    strokeWidth: MARKER_RING,
    paintOrder: "stroke" as const,
  };

  if (shape === "square") {
    const box = { x: cx - r, y: cy - r, width: r * 2, height: r * 2 };
    return (
      <>
        <rect {...box} {...ring} />
        <rect {...box} fill={`url(#${hatchId})`} />
      </>
    );
  }
  if (shape === "triangle") {
    const points = `${cx},${cy - r} ${cx + r},${cy + r} ${cx - r},${cy + r}`;
    return (
      <>
        <polygon points={points} {...ring} />
        <polygon points={points} fill={`url(#${hatchId})`} />
      </>
    );
  }
  if (shape === "diamond") {
    const points = `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`;
    return (
      <>
        <polygon points={points} {...ring} />
        <polygon points={points} fill={`url(#${hatchId})`} />
      </>
    );
  }
  if (shape === "cross") {
    // A cross has no interior, so the ring is drawn as a wider stroke underneath the arms.
    return (
      <g strokeLinecap="round" fill="none">
        <g stroke="var(--color-surface)" strokeWidth={2.5 + MARKER_RING}>
          <line x1={cx - r} y1={cy - r} x2={cx + r} y2={cy + r} />
          <line x1={cx - r} y1={cy + r} x2={cx + r} y2={cy - r} />
        </g>
        <g stroke={colour} strokeWidth={2.5}>
          <line x1={cx - r} y1={cy - r} x2={cx + r} y2={cy + r} />
          <line x1={cx - r} y1={cy + r} x2={cx + r} y2={cy - r} />
        </g>
      </g>
    );
  }
  return (
    <>
      <circle cx={cx} cy={cy} r={r} {...ring} />
      <circle cx={cx} cy={cy} r={r} fill={`url(#${hatchId})`} />
    </>
  );
}

/** The marker shape, in words. The legend prints this: colour is never the only label. */
export function markerWord(shape: MarkerShape): string {
  return `${shape} marker`;
}

/** The fill pattern, in words, for a bar series — which has a texture but no marker. */
export function hatchWord(kind: string): string {
  return kind === "none" ? "solid fill" : `${kind} hatch`;
}
