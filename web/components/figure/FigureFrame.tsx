import type { ReactNode } from "react";
import type { ChartSpec } from "@/lib/types";
import { TierBadge } from "../TierBadge";

/**
 * The chrome around a plot, arranged the way a journal arranges a figure.
 *
 * Three things about the order, because it is the whole point of this component:
 *
 *  - The **number and title** sit above the plot ("Figure 1." in semibold, then the spec's title).
 *    A reader scanning a result finds the figure by its number, and a sentence in the text can say
 *    "see Figure 1" and link to it.
 *  - The **caption sits below the plot**, in smaller muted text, which is where a reader of any
 *    paper looks for it. The previous version put it above, where it read as a subtitle.
 *  - The caption is **always rendered**. It is mandatory in `src/bioagents/viz/data.py` because it
 *    names the data source and the evidence tier, and a figure without it is a figure whose
 *    provenance has been dropped on the floor.
 *
 * The frame is `<figure>`/`<figcaption>` so the association is in the markup, not only in the
 * layout. Note that the heading goes in the header block rather than in `<figcaption>`: a figure
 * takes one caption, and the caption we mean is the one underneath.
 */
export function FigureFrame({
  spec,
  anchorId,
  number,
  plot,
  aside,
  footer,
}: {
  spec: ChartSpec;
  /** The `id` a link can point at. */
  anchorId: string;
  /** 1-based, assigned by the result page in document order. */
  number: number;
  plot: ReactNode;
  /** Beside the plot on a wide screen: the legend and the excluded rows. */
  aside?: ReactNode;
  /** Under the caption: the data table and text alternative. */
  footer?: ReactNode;
}) {
  return (
    <figure id={anchorId} className="card m-0 scroll-mt-24 p-5">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
        <div className="min-w-0 flex-1">
          <h3 className="m-0 text-[0.9375rem] leading-snug font-normal text-ink">
            <span className="font-semibold">Figure {number}.</span> {spec.title}
          </h3>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <TierBadge tier={spec.evidence_tier} />
        </div>
      </div>

      <div className="flex flex-col gap-5 lg:flex-row lg:items-start">
        <div className="min-w-0 flex-1">{plot}</div>
        {aside ? <div className="w-full shrink-0 lg:w-64">{aside}</div> : null}
      </div>

      {/* Always rendered: the caption carries the data source and the evidence tier. The source is
          appended only when the caption does not already name it — the chart builders in
          `src/bioagents/viz/` usually write it into the caption themselves, and repeating it gave
          "Source: GSE5281 (DESeq2). ... Source: GSE5281 (DESeq2)." */}
      <figcaption className="mt-4 border-t border-line pt-3 text-[0.8125rem] leading-relaxed text-muted">
        {spec.caption}
        {spec.data_source && !spec.caption.includes(spec.data_source) ? (
          <> Source: {spec.data_source}.</>
        ) : null}
      </figcaption>

      {(spec.notes ?? []).length > 0 ? (
        <ul className="m-0 mt-2 list-none space-y-1 p-0 text-[0.8125rem] text-muted">
          {(spec.notes ?? []).map((note, index) => (
            <li key={`${index}-${note.slice(0, 16)}`} className="flex gap-2">
              <span aria-hidden="true" className="text-faint">
                —
              </span>
              <span>{note}</span>
            </li>
          ))}
        </ul>
      ) : null}

      {footer}
    </figure>
  );
}
