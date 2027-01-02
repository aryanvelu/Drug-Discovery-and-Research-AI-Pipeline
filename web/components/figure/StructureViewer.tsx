"use client";

import { useEffect, useRef, useState } from "react";
import { structureSentence } from "@/lib/chart";
import type { StructureView } from "@/lib/types";

/**
 * A structure, shown in Mol* in three dimensions, with the source's confidence written beside it.
 *
 * Mol* comes from a CDN rather than from `package.json`: the bundle is five megabytes, it is needed
 * on one figure out of four, and importing it would put it in the first load of every page. It is
 * pinned to an exact version, because `@latest` moves to the next major release the day one ships.
 *
 * Three things this component will not do:
 *  - it never loads a URL it built. `spec.structure.url` is the structure source's own URL, which
 *    the Python side requires to be `https://`; there is no fallback that guesses one from an
 *    identifier, because a guessed AlphaFold DB URL answers 404.
 *  - it never shows a measurement without its confidence. The pLDDT range, the predicted aligned
 *    error and the ipTM are written under the viewer, in the text alternative, and in the spec's
 *    own notes, which the figure frame renders.
 *  - it never leaves the reader with nothing when the bundle does not load. A canvas is unreadable
 *    to a screen reader in any case, so the sentence and the link to the coordinate file are the
 *    figure as far as assistive technology is concerned, and they are always rendered.
 */

const MOLSTAR_VERSION = "5.14.0";
const MOLSTAR_BASE = `https://cdn.jsdelivr.net/npm/molstar@${MOLSTAR_VERSION}/build/viewer`;

/** The formats `src/bioagents/viz/data.py` passes on, and what Mol* calls each of them. */
const FORMATS: Record<string, { format: string; binary: boolean }> = {
  mmcif: { format: "mmcif", binary: false },
  cif: { format: "mmcif", binary: false },
  pdb: { format: "pdb", binary: false },
  bcif: { format: "bcif", binary: true },
};

interface MolstarViewer {
  loadStructureFromUrl(url: string, format?: string, isBinary?: boolean): Promise<void>;
  dispose(): void;
}

interface MolstarGlobal {
  Viewer: {
    create(target: HTMLElement, options?: Record<string, unknown>): Promise<MolstarViewer>;
  };
}

/** One load per page, shared by every structure figure on it. */
let bundle: Promise<MolstarGlobal> | null = null;

function loadMolstar(): Promise<MolstarGlobal> {
  if (bundle) return bundle;
  bundle = new Promise<MolstarGlobal>((resolve, reject) => {
    const existing = (window as unknown as { molstar?: MolstarGlobal }).molstar;
    if (existing) {
      resolve(existing);
      return;
    }
    if (!document.querySelector("link[data-molstar]")) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = `${MOLSTAR_BASE}/molstar.css`;
      link.dataset["molstar"] = "true";
      document.head.appendChild(link);
    }
    const script = document.createElement("script");
    script.src = `${MOLSTAR_BASE}/molstar.js`;
    script.async = true;
    script.dataset["molstar"] = "true";
    script.onload = () => {
      const loaded = (window as unknown as { molstar?: MolstarGlobal }).molstar;
      if (loaded) resolve(loaded);
      else reject(new Error("the viewer loaded but exposed nothing to drive it with"));
    };
    script.onerror = () => {
      // Clear the cache so a second figure on the page can try again rather than inheriting this.
      bundle = null;
      reject(new Error("the viewer could not be downloaded"));
    };
    document.head.appendChild(script);
  });
  return bundle;
}

type Status = "loading" | "ready" | "failed";

export function StructureViewer({ view, uid }: { view: StructureView; uid: string }) {
  const container = useRef<HTMLDivElement | null>(null);
  const [status, setStatus] = useState<Status>("loading");
  const [problem, setProblem] = useState("");

  const chosen = FORMATS[view.file_format.toLowerCase()];

  useEffect(() => {
    if (!chosen) {
      setStatus("failed");
      setProblem(`the coordinate file is ${view.file_format}, which this viewer cannot read`);
      return;
    }
    let cancelled = false;
    let viewer: MolstarViewer | null = null;

    loadMolstar()
      .then(async (molstar) => {
        const target = container.current;
        if (cancelled || !target) return;
        viewer = await molstar.Viewer.create(target, {
          layoutIsExpanded: false,
          layoutShowControls: false,
          layoutShowSequence: true,
          layoutShowLog: false,
          viewportShowExpand: true,
          viewportShowSelectionMode: false,
        });
        if (cancelled) return;
        await viewer.loadStructureFromUrl(view.url, chosen.format, chosen.binary);
        if (!cancelled) setStatus("ready");
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setStatus("failed");
        setProblem(error instanceof Error ? error.message : "the viewer did not start");
      });

    return () => {
      cancelled = true;
      viewer?.dispose();
    };
  }, [view.url, view.file_format, chosen]);

  return (
    <div className="flex flex-col gap-2">
      <div
        ref={container}
        id={`${uid}-molstar`}
        role="img"
        aria-label={structureSentence(view)}
        className="relative h-[420px] w-full overflow-hidden rounded border border-line bg-surface"
      />
      {status !== "ready" ? (
        <p className="notice notice-info m-0">
          {status === "loading" ? (
            <>Loading {view.identifier} into the structure viewer…</>
          ) : (
            <>
              <strong className="font-semibold">The structure viewer did not open</strong> ({problem}
              ). The coordinate file is{" "}
              <a className="link break-all" href={view.url} rel="noreferrer noopener">
                {view.identifier}
              </a>
              , and every distance measured on it is in the table below.
            </>
          )}
        </p>
      ) : null}
      <p className="m-0 text-[0.8125rem] leading-relaxed text-muted">{structureSentence(view)}</p>
    </div>
  );
}
