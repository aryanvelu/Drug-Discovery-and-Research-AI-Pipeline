"use client";

import { useState } from "react";
import { EXPORT_FORMATS, fileStem, type ExportInput } from "@/lib/export";

/**
 * Getting the result out: copy or download as JSON, Markdown, BibTeX or RIS, plus a permalink to
 * the run so a colleague can open the same result.
 *
 * Downloads are built in the browser from data already on the page — no round trip, nothing sent
 * anywhere. The permalink is this site's `/runs/<id>` page, which re-fetches the run through the
 * same server-side proxy, so sharing a link never shares a credential.
 */
export function ExportBar({ input }: { input: ExportInput }) {
  const [copied, setCopied] = useState<string>("");

  async function copy(text: string, what: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(`${what} copied to the clipboard.`);
    } catch {
      setCopied(`Could not reach the clipboard. Use the download button for ${what} instead.`);
    }
  }

  function download(text: string, extension: string, mime: string): void {
    const blob = new Blob([text], { type: `${mime};charset=utf-8` });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${fileStem(input)}.${extension}`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
    setCopied(`Downloaded ${fileStem(input)}.${extension}.`);
  }

  const permalink =
    input.runId.length > 0 && typeof window !== "undefined"
      ? `${window.location.origin}/runs/${encodeURIComponent(input.runId)}`
      : "";

  return (
    <section
      aria-labelledby="export-heading"
      className="rounded border border-[color:var(--line)] bg-white p-4"
    >
      <h3 id="export-heading" className="m-0 text-sm font-semibold">
        Export and share
      </h3>
      <ul className="m-0 mt-2 list-none p-0">
        {EXPORT_FORMATS.map((format) => (
          <li key={format.id} className="mb-2 flex flex-wrap items-center gap-2">
            <span className="w-20 text-sm font-medium">{format.label}</span>
            <button
              type="button"
              className="rounded border border-slate-700 bg-white px-2 py-1 text-sm hover:bg-slate-100"
              onClick={() => void copy(format.build(input), format.label)}
            >
              Copy
            </button>
            <button
              type="button"
              className="rounded border border-slate-700 bg-white px-2 py-1 text-sm hover:bg-slate-100"
              onClick={() => download(format.build(input), format.extension, format.mime)}
            >
              Download .{format.extension}
            </button>
            <span className="text-xs text-[color:var(--muted)]">{format.hint}</span>
          </li>
        ))}
      </ul>

      <div className="mt-3 border-t border-[color:var(--line)] pt-3">
        <label htmlFor="permalink" className="block text-sm font-medium">
          Permalink to this run
        </label>
        {input.runId.length === 0 ? (
          <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
            The API returned no run id for this response, so there is nothing to link to.
          </p>
        ) : (
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <input
              id="permalink"
              type="text"
              readOnly
              value={permalink || `/runs/${input.runId}`}
              className="min-w-[18rem] flex-1 rounded border border-slate-400 bg-slate-50 px-2 py-1 font-mono text-sm"
            />
            <button
              type="button"
              className="rounded border border-slate-700 bg-white px-2 py-1 text-sm hover:bg-slate-100"
              onClick={() => void copy(permalink || `/runs/${input.runId}`, "The permalink")}
            >
              Copy link
            </button>
          </div>
        )}
      </div>

      <p aria-live="polite" className="m-0 mt-2 min-h-[1.25rem] text-sm text-[color:var(--muted)]">
        {copied}
      </p>
    </section>
  );
}
