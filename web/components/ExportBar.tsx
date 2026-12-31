"use client";

import { useState } from "react";
import { usePathname } from "next/navigation";
import { EXPORT_FORMATS, fileStem, type ExportInput } from "@/lib/export";

/**
 * Getting the result out: copy or download as JSON, Markdown, BibTeX or RIS, plus a permalink to
 * the run so a colleague can open the same result.
 *
 * Downloads are built in the browser from data already on the page — no round trip, nothing sent
 * anywhere. The permalink points at a page of this site, which re-fetches the run through the same
 * server-side proxy, so sharing a link never shares a credential.
 *
 * **Which page it points at is read from the current path, not assumed.** It used to always be
 * `/runs/<id>`, which is wrong on `/examples/<id>`: that page is open to signed-out visitors and
 * renders a committed fixture, whereas `/runs/<id>` needs a session and asks the live service for a
 * run id the service has never heard of. An employer following a copied link off the one page they
 * were sent would have landed on a sign-in form. A permalink that does not open the page it was
 * copied from is not a permalink.
 */
export function ExportBar({ input }: { input: ExportInput }) {
  const [copied, setCopied] = useState<string>("");
  const pathname = usePathname();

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

  /**
   * The path this result is permanently reachable at.
   *
   * `/examples/<id>` keeps itself — it is open, it is fixture-backed, and it is the link worth
   * sending. Everywhere else falls back to `/runs/<id>`, which is the run's own permalink and the
   * right answer for a live result. The example case is matched on the literal current path rather
   * than by sniffing the run id for a `demo-` prefix: the prefix is a fixture-naming convention, and
   * a permalink should not rest on one.
   */
  const path =
    pathname === `/examples/${input.runId}`
      ? pathname
      : `/runs/${encodeURIComponent(input.runId)}`;

  const permalink =
    input.runId.length > 0 && typeof window !== "undefined"
      ? `${window.location.origin}${path}`
      : "";

  return (
    <section aria-labelledby="export-heading" className="card p-5">
      <p className="eyebrow m-0">Export</p>
      <h3 id="export-heading" className="m-0 mt-1 text-base font-semibold text-ink">
        Take this result with you
      </h3>
      <ul className="m-0 mt-4 list-none divide-y divide-[color:var(--color-line)] border-t border-line p-0">
        {EXPORT_FORMATS.map((format) => (
          <li key={format.id} className="flex flex-wrap items-center gap-x-3 gap-y-2 py-3">
            <span className="w-16 text-sm font-semibold text-ink">{format.label}</span>
            <button
              type="button"
              className="btn btn-secondary !px-3 !py-1.5 !text-[0.8125rem]"
              onClick={() => void copy(format.build(input), format.label)}
            >
              Copy
            </button>
            <button
              type="button"
              className="btn btn-secondary !px-3 !py-1.5 !text-[0.8125rem]"
              onClick={() => download(format.build(input), format.extension, format.mime)}
            >
              Download .{format.extension}
            </button>
            <span className="min-w-0 flex-1 text-xs text-muted">{format.hint}</span>
          </li>
        ))}
      </ul>

      <div className="mt-4 border-t border-line pt-4">
        <label htmlFor="permalink" className="block text-sm font-semibold text-ink">
          Permalink to this run
        </label>
        {input.runId.length === 0 ? (
          <p className="m-0 mt-2 text-sm text-muted">
            The API returned no run id for this response, so there is nothing to link to.
          </p>
        ) : (
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <input
              id="permalink"
              type="text"
              readOnly
              value={permalink || `/runs/${input.runId}`}
              className="field min-w-[18rem] flex-1 bg-page font-mono"
            />
            <button
              type="button"
              className="btn btn-secondary !px-3 !py-1.5 !text-[0.8125rem]"
              onClick={() => void copy(permalink || `/runs/${input.runId}`, "The permalink")}
            >
              Copy link
            </button>
          </div>
        )}
      </div>

      <p aria-live="polite" className="m-0 mt-2 min-h-[1.25rem] text-sm text-muted">
        {copied}
      </p>
    </section>
  );
}
