"use client";

import { useMemo } from "react";
import { extractResult } from "@/lib/result";
import type { ApiEnvelope } from "@/lib/types";
import { Answer } from "./Answer";
import { Figure } from "./Figure";
import { ClaimList, DroppedClaims, References } from "./Claims";
import { ExportBar } from "./ExportBar";
import { JsonTree } from "./JsonTree";
import { TierBadge } from "./TierBadge";
import { UsagePanel } from "./UsagePanel";

/**
 * One finished run, laid out as a short paper rather than a stack of panels.
 *
 * The order is the argument:
 *
 *   1. the **written answer**, when the pipeline composed one. It is what the question was asked
 *      for, so nothing stands in front of it.
 *   2. a **stat strip** — agent, status, run id, the evidence tiers present. Facts that frame
 *      everything underneath, on one line.
 *   3. the **figure panel**, numbered in document order: a figure belongs next to the prose it
 *      illustrates, not after every list on the page.
 *   4. **claims**, each with its numbered citations.
 *   5. **dropped claims**, open and in full, directly under the kept ones. They are a result, not
 *      an error log: a researcher has to see what the citation and quote checks threw out, and why.
 *   6. **references**, **exports**, then the raw payload in a collapsed `<details>`.
 *
 * Figure numbers are assigned here, not in `Figure`, because "Figure 1" only means anything relative
 * to the other figures on the page. Each figure gets `id="figure-N"` so the contents strip above can
 * link to it.
 *
 * Exported name and props are fixed: `AgentRunner` and `/runs/[runId]` both render this.
 */
export function ResultView({
  agent,
  envelope,
}: {
  agent: string;
  envelope: ApiEnvelope;
}) {
  const extracted = useMemo(() => extractResult(envelope.result), [envelope.result]);
  const runId = typeof envelope.run_id === "string" ? envelope.run_id : "";
  const usage = envelope.usage ?? null;

  const exportInput = {
    agent,
    runId,
    envelope,
    claims: extracted.claims,
    dropped: extracted.dropped,
    references: extracted.references,
    usage,
  };

  const sections: readonly { href: string; label: string; count: number }[] = [
    { href: "#figures", label: "Figures", count: extracted.charts.length },
    { href: "#claims", label: "Claims", count: extracted.claims.length },
    { href: "#dropped", label: "Dropped", count: extracted.dropped.length },
    { href: "#references", label: "References", count: extracted.references.length },
  ];

  return (
    <div className="flex flex-col gap-8">
      <Answer markdown={extracted.answerMarkdown} />

      <StatStrip
        agent={agent}
        status={envelope.status}
        runId={runId}
        apiVersion={envelope.api_version}
        tiers={extracted.tiers}
        kept={extracted.claims.length}
        dropped={extracted.dropped.length}
        message={extracted.message}
      />

      {/* A short contents row, so a long result is navigable without scrolling it twice. */}
      <nav aria-label="Sections of this result" className="-mt-4">
        <ul className="m-0 flex list-none flex-wrap gap-x-4 gap-y-1 p-0 text-[0.8125rem]">
          {sections.map((section) => (
            <li key={section.href}>
              <a href={section.href} className="link">
                {section.label}
              </a>
              <span className="ml-1 tabular-nums text-faint">{section.count}</span>
            </li>
          ))}
        </ul>
      </nav>

      <section aria-labelledby="figures-heading" id="figures" className="scroll-mt-24">
        <h2 id="figures-heading" className="m-0 text-base font-semibold text-ink">
          Figures{" "}
          <span className="font-normal tabular-nums text-muted">({extracted.charts.length})</span>
        </h2>
        {extracted.charts.length === 0 ? (
          <p className="card-flush m-0 mt-3 p-4 text-sm text-muted">
            This result carries no figures. Agents produce a chart spec only where there is something
            to plot; an absent figure is not a missing one.
          </p>
        ) : (
          <div className="mt-3 flex flex-col gap-6">
            {extracted.charts.map((spec, index) => (
              <Figure
                key={`${index}-${spec.title}`}
                spec={spec}
                number={index + 1}
                anchorId={`figure-${index + 1}`}
              />
            ))}
          </div>
        )}
      </section>

      <ClaimList claims={extracted.claims} references={extracted.references} />

      <DroppedClaims dropped={extracted.dropped} />

      <References references={extracted.references} />

      <UsagePanel usage={usage} />

      <ExportBar input={exportInput} />

      <JsonTree value={envelope} label="The whole response, field by field" />
    </div>
  );
}

/**
 * The five facts at the top. Cost is here as well as in the usage panel on purpose: the number a
 * reader wants at a glance is "what did this cost", and sending them to the bottom of the page for
 * it is how a cost stops being looked at. A run the API priced at nothing says so in words — never
 * `$0.00`, which would read as "free".
 */
function StatStrip({
  agent,
  status,
  runId,
  apiVersion,
  tiers,
  kept,
  dropped,
  message,
}: {
  agent: string;
  status: string;
  runId: string;
  apiVersion: string;
  tiers: readonly string[];
  kept: number;
  dropped: number;
  message: string;
}) {
  return (
    <section aria-labelledby="result-heading" className="card p-5">
      <p className="eyebrow m-0">Result</p>
      <h2 id="result-heading" className="m-0 mt-1 text-xl font-semibold text-ink">
        {agent}
      </h2>

      <dl className="m-0 mt-4 grid grid-cols-2 gap-x-6 gap-y-3 border-t border-line pt-4 sm:grid-cols-4">
        <div>
          <dt className="text-[0.6875rem] font-semibold tracking-wide text-muted uppercase">
            Status
          </dt>
          <dd className="m-0 mt-0.5 text-sm font-medium text-ink">{status}</dd>
        </div>
        <div>
          <dt className="text-[0.6875rem] font-semibold tracking-wide text-muted uppercase">
            Claims
          </dt>
          <dd className="m-0 mt-0.5 text-sm font-medium tabular-nums text-ink">
            {kept} kept · {dropped} dropped
          </dd>
        </div>
        <div className="col-span-2 min-w-0">
          <dt className="text-[0.6875rem] font-semibold tracking-wide text-muted uppercase">
            Run id
          </dt>
          <dd className="m-0 mt-0.5 font-mono text-xs break-all text-ink">
            {runId || <span className="font-sans text-muted">not returned</span>}
          </dd>
        </div>
      </dl>

      {tiers.length > 0 ? (
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-4">
          <span className="text-[0.8125rem] text-muted">Evidence tiers in this result:</span>
          {tiers.map((tier) => (
            <TierBadge key={tier} tier={tier} showLong />
          ))}
        </div>
      ) : null}

      {message ? <p className="m-0 mt-3 text-sm text-ink">{message}</p> : null}

      <p className="m-0 mt-3 text-[0.75rem] text-faint">API version {apiVersion}</p>
    </section>
  );
}
