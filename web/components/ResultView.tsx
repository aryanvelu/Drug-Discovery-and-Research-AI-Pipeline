"use client";

import { useMemo } from "react";
import { claimCounts, extractResult } from "@/lib/result";
import type { ApiEnvelope } from "@/lib/types";
import { Chart } from "./Chart";
import { ClaimList, DroppedClaims, References } from "./Claims";
import { ExportBar } from "./ExportBar";
import { JsonTree } from "./JsonTree";
import { TierBadge } from "./TierBadge";
import { UsagePanel } from "./UsagePanel";

/**
 * One finished run, read the way this platform insists results be read: claims with their numbered
 * citations, the dropped claims in full, every chart with its caption and its excluded rows, the
 * evidence tier on every fact, and what the run cost.
 *
 * The ordering is deliberate. Cost and tier come first, because they frame everything below them;
 * the dropped claims sit directly under the kept ones rather than at the bottom of the page.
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

  return (
    <div className="flex flex-col gap-5">
      <section
        aria-labelledby="summary-heading"
        className="rounded border border-[color:var(--line)] bg-white p-4"
      >
        <h2 id="summary-heading" className="m-0 text-lg font-semibold">
          Result — {agent}
        </h2>
        <dl className="m-0 mt-2 grid grid-cols-1 gap-x-6 gap-y-1 text-sm sm:grid-cols-3">
          <div>
            <dt className="text-[color:var(--muted)]">Status</dt>
            <dd className="m-0 font-medium">{envelope.status}</dd>
          </div>
          <div>
            <dt className="text-[color:var(--muted)]">Run id</dt>
            <dd className="m-0 font-mono text-xs break-all">{runId || "not returned"}</dd>
          </div>
          <div>
            <dt className="text-[color:var(--muted)]">API version</dt>
            <dd className="m-0 font-medium">{envelope.api_version}</dd>
          </div>
        </dl>
        {extracted.tiers.length > 0 ? (
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <span className="text-sm text-[color:var(--muted)]">Evidence tiers in this result:</span>
            {extracted.tiers.map((tier) => (
              <TierBadge key={tier} tier={tier} showLong />
            ))}
          </div>
        ) : null}
        <p className="m-0 mt-2 text-sm">{claimCounts(extracted)}</p>
        {extracted.message ? <p className="m-0 mt-1 text-sm">{extracted.message}</p> : null}
      </section>

      <UsagePanel usage={usage} />

      <ClaimList claims={extracted.claims} references={extracted.references} />

      <DroppedClaims dropped={extracted.dropped} />

      {extracted.charts.length > 0 ? (
        <section aria-labelledby="charts-heading" className="flex flex-col gap-4">
          <h2 id="charts-heading" className="m-0 text-lg font-semibold">
            Charts ({extracted.charts.length})
          </h2>
          {extracted.charts.map((spec, index) => (
            <Chart key={`${index}-${spec.title}`} spec={spec} />
          ))}
        </section>
      ) : null}

      <References references={extracted.references} />

      <ExportBar input={exportInput} />

      <JsonTree value={envelope} label="The whole response, field by field" />
    </div>
  );
}
