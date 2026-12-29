import { referenceFor, referenceUrl } from "@/lib/result";
import type { Citation, Claim, DroppedClaim, Reference } from "@/lib/types";
import { TierBadge } from "./TierBadge";

/**
 * Claims, their citations, and the claims that were thrown away.
 *
 * The dropped list is rendered open, in full, beside the kept claims. The pipeline prints these and
 * they are a feature: a researcher needs to see what the citation and quote checks discarded and
 * why. They are styled as *discarded*, never as an error, and never as something to cite.
 */

function CitationMarkers({
  claim,
  references,
}: {
  claim: Claim;
  references: readonly Reference[];
}) {
  const numbers = Array.isArray(claim.ref_numbers) ? [...claim.ref_numbers].sort((a, b) => a - b) : [];
  const inline: readonly Citation[] = Array.isArray(claim.citations) ? claim.citations : [];

  if (numbers.length === 0 && inline.length === 0) {
    return (
      <span className="ml-1 text-xs font-semibold text-rose-900">
        [no citation on this claim]
      </span>
    );
  }

  return (
    <>
      {numbers.map((number) => {
        const reference = referenceFor(references, number);
        const url = reference ? referenceUrl(reference) : undefined;
        const label = reference ? `Reference ${number}: ${reference.text}` : `Reference ${number}`;
        return (
          <sup key={number} className="ml-0.5">
            {url ? (
              <a
                href={url}
                target="_blank"
                rel="noreferrer noopener"
                title={label}
                aria-label={`${label} (opens in a new tab)`}
                className="font-semibold text-blue-800 underline"
              >
                [{number}]
              </a>
            ) : (
              <a href={`#reference-${number}`} title={label} className="font-semibold text-blue-800 underline">
                [{number}]
              </a>
            )}
          </sup>
        );
      })}
      {inline.length > 0 ? (
        <span className="ml-1 text-xs text-[color:var(--muted)]">
          ({inline.length} stored citation{inline.length === 1 ? "" : "s"})
        </span>
      ) : null}
    </>
  );
}

function InlineCitations({ citations }: { citations: readonly Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <ul className="m-0 mt-1 list-none p-0 text-sm">
      {citations.map((citation, index) => (
        <li key={index} className="mt-1 border-l-2 border-slate-300 pl-2">
          {citation.kind === "quote" ? (
            <>
              <span className="text-[color:var(--muted)]">
                Chunk {citation.chunk_id ?? "?"}:{" "}
              </span>
              <q className="italic">{citation.quote}</q>
            </>
          ) : citation.kind === "record" ? (
            <>
              <span className="text-[color:var(--muted)]">
                Record {citation.ledger_id ?? "?"} ({citation.source_ref ?? "source not stated"}):{" "}
              </span>
              <span>{citation.claim_text}</span>
              <span className="ml-2 align-middle">
                <TierBadge tier={citation.evidence_tier ?? "database"} />
              </span>
            </>
          ) : (
            <>
              <span className="text-[color:var(--muted)]">
                Document {citation.document_id ?? "?"} — {citation.field ?? "field"}:{" "}
              </span>
              <span>{citation.value}</span>
            </>
          )}
        </li>
      ))}
    </ul>
  );
}

export function ClaimList({
  claims,
  references,
  fallbackTier,
}: {
  claims: readonly Claim[];
  references: readonly Reference[];
  fallbackTier?: string | null;
}) {
  return (
    <section aria-labelledby="claims-heading">
      <h2 id="claims-heading" className="m-0 text-lg font-semibold">
        Claims ({claims.length})
      </h2>
      {claims.length === 0 ? (
        <p className="m-0 mt-2 rounded border border-[color:var(--line)] bg-white p-3 text-sm">
          This result carries no verified claims. That is a real answer, not a failure — the agents
          say so rather than guessing when nothing relevant was retrieved.
        </p>
      ) : (
        <ol className="m-0 mt-2 list-none p-0">
          {claims.map((claim, index) => {
            const tier = claim.evidence_tier ?? fallbackTier ?? "";
            return (
              <li
                key={`${index}-${claim.statement.slice(0, 24)}`}
                className="mb-2 rounded border border-[color:var(--line)] bg-white p-3"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <p className="m-0 flex-1 text-[0.95rem]">
                    {claim.statement}
                    <CitationMarkers claim={claim} references={references} />
                  </p>
                  <TierBadge tier={tier} />
                </div>
                <InlineCitations citations={Array.isArray(claim.citations) ? claim.citations : []} />
                {Array.isArray(claim.gene_ids) && claim.gene_ids.length > 0 ? (
                  <p className="m-0 mt-1 text-xs text-[color:var(--muted)]">
                    Genes on the cited chunks: {claim.gene_ids.join(", ")}
                  </p>
                ) : null}
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}

export function DroppedClaims({ dropped }: { dropped: readonly DroppedClaim[] }) {
  return (
    <section aria-labelledby="dropped-heading">
      <h2 id="dropped-heading" className="m-0 text-lg font-semibold">
        Dropped claims ({dropped.length})
      </h2>
      <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
        Shown on purpose. These statements failed a citation, quote or evidence check and were
        removed from the answer. They are part of the result — not an error — and must not be cited.
      </p>
      {dropped.length === 0 ? (
        <p className="m-0 mt-2 rounded border border-[color:var(--line)] bg-white p-3 text-sm">
          Nothing was dropped from this result.
        </p>
      ) : (
        <ol className="m-0 mt-2 list-none p-0">
          {dropped.map((item, index) => (
            <li
              key={`${index}-${item.claim.statement.slice(0, 24)}`}
              className="mb-2 rounded border-2 border-dashed border-amber-700 bg-amber-50 p-3"
            >
              <p className="m-0 text-[0.95rem] text-slate-700 line-through decoration-amber-800">
                {item.claim.statement}
              </p>
              <p className="m-0 mt-1 text-sm">
                <span className="font-semibold">Dropped because: </span>
                {item.reason}
              </p>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

export function References({ references }: { references: readonly Reference[] }) {
  if (references.length === 0) return null;
  return (
    <section aria-labelledby="references-heading">
      <h2 id="references-heading" className="m-0 text-lg font-semibold">
        References ({references.length})
      </h2>
      <ol className="m-0 mt-2 list-none p-0 text-sm">
        {references.map((reference) => {
          const url = referenceUrl(reference);
          return (
            <li
              key={reference.number}
              id={`reference-${reference.number}`}
              className="mb-1 flex gap-2 scroll-mt-20"
            >
              <span className="font-semibold tabular-nums">{reference.number}.</span>
              <span>
                {reference.text}{" "}
                {url ? (
                  <a
                    href={url}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="break-all text-blue-800 underline"
                  >
                    {url}
                    <span className="visually-hidden"> (opens in a new tab)</span>
                  </a>
                ) : (
                  <span className="text-[color:var(--muted)]">(no DOI or PMID link in the record)</span>
                )}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
