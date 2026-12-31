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
    // A shape, not a bare crimson string: the measured `.notice-error` pair from globals.css
    // (#9f1239 is 7.30:1 on #fff1f2) in a `.pill`, with a glyph so the warning survives greyscale.
    return (
      <span className="pill ml-1.5 align-middle border-[#fda4af] bg-[#fff1f2] text-[#9f1239]">
        <span aria-hidden="true">!</span>
        <span>No citation on this claim</span>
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
                className="font-semibold text-brand-600 underline underline-offset-2"
              >
                [{number}]
              </a>
            ) : (
              <a
                href={`#reference-${number}`}
                title={label}
                className="font-semibold text-brand-600 underline underline-offset-2"
              >
                [{number}]
              </a>
            )}
          </sup>
        );
      })}
      {inline.length > 0 ? (
        <span className="ml-1 text-xs text-muted">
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
        <li key={index} className="mt-1 border-l-2 border-line-strong pl-2.5">
          {citation.kind === "quote" ? (
            <>
              <span className="text-muted">
                Chunk {citation.chunk_id ?? "?"}:{" "}
              </span>
              <q className="italic">{citation.quote}</q>
            </>
          ) : citation.kind === "record" ? (
            <>
              <span className="text-muted">
                Record {citation.ledger_id ?? "?"} ({citation.source_ref ?? "source not stated"}):{" "}
              </span>
              <span>{citation.claim_text}</span>
              {/* The tier the record itself carries, passed straight through. A `record` citation
                  from the pipeline always states `database` (`RecordCitation` in
                  `src/bioagents/agents/claims.py` pins it), so the badge normally does render — but
                  that default is no longer supplied here. A payload that omits the field is a
                  payload that did not state a tier, and this UI does not fill one in. */}
              <span className="ml-2 align-middle">
                <TierBadge tier={citation.evidence_tier} />
              </span>
            </>
          ) : (
            <>
              <span className="text-muted">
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

/** The tier a claim states itself, or "" when it states none. Nothing is inferred or defaulted. */
function statedTier(claim: Claim): string {
  return typeof claim.evidence_tier === "string" ? claim.evidence_tier.trim() : "";
}

/**
 * The claims that survived verification.
 *
 * **On the tier chip.** A chip appears on a row only when that claim states a tier. The API does not
 * publish a tier per claim for most agents — `VerifiedClaim` in `src/bioagents/agents/claims.py` has
 * no such field — so the previous behaviour put a dotted "? Tier not stated" chip on every row: the
 * loudest, most repeated thing on the page, saying nothing, on a page whose credibility rests on a
 * tier label meaning something. Guessing a tier is forbidden and hiding the gap is dishonest, so the
 * gap is stated once, here, in a sentence under the heading, and the rows stay quiet. Once per list
 * is the right place because it is one fact about the payload, not a property of each claim.
 *
 * There is no `fallbackTier` prop. A tier found elsewhere in the result is a tier for that other
 * thing; stamping it on each claim would assert a grade per claim that nobody recorded.
 */
export function ClaimList({
  claims,
  references,
}: {
  claims: readonly Claim[];
  references: readonly Reference[];
}) {
  const untiered = claims.filter((claim) => statedTier(claim) === "").length;

  return (
    <section aria-labelledby="claims-heading" id="claims" className="scroll-mt-24">
      <h2 id="claims-heading" className="m-0 text-base font-semibold text-ink">
        Claims <span className="font-normal tabular-nums text-muted">({claims.length})</span>
      </h2>
      {untiered > 0 ? (
        <p className="m-0 mt-1.5 max-w-prose text-[0.8125rem] leading-relaxed text-muted">
          {untiered === claims.length
            ? "This result states no evidence tier for its claims, so no row carries a tier badge. Where a tier is stated — on a stored citation, or on a figure — it is shown there."
            : `This result states no evidence tier for ${untiered} of these ${claims.length} claims; those rows carry no tier badge. The rest show the tier the result stated.`}
        </p>
      ) : null}
      {claims.length === 0 ? (
        <p className="card-flush m-0 mt-3 p-4 text-sm text-muted">
          This result carries no verified claims. That is a real answer, not a failure — the agents
          say so rather than guessing when nothing relevant was retrieved.
        </p>
      ) : (
        <ol className="m-0 mt-3 list-none space-y-2 p-0">
          {claims.map((claim, index) => {
            const tier = statedTier(claim);
            return (
              <li
                key={`${index}-${claim.statement.slice(0, 24)}`}
                className="card-flush p-4"
              >
                {/* Stacked under 640px, two columns above it. The old `flex-wrap justify-between`
                    let the badge jump below the statement at a width that depended on the sentence,
                    so the same list looked different row to row. Order is the same either way:
                    statement first, tier after it. */}
                <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between sm:gap-4">
                  <p className="m-0 min-w-0 text-[0.9375rem] leading-relaxed text-ink sm:flex-1">
                    {claim.statement}
                    <CitationMarkers claim={claim} references={references} />
                  </p>
                  {tier === "" ? null : (
                    <span className="shrink-0">
                      <TierBadge tier={tier} />
                    </span>
                  )}
                </div>
                <InlineCitations citations={Array.isArray(claim.citations) ? claim.citations : []} />
                {Array.isArray(claim.gene_ids) && claim.gene_ids.length > 0 ? (
                  <p className="m-0 mt-1 text-xs text-muted">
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
    <section aria-labelledby="dropped-heading" id="dropped" className="scroll-mt-24">
      <h2 id="dropped-heading" className="m-0 text-base font-semibold text-ink">
        Dropped claims{" "}
        <span className="font-normal tabular-nums text-muted">({dropped.length})</span>
      </h2>
      <p className="m-0 mt-1.5 max-w-prose text-[0.8125rem] leading-relaxed text-muted">
        Shown on purpose. These statements failed a citation, quote or evidence check and were
        removed from the answer. They are part of the result — not an error — and must not be cited.
      </p>
      {dropped.length === 0 ? (
        <p className="card-flush m-0 mt-3 p-4 text-sm text-muted">
          Nothing was dropped from this result.
        </p>
      ) : (
        <ol className="m-0 mt-3 list-none space-y-2 p-0">
          {dropped.map((item, index) => (
            <li
              key={`${index}-${item.claim.statement.slice(0, 24)}`}
              /* Dashed and tinted: discarded. Never styled as a failure — the measured warn pair is
                 from globals.css's .notice-warn, reused rather than reinvented. */
              className="rounded-xl border border-dashed border-[#fdba74] bg-[#fff7ed] p-4"
            >
              {/* The statement is set as a quoted, discarded block: a rule down its left edge, muted
                  text (#51625f on #fff7ed is 6.05:1), and no strike-through. A `line-through` over a
                  whole paragraph is hard to read, and no screen reader announces it, so it was the
                  one "discarded" signal that a sighted reader got and a listening one did not. The
                  visually-hidden prefix carries that fact instead, and the reason sits below. */}
              <p className="m-0 border-l-2 border-[#fdba74] pl-3 text-[0.9375rem] leading-relaxed text-muted">
                <span className="visually-hidden">Dropped claim: </span>
                {item.claim.statement}
              </p>
              <p className="m-0 mt-2 text-[0.8125rem] text-[#8a4b00]">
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
    <section aria-labelledby="references-heading" id="references" className="scroll-mt-24">
      <h2 id="references-heading" className="m-0 text-base font-semibold text-ink">
        References{" "}
        <span className="font-normal tabular-nums text-muted">({references.length})</span>
      </h2>
      <ol className="card-flush m-0 mt-3 list-none divide-y divide-[color:var(--color-line)] p-0 text-[0.8125rem]">
        {references.map((reference) => {
          const url = referenceUrl(reference);
          return (
            <li
              key={reference.number}
              id={`reference-${reference.number}`}
              className="flex gap-3 scroll-mt-24 px-4 py-2.5"
            >
              <span className="font-semibold tabular-nums text-muted">{reference.number}.</span>
              <span className="min-w-0 leading-relaxed text-ink">
                {reference.text}{" "}
                {url ? (
                  <a
                    href={url}
                    target="_blank"
                    rel="noreferrer noopener"
                    /* `break-words`, not `break-all`: a long URL breaks only where it has to,
                       instead of every line ending mid-token. */
                    className="link break-words"
                  >
                    {url}
                    <span className="visually-hidden"> (opens in a new tab)</span>
                  </a>
                ) : (
                  <span className="text-muted">(no DOI or PMID link in the record)</span>
                )}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
