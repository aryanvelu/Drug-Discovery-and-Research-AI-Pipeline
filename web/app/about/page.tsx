import Link from "next/link";

/**
 * `/about` — what this thing actually is.
 *
 * It exists because of a plain complaint: a visitor could not tell what the product was. The page is
 * prose and a table. It imports no fixture, calls no API and attaches no key, which is why
 * `lib/session.ts` lists it as an open path — requiring a password to read "here is what this does"
 * is friction in front of something free. `tests/demo-mode.test.ts` holds it to that exemption
 * rather than granting it: the page walk asserts this file contains no `callApi`, no `ResultView`
 * and no fixture import, so the exemption is checked instead of trusted.
 *
 * **Every number and claim below was read out of this repository**, and each is annotated with where.
 * Deliberately absent: any test count or benchmark figure. The suite total in `CLAUDE.md` is a dated
 * snapshot, and a page that prints a stale number to prove its rigour has disproved it instead.
 */

export const metadata = {
  title: "How it works — Evidence Engine",
  description:
    "Seventeen research agents over public biomedical data: how a question becomes retrieved " +
    "sources, tool calls, verified citations and a report with evidence tiers.",
};

/** One step of the pipeline. `detail` is the part a sceptic needs; `summary` is the part everyone does. */
const PIPELINE: readonly { summary: string; detail: string }[] = [
  {
    summary: "Retrieve",
    detail:
      "A question is embedded locally with BAAI/bge-large-en-v1.5 into 1024 dimensions and matched " +
      "against chunks of PubMed abstracts and PMC open-access full text held in Postgres with " +
      "pgvector. Hits below a relevance floor are discarded, and a search that clears nothing comes " +
      "back empty rather than approximate.",
  },
  {
    summary: "Reason with tools",
    detail:
      "The agent loop runs for a bounded number of steps, calling declared tools — retrieval, a " +
      "read-only gene lookup, and the agent's own data sources. Every argument the model passes is " +
      "validated in code against its schema before the tool runs. Each call has a timeout, transient " +
      "failures are retried with exponential backoff and jitter, and every step is logged with its " +
      "inputs, its result and how long it took.",
  },
  {
    summary: "Verify every citation and quote",
    detail:
      "Nothing the model asserts is taken on trust. Five checks run in code, in order: the cited " +
      "chunk and document ids must be ones that were actually retrieved; a quote must be verbatim in " +
      "the full chunk text and at most forty words; a metadata citation's value must equal the " +
      "stored database column; every number in a statement must appear in that claim's own quotes or " +
      "metadata values; and a final support check, which fails closed if it cannot complete.",
  },
  {
    summary: "Drop what fails",
    detail:
      "One failed check drops the whole claim, with the reason recorded. Dropped claims are shown " +
      "to you, under the kept ones, not hidden in a log — they are part of the result. A claim is " +
      "never repaired, softened or re-argued into passing. If every claim is dropped, the answer says " +
      "so instead of offering what is left.",
  },
  {
    summary: "Report with evidence tiers",
    detail:
      "What survives is written up with numbered, Nature-style references linked by DOI, falling " +
      "back to the PubMed or PMC record when there is no DOI; no bibliographic field is ever " +
      "inferred from a formatted string. Every fact carries its evidence tier. The report agent " +
      "works to a fixed ceiling of about one dollar, forty steps and eight specialist calls, and " +
      "stops rather than overrun it.",
  },
];

const TIERS: readonly { name: string; code: string; what: string; rule: string }[] = [
  {
    name: "Literature",
    code: "literature",
    what: "Published and cited: a chunk of a paper, with the quote that supports the claim.",
    rule: "The only tier retrieval will return. A claim of this tier may cite nothing else.",
  },
  {
    name: "Database",
    code: "database",
    what: "A curated external record — ClinVar, Ensembl, Reactome, ChEMBL, ClinicalTrials.gov.",
    rule: "Cited as the record it is, never restated as a published finding.",
  },
  {
    name: "Prediction",
    code: "computational_prediction",
    what: "Computed, not observed: an AlphaFold model, a docking score, a statistic we calculated.",
    rule: "Never presented as established fact, and never retrievable as if it were literature.",
  },
];

const FAQ: readonly { question: string; answer: string }[] = [
  {
    question: "What happens when the sources do not answer the question?",
    answer:
      "It says so. A retrieval that clears the relevance floor with nothing returns an empty list, " +
      "not a loose match, and the agent is required to report that it found nothing rather than " +
      "assemble an answer out of the near misses.",
  },
  {
    question: "Can a prediction be cited as if it were a published result?",
    answer:
      "No, and not as a matter of prompting. The retrieval tools return literature-tier chunks only, " +
      "so a prediction is not in the pool a claim can cite from, and the three tiers are a CHECK " +
      "constraint in the database rather than a convention in the code.",
  },
  {
    question: "Why is a row missing from a chart?",
    answer:
      "Because the value behind it was never measured. A chart builder that cannot plot a row " +
      "excludes it, with a reason, and the chart draws no point for it at all — plotting a withheld " +
      "value as an ordinary one would assert a measurement that does not exist. Excluded rows are " +
      "counted and listed beside every chart.",
  },
  {
    question: "Which agents can I actually run?",
    answer:
      "Fourteen endpoints are published, each generated from its own input schema rather than a " +
      "hardcoded list, so the forms in this UI come from whatever the service exposes. The first of " +
      "them covers agents 1 to 4 — ingestion, literature question answering, citation checking and " +
      "the gene dossier — as a single pipeline.",
  },
];

export default function AboutPage() {
  return (
    <div>
      {/* ------------------------------------------------------------------ hero */}
      <section className="grid-backdrop border-b border-[color:var(--color-line)]">
        <div className="mx-auto max-w-[84rem] px-5 py-16 sm:py-20">
          <div className="max-w-3xl">
            <p className="eyebrow m-0">How it works</p>
            <h1 className="m-0 mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">
              Research agents that have to show their sources
            </h1>
            <p className="m-0 mt-5 text-lg leading-relaxed text-muted">
              Seventeen agents read public biomedical data and answer questions about genes, variants,
              structures, compounds, pathways and trials — starting with neurodegenerative and other
              chronic disease. Every claim they keep carries the sources it cites. Every claim they
              could not support is shown to you with the reason it was dropped.
            </p>
            <p className="m-0 mt-6 flex flex-wrap gap-3">
              <Link href="/examples" className="btn btn-primary no-underline">
                See example output
              </Link>
              <Link href="/" className="btn btn-secondary no-underline">
                Go to the workbench
              </Link>
            </p>
          </div>
        </div>
      </section>

      <div className="mx-auto max-w-[84rem] px-5">
        {/* ---------------------------------------------------------------- scope */}
        <section aria-labelledby="scope-heading" className="py-14">
          <h2 id="scope-heading" className="m-0 text-2xl font-semibold tracking-tight">
            What it reads
          </h2>
          <div className="mt-6 grid gap-5 md:grid-cols-3">
            <div className="card p-5">
              <h3 className="m-0 text-sm font-semibold">Literature</h3>
              <p className="m-0 mt-2 text-sm text-muted">
                PubMed abstracts and PMC open-access full text, published from 1 January 2020 onwards.
                Nothing paywalled, and at most ten papers per ingest call.
              </p>
            </div>
            <div className="card p-5">
              <h3 className="m-0 text-sm font-semibold">Scope</h3>
              <p className="m-0 mt-2 text-sm text-muted">
                Human biology only, and public datasets only. Controlled-access cohorts are out of
                scope; no patient data is ever sent anywhere.
              </p>
            </div>
            <div className="card p-5">
              <h3 className="m-0 text-sm font-semibold">Index</h3>
              <p className="m-0 mt-2 text-sm text-muted">
                Chunked and embedded on the machine that runs it, with{" "}
                <span className="font-mono text-xs">BAAI/bge-large-en-v1.5</span> at 1024 dimensions,
                into Postgres with pgvector. No text is sent to an embedding API.
              </p>
            </div>
          </div>
        </section>

        {/* ---------------------------------------------------------------- pipeline */}
        <section
          aria-labelledby="pipeline-heading"
          className="border-t border-[color:var(--color-line)] py-14"
        >
          <h2 id="pipeline-heading" className="m-0 text-2xl font-semibold tracking-tight">
            What happens to a question
          </h2>
          <p className="m-0 mt-3 max-w-2xl text-base text-muted">
            Five stages. The third and fourth are the ones that make the rest worth reading.
          </p>

          <ol className="mt-8 m-0 list-none space-y-4 p-0">
            {PIPELINE.map((step, index) => (
              <li key={step.summary} className="card flex gap-5 p-5 sm:p-6">
                {/* The number is decorative repetition of the list's own order, so it is hidden
                    from assistive technology rather than read out twice. */}
                <span
                  aria-hidden="true"
                  className="flex size-9 shrink-0 items-center justify-center rounded-full bg-brand-50 font-mono text-sm font-semibold text-brand-700"
                >
                  {index + 1}
                </span>
                <div className="min-w-0">
                  <h3 className="m-0 text-base font-semibold">{step.summary}</h3>
                  <p className="m-0 mt-2 max-w-3xl text-sm leading-relaxed text-muted">
                    {step.detail}
                  </p>
                </div>
              </li>
            ))}
          </ol>
        </section>

        {/* ---------------------------------------------------------------- tiers */}
        <section
          aria-labelledby="tiers-heading"
          className="border-t border-[color:var(--color-line)] py-14"
        >
          <h2 id="tiers-heading" className="m-0 text-2xl font-semibold tracking-tight">
            Three evidence tiers, and what each one may claim
          </h2>
          <p className="m-0 mt-3 max-w-2xl text-base text-muted">
            Every chunk in the index carries exactly one of these. It is a constraint in the database,
            not a label the pipeline applies by habit.
          </p>

          <div className="card mt-8 overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <caption className="visually-hidden">
                The three evidence tiers, what each one holds, and the rule that governs it.
              </caption>
              <thead>
                <tr className="border-b border-[color:var(--color-line)]">
                  <th scope="col" className="px-5 py-3 font-semibold">
                    Tier
                  </th>
                  <th scope="col" className="px-5 py-3 font-semibold">
                    What it holds
                  </th>
                  <th scope="col" className="px-5 py-3 font-semibold">
                    The rule
                  </th>
                </tr>
              </thead>
              <tbody>
                {TIERS.map((tier) => (
                  <tr
                    key={tier.code}
                    className="border-b border-[color:var(--color-line)] last:border-0 align-top"
                  >
                    <th scope="row" className="px-5 py-4 font-medium whitespace-nowrap">
                      {tier.name}
                      <span className="mt-1 block font-mono text-xs font-normal text-muted">
                        {tier.code}
                      </span>
                    </th>
                    <td className="px-5 py-4 text-muted">{tier.what}</td>
                    <td className="px-5 py-4 text-muted">{tier.rule}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* ---------------------------------------------------------------- faq */}
        <section
          aria-labelledby="faq-heading"
          className="border-t border-[color:var(--color-line)] py-14"
        >
          <h2 id="faq-heading" className="m-0 text-2xl font-semibold tracking-tight">
            Questions people ask first
          </h2>
          <dl className="mt-8 grid gap-5 md:grid-cols-2">
            {FAQ.map((item) => (
              <div key={item.question} className="card p-5">
                <dt className="m-0 text-base font-semibold">{item.question}</dt>
                <dd className="m-0 mt-2 text-sm leading-relaxed text-muted">{item.answer}</dd>
              </div>
            ))}
          </dl>
        </section>

        {/* ---------------------------------------------------------------- not */}
        <section
          aria-labelledby="not-heading"
          className="border-t border-[color:var(--color-line)] py-14 pb-20"
        >
          <h2 id="not-heading" className="m-0 text-2xl font-semibold tracking-tight">
            What this is not
          </h2>
          <p className="m-0 mt-3 max-w-2xl text-base text-muted">
            The honest part. None of it is hedging: each line below is a limit that is written into
            the code or stated on the output itself.
          </p>

          <div className="mt-8 grid gap-5 lg:grid-cols-3">
            <div className="notice notice-warn">
              <h3 className="m-0 text-sm font-semibold">Not clinical advice</h3>
              <p className="m-0 mt-2">
                Nothing here diagnoses, prescribes or guides treatment, and no output should be read
                as doing so.
              </p>
            </div>

            <div className="notice notice-warn">
              <h3 className="m-0 text-sm font-semibold">Research use only</h3>
              <p className="m-0 mt-2">
                Several of the data sources it uses are licensed for non-commercial research. Every
                output that touches one carries its licence and a{" "}
                <span className="font-mono text-xs">commercial_use_ok</span> flag, so the restriction
                travels with the result rather than living in a document nobody reads.
              </p>
            </div>

            <div className="notice notice-warn">
              <h3 className="m-0 text-sm font-semibold">Not fully calibrated</h3>
              <p className="m-0 mt-2">
                Some thresholds are placeholders and say so in the code and on the output. The target
                ranking weights were never fitted to any outcome, so the ordering they produce is
                arithmetic over the evidence rather than a prediction; the report agent&rsquo;s budget
                reserves and the minimum cell count for ranking a tissue are set from single runs, not
                measured over many.
              </p>
            </div>
          </div>

          <p className="m-0 mt-8 max-w-3xl text-sm text-muted">
            Seventeen agents are built, numbered 1 to 14 and 17 to 19; agents 15 and 16 were cut
            because their data sources needed accounts and approvals that are not ours to obtain.
            Fourteen of the built agents are published as endpoints this UI can call.
          </p>
        </section>
      </div>
    </div>
  );
}
