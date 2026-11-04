---
name: evidence-and-citations
description: The evidence rules every agent in this project must obey — evidence tiers, the citation guard, quote limits, and what a finding is allowed to claim. Use when writing or reviewing anything that produces a claim, a citation, a finding, or a dossier or graph entry.
---

# Evidence rules

This is the discipline the whole project exists to enforce. Every rule below was added because something got through without it.

## Every chunk has a tier

- `literature` — published and citable
- `database` — a curated external database value read as-is (a GTEx median, a GDC clinical field)
- `computational_prediction` — AlphaFold, docking, model output, **and anything we computed ourselves**

A statistic we calculate is `computational_prediction` with `payload.derived_from = "database"` and the source dataset ids. It is our output, so it is never stated as established fact and never retrieved as if it were literature.

## The citation guard is code, not instruction

- Every claim cites a chunk id, and code checks that id was actually retrieved in this run (`check_cited_ids`, `check_cited_documents`).
- Quotes are **40 words or fewer and verbatim**, checked with `verify_quote` on word boundaries, including the sign rule for numbers. A claim whose quote fails is **dropped**, not softened.
- If nothing relevant was retrieved, the agent says so. It never fills the gap.

## What a claim is allowed to assert

Two holes were found by review; both are now enforced in code and must stay enforced:

1. **Metadata-only claims are limited.** A claim citing only a document's metadata (journal, year, title) may only state that metadata. Citing a journal name does not license a claim about what the paper found. See `metadata_only_reason` in `agents/citation.py`.
2. **A literature finding must quote text that mentions its own gene.** Otherwise a finding gets filed under a gene its evidence never discusses.

## The dossier and the graph

- Append-only, enforced by Postgres triggers. Nothing is edited or deleted.
- Agents never write to the dossier directly. They emit structured findings; the curator (agent 4) validates the tier and appends.
- **Every graph edge must point at the finding that justifies it.** An edge with no finding behind it is a bug.
- Genes are identified by stable ids (HGNC, Ensembl), never by symbol alone — see the `bio-identifiers` skill for why.

## Wording

For structural and computational results the verdict is decided **in code**, never by the model, and is worded only `consistent_with`, `inconsistent_with` or `inconclusive`. Never "proves", "validates" or "confirms".
