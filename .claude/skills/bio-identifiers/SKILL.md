---
name: bio-identifiers
description: Gene, protein and residue identifier traps in this project — symbol renames, versioned Ensembl ids, isoform-dependent residue numbering. Use whenever code or an answer touches a gene symbol, an Ensembl or UniProt id, a dataset lookup, or a mutation like P301L or N370S.
---

# Identifiers are not names

Almost every silent wrong answer in this project traces back to an identifier that looked right. These are the traps, all verified live against the real APIs.

## Genes

**Resolve through HGNC first**, in this order: `fetch/symbol`, then `search/prev_symbol`, then alias. Store the HGNC id and the Ensembl id, never the symbol alone. MyGene.info is a **cross-check only**, never the primary source.

**Record each source's own symbol.** Sources lag the official name and will not tell you they have:

| Official | GTEx and GDC still say |
|---|---|
| `GBA1` | `GBA` |

Querying GTEx for `GBA1` returns nothing. That empty result means **"not found in this source"** — never "not expressed". Treat the two as different outcomes everywhere, in code and in wording.

**GTEx needs the versioned GENCODE id**, for example `ENSG00000177628.15`, not the bare `ENSG00000177628`. The version is dataset-specific; look it up with `reference/gene` rather than appending one.

## Residues, isoforms and legacy numbering

UniProt is the sequence of record. Put `sequence_version` and the release in provenance, because a renumbering between releases silently moves every position.

**`check_residue_numbering` must pass before any measurement.** On a mismatch the run **stops** and reports candidate frames (canonical, named isoforms, mature-protein offset) until the paper's own numbering statement is cited. The three known traps, all real and all in the starter set:

| Paper says | Reality |
|---|---|
| tau **P301L** | P10636 canonical is 758 aa with residue 301 = **F**. Isoform P10636-8 (441 aa, "2N4R") has 301 = P. The paper is using 2N4R numbering. |
| GBA1 **N370S** | Legacy numbering that omits the signal peptide. Canonical is **N409S**. |
| APOE **C112R** | Legacy. Canonical is **C130R**. |

A mature-protein offset (signal peptide removed) is the usual cause. `Protein.signal_peptide_end` exists for exactly this.

## Mapping a residue onto a structure

The SIFTS mapping comes from PDBe REST v2 (`/mappings/uniprot/{pdb_id}`, `/mappings/all_isoforms/{accession}`) — never from arithmetic on author numbering. After mapping, check the structure's residue actually matches UniProt at that position. Many deposited structures are engineered mutants, so a mismatch may mean the structure is the mutant, not that the mapping is wrong.

## Subjects in expression datasets

A sample is not a person. One donor often contributes several samples (regions, replicates, timepoints). Find **every** donor-hinting field, not the first one: a per-sample barcode will otherwise mask the real donor column and 16 samples from 8 donors will be treated as 16 independent people. This was a real bug; `subject_fields()` exists because of it.
