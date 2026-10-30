# Research 01: Agent 6 (Structure & claim validation) and Agent 7 (Variant interpretation)

Researched 2026-10-29. Method: live API calls with curl and live documentation pages. `[V]` = confirmed on a live page or live call in this session (URL beside it). `[U]` = not confirmed, treat as unknown. Anything not marked comes from general knowledge and is listed in the final table as unverified. Nothing here is built; every tool below is a proposal for `docs/CONTRACT.md`.

---------------------------------------------------------------------
# PART A. AGENT 6: STRUCTURE & CLAIM VALIDATION
---------------------------------------------------------------------

## A1. Purpose in this project
Takes a structural claim from a paper (example: "mutation X moves residue A within N angstroms of residue B in complex C"), finds the best structure (experimental PDB, then AlphaFold DB, then a cloud-GPU prediction only for complexes with no structure), proves the residue numbering is right, measures the geometry, and reports "consistent with" / "inconsistent with" / "inconclusive" with confidence numbers. Output tier is always `computational_prediction` (see CLAUDE.md); the experimental structure's identity and resolution are `database`. The verdict is produced by code rules, not by the LLM.

## A2. Recommended sources and tools

### A2.1 Structure sources and numbering
| Name | What it gives us | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| RCSB PDB Data API (REST+GraphQL), Search API, file download | Entry metadata, polymer entities, experimental method, resolution, mmCIF/PDB files, UniProt cross-refs | `data.rcsb.org`, `search.rcsb.org`, `files.rcsb.org`; overview https://www.rcsb.org/docs/programmatic-access/web-apis-overview [V]. Live check: Data API `/rest/v1/core/entry/1TUP` and Search API POST `/rcsbsearch/v2/query` (UniProt P10636 returned 312 entries) [V] | PDB archive CC0; API data same licence unless from an integrated external resource https://www.rcsb.org/pages/policies [V] | "Handful of requests per second"; HTTP 429 then exponential backoff; static files not limited https://www.rcsb.org/docs/programmatic-access/web-apis-overview [V] | Yes. 12-character IDs (`pdb_00001tup`) work on the Data API [V]; 4-char IDs are now reaching `10xx` (e.g. `10IJ`) [V]. Citation page says 12-char IDs become the DOI form for entries deposited from 2027-07-21 [V] | `httpx` + retry; Search for "entries with UniProt X", Data API for details, download mmCIF |
| PDBe REST API v2 (SIFTS mappings, PISA interfaces, mutated residues) | SIFTS PDB-to-UniProt residue mapping (author number vs PDB sequence index vs UniProt position), `mutated_AA_or_NA`, `interface_residues` (PISA), `residue_listing` (observed vs unobserved), isoform-aware mappings | Base `https://www.ebi.ac.uk/pdbe/api/v2` (doc v2.10.14, 200 endpoints) https://www.ebi.ac.uk/pdbe/api/v2/doc/ [V]. Live: `/mappings/uniprot/1tup` returned `unp_start`, `author_residue_number`, `residue_number`, `identity`, `coverage` [V]. Also `/mappings/all_isoforms/{accession}`, `/mappings/uniprot_segments/{pdb_id}` [V] | EMBL-EBI terms of use (page text not retrieved) [U] | Not stated on the doc page [U] | Yes (v2 live; old `/pdbe/api/` path still returned HTTP 200 on 2026-10-29 [V]); use v2 only | Primary tool for numbering. Cross-check with UniProt sequence, never trust alone |
| AlphaFold DB (AFDB) API + files | Predicted monomer models (and since 2026 predicted complexes), pLDDT, PAE JSON, AlphaMissense per-residue CSV, MSA | API https://alphafold.ebi.ac.uk/api/openapi.json [V]: `/api/prediction/{uniprot_or_model_id}` (`include_complexes`), `/api/complex/{id}`, `/api/uniprot/summary/{id}.json`, `/api/sequence/summary`, `/api/annotations/{id}.json?type=MUTAGEN` [V]. Live response gives `cifUrl`, `pdbUrl`, `paeDocUrl`, `plddtDocUrl`, `amAnnotationsUrl`, model version `v6` (created 2025-08) [V] | CC-BY-4.0, academic and commercial, attribution https://alphafold.ebi.ac.uk/download [V] (via search snippet) | Not documented [U] | Yes. 261,552,403 models [V https://alphafold.ebi.ac.uk/faq snippet]. Complexes added 2026-03 (1.8M, mostly homodimers; ~80k heterodimers by 2026-05) https://www.embl.org/news/science-technology/first-complexes-alphafold-database/ [V snippet] | Always take file URLs from the API response; **constructing URLs fails**: `...model_v4.pdb` returned 404 [V]. **The file host returns HTTP 403 to the default curl User-Agent and 200 with a descriptive User-Agent** [V]; set a UA with project name + contact. `/api/complex/P05067` returned an APP/KLK11 "complex" with ipTM 0.78 and ipSAE 0.79 [V]: precomputed complexes need independent biological plausibility checks |
| UniProt REST | Canonical + isoform sequences, signal peptide / propeptide / initiator Met features, sequence version, release | `https://rest.uniprot.org/uniprotkb/{acc}.json?fields=...`, `{acc}-N.fasta` for isoforms [V]. Release header `x-uniprot-release: 2026_03` (2026-09-02) [V] | CC-BY 4.0 (standard UniProt licence; licence page did not render) [U] | No numeric limit in response headers [V]; documented limit [U] | Yes | Sequence and numbering guard; store `sequenceVersion` + release in provenance |
| SIFTS (EMBL-EBI) | The underlying mapping data behind PDBe `/mappings/*` | Via PDBe API above | as PDBe [U] | as PDBe | Yes | Do not call separately |

Numbering facts verified against live UniProt (use as test fixtures) [V, curl of rest.uniprot.org 2026-10-29]: tau canonical P10636 is 758 aa, residue 301 = F; isoform P10636-8 (2N4R, 441 aa) residue 301 = P, so "P301L" is 2N4R numbering. GBA1 P04062 has a 39-aa signal peptide: residue 409 = N and residue 370 = F, so legacy "N370S" = HGVS/UniProt N409S. APOE P02649 has an 18-aa signal peptide: residue 130 = C while 112 = S, so legacy "C112R" = canonical C130R. APP: V717 in APP770 (P05067) and V642 in APP695 (P05067-4) are both V. LRRK2 Q5S007 residue 2019 = G; SNCA P37840 residue 53 = A.

### A2.2 Geometry libraries (all pip-installable; versions checked on PyPI 2026-10-29 [V https://pypi.org/pypi/<name>/json])
| Name | Use | Version / licence | Notes |
|---|---|---|---|
| Biopython `Bio.PDB` | Parse mmCIF/PDB, `NeighborSearch`, `ShrakeRupley` SASA, `Superimposer` | 1.88 (2026-08-06), Biopython licence, Python >=3.10 | `MMCIFParser` defaults to **author numbering** (`auth_residues=True`); `auth_residues=False` gives label numbering https://biopython.org/docs/latest/api/Bio.PDB.MMCIFParser.html [V]. Force one convention in our wrapper |
| gemmi | Fast mmCIF reading, access to `_pdbx_poly_seq_scheme` (label vs auth mapping), symmetry/assemblies | 0.7.5 (2026-03), MPL-2.0 | Best for numbering plumbing |
| MDAnalysis | Distance arrays, selections, ensembles/trajectories | 2.11.0 (2026-10-21), Python >=3.11 | Only needed if we analyse NMR ensembles or MD; otherwise Biopython is enough |
| biotite | Alternative structure toolkit, SASA, contacts | 2.0.0 (2026-10-18), BSD-3, Python >=3.12 | Optional |
| freesasa | SASA | 2.2.1 (2023-11), stale | Prefer Biopython ShrakeRupley |
Recommendation: Biopython (+ gemmi for numbering tables). Add MDAnalysis only if ensembles are needed (new dependency: owner approval).

### A2.3 Prediction tools
| Name | What | Licence / terms for us | Run-it-yourself needs | Maintained? |
|---|---|---|---|---|
| AlphaFold 3 (local) | Complexes of protein/DNA/RNA/ligand | Code Apache-2.0; **weights only for non-commercial organisations (universities, non-profits, research institutes, government); no commercial research on behalf of commercial orgs; output may not be used to train structure-prediction ML models; weights obtained only directly from Google and may not be shared** https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md [V] (last modified 2024-11-09) | Linux only, NVIDIA GPU CC >= 8.0, ~252 GB download / 630 GB unzipped DBs, "up to 1 TB" disk, >= 64 GB RAM https://github.com/google-deepmind/alphafold3/blob/main/docs/installation.md [V]; tested on A100 80GB and H100 80GB; 5,120-token limit on those [V] | Yes |
| AlphaFold Server (web) | AF3 via browser | Non-commercial only; outputs cannot be used in docking/screening or to train structure ML https://alphafoldserver.com/guides [V snippet]; 30 jobs/day, 5,000 tokens/job per third-party pages, official page not retrieved [U]; **no documented API found, so not usable by an agent** | none | Yes |
| ColabFold (AF2 + AF2-multimer, MMseqs2 MSA) | Complexes, no 1 TB database needed if using the public MSA server | MIT; public MSA server: serial queries from one IP are fine, "do not use multiple computers" https://github.com/sokrypton/ColabFold [V]; v1.6.3 (PyPI 2026-09-14) [V]. AF2 parameter licence [U] | GPU ~16 GB handles ~2,000 residues [V]; local MSA DBs ~940 GB and 128 GB RAM [V] | Yes |
| Boltz-1 / Boltz-2 | Complexes + ligand affinity | MIT, academic and commercial https://github.com/jwohlwend/boltz [V]; PyPI 2.2.1 (2025-09-08), Python <3.13 [V]; default MSA server `https://api.colabfold.com` (same public server) [V] | GPU; VRAM table not published [U]. Confidence JSON: `confidence_score`, `ptm`, `iptm`, `pair_chains_iptm`, `complex_plddt/iplddt`, `complex_pde/ipde`; PAE only with `--write_full_pae` https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md [V]. Input `contact`/`pocket` constraints with `force: true` exist [V]: **never use forced constraints when testing a claim** | Yes |
| Chai-1 | Complexes | Apache-2.0 code and weights, commercial OK https://github.com/chaidiscovery/chai-lab [V]; PyPI 0.6.1 last released 2025-03-18 [V] | Linux, CUDA + bfloat16; A100/H100 80GB or L40S 48GB recommended [V] | Slow release cadence |
| OpenFold3 | AF3-like, open | Code Apache-2.0; weights licence not stated on page [U]; "research preview" https://github.com/aqlaboratory/openfold-3 [V]; PyPI 0.5.1 (2026-10-28) [V] | GPU; not specified [U] | Yes, early |
| ESMFold | Fast single-chain fold, no MSA | ESM repo is archived (2024-08-01), MIT code; Atlas data CC-BY-4.0 https://github.com/facebookresearch/esm [V]. Live check: `POST https://api.esmatlas.com/foldSequence/v1/pdb/` with a 65-aa sequence returned a PDB [V]; length limit and terms of the hosted API [U] | Hosted API or local GPU | API unofficial/at risk |
Hosted option for agents: none of the above web servers has a documented, ToS-permitted automation path except ColabFold's MSA endpoint and ESM Atlas (terms unknown). Plan on **self-run on rented GPU**.

### A2.4 Effect of point mutations (honest limits)
| Name | What | Licence | Limits |
|---|---|---|---|
| AlphaFold2 as a mutation-effect tool | Not recommended | n/a | Across 1,154 mutations in 73 proteins, Pearson r between change in pLDDT and ddG was -0.17; whole-protein change r = 0.02; GFP fluorescence r = 0.17; authors: "very weak or no correlation" https://pmc.ncbi.nlm.nih.gov/articles/PMC10019719/ [V]. Matches CLAUDE.md rule. Also Buel and Walters, Nat Struct Mol Biol 2022 (not opened) [U] |
| ThermoMPNN | ddG for point mutants from a structure | MIT, weights trained on Megascale; separate ThermoMPNN-D (double mutants) https://github.com/Kuhlman-Lab/ThermoMPNN [V]; no benchmark numbers on the page [U] | Stability only; says nothing about binding, function or aggregation |
| FoldX | ddG (stability, interface) | Academic and commercial licences; download needs registration https://foldxsuite.crg.eu/ [V]; eligibility details not retrieved [U] | Licence check needed before any use |
| Rosetta (cartesian_ddg etc.) | ddG | Free only for non-commercial users (individuals allowed if not for a for-profit); no redistribution; commercial needs UW CoMotion licence https://docs.rosettacommons.org/docs/latest/LICENSE [V] | Heavy install |
| AlphaMissense | Pathogenicity score for every human missense SNV (not ddG) | Predictions CC BY 4.0, "not validated for clinical use"; weights not released https://github.com/google-deepmind/alphamissense [V] | Class cutoffs: likely benign < 0.34, ambiguous, likely pathogenic > 0.564 https://www.ebi.ac.uk/training/online/courses/alphafold/classifying-the-effects-of-missense-variants-using-alphamissense/understanding-pathogenicity-scores-from-alphamissense/ [V snippet]. Per-UniProt CSV via AFDB `amAnnotationsUrl` [V] |
| ESM-1v | Zero-shot variant score | Code MIT; weights licence not stated [U] | Variant effect, not geometry |
Project rule stands: no wild-type-vs-mutant predicted structure difference as evidence. Allowed only as a clearly labelled secondary signal from a purpose-built tool after owner approval.

### A2.5 Confidence metrics and proposed thresholds
- pLDDT bands (0-100): >90 backbone and side chains typically accurate; 70-90 backbone usually right, some side chains misplaced; 50-70 low; <50 very low, often disordered; side-chain reliability only in the top band; low-pLDDT regions that fold on binding can be predicted confidently https://www.ebi.ac.uk/training/online/courses/alphafold/inputs-and-outputs/evaluating-alphafolds-predicted-structures-using-confidence-scores/plddt-understanding-local-confidence/ [V].
- ipTM: >0.8 confident, <0.6 likely failed, 0.6-0.8 grey zone; pTM <0.5 likely wrong fold; use all metrics together https://www.ebi.ac.uk/training/online/courses/alphafold/inputs-and-outputs/evaluating-alphafolds-predicted-structures-using-confidence-scores/confidence-scores-in-alphafold-multimer/ [V].
- ipTM is dragged down by disordered or accessory regions; ipSAE (PAE-filtered, cutoff 10 or 15 A suggested) separates true from false dimers better, but true and false overlap at 0.3-0.7 and the paper gives no calling cutoff https://pmc.ncbi.nlm.nih.gov/articles/PMC11844409/ [V]. AFDB now serves ipTM, ipSAE, pDockQ, pDockQ2, LIS per complex [V].
- pDockQ: commonly cited cutoff 0.23 [U, not confirmed].
- Proposed project defaults (owner to approve, all configurable): measurement counts as "supported by the model" only if both residues have pLDDT >= 70 and, for two residues in different chains or domains, PAE(A,B) <= 10 A and ipTM >= 0.6 (>= 0.8 to call "high confidence"). Below that the verdict is "inconclusive".

## A3. PROPOSED TOOL LIST (Agent 6)
All tools return provenance (source, version, parameters, timestamp). Argument validation per rule 4.
| Tool | Inputs (allowed values) | Outputs | Tier |
|---|---|---|---|
| `resolve_protein` | `query` str (gene symbol or UniProt accession, 1-64 chars, regex-checked); organism fixed 9606 | accession, HGNC/Ensembl IDs, canonical length, isoform list, signal/propeptide/init-Met features, sequence version, UniProt release | database |
| `check_residue_numbering` | `accession` (UniProt, optional `-N` isoform), `position` int 1..len, `residue` one of 20 canonical letters, `scheme` enum {canonical, isoform, mature_after_signal, structure_author} | `match` bool, residue found, list of candidate frames that would match (isoform ids; offset = signal-peptide length), `status` enum {exact, offset_candidate, mismatch} | database |
| `find_structures` | `accession`, `residues` list (max 10), `sources` subset of {pdb, afdb, afdb_complex}, `max_results` 1-25 | ranked entries: id, method, resolution, chains, coverage of requested residues, observed/unobserved flag, mutant-present flag (PDBe `mutated_AA_or_NA`), AFDB version, mean pLDDT | database |
| `map_residue` | `structure_id`, `chain` (A-Za-z0-9, max 4), `uniprot_position` or `author_number` + `insertion_code` | SIFTS mapping row, residue name in structure, `agrees_with_uniprot` bool, `observed` bool | database |
| `fetch_structure` | `source` enum {pdb, afdb, local_prediction}, `id` (regex per source), `format` enum {mmcif} | local path, sha256, file version/date | database / computational_prediction |
| `measure_geometry` | `structure_id`, `residue_a`/`residue_b` {chain, number, ins_code}, `mode` enum {min_heavy_atom, ca_ca, cb_ca, atom_pair}, `assemblies` enum {asymmetric_unit, all_copies} | distance (A) per copy/model with min/max, atoms used, per-residue pLDDT or B-factor, PAE(A,B) when AF/Boltz, count of copies | computational_prediction |
| `interface_contacts` | `structure_id`, `chain_a`, `chain_b`, `cutoff` float 3.5-8.0 (default 5.0), | residue pairs, buried SASA, number of contacts; PISA residues from PDBe as cross-check | computational_prediction |
| `get_confidence` | `structure_id`, `residues` | pLDDT/B-factor, resolution, R-free, PAE block, ipTM/ipSAE/pDockQ when present | database (experimental metrics) / computational_prediction |
| `submit_prediction` (needs approval + budget guard) | `engine` enum {colabfold_multimer, boltz2, chai1, af3 (only if owner confirms eligibility)}, `chains` list of {uniprot, start, end}, max 4 chains, `seeds` int 1-5, `max_cost_usd` float | job id, status, outputs (cif, confidence json, PAE) with engine+version+seed | computational_prediction |
| `evaluate_claim` (pure code) | `measurement_ids`, `relation` enum {lt, le, gt, ge, between}, `threshold_a`, optional second threshold, `tolerance_a` float 0-2.0, thresholds from config | verdict enum {consistent_with, inconsistent_with, inconclusive} + reasons list + confidence summary | computational_prediction |
| `predict_mutation_effect` (**disabled in v1**) | `structure_id`, `mutation` | ThermoMPNN ddG / AlphaMissense score, labelled "not structural evidence" | computational_prediction |

## A4. RAG role
Before tools: retrieve (a) the paper chunks that state the claim, the construct, residue numbering convention, isoform and tags; (b) dossier entries for the gene (known structures, earlier checks, known numbering quirks such as legacy offsets). After tools: retrieve literature on the same interface (cryo-EM/crystal papers, mutagenesis data) to see whether independent evidence agrees; retrieve the original method section to confirm what the distance claim was measured on (crystal, model, MD). The final answer cites chunk IDs for the claim; tool results are cited as tool provenance, not as chunks. Findings written back: structure used, numbering decision, measurement, confidence, verdict.

## A5. Failure modes and guards
| Failure | Guard |
|---|---|
| Paper uses mature/legacy numbering, another isoform, or a construct numbering (GBA1 N370S vs N409S, APOE C112R vs C130R, tau P301L in 2N4R, APP695 vs 770) | `check_residue_numbering` must pass: wild-type residue equals UniProt residue at that position for the stated isoform; on mismatch return candidate frames and **stop**; the LLM may not proceed until the paper's own statement of numbering is cited. Compare in the structure too (`map_residue.agrees_with_uniprot`) |
| Tags/linkers/expression constructs shift author numbering | Use SIFTS `residue_number` vs `author_residue_number` vs `unp_start`; require structure residue name = UniProt residue name at mapped position |
| Residue not modelled (unobserved) in PDB or pLDDT <50 | Verdict forced to `inconclusive` |
| Mutant claim but only wild-type structure available | `evaluate_claim` returns `inconclusive` for "mutation moves" claims unless an experimental mutant structure is found (`mutated_AA_or_NA`); never infer a shift from a WT-vs-mutant prediction |
| Crystal-packing neighbours, multiple copies, NMR models, biological assembly vs asymmetric unit | Measure every copy/model, report range, flag intra- vs inter-assembly |
| AFDB URL/version drift; HTTP 403 for default User-Agent | Take URLs only from the API; send a descriptive User-Agent; record `latestVersion`; treat 404 as "version moved, refetch metadata" |
| Python TLS: this laptop's Python 3.14 failed HTTPS with `CERTIFICATE_VERIFY_FAILED` in `urllib` [V] | Use `httpx`/`requests` with `certifi`; test in CI |
| Python version clashes (Boltz needs <3.13; biotite needs >=3.12) [V] | Run prediction engines in separate environments/containers on the GPU box; the platform only calls them |
| Predicted complex "confident" but biologically meaningless (APP/KLK11 precomputed complex ipTM 0.78) [V] | Require literature or experimental support for the interaction before treating a predicted complex as evidence; cite as prediction only |
| Circularity: prediction engine told the contact to test | Reject `contact`/`pocket` constraints (Boltz) and templates containing the claimed contact |
| Wording | Code-level template only emits "consistent with" / "inconsistent with" / "inconclusive"; reject text containing "proves", "validates" |
| Licence breach (AF3 weights, AF Server outputs in docking) | Engine allow-list in config; `af3` disabled until owner confirms eligibility |

## A6. Cost and compute
- Public data calls (RCSB, PDBe, UniProt, AFDB): free, laptop. Geometry: seconds on CPU.
- AF3 inference on one A100 80GB: 62 s at 1,024 tokens, 275 s at 2,048, 703 s at 3,072; H100: 34 / 144 / 367 s https://github.com/google-deepmind/alphafold3/blob/main/docs/performance.md [V]. Genetic search is CPU-only and slow, needs 252 GB downloads and 1 TB disk [V]. CPU-only is "roughly 100x slower" and unsupported [V].
- Cloud GPU prices seen Oct 2026 (secondary sources, indicative): H100 PCIe $1.68-3.94/GPU-hr, median $2.89 (https://www.amcompute.com/gpu-cloud-prices/h100-pcie [V snippet]); A100 80GB roughly $1.67-1.99/hr (https://akash.network/pricing/gpus/, https://blog.runc.ai/gpu-cloud-providers/ [V snippets]). Arithmetic: a 1,024-token AF3 inference on A100 is ~62 s, so about $0.03-0.04 of GPU time; the MSA step, startup, and disk usually dominate. Rough budget for a single-complex claim check with ColabFold/Boltz using the public MSA server and 3-5 seeds: on the order of $0.1-2 per claim [estimate, unverified]; with a self-hosted AF3 database the standing 1 TB storage cost matters more than inference.
- Boltz VRAM and runtime: not published on the page [U].

## A7. Questions the project owner must answer
1. Are you affiliated with a non-commercial organisation (needed for AF3 weights and AlphaFold Server)? Any plan to commercialise? If unsure, default engines would be ColabFold, Boltz-2 (MIT) and Chai-1 (Apache-2.0).
2. Cloud GPU: provider, monthly cap, per-job cap (the tool takes `max_cost_usd`)? Is a human approval step required before every GPU job?
3. May we use the public ColabFold MSA server (serial, one IP; policy says not multiple machines)? Otherwise we need ~940 GB local databases.
4. Claim input format: structured (residues, mutation, distance, relation, paper numbering, isoform) or free text parsed by the LLM with a confirmation step?
5. Approve the proposed thresholds (pLDDT >= 70, PAE <= 10 A, ipTM >= 0.6/0.8) and the tolerance rule for "within N A"?
6. v1 scope: wild-type structure only, or also search for experimental mutant structures? Keep `predict_mutation_effect` disabled?
7. New dependencies: gemmi, httpx, certifi (and later MDAnalysis)? Where may large structure files be stored (not in git)?
8. Do you want AFDB precomputed complexes used as evidence at all, given the false-interaction risk?

---------------------------------------------------------------------
# PART B. AGENT 7: VARIANT INTERPRETATION
---------------------------------------------------------------------

## B1. Purpose in this project
Given a variant (HGVS, rsID or VCF-style) in a neurodegeneration gene, normalise it to a stable identifier, collect what public databases say (ClinVar classification and review status, gnomAD frequency, computational predictor scores) and report an evidence summary with tiers. It does not diagnose and does not output its own "pathogenic" label. Database facts are `database`; predictor scores are `computational_prediction`; literature comes via RAG as `literature`. It hands the UniProt position and wild-type residue to agent 6 for structure questions.

## B2. Recommended sources and tools
| Name | What it gives us | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| ClinVar | Germline classification, review status (stars), conditions, submitters, conflicts | E-utilities `db=clinvar` (esearch/esummary/elink/efetch), FTP monthly VCF + `variant_summary.txt` https://www.ncbi.nlm.nih.gov/clinvar/docs/maintenance_use/ [V]; live esearch for `PSEN1[gene]` worked [V] | Attribution requested; "not intended for direct diagnostic use" (same page) [V] | E-utilities: 3 requests/s without key, 10/s with key; register `tool` + `email`; heavy jobs on weekends or 9 PM-5 AM Eastern https://www.ncbi.nlm.nih.gov/books/NBK25497/ [V] | Yes; web updated weekly (Mondays), monthly archived release first Thursday [V]; gnomAD API reports ClinVar release 2026-10-11 [V] | Prefer monthly `variant_summary.txt`/VCF loaded into Postgres for bulk; E-utilities for single lookups. Stars: practice guideline 4, expert panel 3, multiple submitters no conflict 2, single submitter or conflicting 1, no criteria 0 https://www.ncbi.nlm.nih.gov/clinvar/docs/review_status/ [V] |
| gnomAD | Allele counts/frequency, ancestry groups, constraint | GraphQL `POST https://gnomad.broadinstitute.org/api` (live query returned data) [V]; downloads on cloud buckets; "gnomAD toolbox" no usage limits https://gnomad.broadinstitute.org/news/2025-08-gnomad-2024-user-survey-results/ [V] | Primary data CC0, attribution requested; SpliceAI annotations CC BY NC 4.0 https://gnomad.broadinstitute.org/policies [V] | **10 requests per IP per 60 s** (same news page) [V] | v4.1.1 is the latest in the browser menu; "v5 anticipated in 2026" not yet seen [V] | Use API for single variants with a 6-7 s spacing guard, local downloads for batches; store dataset version in provenance |
| dbSNP (NCBI Variation Services) | rsID merges/history, placements, citations | `https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/{rsid}` live OK, dbSNP build 157 [V] | NCBI public data (disclaimer page not retrieved) [U] | Not documented in this session [U]; stay within 3/s | Yes | rsID to canonical allele |
| ClinGen Allele Registry | Canonical allele ID (CA...), cross-links to ClinVar/gnomAD/dbSNP | `https://reg.genome.network/allele?hgvs=...` live OK: `NM_000484.4:c.2149G>A` gave CA127791 + ClinVar variation 18088 [V]; docs https://reg.clinicalgenome.org/docs/cg-car/ | Terms not retrieved [U] | [U] | Yes | Primary key for the dossier (stable ID) |
| VariantValidator REST | HGVS validation and normalisation, MANE transcripts, protein consequence | `https://rest.variantvalidator.org/VariantValidator/variantvalidator/{build}/{hgvs}/{transcript_set}` live OK: `NM_000484.4:c.2149G>A` -> `NP_000475.1:p.(Val717Ile)`, MANE select, gene APP [V] | Site says use implies agreement to its Terms and Conditions (text not read) [U] | [U] | Yes (v4.0.1 dev) | Main normaliser; cross-check with Mutalyzer |
| Mutalyzer API | HGVS normalisation/description checking | `https://mutalyzer.nl/api/normalize/{description}` live OK [V] | [U] | [U] | Yes | Second opinion |
| Ensembl VEP REST | Consequences on all transcripts, MANE/canonical flags, AlphaMissense, CADD, SpliceAI | `https://rest.ensembl.org/vep/human/hgvs/{hgvs}` GET and POST; Ensembl release 116 [V]; options `AlphaMissense=1`, `CADD=1`, `SpliceAI=1|2`, `canonical`, `mane`, `numbers`; POST max 200 per request https://rest.ensembl.org/documentation/info/vep_hgvs_post [V] | Ensembl terms (page not read) [U]; SpliceAI scores NC licence (above) | ~15 req/s, 55,000/hour per IP, HTTP 429 + `Retry-After` https://github.com/Ensembl/ensembl-rest/wiki/Rate-Limits [V] | Yes | One call returns consequence + three predictors |
| AlphaMissense | Missense pathogenicity 0-1 | Via VEP, AFDB per-protein CSV, or Google bucket `dm_alphamissense` | CC BY 4.0 [V]; not clinically validated [V] | none for files | Frozen release (2023) [U] | Only missense SNVs; class cutoffs 0.34/0.564 [V snippet] |
| CADD | Deleteriousness PHRED score, all SNVs and indels | `https://cadd.gs.washington.edu/api/v1.0/GRCh38-v1.7/{chrom}:{pos}` live OK (returns PHRED and RawScore per alt) [V]; v1.7 is current, builds GRCh37/38 https://cadd.gs.washington.edu/info [V] | Terms and Conditions linked but not retrieved: confirm commercial use before any commercial deployment [U] | [U] | Yes | PHRED >=10 top 10%, >=20 top 1%; cutoff arbitrary, combine with other evidence [V] |
| SpliceAI | Splice-altering probability (delta score) | Via VEP `SpliceAI=` option or precomputed files from Illumina BaseSpace https://github.com/Illumina/SpliceAI [V] | **Free for academic and not-for-profit use; commercial use needs Illumina licence** (AI_licensing@illumina.com) [V]; code under PolyForm Strict | n/a | v1.3.1 [V] | Cutoffs 0.2 / 0.5 / 0.8 (high recall / recommended / high precision) [V] |
| Libraries | `hgvs` (biocommons) 1.5.7 needs UTA + SeqRepo data; `cdot` 0.2.33 (MIT) offline transcript data; `bioutils` 0.6.2; `mutalyzer-hgvs-parser` 0.4.0 (syntax only); `ga4gh.vrs` 2.3.3 (computed identifiers); `pysam` 0.24.1; `cyvcf2` 0.34.0; `pyliftover` 0.4.1 [V PyPI] | pip | permissive licences as listed on PyPI [V] | n/a | yes except `ensembl-rest` (last 2023) and `pyhgvs` (2019) which are stale [V] | Syntax check with `mutalyzer-hgvs-parser`, semantics via the REST normalisers |

### B2.1 Neurodegeneration-specific resources (verified status)
| Resource | Content | Access | Terms | Verdict |
|---|---|---|---|---|
| Alzforum Mutations | APP, PSEN1, PSEN2, MAPT, TREM2 variants (pathogenic and non-pathogenic, from papers, abstracts, communications) https://www.alzforum.org/mutations/about/faq [V] | Web only; **no public download or API; research exports on request (mutations@alzforum.org)** [V] | Copyright AlzForum Foundation, ToS not read [V/U] | Useful for human lookup; no automated scraping until terms checked and owner asks for the export |
| MDSGene | Movement-disorder genetics, 2,695 variants in 23,830 patients https://www.mdsgene.org/ [V] | Web; no download mentioned | "All rights reserved, including rights for text and data mining and training of AI"; personal, research, non-pecuniary use only; commercial needs written permission [V]. Page shows last update 2020-12-02 (v3.5.95) although a LRRK2 review appeared 2025-02 [V] | **Do not ingest or crawl.** Cite its papers via literature RAG only |
| ALSoD | ALS genes/variants/papers | alsod.ac.uk appeared in search results [V snippet] but fetch returned "not visible externally, please use the VPN" [V] | unknown | Status unverified: treat as unreliable; use ClinVar/gnomAD and ALS literature instead; ask owner |
| PDGene, AlzGene | Association-study meta-analyses (historic) | AlzGene last cited update 2010 https://pmc.ncbi.nlm.nih.gov/articles/PMC3235576/ [V snippet]; PDGene described on MJFF page, current update status unknown [U] | unknown | Treat as historic; use GWAS Catalog / Open Targets (agent 12) for association evidence |
| Open Targets Platform 26.09 | Uses gnomAD v4.1.1 constraint https://platform-docs.opentargets.org/release-notes [V snippet] | GraphQL | open | Cross-check source, owned by agent 12 |

### B2.2 Interpretation standards
- ACMG/AMP 2015 remains the published standard; the v4 (points-based, bands >=10 Pathogenic, 6-9 Likely pathogenic, 0-5 VUS, -3 to -1 Likely benign, <=-4 Benign) "remains in pilot", publication expected 2027 per a secondary source https://www.goldenhelix.com/blog/acmg-classifier-whats-new/ [V, secondary].
- ClinGen-calibrated use of computational predictors (Pejaver 2022; Bergquist 2025 extends to 13 tools): choose one calibrated predictor in advance and apply its published thresholds (same source) [V, secondary]. Our default: report scores with their published class cutoffs, state they are supporting evidence only.

## B3. PROPOSED TOOL LIST (Agent 7)
| Tool | Inputs (allowed values) | Outputs | Tier |
|---|---|---|---|
| `normalise_variant` | `variant` str (max 200 chars; HGVS c./p./g. with transcript or protein accession, `rsNNN`, or `chr-pos-ref-alt`), `genome_build` enum {GRCh38, GRCh37} (default GRCh38), `gene` optional HGNC symbol; legacy forms like `N370S` accepted only with `gene` + `numbering` enum {hgvs, legacy_mature, isoform_N} | ClinGen allele ID, MANE Select transcript HGVS c. and p., genomic coords both builds, UniProt accession + position + wild-type residue, `warnings` list (build, transcript version, numbering offset) | database |
| `get_clinvar_record` | `allele_id` or `variation_id` int | germline classification, review status + stars, number of submitters, conflicting-classification flag, conditions, last evaluated, ClinVar release date | database |
| `get_population_frequency` | normalised variant, `dataset` enum {gnomad_v4.1.1, gnomad_v2.1.1} | AC, AN, AF, homozygotes, popmax group + AF, filter status, gene constraint (LOEUF/missense) | database |
| `get_vep_annotation` | normalised variant, `transcripts` enum {mane_select, canonical, all} | consequence terms, impact, exon/intron, protein position, amino-acid change | computational_prediction |
| `get_predictor_scores` | normalised variant, `tools` subset of {alphamissense, cadd, spliceai} | per-tool score + published class, tool/version, licence flag; "not applicable" for non-missense (AlphaMissense) | computational_prediction |
| `link_variant_to_structure` | normalised variant | UniProt id, position, residue, isoform, AFDB pLDDT at site, whether site is in a low-confidence region; handoff payload for agent 6 | database / computational_prediction |
| `summarise_evidence` (code template, no verdict) | outputs of above, `gene_mechanism` enum {loss_of_function, gain_of_function, unknown} from dossier | table of evidence items with tier and ACMG-code *suggestions* (PM2, PP3, BP4...) and conflicts; wording "evidence consistent with ..." only | computational_prediction |
| `lookup_curated_neuro_variants` (**v1: disabled**) | `gene` enum {APP, PSEN1, PSEN2, MAPT, TREM2, SNCA, LRRK2, GBA1, ...}, `source` enum {alzforum_export} | rows from an owner-supplied export only | database |

## B4. RAG role
Before tools: retrieve dossier entries (known pathogenic mechanism, previously recorded variants, numbering quirks) and the paper chunks that name the variant and its numbering/transcript. After tools: retrieve literature on functional studies of the same variant, case reports, penetrance statements; ask whether the paper's variant name resolves to the same normalised allele; attach chunk IDs to every literature statement. Gene mechanism (loss vs gain of function) from the dossier decides whether LoF-oriented predictors or constraint are meaningful at all. Agent writes structured findings; agent 4 appends them.

## B5. Failure modes and guards
| Failure | Guard |
|---|---|
| Wrong genome build or transcript version | Require build; store transcript with version; round-trip check (normalised HGVS -> VEP consequence -> same protein change as input) |
| Legacy/mature numbering (GBA1 N370S = N409S; APOE C112R = C130R; tau P301L is 2N4R; APP695 vs 770) [V] | Same numbering guard as agent 6; refuse to proceed on wild-type mismatch |
| Multi-allelic sites, left-normalisation of indels, strand | Use VariantValidator/Mutalyzer plus ClinGen Allele Registry; two-service agreement required, else `warnings` |
| Repeat expansions and haplotype alleles (C9orf72, HTT CAG, APOE e2/e3/e4 defined by two SNPs) | Detect and return "unsupported by this agent"; do not fabricate a ClinVar record (reasoning, not verified) |
| ClinVar stale or conflicting; 0-star records | Return release date; show stars and conflict flag; never summarise 0-1 star records as "established" |
| Predictor misuse: AlphaMissense only for missense; SpliceAI/CADD licences | Tool declines non-applicable variants; licence flag in output; SpliceAI NC [V] |
| Rate limits (gnomAD 10 per 60 s; E-utilities 3/s; Ensembl 15/s) [V] | Central token-bucket per host, honour `Retry-After`, cache responses by (host, URL, data release) |
| Third-party services see variant strings | Public variants only; no patient data (owner rule to confirm) |
| Over-claiming | Code-level wording whitelist; ban "pathogenic/benign" except as quoted ClinVar text; fixed disclaimer: not for clinical use (matches ClinVar and AlphaMissense disclaimers [V]) |
| Population frequency misread | gnomAD is not a disease-free control set; report as context, not exclusion |

## B6. Cost and compute
All laptop and free: ClinVar (monthly files, a few GB; exact size [U]), gnomAD API or downloads (genomes/exomes VCFs are large; use API for single variants), Ensembl VEP REST, CADD API, ClinGen/VariantValidator/Mutalyzer. No GPU. Main cost is engineering time and Claude tokens: a typical variant needs ~5-7 tool calls. Local VEP with cache is possible later (disk tens of GB, unverified) if REST limits bite.

## B7. Questions the project owner must answer
1. Is any use planned beyond non-commercial research? That decides whether SpliceAI, CADD and MDSGene-style resources can stay in (SpliceAI is NC; CADD terms need reading).
2. May the agent print ACMG-style labels, or only evidence summaries with ClinVar's own classification quoted (proposal: evidence only)?
3. Default build GRCh38 and MANE Select transcripts as the reference?
4. Bulk ClinVar via monthly FTP into Postgres (proposed) vs E-utilities only? Get an NCBI API key (CLAUDE.md says none for now: stays at 3 req/s)?
5. Are Alzforum export (request by email) and ALSoD worth pursuing, given MDSGene's AI/TDM prohibition? Who contacts them?
6. Should repeat expansions (C9orf72, HTT) and APOE haplotypes get dedicated tools later?
7. Allow external HGVS services (VariantValidator, Mutalyzer, ClinGen) to receive variant strings, or run `hgvs`+`cdot`+SeqRepo locally (large data)?

---------------------------------------------------------------------
# VERIFIED vs UNVERIFIED
---------------------------------------------------------------------
| Claim | Status |
|---|---|
| RCSB APIs, endpoints, CC0, "handful of requests/s", 429 backoff | Verified (live pages + calls) |
| RCSB Search/Data API calls and 12-char ID acceptance | Verified (live) |
| PDBe API v2 (v2.10.14), SIFTS `/mappings/*` fields, PISA interface endpoints | Verified (live) |
| PDBe terms of use and rate limit | Unverified |
| AFDB API endpoints, model v6, complexes with ipTM/ipSAE/pDockQ, 403 without User-Agent, versioned URLs | Verified (live) |
| AFDB CC-BY-4.0 | Verified via search snippet of official pages (page text not rendered) |
| AFDB rate limit | Unknown |
| UniProt REST calls, release 2026_03, isoform FASTA | Verified (live) |
| UniProt licence text, documented rate limit | Unverified |
| Residue offsets for tau, GBA1, APOE, APP, LRRK2, SNCA | Verified (live UniProt) |
| AF3 licence/terms, hardware, timings, DB sizes | Verified (GitHub pages) |
| AlphaFold Server: 30 jobs/day, 5,000 tokens | Unverified (third-party pages); non-commercial and no docking/screening: verified via official snippet |
| AlphaFold Server has no API | Unverified (none found) |
| ColabFold MIT, MSA server etiquette, v1.6.3 | Verified |
| Boltz MIT, outputs, constraints, v2.2.1, MSA server default | Verified |
| Boltz GPU memory/runtime | Unknown |
| Chai-1 Apache-2.0 code+weights, 0.6.1 (2025-03-18) | Verified |
| OpenFold3 code Apache-2.0, 0.5.1, research preview | Verified; weights licence unknown |
| ESM Atlas API working; its terms and length limit | Works (verified); terms/limit unverified |
| ESM repo archived 2024-08-01, MIT | Verified |
| pLDDT bands, ipTM 0.8/0.6, pTM 0.5 | Verified (EBI pages) |
| ipSAE properties; no cutoff given | Verified |
| pDockQ >0.23 | Unverified |
| Proposed project thresholds (70, 10 A, 0.6/0.8) | Our proposals, not literature-derived |
| AF2 pLDDT vs ddG weak correlation figures | Verified (PMC10019719) |
| Buel and Walters 2022 conclusions | Unverified (citation seen only) |
| ThermoMPNN MIT, Megascale training; accuracy numbers | Licence verified; accuracy unknown |
| FoldX licence eligibility | Unverified |
| Rosetta non-commercial licence | Verified |
| AlphaMissense CC BY 4.0, cutoffs 0.34/0.564 | Verified (GitHub; cutoffs via official EBI/Ensembl snippets) |
| Cloud GPU prices | Secondary-source snippets, indicative only |
| Per-claim cost estimate $0.1-2 | Our estimate, unverified |
| Biopython/MDAnalysis/gemmi/biotite/other versions and licences | Verified (PyPI JSON); `MMCIFParser` default author numbering verified |
| E-utilities 3/s, 10/s with key, tool+email, off-hours | Verified |
| ClinVar release cycle, access, review-status stars | Verified |
| ClinVar FTP file sizes | Unknown |
| gnomAD v4.1.1 current, CC0, SpliceAI NC note, 10 req/60 s, API live | Verified; v5 "anticipated 2026" not released as of check |
| dbSNP Variation Services live (build 157) | Verified; rate limit and terms unknown |
| Ensembl REST release 116, 15 req/s, POST max 200, VEP options | Verified |
| VariantValidator, Mutalyzer, ClinGen Allele Registry calls | Verified live; their rate limits and terms unverified |
| CADD v1.7 and API live; PHRED meaning | Verified; licence terms unverified |
| SpliceAI licence and thresholds | Verified (GitHub README) |
| ACMG v4 not yet published (pilot, 2027) | Verified only via secondary source |
| Pejaver 2022 / Bergquist 2025 calibration | Verified only via secondary source; numeric thresholds not retrieved |
| Alzforum genes, no API, export on request | Verified |
| MDSGene TDM/AI prohibition, last update date shown | Verified (page text) |
| ALSoD availability and terms | Unverified (search result vs VPN message) |
| PDGene status | Unverified; AlzGene last update 2010 per snippet |
| Repeat-expansion and APOE haplotype limits of ClinVar/VEP | Our reasoning, unverified |
