# Research 02: Agent 5 (Genomic analysis), Agent 8 (mRNA / transcript analyst), Agent 9 (Single-cell analyst)

Researched 2026-10-29/30. Method: live HTTP calls with curl and live documentation pages. `[V]` = confirmed on a live page or live call in this session (URL beside it). `[U]` = not confirmed, treat as unknown. Anything unmarked is general knowledge and is listed in the final table as unverified. Nothing here is built; every tool below is a proposal for `docs/CONTRACT.md`. All tools return the contract `ToolResult` (JSON string to the model, provenance attached); every input model uses `extra="forbid"`.

Top findings (details below):
1. Gene renames are a live trap [V]: GTEx (all versions) and the GDC STAR files still say `GBA`; `GBA1` returns zero rows from the GTEx gene endpoint; HGNC `fetch/symbol/GBA` returns 0 hits but `search/prev_symbol/GBA` finds `GBA1` (HGNC:4177). Always resolve to HGNC ID + Ensembl ID first, then translate to each source's own symbol.
2. GEO metadata really is messy [V]: GSE7621 has the disease label in an unnamed characteristics line ("Old Control" / "Parkinson's Disease"); GSE48350 has 4 brain regions per individual (repeated measures) and a code "individual: 12, AA" with no legend in the sample rows. A proposal-plus-human-confirmation step is required, and repeated measures must be detected in code.
3. GTEx is healthy post-mortem donors: it can show baseline tissue/region/sex/age expression of a gene but cannot answer "differentially expressed in disease Y". The GTEx sample-level API returns TPM values without sample IDs [V], so use the bulk files for anything needing covariates.
4. Licence flags: Allen Institute terms say use "must be noncommercial" [V]; inmoose (the Python limma port), pylimma and harmonypy are GPL-3.0 [V]; ViennaRNA has a custom licence that forbids redistribution for a fee [V].
5. Maintenance flags: the Ensembl REST GitHub repo was archived 2026-10-16 (service still answers, release 116) [V]; CELLxGENE Census has had no new LTS since 2025-11-08 [V]; miRBase moved to release 23/23.1 (08-09/2026) with 1078 mature sequences deleted and 20514 names clarified, while TargetScan 8.0 and miRDB 6.0 were built on older miRBase [V], so miRNA names need mapping.

---------------------------------------------------------------------
# PART 1. AGENT 5: GENOMIC ANALYSIS
---------------------------------------------------------------------

## 1.1 Purpose in this project
Answer "is gene X differentially expressed in disease Y (in tissue Z)?" from public processed data, using a fixed analysis menu. The model chooses a menu item and sets only whitelisted parameters; code does downloading, parsing, QC, statistics and formatting. Findings go to the dossier curator as structured findings with sample counts, effect size and FDR. Controlled-access cohorts (ROSMAP, other AD Knowledge Portal studies) are out of scope.

## 1.2 Recommended data sources and tools

### 1.2.1 Data access
| Name | What it gives us | Access + URL | Licence / terms | Rate limit | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| NCBI E-utilities, `db=gds` | Search GEO series; esummary returns accession, title, summary, taxon, gdstype, n_samples, sample list, pubmed ids, ftplink, suppfile types [V live: `esearch`+`esummary` calls] | `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&term=...&retmode=json` ; policy https://www.ncbi.nlm.nih.gov/books/NBK25497/ | US-government data; GEO "places no restrictions on use or distribution", some submitters may claim rights https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html [V] | 3 requests/s per IP without key, 10/s with key; large jobs on weekends or 9pm-5am US Eastern; `tool` and `email` should be sent AND registered with NCBI or blocks may not be lifted [V NBK25497] | Yes | `httpx`; send `tool=bioagents&email=$NCBI_EMAIL`; throttle to <=2.5 req/s; cache every response on disk. Useful filters verified: `"Homo sapiens"[Organism]`, `gse[Entry Type]`, `"Expression profiling by high throughput sequencing"[DataSet Type]`, `"rnaseq counts"[Filter]` [V] |
| GEO FTP / HTTPS | `*_series_matrix.txt.gz` (processed values + sample metadata), SOFT, MINiML, `suppl/` | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE48nnn/GSE48350/matrix/` [V listing works over https; GSE48350 matrix 57 MB gz]; docs https://www.ncbi.nlm.nih.gov/geo/info/download.html [V] | as above | Be polite; big parent directories time out, go straight to the target directory [V doc] | Yes | `httpx` stream to disk; parse `!Sample_*` lines with pandas (own parser) |
| GEO text view | Series/sample metadata as text | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299790&targ=self&view=brief&form=text` [V] | as above | polite | Yes | `httpx` |
| NCBI-generated RNA-seq raw counts | One counts matrix per human RNA-seq series, GRCh38.p13 + annotation release 109.20190905, featureCounts, runs below 50% alignment dropped [per search summary of https://www.ncbi.nlm.nih.gov/geo/info/rnaseqcounts.html; page blocked to my fetchers (U)] | `https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE164073&format=file&file=GSE164073_raw_counts_GRCh38.p13_NCBI.tsv.gz` returned HTTP 200, 787 KB [V]; the same URL pattern returned 404 for 2 series without NCBI counts [V] | as above | polite | "BETA" label (U) | `httpx`; this is the preferred input for RNA-seq: uniform pipeline, counts not TPM. Counts "may not match the publication" [V GEO2R page] |
| GEOparse (Python) | Parses SOFT/series matrix into pandas | `pip install GEOparse`; 2.0.4 released 2024-04-23, BSD, repo last push 2024-07-27, 23 open issues [V PyPI + GitHub API] | BSD | n/a | Slowly | Optional; we recommend our own small parser so we control failure handling |
| GTEx Portal API v2 | Tissue list with RNA-seq sample counts, median expression, per-gene sample TPM arrays, transcript/exon/junction medians, eQTL, donor and sample attributes | `https://gtexportal.org/api/v2/...` ; OpenAPI https://gtexportal.org/api/v2/openapi.json [V, v2.0.0]. Endpoints verified: `/expression/medianGeneExpression`, `/expression/geneExpression`, `/expression/medianTranscriptExpression`, `/dataset/tissueSiteDetail`, `/dataset/sample`, `/dataset/subject`, `/reference/gene`, `/metadata/dataset`. Datasets: gtex_v8 (GENCODE v26, 17,382 RNA-seq samples), gtex_v10 (v39, 19,788), gtex_v11 (v47, same counts) [V live] | Acknowledge "GTEx Portal" with access date; do not imply endorsement; redistributors keep data current or say so https://gtexportal.org/home/license [V] | not documented in what I fetched (U); no rate-limit headers returned [V] | Yes | `httpx`. Gene lookup needs the versioned GENCODE ID of THAT dataset (e.g. GBA is `ENSG00000177628.15` in v8, `.16` in v39); wrong version returns empty `data` silently [V]. Brain tissues in v10 with sample counts: Cortex 270, Frontal Cortex BA9 269, Hippocampus 255, Substantia nigra 183, Putamen 254, Caudate 300, Amygdala 181 (13 brain entries) [V] |
| GTEx bulk files | Gene read counts and TPM matrices with sample IDs, sample/subject attributes | `https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_reads.gct.gz` 942 MB; `..._gene_tpm.gct.gz` 2.26 GB; `..._gene_median_tpm.gct.gz` 9 MB; v8 annotation file `annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt` 11.5 MB [V HTTP HEAD / bucket listing] | open-access files, same GTEx licence | none documented (U) | Yes | `httpx` stream; read only needed columns (see 1.6). Use for covariate-adjusted or sex/age comparisons |
| GDC API (TCGA) | Projects, cases, files, clinical, open-access STAR counts | Base `https://api.gdc.cancer.gov` ; `/status` shows Data Release 46.0 (2026-08-10) [V]; guide https://docs.gdc.cancer.gov/API/Users_Guide/Getting_Started/ ; open vs controlled https://gdc.cancer.gov/access-data/data-access-processes-and-tools [V: open data needs no authentication] | Open-access data free to use; GDC data-use/publication-policy text not read (U) | none documented in pages I read (U) | Yes | `/files` filter on `cases.project.project_id`, `data_type="Gene Expression Quantification"`, `analysis.workflow_type="STAR - Counts"`, `access="open"`; download `GET /data/{file_id}` [V]. A file is a TSV with a `# gene-model: GENCODE v36` header, 4 `N_*` summary rows, columns `unstranded, stranded_first, stranded_second, tpm_unstranded, fpkm_unstranded, fpkm_uq_unstranded`, symbol `GBA` [V]; 4.2 MB per sample; TCGA-GBM: 617 cases, 391 open STAR-count files [V]. Validate clinical field names against `/cases/_mapping` (e.g. `demographic.gender` is rejected, `sex_at_birth` exists) [V]. A case can have several `diagnoses` entries (array) [V], a survival trap |
| HGNC REST | Approved symbol, previous/alias symbols, HGNC/Ensembl/Entrez IDs | `https://rest.genenames.org/fetch/symbol/GBA1` (JSON via `Accept: application/json`) and `/search/prev_symbol/GBA` [V live] | licence (U), rate limit (U) | (U) | Yes | `httpx`; first step of `resolve_gene` |
| MyGene.info | Cross-check of IDs (Entrez, Ensembl, HGNC, aliases) | `https://mygene.info/v3/query?q=symbol:GBA1&species=human&fields=symbol,entrezgene,ensembl.gene,HGNC,alias` [V]; live build 20261025 [V] | Per-source licences differ (CC BY 4.0, CC0, ODbL, GPL-2 sources listed in `/v3/metadata`) [V], so use only ID fields | (U) | Service yes; Python client `mygene` last release 2021-04-05, repo last push 2025-01-14 [V] | `httpx` directly, not the client. Pitfalls [V]: `symbol:GBA1` returns TWO Ensembl IDs (ENSG00000177628 and ENSG00000262446); bare `q=GBA` returns `LOC106627981` first. Use only as a cross-check, never as primary |
| Ensembl REST (IDs) | Gene/transcript lookup | see Part 2 | | | | |
| AD Knowledge Portal / Synapse (ROSMAP, MSBB, Mayo) | Large AD brain RNA-seq cohorts | ROSMAP single-nucleus raw data and metadata require a Synapse Data Use Certificate [per search of https://registry.opendata.aws/mit-rosmap/ and compbio.mit.edu pages, partly verified] | Controlled access | n/a | n/a | EXCLUDED by project rule. MSBB/Mayo access class not checked individually (U): exclude unless owner approves |
| ARCHS4 (optional) | Uniformly processed human RNA-seq counts (kallisto, GRCh38) as HDF5, >30 GB file (2023) | `pip install archs4py` [search summary] | Licence not found (U) | (U) | (U) | Do not adopt before licence and size are checked |

### 1.2.2 Statistical and support libraries (PyPI facts verified 2026-10-29 via `https://pypi.org/pypi/<name>/json`)
| Library | Version / date / licence | Use | Notes |
|---|---|---|---|
| PyDESeq2 | 0.5.4, 2026-01-23, MIT, py>=3.11; maintenance moved to scverse in Dec 2025; features match DESeq2 v1.34.0 defaults, Wald test, optional apeGLM shrinkage, categorical and continuous factors https://github.com/scverse/PyDESeq2 [V] | RNA-seq counts DE | `DeseqDataSet(design="~condition", min_replicates=7, n_cpus, low_memory...)` per https://pydeseq2.readthedocs.io/en/stable/api/docstrings/pydeseq2.dds.DeseqDataSet.html [V]. "May see differences in retrieved values" vs R [V]. Wald only, no LRT, so multi-group omnibus tests are not available |
| inmoose | 0.9.1, 2026-01-21, GPL-3.0-or-later; "partial port" of limma (lmFit, contrasts_fit, eBayes, topTable, squeezeVar...), plus edgeR, DESeq2, ComBat, ComBat-Seq https://inmoose.readthedocs.io/en/latest/ [V]; paper doi:10.1038/s41598-025-03376-y (as cited on that page) | limma-equivalent for arrays; pyComBat | GPL: fine for internal use, matters if we ever distribute the app (owner/legal question) |
| pylimma | 0.2.0, GPL-3.0-or-later, "Python port of R limma" [V PyPI JSON]; only 2 releases | alternative to inmoose | young; do not adopt without a numerical comparison against R limma output |
| statsmodels | 0.15.0, BSD-3 [V]; `multipletests(method="fdr_bh")` (U: name from memory) | BH FDR, OLS, covariate models | |
| scipy / scikit-learn | BSD (versions not checked) | Mann-Whitney, Welch t, Spearman, PCA | |
| lifelines | 0.30.3, 2026-03-05, MIT, py>=3.11 [V] | Kaplan-Meier, log-rank, Cox PH | |
| pyComBat (in inmoose) | see inmoose | batch correction ONLY for visualisation/QC, never to "fix" group-confounded batches | |

### 1.2.3 Openly downloadable human brain cohorts (existence and size checked via GEO esummary 2026-10-29 [V]; group labels NOT yet inspected unless stated)
| Disease / region | Series | Type, n | Note |
|---|---|---|---|
| AD, multi-region | GSE5281 (161 arrays), GSE48350 (253 arrays; label codes need legend, 4 regions per individual [V]), GSE33000 (624, prefrontal cortex), GSE44770 (230), GSE118553 (401), GSE1297 (31) | Affymetrix-type arrays (platform not checked) | repeated measures per donor in GSE48350 |
| AD RNA-seq | GSE125583 (289, fusiform gyrus), GSE159699 (30) | RNA-seq | |
| PD substantia nigra | GSE7621 (25; labels "Old Control"/"Parkinson's Disease" in an unnamed line [V]), GSE20141 (18, laser-dissected neurons), GSE8397 (94) | arrays | small n: exploratory only |
| PD prefrontal | GSE68719 (73) | RNA-seq | |
| HD | GSE64810 (69, BA9), GSE3790 (404 arrays) | | |
| ALS / FTD | GSE124439 (176, cortex), GSE153960 (1838, NYGC-derived; listed on GEO but whether raw reads are controlled elsewhere is (U)) | RNA-seq | check data-use text before use |
| Single-nucleus AD | GSE174367 (230) | snRNA/ATAC | agent 9 |
Each accession is a candidate only; the tool, not this list, decides usability after QC.

## 1.3 PROPOSED TOOL LIST (agent 5): complete analysis menu
Conventions: `gene` is always a resolved HGNC ID (`^HGNC:\d{1,6}$`); `dataset_id` is a handle created by a fetch tool (`^ds_[0-9a-f]{12}$`); `group_set_id` is a confirmed grouping (`^gs_[0-9a-f]{12}$`). The model cannot supply raw URLs, file paths, formulas or code. Species is fixed to human. Evidence tier of every DE/survival/correlation result: `database` (re-analysis of curated public data; provenance records `derived_by=bioagents-pipeline`, tool versions, data version). Whether such derived statistics should instead have their own tier is open question Q1.

| # | Tool | Inputs and allowed values | Outputs | Tier |
|---|---|---|---|---|
| T1 | `resolve_gene` | `query` str 1-64 chars `[A-Za-z0-9._:-]`; (human only) | `hgnc_id`, approved symbol, previous symbols, aliases, `ensembl_gene_id` (unversioned), `entrez_id`, per-source symbol map (`gtex`, `gdc`, `geo_platform`), `ambiguous` bool, up to 5 candidates. Ambiguous or HGNC/MyGene disagreement => stop and ask | database |
| T2 | `search_geo_series` | `disease_terms` 1-3 strings (<=40 chars); `data_kind` in {`rnaseq`,`microarray`,`either`}; `tissue_terms` 0-3 strings; `max_results` 1-20 (default 10). Organism, entry type fixed in code | list of {accession, title, n_samples, gdstype, platform, pdat, pubmed_ids, has_ncbi_counts}; marks hits that are cell-line/iPSC/diet studies when title/summary say so | database |
| T3 | `inspect_geo_series` | `accession` `^GSE\d{1,8}$`; optional `platform` `^GPL\d{1,6}$` | handle `dataset_id`; sample table (title, source_name, ALL characteristics as key/value, unnamed lines kept as `_unnamed_k`), distinct value combinations with counts, data availability class {`ncbi_counts`,`series_matrix_values`,`supplementary_only`}, platform(s), SuperSeries flag, repeated-subject hints. Refuses downloads >500 MB gz (proposal) | database |
| T4 | `submit_group_proposal` | `dataset_id`; `case_rule`, `control_rule`, `exclude_rule`: each a list (<=5) of {field, value} that must exist VERBATIM in the observed metadata; `evidence_quotes` list of {field, value, quote <=40 words} each verified verbatim in the cell; `stratify_by` optional one of observed fields | Materialised GSM lists, n per group, confounding table (group vs sex/age/region/batch/platform), repeated-subject flag, `needs_human` flag (always true in v1), `proposal_hash`. Status `proposed`. NOT a result. Confirmation happens only in the UI/harness (never a model-callable tool) | database |
| T5 | `run_qc` | `dataset_id`, `group_set_id` | QC report (checks in 1.5); `blocking` and `warning` flags; stats tools refuse if `blocking` non-empty | database |
| T6 | `de_rnaseq_counts` (PyDESeq2) | `dataset_id`, `group_set_id`, `gene`; `covariates` subset (<=3) of {`sex`,`age`,`batch`,`rin`,`pmi`,`brain_region`}, each must be present, non-constant and not collinear with group; `alpha` in {0.01,0.05,0.1} default 0.05; `lfc_shrinkage` bool default false. Fixed in code: contrast case vs control, count filter, `fit_type`, seeds | n_case, n_control (post-QC), log2FC + SE + 95% CI, Wald stat, p, BH-adjusted p across ALL tested genes, baseMean, rank of gene among tested genes, covariates used, library versions | database |
| T7 | `de_array_limma` | as T6 minus `lfc_shrinkage`; plus `probe_collapse` in {`max_mean`,`median`} default `max_mean` | same fields (limma logFC, moderated t, P, adj.P) ; error if gene not on platform ("not measured", never "not DE") | database |
| T8 | `de_rank_test` (Wilcoxon / Mann-Whitney) | `dataset_id`, `group_set_id`, `gene`, `scale` in {`log_cpm`,`log_tpm`,`log_intensity`}, `alpha` as above. Requires n>=8 per group | median difference on log2 scale, AUC (= rank-biserial/2+0.5), p, BH-adjusted p over all genes; no covariates (use T6/T7 if covariates needed) | database |
| T9 | `gtex_expression` | `gene`; `dataset` in {`gtex_v10`,`gtex_v8`} default `gtex_v10`; `tissues` list (<=13) from the verified brain list or `brain_all`; `stratify_by` in {`none`,`sex`,`age_bracket`} | per tissue: n, median TPM, IQR; with stratify: Mann-Whitney / Kruskal-Wallis, BH across tissues x strata; always labelled "healthy post-mortem donors, not disease" | database |
| T10 | `tcga_tumor_vs_normal` | `project` from an allow-list built at start-up from GDC `/projects`; `gene`; `alpha`. Sample types fixed {Primary Tumor, Solid Tissue Normal}; needs >=5 normals else refuse | PyDESeq2 result as T6 plus n tumour/normal and GDC data release; note: TCGA brain projects are tumours (GBM, LGG) so relevance to neurodegeneration is limited | database |
| T11 | `tcga_survival` | `project`, `gene`, `split` in {`median`,`tertile`,`continuous`}, `covariates` subset of {`age`,`sex`}, endpoint fixed overall survival | n, events, HR + 95% CI, log-rank p, proportional-hazards check result. Refuses if events <10 or events < 10 per covariate | database |
| T12 | `correlate` | `dataset_id`, optional `group_set_id`, `gene_a`, `gene_b` or `covariate` in {`age`,`rin`,`pmi`}, `within` in {`all`,`case`,`control`}; method fixed Spearman; n>=20 | rho, 95% bootstrap CI (1000 resamples, fixed seed), p, BH across this run's ledger | database |
| T13 | `combine_results` | 2-10 prior result IDs for the same gene, same tissue/region and same disease definition | inverse-variance random-effects pooled log2FC, 95% CI, I-squared, per-study table. Never pools raw matrices across studies | database |
| T14 | `show_ledger` | none | every dataset/test tried this session, including nulls and refusals (stops cherry-picking: "k tested, m significant") | database |

Not on the menu (by design): arbitrary formulas, free-form code, cross-study pooling of raw data, ComBat to rescue confounded designs, GSEA/enrichment (belongs to agent 13).

## 1.4 RAG role
Before: retrieve dossier chunks and literature for gene X and disease Y (known direction of effect, tissue/cell-type context, known confounders such as cell-type composition in post-mortem brain) so T2/T3 choices (tissue, platform) are informed, and retrieve the dataset's own paper abstract (via `pubmed_ids`) to understand groups and design. Retrieve method-choice notes (this file's guidance) before the reasoning model picks T6 vs T7 vs T8. After: retrieve prior dossier findings for the same gene/disease and show agreement or conflict; any claim citing literature must carry chunk IDs that code checks (rule 5). Computed numbers are cited to the tool result ID, not to a literature chunk.

## 1.5 Failure modes and code-level guards
Messiness of GEO metadata and the group-proposal flow:
1. Code parses `!Sample_characteristics_ch1` lines into key/value pairs (keeps unnamed lines), title, source_name and the series `overall_design`.
2. The LLM sees only the distinct value combinations (small), proposes rules (T4); code rejects any field/value not observed and any quote not verbatim.
3. Code builds groups and flags: duplicated subject IDs, several regions per donor, disease codes without a legend in the metadata (e.g. "AA"), mixed platforms, more than 2 diagnosis levels, group/batch collinearity.
4. A human sees the table, quotes and flags and confirms; the confirmation stores `proposal_hash` + `data_hash`; every stats tool recomputes both and refuses on mismatch. Any later edit invalidates. Proposal, confirmation and who confirmed are logged (rule 6).

| Failure mode | Guard |
|---|---|
| Gene rename / alias / paralog (GBA vs GBA1; MyGene returns 2 Ensembl IDs) | T1 mandatory; per-source symbol map; empty GTEx/GDC/platform lookup => "gene not found in this source under symbol S / ID I", never "not expressed" |
| Wrong GENCODE version for GTEx ID | fetch gene via `/reference/gene` with the dataset's `gencodeVersion` first; assert non-empty `data` |
| Gene absent on array platform / filtered for low counts | return `not_measured` / `not_testable` with reason; never p=NA treated as null |
| Wrong data scale (counts vs TPM vs log vs raw intensity) | detect: non-negative integers => counts; max <~30 => log2; else raw intensity => log2(x+offset) with flag. GEO2R uses the same auto-detect idea https://www.ncbi.nlm.nih.gov/geo/info/geo2r.html [V]. T6 refuses non-integers |
| Mixed data types in one series (RNA-seq + RIP-seq, several tissues, several platforms) | `inspect` lists them; require stratify or exclusion in T4; GEO2R warns the same [V] |
| Pseudoreplication / repeated donors (GSE48350 style) | detect duplicated subject IDs; v1 options: restrict to ONE region per donor via `stratify_by`, or refuse. No mixed models on the menu in v1 |
| Group/batch or group/sex/age confounding | Cramer's V and standardised difference table; block if V>=0.8 for batch, warn if >=0.5; covariate allowed only if not collinear (thresholds are our proposals) |
| Brain cell-type composition shifts (neuron loss in AD/PD/HD/ALS) mimic "DE" | report neuronal/glial marker ratios (e.g. RBFOX3, GFAP, MBP, AIF1) by group; warn if group means differ strongly; narrative must say "may reflect composition" |
| Post-mortem covariates | require RIN, PMI, age, sex when present in metadata; warn when absent (do not impute) |
| Sample label swaps | sex check: XIST vs Y-gene expression against metadata sex; flag mismatches |
| Outlier / low-quality samples | PCA + sample-correlation outlier flags (flag, never silently drop); library size flags (proposal: <1 M assigned counts or <25% of median) |
| Too few samples | hard floor n>=3 per group to compute anything; label n<6 per group "exploratory, underpowered" (Schurch et al.: at least six replicates, at least twelve to detect all fold changes https://pubmed.ncbi.nlm.nih.gov/27022035/ [V]); Mann-Whitney needs n>=8 (with 3 vs 3 the smallest possible two-sided p is 0.10, arithmetic) |
| Method choice in large cohorts | for large population-level human cohorts DESeq2/edgeR can inflate false positives and Wilcoxon was recommended https://pubmed.ncbi.nlm.nih.gov/35292087/ [V]. Rule proposal: n>=20 per group => run T8 alongside T6 and report disagreement. Threshold is ours, to be reviewed |
| P-value inflation / model misfit | compute genomic-inflation lambda and p-value histogram shape over all genes; flag lambda>1.2 (proposal) |
| Forking paths (asking many datasets until one is significant) | T14 ledger; final report must state k datasets tried |
| Multiple testing | BH over all tested genes inside each dataset (as GEO2R default, BH https://www.ncbi.nlm.nih.gov/geo/info/geo2r.html [V]); across extra genes asked in one run the ledger adds BH |
| Direction flipped | contrast order fixed case vs control in code (GEO2R documents that group order flips the sign [V]) |
| Duplicate samples (SuperSeries / reused GSMs across series) | de-duplicate by GSM; refuse to `combine_results` when sample overlap >0 |
| Species/cell-line/iPSC mislabelled as disease tissue | T2 flags; T4 requires a `tissue` field value; human review |
| Huge download / OOM | size guards in T3; stream and select columns; GTEx bulk read by column subset; cache with checksums |
| Stale/changed remote data | store GEO `Series_last_update_date`, GTEx dataset ID, GDC data release (46.0), Ensembl release (116) in provenance |
| API outage / block | exponential backoff (rule 3), NCBI throttle, cached fallbacks flagged "from cache dated D" |

## 1.6 Cost and compute (laptop)
No cloud needed. Downloads: GEO matrices are typically MB to ~tens of MB (GSE48350 57 MB gz [V]); NCBI counts ~1 MB each [V]; TCGA open STAR files 4.2 MB each, so one TCGA project of ~400 files is ~1.7 GB total [V arithmetic]. GTEx v10 gene_reads is 942 MB gz [V]; as a dense table (19,788 samples x tens of thousands of genes) it is several GB in memory (my arithmetic, not measured) so read per tissue or per column subset, or use the API for medians. PyDESeq2 / limma on <=500 samples x ~20k genes: expected minutes (U, benchmark in the build). LLM cost is small: Haiku for loop steps, Opus only for group proposal on ambiguous metadata and method choice. Laptop RAM/CPU are unknown to me (Q6).

## 1.7 R needed? (Python alternatives)
No R is required for the menu above. R-only gold standards: limma / edgeR / sva / GEOquery / GEO2R. Python substitutes: inmoose or pylimma (GPL-3, partial port, needs numerical check against R on 2-3 reference series before trust), PyDESeq2 (not identical to R, said by its authors [V]), our own series-matrix parser. Optional later: a pinned R container for cross-checks (new dependency, needs owner approval).

## 1.8 Questions the project owner must answer (agent 5)
- Q1. Evidence tier for our own statistical re-analysis of GEO/GTEx/TCGA: `database` with a "derived" flag (proposed) or a new tier?
- Q2. Is human group confirmation required for EVERY run, or only when `needs_human` flags fire? (proposal: every run in v1)
- Q3. Accept the proposed minimums (n>=3 compute, <6 "exploratory", Mann-Whitney >=8, TCGA normals >=5, events >=10) and the QC thresholds, or give your own?
- Q4. Python limma route: depend on GPL-3 inmoose/pylimma (internal use), write a small in-house limma-style moderated t, or fall back to Welch t + BH for arrays? Also leaves open whether the app will ever be distributed.
- Q5. Repeated measures (several regions per donor): refuse in v1 (proposed), or allow a mixed-model tool later (adds `statsmodels` MixedLM, needs review)?
- Q6. Laptop specification (RAM, CPU cores, OS) and disk budget for caches.
- Q7. Is TCGA (cancer) in scope for a neurodegeneration project, or only GBM/LGG as a comparison? Is GTEx baseline-only use acceptable?
- Q8. Get an NCBI API key (10 req/s) or stay at 3 req/s? Register tool+email with NCBI (policy [V])?
- Q9. GSE153960 and any ALS/FTD series: confirm data-use terms before inclusion; AMP-AD studies excluded entirely (confirm).

---------------------------------------------------------------------
# PART 2. AGENT 8: mRNA / TRANSCRIPT ANALYST
---------------------------------------------------------------------

## 2.1 Purpose in this project
Given a gene (HGNC ID), describe its transcripts: which isoforms exist and which is MANE Select, 5'UTR/CDS/3'UTR lengths and sequences, ORFs and upstream ORFs, codon usage, local RNA secondary structure, predicted microRNA and RNA-binding-protein sites, and tissue isoform expression. Most outputs are predictions: they must be labelled `computational_prediction`, with sequence-derived facts labelled `database`.

## 2.2 Recommended data sources and tools
| Name | What it gives us | Access + URL | Licence / terms | Rate limit | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| Ensembl REST | Gene/transcript lookup (`/lookup/id/ENSG...?expand=1`: 41 transcripts for GBA1, `is_canonical`, biotype, exons, translation), sequence (`/sequence/id/ENST...?type=cdna|cds|protein`), coordinate maps (`/map/cdna/...`) [V live: cDNA fetched, CDS 1611 nt for ENST00000368373] | `https://rest.ensembl.org` ; release 116 [V `/info/software`]; docs https://rest.ensembl.org/documentation/ [V] | Ensembl REST code Apache-2.0 [V GitHub API]; data terms page not read (U) | 55,000 requests/hour (~15/s), `X-RateLimit-*` headers, client should sleep when exceeded https://github.com/Ensembl/ensembl-rest/wiki/Rate-Limits [V] | Service live; GitHub repo `Ensembl/ensembl-rest` ARCHIVED 2026-10-16 (read-only) [V GitHub API]. Watch for announcements; cache aggressively | `httpx`, header `Content-Type: application/json`. The `mane=1` lookup option exists (needs `expand`) but did not return a MANE flag for GBA1 in my test [V], so do not rely on it |
| NCBI MANE | MANE Select / Plus Clinical transcript per gene: summary TSV, Ensembl and RefSeq GTF/FASTA | `https://ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/current/` v1.5 (2025-12-04); summary columns incl. NCBI GeneID, Ensembl gene, HGNC ID, RefSeq NM_, Ensembl ENST, status [V] | NCBI public data | polite | Yes (versioned) | Download once, index by HGNC ID; choose default transcript from it |
| NCBI Datasets / Gene | RefSeq gene records (`/datasets/v2/gene/id/2629` returned symbol, HGNC ID, Ensembl IDs, OMIM, UniProt) | `https://api.ncbi.nlm.nih.gov/datasets/v2/gene/id/{id}` [V] | NCBI public data | response header `x-ratelimit-limit: 5` [V]; documentation page not found at the URL I tried (U) | Yes | `httpx` |
| ViennaRNA (Python `RNA`) | MFE and partition-function folding, base-pair probabilities | `pip install ViennaRNA` 2.7.2, 2025-12-30, py>=3.8 [V PyPI]; GitHub release v2.7.2, repo active (push 2026-10-29) [V]; docs https://viennarna.readthedocs.io/ [V] | Custom licence: research, educational and commercial use and modification allowed if not redistributed for a fee, credit authors; for inclusion in a commercial product contact the authors [V https://raw.githubusercontent.com/ViennaRNA/ViennaRNA/master/license.txt] | local | Yes | In-process: `RNA.fold_compound(seq)`, `.mfe()` [V that these names exist in docs], windowed folding done by our code |
| TargetScan Human 8.0 | Precomputed conserved/non-conserved miRNA sites and context scores per transcript | Download page `https://www.targetscan.org/cgi-bin/targetscan/data_download.vert80.cgi` titled "TargetScanHuman 8.0" [V]; file `https://www.targetscan.org/vert_80/vert_80_data_download/Conserved_Site_Context_Scores.txt.zip` returned HTTP 200, 18.6 MB via curl [V]; main site is behind an Anubis bot check, so browser-like fetchers fail [V] | Terms not found (U) | (U) | Release date of 8.0 not confirmed (U) | Download once, parse locally; record file hash |
| miRDB v6.0 | Predicted miRNA targets (MirTarget), 5 species | https://mirdb.org/download.html : version 6.0, June 2019, miRBase 22 [V]; citation policy https://mirdb.org/policy.html [V] | Citation requested; no licence text found (U) | n/a | Last release 2019 [V] | Download file; optional second opinion |
| miRBase | Mature miRNA sequences/names, `miRNA.diff`, `miRNA.dead` | `https://mirbase.org/download/CURRENT/` release 23.1 (Sep 2026): 46,603 hairpins, 74,463 mature products; README: "in the public domain" [V] ; `mature.fa` 6.8 MB [V] | Public domain [V] | polite | Yes (23 in 08/2026, 23.1 in 09/2026) [V] | Use for name mapping TargetScan/miRDB (miRBase 22 era) to current names; unmapped names are reported, never dropped silently |
| ENCORI / starBase API | miRNA-target and RBP-target interactions with CLIP-seq support counts | `https://rnasysu.com/encori/api/miRNATarget/?assembly=hg38&geneType=mRNA&miRNA=hsa-miR-34a-5p&clipExpNum=5&...&target=GBA` returned a TSV with header and citation "Nature Methods (2026)" [V] | Terms not found (U) | (U) | Yes (new paper 2026) | `httpx`; experimental CLIP support is more useful than pure prediction; parameters beyond the one tested are (U) |
| GTEx transcript medians | Isoform-level median expression by tissue | `/expression/medianTranscriptExpression` (needs versioned `gencodeId` of the dataset) [V endpoint exists in OpenAPI] | GTEx terms [V] | (U) | Yes | `httpx` |
| Biopython | Parsing, translation, ORFs by own code; CodonAdaptationIndex exists in recent releases (U, docs URL I tried 404) | `pip install biopython` 1.88, 2026-08-06, "Biopython License Agreement" [V PyPI] | | local | Yes | In-process |
| pyensembl | Local Ensembl GTF/FASTA access | 2.32.3, Apache-2.0, 2026-10-24 [V PyPI] | | local | Yes | Optional alternative to REST once GTF is cached |
| RBP motif/CLIP resources: POSTAR3, oRNAment, ATtRACT, RBPmap | RBP binding data/motifs | Not checked in this session (U) | (U) | (U) | (U) | Do not list as available until the owner picks one and we verify it |

## 2.3 PROPOSED TOOL LIST (agent 8)
Inputs always include `gene` (HGNC ID) or `transcript_id` (`^ENST\d{11}$`, unversioned or `.N`). Sequences are fetched by code, never typed by the model, except `fold_rna` which also accepts a transcript region.
| # | Tool | Inputs and allowed values | Outputs | Tier |
|---|---|---|---|---|
| M1 | `list_transcripts` | `gene`; `protein_coding_only` bool (default true) | transcripts: ENST, RefSeq NM_ (if mapped), biotype, length, canonical flag, MANE Select / Plus Clinical flag (from MANE file), CDS length, number of exons; Ensembl release | database |
| M2 | `get_transcript_regions` | `transcript_id`; `regions` subset of {`5utr`,`cds`,`3utr`,`cdna`,`protein`} | lengths always; sequence only when `return_sequence=true` and length <=5000 nt; UTRs derived from cDNA vs CDS and checked by translating CDS == Ensembl protein (else error); GC% | database |
| M3 | `find_orfs` | `transcript_id`; `region` in {`5utr`,`cdna`}; `min_aa` 10-100 (default 10); `start_codons` in {`ATG`,`ATG+near-cognate`}; `strand` fixed `+` | list of ORFs (start, end, length aa, frame, Kozak context score, in-frame with main CDS or not), uORF count and positions | computational_prediction |
| M4 | `codon_usage` | `transcript_id`; `reference` in {`mane_cds_set`, `brain_expressed_set` (U, would need extra data)} | codon counts, RSCU, GC3, CAI relative to chosen reference (own code; reference built once from MANE CDS) ; no claim about translation efficiency | database (counts) / computational_prediction (CAI interpretation) |
| M5 | `fold_rna` | `transcript_id`, `region` in {`5utr`,`3utr`,`cds_window`}, `start`/`end` within region, window <=800 nt, `mode` in {`mfe`,`partition`}; temperature fixed 37 C | dot-bracket, MFE kcal/mol, (partition) base-pair probabilities summary, ensemble diversity; label "in vitro-style thermodynamic prediction, no protein/cell context" | computational_prediction |
| M6 | `mirna_sites` | `transcript_id`, `source` in {`targetscan8`,`mirdb6`,`encori_clip`}; `min_score` bounded per source; `top_n` 1-50 | sites with miRNA name mapped to miRBase 23.1 (+ original name), position in 3'UTR, score, support counts (CLIP experiments for ENCORI); unmapped names listed | computational_prediction (ENCORI CLIP-supported rows: database, flagged) |
| M7 | `rbp_sites` | `gene`, `source` fixed to the chosen resource (open Q), `top_n` 1-50 | RBP, region, support | computational_prediction / database as per source |
| M8 | `isoform_expression_gtex` | `gene`, `dataset` {`gtex_v10`,`gtex_v8`}, `tissues` list (<=13) | median transcript TPM per tissue, n samples, isoform fraction; labelled healthy donors | database |
| M9 | `compare_isoforms` | `transcript_ids` 2-6 | differences in exon structure, UTR lengths, CDS/protein changes (alignment of protein sequences) | database |
Out of scope for v1: long-read isoform discovery from raw data, RNA-seq read-level splicing quantification, APA (poly-A site) calling, translation efficiency claims.

## 2.4 RAG role
Before tool use: retrieve what the literature says about the gene's known isoforms, UTR variants and regulators (e.g. disease-linked 3'UTR/5'UTR variants, known miRNA regulators) so the tool plan targets real questions. After: compare predicted miRNA sites or uORFs against literature-reported regulation and say "predicted, not shown" unless a cited chunk reports experimental validation. Never retrieve a prediction as if it were literature.

## 2.5 Failure modes and guards
| Failure | Guard |
|---|---|
| Ensembl transcript versions change; MANE and RefSeq/Ensembl mapping drift | store release (116) and MANE version (1.5) in provenance; resolve by versionless ID then report version |
| UTR derivation wrong (CDS not found in cDNA, selenoproteins, non-ATG start) | translate CDS and compare to Ensembl protein; mismatch => error; non-canonical start flagged |
| Picking a non-representative isoform | default to MANE Select; report how many protein-coding isoforms exist and let the user choose |
| MFE over-trust; long sequences | window cap 800 nt; wording "predicted structure"; report ensemble diversity; no experimental claim |
| miRNA predictions have many false positives and depend on miRBase version | show source+version, require support counts where available, map names to miRBase 23.1 and list unmapped (the 23 release deleted 1078 mature entries [V]); never state a miRNA "regulates" the gene from a prediction |
| uORF/ORF calls without ribosome evidence | tier `computational_prediction`; only report ORFs >= `min_aa`; wording "candidate" |
| Codon usage bias from GC content / expression-level confounds | report GC3 next to CAI; reference set documented |
| Different gene models across sources (GTEx GENCODE v26/v39 vs Ensembl 116) | `gene_model_version` in every output; join on versionless ENSG only after checking biotype/coordinates |
| Bot-protected downloads (TargetScan Anubis) | one-time manual/curl download with checksum; no scraping at run time |
| API outage | cache; Ensembl 15 req/s ceiling [V]; backoff |

## 2.6 Cost and compute
Laptop only. ViennaRNA folding of <=800 nt windows is seconds; partition function slower but fine at this size (U, measure in build). Local files: MANE GTF/FASTA ~tens of MB [V sizes: Ensembl RNA fasta 22 MB, GTF 8.2 MB]; TargetScan context scores 18.6 MB zip [V]. Ensembl REST calls are free.

## 2.7 Questions for the owner (agent 8)
- Q10. Which RBP resource do you want (ENCORI, POSTAR3, oRNAment, ATtRACT)? I did not verify any licence except that ENCORI's API answers.
- Q11. May we rely on ViennaRNA's custom licence (no redistribution for a fee, contact authors for commercial products)?
- Q12. TargetScan and miRDB terms of use were not found: OK to use for internal research only until verified?
- Q13. Is the Ensembl REST repo archival a concern? Alternative is a local GTF/FASTA (pyensembl) which we would build from cached releases.
- Q14. Should M5/M3 outputs be stored in the gene dossier at all (low value, high risk of over-reading)?

---------------------------------------------------------------------
# PART 3. AGENT 9: SINGLE-CELL ANALYST
---------------------------------------------------------------------

## 3.1 Purpose in this project
Load public single-cell/nucleus data (brain focus), run QC, clustering and annotation, report gene expression by cell type, and run donor-level (pseudobulk) disease-vs-control tests. It re-analyses data; it does not train big models in v1.

## 3.2 Recommended data sources and tools
| Name | What it gives us | Access + URL | Licence / terms | Rate limit | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| CELLxGENE Discover Curation API | Collection and dataset metadata (404 public collections listed; datasets carry cell_count, tissue, disease, assay, donor_id, sex) | `https://api.cellxgene.cziscience.com/curation/v1/collections` [V]; e.g. SEA-AD collection `1ca90a2d-2943-483d-b678-b809bf464c30`, 50 datasets [V] | Per-dataset licence: not exposed in the listing fields I saw [V]; the AWS registry page says "check dataset licenses" [V]; blanket CC BY 4.0 claim comes from a search summary only (U) | (U) | Yes | `httpx` for discovery |
| CELLxGENE Census (`cellxgene-census`) | Cell-based slicing of all CELLxGENE human/mouse data into AnnData | PyPI 1.18.0, 2026-06-24, MIT, py>=3.10 [V]; docs https://chanzuckerberg.github.io/cellxgene-census/ [V]; `release.json` shows `stable` (LTS) 2025-11-08 and `latest` 2025-11-17 [V]; docs promise LTS every 6 months, kept >=5 years, weekly builds without permanence guarantee [V] | see above | cloud-hosted TileDB-SOMA; (U) | Code active; no new LTS in ~11 months (watch) [V] | Slice with `obs_value_filter` on tissue/disease/cell type, `is_primary_data=True` (duplicates across datasets exist [V]); needs `tiledbsoma` (2.3.0, MIT [V]); pin the LTS release |
| SEA-AD (Allen) | snRNA-seq/ATAC from 84 aged donors (donor count from search summary, U), neuropathology; open S3 bucket | `aws s3 ls --no-sign-request s3://sea-ad-single-cell-profiling/` and anonymous HTTPS listing worked [V]; registry https://registry.opendata.aws/allen-sea-ad-atlas/ [V] | Allen Institute terms https://alleninstitute.org/legal/terms-use/ : use "must be noncommercial" unless agreed in writing [V] | n/a | Update frequency annually [V]; Allen Brain Map page shows a notice "under review for potential modification" [V] | `boto3` unsigned or HTTPS; or the CELLxGENE copy |
| SEA-AD IAC (reprocessed) | harmonised AD/ADRD single-cell | https://registry.opendata.aws/sea-ad-iac/ [V page exists]; licence points to AD Knowledge Portal acknowledgement page [V] | Likely controlled/DUC (search summary) (U) | | | EXCLUDED until checked |
| Other brain sets inside CELLxGENE | Collections whose names I saw [V]: "Molecular characterization of selectively vulnerable neurons in Alzheimer's Disease" (12 datasets, entorhinal + SFG), "Single-soma transcriptomics of tangle-bearing neurons in Alzheimer's disease", "Single-cell genomic profiling of human dopamine neurons..." (substantia nigra, normal + Lewy body dementia), "A multi-region single nucleus transcriptomic atlas of Parkinson's disease", "Multi-Region Brain Single-Cell Atlas of Parkinson's Disease and Control Samples" (cerebellum multiome) | via Census | check each dataset's licence (U) | | | Note the SEA-AD disease label is "dementia", not "Alzheimer disease" [V]; pathology staging is in donor metadata, not the ontology |
| GTEx single-nucleus | cell-type expression in several tissues | `/expression/singleNucleusGeneExpression`, `/expression/singleNucleusGeneExpressionSummary` exist in OpenAPI [V] | GTEx terms [V] | (U) | Yes | `httpx`; quick cell-type lookup with no download |
| Allen Human Brain Atlas API | Bulk regional microarray expression of 6 normal donors (U), gene records | `http://api.brain-map.org/api/v2/data/query.json?criteria=model::Gene,...` returned a gene record [V] | Allen terms: noncommercial [V] | (U) | Under-review notice [V] | `httpx`; healthy-brain baseline only |
| ROSMAP / MIT snRNA atlases | very large AD cohorts | Synapse with Data Use Certificate [per search] | Controlled | n/a | n/a | EXCLUDED |
| scanpy | 1.12.5 (2026-10-29), BSD-3, py>=3.12 [V PyPI]; QC, normalisation, HVG, PCA, neighbours, UMAP, Leiden | | | local | Yes (push 2026-10-29) [V] | In-process |
| anndata | 0.13.4 (2026-09-18), BSD-3, py>=3.12 [V] | | | | | |
| scvi-tools | 1.5.2 (2026-10-28), BSD-3, py>=3.12 [V]; CUDA via `pip install scvi-tools[cuda]`, Apple MPS supported; includes `scvi.external.SOLO` (doublets) and `SCAR` (ambient RNA) https://docs.scvi-tools.org/en/stable/ [V] | integration (scVI/scANVI), doublets, ambient | | GPU recommended for >100k cells (U) | Yes | Optional, off by default; needs owner approval for GPU spend |
| decoupler | 2.3.1, BSD-3, py>=3.12 [V] | pseudobulk helpers, enrichment | | | | |
| celltypist | 1.7.1 (2025-06-25) [V]; model licences (U) | automatic annotation | | | | optional |
| leidenalg | 0.12.0, GPL-3.0-or-later [V] | clustering backend | | | | GPL note as for inmoose; harmonypy 2.1.0 also GPL-3 [V] |
| scrublet | 0.2.3, last release 2020-12-29 [V] | stale; prefer SOLO | | | | |
| PyDESeq2 | see 1.2.2 | pseudobulk DE | scverse best-practice guidance https://www.sc-best-practices.org/conditions/differential-gene-expression/ [V] | | | |
R-only items: scDblFinder (the best-practices page recommends it for doublets [V]), MAST, Seurat. Python alternatives above; no R needed in v1.

## 3.3 PROPOSED TOOL LIST (agent 9)
Group labels for disease come from curated ontology fields (less messy than GEO) but still go through the same confirmation display; the model cannot supply arbitrary filter strings.
| # | Tool | Inputs and allowed values | Outputs | Tier |
|---|---|---|---|---|
| S1 | `find_sc_datasets` | `tissue` from allow-list (e.g. `cerebral cortex`, `substantia nigra`, `hippocampus`, `spinal cord`, `cerebellum`, `entorhinal cortex`), `disease` allow-list (`Alzheimer disease`, `Parkinson disease`, `dementia`, `amyotrophic lateral sclerosis`, `Huntington disease`, `normal`), `max_results` 1-20 | collections/datasets with cell counts, donors, assay, licence field if present (else "unknown"), controlled/open flag | database |
| S2 | `load_sc_slice` | `source` in {`census`,`sea_ad_s3`}; `dataset_ids` <=5; `max_cells` 1000-200000 (laptop default 100000, random seeded subsample stratified by donor); `genes` list <=2000 or `all_hvg` | handle `adata_id`; n cells/genes/donors; raw counts layer confirmed | database |
| S3 | `sc_qc_report` | `adata_id`; `nmads` 3-5 default 5; `mt_pct_cutoff` 5-20 default 8 | metrics per donor: counts, genes, mito %, ribosomal %, doublet score (SOLO), ambient flag; proposed filters. Defaults follow the scverse tutorial: outliers at 5 MADs for counts/genes/top-20-gene fraction, and mito flagged only above both 3 MADs and 8% https://www.sc-best-practices.org/preprocessing-visualization/quality-control/ [V]. Note snRNA-seq has low mito by design | database |
| S4 | `sc_filter_normalize` | `adata_id`, filters accepted from S3 or custom within bounds (min_genes 100-1000, max_mito 5-30), `n_hvg` 1000-5000 | new handle; n cells removed per reason per donor | database |
| S5 | `sc_cluster` | `adata_id`; `n_pcs` 10-50; `n_neighbors` 10-50; `resolution` 0.1-2.0; `integrate` in {`none`,`harmony`,`scvi`}; seed fixed | cluster labels, silhouette/stability summary across 3 seeds, cluster x donor table (flag clusters dominated by one donor) | computational_prediction |
| S6 | `sc_annotate` | `adata_id`, `method` in {`author_labels`,`marker_scores`,`celltypist`}; marker set from a curated brain allow-list (excitatory/inhibitory neurons, astrocytes, oligodendrocytes, OPCs, microglia, endothelial, dopaminergic neurons in SN) | label per cluster with score and top markers; `author_labels` are `database`, others are predictions; unknown allowed | author labels: database; others: computational_prediction |
| S7 | `gene_by_celltype` | `adata_id`, `gene` (HGNC), `groupby` in {`cell_type`,`donor_disease`} | % cells expressing, mean log expression, n cells and donors per group | database |
| S8 | `sc_pseudobulk_de` | `adata_id`, `cell_type` (one), `gene`, `case`/`control` from ontology values present, `covariates` subset of {`sex`,`age`,`batch`} ; requires >=4 donors per group and >=20 cells per donor-cell-type (our proposals); method PyDESeq2 on summed counts | donor-level log2FC, SE, CI, adj. p over all genes, n donors per group, n cells | database |
| S9 | `sc_export_summary` | `adata_id` | JSON of all parameters, versions, seeds for the dossier curator | database |
Out of v1: cell-level DE (Wilcoxon on cells), trajectory, cell-cell communication, spatial, CNN/foundation-model embeddings.

## 3.4 RAG role
Before: retrieve literature on which cell types matter for the gene and disease (e.g. microglial states in AD, dopaminergic neuron vulnerability in PD) to choose dataset, tissue and annotation markers, and retrieve known markers for allowed cell types. After: compare cell-type findings with published ones; any cell-type-specific claim about a gene needs both our tool result and a cited chunk for the interpretation.

## 3.5 Failure modes and guards
| Failure | Guard |
|---|---|
| Pseudoreplication: cells treated as independent replicates inflate false positives (Squair et al. 2021, as summarised on the scverse best-practices page [V]) | Only S8 (donor-level) offers disease tests; no cell-level DE tool |
| Too few donors | min donors per group enforced; report n donors always |
| Donor/batch dominates clusters, or integration removes real disease signal | cluster x donor table; compare results with and without integration; never integrate with disease as batch |
| Doublets, ambient RNA, low-quality nuclei | SOLO/SCAR in scvi-tools [V names], MAD filters; warn if >20% cells filtered in a donor |
| Annotation over-trust | tier `computational_prediction`, confidence and top markers shown, "unknown" allowed, author labels preferred when present |
| Census duplicates cells across datasets | `is_primary_data=True` filter [V note in docs] |
| Wrong layer (normalised vs raw) | assert integer counts for PyDESeq2; refuse otherwise |
| Disease label coarse ("dementia" for SEA-AD [V]) | show label as-is; do not map to "Alzheimer disease" without a cited donor-level pathology field |
| Post-mortem brain composition changes (neuron loss) | report cell-type proportions per donor; proportions are separate from expression |
| Licence misuse (Allen noncommercial; per-dataset licences) | `licence` field stored with every handle; "unknown" blocks use until owner approves |
| Availability change (Allen "under review" notice [V]; Census LTS cadence) | cache downloaded slices with checksums and release IDs; fail with a clear message |
| Memory: 1.38 M-cell SEA-AD dataset [V cell_count] | hard `max_cells` cap, backed AnnData where possible, stratified subsample documented |
| Seeds/non-determinism | fixed seeds, versions recorded |

## 3.6 Cost and compute
Laptop: slices up to ~100k cells are plausible on 16 GB RAM (U, my estimate; not measured and RAM unknown). Larger work, scVI/scANVI training or integration of >200k cells, needs GPU: cloud GPU provider is not chosen, so no spend without approval. Downloads can be large (SEA-AD per-region files; no sizes checked). LLM cost small.

## 3.7 Questions for the owner (agent 9)
- Q15. Which datasets first: SEA-AD (noncommercial terms) or Census-hosted PD/AD collections? Is "noncommercial research" acceptable for this project's intended use?
- Q16. Is GPU/scvi-tools allowed in v1 (new dependency, possible cloud spend) or CPU-only scanpy + harmony?
- Q17. GPL libraries (leidenalg, harmonypy, inmoose): acceptable for internal use? Any plan to distribute?
- Q18. Cell cap for the laptop (default 100k)? Disk budget for cached slices?
- Q19. Confirm exclusion of ROSMAP / SEA-AD IAC / Synapse sources.

---------------------------------------------------------------------
# VERIFIED vs UNVERIFIED
---------------------------------------------------------------------
| Claim | Status | Evidence / what is missing |
|---|---|---|
| E-utilities limits (3/s, 10/s with key), tool+email registration, off-peak guidance | Verified | https://www.ncbi.nlm.nih.gov/books/NBK25497/ |
| `db=gds` esearch/esummary fields and filters (`rnaseq counts[Filter]` etc.) | Verified (live calls) | eutils calls 2026-10-29 |
| GEO terms ("no restrictions", submitter rights possible) | Verified | https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html |
| NCBI counts URL pattern works for a series that has them | Verified for GSE164073; 404 for two without | download URL; rnaseqcounts help page itself not fetchable (blocked), details taken from search summary = unverified |
| GEOparse version/licence/maintenance | Verified | PyPI JSON, GitHub API |
| GEO metadata messiness examples (GSE7621, GSE48350) | Verified | series_matrix files read |
| GTEx API endpoints, datasets, sample counts, GBA1 empty result, sample TPM array without IDs | Verified | live calls + openapi.json |
| GTEx licence (acknowledgement) | Verified | https://gtexportal.org/home/license |
| GTEx API rate limit | Unverified | no documentation read |
| GTEx bulk file sizes/URLs | Verified | HTTP HEAD, bucket listing |
| GDC status, open-access file format, STAR counts columns, GENCODE v36, project counts, field-name mapping | Verified | live calls |
| GDC open data needs no auth | Verified | https://gdc.cancer.gov/access-data/data-access-processes-and-tools |
| GDC rate limits, data-use/publication policy | Unverified | not found in pages read |
| HGNC GBA/GBA1 behaviour | Verified | live calls; HGNC licence and rate limit unverified |
| MyGene.info behaviour, per-source licences, client staleness | Verified | live calls, `/v3/metadata`, PyPI, GitHub; rate limits unverified |
| PyDESeq2 facts (version, MIT, scverse maintenance, features, signature) | Verified | GitHub README, docs, PyPI |
| inmoose / pylimma / lifelines / statsmodels / scanpy / anndata / scvi-tools / decoupler / cellxgene-census / tiledbsoma / ViennaRNA / pyensembl / biopython / leidenalg / harmonypy / scrublet / celltypist versions and licences | Verified | PyPI JSON 2026-10-29 |
| `statsmodels multipletests`, lifelines PH-test function name, Biopython CodonAdaptationIndex, `RNA.fold_compound().mfe()` call details | Unverified (names from memory; ViennaRNA fold_compound seen in docs) | check at build time |
| Ensembl REST limits, release 116, sequence/lookup endpoints, repo archived | Verified | wiki page, live calls, GitHub API |
| Ensembl data terms, `mane=1` returning flags | Unverified / not observed | |
| MANE v1.5 files | Verified | FTP listing |
| NCBI Datasets API, rate header = 5 | Header observed; official doc page not found | |
| ViennaRNA licence text | Verified | raw license.txt |
| TargetScan 8.0 file download works; licence, release date | File verified; terms and date unverified | |
| miRDB v6.0 (June 2019, miRBase 22), citation policy; no licence found | Verified / unverified licence | |
| miRBase 23.1 facts, public domain | Verified | README |
| ENCORI API responds | Verified one query; terms and other parameters unverified | |
| RBP resources POSTAR3, oRNAment, ATtRACT, RBPmap | Unverified | not checked |
| CELLxGENE curation API content, SEA-AD collection, brain collections | Verified | live API |
| Census release cadence statement; `release.json` values; MIT licence of code | Verified | docs, release.json, GitHub API |
| CELLxGENE data licence (CC BY 4.0 for Census) | Unverified | search summary only; registry says check each dataset |
| SEA-AD open bucket and Allen noncommercial terms; "under review" notice | Verified | registry page, bucket listing, terms page, brain-map page |
| SEA-AD IAC controlled access | Unverified | search summary |
| ROSMAP requires Synapse DUC | Partly verified | search results; Synapse page not read. MSBB/Mayo access classes unverified |
| Allen Human Brain Atlas API works | Verified one query; donor count and rate limit unverified | |
| Human Protein Atlas licence | Unverified | page text did not include it; not recommended in this file |
| ARCHS4 licence, current size | Unverified | |
| Schurch (6 / 12 replicates) and Li 2022 (Wilcoxon for large samples) recommendations | Verified (abstract snippets) | PubMed links above; the exact "large sample" threshold unverified |
| scverse QC thresholds (5 MAD; mito 3 MAD + 8%), pseudoreplication statement | Verified | sc-best-practices pages |
| All numeric thresholds in tool menus (n>=3/6/8/20, Cramer's V 0.8/0.5, lambda 1.2, events>=10, caps, window 800 nt) | OUR PROPOSALS, not sourced | owner/statistician review |
| Laptop timing and memory estimates | Unverified | no benchmark run, laptop spec unknown |
