# Research 04: agents 12 (targets), 13 (pathways/networks), 14 (clinical trials), 16 (patents)

Researched 2026-10-29/30. Marker **(V)** = confirmed on a live page or by a live call that day (URL beside it); **(U)** = not confirmed, treat as unknown. Things marked "our design" are proposals, not facts about any API. No application code was written. Every tool result must carry provenance (source, release/version, parameters, timestamp) per CLAUDE.md.

## 0. Cross-cutting findings (read first)

- Every source here is a **moving target**: Open Targets 26.09 (24 Sep 2026), STRING 12.5 (since 29 Sep 2026), Reactome 98, ClinicalTrials.gov API 2.0.5 with data timestamp 2026-10-29 (all V, URLs below). Store the version string with every finding and pin it in dossier chunks.
- **Schema drift is real.** Open Targets removed `Target.knownDrugs` (now `drugAndClinicalCandidates`) and split the `target` dataset in 26.09 (V: live introspection of api.platform.opentargets.org, release notes https://platform-docs.opentargets.org/release-notes). Guard: a daily contract test that runs one fixed query per tool and fails loudly on a GraphQL `errors` array. Never let the LLM write raw GraphQL; tools use fixed, reviewed query strings.
- **Stable IDs only:** Ensembl gene ID (Open Targets) as the dossier key, with HGNC symbol as a label. Symbol drift is a verified trap: STRING resolved query `GBA1` to preferredName `GBA` (V, live call to string-db.org/api/json/get_string_ids, 2026-10-30).
- **Absence is not evidence.** Verified example: Open Targets 26.09 returns `drugAndClinicalCandidates.count = 0` and "Advanced Clinical: false" for LRRK2 (ENSG00000188906), while ClinicalTrials.gov lists a Phase 3 and a Phase 2 trial of BIIB122 (NCT05418673 terminated "Sponsor Decision", NCT06602193 active, not recruiting) (V, live calls 2026-10-30). Any "no clinical precedence" statement must come from two sources (agents 12 and 14) and say which were checked.
- Tier rule (our design): raw fields copied from a database = `database`; anything we compute (composite scores, ranks, LLM classifications of free text) = `computational_prediction`; only cited papers = `literature`. None of the four agents produces `literature` itself; it comes from RAG.
- Disease IDs verified live in Open Targets: Alzheimer disease `MONDO_0004975`, Parkinson disease `MONDO_0005180`, amyotrophic lateral sclerosis `MONDO_0004976`, Huntington disease `MONDO_0007739` (V). Starter-gene Ensembl IDs seen live: APP `ENSG00000142192`, APOE `ENSG00000130203`, LRRK2 `ENSG00000188906` (V); resolve the rest at runtime.

---

## AGENT 12: Target prioritisation

### 1. Purpose
Rank candidate targets for AD/PD/ALS/HD with a transparent, decomposable score built from genetic-association evidence, tractability, clinical precedence and safety. Output feeds the dossier curator (agent 4), the hypothesis critic (18) and the report writer (19). It must never output a single opaque number or say a target is "validated".

### 2. Sources and tools
| Name | Gives us | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| Open Targets Platform GraphQL | per-target / per-disease evidence, association scores by datatype, tractability, safety, constraint, essentiality, mouse phenotypes | POST `https://api.platform.opentargets.org/api/v4/graphql`, no key (V: live call returned apiVersion 26.9.0, dataVersion 26.09; docs https://platform-docs.opentargets.org/data-access/graphql-api) | Data CC0 1.0; code Apache 2.0 (V https://platform-docs.opentargets.org/licence). Terms of use: no extra restrictions beyond data owners; attribution expected; "any attempt to use ... to a level that prevents ... services to others will result in the use being blocked" (V https://platform-docs.opentargets.org/licence/terms-of-use). Some upstream sources carry own terms (e.g. ChEMBL CC BY-SA 3.0, Human Protein Atlas CC BY-SA 3.0, ClinVar/GWAS Catalog EMBL-EBI terms) (V licence page) | No numeric limit published (U). Response header `gql-complexity` seen (V). Docs say "we discourage repeatedly querying ... one entity at a time" and recommend downloads for multi-target work (V) | Yes, quarterly releases (V release notes) | `requests`/`httpx` POST with fixed query strings, variables only from validated args |
| Open Targets bulk Parquet | whole-release tables: `association_overall_direct/indirect`, `association_by_datatype_*`, `target_prioritisation`, `target_tractability`, `target_safety_event`, `clinical_report`, `evidence_*` | `https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/` (V directory listing); rsync/wget documented https://platform-docs.opentargets.org/data-access/datasets | CC0 as above | none published (U); GCP route "paywalled after 1TB" (V datasets page) | Yes | download once per release, query with DuckDB/pyarrow (post-25.03 Parquet only, V datasets page) |
| Open Targets BigQuery `open-targets-prod` | same tables via SQL | https://platform-docs.opentargets.org/data-access/google-bigquery | CC0; "first 1 TB per month is free" for queries (V) | BigQuery quotas (U) | Yes | only if a GCP project is approved; Parquet is simpler |
| Pharos / TCRD GraphQL (optional) | Target Development Level Tclin/Tchem/Tbio/Tdark | POST `https://pharos-api.ncats.io/graphql` (V: live call returned LRRK2 tdl=Tchem, fam=Kinase) | **Unknown (U)**: a KG registry snippet says "License CC ..." but I did not read the licence page | unknown (U) | unknown (U) | optional cross-check only after the owner approves a licence read |
| Agora (AD Knowledge Portal, Sage) (optional, AD only) | AD target nominations (`target_nominations`, `total_nominations`), `overall_scores`, omics-change flags | GET `https://agora.adknowledgeportal.org/api/v1/genes/{ENSG}` (V: live call returned fields incl. `target_nominations`, `overall_scores`); no documented public API page found (U) | **Unknown (U)**; undocumented API may change without notice | unknown (U) | Portal described as "fully operational" (search snippet, adknowledgeportal.synapse.org) | optional AD-only evidence source, `database` tier, needs owner approval |

Not used: Open Targets MCP server (https://mcp.platform.opentargets.org/mcp, V docs page) cannot be used by deployed agents per project rules.

### 3. PROPOSED TOOL LIST (agent 12)
| Tool | Inputs (validated) | Outputs | Tier |
|---|---|---|---|
| `ot_release_info` | none | apiVersion, dataVersion, retrieved_at | database |
| `resolve_target` | `query`: str, 1-64 chars, `[A-Za-z0-9_.-]` only; `organism` fixed "human" | Ensembl ID, approved symbol, name, candidates list; error if ambiguous (never auto-pick) | database |
| `resolve_disease` | `query`: str 1-100 chars, or one of enum `AD,PD,ALS,HD` (mapped to the four IDs above) | disease ID + name; for free text return top 5 and require the name to match before use | database |
| `ot_disease_top_targets` | `disease_id` (must be resolved), `page_size` 1-100, `page_index` 0-50, `indirect` bool (default true, matches web UI for disease pages, V associations page), `datatypes` subset enum | rows: target ID, symbol, overall score, per-datatype scores | database |
| `ot_target_disease_evidence` | `ensembl_id` regex `^ENSG\d{11}$`, `disease_id`, `datasources` optional subset, `size` 1-50 | association score + evidence rows (source, score, direction-of-effect if present, literature IDs) | database |
| `ot_target_profile` | `ensembl_id` | tractability buckets per modality, safety events, genetic constraint (LOEUF bin), essentiality flag, mouse phenotype classes, clinical candidate count, release | database |
| `score_targets` (local, no network) | `disease_id`, `ensembl_ids` list 1-50, `weight_profile` enum from config (default `genetics_first`), `exclude_datatypes` optional | per target: each component, missing-data flags, composite, composite rank AND Open Targets overall rank | computational_prediction |
| `ot_bulk_lookup` (local DuckDB over downloaded release) | named query enum (`top_targets_for_disease`, `tractability_for_targets`), params as above | same shapes as above | database |

**Proposed transparent scoring (our design, weights live in config and are reviewed by the owner):**
| Component | Source field | Transform | Default weight |
|---|---|---|---|
| Genetic support | datatype scores `genetic_association` and `genetic_literature` (seen live, V) | max of the two, 0-1 | 0.35 |
| Mechanistic / model support | `affected_pathway`, `animal_model`, `rna_expression` | mean of available | 0.10 |
| Literature | `literature` | capped contribution (see trap below) | 0.05 |
| Clinical precedence | `clinical` datatype; Open Targets stage scale 0.01 (preclinical) to 1.0 (approval/phase IV) (V https://platform-docs.opentargets.org/evidence) | shown but switchable (novel-target mode sets weight 0) | 0.10 |
| Tractability | Open Targets tractability labels (V tractability page) | our mapping: approved/advanced clinical 1.0; structure with ligand or high-quality ligand 0.7; high-quality pocket or high-confidence antibody location 0.5; medium pocket/druggable family 0.3; else 0 | 0.20 |
| Safety penalty (subtract) | safety events, essentiality, LOEUF bin, mouse KO severity, paralogue identity (V target-prioritisation page) | each a documented step; max total -0.20 | -0.20 |
Always display the raw Open Targets overall score and rank beside ours. Open Targets itself says scores "should not be interpreted as a confidence score" and that under-studied diseases produce low scores (V https://platform-docs.opentargets.org/associations).

### 4. RAG role
Before calls: retrieve the gene dossier (prior findings, earlier release versions) and literature chunks on the target's disease mechanism and direction of effect (inhibit vs activate), so the LLM can ask for the right datatype. After calls: retrieve papers for the top-N targets' genetic evidence and any failed-trial reasons; every statement about mechanism or direction must cite a retrieved chunk. Database fields are cited as dossier/database records with release version, not as literature.

### 5. Failure modes and code guards
- Association scores are heuristics; Europe PMC text-mining carries weight 0.2 and a literature-heavy gene (e.g. APOE literature 0.999 live) looks strong regardless of causality (V). Guard: literature weight capped; output always lists datatypes separately.
- Known causal disease genes (APP, PSEN1, PSEN2 top the AD list live, V) are not drug-target recommendations. Guard: `score_targets` output carries a `mendelian_causal_flag` when genetic_literature is high, and the report template says "disease gene" not "target".
- Direction of effect: genetic evidence says nothing about whether to inhibit or activate; Open Targets only assumes direction for some sources (V evidence page). Guard: no "inhibitor/agonist" recommendation without a cited literature chunk.
- Indirect vs direct association: disease pages include descendant terms; RNA expression is not propagated (V). Guard: record `indirect` flag in provenance.
- Missing vs zero: tractability `false` can mean "not assessed". Guard: tri-state (true/false/missing) and never treat missing as 0 in a way that hides it.
- Cancer-derived essentiality (DepMap) is a weak proxy for neurons (V, DepMap is cancer cell lines). Brain penetrance is not in Open Targets at all: flag "BBB not assessed", hand to agent 11.
- Pipeline lag (LRRK2 example above). Guard: cross-check with agent 14 before any "no clinical precedence" claim.
- Release changes shift ranks (26.09 relaxed exome/WGS QC and fixed a LOEUF bug, V release notes). Guard: store release in every result; refuse to compare ranks across releases silently.
- Backtest to catch leakage: recompute ranks of targets of approved AD/PD drugs with `exclude_datatypes=clinical`; if known targets collapse, weights are wrong. Fixed seed-free, deterministic test set committed in `tests/`.

### 6. Cost / compute
Laptop only. GraphQL calls: free; budget about 3 calls per target (profile, evidence, resolve). 50 targets = about 150 calls; at 1 request/second that is under 3 minutes. Bulk release download size: unknown (U), check `du` listing before downloading; DuckDB on Parquet is fine on a laptop. No GPU, no LLM cost beyond the Haiku-level loop.

### 7. Questions for the owner
1. Is the composite score labelled `computational_prediction` (my proposal) or `database`?
2. Approve default weights and the tractability mapping, or supply your own?
3. Use live GraphQL only, or approve a one-time bulk Parquet download (size to be checked) for multi-target ranking?
4. Allow optional Pharos / Agora sources (licences not yet read)? 
5. Do you want a "novel target" mode (clinical weight 0) as default for neurodegeneration?

---

## AGENT 13: Pathway / network context

### 1. Purpose
Give a gene context: Reactome pathways, STRING interaction neighbours, and over-representation / gene-set enrichment for gene lists, plus simple graph metrics (degree, shortest path, communities) via networkx. Outputs are context for hypotheses, never proof of function.

### 2. Sources and tools
| Name | Gives us | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| Reactome Content Service | pathways for a UniProt ID, entity info, DB version | GET `https://reactome.org/ContentService/...` (V: `/data/database/version` returned 98; `/data/mapping/UniProt/P05067/pathways?species=9606` returned pathways); docs https://reactome.org/dev/content-service | Data CC0, code Apache 2.0, illustrations CC BY 4.0 (V https://reactome.org/license) | none published (U) | v98 current, news dated 21 Oct 2026 (V search result, https://reactome.org/about/news) | `httpx` GET |
| Reactome Analysis Service | over-representation analysis with FDR | POST `https://reactome.org/AnalysisService/identifiers/projection?...` with text/plain gene list (V: live call returned pathways with `entities.pValue`, `entities.fdr`; docs https://reactome.org/dev/analysis) | as above | none published (U) | yes | POST; keep returned `token` in provenance |
| STRING API | PPI network, partners, enrichment | `https://string-db.org/api/{json,tsv}/{get_string_ids,network,interaction_partners,enrichment,...}` (V: `/api/json/version` returned 12.5; `/network` returned LRRK2-SNCA score 0.986 with channel scores); docs https://string-db.org/help/api/ | All data CC BY 4.0 incl. API outputs; STRING-incorporated third-party material keeps its own terms; KEGG annotations not available through STRING (V https://string-db.org/cgi/access.pl?footer_active_subpage=licensing and API doc) | "wait one second between each call"; API only for "limited or occasional" access, use downloads for bulk; send `caller_identity`; use version-specific address in production (V API doc) | v12.5 since 29 Sep 2026 (V https://string-db.org/cgi/access) | POST with `caller_identity`, map IDs first |
| STRING downloads | full human network | https://string-db.org download page (not fetched, U) | CC BY 4.0 (V licence page) | n/a | yes | needed if we do many gene lists |
| WikiPathways | community pathways, GMT/GPML | monthly releases, https://www.wikipathways.org/download.html (V); GMT folder `http://data.wikipathways.org/current/gmt/` named on that page (V) but I could not list files (U) | CC0 (V https://www.wikipathways.org/terms.html); **old web service retired** (V same page) | n/a (files) | yes, monthly (V download page) | download Homo sapiens GMT once per month |
| g:Profiler g:GOSt | ORA over GO, Reactome, WikiPathways, KEGG, HPA, HP | POST JSON `/gprofiler/api/gost/profile/` on biit.cs.ut.ee (V docs https://biit.cs.ut.ee/gprofiler/page/apis); PyPI `gprofiler-official` 1.0.0 (V) | **Unknown (U)** (terms page not read; PyPI licence blank) | unknown (U) | yes (data versions endpoint exists, V) | optional second opinion |
| gseapy | local `prerank`, `gsea`, `ssgsea`, `enrichr` | PyPI `gseapy` 1.3.2, released 29 Oct 2026, BSD-3-Clause (V https://pypi.org/project/gseapy/) | BSD-3 for code; each GMT library has its own licence | local; its `enrichr` module calls maayanlab.cloud Enrichr (terms not read, U) | active; repeated correctness fixes (V release notes https://github.com/zqfang/GSEApy/releases: wrong gene order in v1.1.6-1.1.7, FDR scoping, non-reproducible prerank, p-value floors) | use `prerank`/`enrichr` with local GMT files; pin version |
| networkx | graph metrics | PyPI 3.7, BSD-3-Clause, Python >=3.12 (V pypi.org JSON, 2026-09-21 upload) | BSD-3 | local | active | build graph from STRING edges |
| KEGG REST (`rest.kegg.jp`) | pathways | https://www.kegg.jp/kegg/rest/ | **API for academic use by academic users only; non-academic use needs a commercial licence** (V https://www.kegg.jp/kegg/rest/ and https://www.kegg.jp/kegg/legal.html); "limit your API calls up to 3 times per second" (V) | 3/s | yes | **Do not use** unless the owner confirms academic status; STRING and g:Profiler tools must not request KEGG sources |
| MSigDB gene sets (optional) | Hallmark, C2 etc. | https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp | CC BY 4.0 for v2022.1+, but KEGG_LEGACY and BioCarta subsets carry extra restrictions, KEGG_MEDICUS is CC BY-SA 4.0 (V) | n/a | yes | exclude `KEGG_` and `BIOCARTA_` sets by default |

### 3. PROPOSED TOOL LIST (agent 13)
| Tool | Inputs | Outputs | Tier |
|---|---|---|---|
| `reactome_pathways_for_gene` | `uniprot_id` regex `^[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]$|^[OPQ][0-9][A-Z0-9]{3}[0-9]$` (+ isoform suffix optional), `species` fixed 9606 | pathway stIds, names, disease flag, Reactome version | database |
| `reactome_overrepresentation` | `genes` list of 3-500 symbols or UniProt IDs, `include_disease` bool, `fdr_max` 0.001-0.25 (default 0.05), `top_n` 1-50 | pathway, p-value, FDR, entities found/total, not-found list, token, Reactome version | computational_prediction (statistical result on a user list) |
| `string_resolve` | `symbols` list 1-100, species fixed 9606 | stringId, preferredName, input->output mismatch flags | database |
| `string_neighbours` | `ensp_ids` list 1-20, `required_score` 400-1000 (default 700), `limit` 1-50, `network_type` enum `functional|physical` | edges with per-channel scores (experiments, database, textmining...), STRING version | database (scores are STRING's computed confidences, so also state "combined score is not a probability of physical binding") |
| `string_enrichment` | `ensp_ids` 5-500, optional `background_ensp_ids` | enriched terms with FDR | computational_prediction |
| `local_gsea_prerank` | ranked gene file ID from agent 5 output, `gene_sets` enum from approved local GMTs (`reactome`, `wikipathways`, `go_bp`, `hallmark`), `min_size` 5-50, `max_size` 100-1000, `permutations` 100-10000, fixed `seed` | NES, FDR, leading edge, library versions | computational_prediction |
| `network_metrics` | edge list from `string_neighbours` (max 2000 edges), `metric` enum `degree|betweenness|shortest_path|communities` | metric table, graph hash | computational_prediction |

### 4. RAG role
Before: retrieve dossier entries and papers describing known roles of the gene (so the LLM picks sensible gene lists and backgrounds). After: retrieve papers that support or contradict the top pathways; present each pathway claim as "pathway X contains gene Y (Reactome v98)" with `database` tier and separately "papers report ..." with citations. Never state that an enriched pathway "drives" a disease.

### 5. Failure modes and guards
- Symbol/ID drift (GBA1 vs GBA, V). Guard: resolve to stable IDs first, show unmatched inputs, refuse to run if >10% unmapped.
- Wrong background: ORA against the whole genome inflates neuro-relevant terms; if a gene list came from a tissue-restricted assay, the background must be those assayed genes. Guard: `background` required for lists derived from agent 5; Reactome's custom-background support not checked (U), use g:Profiler/gseapy if needed.
- Hub bias and literature bias in STRING: well-studied genes (APP, SNCA) have many text-mined edges. Guard: report per-channel scores, default `required_score` 700, and offer an experiments-only view.
- STRING version differs from Open Targets (OT 26.09 uses STRING 12.0, STRING live is 12.5) (V). Guard: record both; do not mix edges across versions.
- KEGG licence breach through indirect routes (g:Profiler `KEGG` source, MSigDB `KEGG_*`). Guard: allow-list of sources in code.
- gseapy correctness history (V release notes). Guard: pinned version, fixed seed, regression test against a small known result, log library versions.
- Multiple testing and tiny lists. Guard: minimum list size 3 (ORA), report FDR not raw p, flag lists under 10 genes as low power.
- Rate limits: STRING wait 1 s between calls; Reactome unknown, use 1 request/second and cache by (endpoint, params, version).

### 6. Cost / compute
Laptop. API calls are free; STRING at 1 call/second. GSEA with 1000 permutations over a few hundred sets runs in seconds to minutes (U, estimate). No GPU.

### 7. Questions for the owner
1. Confirm KEGG is excluded (your academic/non-academic status decides; I assumed exclude).
2. Is a one-time STRING human-network download acceptable (size not checked, U), or API-only?
3. Use g:Profiler (terms unread) or only Reactome ORA + local gseapy?
4. Which gene-set libraries are approved for `local_gsea_prerank`?

---

## AGENT 14: Clinical trials landscape

### 1. Purpose
Answer "what trials exist for target/drug/disease X, in what phase and status, with which endpoints, and why did they stop", for AD/PD/ALS/HD. Mined facts support target prioritisation (12) and experiment design (17). It reports registry content; it does not judge efficacy.

### 2. Sources and tools
| Name | Gives us | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| ClinicalTrials.gov API v2 | protocol, status, phases, sponsors, outcomes, results, `whyStopped` | GET `https://clinicaltrials.gov/api/v2/studies` and `/studies/{NCT}`; `/version` returned apiVersion 2.0.5, dataTimestamp 2026-10-29T09:00:05 (V live); `/studies/metadata` and `/studies/enums` exist (V live) | Terms page is a JavaScript app I could not render, so terms are **(U)**; a search snippet says "Downloading data signifies acceptance of these terms" (https://clinicaltrials.gov/about-site/terms-conditions, U) | Official limit not confirmed (U). A third-party doc says about 50 requests/minute/IP and 429 on excess (https://glama.ai/mcp/servers/@genomoncology/biomcp/.../04-clinicaltrials-gov.md, secondary, U). Observed: 25 sequential calls all HTTP 200 (V) | yes, daily data (V) | `httpx` GET with `fields=` to keep payload small, `pageToken` paging |
| AACT (CTTI) | whole registry as 40+ relational tables, SQL | account required for cloud Postgres; snapshot downloads (V https://aact.ctti-clinicaltrials.org/ : "refreshed daily", create account; https://aact.ctti-clinicaltrials.org/downloads : Postgres dump 2.37 GB, flat files 2.35 GB, last exported 09-12-2026) | Licence/terms for AACT itself **unknown (U)**; underlying data is ClinicalTrials.gov | cloud connection limits unknown (U) | yes (since 2012, V) | `psycopg` read-only role with parameterised, vetted SQL only; or load the dump into a local Postgres |
| EU Clinical Trials Register (EudraCT, pre-2023 trials) | EU/EEA protocol and results, trials started after 1 May 2004 | web only; "EU Clinical Trials Register version 2.2" (V https://www.clinicaltrialsregister.eu/about.html); programmatic access not found (U) | EMA accepts no liability for completeness; reuse terms not read (U) | n/a | being superseded by CTIS for trials from 31 Jan 2022/2023 (V https://www.ema.europa.eu/.../clinical-trials-information-system-ctis) | **manual lookup links only**; do not scrape |
| EU CTIS public portal | EU/EEA trials since 31 Jan 2022; revised transparency rules from 18 Jun 2024 | web portal https://euclinicaltrials.eu (V); no official public API found (U) | information published except exempted items (V EMA page) | n/a | yes | manual only |
| WHO ICTRP | many primary registries incl. non-US (exact count U; one secondary snippet says 20) | search portal https://trialsearch.who.int; CSV/XML export from the portal; no public API found (V WHO page; a snippet says the crawling service is not available and the SOAP service is for agreed partners, secondary, U) | **Terms: "shall not use information extracted from the ICTRP database for marketing, promotional or commercial purposes"; must attribute WHO ICTRP, display the processing date, keep data current, no WHO name/emblem** (V https://www.who.int/tools/clinical-trials-registry-platform/network/who-data-set/downloading-records-from-the-ictrp-database) | n/a | updated weekly (V) | manual export, loaded only after owner approval; ICTRP itself de-duplicates only when IDs are cross-listed (V PMC5968400) |
| Open Targets `clinical_report` | trial-derived drug-disease evidence, 220,810 reports, built from AACT (2026-08-25) and others | Parquet/GraphQL (see agent 12) | CC0 | see agent 12 | yes | cross-check only |

### 3. PROPOSED TOOL LIST (agent 14)
| Tool | Inputs | Outputs | Tier |
|---|---|---|---|
| `ct_data_version` | none | apiVersion, dataTimestamp | database |
| `ct_search_studies` | `condition` str 2-100 chars; `intervention` optional 2-100; `status` list, each in the live `/studies/enums` set (fetched at start, e.g. RECRUITING, TERMINATED verified); `phases` subset of enum (EARLY_PHASE1, PHASE1, PHASE2, PHASE3, PHASE4, NA); `study_type` enum INTERVENTIONAL/OBSERVATIONAL; `start_from`/`start_to` ISO dates 2000-01-01 to today; `max_studies` 1-1000 (our cap; API maximum page size unconfirmed, U); `fields` preset enum | NCT ID, title, status, phase, sponsor, class, enrolment (type ACTUAL/ESTIMATED), dates, conditions, interventions, primary outcomes, `whyStopped`; total count; dataTimestamp | database |
| `ct_get_study` | `nct_id` regex `^NCT\d{8}$` | full record incl. results section if posted, record last-update date | database |
| `ct_landscape_counts` (local aggregation of a prior search) | search result handle, `group_by` enum `phase|status|sponsor_class|start_year|intervention` | counts and the exact query used | database (counts are arithmetic on records) |
| `ct_primary_endpoints` | search handle, `scale_dictionary` enum `neuro_v1` (CDR-SB, ADAS-Cog, MMSE, ADCS-ADL, iADRS, ALSFRS-R, UPDRS/MDS-UPDRS, TFC/cUHDRS, survival, biomarker...) | outcome titles grouped by dictionary match, unmatched titles listed verbatim | computational_prediction (string matching is a heuristic) |
| `ct_stop_reasons` | search handle filtered to TERMINATED/WITHDRAWN/SUSPENDED | raw `whyStopped` text, optional class (`safety`, `efficacy_futility`, `business`, `recruitment`, `unclear`) with the quote | raw text = database; class = computational_prediction |
| `aact_named_query` (only if approved) | `query_name` enum from a vetted list, parameters validated as above | rows | database |

### 4. RAG role
Before: retrieve the dossier and papers on the target/drug so the search uses the right synonyms and drug codes (e.g. BIIB122 is also known under other codes; synonym handling is our job, the API does not know them, U). After: retrieve publications and press-release-type literature that explain why a trial stopped or what its readout showed; registry text alone is never used to claim efficacy or failure. Registry facts are cited as database records with NCT ID and dataTimestamp.

### 5. Failure modes and guards
- Condition queries expand to related terms and sub-conditions: `query.cond=Alzheimer Disease` returned totalCount 4330 and `query.cond=ALS` is ambiguous (V, live). Guard: show the query and total, spot-check the first 20 titles, and add intervention or keyword filters; abbreviations (ALS, PD, HD) banned as inputs.
- Uninformative `whyStopped`: BIIB122 Phase 3 shows only "Sponsor Decision" (V). Guard: class `unclear` is the default; no "failed" label from registry text alone.
- Registry biases: not all trials are registered, records are edited by sponsors at any time, about 9.4% of records had "unknown" status in 2018, date formats changed in Jan 2017, follow-on studies are separate records, results are often missing (V https://pmc.ncbi.nlm.nih.gov/articles/PMC5968400/). Guard: always report `dataTimestamp`, estimated vs actual flags, and percent with results.
- Same trial in several registries (V PMC5968400 on ICTRP duplicates). Guard: deduplicate by secondary IDs before counting across registries.
- Phase mixtures (PHASE2/PHASE3) and NA for non-drug studies; intervention names are free text. Guard: phase taken from the structured field only; drug dictionary maintained in config.
- Terms/legal: WHO ICTRP forbids commercial use; EU registers have no documented API. Guard: ICTRP and EU data are never fetched automatically.
- Rate limit uncertainty: 1 request/second, exponential backoff on 429 or 5xx, cache by (query, dataTimestamp).
- AACT and API disagree on timing (AACT dump 2026-09-12 vs API 2026-10-29). Guard: tool results carry the source and date; do not merge counts from both.

### 6. Cost / compute
API route: free, laptop, roughly 1 call per 1000 studies at our cap. AACT route: free account; full local Postgres restore needs about 2.4 GB download plus several times that on disk (restored size unknown, U). No GPU. LLM cost: Haiku for the loop, Opus only for classifying stop reasons if the owner wants it.

### 7. Questions for the owner
1. API only, or also AACT (account + 2.4 GB)? 
2. May the agent label stop reasons with an LLM class (tier `computational_prediction`)?
3. Is manual lookup in EU CTIS/WHO ICTRP acceptable (no automation), given the ICTRP non-commercial clause?
4. Who maintains the neuro scale and drug-synonym dictionaries, and may I start from the common ones listed above?

---

## AGENT 16: Patent / IP landscape

### 1. Purpose
Surface prior-art and landscape signals (who patents what around a target, compound class or indication, and where) to help the owner decide what to investigate. It is **not** a freedom-to-operate (FTO), patentability, validity or infringement tool, and must say so every time.

### 2. Sources and tools
| Name | Gives us | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| EPO Open Patent Services (OPS) 3.2 | bibliographic search (CQL), families, INPADOC legal status (`/legal/*`), register data | register for OAuth "Client Credentials" (consumer key + secret) (V OPS guide v1.3.20 June 2024, https://link.epo.org/web/searching-for-patents/data/en-ops-v3.2-documentation-version-1.3.20.pdf); search `/published-data/search` | OPS T&Cs: non-exclusive licence; may build data into own databases/products but **may not make the data as such available to the public or copy/distribute it as such**; must respect the fair use charter; EPO may change terms with 2 months' notice (V https://www.epo.org/en/service-support/ordering/terms-and-conditions/ops-terms-and-conditions) | free up to **4 GB/week** (calendar week Mon-Sun GMT); about 1 Mbit/s global; search max range 100 per request and **max 2000 results per query**; throttle classes search/retrieval/inpadoc/images/other; HTTP 403 with `X-Rejection-Reason` when quota is exhausted (V fair-use page https://www.epo.org/en/service-support/ordering/fair-use and OPS guide). Guide text on a 3.5 vs 4 GB figure differs between third parties (U); use the EPO figure | yes (guide dated June 2024; check for newer, U) | `httpx` with token refresh, honour `X-Throttling-Control` |
| USPTO Open Data Portal (ODP) | patent file wrapper (prosecution history, status, continuity, assignments), bulk datasets incl. migrated PatentsView tables | API key via a USPTO.gov account + ID.me verification; unused keys deleted after 90 days (V search results from https://data.uspto.gov/apis/getting-started); rate limits page https://data.uspto.gov/apis/api-rate-limits | US government data; specific ODP terms not read (U) | metadata APIs 5 million calls/week, File Wrapper Documents API 1.2 million/week, bulk downloads 20 per file per year and 5 files per 10 s per IP, **burst = 1 (no parallel calls per key)**, 4-15 requests/s, HTTP 429 with at least 5 s delay before retry, limits "subject to change" (V rate-limits page) | yes | `httpx`, one in-flight request per key |
| PatentsView (granted/pre-grant disambiguated tables, inventors, assignees, CPC) | bulk tables | **legacy site is migrating to ODP from 20 Mar 2026; the PatentSearch API is interrupted, old keys do not work, no relaunch date** (V https://data.uspto.gov/support/transition-guide/patentsview; live call to search.patentsview.org/api/v1/patent returned no connection, V) ; bulk tables via ODP e.g. `https://data.uspto.gov/bulkdata/datasets/pvgpatdis` (V) | as ODP (U) | as ODP bulk | in transition | **do not plan on the PatentsView API**; use bulk tables if needed |
| Google Patents Public Data on BigQuery (`patents-public-data`) | worldwide bibliographic + US full text, CPC, citations, via SQL | needs a Google Cloud project with billing; example repo https://github.com/google/patents-public-data was **archived 18 Apr 2026** (V) | "licensed under CC BY 4.0" per the table doc (V, github dataset doc; doc itself shows "Last updated 2018-11-26" so the doc is stale); current dataset terms on the Marketplace page could not be loaded (U) | BigQuery on-demand pricing and quotas (U); no free-tier claim verified for this dataset | **Unknown whether the data is still being refreshed (U)**: the examples repo is archived; check max publication_date before use | `google-cloud-bigquery` with `maximum_bytes_billed` set |
| Lens.org (patent API v2.19.3) | patents + scholarly, 174M patent records (V counts on subscriptions page), PatSeq sequences | API token only after manual application; **"Lens API service is only available through an institutional subscription"; trial access is non-commercial only**; commercial use defined broadly (consultancy, R&D, investment) (V https://about.lens.org/lens-api-terms-of-use/ ; docs https://docs.api.lens.org/) | data used under CC BY-NC-SA-like principles, retain Lens IDs, attribute (V https://about.lens.org/policies/) ; terms ban automated crawlers on the website | plan-dependent (U) | yes (ToU v2026.06.01) | **blocked pending owner**: ask whether the owner has an institutional route; else skip |
| SureChEMBL 2.0 | compounds extracted from patent text/images (USPTO, WIPO, EPO, JPO, CNIPA), compound-patent map | bulk Parquet (compounds, patents, patent_compound_map), biweekly planned (V https://www.embl.org/news/updates-from-data-resources/surechembl-2-0-is-here/ ) | CC BY 4.0 (V https://chembl.gitbook.io/surechembl/faq) | n/a (files) | yes; legacy MAP files and data client deprecated (V) | local DuckDB over Parquet; join to ChEMBL/agent 11 by InChIKey |
| Espacenet / Google Patents web UI | human reading | web | Espacenet UI is for human users only, 10 search actions/min, robots not supported (V fair-use page) | n/a | yes | **never scraped**; give the owner links |

### 3. PROPOSED TOOL LIST (agent 16)
| Tool | Inputs | Outputs | Tier |
|---|---|---|---|
| `epo_ops_search` | `cql` str 3-300 chars from a template builder (fields: title/abstract keywords, CPC class enum e.g. `A61K`, `A61P25/28`, applicant, date range 1990-01-01..today); `range_begin` 1-1900, `range_size` 1-100 | publication numbers, titles, applicants, dates, total hits (cap 2000 noted) | database |
| `epo_ops_family_legal` | `publication_number` DOCDB format validated by regex (e.g. `EP.1000000.A1`) | family members, INPADOC legal events with the date retrieved | database |
| `uspto_file_wrapper` (if key approved) | `application_number` digits, 8-11 chars | status, continuity, assignments, filing/grant dates | database |
| `bq_patent_landscape` (if GCP approved) | `query_name` enum (`count_by_cpc_year`, `top_assignees_for_cpc`, `publications_for_keywords`), params validated (CPC pattern, years 1990-2026, `limit` 1-200); server-side `maximum_bytes_billed` | counts/rows plus dataset max publication date | database |
| `surechembl_compounds_in_patent` / `surechembl_patents_for_compound` (local) | patent number or InChIKey (`^[A-Z]{14}-[A-Z]{10}-[A-Z]$`) | compound-patent links, extraction source (text vs image) | database (note: image-to-structure extraction is automated) |
| `patent_relevance_note` (LLM, no network) | list of retrieved patent records (max 20) + the user's question | per-record "topical overlap: high/medium/low" with quoted claim or abstract text (<=40 words, verbatim) | computational_prediction |
| `ip_disclaimer` (code, not LLM) | none | fixed disclaimer text appended to **every** agent 16 answer and report section | n/a (static) |

**Disclaimer text we must show (proposal for owner/lawyer review):** "This output is an automated patent information summary, not legal advice and not a freedom-to-operate, patentability, validity or infringement opinion. It may miss relevant patents, including applications not yet published (typically 18 months after the earliest filing date), and it cannot interpret claims or current legal status. Consult a qualified patent attorney before any decision." The 18-month publication rule is verified for the US (V https://www.uspto.gov/web/offices/pac/mpep/s1120.html); Lens itself says "we are not your lawyer" (V https://about.lens.org/policies/).

### 4. RAG role
Before: retrieve dossier entries and literature on the compound class/target to build CPC and keyword queries and to know known assignees and compound names. After: retrieve literature (not patents) that describes the same compounds to cross-check names; patent text is stored as `database` records with publication number, never as `literature`. Verbatim quote checks (CLAUDE.md rule 5) apply to any claim text quoted.

### 5. Failure modes and guards
- **Legal-advice creep:** LLM writes "free to operate", "does not infringe", "invalid". Guard: output linter blocks these phrases and any sentence asserting FTO or validity; disclaimer is injected by code, refused answers if missing.
- Incomplete picture: unpublished applications (18-month lag, V), 2000-result cap in OPS (V), unknown refresh of Google BigQuery data (U), PatentsView API down (V), legal status accuracy not verified (U). Guard: every result block says coverage, retrieval date, source version, "not exhaustive".
- Claims are not abstracts: topical overlap from title/abstract/CPC says nothing about claim scope. Guard: tool names say "topical overlap", never "blocking"; claim reading is out of scope.
- Legal status, expiry, term extensions and national phase entry differ by country and change over time (general knowledge, not source-verified). Guard: show legal-status date and mark "may be outdated".
- Compound-in-patent extraction errors (image-to-structure, Markush ranges) (SureChEMBL describes automated extraction, V). Guard: label as "extracted", link to source document, never claim a compound is or is not claimed.
- Machine translation and name variants (assignee disambiguation is imperfect, general knowledge, U). Guard: show original-language fields when present.
- Redistribution: OPS data may not be passed on "as such" (V). Guard: OPS-derived raw records are not committed or exposed in a public UI; store only what the product needs and check with the owner before sharing reports externally.
- Quotas: OPS 403 on exhaustion (V); ODP 429 and burst=1 (V). Guard: single worker, quota-header tracking, abort with a clear message, not silent retry loops.
- Commercial-use restrictions: Lens (non-commercial trial, V), WHO ICTRP (V). Guard: sources are config-gated by an owner-set flag `commercial_use`.

### 6. Cost / compute
OPS: free up to 4 GB/week, so a landscape of a few hundred records is far below that; a registration step is required. ODP: free key (ID.me identity verification, V). BigQuery: needs a billing-enabled GCP project; set a bytes-billed cap; cost per query unknown (U). SureChEMBL: free; download size not checked (U). Lens: subscription or non-commercial trial (price unknown, U). No GPU.

### 7. Questions for the owner
1. Is this project non-commercial research (decides Lens, WHO ICTRP, KEGG)? Is there any intent to commercialise?
2. Approve registering for EPO OPS (name/email, T&Cs accepted by you personally) and a USPTO.gov + ID.me account for an ODP key?
3. Approve a GCP project with billing for BigQuery (spend approval needed), or skip BigQuery?
4. Do you have an institutional route to Lens?
5. Who reviews the disclaimer wording (a patent attorney should)?

---

## Verified vs unverified

| Claim | Status |
|---|---|
| Open Targets API endpoint, apiVersion 26.9.0, data 26.09, no key needed | Verified (live call + docs) |
| OT licence CC0 data / Apache 2.0 code; terms of use text; per-source licences | Verified (licence + terms pages) |
| OT numeric rate limit for the GraphQL API | **Unverified / unknown** (none published; `gql-complexity` header seen) |
| OT 26.09 release date 24 Sep 2026, source versions (AACT 2026-08-25, ChEMBL 37, STRING 12.0, Reactome v95) | Verified (release notes) |
| OT schema changes (knownDrugs removed, drugAndClinicalCandidates, target split) | Verified (live introspection + release notes) |
| OT scoring (harmonic sum, datasource weights 0.2/0.5/1, "not a confidence score") | Verified (associations page) |
| LRRK2 shows no OT clinical candidates while ClinicalTrials.gov lists BIIB122 Phase 3/2 trials | Verified (live calls 2026-10-30); cause (mapping lag vs other) **unverified** |
| OT BigQuery "first 1 TB per month free" | Verified (docs page) |
| Pharos GraphQL endpoint works; licence, limits | Endpoint verified live; licence/limits **unverified** |
| Agora API v1 gene endpoint works; terms, limits, stability | Endpoint verified live; terms/limits **unverified** |
| Reactome v98; CC0 data; Content/Analysis endpoints used work | Verified (live calls, license page) |
| Reactome rate limits; custom-background support in Analysis Service | **Unverified** |
| STRING 12.5 since 29 Sep 2026; CC BY 4.0; 1 s between calls; caller_identity; API for limited use | Verified (access + API docs pages) |
| STRING bulk download page details/size | **Unverified** (not fetched) |
| KEGG REST academic-only, 3 calls/s | Verified (kegg.jp rest + legal pages) |
| WikiPathways CC0, old web service retired, monthly releases | Verified (terms + download pages); GMT file names **unverified** |
| g:Profiler API shape and sources list | Verified (docs page); licence/terms/rate limits **unverified**; `gprofiler-official` 1.0.0 verified on PyPI |
| gseapy 1.3.2 (29 Oct 2026), BSD-3; bug history; networkx 3.7 BSD-3 | Verified (PyPI, GitHub releases) |
| Enrichr terms / rate limits | **Unverified** (help page did not render) |
| MSigDB CC BY 4.0 with KEGG/BioCarta restrictions | Verified (licence page) |
| ClinicalTrials.gov API 2.0.5, dataTimestamp 2026-10-29, field model, enums, `filter.advanced` AREA[...] works | Verified (live calls) |
| ClinicalTrials.gov official rate limit, terms of use, max page size | **Unverified** (docs/terms pages are JS-only; 50/min figure is from a third party; 25 quick calls succeeded) |
| ClinicalTrials.gov registry limitations (bias, edits, unknown status, ICTRP duplicates) | Verified (PMC5968400, 2018 article; percentages are 2018 values) |
| AACT: daily refresh, account for cloud DB, dump 2.37 GB exported 2026-09-12 | Verified (AACT pages); AACT licence/terms and cloud limits **unverified** |
| WHO ICTRP terms (no commercial use, attribution, currency) | Verified (WHO page); "crawling service not available", SOAP for partners **unverified** (secondary snippets) |
| EU CTR / CTIS have no public API | **Unverified** (none found; not proven absent); CTIS portal facts verified (EMA page) |
| EPO OPS: registration, OAuth client credentials, 4 GB/week free, range 100, max 2000 results, 403 on quota, redistribution clause | Verified (fair-use page, T&Cs, OPS guide v1.3.20) |
| Newer OPS guide than v1.3.20 (June 2024) exists | **Unverified** |
| USPTO ODP key process (USPTO.gov + ID.me), rate limits, burst 1 | Verified (rate-limits page; key steps from search snippets of getting-started page) |
| ODP terms of use; patent text-search capability beyond file wrapper | **Unverified** |
| PatentsView API interrupted, keys incompatible, bulk via ODP | Verified (transition guide + failed live call) |
| Google Patents BigQuery: CC BY 4.0, still refreshed, free quota, cost | Licence statement verified only in an archived 2018-dated table doc; refresh status, current terms, cost **unverified** |
| Lens API institutional-only, trial non-commercial, v2.19.3, ToU v2026.06.01 | Verified (Lens pages); pricing and rate limits **unverified** |
| SureChEMBL 2.0 CC BY 4.0, biweekly Parquet, five authorities | Verified (EBI news + FAQ); download size **unverified** |
| US 18-month publication rule | Verified (USPTO MPEP s1120 snippet); EP/other offices **unverified** |
| Claims about patent legal-status lag, Markush/name-disambiguation limits, term extensions | General domain knowledge, **not source-verified** |
