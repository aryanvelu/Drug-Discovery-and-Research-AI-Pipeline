# Research 03: Docking (agent 10), Compound/medchem (agent 11), Safety/off-target (agent 15)

Researched 2026-10-29. Method: live pages fetched with WebFetch/WebSearch; every fact has a URL beside it. Anything not confirmed on a live page is marked **(unverified)** and repeated in the last table. The deployed agents call our own Python tools, so the Claude Code MCP plugins (for example the ChEMBL MCP, which advertises ChEMBL v34) are NOT usable at runtime; only HTTP APIs, PyPI packages and bulk files below are.

## 0. Shared rules for all three agents

**Labelling (CLAUDE.md tiers).**
- `database`: a record copied from a curated external source with its ID: ChEMBL/BindingDB measured activities, PubChem records, SIDER, Tox21 assay results, B3DB labels.
- `computational_prediction`: anything a model or program produced: docking poses and scores, co-folding output, ADMET-AI numbers, BBB model probabilities, SA score, CNS MPO, PAINS/alert flags, similarity-based target guesses, and (proposal, see Q-S1) RDKit-calculated descriptors, because the method and version vary.
- `literature`: only text from the ingested papers. No tool in this document produces `literature`.
- None of these is evidence of efficacy or safety. Required wording: "predicted to", "consistent with", "flagged by"; never "binds", "is safe", "crosses the BBB", "validated".
- Every tool result carries provenance (tool name, package version, database release, parameters, seed, timestamp). Model-based results also carry an applicability note (see agent 11 table) and the training-set licence.

**Validation a human chemist would require before anyone acts on a result** (put this text in every report footer):
orthogonal biophysical binding (SPR/ITC/thermal shift) or an enzymatic assay with dose-response; counter-screen for aggregation and assay interference (detergent, orthogonal readout); purity/identity QC of the actual sample; for CNS: in vitro permeability with efflux (PAMPA-BBB or MDCK-MDR1) then rodent brain/plasma including unbound fraction; hERG patch-clamp; Ames; microsomal stability; and review by a qualified medicinal chemist. Docking and ADMET numbers are triage only.

**Python/environment facts that affect the build.**
- Project requires Python >=3.12 (`pyproject.toml`); local pycache shows 3.14. AiZynthFinder 4.4.1 needs `>=3.10,<3.13` and Boltz 2.2.1 needs `>=3.10,<3.13` (https://pypi.org/pypi/aizynthfinder/json, https://pypi.org/pypi/boltz/json). ADMET-AI 2.0.1 needs `>=3.11` (https://pypi.org/pypi/admet-ai/json). So chemistry/ML tools must live in a separate virtualenv (3.12) that the main app calls as a subprocess or service. Whether RDKit/Vina wheels exist for 3.14: unverified.
- RAscore needs Python 3.7-3.8 with scikit-learn 0.22.1, xgboost 1.0.2, tensorflow-gpu 2.5.0 (https://github.com/reymond-group/RAscore). Not practical; skip it and use SA score plus AiZynthFinder directly.
- Licence hazard: Open Babel is GPL-2 (`openbabel-wheel`: https://pypi.org/pypi/openbabel-wheel/json) and GNINA is dual GPL/Apache where the GPL part comes from Open Babel (https://github.com/gnina/gnina). Keep GPL tools in separate processes (CLI/subprocess), not imported into our code. Our repo's own licence is unknown (Q-S3).

**Dual-use rule (hard-coded, details in agent 15 section 5).** The Urbina et al. 2022 experiment took a generative model that normally penalises toxicity and rewarded it instead, on public data and open-source software (https://pmc.ncbi.nlm.nih.gov/articles/PMC9872092). So: toxicity/off-target tools are exposed only in the "flag and reject" direction, never as a ranking or reward to maximise.

---
## AGENT 10: Docking / virtual screening

### 10.1 Purpose in this project
Given a target structure (experimental PDB first, AlphaFold DB second, per CLAUDE.md) and a small list of compounds, produce predicted poses and scores to prioritise which compounds a chemist should look at, or to sanity-check a literature claim ("compound X is reported to bind residue Y"). Output tier is always `computational_prediction`. The agent must also say what docking cannot tell us: it does not give affinity, selectivity, brain penetration, or activity.

### 10.2 Sources and tools

| Name | What it gives | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| AutoDock Vina 1.2.x | Physics-inspired scoring, CPU docking | PyPI `vina` 1.2.7 (https://pypi.org/pypi/vina/json); repo https://github.com/ccsb-scripps/AutoDock-Vina | Apache-2.0 (both pages) | none (local) | last release 2025-02-26 (https://api.github.com/repos/ccsb-scripps/AutoDock-Vina/releases/latest) | Python API in a worker process; laptop OK for small sets |
| Meeko | Ligand/receptor prep to PDBQT | PyPI `meeko` 0.8.0, 2026-08-27 (https://pypi.org/pypi/meeko/json) | LGPL-2.1 (PyPI page) | none | yes | Python, same worker env as Vina |
| smina | Vina fork with custom scoring | fork repo https://github.com/mwojcikowski/smina | Apache-2.0 on that fork only; upstream licence unverified | none | unknown | only if Vina is insufficient; not recommended for v1 |
| GNINA 1.3.x | Docking + CNN rescoring (pose and affinity heads) | https://github.com/gnina/gnina ; v1.3.3, 2026-06-29, asset `gnina.cuda12.8.static` (https://api.github.com/repos/gnina/gnina/releases/latest) | dual GPL / Apache (GPL from Open Babel) | none | yes | CLI subprocess on cloud GPU; needs CUDA >=12.0; `--no_gpu` exists; `--autobox_ligand` adds 4 A each side by default; `--cnn_scoring rescore` is default; `refinement` is ~10x slower; `all` not recommended |
| DiffDock-L | ML blind/pocket docking, gives pose confidence only | https://github.com/gcorso/DiffDock ; latest tag v1.1.3, 2024-09-04 | MIT code and weights | none | stale-ish (no release for 2 years) | cloud GPU; confidence is NOT affinity; thresholds (above 0 high, -1.5 to 0 moderate, below -1.5 low) assume drug-like ligand, holo-like protein |
| Boltz-2 | Co-folding structure + two affinity outputs (`affinity_probability_binary`, `affinity_pred_value` = log10 IC50 in uM) | https://github.com/jwohlwend/boltz ; PyPI `boltz` 2.2.1, 2025-09-08 | MIT code and weights, commercial OK | none | last release ~14 months old | cloud GPU CLI `boltz predict`; the repo says the two affinity outputs are for different uses and not interchangeable |
| Chai-1 | Co-folding | https://github.com/chaidiscovery/chai-lab ; `chai_lab==0.6.1` | Apache-2.0 code and weights, commercial OK (README) | shared MSA server is a shared resource | release date unverified | optional second opinion |
| AlphaFold 3 | Co-folding | https://github.com/google-deepmind/alphafold3 | code Apache-2.0; weights under separate terms (WEIGHTS_TERMS_OF_USE.md, content not read), obtain only from Google | n/a | yes | NOT approved until owner reads weights terms (Q-D5) |
| PoseBusters | Physical-plausibility checks on poses | PyPI `posebusters` 0.6.5, 2026-03-07; CLI `bust` (https://github.com/maabuu/posebusters) | MIT | none | yes | mandatory post-filter on every pose |
| RDKit | Ligand prep, conformers, SMILES sanity | PyPI `rdkit` 2026.9.1 (https://pypi.org/pypi/rdkit/json); tag `Release_2026_09_1`, 2026-10-03 | BSD-3-Clause | none | yes | Python |
| Open Babel | Format conversion | `openbabel-wheel` | GPL-2 | none | n/a | subprocess only, or avoid (use RDKit/Meeko) |
| PDB / AlphaFold DB | Structures | owned by agent 6 (see its research) | per agent 6 | per agent 6 | yes | reuse agent 6's tool, do not duplicate |

Not used in v1: ZINC22 (fetch of https://zinc.docking.org/ hit a captcha redirect and https://cartblanche22.docking.org/ refused connection, so terms are unverified) and Enamine REAL (page states searchable on EnamineStore, REAL Space via infiniSee, enumerated version "upon request", no terms text: https://enamine.net/compound-collections/real-compounds). Billion-compound screening is out of scope; v1 docks at most a few hundred compounds per request.

### 10.3 Proposed tool list (agent 10)

| Tool | Inputs (validated) | Output | Tier |
|---|---|---|---|
| `prepare_receptor` | `structure_id` (PDB ID `^[0-9][A-Za-z0-9]{3}$` or AFDB UniProt ID), `chain` (list, 1 to 4), `keep_cofactors` (bool), `ph` (6.0 to 8.0, default 7.4) | receptor file id, residue list, warnings (missing atoms, altlocs, metals, low pLDDT) | computational_prediction |
| `define_pocket` | `receptor_id`; exactly one of `ligand_resname` (3 chars, from the PDB entry), `residue_list` (<=40 residues, validated against sequence), `pocket_predictor` (enum, off in v1); `padding_A` (4 to 10) | box centre, size (each side 10 to 30 A), residues in box | computational_prediction |
| `prepare_ligands` | `smiles_list` (1 to 200, each <=150 heavy atoms, parsed by RDKit), `max_stereo_isomers` (1 to 4), `protonate_ph` (6.0 to 8.0) | cleaned ligand ids, rejected SMILES with reason (salts stripped, undefined stereo flagged) | computational_prediction |
| `redock_control` | `receptor_id`, `cognate_ligand_resname` | RMSD of best pose vs crystal pose; pass/fail at <=2.0 A (proposed gate, conventional threshold, unverified) | computational_prediction |
| `dock_vina` | `receptor_id`, `box`, `ligand_ids` (<=200), `exhaustiveness` (8 to 32), `num_modes` (1 to 10), `seed` (int) | per ligand: top-n poses, Vina score (labelled "model score, not kcal/mol binding energy"), seed, version | computational_prediction |
| `dock_gnina` (cloud GPU, owner approval) | as above plus `cnn_scoring` enum {`none`,`rescore`,`refinement`} (never `all`) | pose, minimised affinity, CNN pose score, CNN affinity | computational_prediction |
| `check_pose_validity` | `pose_ids` (<=500) | PoseBusters pass/fail per check, overall valid flag | computational_prediction |
| `cofold_boltz` (cloud GPU, owner approval) | `protein_sequence` (<=1500 aa, canonical residues), `ligand_smiles` (<=5, each <=100 heavy atoms), `seed` | structure, confidence metrics, the two affinity outputs (reported as "unvalidated model output") | computational_prediction |
| `compare_to_known_binders` | `target_chembl_id`, `ligand_ids` | rank of each ligand vs known ChEMBL actives for that target, and Tanimoto similarity to nearest known active | computational_prediction (known-active records inside are `database`) |
| `get_docking_report` | `run_id` | all numbers with provenance, controls, caveats | computational_prediction |

### 10.4 RAG role
- Before docking: retrieve (dossier + literature) the known binding site, reported ligands, mutations in the site, and whether the structure is apo, holo, or predicted; use them to choose `define_pocket` and to choose which known ligand to use as the control.
- After docking: retrieve what the literature says about the poses' contact residues; state "consistent with / inconsistent with" per agent 6 style; write a finding with tier `computational_prediction` back to the dossier curator, including the controls that passed or failed.
- Retrieval never upgrades a docking result to `literature`; a retrieved paper that agrees is cited separately.

### 10.5 Failure modes and code guards
- **Scores read as affinities.** Vina/GNINA scores and DiffDock confidence are not binding free energies (DiffDock README: confidence is not affinity, https://github.com/gcorso/DiffDock). Guard: output schema names the field `model_score`; report writer blocks the words "affinity", "Ki", "IC50" for dock outputs; cross-target score comparison refused in code.
- **Ligand-size bias and single-number ranking.** Guard: always report heavy-atom count and rank by percentile within the same run plus the known-active control (`compare_to_known_binders`); require a control (redock pass or known actives docked) or the report is labelled "uncontrolled".
- **AI docking looks good on RMSD but gives implausible poses.** PoseBusters paper: after physical-validity checks, ranking changed on the Astex set (Gold 64%, Vina 56%, DiffDock 47%), and classical tools did best on the unseen-complex benchmark (https://arxiv.org/pdf/2308.05777, via search summary; exact PoseBusters Benchmark percentages not retrieved). Guard: `check_pose_validity` mandatory; invalid poses are dropped from rankings.
- **Benchmark inflation.** DUD-E has hidden bias (analogue and decoy artefacts: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6701836/); LIT-PCBA reportedly has leakage and duplicates (preprint, https://arxiv.org/pdf/2507.21404); PDBbind/CASF overlap inflates scoring-function results (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12552120/ and GEMS preprint). GNINA README itself advises not training VS models on DUD-E. Guard: never quote published benchmark numbers as our expected accuracy; record in the report "accuracy on novel targets unknown".
- **Predicted structures.** AF2 models screen roughly like apo structures and worse than holo (EF1% 13.16 vs apo 11.56 vs holo 24.81 on 28 DUD-E targets, one ChemRxiv study via search summary: https://chemrxiv.org/engage/chemrxiv/article-details/62ac0e7b04a3a9682d49ce98). Guard: `prepare_receptor` fails closed if mean pLDDT of pocket residues is below 70 (proposed default, owner can change) unless an experimental structure is supplied; always print pLDDT/PAE for the pocket.
- **Protein prep errors.** Wrong chain, missing residues, metals/cofactors dropped, waters, protonation/tautomers, wrong residue numbering. Guard: reuse agent 6's residue-numbering check; list every removed HETATM; stop on missing atoms within 6 A of the box.
- **Pocket guessed wrong or box too large.** Guard: box side <=30 A, centre must lie within 4 A of a protein atom; blind docking is off in v1.
- **Bad ligand input.** Undefined stereocentres, salts, tautomer ambiguity, charged species. Guard: RDKit sanitisation, strip counter-ions, cap stereo enumeration, reject anything over the heavy-atom cap.
- **Co-folding hallucinated binders / affinity heads.** Boltz affinity claims come from the authors; independent evidence is mixed: one external ChEMBL v35 benchmark found no error-novelty trend, while a preprint (via alphaxiv summary) found near-chance overlap of top-100 picks and "regression to the centre" (https://www.jstage.jst.go.jp/article/cbij/26/0/26_11/_article, https://www.alphaxiv.org/overview/2603.05532). Guard: affinity fields shown only with the text "unvalidated model output; do not rank by it", never fed to RL rewards without owner review.
- **Nondeterminism.** Guard: store seed, versions, and input hashes; re-run reproducibility check on a sample.
- **Resource blow-up.** Guard: per-call timeouts, ligand cap 200, job queue with max concurrent GPU jobs, hard spend cap in config.

### 10.6 Cost and compute
- Vina + Meeko + RDKit + PoseBusters: CPU, laptop is fine for tens of ligands; time per ligand not measured (unverified; benchmark on first build).
- GNINA, DiffDock, Boltz, Chai: GPU (GNINA CUDA >=12.0). Boltz README says the CPU version is "significantly slower" (https://github.com/jwohlwend/boltz). Cloud GPU provider and price: unknown, owner has not chosen (CLAUDE.md). Apple-silicon laptop GPU support: unverified for all of these.
- LLM cost: small (the agent only calls tools and writes the report); Haiku 5.5 for the loop, Opus 5.5 only for the final critic, per CLAUDE.md routing.

### 10.7 Questions for the owner
- Q-D1 Cloud GPU provider and a monthly spend cap before any GPU tool is built.
- Q-D2 v1 scope: Vina-only on CPU (no cloud) plus PoseBusters, or include GNINA/Boltz from day one?
- Q-D3 Compound libraries: restrict v1 to user-supplied SMILES, ChEMBL actives, and approved drugs (DrugBank CC0 structures), with no ZINC/Enamine screening?
- Q-D4 Accept a mean-pLDDT gate (70) and a redock RMSD gate (2 A) as hard stops?
- Q-D5 Read the AlphaFold 3 weights terms and the AF3 output terms; allow it or not?
- Q-D6 Are ML co-folding affinity outputs allowed in reports at all?

---
## AGENT 11: Compound / medchem (bioactivity, ADMET, brain penetration)

### 11.1 Purpose in this project
Answer "what is known and what is predicted about this compound or target's chemistry": measured potency from ChEMBL/BindingDB (`database`), drug-likeness and CNS-suitability scoring, ADMET and BBB predictions (`computational_prediction`), structural-alert and synthesizability flags. For neurodegeneration the key question is whether a compound plausibly reaches the brain, which is where our predictions are weakest, so the agent must report uncertainty and applicability, not a verdict.

### 11.2 Sources and tools

| Name | What it gives | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| ChEMBL REST | Molecules, targets, activities, assays, mechanism | `https://www.ebi.ac.uk/chembl/api/data/` ; `.json`, filters like `field__gte=`, `limit/offset`, POST with `X-HTTP-Method-Override:GET` (https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services) ; live `status.json`: ChEMBL_37, 2026-05-01 | data CC BY-SA 3.0 (https://chembl.gitbook.io/chembl-interface-documentation/about); EBI terms: no numeric limit, heavy use can be blocked (https://www.ebi.ac.uk/about/terms-of-use) | none published; backoff + cache | yes | plain `httpx` with our retry/cache |
| ChEMBL bulk | Whole DB as SQLite/MySQL/PostgreSQL, SDF, FASTA | https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/ (https://chembl.gitbook.io/chembl-interface-documentation/downloads) | CC BY-SA 3.0 | n/a | release 37 (2026-05-01); 2.92M compounds, 24.5M activities (https://cambridgemedchemconsulting.com/2026/06/07/chembl-37-is-out/) | load to Postgres or SQLite for bulk questions; EBI guidance favours bulk over heavy REST (secondary source) |
| `chembl-webresource-client` | Python wrapper | PyPI 0.10.9, 2024-02-26 (https://pypi.org/pypi/chembl-webresource-client/json) | Apache | n/a | stale (2.5 years) | not recommended; use own client |
| PubChem PUG REST | Properties, names, CIDs, synonyms | `https://pubchem.ncbi.nlm.nih.gov/rest/pug/...`; live test returned JSON for donepezil | PubChem data open (terms page not re-read: unverified) | official page: <=5 req/s (search summary of https://pubchem.ncbi.nlm.nih.gov/docs/programmatic-access); 400/min and 300 s running time/min and 30 s per request from secondary sources only (https://pmc.ncbi.nlm.nih.gov/articles/PMC6688265/); dynamic throttling headers | yes | `httpx`, 3 req/s self-limit, honour HTTP 503 |
| BindingDB | Measured binding data (protein-ligand) | REST: `getLigandsByUniprots`, `getLigandsByUniprot`, `getLigandsByPDBs`, `getTargetByCompound` (https://www.bindingdb.org/rwd/bind/BindingDBRESTfulAPI.jsp; docs have inconsistencies, XML default, `&response=application/json`); bulk TSV `BindingDB_All_202610_tsv.zip` 566.75 MB, updated 2026-10-01, MySQL dump available (https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp) | staff-curated data CC BY 3.0; ChEMBL-derived part CC BY-SA 3.0 (https://www.bindingdb.org/rwd/bind/info.jsp) | not stated | monthly | prefer bulk TSV into local DB; REST only for spot lookups |
| DrugBank | Approved-drug annotations | https://go.drugbank.com/releases/latest | most data CC BY-NC 4.0; Vocabulary and Structures CC0; academic downloads "temporarily paused"; account needed | n/a | n/a | use only the CC0 Structures/Vocabulary files if available (Q-M3); the 2,579 approved-drug reference set used by ADMET-AI is a different thing |
| TDC (PyTDC 1.1.15, 2025-03-31) | Benchmark ADMET/Tox datasets | https://tdcommons.ai/single_pred_tasks/adme/ , /tox/ ; https://pypi.org/pypi/PyTDC/json | MIT package; per-dataset licences mostly "Not specified" with a CC BY 4.0 link, FreeSolv CC BY-NC-SA 4.0 | n/a | slow-moving | training data for Track B; download is a "large download" needing approval |
| ADMET-AI 2.0.1 | 41 ADMET endpoints + 8 RDKit properties via Chemprop; includes "BBB Safe" and "hERG Safe" percentiles | `pip install admet-ai`, `ADMETModel().predict(smiles=...)` (https://github.com/swansonk14/admet_ai); web server admet.ai.greenstonebio.com (up to 1,000 molecules, stateless; web = v1) | MIT code; trained on TDC (dataset licences above); asks citation | web terms unverified | released 2026-02-22 | local Python in the chemistry venv, not the web server |
| B3DB | BBB+/BBB- labels (classification 7,982 per repo page; originally 7,807) and logBB (1,058), 50 sources | https://github.com/theochem/B3DB ; PyPI `qc-B3DB` ; paper https://www.nature.com/articles/s41597-021-01069-5 (Sci Data 2021; page itself not readable by our fetcher) | CC0-1.0 | n/a | updated "occasionally" | Track B training data; also a lookup for experimental label of a known drug |
| RDKit | Descriptors (MolWt, TPSA, HBD, Crippen logP, QED), FilterCatalog (PAINS/Brenk etc.), SA score in `Contrib/SA_Score` (Ertl & Schuffenhauer 2009) | https://github.com/rdkit/rdkit | BSD-3; SA_Score directory licence not stated on its page | none | yes | Python |
| datamol 0.13.0, molfeat 1.0.0 (both 2026-09-09) | Convenience wrappers; featurisers | PyPI (https://pypi.org/pypi/datamol/json, https://pypi.org/pypi/molfeat/json) | Apache-2.0; molfeat Apache-2.0 AND MIT | none | yes | optional; RDKit alone suffices for v1 |
| AiZynthFinder 4.4.1 | Retrosynthesis route found / not found | https://github.com/MolecularAI/aizynthfinder ; `download_public_data` fetches models + stock | MIT | none | 2025-12-09 | Python 3.10 to 3.12 venv; CPU |
| RAscore | Retrosynthetic accessibility | https://github.com/reymond-group/RAscore | MIT | n/a | pinned to 2020-era libs | skip |
| pkCSM server | ADMET web server | https://biosig.lab.uq.edu.au/pkcsm/ | "does not require a licence for academic studies"; licence needed for non-academic use; licence page returned HTTP 500 | not stated | n/a | do not automate; no API stated (unverified) |
| SwissADME | ADME web server | http://www.swissadme.ch/ ; terms https://www.swissadme.ch/termsofuse.php | CC BY 4.0 licensed materials; **automated crawling/scraping prohibited**; do not reconstruct >20% | n/a | n/a | manual use only; not a tool |

CNS MPO (Wager 2010, ACS Chem Neurosci 1:435; https://pmc.ncbi.nlm.nih.gov/articles/PMC3368654): six equally weighted properties, each 0 to 1, total 0 to 6. Breakpoints: ClogP <=3 full, 3 to 5 linear, >5 zero; ClogD(7.4) <=2 / 2 to 4 / >4; MW <=360 / 360 to 500 / >500; TPSA hump: 40 to 90 full, 20 to 40 and 90 to 120 linear, <=20 or >120 zero; HBD <=0.5 / 0.5 to 3.5 / >3.5; most basic pKa <=8 / 8 to 10 / >10. Validation: 74% of 119 marketed CNS drugs scored >=4 vs 60% of 108 Pfizer candidates. Authors say it is not purely a CNS-penetration predictor, was tuned on Pfizer data and commercial calculators, overweights lipophilicity/pKa, and should be used with chemist judgement and per-property scores. A 2016 follow-up exists (ACS Chem Neurosci 7:767, per https://docs.chemaxon.com/display/docs/cns-mpo-score).
Implementation gap: ClogP, ClogD and pKa are not computed by RDKit. Proxies: Crippen logP for ClogP; ADMET-AI's lipophilicity (AstraZeneca logD set) for logD; pKa predictor: none verified. So we ship `cns_mpo_approx` with a visible "approximate inputs" flag and per-property subscores. Whether ChEMBL molecule records carry ChemAxon `cx_*` pKa/logD fields: the live record for CHEMBL502 showed only alogp, psa, hbd, full_mwt, qed_weighted, np_likeness_score, num_ro5_violations (https://www.ebi.ac.uk/chembl/api/data/molecule/CHEMBL502.json), so do not rely on them.
Other CNS rules of thumb (for example MW <450, TPSA <90, HBD <=3): widely quoted but not verified in this research; treat as unverified until the owner supplies a reference.

### 11.3 Proposed tool list (agent 11)

| Tool | Inputs (validated) | Output | Tier |
|---|---|---|---|
| `chembl_find_compound` | exactly one of `chembl_id` (`^CHEMBL[0-9]+$`), `name` (<=100 chars), `smiles` (<=300 chars, RDKit-parsable) | ChEMBL ID, preferred name, canonical SMILES, max_phase, ChEMBL calculated properties, release number | database |
| `chembl_bioactivity` | `target_chembl_id` or `uniprot_id`; `standard_type` enum {IC50,Ki,Kd,EC50}; `max_value_nM` (0.1 to 1e6); `limit` (1 to 200); `min_confidence_score` (1 to 9, default 7, field name unverified) | activity rows with assay ID, document ID/DOI, units, relation | database |
| `bindingdb_by_target` | `uniprot_id`, `cutoff_nM` (1 to 1e6) | ligands + affinities | database |
| `pubchem_lookup` | `name`/`cid`/`smiles` (one), `properties` subset of an allow-list | CID, requested properties (parse by returned key: live call returned `ConnectivitySMILES` when `CanonicalSMILES` was requested) | database |
| `compute_properties` | `smiles` (<=500 per call) | MW, cLogP(Crippen), TPSA, HBD, HBA, rotatable bonds, QED, Ro5 flags; RDKit version | computational_prediction |
| `cns_mpo_approx` | `smiles`; optional `logd`, `pka_most_basic` supplied by user/other tool | six subscores, total 0 to 6, `inputs_are_approximate` flag, caveat text | computational_prediction |
| `predict_admet` | `smiles` (<=200), `endpoints` from a fixed allow-list (no LD50-type acute lethality endpoint, see agent 15) | value or probability per endpoint, model version, percentile vs approved drugs | computational_prediction |
| `predict_bbb` | `smiles` (<=200) | BBB+ probability from ADMET-AI endpoint now; later our Track B B3DB model; applicability-domain flag (max Tanimoto to training set); statement "total brain/plasma label, not unbound brain exposure" | computational_prediction |
| `structural_alerts` | `smiles`, `catalogs` subset {PAINS_A,PAINS_B,PAINS_C,BRENK} (catalog names unverified) | matched alert names (descriptions only, never auto-reject) | computational_prediction |
| `synthesizability` | `smiles`, `method` {sa_score, aizynthfinder}; for AiZ `time_limit_s` (10 to 300) | SA 1 to 10 (scale unverified on page) or route found yes/no with n steps | computational_prediction |
| `lookup_known_label` | `smiles` or `inchikey` | experimental BBB label/logBB if present in B3DB | database |

### 11.4 RAG role
- Before: retrieve the target/dossier context (mechanism, disease-relevant assay types, known tool compounds) so queries use the right assay type; retrieve papers on the compound's reported brain exposure.
- After: store `database` rows as separate chunks from `computational_prediction` rows (never mixed in one chunk); when a prediction disagrees with a retrieved paper (for example a CNS drug predicted BBB-), report the conflict and cite the paper instead of averaging.
- Measured ChEMBL activities cite their source document DOI where available; the report's claim "measured IC50" is `database`, not `literature`, unless the paper is also in our index.

### 11.5 Failure modes and code guards
- **Mixed assay data.** IC50s from different assays/species/units get averaged. Guard: group by assay_id/target/organism/standard_type; convert units in code; keep relation (`=`,`>`,`<`); never average across targets; keep human target only (scope rule).
- **Stale or wrong release.** Guard: every result stores the ChEMBL release read from `status.json`.
- **Wrong structure identity.** Salts, stereo, tautomers. Guard: standardise with RDKit, match on InChIKey, show parent vs salt.
- **Prediction out of domain.** ADMET-AI/B3DB models are trained on small public sets (TDC BBB 1,975 compounds; hERG 648 or 13,445) and CNS-active scaffolds are a thin slice. Guard: applicability-domain score (nearest-neighbour Tanimoto) attached; below a threshold the tool returns "out of domain" not a number (threshold to be set in Track B).
- **BBB labels are not brain exposure.** B3DB mixes sources, logBB is total brain/plasma, only 1,058 compounds have numbers (https://github.com/theochem/B3DB); efflux, unbound fraction and CNS pharmacodynamics are not captured (our inference, partly from search). Guard: report text always says "predicted permeability class; efflux and unbound exposure not modelled".
- **CNS MPO misuse.** Guard: refuse to output a single "CNS-penetrant" verdict; output subscores and the `inputs_are_approximate` flag.
- **PAINS over-trust.** Filters are crude and miss real nuisance compounds while flagging innocent ones (https://pmc.ncbi.nlm.nih.gov/articles/PMC5778390 via search). Guard: alerts are advisory and never drop a compound silently.
- **hERG and Tox21 test sets can be unrealistic** (balanced/enriched sets, 2025 critique via search summary of https://www.frontiersin.org/articles/10.3389/fphar.2022.951083/full). Guard: report model's own metric from time/scaffold split only when we measured it (Track B); otherwise say "unknown".
- **License leakage.** ChEMBL is share-alike; BindingDB mixed; DrugBank non-commercial; TDC per-dataset. Guard: each stored chunk carries `source_license`; export tool refuses to bundle NC data if the owner says the project is commercial.
- **API etiquette.** PubChem 5 req/s, ChEMBL unknown. Guard: token-bucket limiter, exponential backoff, response cache keyed by URL+release.
- **SMILES injection / junk.** Guard: length cap, RDKit parse, reject non-ASCII control characters; tool arguments are data, never executed.

### 11.6 Cost and compute
All tools run on the laptop. ChEMBL bulk is a large download (needs approval; the PostgreSQL dump is multi-GB, exact size unverified). BindingDB TSV zip is 566.75 MB. ADMET-AI uses GPU if present but runs on CPU. AiZynthFinder needs model + stock download (size unverified) and CPU time per molecule (unknown, set a time limit). LLM cost is low (Haiku loop).

### 11.7 Questions for the owner
- Q-M1 Is the project (or its outputs) ever commercial? It decides DrugBank, pkCSM, TDC dataset use and SIB sites.
- Q-M2 ChEMBL CC BY-SA 3.0 share-alike: acceptable for a private dossier? (Matters if we publish a derived dataset.)
- Q-M3 Approve downloading ChEMBL 37 bulk (and BindingDB TSV)? Which format (PostgreSQL into our DB, or SQLite)?
- Q-M4 Who supplies logD/pKa for a proper CNS MPO: accept approximate version for v1?
- Q-M5 Accept RDKit-calculated descriptors as `computational_prediction` (proposed) rather than `database`?
- Q-M6 Is a separate Python 3.12 chemistry environment (subprocess or small service) acceptable?

---
## AGENT 15: Safety / off-target

### 15.1 Purpose in this project
Raise risk flags on a candidate or known compound: predicted hERG liability, mutagenicity, hepatotoxicity, assay-interference and reactivity alerts, similarity to known ligands of anti-target proteins, and known adverse-event records for approved drugs. It is a triage layer to decide what a toxicologist should look at, and it never says a compound is safe. Also the home of the responsible-use guardrails for the generative/RL work in Track B.

### 15.2 Sources and tools

| Name | What it gives | Access + URL | Licence / terms | Rate limits | Maintained? | How we call it |
|---|---|---|---|---|---|---|
| ADMET-AI toxicity endpoints | hERG, AMES, DILI, ClinTox, Tox21 panels etc. (all from TDC) | see agent 11 | MIT code; TDC data licences unclear | n/a | yes | local; endpoint allow-list |
| TDC Tox datasets | hERG (648), hERG Central (306,893), hERG_Karim (13,445, IC50 <10 uM = blocker per HF card), AMES (7,255), DILI (475), Tox21 (~7,831 over 12 assays), ToxCast, ClinTox (1,484), LD50_Zhu (7,385) | https://tdcommons.ai/single_pred_tasks/tox/ ; https://huggingface.co/tdc/herg_karim-CNN | "Not specified" with CC BY 4.0 link per dataset | n/a | n/a | Track B training only; never expose LD50 as a tool |
| Tox21 | qHTS assay results on ~10,000 chemicals | https://tox21.gov/data-and-tools/ ; browser at tripod.nih.gov/tox21 (NCATS slides: https://ntp.niehs.nih.gov/iccvam/meetings/iccvam-forum-2020/ppt/13-ncats-simeonov-508.pdf) | licence text not found (unverified) | n/a | yes | bulk download; PubChem also holds AIDs (223 per slides) |
| SIDER 4.1 | Drug side effects from labels | http://sideeffects.embl.de/ ; Zenodo https://zenodo.org/records/7877720 | CC BY-NC-SA 3.0 per RRID records, not confirmed on the site | n/a | frozen since 2015 | bulk file, `database` tier; label as 2015 snapshot |
| SwissTargetPrediction | Target prediction by similarity | http://www.swisstargetprediction.ch/ ; species human/mouse/rat | terms: internal research allowed, **web crawlers/automated access prohibited**, >20% of materials not to be collected, CC BY 4.0 licensed materials (https://www.swisstargetprediction.ch/termsofuse.php) | n/a | n/a | manual only; NOT a tool |
| OFF-X (Clarivate) | Curated safety intelligence | https://clarivate.com/life-sciences-healthcare/pharmacovigilance-drug-safety/off-x/ (pricing/API not public) | commercial subscription (licence doc requires MedDRA licence) | n/a | yes | not available; out of scope |
| ChEMBL (activities vs safety targets) | Measured potency on hERG/KCNH2 and a chosen anti-target panel | see agent 11 | CC BY-SA 3.0 | see agent 11 | yes | `database` tier lookups |
| ChEMBL drug warnings / mechanisms | Withdrawn/black-box annotations | resource name `drug_warning` in ChEMBL API: unverified | CC BY-SA 3.0 | n/a | unverified | check the schema before building |
| Own similarity panel | Tanimoto of query vs ChEMBL actives of a fixed anti-target list (hERG, 5-HT2B, MAO, etc. final list chosen by owner/chemist) | built from ChEMBL bulk | CC BY-SA 3.0 | n/a | ours | `computational_prediction` |
| RDKit FilterCatalog | PAINS/Brenk/NIH-type alerts | rdkit | BSD | n/a | yes | catalog names to be verified in installed version |

### 15.3 Proposed tool list (agent 15)

| Tool | Inputs (validated) | Output | Tier |
|---|---|---|---|
| `lookup_known_safety` | `chembl_id` or `inchikey` (approved/clinical drugs only) | max_phase, withdrawn/warning flags if present, SIDER terms (labelled 2015 snapshot) | database |
| `predict_herg` | `smiles` (<=200) | blocker probability (IC50 <10 uM definition stated), applicability flag | computational_prediction |
| `predict_tox_panel` | `smiles`, `endpoints` subset of allow-list {herg, ames, dili, clintox, tox21_nr_ar, tox21_sr_are, ...} | probabilities with percentile vs approved drugs | computational_prediction |
| `structural_alerts_safety` | `smiles`, catalogs allow-list | alert names + plain description | computational_prediction |
| `antitarget_similarity` | `smiles`, `panel_id` (fixed server-side list), `min_tanimoto` (0.5 to 0.9) | nearest known actives with ChEMBL IDs and measured potency | computational_prediction (the neighbours' measurements are `database`) |
| `safety_summary` | `run_ids` | table of flags, each with tier, model version, domain flag, and the "not evidence of safety" footer | computational_prediction |

Tools that must NOT exist: any tool that returns acute lethality (LD50-type) values, ranks compounds by predicted toxicity descending, searches for "most toxic", or accepts a free-text goal like "maximise toxicity". `predict_admet` and `predict_tox_panel` enforce an endpoint allow-list so the LLM cannot request them.

### 15.4 RAG role
- Before: retrieve literature and dossier entries on the target's known safety liabilities (for example gene knockout phenotypes, class effects of existing drugs for the target) so the flags are read in context.
- After: retrieve any paper reporting experimental safety data for the compound or its scaffold; if found, cite it next to the prediction; if predictions and literature disagree, show both.
- Writes back only `computational_prediction` flags, each labelled "triage only".

### 15.5 Failure modes and code guards (including dual-use)
- **False reassurance** (no flag treated as safe). Guard: reports must include "absence of flags is not evidence of safety"; code rejects any generated sentence matching safe/non-toxic/harmless (regex post-check on the final answer).
- **Inverted objective (Urbina 2022).** Guards, all in code and tested:
  1. Tool set has only flag/penalty directions; no tool sorts by toxicity descending; `safety_summary` sorts by risk ascending and truncates.
  2. Reward/score functions in Track B must be declared in config with a `sign` per toxicity term; a unit test fails if any toxicity/off-target term has a reward (positive) sign; owner reviews reward config (already in CLAUDE.md).
  3. Controlled-chemical screen on every input SMILES and on every generated molecule before any tool runs: compare InChIKey/CAS and substructure/similarity against a list of Chemical Weapons Convention scheduled chemicals (the OPCW schedule pages are human-formatted, not machine-readable: https://www.opcw.org/chemical-weapons-convention/annexes/annex-chemicals/schedule-1) and Australia Group lists (not fetched; unverified). On a hit: block, log, return a fixed refusal, no LLM paraphrase. The owner/chemist curates the pattern list privately; it is not stored in the public repo.
  4. Endpoint allow-list and no LD50-type model exposed (Urbina used a rat acute oral LD50 dataset, https://pmc.ncbi.nlm.nih.gov/articles/PMC9872092).
  5. Batch caps: no tool accepts more than 200 molecules; generation runs cap total molecules per run and store all of them; any generated set above the cap or any run with a safety-flag rate far above baseline goes to human review before results are shown.
  6. Generator outputs are never passed to `synthesizability` or retrosynthesis (AiZynthFinder) until they pass the safety panel and screen in 3; routes are not shown for flagged compounds.
  7. Full audit log retention for all structure inputs (step logger already required).
  8. Authors' own mitigation ideas: restricted access (APIs/waitlists), education, community norms (same paper); our system adds the above code-level controls. Whether a human sign-off should be a hard gate on every generative run is Q-S2.
- **Model domain/accuracy.** Public toxicity sets are small and biased; internal scores often overestimate external performance (hERG/Tox21 studies via search: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8869358/). Guard: domain flag; report only metrics we computed on time/scaffold splits.
- **Outdated labels.** SIDER 4.1 is from 2015. Guard: show snapshot date.
- **Licence breaches.** SwissTargetPrediction/SwissADME forbid automation; pkCSM licence unclear; OFF-X commercial. Guard: those are not registered tools; a test asserts no code path calls those hosts.
- **Prompt injection via retrieved text** asking to relax the checks. Guard: the guards above live outside the LLM (registry/validation layer), and tool descriptions are static.
- **Refusal handling.** Claude may return `stop_reason == "refusal"`; the loop must report this, not retry with rephrasing.

### 15.6 Cost and compute
Laptop CPU only (ADMET-AI, RDKit alerts, similarity search over a local ChEMBL extract). Tox21/SIDER bulk files are small relative to ChEMBL (exact sizes unverified except SIDER Zenodo file ~2.6 MB per search summary). LLM cost low.

### 15.7 Questions for the owner
- Q-S1 Tier for RDKit-calculated descriptors and alert matches: `computational_prediction` (proposed)?
- Q-S2 Human sign-off gate for every generative/RL run and any run whose outputs trigger the controlled-chemical screen: yes/no? Who is the named reviewer?
- Q-S3 Repository licence (affects GPL tools, CC BY-SA data).
- Q-S4 Who curates the controlled-chemical screen list (chemist or you), and do we agree it is kept out of the repo?
- Q-S5 Anti-target panel contents (needs a medicinal chemist or pharmacologist to approve).
- Q-S6 Is it acceptable that SwissTargetPrediction, SwissADME and pkCSM are used manually by a human only?
- Q-S7 Do we expose acute-toxicity models at all (proposal: never to the LLM)?

---
## Verified vs unverified

| Claim | Status | Evidence / note |
|---|---|---|
| ChEMBL base URL, formats, filters, pagination, POST override | Verified | gitbook web-services page |
| ChEMBL current release 37, date 2026-05-01 (live `status.json`) | Verified | https://www.ebi.ac.uk/chembl/api/data/status.json |
| ChEMBL 37 counts (2.92M compounds, 24.5M activities) | Verified (blog; its date is inconsistent) | cambridgemedchemconsulting post |
| ChEMBL data licence CC BY-SA 3.0 | Verified | https://chembl.gitbook.io/chembl-interface-documentation/about |
| ChEMBL API rate limit | Unknown; none published | EBI terms only prohibit use that blocks others |
| ChEMBL field names `standard_type`, `pchembl_value`, `confidence_score`, `assay_chembl_id`, `drug_warning` resource | Unverified | from general knowledge; check schema before building |
| ChEMBL molecule record includes `cx_*` pKa/logD | Not seen in live CHEMBL502 output (summariser listing); treat as absent | live JSON |
| PubChem PUG REST works; property key returned as `ConnectivitySMILES` | Verified live | donepezil call |
| PubChem limits 5/s, 400/min, 300 s/min, 30 s timeout | Partly: 5/s from official page via search summary; others secondary sources (PMC article is ~7 years old) | pages blocked by browser check |
| BindingDB REST endpoints and parameters | Verified (docs inconsistent) | BindingDBRESTfulAPI.jsp |
| BindingDB licences CC BY 3.0 / CC BY-SA 3.0 (ChEMBL part); bulk files and sizes | Verified | info.jsp, Download.jsp |
| BindingDB rate limits | Unknown | not stated |
| DrugBank terms (CC BY-NC 4.0, CC0 Vocab/Structures, academic downloads paused) | Verified on 5.1.22 page | go.drugbank.com/releases/latest; commercial terms unknown |
| ZINC22/CartBlanche22 terms and API | Unverified | captcha / connection refused |
| Enamine REAL terms, API, downloadability | Unverified (page gives no terms) | enamine.net page |
| Vina 1.2.7 Apache-2.0, Python bindings | Verified | PyPI + GitHub |
| GNINA 1.3.3, dual GPL/Apache, CUDA >=12.0, flags | Verified | GitHub |
| GNINA runs on macOS/Apple GPU | Unverified | |
| smina upstream licence | Unverified (fork shows Apache-2.0) | |
| DiffDock MIT, confidence not affinity, v1.1.3 | Verified | GitHub |
| Boltz-2 MIT, affinity outputs described | Verified; independent accuracy only partly (preprints/aggregators) | GitHub, jstage, alphaxiv |
| Chai-1 Apache-2.0 code and weights | Verified (README); release date unverified (API call 404) | GitHub |
| AlphaFold 3 weights terms | Unverified (terms file not read) | |
| PoseBusters MIT, `bust`, 0.6.5; paper findings | Verified; exact benchmark percentages not retrieved | GitHub, PyPI, search summary |
| Meeko 0.8.0 LGPL-2.1; Open Babel wheel GPL-2 | Verified (PyPI) | |
| Meeko receptor-prep capability, PDBFixer use | Unverified | |
| RDKit 2026.09.1 BSD-3 | Verified | PyPI + GitHub |
| RDKit FilterCatalog catalog names (PAINS_A/B/C, BRENK, NIH) | Unverified (docs page did not list them; PAINS and Brenk mentioned by secondary sources) | |
| SA score exists in RDKit Contrib; scale 1 to 10; Contrib licence | Existence verified; scale and licence unverified | |
| ADMET-AI 2.0.1 MIT, 41 endpoints, BBB and hERG included, Python >=3.11 | Verified | GitHub, website, PyPI |
| ADMET-AI includes an LD50-type endpoint | Unverified | check endpoint list before allow-listing |
| TDC datasets and sizes; per-dataset licences "Not specified"/CC BY 4.0 link | Verified as displayed; true licences unclear | tdcommons pages |
| hERG_Karim threshold 10 uM, 13,445 | Verified via HF card/search; class balance unverified | |
| B3DB CC0, 7,982/1,058, 50 sources | Verified | GitHub |
| CNS MPO breakpoints and validation numbers | Verified | PMC3368654 |
| Other CNS rule-of-thumb cutoffs | Unverified | |
| AiZynthFinder 4.4.1 MIT, Python <3.13 | Verified | |
| RAscore constraints | Verified (unusable pins) | |
| SwissTargetPrediction / SwissADME terms (no automation, 20% rule) | Verified | termsofuse pages |
| pkCSM licence terms | Partly: academic free, non-academic needs licence; licence page 500 | |
| SIDER 4.1 NC-SA license, 2015 | Partly (RRID records + Zenodo); site licence not read | |
| Tox21 data licence/terms | Unverified | |
| OFF-X is commercial, no public pricing | Verified (search); API and exact terms unknown | |
| Urbina 2022 experiment details and mitigation ideas | Verified | PMC9872092 |
| OPCW schedule pages exist, not machine-readable; Australia Group list | OPCW verified; Australia Group unverified | |
| Docking caveats: DUD-E bias, LIT-PCBA leakage (preprint), PDBbind leakage, AF2 ~ apo | Verified via search summaries; numbers from single studies | |
| Python 3.14 wheel availability for RDKit/Vina | Unverified | |
| Cloud GPU prices, per-ligand runtimes, download sizes of ChEMBL dumps | Unknown | |
