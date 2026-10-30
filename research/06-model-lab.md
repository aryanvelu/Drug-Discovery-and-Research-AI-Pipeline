# Track B research: model lab (agents 6-19)

Researched 2026-10-29. Method: live pages fetched this session (URL beside each fact). Anything not confirmed on a live page is marked **unverified** or **unknown** and is collected in the last table. Compute times are my own estimates, labelled as such. Nothing was trained, downloaded or installed. Not legal advice.

## 0. Bottom line (read this first)

1. **Train ourselves (cheap, useful, defensible):** fingerprint + gradient-boosting/Chemprop property models on our neuro targets and BBB data; a CNS-specific reward function; RL fine-tuning of an existing generator (REINVENT 4 with its published priors). The value is in our data cleaning, splits, reward design and evaluation, not in a novel architecture.
2. **Do not train ourselves:** protein language models, structure predictors, or a large chemistry foundation model. Use ESM-2, AlphaFold DB, Boltz-2 etc. A 2025 benchmark of 25 pretrained molecular embedding models found nearly all show negligible or no improvement over plain ECFP fingerprints (https://arxiv.org/abs/2508.06199). Pretraining from scratch on a laptop will not beat that.
3. **Fine-tuning an open LLM is the weakest rung.** It has a possible **legal blocker**: Anthropic's Commercial Terms say the customer may not "access the Services to build a competing product or service, including to train competing AI models" (https://www.anthropic.com/legal/commercial-terms, Section D.4(a)). Our agent traces contain Claude outputs. Do not train on them without written clarification from Anthropic. Also Claude Haiku is so cheap (price in CLAUDE.md, not re-verified by me) that self-hosting rarely saves money (section 6.6).
4. **RL is feasible and the most instructive rung, but the output is only a list of computational predictions.** The real risks are reward hacking and dual use (sections 5 and 7). Hard-coded guardrails must exist before the first RL run.
5. **Order of work:** data + splits, then baselines, then (optionally) GNN, then RL with REINVENT 4, then LLM evaluation harness. Tokenizer, VAE and from-scratch LSTM/Transformer rungs are learning exercises; keep them small and time-boxed.

## 1. Train ourselves versus use existing models

| Need | Recommendation | Why (evidence) |
|---|---|---|
| Protein embeddings / function | **Use ESM-2** (MIT per HF card; 8M to 15B params). Do not train. | https://huggingface.co/facebook/esm2_t33_650M_UR50D (MIT, sizes). Source repo archived 2024-08-01 (https://github.com/facebookresearch/esm), so no new maintenance there. |
| Newer protein models (ESM C, ESM3) | Check licence before use. | https://github.com/EvolutionaryScale/esm says "available under the MIT license" and mentions an Acceptable Use Policy and pathogen/toxin keyword restrictions on the hosted platform. ESM3 open-model terms **unverified**. |
| Structure | **Use PDB, then AlphaFold DB** (CC-BY 4.0, >260M predictions: https://alphafold.ebi.ac.uk/). Cloud predictions only for gaps. | AlphaFold 3 code Apache-2.0 but weights under separate terms, obtainable only directly from Google, non-commercial route via AlphaFold Server (https://github.com/google-deepmind/alphafold3). **Boltz-2**: MIT, structure + affinity outputs, GPU recommended, Apple silicon support not stated (https://github.com/jwohlwend/boltz). |
| Small-molecule property prediction | **Train our own baseline** on our targets. Compare against any pretrained embedding, expect little gain. | https://arxiv.org/abs/2508.06199 (25 models, 25 datasets). |
| Chemistry language model | Use MoLFormer-XL as a feature extractor only if a baseline test shows gain. Apache-2.0, 46.8M params, trained on up to 1.1B ZINC+PubChem molecules, "not intended for molecule generation", needs `trust_remote_code=True` (https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct). Leakage warning: its pretraining data includes PubChem, which overlaps ChEMBL/TDC benchmarks. ChemBERTa licence **unverified**. |
| Generator for RL | **Use REINVENT 4's published priors**, then train our own small prior only as an exercise. | https://github.com/MolecularAI/REINVENT4/blob/main/NEWS.md ("All priors now on Zenodo", from 4.6). |
| Therapeutics-tuned LLM | Candidate to evaluate, not to train: TxGemma 2B/9B/27B, tuned from Gemma 2 on TDC (>15M data points, 66 tasks), gated behind Health AI Developer Foundations terms I could not read (https://huggingface.co/google/txgemma-9b-predict). |
| Reasoning, planning, literature synthesis, citation | **Claude API.** | Project rule: answers only from retrieved sources with verified citations. Small fine-tuned models lose general reasoning (section 6.7). |

**Honest summary of where training adds value:** (a) calibrated, auditable property models on exactly our target/endpoint definitions, with our own splits; (b) a CNS-aware multi-objective reward and our own evaluation harness; (c) team skill. **Where it adds nothing:** re-deriving what ESM-2, AlphaFold and public priors already give.

## 2. Datasets, licences, sizes

All sizes below were read from the cited page on 2026-10-29 unless marked.

| Dataset | Use | Size / version | Licence (as found) | Source |
|---|---|---|---|---|
| ChEMBL | Bioactivity, ADMET, pretraining | Release 37 dated May 2026; SQLite, MySQL, PostgreSQL, SDF, FASTA, RDF. File sizes not shown (**unknown**, multi-GB expected, **unverified**) | **CC BY-SA 3.0** (share-alike: ask whether a model or derived training set counts as an adaptation; owner/legal decision) | https://chembl.gitbook.io/chembl-interface-documentation/downloads ; https://www.ebi.ac.uk/chembl/ |
| PubChem | Large molecule set, BioAssay | Bulk FTP at https://ftp.ncbi.nlm.nih.gov/pubchem (Compound, Substance, BioAssay, etc.). Counts not read (**unknown**) | NCBI places no restriction itself, but contributors may claim rights; check provenance per source | https://pubchem.ncbi.nlm.nih.gov/docs/downloads ; https://www.ncbi.nlm.nih.gov/home/about/policies/ |
| ZINC | Purchasable compounds, docking | ZINC-22: >37 billion enumerated (paper abstract snippet, not the live site, which showed a captcha) | "Freely available" per paper; exact terms **unverified** | https://pubmed.ncbi.nlm.nih.gov/36790087/ |
| MOSES | Generative benchmark | 1,936,962 molecules (from ZINC Clean Leads, 4,591,276 before filters); ~1.6M train, 176k test, 176k scaffold test; metrics list: Valid, Unique, FCD, SNN, Frag, Scaf, IntDiv, Filters, Novelty, W1 on logP/SA/QED/MW | Code MIT; data licence **unverified** | https://github.com/molecularsets/moses |
| GuacaMol | Distribution-learning and goal-directed benchmarks | ChEMBL-derived; counts not stated on page | Code MIT; last changelog entry 2021-12-20, so lightly maintained | https://github.com/BenevolentAI/guacamol |
| TDC (PyTDC) | ADMET tasks, ADMET benchmark group, scaffold splits | Examples: BBB_Martins 1,975; CYP2D6_Veith 13,130; CYP3A4_Veith 12,328; Solubility_AqSolDB 9,982 | Code MIT; **per-dataset licences**, most pages show "Not Specified" with a CC BY 4.0 link, one (FreeSolv) CC BY-NC-SA 4.0 | https://tdcommons.ai/single_pred_tasks/adme/ ; https://github.com/mims-harvard/TDC |
| B3DB | Blood-brain-barrier | 7,982 classification (BBB+/BBB-), 1,058 logBB regression; from 50 sources | **CC0-1.0** | https://github.com/theochem/B3DB |
| BindingDB | Affinities | 3,241,782 measurements, 1,440,011 compounds, 11,509 targets (download page) | Not stated on download page (**unverified**) | https://www.bindingdb.org/rwd/bind/chemsearch/marvin/SDFdownload.jsp?all_download=yes |
| Tox21 | Toxicity panel | 12 assays (7 nuclear receptor, 5 stress response). Compound count and licence not on page (**unverified**) | Not stated | https://tripod.nih.gov/tox21/challenge/data.jsp |

**Neurodegeneration targets in ChEMBL** (human single-protein targets, found via the ChEMBL MCP in this session; counts are activity rows returned by the tool's "total" with pChEMBL >= 4, not curated datasets; ChEMBL version behind the MCP is v34 per the server description, so counts differ from release 37):

| Target | ChEMBL ID | Rows | Note |
|---|---|---|---|
| BACE1 | CHEMBL4822 | 12,683 (IC50) | Largest clean set; many peptidomimetics that will not be CNS-penetrant |
| LRRK2 | CHEMBL1075104 | 4,479 (IC50) | Some assays are mutant (G2019S): filter by `assay_variant_mutation` |
| MAO-B | CHEMBL2039 | 5,774 (IC50) | Mixed tissue/recombinant assays; mind species |
| GSK3B | CHEMBL262 | 3,996 (IC50) | Kinase selectivity confounds "activity" |
| Tau (MAPT) | CHEMBL1293224 | 95,345 (all types) | Dominated by PubChem qHTS "Potency" rows, many flagged Inconclusive: **not usable as-is** |
| Alpha-synuclein | CHEMBL6152 | 535 (all types) | Same qHTS ThS-binding artefacts; aggregation is an assay-readout problem, not a clean target label |

Takeaway: BACE1, LRRK2, MAO-B, GSK3B can support target-specific QSAR (thousands of points). Tau and alpha-synuclein aggregation cannot be modelled as ordinary activity labels from public data without heavy curation; plan them as a data-curation task, not a modelling task.

### 2.1 Building benchmarks that do not lie

- **Scaffold split:** group by Bemis-Murcko scaffold (RDKit), assign whole groups to train/val/test. TDC supports `get_split(method='scaffold')` (https://github.com/mims-harvard/TDC). Chemprop's scaffold-balanced option: **unverified** this session. Scaffold splits are still optimistic; add a **cluster split** (Butina on ECFP) as the harder check.
- **Time split:** ChEMBL activity records carry `document_year` (seen in MCP output). Train on <= year Y, test on > Y. Caveat: publication year is not assay year, and medicinal-chemistry series span years, so leakage through close analogues remains; report nearest-neighbour Tanimoto train-to-test distributions next to every score.
- **Cleaning rules (write once, version them):** standardise SMILES (salts, charge, tautomer), deduplicate by InChIKey, keep one species, one assay type per task, aggregate replicates by median, drop rows with data-validity comments, record the ChEMBL release. TDC and B3DB must be deduplicated against each other before pooling.
- **Pretrained-model leakage:** if we compare to MoLFormer, remove test molecules found in PubChem/ZINC or state the leak.
- **Report:** mean +- sd over >= 5 seeds, paired bootstrap, plus a trivial baseline (majority class, Random Forest on ECFP4). Log config, seed, data hash, library versions under `ml/`.

## 3. Tokenizers

| Option | What it is | Library (licence) | Tradeoff |
|---|---|---|---|
| SMILES regex (atom-level) | Split into atoms, bonds, ring digits, bracket atoms, `Cl`/`Br` as single tokens | Own ~10-line regex; the commonly cited pattern is from the Molecular Transformer work (**unverified** this session) | Small vocab (~40-100), chemically meaningful, easy to debug. Use as default. |
| Randomised SMILES | Augmentation: many valid strings per molecule | RDKit (BSD-3, https://github.com/rdkit/rdkit); REINVENT 4's TL has per-epoch randomisation (NEWS.md) | Big data-efficiency win for small sets |
| SELFIES | Grammar where every string decodes to a valid molecule | `selfies` (Apache-2.0; `encoder`/`decoder`, `split_selfies`) https://github.com/aspuru-guzik-group/selfies | Guarantees validity, but Skinnider (2024) gives causal evidence that the ability to emit invalid SMILES is **beneficial** to chemical language models (https://www.nature.com/articles/s42256-024-00821-x). Do not assume SELFIES is better; test both. |
| BPE / SentencePiece on SMILES | Learned sub-word units | Hugging Face `tokenizers`, `sentencepiece` (licences **unverified**) | Shorter sequences, can merge unrelated characters; benefit for property prediction is mixed in the literature I saw (snippets only: https://pubs.acs.org/jcisd8/article-abstract/63/7/1914/850309). Try after the regex baseline. |
| Protein | One token per amino acid plus specials (ESM-style); BPE explored in research (https://www.researchgate.net/profile/Maria-Sargsyan-5/publication/415164553_Vocabulary_Selection_Strategies_for_Protein_Language_Modeling/links/6abfc587b43d142169d03f19/Vocabulary-Selection-Strategies-for-Protein-Language-Modeling.pdf) | Use the ESM tokenizer shipped with the checkpoint | Do not invent our own; mismatched tokenizers break pretrained weights. |

Success criterion for rung 1: tokenize-then-detokenize round-trip is exact on 100% of a 100k-molecule sample; vocabulary and coverage reported; no `[UNK]` on test molecules.

## 4. The model ladder (libraries, compute)

Hardware facts verified: PyTorch MPS needs **macOS 15.0 or later**, does not support float64/complex128 (use float32; CPU for anything double precision) (https://docs.pytorch.org/docs/2.15/notes/mps.html). MLX-LM wiring memory needs macOS 15+ (https://github.com/ml-explore/mlx-lm). **Unknown:** the owner's MacBook chip and unified memory; this drives everything below. All times are my estimates, not benchmarks.

| Rung | Task | Libraries (licence) | Laptop (estimate) | Cloud GPU (estimate) |
|---|---|---|---|---|
| 1 | ECFP/RDKit descriptors + Random Forest / XGBoost / logistic regression | scikit-learn, XGBoost, RDKit (BSD-3) | Minutes per target on CPU | Not needed |
| 2 | Message-passing GNN | **Chemprop v2** (MIT; v1.7.1 final v1, v2 is a rewrite; https://github.com/chemprop/chemprop). PyTorch Geometric (PyG >= 2.3 needs only PyTorch; Python 3.10-3.14; its install page says nothing about MPS or macOS, so **MPS support unverified**) | <= 100k molecules: tens of minutes to a few hours; CPU fallback if an op lacks MPS | Minutes to an hour on one GPU |
| 3a | Clustering / chemical-space maps | RDKit, scikit-learn, UMAP | Minutes | Not needed |
| 3b | Autoencoder / VAE on SMILES | PyTorch | Small GRU VAE on MOSES-size data: hours | 1-4 GPU-hours |
| 3c | SMILES LM pretraining (masked or causal) | PyTorch / Hugging Face | Tiny model (<10M params) on 100k-1M SMILES: hours per run | 5-20 GPU-hours for a 20-50M model |
| 4a | LSTM generator | PyTorch; REINVENT 4's classical RNN prior is this architecture | A few hours on MOSES-scale data | 1-3 GPU-hours |
| 4b | Transformer generator | PyTorch / HF | Not recommended beyond toy size | 5-20 GPU-hours |
| 5 | RL (section 5) | **REINVENT 4** | Possible via `mps` device (4.8 NEWS) but slow for transformer priors | 1-6 GPU-hours per run, 10-30 runs for seeds/ablations |

GPU price anchor (verified on https://lambda.ai/pricing, 2026-10-29, on-demand per GPU-hour plus tax; prices change): A100 40GB $1.99; A6000 48GB $1.09; A100 80GB SXM $2.79; H100 SXM $3.99 to $4.29 depending on configuration; B200 $6.69 to $6.99. Runpod's pricing page returned no readable table (**unknown**). Rough rung costs: rung 3-4 cloud work **$10-100 total**; rung 5 **$40-400** (GPU-hours above x $1.09-$2.79), before docking. Choose the provider later; this is only a scale.

Success/stop for each laptop rung: define a wall-clock cap (for example 2 days) before starting; if a run exceeds 3x the estimate, stop and escalate rather than tune.

## 5. Reinforcement learning for molecules

### 5.1 Tool choice
**REINVENT 4** (AstraZeneca-led open-source framework; paper "Reinvent 4: Modern AI-driven generative molecule design", Loeffler et al., listed as *J. Cheminformatics* 2024 in search results; volume and page details unverified).
- Licence **Apache-2.0**; Python >= 3.11; PyTorch build chosen per processor type; macOS supported through MPS ("mac" processor type), Linux "fully validated", Windows less tested (https://github.com/MolecularAI/REINVENT4).
- NEWS lists "New in REINVENT 4.8" as the newest section (Apple GPU `mps` device, Chemprop v2 support, peptide enumeration, uv support). Whether 4.8 is the latest tagged release is **unknown** (GitHub Releases page empty). (https://github.com/MolecularAI/REINVENT4/blob/main/NEWS.md)
- Capabilities (NEWS): RL and transfer learning for de novo, scaffold hopping, R-group, linker design, molecule optimisation; staged learning (RL/curriculum); per-stage diversity filters; inception; Mol2Mol and LibInvent/LinkInvent transformers; plugin scoring components; Chemprop scoring; RDKit-descriptor components; REINFORCE variants (DAP, MAULI, MASCOF); TensorBoard logging; TOML/YAML config.
- OpenEye ROCS component needs a paid licence; we avoid it.
- Benchmark context: the PMO benchmark compares 25 algorithms on 23 tasks with a budget of oracle calls (https://arxiv.org/abs/2206.12411); a search snippet says REINVENT held up against newer methods, the paper itself was **not read**.

### 5.2 Algorithms, in order of how much we should do
1. **REINVENT 4 RL as shipped** (policy gradient with a prior anchor, REINFORCE-family). Start here. No custom RL code.
2. **Our own minimal REINFORCE** on an LSTM prior (200 lines of PyTorch): only as a teaching rung to understand baselines, KL/prior anchoring and variance.
3. **PPO / GRPO-style** group-relative advantages for SMILES policies: not in REINVENT; would be custom code. Hugging Face TRL's `GRPOTrainer` exists for LLMs (group of G samples per prompt, reward normalised within group, optional KL, programmatic reward functions, vLLM option) but it targets text LLMs, not a SMILES RNN (https://huggingface.co/docs/trl/main/en/grpo_trainer). Treat a SMILES GRPO as research with a stop condition: it must beat REINVENT RL on the held-out-scorer metric (5.5) at equal oracle budget, else drop it.

### 5.3 Reward design for CNS drugs (the owner reviews this; weights are config, never code)
Components (all with a transform into 0-1, geometric mean or weighted product so one bad term vetoes):

| Component | What | Notes / source |
|---|---|---|
| Target activity | QSAR model (rung 1/2) trained on ChEMBL target set, predicting pChEMBL | Must be an **ensemble with uncertainty**; reward = predicted value penalised by uncertainty and by distance to training set (applicability domain) |
| BBB permeability | Classifier on B3DB (CC0) | https://github.com/theochem/B3DB. B3DB labels are heterogeneous (50 sources). Use alongside, not instead of, CNS MPO |
| CNS MPO | Six physicochemical properties, desirability score 0-6, >= 4 often used as cut-off; 74% of marketed CNS drugs had >= 4 in the original work (Wager et al. 2010) | https://pubmed.ncbi.nlm.nih.gov/22778837/ ; https://pubmed.ncbi.nlm.nih.gov/26991242/. Property definitions are computed (cLogP, TPSA etc.); exact thresholds **to be transcribed from the paper by the builder and double-checked** |
| QED | Drug-likeness | RDKit (BSD-3) |
| SA score | Synthetic accessibility | RDKit Contrib `SA_Score`; presence in current RDKit distribution **unverified** (README does not mention it) |
| Structural alerts | PAINS, Brenk, reactive/toxicophore SMARTS as **hard vetoes** (reward = 0) | MOSES applies medicinal-chemistry and PAINS filters (https://github.com/molecularsets/moses) |
| ADMET penalties | hERG, CYP inhibition (TDC CYP sets), Tox21 stress/NR panels, P-gp efflux | **Penalty-only**; see guardrails |
| Property bounds | MW, logP, HBD, rotatable bonds, ring size, charged groups | Prevent degenerate corners (tiny lipophilic molecules game BBB models) |
| Novelty / diversity | Diversity filter (bucketed scaffold memory), Tanimoto to training actives <= cap | Built into REINVENT staged learning |

### 5.4 Reward hacking and how to detect it
Renz et al. show that optimisation can raise the optimised score while control scores (models trained on the same task from a different split or algorithm) stay flat, evading standard metrics (https://pubmed.ncbi.nlm.nih.gov/33386095/). Our plan:
- **Optimise on scorer A, judge on scorer B:** B trained on a disjoint split with a different architecture (for example A = XGBoost on ECFP, B = Chemprop). Report the gap A-B over RL steps; a widening gap is the alarm.
- **Distribution drift:** compare generated vs ChEMBL actives on MW, logP, TPSA, ring counts, fraction of sp3, formal charges, element counts every N steps; auto-stop on a z-score threshold.
- **Exploit patterns:** repeated substructures, long alkyl chains, unusual rings, hypervalent or exotic atoms, trivially tiny molecules. Add SMARTS tripwires, log hit rate.
- **Novelty without sanity:** also report the fraction passing alerts and SA score, and manually have a medicinal chemist inspect the top 50 (owner or advisor).
- **Uncertainty:** high predicted score with high ensemble variance is treated as a failure, not a win.
- **Stop condition:** if A-B gap exceeds a preset threshold or alert-pass rate falls below preset, halt and review. Thresholds are set by the owner before the first run.

### 5.5 Evaluation
- GuacaMol-style: validity, uniqueness, novelty, KL divergence, FCD; goal-directed tasks (https://github.com/BenevolentAI/guacamol). MOSES metrics for the unconditioned prior: Valid, Unique@1k/10k, FCD, SNN, Frag, Scaf, IntDiv, Filters, Novelty, Wasserstein on logP/SA/QED/MW (https://github.com/molecularsets/moses).
- **Novelty against everything we trained on** and against ChEMBL as a whole, by exact InChIKey and by max Tanimoto.
- **Held-out scorer** (5.4). **Retrospective test:** can the pipeline, with a time-split, rediscover (near-analogues of) later-published actives that it never saw? This is the strongest honest evidence we can get without a wet lab.
- Everything generated is labelled `computational_prediction`; no claim of efficacy (project rule).

### 5.6 Docking in the loop
AutoDock Vina is Apache-2.0 (https://github.com/ccsb-scripps/AutoDock-Vina); per-ligand runtime is **not stated** on its page. Illustration with an **assumed** 30 CPU-seconds per ligand: 100 RL steps x 128 molecules = 12,800 dockings = ~107 core-hours; a full 1,000-step run is ~1,000 core-hours. So: use docking only (a) to re-rank the final few hundred molecules, or (b) to build a surrogate model, never as the per-step reward on a laptop. Dock only against experimental structures or AlphaFold DB models with reported confidence; docking scores correlate weakly with affinity, treat as a filter. REINVENT 4 has a DockStream demo notebook in `contrib` (NEWS 4.5). Agent 10 already owns docking; coordinate.

## 6. Fine-tuning an open LLM

### 6.1 Candidate models and licences (verified on model cards 2026-10-29)

| Family / model | Licence found | Open source? | Notes / URL |
|---|---|---|---|
| **OLMo 3 / 3.1** (Ai2; 7B and 32B, Think and Instruct) | Apache-2.0 | **Closest to genuinely open:** card lists released training code (Open-Instruct, OLMo-Core, OLMo-Eval), checkpoints, and datasets (Dolma 3, Dolci); logs "coming soon" | https://huggingface.co/allenai/Olmo-3.1-32B-Think |
| **Gemma 4** (Google; E2B, E4B, 12B, 26B-A4B MoE, 31B) | Apache-2.0 on the Gemma 4 card; the older Gemma Terms of Use are a custom agreement (prohibited-use policy, redistribution duties, Google may restrict use) and say distilled/synthetic-data-trained models are "Model Derivatives" | Open weights, permissive licence; training data not released | https://huggingface.co/google/gemma-4-31B-it ; https://ai.google.dev/gemma/terms ; https://ai.google.dev/gemma/docs/gemma_4_license (shows Apache 2.0 text; its prohibited-use link I could not read) |
| **Ministral 3** (Mistral; 3B, 8B, 14B; base/instruct/reasoning) | Apache-2.0 (8B Instruct card) | Open weights, permissive | https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512 . Licences of other Mistral models (Large 4, Medium, Small 4) **not shown**; check each |
| **Qwen 3.8** (Alibaba; 27B dense seen; larger 180B "Flash-Next" seen) | Qwen3.8-27B card says Apache-2.0 | Open weights, permissive. A trade-press report says the largest Qwen3.8-Max model has a restrictive custom licence (secondary source, **unverified**) | https://huggingface.co/Qwen/Qwen3.8-27B . Small Qwen sizes (<= 8B) in the 3.8 generation **unverified** |
| **Llama** (Meta; latest on HF org = Llama 4 Scout 109B / Maverick 402B total params, April-May 2025) | **Llama 4 Community License**, effective 2025-04-05: >700M-MAU licence request clause; "Built with Llama" display; any distributed model trained from Llama outputs must have a name beginning "Llama"; incorporated Acceptable Use Policy; California law | **Not open source** (source-available custom licence; OSI status stated by Wikipedia via search snippet, secondary) | https://dev.meta.ai/llama/llama4/license/ ; https://huggingface.co/meta-llama (Llama 4 listed as current, nothing newer). Press says Meta's 2026 flagship went closed; **unverified**, I found no new open Llama after Llama 4. Llama 3.1 licence text is the same pattern (https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) |

**Open source versus open weights:** the Open Source AI Definition 1.0 requires the freedoms to use, study, modify and share, with sufficiently detailed data information, complete training/inference code under OSI licences, and parameters (https://opensource.org/ai/open-source-ai-definition). By that test OLMo 3 is the best fit; Gemma 4, Ministral 3 and Qwen 3.8 are open-weight with permissive licences (training data not released; my reading, no formal OSI assessment found); Llama is custom source-available.

**Recommendation:** Llama is the **worst** choice for us (naming and attribution obligations, no small recent models verified, huge latest models). Prefer **OLMo 3 7B** (transparency, Apache) or **Ministral 3 8B** or **Gemma 4 E4B/12B** (Apache) for a laptop-scale experiment. Final choice is the owner's (open item in CLAUDE.md).

### 6.2 Tooling
- **Hugging Face PEFT** (Apache-2.0; LoRA via `LoraConfig`, `get_peft_model`) https://github.com/huggingface/peft . **TRL** `SFTTrainer`/`GRPOTrainer` with `peft_config` and `quantization_config` for QLoRA (https://huggingface.co/docs/trl/main/en/grpo_trainer).
- **bitsandbytes** (MIT): its README table lists Apple silicon Metal (`mps`) with LLM.int8() and QLoRA 4-bit supported (from the development-branch table; whether that is in a tagged release is **unverified**) https://github.com/bitsandbytes-foundation/bitsandbytes .
- **MLX-LM** (MIT): `pip install mlx-lm`; low-rank and full fine-tuning, quantised models; needs macOS 15+ for memory wiring (https://github.com/ml-explore/mlx-lm). The page does not show exact LoRA CLI flags; read its LoRA guide before use.
- Biderman et al.: LoRA "learns less and forgets less" than full fine-tuning, and underperforms on hard domain learning such as continued pretraining; it is also sensitive to learning rate, target modules and rank (https://arxiv.org/abs/2405.09673).

### 6.3 Training data options
1. **Our own agent traces** (step logs). Citation-verifier pass/fail and tool-argument validation are **programmatic rewards** (verifiable). Permissible training signal: **rejection sampling / RLVR on the open model's own outputs** with the verifier as judge. Questionable: SFT on Claude-written traces (section 0, item 3). Needs Anthropic clarification in writing.
2. **PubMedQA** (MIT; 1k labelled, 61.2k unlabelled, 211k artificial) https://huggingface.co/datasets/qiaojin/PubMedQA .
3. **Mol-Instructions** (about 706k instructions: 148.4k molecule, 505k protein, 53k biomolecular text). Tagged CC BY 4.0 but the card says research-only, non-commercial; its task descriptions were generated with GPT-3.5-turbo (OpenAI terms may apply) https://huggingface.co/datasets/zjunlp/Mol-Instructions . Treat as non-commercial.
4. **TDC instruction sets** (what TxGemma used); licence per dataset, see section 2.
5. PMC open-access full text: article licences vary per article; the project already filters (CLAUDE.md); redistribution of training data is **unverified** here.

### 6.4 How many examples
All of this is my estimate, flagged unverified. For style/format (cite chunk IDs, refuse when nothing retrieved) about 1,000-5,000 clean, verified traces are a reasonable first try (the "less is more for alignment" result, LIMA, used ~1,000 curated examples; I did not read the paper). For reliable tool use across 14 agents, expect 10k+ traces, which will not exist for months. RLVR needs a prompt set of a few thousand tasks with machine-checkable answers.

### 6.5 Evaluating against Claude on our own tasks
Freeze a held-out set of tasks (never trained on), run Claude (Haiku 5.5 and Opus 5.5 per CLAUDE.md) and the candidate on the same retrieved context. Metrics, all programmatic: (1) citation-validity rate (every cited chunk ID retrieved; every quote verbatim <= 40 words), (2) unsupported-claim rate, (3) correct "not found" abstention rate, (4) tool-argument validity, (5) task accuracy where a gold answer exists, (6) latency and cost. Also test general reasoning on a small non-domain set to measure forgetting.

### 6.6 Costs (ranges only)
- Rental anchor, verified: A100 40GB $1.99/GPU-hr, A100 80GB SXM $2.79, H100 SXM $3.99-$4.29 (https://lambda.ai/pricing, plus tax, subject to change).
- QLoRA SFT of an 8B model on 5k examples: a few GPU-hours on one A100 (estimate) = **roughly $5-$30**. GRPO/RLVR with generation: 20-100 GPU-hours (estimate) = **roughly $40-$400**. Allow 2-3x for failed runs.
- Self-hosting inference 24/7 on one A100 40GB at $1.99 is about $1,430 per month (1.99 x 720 h). The CLAUDE.md price for Haiku 5.5 ($0.10 / $0.50 per M tokens, not re-verified by me) would cover about 14 billion input tokens for that money. Self-hosting is only cheaper at very high volume or if data must not leave our machine.

### 6.7 Risk: the small model loses
A 7-8B fine-tune will almost certainly be worse than Claude at multi-step reasoning, conflicting-evidence synthesis and long-context citation, and LoRA is documented to learn less (above). Expect it to match Claude only on narrow, well-formatted sub-tasks (routing, field extraction, argument filling). Gate: do not deploy unless it matches or beats Haiku 5.5 on metrics 1-4 on the frozen set at lower total cost. Otherwise keep it as a research artefact.

## 7. Responsible-use guardrails (hard-coded, tested)

Context: Urbina et al. showed that flipping the toxicity term of a drug-design model's objective produced about 40,000 candidate molecules in under six hours, including a known nerve agent, without synthesising any; they recommend controlled APIs, codes of conduct, a misuse-reporting channel and ethics training (https://pmc.ncbi.nlm.nih.gov/articles/PMC9544280/). Generation is defensible science only with structural controls:

1. **Reward allow-list in code.** The reward loader rejects any config in which a toxicity, hERG, Tox21, cytotoxicity or off-target term has a positive sign or is used as a goal. Unit test with a mocked config; also a hash of the reward config is logged and a change requires the owner's explicit approval (CLAUDE.md already says maximising toxicity is never allowed).
2. **No objective reversal.** No code path may maximise a predicted-toxicity model's output or minimise a safety-model output; assertion in the scoring wrapper.
3. **Output screen before anything is saved or displayed:** substructure and similarity screens against chemical-weapons and controlled-substance lists. The owner must name the lists to use (for example CWC schedules, national controlled-substance lists); I did not verify any list. Flagged molecules are dropped, counted and logged, never shown.
4. **Target allow-list.** Generation allowed only for targets on an owner-approved list. Note that acetylcholinesterase is both an Alzheimer's drug target and the target class of nerve agents, so any cholinesterase-directed generation requires explicit sign-off and stricter screening. The same applies to other neuroactive classes the owner marks sensitive.
5. **No synthesis route.** Generated molecules are never passed to retrosynthesis, ordering or vendor-search tools; no integration of generator output with purchasing.
6. **Containment.** No public API for the generator; weights and generated sets stay private and are never committed (CLAUDE.md rule); outputs written to a restricted `ml/` folder; rate limit per run; full audit log of config, seed, prior, scorer versions.
7. **Human-only scope.** No pathogen, toxin or non-human sequence generation. Protein generation is out of scope entirely (ESM's hosted platform likewise restricts pathogen and toxin sequences per its README).
8. **Language.** All generated structures are "computational predictions", tier `computational_prediction`; never "candidate drug" or "active" without an experiment.
9. **Claude's own refusals** (`stop_reason == "refusal"`) must be surfaced, not retried around.
10. **Review loop.** A named human reviews top-N molecules and any filter hit before a result is released to other agents; a misuse-reporting contact is recorded.

## 8. Phased experiment plan

Costs are order-of-magnitude ranges built from the verified Lambda list prices plus my time estimates. "Owner must decide" lists approvals required first (CLAUDE.md: no cloud spend, large downloads or licence assumptions without approval).

| Rung | Goal and deliverable | Success criteria | Stop conditions | Rough cost | Owner must decide first |
|---|---|---|---|---|---|
| 0. Foundations | Pick Mac spec; `ml/` layout; cleaning + split code; dataset manifest with licence per source | Pipeline reproduces an identical split from a seed; manifest complete | A needed dataset has an unusable licence | $0 | Which datasets (ChEMBL CC BY-SA implications, BindingDB/Tox21/ZINC terms still to check); download sizes; where data lives (outside git); guardrails 1-6 coded and tested |
| 1. Tokenizers + classical baselines | SMILES regex tokenizer, optional SELFIES, ECFP + RF/XGBoost on B3DB, 4 neuro targets, 3-5 TDC ADMET sets | Scaffold-split and time-split scores with CIs; every claim vs trivial baseline | Baseline not above trivial on a split: fix data before modelling more | $0 (laptop days) | Approve BBB and target list; accept CC0/CC BY terms |
| 2. GNN | Chemprop v2 on the same splits; optionally PyG | Statistically better than rung 1 on at least one endpoint, or documented "no gain" | No gain after fair tuning on 2 tasks: stop GNNs | $0-30 | Cloud GPU yes/no (small) |
| 3. Unsupervised | Clustering/space map; small VAE; small SMILES LM on MOSES | Valid-SMILES rate and MOSES metrics reported; embeddings tested as features vs ECFP | Embeddings do not help (expected given the benchmark in section 0): keep as learning artefact, stop | $0-60 | Cloud spend cap |
| 4. Generative | LSTM then small Transformer on MOSES/ChEMBL subset | MOSES metrics in the published range of baselines (I did not read the published numbers); novelty, uniqueness, scaffold diversity reported | Cannot match published LSTM baseline in 2 attempts: switch to REINVENT priors | $10-100 | Cloud spend cap; whether prior is trained on ChEMBL (CC BY-SA) |
| 5. RL | REINVENT 4 with published prior, CNS reward, diversity filter, held-out scorer, 3 neuro targets, 5 seeds | Beats the random-from-prior baseline on both scorer A and held-out scorer B; passes alerts/SA; retrospective time-split rediscovery of near-analogues | Gap A-B widens past preset limit; guardrail screen triggers repeatedly; no improvement in B | $40-400 | **Reward config and weights (owner reviews)**; allowed targets; screen lists; thresholds; priors' licence from Zenodo (**not read**) |
| 6. Docking add-on | Re-rank top-N with Vina or surrogate | Rank correlation of surrogate with docking reported; no claim of affinity | Compute > preset cap | $20-200 (CPU/GPU hours) | Structure source; coordinate with agent 10 |
| 7. LLM evaluation harness | Frozen eval set; Claude vs one untuned open model (zero training) | Harness runs; baseline numbers recorded | Fewer than 200 verified eval tasks: wait for more traces | $0-20 | Which model (licence); **Anthropic written answer on training with outputs** |
| 8. LLM fine-tune | QLoRA SFT on non-Claude data or RLVR on own outputs | Matches/beats Haiku 5.5 on metrics 1-4 at lower cost (6.7) | Fails gate or forgets general reasoning: archive and stop | $5-400 | GPU spend cap; model choice; training-data licences; whether Claude-derived traces are allowed |

Cross-cutting: each rung ends with a short report in `ml/` (config, seeds, data hash, library versions, results, failures), reviewed before the next rung begins. Weights and datasets are never committed.

## 9. Open questions for the owner

1. MacBook chip and RAM (unknown; decides what runs locally).
2. Is a ChEMBL-trained model compatible with CC BY-SA 3.0 for your intended use (private research vs anything shared)?
3. Written confirmation from Anthropic on training an open model using outputs of Claude (Commercial Terms D.4(a)).
4. Which sensitive target classes and screening lists (section 7) apply.
5. Cloud provider and monthly spend cap.
6. Whether RL stays strictly in-silico with no synthesis plans ever attached (recommended).

## 10. Verified versus unverified

"Verified" means read on a live page this session (URL in the text above). Everything else is unverified.

| Claim | Status |
|---|---|
| REINVENT4 licence Apache-2.0, Python >= 3.11, mps support, NEWS "4.8" newest section | Verified (GitHub README, NEWS.md) |
| REINVENT4 latest tagged release number/date | Unknown (Releases page empty) |
| REINVENT4 paper venue (J. Cheminformatics 2024) | Unverified (search results only) |
| PMO benchmark: REINVENT competitive | Unverified (abstract/snippet only, paper not read) |
| ChEMBL release 37 (May 2026); data CC BY-SA 3.0 | Verified (ChEMBL pages) |
| ChEMBL file sizes | Unknown |
| ChEMBL target IDs and row counts in section 2 | Verified via ChEMBL MCP tool (backend v34 per server description), not against release 37 |
| PubChem policy statements | Verified (NCBI policies and PubChem downloads page) |
| PubChem counts, per-source licences | Unknown |
| ZINC-22 size and "freely available" | Unverified (paper abstract via search; live site blocked by captcha) |
| ZINC terms of use | Unverified |
| MOSES counts, filters, metrics, MIT code | Verified (GitHub README) |
| MOSES data licence | Unverified |
| GuacaMol MIT, last changelog 2021-12-20 | Verified |
| GuacaMol dataset size / ChEMBL version | Unknown |
| TDC MIT code; ADME dataset sizes; per-dataset licences "Not Specified/CC BY 4.0 link" | Verified (tdcommons.ai, GitHub) |
| TDC underlying source licences (e.g. BBB_Martins) | Unverified |
| B3DB counts, CC0, 50 sources | Verified (GitHub) |
| BindingDB counts | Verified; BindingDB licence unverified |
| Tox21 12 assays | Verified; compound count and licence unverified |
| SMILES regex pattern origin (Molecular Transformer) | Unverified |
| SELFIES Apache-2.0 and API; Skinnider 2024 claim | Verified (README; Nature MI abstract snippet) |
| BPE/SentencePiece library licences, BPE-vs-atom benchmark conclusions | Unverified |
| RDKit BSD-3 | Verified |
| RDKit Contrib SA_Score shipping status | Unverified |
| Chemprop v2 MIT, v1.7.1 final v1 | Verified |
| Chemprop MPS support; PyG MPS support | Unverified (pages silent) |
| PyG >= 2.3 needs only PyTorch; Python 3.10-3.14 | Verified |
| PyTorch MPS: macOS 15+, no float64 | Verified (docs 2.15) |
| MLX-LM MIT, macOS 15+ memory wiring | Verified |
| bitsandbytes MIT, Metal QLoRA support | Verified for dev-branch table; release status unverified |
| PEFT Apache-2.0 | Verified |
| TRL GRPOTrainer description | Verified (docs page, first 100k characters) |
| ESM-2 MIT and sizes; ESM repo archived 2024-08-01 | Verified |
| ESM C / ESM3 licences | Unverified (repo text says MIT for "these models"; ESM3 not read) |
| ChemBERTa licence | Unverified |
| MoLFormer Apache-2.0 | Verified |
| AlphaFold DB CC-BY 4.0, >260M structures | Verified |
| AlphaFold 3 code Apache-2.0; weights separate terms from Google | Verified; full weights terms not read |
| Boltz-2 MIT | Verified; Apple silicon support unknown |
| AutoDock Vina Apache-2.0 | Verified; runtime per ligand unknown (30 s used only as a stated assumption) |
| Praski et al. 2025 benchmark conclusion | Verified (arXiv abstract via search) |
| Renz et al. failure modes | Verified (abstract only) |
| Urbina et al. dual-use facts | Verified (PMC summary) |
| CNS MPO 74% of marketed CNS drugs >= 4; scale 0-6 | Verified (PubMed abstract snippet); exact property thresholds not read |
| Llama 4 licence terms and effective date 2025-04-05 | Verified (dev.meta.ai licence page) |
| Llama 4 is newest open Llama; Meta flagship closed in 2026; Llama not OSI-open | Latest-on-HF verified; others unverified (secondary sources) |
| OLMo 3 Apache-2.0 and open artefacts | Verified (HF card) |
| Gemma 4 Apache-2.0; old Gemma ToU terms | Verified; Gemma prohibited-use policy contents unverified |
| Ministral 3 8B Apache-2.0 | Verified; other Mistral model licences unknown |
| Qwen3.8-27B Apache-2.0 | Verified; Qwen3.8-Max licence and small Qwen3.8 sizes unverified |
| OSI Open Source AI Definition 1.0 | Verified |
| Anthropic Commercial Terms D.4(a) text | Verified |
| TxGemma facts; HAI-DF terms | Verified for model card; terms themselves not read |
| Mol-Instructions, PubMedQA licences | Verified (HF cards) |
| LoRA Learns Less and Forgets Less claims | Verified (arXiv abstract via search) |
| LIMA ~1,000 examples | Unverified (blog snippet only) |
| Lambda GPU prices (A100 40GB $1.99, 80GB SXM $2.79, H100 $3.99-$4.29, A6000 $1.09, B200 $6.69-$6.99) | Verified 2026-10-29, subject to change |
| Runpod prices | Unknown (page had no readable table) |
| Claude Haiku/Opus prices | Taken from CLAUDE.md, not re-verified |
| All compute times, example counts, rung costs, "1-6 GPU-hours per RL run" | My estimates, not benchmarked |
