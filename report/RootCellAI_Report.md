# Cross-Study Calibration, Unseen-Tissue Rejection Failure, and Multi-Source Label Sensitivity in Plant Single-Cell Annotation

**RootCellAI Benchmark Technical Report (v2.0) · Mu Liang**

## Abstract

Automated cell-type annotation in plant single-cell RNA sequencing (scRNA-seq) is routinely benchmarked on within-study random splits, leaving cross-laboratory generalization, confidence-threshold transfer, unseen-tissue rejection, and silver-standard label dependence insufficiently audited. Across four independent *Arabidopsis thaliana* root droplet scRNA-seq studies harmonized in scPlantDB (`SRP171040`, `SRP173393`, `SRP182008`, `SRP235541`; `K = 4`, `52,384` six-tissue closed-set cells on `32,241` TAIR10/Araport11 AGI loci plus `7,940` outside-closed-set cells), we report a unified four-question diagnostic benchmark (`RQ1`–`RQ4`) and preregister a prospective nine-study expansion (`K = 9`, `261,139` six-class cells). First (**RQ1**, `v1.2.1` deterministic GPU weights), 5-fold pooled random-split Macro-F1 overstated leave-one-study-out (LODO) Macro-F1 across all 20 study-by-model comparisons (`0.833`–`0.955` random vs. `0.728`–`0.764` LODO; drops of `+0.105` to `+0.191`), driven by bidirectional `Columella` ↔ `LRC` confusion whose dominant direction reversed across studies while nearest-centroid classification led unseen-study `Endodermis` F1 (`0.90`). Second (**RQ2**, `v1.2.1` GPU weights), selecting 90%-target maximum softmax probability (MSP) cutoffs on held-out training studies—rather than temperature scaling itself—stabilized outer target-coverage error `|c − 0.90|` (`A / B / U` in percentage points: `LogReg` `4.6 / 3.1 / 1.9`, `LightGBM` `15.6 / 3.4 / 3.5`, `MLP P0` `7.7 / 2.4 / 2.2`, `MLP ensemble` `9.4 / 2.8 / 2.4`), whereas inner-LODO temperature scaling (`B`) reduced `MLP P0` negative log-likelihood (`1.66` → `0.79` → `0.63`) and 15-bin expected calibration error (`0.166` → `0.130` → `0.075`) without removing study-specific `Endodermis` coverage gaps (`−8.8` to `+6.5` pp). Third (**RQ3**, `v2` CPU-retrained exact 11-tensor `ResidualMLP` across 24 leave-one-tissue × leave-one-study rotations, with a 16-tensor two-layer residual block reported alongside as an architectural-deviation sensitivity control), `MLP-11 MSP-B` rejected only **30.66%** of held-out unseen root tissue cells at matched 90% known-tissue acceptance (**26.09%** under locked inner-LODO deployment at **91.46%** known acceptance), misaccepting **69.34%** of unseen-tissue cells. Pre-specified L2-kNN + MSP dual gates (`5+5` and `8+2`) improved matched rejection by only **+1.07 pp** and **+2.84 pp** (`< 10.0 pp` threshold; **No-Go**; `16-tensor`: `+0.46` / `+1.58` pp). Reporting matched-90% and locked-deployment conventions side by side across all scorers exposed severe deployment threshold shrinkage on secondary `MLP-11 Mahalanobis` (`45.42%` matched to `34.63%` deployed, with `+2.32 pp` wider `Endodermis` gap), library-depth confounding in external `GSE167135` leaf controls (where detected AGI count alone rejected **58.27%** of guard cells under deployment across `ATML1p` vs. `TMMp` libraries), and **+20.91 pp** (`+7.22 pp` QC-retained) false-rejection drift on `LightGBM -max(raw_logits)` under 10% binomial UMI thinning (though thinned root rejection at `450` / `442` UMI remained **19.47%** / **19.63%** vs. **92.31%** on same-depth `TMMp` leaf mesophyll). Fourth (**RQ4**), multi-source auditing confirmed `100.00%` concordance (`κ = 1.000`) between `CellBlaster` and `scPlantDB` (shared annotation origin), `87.75%` (`κ = 0.845`) with `Shahan` on three reused libraries, and `60.42%` (`κ = 0.524`) against independent FACS-sorted references (`PRJNA323955` + `GSE7631`); across 200 FACS-retrained models, `MLP-11` dual gates remained No-Go (`+1.94` / `+3.75` pp) while `LightGBM -max(raw_logits)` achieved `+13.59 pp` matched gain but breached deployment coverage stability (`7.86 pp > 5.0 pp` MAD). Finally, we correct three historical `v1.2.1` interpretations—decomposing `B ∪ C ∪ D` HVG hits (`B = 0` in 33/33 splits, `C = 0–27`, `D = 460–597`) with HVG-matched random controls (`A1`) and 3-seed `MLP` (`-0.26 pp`), replacing causal suberin-protoplasting claims with descriptive counts, and resolving `MLP-11` Integrated Gradients non-convergence via `α = t^4` 256-point Gauss–Legendre quadrature (`P95: 0.6722 → 2.17 × 10⁻¹⁵` across `4,879` cells and `487,900` real-reference paths across `MLP-11`/`MLP-16`, updating primary marker enrichment from `6/12` to `7/12`)—and commit a locked public preregistration (`PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`) for prospective `K = 9` evaluation with zero prior outer-fold fits on the five expansion studies.

## 1. Introduction and Related Work

Deploying single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to simultaneous shifts in protoplast dissociation protocols, developmental zone sampling, reporter backgrounds, sequencing depth, and reference annotation granularity [Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026]. While supervised deep learning, gradient-boosted trees, and large pre-trained foundation models achieve high accuracy under within-study cross-validation [Abdelaal et al., 2019; Lu et al., 2026], recent cross-domain benchmarks of plant scRNA-seq foundation models at ICLR 2026 demonstrate pronounced sensitivity to experimental domain shift when evaluated across unseen studies and protocols [On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental Shift, 2026]. Reliable cross-study deployment requires three properties beyond closed-set top-1 accuracy (**RQ1**): (i) transferable confidence calibration and selective-acceptance cutoffs (**RQ2**) [Guo et al., 2017; Yu et al., 2022; Jones et al., 2021; Rabanser & Papernot, 2025]; (ii) rejection of genuinely unmodeled tissues or out-of-distribution (OOD) cell states when both the tissue and the laboratory are unseen (**RQ3**) [Khatri & Bonn, 2022; Corbetta et al., 2024; Lopez-De-Castro et al., 2025]; and (iii) robustness to silver-standard reference label provenance and technical confounders (**RQ4**).

This v2 technical report consolidates and extends the RootCellAI *A. thaliana* root benchmark (`K = 4` diagnostic studies, `52,384` closed-set cells) across four bounded research questions while issuing three methodological corrections to our initial `v1.2.1` report and preregistering a prospective `K = 9` expansion:

- **RQ1–RQ2 (Retained closed-set generalization and threshold-transfer baseline; `v1.2.1` GPU weights):** Quantifying the paired 5-fold random vs. outer-LODO Macro-F1 drop across five model configurations and separating held-out-study threshold selection (`U` vs. `A`) from multi-domain temperature scaling (`B` vs. `U`) at 90% target coverage.
- **RQ3 (New cross-study unseen-tissue rejection benchmark; `v2` CPU-retrained 11-tensor `ResidualMLP`):** Testing whether calibrated `MSP-B`, pre-specified L2-kNN + MSP dual gates (`5+5`, `8+2`), 2×2 embedding × normalization variants, Mahalanobis distance, class-conditional conformal prediction sets, or tree/linear scorers can reject held-out root tissues across 24 leave-one-tissue × leave-one-study rotations—reported strictly under **both** matched-90% known-acceptance and locked inner-LODO deployment conventions, alongside synthetic count permutations, external `GSE167135` leaf controls [Lopez-Anido et al., 2021], and known-root binomial UMI thinning.
- **RQ4 (Multi-source label audit and 200-model FACS retraining sensitivity):** Auditing cell-by-cell concordance of `scPlantDB` against `CellBlaster`, `Shahan et al. (2022)`, and cluster-free FACS-sorted bulk references (`Li et al., 2016` [`PRJNA323955`] + `Gifford et al., 2008` [`GSE7631`]), followed by full 200-model retraining under independent FACS labels.
- **Historical `v1.2.1` corrections and `K = 9` public preregistration (`v1.0`):** (1) Decomposing the `3,873`-locus `B ∪ C ∪ D` deletion (`B = 0` HVGs in all 33 splits; `D = 460–597` HVGs) with training-HVG-matched random controls (`A1`) and 3-seed `MLP` verification; (2) removing unsupported causal claims linking sparse suberin-panel counts (`3 / 0 / 84 / 3`) to protoplasting resistance; (3) resolving `MLP` Integrated Gradients completeness residuals (`67.22% → 2.17 × 10⁻¹⁵` P95) via `α = t^4` 256-point Gauss–Legendre quadrature across `487,900` real-reference paths and updating marker enrichment (`6/12 → 7/12`); and (4) publishing a cryptographically locked preregistration (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`) for prospective evaluation across five untouched expansion studies (`S_new`, `208,755` six-class cells; `K = 9` total `261,139` cells).

## 2. Diagnostic Cohort (`K = 4`), Provenance, and Split Design

Five candidate *A. thaliana* root droplet scRNA-seq studies in scPlantDB [He et al., 2024] were screened (`DATA.md`). `SRP330542` [Graeff et al., 2021] contained only brassinosteroid-perturbed libraries (0 untreated wild-type controls) and was excluded prior to modeling. Across the four eligible studies (`SRP171040` [Ryu et al., 2019], `SRP173393` [Denyer et al., 2019], `SRP182008` [Zhang et al., 2019], `SRP235541` [Wendrich et al., 2020]; 9 Col-0 wild-type or developmental GFP/YFP reporter libraries across 19 runs), `88,520` H5AD records were deduplicated by composite cell key (`13,116` consistent duplicates collapsed to highest UMI; `316` label-conflicting rows removed) and filtered to remove `14,764` mutant records (`rhd6`, `gl2`, `shr-3`). All `60,324` retained cells satisfied conservative QC (`≥ 200` detected genes, `> 0` UMI) on the shared `32,241`-gene TAIR10/Araport11 AGI universe (Figure 1a, Table 1).

![Figure 1: Diagnostic cohort selection, parallel closed/outside partition, tissue mix, and split sizes](../figures/fig1_cohort_splits.png)

| Study | Source reference | H5AD rows | Closed-set n | Outside n | Ref. Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |
|---|---|---:|---:|---:|---:|---:|---:|
| SRP171040 | Ryu et al. (2019) | 33,956 | 20,631 | 549 | 2,230 (10.8%) | 31,753 | 3 / 2,227 |
| SRP173393 | Denyer et al. (2019) | 13,252 | 7,750 | 3,514 | 452 (5.8%) | 44,634 | 0 / 452 |
| SRP182008 | Zhang et al. (2019) | 13,514 | 11,877 | 1,637 | 854 (7.2%) | 40,507 | 84 / 770 |
| SRP235541 | Wendrich et al. (2020) | 27,798 | 12,126 | 2,240 | 1,343 (11.1%) | 40,258 | 3 / 1,340 |
| **Total** | **K = 4 diagnostic** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | **33 closed + 24 OOD** | **1/4 ≥ 50 (descriptive)** |

Ontology harmonization (`configs/cell_ontology_map.csv`) partitioned the `60,324` QC-passing cells into **52,384 closed-set cells** across six universally supported root tissues (`Columella`, `Cortex`, `Endodermis` [`4,879` cells], `Epidermis`, `LRC`, `Stele`; Figure 1b) and **7,940 outside-closed-set cells** (`3,584` cell-cycle phase [`G2/M phase` `1,619`, `S phase` `1,425`, `G1/G0 phase` `540`], `1,795` `Meristematic cell`, `1,393` `Unknow`, `911` parent-level unresolved `Root cap`, and `257` `Stem cell niche`). Because `96.8%` of these `7,940` cells represent cell-cycle states, meristematic progenitors, unassigned clusters, or parent `Root cap` labels subsuming `Columella` and `LRC`, they cannot serve as a controlled unseen-tissue OOD benchmark—motivating our 24-rotation leave-one-tissue × leave-one-study design in Section 3.2. For the 6-locus suberin-associated `Endodermis` panel (`AT3G11430`, `AT5G58860`, `AT5G41040`, `AT5G22500`, `AT3G44540`, `AT3G44550` [Serra & Geldner, 2022]; positive defined as `≥ 2/6` detected loci), descriptive counts were `3`, `0`, `84`, and `3` across the four studies (Supplementary Figure S2); because only `1/4` studies reached the pre-specified `≥ 50` support floor, suberin subgroup modeling was not executed, and no causal inference regarding protoplasting resistance is drawn from these counts.

## 3. Methods

### 3.1 Fold-Isolated Preprocessing, Model Provenance, and HVG Variance Audit

Within every training partition independently, top `2,000` highly variable genes (HVGs) were selected strictly on training-set raw integer UMI counts via Seurat v3 (`flavor="seurat_v3"`, `batch_key="study"` whenever `≥ 2` training studies were present), followed by full-32,241-AGI CP10K normalization, `log1p` transformation, and training-fitted per-gene z-score standardization (`StandardScaler`, clipped to `[−10, +10]`). **Weight provenance transparency:** Closed-set `RQ1` and `RQ2` tables (Table 2, Supplementary Tables S1–S2) retain the sealed `v1.2.1` deterministic GPU weights (`protocol-v1.2.1`; `Centroid`, `L2 LogReg`, `LightGBM`, single-seed `MLP P0` [seed `20261222`], and 3-seed `MLP ensemble` across 33 closed-set partitions). All `v2` leave-tissue OOD (`RQ3`), positive-control, UMI-thinning, FACS-retraining (`RQ4`), and converged Integrated Gradients analyses use CPU-retrained weights (`PyTorch+cpu` deterministic float32) of the **exact restored `v1.2.1` 11-tensor `ResidualMLP`** (`579,462` parameters on `2,000` HVGs: `[256, 128]` with `LayerNorm`, `SiLU`, `Dropout(0.2)`, and a bias-free linear skip `256 → 128` summed with the main `256 → 128` projection; AdamW `lr = 10⁻³`, `weight_decay = 10⁻⁴`, batch size `512`, `30` epochs). On the four outer-LODO 6-class folds, CPU-retrained `MLP-11` achieved Macro-F1 of `0.7086`, `0.7151`, `0.7405`, and `0.8869` (four-study equal mean `0.7628`, `results/v2/cpu_sixclass_acceptance.csv`), passing the pre-specified hard acceptance gate (within `1.0 pp` of the original 3-seed GPU intervals in all `4/4` studies). An initial `v2` port that used a 16-tensor two-layer residual block (`MLP-16`, four-study closed-set mean `0.7580`) is retained and reported transparently alongside `MLP-11` as an architectural-deviation sensitivity control. Auditing cohort sum-of-squares vs. upstream Scanpy Welford variance accumulation across all `100` closed-set and leave-tissue training splits (`results/v2/hvg_welford_boundary_100splits.csv`) confirmed `2,000/2,000` identical HVGs in **96/100 splits** and a single tie-boundary HVG swap (`1,999/2,000` shared HVGs, `100%` byte-identical standardization on all shared columns) in **4/100 splits**.

### 3.2 Leave-One-Tissue × Leave-One-Study OOD Design and Dual Operating Conventions (`RQ3`)

To evaluate unseen-tissue rejection under genuine cross-laboratory shift, each of the `4` studies and each of the `6` root tissues was held out in turn (**24 outer rotations**). In rotation `(s, t)`, study `s` is completely unseen during training and calibration, and tissue `t` is deleted from all three remaining training studies so every model fits a 5-class classifier with zero exposure to tissue `t` or study `s`. Inner-LODO temperature `T_B` and 90%-target thresholds `τ` are fitted across the `3` inner leave-one-training-study-out folds (`72` inner + `24` outer = **96 fits per model family**). On held-out study `s`, cells belonging to the 5 trained tissues constitute **known queries** (`n_known`), and cells of held-out tissue `t` constitute **unseen-tissue OOD queries** (`n_unknown`). Every model and scorer is reported under two parallel conventions:

1. **Matched 90% known-tissue acceptance (threshold-free fairness comparison):** Setting the test threshold at the exact empirical 90% acceptance quantile of known queries in `(s, t)` so rejection rates compare intrinsic score separability at identical `90.00%` known-tissue coverage.
2. **Locked inner-LODO deployment (operational transfer):** Applying the threshold `τ_dep` locked solely on inner-LODO known-tissue out-of-fold scores from the 3 training studies, recording both deployed unseen-tissue rejection and realized known-tissue coverage `c_dep` (with target-coverage error `MAD = |c_dep − 0.90|`).

For `MLP-11` (and `MLP-16`), the pre-specified primary dual gates (`5+5` and `8+2`) combine an inner-LODO-calibrated L2-normalized 128D penultimate-layer `kNN` distance veto (`k = 15`, rejecting the top 5% or 8% farthest queries) with a calibrated `MSP-B` threshold tuned on the remaining inner-LODO known cells so combined inner-LODO known acceptance equals 90%. Pre-specified **Go** criteria required **simultaneously**: (C1) four-study equal-mean matched-90% unseen-tissue rejection gain `≥ +10.0 pp` over `MSP-B`, (C2) positive gain in `≥ 3/4` studies, (C3) known-class selective risk increase `≤ +1.0 pp` and `Endodermis` absolute coverage-gap widening `≤ +2.0 pp` (across the 20 rotations where `Endodermis` is known), and (C4) locked deployment `MAD ≤ 5.0 pp`. Secondary and exploratory analyses span the full **2×2 embedding × normalization grid** (`MLP 128D` vs. training-fitted `PCA50` × `Raw` vs. `L2-normalized`, budgets `0+10`, `5+5`, `8+2`), **regularized Mahalanobis distance** (shrinkage `λ = 10⁻²`), **class-conditional inductive conformal prediction sets** (`α = 0.10` empty-set rejection and `1 − max_c p_c` 90%-budget lock), and logit/probability scorers (`-max(raw_logits)`, `-logsumexp` energy, Shannon entropy) across `MLP`, `LightGBM`, and `LogReg`.

### 3.3 Positive Controls, `GSE167135` Cross-Organ Leaf Test, and Known-Root UMI Thinning

Each outer rotation was additionally evaluated without refitting on three synthetic negative-biology permutations of the held-out study's raw integer count matrix—(i) **bi-marginal permutation** (preserving exact per-cell UMI totals and per-gene marginal count totals), (ii) **gene-wise permutation** across cells, and (iii) **within-cell HVG count permutation**—and on **5,349 external *A. thaliana* leaf cells** from `GSE167135` [Lopez-Anido et al., 2021] (`1,938` `Mesophyll` and `3,411` `Leaf guard cell` across `SRX10136411` [`ATML1p`, deep] and `SRX10136412–14` [`TMMp` replicates 1–3, shallow]), benchmarked against trivial depth scorers (`Detected AGIs` and `HVG UMI fraction`). To isolate library-depth drift from organ identity, all `52,384` known-root cells underwent deterministic per-cell binomial UMI thinning (`p ∈ {1.00, 0.50, 0.25, 0.10}`) and exact target-median thinning to `ATML1p` (`2,581` UMI), per-library `TMMp` mesophyll median (`450` UMI), and pooled `TMMp` mesophyll empirical median (`442` UMI), evaluated across both all cells and the paired QC-retained (`≥ 200` detected genes) subset.

### 3.4 Multi-Source Label Audit, 200-Model FACS Retraining, IG Quadrature, and Gene Ablation

**Multi-source label audit (`RQ4`).** Cell-level `scPlantDB` annotations on the `52,384` closed-set cells were audited against `CellBlaster` (`48,532` matched 6-class cells), `Shahan et al. (2022)` (`11,002` matched 6-class cells across three reused `SRP171040`/`SRP173393` libraries), and an independent **cluster-free FACS-sorted bulk reference** constructed from `39` sorted root-lineage RNA-seq libraries in `Li et al. (2016)` (`PRJNA323955`) cross-checked directionally against same-batch FACS microarrays in `Gifford et al. (2008)` (`GSE7631`). Both `MLP-11` and `LightGBM` were then **completely retrained from scratch** under FACS labels across all `4` closed-set LODO folds and all `96` inner/outer leave-tissue splits (**200 model fits**). **Converged Integrated Gradients and controlled gene ablations.** To resolve 64-step uniform midpoint IG non-convergence near the first `LayerNorm`, we applied the power substitution `α = t^4` (`dα = 4 t^3 dt`, concentrating quadrature nodes near `α → 0`) with 256-point composite Gauss–Legendre quadrature in `float64` across all `4,879` reference `Endodermis` cells from both the zero standardized baseline and `50` stratified real training-cell references per outer split (`243,950` paths per MLP architecture; `487,900` paths total across `MLP-11` and `MLP-16`), updating 12-test BH-FDR hypergeometric enrichment against the 6-AGI `Shahan et al. (2022)` panel (`AT1G16390`, `AT1G30750`, `AT3G54220`, `AT4G16270`, `AT5G46600`, `AT5G57620`; all genes reported strictly by verified TAIR10/Araport11 AGI identifier). Finally, single-category deletions of `B` (`120` ATMG/ATCG organelle loci), `C` (`246` cytosolic 80S ribosomal loci [Salih et al., 2020]), and `D` (`3,533` Denyer bulk protoplasting-induced loci [Denyer et al., 2019]) were evaluated against `10` expression-matched random draws (`756` fits), `10` training-HVG-identity × expression-bin exact-matched random draws (`A1`, `120` fits), and 3-seed paired `MLP` (`16` fits).

## 4. Results

### 4.1 Retained Closed-Set Baseline (`RQ1`–`RQ2`, `v1.2.1` GPU Provenance)

Across all `20/20` paired study-by-model comparisons on identical closed-set cells (`Table 2`, Figure 2a–c, Supplementary Table S1; `v1.2.1` deterministic GPU weights), 5-fold pooled random-split Macro-F1 overstated unseen-study LODO Macro-F1 by `+0.105` (`Centroid`, `0.833 → 0.728`), `+0.167` (`LogReg`, `0.920 → 0.753`), `+0.185` (`MLP P0`, `0.940 → 0.755`), `+0.184` (`MLP ensemble`, `0.944 → 0.760`), and `+0.191` (`LightGBM`, `0.955 → 0.764`). Roughly `71%` of `LightGBM`'s random-split margin over `Centroid` vanished on unseen studies (`+0.122 → +0.036`), and cross-study errors concentrated in **bidirectional `Columella ↔ LRC` confusion** that reversed dominant direction between `SRP171040` (`78%` `Columella → LRC` in `MLP P0`, `82%` in `LightGBM`) and `SRP173393` (`65%` `LRC → Columella` in `MLP P0`, `77%` in `LightGBM`; Figure 3a, Supplementary Figure S1), while `Centroid` achieved the highest unseen-study `Endodermis` F1 (**0.90** vs. `0.82–0.84`; Figure 3b–c).

![Figure 2: Random splits vs. unseen-study (LODO) Macro-F1, paired drop, and per-class F1](../figures/fig2_rq1_generalization.png)

| Model (`v1.2.1` GPU provenance) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | A |c−0.90| (pp) | B |c−0.90| (pp) | U |c−0.90| (pp) | B−A Endo gap (pp) | B−A Sel. risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | -1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | -2.8 | +3.5 |
| MLP P0 (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | -0.26 | +3.0 |
| MLP ensemble | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | -0.90 | +3.2 |

![Figure 3: MLP P0 4-study LODO confusion matrices and Endodermis AP/F1 comparison](../figures/fig3_confusion_pr.png)

Under 90%-target MSP threshold transfer (`RQ2`, Figure 4, Figure 5, Supplementary Table S2), comparing `A` (in-domain random folds), `B` (inner-LODO temperature scaling + threshold), and `U` (`T = 1` unscaled, threshold selected on the same inner-LODO held-out training studies) separated two distinct mechanisms: **selecting the cutoff on held-out studies stabilized coverage** (cutting `MLP P0` mean `|c − 0.90|` from `7.7` pp under `A` to `2.4` pp under `B` and `2.2` pp under `U`; `51–66` equal-budget cell swaps per study, `< 0.75%`), whereas **held-out-study temperature scaling (`B`) specifically improved probability calibration** (reducing `MLP P0` NLL from `1.66` [`U`] and `0.79` [`A`] to `0.63` [`B`], and 15-bin ECE from `0.166` and `0.130` to `0.075`), leaving study-specific `Endodermis` coverage gaps (`−8.8` to `+6.5` pp under `B`) unresolved.

![Figure 4: Reliability diagrams for MLP P0 and four-model U/A/B NLL, ECE, and Brier comparison](../figures/fig4_calibration_reliability.png)

![Figure 5: RQ2 selective risk-coverage trajectories, A vs. B deviation and Endodermis gap, and switches](../figures/fig5_rq2_selective_transfer.png)

### 4.2 `RQ3`: Unseen-Tissue Rejection Failure, Pre-Specified Dual-Gate No-Go, and Scorer Contrasts

When evaluated across all `24` leave-one-tissue × leave-one-study rotations on CPU-retrained exact 11-tensor `ResidualMLP` (`Table 3`, Figure 6a–b), inner-LODO-calibrated `MLP-11 MSP-B` rejected only **30.66%** of unseen root tissue cells at matched 90% known-tissue acceptance (**69.34%** misaccepted as known lineages; study means `23.61%`–`37.81%`), and only **26.09%** under locked inner-LODO deployment (where known-tissue acceptance averaged **91.46%**, `MAD = 2.40 pp`). The pre-specified L2-kNN + MSP dual gates **failed the `+10.0 pp` primary efficacy threshold (No-Go)**: `MLP-11 5+5` and `8+2` achieved matched-90% rejection gains of only **+1.07 pp** (`31.72%`, `4/4` studies positive, risk `−0.13 pp`, `Endodermis` abs. gap `+0.38 pp`, deployed `MAD = 2.32 pp`) and **+2.84 pp** (`33.50%`, `4/4` studies positive, risk `−0.21 pp`, `Endodermis` abs. gap `+0.68 pp`, deployed `MAD = 2.35 pp`, deployed rejection `29.61%`). The 16-tensor sensitivity control confirmed the same No-Go outcome (`MSP-B` `31.22% / 26.99%`; `5+5` **+0.46 pp**; `8+2` **+1.58 pp**).

![Figure 6: Cross-study leave-tissue OOD rejection benchmark, dual conventions, 2x2 distance grid, and subgroups](../figures/fig6_ood_rejection_benchmark.png)

| Model & OOD scorer (`24` rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. own MSP-B (pp) | Δ vs. MLP-11 MSP-B (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Decision / Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| MLP-11 MSP-B (baseline) | Reference | 0.729 | 30.66 | +0.00 | +0.00 | 91.46 | 2.40 | 26.09 | — |
| MLP-11 L2-kNN + MSP (5+5) | Primary gate | 0.734 | 31.72 | +1.07 | +1.07 | 91.32 | 2.32 | 27.08 | No-Go |
| MLP-11 L2-kNN + MSP (8+2) | Primary gate | 0.740 | 33.50 | +2.84 | +2.84 | 91.05 | 2.35 | 29.61 | No-Go |
| MLP-16 MSP-B (arch. ctrl) | Dev. baseline | 0.750 | 31.22 | +0.00 | +0.56 | 90.80 | 2.61 | 26.99 | — |
| MLP-16 L2-kNN + MSP (5+5) | Dev. control | 0.741 | 31.68 | +0.46 | +1.02 | 90.71 | 2.58 | 27.74 | No-Go |
| MLP-16 L2-kNN + MSP (8+2) | Dev. control | 0.743 | 32.80 | +1.58 | +2.14 | 90.32 | 2.55 | 30.16 | No-Go |
| MLP-11 Mahalanobis (128D) | Secondary* | 0.791 | 45.42 | +14.77 | +14.77 | 92.91 | 3.96 | 34.63 | Not promoted* |
| MLP-11 conformal 1-max p | Secondary | 0.730 | 33.49 | +2.83 | +2.83 | 93.08 | 3.91 | 22.80 | — |
| LogReg MSP-B | Aux. baseline | 0.755 | 34.28 | +0.00 | +3.62 | 93.16 | 3.27 | 24.26 | — |
| LogReg PCA50 + MSP (5+5) | Aux. gate | 0.704 | 31.73 | -2.55 | +1.07 | 94.53 | 4.87 | 19.51 | No-Go |
| LightGBM MSP-B | Aux. baseline | 0.798 | 47.48 | +0.00 | +16.83 | 87.44 | 4.10 | 51.03 | — |
| LightGBM PCA50 + MSP (5+5) | Aux. gate | 0.758 | 43.62 | -3.86 | +12.96 | 90.98 | 3.78 | 41.54 | No-Go |
| LightGBM -max(raw_logits) | Exploratory** | 0.790 | 54.17 | +6.69 | +23.51 | 89.71 | 3.01 | 55.24 | Prereg. K=9** |
| LightGBM -logsumexp | Exploratory | 0.790 | 54.84 | +7.35 | +24.18 | 91.41 | 2.33 | 51.43 | — |
| LightGBM Shannon entropy | Exploratory | 0.812 | 54.01 | +6.52 | +23.35 | 86.87 | 4.85 | 59.55 | — |

*Notes on Table 3:* `*` `MLP-11 Mahalanobis` was pre-specified as a secondary diagnostic score; under locked deployment its gain over `MSP-B` shrinks from `+14.77 pp` (`45.42%`) to `+8.53 pp` (`34.63%`) as known coverage drifts to `92.91%`, and its matched `Endodermis` absolute coverage gap widens by `+2.32 pp > 2.0 pp`, so it cannot be retroactively promoted. `**` `LightGBM -max(raw_logits)` was identified during exploratory post-No-Go screening (`54.17% / 55.24%` rejection, `+23.51 pp` matched gain over `MLP-11 MSP-B`, deployed known acceptance `89.71%`, `MAD = 3.01 pp`) and is locked as the single prospective candidate for independent `K = 9` validation (Section 5.3).

**2×2 distance decomposition, conformal prediction sets, and lineage routing (Figure 6c–d).** Across the `2×2` (`MLP 128D` vs. `PCA50` × `Raw` vs. `L2`) ablation on `MLP-11`, all eight dual gates remained below `+4.0 pp` matched gain (maximum `+3.87 pp` for `MLP 128D Raw 8+2` at `34.52% / 30.65%`); standalone `MLP 128D` kNN (`0+10`) reached `38.64% / 33.05%` (`Raw`) and `38.09% / 32.07%` (`L2`), whereas `PCA50` gates suffered severe cross-study scale drift under deployment (`16.45%` `Raw 8+2`, `16.15%` `L2 8+2`, and `-3.86 / -9.26 pp` on `LightGBM PCA50`). Class-conditional conformal sets at `α = 0.10` (`results/v2/ood_conformal_sets_means.csv`) yielded empty-set rejection on only `0.10%–1.41%` of unseen-tissue cells across all four models (instead expanding prediction-set size), while locking `1 − max_c p_c` at a 90% inner-LODO budget gained `+2.83 pp` matched on `MLP-11` (`33.49%`) but lost `−3.29 pp` under deployment (`22.80%` at `93.08%` known coverage). Stratifying the 6 tissues into the `4` ontogenetically distinct lineages (`Cortex`, `Endodermis`, `Epidermis`, `Stele`) vs. the `Columella/LRC` root-cap pair (`Figure 6d`) showed higher matched rejection on the 4 distinct lineages (`34.05%` vs. `23.86%` on `MLP-11 MSP-B`; `63.84%` vs. `34.83%` on `LightGBM -max(raw_logits)`), as misaccepted unseen `Columella` cells routed predominantly to `LRC`, unseen `LRC` routed to `Columella`/`Epidermis`, and unseen `Cortex`/`Endodermis` routed to adjacent ground tissues (`results/v2/ood_routes_summary.csv`).

### 4.3 Positive Controls, `GSE167135` Leaf Depth Confounding, and Known-Root UMI Thinning

Evaluating synthetic count permutations and external `GSE167135` leaf cells in both operating conventions (`Table 4`, Figure 7a–b) revealed a stark contrast between softmax/neural scores and unnormalized tree logits—alongside an essential sequencing-depth confounding warning. On bi-marginal permutations preserving exact cell and gene count totals, `MLP-11 MSP-B` rejected only `30.90% / 26.15%` (virtually identical to real held-out root tissues at `30.66% / 26.09%`), rising only when within-cell HVG co-expression was destroyed (`49.99% / 43.03%`; `84.92% / 84.45%` for `LightGBM -max(raw_logits)`). On `GSE167135` leaf cells (`1,938` `Mesophyll` + `3,411` `Leaf guard cell`), `MLP-11 MSP-B` rejected only **28.16% / 23.84%** of mesophyll and **48.78% / 41.52%** of guard cells (`LightGBM MSP-B`: **57.40% / 57.38%** and **82.34% / 83.71%**; `LightGBM -max(raw_logits)`: **89.15% / 89.01%** and **93.72% / 92.91%**). **Crucially, however, `GSE167135` is severely depth-confounded across reporter libraries**: the trivial `Detected AGIs` baseline alone achieved **58.37% matched / 58.27% deployed** rejection on leaf guard cells (`20.37% / 16.81%` on mesophyll), jumping from **2.90%** deployed guard-cell rejection in deep `ATML1p` (`SRX10136411`, median `5,409` guard / `2,628` mesophyll UMI) to **92.71%–96.42%** across the three shallow `TMMp` libraries (`SRX10136412–14`, median `473–510` guard / `406–475` mesophyll UMI; Figure 7b). Because `GSE167135` represents a single external study and platform, organ, study, reporter line, and library depth remain inseparable, and all leaf results are strictly exploratory.

![Figure 7: Permutations, GSE167135 leaf depth confounding, known-root UMI thinning, and multi-source label audit](../figures/fig7_controls_depth_labels.png)

| Model & scorer (Matched 90% / Deployed %) | Held-out Root | Bi-marg. Perm. | Gene Perm. | Cell Perm. | Leaf Mesophyll | Leaf Guard Cell |
|---|---:|---:|---:|---:|---:|---:|
| MLP-11 MSP-B | 30.7 / 26.1 | 30.9 / 26.2 | 33.1 / 28.1 | 50.0 / 43.0 | 28.2 / 23.8 | 48.8 / 41.5 |
| MLP-11 L2 8+2 | 33.5 / 29.6 | 33.0 / 29.6 | 35.2 / 31.7 | 57.7 / 52.5 | 28.5 / 25.6 | 55.7 / 49.7 |
| MLP-11 Mahalanobis | 45.4 / 34.6 | 39.3 / 29.1 | 42.1 / 32.0 | 71.3 / 59.2 | 26.6 / 18.8 | 69.0 / 54.8 |
| LogReg MSP-B | 34.3 / 24.3 | 39.6 / 29.6 | 47.5 / 35.6 | 46.5 / 33.7 | 40.4 / 30.1 | 56.6 / 43.2 |
| LightGBM MSP-B | 47.5 / 51.0 | 36.1 / 40.7 | 52.7 / 57.8 | 68.6 / 71.5 | 57.4 / 57.4 | 82.3 / 83.7 |
| LightGBM -max(raw_logits) | 54.2 / 55.2 | 41.3 / 40.9 | 51.4 / 50.4 | 84.9 / 84.5 | 89.1 / 89.0 | 93.7 / 92.9 |
| Trivial: Detected AGIs | 11.0 / 11.9 | 10.0 / 11.4 | 4.1 / 5.8 | 10.0 / 11.4 | 20.4 / 16.8 | 58.4 / 58.3 |

**Known-root binomial UMI thinning (`Table 5`, Figure 7c).** Thinning all `52,384` real known-root cells directly quantified how sequencing-depth loss inflates false OOD rejection under locked deployment thresholds. At extreme `10%` UMI retention (`42.70%` equal-study secondary QC failure `< 200` genes), `LightGBM -max(raw_logits)` deployed false rejection drifted by **+20.91 pp** (`10.29% → 31.20%`) across all cells and **+7.22 pp** on the paired QC-retained subset (`MLP-11 MSP-B`: `+5.15 pp` all / `+2.51 pp` QC-retained), proving that unnormalized tree logits are materially sensitive to library-depth attenuation. At the same time, when known-root cells were thinned to match `TMMp` leaf mesophyll median depth (`450 UMI`, `0.21%` QC failure; and supplementary pooled `442 UMI`, `0.24%` QC failure), `LightGBM -max(raw_logits)` rejected **19.47%** (`450 UMI`) and **19.63%** (`442 UMI`) of thinned root cells—**72.85 pp lower** than its **92.31%** deployed rejection on same-depth `TMMp` leaf mesophyll (`Table 5`, Figure 7c)—demonstrating that cross-organ rejection on `Mesophyll` cannot be reduced to UMI count alone, while underscoring why deployment coverage stability (`MAD ≤ 5.0 pp`) must be enforced.

| Binomial UMI thinning level (`n = 52,384` root) | Equal-study `<200` AGI fail | MLP-11 MSP-B All (Δ pp) | MLP-11 MSP-B QC≥200 (Δ pp) | LGBM max-logit All (Δ pp) | LGBM max-logit QC≥200 (Δ pp) |
|---|---:|---:|---:|---:|---:|
| 100% UMI (unthinned) | 0.00% | 8.54% (+0.00) | 8.54% (+0.00) | 10.29% (+0.00) | 10.29% (+0.00) |
| 50% binomial UMI | 0.28% | 9.23% (+0.69) | 9.24% (+0.69) | 13.02% (+2.73) | 13.01% (+2.72) |
| 25% binomial UMI | 14.51% | 10.71% (+2.17) | 9.60% (+1.56) | 18.55% (+8.26) | 15.06% (+5.68) |
| 10% binomial UMI | 42.70% | 13.69% (+5.15) | 9.35% (+2.51) | 31.20% (+20.91) | 15.71% (+7.22) |
| ATML1p depth (2,581 med. UMI) | 0.00% | 8.90% (+0.36) | 8.90% (+0.36) | 10.90% (+0.61) | 10.90% (+0.61) |
| TMMp depth (450 med. UMI) | 0.21% | 11.81% (+3.28) | 11.84% (+3.28) | 19.47% (+9.17) | 19.51% (+9.19) |
| Pooled TMMp med. (442 UMI) | 0.24% | 11.80% (+3.27) | 11.83% (+3.27) | 19.63% (+9.34) | 19.68% (+9.36) |

### 4.4 `RQ4`: Multi-Source Label Independence Audit and 200-Model FACS Retraining Sensitivity

Cross-source cell-by-cell auditing (`Table 6`, Figure 7d, `results/v2/label_source_agreement.csv`) established three structural properties of *A. thaliana* root reference annotations: (1) **`CellBlaster` is non-independent of `scPlantDB`**, exhibiting **100.00% agreement (`κ = 1.000`)** across all `48,532` shared closed-set 6-class cells (`49,679/49,679` extended cells); (2) **`Shahan et al. (2022)` agrees at 87.75% (`κ = 0.845`)** on `11,002` shared 6-class cells across three reused `SRP171040`/`SRP173393` libraries (with residual disagreement concentrated in `Columella → LRC` at `57.03%`, and coverage strongly skewed toward high-depth cells: matched median `11,205.5` UMI vs. `1,533` UMI on unmatched cells); and (3) **Independent FACS-sorted bulk projections (`Li et al., 2016` [`PRJNA323955`] + `Gifford et al., 2008` [`GSE7631`]) agree with `scPlantDB` on only 60.42% (`κ = 0.524`)** of all `52,384` closed-set cells, driven primarily by root-cap boundary reassignment (`58.02%` of `scPlantDB Columella` assigned to `FACS LRC`).

| Comparison / Retraining Audit Scope | Shared 6-class n | Concordance (%) | Cohen's κ | MLP-11 Closed F1 | LGBM Closed F1 | OOD Gain vs. MLP-11 MSP-B (Matched 90%) | Deployed Known Acc. MAD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scPlantDB` reference (baseline weights) | 52,384 | 100.00% | 1.000 | 0.763 | 0.763 | `MLP-11 8+2`: +2.84 pp / `LGBM max-logit`: +23.51 pp | `MLP-11 8+2`: 2.35 pp / `LGBM`: 3.01 pp |
| `CellBlaster` vs. `scPlantDB` (shared origin) | 48,532 | 100.00% | 1.000 | 0.769 | 0.768 | Identical to `scPlantDB` on shared cells | Non-independent source |
| `Shahan 2022` vs. `scPlantDB` (3 reused libs) | 11,002 | 87.75% | 0.845 | 0.755 | 0.768 | Fixed-weight subset check only (`K = 2` studies) | High-UMI subset (`11.2k` med.) |
| Indep. FACS (`PRJNA323955` + `GSE7631`, fixed wts) | 52,384 | 60.42% | 0.524 | 0.554 | 0.554 | `MLP-11 5+5 / 8+2`: +0.61 / +1.81 pp (`LGBM`: +16.13 pp) | `MLP-11 8+2`: 2.81 pp / `LGBM`: 5.47 pp |
| **Indep. FACS (200-model full retraining)** | **52,384** | **60.42%** | **0.524** | **0.854** | **0.879** | **`MLP-11 5+5 / 8+2`: +1.94 / +3.75 pp (`LGBM`: +13.59 pp)** | **`MLP-11 8+2`: 5.34 pp / `LGBM`: 7.86 pp (>5)** |

Retraining all `200` closed-set and leave-tissue models from scratch under independent FACS labels (`Table 6`, Figure 7d) raised closed-set LODO Macro-F1 against FACS targets to **0.854** (`MLP-11`) and **0.879** (`LightGBM`), confirming internal cross-study learnability of FACS-defined tissue signatures. Crucially, the primary OOD conclusions persisted while exposing a deployment vulnerability: FACS-retrained `MLP-11` dual gates remained **No-Go** (`+1.94 pp` for `5+5`, `+3.75 pp` for `8+2`, `3/4` studies positive), whereas FACS-retrained `LightGBM -max(raw_logits)` retained a **+13.59 pp** matched-90% rejection advantage over FACS-retrained `MLP-11 MSP-B` (`4/4` studies positive, `+12.33` to `+14.81` pp, selective risk `−1.17 pp`, `Endodermis` gap `+0.01 pp`), **but its locked inner-LODO deployment known-acceptance MAD increased to `7.86 pp` (`> 5.0 pp` ceiling)** due to cross-study logit scale drift.

### 4.5 Methodological Corrections to `v1.2.1`: Gene Ablation Decomposition and Converged MLP Attribution

**Correction 1 — Decomposing `B ∪ C ∪ D` and HVG-matched random controls (`Table 7`, Figure 8c–d).** Auditing `results/gate4/hvg.csv` across all `33` `v1.2.1` partitions (`results/v2/ablation_hvg_hits_33splits.csv`) revealed that **`B` (`120` organelle loci) hit `0` training HVGs in all `33/33` splits**, **`C` (`246` cytosolic 80S ribosomal loci) hit only `0–27` HVGs** (`1, 17, 20, 17` on the 4 outer LODO folds), and **`D` (`3,533` Denyer protoplasting-induced loci) hit `460–597` HVGs** (`554, 496, 490, 540`). This corrects our `v1.2.1` statement that the `B ∪ C ∪ D` joint ablation could not be attributed to a single category: feature replacement in `v1.2.1` was overwhelmingly driven by `D`. Evaluating single-category `B`, `C`, and `D` deletions (`756` fits), `10` training-HVG-identity × expression-bin exact-matched random deletions (`A1`, `120` fits), and 3-seed paired `MLP` (`16` fits; `Table 7`, Figure 8d) showed two simultaneous facts: deleting `D` outperformed all `10/10` HVG-matched random deletions of equal HVG impact (`+1.48 pp` on `MLP-11`, `+1.15 pp` on `LogReg`, `+0.94 pp` on `LightGBM`; rank `1/11` in every model), confirming that random HVG removal degrades Macro-F1 more than removing `D`; yet relative to the unablated `full` baseline, deleting `D` **reduced** LODO Macro-F1 on `LogReg` (`−0.91 pp`) and `MLP` (`−0.41 pp` primary seed; **-0.26 pp** 3-seed study-first equal mean, `2` studies up / `2` down) and yielded only `+0.41 pp` on `LightGBM` (beating both `full` and matched random mean in only `2/4` studies). Accordingly, **we find no consistent evidence that deleting group-D protoplasting-induced genes improves cross-study closed-set generalization over the full-gene baseline**.

![Figure 8: MLP IG quadrature convergence, 487,900 real-reference paths, B/C/D HVG decomposition, and HVG-matched controls](../figures/fig8_ig_ablation_corrections.png)

| Model (`K = 4` equal-study LODO Macro-F1) | Full F1 | Delete B Δ (net vs. rand) | Delete C Δ (net vs. rand) | Delete D Δ (pp) | A1 HVG-Matched Rand Δ (pp) | D minus A1 Rand (rank) | D > Full & A1 Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg | 0.753 | -0.01 (net +0.02) | -0.32 (net +0.15) | -0.91 | -2.07 | +1.15 (rank 1/11) | 2/4 studies |
| MLP-11 (seed 20261222) | 0.758 | +0.38 (net +0.83) | -0.51 (net +0.10) | -0.41 | -1.89 | +1.48 (rank 1/11) | 2/4 studies |
| LightGBM | 0.763 | +0.01 (net +0.14) | -0.16 (net -0.04) | +0.41 | -0.53 | +0.94 (rank 1/11) | 2/4 studies |

**Correction 2 — Resolving MLP Integrated Gradients non-convergence and updating marker enrichment (Figure 8a–b, Supplementary Table S6).** Path-variation profiling along the zero-baseline segment (`results/v2/ig_early_variation.csv`) revealed that the initial `1%` of path length (`α ≤ 0.01`) carried a median **71.53%** of total `Endodermis`-logit variation across all `4,879` reference `Endodermis` cells (`64.45%` on `MLP-16`) due to rapid rescaling near the origin in the first `LayerNorm`, explaining why 64-point uniform midpoint quadrature failed (`MLP-11` floored protocol relative residual median `0.1554`, **P95 `0.6722`**, `3,814/4,879` cells `≥ 5%`; original GPU `v1.2.1` P95 `0.7580`). Applying `α = t^4` substitution with 256-point composite Gauss–Legendre `float64` quadrature reduced `MLP-11` protocol relative residual P95 across all `4,879` cells to **2.17 × 10⁻¹⁵** (median `3.57 × 10⁻¹⁶`, unfloored P95 `2.20 × 10⁻¹⁵`, **0/4,879 cells ≥ 5%**; native `float32` endpoint check P95 **3.81 × 10⁻⁷**; `MLP-16` `float64` P95 `1.89 × 10⁻¹³`; native `LightGBM` TreeSHAP exact within `1.0 × 10⁻¹¹`). Integrating across **487,900 real training-cell reference paths** (`243,950` paths on `MLP-11` and `243,950` on `MLP-16`, `50` stratified references × `4,879` cells) reduced early `α ≤ 0.01` variation share to **0.39%** (`MLP-11` path protocol residual P95 **9.52 × 10⁻¹⁶**). Across the `2,494`-gene four-study equal-weight HVG union on `MLP-11`, zero-baseline and 50-real-reference gene rankings correlated at Spearman **ρ = 0.915** (mean `|IG|`), **0.854** (`max(IG, 0)`), **0.921** (path magnitude), and **0.601** (signed mean `IG`), sharing **40/50** Top-50 loci (`Jaccard = 0.667`). Re-evaluating the 12 primary BH-FDR hypergeometric enrichment tests against the 6-AGI `Shahan et al. (2022)` panel (`Supplementary Table S6`, updating `v1.2.1` Table S4) updated `SRP171040` `MLP-11` from un-converged 64-step `1/50` (`AT1G16390`, `p = 0.0964, q = 0.129`, `No`) to **2/50 (`AT1G16390`, `AT5G57620`, `p = 0.00356, q = 0.00610 ≤ 0.05`, `Yes`)** under both converged 256-point zero-baseline and 50-real-reference IG (while `SRP182008` `MLP-11` was `0/50` on zero-baseline and `1/50` [`AT5G57620`, `p = 0.119, q = 0.119`, `No`] on 50-real-reference IG), increasing significant tests from **6/12 to 7/12**. Because marker panels and reference annotations share community atlas lineage—and numerical path conservation plus baseline ranking stability quantify model sensitivity rather than wet-lab mechanism—**these attributions do not establish biological causality**.

## 5. Discussion, Limitations, and Locked `K = 9` Study-Expansion Preregistration

### 5.1 Synthesis of Diagnostic Findings (`K = 4`)

Taken together, `RQ1`–`RQ4` demonstrate that plant single-cell annotation reliability breaks down along distinct axes as deployment moves further from within-study cross-validation. Within closed-set tissues (`RQ1`–`RQ2`), random splits inflate Macro-F1 by `+0.105` to `+0.191`, simple centroid matching leads unseen-study `Endodermis` F1 (`0.90`), and selecting selective-acceptance thresholds on held-out studies (`U` or `B`)—rather than in-domain folds (`A`)—is necessary to achieve target 90% coverage, while inner-LODO temperature scaling (`B`) specifically improves probability calibration (`NLL`, `ECE`). However, when an unseen study also contains an unmodeled root lineage (`RQ3`), calibrated neural softmax confidence (`MLP-11 MSP-B`) misaccepts **69.34%** of unseen-tissue cells at 90% known acceptance (`73.91%` under locked deployment), and adding penultimate-layer L2-kNN distance gates (`5+5`, `8+2`) yields `< 3 pp` improvement (**No-Go**). While unnormalized tree max-logits (`LightGBM -max(raw_logits)`) raise unseen-root rejection to `54.17% / 55.24%` on `scPlantDB` labels, our UMI binomial thinning (`+20.91 pp` drift at `10%` UMI) and 200-model independent FACS retraining (`+13.59 pp` matched gain but `7.86 pp > 5.0 pp` deployment MAD; `RQ4`) prove that uncalibrated logit magnitudes carry real cross-study threshold-transfer risk.

### 5.2 Methodological Limitations

1. **Diagnostic study replication (`K = 4`):** In `RQ1`–`RQ4`, the independent replication unit is the study (`K = 4`), precluding study-level p-values on the diagnostic cohort and motivating our prospective `K = 9` expansion below.
2. **Annotation provenance and root-cap boundary ambiguity:** `CellBlaster` and `scPlantDB` are `100.00%` identical on shared 6-class cells, whereas cluster-free FACS projections diverge on `39.58%` of cells (`κ = 0.524`), predominantly along the continuous `Columella ↔ LRC` developmental boundary.
3. **Inseparable confounding in `GSE167135` leaf controls and descriptive suberin counts:** External leaf rejection reflects a single study with strong within-study `ATML1p` vs. `TMMp` depth differences (`58.27%` guard-cell rejection from `Detected AGIs` alone), and sparse suberin-panel `Endodermis` counts (`3 / 0 / 84 / 3`) confound developmental zone, seedling age, thresholding, and dropout without isolating protoplasting mechanics.
4. **Non-causal boundary of converged feature attributions:** Exact `float64` path conservation (`2.17 × 10⁻¹⁵` P95) and cross-baseline ranking stability (`ρ = 0.915 / 0.601`) establish numerical fidelity of `MLP-11` attributions, not causal gene-regulatory function.

### 5.3 Formal Public Preregistration (`v1.0`) for Prospective `K = 9` Study Expansion

Because `LightGBM -max(raw_logits)` emerged during post-No-Go exploratory screening on `K = 4` (`S_old`), claiming confirmatory superiority on `S_old` would constitute post-hoc selection (`HARKing`). We therefore publish and cryptographically lock a formal prospective preregistration package in this repository prior to any outer-fold model fitting or metric evaluation on five additional *A. thaliana* root droplet scRNA-seq studies harmonized in scPlantDB (`S_new`: `SRP166333` [Jean-Baptiste et al., 2019], `SRP169576` [Shulse et al., 2019], `SRP267870` [Shahan et al., 2022; fresh wild-type droplet libraries disjoint from `S_old`], `SRP285817` [Gala et al., 2021], and `SRP394711` [Nolan et al., 2023]):

- **Locked protocol:** [`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](../preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) (SHA-256: `089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`)
- **Self-verifying archive (15 companion files):** [`preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`](../preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) (SHA-256: `9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`)

Local zero-training admission auditing verified zero `GSM/SRX/SAM/SRR` accession overlap and zero raw-count profile SHA-256 collisions across all `9` studies (`K = 9`: `40` wild-type/reporter libraries, `261,139` six-class cells across `31,910` shared TAIR10/Araport11 AGI loci; `S_new`: `31` libraries, `208,755` six-class cells, `28` evaluable primary `(study, tissue)` rotations, `23` `Endodermis`-applicable rotations). **As of this preregistration release, the number of outer-fold model fits, predictions, and metric evaluations executed on `S_new` is strictly zero (`0`).** The single confirmatory hypothesis tests frozen `LightGBM -max(raw_logits)` (exact raw margin before softmax, with zero post-hoc normalization or threshold patching) against frozen `MLP-11 MSP-B` (`v1.2.1` 11-tensor architecture) trained on 8 studies (`5` known tissues) and evaluated on `S_new`, requiring **all four hard gates simultaneously**: (1) equal-study matched-90% unseen-tissue rejection gain `≥ +10.0 pp` across `S_new`, (2) positive gain in `≥ 4/5` `S_new` studies, (3) equal-study known-class selective risk increase `≤ +1.0 pp` (`28` rotations) and `Endodermis` absolute coverage-gap widening `≤ +2.0 pp` (`23` rotations), and (4) locked inner-LODO (`7` inner folds per rotation) deployed known-tissue acceptance `MAD ≤ 5.0 pp` across `S_new`. Prior to unlocking any formal `K = 9` fold on the target single-process deterministic execution workstation (`AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU`), the runner must pass the **Target-Host Bitwise Parity Gate** (`53/53` permanent arrays `bitwise_equal == True` between forward `AB` and reversed `BA` blind runs on `SRP171040 ↔ SRP173393` without decoding query labels, recorded in `environment_host.json` and `bitwise_receipt_host.json`).

## 6. Reproducibility, Data Availability, and Governance

Underlying scRNA-seq count matrices and harmonized cell-type annotations remain subject to original authors' terms and scPlantDB academic governance [He et al., 2024]; **no raw expression matrices, fitted weights, or cell-level prediction/label tables are redistributed in this repository** (`DATA.md`, `LICENSE`). From the published aggregate CSV tables under `results/gate0..gate4/` and `results/v2/` plus the locked preregistration bundle under `preregistration/`, this repository directly supports: (1) pure-Python-stdlib release, link, numerical, hygiene, and preregistration verification (`python -B scripts/check_release.py`), (2) deterministic regeneration of all 10 figure sets (`30` vector/300-DPI files; `python -B scripts/make_figures.py`), (3) deterministic Markdown/LaTeX/PDF report compilation (`python -B scripts/build_report.py`), and (4) cross-platform synthetic unit and negative-control testing (`python -B -m pytest tests`).

## References

1. Ryu, K. H., Huang, L., Kang, H. M., & Schiefelbein, J. (2019). Single-cell RNA sequencing resolves molecular relationships among individual plant cells. Plant Physiology, 179(4), 1444–1456. DOI: 10.1104/pp.18.01482 (SRP171040 / GSE123013).
2. Denyer, T., Ma, X., Klesen, S., Scacchi, E., Nieselt, K., & Timmermans, M. C. P. (2019). Spatiotemporal developmental trajectories in the Arabidopsis root revealed using high-throughput single-cell RNA sequencing. Developmental Cell, 48(6), 840–852.e5. DOI: 10.1016/j.devcel.2019.02.022 (SRP173393 / GSE123818).
3. Zhang, T.-Q., Xu, Z.-G., Shang, G.-D., & Wang, J.-W. (2019). A single-cell RNA sequencing profiles the developmental landscape of Arabidopsis root. Molecular Plant, 12(5), 648–660. DOI: 10.1016/j.molp.2019.04.004 (SRP182008 / PRJNA517021).
4. Wendrich, J. R., Yang, B., Vandamme, N., Verstaen, K., Smet, W., Van de Velde, C., et al. (2020). Vascular transcription factors guide plant epidermal responses to limiting phosphate conditions. Science, 370(6518), eaay4970. DOI: 10.1126/science.aay4970 (SRP235541 / GSE141730).
5. Graeff, M., Rana, S., Wendrich, J. R., Dorier, J., Eekhout, T., Aliaga Fandino, A. C., et al. (2021). A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant, 14(12), 1985–1999. DOI: 10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded perturbation-only cohort).
6. He, Z., Luo, Y., Zhou, X., Zhu, T., Lan, Y., & Chen, D. (2024). scPlantDB: a comprehensive database for exploring cell types and markers of plant cell atlases. Nucleic Acids Research, 52(D1), D1629–D1638. DOI: 10.1093/nar/gkad706.
7. On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental Shift (2026). International Conference on Learning Representations (ICLR 2026). URL: https://iclr.cc/virtual/2026/10017745.
8. Lu, C., Immadi, M. S., Chan, Y. O., Dhakal, S., Xu, D., Libault, M., & Joshi, T. (2026). scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research, 88, 719–730. DOI: 10.1016/j.jare.2026.01.035.
9. Eekhout, T., et al. (2026). Benchmarking sample preparation methods for plant single-cell transcriptomics. Plant Physiology, kiag113. DOI: 10.1093/plphys/kiag113.
10. Corbetta, D., et al. (2024). Conformal prediction for cell-type annotation and out-of-distribution detection in single-cell transcriptomics (scConform). Bioinformatics, 40(Supplement_2), i158–i166.
11. Lopez-De-Castro, M., Garcia-Galindo, A., Gonzalez-Gomariz, J., & Armananzas, R. (2025). Conformal inference for reliable single cell RNA-seq annotation. Bioinformatics, 41(10), btaf521. DOI: 10.1093/bioinformatics/btaf521.
12. Khatri, R., & Bonn, S. (2022). Uncertainty estimation for single-cell label transfer. Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR, 179, 109–128.
13. Abdelaal, T., Michielsen, L., Cats, D., Hoogduin, D., Mei, H., Reinders, M. J. T., & Mahfouz, A. (2019). A comparison of automatic cell identification methods for single-cell RNA sequencing data. Genome Biology, 20(1), 194. DOI: 10.1186/s13059-019-1795-z.
14. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 1321–1330.
15. Yu, Y., Bates, S., Ma, Y., & Jordan, M. I. (2022). Robust calibration with multi-domain temperature scaling. Advances in Neural Information Processing Systems (NeurIPS), 35, arXiv:2206.02757.
16. Jones, E., Sagawa, S., Koh, P. W., Kumar, A., & Liang, P. (2021). Selective classification can magnify disparities across groups. International Conference on Learning Representations (ICLR 2021), arXiv:2010.14134.
17. Rabanser, S., & Papernot, N. (2025). What does it take to build a performant selective classifier? Advances in Neural Information Processing Systems (NeurIPS 2025), arXiv:2510.20242.
18. Lopez-Anido, C. B., Vaten, A., Smoot, N. K., Sharma, N., Guo, V., Gong, Y., et al. (2021). Single-cell resolution of lineage trajectories in the Arabidopsis stomatal lineage and developing leaf. Developmental Cell, 56(7), 1043–1055.e4. DOI: 10.1016/j.devcel.2021.03.014 (GSE167135 / SRP307271).
19. Li, S., Yamada, M., Han, X., Ohler, U., & Benfey, P. N. (2016). High-resolution expression map of the Arabidopsis root reveals alternative splicing and lincRNA regulation. Developmental Cell, 39(4), 508–522. DOI: 10.1016/j.devcel.2016.10.012 (PRJNA323955 / GSE89340).
20. Gifford, M. L., Dean, A., Gutierrez, R. A., Coruzzi, G. M., & Birnbaum, K. D. (2008). Cell-specific nitrogen responses mediate developmental plasticity. Proceedings of the National Academy of Sciences, 105(2), 803–808. DOI: 10.1073/pnas.0709559105 (GSE7631).
21. Shahan, R., Hsu, C.-W., Nolan, T. M., Cole, B. J., Taylor, I. W., Greenstreet, L., et al. (2022). A single-cell Arabidopsis root atlas reveals developmental trajectories in wild-type and cell identity mutants. Developmental Cell, 57(4), 543–560.e9. DOI: 10.1016/j.devcel.2022.01.008 (SRP267870 / GSE152766).
22. Jean-Baptiste, K., McFaline-Figueroa, J. L., Alexandre, C. M., Dorrity, M. W., Saunders, L., Bubb, K. L., et al. (2019). Dynamics of gene expression in single root cells of Arabidopsis thaliana. The Plant Cell, 31(5), 993–1011. DOI: 10.1105/tpc.18.00785 (SRP166333 / GSE121619).
23. Shulse, C. N., Cole, B. J., Ciobanu, D., Lin, J., Yoshinaga, Y., Gouran, M., et al. (2019). High-throughput single-cell transcriptome profiling of plant cell types. Cell Reports, 27(7), 2241–2247.e4. DOI: 10.1016/j.celrep.2019.04.054 (SRP169576 / GSE122687).
24. Gala, H. P., Lanctot, A., Jean-Baptiste, K., Guiziou, S., Chu, J. C., Zemke, J. E., et al. (2021). A single-cell view of the transcriptome during lateral root initiation in Arabidopsis thaliana. The Plant Cell, 33(7), 2197–2220. DOI: 10.1093/plcell/koab101 (SRP285817 / GSE158761).
25. Nolan, T. M., Vukasinovic, N., Hsu, C.-W., Zhang, J., Vanhoutte, I., Shahan, R., et al. (2023). Brassinosteroid gene regulatory networks at cellular resolution in the Arabidopsis root. Science, 379(6639), eadf4721. DOI: 10.1126/science.adf4721 (SRP394711 / GSE212230).
26. Salih, K. J., Duncan, O., Li, L., Trosch, J., & Millar, A. H. (2020). The composition and turnover of the Arabidopsis thaliana 80S cytosolic ribosome. Biochemical Journal, 477(16), 3019–3032. DOI: 10.1042/BCJ20200385.
27. Serra, O., & Geldner, N. (2022). The making of suberin. New Phytologist, 235(3), 848–866. DOI: 10.1111/nph.18202.
28. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 3319–3328.
29. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56–67. DOI: 10.1038/s42256-019-0138-9.
30. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), 289–300. DOI: 10.1111/j.2517-6161.1995.tb02031.x.

---

## Appendix and Supplementary Materials

### Supplementary Figure S1. LightGBM Four-Study LODO Confusion Matrices (`v1.2.1` GPU Provenance)

![Supplementary Figure S1: LightGBM 4-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)

### Supplementary Figure S2. Descriptive Six-Locus Suberin-Panel `Endodermis` Counts

![Supplementary Figure S2: Descriptive 6-locus suberin-panel counts across K = 4 studies](../figures/figS2_suberin_subgroup.png)

### Supplementary Table S1. Closed-Set Classification Summary (`results/gate2/classification/study.csv`, `v1.2.1` GPU Provenance)

| Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random AP | LODO AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SRP171040 | Centroid | 0.858 | 0.701 | +0.157 | 0.889 | 0.771 | 0.841 | 0.718 | NA | NA |
| SRP171040 | LogReg | 0.948 | 0.726 | +0.222 | 0.951 | 0.800 | 0.940 | 0.757 | 0.996 | 0.983 |
| SRP171040 | LightGBM | 0.974 | 0.734 | +0.240 | 0.973 | 0.812 | 0.969 | 0.784 | 0.999 | 0.983 |
| SRP171040 | MLP P0 (seed 20261222) | 0.961 | 0.711 | +0.250 | 0.963 | 0.792 | 0.953 | 0.748 | 0.998 | 0.975 |
| SRP171040 | MLP (seed 20261223) | 0.963 | 0.704 | +0.259 | 0.964 | 0.788 | 0.956 | 0.747 | 0.997 | 0.968 |
| SRP171040 | MLP (seed 20261224) | 0.962 | 0.702 | +0.260 | 0.963 | 0.786 | 0.955 | 0.745 | 0.996 | 0.963 |
| SRP171040 | MLP ensemble | 0.965 | 0.710 | +0.254 | 0.965 | 0.792 | 0.958 | 0.752 | 0.998 | 0.975 |
| SRP173393 | Centroid | 0.742 | 0.657 | +0.085 | 0.793 | 0.729 | 0.706 | 0.602 | NA | NA |
| SRP173393 | LogReg | 0.886 | 0.690 | +0.196 | 0.889 | 0.733 | 0.893 | 0.692 | 0.944 | 0.850 |
| SRP173393 | LightGBM | 0.930 | 0.696 | +0.235 | 0.921 | 0.744 | 0.939 | 0.722 | 0.974 | 0.898 |
| SRP173393 | MLP P0 (seed 20261222) | 0.914 | 0.710 | +0.204 | 0.914 | 0.756 | 0.916 | 0.713 | 0.964 | 0.881 |
| SRP173393 | MLP (seed 20261223) | 0.912 | 0.713 | +0.199 | 0.907 | 0.761 | 0.917 | 0.714 | 0.962 | 0.860 |
| SRP173393 | MLP (seed 20261224) | 0.914 | 0.724 | +0.190 | 0.916 | 0.770 | 0.915 | 0.722 | 0.962 | 0.867 |
| SRP173393 | MLP ensemble | 0.922 | 0.720 | +0.202 | 0.919 | 0.766 | 0.925 | 0.723 | 0.968 | 0.880 |
| SRP182008 | Centroid | 0.866 | 0.793 | +0.073 | 0.882 | 0.826 | 0.862 | 0.783 | NA | NA |
| SRP182008 | LogReg | 0.888 | 0.734 | +0.154 | 0.890 | 0.747 | 0.881 | 0.729 | 0.970 | 0.840 |
| SRP182008 | LightGBM | 0.943 | 0.768 | +0.176 | 0.940 | 0.767 | 0.938 | 0.762 | 0.990 | 0.934 |
| SRP182008 | MLP P0 (seed 20261222) | 0.916 | 0.737 | +0.179 | 0.914 | 0.748 | 0.909 | 0.735 | 0.975 | 0.874 |
| SRP182008 | MLP (seed 20261223) | 0.915 | 0.724 | +0.191 | 0.914 | 0.732 | 0.908 | 0.722 | 0.974 | 0.855 |
| SRP182008 | MLP (seed 20261224) | 0.915 | 0.726 | +0.189 | 0.914 | 0.737 | 0.907 | 0.730 | 0.974 | 0.839 |
| SRP182008 | MLP ensemble | 0.922 | 0.733 | +0.188 | 0.920 | 0.742 | 0.916 | 0.735 | 0.978 | 0.875 |
| SRP235541 | Centroid | 0.867 | 0.762 | +0.105 | 0.856 | 0.758 | 0.873 | 0.788 | NA | NA |
| SRP235541 | LogReg | 0.958 | 0.861 | +0.097 | 0.957 | 0.844 | 0.955 | 0.855 | 0.991 | 0.926 |
| SRP235541 | LightGBM | 0.972 | 0.857 | +0.115 | 0.971 | 0.834 | 0.970 | 0.845 | 0.996 | 0.946 |
| SRP235541 | MLP P0 (seed 20261222) | 0.968 | 0.860 | +0.108 | 0.966 | 0.841 | 0.966 | 0.853 | 0.995 | 0.905 |
| SRP235541 | MLP (seed 20261223) | 0.966 | 0.873 | +0.093 | 0.965 | 0.856 | 0.964 | 0.867 | 0.995 | 0.927 |
| SRP235541 | MLP (seed 20261224) | 0.967 | 0.882 | +0.085 | 0.965 | 0.868 | 0.965 | 0.877 | 0.994 | 0.930 |
| SRP235541 | MLP ensemble | 0.970 | 0.878 | +0.092 | 0.968 | 0.861 | 0.968 | 0.871 | 0.995 | 0.931 |
| equal_mean | Centroid | 0.833 | 0.728 | +0.105 | 0.855 | 0.771 | 0.820 | 0.723 | NA | NA |
| equal_mean | LogReg | 0.920 | 0.753 | +0.167 | 0.922 | 0.781 | 0.917 | 0.758 | 0.975 | 0.900 |
| equal_mean | LightGBM | 0.955 | 0.764 | +0.191 | 0.951 | 0.789 | 0.954 | 0.778 | 0.990 | 0.940 |
| equal_mean | MLP P0 (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.939 | 0.784 | 0.936 | 0.762 | 0.983 | 0.909 |
| equal_mean | MLP (seed 20261223) | 0.939 | 0.754 | +0.186 | 0.937 | 0.784 | 0.936 | 0.763 | 0.982 | 0.903 |
| equal_mean | MLP (seed 20261224) | 0.939 | 0.759 | +0.181 | 0.939 | 0.790 | 0.936 | 0.768 | 0.982 | 0.900 |
| equal_mean | MLP ensemble | 0.944 | 0.760 | +0.184 | 0.943 | 0.791 | 0.942 | 0.770 | 0.985 | 0.916 |
| pooled | Centroid | 0.846 | 0.735 | +0.111 | 0.858 | 0.740 | 0.835 | 0.721 | NA | NA |
| pooled | LogReg | 0.934 | 0.759 | +0.174 | 0.934 | 0.764 | 0.927 | 0.762 | 0.988 | 0.908 |
| pooled | LightGBM | 0.964 | 0.772 | +0.192 | 0.962 | 0.769 | 0.960 | 0.781 | 0.995 | 0.929 |
| pooled | MLP P0 (seed 20261222) | 0.950 | 0.756 | +0.193 | 0.949 | 0.761 | 0.944 | 0.762 | 0.992 | 0.899 |
| pooled | MLP (seed 20261223) | 0.950 | 0.756 | +0.194 | 0.949 | 0.762 | 0.945 | 0.763 | 0.992 | 0.901 |
| pooled | MLP (seed 20261224) | 0.950 | 0.758 | +0.192 | 0.949 | 0.765 | 0.944 | 0.767 | 0.991 | 0.901 |
| pooled | MLP ensemble | 0.954 | 0.762 | +0.192 | 0.952 | 0.767 | 0.949 | 0.770 | 0.993 | 0.909 |

### Supplementary Table S2. Four-Study Equal-Mean Calibration and Threshold Transfer (`results/gate3/summary.csv`, `v1.2.1` GPU Provenance)

| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage c | |c−0.90| (pp) | Sel. Risk | C_endo | Endo Gap (pp) | R_endo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogReg | U | 1.00 | 0.95 | 2.17 | 0.35 | 0.168 | 0.067 | 0.909 | 1.9 | 0.153 | 0.910 | +0.11 | 0.759 |
| LogReg | A | 3.02 | 0.81 | 0.84 | 0.31 | 0.122 | 0.066 | 0.856 | 4.6 | 0.134 | 0.849 | -0.70 | 0.733 |
| LogReg | B | 6.81 | 0.47 | 0.57 | 0.28 | 0.049 | 0.069 | 0.931 | 3.1 | 0.160 | 0.909 | -2.2 | 0.759 |
| LightGBM | U | 1.00 | 0.81 | 0.74 | 0.29 | 0.113 | 0.054 | 0.871 | 3.5 | 0.121 | 0.824 | -4.7 | 0.730 |
| LightGBM | A | 1.24 | 0.92 | 0.64 | 0.28 | 0.095 | 0.055 | 0.744 | 15.6 | 0.084 | 0.705 | -3.9 | 0.667 |
| LightGBM | B | 2.48 | 0.53 | 0.55 | 0.26 | 0.076 | 0.056 | 0.866 | 3.4 | 0.119 | 0.799 | -6.7 | 0.727 |
| MLP P0 (seed 20261222) | U | 1.00 | 0.97 | 1.66 | 0.35 | 0.166 | 0.094 | 0.897 | 2.2 | 0.146 | 0.885 | -1.2 | 0.755 |
| MLP P0 (seed 20261222) | A | 2.28 | 0.92 | 0.79 | 0.32 | 0.130 | 0.101 | 0.823 | 7.7 | 0.120 | 0.804 | -1.8 | 0.723 |
| MLP P0 (seed 20261222) | B | 3.68 | 0.60 | 0.63 | 0.29 | 0.075 | 0.105 | 0.912 | 2.4 | 0.151 | 0.891 | -2.1 | 0.759 |
| MLP ensemble | U | 1.00 | 0.85 | 1.39 | 0.31 | 0.137 | 0.064 | 0.888 | 2.4 | 0.136 | 0.864 | -2.4 | 0.748 |
| MLP ensemble | A | 2.02 | 0.89 | 0.76 | 0.29 | 0.105 | 0.064 | 0.806 | 9.4 | 0.110 | 0.782 | -2.4 | 0.707 |
| MLP ensemble | B | 3.51 | 0.51 | 0.60 | 0.28 | 0.061 | 0.064 | 0.906 | 2.8 | 0.142 | 0.873 | -3.3 | 0.754 |

### Supplementary Table S3. Complete 2×2 Embedding × Normalization Distance Grid (`results/v2/ood_distance_grid_means.csv`, `v2` CPU Provenance)

| Model | Representation & Norm | Budget | AUROC | Matched-90% Rej. (%) | Matched Δ vs. MSP-B (pp) | Deployed Known Acc. (%) | Deployed Rej. (%) | Deployed Δ vs. MSP-B (pp) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mlp11 | `mlp_l2` | 0+10 (kNN only) | 0.749 | 38.09 | +7.43 | 91.67 | 32.07 | +5.98 |
| mlp11 | `mlp_raw` | 0+10 (kNN only) | 0.757 | 38.64 | +7.99 | 91.52 | 33.05 | +6.95 |
| mlp11 | `pca_l2` | 0+10 (kNN only) | 0.698 | 30.76 | +0.10 | 93.22 | 12.64 | -13.46 |
| mlp11 | `pca_raw` | 0+10 (kNN only) | 0.612 | 21.41 | -9.25 | 94.40 | 14.04 | -12.06 |
| mlp11 | `mlp_l2` | 5+5 dual gate | 0.734 | 31.72 | +1.07 | 91.32 | 27.08 | +0.99 |
| mlp11 | `mlp_raw` | 5+5 dual gate | 0.744 | 32.17 | +1.51 | 91.25 | 27.51 | +1.41 |
| mlp11 | `pca_l2` | 5+5 dual gate | 0.710 | 29.72 | -0.93 | 92.09 | 20.24 | -5.85 |
| mlp11 | `pca_raw` | 5+5 dual gate | 0.669 | 27.69 | -2.97 | 93.62 | 19.88 | -6.21 |
| mlp11 | `mlp_l2` | 8+2 dual gate | 0.740 | 33.50 | +2.84 | 91.05 | 29.61 | +3.51 |
| mlp11 | `mlp_raw` | 8+2 dual gate | 0.749 | 34.52 | +3.87 | 91.01 | 30.65 | +4.56 |
| mlp11 | `pca_l2` | 8+2 dual gate | 0.706 | 30.33 | -0.33 | 92.91 | 16.15 | -9.95 |
| mlp11 | `pca_raw` | 8+2 dual gate | 0.656 | 25.22 | -5.44 | 94.38 | 16.45 | -9.65 |
| mlp16 | `mlp_l2` | 0+10 (kNN only) | 0.752 | 35.81 | +4.59 | 90.26 | 33.69 | +6.71 |
| mlp16 | `mlp_raw` | 0+10 (kNN only) | 0.757 | 36.48 | +5.27 | 90.27 | 34.08 | +7.10 |
| mlp16 | `pca_l2` | 0+10 (kNN only) | 0.698 | 30.76 | -0.45 | 93.22 | 12.64 | -14.35 |
| mlp16 | `pca_raw` | 0+10 (kNN only) | 0.612 | 21.41 | -9.81 | 94.40 | 14.04 | -12.95 |
| mlp16 | `mlp_l2` | 5+5 dual gate | 0.741 | 31.68 | +0.46 | 90.71 | 27.74 | +0.75 |
| mlp16 | `mlp_raw` | 5+5 dual gate | 0.742 | 31.93 | +0.71 | 90.68 | 28.05 | +1.06 |
| mlp16 | `pca_l2` | 5+5 dual gate | 0.708 | 29.54 | -1.68 | 91.51 | 21.25 | -5.74 |
| mlp16 | `pca_raw` | 5+5 dual gate | 0.665 | 27.08 | -4.14 | 92.96 | 21.12 | -5.86 |
| mlp16 | `mlp_l2` | 8+2 dual gate | 0.743 | 32.80 | +1.58 | 90.32 | 30.16 | +3.17 |
| mlp16 | `mlp_raw` | 8+2 dual gate | 0.746 | 33.14 | +1.92 | 90.25 | 30.74 | +3.76 |
| mlp16 | `pca_l2` | 8+2 dual gate | 0.705 | 30.23 | -0.98 | 92.55 | 17.18 | -9.80 |
| mlp16 | `pca_raw` | 8+2 dual gate | 0.650 | 24.64 | -6.58 | 94.08 | 17.19 | -9.79 |

### Supplementary Table S4. `GSE167135` Per-Library Depth Confounding (`results/v2/leaf_library_confounding.csv`)

| Leaf Cell Type | Library (`Reporter`) | Cells n | Median UMI | Median Detected AGIs | Detected AGIs Rej. (M / D %) | MLP-11 MSP-B Rej. (M / D %) | LGBM MSP-B Rej. (M / D %) | LGBM max-logit Rej. (M / D %) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mesophyll | `SRX10136411` (`ATML1p`) | 1,783 | 2628 | 1063 | 14.1 / 10.3 | 27.2 / 23.1 | 56.2 / 55.8 | 88.8 / 88.7 |
| Mesophyll | `SRX10136412` (`TMMp_rep1`) | 46 | 475 | 378 | 87.1 / 84.1 | 38.6 / 32.9 | 73.2 / 76.7 | 94.4 / 93.9 |
| Mesophyll | `SRX10136413` (`TMMp_rep2`) | 63 | 446 | 346 | 96.2 / 97.6 | 38.6 / 31.5 | 71.5 / 76.7 | 92.8 / 92.0 |
| Mesophyll | `SRX10136414` (`TMMp_rep3`) | 46 | 406 | 330 | 92.4 / 90.3 | 40.5 / 33.2 | 68.6 / 73.8 | 92.1 / 91.1 |
| Leaf guard cell | `SRX10136411` (`ATML1p`) | 1,357 | 5409 | 2029 | 3.7 / 2.9 | 49.8 / 42.5 | 87.7 / 89.3 | 94.7 / 94.6 |
| Leaf guard cell | `SRX10136412` (`TMMp_rep1`) | 701 | 510 | 380 | 92.9 / 92.7 | 48.2 / 40.5 | 79.3 / 80.5 | 93.0 / 91.7 |
| Leaf guard cell | `SRX10136413` (`TMMp_rep2`) | 615 | 474 | 362 | 95.7 / 96.4 | 47.9 / 40.7 | 78.7 / 80.0 | 93.1 / 91.6 |
| Leaf guard cell | `SRX10136414` (`TMMp_rep3`) | 738 | 473 | 361 | 95.1 / 95.6 | 48.2 / 41.3 | 78.4 / 79.5 | 93.2 / 92.0 |

### Supplementary Table S5. Integrated Gradients Quadrature Convergence (`results/v2/ig_zero_residuals.csv`, `ig_real_path_residuals.csv`)

| Model | Baseline & Quadrature Rule | Paths / Cells | Protocol Rel. Median | Protocol Rel. P95 | Unfloored Rel. P95 | Cells/Paths ≥ 5% |
|---|---|---:|---:|---:|---:|---:|
| `mlp11` | Zero baseline: `uniform64_f32` | 4,879 cells | 1.55e-01 | 6.72e-01 | 6.79e-01 | 3,814 |
| `mlp11` | Zero baseline: `uniform64_f64` | 4,879 cells | 1.55e-01 | 6.72e-01 | 6.79e-01 | 3,814 |
| `mlp11` | Zero baseline: `power4_gl128` | 4,879 cells | 6.06e-15 | 1.78e-11 | 1.78e-11 | 0 |
| `mlp11` | Zero baseline: `power4_gl256` | 4,879 cells | 3.57e-16 | 2.17e-15 | 2.20e-15 | 0 |
| `mlp11` | Zero baseline: `power4_gl512` | 4,879 cells | 3.55e-16 | 2.13e-15 | 2.19e-15 | 0 |
| `mlp11` | Zero baseline: `power4_gl256_native_endpoints` | 4,879 cells | 1.16e-07 | 3.81e-07 | 3.88e-07 | 0 |
| `mlp11` | 50 real refs: `power4_gl256` (`path`) | 243,950 | 2.24e-16 | 9.52e-16 | 9.95e-16 | 0 |
| `mlp11` | 50 real refs: `power4_gl256` (`per_cell_mean`) | 4,879 | 2.19e-16 | 7.75e-16 | 7.89e-16 | 0 |
| `mlp16` | Zero baseline: `uniform64_f32` | 4,879 cells | 4.12e-01 | 9.16e-01 | 9.27e-01 | 4,129 |
| `mlp16` | Zero baseline: `uniform64_f64` | 4,879 cells | 4.12e-01 | 9.16e-01 | 9.27e-01 | 4,129 |
| `mlp16` | Zero baseline: `power4_gl128` | 4,879 cells | 3.68e-11 | 1.70e-08 | 1.75e-08 | 0 |
| `mlp16` | Zero baseline: `power4_gl256` | 4,879 cells | 6.38e-16 | 1.89e-13 | 2.01e-13 | 0 |
| `mlp16` | Zero baseline: `power4_gl512` | 4,879 cells | 2.72e-16 | 2.50e-15 | 2.72e-15 | 0 |
| `mlp16` | Zero baseline: `power4_gl256_native_endpoints` | 4,879 cells | 1.08e-07 | 3.90e-07 | 4.23e-07 | 0 |
| `mlp16` | 50 real refs: `power4_gl256` (`path`) | 243,950 | 2.51e-16 | 1.04e-15 | 1.13e-15 | 0 |
| `mlp16` | 50 real refs: `power4_gl256` (`per_cell_mean`) | 4,879 | 2.37e-16 | 7.53e-16 | 8.01e-16 | 0 |

### Supplementary Table S6. Reconciled Positive Top-50 `Endodermis` Marker Enrichment (`results/v2/enrichment_table_s4_reconciled.csv`, Updating Historical `Table S4`)

| Study | Model | M / N | `v1.2.1` 64-pt (x/50, q, Sig.) | `v2` 256-pt Zero (x/50, AGIs, q, Sig.) | `v2` 256-pt 50-Real-Ref (x/50, AGIs, q, Sig.) |
|---|---|---:|---|---|---|
| SRP171040 | LogReg | 4/2000 | 1/50 (q=0.129, No) | 1/50 (AT1G16390; q=0.129, No) | 1/50 (AT1G16390; q=0.119, No) |
| SRP171040 | LightGBM | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G30750, AT5G57620; q=0.0061, Yes) | 2/50 (AT1G30750, AT5G57620; q=0.0061, Yes) |
| SRP171040 | MLP-11 | 4/2000 | 1/50 (q=0.129, No) | 2/50 (AT1G16390, AT5G57620; q=0.0061, Yes) | 2/50 (AT1G16390, AT5G57620; q=0.0061, Yes) |
| SRP173393 | LogReg | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G30750, AT4G16270; q=0.0061, Yes) | 2/50 (AT1G30750, AT4G16270; q=0.0061, Yes) |
| SRP173393 | LightGBM | 4/2000 | 1/50 (q=0.129, No) | 1/50 (AT1G30750; q=0.129, No) | 1/50 (AT1G30750; q=0.119, No) |
| SRP173393 | MLP-11 | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) |
| SRP182008 | LogReg | 5/2000 | 1/50 (q=0.13, No) | 1/50 (AT3G54220; q=0.13, No) | 1/50 (AT3G54220; q=0.119, No) |
| SRP182008 | LightGBM | 5/2000 | 1/50 (q=0.13, No) | 1/50 (AT1G16390; q=0.13, No) | 1/50 (AT1G16390; q=0.119, No) |
| SRP182008 | MLP-11 | 5/2000 | 0/50 (q=1, No) | 0/50 (None; q=1, No) | 1/50 (AT5G57620; q=0.119, No) |
| SRP235541 | LogReg | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G16390, AT1G30750; q=0.0061, Yes) | 2/50 (AT1G16390, AT1G30750; q=0.0061, Yes) |
| SRP235541 | LightGBM | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT1G30750, AT5G57620; q=0.000231, Yes) | 3/50 (AT1G16390, AT1G30750, AT5G57620; q=0.000231, Yes) |
| SRP235541 | MLP-11 | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) |

