# Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation

**RootCellAI Benchmark Technical Report · Mu Liang**

## Abstract

Automated cell-type annotation in plant single-cell RNA sequencing (scRNA-seq) is routinely evaluated using within-study random splits, leaving cross-laboratory generalization, probability calibration, and selective acceptance thresholds poorly characterized. We benchmarked five model configurations across four independent *Arabidopsis thaliana* root droplet scRNA-seq studies (SRP171040, SRP173393, SRP182008, SRP235541; K = 4) harmonized in scPlantDB: 52,384 closed-set wild-type/reporter cells across 6 major root tissues (4,879 reference Endodermis cells) on 32,241 TAIR10/Araport11 AGI genes, alongside 7,940 outside-closed-set cells (3,584 cell-cycle phase, 1,795 Meristematic, 1,393 Unknow, 911 unresolved Root cap, and 257 Stem cell niche) held out of training and threshold selection. Across all 20 paired study-by-model comparisons on identical cells (RQ1), 5-fold pooled random-split Macro-F1 exceeded leave-one-study-out (LODO) Macro-F1: four-study equal-weight drops (Random − LODO) spanned +0.105 (Centroid, 0.833 vs. 0.728), +0.167 (LogReg, 0.920 vs. 0.753), +0.185 (single-seed MLP [seed 20261222], 0.940 vs. 0.755), and +0.191 (LightGBM, 0.955 vs. 0.764), with the 3-seed MLP ensemble at +0.184 (0.944 vs. 0.760). Errors concentrated in bidirectional Columella ↔ lateral root cap (LRC) confusion whose dominant direction reversed between studies, while Centroid achieved the highest unseen-study F1 on Endodermis (0.90). For 90%-target maximum softmax probability (MSP) threshold transfer (RQ2, where B − A on the single-seed MLP was the primary comparison), coverage accuracy improved because thresholds were selected on held-out training studies rather than from temperature scaling itself: mean target-coverage error |c − 0.90| in percentage points (A / B / U, where U applies no scaling [T = 1] but selects its threshold on held-out training studies) was 4.6 / 3.1 / 1.9 for LogReg, 15.6 / 3.4 / 3.5 for LightGBM, 7.7 / 2.4 / 2.2 for MLP, and 9.4 / 2.8 / 2.4 for the MLP ensemble. Temperature scaling on held-out training studies (B) instead improved probability calibration, reducing single-seed MLP negative log-likelihood (NLL) from 1.66 (U) and 0.79 (A) to 0.63 (B) and 15-bin expected calibration error (ECE) from 0.17 (U) and 0.13 (A) to 0.075 (B), while shifting selective risk by +3.0 percentage points (12.0% to 15.1% as coverage rose from 82.3% to 91.2%) and leaving the signed Endodermis coverage gap (C_endo − c) nearly unchanged (−0.26 percentage points, −1.8% to −2.1%). In error review, feature attribution, and 3,873-gene (B ∪ C ∪ D) candidate confounder ablation (RQ3), joint deletion did not consistently improve LODO Macro-F1 (LogReg −0.0089, LightGBM +0.00093, MLP −0.0039). All metrics quantify agreement with scPlantDB silver labels at effective study sample size K = 4.

## 1. Problem Statement and Benchmark Scope

Cross-study deployment of single-cell classifiers requires not only accurate top-1 tissue predictions (RQ1) [Abdelaal et al., 2019; Lu et al., 2026] but also transferable confidence thresholds when laboratories automate acceptance at a target coverage such as 90% and route remaining cells for manual review (RQ2) [Guo et al., 2017; Yu et al., 2022; Khatri & Bonn, 2022; Lopez-De-Castro et al., 2025]. When temperature scaling and maximum softmax probability (MSP) cutoffs are tuned on in-domain random folds (A), unmodeled batch and dissociation shifts inflate held-out confidence miscalibration and distort realized coverage c, potentially magnifying class-specific abstention disparities on structurally critical lineages such as the root Endodermis [Jones et al., 2021; Rabanser & Papernot, 2025]. Furthermore, apparent cross-study agreement or failure can reflect developmental transitions, marker provenance overlap, or dissociation-induced stress transcripts (RQ3) [Denyer et al., 2019; Shahan et al., 2022].

RootCellAI addresses three bounded research questions on *A. thaliana* root droplet scRNA-seq: **(RQ1)** How large is the paired generalization drop between 5-fold pooled random splits and leave-one-study-out (LODO) evaluation across Centroid, L2 LogReg, LightGBM, single-seed MLP (seed 20261222), and 3-seed MLP ensemble? **(RQ2)** For identical outer-LODO classifiers, how do temperature scaling and 90%-target MSP threshold selection on held-out training studies (B) vs. unscaled held-out-study thresholds (U) and in-domain calibration (A) affect probability calibration (NLL, ECE, Brier), outer-study target deviation |c − 0.90|, and signed Endodermis coverage gap C_endo − c? **(RQ3)** What error modes, cross-split feature-attribution patterns, and joint organelle/ribosomal/protoplasting-induced gene-deletion sensitivities (3,873 genes) characterize cross-study Endodermis classification?

## 2. Cohort Audit and Split Design

Five candidate *A. thaliana* root studies in scPlantDB [He et al., 2024] were audited against raw and processed metadata (`DATA.md`). SRP330542 [Graeff et al., 2021] contained exclusively brassinosteroid-perturbed libraries (0 untreated wild-type controls) and was excluded before modeling. Across the four eligible studies (SRP171040 [Ryu et al., 2019], SRP173393 [Denyer et al., 2019], SRP182008 [Zhang et al., 2019], and SRP235541 [Wendrich et al., 2020]; 9 eligible Col-0 wild-type or developmental GFP/YFP reporter libraries across 19 runs), 88,520 H5AD records were deduplicated by composite cell identity (13,116 consistent duplicate rows collapsed; 316 label-conflicting rows across 158 keys removed) and filtered to exclude 14,764 mutant rows (`rhd6`, `gl2`, `shr-3`; `configs/scplantdb_libraries.csv`). All 60,324 remaining representative cells passed conservative quality control (≥ 200 detected genes, > 0 UMI) on the exact 32,241-gene TAIR10/Araport11 intersection (Figure 1a).

![Figure 1: Cohort selection with parallel closed-set and outside-set branches, tissue mix, and cross-study split sizes](../figures/fig1_cohort_splits.png)

| Study | Source reference | H5AD rows | Closed-set n | Outside n | Ref. Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |
|---|---|---:|---:|---:|---:|---:|---:|
| SRP171040 | Ryu et al. (2019) | 33,956 | 20,631 | 549 | 2,230 (10.8%) | 31,753 | 3 / 2,227 |
| SRP173393 | Denyer et al. (2019) | 13,252 | 7,750 | 3,514 | 452 (5.8%) | 44,634 | 0 / 452 |
| SRP182008 | Zhang et al. (2019) | 13,514 | 11,877 | 1,637 | 854 (7.2%) | 40,507 | 84 / 770 |
| SRP235541 | Wendrich et al. (2020) | 27,798 | 12,126 | 2,240 | 1,343 (11.1%) | 40,258 | 3 / 1,340 |
| **Total** | **K = 4 studies** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | **33 folds (min Endo = 1,306)** | **1/4 ≥ 50 (not modeled)** |

Mapping scPlantDB cell types via `configs/cell_ontology_map.csv` (pooling root epidermis, root hair, and non-hair into Epidermis, and vascular/pericycle subtypes into Stele) partitioned the 60,324 QC-passing cells into two parallel branches (Figure 1a): **52,384 closed-set cells** across 6 universally supported classes (0: Columella, 1: Cortex, 2: Endodermis, 3: Epidermis, 4: LRC, 5: Stele; Figure 1b, Table 1) and **7,940 outside-closed-set cells** held out of training and threshold selection—comprising 3,584 cell-cycle phase labels (`G2/M phase` 1,619, `S phase` 1,425, `G1/G0 phase` 540), 1,795 `Meristematic cell`, 1,393 `Unknow`, 911 unresolved `Root cap`, and 257 `Stem cell niche` (`results/gate0/v12/exclusions.csv`). The 33 training partitions (5 stratified random folds, 4 outer-LODO folds, 12 inner-A stratified 3-folds, and 12 inner-B leave-one-training-study-out folds) satisfied every support floor (minimum training Endodermis = 1,306 ≥ 150) with matched per-fold validation sizes between A and B (Figure 1c). For the 6-gene suberin-associated Endodermis subgroup (`AT3G11430` [GPAT5], `AT5G58860` [CYP86A1], `AT5G41040` [ASFT], `AT5G22500` [FAR1], `AT3G44540` [FAR4], `AT3G44550` [FAR5]; `configs/suberin_genes.csv` [Serra & Geldner, 2022]; positive defined as ≥ 2 of 6 detected genes), counts yielded 3, 0, 84, and 3 positive cells (Supplementary Figure S2); because only 1 of 4 studies met the ≥ 50 dual-group floor (3 studies required), subgroup modeling was not pursued beyond descriptive counts.

## 3. Methods

**Preprocessing and classifier families (`src/fold_data.py`, `src/gate1_models.py`).** Within every fold independently (strict train/test isolation enforced by synthetic negative-control unit tests), the top 2,000 highly variable genes (HVGs) were selected on training-set raw UMI counts only using Scanpy Seurat v3 (`flavor="seurat_v3"`, `batch_key="study"` whenever multiple training studies were present). Raw counts on the selected HVGs were normalized to counts per 10,000 (CP10K) using each cell's full 32,241-AGI raw UMI total, transformed with `log1p`, and standardized per gene using training-fitted z-scores (`StandardScaler`, unit divisor for constant columns) clipped to `[−10, +10]`. Five model configurations were evaluated on identical 52,384 cell IDs and 33 partitions: (i) **Centroid** (Pearson correlation to training class centroids; deterministic score baseline without probabilities), (ii) **LogReg** (unweighted L2-regularized multinomial logistic regression, `C = 1.0`, L-BFGS, CPU), (iii) **LightGBM** (unweighted 6-class GBDT, 200 trees, learning rate 0.05, 31 leaves, feature fraction 0.8, 12 CPU threads), (iv) **MLP** (single-seed primary neural model, seed `20261222`; 2-hidden-layer `[256, 128]` network with `LayerNorm`, `SiLU` activations, `Dropout(0.2)`, and a bias-free linear residual skip connection from 256 to 128 summed with the main `256 -> 128` projection; AdamW with `lr = 1e-3`, `weight_decay = 1e-4`, batch size 512, 30 deterministic float32 epochs on GPU, primary RQ2 model), and (v) **MLP ensemble** (arithmetic mean of uncalibrated softmax probability vectors across seeds `20261222`, `20261223`, and `20261224` on every inner and outer fold).

**Calibration states and selective policies (RQ2; `src/calibrate.py`, `src/selective.py`).** For each outer held-out study and probabilistic model, the *same* outer-LODO prediction matrix was evaluated under three calibration states using equal study weights over the 3 training studies: **uncalibrated (U)** (no scaling, `T = 1.0`, setting global MSP threshold τ_U at empirical 90% coverage on held-out training-study [inner-LODO, design B] out-of-fold scores), **in-domain temperature scaling (A)** (`T_A ∈ [0.05, 20]` fitted by equal-study-weighted NLL on 3-fold stratified in-domain out-of-fold predictions of the 3-study training pool, setting τ_A at 90% coverage on A), and **inner-LODO temperature scaling (B)** (`T_B ∈ [0.05, 20]` fitted by equal-study-weighted NLL on study-held-out inner-LODO predictions of the same 3-study training pool, setting τ_B at 90% coverage on B). For the MLP ensemble, temperature scaling acts on `log(max(p_ens, 1e-12))`. Cells are accepted iff calibrated `MSP ≥ τ` (tie-inclusive). The original primary RQ2 comparison was the paired B − A contrast on the single-seed MLP across K = 4 equally weighted studies on target-coverage deviation `|c − 0.90|` and signed reference Endodermis coverage gap `C_endo − c` (accompanied by the accounting lower bound `max(0, 1 − (1 − c) / π_endo)` and effective Endodermis recall `R_endo = accepted_correct_endo / N_endo`). Reporting U alongside A and B separates threshold selection on held-out studies (U vs. A) from temperature scaling (B vs. U). Secondary policies comprise a fixed `MSP ≥ 0.80` cutoff, inner-LODO predicted-class-specific 90% cutoffs (falling back to global τ_B when predicted class support < 50), retrospective equal 90% and 80% test-ranked acceptance budgets (`m = floor(0.90 n)` and `floor(0.80 n)`), and descriptive acceptance scoring of the 7,940 outside-closed-set cells.

**Error review, feature attribution, enrichment, and joint ablation (RQ3; `scripts/review_gate4.py`, `scripts/explain_gate4.py`, `src/attribution.py`, `src/ablation.py`).** Uncalibrated (`T = 1`) predictions were stratified into high (`MSP ≥ 0.90`) and low (`MSP < 0.80`) confidence bands; for the single-seed MLP, up to 30 high-confidence Endodermis false negatives (FN) and false positives (FP) per ordered study-by-class pair were matched to same-study true-positive Endodermis controls by nearest total raw UMI (467 sampled pairs, 0 unpaired). Unscaled Endodermis scores on all 4,879 reference Endodermis cells (primary signed ranking) and a class-share-weighted ≤ 32 cells/class/study pool (representative 768-cell absolute ranking) were attributed using standardized coefficients (LogReg; cell-level auxiliary `coef × z` for representative/case summaries), native TreeSHAP (`pred_contrib=True`, LightGBM [Lundberg et al., 2020]), and 64-step midpoint Integrated Gradients from the zero standardized baseline (single-seed MLP [Sundararajan et al., 2017]; 8-cell step-major float32 blocks). Positive Top-50 lists (`k = 50` within each fold's `N = 2,000` HVG background) were tested by one-sided hypergeometric enrichment (BH-FDR `q ≤ 0.05` across 12 tests [Benjamini & Hochberg, 1995]) against a 6-gene Endodermis marker panel (`configs/gate4/endodermis.csv`: `AT1G16390`, `AT1G30750`, `AT3G54220` [SCR], `AT4G16270` [PER40], `AT5G46600` [ALMT13], `AT5G57620` [MYB36], shared by SEMITONES and novoSpaRc in Shahan et al. [2022] Datasets 2F/2G). Finally, LogReg, LightGBM, and the single-seed MLP were re-fitted across all 33 partitions (99 fits total; MLP ensemble was not run) after deleting the 3,873-gene candidate confounder union (B ∪ C ∪ D: 120 ATMG/ATCG organelle genes [B], 246 cytosolic 80S ribosomal genes [C] from Salih et al. [2020] Table S2, and 3,533 bulk protoplasting-induced genes [D] at `log2FC ≥ 1`, `q < 0.05` from Denyer et al. [2019] Table S1; 0 AGI overlap with panel A), recomputing fold HVGs from the remaining 28,368 AGIs while retaining full-AGI UMI denominators.

## 4. Results

### 4.1 RQ1: Within-Study Random Splits Substantially Overstate Cross-Study Generalization

Across all 4 studies and all 5 model configurations (20 of 20 study-by-model comparisons), 5-fold pooled random-split Macro-F1 exceeded outer-LODO Macro-F1 on the exact same held-out cells (Figure 2a, Table 2, Supplementary Table S1). On a four-study equal-weight basis (K = 4), paired Macro-F1 drops (Random − LODO) spanned +0.105 for Centroid (0.833 vs. 0.728), +0.167 for LogReg (0.920 vs. 0.753), +0.185 for single-seed MLP (0.940 vs. 0.755), and +0.191 for LightGBM (0.955 vs. 0.764), while the 3-seed MLP ensemble reached +0.184 (0.944 vs. 0.760; individual MLP seeds `20261222`–`20261224` spanned 0.754–0.759 in equal-mean LODO Macro-F1, Figure 2b). Higher-capacity learners achieved the largest random-split gains over Centroid (+0.12 for LightGBM), yet roughly 71% of that margin disappeared on unseen studies (+0.036 LODO margin over Centroid), and relative model rank order changed between random splits and LODO in all 4 studies (Centroid led SRP182008 LODO Macro-F1 at 0.793 vs. 0.768 for LightGBM and 0.737 for MLP).

![Figure 2: Random splits vs. unseen-study (LODO) Macro-F1, drop on unseen studies, and per-class LODO F1](../figures/fig2_rq1_generalization.png)

| Model | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | A |c−0.90| (pp) | B |c−0.90| (pp) | U |c−0.90| (pp) | B−A Endo gap (pp) | B−A Sel. risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | -1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | -2.8 | +3.5 |
| MLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | -0.26 | +3.0 |
| MLP ensemble | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | -0.90 | +3.2 |

Class-wise decomposition (Figure 2c, Figure 3a, Supplementary Figure S1 for LightGBM; `results/gate2/classification/class.csv` and `confusion.csv`) revealed two key tissue-specific patterns. First, cross-study degradation concentrated in **bidirectional Columella ↔ LRC confusion**: mean LODO F1 fell to 0.42–0.51 for Columella and 0.51–0.63 for LRC, with the dominant confusion reversing direction between studies (75%–84% of SRP171040 Columella predicted as LRC [78% MLP, 82% LightGBM] vs. 64%–77% of SRP173393 LRC predicted as Columella [65% MLP, 77% LightGBM]) while both directions occurred simultaneously in SRP182008 (MLP: 33% Columella → LRC and 17% LRC → Columella) and SRP235541 (20% Columella → LRC and 13% LRC → Columella). Second, **Centroid achieved the highest unseen-study F1 on Endodermis (0.90)**, outperforming LogReg (0.82), LightGBM (0.84), MLP (0.82), and the MLP ensemble (0.82). Probabilistic models still ranked Endodermis well (Figure 3b; LODO AP 0.900 for LogReg, 0.909 for MLP, 0.916 for MLP ensemble, and 0.940 for LightGBM), but showed study-specific misclassification into Epidermis (13.5% in SRP173393), Cortex (13.3% in SRP182008), and Stele (22.0% in SRP235541) under MLP.

![Figure 3: Single-seed MLP 4-study LODO row-normalized confusion matrices and Endodermis precision-recall curves](../figures/fig3_confusion_pr.png)

### 4.2 RQ2: Held-Out-Study Thresholds Stabilize Coverage; Temperature Scaling Improves Probability Calibration

Uncalibrated LODO classifiers (U, `T = 1`) were strongly overconfident on unseen studies (Figure 4a,b, Supplementary Table S2): four-study equal-weight NLL and 15-bin ECE reached 1.66 and 0.17 for MLP (2.17 and 0.17 for LogReg; 0.74 and 0.11 for LightGBM; 1.39 and 0.14 for MLP ensemble). In-domain temperature scaling (A) yielded modest temperatures (MLP mean `T_A = 2.28`) that remained under-scaled for cross-study shift (mean NLL = 0.79, ECE = 0.13), whereas held-out-study (inner-LODO) temperature scaling (B; conceptually aligned with multi-domain temperature scaling [Yu et al., 2022]) learned larger temperatures (MLP mean `T_B = 3.68`; 0 of 32 fits hit the `[0.05, 20]` bounds) and **reduced NLL from 0.79 to 0.63** on MLP (improving in 4 of 4 studies) while reducing ECE to 0.075 (Brier 0.32 to 0.29).

![Figure 4: Reliability diagrams for single-seed MLP (bins with n ≥ 20 connected with 95% Wilson CI) and four-model U/A/B NLL, ECE, and Brier comparison](../figures/fig4_calibration_reliability.png)

Under 90%-target MSP threshold transfer (Figure 5a,b, Table 2; `results/gate3/locked.csv`), in-domain tuning (A) selected overly stringent cutoffs (MLP mean `τ_A = 0.92`) and under-covered 4 of 4 unseen studies (84.5%, 77.3%, 79.2%, 88.1%; mean coverage 82.3%, mean `|c − 0.90| = 7.7` pp). Under the primary comparison (B − A on single-seed MLP), inner-LODO calibration (B, mean `τ_B = 0.60`) restored outer coverages to 91.3%, 91.2%, 87.4%, and 94.8% (mean 91.2%), cutting mean `|c − 0.90|` by 5.3 pp (from 7.7 to 2.4 pp; reduced in 3 of 4 studies, overshooting in SRP235541 from 1.9 to 4.8 pp). Crucially, however, comparing **U** (no temperature scaling, `T = 1`, with `τ_U` selected on the same held-out training studies in `src/calibrate.py`) against **A** and **B** shows that **coverage improvement comes from selecting the threshold on held-out studies, not from temperature scaling**: mean `|c − 0.90|` in percentage points across A / B / U was **4.6 / 3.1 / 1.9** for LogReg, **15.6 / 3.4 / 3.5** for LightGBM, **7.7 / 2.4 / 2.2** for MLP (mean U coverage 89.7% at mean `τ_U = 0.97`), and **9.4 / 2.8 / 2.4** for the MLP ensemble. Thus, held-out-study threshold selection drives target-coverage accuracy, whereas temperature scaling (B vs. U) specifically improves probability calibration (NLL, ECE, Brier). Because B accepted 8.9 pp more cells than A on MLP, selective risk (errors / accepted) rose by +3.0 pp (12.0% to 15.1%) while effective Endodermis recall `R_endo` rose by +3.6 pp (72.3% to 75.9%, Figure 5c).

![Figure 5: RQ2 risk-coverage curves, A vs. B cutoff transfer, Endodermis and outside-set acceptance, and fixed 90% budget swaps](../figures/fig5_rq2_selective_transfer.png)

By contrast, the signed Endodermis coverage gap `C_endo − c` changed by only -0.26 pp on MLP under B − A (−1.8 pp under A to −2.1 pp under B, 2 studies up and 2 down; −1.2 pp under U; Figure 5b). Heterogeneity across studies remained substantial: Endodermis was accepted at a higher rate than the study average in SRP171040 (B gap +6.5 pp) and SRP173393 (+2.4 pp) but lower in SRP182008 (−8.8 pp) and SRP235541 (−8.5 pp), where `C_endo` (78.6% and 86.3%) stayed above the accounting lower bound (0.0% and 52.6%, Figure 5c). Predicted-class-specific inner-LODO cutoffs shifted MLP signed Endodermis gap by +0.10 pp (to -2.0 pp) with +0.40 pp larger overall target deviation (2.8 pp). On the 7,940 held-out outside-closed-set cells (Figure 5c), MLP accepted 63.8%–76.1% under B (mean 71.3%, vs. 49.9% under A and 68.9% under U); because 96.8% of these cells carry cell-cycle, meristematic, unassigned (`Unknow`), or unresolved `Root cap` labels rather than distinct non-closed-set tissues, this figure is reported descriptively and cannot be interpreted as out-of-distribution error.

Comparing threshold transfer against a retrospective equal 90% acceptance budget (`m = floor(0.90 n)`, Figure 5d) confirms the mechanism: moving from A to B on MLP expanded acceptance unidirectionally by 1,402, 1,078, 977, and 802 incoming cells with **0 outgoing cells** in all 4 studies, whereas fixing coverage at 90% swapped only 51, 51, 66, and 63 cells per study (mean 58, 0.27%–0.73% of accepted cells; equal-mean Δrisk = +0.00020, ΔC_endo = -0.0047, ΔR_endo = -0.0016). This indicates that on MLP, B − A acceptance differences stem predominantly from threshold placement rather than score reordering; scalar temperature scaling preserves top-1 argmax predictions (0 label changes) while not guaranteeing cross-sample MSP rank invariance [Rabanser & Papernot, 2025] (LightGBM and LogReg exhibited 110–267 and 161–282 swaps at an equal 90% acceptance budget).

### 4.3 RQ3: High-Confidence Disagreements, Attribution Limits, and 3,873-Gene Joint Ablation

Uncalibrated high confidence (`T = 1`, `MSP ≥ 0.90`) encompassed 92.8%–94.7% of closed-set cells in MLP (78.4%–86.0% in LightGBM, Supplementary Table S3) and coexisted with concentrated Endodermis label disagreements (Figure 6a): MLP produced 642 high-confidence Endodermis FP cells in SRP171040 (403 reference Epidermis → Endodermis, 180 Cortex → Endodermis) and 276 high-confidence FN cells in SRP235541 (224 Endodermis → Stele). Nearest-UMI matching sampled 467 paired cases across 40 ordered strata (0 unpaired; per-stratum median UMI distance 0–105, maximum 34,822 in SRP173393 Endodermis → Epidermis); neither sequencing depth nor 4-model voting separates biological transition states from scPlantDB silver-label granularity, and no labels were altered.

![Figure 6: High-confidence Endodermis errors, cross-split attribution stability, marker enrichment and IG error, and 3,873-gene confounder ablation](../figures/fig6_rq3_error_attribution_ablation.png)

Across the 6 pairs of outer-LODO splits (1,629–1,706 shared HVGs per pair, with each pair sharing 2 of 3 training studies), positive Top-50 Endodermis Jaccard overlap averaged 0.28 (LogReg), 0.40 (LightGBM), and 0.19 (MLP), while shared-HVG signed Spearman ρ averaged 0.56, 0.21, and 0.21 (0.60, 0.65, and 0.63 on 6-class representative absolute rankings; Figure 6b). Four genes (`AT1G05260`, `AT2G14900`, `AT4G11290`, and `AT3G32980`) appeared in the Top 10 across all 12 study-by-model primary rankings (`results/gate4/top50.csv`). Against the 6-gene Endodermis marker panel A (`M = 4, 4, 5, 4` markers present in the `N = 2,000` HVG backgrounds), 6 of 12 primary Top-50 tests met BH-FDR `q ≤ 0.05` (Figure 6c, Supplementary Table S4): all 3 models in SRP235541 (`q = 0.00023–0.0071`), LogReg and MLP in SRP173393, LightGBM in SRP171040, and 0 of 3 models in SRP182008. Provenance auditing (Supplementary Table S3) showed that Shahan et al. (2022) Dataset 2A incorporates SRP171040 and SRP173393 and that 3/6, 5/6, 2/6, and 6/6 panel-A genes appear in local scPlantDB marker tables. Because the marker panel and labels share sources, this is not independent validation.

**Attribution completeness contrast and MLP IG interpretation boundary.** Native LightGBM TreeSHAP satisfied exact additive completeness (including bias) within 1.0e-11 across all 4 studies (tolerance 1e-5). Conversely, 64-step zero-baseline Integrated Gradients on MLP exhibited large completeness residuals on real scRNA-seq cells (Figure 6c). Dividing absolute residual `|sum_j IG_j(x) − (f_endo(x) − f_endo(0))|` by each cell's absolute unscaled logit shift `|f_endo(x) − f_endo(0)|` (non-zero for all 4,879 primary Endodermis cells), primary absolute residuals had median 1.97, P95 12.69, and max 27.7 logits, corresponding to relative residuals of median **14.1%**, P95 **75.8%**, and max **1938%** (768-cell representative pool: median 23.6%, P95 373.0%, max 11597%). These residuals substantially exceed the ~5% convergence heuristic in Sundararajan et al. (2017); MLP IG rankings are therefore reported only as qualitative reference, and **no quantitative per-gene attribution or biological conclusion is drawn from MLP IG values**.

| Model | LODO Macro-F1 (orig → abl (Δ)) | LODO Endo AP (orig → abl (Δ)) | B−A |c−0.90| (orig → abl (Δ)) | B Endo gap (orig → abl (Δ)) |
|---|---|---|---|---|
| LogReg | 0.753 → 0.744 (-0.0089) | 0.900 → 0.912 (+0.012) | -0.015 → -0.0046 (+0.011) | -0.022 → -0.014 (+0.0077) |
| LightGBM | 0.764 → 0.764 (+0.00093) | 0.940 → 0.946 (+0.0061) | -0.12 → -0.11 (+0.015) | -0.067 → -0.050 (+0.017) |
| MLP (seed 20261222) | 0.755 → 0.751 (-0.0039) | 0.909 → 0.904 (-0.0047) | -0.053 → -0.029 (+0.023) | -0.021 → -0.0082 (+0.013) |
| MLP ensemble | Not run | — | — | — |

**Joint 3,873-gene (B ∪ C ∪ D) candidate confounder ablation (Table 3, Figure 6d, Supplementary Table S5).** Deleting organelle (120), cytosolic 80S ribosomal (246), and bulk protoplasting-induced (3,533) candidate confounder genes jointly (483–599 of each fold's 2,000 HVGs replaced across the 33 partitions; `results/gate4/hvg.csv`) **did not consistently improve cross-study transfer**: four-study equal-mean LODO Macro-F1 decreased for LogReg (−0.0089) and MLP (−0.0039) and changed by +0.00093 for LightGBM. Although the Random − LODO Macro-F1 gap narrowed across all three models (−0.0089 to −0.012), that narrowing resulted from random-split Macro-F1 dropping in all 4 studies (−0.0080 to −0.021) rather than LODO gains. On MLP, B still outperformed A on target deviation after deletion (B − A = −0.029 vs. −0.053 originally, Δ = +0.023), while standalone B deviation shifted from 0.024 to 0.028 (+0.0037) and B signed Endodermis gap moved from −0.021 to −0.0082 (+0.013). Because only the 3,873-gene union was removed—and list D derives from Denyer et al. (2019) bulk protoplasting controls sharing study provenance with SRP173393 (exploratory K = 3 non-Denyer vs. N = 1 SRP173393 split in Figure 6d and Supplementary Table S5)—the effect cannot be attributed to any single gene category.

## 5. Discussion and Methodological Limitations

Four practical lessons emerge for plant single-cell annotation benchmarks. First, within-study random cross-validation systematically inflates Macro-F1 by +0.105 to +0.191 and reverses model rankings relative to unseen-study deployment; nearest-centroid classification matches or outperforms higher-capacity models on individual studies (SRP182008) and leads all models on unseen-study Endodermis F1 (0.90), while bidirectional Columella ↔ LRC confusion dominates overall error. Second, **selecting confidence thresholds on held-out training studies**—not temperature scaling—drives 90%-target coverage transfer (cutting mean `|c − 0.90|` from 4.6–15.6 pp under A to 1.9–3.5 pp under U and 2.4–3.4 pp under B), whereas held-out-study temperature scaling (B) improves probability calibration (NLL and ECE [Yu et al., 2022]); neither mechanism eliminates study-specific Endodermis coverage disparities (−8.8 to +6.5 pp under B). Third, blindly removing 3,873 organelle, ribosomal, and protoplasting-induced candidate confounder genes degrades random-split F1 without yielding reliable cross-study gains, and the effect cannot be attributed to any single gene category.

**Key limitations.** (1) **Effective sample size K = 4**: the study—not the 52,384 cells, 3 seeds, or 6 overlapping split pairs (each sharing 2 of 3 training studies)—is the unit of cross-study replication, precluding formal hypothesis p-values on study-level contrasts. (2) **Silver-standard non-independence**: all metrics reflect agreement with scPlantDB reannotations in root protoplast datasets (SRP235541 deduplication also retains higher-UMI records) rather than spatial or lineage-traced ground truth. Because the marker panel and labels share sources, this is not independent validation. (3) **Dissociation bias and sparse suberin support**: heavy secondary suberization resists protoplasting, leaving ≤ 3 suberin-positive (≥ 2 of 6 genes) Endodermis cells in 3 of 4 studies (Supplementary Figure S2). (4) **MLP IG non-convergence**: large 64-step zero-baseline IG residuals (14.1% median, 75.8% P95) limit MLP attribution to qualitative reference only.

## 6. Reproducibility and Data Governance

All public raw datasets remain subject to original authors' terms (SRP171040, SRP173393, SRP182008, SRP235541) and scPlantDB academic terms [He et al., 2024]; raw/processed expression matrices (`data/`), fitted weights, and cell-level prediction arrays (`artifacts/`) are excluded from this repository and are **not redistributed** (see `DATA.md` and `LICENSE`). From the published CSV summary tables under `results/`, this repository directly supports deterministic rebuilding of the technical report (`scripts/build_report.py`), CSV-backed figure regeneration (`scripts/make_figures.py --csv-only`, covering Figures 1, 2, 4, 6, S1, and S2), release integrity verification (`scripts/check_release.py`, `make verify`), and cross-platform synthetic unit tests (`pytest tests`). Full curve-based figure regeneration (Figures 3 and 5) and end-to-end retraining require obtaining the four scPlantDB datasets per `DATA.md` and running the local Python/R pipeline (`pyproject.toml`, `uv.lock`, `Dockerfile`).

## References

1. Ryu, K. H., Huang, L., Kang, H. M., & Schiefelbein, J. (2019). Single-cell RNA sequencing resolves molecular relationships among individual plant cells. Plant Physiology, 179(4), 1444–1456. DOI: 10.1104/pp.18.01482 (SRP171040 / GSE123013).
2. Denyer, T., Ma, X., Klesen, S., Scacchi, E., Nieselt, K., & Timmermans, M. C. P. (2019). Spatiotemporal developmental trajectories in the Arabidopsis root revealed using high-throughput single-cell RNA sequencing. Developmental Cell, 48(6), 840–852.e5. DOI: 10.1016/j.devcel.2019.02.022 (SRP173393 / GSE123818).
3. Zhang, T.-Q., Xu, Z.-G., Shang, G.-D., & Wang, J.-W. (2019). A single-cell RNA sequencing profiles the developmental landscape of Arabidopsis root. Molecular Plant, 12(5), 648–660. DOI: 10.1016/j.molp.2019.04.004 (SRP182008 / PRJNA517021).
4. Wendrich, J. R., Yang, B., Vandamme, N., Verstaen, K., Smet, W., Van de Velde, C., et al. (2020). Vascular transcription factors guide plant epidermal responses to limiting phosphate conditions. Science, 370(6518), eaay4970. DOI: 10.1126/science.aay4970 (SRP235541 / GSE141730).
5. Graeff, M., Rana, S., Wendrich, J. R., Dorier, J., Eekhout, T., Aliaga Fandino, A. C., et al. (2021). A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant, 14(12), 1985–1999. DOI: 10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded perturbation-only cohort).
6. He, Z., Luo, Y., Zhou, X., Zhu, T., Lan, Y., & Chen, D. (2024). scPlantDB: a comprehensive database for exploring cell types and markers of plant cell atlases. Nucleic Acids Research, 52(D1), D1629–D1638. DOI: 10.1093/nar/gkad706.
7. Lu, C., Immadi, M. S., Chan, Y. O., Dhakal, S., Xu, D., Libault, M., & Joshi, T. (2026). scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research, 88, 719–730. DOI: 10.1016/j.jare.2026.01.035.
8. Shahan, R., Hsu, C.-W., Nolan, T. M., Cole, B. J., Taylor, I. W., Greenstreet, L., et al. (2022). A single-cell Arabidopsis root atlas reveals developmental trajectories in wild-type and cell identity mutants. Developmental Cell, 57(4), 543–560.e9. DOI: 10.1016/j.devcel.2022.01.008.
9. Salih, K. J., Duncan, O., Li, L., Trosch, J., & Millar, A. H. (2020). The composition and turnover of the Arabidopsis thaliana 80S cytosolic ribosome. Biochemical Journal, 477(16), 3019–3032. DOI: 10.1042/BCJ20200385.
10. Serra, O., & Geldner, N. (2022). The making of suberin. New Phytologist, 235(3), 848–866. DOI: 10.1111/nph.18202.
11. Abdelaal, T., Michielsen, L., Cats, D., Hoogduin, D., Mei, H., Reinders, M. J. T., & Mahfouz, A. (2019). A comparison of automatic cell identification methods for single-cell RNA sequencing data. Genome Biology, 20(1), 194. DOI: 10.1186/s13059-019-1795-z.
12. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 1321–1330.
13. Yu, Y., Bates, S., Ma, Y., & Jordan, M. I. (2022). Robust calibration with multi-domain temperature scaling. Advances in Neural Information Processing Systems (NeurIPS), 35, arXiv:2206.02757.
14. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 3319–3328.
15. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56–67. DOI: 10.1038/s42256-019-0138-9.
16. Jones, E., Sagawa, S., Koh, P. W., Kumar, A., & Liang, P. (2021). Selective classification can magnify disparities across groups. International Conference on Learning Representations (ICLR 2021), arXiv:2010.14134.
17. Rabanser, S., & Papernot, N. (2025). What does it take to build a performant selective classifier? Advances in Neural Information Processing Systems (NeurIPS 2025), arXiv:2510.20242.
18. Khatri, R., & Bonn, S. (2022). Uncertainty estimation for single-cell label transfer. Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR, 179, 109–128.
19. Lopez-De-Castro, M., Garcia-Galindo, A., Gonzalez-Gomariz, J., & Armananzas, R. (2025). Conformal inference for reliable single cell RNA-seq annotation. Bioinformatics, 41(10), btaf521. DOI: 10.1093/bioinformatics/btaf521.
20. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), 289–300. DOI: 10.1111/j.2517-6161.1995.tb02031.x.

---

## Appendix and Supplementary Materials

### Supplementary Figure S1. LightGBM Four-Study LODO Confusion Matrices

![Supplementary Figure S1: LightGBM 4-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)

### Supplementary Figure S2. Suberin-Associated Endodermis Counts

![Supplementary Figure S2: Suberin-associated Endodermis counts across the four studies](../figures/figS2_suberin_subgroup.png)

### Supplementary Table S1. Per-Study and Equal-Mean Classification Metrics (`results/gate2/classification/study.csv`)

| Study / Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random AP | LODO AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SRP171040 | Centroid | 0.858 | 0.701 | +0.157 | 0.889 | 0.771 | 0.841 | 0.718 | NA | NA |
| SRP171040 | LogReg | 0.948 | 0.726 | +0.222 | 0.951 | 0.800 | 0.940 | 0.757 | 0.996 | 0.983 |
| SRP171040 | LightGBM | 0.974 | 0.734 | +0.240 | 0.973 | 0.812 | 0.969 | 0.784 | 0.999 | 0.983 |
| SRP171040 | MLP (seed 20261222) | 0.961 | 0.711 | +0.250 | 0.963 | 0.792 | 0.953 | 0.748 | 0.998 | 0.975 |
| SRP171040 | MLP (seed 20261223) | 0.963 | 0.704 | +0.259 | 0.964 | 0.788 | 0.956 | 0.747 | 0.997 | 0.968 |
| SRP171040 | MLP (seed 20261224) | 0.962 | 0.702 | +0.260 | 0.963 | 0.786 | 0.955 | 0.745 | 0.996 | 0.963 |
| SRP171040 | MLP ensemble | 0.965 | 0.710 | +0.254 | 0.965 | 0.792 | 0.958 | 0.752 | 0.998 | 0.975 |
| SRP173393 | Centroid | 0.742 | 0.657 | +0.085 | 0.793 | 0.729 | 0.706 | 0.602 | NA | NA |
| SRP173393 | LogReg | 0.886 | 0.690 | +0.196 | 0.889 | 0.733 | 0.893 | 0.692 | 0.944 | 0.850 |
| SRP173393 | LightGBM | 0.930 | 0.696 | +0.235 | 0.921 | 0.744 | 0.939 | 0.722 | 0.974 | 0.898 |
| SRP173393 | MLP (seed 20261222) | 0.914 | 0.710 | +0.204 | 0.914 | 0.756 | 0.916 | 0.713 | 0.964 | 0.881 |
| SRP173393 | MLP (seed 20261223) | 0.912 | 0.713 | +0.199 | 0.907 | 0.761 | 0.917 | 0.714 | 0.962 | 0.860 |
| SRP173393 | MLP (seed 20261224) | 0.914 | 0.724 | +0.190 | 0.916 | 0.770 | 0.915 | 0.722 | 0.962 | 0.867 |
| SRP173393 | MLP ensemble | 0.922 | 0.720 | +0.202 | 0.919 | 0.766 | 0.925 | 0.723 | 0.968 | 0.880 |
| SRP182008 | Centroid | 0.866 | 0.793 | +0.073 | 0.882 | 0.826 | 0.862 | 0.783 | NA | NA |
| SRP182008 | LogReg | 0.888 | 0.734 | +0.154 | 0.890 | 0.747 | 0.881 | 0.729 | 0.970 | 0.840 |
| SRP182008 | LightGBM | 0.943 | 0.768 | +0.176 | 0.940 | 0.767 | 0.938 | 0.762 | 0.990 | 0.934 |
| SRP182008 | MLP (seed 20261222) | 0.916 | 0.737 | +0.179 | 0.914 | 0.748 | 0.909 | 0.735 | 0.975 | 0.874 |
| SRP182008 | MLP (seed 20261223) | 0.915 | 0.724 | +0.191 | 0.914 | 0.732 | 0.908 | 0.722 | 0.974 | 0.855 |
| SRP182008 | MLP (seed 20261224) | 0.915 | 0.726 | +0.189 | 0.914 | 0.737 | 0.907 | 0.730 | 0.974 | 0.839 |
| SRP182008 | MLP ensemble | 0.922 | 0.733 | +0.188 | 0.920 | 0.742 | 0.916 | 0.735 | 0.978 | 0.875 |
| SRP235541 | Centroid | 0.867 | 0.762 | +0.105 | 0.856 | 0.758 | 0.873 | 0.788 | NA | NA |
| SRP235541 | LogReg | 0.958 | 0.861 | +0.097 | 0.957 | 0.844 | 0.955 | 0.855 | 0.991 | 0.926 |
| SRP235541 | LightGBM | 0.972 | 0.857 | +0.115 | 0.971 | 0.834 | 0.970 | 0.845 | 0.996 | 0.946 |
| SRP235541 | MLP (seed 20261222) | 0.968 | 0.860 | +0.108 | 0.966 | 0.841 | 0.966 | 0.853 | 0.995 | 0.905 |
| SRP235541 | MLP (seed 20261223) | 0.966 | 0.873 | +0.093 | 0.965 | 0.856 | 0.964 | 0.867 | 0.995 | 0.927 |
| SRP235541 | MLP (seed 20261224) | 0.967 | 0.882 | +0.085 | 0.965 | 0.868 | 0.965 | 0.877 | 0.994 | 0.930 |
| SRP235541 | MLP ensemble | 0.970 | 0.878 | +0.092 | 0.968 | 0.861 | 0.968 | 0.871 | 0.995 | 0.931 |
| equal_mean | Centroid | 0.833 | 0.728 | +0.105 | 0.855 | 0.771 | 0.820 | 0.723 | NA | NA |
| equal_mean | LogReg | 0.920 | 0.753 | +0.167 | 0.922 | 0.781 | 0.917 | 0.758 | 0.975 | 0.900 |
| equal_mean | LightGBM | 0.955 | 0.764 | +0.191 | 0.951 | 0.789 | 0.954 | 0.778 | 0.990 | 0.940 |
| equal_mean | MLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.939 | 0.784 | 0.936 | 0.762 | 0.983 | 0.909 |
| equal_mean | MLP (seed 20261223) | 0.939 | 0.754 | +0.186 | 0.937 | 0.784 | 0.936 | 0.763 | 0.982 | 0.903 |
| equal_mean | MLP (seed 20261224) | 0.939 | 0.759 | +0.181 | 0.939 | 0.790 | 0.936 | 0.768 | 0.982 | 0.900 |
| equal_mean | MLP ensemble | 0.944 | 0.760 | +0.184 | 0.943 | 0.791 | 0.942 | 0.770 | 0.985 | 0.916 |
| pooled | Centroid | 0.846 | 0.735 | +0.111 | 0.858 | 0.740 | 0.835 | 0.721 | NA | NA |
| pooled | LogReg | 0.934 | 0.759 | +0.174 | 0.934 | 0.764 | 0.927 | 0.762 | 0.988 | 0.908 |
| pooled | LightGBM | 0.964 | 0.772 | +0.192 | 0.962 | 0.769 | 0.960 | 0.781 | 0.995 | 0.929 |
| pooled | MLP (seed 20261222) | 0.950 | 0.756 | +0.193 | 0.949 | 0.761 | 0.944 | 0.762 | 0.992 | 0.899 |
| pooled | MLP (seed 20261223) | 0.950 | 0.756 | +0.194 | 0.949 | 0.762 | 0.945 | 0.763 | 0.992 | 0.901 |
| pooled | MLP (seed 20261224) | 0.950 | 0.758 | +0.192 | 0.949 | 0.765 | 0.944 | 0.767 | 0.991 | 0.901 |
| pooled | MLP ensemble | 0.954 | 0.762 | +0.192 | 0.952 | 0.767 | 0.949 | 0.770 | 0.993 | 0.909 |

### Supplementary Table S2. Four-Study Equal-Mean Calibration and 90%-Target Threshold Transfer (`results/gate3/summary.csv`)

| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage c | |c−0.90| (pp) | Sel. Risk | C_endo | Endo Gap (pp) | R_endo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogReg | U | 1.00 | 0.95 | 2.17 | 0.35 | 0.168 | 0.067 | 0.909 | 1.9 | 0.153 | 0.910 | +0.11 | 0.759 |
| LogReg | A | 3.02 | 0.81 | 0.84 | 0.31 | 0.122 | 0.066 | 0.856 | 4.6 | 0.134 | 0.849 | -0.70 | 0.733 |
| LogReg | B | 6.81 | 0.47 | 0.57 | 0.28 | 0.049 | 0.069 | 0.931 | 3.1 | 0.160 | 0.909 | -2.2 | 0.759 |
| LightGBM | U | 1.00 | 0.81 | 0.74 | 0.29 | 0.113 | 0.054 | 0.871 | 3.5 | 0.121 | 0.824 | -4.7 | 0.730 |
| LightGBM | A | 1.24 | 0.92 | 0.64 | 0.28 | 0.095 | 0.055 | 0.744 | 15.6 | 0.084 | 0.705 | -3.9 | 0.667 |
| LightGBM | B | 2.48 | 0.53 | 0.55 | 0.26 | 0.076 | 0.056 | 0.866 | 3.4 | 0.119 | 0.799 | -6.7 | 0.727 |
| MLP (seed 20261222) | U | 1.00 | 0.97 | 1.66 | 0.35 | 0.166 | 0.094 | 0.897 | 2.2 | 0.146 | 0.885 | -1.2 | 0.755 |
| MLP (seed 20261222) | A | 2.28 | 0.92 | 0.79 | 0.32 | 0.130 | 0.101 | 0.823 | 7.7 | 0.120 | 0.804 | -1.8 | 0.723 |
| MLP (seed 20261222) | B | 3.68 | 0.60 | 0.63 | 0.29 | 0.075 | 0.105 | 0.912 | 2.4 | 0.151 | 0.891 | -2.1 | 0.759 |
| MLP ensemble | U | 1.00 | 0.85 | 1.39 | 0.31 | 0.137 | 0.064 | 0.888 | 2.4 | 0.136 | 0.864 | -2.4 | 0.748 |
| MLP ensemble | A | 2.02 | 0.89 | 0.76 | 0.29 | 0.105 | 0.064 | 0.806 | 9.4 | 0.110 | 0.782 | -2.4 | 0.707 |
| MLP ensemble | B | 3.51 | 0.51 | 0.60 | 0.28 | 0.061 | 0.064 | 0.906 | 2.8 | 0.142 | 0.873 | -3.3 | 0.754 |

### Supplementary Table S3. Marker Provenance and Uncalibrated Confidence Strata (`provenance.csv`, `confidence.csv`)

| Study | Closed n | Shahan 2022 Dataset 2A | Local scPlantDB marker hits | LogReg High / Low (%) | LightGBM High / Low (%) | MLP High / Low (%) | MLP ens High / Low (%) |
|---|---:|---|---|---:|---:|---:|---:|
| SRP171040 | 20,631 | Yes (pp1) | 3/6 (AT1G16390, AT1G30750, AT5G57620) | 93.0 / 4.5 | 86.0 / 9.6 | 93.9 / 3.9 | 88.7 / 9.0 |
| SRP173393 | 7,750 | Yes (dc1, dc2) | 5/6 (AT1G16390, AT1G30750, AT3G54220, AT4G16270, AT5G57620) | 93.1 / 4.2 | 83.2 / 10.9 | 93.2 / 4.2 | 86.6 / 10.2 |
| SRP182008 | 11,877 | No | 2/6 (AT1G30750, AT5G57620) | 92.4 / 5.0 | 78.4 / 14.8 | 92.8 / 4.7 | 84.7 / 12.1 |
| SRP235541 | 12,126 | No | 6/6 (AT1G16390, AT1G30750, AT3G54220, AT4G16270, AT5G46600, AT5G57620) | 94.6 / 3.7 | 80.5 / 13.7 | 94.7 / 3.3 | 90.4 / 7.8 |

### Supplementary Table S4. Positive Top-50 Endodermis Marker Enrichment (`results/gate4/enrichment.csv`)

| Study | Model | Background M / N | Top-50 x / k | Overlapping Panel-A AGIs | Hypergeometric p | BH-FDR q (12 tests) | q ≤ 0.05 |
|---|---|---|---|---|---:|---:|---|
| SRP171040 | LogReg | 4/2000 | 1/50 | AT1G16390 | 0.096 | 0.13 | No |
| SRP171040 | LightGBM | 4/2000 | 2/50 | AT1G30750, AT5G57620 | 0.0036 | 0.0071 | Yes |
| SRP171040 | MLP (seed 20261222) | 4/2000 | 1/50 | AT1G16390 | 0.096 | 0.13 | No |
| SRP173393 | LogReg | 4/2000 | 2/50 | AT1G30750, AT4G16270 | 0.0036 | 0.0071 | Yes |
| SRP173393 | LightGBM | 4/2000 | 1/50 | AT1G30750 | 0.096 | 0.13 | No |
| SRP173393 | MLP (seed 20261222) | 4/2000 | 3/50 | AT1G16390, AT4G16270, AT5G57620 | 5.8e-05 | 0.00023 | Yes |
| SRP182008 | LogReg | 5/2000 | 1/50 | AT3G54220 | 0.12 | 0.13 | No |
| SRP182008 | LightGBM | 5/2000 | 1/50 | AT1G16390 | 0.12 | 0.13 | No |
| SRP182008 | MLP (seed 20261222) | 5/2000 | 0/50 | None | 1 | 1 | No |
| SRP235541 | LogReg | 4/2000 | 2/50 | AT1G16390, AT1G30750 | 0.0036 | 0.0071 | Yes |
| SRP235541 | LightGBM | 4/2000 | 3/50 | AT1G16390, AT1G30750, AT5G57620 | 5.8e-05 | 0.00023 | Yes |
| SRP235541 | MLP (seed 20261222) | 4/2000 | 3/50 | AT1G16390, AT4G16270, AT5G57620 | 5.8e-05 | 0.00023 | Yes |

### Supplementary Table S5. Exploratory Non-Denyer (K = 3), Denyer (N = 1), and Outside-Closed-Set (7,940 Cells) Ablation (`summary.csv`, `outside_summary.csv`)

| Model | Scope (K) | LODO Macro-F1 Δ | LODO Endo AP Δ | B−A |c−0.90| Δ | B Endo gap Δ | Outside 7,940 B c (orig → abl (Δ)) |
|---|---|---:|---:|---:|---:|---|
| LogReg | Primary (K=4) | -0.0089 | +0.012 | +0.011 | +0.0077 | 0.747 → 0.776 (+0.029) |
| LogReg | Non-Denyer (K=3) | -0.014 | +0.014 | +0.0098 | +0.0061 | 0.718 → 0.767 (+0.049) |
| LogReg | SRP173393 (N=1) | +0.0069 | +0.0082 | +0.013 | +0.013 | 0.833 → 0.801 (-0.031) |
| LightGBM | Primary (K=4) | +0.00093 | +0.0061 | +0.015 | +0.017 | 0.539 → 0.556 (+0.018) |
| LightGBM | Non-Denyer (K=3) | -0.0026 | +0.0080 | +0.011 | +0.0092 | 0.520 → 0.513 (-0.0064) |
| LightGBM | SRP173393 (N=1) | +0.012 | +0.000098 | +0.027 | +0.039 | 0.596 → 0.686 (+0.089) |
| MLP (seed 20261222) | Primary (K=4) | -0.0039 | -0.0047 | +0.023 | +0.013 | 0.713 → 0.761 (+0.048) |
| MLP (seed 20261222) | Non-Denyer (K=3) | -0.00040 | +0.0037 | +0.013 | +0.020 | 0.706 → 0.753 (+0.047) |
| MLP (seed 20261222) | SRP173393 (N=1) | -0.015 | -0.030 | +0.055 | -0.0077 | 0.734 → 0.786 (+0.052) |
| MLP ensemble | All scopes | Not run | — | — | — | — |
