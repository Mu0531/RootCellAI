# Cross-Study Calibration, Unseen-Tissue Rejection, and Nine-Study Validation in Arabidopsis thaliana Root Single-Cell Annotation

**Mu Liang**¹,*

¹ Independent Researcher, Beijing, China  
\* Correspondence: mu@stillmargin.com | ORCID: 0009-0009-6996-8611

---

## Abstract

Automated cell-type annotation in plant single-cell RNA sequencing is usually evaluated on random splits, masking cross-laboratory generalization error, threshold drift, unseen-tissue misacceptance, and label sensitivity. We conducted a two-stage benchmark restricted to Arabidopsis thaliana root droplet datasets harmonized in scPlantDB. First, across four diagnostic studies (52,384 six-tissue cells), five-fold pooled random splits overstated unseen-study leave-one-study-out Macro-F1 in every model (mean drops +0.105 to +0.191), driven largely by bidirectional Columella and lateral root cap confusion. At 90% target coverage, held-out-study cutoffs stabilized realized coverage, whereas temperature scaling improved calibration without removing Endodermis gaps. Across 24 leave-one-tissue rotations, calibrated ResidualMLP rejected only 30.7% of unseen root cells at matched 90% acceptance (26.1% deployed), and L2-kNN dual gates gained only +1.1 to +2.8 percentage points, far below the +10 percentage-point criterion. Count permutations, leaf controls, UMI thinning, and FACS-label retraining further exposed depth confounding and logit scale drift. Second, we tested exploratory LightGBM negative maximum raw logit against calibrated ResidualMLP across five held-out A. thaliana root studies (208,755 cells, 28 rotations) under a frozen protocol with a pre-unblinding timestamped amendment. Matched unseen-tissue rejection rose by +16.392 percentage points (5/5 studies), selective risk changed by −0.240 percentage points, and locked deployment coverage deviation was 4.640 percentage points. However, the Endodermis coverage gap widened by +2.017 percentage points, exceeding the 2.0 percentage-point limit. The primary hypothesis therefore remained unconfirmed, showing that stronger unseen-tissue separation via raw logits does not guarantee stable class-level coverage across laboratories.

**Keywords:** *Arabidopsis thaliana* root; single-cell RNA sequencing; cross-study generalization; calibration; out-of-distribution rejection; frozen evaluation protocol

---

## 1. Introduction

Transferring single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to simultaneous shifts in protoplast dissociation, developmental sampling, reporter backgrounds, sequencing depth, and reference annotation granularity [Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026]. Although supervised classifiers and plant-specific transformer architectures perform strongly under within-study cross-validation [Abdelaal et al., 2019; Lu et al., 2026], recent cross-domain benchmarking of plant scRNA-seq foundation models on stress prediction documented 20–30 AUROC drops across unseen experimental protocols [Fernandez Burda et al., 2026]. Reliable cross-study deployment in *Arabidopsis thaliana* root scRNA-seq therefore demands four properties beyond random-split accuracy: stable closed-set transfer across laboratories, transferable probability calibration and selective acceptance cutoffs [Guo et al., 2017; Yu et al., 2022; Jones et al., 2021; Rabanser & Papernot, 2025], reliable rejection of unmodeled root tissues [Hendrycks & Gimpel, 2017; Khatri & Bonn, 2022; Lopez-De-Castro et al., 2025; Corbetta et al., 2026, which constrains conformal sets with cell-type ontology graphs], and robustness to reference-label provenance and sequencing depth.

To test these properties systematically, we developed a two-stage benchmark restricted to *Arabidopsis thaliana* root droplet scRNA-seq. In Stage 1, four diagnostic studies characterize closed-set generalization, 90%-target threshold transfer, leave-one-tissue unseen-tissue rejection, synthetic count permutations, external leaf controls [Lopez-Anido et al., 2021], UMI thinning, multi-source label concordance [Du, 2026; Shahan et al., 2022] with independent FACS-reference retraining [Li et al., 2016; Gifford et al., 2008], gene ablations, and feature attributions. In Stage 2, we froze a nine-study evaluation protocol before fitting any outer-test model on five additional *A. thaliana* root studies to test whether exploratory LightGBM negative maximum raw logit [Ke et al., 2017; Hendrycks et al., 2022] outperforms calibrated ResidualMLP maximum softmax probability across unseen laboratories.

## 2. Cohorts and Screening

### 2.1 Four-Study Diagnostic Cohort

Four untreated wild-type and approved developmental-reporter *A. thaliana* root studies from scPlantDB [He et al., 2024] formed the diagnostic cohort (Table 1, Figure 1): Ryu et al. (2019) (SRP171040), Denyer et al. (2019) (SRP173393), Zhang et al. (2019) (SRP182008), and Wendrich et al. (2020) (SRP235541), totaling 9 physical wild-type/reporter libraries. A fifth screened root dataset (SRP330542 [Graeff et al., 2021]) contained only brassinosteroid receptor triple mutant (bri_TRIPLE) and transgenic rescue (bri_T-RESCUE) lines without untreated wild-type controls and was excluded before modeling. Deduplicating composite cell keys, removing mutant libraries (rhd6, gl2, shr-3), and applying conservative quality control (≥ 200 detected genes, > 0 UMI) on 32,241 shared AGI loci retained 60,324 cells.

![Figure 1: Diagnostic cohort filtering, tissue composition, and outer LODO split sizes](../figures/fig1_cohort_splits.png)

| Study | Source reference | Raw rows | Closed-set n | Outside n | Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |
|---|---|---:|---:|---:|---:|---:|---:|
| SRP171040 | Ryu et al. (2019) | 33,956 | 20,631 | 549 | 2,230 (10.8%) | 31,753 | 3 / 2,227 |
| SRP173393 | Denyer et al. (2019) | 13,252 | 7,750 | 3,514 | 452 (5.8%) | 44,634 | 0 / 452 |
| SRP182008 | Zhang et al. (2019) | 13,514 | 11,877 | 1,637 | 854 (7.2%) | 40,507 | 84 / 770 |
| SRP235541 | Wendrich et al. (2020) | 27,798 | 12,126 | 2,240 | 1,343 (11.1%) | 40,258 | 3 / 1,340 |
| **Total (4 studies)** | **9 admitted libraries** | **88,520** | **52,384** | **7,940** | **4,879 (9.3%)** | **—** | **90 / 4,789** |

Ontology harmonization separated those 60,324 cells into 52,384 closed-set cells spanning six universally represented root tissues (Columella, Cortex, Endodermis, Epidermis, lateral root cap [LRC], and Stele) and 7,940 outside-closed-set cells. Because 96.8% of outside cells represent cell-cycle phases, meristematic progenitors, unassigned clusters (raw scPlantDB label "Unknow"), or unresolved parent Root cap labels rather than distinct mature tissues, they cannot serve as a clean unseen-tissue benchmark. Descriptive counts for the 6-locus suberin-associated Endodermis panel [Serra & Geldner, 2022] (≥ 2 detected loci) were 3, 0, 84, and 3 across the four studies (Supplementary Figure S2); because only one study reached the 50-cell support floor, suberin subgroup modeling was not performed and no causal inference regarding protoplasting resistance is drawn.

### 2.2 Nine-Study Expansion Screening and Overlap Audit

Auditing all 14 *A. thaliana* root entries in scPlantDB's 30-entry catalog admitted five additional wild-type droplet studies alongside the four diagnostic studies and excluded five ineligible entries (SRP330542 BR receptor mutant/rescue, two single-nucleus/ATAC datasets SRP273996 and SRP285040, and two non-wild-type inducible or phloem-sorted reporter datasets SRP148288 and SRP332285). The five expansion studies are Jean-Baptiste et al. (2019) (SRP166333; 2 libraries, 10,668 six-class cells across 4 annotated classes lacking Columella and LRC), Shulse et al. (2019) (SRP169576; Drop-seq, 10 libraries, 22,747 cells, including 1% sucrose libraries A–C alongside no-sucrose libraries D–J tracked in stratification), Shahan et al. (2022) (SRP267870; 13 fresh wild-type atlas libraries, 115,344 cells), Gala et al. (2021) (SRP285817; 2 unbent 00 h control libraries, 5,575 cells), and Nolan et al. (2023) (SRP394711; 4 untreated control libraries, 54,421 cells). Perturbation, heat-shock, bulk, bent-root, mutant, and cross-study reused libraries were removed before modeling.

Explicit provenance checks excluded three Shahan libraries reusing diagnostic runs (pp1 from Ryu; dc1 and dc2 from Denyer) and one Nolan library reusing Shahan's sc_1. Across all 36 study pairs and all 780 admitted physical-library pairs (40 admitted libraries: 9 diagnostic and 31 expansion; 279 cross-cohort pairs)—as well as all 903 pre-filtering library pairs including the 3 excluded diagnostic mutant libraries (12 diagnostic and 31 expansion; 372 cross-cohort pairs)—automated accession and raw count-profile checks verified zero identifier or expression-profile overlap. The admitted nine-study cohort contains 261,139 six-class cells (208,755 in the five expansion studies) sharing 30,766 expressed AGI loci across all nine studies on the fixed 32,241-AGI axis (1,475 loci are absent in Drop-seq Shulse and had zero overlap with training HVGs in all Shulse fits).

## 3. Methods

### 3.1 Splits, Preprocessing, Classifiers, and Calibration

In the four-study closed-set benchmark, we compared 5-fold pooled stratified random splits (stratified jointly by study and cell type across all four studies) against leave-one-study-out (LODO) evaluation holding out one entire study at a time. Within each outer LODO training pool, inner calibration splits used either three in-domain random folds or three inner-LODO held-out-study folds (minimum Endodermis training support 3,903 random, 2,649 outer LODO, 1,637 in-domain inner, and 1,306 held-out-study inner). Inside every training partition independently, we selected 2,000 highly variable genes (HVGs) on raw UMI counts via Seurat v3 [Stuart et al., 2019] (`batch_key="study"` when multiple training studies were present), applied CP10K normalization and log1p transformation, and standardized each gene using training-set mean and standard deviation clipped to [−10, +10].

We evaluated five classifier configurations using identical learner hyperparameters across the four-study closed-set baseline, the four-study unseen-tissue experiments, and the nine-study validation: nearest-centroid classification (Centroid; Pearson correlation to class-mean profiles), L2-regularized multinomial logistic regression (LogReg; C = 1.0, L-BFGS solver, max_iter = 1,000, unweighted), LightGBM [Ke et al., 2017] (200 boosting rounds, learning rate 0.05, 31 leaves, min_child_samples = 20, column subsampling 0.8, no row subsampling, unweighted), a single-seed ResidualMLP ([256, 128] hidden widths with LayerNorm, SiLU, Dropout 0.2, bias-free linear skip 256 → 128, AdamW lr = 10⁻³, weight decay 10⁻⁴, batch size 512, 30 epochs, standard unweighted cross-entropy loss), and a three-seed ResidualMLP probability ensemble. A two-layer residual MLP variant (four-study LODO mean 0.758) was included as an architectural sensitivity control on the four-study cohort. Weight provenance and numerical implementation details are documented in Appendix A.1.

For probability calibration and selective acceptance at a 90% coverage target, we compared three calibration states on each outer fold: in-domain temperature scaling [Guo et al., 2017] (temperature T and 90% maximum softmax probability [MSP] [Hendrycks & Gimpel, 2017] cutoff τ fitted on in-domain inner out-of-fold logits), held-out-study temperature scaling [Yu et al., 2022] (T and τ fitted on inner-LODO logits), and uncalibrated scores with a held-out-study cutoff (T = 1, τ from inner-LODO logits).

### 3.2 Unseen-Tissue Rejection Benchmark and Operating Conventions

To test whether classifiers reject unmodeled root tissues under simultaneous laboratory and tissue shift, each study and each canonical tissue were held out jointly (24 leave-one-tissue × leave-one-study rotations in the four-study cohort, each calibrated with three inner-LODO folds). Every out-of-distribution (OOD) scorer was evaluated under two complementary conventions: matched 90% known-tissue acceptance (an oracle per-rotation cutoff holding held-out known-cell acceptance at exactly 90% to isolate ranking separation, selective risk, Endodermis acceptance, and Endodermis absolute coverage gap |acceptance − 90%|) and locked deployment (cutoffs fixed strictly on inner training studies without accessing the held-out study to measure realized known acceptance, mean absolute coverage deviation [MAD = mean |coverage − 90%|], and deployed unseen-tissue rejection).

Pre-specified primary dual gates combined held-out-study calibrated MSP with k-nearest-neighbor distance (k = 50 in L2-normalized 128-dimensional ResidualMLP embeddings [Sun et al., 2022] or raw 50-component PCA space) by splitting the 10% calibration abstention budget into 5% distance + 5% MSP (5+5) or 2% distance + 8% MSP (8+2), tested against a pre-specified +10.0 pp matched rejection improvement criterion. Secondary and exploratory scorers included penultimate Mahalanobis distance [Lee et al., 2018], class-conditional conformal prediction sets [Khatri & Bonn, 2022; Lopez-De-Castro et al., 2025], negative maximum raw logit (−max_c z_c [Hendrycks et al., 2022]), negative logsumexp energy [Liu et al., 2020], Shannon entropy, and two sequencing-depth baselines (detected AGI count and expression fraction).

### 3.3 Confounding Controls, Label Audits, Ablations, and Attributions

Positive controls tested three count-matrix permutations applied exclusively to held-out known-tissue cells within each fold's 2,000 training HVGs (bi-marginal count swaps preserving cell and gene totals, gene-wise column shuffling, and within-cell shuffling) plus 5,349 external *A. thaliana* leaf cells from GSE167135 / SRP307169 [Lopez-Anido et al., 2021] (1,938 mesophyll and 3,411 guard cells across one deep ATML1p library and three shallow TMMp libraries). To separate sequencing depth from organ shift, all 52,384 known-root cells were binomially thinned to 50%, 25%, and 10% UMI as well as absolute medians matching ATML1p mesophyll (2,628 UMI target; realized root median 2,403 UMI), TMMp mesophyll (450 UMI), and pooled TMMp depth (442 UMI), evaluated on both all cells and the paired subset retaining ≥ 200 detected genes.

To audit reference-label dependence, scPlantDB annotations were compared against CellBlaster [Du, 2026] (48,532 shared cells), Shahan et al. (2022) (11,002 cells across three reused libraries), and cluster-free FACS-sorted bulk projections from Li et al. (2016) (PRJNA323955; 39 sorted root RNA-seq libraries across 13 lines, excluding WOX5 and SCR) with nine KCl-control ATH1 microarrays from Gifford et al. (2008) (GSE7631: E4722 LRC, E1001 epidermis+cortex, WOL stele) used solely to screen LRC markers because GSE7631 lacks Columella and merges populations. Cells were assigned by 1,120-gene Pearson correlation on the same single-cell expression matrix, so FACS-retrained closed-set Macro-F1 reflects predictability of expression-derived labels rather than independent ground truth. Single-category deletions of organellar (120 loci), cytosolic 80S ribosomal (246 loci [Salih et al., 2020]), and protoplasting-induced genes (3,533 loci [Denyer et al., 2019]) were compared against 10 HVG-matched random deletions and three-seed MLP pairing. Endodermis attributions used standardized feature-coefficient products for LogReg, native TreeSHAP [Lundberg et al., 2020] for LightGBM, and converged Integrated Gradients [Sundararajan et al., 2017] for ResidualMLP, tested for 6-AGI marker enrichment [Shahan et al., 2022] with Benjamini–Hochberg FDR correction [Benjamini & Hochberg, 1995] (details in Appendix A.1).

### 3.4 Nine-Study Frozen Evaluation Protocol and Amendment 1

Before fitting any outer-test model on the five expansion studies, we froze the nine-study evaluation protocol locally (Appendix A.1). Each outer rotation trained on 8 studies (5 known tissues) and calibrated thresholds across 8 inner-LODO folds (each trained on 7 studies), yielding 28 primary rotations on the five expansion studies (23 rotations where Endodermis is a known class) plus 24 rotations on the four diagnostic studies. Confirming the primary hypothesis comparing LightGBM negative maximum raw logit against calibrated ResidualMLP MSP required passing four criteria simultaneously on the five expansion studies: (1) study-equal matched-90% unseen-tissue rejection gain ≥ +10.0 pp with at least 4 of 5 studies positive; (2) study-equal matched-90% selective risk change ≤ +1.0 pp; (3) tissue-equal matched-90% Endodermis absolute coverage gap change ≤ +2.0 pp across the 23 Endodermis-known rotations; and (4) locked 8-inner-fold deployment coverage MAD ≤ 5.0 pp.

Before any held-out evaluation folds were unblinded, a timestamped amendment added a fifth condition requiring LightGBM negative maximum raw logit to exceed LightGBM calibrated MSP by more than 3.0 pp on the expansion cohort (a threshold selected knowing the four-study difference of +6.7 pp; cryptographic verification details in Appendix A.1). Because the five expansion studies are existing public datasets, this evaluation is a frozen-protocol validation rather than a prospective clinical or wet-lab study. To reflect small-study uncertainty across the five expansion studies, we also report two-sided 95% t-intervals (df = 4) alongside point estimates.

## 4. Results

### 4.1 Random Splits Overstate Cross-Study Generalization and Root-Cap Labels Dominate Errors

Pooled random splits systematically overestimated cross-study classification accuracy across every model and study (Table 2, Figure 2, Supplementary Table S1). Across all 20 study-by-model comparisons, leave-one-study-out Macro-F1 fell by +0.073 to +0.254 per study (+0.260 across all individual MLP seeds), with four-study mean drops from +0.105 (Centroid) to +0.191 (LightGBM). More than two-thirds of LightGBM's random-split margin over Centroid vanished on unseen studies (+0.122 to +0.036).

![Figure 2: Random-split vs. unseen-study Macro-F1, paired drops, and per-class F1](../figures/fig2_rq1_generalization.png)

| Model (4-study baseline) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | In-dom. |c−90%| (pp) | Held-out |c−90%| (pp) | Uncal. |c−90%| (pp) | Endo gap Δ (pp) | Risk Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| ResidualMLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.3 | +3.0 |
| MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.9 | +3.2 |

Cross-study errors concentrated along the Columella and LRC boundary, whose dominant confusion direction reversed across laboratories (Figure 3a, Supplementary Figure S1). In Ryu, 78% of ResidualMLP-classified Columella cells (82% for LightGBM) were predicted as LRC, whereas in Denyer 65% of LRC cells (77% for LightGBM) were predicted as Columella; meanwhile, Centroid achieved the highest unseen-study Endodermis F1 (0.90 vs. 0.82–0.84; Figure 3b–c). Aggregating the published confusion matrices into a five-class schema that merges Columella and LRC into a single Root cap class eliminated more than half of the Random-to-LODO drop in every learner (LightGBM drop falling from +0.191 to +0.080 with LODO F1 rising to 0.887 and Root cap F1 0.952; ResidualMLP drop falling from +0.185 to +0.086), yet a +0.040 to +0.086 generalization gap persisted across the remaining four tissues.

![Figure 3: ResidualMLP LODO confusion matrices and Endodermis Average Precision and F1 metrics](../figures/fig3_confusion_pr.png)

### 4.2 Held-Out-Study Cutoffs Stabilize Coverage While Temperature Scaling Improves Calibration

Comparing in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs at 90% target coverage separated threshold transfer from probability calibration (Figures 4–5, Supplementary Table S2). Selecting the 90% cutoff on held-out training studies stabilized realized outer coverage regardless of temperature scaling, lowering ResidualMLP coverage deviation from 7.7 pp (in-domain) to 2.4 pp (held-out scaling) and 2.2 pp (uncalibrated held-out cutoff), with LightGBM showing an even sharper drop from 15.6 pp to 3.4 pp. Held-out-study temperature scaling instead improved probabilistic accuracy, cutting ResidualMLP negative log-likelihood from 1.66 (uncalibrated) and 0.79 (in-domain) to 0.63 and 15-bin ECE from 0.166 to 0.075 (Figure 4), while leaving study-specific Endodermis coverage gaps (−8.8 to +6.5 pp) unresolved and accepting most outside-closed-set cells (Figure 5, Supplementary Figure S3).

![Figure 4: ResidualMLP reliability diagrams and four-model NLL, ECE, and Brier scores](../figures/fig4_calibration_reliability.png)

![Figure 5: Selective risk-coverage operating points, coverage deviations, and Endodermis recall](../figures/fig5_rq2_selective_transfer.png)

### 4.3 Calibrated Neural Softmax and Dual Gates Under-Reject Unseen Root Tissues

Across 24 leave-one-tissue × leave-one-study rotations on the diagnostic cohort, calibrated ResidualMLP MSP rejected only 30.7% of held-out unseen root cells at matched 90% known acceptance and 26.1% under locked deployment (Table 3, Figure 6a–b). Pre-specified L2-kNN + MSP dual gates fell far short of the +10.0 pp criterion: ResidualMLP 5+5 and 8+2 gained only +1.1 pp and +2.8 pp (two-layer residual variant: +0.5 and +1.6 pp). Across the full 2×2 embedding-by-normalization grid (Figure 6c, Supplementary Table S3), no ResidualMLP dual gate exceeded +3.9 pp, PCA50 gates degraded under deployment drift (reducing LightGBM matched rejection by −3.9 and −9.3 pp for 5+5 and 8+2), and class-conditional conformal empty sets (α = 0.10) rejected at most 1.4% of unseen cells.

![Figure 6: Four-study leave-one-tissue OOD rejection benchmark, dual conventions, distance grid, and tissue breakdown](../figures/fig6_ood_rejection_benchmark.png)

| Model & OOD scorer (24 rotations) | Role | AUROC | Match (%) | Δ Own (pp) | Δ MLP (pp) | Dep. Cov (%) | MAD (pp) | Dep. Rej (%) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ResidualMLP MSP (held-out scaling) | Baseline | 0.729 | 30.7 | +0.0 | +0.0 | 91.5 | 2.4 | 26.1 | Reference |
| ResidualMLP L2-kNN + MSP (5+5) | Primary gate | 0.734 | 31.7 | +1.1 | +1.1 | 91.3 | 2.3 | 27.1 | Below +10 pp |
| ResidualMLP L2-kNN + MSP (8+2) | Primary gate | 0.740 | 33.5 | +2.8 | +2.8 | 91.1 | 2.3 | 29.6 | Below +10 pp |
| 2-layer residual variant MSP | Variant base | 0.750 | 31.2 | +0.0 | +0.6 | 90.8 | 2.6 | 27.0 | Reference |
| 2-layer residual L2-kNN + MSP (5+5) | Variant gate | 0.741 | 31.7 | +0.5 | +1.0 | 90.7 | 2.6 | 27.7 | Below +10 pp |
| 2-layer residual L2-kNN + MSP (8+2) | Variant gate | 0.743 | 32.8 | +1.6 | +2.1 | 90.3 | 2.6 | 30.2 | Below +10 pp |
| ResidualMLP Mahalanobis (128D) | Secondary* | 0.791 | 45.4 | +14.8 | +14.8 | 92.9 | 4.0 | 34.6 | Not promoted* |
| ResidualMLP conformal 1-max p | Secondary | 0.730 | 33.5 | +2.8 | +2.8 | 93.1 | 3.9 | 22.8 | — |
| LogReg MSP (held-out scaling) | Aux. base | 0.755 | 34.3 | +0.0 | +3.6 | 93.2 | 3.3 | 24.3 | Reference |
| LogReg PCA50 + MSP (5+5) | Aux. gate | 0.704 | 31.7 | −2.5 | +1.1 | 94.5 | 4.9 | 19.5 | Below +10 pp |
| LightGBM MSP (held-out scaling) | Aux. base | 0.798 | 47.5 | +0.0 | +16.8 | 87.4 | 4.1 | 51.0 | Reference |
| LightGBM PCA50 + MSP (5+5) | Aux. gate | 0.758 | 43.6 | −3.9 | +13.0 | 91.0 | 3.8 | 41.5 | Below +10 pp |
| LightGBM PCA50 + MSP (8+2) | Aux. gate | 0.738 | 38.2 | −9.3 | +7.6 | 92.8 | 4.0 | 31.4 | Below +10 pp |
| LightGBM −max(raw_logits) | Exploratory** | 0.790 | 54.2 | +6.7 | +23.5 | 89.7 | 3.0 | 55.2 | Tested at K=9** |
| LightGBM −logsumexp | Exploratory | 0.790 | 54.8 | +7.4 | +24.2 | 91.4 | 2.3 | 51.4 | — |
| LightGBM Shannon entropy | Exploratory | 0.812 | 54.0 | +6.5 | +23.3 | 86.9 | 4.9 | 59.6 | — |

Among secondary and exploratory scorers, deployment shrinkage and class-level coverage separated strong rankings from deployable gates. Secondary ResidualMLP Mahalanobis distance reached 45.4% matched rejection (+14.8 pp) but shrank to 34.6% under locked deployment (92.9% known coverage) and widened the matched Endodermis coverage gap by +2.3 pp (> 2.0 pp), preventing promotion. Exploratory LightGBM negative maximum raw logit reached 54.2% matched and 55.2% deployed rejection (+23.5 pp over ResidualMLP MSP, MAD 3.0 pp) and was locked for nine-study testing; LightGBM negative logsumexp performed comparably (54.8% matched, 51.4% deployed, MAD 2.3 pp). Across models, rejection was substantially higher on the four non-root-cap tissues than on Columella or LRC (63.8% vs. 34.8% for LightGBM negative maximum raw logit; Figure 6d).

### 4.4 Positive Controls, Sequencing-Depth Confounding, and Multi-Source Label Sensitivity

Synthetic count permutations and external leaf controls revealed two major pitfalls: bi-marginal permutation failure and within-study depth confounding (Table 4, Figure 7a–b, Supplementary Table S4). When raw integer swaps preserved cell and gene count totals, both LightGBM negative maximum raw logit (41.3% vs. 54.2% real unseen root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected fewer permuted cells than genuine unseen root tissues, rising sharply only when within-cell co-expression was destroyed. On GSE167135 leaf controls, LightGBM negative maximum raw logit rejected 89.1% of mesophyll and 93.7% of guard cells, but the trivial Detected AGIs baseline alone rejected 58.3% of guard cells under deployment—jumping from 2.9% in deep ATML1p (median 5,409 guard UMI) to 92.7%–96.4% across the three shallow TMMp libraries (473–510 UMI)—showing that organ and depth are confounded in GSE167135.

![Figure 7: Count permutations, leaf depth confounding, UMI thinning, and multi-source label concordance](../figures/fig7_controls_depth_labels.png)

| Model & scorer (Matched 90% / Deployed %) | Held-out Root | Bi-marg. Perm. | Gene Perm. | Cell Perm. | Leaf Mesophyll | Leaf Guard Cell |
|---|---:|---:|---:|---:|---:|---:|
| ResidualMLP MSP | 30.7 / 26.1 | 30.9 / 26.2 | 33.1 / 28.1 | 50.0 / 43.0 | 28.2 / 23.8 | 48.8 / 41.5 |
| ResidualMLP L2-kNN + MSP (8+2) | 33.5 / 29.6 | 33.0 / 29.6 | 35.2 / 31.7 | 57.7 / 52.5 | 28.5 / 25.6 | 55.7 / 49.7 |
| ResidualMLP Mahalanobis | 45.4 / 34.6 | 39.3 / 29.1 | 42.1 / 32.0 | 71.3 / 59.2 | 26.6 / 18.8 | 69.0 / 54.8 |
| LogReg MSP | 34.3 / 24.3 | 39.6 / 29.6 | 47.5 / 35.6 | 46.5 / 33.7 | 40.4 / 30.1 | 56.6 / 43.2 |
| LightGBM MSP | 47.5 / 51.0 | 36.1 / 40.7 | 52.7 / 57.8 | 68.6 / 71.5 | 57.4 / 57.4 | 82.3 / 83.7 |
| LightGBM −max(raw_logits) | 54.2 / 55.2 | 41.3 / 40.9 | 51.4 / 50.4 | 84.9 / 84.5 | 89.1 / 89.0 | 93.7 / 92.9 |
| Trivial: Detected AGIs | 11.0 / 11.9 | 10.0 / 11.4 | 4.1 / 5.8 | 10.0 / 11.4 | 20.4 / 16.8 | 58.4 / 58.3 |

Binomial UMI thinning of all 52,384 known-root cells directly quantified logit scale sensitivity while showing that cross-organ leaf rejection is not solely a depth artifact (Table 5, Figure 7c). Thinning to 10% UMI increased LightGBM negative maximum raw logit false rejection by +20.9 pp across all cells (+7.2 pp on paired cells retaining ≥ 200 genes), compared with +5.2 pp (+2.5 pp retained) for ResidualMLP MSP. Yet at TMMp mesophyll median depth (450 and 442 UMI), thinned root false rejection stayed at 19.5%–19.6%, well below LightGBM's 92.3% deployed rejection on same-depth TMMp leaf mesophyll (n = 155 cells across the three shallow libraries).

| Binomial UMI thinning level (52,384 root cells) | <200 AGI fail | ResidualMLP All (Δ pp) | ResidualMLP QC≥200 (base → thin, Δ) | LGBM max-logit All (Δ pp) | LGBM max-logit QC≥200 (base → thin, Δ) |
|---|---:|---:|---:|---:|---:|
| 100% UMI (unthinned) | 0.0% | 8.5% (+0.0) | 8.5% (+0.0) | 10.3% (+0.0) | 10.3% (+0.0) |
| 50% binomial UMI | 0.3% | 9.2% (+0.7) | 8.5% → 9.2% (+0.7) | 13.0% (+2.7) | 10.3% → 13.0% (+2.7) |
| 25% binomial UMI | 14.5% | 10.7% (+2.2) | 8.0% → 9.6% (+1.6) | 18.6% (+8.3) | 9.4% → 15.1% (+5.7) |
| 10% binomial UMI | 42.7% | 13.7% (+5.2) | 6.8% → 9.3% (+2.5) | 31.2% (+20.9) | 8.5% → 15.7% (+7.2) |
| ATML1p (2,628 target; 2,403 med.) | 0.0% | 8.9% (+0.4) | 8.5% → 8.9% (+0.4) | 10.9% (+0.6) | 10.3% → 10.9% (+0.6) |
| TMMp target (450 UMI) | 0.2% | 11.8% (+3.3) | 8.6% → 11.8% (+3.3) | 19.5% (+9.2) | 10.3% → 19.5% (+9.2) |
| Pooled TMMp median (442 UMI) | 0.2% | 11.8% (+3.3) | 8.6% → 11.8% (+3.3) | 19.6% (+9.3) | 10.3% → 19.7% (+9.4) |

Auditing external annotation sources showed that reference labels strongly shape both accuracy and deployment stability (Table 6, Figure 7d). CellBlaster [Du, 2026] agreed on 100.0% (κ = 1.000) of 48,532 shared cells, confirming shared upstream provenance with scPlantDB, whereas Shahan et al. (2022) agreed on 87.7% (κ = 0.845) of 11,002 cells across three reused libraries and cluster-free FACS projections agreed on only 60.4% (κ = 0.524; chiefly reassigning 58.0% of scPlantDB Columella to LRC). Retraining both model families on FACS labels yielded higher closed-set Macro-F1 (0.854 ResidualMLP, 0.879 LightGBM) on those expression-projected targets, kept ResidualMLP dual gates below +10 pp (+1.9 and +3.7 pp), and reduced LightGBM negative maximum raw logit's matched rejection gain from +23.5 pp to +13.6 pp while pushing deployment coverage MAD above 5.0 pp for both LightGBM (7.9 pp) and ResidualMLP 8+2 (5.3 pp).

| Label source & weights | Shared n | Agreement | Cohen's κ | MLP F1 | LGBM F1 | Matched-90% OOD gain vs. MLP MSP | Deployed MAD |
|---|---:|---:|---:|---:|---:|---|---|
| scPlantDB (CPU baseline) | 52,384 | 100.0% | 1.000 | 0.763 | 0.763 | MLP 8+2: +2.8 pp; LGBM: +23.5 pp | 2.4 / 3.0 pp |
| CellBlaster (shared origin) | 48,532 | 100.0% | 1.000 | 0.769 | 0.768 | Identical on shared cells | Non-independent |
| Shahan 2022 (3 reused libs) | 11,002 | 87.7% | 0.845 | 0.755 | 0.768 | Fixed-weight subset check | High-UMI subset |
| FACS (fixed scPlantDB weights) | 52,384 | 60.4% | 0.524 | 0.554 | 0.554 | MLP 8+2: +1.8 pp; LGBM: +16.1 pp | 2.8 / 5.5 pp |
| **FACS (retrained models)** | **52,384** | **60.4%** | **0.524** | **0.854** | **0.879** | **MLP 5+5/8+2: +1.9/+3.7; LGBM: +13.6 pp** | **5.3 / 7.9 pp (>5)** |

Controlled single-panel gene ablations and converged attributions further narrowed earlier v1 interpretations (Supplementary Figure S4, Supplementary Tables S5, S6, and S10). Organellar genes never entered the 2,000 training HVGs (0 in 33/33 splits) and ribosomal genes entered 0–27 HVGs, whereas protoplasting-induced genes entered 460–597 HVGs. Deleting protoplasting-induced genes outperformed all 10 HVG-matched random deletions across LogReg (+1.2 pp), the two-layer residual variant (+1.5 pp), and LightGBM (+0.9 pp), yet relative to full features only LightGBM gained (+0.4 pp) while LogReg (−0.9 pp) and three-seed MLP (−0.3 pp) declined, showing that removing protoplasting genes does not consistently improve cross-study transfer. Resolving MLP Integrated Gradients numerical residuals (Appendix A.1) updated 6-AGI Endodermis marker enrichment from 6/12 to 7/12 significant BH-FDR tests without altering non-causal interpretation.

### 4.5 Nine-Study Frozen-Protocol Validation and Amendment 1

Across the five held-out expansion studies (208,755 six-class cells, 28 primary rotations; Table 7, Figure 8, Supplementary Table S7), the pre-specified primary hypothesis comparing LightGBM negative maximum raw logit against calibrated ResidualMLP MSP was **unconfirmed**: three of four v1.0 thresholds passed, while the Endodermis absolute coverage gap exceeded the 2.0 pp upper bound. Matched unseen-tissue rejection rose by **+16.392 pp** (76.2% vs. 59.8%; 95% t-CI [+9.9, +22.8]; positive in all 5/5 studies, +8.6 to +23.1 pp), selective risk changed by **−0.240 pp** (95% t-CI [-0.7, +0.2]), and locked 8-inner-fold deployment MAD was **4.640 pp** (95% t-CI [1.9, 7.4]; deployed rejection 70.9% vs. 43.5%). However, across the 23 Endodermis-known rotations, the Endodermis absolute coverage gap increased by **+2.017 pp** (tissue-equal primary; study-equal +2.062 pp, 95% t-CI [-0.6, +4.7]), exceeding the 2.0 pp limit. Post-hoc inspection showed that this excess did not stem from over-rejecting Endodermis cells: LightGBM accepted > 90% of Endodermis cells in 22/23 rotations (mean 95.5%, vs. 20/23 and 92.9% for ResidualMLP), widening the two-sided distance from 90%.

![Figure 8: Nine-study per-study gains, two-order decomposition, and nine-study closed-set LODO Macro-F1](../figures/fig8_k9_validation.png)

| Confirmatory criterion (5 expansion studies, 28 rotations) | Threshold | Observed | 95% t-CI (df = 4) | Status |
|---|---:|---:|---:|---|
| Matched-90% unseen-tissue rejection gain | ≥ +10.0 pp (≥ 4/5 pos.) | +16.392 pp (5/5) | [+9.9, +22.8] | Pass |
| Matched-90% known selective risk change | ≤ +1.0 pp | −0.240 pp | [-0.7, +0.2] | Pass |
| Matched-90% Endodermis abs. coverage gap Δ (23 rot.) | ≤ +2.0 pp | +2.017 pp | [-0.6, +4.7]* | **Fail (> 2.0)** |
| Locked 8-inner-fold deployment coverage MAD | ≤ 5.0 pp | 4.640 pp | [1.9, 7.4] | Pass |
| Amendment 1: LGBM max-logit − LGBM MSP | > +3.0 pp | +4.875 pp (5/5) | [+1.1, +8.6] | Pass** |
| **Overall confirmatory verdict** | **All simultaneously** | **3/4 v1.0 (+ Amend. 1)** | — | **Unconfirmed** |

*Notes on Table 7:* \* Study-level 95% t-CI around the study-equal Endodermis gap change (+2.062 pp; primary gate uses tissue-equal weighting across 23 Endodermis-known rotations). \*\* Amendment 1 met its +3.0 pp margin alone while the overall verdict remains unconfirmed.

The pre-unblinding Amendment 1 check measured **+4.875 pp** (positive in 5/5 studies, +0.4 to +8.7 pp; 95% t-CI [+1.1, +8.6]), satisfying its +3.0 pp condition alone without altering the unconfirmed verdict. Descriptively decomposing the +16.4 pp total contrast across both factor orderings (Figure 8b) yielded +11.5 pp (model) plus +4.9 pp (score) when switching model first, versus +1.3 pp (score, using ResidualMLP negative maximum raw logit from Supplementary Table S8) plus +15.1 pp (model) when switching score first. Post-hoc inspection of Supplementary Table S8 reveals two critical qualifications: LightGBM calibrated MSP alone passed all four v1.0 thresholds (+11.5 pp gain, −0.8 pp risk, +0.35 pp tissue-equal Endodermis gap, 4.0 pp MAD)—meaning the max-logit score shift is what pushed the Endodermis gap past 2.0 pp—while ResidualMLP penultimate Mahalanobis distance reached 75.9% matched rejection (nearly matching LightGBM's 76.2%, though still lower under locked deployment at 61.2% vs. 70.9%). Consequently, the conclusion that model-family choice drives most of the gain applies specifically between MSP and negative maximum raw logit, not across all neural distance scorers.

Sensitivity analyses highlighted how close the Endodermis and MAD boundaries sit to sampling variation (Supplementary Table S7). Grouping the two shared-laboratory studies (Shahan and Nolan) into one laboratory cluster (K_cluster = 4) passed all four v1.0 thresholds simultaneously (+15.470 pp gain, −0.242 pp risk, +1.702 pp Endodermis gap, 4.490 pp MAD) as well as the Amendment 1 score-shift margin (+4.294 pp), showing that the unconfirmed primary verdict is sensitive to equal-study versus laboratory-cluster weighting. Restricting to 10x studies (excluding Drop-seq Shulse) lowered the Endodermis gap to +1.673 pp (pass) but pushed deployment MAD to 5.265 pp (> 5.0 pp, fail). Within-study stratifications—which report rejection rates rather than the four-gate composite—showed consistent LightGBM gains across Shulse sucrose strata (1% sucrose 67.8%/70.5% vs. no-sucrose 70.4%/72.0%) and author COPILOT subsets (Shahan 74.2%/65.5%; Nolan 73.7%/57.2%).

Evaluating the four original diagnostic studies inside the nine-study runs (24 paired rotations, training on 8 rather than 3 studies; Supplementary Table S8) separated training-cohort expansion from test-cohort differences. On the exact same four diagnostic studies, expanding training studies raised matched unseen-tissue rejection for ResidualMLP MSP (30.7% → 36.0%), ResidualMLP 8+2 (33.5% → 45.9%, boosting its gain over MSP from +2.8 pp to +9.9 pp), ResidualMLP Mahalanobis (45.4% → 52.8%), and LightGBM negative maximum raw logit (54.2% → 62.8%). Thus, adding five training studies substantially improved unseen-tissue separation across every learner, while the further jump to 59.8%–76.2% on the expansion cohort reflects higher-depth atlas composition in the five newer studies. Closed-set LODO Macro-F1 across all nine studies rose correspondingly, with LightGBM leading or tying ResidualMLP in 8/9 studies (0.763–0.894 on the diagnostic cohort and 0.884–0.938 on the four six-class expansion studies; Figure 8c, Supplementary Table S9).

## 5. Discussion and Limitations

Across both stages of this *Arabidopsis thaliana* root benchmark, broader training diversity substantially narrowed closed-set domain shift—lifting LightGBM LODO Macro-F1 on the four diagnostic studies from 0.764 mean (three training studies) to 0.763–0.894 (eight training studies) and reaching 0.884–0.938 on six-class expansion studies—yet reliable open-set deployment remained unsolved. Under the frozen nine-study protocol, LightGBM negative maximum raw logit delivered a consistent +16.4 pp unseen-tissue rejection gain with lower selective risk (−0.2 pp) and acceptable overall coverage deviation (4.640 pp), but breached the 2.0 pp Endodermis coverage-gap bound (+2.017 pp) by accepting 95.5% of Endodermis cells on average. Combined with its +20.9 pp false-rejection drift at 10% UMI thinning and deployment MAD breaches under 10x-only restriction (5.265 pp) and FACS retraining (7.9 pp), raw unnormalized logit cutoffs do not guarantee uniform class-level coverage across heterogeneous protocols.

Five limitations bound these conclusions. First, all findings apply specifically to *A. thaliana* root droplet scRNA-seq across six major tissues from public datasets and should not be extrapolated to other organs, nuclei assays, or species. Second, both LightGBM negative maximum raw logit (41.3% vs. 54.2%) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected fewer bi-marginal count permutations than real unseen root tissues, showing that tissue separation does not guarantee rejection of structure-disrupted count profiles preserving marginal totals. Third, with only five expansion studies, 95% t-intervals for both Endodermis gap change ([−0.6, +4.7] pp) and deployment MAD ([1.9, 7.4] pp) straddle their pre-specified bounds, matching the fact that laboratory-cluster weighting passes all criteria while equal-study weighting fails by 0.017 pp. Fourth, label harmonization remains a major confounder: merging Columella and LRC into Root cap halved closed-set cross-study F1 drops, and independent FACS projections disagreed on 39.6% of cells; full five-class retraining and head-to-head comparison against dedicated scRNA-seq annotation tools (such as SingleR, CellTypist, or scPlantAnnotate) remain important next steps. Fifth, while LightGBM and convex logistic regression are deterministic given fixed inputs, ResidualMLP used a single fixed initialization seed in the nine-study run (three-seed four-study LODO SD was 0.26 pp), and all nine-study fits ran on one target workstation; cross-host numerical sensitivity diagnostics are recorded in Appendix A.1.

## 6. Declarations

**Data availability.** All underlying *A. thaliana* scRNA-seq and sorted-lineage datasets are publicly available from NCBI SRA/GEO (diagnostic studies: SRP171040 / GSE123013, SRP173393 / GSE123818, SRP182008 / PRJNA517021, SRP235541 / GSE141730; expansion studies: SRP166333 / GSE121619, SRP169576 / GSE122687, SRP267870 / GSE152766, SRP285817 / GSE158761, SRP394711 / GSE212230; leaf control: SRP307169 / GSE167135; FACS bulk references: PRJNA323955 and GSE7631), with harmonized H5AD matrices distributed via scPlantDB (https://biobigdata.nju.edu.cn/scplantdb) [He et al., 2024] and CellBlaster metadata via Zenodo (https://doi.org/10.5281/zenodo.19347241) [Du, 2026]. No raw count matrices, model weights, or cell-level third-party annotations are redistributed.

**Code availability and prior archive.** Analysis code, aggregate summary tables, deterministic figure and report build scripts, verification tests, the locally SHA-256-frozen nine-study protocol (which does not carry an independent third-party timestamp), and the pre-unblinding RFC 3161-timestamped Amendment 1 archive (whose manifest also locks the v1.0 protocol digest) are publicly available under the MIT License at https://github.com/Mu0531/RootCellAI (release tag `v2.0.0`; prior `original-release` tag preserved). The prior version 1 preprint (*Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation*) is archived on Research Square (https://doi.org/10.21203/rs.3.rs-12240588/v1) and Zenodo (https://doi.org/10.5281/zenodo.25632035); the `v2.0.0` archival snapshot is submitted concurrently to Zenodo.

**Funding.** This research received no external funding.

**Competing interests.** The author declares no competing interests.

## References

1. Ryu, K. H., Huang, L., Kang, H. M., & Schiefelbein, J. (2019). Single-cell RNA sequencing resolves molecular relationships among individual plant cells. Plant Physiology, 179(4), 1444–1456. DOI: 10.1104/pp.18.01482 (SRP171040 / GSE123013).
2. Denyer, T., Ma, X., Klesen, S., Scacchi, E., Nieselt, K., & Timmermans, M. C. P. (2019). Spatiotemporal developmental trajectories in the Arabidopsis root revealed using high-throughput single-cell RNA sequencing. Developmental Cell, 48(6), 840–852.e5. DOI: 10.1016/j.devcel.2019.02.022 (SRP173393 / GSE123818).
3. Zhang, T.-Q., Xu, Z.-G., Shang, G.-D., & Wang, J.-W. (2019). A single-cell RNA sequencing profiles the developmental landscape of Arabidopsis root. Molecular Plant, 12(5), 648–660. DOI: 10.1016/j.molp.2019.04.004 (SRP182008 / PRJNA517021).
4. Wendrich, J. R., Yang, B., Vandamme, N., Verstaen, K., Smet, W., Van de Velde, C., et al. (2020). Vascular transcription factors guide plant epidermal responses to limiting phosphate conditions. Science, 370(6518), eaay4970. DOI: 10.1126/science.aay4970 (SRP235541 / GSE141730).
5. Graeff, M., Rana, S., Wendrich, J. R., Dorier, J., Eekhout, T., Aliaga Fandino, A. C., et al. (2021). A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant, 14(12), 1985–1999. DOI: 10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded mutant/rescue cohort).
6. He, Z., Luo, Y., Zhou, X., Zhu, T., Lan, Y., & Chen, D. (2024). scPlantDB: a comprehensive database for exploring cell types and markers of plant cell atlases. Nucleic Acids Research, 52(D1), D1629–D1638. DOI: 10.1093/nar/gkad706.
7. Fernandez Burda, M., Bonazzola, R., Stegmayer, G., Ferrante, E., & Milone, D. H. (2026). On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental Shift. ICLR 2026 Workshop on Learning Meaningful Representations of Life (LMRL). URL: https://iclr.cc/virtual/2026/10017745.
8. Lu, C., Immadi, M. S., Chan, Y. O., Dhakal, S., Xu, D., Libault, M., & Joshi, T. (2026). scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research, 88, 719–730. DOI: 10.1016/j.jare.2026.01.035.
9. Eekhout, T., De Veirman, L., De Block, J., Persyn, F., Goossens, V., Audenaert, D., Van Isterdael, G., De Rybel, B., & Grones, C. (2026). Benchmarking plant single cell RNA-sequencing sample processing strategies. The EMBO Journal, 45(12), 4337–4359. DOI: 10.1038/s44318-026-00800-5.
10. Corbetta, D., Finos, L., Geistlinger, L., & Risso, D. (2026). Conformal inference for cell-type annotation with graph-structured constraints. Journal of the Royal Statistical Society Series C: Applied Statistics, qlag037. DOI: 10.1093/jrsssc/qlag037 (scConform; arXiv:2410.23786).
11. Lopez-De-Castro, M., Garcia-Galindo, A., Gonzalez-Gomariz, J., & Armananzas, R. (2025). Conformal inference for reliable single cell RNA-seq annotation. Bioinformatics, 41(10), btaf521. DOI: 10.1093/bioinformatics/btaf521.
12. Khatri, R., & Bonn, S. (2022). Uncertainty estimation for single-cell label transfer. Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR, 179, 109–128.
13. Abdelaal, T., Michielsen, L., Cats, D., Hoogduin, D., Mei, H., Reinders, M. J. T., & Mahfouz, A. (2019). A comparison of automatic cell identification methods for single-cell RNA sequencing data. Genome Biology, 20(1), 194. DOI: 10.1186/s13059-019-1795-z.
14. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 1321–1330.
15. Yu, Y., Bates, S., Ma, Y., & Jordan, M. I. (2022). Robust calibration with multi-domain temperature scaling. Advances in Neural Information Processing Systems (NeurIPS), 35, arXiv:2206.02757.
16. Jones, E., Sagawa, S., Koh, P. W., Kumar, A., & Liang, P. (2021). Selective classification can magnify disparities across groups. International Conference on Learning Representations (ICLR 2021), arXiv:2010.14134.
17. Rabanser, S., & Papernot, N. (2025). What does it take to build a performant selective classifier? Advances in Neural Information Processing Systems (NeurIPS 2025), arXiv:2510.20242.
18. Lopez-Anido, C. B., Vaten, A., Smoot, N. K., Sharma, N., Guo, V., Gong, Y., et al. (2021). Single-cell resolution of lineage trajectories in the Arabidopsis stomatal lineage and developing leaf. Developmental Cell, 56(7), 1043–1055.e4. DOI: 10.1016/j.devcel.2021.03.014 (GSE167135 / SRP307169).
19. Li, S., Yamada, M., Han, X., Ohler, U., & Benfey, P. N. (2016). High-resolution expression map of the Arabidopsis root reveals alternative splicing and lincRNA regulation. Developmental Cell, 39(4), 508–522. DOI: 10.1016/j.devcel.2016.10.012 (PRJNA323955).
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
31. Stuart, T., Butler, A., Hoffman, P., Hafemeister, C., Papalexi, E., Mauck, W. M. III, et al. (2019). Comprehensive integration of single-cell data. Cell, 177(7), 1888–1902.e21. DOI: 10.1016/j.cell.2019.05.031.
32. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems (NeurIPS), 30, 3146–3154.
33. Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. International Conference on Learning Representations (ICLR 2017), arXiv:1610.02136.
34. Hendrycks, D., Basart, S., Mazeika, M., Zou, A., Kwon, J., Mostajabi, M., Steinhardt, J., & Song, D. (2022). Scaling out-of-distribution detection for real-world settings. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR, 162, 8759–8773.
35. Liu, W., Wang, X., Owens, J. D., & Li, Y. (2020). Energy-based out-of-distribution detection. Advances in Neural Information Processing Systems (NeurIPS), 33, 21464–21475.
36. Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. Advances in Neural Information Processing Systems (NeurIPS), 31, 7167–7177.
37. Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR, 162, 20827–20840.
38. Du, L. (2026). CellBlaster_DataBase. Zenodo. DOI: 10.5281/zenodo.19347241.

---

## Appendix A. Supplementary Technical Notes, Figures, and Tables

### A.1 Technical, Provenance, and Verification Notes

- **Weight provenance and HVG tie-boundary audit (K = 4):** Closed-set Tables 2 and S1–S2 retain the original K = 4 deterministic GPU baseline weights (3-seed ResidualMLP LODO F1 SD 0.26 pp). All K = 4 leave-one-tissue OOD, permutation, leaf, UMI-thinning, FACS-retraining, and converged attribution experiments use deterministic CPU-retrained ResidualMLP weights (outer-LODO Macro-F1: 0.7086, 0.7151, 0.7405, 0.8869; mean 0.7628, within 1.0 pp of the 3-seed GPU reference in 4/4 studies). Auditing cohort sum-of-squares against Scanpy Welford variance accumulation across 100 closed-set and leave-tissue training splits verified 2,000/2,000 identical HVGs in 96/100 splits and a single tie-boundary swap (1,999/2,000 shared HVGs, 100% identical standardization on shared genes) in 4/100 splits.
- **Frozen K = 9 protocol, Amendment 1 cryptographic timestamps, and execution environment:** The v1.0 protocol (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 `089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`; 15-file archive `RootCellAI_v2_PREREG_v1.0_EN.zip`, SHA-256 `9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`) was frozen locally prior to outer-fold evaluation without a third-party timestamp. At fold 113 of 277 (216 inner + 52 outer + 9 closed splits × 3 models = 831 fits), prior to unblinding any expansion-cohort outer evaluation, Amendment 1 received a DigiCert RFC 3161 timestamp (`2026-12-30 20:28:55 UTC+8` / `12:28:55 UTC`; archive `preregistration/amendment1/amendment1_bundle.zip`, SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`), locking `AMENDMENT_1_2026-12-30.md`, `amendment1_check.py`, the v1.0 protocol files, and run `identity.json` (which records the SHA-256 of `sparse64.cu`). All 831 fits ran in a single deterministic process on an AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU workstation (CPU LightGBM with 48-column histogram panels concurrently with GPU ResidualMLP and blocked float64 L-BFGS-B LogReg via `sparse64.cu`) after passing a 53/53 forward-versus-reversed blind bitwise parity check on SRP171040 ↔ SRP173393.
- **Cross-host numerical diagnostics (CPU vs. RTX 5060 GPU):** On the blind AB inner fold (202,079 train, 28,381 query cells), L-BFGS LogReg optimized the same C = 1.0 objective to gtol < 10⁻⁴ (9.61 × 10⁻⁵ vs. 9.82 × 10⁻⁵; 99.32% class agreement, max-logit Spearman 0.9998), with stopping-point differences shifting raw logits up to 7.28 (median uncalibrated MSP diff 1.32 × 10⁻⁶, P95 3.50 pp, max 25.95 pp). For secondary ResidualMLP Mahalanobis (pooled within-class covariance with n − 5 denominator and symmetric pseudoinverse rcond = 10⁻¹²), inverting the near-singular covariance matrix amplified floating-point differences (precision matrix max diff 314.78, query distance Spearman 0.9416, median relative diff 11.28%).
- **Integrated Gradients numerical convergence and ablation counts:** Along zero-baseline paths across 4,879 Endodermis cells, α ≤ 0.01 carried 71.5% of Endodermis-logit variation near the first LayerNorm, causing 64-step uniform float32 midpoint residuals to reach P95 = 0.6722 (3,814/4,879 ≥ 5%). Applying α = t⁴ (dα = 4t³ dt) with 256-point composite Gauss–Legendre float64 quadrature lowered ResidualMLP zero-baseline P95 to 2.17 × 10⁻¹⁵ (0/4,879 ≥ 5%; native float32 endpoints 3.81 × 10⁻⁷). Switching to 50 stratified real training references per fold (243,950 paths per MLP; 487,900 across ResidualMLP and the two-layer variant) lowered α ≤ 0.01 variation to 0.39% (baseline effect) with path P95 9.52 × 10⁻¹⁶, Spearman ρ = 0.915 (absolute) and 0.601 (signed), and 40/50 Top-50 overlap. Controlled ablations comprised 756 single-category fits, 120 HVG-matched random control fits, and 16 three-seed MLP fits; FACS retraining comprised 200 fits (4 closed + 96 leave-tissue per model).

### A.2 Supplementary Figures

![Supplementary Figure S1: LightGBM four-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)

![Supplementary Figure S2: Descriptive 6-locus suberin-panel Endodermis counts](../figures/figS2_suberin_subgroup.png)

![Supplementary Figure S3: Threshold-transfer cell shifts vs. 90% equal-budget swaps](../figures/figS3_threshold_switches.png)

![Supplementary Figure S4: Converged MLP Integrated Gradients and single-panel gene ablations (three-seed MLP protoplasting ablation mean −0.26 pp)](../figures/figS4_ig_ablation.png)

### A.3 Supplementary Tables

#### Supplementary Table S1. Four-Study Closed-Set Classification Summary

| Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random Endo AP | LODO Endo AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SRP171040 | Centroid | 0.858 | 0.701 | +0.157 | 0.889 | 0.771 | 0.841 | 0.718 | NA | NA |
| SRP171040 | LogReg | 0.948 | 0.726 | +0.222 | 0.951 | 0.800 | 0.940 | 0.757 | 0.996 | 0.983 |
| SRP171040 | LightGBM | 0.974 | 0.734 | +0.240 | 0.973 | 0.812 | 0.969 | 0.784 | 0.999 | 0.983 |
| SRP171040 | ResidualMLP (seed 20261222) | 0.961 | 0.711 | +0.250 | 0.963 | 0.792 | 0.953 | 0.748 | 0.998 | 0.975 |
| SRP171040 | ResidualMLP (seed 20261223) | 0.963 | 0.704 | +0.259 | 0.964 | 0.788 | 0.956 | 0.747 | 0.997 | 0.968 |
| SRP171040 | ResidualMLP (seed 20261224) | 0.962 | 0.702 | +0.260 | 0.963 | 0.786 | 0.955 | 0.745 | 0.996 | 0.963 |
| SRP171040 | MLP ensemble (3-seed) | 0.965 | 0.710 | +0.254 | 0.965 | 0.792 | 0.958 | 0.752 | 0.998 | 0.975 |
| SRP173393 | Centroid | 0.742 | 0.657 | +0.085 | 0.793 | 0.729 | 0.706 | 0.602 | NA | NA |
| SRP173393 | LogReg | 0.886 | 0.690 | +0.196 | 0.889 | 0.733 | 0.893 | 0.692 | 0.944 | 0.850 |
| SRP173393 | LightGBM | 0.930 | 0.696 | +0.235 | 0.921 | 0.744 | 0.939 | 0.722 | 0.974 | 0.898 |
| SRP173393 | ResidualMLP (seed 20261222) | 0.914 | 0.710 | +0.204 | 0.914 | 0.756 | 0.916 | 0.713 | 0.964 | 0.881 |
| SRP173393 | ResidualMLP (seed 20261223) | 0.912 | 0.713 | +0.199 | 0.907 | 0.761 | 0.917 | 0.714 | 0.962 | 0.860 |
| SRP173393 | ResidualMLP (seed 20261224) | 0.914 | 0.724 | +0.190 | 0.916 | 0.770 | 0.915 | 0.722 | 0.962 | 0.867 |
| SRP173393 | MLP ensemble (3-seed) | 0.922 | 0.720 | +0.202 | 0.919 | 0.766 | 0.925 | 0.723 | 0.968 | 0.880 |
| SRP182008 | Centroid | 0.866 | 0.793 | +0.073 | 0.882 | 0.826 | 0.862 | 0.783 | NA | NA |
| SRP182008 | LogReg | 0.888 | 0.734 | +0.154 | 0.890 | 0.747 | 0.881 | 0.729 | 0.970 | 0.840 |
| SRP182008 | LightGBM | 0.943 | 0.768 | +0.176 | 0.940 | 0.767 | 0.938 | 0.762 | 0.990 | 0.934 |
| SRP182008 | ResidualMLP (seed 20261222) | 0.916 | 0.737 | +0.179 | 0.914 | 0.748 | 0.909 | 0.735 | 0.975 | 0.874 |
| SRP182008 | ResidualMLP (seed 20261223) | 0.915 | 0.724 | +0.191 | 0.914 | 0.732 | 0.908 | 0.722 | 0.974 | 0.855 |
| SRP182008 | ResidualMLP (seed 20261224) | 0.915 | 0.726 | +0.189 | 0.914 | 0.737 | 0.907 | 0.730 | 0.974 | 0.839 |
| SRP182008 | MLP ensemble (3-seed) | 0.922 | 0.733 | +0.188 | 0.920 | 0.742 | 0.916 | 0.735 | 0.978 | 0.875 |
| SRP235541 | Centroid | 0.867 | 0.762 | +0.105 | 0.856 | 0.758 | 0.873 | 0.788 | NA | NA |
| SRP235541 | LogReg | 0.958 | 0.861 | +0.097 | 0.957 | 0.844 | 0.955 | 0.855 | 0.991 | 0.926 |
| SRP235541 | LightGBM | 0.972 | 0.857 | +0.115 | 0.971 | 0.834 | 0.970 | 0.845 | 0.996 | 0.946 |
| SRP235541 | ResidualMLP (seed 20261222) | 0.968 | 0.860 | +0.108 | 0.966 | 0.841 | 0.966 | 0.853 | 0.995 | 0.905 |
| SRP235541 | ResidualMLP (seed 20261223) | 0.966 | 0.873 | +0.093 | 0.965 | 0.856 | 0.964 | 0.867 | 0.995 | 0.927 |
| SRP235541 | ResidualMLP (seed 20261224) | 0.967 | 0.882 | +0.085 | 0.965 | 0.868 | 0.965 | 0.877 | 0.994 | 0.930 |
| SRP235541 | MLP ensemble (3-seed) | 0.970 | 0.878 | +0.092 | 0.968 | 0.861 | 0.968 | 0.871 | 0.995 | 0.931 |
| 4-study mean | Centroid | 0.833 | 0.728 | +0.105 | 0.855 | 0.771 | 0.820 | 0.723 | NA | NA |
| 4-study mean | LogReg | 0.920 | 0.753 | +0.167 | 0.922 | 0.781 | 0.917 | 0.758 | 0.975 | 0.900 |
| 4-study mean | LightGBM | 0.955 | 0.764 | +0.191 | 0.951 | 0.789 | 0.954 | 0.778 | 0.990 | 0.940 |
| 4-study mean | ResidualMLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.939 | 0.784 | 0.936 | 0.762 | 0.983 | 0.909 |
| 4-study mean | ResidualMLP (seed 20261223) | 0.939 | 0.754 | +0.186 | 0.937 | 0.784 | 0.936 | 0.763 | 0.982 | 0.903 |
| 4-study mean | ResidualMLP (seed 20261224) | 0.939 | 0.759 | +0.181 | 0.939 | 0.790 | 0.936 | 0.768 | 0.982 | 0.900 |
| 4-study mean | MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.943 | 0.791 | 0.942 | 0.770 | 0.985 | 0.916 |
| Pooled | Centroid | 0.846 | 0.735 | +0.111 | 0.858 | 0.740 | 0.835 | 0.721 | NA | NA |
| Pooled | LogReg | 0.934 | 0.759 | +0.174 | 0.934 | 0.764 | 0.927 | 0.762 | 0.988 | 0.908 |
| Pooled | LightGBM | 0.964 | 0.772 | +0.192 | 0.962 | 0.769 | 0.960 | 0.781 | 0.995 | 0.929 |
| Pooled | ResidualMLP (seed 20261222) | 0.950 | 0.756 | +0.193 | 0.949 | 0.761 | 0.944 | 0.762 | 0.992 | 0.899 |
| Pooled | ResidualMLP (seed 20261223) | 0.950 | 0.756 | +0.194 | 0.949 | 0.762 | 0.945 | 0.763 | 0.992 | 0.901 |
| Pooled | ResidualMLP (seed 20261224) | 0.950 | 0.758 | +0.192 | 0.949 | 0.765 | 0.944 | 0.767 | 0.991 | 0.901 |
| Pooled | MLP ensemble (3-seed) | 0.954 | 0.762 | +0.192 | 0.952 | 0.767 | 0.949 | 0.770 | 0.993 | 0.909 |

#### Supplementary Table S2. Four-Study Equal-Mean Calibration and Threshold Transfer

| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage | |c−90%| (pp) | Risk | Endo Acc. | Endo Gap (pp) | Endo Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogReg | Uncalibrated | 1.00 | 0.95 | 2.17 | 0.35 | 0.168 | 0.067 | 0.909 | 1.9 | 0.153 | 0.910 | +0.1 | 0.759 |
| LogReg | In-domain | 3.02 | 0.81 | 0.84 | 0.31 | 0.122 | 0.066 | 0.856 | 4.6 | 0.134 | 0.849 | −0.7 | 0.733 |
| LogReg | Held-out-study | 6.81 | 0.47 | 0.57 | 0.28 | 0.049 | 0.069 | 0.931 | 3.1 | 0.160 | 0.909 | −2.2 | 0.759 |
| LightGBM | Uncalibrated | 1.00 | 0.81 | 0.74 | 0.29 | 0.113 | 0.054 | 0.871 | 3.5 | 0.121 | 0.824 | −4.7 | 0.730 |
| LightGBM | In-domain | 1.24 | 0.92 | 0.64 | 0.28 | 0.095 | 0.055 | 0.744 | 15.6 | 0.084 | 0.705 | −3.9 | 0.667 |
| LightGBM | Held-out-study | 2.48 | 0.53 | 0.55 | 0.26 | 0.076 | 0.056 | 0.866 | 3.4 | 0.119 | 0.799 | −6.7 | 0.727 |
| ResidualMLP (seed 20261222) | Uncalibrated | 1.00 | 0.97 | 1.66 | 0.35 | 0.166 | 0.094 | 0.897 | 2.2 | 0.146 | 0.885 | −1.2 | 0.755 |
| ResidualMLP (seed 20261222) | In-domain | 2.28 | 0.92 | 0.79 | 0.32 | 0.130 | 0.101 | 0.823 | 7.7 | 0.120 | 0.804 | −1.8 | 0.723 |
| ResidualMLP (seed 20261222) | Held-out-study | 3.68 | 0.60 | 0.63 | 0.29 | 0.075 | 0.105 | 0.912 | 2.4 | 0.151 | 0.891 | −2.1 | 0.759 |
| MLP ensemble (3-seed) | Uncalibrated | 1.00 | 0.85 | 1.39 | 0.31 | 0.137 | 0.064 | 0.888 | 2.4 | 0.136 | 0.864 | −2.4 | 0.748 |
| MLP ensemble (3-seed) | In-domain | 2.02 | 0.89 | 0.76 | 0.29 | 0.105 | 0.064 | 0.806 | 9.4 | 0.110 | 0.782 | −2.4 | 0.707 |
| MLP ensemble (3-seed) | Held-out-study | 3.51 | 0.51 | 0.60 | 0.28 | 0.061 | 0.064 | 0.906 | 2.8 | 0.142 | 0.873 | −3.3 | 0.754 |

#### Supplementary Table S3. Complete 2×2 Embedding × Normalization Distance Grid (K = 4)

| Model | Representation & Norm | Budget | AUROC | Match Rej. (%) | Match Δ (pp) | Dep. Cov. (%) | Dep. Rej. (%) | Dep. Δ (pp) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ResidualMLP | MLP 128D L2 | 0+10 (kNN only) | 0.749 | 38.1 | +7.4 | 91.7 | 32.1 | +6.0 |
| ResidualMLP | MLP 128D Raw | 0+10 (kNN only) | 0.757 | 38.6 | +8.0 | 91.5 | 33.0 | +7.0 |
| ResidualMLP | PCA50 L2 | 0+10 (kNN only) | 0.698 | 30.8 | +0.1 | 93.2 | 12.6 | −13.5 |
| ResidualMLP | PCA50 Raw | 0+10 (kNN only) | 0.612 | 21.4 | −9.2 | 94.4 | 14.0 | −12.1 |
| ResidualMLP | MLP 128D L2 | 5+5 dual gate | 0.734 | 31.7 | +1.1 | 91.3 | 27.1 | +1.0 |
| ResidualMLP | MLP 128D Raw | 5+5 dual gate | 0.744 | 32.2 | +1.5 | 91.2 | 27.5 | +1.4 |
| ResidualMLP | PCA50 L2 | 5+5 dual gate | 0.710 | 29.7 | −0.9 | 92.1 | 20.2 | −5.8 |
| ResidualMLP | PCA50 Raw | 5+5 dual gate | 0.669 | 27.7 | −3.0 | 93.6 | 19.9 | −6.2 |
| ResidualMLP | MLP 128D L2 | 8+2 dual gate | 0.740 | 33.5 | +2.8 | 91.1 | 29.6 | +3.5 |
| ResidualMLP | MLP 128D Raw | 8+2 dual gate | 0.749 | 34.5 | +3.9 | 91.0 | 30.7 | +4.6 |
| ResidualMLP | PCA50 L2 | 8+2 dual gate | 0.706 | 30.3 | −0.3 | 92.9 | 16.1 | −9.9 |
| ResidualMLP | PCA50 Raw | 8+2 dual gate | 0.656 | 25.2 | −5.4 | 94.4 | 16.4 | −9.6 |
| 2-layer residual variant | MLP 128D L2 | 0+10 (kNN only) | 0.752 | 35.8 | +4.6 | 90.3 | 33.7 | +6.7 |
| 2-layer residual variant | MLP 128D Raw | 0+10 (kNN only) | 0.757 | 36.5 | +5.3 | 90.3 | 34.1 | +7.1 |
| 2-layer residual variant | PCA50 L2 | 0+10 (kNN only) | 0.698 | 30.8 | −0.5 | 93.2 | 12.6 | −14.3 |
| 2-layer residual variant | PCA50 Raw | 0+10 (kNN only) | 0.612 | 21.4 | −9.8 | 94.4 | 14.0 | −12.9 |
| 2-layer residual variant | MLP 128D L2 | 5+5 dual gate | 0.741 | 31.7 | +0.5 | 90.7 | 27.7 | +0.8 |
| 2-layer residual variant | MLP 128D Raw | 5+5 dual gate | 0.742 | 31.9 | +0.7 | 90.7 | 28.0 | +1.1 |
| 2-layer residual variant | PCA50 L2 | 5+5 dual gate | 0.708 | 29.5 | −1.7 | 91.5 | 21.2 | −5.7 |
| 2-layer residual variant | PCA50 Raw | 5+5 dual gate | 0.665 | 27.1 | −4.1 | 93.0 | 21.1 | −5.9 |
| 2-layer residual variant | MLP 128D L2 | 8+2 dual gate | 0.743 | 32.8 | +1.6 | 90.3 | 30.2 | +3.2 |
| 2-layer residual variant | MLP 128D Raw | 8+2 dual gate | 0.746 | 33.1 | +1.9 | 90.3 | 30.7 | +3.8 |
| 2-layer residual variant | PCA50 L2 | 8+2 dual gate | 0.705 | 30.2 | −1.0 | 92.5 | 17.2 | −9.8 |
| 2-layer residual variant | PCA50 Raw | 8+2 dual gate | 0.650 | 24.6 | −6.6 | 94.1 | 17.2 | −9.8 |

#### Supplementary Table S4. GSE167135 Per-Library Depth Confounding

| Leaf Cell Type | Library (Reporter) | Cells n | Med. UMI | Med. AGIs | Detected AGIs (M/D %) | MLP MSP (M/D %) | LGBM MSP (M/D %) | LGBM max-logit (M/D %) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mesophyll | SRX10136411 (ATML1p) | 1,783 | 2628 | 1063 | 14.1 / 10.3 | 27.2 / 23.1 | 56.2 / 55.8 | 88.8 / 88.7 |
| Mesophyll | SRX10136412 (TMMp_rep1) | 46 | 475 | 378 | 87.1 / 84.1 | 38.6 / 32.9 | 73.2 / 76.7 | 94.4 / 93.9 |
| Mesophyll | SRX10136413 (TMMp_rep2) | 63 | 446 | 346 | 96.2 / 97.6 | 38.6 / 31.5 | 71.5 / 76.7 | 92.8 / 92.0 |
| Mesophyll | SRX10136414 (TMMp_rep3) | 46 | 406 | 330 | 92.4 / 90.3 | 40.5 / 33.2 | 68.6 / 73.8 | 92.1 / 91.1 |
| Leaf guard cell | SRX10136411 (ATML1p) | 1,357 | 5409 | 2029 | 3.7 / 2.9 | 49.8 / 42.5 | 87.7 / 89.3 | 94.7 / 94.6 |
| Leaf guard cell | SRX10136412 (TMMp_rep1) | 701 | 510 | 380 | 92.9 / 92.7 | 48.2 / 40.5 | 79.3 / 80.5 | 93.0 / 91.7 |
| Leaf guard cell | SRX10136413 (TMMp_rep2) | 615 | 474 | 362 | 95.7 / 96.4 | 47.9 / 40.7 | 78.7 / 80.0 | 93.1 / 91.6 |
| Leaf guard cell | SRX10136414 (TMMp_rep3) | 738 | 473 | 361 | 95.1 / 95.6 | 48.2 / 41.3 | 78.4 / 79.5 | 93.2 / 92.0 |

#### Supplementary Table S5. Integrated Gradients Quadrature Convergence

| Model | Baseline & Quadrature Rule | Count | Protocol Med. | Protocol P95 | Raw P95 | ≥ 5% |
|---|---|---:|---:|---:|---:|---:|
| ResidualMLP | Zero: 64-pt uniform (float32) | 4,879 | 1.55e-01 | 6.72e-01 | 6.79e-01 | 3,814 |
| ResidualMLP | Zero: 64-pt uniform (float64) | 4,879 | 1.55e-01 | 6.72e-01 | 6.79e-01 | 3,814 |
| ResidualMLP | Zero: α = t⁴ GL-128 (float64) | 4,879 | 6.06e-15 | 1.78e-11 | 1.78e-11 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-256 (float64) | 4,879 | 3.57e-16 | 2.17e-15 | 2.20e-15 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-512 (float64) | 4,879 | 3.55e-16 | 2.13e-15 | 2.19e-15 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-256 (native float32) | 4,879 | 1.16e-07 | 3.81e-07 | 3.88e-07 | 0 |
| ResidualMLP | 50 real refs: α = t⁴ GL-256 (per-path) | 243,950 | 2.24e-16 | 9.52e-16 | 9.95e-16 | 0 |
| ResidualMLP | 50 real refs: α = t⁴ GL-256 (per-cell mean) | 4,879 | 2.19e-16 | 7.75e-16 | 7.89e-16 | 0 |
| 2-layer residual variant | Zero: 64-pt uniform (float32) | 4,879 | 4.12e-01 | 9.16e-01 | 9.27e-01 | 4,129 |
| 2-layer residual variant | Zero: 64-pt uniform (float64) | 4,879 | 4.12e-01 | 9.16e-01 | 9.27e-01 | 4,129 |
| 2-layer residual variant | Zero: α = t⁴ GL-128 (float64) | 4,879 | 3.68e-11 | 1.70e-08 | 1.75e-08 | 0 |
| 2-layer residual variant | Zero: α = t⁴ GL-256 (float64) | 4,879 | 6.38e-16 | 1.89e-13 | 2.01e-13 | 0 |
| 2-layer residual variant | Zero: α = t⁴ GL-512 (float64) | 4,879 | 2.72e-16 | 2.50e-15 | 2.72e-15 | 0 |
| 2-layer residual variant | Zero: α = t⁴ GL-256 (native float32) | 4,879 | 1.08e-07 | 3.90e-07 | 4.23e-07 | 0 |
| 2-layer residual variant | 50 real refs: α = t⁴ GL-256 (per-path) | 243,950 | 2.51e-16 | 1.04e-15 | 1.13e-15 | 0 |
| 2-layer residual variant | 50 real refs: α = t⁴ GL-256 (per-cell mean) | 4,879 | 2.37e-16 | 7.53e-16 | 8.01e-16 | 0 |

#### Supplementary Table S6. Positive Top-50 Endodermis Marker Enrichment (12 BH-FDR Tests)

| Study | Model | M / N | 64-pt uniform (x/50, q, Sig.) | 256-pt Zero (x/50, AGIs, q, Sig.) | 256-pt 50-Real-Ref (x/50, AGIs, q, Sig.) |
|---|---|---:|---|---|---|
| SRP171040 | LogReg | 4/2000 | 1/50 (q=0.129, No) | 1/50 (AT1G16390; q=0.129, No) | 1/50 (AT1G16390; q=0.119, No) |
| SRP171040 | LightGBM | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G30750, AT5G57620; q=0.0061, Yes) | 2/50 (AT1G30750, AT5G57620; q=0.0061, Yes) |
| SRP171040 | ResidualMLP | 4/2000 | 1/50 (q=0.129, No) | 2/50 (AT1G16390, AT5G57620; q=0.0061, Yes) | 2/50 (AT1G16390, AT5G57620; q=0.0061, Yes) |
| SRP173393 | LogReg | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G30750, AT4G16270; q=0.0061, Yes) | 2/50 (AT1G30750, AT4G16270; q=0.0061, Yes) |
| SRP173393 | LightGBM | 4/2000 | 1/50 (q=0.129, No) | 1/50 (AT1G30750; q=0.129, No) | 1/50 (AT1G30750; q=0.119, No) |
| SRP173393 | ResidualMLP | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) |
| SRP182008 | LogReg | 5/2000 | 1/50 (q=0.13, No) | 1/50 (AT3G54220; q=0.13, No) | 1/50 (AT3G54220; q=0.119, No) |
| SRP182008 | LightGBM | 5/2000 | 1/50 (q=0.13, No) | 1/50 (AT1G16390; q=0.13, No) | 1/50 (AT1G16390; q=0.119, No) |
| SRP182008 | ResidualMLP | 5/2000 | 0/50 (q=1, No) | 0/50 (None; q=1, No) | 1/50 (AT5G57620; q=0.119, No) |
| SRP235541 | LogReg | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G16390, AT1G30750; q=0.0061, Yes) | 2/50 (AT1G16390, AT1G30750; q=0.0061, Yes) |
| SRP235541 | LightGBM | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT1G30750, AT5G57620; q=0.000231, Yes) | 3/50 (AT1G16390, AT1G30750, AT5G57620; q=0.000231, Yes) |
| SRP235541 | ResidualMLP | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620; q=0.000231, Yes) |

#### Supplementary Table S7. Nine-Study Per-Study Primary Contrasts, Amendment 1, and Sensitivity Analyses

| Study / Sensitivity Analysis | Matched Gain Δ (pp) | Amend. 1 Δ (pp) | Risk Δ (pp) | Endo Gap Δ (pp) | Deployed MAD (pp) |
|---|---:|---:|---:|---:|---:|
| Jean-Baptiste (SRP166333) | +8.587 | +0.376 | +0.072 | +2.707 | 7.656 |
| Shulse (SRP169576) | +15.815 | +4.116 | +0.013 | +3.194 | 2.140 |
| Shahan (SRP267870) | +17.049 | +5.669 | −0.231 | +2.889 | 5.499 |
| Gala (SRP285817) | +17.395 | +5.487 | −0.823 | −1.714 | 2.919 |
| Nolan (SRP394711) | +23.114 | +8.728 | −0.233 | +3.233 | 4.987 |
| **Primary 5-study mean (28 rot.)** | **+16.392** | **+4.875** | **−0.240** | **+2.017** | **4.640** |
| Sensitivity 1: Lab clusters (K_cluster = 4; all pass) | +15.470 | +4.294 | −0.242 | +1.702 | 4.490 |
| Sensitivity 2: 10x-only (excl. Shulse; MAD > 5) | +16.536 | — | −0.304 | +1.673 | 5.265 |

#### Supplementary Table S8. Nine-Study All 21 Model × Scorer Combinations on Expansion Cohort (and Diagnostic Cohort Paired Means)

| Model & Scorer | AUROC | Exp. Match Rej. (%) | Exp. Risk (%) | Exp. Endo Gap (%) | Exp. Dep. Cov. (%) | Exp. MAD (pp) | Exp. Dep. Rej. (%) | Diag. Match Rej. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM — Detected AGIs (trivial) | 0.490 | 10.1 | 4.2 | 2.5 | 83.4 | 15.6 | 16.2 | 11.0 |
| LightGBM — −logsumexp energy | 0.896 | 76.6 | 2.7 | 5.9 | 93.3 | 4.7 | 71.7 | 64.0 |
| LightGBM — Shannon entropy | 0.890 | 70.7 | 1.9 | 4.2 | 93.8 | 4.0 | 61.1 | 52.7 |
| LightGBM — Expression fraction (trivial) | 0.467 | 5.7 | 4.2 | 7.0 | 90.7 | 4.7 | 4.8 | 8.4 |
| LightGBM — −max(raw_logits) | 0.895 | 76.2 | 2.5 | 5.9 | 93.4 | 4.6 | 70.9 | 62.8 |
| LightGBM — MSP (held-out scaling) | 0.889 | 71.3 | 1.9 | 4.1 | 93.7 | 4.0 | 61.3 | 51.4 |
| LogReg — Detected AGIs (trivial) | 0.490 | 10.1 | 5.9 | 2.5 | 83.4 | 15.6 | 16.2 | 11.0 |
| LogReg — −logsumexp energy | 0.883 | 69.0 | 4.2 | 5.2 | 88.5 | 4.2 | 70.5 | 48.8 |
| LogReg — Shannon entropy | 0.827 | 50.7 | 3.0 | 6.0 | 91.7 | 3.6 | 41.3 | 29.6 |
| LogReg — Expression fraction (trivial) | 0.467 | 5.7 | 6.0 | 7.0 | 90.7 | 4.7 | 4.8 | 8.4 |
| LogReg — −max(raw_logits) | 0.883 | 69.0 | 4.2 | 5.2 | 88.6 | 4.2 | 70.4 | 48.8 |
| LogReg — MSP (held-out scaling) | 0.853 | 60.1 | 3.2 | 5.7 | 91.2 | 3.5 | 54.7 | 39.3 |
| ResidualMLP — L2-kNN + MSP (5+5) | 0.880 | 67.7 | 2.7 | 4.3 | 93.7 | 4.0 | 51.5 | 40.0 |
| ResidualMLP — L2-kNN + MSP (8+2) | 0.887 | 70.5 | 2.8 | 4.2 | 93.6 | 4.0 | 57.9 | 45.9 |
| ResidualMLP — Detected AGIs (trivial) | 0.490 | 10.1 | 5.2 | 2.5 | 83.4 | 15.6 | 16.2 | 11.0 |
| ResidualMLP — −logsumexp energy | 0.840 | 61.1 | 2.7 | 4.7 | 94.1 | 4.5 | 45.2 | 38.6 |
| ResidualMLP — Shannon entropy | 0.843 | 55.7 | 2.7 | 4.1 | 93.5 | 4.0 | 39.4 | 32.4 |
| ResidualMLP — Expression fraction (trivial) | 0.467 | 5.7 | 5.2 | 7.0 | 90.7 | 4.7 | 4.8 | 8.4 |
| ResidualMLP — Mahalanobis (128D) | 0.915 | 75.9 | 3.0 | 4.1 | 94.7 | 4.9 | 61.2 | 52.8 |
| ResidualMLP — −max(raw_logits) | 0.840 | 61.1 | 2.8 | 4.7 | 94.1 | 4.4 | 45.0 | 38.4 |
| ResidualMLP — MSP (held-out scaling) | 0.854 | 59.8 | 2.7 | 3.8 | 93.8 | 4.0 | 43.5 | 36.0 |

#### Supplementary Table S9. Nine-Study Closed-Set LODO Macro-F1 (8 Training Studies per Fold)

| Study (Cohort) | Cells n | ResidualMLP F1 | LightGBM F1 | LogReg F1 | Note |
|---|---:|---:|---:|---:|---|
| Ryu (SRP171040) (Diagnostic) | 20,631 | 0.816 | 0.831 | 0.809 | 6 classes |
| Denyer (SRP173393) (Diagnostic) | 7,750 | 0.742 | 0.763 | 0.731 | 6 classes |
| Zhang (SRP182008) (Diagnostic) | 11,877 | 0.783 | 0.803 | 0.753 | 6 classes |
| Wendrich (SRP235541) (Diagnostic) | 12,126 | 0.896 | 0.894 | 0.890 | 6 classes |
| Jean-Baptiste (SRP166333) (Expansion) | 10,668 | 0.652 | 0.653 | 0.650 | 4 present classes: 0.978 / 0.979 / 0.976 |
| Shulse (SRP169576) (Expansion) | 22,747 | 0.921 | 0.931 | 0.904 | 6 classes |
| Shahan (SRP267870) (Expansion) | 115,344 | 0.919 | 0.937 | 0.913 | 6 classes |
| Gala (SRP285817) (Expansion) | 5,575 | 0.921 | 0.938 | 0.901 | 6 classes |
| Nolan (SRP394711) (Expansion) | 54,421 | 0.869 | 0.884 | 0.857 | 6 classes |

#### Supplementary Table S10. Single-Panel Gene Ablations and HVG-Matched Random Controls (K = 4 LODO)

| Model | Full F1 | Del. Organellar Δ (pp) | Del. Ribosomal Δ (pp) | Del. Protoplasting Δ (pp) | HVG-Matched Rand. (pp) | Prot. − Rand. (Rank) | > Full & Rand. |
|---|---:|---|---|---|---|---|---|
| LogReg | 0.753 | −0.01 (net +0.02) | −0.32 (net +0.15) | −0.91 | −2.07 | +1.15 (rank 1/11) | 2/4 |
| 2-layer residual variant | 0.758 | +0.38 (net +0.83) | −0.51 (net +0.10) | −0.41 | −1.89 | +1.48 (rank 1/11) | 2/4 |
| LightGBM | 0.763 | +0.01 (net +0.14) | −0.16 (net −0.04) | +0.41 | −0.53 | +0.94 (rank 1/11) | 2/4 |

## Appendix B. Version Changes from v1

Relative to version 1 (*Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation*; Research Square DOI 10.21203/rs.3.rs-12240588/v1; Zenodo DOI 10.5281/zenodo.25632035; GitHub tag `original-release`), version 2.0.0 adds the 24-rotation unseen-tissue rejection benchmark, positive controls, UMI thinning, multi-source label audits with FACS retraining, and the nine-study frozen-protocol validation with pre-unblinding Amendment 1, while correcting three v1 methodological interpretations (single-panel HVG-matched gene ablations, descriptive-only suberin counts, and converged float64 MLP Integrated Gradients updating marker enrichment from 6/12 to 7/12).
