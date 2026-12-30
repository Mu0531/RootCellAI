# Cross-Study Calibration, Unseen-Tissue Rejection, and Nine-Study Validation in Arabidopsis thaliana Root Single-Cell Annotation

**Mu Liang**¹,*

¹ Independent Researcher, Beijing, China  
\* Correspondence: mu@stillmargin.com | ORCID: 0009-0009-6996-8611

---

## Abstract

Automated cell-type annotation in plant single-cell RNA sequencing is commonly benchmarked on random data splits, leaving cross-laboratory transfer, confidence calibration, unseen-tissue rejection, and reference-label dependence poorly characterized. We first conducted a diagnostic benchmark across four Arabidopsis thaliana root droplet datasets harmonized in scPlantDB comprising 52,384 closed-set cells across six major root tissues on 32,241 shared AGI loci plus 7,940 outside-closed-set cells. Five-fold pooled stratified random splits overstated unseen-study leave-one-study-out Macro-F1 across all 20 study-by-model pairs, with four-study mean drops from +0.105 to +0.191 driven mainly by bidirectional Columella and lateral root cap confusion, while nearest-centroid classification led unseen-study Endodermis F1 (0.90). At 90% target coverage, selecting maximum softmax probability cutoffs on held-out training studies stabilized target-coverage error, whereas temperature scaling improved probability calibration without removing study-specific Endodermis coverage gaps. Across 24 leave-one-tissue by leave-one-study rotations, calibrated ResidualMLP rejected only 30.66% of unseen root tissue cells at matched 90% known acceptance (26.09% under locked deployment), and L2-kNN dual gates gained only +1.07 to +2.84 percentage points, falling below the pre-specified +10 percentage-point criterion. Binomial UMI thinning, external leaf controls, and 200-model retraining on independent FACS bulk projections further exposed depth confounding and logit scale drift. We then evaluated exploratory LightGBM negative maximum raw logit against calibrated ResidualMLP across five held-out Arabidopsis thaliana root studies (208,755 six-class cells, 28 rotations, 30,766 shared loci across nine studies) under a SHA-256-frozen protocol with a pre-unblinding RFC 3161 timestamped amendment. The pre-specified primary hypothesis was unconfirmed: although matched unseen-tissue rejection rose by +16.392 percentage points across all five studies, selective risk changed by −0.240 percentage points, locked deployment coverage MAD was 4.640 percentage points, and the Amendment 1 score-shift check reached +4.875 percentage points, the Endodermis absolute coverage gap increased by +2.017 percentage points, exceeding the 2 percentage-point upper bound.

**Keywords:** *Arabidopsis thaliana* root; single-cell RNA sequencing; cross-study generalization; calibration; out-of-distribution rejection; frozen evaluation protocol

---

## 1. Introduction and Related Work

Deploying single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to simultaneous shifts in protoplast dissociation protocols, developmental zone sampling, reporter backgrounds, sequencing depth, and reference annotation granularity [Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026]. While supervised machine learning classifiers and transformer-based annotation architectures report high accuracy under within-study cross-validation [Abdelaal et al., 2019; Lu et al., 2026], recent cross-domain evaluation of plant scRNA-seq foundation models on stress prediction demonstrated substantial degradation under experimental shift, with performance dropping by 20–30 AUROC points across unseen protocols [Fernandez Burda et al., 2026]. Reliable cross-study annotation in *Arabidopsis thaliana* root scRNA-seq therefore requires four properties beyond random-split accuracy: (1) stable closed-set classification on unseen laboratories; (2) transferable probability calibration and selective-acceptance cutoffs [Guo et al., 2017; Yu et al., 2022; Jones et al., 2021; Rabanser & Papernot, 2025]; (3) rejection of genuinely unmodeled root tissues under simultaneous study and lineage shift [Khatri & Bonn, 2022; Lopez-De-Castro et al., 2025; Corbetta et al., 2026, which applies graph- and ontology-constrained conformal prediction sets]; and (4) robustness to silver-standard reference label provenance and library-depth confounding.

We present a two-stage benchmark restricted to *Arabidopsis thaliana* root droplet scRNA-seq. First, across four diagnostic studies (52,384 closed-set cells across six major root tissues plus 7,940 outside-closed-set cells), we evaluate closed-set generalization, 90%-target confidence-threshold transfer, unseen-tissue rejection across 24 leave-one-tissue × leave-one-study rotations, synthetic count permutations, external leaf controls [Lopez-Anido et al., 2021], binomial UMI thinning, multi-source label concordance with 200-model retraining on independent FACS-sorted references [Li et al., 2016; Gifford et al., 2008], single-category confounder gene ablations, and numerically converged neural feature attributions. Second, because exploratory screening on the four diagnostic studies highlighted LightGBM negative maximum raw logit as a candidate unseen-tissue scorer, we locked a frozen nine-study evaluation protocol (SHA-256 checksum recorded before any outer-fold evaluation on five held-out *A. thaliana* root studies; 208,755 six-class cells, 28 rotations) together with a pre-unblinding RFC 3161 timestamped amendment, and report the complete nine-study outcome alongside all pre-specified sensitivity analyses.

## 2. Cohorts, Screening Criteria, and Overlap Audit

### 2.1 Four-Study Diagnostic Cohort (K = 4)

Five candidate *A. thaliana* root droplet scRNA-seq datasets cataloged in scPlantDB [He et al., 2024] were screened prior to modeling. SRP330542 [Graeff et al., 2021] contained exclusively brassinosteroid-treated libraries with zero untreated wild-type controls and was excluded before modeling. Across the four eligible studies—SRP171040 [Ryu et al., 2019], SRP173393 [Denyer et al., 2019], SRP182008 [Zhang et al., 2019], and SRP235541 [Wendrich et al., 2020] (9 Col-0 wild-type or developmental GFP/YFP reporter libraries across 19 sequencing runs)—88,520 H5AD records were deduplicated by composite cell key (13,116 consistent duplicates collapsed to highest UMI; 316 label-conflicting rows removed) and filtered to remove 14,764 mutant records (rhd6, gl2, shr-3). All 60,324 retained cells passed conservative quality control (≥ 200 detected genes, > 0 UMI) on the shared 32,241-gene TAIR10/Araport11 AGI universe (Figure 1a, Table 1).

![Figure 1: Diagnostic cohort selection, parallel closed/outside partition, tissue mix, and split sizes](../figures/fig1_cohort_splits.png)

| Study | Source reference | H5AD rows | Closed-set n | Outside n | Ref. Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |
|---|---|---:|---:|---:|---:|---:|---:|
| SRP171040 | Ryu et al. (2019) | 33,956 | 20,631 | 549 | 2,230 (10.8%) | 31,753 | 3 / 2,227 |
| SRP173393 | Denyer et al. (2019) | 13,252 | 7,750 | 3,514 | 452 (5.8%) | 44,634 | 0 / 452 |
| SRP182008 | Zhang et al. (2019) | 13,514 | 11,877 | 1,637 | 854 (7.2%) | 40,507 | 84 / 770 |
| SRP235541 | Wendrich et al. (2020) | 27,798 | 12,126 | 2,240 | 1,343 (11.1%) | 40,258 | 3 / 1,340 |
| **Total (K = 4)** | **4 eligible studies** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | **—** | **90 / 4,789 (1/4 ≥ 50)** |

Ontology harmonization (`configs/cell_ontology_map.csv`) partitioned the 60,324 QC-passing cells into 52,384 closed-set cells across six universally represented root tissues (Columella, Cortex, Endodermis [4,879 cells], Epidermis, LRC, Stele; Figure 1b) and 7,940 outside-closed-set cells (3,584 cell-cycle phase [G2/M phase 1,619, S phase 1,425, G1/G0 phase 540], 1,795 Meristematic cell, 1,393 Unknow, 911 unresolved parent Root cap, and 257 Stem cell niche). Because 96.8% of those 7,940 cells represent cell-cycle states, meristematic progenitors, unassigned clusters, or parent Root cap labels subsuming Columella and LRC, they cannot serve as a controlled unseen-tissue test, motivating the leave-one-tissue × leave-one-study design in Section 3.2. Descriptive counts for the 6-locus suberin-associated Endodermis panel (AT3G11430, AT5G58860, AT5G41040, AT5G22500, AT3G44540, AT3G44550 [Serra & Geldner, 2022]; ≥ 2 of 6 detected) were 3, 0, 84, and 3 across the four studies (Supplementary Figure S2); because only 1 of 4 studies met the 50-cell support floor, suberin subgroup modeling was not performed and no causal inference regarding protoplasting resistance is drawn.

### 2.2 Nine-Study Expansion Screening and Sample-Overlap Audit (K = 9)

All 14 *A. thaliana* root entries in scPlantDB's 30-entry *A. thaliana* atlas catalog were audited before protocol freeze. Beyond the four diagnostic studies (S_old) and excluded SRP330542, five candidate entries were excluded because they lacked untreated wild-type droplet root libraries (mutants only, single-nucleus RNA-seq, or reporter-sorted subsets). Five independent wild-type droplet studies met all admission criteria as the held-out evaluation cohort (S_new): SRP166333 [Jean-Baptiste et al., 2019; 2 libraries, 10,668 six-class cells, 4 present classes lacking Columella and LRC], SRP169576 [Shulse et al., 2019; Drop-seq, 10 libraries, 22,747 cells], SRP267870 [Shahan et al., 2022; 11 fresh wild-type libraries, 115,344 cells], SRP285817 [Gala et al., 2021; 2 untreated control libraries, 5,575 cells], and SRP394711 [Nolan et al., 2023; 6 untreated control libraries, 54,421 cells]. Heat-shock, bulk, bent-root, brassinosteroid/solvent-treated, mutant, and cross-study reused libraries were filtered out before modeling. In SRP169576, libraries A–C (1% sucrose, 13,807 cells) were admitted prior to protocol lock alongside libraries D–J (no sucrose, 8,940 cells) to harmonize basal growth medium with the remaining studies and were tracked in a pre-specified sucrose stratification.

Explicit provenance and leakage auditing excluded three libraries in SRP267870 that reused S_old runs (pp1 / GSM3490689 from SRP171040, and dc1 / GSM3511858 and dc2 / GSM3511859 from SRP173393) and one library in SRP394711 that reused an earlier atlas run (sc_1 / GSM4625993). Across all 36 study pairs and all 903 physical-library pairs in the admitted K = 9 cohort (including all 156 SRP267870 × S_old and 372 S_old × S_new library pairs), automated accession and expression-hash checks verified zero GSM, SRX, BioSample, and SRR overlaps (28/36 study pairs GSM-comparable because SRP182008 carries no GEO GSM entries) and zero identical 32,241-AGI raw count profiles. The admitted K = 9 cohort totals 40 libraries (119 SRR runs) and 261,139 six-class cells (S_new: 31 libraries, 100 SRR runs, 208,755 six-class cells), sharing 30,766 expressed AGI loci across all nine studies while modeled on the fixed 32,241-AGI feature axis (1,475 loci are structurally zero in Drop-seq SRP169576 and had 0/2,000 overlap with training HVGs in all 7/7 SRP169576 fits).

## 3. Methods

### 3.1 Partition Design, Preprocessing, Classifiers, and Calibration

**Closed-set split structure (K = 4).** Across the 52,384 closed-set cells, 33 splits were constructed: 5 pooled stratified random splits (stratified jointly by study and canonical cell type across all four studies), 4 outer leave-one-study-out (LODO) folds, 12 capacity-matched in-domain inner folds (3 random splits per outer training pool), and 12 held-out-study inner folds (3 inner-LODO folds per outer training pool). Minimum training Endodermis support was 3,903 cells (random), 2,649 (outer LODO), 1,637 (in-domain inner), and 1,306 (held-out-study inner). Within every training partition independently, top 2,000 highly variable genes (HVGs) were selected strictly on training raw integer UMI counts via Seurat v3 (`flavor="seurat_v3"`, `batch_key="study"` whenever ≥ 2 training studies were present), followed by full-axis CP10K normalization, log1p transformation, and training-fitted per-gene z-score standardization clipped to [−10, +10]. Auditing cohort sum-of-squares against upstream Scanpy Welford variance accumulation across 100 closed-set and leave-tissue training splits confirmed 2,000/2,000 identical HVGs in 96/100 splits and a single tie-boundary swap (1,999/2,000 shared HVGs, 100% identical standardization on shared genes) in 4/100 splits.

**Model families and weight provenance.** Five closed-set configurations were benchmarked on K = 4 using deterministic GPU/CPU weights: Centroid (L2-normalized class-mean cosine baseline), L2-regularized multinomial logistic regression (LogReg; L-BFGS, C = 1.0, max_iter = 200, balanced class weights), LightGBM (300 trees, learning rate 0.05, 31 leaves, min_child_samples = 20, row/feature subsampling 0.8, balanced class weights, seed 20261222), single-seed ResidualMLP (seed 20261222; 579,462 parameters on 2,000 HVGs: [256, 128] with LayerNorm, SiLU, Dropout 0.2, and a bias-free linear skip 256 → 128 summed with the main projection; AdamW lr = 10⁻³, weight decay 10⁻⁴, batch size 512, 30 epochs, class-weighted cross-entropy), and a 3-seed ResidualMLP probability ensemble (seeds 20261222–20261224). Closed-set Tables 2 and S1–S2 retain the original K = 4 GPU baseline weights; all K = 4 leave-tissue OOD, permutation, leaf, UMI-thinning, FACS-retraining, and converged attribution experiments use deterministic CPU-retrained ResidualMLP weights whose four-study outer-LODO Macro-F1 (0.7086, 0.7151, 0.7405, 0.8869; mean 0.7628) matched the 3-seed GPU reference within 1.0 pp in all 4/4 studies. A two-layer residual variant (four-study closed-set mean 0.7580) is reported alongside ResidualMLP as an architecture control.

**Calibration and selective acceptance.** For every probabilistic classifier on each outer LODO fold, three calibration states were compared at 90% target coverage: in-domain scaling (temperature T ∈ [0.05, 20] fitted by NLL and 90% MSP cutoff τ selected on the 3-fold in-domain inner out-of-fold logits), held-out-study scaling (T ∈ [0.05, 20] and τ selected on inner-LODO held-out-study logits), and uncalibrated with held-out-study cutoff (T = 1, τ selected on the same inner-LODO held-out-study logits). Cells were accepted when calibrated MSP ≥ τ.

### 3.2 Leave-One-Tissue × Leave-One-Study OOD Benchmark and Operating Conventions

To evaluate unseen-tissue rejection under simultaneous laboratory and tissue shift, each study s and each root tissue t were held out together. In K = 4 this yields 24 outer rotations (3 inner-LODO calibration folds each; 72 inner + 24 outer = 96 fits per model family). Every scorer is evaluated under two parallel conventions: (1) **Matched 90% known-tissue acceptance**, setting an oracle per-rotation cutoff on held-out known queries at exact 90.0% known acceptance to isolate ranking separation (unknown rejection rate, selective risk, Endodermis acceptance C_endo, and absolute gap |C_endo − 90%|); and (2) **Locked inner-LODO deployment**, freezing thresholds strictly on inner-LODO training folds without accessing the held-out study to measure realized known acceptance, target deviation MAD (mean |c − 90%|), and deployed unseen-tissue rejection. Primary K = 4 dual gates combined held-out-study MSP with k-nearest-neighbor distance (k = 50 in L2-normalized 128D ResidualMLP penultimate embeddings or raw 50-component PCA space) by splitting the 10% abstention budget on calibration known cells into 5% MSP + 5% kNN (denoted 5+5) or 8% MSP + 2% kNN (denoted 8+2), tested against a pre-specified +10.0 pp matched rejection criterion. Secondary scorers included 128D penultimate Mahalanobis distance (pooled within-class covariance with n − 5 denominator and symmetric pseudoinverse rcond = 10⁻¹²), class-conditional conformal prediction sets (α = 0.10 and 1 − max_c p_c), negative maximum raw logit (−max_c z_c), negative logsumexp energy, Shannon entropy, and two trivial sequencing-depth baselines (detected AGI count and expression fraction).

### 3.3 Positive Controls, UMI Thinning, Multi-Source Label Audit, Attribution, and Ablations

**Synthetic permutations and external leaf controls.** Three count-matrix permutations were applied exclusively to known-tissue cells of each held-out outer study restricted to the fold's 2,000 training HVGs: bi-marginal swaps (8-pass raw integer count swaps preserving exact cell and gene totals), gene-wise column shuffling in log1p(CP10K), and within-cell raw HVG integer shuffling. External cross-organ controls comprised 5,349 wild-type *A. thaliana* leaf cells from GSE167135 / SRP307169 [Lopez-Anido et al., 2021; 1,938 Mesophyll and 3,411 Leaf guard cells across deep ATML1p library SRX10136411 and three shallow TMMp libraries SRX10136412–14]. To decouple depth sensitivity from organ shift, all 52,384 known-root cells underwent binomial UMI thinning to 50%, 25%, and 10% UMI, as well as absolute target medians matching ATML1p mesophyll (2,628 UMI target; realized root thinned median 2,403 UMI), TMMp mesophyll (450 UMI), and pooled TMMp median (442 UMI), evaluated on both all cells and the paired subset retaining ≥ 200 detected AGIs.

**Multi-source label audit and 200-model FACS retraining.** Cell-level scPlantDB annotations were audited against CellBlaster (48,532 matched six-class cells), Shahan et al. (2022) (11,002 matched cells on three reused SRP171040 and SRP173393 libraries), and a cluster-free FACS-sorted bulk reference constructed from 39 sorted root RNA-seq libraries in Li et al. (2016) (PRJNA323955; 13 reporter lines × 3 replicates, excluding WOX5 and SCR). Nine KCl-control ATH1 microarrays in Gifford et al. (2008) (GSE7631: GSM184476–78 E4722 LRC, GSM184485–87 E1001 Epidermis+Cortex, GSM184522–24 WOL Stele) were used exclusively to screen WER-derived LRC markers because GSE7631 lacks Columella and merges populations. Each cell was assigned by 1,120-gene Pearson correlation to the bulk tissue profiles computed on the same single-cell expression matrix; consequently, FACS-retrained closed-set Macro-F1 (200 fits across 4 closed + 96 leave-tissue splits for ResidualMLP and LightGBM) reflects predictability of expression-derived targets and is not directly comparable to scPlantDB closed-set F1.

**Feature attributions and single-category gene ablations.** Unscaled Endodermis scores across all 4,879 reference Endodermis cells were attributed via standardized feature-coefficient products (x · coef for LogReg, signed by coef and weighted by |x · coef| for absolute ranking), native TreeSHAP (`pred_contrib=True`) for LightGBM [Lundberg et al., 2020], and Integrated Gradients [Sundararajan et al., 2017] for ResidualMLP. To resolve 64-step uniform midpoint quadrature non-convergence near the first LayerNorm, we applied the substitution α = t⁴ (dα = 4 t³ dt) with 256-point composite Gauss–Legendre quadrature in float64 from both the zero baseline (4,879 cells) and 50 stratified real training-cell references per outer fold (243,950 paths per MLP architecture; 487,900 paths across ResidualMLP and the two-layer variant), updating 12-test Benjamini–Hochberg FDR hypergeometric enrichment [Benjamini & Hochberg, 1995] against the 6-AGI Shahan et al. (2022) Endodermis panel (AT1G16390, AT1G30750, AT3G54220, AT4G16270, AT5G46600, AT5G57620). Single-category deletions of organellar (120 ATMG/ATCG loci), cytosolic 80S ribosomal (246 loci [Salih et al., 2020]), and bulk protoplasting-induced genes (3,533 loci [Denyer et al., 2019]) were evaluated on LogReg, the two-layer residual MLP variant, and LightGBM against 10 expression-matched random draws (756 fits), 10 training-HVG-matched random controls (120 fits), and 3-seed paired MLP fits (16 fits).

### 3.4 Frozen Nine-Study Evaluation Protocol and Pre-Unblinding Amendment 1 (K = 9)

Prior to any outer-fold model fit or metric evaluation on S_new, the K = 9 evaluation protocol was cryptographically frozen (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 `089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`; 15-file archive `RootCellAI_v2_PREREG_v1.0_EN.zip`, SHA-256 `9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`). Each outer rotation in K = 9 trains on 8 studies (5 known tissues) and calibrates thresholds across 8 inner-LODO folds (each trained on 7 studies), totaling 216 inner + 52 outer + 9 closed splits = 277 splits × 3 models (831 model fits). On S_new (28 primary rotations; 23 rotations where Endodermis is a known class), confirming the primary hypothesis comparing frozen LightGBM −max(raw_logits) against frozen ResidualMLP held-out-study MSP required passing all four criteria simultaneously: (1) equal-study matched-90% unknown rejection gain ≥ +10.0 pp with ≥ 4/5 S_new studies positive; (2) equal-study matched-90% selective risk change ≤ +1.0 pp; (3) tissue-equal matched-90% Endodermis absolute coverage gap change ≤ +2.0 pp across the 23 Endodermis-known rotations; and (4) locked 8-inner-fold deployed known-acceptance MAD ≤ 5.0 pp.

Prior to unblinding any S_new outer evaluation, at fold 113 of 277, Amendment 1 was filed and timestamped via DigiCert RFC 3161 (`2026-12-30 20:28:55 UTC+8`, `12:28:55 UTC`; archive `preregistration/amendment1/amendment1_bundle.zip`, SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`), adding a fifth condition requiring LightGBM −max(raw_logits) to exceed LightGBM held-out-study MSP by strictly more than +3.0 pp on S_new (a margin chosen knowing the K = 4 difference of +6.69 pp). The full K = 9 run executed in a single deterministic process on an AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU workstation after passing a 53/53 forward-versus-reversed blind bitwise parity check on SRP171040 ↔ SRP173393, running CPU LightGBM concurrently with GPU ResidualMLP and float64 L-BFGS LogReg (`sparse64.cu`, whose digest is locked in `identity.json` inside the RFC 3161-timestamped Amendment 1 archive).

## 4. Results

### 4.1 Closed-Set Generalization and Threshold Transfer on the Diagnostic Cohort (K = 4)

Across all 20 study-by-model pairs on identical closed-set cells (Table 2, Figure 2a–c, Supplementary Table S1), 5-fold pooled stratified random splits overstated unseen-study LODO Macro-F1, with per-study drops ranging from +0.073 to +0.254 (+0.260 across all three individual MLP seeds) and four-study equal-mean drops of +0.105 (Centroid, 0.833 → 0.728), +0.167 (LogReg, 0.920 → 0.753), +0.185 (single-seed MLP, 0.940 → 0.755), +0.184 (3-seed MLP ensemble, 0.944 → 0.760), and +0.191 (LightGBM, 0.955 → 0.764). Roughly 71% of LightGBM's random-split advantage over Centroid vanished on unseen studies (+0.122 → +0.036). Errors concentrated in bidirectional Columella ↔ LRC confusion whose dominant direction reversed between SRP171040 (78% Columella → LRC in single-seed MLP, 82% in LightGBM) and SRP173393 (65% LRC → Columella in single-seed MLP, 77% in LightGBM; Figure 3a, Supplementary Figure S1), while Centroid led unseen-study Endodermis F1 (0.90 vs. 0.82–0.84; Figure 3b–c).

![Figure 2: Pooled random splits vs. unseen-study (LODO) Macro-F1, paired drop, and per-class F1](../figures/fig2_rq1_generalization.png)

| Model (K = 4 closed-set baseline) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | In-domain |c−0.90| (pp) | Held-out |c−0.90| (pp) | Uncal. |c−0.90| (pp) | Held-out − In-dom. Endo gap (pp) | Held-out − In-dom. Risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| Single-seed MLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.26 | +3.0 |
| MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.90 | +3.2 |

![Figure 3: Single-seed MLP four-study LODO confusion matrices and Endodermis AP/F1 comparison](../figures/fig3_confusion_pr.png)

Under 90%-target MSP threshold transfer (Figure 4, Figure 5, Supplementary Table S2), comparing in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs separated two mechanisms: selecting the cutoff on held-out training studies stabilized coverage (cutting single-seed MLP mean |c − 0.90| from 7.7 pp under in-domain scaling to 2.4 pp with held-out-study scaling and 2.2 pp without temperature scaling; 51–66 equal-budget cell swaps per study, < 0.75%), whereas held-out-study temperature scaling specifically improved probability calibration (reducing single-seed MLP NLL from 1.66 uncalibrated and 0.79 in-domain to 0.63, and 15-bin ECE from 0.166 and 0.130 to 0.075), while leaving study-specific Endodermis coverage gaps (−8.8 to +6.5 pp) unresolved.

![Figure 4: Reliability diagrams and four-model NLL, ECE, and Brier comparison](../figures/fig4_calibration_reliability.png)

![Figure 5: Selective risk-coverage trajectories, deviation and Endodermis gap, and threshold switches](../figures/fig5_rq2_selective_transfer.png)

### 4.2 Unseen-Tissue Rejection Failure and Scorer Contrasts (K = 4)

Across 24 leave-one-tissue × leave-one-study rotations on CPU-retrained ResidualMLP (Table 3, Figure 6a–b), held-out-study calibrated ResidualMLP MSP rejected only 30.66% of unseen root tissue cells at matched 90% known acceptance (69.34% misaccepted as known tissues; study means 23.61%–37.81%) and 26.09% under locked deployment (91.46% realized known acceptance, MAD 2.40 pp). Pre-specified L2-kNN + MSP dual gates did not meet the pre-specified +10.0 pp criterion: ResidualMLP 5+5 and 8+2 gained only +1.07 pp (31.72%, 4/4 studies positive, risk −0.13 pp, Endodermis abs. gap +0.38 pp, deployed MAD 2.32 pp) and +2.84 pp (33.50%, 4/4 positive, risk −0.21 pp, Endodermis abs. gap +0.68 pp, deployed MAD 2.35 pp, deployed rejection 29.61%). The two-layer residual architecture control confirmed the same result (MSP 31.22% / 26.99%; 5+5 +0.46 pp; 8+2 +1.58 pp).

![Figure 6: Cross-study leave-tissue OOD rejection benchmark, dual conventions, 2x2 distance grid, and subgroups](../figures/fig6_ood_rejection_benchmark.png)

| Model & OOD scorer (24 rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. own MSP (pp) | Δ vs. ResidualMLP MSP (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ResidualMLP MSP (held-out scaling) | Baseline | 0.729 | 30.66 | +0.00 | +0.00 | 91.46 | 2.40 | 26.09 | Reference |
| ResidualMLP L2-kNN + MSP (5+5) | Primary gate | 0.734 | 31.72 | +1.07 | +1.07 | 91.32 | 2.32 | 27.08 | Below +10 pp |
| ResidualMLP L2-kNN + MSP (8+2) | Primary gate | 0.740 | 33.50 | +2.84 | +2.84 | 91.05 | 2.35 | 29.61 | Below +10 pp |
| 2-layer residual variant MSP | Arch. baseline | 0.750 | 31.22 | +0.00 | +0.56 | 90.80 | 2.61 | 26.99 | Reference |
| 2-layer residual L2-kNN + MSP (5+5) | Arch. control | 0.741 | 31.68 | +0.46 | +1.02 | 90.71 | 2.58 | 27.74 | Below +10 pp |
| 2-layer residual L2-kNN + MSP (8+2) | Arch. control | 0.743 | 32.80 | +1.58 | +2.14 | 90.32 | 2.55 | 30.16 | Below +10 pp |
| ResidualMLP Mahalanobis (128D) | Secondary* | 0.791 | 45.42 | +14.77 | +14.77 | 92.91 | 3.96 | 34.63 | Not promoted* |
| ResidualMLP conformal 1-max p | Secondary | 0.730 | 33.49 | +2.83 | +2.83 | 93.08 | 3.91 | 22.80 | — |
| LogReg MSP (held-out scaling) | Aux. baseline | 0.755 | 34.28 | +0.00 | +3.62 | 93.16 | 3.27 | 24.26 | Reference |
| LogReg PCA50 + MSP (5+5) | Aux. gate | 0.704 | 31.73 | −2.55 | +1.07 | 94.53 | 4.87 | 19.51 | Below +10 pp |
| LightGBM MSP (held-out scaling) | Aux. baseline | 0.798 | 47.48 | +0.00 | +16.83 | 87.44 | 4.10 | 51.03 | Reference |
| LightGBM PCA50 + MSP (5+5) | Aux. gate | 0.758 | 43.62 | −3.86 | +12.96 | 90.98 | 3.78 | 41.54 | Below +10 pp |
| LightGBM PCA50 + MSP (8+2) | Aux. gate | 0.738 | 38.23 | −9.26 | +7.57 | 92.75 | 3.95 | 31.39 | Below +10 pp |
| LightGBM -max(raw_logits) | Exploratory** | 0.790 | 54.17 | +6.69 | +23.51 | 89.71 | 3.01 | 55.24 | Tested at K=9** |
| LightGBM -logsumexp | Exploratory | 0.790 | 54.84 | +7.35 | +24.18 | 91.41 | 2.33 | 51.43 | — |
| LightGBM Shannon entropy | Exploratory | 0.812 | 54.01 | +6.52 | +23.35 | 86.87 | 4.85 | 59.55 | — |

*Notes on Table 3:* \* ResidualMLP Mahalanobis was pre-specified as a secondary diagnostic score; under locked deployment its gain over MSP shrank from +14.77 pp (45.42%) to +8.53 pp (34.63%) as known coverage drifted to 92.91%, and its matched Endodermis absolute coverage gap widened by +2.32 pp (> 2.0 pp), so it was not promoted. \*\* LightGBM −max(raw_logits) emerged during exploratory screening (54.17% / 55.24% rejection, +23.51 pp matched gain over ResidualMLP MSP, deployed known acceptance 89.71%, MAD 3.01 pp) and was locked for independent K = 9 testing (Section 4.6).

**2×2 representation grid, conformal sets, and tissue routing (Figure 6c–d, Supplementary Table S3).** Across all eight dual-gate combinations of MLP 128D vs. PCA50 and Raw vs. L2 normalization on ResidualMLP, matched gains never exceeded +3.87 pp (MLP 128D Raw 8+2 at 34.52% / 30.65%). Standalone MLP 128D kNN reached 38.64% / 33.05% (Raw) and 38.09% / 32.07% (L2), whereas PCA50 gates suffered severe cross-study scale drift under deployment (16.45% Raw 8+2 and 16.15% L2 8+2 on ResidualMLP; on LightGBM, PCA50 + MSP 5+5 and 8+2 reduced matched rejection by −3.86 and −9.26 pp [43.62% and 38.23% vs. 47.48%] and reduced deployed rejection by −9.49 and −19.64 pp [41.54% and 31.39% vs. 51.03%]). Class-conditional conformal sets at α = 0.10 produced empty-set rejection on only 0.10%–1.41% of unseen-tissue cells across all four models (expanding set size instead), while 1 − max_c p_c gained +2.83 pp matched on ResidualMLP (33.49%) but dropped −3.29 pp under deployment (22.80% at 93.08% known coverage). Stratifying held-out tissues into the four non-root-cap tissues (Cortex, Endodermis, Epidermis, Stele) versus the root-cap pair (Columella, LRC; Figure 6d) showed stronger matched rejection on the four non-root-cap tissues (34.05% vs. 23.86% on ResidualMLP MSP; 63.84% vs. 34.83% on LightGBM −max(raw_logits)), as misaccepted unseen Columella cells routed predominantly to LRC, unseen LRC routed to Columella and Epidermis, and unseen Cortex or Endodermis routed to adjacent ground tissues.

### 4.3 Positive Controls, Leaf Depth Confounding, and Known-Root UMI Thinning

Evaluating synthetic count permutations and external GSE167135 leaf cells in both operating conventions (Table 4, Figure 7a–b, Supplementary Table S4) exposed both a permutation-control failure and strong within-study depth confounding. On bi-marginal permutations preserving cell and gene count totals, ResidualMLP MSP rejected 30.90% / 26.15% (matching real held-out root tissues at 30.66% / 26.09%), while both LightGBM −max(raw_logits) (41.3% matched vs. 54.2% real unseen root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected *fewer* bi-marginal permutations than real unseen root tissues; rejection rose sharply only when within-cell HVG co-expression was destroyed (49.99% / 43.03% for ResidualMLP MSP; 84.92% / 84.45% for LightGBM −max(raw_logits)). On GSE167135 leaf cells (1,938 Mesophyll and 3,411 Leaf guard cells), ResidualMLP MSP rejected 28.16% / 23.84% of mesophyll and 48.78% / 41.52% of guard cells (LightGBM MSP: 57.40% / 57.38% and 82.34% / 83.71%; LightGBM −max(raw_logits): 89.15% / 89.01% and 93.72% / 92.91%). However, GSE167135 is heavily depth-confounded across reporter libraries: the trivial Detected AGIs baseline alone rejected 58.37% matched / 58.27% deployed of guard cells (20.37% / 16.81% on mesophyll), jumping from 2.90% deployed guard-cell rejection in deep ATML1p (SRX10136411, median 5,409 guard / 2,628 mesophyll UMI) to 92.71%–96.42% across the three shallow TMMp libraries (SRX10136412–14, median 473–510 guard / 406–475 mesophyll UMI; Figure 7b). Because GSE167135 is a single external study, organ, study, reporter line, and sequencing depth remain confounded.

![Figure 7: Permutations, GSE167135 leaf depth confounding, known-root UMI thinning, and multi-source label audit](../figures/fig7_controls_depth_labels.png)

| Model & scorer (Matched 90% / Deployed %) | Held-out Root | Bi-marg. Perm. | Gene Perm. | Cell Perm. | Leaf Mesophyll | Leaf Guard Cell |
|---|---:|---:|---:|---:|---:|---:|
| ResidualMLP MSP | 30.7 / 26.1 | 30.9 / 26.2 | 33.1 / 28.1 | 50.0 / 43.0 | 28.2 / 23.8 | 48.8 / 41.5 |
| ResidualMLP L2-kNN + MSP (8+2) | 33.5 / 29.6 | 33.0 / 29.6 | 35.2 / 31.7 | 57.7 / 52.5 | 28.5 / 25.6 | 55.7 / 49.7 |
| ResidualMLP Mahalanobis | 45.4 / 34.6 | 39.3 / 29.1 | 42.1 / 32.0 | 71.3 / 59.2 | 26.6 / 18.8 | 69.0 / 54.8 |
| LogReg MSP | 34.3 / 24.3 | 39.6 / 29.6 | 47.5 / 35.6 | 46.5 / 33.7 | 40.4 / 30.1 | 56.6 / 43.2 |
| LightGBM MSP | 47.5 / 51.0 | 36.1 / 40.7 | 52.7 / 57.8 | 68.6 / 71.5 | 57.4 / 57.4 | 82.3 / 83.7 |
| LightGBM -max(raw_logits) | 54.2 / 55.2 | 41.3 / 40.9 | 51.4 / 50.4 | 84.9 / 84.5 | 89.1 / 89.0 | 93.7 / 92.9 |
| Trivial: Detected AGIs | 11.0 / 11.9 | 10.0 / 11.4 | 4.1 / 5.8 | 10.0 / 11.4 | 20.4 / 16.8 | 58.4 / 58.3 |

**Known-root binomial UMI thinning (Table 5, Figure 7c).** Thinning all 52,384 known-root cells directly measured false rejection induced by depth loss under locked deployment cutoffs. At 10% UMI retention (42.70% equal-study secondary QC failure < 200 genes), LightGBM −max(raw_logits) deployed false rejection drifted by +20.91 pp (10.29% → 31.20%) across all cells and +7.22 pp (8.49% → 15.71%) on the paired QC-retained subset (ResidualMLP MSP: +5.15 pp all / +2.51 pp QC-retained), confirming that unnormalized tree logits are sensitive to depth attenuation. Conversely, at TMMp mesophyll median depth (450 UMI, 0.21% QC failure; pooled 442 UMI, 0.24% QC failure), LightGBM −max(raw_logits) rejected 19.47% (450 UMI) and 19.63% (442 UMI) of thinned root cells—72.85 pp below its 92.31% deployed rejection on same-depth TMMp leaf mesophyll (n = 155 cells across the three TMMp libraries: 46 + 63 + 46)—showing that cross-organ mesophyll rejection is not driven by UMI depth alone.

| Binomial UMI thinning level (n = 52,384 root) | Equal-study <200 AGI fail | ResidualMLP MSP All (Δ pp) | ResidualMLP MSP QC≥200 (base → thin, Δ pp) | LGBM max-logit All (Δ pp) | LGBM max-logit QC≥200 (base → thin, Δ pp) |
|---|---:|---:|---:|---:|---:|
| 100% UMI (unthinned) | 0.00% | 8.54% (+0.00) | 8.54% (+0.00) | 10.29% (+0.00) | 10.29% (+0.00) |
| 50% binomial UMI | 0.28% | 9.23% (+0.69) | 8.55% → 9.24% (+0.69) | 13.02% (+2.73) | 10.29% → 13.01% (+2.72) |
| 25% binomial UMI | 14.51% | 10.71% (+2.17) | 8.04% → 9.60% (+1.56) | 18.55% (+8.26) | 9.38% → 15.06% (+5.68) |
| 10% binomial UMI | 42.70% | 13.69% (+5.15) | 6.83% → 9.35% (+2.51) | 31.20% (+20.91) | 8.49% → 15.71% (+7.22) |
| ATML1p target (2,628 UMI; med. 2,403) | 0.00% | 8.90% (+0.36) | 8.54% → 8.90% (+0.36) | 10.90% (+0.61) | 10.29% → 10.90% (+0.61) |
| TMMp target (450 UMI) | 0.21% | 11.81% (+3.28) | 8.56% → 11.84% (+3.28) | 19.47% (+9.17) | 10.32% → 19.51% (+9.19) |
| Pooled TMMp median (442 UMI) | 0.24% | 11.80% (+3.27) | 8.56% → 11.83% (+3.27) | 19.63% (+9.34) | 10.32% → 19.68% (+9.36) |

### 4.4 Multi-Source Label Independence Audit and 200-Model FACS Retraining

Cell-level concordance auditing across external annotation sources (Table 6, Figure 7d) established three findings: (1) CellBlaster is non-independent of scPlantDB, agreeing on 100.00% (κ = 1.000) of all 48,532 shared six-class cells (49,679/49,679 extended cells); (2) Shahan et al. (2022) agrees on 87.75% (κ = 0.845) of 11,002 shared six-class cells across three reused SRP171040 and SRP173393 libraries, with disagreement concentrated in Columella → LRC (57.03%) and overlap skewed toward deeper cells (matched median 11,205.5 UMI vs. 1,533 UMI unmatched); and (3) cluster-free FACS bulk projections (PRJNA323955 + GSE7631 LRC screen) agree with scPlantDB on 60.42% (κ = 0.524) of all 52,384 cells, driven primarily by root-cap boundary reassignment (58.02% of scPlantDB Columella assigned to FACS LRC).

| Label source & training scope | Shared 6-class n | Concordance (%) | Cohen's κ | ResidualMLP F1 | LightGBM F1 | Matched-90% OOD Δ vs. ResidualMLP MSP | Deployed Known Acc. MAD |
|---|---:|---:|---:|---:|---:|---|---|
| scPlantDB (K = 4 CPU baseline) | 52,384 | 100.00% | 1.000 | 0.763 | 0.763 | MLP 8+2: +2.84 pp; LGBM max-logit: +23.51 pp | MLP 8+2: 2.35 pp; LGBM: 3.01 pp |
| CellBlaster vs. scPlantDB (shared origin) | 48,532 | 100.00% | 1.000 | 0.769 | 0.768 | Identical to scPlantDB on shared cells | Non-independent source |
| Shahan 2022 vs. scPlantDB (3 reused libs) | 11,002 | 87.75% | 0.845 | 0.755 | 0.768 | Fixed-weight subset check (K = 2) | High-UMI subset (11.2k med.) |
| FACS reference (fixed scPlantDB weights) | 52,384 | 60.42% | 0.524 | 0.554 | 0.554 | MLP 5+5 / 8+2: +0.61 / +1.81; LGBM: +16.13 pp | MLP 8+2: 2.81 pp; LGBM: 5.47 pp |
| **FACS reference (200-model full retrain)** | **52,384** | **60.42%** | **0.524** | **0.854** | **0.879** | **MLP 5+5 / 8+2: +1.94 / +3.75; LGBM: +13.59 pp** | **MLP 8+2: 5.34 pp (>5); LGBM: 7.86 pp (>5)** |

Full 200-model retraining under FACS labels yielded closed-set LODO Macro-F1 of 0.854 (ResidualMLP) and 0.879 (LightGBM) on these expression-projected targets. Primary OOD ordering persisted while revealing deployment instability in both model families: FACS-retrained ResidualMLP dual gates remained below the +10 pp criterion (+1.94 pp for 5+5, +3.75 pp for 8+2, 3/4 studies positive), with ResidualMLP 8+2 breaching the 5.0 pp deployment MAD limit (5.34 pp > 5.0 pp). FACS-retrained LightGBM −max(raw_logits) retained a +13.59 pp matched-90% gain over FACS-retrained ResidualMLP MSP (4/4 positive, +12.33 to +14.81 pp, selective risk −1.17 pp, Endodermis gap +0.01 pp), while its locked deployment MAD rose to 7.86 pp (> 5.0 pp) due to cross-study logit scale drift.

### 4.5 Single-Category Gene Ablations and Converged Neural Attributions

**Single-category gene ablations and HVG-matched controls (Table 7, Figure 8c–d).** Auditing HVG overlap across all 33 K = 4 splits showed that organellar genes (120 loci) entered 0 training HVGs in all 33/33 splits, cytosolic 80S ribosomal genes (246 loci) entered 0–27 HVGs (1, 17, 20, 17 on outer LODO folds), and Denyer bulk protoplasting-induced genes (3,533 loci) entered 460–597 HVGs (554, 496, 490, 540), establishing that feature replacement in the 3,873-gene union ablation was driven almost entirely by protoplasting-induced genes. Across single-category deletions (756 fits), 10 training-HVG-matched random controls (120 fits), and 3-seed paired MLP fits (16 fits) evaluated on LogReg, the two-layer residual MLP variant (baseline 0.758), and LightGBM, deleting protoplasting-induced genes outperformed all 10/10 HVG-matched random deletions of identical HVG footprint (+1.48 pp on the two-layer MLP variant, +1.15 pp on LogReg, +0.94 pp on LightGBM; rank 1/11 in every model). Relative to the unablated baseline, however, deleting protoplasting-induced genes lowered LODO Macro-F1 on LogReg (−0.91 pp) and on the two-layer MLP variant (−0.41 pp primary seed; −0.26 pp 3-seed study-equal mean, 2 studies up and 2 down), and increased LightGBM by +0.41 pp (beating both full and matched random mean in only 2/4 studies). Thus deleting protoplasting-induced genes does not consistently improve cross-study closed-set transfer over full features.

![Figure 8: MLP IG quadrature convergence, 487,900 real-reference paths, HVG hit decomposition, and HVG-matched controls](../figures/fig8_ig_ablation_corrections.png)

| Model (K = 4 equal-study LODO Macro-F1) | Full F1 | Del. Organellar Δ (net) | Del. Ribosomal Δ (net) | Del. Protoplasting Δ (pp) | HVG-Matched Rand Δ (pp) | Protoplast. − Rand (rank) | > Full & Rand Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg | 0.753 | −0.01 (net +0.02) | −0.32 (net +0.15) | −0.91 | −2.07 | +1.15 (rank 1/11) | 2/4 studies |
| 2-layer residual variant (0.758) | 0.758 | +0.38 (net +0.83) | −0.51 (net +0.10) | −0.41 | −1.89 | +1.48 (rank 1/11) | 2/4 studies |
| LightGBM | 0.763 | +0.01 (net +0.14) | −0.16 (net −0.04) | +0.41 | −0.53 | +0.94 (rank 1/11) | 2/4 studies |

**Converged Integrated Gradients and updated marker enrichment (Figure 8a–b, Supplementary Tables S5–S6).** Along the zero-baseline segment, the initial 1% of path length (α ≤ 0.01) carried a median 71.53% of total Endodermis-logit variation across all 4,879 Endodermis cells (64.45% on the two-layer variant) due to rapid rescaling near the origin in the first LayerNorm, causing 64-point uniform midpoint quadrature to fail (ResidualMLP protocol relative residual median 0.1554, P95 0.6722, 3,814/4,879 cells ≥ 5%). Applying α = t⁴ with 256-point composite Gauss–Legendre float64 quadrature lowered ResidualMLP zero-baseline protocol residual P95 to 2.17 × 10⁻¹⁵ across all 4,879 cells (median 3.57 × 10⁻¹⁶, unfloored P95 2.20 × 10⁻¹⁵, 0/4,879 cells ≥ 5%; native float32 endpoint check P95 3.81 × 10⁻⁷; two-layer variant float64 P95 1.89 × 10⁻¹³; native LightGBM TreeSHAP exact within 1.0 × 10⁻¹¹). Switching from the zero baseline to 50 stratified real training-cell references per outer fold (243,950 ResidualMLP paths; 487,900 paths across both MLP variants) reduced early α ≤ 0.01 variation from 71.53% to 0.39% (an effect of baseline choice rather than quadrature) and yielded ResidualMLP path protocol residual P95 9.52 × 10⁻¹⁶. Across the 2,494-gene four-study HVG union on ResidualMLP, zero-baseline and real-reference rankings correlated at Spearman ρ = 0.915 (mean |IG|), 0.854 (max(IG, 0)), 0.921 (path magnitude), and 0.601 (signed mean IG), sharing 40/50 Top-50 loci (Jaccard 0.667). Re-evaluating the 12 primary BH-FDR hypergeometric enrichment tests against the 6-AGI Shahan et al. (2022) panel (Supplementary Table S6) updated SRP171040 ResidualMLP from unconverged 64-step 1/50 (AT1G16390, p = 0.0964, q = 0.129) to 2/50 (AT1G16390, AT5G57620, p = 0.00356, q = 0.00610 ≤ 0.05) under both converged zero-baseline and 50-real-reference IG (SRP182008: 0/50 zero vs. 1/50 [AT5G57620, q = 0.119] on real references), increasing significant tests from 6/12 to 7/12. Numerical path conservation and baseline stability quantify model sensitivity and do not establish biological causality.

### 4.6 Nine-Study Frozen-Protocol Validation and Amendment 1 Outcome (K = 9)

Evaluating the frozen LightGBM −max(raw_logits) versus ResidualMLP held-out-study MSP contrast across all five held-out expansion studies (S_new: 208,755 six-class cells, 28 primary rotations, 23 rotations where Endodermis is a known class; Table 8, Figure 9a–c, Supplementary Table S7) resulted in an **unconfirmed** primary hypothesis: three of the four pre-specified criteria passed, while the Endodermis absolute coverage gap exceeded the 2 pp upper bound:

1. **Matched-90% unseen-tissue rejection gain (Pass):** LightGBM −max(raw_logits) reached 76.17% versus 59.77% for ResidualMLP MSP, a gain of **+16.392 pp** (gate ≥ +10.0 pp) with positive gains in **5/5** studies (gate ≥ 4/5): Jean-Baptiste +8.587, Shulse +15.815, Shahan +17.049, Gala +17.395, and Nolan +23.114 pp (Figure 9a).
2. **Matched-90% known-class selective risk change (Pass):** Equal-study selective risk changed by **−0.240 pp** (gate ≤ +1.0 pp; per-study +0.072, +0.013, −0.231, −0.823, and −0.233 pp).
3. **Matched-90% Endodermis absolute coverage gap change (Fail — exceeds 2 pp upper bound):** Across the 23 Endodermis-known rotations (tissue-equal mean across the five non-Endodermis held tissues), the absolute coverage gap |C_endo − 90%| increased by **+2.017 pp** (gate ≤ +2.0 pp; secondary study-equal nesting +2.062 pp; per-study +2.707, +3.194, +2.889, −1.714, and +3.233 pp). As a post-hoc descriptive check, this excess did not stem from over-rejection of Endodermis cells: LightGBM −max(raw_logits) accepted more than 90% of Endodermis cells in 22/23 rotations (unweighted mean 95.53%, range 88.29%–99.60%, versus 20/23 rotations and mean 92.90% for ResidualMLP MSP), widening the two-sided absolute distance |C_endo − 90%|.
4. **Locked 8-inner-fold deployment known-acceptance MAD (Pass):** Realized deployment MAD for LightGBM −max(raw_logits) was **4.640 pp** (gate ≤ 5.0 pp; per-study 7.656, 2.140, 5.499, 2.919, and 4.987 pp; deployed rejection 70.87% vs. 43.49% for ResidualMLP MSP).

![Figure 9: Nine-study K=9 validation gains, two-order decomposition, confirmatory criteria, and 9-study closed-set LODO F1](../figures/fig9_k9_validation.png)

| Pre-specified K = 9 Criterion (S_new, 28 rotations) | Threshold | Observed | Status |
|---|---:|---:|---|
| C1: Matched-90% unseen-tissue rejection gain | ≥ +10.0 pp & ≥ 4/5 pos. | +16.392 pp (5/5 pos.) | Pass |
| C2: Matched-90% known selective risk Δ | ≤ +1.0 pp | −0.240 pp | Pass |
| C3: Matched-90% Endodermis abs. gap Δ (23 rot.) | ≤ +2.0 pp | +2.017 pp | **Fail (> 2 pp)** |
| C4: Locked 8-inner-fold deployment MAD | ≤ 5.0 pp | 4.640 pp | Pass |
| Amendment 1: LGBM max-logit − LGBM MSP (pre-unblinding) | > +3.0 pp | +4.875 pp (5/5 pos.) | Pass* |
| **Overall Confirmatory Verdict (v1.0 & Amended)** | **All criteria simultaneously** | **3/4 v1.0 (+ Amend. 1)** | **Unconfirmed** |

**Amendment 1 and descriptive two-order decomposition (Figure 9b).** Under pre-unblinding Amendment 1 (fold 113/277; DigiCert RFC 3161 timestamp 2026-12-30 20:28:55 UTC+8; archive SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`), LightGBM −max(raw_logits) exceeded LightGBM held-out-study MSP by **+4.875 pp** (5/5 studies positive: +0.376 to +8.728 pp), exceeding the 3.0 pp margin alone while leaving the overall verdict **unconfirmed**. Descriptively decomposing the total +16.392 pp contrast under both factor orderings—using ResidualMLP −max(raw_logits) from the secondary scorer table for the reverse order—yielded +11.517 pp (model shift: LightGBM MSP minus ResidualMLP MSP) plus +4.875 pp (score shift: LightGBM max-logit minus LightGBM MSP) in Order 1, versus +1.328 pp (score shift: ResidualMLP max-logit minus ResidualMLP MSP) plus +15.065 pp (model shift: LightGBM max-logit minus ResidualMLP max-logit) in Order 2. Under both orderings, switching model family accounts for the majority of the matched-90% rejection gain, while replacing MSP with negative maximum raw logit adds a smaller positive increment in all five studies, with a positive model-by-score interaction (+3.548 pp).

**Pre-specified sensitivity analyses, secondary scorers, and nine-study closed-set LODO (Supplementary Tables S7–S9).** None of the four sensitivity analyses alter the unconfirmed primary verdict: (1) laboratory-cluster weighting (K_cluster = 4, assigning half weight each to SRP267870 and SRP394711) yielded +15.470 pp gain, −0.242 pp risk, +1.702 pp Endodermis gap, and 4.490 pp MAD; (2) 10x-only restriction (K = 4, excluding Drop-seq SRP169576) yielded +16.536 pp gain, −0.304 pp risk, +1.673 pp Endodermis gap, and 5.265 pp MAD (> 5.0 pp); (3) within SRP169576, matched / deployed rejection was 67.83% / 70.49% (1% sucrose A–C, 13,807 cells) and 70.36% / 72.03% (no sucrose D–J, 8,940 cells) for LightGBM −max(raw_logits) versus 52.19% / 46.57% and 55.10% / 46.42% for ResidualMLP MSP; and (4) on author COPILOT barcode subsets, LightGBM −max(raw_logits) achieved 74.22% / 65.53% on SRP267870 (79,274/115,344 six-class cells; vs. 57.38% / 35.04% ResidualMLP MSP) and 73.66% / 57.17% on SRP394711 (28,905/54,421 six-class cells; vs. 52.37% / 32.00%). Across all 21 secondary model × scorer rows on S_new (Supplementary Table S8), LightGBM energy matched LightGBM max-logit (76.59% / 71.71%, AUROC 0.896), ResidualMLP Mahalanobis reached 75.87% matched (AUROC 0.915) but shrank to 61.17% deployed (94.70% known coverage), ResidualMLP 8+2 reached 70.46% / 57.95%, LogReg max-logit reached 69.01% / 70.36%, and trivial baselines remained near chance (detected AGIs 10.07% / 16.16%). Non-root-cap versus root-cap rejection on S_new mirrored K = 4 (87.18% vs. 43.67% matched for LightGBM max-logit; 64.12% vs. 42.00% for ResidualMLP MSP). In nine-study closed-set LODO (trained on 8 studies per fold; Figure 9d, Supplementary Table S9), LightGBM led or tied ResidualMLP across 8 of 9 studies (6-class Macro-F1 0.763–0.938 on 6-class studies; 0.653 on 4-class SRP166333, where 4-present-class Macro-F1 reached 0.979).

## 5. Discussion and Limitations

Across both the four-study diagnostic cohort and the nine-study frozen-protocol evaluation, *Arabidopsis thaliana* root single-cell annotation reveals a sharp gap between closed-set classification and open-set reliability. Adding four training studies raised closed-set LODO Macro-F1 substantially on every S_old study (e.g., LightGBM rising from 0.764 mean at K = 4 to 0.803–0.894 at K = 9 and reaching 0.884–0.938 on six-class S_new studies), confirming that broader laboratory diversity narrows closed-set domain shift. Yet even with eight training studies, the primary K = 9 confirmatory hypothesis was **unconfirmed**: LightGBM −max(raw_logits) delivered a large, consistent unseen-tissue rejection gain (+16.392 pp across 5/5 studies) without inflating selective risk (−0.240 pp) and met the 5 pp deployment MAD criterion (4.640 pp), but widened the two-sided Endodermis absolute coverage gap by +2.017 pp (> 2 pp upper bound) because Endodermis cells were accepted at higher rates than the 90% overall target (22/23 rotations above 90%, mean 95.53%). Simultaneously, LightGBM −max(raw_logits) exhibited substantial false-rejection sensitivity under 10% UMI thinning (+20.91 pp) and breached deployment MAD under 10x-only restriction (5.265 pp) and FACS retraining (7.86 pp), showing that unnormalized raw logit cutoffs do not guarantee uniform class-level coverage across heterogeneous protocols.

Five methodological boundaries govern interpretation of these results:

1. **Taxonomic and organ scope:** All primary analyses evaluate *Arabidopsis thaliana* root droplet scRNA-seq across six major tissues using existing public datasets; results should not be extrapolated to other plant organs, nuclei assays, or non-model species without direct benchmarking.
2. **Permutation-control failure:** On bi-marginal count permutations preserving cell and gene totals, both LightGBM −max(raw_logits) (41.3% matched vs. 54.2% real unseen root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected fewer permuted cells than real held-out root tissues. High rejection on held-out tissues therefore does not guarantee rejection of structure-disrupted count profiles that preserve marginal totals.
3. **Annotation provenance and single-study leaf confounding:** CellBlaster shares 100.00% identity with scPlantDB on overlapping cells, while cluster-free FACS bulk projections diverge on 39.58% of cells (mostly along the continuous Columella ↔ LRC boundary). In external GSE167135 leaf controls, organ, study, reporter line, and sequencing depth are inseparable (58.27% deployed guard-cell rejection from Detected AGIs alone).
4. **Hardware environment, single neural seed, and cross-host numerical diagnostics:** LightGBM and convex L-BFGS LogReg are deterministic given fixed training data; only ResidualMLP uses random weight initialization (single fixed seed 20261222 in K = 9, where K = 4 three-seed LODO Macro-F1 SD was 0.26 pp < 0.3 pp), and the primary K = 9 evaluation ran on a single target hardware environment (AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU). Cross-host diagnostics comparing CPU and RTX 5060 GPU executions on the blind AB inner fold (202,079 training cells, 28,381 query cells) confirmed that L-BFGS LogReg optimized the same C = 1 objective to gtol < 10⁻⁴ (9.61 × 10⁻⁵ vs. 9.82 × 10⁻⁵) with 99.32% class agreement and max-logit Spearman 0.9998, while minor stopping-point differences shifted individual raw logits by up to 7.28 (median uncalibrated MSP difference 1.32 × 10⁻⁶, P95 3.50 pp, max 25.95 pp); for secondary ResidualMLP Mahalanobis, inversion of the near-singular covariance matrix amplified cross-host floating-point differences (precision matrix max element difference 314.78, query distance Spearman 0.9416, median relative difference 11.28%).
5. **Non-causal feature attributions:** Exact float64 path conservation (2.17 × 10⁻¹⁵ P95) and zero- versus real-reference ranking stability (ρ = 0.915 / 0.601) establish numerical fidelity of model sensitivity rather than wet-lab causal mechanism.

## 6. Declarations: Data Availability, Code Availability, Funding, and Competing Interests

**Data availability.** All underlying *A. thaliana* sequencing datasets are publicly available from NCBI SRA/GEO—K = 4 diagnostic studies: SRP171040 / GSE123013, SRP173393 / GSE123818, SRP182008 / PRJNA517021, SRP235541 / GSE141730; external leaf control: SRP307169 / GSE167135; FACS bulk references: PRJNA323955 and GSE7631; K = 9 expansion studies: SRP166333 / GSE121619, SRP169576 / GSE122687, SRP267870 / GSE152766, SRP285817 / GSE158761, SRP394711 / GSE212230—with harmonized single-cell H5AD matrices distributed by scPlantDB (https://biobigdata.nju.edu.cn/scplantdb) [He et al., 2024]. In accordance with source data governance, no raw expression matrices, fitted weights, or cell-level prediction/label tables are redistributed (see `DATA.md` and `LICENSE`).

**Code availability and prior archive.** Analysis code, aggregate summary tables (`results/gate0..gate4/`, `results/v2/`, `results/k9/`), the frozen K = 9 protocol (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 `089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`; `preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`, SHA-256 `9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`), the RFC 3161-timestamped Amendment 1 package (`preregistration/amendment1/amendment1_bundle.zip`, SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`), deterministic figure/report build scripts (`scripts/make_figures.py`, `scripts/build_report.py`), and verification suites (`scripts/check_release.py`, `tests/`) are publicly available under the MIT License at https://github.com/Mu0531/RootCellAI (release tag `v2.0.0`; prior `original-release` tag preserved). The prior version 1 preprint (*Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation*) is available on Research Square (DOI: https://doi.org/10.21203/rs.3.rs-12240588/v1) and archived on Zenodo (DOI: https://doi.org/10.5281/zenodo.25632035); the `v2.0.0` archival package is submitted concurrently to Zenodo.

**Funding.** This research received no external funding.

**Competing interests.** The author declares no competing interests.

## References

1. Ryu, K. H., Huang, L., Kang, H. M., & Schiefelbein, J. (2019). Single-cell RNA sequencing resolves molecular relationships among individual plant cells. Plant Physiology, 179(4), 1444–1456. DOI: 10.1104/pp.18.01482 (SRP171040 / GSE123013).
2. Denyer, T., Ma, X., Klesen, S., Scacchi, E., Nieselt, K., & Timmermans, M. C. P. (2019). Spatiotemporal developmental trajectories in the Arabidopsis root revealed using high-throughput single-cell RNA sequencing. Developmental Cell, 48(6), 840–852.e5. DOI: 10.1016/j.devcel.2019.02.022 (SRP173393 / GSE123818).
3. Zhang, T.-Q., Xu, Z.-G., Shang, G.-D., & Wang, J.-W. (2019). A single-cell RNA sequencing profiles the developmental landscape of Arabidopsis root. Molecular Plant, 12(5), 648–660. DOI: 10.1016/j.molp.2019.04.004 (SRP182008 / PRJNA517021).
4. Wendrich, J. R., Yang, B., Vandamme, N., Verstaen, K., Smet, W., Van de Velde, C., et al. (2020). Vascular transcription factors guide plant epidermal responses to limiting phosphate conditions. Science, 370(6518), eaay4970. DOI: 10.1126/science.aay4970 (SRP235541 / GSE141730).
5. Graeff, M., Rana, S., Wendrich, J. R., Dorier, J., Eekhout, T., Aliaga Fandino, A. C., et al. (2021). A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant, 14(12), 1985–1999. DOI: 10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded perturbation-only cohort).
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

---

## Appendix A. Supplementary Figures and Tables

### Supplementary Figure S1. LightGBM Four-Study LODO Confusion Matrices

![Supplementary Figure S1: LightGBM 4-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)

### Supplementary Figure S2. Descriptive Six-Locus Suberin-Panel Endodermis Counts

![Supplementary Figure S2: Descriptive 6-locus suberin-panel counts across K = 4 studies](../figures/figS2_suberin_subgroup.png)

### Supplementary Table S1. Four-Study Closed-Set Classification Summary

| Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random Endo AP | LODO Endo AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SRP171040 | Centroid | 0.858 | 0.701 | +0.157 | 0.889 | 0.771 | 0.841 | 0.718 | NA | NA |
| SRP171040 | LogReg | 0.948 | 0.726 | +0.222 | 0.951 | 0.800 | 0.940 | 0.757 | 0.996 | 0.983 |
| SRP171040 | LightGBM | 0.974 | 0.734 | +0.240 | 0.973 | 0.812 | 0.969 | 0.784 | 0.999 | 0.983 |
| SRP171040 | Single-seed MLP (seed 20261222) | 0.961 | 0.711 | +0.250 | 0.963 | 0.792 | 0.953 | 0.748 | 0.998 | 0.975 |
| SRP171040 | Single-seed MLP (seed 20261223) | 0.963 | 0.704 | +0.259 | 0.964 | 0.788 | 0.956 | 0.747 | 0.997 | 0.968 |
| SRP171040 | Single-seed MLP (seed 20261224) | 0.962 | 0.702 | +0.260 | 0.963 | 0.786 | 0.955 | 0.745 | 0.996 | 0.963 |
| SRP171040 | MLP ensemble (3-seed) | 0.965 | 0.710 | +0.254 | 0.965 | 0.792 | 0.958 | 0.752 | 0.998 | 0.975 |
| SRP173393 | Centroid | 0.742 | 0.657 | +0.085 | 0.793 | 0.729 | 0.706 | 0.602 | NA | NA |
| SRP173393 | LogReg | 0.886 | 0.690 | +0.196 | 0.889 | 0.733 | 0.893 | 0.692 | 0.944 | 0.850 |
| SRP173393 | LightGBM | 0.930 | 0.696 | +0.235 | 0.921 | 0.744 | 0.939 | 0.722 | 0.974 | 0.898 |
| SRP173393 | Single-seed MLP (seed 20261222) | 0.914 | 0.710 | +0.204 | 0.914 | 0.756 | 0.916 | 0.713 | 0.964 | 0.881 |
| SRP173393 | Single-seed MLP (seed 20261223) | 0.912 | 0.713 | +0.199 | 0.907 | 0.761 | 0.917 | 0.714 | 0.962 | 0.860 |
| SRP173393 | Single-seed MLP (seed 20261224) | 0.914 | 0.724 | +0.190 | 0.916 | 0.770 | 0.915 | 0.722 | 0.962 | 0.867 |
| SRP173393 | MLP ensemble (3-seed) | 0.922 | 0.720 | +0.202 | 0.919 | 0.766 | 0.925 | 0.723 | 0.968 | 0.880 |
| SRP182008 | Centroid | 0.866 | 0.793 | +0.073 | 0.882 | 0.826 | 0.862 | 0.783 | NA | NA |
| SRP182008 | LogReg | 0.888 | 0.734 | +0.154 | 0.890 | 0.747 | 0.881 | 0.729 | 0.970 | 0.840 |
| SRP182008 | LightGBM | 0.943 | 0.768 | +0.176 | 0.940 | 0.767 | 0.938 | 0.762 | 0.990 | 0.934 |
| SRP182008 | Single-seed MLP (seed 20261222) | 0.916 | 0.737 | +0.179 | 0.914 | 0.748 | 0.909 | 0.735 | 0.975 | 0.874 |
| SRP182008 | Single-seed MLP (seed 20261223) | 0.915 | 0.724 | +0.191 | 0.914 | 0.732 | 0.908 | 0.722 | 0.974 | 0.855 |
| SRP182008 | Single-seed MLP (seed 20261224) | 0.915 | 0.726 | +0.189 | 0.914 | 0.737 | 0.907 | 0.730 | 0.974 | 0.839 |
| SRP182008 | MLP ensemble (3-seed) | 0.922 | 0.733 | +0.188 | 0.920 | 0.742 | 0.916 | 0.735 | 0.978 | 0.875 |
| SRP235541 | Centroid | 0.867 | 0.762 | +0.105 | 0.856 | 0.758 | 0.873 | 0.788 | NA | NA |
| SRP235541 | LogReg | 0.958 | 0.861 | +0.097 | 0.957 | 0.844 | 0.955 | 0.855 | 0.991 | 0.926 |
| SRP235541 | LightGBM | 0.972 | 0.857 | +0.115 | 0.971 | 0.834 | 0.970 | 0.845 | 0.996 | 0.946 |
| SRP235541 | Single-seed MLP (seed 20261222) | 0.968 | 0.860 | +0.108 | 0.966 | 0.841 | 0.966 | 0.853 | 0.995 | 0.905 |
| SRP235541 | Single-seed MLP (seed 20261223) | 0.966 | 0.873 | +0.093 | 0.965 | 0.856 | 0.964 | 0.867 | 0.995 | 0.927 |
| SRP235541 | Single-seed MLP (seed 20261224) | 0.967 | 0.882 | +0.085 | 0.965 | 0.868 | 0.965 | 0.877 | 0.994 | 0.930 |
| SRP235541 | MLP ensemble (3-seed) | 0.970 | 0.878 | +0.092 | 0.968 | 0.861 | 0.968 | 0.871 | 0.995 | 0.931 |
| 4-study mean | Centroid | 0.833 | 0.728 | +0.105 | 0.855 | 0.771 | 0.820 | 0.723 | NA | NA |
| 4-study mean | LogReg | 0.920 | 0.753 | +0.167 | 0.922 | 0.781 | 0.917 | 0.758 | 0.975 | 0.900 |
| 4-study mean | LightGBM | 0.955 | 0.764 | +0.191 | 0.951 | 0.789 | 0.954 | 0.778 | 0.990 | 0.940 |
| 4-study mean | Single-seed MLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.939 | 0.784 | 0.936 | 0.762 | 0.983 | 0.909 |
| 4-study mean | Single-seed MLP (seed 20261223) | 0.939 | 0.754 | +0.186 | 0.937 | 0.784 | 0.936 | 0.763 | 0.982 | 0.903 |
| 4-study mean | Single-seed MLP (seed 20261224) | 0.939 | 0.759 | +0.181 | 0.939 | 0.790 | 0.936 | 0.768 | 0.982 | 0.900 |
| 4-study mean | MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.943 | 0.791 | 0.942 | 0.770 | 0.985 | 0.916 |
| Pooled | Centroid | 0.846 | 0.735 | +0.111 | 0.858 | 0.740 | 0.835 | 0.721 | NA | NA |
| Pooled | LogReg | 0.934 | 0.759 | +0.174 | 0.934 | 0.764 | 0.927 | 0.762 | 0.988 | 0.908 |
| Pooled | LightGBM | 0.964 | 0.772 | +0.192 | 0.962 | 0.769 | 0.960 | 0.781 | 0.995 | 0.929 |
| Pooled | Single-seed MLP (seed 20261222) | 0.950 | 0.756 | +0.193 | 0.949 | 0.761 | 0.944 | 0.762 | 0.992 | 0.899 |
| Pooled | Single-seed MLP (seed 20261223) | 0.950 | 0.756 | +0.194 | 0.949 | 0.762 | 0.945 | 0.763 | 0.992 | 0.901 |
| Pooled | Single-seed MLP (seed 20261224) | 0.950 | 0.758 | +0.192 | 0.949 | 0.765 | 0.944 | 0.767 | 0.991 | 0.901 |
| Pooled | MLP ensemble (3-seed) | 0.954 | 0.762 | +0.192 | 0.952 | 0.767 | 0.949 | 0.770 | 0.993 | 0.909 |

### Supplementary Table S2. Four-Study Equal-Mean Calibration and Threshold Transfer

| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage c | |c−0.90| (pp) | Sel. Risk | C_endo | Endo Gap (pp) | R_endo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogReg | Uncalibrated | 1.00 | 0.95 | 2.17 | 0.35 | 0.168 | 0.067 | 0.909 | 1.9 | 0.153 | 0.910 | +0.11 | 0.759 |
| LogReg | In-domain | 3.02 | 0.81 | 0.84 | 0.31 | 0.122 | 0.066 | 0.856 | 4.6 | 0.134 | 0.849 | −0.70 | 0.733 |
| LogReg | Held-out-study | 6.81 | 0.47 | 0.57 | 0.28 | 0.049 | 0.069 | 0.931 | 3.1 | 0.160 | 0.909 | −2.2 | 0.759 |
| LightGBM | Uncalibrated | 1.00 | 0.81 | 0.74 | 0.29 | 0.113 | 0.054 | 0.871 | 3.5 | 0.121 | 0.824 | −4.7 | 0.730 |
| LightGBM | In-domain | 1.24 | 0.92 | 0.64 | 0.28 | 0.095 | 0.055 | 0.744 | 15.6 | 0.084 | 0.705 | −3.9 | 0.667 |
| LightGBM | Held-out-study | 2.48 | 0.53 | 0.55 | 0.26 | 0.076 | 0.056 | 0.866 | 3.4 | 0.119 | 0.799 | −6.7 | 0.727 |
| Single-seed MLP (seed 20261222) | Uncalibrated | 1.00 | 0.97 | 1.66 | 0.35 | 0.166 | 0.094 | 0.897 | 2.2 | 0.146 | 0.885 | −1.2 | 0.755 |
| Single-seed MLP (seed 20261222) | In-domain | 2.28 | 0.92 | 0.79 | 0.32 | 0.130 | 0.101 | 0.823 | 7.7 | 0.120 | 0.804 | −1.8 | 0.723 |
| Single-seed MLP (seed 20261222) | Held-out-study | 3.68 | 0.60 | 0.63 | 0.29 | 0.075 | 0.105 | 0.912 | 2.4 | 0.151 | 0.891 | −2.1 | 0.759 |
| MLP ensemble (3-seed) | Uncalibrated | 1.00 | 0.85 | 1.39 | 0.31 | 0.137 | 0.064 | 0.888 | 2.4 | 0.136 | 0.864 | −2.4 | 0.748 |
| MLP ensemble (3-seed) | In-domain | 2.02 | 0.89 | 0.76 | 0.29 | 0.105 | 0.064 | 0.806 | 9.4 | 0.110 | 0.782 | −2.4 | 0.707 |
| MLP ensemble (3-seed) | Held-out-study | 3.51 | 0.51 | 0.60 | 0.28 | 0.061 | 0.064 | 0.906 | 2.8 | 0.142 | 0.873 | −3.3 | 0.754 |

### Supplementary Table S3. Complete 2×2 Embedding × Normalization Distance Grid (K = 4)

| Model | Representation & Norm | Budget | AUROC | Matched-90% Rej. (%) | Matched Δ vs. MSP (pp) | Deployed Known Acc. (%) | Deployed Rej. (%) | Deployed Δ vs. MSP (pp) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ResidualMLP | MLP 128D L2 | 0+10 (kNN only) | 0.749 | 38.09 | +7.43 | 91.67 | 32.07 | +5.98 |
| ResidualMLP | MLP 128D Raw | 0+10 (kNN only) | 0.757 | 38.64 | +7.99 | 91.52 | 33.05 | +6.95 |
| ResidualMLP | PCA50 L2 | 0+10 (kNN only) | 0.698 | 30.76 | +0.10 | 93.22 | 12.64 | −13.46 |
| ResidualMLP | PCA50 Raw | 0+10 (kNN only) | 0.612 | 21.41 | −9.25 | 94.40 | 14.04 | −12.06 |
| ResidualMLP | MLP 128D L2 | 5+5 dual gate | 0.734 | 31.72 | +1.07 | 91.32 | 27.08 | +0.99 |
| ResidualMLP | MLP 128D Raw | 5+5 dual gate | 0.744 | 32.17 | +1.51 | 91.25 | 27.51 | +1.41 |
| ResidualMLP | PCA50 L2 | 5+5 dual gate | 0.710 | 29.72 | −0.93 | 92.09 | 20.24 | −5.85 |
| ResidualMLP | PCA50 Raw | 5+5 dual gate | 0.669 | 27.69 | −2.97 | 93.62 | 19.88 | −6.21 |
| ResidualMLP | MLP 128D L2 | 8+2 dual gate | 0.740 | 33.50 | +2.84 | 91.05 | 29.61 | +3.51 |
| ResidualMLP | MLP 128D Raw | 8+2 dual gate | 0.749 | 34.52 | +3.87 | 91.01 | 30.65 | +4.56 |
| ResidualMLP | PCA50 L2 | 8+2 dual gate | 0.706 | 30.33 | −0.33 | 92.91 | 16.15 | −9.95 |
| ResidualMLP | PCA50 Raw | 8+2 dual gate | 0.656 | 25.22 | −5.44 | 94.38 | 16.45 | −9.65 |
| 2-layer residual variant | MLP 128D L2 | 0+10 (kNN only) | 0.752 | 35.81 | +4.59 | 90.26 | 33.69 | +6.71 |
| 2-layer residual variant | MLP 128D Raw | 0+10 (kNN only) | 0.757 | 36.48 | +5.27 | 90.27 | 34.08 | +7.10 |
| 2-layer residual variant | PCA50 L2 | 0+10 (kNN only) | 0.698 | 30.76 | −0.45 | 93.22 | 12.64 | −14.35 |
| 2-layer residual variant | PCA50 Raw | 0+10 (kNN only) | 0.612 | 21.41 | −9.81 | 94.40 | 14.04 | −12.95 |
| 2-layer residual variant | MLP 128D L2 | 5+5 dual gate | 0.741 | 31.68 | +0.46 | 90.71 | 27.74 | +0.75 |
| 2-layer residual variant | MLP 128D Raw | 5+5 dual gate | 0.742 | 31.93 | +0.71 | 90.68 | 28.05 | +1.06 |
| 2-layer residual variant | PCA50 L2 | 5+5 dual gate | 0.708 | 29.54 | −1.68 | 91.51 | 21.25 | −5.74 |
| 2-layer residual variant | PCA50 Raw | 5+5 dual gate | 0.665 | 27.08 | −4.14 | 92.96 | 21.12 | −5.86 |
| 2-layer residual variant | MLP 128D L2 | 8+2 dual gate | 0.743 | 32.80 | +1.58 | 90.32 | 30.16 | +3.17 |
| 2-layer residual variant | MLP 128D Raw | 8+2 dual gate | 0.746 | 33.14 | +1.92 | 90.25 | 30.74 | +3.76 |
| 2-layer residual variant | PCA50 L2 | 8+2 dual gate | 0.705 | 30.23 | −0.98 | 92.55 | 17.18 | −9.80 |
| 2-layer residual variant | PCA50 Raw | 8+2 dual gate | 0.650 | 24.64 | −6.58 | 94.08 | 17.19 | −9.79 |

### Supplementary Table S4. GSE167135 Per-Library Depth Confounding

| Leaf Cell Type | Library (Reporter) | Cells n | Median UMI | Median Detected AGIs | Detected AGIs Rej. (M / D %) | ResidualMLP MSP Rej. (M / D %) | LGBM MSP Rej. (M / D %) | LGBM max-logit Rej. (M / D %) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mesophyll | SRX10136411 (ATML1p) | 1,783 | 2628 | 1063 | 14.1 / 10.3 | 27.2 / 23.1 | 56.2 / 55.8 | 88.8 / 88.7 |
| Mesophyll | SRX10136412 (TMMp_rep1) | 46 | 475 | 378 | 87.1 / 84.1 | 38.6 / 32.9 | 73.2 / 76.7 | 94.4 / 93.9 |
| Mesophyll | SRX10136413 (TMMp_rep2) | 63 | 446 | 346 | 96.2 / 97.6 | 38.6 / 31.5 | 71.5 / 76.7 | 92.8 / 92.0 |
| Mesophyll | SRX10136414 (TMMp_rep3) | 46 | 406 | 330 | 92.4 / 90.3 | 40.5 / 33.2 | 68.6 / 73.8 | 92.1 / 91.1 |
| Leaf guard cell | SRX10136411 (ATML1p) | 1,357 | 5409 | 2029 | 3.7 / 2.9 | 49.8 / 42.5 | 87.7 / 89.3 | 94.7 / 94.6 |
| Leaf guard cell | SRX10136412 (TMMp_rep1) | 701 | 510 | 380 | 92.9 / 92.7 | 48.2 / 40.5 | 79.3 / 80.5 | 93.0 / 91.7 |
| Leaf guard cell | SRX10136413 (TMMp_rep2) | 615 | 474 | 362 | 95.7 / 96.4 | 47.9 / 40.7 | 78.7 / 80.0 | 93.1 / 91.6 |
| Leaf guard cell | SRX10136414 (TMMp_rep3) | 738 | 473 | 361 | 95.1 / 95.6 | 48.2 / 41.3 | 78.4 / 79.5 | 93.2 / 92.0 |

### Supplementary Table S5. Integrated Gradients Quadrature Convergence

| Model | Baseline & Quadrature Rule | Count | Protocol Rel. Median | Protocol Rel. P95 | Raw Rel. P95 | Cells/Paths ≥ 5% |
|---|---|---:|---:|---:|---:|---:|
| ResidualMLP | Zero: 64-pt uniform (float32) | 4,879 cells | 1.55e-01 | 6.72e-01 | 6.79e-01 | 3,814 |
| ResidualMLP | Zero: 64-pt uniform (float64) | 4,879 cells | 1.55e-01 | 6.72e-01 | 6.79e-01 | 3,814 |
| ResidualMLP | Zero: α = t⁴ GL-128 (float64) | 4,879 cells | 6.06e-15 | 1.78e-11 | 1.78e-11 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-256 (float64) | 4,879 cells | 3.57e-16 | 2.17e-15 | 2.20e-15 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-512 (float64) | 4,879 cells | 3.55e-16 | 2.13e-15 | 2.19e-15 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-256 (native float32 endpoints) | 4,879 cells | 1.16e-07 | 3.81e-07 | 3.88e-07 | 0 |
| ResidualMLP | 50 real refs: α = t⁴ GL-256 (per-path) | 243,950 | 2.24e-16 | 9.52e-16 | 9.95e-16 | 0 |
| ResidualMLP | 50 real refs: α = t⁴ GL-256 (per-cell mean) | 4,879 | 2.19e-16 | 7.75e-16 | 7.89e-16 | 0 |
| 2-layer residual variant | Zero: 64-pt uniform (float32) | 4,879 cells | 4.12e-01 | 9.16e-01 | 9.27e-01 | 4,129 |
| 2-layer residual variant | Zero: 64-pt uniform (float64) | 4,879 cells | 4.12e-01 | 9.16e-01 | 9.27e-01 | 4,129 |
| 2-layer residual variant | Zero: α = t⁴ GL-128 (float64) | 4,879 cells | 3.68e-11 | 1.70e-08 | 1.75e-08 | 0 |
| 2-layer residual variant | Zero: α = t⁴ GL-256 (float64) | 4,879 cells | 6.38e-16 | 1.89e-13 | 2.01e-13 | 0 |
| 2-layer residual variant | Zero: α = t⁴ GL-512 (float64) | 4,879 cells | 2.72e-16 | 2.50e-15 | 2.72e-15 | 0 |
| 2-layer residual variant | Zero: α = t⁴ GL-256 (native float32 endpoints) | 4,879 cells | 1.08e-07 | 3.90e-07 | 4.23e-07 | 0 |
| 2-layer residual variant | 50 real refs: α = t⁴ GL-256 (per-path) | 243,950 | 2.51e-16 | 1.04e-15 | 1.13e-15 | 0 |
| 2-layer residual variant | 50 real refs: α = t⁴ GL-256 (per-cell mean) | 4,879 | 2.37e-16 | 7.53e-16 | 8.01e-16 | 0 |

### Supplementary Table S6. Reconciled Positive Top-50 Endodermis Marker Enrichment (12 BH-FDR Tests)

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

### Supplementary Table S7. K = 9 Per-Study Primary Contrasts, Amendment 1, and Sensitivity Analyses

| Study / Sensitivity Analysis | Matched Gain Δ (pp) | Amend. 1 Δ (pp) | Risk Δ (pp) | Endo Gap Δ (pp) | Deployed MAD (pp) |
|---|---:|---:|---:|---:|---:|
| Jean-Baptiste (SRP166333) | +8.587 | +0.376 | +0.072 | +2.707 | 7.656 |
| Shulse (SRP169576) | +15.815 | +4.116 | +0.013 | +3.194 | 2.140 |
| Shahan (SRP267870) | +17.049 | +5.669 | −0.231 | +2.889 | 5.499 |
| Gala (SRP285817) | +17.395 | +5.487 | −0.823 | −1.714 | 2.919 |
| Nolan (SRP394711) | +23.114 | +8.728 | −0.233 | +3.233 | 4.987 |
| **Primary S_new mean (5 studies, 28 rot.)** | **+16.392** | **+4.875** | **−0.240** | **+2.017** | **4.640** |
| Sensitivity 1: Lab clusters (K_cluster = 4) | +15.470 | — | −0.242 | +1.702 | 4.490 |
| Sensitivity 2: 10x-only (K = 4, excl. Shulse) | +16.536 | — | −0.304 | +1.673 | 5.265 (> 5) |

### Supplementary Table S8. K = 9 All 21 Model × Scorer Combinations on S_new (Study-Equal Mean)

| Model & Scorer | AUROC | Matched Rej. (%) | Matched Risk (%) | Matched Endo Gap (%) | Deployed Cov. (%) | Deployed MAD (pp) | Deployed Rej. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM — Detected AGIs (trivial) | 0.490 | 10.07 | 4.24 | 2.53 | 83.41 | 15.57 | 16.16 |
| LightGBM — −logsumexp energy | 0.896 | 76.59 | 2.65 | 5.88 | 93.25 | 4.67 | 71.71 |
| LightGBM — Shannon entropy | 0.890 | 70.71 | 1.91 | 4.16 | 93.77 | 4.01 | 61.12 |
| LightGBM — Expression fraction (trivial) | 0.467 | 5.74 | 4.22 | 6.96 | 90.71 | 4.75 | 4.76 |
| LightGBM — −max(raw_logits) | 0.895 | 76.17 | 2.48 | 5.86 | 93.39 | 4.64 | 70.87 |
| LightGBM — MSP (held-out scaling) | 0.889 | 71.29 | 1.93 | 4.07 | 93.75 | 3.99 | 61.33 |
| LogReg — Detected AGIs (trivial) | 0.490 | 10.07 | 5.91 | 2.53 | 83.41 | 15.57 | 16.16 |
| LogReg — −logsumexp energy | 0.883 | 68.97 | 4.21 | 5.22 | 88.53 | 4.18 | 70.49 |
| LogReg — Shannon entropy | 0.827 | 50.67 | 3.04 | 5.98 | 91.69 | 3.61 | 41.35 |
| LogReg — Expression fraction (trivial) | 0.467 | 5.74 | 6.03 | 6.96 | 90.71 | 4.75 | 4.76 |
| LogReg — −max(raw_logits) | 0.883 | 69.01 | 4.18 | 5.24 | 88.58 | 4.15 | 70.36 |
| LogReg — MSP (held-out scaling) | 0.853 | 60.14 | 3.17 | 5.74 | 91.24 | 3.46 | 54.71 |
| ResidualMLP — L2-kNN + MSP (5+5) | 0.880 | 67.74 | 2.75 | 4.27 | 93.75 | 3.98 | 51.46 |
| ResidualMLP — L2-kNN + MSP (8+2) | 0.887 | 70.46 | 2.82 | 4.23 | 93.59 | 3.96 | 57.95 |
| ResidualMLP — Detected AGIs (trivial) | 0.490 | 10.07 | 5.19 | 2.53 | 83.41 | 15.57 | 16.16 |
| ResidualMLP — −logsumexp energy | 0.840 | 61.15 | 2.75 | 4.72 | 94.13 | 4.45 | 45.19 |
| ResidualMLP — Shannon entropy | 0.843 | 55.69 | 2.71 | 4.15 | 93.52 | 3.97 | 39.45 |
| ResidualMLP — Expression fraction (trivial) | 0.467 | 5.74 | 5.23 | 6.96 | 90.71 | 4.75 | 4.76 |
| ResidualMLP — Mahalanobis (128D) | 0.915 | 75.87 | 3.05 | 4.11 | 94.70 | 4.91 | 61.17 |
| ResidualMLP — −max(raw_logits) | 0.840 | 61.10 | 2.75 | 4.72 | 94.11 | 4.44 | 45.05 |
| ResidualMLP — MSP (held-out scaling) | 0.854 | 59.77 | 2.72 | 3.80 | 93.77 | 3.98 | 43.49 |

### Supplementary Table S9. Nine-Study Closed-Set LODO Macro-F1 (8 Training Studies per Fold)

| Study (Cohort) | Cells n | ResidualMLP F1 | LightGBM F1 | LogReg F1 | Note |
|---|---:|---:|---:|---:|---|
| Ryu (SRP171040) (S_old) | 20,631 | 0.816 | 0.831 | 0.809 | 6 classes |
| Denyer (SRP173393) (S_old) | 7,750 | 0.742 | 0.763 | 0.731 | 6 classes |
| Zhang (SRP182008) (S_old) | 11,877 | 0.783 | 0.803 | 0.753 | 6 classes |
| Wendrich (SRP235541) (S_old) | 12,126 | 0.896 | 0.894 | 0.890 | 6 classes |
| Jean-Baptiste (SRP166333) (S_new) | 10,668 | 0.652 | 0.653 | 0.650 | 4 present classes: 0.978 / 0.979 / 0.976 |
| Shulse (SRP169576) (S_new) | 22,747 | 0.921 | 0.931 | 0.904 | 6 classes |
| Shahan (SRP267870) (S_new) | 115,344 | 0.919 | 0.937 | 0.913 | 6 classes |
| Gala (SRP285817) (S_new) | 5,575 | 0.921 | 0.938 | 0.901 | 6 classes |
| Nolan (SRP394711) (S_new) | 54,421 | 0.869 | 0.884 | 0.857 | 6 classes |

## Appendix B. Version Changes from v1

Relative to the initial published version 1 preprint (*Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation*; Research Square DOI: 10.21203/rs.3.rs-12240588/v1; Zenodo DOI: 10.5281/zenodo.25632035; GitHub tag `original-release`), this `v2.0.0` revision retains the four-study closed-set generalization and calibration baselines while adding: (1) the 24-rotation leave-one-tissue × leave-one-study unseen-tissue rejection benchmark, positive controls, and GSE167135 leaf depth-confounding audit; (2) known-root binomial UMI thinning across 52,384 cells; (3) multi-source reference label concordance auditing and 200-model full retraining on independent FACS bulk projections; (4) the complete nine-study frozen-protocol evaluation (K = 9, 261,139 cells across 30,766 shared loci) with pre-unblinding RFC 3161 timestamped Amendment 1; and (5) three methodological corrections to v1—decomposing HVG hits in the 3,873-gene ablation with HVG-matched random controls and 3-seed MLP runs, restricting sparse suberin-panel counts (3 / 0 / 84 / 3) to descriptive reporting without protoplasting-resistance claims, and resolving MLP Integrated Gradients non-convergence via α = t⁴ 256-point Gauss–Legendre float64 quadrature across 487,900 real-reference paths (updating marker enrichment from 6/12 to 7/12).

