# RootCellAI

**Cross-Study Calibration, Unseen-Tissue Rejection, and Nine-Study Validation in *Arabidopsis thaliana* Root Single-Cell Annotation**

Single-cell RNA sequencing classifiers in plant biology are frequently evaluated on random data splits where training and test cells share laboratory protocols, dissociation batches, and annotation pipelines. RootCellAI (`v2.0.0`) provides a two-stage cross-study benchmark restricted to *Arabidopsis thaliana* root droplet scRNA-seq: (1) a four-study diagnostic benchmark (52,384 closed-set six-tissue cells on 32,241 shared AGI loci plus 7,940 outside-closed-set cells) covering closed-set generalization, 90%-target confidence-threshold transfer, leave-one-tissue × leave-one-study unseen-tissue rejection, count permutations, external leaf controls, binomial UMI thinning, multi-source label concordance with 200-model retraining on FACS-sorted references, controlled single-category gene ablations, and converged neural attributions; and (2) a nine-study evaluation (261,139 six-class cells across 40 wild-type/reporter libraries sharing 30,766 expressed AGI loci; 208,755 cells across five held-out studies) executed under a SHA-256-frozen protocol with a pre-unblinding RFC 3161 timestamped amendment.

- **Technical Report (`v2.0.0`)**: [report/RootCellAI_Report.pdf](report/RootCellAI_Report.pdf) ([Markdown](report/RootCellAI_Report.md) · [LaTeX](report/RootCellAI_Report.tex))
- **Frozen `K = 9` Protocol (`v1.0`) & Amendment 1**: [preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) · [preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) · [preregistration/amendment1/AMENDMENT_1_2026-12-30.md](preregistration/amendment1/AMENDMENT_1_2026-12-30.md) ([Guide](preregistration/README.md))
- **Data Governance & Reproducibility**: [DATA.md](DATA.md) · [Reproducibility & Repository Layout](#reproducibility-and-repository-layout) · [LICENSE](LICENSE)

---

## Headline Findings

1. **Nine-study frozen-protocol validation (`K = 9`): primary hypothesis unconfirmed.** Across five held-out *A. thaliana* root studies (208,755 six-class cells, 28 primary rotations, 23 Endodermis-known rotations, 8 inner calibration folds per rotation), evaluating frozen LightGBM −max(raw_logits) against calibrated ResidualMLP held-out-study MSP passed three of four v1.0 criteria but failed the Endodermis coverage-gap bound:
   - Matched-90% unseen-tissue rejection gain: **+16.392 pp** (76.17% vs. 59.77%; 5/5 studies positive: +8.587 to +23.114 pp; gate ≥ +10.0 pp and ≥ 4/5 positive) — **Pass**.
   - Matched-90% known-class selective risk change: **−0.240 pp** (gate ≤ +1.0 pp) — **Pass**.
   - Matched-90% Endodermis absolute coverage gap increment (23 Endodermis-known rotations, tissue-equal): **+2.017 pp** (secondary study-equal +2.062 pp; gate ≤ +2.0 pp) — **Fail (exceeds 2 pp upper bound)**. Post-hoc inspection showed this excess reflected elevated Endodermis acceptance (> 90% in 22/23 rotations, mean 95.53%), widening |C_endo − 90%| rather than over-rejecting Endodermis cells.
   - Locked 8-inner-fold deployment known-acceptance MAD: **4.640 pp** (deployed rejection 70.87% vs. 43.49%; gate ≤ 5.0 pp) — **Pass**.
   - Pre-unblinding Amendment 1 (filed at fold 113/277; DigiCert RFC 3161 timestamp 2026-12-30 20:28:55 UTC+8; bundle SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`): LightGBM −max(raw_logits) exceeded LightGBM MSP by **+4.875 pp** (5/5 positive; > 3.0 pp threshold chosen knowing the K = 4 difference of +6.69 pp), meeting Amendment 1 alone while leaving the overall verdict **unconfirmed**.
   - Descriptive two-order decomposition of +16.392 pp: Order 1 (model → score) +11.517 pp + +4.875 pp; Order 2 (score → model, using ResidualMLP max-logit) +1.328 pp + +15.065 pp. Under both orderings, switching model family accounts for the majority of the gain and max-logit adds a smaller positive increment in all five studies.

![Figure 9: Nine-study frozen-protocol validation gains, two-order decomposition, confirmatory criteria, and 9-study closed-set LODO F1](figures/fig9_k9_validation.png)

2. **Pooled random splits overstate cross-study Macro-F1 (`K = 4`).** Across all 20 study-by-model pairs on identical closed-set cells, 5-fold pooled stratified random splits overstated leave-one-study-out (LODO) Macro-F1 by +0.073 to +0.254 per study (four-study equal-mean drops: +0.105 Centroid, +0.167 LogReg, +0.185 single-seed MLP, +0.184 3-seed MLP ensemble, +0.191 LightGBM; 0.833–0.955 random vs. 0.728–0.764 LODO). Errors concentrated in bidirectional Columella ↔ LRC confusion whose direction reversed across studies, while Centroid led unseen-study Endodermis F1 (0.90).
3. **Held-out-study threshold selection stabilizes coverage; temperature scaling improves probability calibration (`K = 4`).** At 90% target coverage, mean |c − 0.90| in percentage points across in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs (T = 1) was 4.6 / 3.1 / 1.9 (LogReg), 15.6 / 3.4 / 3.5 (LightGBM), 7.7 / 2.4 / 2.2 (single-seed MLP), and 9.4 / 2.8 / 2.4 (MLP ensemble). Held-out-study temperature scaling reduced single-seed MLP NLL from 1.66 (uncalibrated) and 0.79 (in-domain) to 0.63 and 15-bin ECE from 0.166 to 0.075 without removing study-specific Endodermis coverage gaps.
4. **Calibrated neural softmax and L2-kNN dual gates under-reject unseen root tissues (`K = 4`, 24 rotations).** ResidualMLP MSP rejected 30.66% of unseen root tissue cells at matched 90% known acceptance (26.09% under locked deployment at 91.46% known acceptance). Pre-specified L2-kNN (k = 50) + MSP dual gates (5+5 and 8+2) gained only +1.07 pp and +2.84 pp (below the +10.0 pp criterion; two-layer residual architecture control: +0.46 / +1.58 pp). Secondary ResidualMLP Mahalanobis shrank from 45.42% matched to 34.63% deployed and widened matched Endodermis gap by +2.32 pp (> 2.0 pp).
5. **Confounding, depth thinning, multi-source FACS retraining, and methodological audits (`K = 4`).**
   - On bi-marginal count permutations, LightGBM −max(raw_logits) (41.3% vs. 54.2% real unseen root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected fewer permuted cells than real unseen root tissues.
   - In external GSE167135 (SRP307169) leaf controls (5,349 cells), detected AGI count alone rejected 58.27% of guard cells under deployment (2.90% in deep ATML1p vs. 92.71%–96.42% in shallow TMMp).
   - Binomial thinning of all 52,384 known-root cells to 10% UMI induced +20.91 pp deployed false-rejection drift on LightGBM −max(raw_logits) (+7.22 pp on paired QC ≥ 200 cells), whereas at TMMp mesophyll median depth (450 / 442 UMI) thinned root rejection remained 19.47% / 19.63% versus 92.31% on same-depth TMMp leaf mesophyll (n = 155).
   - Multi-source label auditing showed CellBlaster is 100.00% identical (κ = 1.000) to scPlantDB on 48,532 shared cells, Shahan et al. (2022) agrees at 87.75% (κ = 0.845) on three reused libraries, and independent FACS-sorted references (PRJNA323955 + GSE7631 LRC screen) agree at 60.42% (κ = 0.524). Full 200-model retraining under FACS labels kept ResidualMLP dual gates below +10 pp (+1.94 / +3.75 pp, with 8+2 MAD 5.34 pp > 5) while LightGBM −max(raw_logits) retained +13.59 pp matched gain but reached 7.86 pp deployment MAD (> 5 pp).
   - Auditing HVG overlap across 33 splits showed organellar loci (120) hit 0 HVGs in 33/33 splits, ribosomal loci (246) hit 0–27, and protoplasting-induced loci (3,533) hit 460–597; deleting protoplasting-induced loci beat 10/10 HVG-matched random controls yet still changed 3-seed two-layer MLP LODO Macro-F1 by −0.26 pp relative to full features. Using α = t⁴ 256-point Gauss–Legendre float64 quadrature lowered ResidualMLP Integrated Gradients zero-baseline P95 residual from 0.6722 to 2.17 × 10⁻¹⁵ across 4,879 cells (9.52 × 10⁻¹⁶ across 243,950 real-reference paths; 487,900 paths across both MLP architectures), updating marker enrichment from 6/12 to 7/12.

---

## Summary Tables

### Nine-Study Confirmatory Criteria & Amendment 1 (`results/k9/decision.json`)

| Criterion (`S_new`: 5 studies, 28 rotations, 208,755 cells) | Pre-specified Gate | Observed | Status |
|---|---:|---:|---|
| C1: Matched-90% unseen-tissue rejection gain | ≥ +10.0 pp & ≥ 4/5 pos. | +16.392 pp (5/5 pos.) | Pass |
| C2: Matched-90% known-class selective risk Δ | ≤ +1.0 pp | −0.240 pp | Pass |
| C3: Matched-90% Endodermis abs. coverage gap Δ (23 rot.) | ≤ +2.0 pp | +2.017 pp | **Fail (> 2 pp)** |
| C4: Locked 8-inner-fold deployment known-acceptance MAD | ≤ 5.0 pp | 4.640 pp | Pass |
| Amendment 1: LightGBM max-logit − LightGBM MSP (fold 113/277) | > +3.0 pp | +4.875 pp (5/5 pos.) | Pass* |
| **Overall Confirmatory Verdict (v1.0 & Amended)** | **All simultaneously** | **3/4 v1.0 (+ Amend. 1)** | **Unconfirmed** |

### Four-Study Closed-Set & Threshold-Transfer Baseline (`K = 4`)

| Model (`K = 4` closed-set baseline) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | In-domain \|c−0.90\| (pp) | Held-out \|c−0.90\| (pp) | Uncal. \|c−0.90\| (pp) | Held-out − In-dom. Endo Gap (pp) | Held-out − In-dom. Risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| Single-seed MLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.26 | +3.0 |
| MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.90 | +3.2 |

### Four-Study Cross-Study Unseen-Tissue OOD Rejection (`K = 4`, 24 Rotations)

| Model & OOD Scorer (24 rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. Own MSP (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ResidualMLP MSP (held-out scaling) | Baseline | 0.729 | 30.66 | +0.00 | 91.46 | 2.40 | 26.09 | Reference |
| ResidualMLP L2-kNN + MSP (5+5) | Primary gate | 0.734 | 31.72 | +1.07 | 91.32 | 2.32 | 27.08 | Below +10 pp |
| ResidualMLP L2-kNN + MSP (8+2) | Primary gate | 0.740 | 33.50 | +2.84 | 91.05 | 2.35 | 29.61 | Below +10 pp |
| 2-layer residual variant (5+5 / 8+2) | Arch. control | 0.741 / 0.743 | 31.68 / 32.80 | +0.46 / +1.58 | 90.71 / 90.32 | 2.58 / 2.55 | 27.74 / 30.16 | Below +10 pp |
| ResidualMLP Mahalanobis (128D) | Secondary* | 0.791 | 45.42 | +14.77 | 92.91 | 3.96 | 34.63 | Not promoted* |
| LogReg MSP (held-out scaling) | Aux. baseline | 0.755 | 34.28 | +0.00 | 93.16 | 3.27 | 24.26 | Reference |
| LightGBM MSP (held-out scaling) | Aux. baseline | 0.798 | 47.48 | +0.00 | 87.44 | 4.10 | 51.03 | Reference |
| LightGBM PCA50 + MSP (5+5 / 8+2) | Aux. gate | 0.758 / 0.738 | 43.62 / 38.23 | −3.86 / −9.26 | 90.98 / 92.75 | 3.78 / 3.95 | 41.54 / 31.39 | Below +10 pp |
| LightGBM −max(raw_logits) | Exploratory** | 0.790 | 54.17 | +6.69 (+23.51 vs. MLP) | 89.71 | 3.01 | 55.24 | Tested at K = 9** |

*\*Pre-specified secondary score; shrank under deployment and widened matched Endodermis gap by +2.32 pp (> 2.0 pp).*  
*\*\*Evaluated under the frozen K = 9 protocol (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`); primary hypothesis unconfirmed.*

![Figure 6: Cross-study unseen-root-tissue OOD rejection benchmark across 24 rotations](figures/fig6_ood_rejection_benchmark.png)

---

## Cryptographic Checksums of Frozen Protocol & Amendment 1

- **Frozen `K = 9` protocol (`v1.0`)**: [`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) (`SHA-256: 089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`)
- **Frozen `K = 9` bundle (15 files)**: [`preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) (`SHA-256: 9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`)
- **Amendment 1 bundle (fold 113/277, DigiCert RFC 3161 `2026-12-30 20:28:55 UTC+8`)**: [`preregistration/amendment1/amendment1_bundle.zip`](preregistration/amendment1/amendment1_bundle.zip) (`SHA-256: 0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`)

---

## Reproducibility and Repository Layout

Raw scRNA-seq count matrices (`data/`) and cell-level prediction/label tables (`artifacts/`) are not redistributed (see [DATA.md](DATA.md)). From the published aggregate summary tables, this repository directly reproduces:

1. **Release, numerical, hygiene, protocol, and Amendment 1 verification** (Python 3.12 standard library only):
   ```sh
   python -B scripts/check_release.py
   ```
2. **Deterministic regeneration of all 11 figure sets (33 `.svg`/`.png`/`.pdf` files)**:
   ```sh
   python -B scripts/make_figures.py
   ```
3. **Deterministic technical report rebuild** (Python 3.12 standard library + [Tectonic](https://tectonic-typesetting.github.io/) on `PATH` or via `TECTONIC=/path/to/tectonic`):
   ```sh
   python -B scripts/build_report.py
   ```
4. **Unit, decision-engine, and Amendment 1 verification tests**:
   ```sh
   python -B preregistration/test_decision.py
   python -B -m pytest tests -v -ra -p no:cacheprovider
   ```
   (Both `scripts/check_release.py` and `tests/test_v2_release.py` unpack `preregistration/amendment1/amendment1_bundle.zip` into a temporary directory alongside its locked `decision.py` and execute `amendment1_check.py results/k9`.)

### Directory Overview

- **`report/`** — `v2.0.0` technical report in PDF (`RootCellAI_Report.pdf`), Markdown, and LaTeX.
- **`figures/`** — All 11 deterministic figure sets (`fig1`–`fig9`, `figS1`, `figS2`) in `.svg`, 300-DPI `.png`, and vector `.pdf` (33 files, all text ≥ 7.5 pt).
- **`results/`** — Published aggregate CSV/JSON summaries: K = 4 baseline tables (`results/gate0..gate4/`), K = 4 OOD/controls/FACS/IG/ablation tables (`results/v2/` with `SHA256SUMS`), and K = 9 evaluation tables (`results/k9/` with `SHA256SUMS`).
- **`preregistration/`** — Frozen `v1.0` `K = 9` protocol, 14 companion manifests/scripts, self-verifying `RootCellAI_v2_PREREG_v1.0_EN.zip`, and `amendment1/` containing the DigiCert RFC 3161-timestamped Amendment 1 archive (`.zip`, `.tsq`, `.tsr`), specification, and frozen checker.
- **`configs/` & `data/metadata/`** — Study manifests, ontology map, verified AGI gene sets, and public SRA/GEO sample accessions.
- **`src/`, `scripts/`, & `tests/`** — Core modeling/calibration/attribution modules, report/figure/release builders, and synthetic verification tests.

---

## Citation, Prior Version, and License

- **RootCellAI (`v2.0.0`)** — Mu Liang (2026). *Cross-Study Calibration, Unseen-Tissue Rejection, and Nine-Study Validation in Arabidopsis thaliana Root Single-Cell Annotation.* GitHub repository: https://github.com/Mu0531/RootCellAI (release tag `v2.0.0`; prior `original-release` tag preserved).
- **Prior Version 1 Preprint & Archive** — *Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation.* Research Square DOI: https://doi.org/10.21203/rs.3.rs-12240588/v1; Zenodo archive DOI: https://doi.org/10.5281/zenodo.25632035. The `v2.0.0` archival package is submitted concurrently to Zenodo.
- **License** — Code and documentation are released under the MIT License ([LICENSE](LICENSE)). Underlying scRNA-seq matrices and third-party annotations remain subject to original study and scPlantDB terms; see [DATA.md](DATA.md).
