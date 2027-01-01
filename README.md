# RootCellAI

**Root cap assignments and endodermal cell retention vary across single-cell studies of Arabidopsis roots**

Single-cell RNA sequencing classifiers in plant biology are frequently evaluated on random data splits where training and test cells share laboratory protocols, dissociation batches, and annotation pipelines. RootCellAI (`v2.2.0`) provides a two-stage cross-study benchmark restricted to *Arabidopsis thaliana* root droplet scRNA-seq: (1) a four-study diagnostic benchmark (52,384 closed-set six-tissue cells on 32,241 shared AGI loci plus 7,940 outside-closed-set cells) covering closed-set generalization, 90%-target confidence-threshold transfer, leave-one-tissue × leave-one-study unseen-tissue rejection, count permutations, external leaf controls, binomial UMI thinning, multi-source label concordance with 200-model retraining on FACS-sorted references, controlled single-panel gene ablations, and converged neural attributions; and (2) a nine-study evaluation (261,139 six-class cells across 40 admitted wild-type/reporter libraries—780 admitted library pairs, 903 pre-filtering library pairs including three excluded diagnostic mutant libraries—sharing 30,766 expressed AGI loci; 208,755 cells across five held-out studies) executed under a locally SHA-256-frozen protocol (without an independent third-party timestamp) together with a pre-unblinding DigiCert RFC 3161-timestamped amendment whose manifest also locks the v1.0 protocol digest.

- **Analysis report (`v2.2.0`)**: [report/RootCellAI_Report.pdf](report/RootCellAI_Report.pdf) ([Markdown](report/RootCellAI_Report.md) · [LaTeX](report/RootCellAI_Report.tex))
- **Frozen Nine-Study Protocol (`v1.0`) & Amendment 1**: [preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) · [preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) · [preregistration/amendment1/AMENDMENT_1_2026-12-30.md](preregistration/amendment1/AMENDMENT_1_2026-12-30.md) ([Guide](preregistration/README.md))
- **Data Governance & Reproducibility**: [DATA.md](DATA.md) · [Reproducibility & Repository Layout](#reproducibility-and-repository-layout) · [LICENSE](LICENSE)

---

## Local annotation with rootcell-annotate

**This six-tissue tool has not been independently validated.** Cells from missing tissues are often accepted. Low counts or ambiguous expression can leave cells from represented tissues unassigned. A returned tissue label cannot establish that the tissue is represented. The benchmark and the local deployment fit are separate.

Use Python 3.12 in a clean environment. Run these commands from the repository root. They use about 8.1 GB of compressed input and require about 7 GiB of temporary space. The local fit uses eight CPU threads. The [annotation guide](rootcell-annotate/README.md) covers matrix orientation, AGI identifiers, input safeguards and results.

~~~sh
python -m pip install -c rootcell-annotate/constraints.txt ./rootcell-annotate
python -m rootcell_annotate.fetch --data ../scplantdb
python -m rootcell_annotate.fetch --data ../scplantdb --verify-only
rootcell-build --data ../scplantdb --model ../rootcell-model
python -m rootcell_annotate.selftest --model ../rootcell-model
rootcell-annotate filtered_feature_bc_matrix --model ../rootcell-model --out ../calls
~~~

For manual download, save the following nine scPlantDB archives together in the data directory. Keep the original filenames. Both the compressed and uncompressed files are authenticated against the [source manifest](rootcell-annotate/src/rootcell_annotate/settings/studies.json).

[SRP171040.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP171040.h5ad.gz) · [SRP173393.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP173393.h5ad.gz) · [SRP182008.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP182008.h5ad.gz) · [SRP235541.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP235541.h5ad.gz) · [SRP166333.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP166333.h5ad.gz) · [SRP169576.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP169576.h5ad.gz) · [SRP267870.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP267870.h5ad.gz) · [SRP285817.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP285817.h5ad.gz) · [SRP394711.h5ad.gz](https://biobigdata.nju.edu.cn/scplantdb/datasets/SRP394711.h5ad.gz)

The all-study LightGBM model uses 2,000 fixed features, 200 boosting rounds, a temperature of 1.464548329032707 and an inclusive probability threshold of 0.7071936500283538. The cutoff and temperature came from study-held-out predictions. The self-test uses synthetic counts and checks 12 decisions in aggregate. Keep the trained model, all data and all cell-level output local.

## Analysis source

[Workflow and verification guide](ANALYSIS.md) · [Nine-study training](scripts/expansion_v1_formal/fit.py) · [Threshold selection](scripts/expansion_v1_formal/policies.py) · [Evaluation](scripts/expansion_v1_formal/evaluate.py) · [21-score screen](scripts/score_audit.py) · [Root cap detection](scripts/rootcap_detection.py)

## Headline Findings

In the dual rules the leading number denotes the distance rejection budget. The 8+2 rule uses 8% for distance and 2% for probability. Both training cell count and study count increased when comparing three with eight training studies.

1. **Nine-study frozen-protocol validation: primary hypothesis unconfirmed.** Across five held-out *A. thaliana* root studies (208,755 six-class cells, 28 primary rotations, 23 Endodermis-known rotations, 8 inner calibration folds per rotation), evaluating frozen LightGBM −max(raw_logits) against calibrated ResidualMLP held-out-study MSP passed three of four v1.0 criteria but exceeded the 2.0 pp Endodermis coverage-gap bound:
   - Matched-90% unseen-tissue rejection gain: **+16.392 pp** (76.2% vs. 59.8%; 5/5 studies positive: +8.6 to +23.1 pp; 95% t-CI [+9.9, +22.8]; criterion ≥ +10.0 pp and ≥ 4/5 positive) — **Pass**.
   - Matched-90% known-class selective risk change: **−0.240 pp** (95% t-CI [−0.7, +0.2]; criterion ≤ +1.0 pp) — **Pass**.
   - Matched-90% Endodermis absolute coverage gap increment (23 Endodermis-known rotations, tissue-equal): **+2.017 pp** (study-equal +2.062 pp, 95% t-CI [−0.6, +4.7]; criterion ≤ +2.0 pp) — **Fail (> 2.0 pp)**. Criterion 3 compares the change in the absolute gap relative to ResidualMLP MSP.
   - Locked 8-inner-fold deployment coverage MAD: **4.640 pp** (95% t-CI [1.9, 7.4]; deployed rejection 70.9% vs. 43.5%; criterion ≤ 5.0 pp) — **Pass**.
   - Pre-unblinding Amendment 1 (filed at fold 113/277; DigiCert RFC 3161 timestamp `2026-12-30 20:28:55 UTC+8`; bundle SHA-256 `0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`): LightGBM −max(raw_logits) exceeded LightGBM MSP by **+4.875 pp** (5/5 positive; 95% t-CI [+1.1, +8.6]; > +3.0 pp margin selected knowing the four-study difference of +6.7 pp), passing Amendment 1 alone while leaving the overall verdict **unconfirmed**.
   - The primary hypothesis remained **unconfirmed**. A post hoc numerical screen of [Supplemental Table S7](report/RootCellAI_Report.md) found that LightGBM MSP, LightGBM entropy, ResidualMLP 8+2 and ResidualMLP Mahalanobis distance met all four numerical limits. These descriptive comparisons cannot change the frozen decision. Section 6 prespecified LightGBM MSP as a secondary descriptive comparator. The four-criterion check was post hoc and does not select a preferred score. Run [the score audit](scripts/score_audit.py) to recompute the contrasts from the stored summaries.
   - Grouping Shahan and Nolan as one laboratory gave a rejection gain of +15.470 pp, risk change of -0.242 pp, tissue-weighted endodermal gap change of +1.702 pp and locked coverage MAD of 4.490 pp. This sensitivity analysis leaves the primary decision unchanged.
   - The new [post hoc root cap tabulation](results/rootcap_v22/marker_detection.csv) counts cells with at least one raw UMI at each of five loci associated with root cap layers and maturation, grouped by study, reference label and archived LightGBM prediction. Detection at these loci cannot distinguish columella from lateral root cap in these data.
   - The separate annotation utility fits its own model locally. No deployment predictions enter the benchmark.

![Figure 4. Nine-study frozen-protocol validation gains, two-order decomposition, and nine-study closed-set LODO Macro-F1](figures/fig4_k9_validation.png)

2. **Pooled random splits overstate cross-study Macro-F1 (four-study diagnostic cohort).** Across all 20 study-by-model pairs on identical closed-set cells, 5-fold pooled stratified random splits overstated leave-one-study-out (LODO) Macro-F1 by +0.073 to +0.254 per study (four-study equal-mean drops: +0.105 Centroid, +0.167 LogReg, +0.185 single-seed MLP, +0.184 3-seed MLP ensemble, +0.191 LightGBM; 0.833–0.955 random vs. 0.728–0.764 LODO). Errors concentrated in bidirectional Columella ↔ LRC confusion whose direction reversed across studies, while Centroid led unseen-study Endodermis F1 (0.90). Aggregating the published confusion matrices into a five-class schema merging Columella and LRC into Root cap halved every learner's Random-to-LODO drop (LightGBM drop +0.191 → +0.080, LODO F1 0.887, Root cap F1 0.952), leaving a +0.040 to +0.086 gap across the remaining four tissues.
3. **Held-out-study threshold selection stabilizes coverage; temperature scaling improves probability calibration.** At 90% target coverage, mean |coverage − 90%| in percentage points across in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs (T = 1) was 4.6 / 3.1 / 1.9 (LogReg), 15.6 / 3.4 / 3.5 (LightGBM), 7.7 / 2.4 / 2.2 (single-seed MLP), and 9.4 / 2.8 / 2.4 (MLP ensemble). Held-out-study temperature scaling reduced single-seed MLP NLL from 1.66 (uncalibrated) and 0.79 (in-domain) to 0.63 and 15-bin ECE from 0.166 to 0.075 without removing study-specific Endodermis coverage gaps.
4. **Calibrated neural softmax and L2-kNN dual gates under-reject unseen root tissues (24 diagnostic rotations).** ResidualMLP MSP rejected 30.7% of unseen root cells at matched 90% known acceptance (26.1% under locked deployment at 91.5% known acceptance). Pre-specified L2-kNN (k = 50) + MSP dual gates (5+5 and 8+2) gained only +1.1 pp and +2.8 pp (below the +10.0 pp criterion; two-layer residual variant: +0.5 and +1.6 pp). Secondary ResidualMLP Mahalanobis shrank from 45.4% matched to 34.6% deployed and widened the matched Endodermis coverage gap by +2.3 pp (> 2.0 pp).
5. **Confounding, depth thinning, multi-source FACS retraining, and methodological audits.**
   - On bi-marginal count permutations, LightGBM −max(raw_logits) (41.3% vs. 54.2% real unseen root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected fewer permuted cells than real unseen root tissues.
   - In external GSE167135 (SRP307169) leaf controls (5,349 cells), detected AGI count alone rejected 58.3% of guard cells under deployment (2.9% in deep ATML1p vs. 92.7%–96.4% in shallow TMMp).
   - Binomial thinning of all 52,384 known-root cells to 10% UMI induced +20.9 pp deployed false-rejection drift on LightGBM −max(raw_logits) (+7.2 pp on paired QC ≥ 200 cells), whereas at TMMp mesophyll median depth (450 / 442 UMI) thinned root rejection remained 19.5% / 19.6% versus 92.3% on same-depth TMMp leaf mesophyll (n = 155).
   - Multi-source label auditing showed CellBlaster is 100.0% identical (κ = 1.000) to scPlantDB on 48,532 shared cells, Shahan et al. (2022) agrees at 87.7% (κ = 0.845) on three reused libraries, and independent FACS-sorted references (PRJNA323955 + GSE7631 LRC screen) agree at 60.4% (κ = 0.524). Full 200-model retraining under FACS labels kept ResidualMLP dual gates below +10 pp (+1.9 / +3.7 pp, with 8+2 MAD 5.3 pp > 5) while reducing LightGBM −max(raw_logits) matched gain from +23.5 to +13.6 pp and increasing deployment MAD to 7.9 pp (> 5 pp).
   - Auditing HVG overlap across 33 splits showed organellar loci (120) hit 0 HVGs in 33/33 splits, ribosomal loci (246) hit 0–27, and protoplasting-induced loci (3,533) hit 460–597; deleting protoplasting-induced loci beat 10/10 HVG-matched random controls across LogReg (+1.2 pp), the two-layer residual variant (+1.5 pp), and LightGBM (+0.9 pp) yet still changed 3-seed MLP LODO Macro-F1 by −0.26 pp relative to full features. Using α = t⁴ 256-point Gauss–Legendre float64 quadrature lowered ResidualMLP Integrated Gradients zero-baseline P95 residual from 0.6722 to 2.17 × 10⁻¹⁵ across 4,879 cells (9.52 × 10⁻¹⁶ across 243,950 real-reference paths; 487,900 paths across both MLP architectures), updating marker enrichment from 6/12 to 7/12.

---

## Post-unblinding exploratory analyses

The primary K = 9 hypothesis is **unconfirmed**. [Post-unblinding comparisons](report/RootCellAI_Report.md#post-unblinding-exploratory-results) are exploratory. Table 2 uses matched acceptance and query labels. Table 3 lists native, customary and locked thresholds separately and cannot rank methods. Table 4 describes uncertainty from paired query-cell sampling. Supplemental Tables S17–S19 report closed-set results, individual study estimates and study omissions.

Run `python -B scripts/verify_exploratory.py` to verify the [aggregate files](results/exploratory_v1/source_map.csv) and rederive the estimates. The [exploratory source notes](scripts/exploratory_v1/README.md) distinguish the offline report build from replay of the original compute workflow. The signed post-unblinding archive is excluded. Its digest is retained in the [timestamp metadata](results/exploratory_v1/timestamp.json).

## Summary Tables

### Nine-Study Confirmatory Criteria & Amendment 1 (`results/k9/decision.json`)

| Confirmatory Criterion (5 expansion studies, 28 rotations, 208,755 cells) | Threshold | Observed | 95% t-CI (df = 4) | Status |
|---|---:|---:|---:|---|
| Matched-90% unseen-tissue rejection gain | ≥ +10.0 pp (≥ 4/5 pos.) | +16.392 pp (5/5) | [+9.9, +22.8] | Pass |
| Matched-90% known-class selective risk Δ | ≤ +1.0 pp | −0.240 pp | [−0.7, +0.2] | Pass |
| Matched-90% Endodermis abs. coverage gap Δ (23 rot.) | ≤ +2.0 pp | +2.017 pp | [−0.6, +4.7]* | **Fail (> 2.0)** |
| Locked 8-inner-fold deployment coverage MAD | ≤ 5.0 pp | 4.640 pp | [1.9, 7.4] | Pass |
| Amendment 1: LightGBM max-logit − LightGBM MSP | > +3.0 pp | +4.875 pp (5/5) | [+1.1, +8.6] | Pass** |
| **Overall Confirmatory Verdict (v1.0 & Amended)** | **All simultaneously** | **3/4 v1.0 (+ Amend. 1)** | — | **Unconfirmed** |

*\*Study-level 95% t-CI around study-equal Endodermis gap Δ (+2.062 pp; primary criterion uses tissue-equal weighting across 23 Endodermis-known rotations). \*\*Amendment 1 met its +3.0 pp margin alone while the overall verdict remains unconfirmed.*

### Four-Study Closed-Set & Threshold-Transfer Baseline

| Model (4-study closed-set baseline) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | In-domain \|c−90%\| (pp) | Held-out \|c−90%\| (pp) | Uncal. \|c−90%\| (pp) | Held-out − In-dom. Endo Gap (pp) | Held-out − In-dom. Risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| ResidualMLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.3 | +3.0 |
| MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.9 | +3.2 |

### Four-Study Cross-Study Unseen-Tissue OOD Rejection (24 Rotations)

| Model & OOD Scorer (24 rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. Own MSP (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ResidualMLP MSP (held-out scaling) | Baseline | 0.729 | 30.7 | +0.0 | 91.5 | 2.4 | 26.1 | Reference |
| ResidualMLP L2-kNN + MSP (5+5) | Primary gate | 0.734 | 31.7 | +1.1 | 91.3 | 2.3 | 27.1 | Below +10 pp |
| ResidualMLP L2-kNN + MSP (8+2) | Primary gate | 0.740 | 33.5 | +2.8 | 91.1 | 2.3 | 29.6 | Below +10 pp |
| two-layer MLP (5+5 / 8+2) | Variant gate | 0.741 / 0.743 | 31.7 / 32.8 | +0.5 / +1.6 | 90.7 / 90.3 | 2.6 / 2.6 | 27.7 / 30.2 | Below +10 pp |
| ResidualMLP Mahalanobis (128D) | Secondary* | 0.791 | 45.4 | +14.8 | 92.9 | 4.0 | 34.6 | Not promoted* |
| LogReg MSP (held-out scaling) | Aux. baseline | 0.755 | 34.3 | +0.0 | 93.2 | 3.3 | 24.3 | Reference |
| LightGBM MSP (held-out scaling) | Aux. baseline | 0.798 | 47.5 | +0.0 | 87.4 | 4.1 | 51.0 | Reference |
| LightGBM PCA50 + MSP (5+5 / 8+2) | Aux. gate | 0.758 / 0.738 | 43.6 / 38.2 | −3.9 / −9.3 | 91.0 / 92.8 | 3.8 / 4.0 | 41.5 / 31.4 | Below +10 pp |
| LightGBM −max(raw_logits) | Exploratory** | 0.790 | 54.2 | +6.7 (+23.5 vs. MLP) | 89.7 | 3.0 | 55.2 | Tested at K = 9** |

*\*Pre-specified secondary score; shrank under deployment and widened matched Endodermis gap by +2.3 pp (> 2.0 pp).*  
*\*\*Evaluated under the frozen K = 9 protocol (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`); primary hypothesis unconfirmed.*

![Supplemental Figure S8. Cross-study unseen-root-tissue OOD rejection benchmark across 24 rotations](figures/figS8_ood_rejection_benchmark.png)

---

## Cryptographic Checksums of Frozen Protocol & Amendment 1

- **Locally frozen nine-study protocol (`v1.0`, no third-party timestamp)**: [`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) (`SHA-256: 089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`)
- **Locally frozen nine-study bundle (15 files)**: [`preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) (`SHA-256: 9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`)
- **Pre-unblinding Amendment 1 bundle (fold 113/277, DigiCert RFC 3161 `2026-12-30 20:28:55 UTC+8`, manifest also locks v1.0 protocol digest)**: [`preregistration/amendment1/amendment1_bundle.zip`](preregistration/amendment1/amendment1_bundle.zip) (`SHA-256: 0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0`)

---

## Reproducibility and Repository Layout

The release check verifies all 43 author–year references, the four main and ten supplemental figures, the four main and 20 supplemental tables, and the manuscript sources against the aggregate inputs. Set TECTONIC_CACHE_DIR to a populated local cache for offline compilation.

Raw scRNA-seq count matrices (`data/`) and cell-level prediction/label tables (`artifacts/`) are not redistributed (see [DATA.md](DATA.md)). From the published aggregate summary tables, this repository directly reproduces:

1. **Release, numerical, hygiene, protocol, and Amendment 1 verification** (Python 3.12 standard library only):
   ```sh
   python -B scripts/verify_exploratory.py
   python -B scripts/check_release.py
   ```
2. **Deterministic regeneration of all 14 figure sets (42 `.svg`/`.png`/`.pdf` files)**:
   ```sh
   python -B scripts/make_figures.py
   ```
3. **Analysis report rebuild** (Python 3.12 standard library + [Tectonic](https://tectonic-typesetting.github.io/) on `PATH` or via `TECTONIC=/path/to/tectonic`):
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

- **`report/`** — `v2.2.0` analysis report in PDF (`RootCellAI_Report.pdf`), Markdown, and LaTeX.
- **`figures/`** — All 14 deterministic figure sets (`fig1`–`fig4`, `figS1`–`figS10`) in `.svg`, 300-DPI `.png`, and vector `.pdf` (42 files, all text ≥ 8.0 pt before scaling, ≥ 7.5 pt printed).
- **`results/`** — [Pooled thinning quality control](results/manuscript/pooled442_qc.csv) complements the original frozen summaries.  Published aggregate CSV/JSON summaries: four-study baseline tables (`results/gate0..gate4/`), four-study OOD/controls/FACS/IG/ablation tables (`results/v2/` with `SHA256SUMS`), and nine-study evaluation tables (`results/k9/` with `SHA256SUMS`).
- **`preregistration/`** — Locally SHA-256-frozen `v1.0` nine-study protocol, 14 companion manifests/scripts, self-verifying `RootCellAI_v2_PREREG_v1.0_EN.zip`, and `amendment1/` containing the DigiCert RFC 3161-timestamped Amendment 1 archive (`.zip`, `.tsq`, `.tsr`), specification, and frozen checker.
- **`configs/` & `data/metadata/`** — Study manifests, ontology map, verified AGI gene sets, and public SRA/GEO sample accessions.
- **`src/`, `scripts/`, & `tests/`** — Core modeling/calibration/attribution modules, report/figure/release builders, and synthetic verification tests.

---

## Citation, Prior Version, and License

- Mu Liang (2027). *Root cap assignments and endodermal cell retention vary across single-cell studies of Arabidopsis roots.* [RootCellAI v2.2.0](https://github.com/Mu0531/RootCellAI/tree/v2.2.0).
- **Prior Version 1 Preprint & Archive** — *Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation.* Research Square DOI: https://doi.org/10.21203/rs.3.rs-12240588/v1; Zenodo archive DOI: https://doi.org/10.5281/zenodo.25632035. The current archive is prepared locally for a new version.
- **License** — Code and documentation are released under the MIT License ([LICENSE](LICENSE)). Underlying scRNA-seq matrices and third-party annotations remain subject to original study and scPlantDB terms; see [DATA.md](DATA.md).
