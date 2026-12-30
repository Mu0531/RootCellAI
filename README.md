# RootCellAI

**Cross-Study Calibration, Unseen-Tissue Rejection Failure, and Multi-Source Label Sensitivity in Plant Single-Cell Annotation**

Single-cell RNA sequencing (scRNA-seq) classifiers for plants are routinely evaluated on within-study random splits, where training and test cells share laboratory protocols, developmental sampling, and annotation pipelines. **RootCellAI (v2.0)** diagnoses how plant cell-type classifiers behave under progressively realistic cross-laboratory shifts across **52,384 closed-set *Arabidopsis thaliana* root cells** (`K = 4` diagnostic studies on `32,241` shared TAIR10/Araport11 AGI loci, plus `7,940` outside-closed-set cells), audits reference label provenance across four annotation sources including 200 independent FACS-retrained models, corrects three methodological interpretations from `v1.2.1`, and publishes a cryptographically locked preregistration (`v1.0`) for prospective nine-study validation (`K = 9`, `261,139` six-class cells; `0` outer-fold evaluations executed on the five expansion studies as of this release).

- **Technical Report (v2.0)**: [report/RootCellAI_Report.pdf](report/RootCellAI_Report.pdf) ([Markdown](report/RootCellAI_Report.md) · [LaTeX](report/RootCellAI_Report.tex))
- **Locked `K = 9` Preregistration (`v1.0`)**: [preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) · [preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) ([Guide](preregistration/README.md))
- **Data Governance & Reproducibility**: [DATA.md](DATA.md) · [Reproducibility & Repository Layout](#reproducibility-and-repository-layout) · [LICENSE](LICENSE)

---

## Headline Findings (`v1.2.1` → `v2.0`)

1. **Within-study random splits inflate Macro-F1 by +0.105 to +0.191 (`RQ1`, `v1.2.1` GPU weights).** Four-study equal-mean Macro-F1 drops from `0.833–0.955` on 5-fold random splits to `0.728–0.764` under leave-one-study-out (LODO) evaluation (`MLP P0`: `0.940 → 0.755`; `LightGBM`: `0.955 → 0.764`). Cross-study errors concentrate in bidirectional `Columella ↔ LRC` confusion that reverses dominant direction across studies, while nearest-centroid matching leads unseen-study `Endodermis` F1 (`0.90`).
2. **Held-out-study threshold selection stabilizes coverage; temperature scaling improves probability calibration (`RQ2`, `v1.2.1` GPU weights).** At a 90% coverage target, mean `|c − 0.90|` in percentage points across in-domain (`A`), inner-LODO scaled (`B`), and unscaled inner-LODO (`U`, `T = 1`) cutoffs is `4.6 / 3.1 / 1.9` (`LogReg`), `15.6 / 3.4 / 3.5` (`LightGBM`), `7.7 / 2.4 / 2.2` (`MLP P0`), and `9.4 / 2.8 / 2.4` (`MLP ensemble`). Inner-LODO temperature scaling (`B`) reduces `MLP P0` NLL from `1.66` (`U`) and `0.79` (`A`) to `0.63` (`B`) and 15-bin ECE from `0.17` (`0.166`) to `0.075`.
3. **Neural softmax and L2-kNN dual gates fail to reject unseen root tissues across laboratories (`RQ3`, `v2` CPU-retrained exact 11-tensor `ResidualMLP`).** Across 24 leave-one-tissue × leave-one-study rotations (96 fits per model family), `MLP-11 MSP-B` rejects only **30.66%** of held-out unseen root tissue cells at matched 90% known-tissue acceptance (**26.09%** under locked inner-LODO deployment at **91.46%** known acceptance), misaccepting **69.34%** of unseen-tissue cells. Pre-specified L2-kNN + MSP dual gates `5+5` and `8+2` improve matched rejection by only **+1.07 pp** and **+2.84 pp** (`< +10.0 pp` decision threshold; **No-Go**; 16-tensor sensitivity control: `+0.46 / +1.58 pp`).
4. **Dual-convention reporting, depth thinning, and multi-source label retraining expose hidden deployment risks (`RQ3`–`RQ4`).**
   - Secondary `MLP-11 Mahalanobis` shrinks from `45.42%` matched rejection (`+14.77 pp`) to `34.63%` under locked deployment (`+8.53 pp`, known coverage `92.91%`) while widening matched `Endodermis` absolute coverage gap by `+2.32 pp > 2.0 pp` (not promoted).
   - In external `GSE167135` leaf controls (`5,349` cells), the trivial `Detected AGIs` baseline alone rejects **58.27%** of guard cells under deployment (`2.90%` in deep `ATML1p` vs. `92.71%–96.42%` in shallow `TMMp`), warning against unstratified single-study cross-organ claims.
   - Binomial UMI thinning of all `52,384` known-root cells to `10%` UMI induces **+20.91 pp** deployed false-rejection drift on `LightGBM -max(raw_logits)` (**+7.22 pp** on QC-retained `≥ 200`-gene cells), whereas at `TMMp` mesophyll median depth (`450` / `442` UMI) thinned root rejection is **19.47%** / **19.63%** vs. **92.31%** on same-depth `TMMp` leaf mesophyll.
   - Multi-source auditing shows `CellBlaster` is **100.00% identical (`κ = 1.000`)** to `scPlantDB` on `48,532` shared 6-class cells (non-independent), `Shahan 2022` agrees on **87.75% (`κ = 0.845`)** across three reused libraries, and cluster-free FACS references (`PRJNA323955` + `GSE7631`) agree on **60.42% (`κ = 0.524`)**; across 200 FACS-retrained models, `MLP-11` dual gates remain No-Go (`+1.94 / +3.75 pp`), while `LightGBM -max(raw_logits)` retains `+13.59 pp` matched gain but breaches deployment coverage stability (`MAD = 7.86 pp > 5.0 pp`).
5. **Three historical `v1.2.1` corrections.** (i) In `v1.2.1`'s 3,873-gene `B ∪ C ∪ D` deletion (`−0.0039` on `MLP P0`), organelle loci (`B`, 120) hit **0 HVGs in all 33/33 splits**, ribosomal loci (`C`, 246) hit `0–27` HVGs, and Denyer protoplasting loci (`D`, 3,533) hit `460–597` HVGs; single-panel `D` deletion beats 10/10 HVG-matched random deletions (`A1`) yet still changes 3-seed `MLP` LODO Macro-F1 by **−0.26 pp** relative to the unablated baseline (`LogReg −0.91 pp`, `LightGBM +0.41 pp`), showing no consistent cross-study gain over full features. (ii) Sparse 6-locus suberin-panel counts (`3 / 0 / 84 / 3`) are reported strictly descriptively without causal protoplasting claims. (iii) Replacing 64-step uniform midpoint IG (`14.1%` median / `75.8%` GPU [`67.2%` CPU] P95 residual) with `α = t^4` + 256-point Gauss–Legendre `float64` quadrature lowers `MLP-11` protocol residual P95 to **2.17 × 10⁻¹⁵** across `4,879` `Endodermis` cells (`3.81 × 10⁻⁷` native `float32` endpoint check) and `9.52 × 10⁻¹⁶` across `243,950` real-reference paths (`487,900` total paths across `MLP-11` and `MLP-16`; early `α ≤ 0.01` variation share `71.53% → 0.39%`; zero vs. real-reference Spearman `0.915` absolute / `0.601` signed, `40/50` Top-50 overlap), updating primary marker enrichment from `6/12` to **7/12** (`SRP171040` `MLP-11`: `2/50` [`AT1G16390`, `AT5G57620`], `q = 0.0061`).

![Figure 6: Cross-study unseen-root-tissue OOD rejection benchmark across 24 leave-tissue x leave-study rotations](figures/fig6_ood_rejection_benchmark.png)

---

## Retained Closed-Set Summary (`RQ1`–`RQ2`, `v1.2.1` GPU Weights)

| Model (`v1.2.1` GPU provenance) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | A \|c−0.90\| (pp) | B \|c−0.90\| (pp) | U \|c−0.90\| (pp) | B−A Endo Gap (pp) | B−A Sel. Risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| MLP P0 (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.26 | +3.0 |
| MLP ensemble | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.90 | +3.2 |

![Figure 2: Within-study random splits vs. unseen-study (LODO) Macro-F1, paired drop, and per-class LODO F1](figures/fig2_rq1_generalization.png)

---

## Cross-Study Unseen-Tissue OOD Rejection & Controls (`RQ3`–`RQ4`, `v2` CPU Weights)

All OOD rejection metrics across the 24 leave-one-tissue × leave-one-study rotations are reported side by side under **Matched 90% known-tissue acceptance** and **Locked inner-LODO deployment**:

| Model & OOD Scorer (`24` rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. Own MSP-B (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `MLP-11 MSP-B` (exact `v1.2.1` arch.) | Baseline | 0.729 | 30.66 | +0.00 | 91.46 | 2.40 | 26.09 | Reference |
| `MLP-11 L2-kNN + MSP (5+5)` | Primary gate | 0.734 | 31.72 | +1.07 | 91.32 | 2.32 | 27.08 | **No-Go** |
| `MLP-11 L2-kNN + MSP (8+2)` | Primary gate | 0.740 | 33.50 | +2.84 | 91.05 | 2.35 | 29.61 | **No-Go** |
| `MLP-16 L2-kNN + MSP (5+5 / 8+2)` | Arch. dev. ctrl | 0.741 / 0.743 | 31.68 / 32.80 | +0.46 / +1.58 | 90.71 / 90.32 | 2.58 / 2.55 | 27.74 / 30.16 | **No-Go** |
| `MLP-11 Mahalanobis (128D)` | Secondary* | 0.791 | 45.42 | +14.77 | 92.91 | 3.96 | 34.63 | Not promoted* |
| `LogReg MSP-B` | Aux. baseline | 0.755 | 34.28 | +0.00 | 93.16 | 3.16 | 24.26 | Reference |
| `LightGBM MSP-B` | Aux. baseline | 0.798 | 47.48 | +0.00 | 87.44 | 4.10 | 51.03 | Reference |
| `LightGBM -max(raw_logits)` | Exploratory** | 0.790 | 54.17 | +6.69 (+23.51 vs. MLP-11) | 89.71 | 3.01 | 55.24 | **Prereg. `K = 9`** |

*\*Pre-specified secondary diagnostic score; shrinks under deployment and widens matched `Endodermis` absolute coverage gap by `+2.32 pp > 2.0 pp`.*  
*\*\*Exploratory post-No-Go lead locked as the single confirmatory candidate in `preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`.*

![Figure 7: Permutations, GSE167135 ATML1p/TMMp depth confounding, known-root UMI thinning, and multi-source label audit](figures/fig7_controls_depth_labels.png)

![Figure 8: Converged MLP-11 Integrated Gradients (487,900 real-reference paths) and single-category B/C/D HVG-matched ablations](figures/fig8_ig_ablation_corrections.png)

---

## Locked `K = 9` Study-Expansion Preregistration (`v1.0`)

To evaluate `LightGBM -max(raw_logits)` vs. `MLP-11 MSP-B` prospectively without post-hoc selection, [`preregistration/`](preregistration/README.md) locks the cohort, preprocessing, single primary hypothesis, four simultaneous pass gates (`+10.0 pp` equal-study matched rejection gain across `S_new`, `≥ 4/5` `S_new` studies positive, risk `Δ ≤ +1.0 pp` and `Endodermis` abs. gap `Δ ≤ +2.0 pp`, and 7-fold inner-LODO deployed `MAD ≤ 5.0 pp`), and Target-Host Bitwise Parity Gate (`53/53` `AB/BA` permanent arrays `bitwise_equal == True` on `SRP171040 ↔ SRP173393` prior to unlocking `K = 9`):

- **Protocol (`v1.0`)**: [`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) (`SHA-256: 089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1`)
- **Self-verifying bundle**: [`preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`](preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) (`SHA-256: 9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db`)
- **Prior `S_new` exposure**: **0 outer-fold fits and 0 outer-fold metric evaluations** across `SRP166333`, `SRP169576`, `SRP267870`, `SRP285817`, and `SRP394711` (`31` libraries, `208,755` six-class cells; `28` primary rotations, `23` `Endodermis`-applicable rotations).

---

## Reproducibility and Repository Layout

Because raw expression matrices (`data/`) and cell-level prediction/label tables (`artifacts/`) are not redistributed (see [DATA.md](DATA.md)), this repository directly supports:

1. **Release, numerical, hygiene, and preregistration verification** (Python 3.12 standard library only):
   ```sh
   python -B scripts/check_release.py
   ```
2. **Deterministic regeneration of all 10 figure sets (`30` `.svg`/`.png`/`.pdf` files from published CSVs)**:
   ```sh
   python -B scripts/make_figures.py
   ```
3. **Deterministic technical report rebuild** (Python 3.12 standard library + [Tectonic](https://tectonic-typesetting.github.io/) on `PATH` or via `TECTONIC=/path/to/tectonic`):
   ```sh
   python -B scripts/build_report.py
   ```
4. **Synthetic unit & preregistered decision-engine tests**:
   ```sh
   python -B preregistration/test_decision.py
   python -B -m pytest tests -v -ra -p no:cacheprovider
   ```

### Directory Overview

- **`report/`** — v2.0 technical report in PDF (`RootCellAI_Report.pdf`), Markdown, and LaTeX.
- **`figures/`** — All 10 deterministic figure sets (`fig1`–`fig8`, `figS1`, `figS2`) in `.svg`, 300-DPI `.png`, and vector `.pdf` (`30` files, all text `≥ 7.5 pt`).
- **`results/`** — Published aggregate CSV summaries: retained `v1.2.1` tables (`results/gate0..gate4/`) and `v2.0` OOD, permutation, leaf-depth, UMI-thinning, multi-source label, IG-quadrature, and controlled-ablation summaries (`results/v2/`, with `SHA256SUMS`).
- **`preregistration/`** — Formal `v1.0` `K = 9` study-expansion preregistration protocol, 14 companion manifests/scripts, and self-verifying `RootCellAI_v2_PREREG_v1.0_EN.zip`.
- **`configs/` & `data/metadata/`** — Study manifests, ontology map, verified AGI gene sets, and public SRA/GEO sample accessions.
- **`src/`, `scripts/`, & `tests/`** — Core modeling/calibration/attribution modules, report/figure/release builders, and synthetic unit tests.

---

## Citation and License

- **RootCellAI (v2.0)** — Mu Liang (2026). *Cross-Study Calibration, Unseen-Tissue Rejection Failure, and Multi-Source Label Sensitivity in Plant Single-Cell Annotation.*
- **Code & Documentation License**: MIT License ([LICENSE](LICENSE)). Source scRNA-seq matrices and third-party annotations remain subject to original study and scPlantDB terms and are not redistributed; see [DATA.md](DATA.md).
