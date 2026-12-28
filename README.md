# RootCellAI

**Do plant cell-type classifiers still work on data from another lab?**

Single-cell RNA sequencing measures gene activity cell by cell, and machine-learning models are increasingly used to identify each cell's type. These models are often tested on random splits, where training and test cells come from the same studies. RootCellAI asks what happens when the test study has never been seen, using 52,384 *Arabidopsis* root cells from four independent studies (labels from scPlantDB).

- **Preprint (Research Square):** [Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation](https://doi.org/10.21203/rs.3.rs-12240588/v1) ([Zenodo Archive](https://doi.org/10.5281/zenodo.25632035))
- **Technical Report**: [report/RootCellAI_Report.pdf](report/RootCellAI_Report.pdf) ([Markdown](report/RootCellAI_Report.md) · [LaTeX](report/RootCellAI_Report.tex))
- **Code & Data Guide**: [Reproducibility & Structure](#reproducibility-and-repository-structure) · [DATA.md](DATA.md) · [LICENSE](LICENSE)

---

## Core Findings

- **Random splits are optimistic.** Average Macro-F1 is 0.83–0.95 across models on random splits, but only 0.73–0.76 on unseen studies.
- **Complex models lose most of their edge.** LightGBM beats a nearest-centroid baseline by 0.12 on random splits, but by only 0.04 on unseen studies.
- **Set the confidence cutoff on held-out studies.** When aiming to accept 90% of cells, an MLP cutoff tuned on random folds accepts only 82% in a new study; one tuned on held-out training studies accepts 90–91%.
- **The root cap is a weak spot.** Columella and lateral root cap cells are often confused, and the direction of the error differs between studies.

![Figure 2: Random splits vs. unseen-study (LODO) Macro-F1, performance drop, and per-class LODO F1](figures/fig2_rq1_generalization.png)

---

## Data and Experimental Design

Five candidate *A. thaliana* root droplet scRNA-seq studies in scPlantDB (He et al., 2024) were audited before modeling; SRP330542 (Graeff et al., 2021) contained only brassinosteroid-perturbed libraries with no untreated wild-type controls and was excluded. Across the remaining four studies (9 Col-0 wild-type or developmental reporter libraries across 19 sequencing runs), 88,520 H5AD records were deduplicated and filtered (removing 14,764 mutant rows, 316 conflicting rows, and 13,116 consistent duplicates) to 60,324 QC-passing cells across 32,241 shared TAIR10/Araport11 AGI genes:

- **52,384 closed-set cells** across 6 major root tissues (`Columella`, `Cortex`, `Endodermis` [4,879 cells], `Epidermis`, `LRC`, `Stele`), evaluated across 33 fold-isolated partitions (5 stratified random folds, 4 outer leave-one-study-out [LODO] folds, 12 inner in-domain folds [A], and 12 inner held-out-study folds [B] with matched validation sizes).
- **7,940 outside-closed-set cells** held out of training and threshold selection: 3,584 cell-cycle phase labels (`G2/M phase` 1,619, `S phase` 1,425, `G1/G0 phase` 540), 1,795 `Meristematic cell`, 1,393 `Unknow`, 911 unresolved `Root cap`, and 257 `Stem cell niche`.
- **Suberin-associated Endodermis subgroup**: only 1 of 4 studies reached ≥ 50 positive cells (≥ 2 of 6 suberin genes detected; counts: 3, 0, 84, 3), so subgroup modeling was not run beyond descriptive counts (Supplementary Figure S2 in the report).

| Study | Publication | H5AD Rows | Closed-Set n | Outside n | Ref. Endodermis (%) | Outer LODO Train N | Suberin ≥2/6 (+ / −) |
|---|---|---:|---:|---:|---:|---:|---:|
| SRP171040 | Ryu et al. (2019) | 33,956 | 20,631 | 549 | 2,230 (10.8%) | 31,753 | 3 / 2,227 |
| SRP173393 | Denyer et al. (2019) | 13,252 | 7,750 | 3,514 | 452 (5.8%) | 44,634 | 0 / 452 |
| SRP182008 | Zhang et al. (2019) | 13,514 | 11,877 | 1,637 | 854 (7.2%) | 40,507 | 84 / 770 |
| SRP235541 | Wendrich et al. (2020) | 27,798 | 12,126 | 2,240 | 1,343 (11.1%) | 40,258 | 3 / 1,340 |
| **Total** | **4 studies** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | **33 folds (min 1,306)** | **1/4 ≥ 50 (not modeled)** |

![Figure 1: Cohort selection with parallel closed-set and outside-set branches, tissue mix, and cross-study split sizes](figures/fig1_cohort_splits.png)

*Scope note:* All metrics measure agreement with scPlantDB silver-standard annotations across four independent studies (K = 4).

---

## RQ1: Within-Study vs. Cross-Study Generalization

All five model configurations—Centroid, L2-regularized LogReg, LightGBM, single-seed MLP (seed 20261222), and 3-seed MLP ensemble—were trained with fold-isolated preprocessing: training-only top-2,000 HVG selection via Seurat v3 (`batch_key="study"`), CP10K + log1p normalization, and training-fitted z-score standardization clipped to ±10. Higher-capacity models gained the most over Centroid on random splits (+0.12 for LightGBM), yet most of that margin disappeared on unseen studies (+0.04 over Centroid).

Per-class results highlight two contrasting patterns:

- **Bidirectional root-cap confusion (Columella ↔ LRC):** Columella (mean LODO F1 0.42–0.51) and LRC (0.51–0.63) drove cross-study error, reversing dominant direction between studies (75–84% of Columella predicted as LRC in SRP171040 vs. 64–77% of LRC predicted as Columella in SRP173393) while showing mutual confusion in SRP182008 and SRP235541.
- **Centroid leads Endodermis F1:** Across unseen studies, the nearest-centroid baseline achieved the highest mean Endodermis F1 (**0.90**, vs. 0.82–0.84 for LogReg, LightGBM, and MLP). Probabilistic models still ranked Endodermis well (average precision [AP] 0.90–0.94), with study-specific misclassification into Epidermis (13.5% in SRP173393), Cortex (13.3% in SRP182008), and Stele (22.0% in SRP235541) for the single-seed MLP.

*(Per-study confusion matrices and Endodermis precision–recall curves are in Figure 3 and Supplementary Figure S1 of the [technical report](report/RootCellAI_Report.pdf).)*

| Model | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | A \|c−0.90\| (pp) | B \|c−0.90\| (pp) | U \|c−0.90\| (pp) | B−A Endo Gap (pp) | B−A Sel. Risk (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| MLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.26 | +3.0 |
| MLP ensemble | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.90 | +3.2 |

*Note:* B − A was the original primary comparison. Mean `|c − 0.90|` is reported in percentage points (pp) across the 4 held-out studies (`results/gate3/locked.csv`).

---

## RQ2: Calibration and Selective Threshold Transfer

For identical outer-LODO classifiers, we compared three calibration states using maximum softmax probability (MSP) cutoffs targeting 90% coverage:

- **In-domain scaling (A):** temperature $T$ and 90%-target MSP cutoff $\tau$ fitted on 3-fold stratified in-domain out-of-fold predictions of the 3 training studies.
- **Held-out-study scaling (B):** $T$ and $\tau$ fitted on inner-LODO (leave-one-training-study-out) predictions of the same 3 training studies.
- **Uncalibrated (U):** no temperature scaling ($T = 1$), with $\tau$ selected on the same held-out training studies (inner-LODO out-of-fold predictions, per `src/calibrate.py`).

Comparing all three states separates two distinct effects:

1. **Coverage accuracy comes from choosing the cutoff on held-out studies, not from temperature scaling.** In-domain tuning (A) produced overly strict cutoffs (MLP mean $\tau_A = 0.92$) and under-covered 4 of 4 unseen studies (mean coverage 82%, mean $|c - 0.90| = 7.7$ pp). Choosing $\tau$ on held-out training studies brought mean coverage error down to **2.4 pp under B** (mean coverage 91%) and **2.2 pp under U** (mean coverage 90%)—with the same pattern across every model (A / B / U: LogReg 4.6 / 3.1 / 1.9 pp, LightGBM 15.6 / 3.4 / 3.5 pp, MLP 7.7 / 2.4 / 2.2 pp, MLP ensemble 9.4 / 2.8 / 2.4 pp).
2. **Temperature scaling improves probability calibration (NLL and ECE), not coverage error.** On the single-seed MLP, held-out-study temperature scaling (B) reduced NLL from 1.66 (U) and 0.79 (A) to 0.63 (B), and reduced 15-bin ECE from 0.17 (U) and 0.13 (A) to 0.075 (B).

At a fixed equal 90% acceptance rate, B vs. A swapped only 51–66 cells per study in the single-seed MLP (< 0.75% of accepted cells), confirming that selective-acceptance differences stem mainly from threshold placement rather than score reordering. However, held-out-study calibration did not eliminate study-specific Endodermis coverage gaps (−8.8 to +6.5 pp under B; see Figure 5 in the [technical report](report/RootCellAI_Report.pdf)).

![Figure 4: Reliability diagrams for single-seed MLP and four-model U/A/B NLL, ECE, and Brier score comparison](figures/fig4_calibration_reliability.png)

---

## RQ3: Error Modes, Attribution Limits, and Candidate Confounder Ablation

Uncalibrated high confidence ($T = 1$, MSP ≥ 0.90) covered 92.8%–94.7% of closed-set cells in the single-seed MLP and included concentrated Endodermis disagreements (642 FP in SRP171040; 276 FN in SRP235541; 467 nearest-UMI matched pairs). Positive Top-50 Endodermis attribution lists met BH-FDR $q \le 0.05$ against the 6-gene Shahan et al. (2022) marker panel (A) in 6 of 12 tests. Because the marker panel and labels share sources, this is not independent validation. While native LightGBM TreeSHAP satisfied additive completeness within $1.0 \times 10^{-11}$, 64-step zero-baseline Integrated Gradients on the single-seed MLP had large completeness residuals (14.1% median, 75.8% P95 relative residual), so MLP attributions are reported only as qualitative reference.

Deleting the 3,873-gene candidate confounder union (B ∪ C ∪ D: 120 organelle, 246 cytosolic 80S ribosomal, and 3,533 Denyer bulk protoplasting-induced genes) across all 33 folds (99 fits) lowered random-split F1 without consistently improving LODO Macro-F1, and the effect cannot be attributed to any single gene category.

| Model | LODO Macro-F1 (orig → abl (Δ)) | LODO Endo AP (orig → abl (Δ)) | B−A \|c−0.90\| (orig → abl (Δ)) | B Endo Gap (orig → abl (Δ)) |
|---|---|---|---|---|
| LogReg | 0.753 → 0.744 (−0.0089) | 0.900 → 0.912 (+0.012) | −0.015 → −0.0046 (+0.011) | −0.022 → −0.014 (+0.0077) |
| LightGBM | 0.764 → 0.764 (+0.00093) | 0.940 → 0.946 (+0.0061) | −0.122 → −0.107 (+0.015) | −0.067 → −0.050 (+0.017) |
| MLP (seed 20261222) | 0.755 → 0.751 (−0.0039) | 0.909 → 0.904 (−0.0047) | −0.053 → −0.029 (+0.023) | −0.021 → −0.0082 (+0.013) |
| MLP ensemble | Not run | — | — | — |

![Figure 6: High-confidence Endodermis errors, cross-split attribution stability, marker enrichment and IG error, and 3,873-gene confounder ablation](figures/fig6_rq3_error_attribution_ablation.png)

---

## Reproducibility and Repository Structure

### What Is Directly Reproducible Here

Because raw expression matrices (`data/`) and cell-level prediction/model arrays (`artifacts/`) are not redistributed (see [DATA.md](DATA.md)), this public repository directly supports:

1. **Release & summary-table verification** (Python 3.12 standard library only):
   ```sh
   python -B scripts/check_release.py
   # or via GNU Make:
   make verify
   ```
2. **Deterministic technical report rebuild** (Python 3.12 standard library + [Tectonic](https://tectonic-typesetting.github.io/) on `PATH` or via `TECTONIC=/path/to/tectonic`):
   ```sh
   python -B scripts/build_report.py
   # or via GNU Make:
   make report
   ```
3. **CSV-backed figure regeneration** (Figures 1, 2, 4, 6, S1, and S2):
   ```sh
   python -B scripts/make_figures.py --csv-only
   ```
4. **Synthetic unit & negative-control tests** (cross-platform Linux/Windows CPU; CUDA tests skip automatically without a GPU):
   ```sh
   python -B -m pytest tests -v -ra -p no:cacheprovider
   ```

### Full Retraining & Curve-Based Figure Regeneration

Full end-to-end retraining and regeneration of Figures 3 and 5 (`scripts/make_figures.py`, which reads local PR and risk-coverage curve arrays from `--artifacts-dir`) require:

1. Acquiring the four *A. thaliana* root H5AD matrices and marker tables from scPlantDB per [DATA.md](DATA.md) and exporting AGI sparse matrices with R (`src/data/export_agi.R`).
2. Installing the Python environment from `pyproject.toml` / `uv.lock` (or using `Dockerfile` for CPU baselines; GPU MLP runs used PyTorch with CUDA).
3. **Optional workspace provenance checks**: The training/calibration runners (`run_gate1.py`, `run_gate2.py`, `run_gate3.py`, `run_gate4_fits.py`, `src/tasks.py`) warn and skip checksum assertions when optional original-workspace files (such as `results/gate1/environment.json` or an original local Git history directory) are absent.

### Repository Layout

- **`report/`** — Technical report in PDF (`RootCellAI_Report.pdf`), Markdown, and LaTeX.
- **`figures/`** — All 8 figure sets (`fig1`–`fig6`, `figS1`, and `figS2`) in `.svg`, 300 DPI `.png`, and vector `.pdf` (24 files).
- **`results/`** — Published aggregate CSV summary tables across cohort auditing, classification, calibration/abstention, error review, attribution, and ablation.
- **`configs/`** — Study manifests, ontology mapping (`cell_ontology_map.csv`), and marker/confounder gene lists.
- **`data/metadata/samples.csv`** — Public GEO/SRA sample accession table (no raw counts or cell-level data).
- **`src/`** — Core preprocessing, modeling, calibration, attribution, and evaluation modules.
- **`scripts/`** — Report builder (`build_report.py`), release checker (`check_release.py`), figure generator (`make_figures.py`), and stage analysis scripts.
- **`tests/`** — Synthetic unit and negative-control tests (no private data required).
- **Root-level stage entrypoints** (kept at original paths for script compatibility):
  - *Cohort audit & checks*: `gate0.py`, `gate0.cmd`, `check_counts.py`, `check_identity.py`, `check_duplicates.py`, `verify_gate0.py`
  - *Classification, calibration & ablation runners*: `gate1.cmd`, `benchmark_gate1.py`, `run_gate1.py`, `run_gate2.py`, `run_gate3.py`, `run_gate4_fits.py`

---

## Citation and License

If you use this benchmark code or report, please cite:

- **RootCellAI** — Mu Liang (2026). *Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation.*
- **Source datasets & harmonization** — Ryu et al. (2019), Denyer et al. (2019), Zhang et al. (2019), Wendrich et al. (2020), and scPlantDB (He et al., 2024, *Nucleic Acids Research* 52(D1):D1629–D1638). Full bibliography in [report/RootCellAI_Report.pdf](report/RootCellAI_Report.pdf).

Code and documentation in this repository are released under the **MIT License** ([LICENSE](LICENSE)). Underlying single-cell datasets and scPlantDB annotations remain subject to their original authors' and database terms and are not redistributed here; see [DATA.md](DATA.md).
