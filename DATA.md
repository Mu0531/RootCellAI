# Data Sources and Governance

RootCellAI analyzes public *Arabidopsis thaliana* single-cell and sorted-lineage transcriptomic datasets. **No raw sequencing reads, count matrices, fitted model weights, cell-level annotations, or cell-level prediction tables are redistributed in this repository.** Only public accession metadata (`data/metadata/samples.csv`, `preregistration/samples_prereg_k9.csv`), verified TAIR10/Araport11 AGI locus lists (`configs/`), and aggregate study/tissue/model-level CSV summary tables (`results/`) are included.

---

## 1. Diagnostic Root Cohort (`K = 4`, `S_old`, `52,384` Six-Class Cells)

| Study (SRA) | BioProject / GEO | Original Publication | Status in `RQ1`–`RQ4` | Notes |
|---|---|---|---|---|
| `SRP171040` | `PRJNA507252` / `GSE123013` | Ryu et al. (2019), *Plant Physiology* 179(4):1444–1456 | **Included (`S_old`)** | 3 Col-0 / WER-GFP wild-type/reporter libraries (`20,631` closed-set, `549` outside); `rhd6` and `gl2` mutants excluded |
| `SRP173393` | `PRJNA509920` / `GSE123818` | Denyer et al. (2019), *Developmental Cell* 48(6):840–852.e5 | **Included (`S_old`)** | 2 Col-0 / pMIR166A:erGFP libraries (`7,750` closed-set, `3,514` outside); `shr-3` mutant excluded; bulk Table S1 defines locus set `D` |
| `SRP182008` | `PRJNA517021` | Zhang et al. (2019), *Molecular Plant* 12(5):648–660 | **Included (`S_old`)** | 1 Col-0 wild-type library (`11,877` closed-set, `1,637` outside) |
| `SRP235541` | `PRJNA594539` / `GSE141730` | Wendrich et al. (2020), *Science* 370(6518):eaay4970 | **Included (`S_old`)** | 3 Col-0 wild-type libraries (`12,126` closed-set, `2,240` outside); consistent duplicate barcodes collapsed to highest UMI, conflicting keys removed |
| `SRP330542` | `PRJNA750934` / `GSE181178` | Graeff et al. (2021), *Molecular Plant* 14(12):1985–1999 | **Excluded** | Brassinosteroid-perturbed libraries only; 0 untreated wild-type controls |

---

## 2. External Diagnostic Controls and Multi-Source Label Audit Inputs (`v2.0`)

- **Cross-organ leaf positive control (`GSE167135` / `SRP307271`)**: Lopez-Anido et al. (2021), *Developmental Cell* 56(7):1043–1055.e4 (`5,349` QC-passing leaf cells across `Mesophyll` [`1,938`] and `Leaf guard cell` [`3,411`] in `SRX10136411` [`ATML1p`] and `SRX10136412–14` [`TMMp` replicates 1–3], harmonized via scPlantDB). Reported strictly as a single-study exploratory control due to within-study `ATML1p` vs. `TMMp` depth differences (`results/v2/leaf_library_confounding.csv`).
- **Independent FACS-sorted root lineage bulk references (`RQ4`, cluster-free label projection)**:
  - `PRJNA323955` / `GSE89340`: Li et al. (2016), *Developmental Cell* 39(4):508–522 (`39` sorted *A. thaliana* root-lineage RNA-seq libraries).
  - `GSE7631`: Gifford et al. (2008), *PNAS* 105(2):803–808 (same-batch FACS root-lineage microarrays used for directional root-cap verification).
- **Comparative single-cell annotation sources (`RQ4`)**:
  - `scPlantDB` (He et al., 2024, *Nucleic Acids Research* 52(D1):D1629–D1638; DOI: `10.1093/nar/gkad706`).
  - `CellBlaster` harmonized *A. thaliana* root metadata (audited on `48,532` shared closed-set cells; `100.00%` identical to `scPlantDB`, confirming shared upstream annotation provenance).
  - `Shahan et al. (2022)` root atlas metadata (`GSE152766`, audited on `11,002` shared 6-class cells across three reused `SRP171040`/`SRP173393` libraries).

---

## 3. Preregistered `K = 9` Study-Expansion Cohorts (`S_new`, `208,755` Six-Class Cells)

Audited for accession disjointness and integer count integrity during zero-training pre-lock admission ([`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md), [`preregistration/samples_prereg_k9.csv`](preregistration/samples_prereg_k9.csv), [`preregistration/support_k9.csv`](preregistration/support_k9.csv)). **Zero outer-fold model fits or evaluations have been run on `S_new` as of v2.0:**

| Study (SRA) | GEO / BioProject | Original Publication | Eligible WT Libraries | Six-Class Cells | Evaluable Primary Rotations |
|---|---|---|---:|---:|---:|
| `SRP166333` | `GSE121619` / `PRJNA498068` | Jean-Baptiste et al. (2019), *The Plant Cell* 31(5):993–1011 | 3 (control `38°C 0h` WT) | 11,467 | 6 |
| `SRP169576` | `GSE122687` / `PRJNA506139` | Shulse et al. (2019), *Cell Reports* 27(7):2241–2247.e4 | 4 (untreated Col-0 WT) | 5,097 | 5 (`Endodermis = 40 < 50`) |
| `SRP267870` | `GSE152766` / `PRJNA640262` | Shahan et al. (2022), *Developmental Cell* 57(4):543–560.e9 | 12 (fresh WT droplet; reused libs excluded) | 96,431 | 6 |
| `SRP285817` | `GSE158761` / `PRJNA666113` | Gala et al. (2021), *The Plant Cell* 33(7):2197–2220 | 3 (`Col-0` lateral root primordia WT) | 6,753 | 5 (`Columella = 0`) |
| `SRP394711` | `GSE212230` / `PRJNA874247` | Nolan et al. (2023), *Science* 379(6639):eadf4721 | 9 (untreated time-0 / mock WT) | 89,007 | 6 |
| **`S_new` Total** | **5 expansion studies** | — | **31 libraries** | **208,755** | **28 primary (23 Endo-app.)** |
| **`K = 9` Total** | **`S_old` (4) + `S_new` (5)** | **31,910 shared AGI loci** | **40 libraries** | **261,139** | — |

---

## 4. Auxiliary Gene Panels (`configs/`, Verified TAIR10/Araport11 AGI IDs Only)

- **6-AGI `Endodermis` marker panel (`A`, `configs/gate4/endodermis.csv`)**: Shahan et al. (2022), Datasets 2F/2G (`AT1G16390`, `AT1G30750`, `AT3G54220`, `AT4G16270`, `AT5G46600`, `AT5G57620`).
- **120-AGI organelle panel (`B`, `configs/gate4/organelle.csv`)**: `ATMG` mitochondrial and `ATCG` plastid loci in the `32,241`-AGI feature set.
- **246-AGI cytosolic 80S ribosomal panel (`C`, `configs/gate4/ribosome.csv`)**: Salih et al. (2020), *Biochemical Journal* 477(16):3019–3032 (Table S2).
- **3,533-AGI bulk protoplasting-induced panel (`D`, `configs/gate4/protoplasting.csv`)**: Denyer et al. (2019), Table S1 (`log2FC ≥ 1`, `q < 0.05`).
- **6-AGI suberin-associated panel (`configs/suberin_genes.csv`)**: Serra & Geldner (2022), *New Phytologist* 235(3):848–866 (`AT3G11430`, `AT5G58860`, `AT5G41040`, `AT5G22500`, `AT3G44540`, `AT3G44550`).

---

## 5. Licensing and Non-Redistribution Governance

- While the scPlantDB article (He et al., 2024) is published under CC BY-NC 4.0, no separate open redistribution license covers the downloadable H5AD archives or third-party cell-level annotations, and underlying sequencing studies remain subject to their original authors' and NCBI GEO/SRA/ENA terms.
- Accordingly, RootCellAI treats all raw/harmonized expression matrices and cell-level annotations as local-analysis-only inputs and **never redistributes** them in public releases. Code and documentation authored in this repository are licensed under the MIT License ([`LICENSE`](LICENSE)).
