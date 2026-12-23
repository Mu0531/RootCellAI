# Data Sources and Governance

RootCellAI analyzes public *Arabidopsis thaliana* root droplet single-cell RNA sequencing (scRNA-seq) datasets harmonized in **scPlantDB** (He et al., 2024). **No raw sequencing reads, expression matrices, cell-level annotations, derived count tables, or fold-split indices are redistributed in this repository.** Only public sample metadata (`data/metadata/samples.csv`), static gene lists (`configs/`), and aggregate study/model-level CSV summary tables (`results/`) are included.

## Included and Excluded Studies

| Study (SRA) | BioProject / GEO | Original Publication | Status in RootCellAI | Notes |
|---|---|---|---|---|
| `SRP171040` | `PRJNA507252` / `GSE123013` | Ryu et al. (2019), *Plant Physiology* 179(4):1444–1456 | **Included** | 3 Col-0 / WER-GFP wild-type/reporter libraries; `rhd6` and `gl2` mutants excluded |
| `SRP173393` | `PRJNA509920` / `GSE123818` | Denyer et al. (2019), *Developmental Cell* 48(6):840–852.e5 | **Included** | 2 Col-0 / pMIR166A:erGFP libraries; `shr-3` mutant and bulk samples excluded from single-cell cohort (bulk protoplasting DE table used for confounder list D) |
| `SRP182008` | `PRJNA517021` | Zhang et al. (2019), *Molecular Plant* 12(5):648–660 | **Included** | 1 Col-0 wild-type library |
| `SRP235541` | `PRJNA594539` / `GSE141730` | Wendrich et al. (2020), *Science* 370(6518):eaay4970 | **Included** | 3 Col-0 wild-type libraries; duplicate barcode keys deduplicated (conflicting keys removed, highest-UMI consistent record retained) |
| `SRP330542` | `PRJNA750934` / `GSE181178` | Graeff et al. (2021), *Molecular Plant* 14(12):1985–1999 | **Excluded** | Brassinosteroid-perturbed libraries only (`bri` TRIPLE / T-RESCUE); 0 untreated wild-type controls |

Public GEO/SRA sample accessions audited during study screening are listed in [`data/metadata/samples.csv`](data/metadata/samples.csv).

## Harmonized Source: scPlantDB

All count matrices (`raw/X`) and harmonized cell-type annotations (`obs/Celltype`) were obtained from **scPlantDB** (<https://biobigdata.nju.edu.cn/scplantdb/dataset>):

- **Citation**: He, Z., Luo, Y., Zhou, X., Zhu, T., Lan, Y., & Chen, D. (2024). scPlantDB: a comprehensive database for exploring cell types and markers of plant cell atlases. *Nucleic Acids Research*, 52(D1), D1629–D1638. DOI: `10.1093/nar/gkad706`.
- **Additional reference files**: Species marker table (`arabidopsis_thaliana.marker_fd.csv.gz`) and genome annotation archive (`arabidopsis_thaliana.zip`) from scPlantDB.
- **Auxiliary gene lists** (stored as AGI IDs in `configs/`):
  - 6-gene Endodermis marker panel (A): Shahan et al. (2022), *Developmental Cell* 57(4):543–560.e9 (Datasets 2F/2G).
  - 246 cytosolic 80S ribosomal loci (C): Salih et al. (2020), *Biochemical Journal* 477(16):3019–3032 (Table S2).
  - 3,533 bulk protoplasting-induced loci (D): Denyer et al. (2019), *Developmental Cell* 48(6):840–852.e5 (Table S1, log2FC ≥ 1, q < 0.05).
  - 6-gene suberin-associated panel: Serra & Geldner (2022), *New Phytologist* 235(3):848–866.

## Licensing and Non-Redistribution

- While the scPlantDB publication is distributed under CC BY-NC 4.0, no separate open redistribution license was identified covering the downloadable H5AD files, marker tables, or reference archives themselves.
- Original sequencing studies remain subject to their respective authors' and repository (NCBI GEO / SRA / ENA) terms.
- Accordingly, RootCellAI treats all raw/harmonized matrices and cell-level annotations as local-analysis-only inputs and **does not redistribute** them. See [`LICENSE`](LICENSE) for the code license.

## How to Acquire Data for Local Retraining

1. Download the four *A. thaliana* root H5AD files (`SRP171040`, `SRP173393`, `SRP182008`, `SRP235541`) and the *A. thaliana* marker table / genome reference from the [scPlantDB dataset portal](https://biobigdata.nju.edu.cn/scplantdb/dataset) according to the file lists in [`configs/scplantdb_sources.csv`](configs/scplantdb_sources.csv) and [`configs/scplantdb_reference.csv`](configs/scplantdb_reference.csv).
2. Place downloaded H5AD files under an untracked local `data/interim/focus/` directory (ignored by `.gitignore`).
3. Export local AGI sparse count matrices using R (`rhdf5`):
   ```sh
   Rscript --vanilla src/data/export_agi.R
   ```
4. Run the cohort audit and split builder:
   ```sh
   python gate0.py audit --strict
   ```
5. Note that because all four cohorts are reprocessed and reannotated through scPlantDB, benchmark metrics quantify concordance with scPlantDB silver-standard labels rather than independent spatial or lineage-traced ground truth.
