# Data Sources and Governance

RootCellAI analyzes public *Arabidopsis thaliana* root and leaf single-cell RNA sequencing (scRNA-seq) and sorted-lineage transcriptomic datasets. **No raw sequencing reads, count matrices, fitted model weights, cell-level annotations, or cell-level prediction tables are redistributed in this repository.** Only public accession metadata (`data/metadata/samples.csv`, `preregistration/samples_prereg_k9.csv`), verified TAIR10/Araport11 AGI locus lists (`configs/`), and aggregate study/tissue/model-level summary tables (`results/`) are included.

---

## 1. Diagnostic Root Cohort (K = 4, 52,384 Six-Class Cells)

| Study (SRA) | BioProject / GEO | Original Publication | Status | Notes |
|---|---|---|---|---|
| SRP171040 | PRJNA507252 / GSE123013 | Ryu et al. (2019), *Plant Physiology* 179(4):1444–1456 | Included | 3 Col-0 / WER-GFP wild-type/reporter libraries (20,631 closed-set, 549 outside); rhd6 and gl2 mutants excluded |
| SRP173393 | PRJNA509920 / GSE123818 | Denyer et al. (2019), *Developmental Cell* 48(6):840–852.e5 | Included | 2 Col-0 / pMIR166A:erGFP libraries (7,750 closed-set, 3,514 outside); shr-3 mutant excluded; bulk Table S1 defines protoplasting-induced panel |
| SRP182008 | PRJNA517021 | Zhang et al. (2019), *Molecular Plant* 12(5):648–660 | Included | 1 Col-0 wild-type library (11,877 closed-set, 1,637 outside); no GEO GSM assigned |
| SRP235541 | PRJNA594539 / GSE141730 | Wendrich et al. (2020), *Science* 370(6518):eaay4970 | Included | 3 Col-0 wild-type libraries (12,126 closed-set, 2,240 outside); consistent duplicate barcodes collapsed to highest UMI, conflicting keys removed |
| SRP330542 | PRJNA750934 / GSE181178 | Graeff et al. (2021), *Molecular Plant* 14(12):1985–1999 | Excluded | Brassinosteroid mutant/transgenic lines only (bri TRIPLE, bri T-RESCUE); 0 untreated wild-type controls |

---

## 2. External Diagnostic Controls and Multi-Source Label Audit Inputs

- **Cross-organ leaf positive control (GSE167135 / SRP307169 / PRJNA703045)**: Lopez-Anido et al. (2021), *Developmental Cell* 56(7):1043–1055.e4 (5,349 QC-passing leaf cells across Mesophyll [1,938] and Leaf guard cell [3,411] in SRX10136411 [ATML1p] and SRX10136412–14 [TMMp replicates 1–3], harmonized via scPlantDB). Reported as a single-study exploratory control with library-level depth stratification (`results/v2/leaf_library_confounding.csv`).
- **Independent FACS-sorted root lineage references (cluster-free label projection)**:
  - PRJNA323955 (SRP076525): Li et al. (2016), *Developmental Cell* 39(4):508–522 (39 sorted *A. thaliana* root-lineage RNA-seq libraries across 13 marker lines; WOX5 and SCR excluded).
  - GSE7631: Gifford et al. (2008), *PNAS* 105(2):803–808 (9 same-batch 2 h KCl control ATH1 microarray samples — GSM184476–78 lateral root cap E4722, GSM184485–87 epidermis+cortex E1001, GSM184522–24 stele WOL — used solely for directional screening of WER-derived LRC markers).
- **Comparative single-cell annotation sources**:
  - scPlantDB (He et al., 2024, *Nucleic Acids Research* 52(D1):D1629–D1638; DOI: `10.1093/nar/gkad706`).
  - CellBlaster harmonized *A. thaliana* root metadata (Zenodo record 19347241; audited on 48,532 shared closed-set cells; 100.00% identical to scPlantDB, confirming shared upstream provenance).
  - Shahan et al. (2022) root atlas metadata (GSE152766; audited on 11,002 shared six-class cells across three reused SRP171040/SRP173393 libraries).

---

## 3. Nine-Study Expansion Cohort (K = 9; 208,755 Test Cells)

Audited for accession disjointness and raw integer count integrity prior to protocol freeze ([`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md), [`preregistration/samples_prereg_k9.csv`](preregistration/samples_prereg_k9.csv), [`preregistration/support_k9.csv`](preregistration/support_k9.csv)). Zero outer-fold evaluations had been executed on the five additional studies at v1.0 protocol freeze; the completed K = 9 aggregate summaries are archived in [`results/k9/`](results/k9/SHA256SUMS).

| Study (SRA) | GEO / BioProject | Original Publication | Eligible WT Libraries | Six-Class Cells | Evaluable Primary Rotations |
|---|---|---|---:|---:|---:|
| SRP166333 | GSE121619 / PRJNA497883 | Jean-Baptiste et al. (2019), *The Plant Cell* 31(5):993–1011 | 2 (untreated controls 1–2; heat shock excluded) | 10,668 | 4 (Columella = 0, LRC = 0) |
| SRP169576 | GSE122687 / PRJNA506007 | Shulse et al. (2019), *Cell Reports* 27(7):2241–2247.e4 | 10 (Drop-seq WT A–C 1% sucrose, D–J no sucrose; bulk excluded) | 22,747 | 6 (30,766 loci; 1,475 absent) |
| SRP267870 | GSE152766 / PRJNA640389 | Shahan et al. (2022), *Developmental Cell* 57(4):543–560.e9 | 13 (fresh WT atlas; reused pp1/dc1/dc2 & mutants excluded) | 115,344 | 6 |
| SRP285817 | GSE158761 / PRJNA666436 | Gala et al. (2021), *The Plant Cell* 33(7):2197–2220 | 2 (unbent 00 h Col-0 controls; 8/20 h & iaa14 excluded) | 5,575 | 6 |
| SRP394711 | GSE212230 / PRJNA874688 | Nolan et al. (2023), *Science* 379(6639):eadf4721 | 4 (untreated Col-0 sc_122/126/130/134; reused sc_1 & BR/solvents excluded) | 54,421 | 6 |
| **Additional studies** | **5 expansion studies** | — | **31 libraries (100 SRR runs)** | **208,755** | **28 primary (23 with endodermis represented)** |
| **K = 9 Total** | **Four diagnostic and five additional studies** | **30,766 shared loci (32,241 axis)** | **40 libraries (119 SRR runs)** | **261,139** | **52 total (24 diagnostic and 28 primary)** |

---

## 4. Auxiliary Gene Panels (`configs/`, Verified TAIR10/Araport11 AGI IDs Only)

- **Six-locus endodermal marker panel (`configs/attribution/endodermis.csv`)**: Shahan et al. (2022), Datasets 2F/2G (AT1G16390, AT1G30750, AT3G54220, AT4G16270, AT5G46600, AT5G57620).
- **120-AGI organellar panel (`configs/attribution/organelle.csv`)**: ATMG mitochondrial and ATCG plastid loci in the 32,241-AGI feature axis.
- **246-AGI cytosolic 80S ribosomal panel (`configs/attribution/ribosome.csv`)**: Salih et al. (2020), *Biochemical Journal* 477(16):3019–3032 (Table S2).
- **3,533-AGI bulk protoplasting-induced panel (`configs/attribution/protoplasting.csv`)**: Denyer et al. (2019), Table S1 (log2FC ≥ 1, q < 0.05).
- **Six-AGI suberin-associated panel (`configs/suberin_genes.csv`)**: Serra & Geldner (2022), *New Phytologist* 235(3):848–866 (AT3G11430, AT5G58860, AT5G41040, AT5G22500, AT3G44540, AT3G44550).

---

## 5. Access and reuse

The [source manifest](rootcell-annotate/src/rootcell_annotate/settings/studies.json) records nine archive URLs, compressed and decompressed SHA-256 checksums and eligible libraries. The [annotation guide](rootcell-annotate/README.md) explains automatic download and local verification. The aggregate checks need no downloads.

Obtain expression matrices and cell-level annotations from their providers. Consult the original study and scPlantDB terms for use and redistribution. Code and documentation authored in this repository are licensed under the MIT License ([`LICENSE`](LICENSE)).
