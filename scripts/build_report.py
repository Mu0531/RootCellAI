"""Build the RootCellAI v2.2.0 analysis report from verified aggregate results.

Check the 14 figures in three formats and the frozen protocol and amendment,
then produce matching Markdown, LaTeX and deterministic PDF versions.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import unicodedata

from exploratory_report import Table
import exploratory_report
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_DIR = ROOT / "figures"
PREREG_DIR = ROOT / "preregistration"

STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
S_NEW = ("SRP166333", "SRP169576", "SRP267870", "SRP285817", "SRP394711")
ALL_K9 = (*STUDIES, *S_NEW)

STUDY_AUTHORS = {
    "SRP171040": "Ryu et al. (2019)",
    "SRP173393": "Denyer et al. (2019)",
    "SRP182008": "Zhang et al. (2019)",
    "SRP235541": "Wendrich et al. (2020)",
    "SRP166333": "Jean-Baptiste et al. (2019)",
    "SRP169576": "Shulse et al. (2019)",
    "SRP267870": "Shahan et al. (2022)",
    "SRP285817": "Gala et al. (2021)",
    "SRP394711": "Nolan et al. (2023)",
}
STUDY_SHORT = {
    "SRP171040": "Ryu (SRP171040)",
    "SRP173393": "Denyer (SRP173393)",
    "SRP182008": "Zhang (SRP182008)",
    "SRP235541": "Wendrich (SRP235541)",
    "SRP166333": "Jean-Baptiste (SRP166333)",
    "SRP169576": "Shulse (SRP169576)",
    "SRP267870": "Shahan (SRP267870)",
    "SRP285817": "Gala (SRP285817)",
    "SRP394711": "Nolan (SRP394711)",
}
CLASSES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")

MODEL_DISPLAY = {
    "centroid": "Centroid",
    "logreg": "LogReg",
    "lgbm": "LightGBM",
    "mlp_20261222": "ResidualMLP (seed 20261222)",
    "mlp_20261223": "ResidualMLP (seed 20261223)",
    "mlp_20261224": "ResidualMLP (seed 20261224)",
    "mlp_ens": "MLP ensemble (3-seed)",
}

FIG_STEMS = (
    "fig1_lgbm_confusion",
    "fig2_endodermis",
    "fig3_missing_tissue",
    "fig4_k9_validation",
    "figS1_cohort_splits",
    "figS2_suberin_subgroup",
    "figS3_confusion_pr",
    "figS4_generalization",
    "figS5_calibration_reliability",
    "figS6_threshold_switches",
    "figS7_selective_transfer",
    "figS8_ood_rejection_benchmark",
    "figS9_controls_depth_labels",
    "figS10_ig_ablation",
)

MANUSCRIPT_TITLE = "Root cap assignments and endodermal cell retention vary across single-cell studies of Arabidopsis roots"
SHORT_TITLE = "Tissue bias in root cell annotation"
MATERIALS = ("The author responsible for distribution of materials integral to the findings presented in this article "
             "in accordance with the policy described in the Author guidelines is: Mu Liang (mu@stillmargin.com).")
PIPELINE = ("Analysis, tables and figures were produced with scripted pipelines. Fixed seeds control random "
            "sampling. Numerical results can vary across hardware and library versions.")


ALLOWED_RFC3161_TIMESTAMPS = {"20:28:55", "12:28:55"}

# References shared by the two manuscript renderers.
REFERENCES = [
    (
        "Ryu2019",
        "Ryu, K. H., Huang, L., Kang, H. M., & Schiefelbein, J. (2019). Single-cell RNA sequencing resolves molecular relationships among individual plant cells. Plant Physiology, 179(4), 1444--1456. DOI: 10.1104/pp.18.01482 (SRP171040 / GSE123013).",
    ),
    (
        "Denyer2019",
        "Denyer, T., Ma, X., Klesen, S., Scacchi, E., Nieselt, K., & Timmermans, M. C. P. (2019). Spatiotemporal developmental trajectories in the Arabidopsis root revealed using high-throughput single-cell RNA sequencing. Developmental Cell, 48(6), 840--852.e5. DOI: 10.1016/j.devcel.2019.02.022 (SRP173393 / GSE123818).",
    ),
    (
        "Zhang2019",
        "Zhang, T.-Q., Xu, Z.-G., Shang, G.-D., & Wang, J.-W. (2019). A single-cell RNA sequencing profiles the developmental landscape of Arabidopsis root. Molecular Plant, 12(5), 648--660. DOI: 10.1016/j.molp.2019.04.004 (SRP182008 / PRJNA517021).",
    ),
    (
        "Wendrich2020",
        "Wendrich, J. R., Yang, B., Vandamme, N., Verstaen, K., Smet, W., Van de Velde, C., et al. (2020). Vascular transcription factors guide plant epidermal responses to limiting phosphate conditions. Science, 370(6518), eaay4970. DOI: 10.1126/science.aay4970 (SRP235541 / GSE141730).",
    ),
    (
        "Graeff2021",
        "Graeff, M., Rana, S., Wendrich, J. R., Dorier, J., Eekhout, T., Aliaga Fandino, A. C., et al. (2021). A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant, 14(12), 1985--1999. DOI: 10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded mutant/rescue cohort).",
    ),
    (
        "He2024",
        "He, Z., Luo, Y., Zhou, X., Zhu, T., Lan, Y., & Chen, D. (2024). scPlantDB: a comprehensive database for exploring cell types and markers of plant cell atlases. Nucleic Acids Research, 52(D1), D1629--D1638. DOI: 10.1093/nar/gkad706.",
    ),
    (
        "FernandezBurda2026",
        "Fernandez Burda, M., Bonazzola, R., Stegmayer, G., Ferrante, E., & Milone, D. H. (2026). On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental Shift. ICLR 2026 Workshop on Learning Meaningful Representations of Life (LMRL). URL: https://iclr.cc/virtual/2026/10017745.",
    ),
    (
        "Lu2026",
        "Lu, C., Immadi, M. S., Chan, Y. O., Dhakal, S., Xu, D., Libault, M., & Joshi, T. (2026). scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research, 88, 719--730. DOI: 10.1016/j.jare.2026.01.035.",
    ),
    (
        "Eekhout2026",
        "Eekhout, T., De Veirman, L., De Block, J., Persyn, F., Goossens, V., Audenaert, D., Van Isterdael, G., De Rybel, B., & Grones, C. (2026). Benchmarking plant single cell RNA-sequencing sample processing strategies. The EMBO Journal, 45(12), 4337--4359. DOI: 10.1038/s44318-026-00800-5.",
    ),
    (
        "Corbetta2026",
        "Corbetta, D., Finos, L., Geistlinger, L., & Risso, D. (2026). Conformal inference for cell-type annotation with graph-structured constraints. Journal of the Royal Statistical Society Series C: Applied Statistics, qlag037. DOI: 10.1093/jrsssc/qlag037 (scConform; arXiv:2410.23786).",
    ),
    (
        "LopezDeCastro2025",
        "Lopez-De-Castro, M., Garcia-Galindo, A., Gonzalez-Gomariz, J., & Armananzas, R. (2025). Conformal inference for reliable single cell RNA-seq annotation. Bioinformatics, 41(10), btaf521. DOI: 10.1093/bioinformatics/btaf521.",
    ),
    (
        "Khatri2022",
        "Khatri, R., & Bonn, S. (2022). Uncertainty estimation for single-cell label transfer. Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR, 179, 109--128.",
    ),
    (
        "Abdelaal2019",
        "Abdelaal, T., Michielsen, L., Cats, D., Hoogduin, D., Mei, H., Reinders, M. J. T., & Mahfouz, A. (2019). A comparison of automatic cell identification methods for single-cell RNA sequencing data. Genome Biology, 20(1), 194. DOI: 10.1186/s13059-019-1795-z.",
    ),
    (
        "Guo2017",
        "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 1321--1330.",
    ),
    (
        "Yu2022",
        "Yu, Y., Bates, S., Ma, Y., & Jordan, M. I. (2022). Robust calibration with multi-domain temperature scaling. Advances in Neural Information Processing Systems (NeurIPS), 35, arXiv:2206.02757.",
    ),
    (
        "Jones2021",
        "Jones, E., Sagawa, S., Koh, P. W., Kumar, A., & Liang, P. (2021). Selective classification can magnify disparities across groups. International Conference on Learning Representations (ICLR 2021), arXiv:2010.14134.",
    ),
    (
        "Rabanser2025",
        "Rabanser, S., & Papernot, N. (2025). What does it take to build a performant selective classifier? Advances in Neural Information Processing Systems (NeurIPS 2025), arXiv:2510.20242.",
    ),
    (
        "LopezAnido2021",
        "Lopez-Anido, C. B., Vaten, A., Smoot, N. K., Sharma, N., Guo, V., Gong, Y., et al. (2021). Single-cell resolution of lineage trajectories in the Arabidopsis stomatal lineage and developing leaf. Developmental Cell, 56(7), 1043--1055.e4. DOI: 10.1016/j.devcel.2021.03.014 (GSE167135 / SRP307169).",
    ),
    (
        "Li2016",
        "Li, S., Yamada, M., Han, X., Ohler, U., & Benfey, P. N. (2016). High-resolution expression map of the Arabidopsis root reveals alternative splicing and lincRNA regulation. Developmental Cell, 39(4), 508--522. DOI: 10.1016/j.devcel.2016.10.012 (PRJNA323955).",
    ),
    (
        "Gifford2008",
        "Gifford, M. L., Dean, A., Gutierrez, R. A., Coruzzi, G. M., & Birnbaum, K. D. (2008). Cell-specific nitrogen responses mediate developmental plasticity. Proceedings of the National Academy of Sciences, 105(2), 803--808. DOI: 10.1073/pnas.0709559105 (GSE7631).",
    ),
    (
        "Shahan2022",
        "Shahan, R., Hsu, C.-W., Nolan, T. M., Cole, B. J., Taylor, I. W., Greenstreet, L., et al. (2022). A single-cell Arabidopsis root atlas reveals developmental trajectories in wild-type and cell identity mutants. Developmental Cell, 57(4), 543--560.e9. DOI: 10.1016/j.devcel.2022.01.008 (SRP267870 / GSE152766).",
    ),
    (
        "JeanBaptiste2019",
        "Jean-Baptiste, K., McFaline-Figueroa, J. L., Alexandre, C. M., Dorrity, M. W., Saunders, L., Bubb, K. L., et al. (2019). Dynamics of gene expression in single root cells of Arabidopsis thaliana. The Plant Cell, 31(5), 993--1011. DOI: 10.1105/tpc.18.00785 (SRP166333 / GSE121619).",
    ),
    (
        "Shulse2019",
        "Shulse, C. N., Cole, B. J., Ciobanu, D., Lin, J., Yoshinaga, Y., Gouran, M., et al. (2019). High-throughput single-cell transcriptome profiling of plant cell types. Cell Reports, 27(7), 2241--2247.e4. DOI: 10.1016/j.celrep.2019.04.054 (SRP169576 / GSE122687).",
    ),
    (
        "Gala2021",
        "Gala, H. P., Lanctot, A., Jean-Baptiste, K., Guiziou, S., Chu, J. C., Zemke, J. E., et al. (2021). A single-cell view of the transcriptome during lateral root initiation in Arabidopsis thaliana. The Plant Cell, 33(7), 2197--2220. DOI: 10.1093/plcell/koab101 (SRP285817 / GSE158761).",
    ),
    (
        "Nolan2023",
        "Nolan, T. M., Vukasinovic, N., Hsu, C.-W., Zhang, J., Vanhoutte, I., Shahan, R., et al. (2023). Brassinosteroid gene regulatory networks at cellular resolution in the Arabidopsis root. Science, 379(6639), eadf4721. DOI: 10.1126/science.adf4721 (SRP394711 / GSE212230).",
    ),
    (
        "Salih2020",
        "Salih, K. J., Duncan, O., Li, L., Trosch, J., & Millar, A. H. (2020). The composition and turnover of the Arabidopsis thaliana 80S cytosolic ribosome. Biochemical Journal, 477(16), 3019--3032. DOI: 10.1042/BCJ20200385.",
    ),
    (
        "Serra2022",
        "Serra, O., & Geldner, N. (2022). The making of suberin. New Phytologist, 235(3), 848--866. DOI: 10.1111/nph.18202.",
    ),
    (
        "Sundararajan2017",
        "Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 3319--3328.",
    ),
    (
        "Lundberg2020",
        "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56--67. DOI: 10.1038/s42256-019-0138-9.",
    ),
    (
        "Benjamini1995",
        "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), 289--300. DOI: 10.1111/j.2517-6161.1995.tb02031.x.",
    ),
    (
        "Stuart2019",
        "Stuart, T., Butler, A., Hoffman, P., Hafemeister, C., Papalexi, E., Mauck, W. M. III, et al. (2019). Comprehensive integration of single-cell data. Cell, 177(7), 1888--1902.e21. DOI: 10.1016/j.cell.2019.05.031.",
    ),
    (
        "Ke2017",
        "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems (NeurIPS), 30, 3146--3154.",
    ),
    (
        "Hendrycks2017",
        "Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. International Conference on Learning Representations (ICLR 2017), arXiv:1610.02136.",
    ),
    (
        "Hendrycks2022",
        "Hendrycks, D., Basart, S., Mazeika, M., Zou, A., Kwon, J., Mostajabi, M., Steinhardt, J., & Song, D. (2022). Scaling out-of-distribution detection for real-world settings. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR, 162, 8759--8773.",
    ),
    (
        "Liu2020",
        "Liu, W., Wang, X., Owens, J. D., & Li, Y. (2020). Energy-based out-of-distribution detection. Advances in Neural Information Processing Systems (NeurIPS), 33, 21464--21475.",
    ),
    (
        "Lee2018",
        "Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. Advances in Neural Information Processing Systems (NeurIPS), 31, 7167--7177.",
    ),
    (
        "Sun2022",
        "Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR, 162, 20827--20840.",
    ),
    (
        "Du2026",
        "Du, L. (2026). CellBlaster_DataBase. Zenodo. DOI: 10.5281/zenodo.19347241.",
    ),
    (
        "Aran2019",
        "Aran, D., Looney, A. P., Liu, L., et al. (2019). Reference-based analysis of lung single-cell sequencing reveals a transitional profibrotic macrophage. Nature Immunology, 20(2), 163--172. DOI: 10.1038/s41590-018-0276-y.",
    ),
    (
        "Conde2022",
        "Domínguez Conde, C., Xu, C., Jarvis, L. B., et al. (2022). Cross-tissue immune cell analysis reveals tissue-specific features in humans. Science, 376(6594), eabl5197. DOI: 10.1126/science.abl5197.",
    ),
    (
        "Cao2025",
        "Cao, G., Chao, H., Zheng, W., et al. (2025). scPlantLLM: A Foundation Model for Exploring Single-cell Expression Atlases in Plants. Genomics, Proteomics & Bioinformatics, 23(3), qzaf024. DOI: 10.1093/gpbjnl/qzaf024.",
    ),
    (
        "Zhang2024Plant",
        "Zhang, X., Xu, J., Chen, D., et al. (2024). scPlantFormer: A Lightweight Foundation Model for Plant Single-Cell Omics Analysis. Research Square preprint. DOI: 10.21203/rs.3.rs-5219487/v1.",
    ),
    (
        "Yawar2026",
        "Yawar, K. A., Martin, S., Li, M., et al. (2026). PCTE-Bench provides an experimental reference for evaluating plant cell-type annotations. Preprint. DOI: 10.64898/2026.12.12.773536.",
    ),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def read_csv(rel_path: str, expected_rows: int | None = None) -> list[dict[str, str]]:
    path = ROOT / rel_path
    require(path.exists(), f"Missing required CSV: {rel_path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if expected_rows is not None:
        require(len(rows) == expected_rows, f"{rel_path}: expected {expected_rows} rows, got {len(rows)}")
    return rows


def read_json(rel_path: str) -> dict:
    path = ROOT / rel_path
    require(path.exists(), f"Missing required JSON: {rel_path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def filter_rows(
    rows: list[dict[str, str]],
    expected_count: int | None,
    label: str,
    **criteria: str | tuple[str, ...],
) -> list[dict[str, str]]:
    out = []
    for row in rows:
        ok = True
        for k, v in criteria.items():
            if isinstance(v, tuple):
                if row[k] not in v:
                    ok = False
                    break
            elif row[k] != v:
                ok = False
                break
        if ok:
            out.append(row)
    if expected_count is not None:
        require(len(out) == expected_count, f"{label}: expected {expected_count} rows, got {len(out)}")
    return out


def find_one(rows: list[dict[str, str]], label: str, **criteria: str) -> dict[str, str]:
    return filter_rows(rows, 1, label, **criteria)[0]


def fmt(val: float | str, decimals: int = 3, signed: bool = False) -> str:
    if val in ("NA", "", None):
        return "NA"
    v = float(val)
    if signed:
        s = f"{v:+.{decimals}f}"
        return s.replace("-", "−")
    return f"{v:.{decimals}f}"


def fmt_pct(val: float | str, decimals: int = 1) -> str:
    return f"{100.0 * float(val):.{decimals}f}"


def fmt_pp(val: float | str, signed: bool = False, decimals: int = 1) -> str:
    v = 100.0 * float(val)
    if signed:
        return f"{v:+.{decimals}f}".replace("-", "−")
    return f"{v:.{decimals}f}"


def fmt_pp_raw(val: float | str, decimals: int = 1, signed: bool = True) -> str:
    v = float(val)
    if signed:
        return f"{v:+.{decimals}f}".replace("-", "−")
    return f"{v:.{decimals}f}"


def tex_escape(text: str) -> str:
    out = text
    out = out.replace("\\", r"\textbackslash{}")
    for ch, rep in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(ch, rep)
    out = out.replace("−", r"$-$")
    out = out.replace("×", r"$\times$")
    out = out.replace("≥", r"$\geq$")
    out = out.replace("≤", r"$\leq$")
    out = out.replace("→", r"$\rightarrow$")
    out = out.replace("↔", r"$\leftrightarrow$")
    out = out.replace("κ", r"$\kappa$")
    out = out.replace("α", r"$\alpha$")
    out = out.replace("ρ", r"$\rho$")
    out = out.replace("τ", r"$\tau$")
    out = out.replace("Δ", r"$\Delta$")
    out = out.replace("∪", r"$\cup$")
    out = out.replace("–", "--")
    out = out.replace("—", "---")
    return out


def load_context() -> dict[str, object]:
    for folder in ("results/v2", "results/k9", "results/exploratory_v1", "results/manuscript",
                   "preregistration", "preregistration/amendment1"):
        for line in (ROOT / folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, filename = line.split(maxsplit=1)
            source = ROOT / folder / filename.lstrip("*")
            require(sha256_file(source) == digest, f"Input digest mismatch: {filename}")
    for stem in FIG_STEMS:
        for ext in ("svg", "png", "pdf"):
            require((FIG_DIR / f"{stem}.{ext}").exists(), f"Missing figure deliverable: figures/{stem}.{ext}")

    prereg_md = PREREG_DIR / "PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md"
    prereg_zip = PREREG_DIR / "RootCellAI_v2_PREREG_v1.0_EN.zip"
    a1_zip = PREREG_DIR / "amendment1" / "amendment1_bundle.zip"
    require(prereg_md.exists() and prereg_zip.exists() and a1_zip.exists(), "Missing protocol/amendment files")

    return {
        "prereg_md_sha": sha256_file(prereg_md),
        "prereg_zip_sha": sha256_file(prereg_zip),
        "a1_zip_sha": sha256_file(a1_zip),
        "g0_flow": read_csv("results/gate0/v12/flow.csv", 4),
        "g0_classes": read_csv("results/gate0/v12/classes.csv", 4),
        "g0_frac": read_csv("results/gate0/v12/class_fractions.csv", 4),
        "g0_sub": read_csv("results/gate0/v12/subgroup.csv", 8),
        "g0_folds": read_csv("results/gate0/v12/folds.csv", 33),
        "g2_study": read_csv("results/gate2/classification/study.csv", 42),
        "g2_class": read_csv("results/gate2/classification/class.csv", 420),
        "g2_conf": read_csv("results/gate2/classification/confusion.csv", 420),
        "g3_sel": read_csv("results/gate3/selective.csv", 208),
        "g3_sum": read_csv("results/gate3/summary.csv", 7034),
        "v2_crit": read_csv("results/v2/ood_criteria.csv", 8),
        "v2_dual": read_csv("results/v2/ood_dual_matrix.csv", 72),
        "v2_grid": read_csv("results/v2/ood_distance_grid_means.csv", 312),
        "v2_axis": read_csv("results/v2/ood_scores_by_axis.csv", 936),
        "v2_leaf_lib": read_csv("results/v2/leaf_library_confounding.csv"),
        "v2_thin": read_csv("results/v2/umi_thinning_summary.csv", 192),
        "v2_p442": read_csv("results/v2/umi_thinning_pooled442.csv", 32),
        "v2_thin_qc": read_csv("results/v2/umi_thinning_qc.csv", 6),
        "v2_bcd": read_csv("results/v2/ablation_single_bcd.csv", 63),
        "v2_a1": read_csv("results/v2/ablation_a1_hvg_matched.csv", 42),
        "v2_3seed": read_csv("results/v2/ablation_mlp_3seed.csv", 21),
        "v2_ig_zero": read_csv("results/v2/ig_zero_residuals.csv", 60),
        "v2_ig_path": read_csv("results/v2/ig_real_path_residuals.csv", 20),
        "v2_enrichment": read_csv("results/v2/enrichment_table_s4_reconciled.csv", 12),
        "k9_dec": read_json("results/k9/decision.json"),
        "k9_sens": read_json("results/k9/sensitivities.json"),
        "k9_cop": read_json("results/k9/copilot.json"),
        "k9_a1": read_json("preregistration/amendment1/amendment1_check.json"),
        "k9_exact": read_csv("results/k9/primary_exact.csv"),
        "k9_rot": read_csv("results/k9/rotations.csv"),
        "k9_se": read_csv("results/k9/study_equal.csv"),
        "k9_te": read_csv("results/k9/tissue_equal.csv"),
        "k9_bs": read_csv("results/k9/by_study.csv"),
        "k9_sc": read_csv("results/k9/study_contrasts_pp.csv"),
        "k9_tg": read_csv("results/k9/tissue_groups.csv"),
        "k9_st": read_csv("results/k9/strata.csv"),
        "k9_cl": read_csv("results/k9/closed.csv"),
        "k9_hvg": read_csv("results/k9/hvg.csv"),
    }


def build_report_data(ctx: dict[str, object]) -> dict[str, object]:
    flow = ctx["g0_flow"]
    g0_cls = {r["study"]: r for r in ctx["g0_classes"]}
    g0_frac = {r["study"]: r for r in ctx["g0_frac"]}
    g0_sub = {r["study"]: r for r in filter_rows(ctx["g0_sub"], 4, "sub>=2", min_detected="2")}
    g0_lodo = {r["outer"]: r for r in filter_rows(ctx["g0_folds"], 4, "lodo folds", design="LODO")}

    g2_s = {(r["study"], r["model"]): r for r in ctx["g2_study"]}
    g2_c = {(r["study"], r["model"], r["design"], r["label"]): r for r in ctx["g2_class"]}
    g3_locked = filter_rows(ctx["g3_sel"], 48, "g3 locked", policy="locked")
    g3_sum = ctx["g3_sum"]

    table2_models = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    per_study_drops = [float(g2_s[(st, mk)]["delta_f1"]) for st in STUDIES for mk in table2_models]
    pair_drop_min, pair_drop_max = min(per_study_drops), max(per_study_drops)
    centroid_endo_f1 = statistics.mean(float(g2_c[(st, "centroid", "LODO", "Endodermis")]["f1"]) for st in STUDIES)
    gpu_3seed_f1s = [float(g2_s[("equal_mean", sm)]["lodo_f1"]) for sm in ("mlp_20261222", "mlp_20261223", "mlp_20261224")]
    gpu_3seed_sd_pp = 100.0 * statistics.stdev(gpu_3seed_f1s)

    # Exact 5-class merged root-cap sensitivity (Columella + LRC -> Root cap) from published confusion counts
    map5 = {"Columella": "RootCap", "LRC": "RootCap", "Cortex": "Cortex", "Endodermis": "Endodermis", "Epidermis": "Epidermis", "Stele": "Stele"}
    classes5 = ("RootCap", "Cortex", "Endodermis", "Epidermis", "Stele")
    rc5: dict[str, dict[str, float]] = {}
    for mk in table2_models:
        entry: dict[str, float] = {}
        for des in ("random", "LODO"):
            f1s, rcf1s = [], []
            for st in STUDIES:
                mat = {a: {b: 0 for b in classes5} for a in classes5}
                for r in ctx["g2_conf"]:
                    if r["model"] == mk and r["study"] == st and r["design"] == des:
                        ta = map5[r["label"]]
                        for c6 in CLASSES:
                            mat[ta][map5[c6]] += int(r[c6])
                cf1 = {}
                for c in classes5:
                    tp = mat[c][c]
                    fp = sum(mat[o][c] for o in classes5 if o != c)
                    fn = sum(mat[c][o] for o in classes5 if o != c)
                    cf1[c] = 2 * tp / (2 * tp + fp + fn)
                f1s.append(sum(cf1.values()) / 5.0)
                rcf1s.append(cf1["RootCap"])
            entry[des] = statistics.mean(f1s)
            entry[f"{des}_rc"] = statistics.mean(rcf1s)
        entry["drop"] = entry["random"] - entry["LODO"]
        rc5[mk] = entry

    # Diagnostic study counts
    t1_rows = []
    for st in STUDIES:
        f_r = next(r for r in flow if r["study"] == st)
        t1_rows.append(
            {
                "study": st,
                "author": STUDY_AUTHORS[st],
                "h5ad": f"{int(f_r['h5ad_rows']):,}",
                "closed": f"{int(f_r['closed']):,}",
                "outside": f"{int(f_r['outside_closed']):,}",
                "endo_n": f"{int(g0_cls[st]['Endodermis']):,}",
                "endo_pct": f"{100.0 * float(g0_frac[st]['Endodermis']):.1f}%",
                "lodo_train": f"{int(g0_lodo[st]['train_n']):,}",
                "suberin": f"{int(g0_sub[st]['positive'])} / {int(g0_sub[st]['negative']):,}",
            }
        )

    # Transfer summary
    t2_rows = []
    for m_key in table2_models:
        s_eq = g2_s[("equal_mean", m_key)]
        if m_key == "centroid":
            t2_rows.append(
                {
                    "model": MODEL_DISPLAY[m_key],
                    "f1_r": fmt(s_eq["random_f1"], 3),
                    "f1_l": fmt(s_eq["lodo_f1"], 3),
                    "df1": fmt(s_eq["delta_f1"], 3, signed=True),
                    "ap_l": "NA",
                    "dev_a": "NA",
                    "dev_b": "NA",
                    "dev_u": "NA",
                    "d_gap": "NA",
                    "d_risk": "NA",
                }
            )
        else:
            dev_pp = {
                sc: 100.0 * statistics.mean(float(r["deviation"]) for r in g3_locked if r["model"] == m_key and r["state"] == sc)
                for sc in ("A", "B", "U")
            }
            d_gap = find_one(g3_sum, f"{m_key} gap", table="selective_changes", model=m_key, policy="locked", comparison="B_minus_A", metric="gap")
            d_risk = find_one(g3_sum, f"{m_key} risk", table="selective_changes", model=m_key, policy="locked", comparison="B_minus_A", metric="risk")
            t2_rows.append(
                {
                    "model": MODEL_DISPLAY[m_key],
                    "f1_r": fmt(s_eq["random_f1"], 3),
                    "f1_l": fmt(s_eq["lodo_f1"], 3),
                    "df1": fmt(s_eq["delta_f1"], 3, signed=True),
                    "ap_l": fmt(s_eq["lodo_ap"], 3),
                    "dev_a": f"{dev_pp['A']:.1f}",
                    "dev_b": f"{dev_pp['B']:.1f}",
                    "dev_u": f"{dev_pp['U']:.1f}",
                    "d_gap": fmt_pp(d_gap["mean"], signed=True, decimals=1),
                    "d_risk": fmt_pp(d_risk["mean"], signed=True, decimals=1),
                }
            )

    # Rejection scores
    crit_map = {(r["model"], r["budget"]): r for r in ctx["v2_crit"]}
    dual_map = {(r["model"], r["score"]): r for r in ctx["v2_dual"]}
    axis_mean = {(r["model"], r["score"]): r for r in ctx["v2_axis"] if r["axis"] == "study_mean" and r["value"] == "all"}
    t3_specs = [
        ("mlp11", "msp_b", "ResidualMLP MSP (held-out scaling)", "Baseline", "Reference"),
        ("mlp11", "mlp_l2_gate5", "ResidualMLP L2-kNN + MSP (5+5)", "Primary gate", "Below +10 pp"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2-kNN + MSP (8+2)", "Primary gate", "Below +10 pp"),
        ("mlp16", "msp_b", "Two-layer MLP MSP", "Variant base", "Reference"),
        ("mlp16", "mlp_l2_gate5", "Two-layer MLP L2-kNN + MSP (5+5)", "Variant gate", "Below +10 pp"),
        ("mlp16", "mlp_l2_gate8", "Two-layer MLP L2-kNN + MSP (8+2)", "Variant gate", "Below +10 pp"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahalanobis (128D)", "Secondary*", "Secondary"),
        ("mlp11", "p90_equal", "ResidualMLP conformal score", "Secondary", "—"),
        ("logreg", "msp_b", "LogReg MSP (held-out scaling)", "Aux. base", "Reference"),
        ("logreg", "pca_raw_gate5", "LogReg PCA50 + MSP (5+5)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "msp_b", "LightGBM MSP (held-out scaling)", "Aux. base", "Reference"),
        ("lightgbm", "pca_raw_gate5", "LightGBM PCA50 + MSP (5+5)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "pca_raw_gate8", "LightGBM PCA50 + MSP (8+2)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "max_logit", "LightGBM max-logit", "Exploratory**", "Nine studies**"),
        ("lightgbm", "energy", "LightGBM energy", "Exploratory", "—"),
        ("lightgbm", "entropy", "LightGBM Shannon entropy", "Exploratory", "—"),
    ]
    t3_rows = []
    for mod, sc, disp, role, verdict in t3_specs:
        dr = dual_map[(mod, sc)]
        ar = axis_mean[(mod, sc)]
        base_m = float(dual_map[(mod, "msp_b")]["root_matched"])
        gain_same = 100.0 * (float(dr["root_matched"]) - base_m)
        gain_mlp = 100.0 * (float(dr["root_matched"]) - float(dual_map[("mlp11", "msp_b")]["root_matched"]))
        mad_pp = 100.0 * float(ar["deploy_deviation"])
        t3_rows.append(
            {
                "scorer": disp,
                "role": role,
                "auroc": fmt(ar["auroc"], 3),
                "m_rej": fmt_pct(dr["root_matched"], 1),
                "gain_same": fmt_pp_raw(gain_same, 1, signed=True),
                "gain_mlp": fmt_pp_raw(gain_mlp, 1, signed=True),
                "d_cov": fmt_pct(dr["deployed_coverage"], 1),
                "d_mad": f"{mad_pp:.1f}",
                "d_rej": fmt_pct(dr["root_deployed"], 1),
                "verdict": verdict,
            }
        )

    # Permutation controls
    t4_scorers = [
        ("mlp11", "msp_b", "ResidualMLP MSP"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2-kNN + MSP (8+2)"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahalanobis"),
        ("logreg", "msp_b", "LogReg MSP"),
        ("lightgbm", "msp_b", "LightGBM MSP"),
        ("lightgbm", "max_logit", "LightGBM max-logit"),
        ("mlp11", "detected", "Detected AGIs"),
    ]
    t4_rows = []
    for mod, sc, disp in t4_scorers:
        dr = dual_map[(mod, sc)]
        t4_rows.append(
            {
                "scorer": disp,
                "root": f"{fmt_pct(dr['root_matched'], 1)} / {fmt_pct(dr['root_deployed'], 1)}",
                "joint": f"{fmt_pct(dr['joint_matched'], 1)} / {fmt_pct(dr['joint_deployed'], 1)}",
                "col": f"{fmt_pct(dr['column_matched'], 1)} / {fmt_pct(dr['column_deployed'], 1)}",
                "cell": f"{fmt_pct(dr['cell_matched'], 1)} / {fmt_pct(dr['cell_deployed'], 1)}",
                "meso": f"{fmt_pct(dr['Mesophyll_matched'], 1)} / {fmt_pct(dr['Mesophyll_deployed'], 1)}",
                "guard": f"{fmt_pct(dr['Leaf guard cell_matched'], 1)} / {fmt_pct(dr['Leaf guard cell_deployed'], 1)}",
            }
        )

    # Thinning
    thin_map = {(r["model"], r["score"], r["scope"], r["level"]): r for r in ctx["v2_thin"]}
    p442_map = {(r["model"], r["score"], r["scope"]): r for r in ctx["v2_p442"]}
    qc_map = {r["level"]: r for r in ctx["v2_thin_qc"]}
    targets = read_json("results/manuscript/thinning_targets.json")
    t5_rows = []
    for lv_key, lv_lbl in (
        ("p100", "100% UMI (unthinned)"),
        ("p050", "50% binomial UMI"),
        ("p025", "25% binomial UMI"),
        ("p010", "10% binomial UMI"),
        ("ATML1p", "ATML1p"),
        ("TMMp", "TMMp"),
        ("p442", "Pooled TMMp"),
    ):
        if lv_key == "p442":
            qc_fail = fmt_pct(statistics.mean(float(r["failure"]) for r in read_csv("results/manuscript/pooled442_qc.csv", 4))) + "%"
            m_all = p442_map[("mlp11", "msp_b", "all")]
            m_ret = p442_map[("mlp11", "msp_b", "retained")]
            l_all = p442_map[("lightgbm", "max_logit", "all")]
            l_ret = p442_map[("lightgbm", "max_logit", "retained")]
        else:
            qc_fail = f"{100.0 * float(qc_map[lv_key]['study_equal_failure']):.1f}%"
            m_all = thin_map[("mlp11", "msp_b", "all", lv_key)]
            m_ret = thin_map[("mlp11", "msp_b", "retained", lv_key)]
            l_all = thin_map[("lightgbm", "max_logit", "all", lv_key)]
            l_ret = thin_map[("lightgbm", "max_logit", "retained", lv_key)]

        if lv_key in targets:
            lv_lbl += f" {targets[lv_key]:,}"
            if lv_key == "ATML1p":
                lv_lbl += f" (realized {float(l_all['median_umi']):,.0f})"

        def _fmt_ret(row: dict[str, str]) -> str:
            rej_pct = 100.0 * float(row["rejection"])
            drift = float(row["drift_pp"])
            base_pct = rej_pct - drift
            if lv_key == "p100":
                return f"{rej_pct:.1f}% (+0.0)"
            return f"{base_pct:.1f}% → {rej_pct:.1f}% ({fmt_pp_raw(drift, 1)})"

        t5_rows.append(
            {
                "level": lv_lbl,
                "qc_fail": qc_fail,
                "mlp_all": f"{fmt_pct(m_all['rejection'], 1)}% ({fmt_pp_raw(m_all['drift_pp'], 1)})",
                "mlp_ret": _fmt_ret(m_ret),
                "lgb_all": f"{fmt_pct(l_all['rejection'], 1)}% ({fmt_pp_raw(l_all['drift_pp'], 1)})",
                "lgb_ret": _fmt_ret(l_ret),
            }
        )

    # Table S10 (moved gene ablation table — accurate model order LogReg, 2-layer variant, LightGBM!)
    bcd_f1 = {(r["model"], r["panel"]): r for r in ctx["v2_bcd"] if r["metric"] == "macro_f1"}
    a1_hvg = {r["model"]: r for r in ctx["v2_a1"] if r["family"] == "expression_hvg" and r["metric"] == "macro_f1"}
    mlp_3s_d = find_one(ctx["v2_3seed"], "mlp 3s delta", metric="macro_f1", field="delta_pp")
    ab_rows = []
    for mk, mlbl in (("logreg", "LogReg"), ("mlp", "Two-layer MLP"), ("lightgbm", "LightGBM")):
        rb, rc, rd, ra1 = bcd_f1[(mk, "B")], bcd_f1[(mk, "C")], bcd_f1[(mk, "D")], a1_hvg[mk]
        ab_rows.append(
            {
                "model": mlbl,
                "full": fmt(ra1["full"], 3),
                "del_b": f"{fmt_pp_raw(rb['delta_pp'], 2)} (net {fmt_pp_raw(rb['net_pp'], 2)})",
                "del_c": f"{fmt_pp_raw(rc['delta_pp'], 2)} (net {fmt_pp_raw(rc['net_pp'], 2)})",
                "del_d": fmt_pp_raw(rd["delta_pp"], 2),
                "a1_rand": fmt_pp_raw(ra1["random_delta_pp"], 2),
                "d_vs_a1": f"{fmt_pp_raw(ra1['D_minus_random_pp'], 2)} (rank {int(float(ra1['rank']))}/11)",
                "both_pos": f"{ra1['studies_both']}/4",
            }
        )

    # K=9 calculations, Amendment 1, lab-cluster Amendment 1, post-hoc comparisons, paired S_old, and 5-study 95% t-CIs
    dec = ctx["k9_dec"]
    a1_res = ctx["k9_a1"]
    sens = ctx["k9_sens"]
    cop = ctx["k9_cop"]
    rot_matched: dict[tuple[str, str, str], dict[str, str]] = {}
    held_by_study: dict[str, list[str]] = {s: [] for s in S_NEW}
    for r in ctx["k9_rot"]:
        if r["study"] in S_NEW and r["mode"] == "matched":
            rot_matched[(r["method"], r["study"], r["held"])] = r
            if r["method"] == "lightgbm:max_logit":
                held_by_study[r["study"]].append(r["held"])

    def k9_study_equal_diff(m1: str, m2: str) -> tuple[float, dict[str, float]]:
        ps = {}
        for s in S_NEW:
            hs = sorted(held_by_study[s])
            ps[s] = statistics.mean(
                100.0 * (float(rot_matched[(m1, s, h)]["unknown_reject"]) - float(rot_matched[(m2, s, h)]["unknown_reject"]))
                for h in hs
            )
        return statistics.mean(ps.values()), ps

    k9_tot, k9_ps_tot = k9_study_equal_diff("lightgbm:max_logit", "mlp11:msp_b")
    k9_o1_mod, k9_ps_o1_mod = k9_study_equal_diff("lightgbm:msp_b", "mlp11:msp_b")
    k9_o1_sco, k9_ps_o1_sco = k9_study_equal_diff("lightgbm:max_logit", "lightgbm:msp_b")
    k9_o2_sco, k9_ps_o2_sco = k9_study_equal_diff("mlp11:max_logit", "mlp11:msp_b")
    k9_o2_mod, k9_ps_o2_mod = k9_study_equal_diff("lightgbm:max_logit", "mlp11:max_logit")

    require(abs(k9_tot - float(dec["rejection_improvement_pp"])) < 1e-6, "K=9 total gain mismatch")
    require(abs(k9_o1_sco - float(a1_res["difference_pp"])) < 1e-6, "K=9 Amendment 1 mismatch")

    # Lab-cluster Amendment 1 (merging Shahan SRP267870 and Nolan SRP394711 into one cluster)
    a1_lab_cluster = (
        k9_ps_o1_sco["SRP166333"]
        + k9_ps_o1_sco["SRP169576"]
        + k9_ps_o1_sco["SRP285817"]
        + 0.5 * (k9_ps_o1_sco["SRP267870"] + k9_ps_o1_sco["SRP394711"])
    ) / 4.0

    # Exact rational C1 check
    ex_map = {(r["study"], r["held"], r["method"]): r for r in ctx["k9_exact"] if r["study"] in S_NEW}
    f_gain = sum(
        sum(
            Fraction(ex_map[(s, h, "lightgbm:max_logit")]["matched_unknown_reject"])
            - Fraction(ex_map[(s, h, "mlp11:msp_b")]["matched_unknown_reject"])
            for h in sorted(held_by_study[s])
        ) / len(held_by_study[s])
        for s in S_NEW
    ) * 100 / len(S_NEW)
    require(abs(float(f_gain) - float(dec["rejection_improvement_pp"])) < 1e-12, "Exact rational C1 mismatch")

    # Post-hoc tissue-equal Endodermis gap delta for LightGBM MSP and ResidualMLP Mahalanobis
    non_endo = ("Columella", "Cortex", "Epidermis", "LRC", "Stele")
    def tis_gap_delta(m_cand: str, m_ref: str) -> float:
        by_t = []
        for t in non_endo:
            vals = [
                float(rot_matched[(m_cand, s, t)]["gap"]) - float(rot_matched[(m_ref, s, t)]["gap"])
                for s in S_NEW
                if (m_cand, s, t) in rot_matched
            ]
            by_t.append(statistics.mean(vals))
        return 100.0 * statistics.mean(by_t)

    post_lgb_msp_c3 = tis_gap_delta("lightgbm:msp_b", "mlp11:msp_b")
    post_mahal_c3 = tis_gap_delta("mlp11:mahal_mlp", "mlp11:msp_b")

    st_lookup = {(r["study"], r["stratum"], r["method"], r["mode"]): r for r in ctx["k9_st"]}
    se_new = {(r["method"], r["mode"]): r for r in ctx["k9_se"] if r["cohort"] == "new"}
    se_old = {(r["method"], r["mode"]): r for r in ctx["k9_se"] if r["cohort"] == "old"}
    tg_new = {(r["tissue_group"], r["method"], r["mode"]): r for r in ctx["k9_tg"] if r["cohort"] == "new"}
    bs_new = {(r["study"], r["method"], r["mode"]): r for r in ctx["k9_bs"] if r["cohort"] == "new"}
    sc_new = {(r["study"], r["mode"]): r for r in ctx["k9_sc"] if r["cohort"] == "new"}
    cl_all = {(r["study"], r["model"]): r for r in ctx["k9_cl"] if r["stratum"] == "all"}

    # Study-level 95% t-intervals (df = 4, t = 2.776445)
    t_crit = 2.7764451051977987
    def t_ci95(vals: list[float]) -> tuple[float, float]:
        m = statistics.mean(vals)
        se = statistics.stdev(vals) / math.sqrt(len(vals))
        return m - t_crit * se, m + t_crit * se

    ci_c1 = t_ci95([float(sc_new[(s, "matched")]["unknown_reject"]) for s in S_NEW])
    ci_c2 = t_ci95([float(sc_new[(s, "matched")]["risk"]) for s in S_NEW])
    ci_c3_stu = t_ci95([float(sc_new[(s, "matched")]["gap"]) for s in S_NEW])
    ci_c4 = t_ci95([100.0 * float(bs_new[(s, "lightgbm:max_logit", "deployed")]["abs_miss"]) for s in S_NEW])
    ci_a1 = t_ci95([k9_ps_o1_sco[s] for s in S_NEW])

    return {
        "t1_rows": t1_rows,
        "t2_rows": t2_rows,
        "t3_rows": t3_rows,
        "t4_rows": t4_rows,
        "t5_rows": t5_rows,
        "ab_rows": ab_rows,
        "rc5": rc5,
        "g2_s": g2_s,
        "dual_map": dual_map,
        "crit_map": crit_map,
        "mlp_3s_delta": fmt_pp_raw(mlp_3s_d["study_mean"], 2),
        "centroid_endo_f1": f"{centroid_endo_f1:.2f}",
        "gpu_3seed_sd_pp": f"{gpu_3seed_sd_pp:.2f}",
        "pair_drop_min": fmt(pair_drop_min, 3, signed=True),
        "pair_drop_max": fmt(pair_drop_max, 3, signed=True),
        "k9": {
            "dec": dec,
            "a1": a1_res,
            "a1_lab_cluster": a1_lab_cluster,
            "sens": sens,
            "cop": cop,
            "o1_mod": k9_o1_mod,
            "o1_sco": k9_o1_sco,
            "o2_sco": k9_o2_sco,
            "o2_mod": k9_o2_mod,
            "ps_tot": k9_ps_tot,
            "ps_o1_sco": k9_ps_o1_sco,
            "post_lgb_msp_c3": post_lgb_msp_c3,
            "post_mahal_c3": post_mahal_c3,
            "ci_c1": ci_c1,
            "ci_c2": ci_c2,
            "ci_c3_stu": ci_c3_stu,
            "ci_c4": ci_c4,
            "ci_a1": ci_a1,
            "st_lookup": st_lookup,
            "se_new": se_new,
            "se_old": se_old,
            "tg_new": tg_new,
            "bs_new": bs_new,
            "sc_new": sc_new,
            "cl_all": cl_all,
        },
    }



def clean(text):
    text = text.replace("**", "").replace("Secondary*", "Secondary").replace(" (held-out scaling)", "")
    text = text.replace("2-layer residual variant", "Two-layer MLP")
    text = re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "−", text)
    text = re.sub(r"(?<=\d)e-(?=\d)", "e−", text)
    return text.replace(";", ",").replace("excl. Shulse", "without Shulse").replace("TMMp_rep", "TMMp-")


def label_rows(n):
    agreement = read_csv("results/v2/label_source_agreement.csv")
    f1 = read_csv("results/v2/label_closed_f1.csv")
    effects = read_csv("results/v2/label_ood_sensitivity.csv")
    rows = []
    for key, title, weights in [
        ("scPlantDB", "scPlantDB", "fixed"), ("CellBlaster", "CellBlaster", "fixed"),
        ("Shahan", "Shahan", "fixed"), ("bulk", "Sorted, fixed", "fixed"), ("bulk", "Sorted, refit", "retrained"),
    ]:
        row = [title]
        if key == "scPlantDB":
            row += [f"{n:,}", "100.0%", "1.000"]
        else:
            r = find_one(agreement, title, study="all", left="scPlantDB", right=key, scope="six")
            row += [f"{int(r['n']):,}", fmt_pct(r["agreement"]) + "%", fmt(r["kappa"])]
        for model in ("mlp11", "lightgbm"):
            row.append(fmt(find_one(f1, title, source=key, weights=weights, subset="all", model=model)["macro_f1"]))
        if key in ("scPlantDB", "bulk"):
            def contrast(model, score):
                return find_one(effects, score, weights=weights, source=key, subset="all",
                                model=model, score=score, rotation="six")
            for model, score in [("mlp11", "mlp_l2_gate5"), ("mlp11", "mlp_l2_gate8"), ("lightgbm", "max_logit")]:
                item = contrast(model, score)
                row += [fmt_pp_raw(item["matched_unknown_reject_delta_pp"]), fmt(item["deploy_mad_pp"], 1)]
            row.append(fmt(contrast("mlp11", "msp_b")["deploy_mad_pp"], 1))
        else:
            row += ["—"] * 7
        rows.append(row)
    return rows


def article_tables(ctx, d, ex):

    k9 = d["k9"]
    dec = k9["dec"]
    a1 = k9["a1"]
    sens = k9["sens"]
    se_new = k9["se_new"]
    se_old = k9["se_old"]
    bs_new = k9["bs_new"]
    sc_new = k9["sc_new"]
    cl_all = k9["cl_all"]
    groups = {key: [] for key in SUPPLEMENT_TABLE_KEYS}

    # S2. Four-Study Closed-Set Classification Summary
    scope_lbl = {**{s: s for s in STUDIES}, "equal_mean": "4-study mean", "pooled": "Pooled"}
    for scope in (*STUDIES, "equal_mean", "pooled"):
        for m_key in ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_20261223", "mlp_20261224", "mlp_ens"):
            r = d["g2_s"][(scope, m_key)]
            groups["S2"].append([
                f"{scope_lbl[scope]}", f"{MODEL_DISPLAY[m_key]}", f"{fmt(r['random_f1'], 3)}",
                f"{fmt(r['lodo_f1'], 3)}", f"{fmt(r['delta_f1'], 3, signed=True)}", f"{fmt(r['random_ba'], 3)}",
                f"{fmt(r['lodo_ba'], 3)}", f"{fmt(r['random_mcc'], 3)}", f"{fmt(r['lodo_mcc'], 3)}",
                f"{fmt(r['random_ap'], 3)}", f"{fmt(r['lodo_ap'], 3)}",
            ])
    # S4. Four-Study Equal-Mean Calibration and Threshold Transfer
    state_names = {"U": "Uncalibrated", "A": "In-domain", "B": "Held-out-study"}
    for m_key in ("logreg", "lgbm", "mlp_20261222", "mlp_ens"):
        for st_code in ("U", "A", "B"):
            def _g3v(tbl: str, met: str, pol: str = "") -> float:
                crit = {"table": tbl, "model": m_key, "state": st_code, "metric": met}
                if pol:
                    crit["policy"] = pol
                return float(find_one(ctx["g3_sum"], f"{m_key} {st_code} {met}", **crit)["mean"])

            groups["S4"].append([
                f"{MODEL_DISPLAY[m_key]}", f"{state_names[st_code]}", f"{_g3v('calibration', 'T'):.2f}",
                f"{_g3v('calibration', 'tau'):.2f}", f"{_g3v('calibration', 'nll'):.2f}", f"{_g3v('calibration', 'brier'):.2f}",
                f"{_g3v('calibration', 'ece'):.3f}", f"{_g3v('calibration', 'aurc'):.3f}", f"{_g3v('selective', 'c', 'locked'):.3f}",
                f"{fmt_pp(_g3v('selective', 'deviation', 'locked'))}", f"{_g3v('selective', 'risk', 'locked'):.3f}", f"{_g3v('selective', 'C_endo', 'locked'):.3f}",
                f"{fmt_pp(_g3v('selective', 'gap', 'locked'), signed=True)}", f"{_g3v('selective', 'R_endo', 'locked'):.3f}",
            ])
    # S5. Complete 2×2 Embedding × Normalization Distance Grid (K = 4)
    distance_models = {"mlp11": "ResidualMLP", "mlp16": "Two-layer MLP"}
    distance_views = {"mlp_l2": "MLP 128D L2", "mlp_raw": "MLP 128D Raw", "pca_l2": "PCA50 L2", "pca_raw": "PCA50 Raw"}
    for r in ctx["v2_grid"]:
        if r["axis"] == "study_mean" and r["value"] == "all":
            b_lbl = {"0": "Distance only", "5": "5+5 dual gate", "8": "8+2 dual gate"}[r["budget"]]
            groups["S5"].append([
                f"{distance_models.get(r['model'], r['model'])}", f"{distance_views.get(r['view'], r['view'])}", f"{b_lbl}",
                f"{fmt(r['auroc'], 3)}", f"{fmt_pct(r['matched_unknown_reject'], 1)}", f"{fmt_pp_raw(r['matched_rejection_gain_pp'], 1)}",
                f"{fmt_pct(r['deployed_coverage'], 1)}", f"{fmt_pct(r['deployed_unknown_reject'], 1)}", f"{fmt_pp_raw(r['deployed_rejection_gain_pp'], 1)}",
            ])
    # S11. GSE167135 Per-Library Depth Confounding
    leaf_lookup = {(r["model"], r["score"], r["control"], r["library"]): r for r in ctx["v2_leaf_lib"]}
    for ctrl in ("Mesophyll", "Leaf guard cell"):
        for lib in ("SRX10136411", "SRX10136412", "SRX10136413", "SRX10136414"):
            rd = leaf_lookup[("mlp11", "detected", ctrl, lib)]
            rm = leaf_lookup[("mlp11", "msp_b", ctrl, lib)]
            rl_msp = leaf_lookup[("lightgbm", "msp_b", ctrl, lib)]
            rl_mx = leaf_lookup[("lightgbm", "max_logit", ctrl, lib)]
            groups["S11"].append([
                f"{ctrl}", f"{lib} ({rd['reporter']})", f"{int(rd['cells_n']):,}",
                f"{float(rd['umi_median']):.0f}", f"{float(rd['detected_agi_median']):.0f}", f"{fmt_pct(rd['matched_unknown_reject'], 1)} / {fmt_pct(rd['deployed_unknown_reject'], 1)}",
                f"{fmt_pct(rm['matched_unknown_reject'], 1)} / {fmt_pct(rm['deployed_unknown_reject'], 1)}", f"{fmt_pct(rl_msp['matched_unknown_reject'], 1)} / {fmt_pct(rl_msp['deployed_unknown_reject'], 1)}", f"{fmt_pct(rl_mx['matched_unknown_reject'], 1)} / {fmt_pct(rl_mx['deployed_unknown_reject'], 1)}",
            ])
    # S15. Integrated Gradients Quadrature Convergence
    mod_name_ig = {"mlp11": "ResidualMLP", "mlp16": "Two-layer MLP"}
    ig_rule_md = {
        "uniform64_f32": "Zero: 64-pt uniform (float32)",
        "uniform64_f64": "Zero: 64-pt uniform (float64)",
        "power4_gl128": "Zero: α = t⁴ GL-128 (float64)",
        "power4_gl256": "Zero: α = t⁴ GL-256 (float64)",
        "power4_gl512": "Zero: α = t⁴ GL-512 (float64)",
        "power4_gl256_native_endpoints": "Zero: α = t⁴ GL-256 (native float32)",
    }
    ig_lvl_md = {"path": "50 real refs: α = t⁴ GL-256 (per-path)", "per_cell_mean": "50 real refs: α = t⁴ GL-256 (per-cell mean)"}
    for mod in ("mlp11", "mlp16"):
        for r in ctx["v2_ig_zero"]:
            if r["model"] == mod and r["study"] == "pooled":
                groups["S15"].append([
                    f"{mod_name_ig[mod]}", f"{ig_rule_md.get(r['method'], r['method'])}", f"{int(r['n']):,}",
                    f"{float(r['protocol_median']):.2e}", f"{float(r['protocol_p95']):.2e}", f"{float(r['unfloored_p95']):.2e}",
                    f"{int(r['above_5pct']):,}",
                ])
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                groups["S15"].append([
                    f"{mod_name_ig[mod]}", f"{ig_lvl_md.get(r['level'], r['level'])}", f"{int(r['n']):,}",
                    f"{float(r['protocol_median']):.2e}", f"{float(r['protocol_p95']):.2e}", f"{float(r['unfloored_p95']):.2e}",
                    f"{int(r['above_5pct']):,}",
                ])
    # S16. Endodermal markers among the top 50 positive attributions
    for r in ctx["v2_enrichment"]:
        m_disp = {"logreg": "LogReg", "lgbm": "LightGBM", "mlp11": "ResidualMLP"}[r["model"]]
        z_agis = "None" if r["v2_zero256_loci"] == "NA" else r["v2_zero256_loci"].replace("|", ", ")
        r_agis = "None" if r["v2_real50_loci"] == "NA" else r["v2_real50_loci"].replace("|", ", ")
        groups["S16"].append([
            f"{r['study']}", f"{m_disp}", f"{r['M']}/{r['N']}",
            f"{r['v121_x']}/50 (q={float(r['v121_q']):.3g}, {('Yes' if r['v121_sig'] == '1' else 'No')})", f"{r['v2_zero256_x']}/50 ({z_agis}; q={float(r['v2_zero256_q']):.3g}, {('Yes' if r['v2_zero256_sig'] == '1' else 'No')})", f"{r['v2_real50_x']}/50 ({r_agis}; q={float(r['v2_real50_q']):.3g}, {('Yes' if r['v2_real50_sig'] == '1' else 'No')})",
        ])
    # S8. Nine-Study Per-Study Primary Contrasts, Amendment 1, and Sensitivity Analyses
    for s in S_NEW:
        groups["S8"].append([
            f"{STUDY_SHORT[s]}", f"{fmt_pp_raw(k9['ps_tot'][s], 3)}", f"{fmt_pp_raw(k9['ps_o1_sco'][s], 3)}",
            f"{fmt_pp_raw(sc_new[s, 'matched']['risk'], 3)}", f"{fmt_pp_raw(sc_new[s, 'matched']['gap'], 3)}", f"{100.0 * float(bs_new[s, 'lightgbm:max_logit', 'deployed']['abs_miss']):.3f}",
        ])
    groups["S8"].append([
        f"Primary 5-study mean (28 rot.)", f"{fmt_pp_raw(dec['rejection_improvement_pp'], 3)}", f"{fmt_pp_raw(a1['difference_pp'], 3)}",
        f"{fmt_pp_raw(dec['risk_delta_pp'], 3)}", f"{fmt_pp_raw(dec['gap_delta_pp'], 3)}", f"{float(dec['locked_mad_pp']):.3f}",
    ])
    groups["S8"].append([
        f"Sensitivity 1: Lab clusters (4 groups, all pass)", f"{fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3)}", f"{fmt_pp_raw(k9['a1_lab_cluster'], 3)}",
        f"{fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3)}", f"{fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3)}", f"{float(sens['laboratory_clusters']['locked_mad_pp']):.3f}",
    ])
    groups["S8"].append([
        f"Sensitivity 2: 10x-only (excl. Shulse; MAD > 5)", f"{fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3)}", f"—",
        f"{fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3)}", f"{fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3)}", f"{float(sens['ten_x_only']['locked_mad_pp']):.3f}",
    ])
    # S7. Nine-Study All 21 Model × Scorer Combinations on Expansion Cohort (and Diagnostic Cohort Paired Means)
    k9_mod_lbl = {"lightgbm": "LightGBM", "logreg": "LogReg", "mlp11": "ResidualMLP"}
    k9_sco_lbl = {
        "detected": "Detected AGIs",
        "energy": "Energy",
        "entropy": "Shannon entropy",
        "fraction": "Expression fraction",
        "max_logit": "max-logit",
        "msp_b": "MSP (held-out scaling)",
        "5+5": "L2-kNN + MSP (5+5)",
        "8+2": "L2-kNN + MSP (8+2)",
        "mahal_mlp": "Mahalanobis (128D)",
    }
    for meth in sorted({m for (m, _) in se_new.keys()}):
        rm = se_new[(meth, "matched")]
        rd = se_new[(meth, "deployed")]
        ro = se_old[(meth, "matched")]
        m_part, s_part = meth.split(":", 1)
        disp = f"{k9_mod_lbl[m_part]} — {k9_sco_lbl[s_part]}"
        groups["S7"].append([
            f"{disp}", f"{float(rm['auroc']):.3f}", f"{fmt_pct(rm['unknown_reject'], 1)}",
            f"{fmt_pct(rm['risk'], 1)}", f"{fmt_pct(rm['gap'], 1)}", f"{fmt_pct(rd['coverage'], 1)}",
            f"{100.0 * float(rd['abs_miss']):.1f}", f"{fmt_pct(rd['unknown_reject'], 1)}", f"{fmt_pct(ro['unknown_reject'], 1)}",
        ])
    # S9. Nine-Study Closed-Set LODO Macro-F1 (8 Training Studies per Fold)
    for s in ALL_K9:
        coh = "Diagnostic" if s in STUDIES else "Expansion"
        rm, rl, rg = cl_all[(s, "mlp11")], cl_all[(s, "lightgbm")], cl_all[(s, "logreg")]
        note = f"4 present classes: {float(rm['macro_F1_present']):.3f} / {float(rl['macro_F1_present']):.3f} / {float(rg['macro_F1_present']):.3f}" if s == "SRP166333" else "6 classes"
        groups["S9"].append([
            f"{STUDY_SHORT[s]} ({coh})", f"{int(rm['n']):,}", f"{float(rm['macro_F1']):.3f}",
            f"{float(rl['macro_F1']):.3f}", f"{float(rg['macro_F1']):.3f}", f"{note}",
        ])
    # S14. Single-Panel Gene Ablations and HVG-Matched Random Controls (K = 4 LODO)
    for r in d["ab_rows"]:
        groups["S14"].append([
            f"{r['model']}", f"{r['full']}", f"{r['del_b']}",
            f"{r['del_c']}", f"{r['del_d']}", f"{r['a1_rand']}",
            f"{r['d_vs_a1']}", f"{r['both_pos']}",
        ])
    tables = {}
    def add(key, title, heads, rows):
        headers = heads.split("|")
        require(all(len(r) == len(headers) for r in rows), f"Table {key}: wrong column count")
        tables[key] = Table(title, headers, [[clean(str(c)) for c in row] for row in rows])

    def interval(name):
        return "[" + ", ".join(fmt(v, 1, name != "ci_c4") for v in k9[name]) + "]"

    def passed(v):
        return "Pass" if v else "Fail"

    gains = list(a1["per_study_pp"].values())
    status = dec["criteria"]
    require(status == [True, True, False, True] and not dec["confirmed"] and not a1["amended_confirmed"], "Decision")
    add("1", "Prespecified comparison in five additional studies and the pre-unblinding amendment",
        "Outcome|Required|Observed|95% t interval|Result", [
        ["Rejection gain", f"≥ +10.0 and ≥ {dec['required']}/{dec['K_new']} positive", fmt_pp_raw(dec["rejection_improvement_pp"], 3) + f" ({dec['positive']}/{dec['K_new']})", interval("ci_c1"), passed(status[0])],
        ["Selective risk change", "≤ +1.0", fmt_pp_raw(dec["risk_delta_pp"], 3), interval("ci_c2"), passed(status[1])],
        ["Absolute endodermal gap change", "≤ +2.0", fmt_pp_raw(dec["gap_delta_pp"], 3), interval("ci_c3_stu"), passed(status[2])],
        ["Locked coverage MAD", "≤ 5.0", fmt(dec["locked_mad_pp"]), interval("ci_c4"), passed(status[3])],
        ["Amendment 1, score change within LightGBM", "> +3.0", fmt_pp_raw(a1["difference_pp"], 3) + f" ({sum(x>0 for x in gains)}/{len(gains)})", interval("ci_a1"), passed(a1["strictly_greater_than_3pp"])],
        ["Primary decision", "All four criteria", f"{sum(status)}/{len(status)} passed", "—", "Unconfirmed"]])
    for key, t, title, heads in zip(("2", "3", "4", "S17", "S18", "S19"), ex["tables"], [
        "Rejection of cells from missing tissues at 90% acceptance of known cells",
        "Acceptance and rejection under native, customary and calibrated cutoffs",
        "Paired bootstrap intervals for query cells and ranges across the five additional studies",
        "Closed-set Macro-F1 before rejection in each cohort",
        "Paired estimates by test study", "Influence of omitting each test study on the paired estimates"],
        ["Method and score|Rejected (%)|AUROC|Risk (%)|Gap (pp)",
         "Method|Threshold source|Known accepted (%)|Unseen rejected (%)",
         "Endpoint|Estimate|95% interval|Study range", None, None, None]):
        add(key, title, heads or "|".join(t.headers), t.rows)
    titles = [
        "Closed-set classification in four studies", "Calibration and threshold transfer across four studies",
        "Distances in neural and principal component space", "Depth and rejection by leaf library",
        "Integrated gradients and numerical convergence", "Endodermal markers among the 50 highest positive attributions",
        "Study contrasts and sensitivity to grouping", "Rejection scores with eight training studies",
        "Closed-set Macro-F1 with eight training studies", "Changes after removing one gene panel at a time",
        "Diagnostic cohort and outer training sets", "Closed-set performance and transfer of the 90% cutoff",
        "Rejection of unseen tissues in 24 diagnostic rotations", "Matched and deployed rejection of root, shuffled and leaf profiles",
        "Rejection of known roots after count thinning", "Sensitivity to the source of tissue labels"]
    heads = [
        "Study|Model|F1 R|F1 L|Drop|BA R|BA L|MCC R|MCC L|AP R|AP L",
        "Model|Scaling|T|τ|NLL|Brier|ECE|AURC|Cover|MAD|Risk|Endo|Gap|Recall",
        "Model|Space|Budget|AUROC|Match|Gain|Cover|Locked|Gain",
        "Leaf cells|Library|Cells|UMI|Genes|Genes only|MLP MSP|Tree MSP|Tree logit",
        "Model|Reference and rule|Count|Median|P95|Raw P95|≥ 5%",
        "Study|Model|M/N|Uniform|Zero reference|Real references",
        "Study or analysis|Gain|Amendment|Risk change|Gap change|MAD",
        "Model and score|AUROC|Match|Risk|Gap|Cover|MAD|Locked|Original",
        "Study and cohort|Cells|MLP|LightGBM|LogReg|Class support",
        "Model|Full F1|Organelle|Ribosome|Protoplast|Random|Difference|Both",
        "Study|Source|Rows|Closed|Outside|Endodermis|Training|Panel + / −",
        "Model|Random F1|LODO F1|Drop|AP|Within|Held out|Unscaled|Gap change|Risk change",
        "Model and score|Role|AUROC|Match|Own|MLP|Cover|MAD|Locked|Status",
        "Model and score|Root|Swaps|Gene|Cell|Mesophyll|Guard",
        "Thinning|Failed|MLP, all|MLP, retained|Tree, all|Tree, retained",
        "Source|Cells|Agree|κ|MLP|Tree|Gain A|MAD A|Gain B|MAD B|Gain C|MAD C|MSP MAD"]
    flow = ctx["g0_flow"]
    n = sum(int(r["closed"]) for r in flow)
    outside = sum(int(r["outside_closed"]) for r in flow)
    endo = sum(int(r["Endodermis"]) for r in ctx["g0_classes"])
    counts = [sum(int(r["suberin"].split(" / ")[j].replace(",", "")) for r in d["t1_rows"]) for j in (0, 1)]
    extra = [[[r["study"], r["author"], r["h5ad"], r["closed"], r["outside"], f"{r['endo_n']} ({r['endo_pct']})", r["lodo_train"], r["suberin"]] for r in d["t1_rows"]]]
    extra[0].append(["Total", "9 libraries", f"{sum(int(r['h5ad_rows']) for r in flow):,}", f"{n:,}", f"{outside:,}", f"{endo:,} ({100*endo/n:.1f}%)", "—", f"{counts[0]} / {counts[1]:,}"])
    extra.extend([[list(r.values()) for r in d[f"t{i}_rows"]] for i in range(2, 6)])
    extra.append(label_rows(n))
    for i, (title, header) in enumerate(zip(titles, heads), 1):
        key = ('S2', 'S4', 'S5', 'S11', 'S15', 'S16', 'S8', 'S7', 'S9', 'S14', 'S1', 'S3', 'S6', 'S10', 'S12', 'S13')[i-1]
        rows = groups[key] if i <= 10 else extra[i-11]
        add(key, title, header, rows)
    marker_rows = read_csv("results/rootcap_v22/marker_detection.csv", 6)
    marker_names = list(marker_rows[0])[4:]
    require(len(marker_names) == 5, "Expected five marker loci")
    add("S20", "Post hoc detection of loci associated with root cap layers and maturation",
        "Study|Reference|Call|Cells|" + "|".join(marker_names),
        [[{"SRP171040": "Ryu", "SRP173393": "Denyer"}[r["study"]],
          r["reference"].replace("Columella", "Col"), r["prediction"].replace("Columella", "Col"),
          f"{int(r['n']):,}", *[f"{int(r[g]):,}" for g in marker_names]] for r in marker_rows])
    return tables



SUPPLEMENT_TABLE_KEYS = tuple(f"S{i}" for i in range(1, 21))


def manuscript(ctx, d, ex, tables):
    k = d["k9"]
    dec, amend = k["dec"], k["a1"]
    def rows(key):
        return tables[key].rows

    base, calibration, scores = rows("S3"), rows("S4"), rows("S6")
    ref, tree, mlp = base[0], base[2], base[3]
    raw, within, held = calibration[6:9]
    labels = rows("S13")
    support = read_csv("preregistration/support_k9.csv", 9)
    n = {r["study"]: int(r["six"]) for r in support}
    full, extra = sum(n.values()), sum(n[s] for s in S_NEW)
    original = full - extra
    outside = sum(int(r["outside_closed"]) for r in ctx["g0_flow"])
    genes = int(ex["full"])
    shared = genes - int(ctx["k9_hvg"][0]["absent_total"])
    loci = int(ctx["k9_hvg"][0]["hvg_n"])
    endo = sum(int(r["Endodermis"]) for r in ctx["g0_classes"])
    unknowns = read_csv("results/gate0/v12/exclusions.csv")
    niche = sum(int(r["n"]) for r in unknowns if r["population"] == "outside_closed_set" and r["Celltype"] == "Stem cell niche")
    f1 = [float(k["cl_all"][s, "lightgbm"]["macro_F1"]) for s in STUDIES]
    new6 = [float(k["cl_all"][s, "lightgbm"]["macro_F1"]) for s in S_NEW if s != "SRP166333"]
    gain, risk, gap, mad, contrast = [r[2].split()[0] for r in rows("1")[:5]]
    rotations, applicable = dec["n_rotations"], dec["n_endo_applicable"]
    dual, crit = d["dual_map"], d["crit_map"]
    mlp_msp, maxlog = dual["mlp11", "msp_b"], dual["lightgbm", "max_logit"]
    leaves = [r for r in ctx["v2_leaf_lib"] if r["model"] == "mlp11" and r["score"] == "detected"]
    targets = read_json("results/manuscript/thinning_targets.json")
    n_leaf = sum(int(r["cells_n"]) for r in leaves)
    meso = sum(int(r["cells_n"]) for r in leaves if r["control"] == "Mesophyll")
    deep = next(r for r in leaves if r["control"] == "Mesophyll" and r["reporter"] == "ATML1p")
    thin = {(r["scope"], r["level"]): r for r in ctx["v2_thin"] if r["model"] == "lightgbm" and r["score"] == "max_logit"}
    early = {r["measure"]: float(r["median"]) for r in read_csv("results/v2/ig_early_variation.csv") if r["model"] == "mlp11" and r["study"] == "pooled"}
    paths = sum(int(r["n"]) for r in ctx["v2_ig_path"] if r["study"] == "pooled" and r["level"] == "path")
    ranks = {r["ranking"]: r for r in read_csv("results/v2/ig_ranking_stability.csv") if r["scope"] == "equal_union" and r["model"] == "mlp11"}
    rank = ranks["absolute"]
    zero = {r["method"]: r for r in ctx["v2_ig_zero"] if r["study"] == "pooled" and r["model"] == "mlp11"}
    def s9(method, mode="matched", metric="unknown_reject", cohort="se_new"):
        return fmt_pct(k[cohort][method, mode][metric])
    def rotation_pair(study, subset):
        return tuple(fmt_pct(statistics.mean(float(r["unknown_reject"]) for r in ctx["k9_st"]
                    if r["study"] == study and r["stratum"] == subset and r["mode"] == mode
                    and r["method"] == "lightgbm:max_logit")) + "%" for mode in ("matched", "deployed"))
    def confusion(model, idx, label, target):
        row = next(r for r in ctx["g2_conf"] if r["model"] == model and r["study"] == STUDIES[idx] and r["design"] == "LODO" and r["label"] == label)
        return fmt_pct(row["fraction_"+target], 0)
    def rejection(model, score, key="root_matched"):
        return fmt_pct(dual[model, score][key])
    def gate(model, budget):
        return fmt_pp_raw(crit[model, str(budget)]["unknown_reduction_pp"])
    def score_gap(score):
        return float(find_one(ctx["v2_axis"], score, axis="study_mean", value="all", model="mlp11", score=score)["matched_gap"])
    def cap_group(group):
        return fmt_pct(find_one(read_csv("results/v2/ood_subgroups_4plus2.csv"), group, model="lightgbm",
                          score="max_logit", subset=group, study="mean")["matched_unknown_reject"])
    mlp_gaps = [float(r["gap"]) for r in ctx["g3_sel"] if r["model"] == "mlp_20261222" and r["state"] == "B" and r["policy"] == "locked"]
    sets = [float(r["empty"]) for r in read_csv("results/v2/ood_conformal_sets_means.csv")
            if r["group"] == "unknown" and r["axis"] == "study_mean"]
    def span(v, digits=3):
        return fmt(min(v), digits) + "–" + fmt(max(v), digits)
    # Recompute the descriptive criteria directly from the archived rotations.
    blocks = []
    from score_audit import audit
    screening = audit()
    passing = {m for m, r in screening.items() if r["passes"]}
    require(passing == {"lightgbm:msp_b", "lightgbm:entropy", "mlp11:8+2", "mlp11:mahal_mlp"},
            "Secondary comparison inventory changed")
    require(list(screening["lightgbm:max_logit"]["criteria"]) == dec["criteria"], "Primary decision mismatch")
    require(len(screening) == len(rows("S7")), "Incomplete score screening")
    coverage_gap = {r["study"]: fmt_pp(float(r["gap"]), True) for r in ctx["g3_sel"]
                    if r["model"] == "mlp_20261222" and r["state"] == "B" and r["policy"] == "locked"}
    g_ryu, g_den, g_zhang, g_wend = [coverage_gap[s] for s in STUDIES]
    omitted = fmt_pct(1 - float(k["se_new"]["lightgbm:msp_b", "deployed"]["unknown_reject"]))
    routes = read_csv("results/v2/ood_routes_summary.csv")
    def route(held, target):
        cells = [float(r["fraction_of_unknown"]) for r in routes if r["held"] == held and r["assigned"] == target
                 and r["score"] == "msp_b" and r["model"] == "lightgbm" and r["mode"] == "deployed"]
        require(len(cells) == len(STUDIES), "Missing diagnostic route")
        return fmt_pct(statistics.mean(cells))
    col_lrc, lrc_col = route("Columella", "LRC"), route("LRC", "Columella")
    markers = read_csv("results/rootcap_v22/marker_detection.csv", 6)
    def detected(study, ref, call, gene):
        row, = [r for r in markers if (r["study"], r["reference"], r["prediction"]) == (study, ref, call)]
        return fmt_pct(int(row[gene])/int(row["n"]))
    passed_n = sum(dec["criteria"])
    tests = len(dec["criteria"])
    def section(s):
        blocks.append(("section", s))
    def sub(s):
        blocks.append(("sub", s))
    def p(s):
        blocks.append(("p", s))
    section("Title Page")
    blocks.append(("title", MANUSCRIPT_TITLE))
    p("Short title: " + SHORT_TITLE)
    p("Mu Liang")
    p("Independent Researcher, Beijing, China")
    p("Corresponding author: Mu Liang, Independent Researcher, Beijing, China. Email: mu@stillmargin.com")
    p(MATERIALS)
    p("ORCID: 0009-0009-6996-8611")
    p("Keywords: Arabidopsis thaliana, root cap, endodermis, single-cell annotation, label transfer, selective prediction")

    primary = screening["lightgbm:max_logit"]
    secondary = screening["lightgbm:msp_b"]
    require(primary["positive"] == dec["positive"] == len(S_NEW), "Study direction mismatch")
    scored = {r[0]: r for r in rows("2")}
    require(float(scored["Subsampled LightGBM max-logit"][1]) > float(scored["Seurat"][1]),
            "Same-reference comparison mismatch")
    require(all(float(scored[tree_score][1]) > float(scored[tool][1])
                for tree_score in ("LightGBM max-logit", "LightGBM MSP")
                for tool in ("SingleR", "CellTypist")), "Full-reference comparison mismatch")
    distance_gains = {r[1]: r[5] for r in rows("S5")
                      if r[0] == "ResidualMLP" and r[2] == "8+2 dual gate"}
    candidates = ("lightgbm:msp_b", "lightgbm:entropy", "mlp11:8+2", "mlp11:mahal_mlp")
    require(set(candidates) == passing, "Secondary screening inventory mismatch")
    gaps = [screening[key]["gap"] for key in candidates]
    rates = [float(k["se_new"][key, "matched"]["unknown_reject"]) for key in candidates]
    require(rates[-1] == max(rates), "Highest rejection among the four secondary results changed")

    section("Abstract")
    p(f"In one of four single-cell studies of Arabidopsis thaliana roots, boosted trees assigned {confusion('lgbm',0,'Columella','LRC')}% of cells labeled as columella to the lateral root cap. "
      f"In another study, the predominant disagreement reversed, with {confusion('lgbm',1,'LRC','Columella')}% of cells labeled as lateral root cap assigned to columella. "
      "When the ResidualMLP neural network filtered cells by confidence, endodermal cells were overrepresented among retained cells in two studies and underrepresented in the other two. "
      "Even when the reference lacked a root cap tissue, many of its cells passed the confidence cutoff under the neighboring label. "
      "In five additional studies, we compared boosted trees with ResidualMLP under a protocol fixed before testing. "
      f"At 90% acceptance of cells from represented tissues, trees scored by their largest raw output rejected {s9('lightgbm:max_logit')}% of cells from missing tissues, compared with {s9('mlp11:msp_b')}% for the network. "
      "The absolute gap between endodermal and overall acceptance widened beyond the prespecified limit, leaving the primary hypothesis unconfirmed. "
      "LightGBM scored by calibrated maximum softmax probability was a prespecified secondary comparator. "
      "When we applied the four numerical criteria post hoc, this combination and three others met them all. "
      "Among these four, ResidualMLP with Mahalanobis distance rejected the most cells from missing tissues. "
      "Before comparing roots across studies, researchers should check which tissues the reference includes, report retention by tissue and verify ambiguous root cap assignments with independent evidence.")

    section("Introduction")
    p("Comparing columella cells across root atlases assumes that the label identifies comparable populations. Yet laboratories differ in which root segments they sample, how they prepare protoplasts, how deeply they sequence each cell and where they draw tissue boundaries @Denyer2019 @Shahan2022 @He2024 @Eekhout2026. The same expression profile may therefore receive different labels across atlases.")
    p("Even when two atlases use the same labels, a confidence cutoff can change the composition of the sample. Most annotation benchmarks measure how often a classifier recovers a reference label @Abdelaal2019. For comparisons of tissue abundance or gene expression, it also matters which cells the classifier leaves unassigned. A probability that tracks accuracy in one study may transfer poorly to another @Guo2017 @Yu2022. Moreover, a rule that retains the intended fraction of cells overall can disproportionately exclude one tissue @Jones2021 @Rabanser2025.")
    p("In four Arabidopsis root studies, we traced disagreements between columella and lateral root cap labels and measured endodermal retention. To test how classifiers handle an incomplete reference, we withheld one tissue from training and evaluated predictions in a separate study, a key safeguard in benchmarking plant models @FernandezBurda2026. In five additional studies, we tested whether boosted trees could reject more cells from missing tissues than a neural network while limiting errors, preserving endodermal representation and transferring cutoffs between studies.")
    section("Materials and methods")
    sub("Study selection and tissue labels")
    p(f"Of the 30 scPlantDB entries screened @He2024, 14 covered Arabidopsis thaliana roots. Four studies formed the diagnostic cohort @Ryu2019 @Denyer2019 @Zhang2019 @Wendrich2020. We excluded SRP330542, which comprised receptor mutants and rescue lines @Graeff2021. Removing mutant libraries from the diagnostic cohort left nine untreated wild-type or developmental reporter libraries. After deduplication and removal of conflicting records, eligible cells had at least 200 detected genes and a positive unique molecular identifier (UMI) count across {genes:,} Arabidopsis Genome Initiative (AGI) loci (Supplemental Figure S1 and Supplemental Table S1).")
    p(f"Of {original+outside:,} cells that passed these filters, {original:,} carried one of six labels shared across studies (columella, cortex, endodermis, epidermis, lateral root cap [LRC] and stele). We assessed the remaining {outside:,} cells separately because they did not constitute a single unseen tissue. Of these cells, {fmt_pct(1-niche/outside)}% carried cell-cycle, meristematic, unassigned or broad root cap labels, and the rest belonged to the stem cell niche. Among endodermal cells, only one study had at least 50 cells expressing two or more of six suberin-associated loci @Serra2022, so we report subgroup counts alone (Supplemental Figure S2).")
    p(f"Five additional studies @JeanBaptiste2019 @Shulse2019 @Shahan2022 @Gala2021 @Nolan2023 contributed {extra:,} cells after exclusion of perturbed samples and reused libraries, bringing the six-class total to {full:,}. We refer to studies by the lead author’s surname. The nine studies shared {shared:,} loci. None of the {genes-shared:,} loci absent from the Shulse dataset entered a feature set used to predict Shulse cells. Because Jean-Baptiste lacked both root cap labels, we report Macro-F1 for all six classes and for classes present in the test study (Supplemental Methods).")

    sub("Classification within and across studies")
    p("In the four diagnostic studies, we compared five random folds stratified by study and tissue with leave-one-study-out evaluation (LODO). Both closed-set designs retained all target tissues in training. In LODO, each study supplied the query cells in turn and the remaining studies supplied the reference.")
    p("Each training partition determined its own features and scaling parameters. The Seurat variance procedure @Stuart2019 selected 2,000 highly variable genes (HVGs) from raw counts, accounting for study where possible. After normalizing each cell to 10,000 counts and taking the natural logarithm of one plus each value, we standardized genes using the training means and standard deviations and clipped values to [−10, +10].")
    p("The nine-study evaluation compared multinomial logistic regression (LogReg), gradient-boosted trees implemented in LightGBM @Ke2017 and a residual multilayer perceptron (ResidualMLP, abbreviated MLP). Figures abbreviate LightGBM as LGBM. The diagnostic analysis also included a centroid classifier, which selects the tissue with the highest Pearson correlation between its mean profile and the query, and an ensemble that averages probabilities across three network initializations. A two-layer network served as an architecture control.")
    p("Macro-F1 averages the harmonic mean of precision and recall across tissues, assigning zero to classes with neither reference cells nor predictions. Studies received equal weight unless specified. To assess the contribution of the root cap boundary, we merged columella and LRC in each confusion matrix and recalculated F1 without refitting.")
    p("In a post hoc analysis of root cap layers and maturation, we grouped cells by study, reference label and LightGBM assignment and tabulated detection of five loci from the Shahan atlas @Shahan2022. This check used archived closed-set predictions and raw counts, leaving labels and cutoffs unchanged.")

    sub("Calibration and tissue-specific acceptance")
    p("Dividing the raw class scores (logits) by a positive temperature T adjusts the probabilities produced by the softmax function @Guo2017. A cell received a label if its maximum softmax probability (MSP) reached a cutoff τ @Hendrycks2017. Within each diagnostic training set, predictions from three random inner folds or three held-out training studies determined T and the cutoff targeting 90% acceptance. A third rule used the held-out studies to set the cutoff with T fixed at one.")
    p("Coverage is the fraction of cells accepted, and selective risk is the fraction of accepted cells from known tissues whose predictions disagree with the reference. In the closed set, subtracting overall coverage from endodermal coverage gives a signed gap. Positive values indicate preferential retention of endodermal cells. Endodermal recall further requires an accepted cell to receive the correct label. Supplemental Methods describe the calibration metrics.")

    sub("Testing rejection when a tissue is absent from the reference")
    p("Removing one tissue at a time from all training studies yielded 24 study–tissue pairs (rotations) in the diagnostic cohort. In each query, cells from the omitted tissue were unknown and the remaining cells were known. Rejection measures the fraction of unknown cells left unassigned. The area under the receiver operating characteristic curve (AUROC) measures how often an unknown cell outranks a known cell for rejection, giving half credit for ties.")
    p("To compare rankings at matched coverage, we used query labels to identify the boundary accepting 90% of known cells, counting ties proportionally. At that point, the absolute endodermal gap measures how far endodermal acceptance departs from 90% in rotations where endodermis is known. To assess transfer, we applied cutoffs fixed in the inner training folds and calculated the mean absolute deviation (MAD) of observed known-cell coverage from 90%. We report differences in percentage points (pp).")
    p("To rank cells for rejection, we used one minus calibrated MSP or the negative of the largest raw logit, a score known as max-logit @Hendrycks2022. Other scores included energy @Liu2020, entropy, Mahalanobis distance @Lee2018 and scores derived from conformal prediction sets @Khatri2022 @LopezDeCastro2025 @Corbetta2026. Two rules combined nearest-neighbor distance @Sun2022 with MSP, dividing a 10% rejection budget equally (5+5) or allocating 8% to distance and 2% to MSP (8+2, Supplemental Methods).")
    sub("Sequencing depth, alternative labels and gene panels")
    p(f"In held-out known cells, bi-marginal swaps preserved both gene and cell totals, whereas shuffling within genes or cells preserved only the corresponding totals. A separate comparison used {n_leaf:,} leaf cells from GSE167135 @LopezAnido2021, including {meso:,} mesophyll and {n_leaf-meso:,} guard cells. One deeper library used the ARABIDOPSIS THALIANA MERISTEM LAYER 1 promoter (ATML1p) and three shallower libraries used the TOO MANY MOUTHS promoter (TMMp).")
    p(f"To assess depth alone, we thinned root counts by retaining individual molecules with probabilities of 0.50, 0.25 or 0.10. Additional targets matched median UMI counts for ATML1p mesophyll ({int(float(deep['umi_median'])):,}), TMMp mesophyll ({targets['TMMp']}) and pooled TMMp cells ({targets['p442']}). Comparisons before and after thinning included all cells and, separately, the paired subset retaining at least 200 detected genes.")
    p("Alternative labels came from CellBlaster @Du2026, three libraries reused in the Shahan atlas @Shahan2022 and projections from bulk profiles of sorted root cells @Li2016 @Gifford2008. We quantified agreement with scPlantDB as a proportion and as Cohen’s κ, which adjusts for agreement expected from label frequencies. We evaluated existing predictions against these alternatives and refitted models using labels from fluorescence-activated cell sorting (FACS).")
    p("To test sensitivity to gene selection, we removed organellar, cytosolic ribosomal @Salih2020 or protoplasting-induced genes @Denyer2019 one panel at a time. For the last panel, ten random deletions matched the number of training HVGs removed. To explain endodermal predictions, we used coefficient-weighted inputs for regression, Shapley values for trees @Lundberg2020 and integrated gradients for neural networks @Sundararajan2017. Tests for enrichment of six endodermal markers @Shahan2022 among the 50 largest positive contributions controlled the false discovery rate across 12 tests @Benjamini1995.")

    sub("Prespecified comparison in five additional studies")
    p(f"The nine-study protocol was frozen locally before the outer models were fitted, without a third-party timestamp for the original plan. Each outer fold held out one study for testing. Within the other eight studies, each inner fold used seven for training and one for calibration. Only the five additional test studies contributed to the primary comparison. Four contributed six rotations each and Jean-Baptiste contributed four, giving {rotations} rotations, of which {applicable} retained endodermis as a known tissue.")
    p("Within each rotation, we subtracted the ResidualMLP MSP estimate from the LightGBM max-logit estimate. For rejection, selective risk and locked LightGBM coverage MAD, we averaged rotations within studies and then weighted studies equally. For the absolute endodermal gap, we averaged studies within each omitted tissue, then weighted tissues equally to account for the two missing root cap labels in Jean-Baptiste.")
    p("Confirmation required a gain in rejection of at least 10 pp at matched coverage, with gains in at least four of five studies. Selective risk could rise by at most 1 pp and the absolute endodermal gap by at most 2 pp. Locked coverage MAD had to remain at or below 5 pp. Decisions used unrounded estimates. Descriptive two-sided 95% t intervals use five study estimates and four degrees of freedom, giving a separate study-weighted estimate for the gap.")
    p(f"Section 6 of the frozen protocol listed LightGBM MSP as a secondary descriptive comparator. Before unblinding, Amendment 1 required max-logit to improve rejection over MSP within LightGBM by more than 3.0 pp. We set this margin knowing the four-study difference of {scores[13][4]} pp. Applying the four original criteria to secondary scores was a post hoc descriptive analysis with no bearing on confirmation.")
    p("To separate the contributions of classifier and score, we changed one at a time in both orders. Sensitivity analyses grouped Shahan and Nolan as one laboratory or restricted the comparison to 10x studies. For rejection alone, we also stratified Shulse libraries by sucrose treatment and examined cells passing the authors’ quality filter (COPILOT) in Shahan and Nolan.")

    sub("Exploratory comparisons planned after unblinding")
    for paragraph in ex["methods"]:
        p(paragraph)
    section("Results")
    sub("Root cap assignments reverse direction between studies")
    merged = d["rc5"]["lgbm"]
    p(f"With both root cap labels available, LightGBM assigned {confusion('lgbm',0,'Columella','LRC')}% of cells labeled as columella in Ryu to the lateral root cap. In Denyer, the predominant disagreement ran in the opposite direction, with {confusion('lgbm',1,'LRC','Columella')}% of LRC-labeled cells assigned to columella (Figure 1). The corresponding rates for ResidualMLP were {confusion('mlp_20261222',0,'Columella','LRC')}% and {confusion('mlp_20261222',1,'LRC','Columella')}% (Supplemental Figure S3).")

    p(f"Holding out a study reduced Macro-F1 in all {len(STUDIES)*len(base)} paired comparisons, with losses of {d['pair_drop_min'].lstrip('+')} to {d['pair_drop_max'].lstrip('+')} (Supplemental Figure S4 and Supplemental Table S2). Mean Macro-F1 fell from {tree[1]} to {tree[2]} for LightGBM and from {ref[1]} to {ref[2]} for the centroid classifier (Supplemental Table S3). The latter had the highest mean endodermal F1 ({d['centroid_endo_f1']}).")
    p(f"Combining the root cap labels more than halved the loss for both LightGBM (from {tree[3].lstrip('+')} to {fmt(merged['drop'])}) and ResidualMLP (from {mlp[3].lstrip('+')} to {fmt(d['rc5']['mlp_20261222']['drop'])}). With the two labels merged, LightGBM reached a mean Macro-F1 of {fmt(merged['LODO'])} on held-out studies and an F1 of {fmt(merged['LODO_rc'])} for the root cap itself.")

    sub("Overall acceptance conceals opposite shifts in endodermal retention")
    p(f"Setting the confidence cutoff on held-out training studies brought overall acceptance closer to 90%. Compared with random inner folds, this reduced the mean absolute deviation from {mlp[5]} to {mlp[6]} pp for ResidualMLP and from {tree[5]} to {tree[6]} pp for LightGBM (Supplemental Figures S5, S6 and S7 and Supplemental Table S4).")
    p(f"Despite this improvement, the ResidualMLP cutoff retained endodermal cells more often than average in Ryu ({g_ryu} pp) and Denyer ({g_den} pp), but less often in Zhang ({g_zhang} pp) and Wendrich ({g_wend} pp). Averaging across studies reduced these opposing differences to a signed gap of {held[12]} pp (Figure 2).")

    sub("Cells from a missing root cap tissue often receive the neighboring label")
    p(f"With columella excluded from training, LightGBM assigned {col_lrc}% of columella cells to LRC under locked MSP cutoffs. When we excluded LRC, {lrc_col}% of LRC cells received the columella label (Figure 3). The denominator in each case includes cells left unassigned.")
    p(f"Across the six omitted tissues in the four diagnostic studies, ResidualMLP MSP rejected {fmt_pct(mlp_msp['root_matched'])}% of unknown cells at matched coverage. The locked cutoffs rejected {fmt_pct(mlp_msp['root_deployed'])}% while accepting {fmt_pct(mlp_msp['deployed_coverage'])}% of known cells. For ResidualMLP, the 8+2 rule improved matched rejection over calibrated MSP by {distance_gains['MLP 128D L2'].lstrip('+')} pp with unit-length normalization of the 128-dimensional representation and by {distance_gains['MLP 128D Raw'].lstrip('+')} pp with the raw representation. Both gains fell below the 10 pp target (Supplemental Figure S8 and Supplemental Tables S5 and S6).")

    sub("Boosted trees improve rejection across five additional studies with an endodermal trade-off")
    p(f"At 90% acceptance of known cells, LightGBM max-logit rejected {s9('lightgbm:max_logit')}% of cells from missing tissues, compared with {s9('mlp11:msp_b')}% for ResidualMLP MSP. Rejection improved in all five studies, with a mean gain of {gain} pp, while mean selective risk fell by {risk.lstrip('−')} pp (Figure 4 and Table 1). With cutoffs fixed before testing, the two models rejected {s9('lightgbm:max_logit','deployed')}% and {s9('mlp11:msp_b','deployed')}%, respectively, and coverage MAD for LightGBM was {mad} pp, within the 5 pp limit.")
    p(f"The trade-off emerged in the {applicable} rotations in which endodermis remained in the reference. The tissue-weighted absolute gap between endodermal and overall acceptance widened by {gap.lstrip('+')} pp, narrowly exceeding the prespecified 2.0 pp limit. The comparison therefore met {passed_n} of {tests} criteria, leaving the primary hypothesis unconfirmed. Within LightGBM, max-logit improved rejection over MSP by {contrast.lstrip('+')} pp, exceeding the additional 3.0 pp margin in Amendment 1.")

    sub("Four combinations met all four numerical criteria in a post hoc analysis")
    p(f"When we applied the four numerical criteria post hoc to all {len(screening)} model–score combinations, four met every criterion (Supplemental Table S7). At matched coverage, rejection was {s9('lightgbm:msp_b')}% for LightGBM MSP, {s9('lightgbm:entropy')}% for LightGBM entropy, {s9('mlp11:8+2')}% for the ResidualMLP 8+2 rule and {s9('mlp11:mahal_mlp')}% for ResidualMLP Mahalanobis distance. Across these four combinations, increases in the tissue-weighted absolute endodermal gap ranged from {min(gaps):.2f} to {max(gaps):.2f} pp.")
    p(f"Relative to ResidualMLP MSP, LightGBM MSP increased rejection by {secondary['gain']:.1f} pp, reduced selective risk by {abs(secondary['risk']):.2f} pp and widened the absolute endodermal gap by {secondary['gap']:.2f} pp. With locked cutoffs, coverage MAD was {secondary['mad']:.2f} pp.")
    p(f"Changing the classifier accounted for most of the rejection gain in either order (Figure 4). With MSP as the starting score, changing classifiers added {k['o1_mod']:.1f} pp and switching to max-logit added {k['o1_sco']:.1f} pp. Reversing the order attributed {k['o2_sco']:.1f} pp to the score and {k['o2_mod']:.1f} pp to the classifier.")

    sub("Study composition affects estimates of tissue balance and cutoff transfer")
    lab, ten = rows("S8")[-2:]
    p(f"Grouping Shahan and Nolan as one laboratory reduced the gap change to {lab[4]} pp. All four numerical criteria and the amendment were met under this weighting (rejection {lab[1]} pp, risk {lab[3]} pp, coverage MAD {lab[5]} pp and within-tree gain {lab[2]} pp). Restricting the analysis to 10x studies also reduced the gap change ({ten[4]} pp), although coverage MAD rose above the limit to {ten[5]} pp (Supplemental Table S8).")
    with_sugar, no_sugar = (rotation_pair(S_NEW[1], group) for group in ("A_to_C", "D_to_J"))
    shahan, nolan = (rotation_pair(study, "COPILOT") for study in S_NEW[2::2])
    p(f"In Shulse, LightGBM max-logit rejected {with_sugar[0]} of unknown cells with sucrose and {no_sugar[0]} without sucrose at matched coverage. The corresponding rates with locked cutoffs were {with_sugar[1]} and {no_sugar[1]}. Among cells retained by COPILOT, rejection at matched coverage was similar in Shahan ({shahan[0]}) and Nolan ({nolan[0]}), whereas locked cutoffs rejected {shahan[1]} and {nolan[1]}, respectively.")
    p(f"When the same four diagnostic studies served as queries, expanding the training set from three to eight studies raised matched rejection from {scores[13][3]}% to {s9('lightgbm:max_logit',cohort='se_old')}% for LightGBM max-logit. The corresponding increases for ResidualMLP were from {scores[0][3]}% to {s9('mlp11:msp_b',cohort='se_old')}% with MSP, {scores[2][3]}% to {s9('mlp11:8+2',cohort='se_old')}% with the 8+2 rule and {scores[6][3]}% to {s9('mlp11:mahal_mlp',cohort='se_old')}% with Mahalanobis distance. In the four additional studies with all six classes, closed-set LightGBM Macro-F1 ranged from {min(new6):.3f} to {max(new6):.3f} (Supplemental Table S9).")

    sub("Sequencing depth and label source influence rejection")
    detection = dual["mlp11", "detected"]
    p(f"Shuffling counts while preserving cell and gene totals produced lower rejection than withholding a root tissue. At matched coverage, LightGBM max-logit rejected {fmt_pct(maxlog['joint_matched'])}% of shuffled profiles and ResidualMLP Mahalanobis distance rejected {rejection('mlp11','mahal_mlp','joint_matched')}% (Supplemental Figure S9 and Supplemental Table S10). LightGBM max-logit rejected {fmt_pct(maxlog['Mesophyll_matched'])}% of leaf mesophyll cells and {fmt_pct(maxlog['Leaf guard cell_matched'])}% of guard cells. Yet a locked cutoff on gene count alone rejected {fmt_pct(detection['Leaf guard cell_deployed'])}% of guard cells, particularly in the three shallow libraries (Supplemental Table S11).")
    p(f"Reducing root counts to 10% of their original depth increased false rejection by {fmt_pp_raw(thin['all','p010']['drift_pp'],signed=False)} pp for LightGBM max-logit, or {fmt_pp_raw(thin['retained','p010']['drift_pp'],signed=False)} pp among cells retaining at least 200 detected genes. At the two shallow TMMp depth targets, the model rejected {fmt_pct(thin['all','TMMp']['rejection'])}% and {fmt_pct(next(r['rejection'] for r in ctx['v2_p442'] if r['model']=='lightgbm' and r['score']=='max_logit' and r['scope']=='all'))}% of roots, far below the {fmt_pct(thin['all','TMMp']['leaf_rejection'])}% observed for the {meso-int(deep['cells_n'])} TMMp mesophyll cells (Supplemental Table S12).")
    p(f"CellBlaster and scPlantDB share an upstream source and agreed on all {labels[1][1]} shared cells. Agreement with scPlantDB was {labels[2][2]} for the {labels[2][1]} cells shared with Shahan and {labels[3][2]} for FACS projections. Training and testing on projected labels yielded Macro-F1 values of {labels[4][4]} for ResidualMLP and {labels[4][5]} for LightGBM. Under these labels, the matched advantage of LightGBM max-logit over ResidualMLP MSP narrowed from {labels[0][10]} to {labels[4][10]} pp, while locked coverage MAD rose from {labels[0][11]} to {labels[4][11]} pp (Supplemental Table S13).")
    hits = read_csv("results/v2/ablation_hvg_hits_33splits.csv", 33)
    p(f"Across training sets, {span([int(r['protoplasting_D']) for r in hits],0)} HVGs were induced by protoplasting and none were organellar. Removing the protoplasting panel yielded higher mean F1 than any of ten matched random deletions for each classifier, although only LightGBM improved over its full model. The three-seed neural estimate changed by {d['mlp_3s_delta']} pp (Supplemental Figure S10 and Supplemental Table S14). After numerical convergence of integrated gradients from a zero reference, {sum(int(r['v2_zero256_sig']) for r in ctx['v2_enrichment'])} of {len(ctx['v2_enrichment'])} marker enrichment tests met the false discovery threshold (Supplemental Tables S15 and S16).")

    sub("Exploratory comparisons account for reference size at matched coverage")
    for i, paragraph in enumerate(ex["results"]):
        if i == 4:
            sub("Influence of individual studies on the primary estimates")
        if i == 5:
            sub("Study overlap in pretrained plant models")
        p(paragraph)

    section("Discussion")
    p("A transferred label determines which tissue a cell represents, while the confidence cutoff determines whether the cell enters the analysis at all. In Ryu and Denyer, disagreements between columella and lateral root cap ran in opposite directions even when the reference included both tissues. Combining the labels recovered much of the loss in cross-study agreement. When one label was missing, many cells still passed the cutoff under the neighboring label. Detection of the five loci associated with root cap layers and maturation cannot distinguish columella from lateral root cap in these data (Supplemental Table S20).")
    p("The endodermis illustrates how selection alone can alter apparent tissue abundance. A cutoff that preferentially retains endodermal cells enriches them in the accepted sample, whereas the same procedure can deplete them in another study. Because these effects can cancel across studies, the nine-study comparison assessed the absolute gap within each rotation.")

    sub("Balancing rejection of unfamiliar cells against endodermal retention")
    p(f"Changing classifiers accounted for most of the rejection gain, but the score affected which cells passed the cutoff. Max-logit uses the largest raw output, whereas MSP measures support for the leading label relative to the alternatives. For the same LightGBM predictions, switching from MSP to max-logit raised rejection by {float(amend['difference_pp']):.2f} percentage points at matched coverage but widened the absolute endodermal gap by {primary['gap']-secondary['gap']:.2f} points (Tables 1 and 2).")
    p(f"The four combinations that met the numerical criteria post hoc had similar changes in the endodermal gap. ResidualMLP with Mahalanobis distance rejected more cells from missing tissues than LightGBM MSP ({s9('mlp11:mahal_mlp')}% versus {s9('lightgbm:msp_b')}% at matched coverage). These descriptive results do not establish which combination will best preserve tissue representation in an independent study.")
    p(f"Cells from missing tissues often still received labels. For example, locked LightGBM MSP cutoffs admitted {omitted}% of these cells. A high probability can indicate a clear preference among the available labels even when none fits the cell.")

    sub("Scope of the evidence")
    p(f"Across the four diagnostic studies, expanding the reference from three studies to eight increased mean LightGBM Macro-F1 from {tree[2]} to {statistics.mean(f1):.3f} (range {span(f1)}, Supplemental Table S9). Each closed-set training fold also gained {extra:,} cells, so the effects of reference size and study diversity cannot be separated. In the five additional studies, rejection gains were more consistent than changes in the endodermal gap. The study-based intervals for the gap change and cutoff deviation both spanned their respective limits (Table 1).")
    p("Under our training setup, LightGBM and logistic regression were deterministic for fixed inputs, whereas the nine-study evaluation used one ResidualMLP initialization. Across three seeds, the standard deviation of four-study Macro-F1 was " + d['gpu_3seed_sd_pp'] + " pp. All nine-study fits ran on one workstation. The bootstrap intervals capture variation in query cells for these fits and cutoffs. They exclude variation across training runs or new laboratories.")
    p("The benchmark covers six broad tissues in droplet-based Arabidopsis thaliana root studies. Leaf samples differ in both organ and depth, and the results may differ for nuclei, other organs or other species. The reference labels lack independent anatomical validation. Because FACS projections and the classifiers use the same single-cell profiles, agreement measures reproducibility of the projected labels.")


    sub("Practical checks for comparisons across root studies")
    p("Before comparing tissue abundance or gene expression, check that the reference includes each tissue of interest. Set cutoffs on entire studies held out from training, then report how many cells each tissue retains alongside the overall rate, using independent labels where possible. For ambiguous root cap assignments, examine marker panels or imaging evidence. If the distinction remains uncertain, reporting the root cap as a combined group can preserve a comparison that would otherwise depend on where each study drew the boundary.")

    section("Author contributions")
    p("Mu Liang designed the study, developed the software, conducted and verified the analyses, interpreted the results and wrote the manuscript.")
    section("Computational reproducibility")
    p(PIPELINE)
    section("Funding")
    p("This research received no external funding.")
    section("Conflicts of interest")
    p("The author declares no conflicts of interest.")
    section("Data availability")
    p("Supplemental Table S9 lists Sequence Read Archive accessions for the nine root studies. In the same order, the source records are GSE123013, GSE123818, PRJNA517021, GSE141730, GSE121619, GSE122687, GSE152766, GSE158761 and GSE212230. Leaf data are available under GSE167135 (SRP307169) and sorted reference profiles under PRJNA323955 and GSE7631. Harmonized matrices are available from scPlantDB @He2024 and CellBlaster metadata from Zenodo @Du2026. The accompanying archive contains aggregate results and excludes raw matrices and individual cell annotations.")
    section("Code availability")
    p("Analysis code and rootcell-annotate are available under the MIT License at https://github.com/Mu0531/RootCellAI/tree/v2.2.0. Model weights, count matrices and cell-level annotations are not redistributed. The utility rebuilds its model from public scPlantDB files.")
    section("References")
    for key, reference in REFERENCES:
        blocks.append(("reference", (key, reference.replace("--", "–"))))
    def rejection_for(held):
        accepted = {r["study"]: float(r["accepted"]) / int(r["n"]) for r in routes
                    if r["held"] == held and r["score"] == "msp_b" and r["model"] == "lightgbm"
                    and r["mode"] == "deployed"}
        require(set(accepted) == set(STUDIES), "Missing diagnostic study")
        return fmt_pct(1 - statistics.mean(accepted.values()))

    legends = [
        ("Cross-study assignments of cells from six root tissues.",
         "A–D, LightGBM predictions for Ryu, Denyer, Zhang and Wendrich, respectively, with each study held out in turn. Each row shows the percentage of cells with a given reference label assigned to each predicted class. Percentages are rounded independently. Col, Cor, End, Epi, LRC and Ste denote columella, cortex, endodermis, epidermis, lateral root cap and stele, respectively.",
         f"In Ryu, {confusion('lgbm',0,'Columella','LRC')}% of cells labeled as columella were assigned to lateral root cap. In Denyer, {confusion('lgbm',1,'LRC','Columella')}% of cells labeled as lateral root cap were assigned to columella."),
        ("Endodermal cell retention relative to overall acceptance.",
         "A, Open circles show acceptance across all six tissues and diamonds show endodermal acceptance. ResidualMLP used an MSP cutoff set on held-out training studies. The dotted line marks the 90% target. B, Endodermal minus overall acceptance in percentage points. Positive values indicate enrichment of endodermal cells among retained cells.",
         f"Endodermal acceptance exceeded overall acceptance in Ryu ({g_ryu} pp) and Denyer ({g_den} pp) and fell below it in Zhang ({g_zhang} pp) and Wendrich ({g_wend} pp)."),
        ("Where cells are assigned when their tissue is missing from the reference.",
         "Each row includes all cells from one omitted tissue. Green tiles show the percentage assigned to each remaining tissue and orange tiles the percentage rejected by LightGBM with a locked MSP cutoff. Values give equal weight to the four diagnostic studies. A dash marks the unavailable label. Tissue abbreviations follow Figure 1.",
         f"With lateral root cap absent, {lrc_col}% of its cells received the columella label and {rejection_for('LRC')}% were rejected. With stele absent, {rejection_for('Stele')}% of its cells were rejected."),
        ("Rejection gains in five additional studies and classification across all nine studies.",
         "A, Bars show the gain in rejection with LightGBM max-logit over ResidualMLP MSP at 90% known-cell acceptance. Circles mark omitted tissues and the dashed line marks the required mean gain. B, The orange and blue segments show the contributions of classifier and score, respectively, when changed in either order. C, Six-class Macro-F1 for each held-out study. Open diamonds show Macro-F1 for the four tissues present in Jean-Baptiste.",
         f"All five study means favored LightGBM max-logit, with a gain of {gain.lstrip('+')} percentage points on average. Changing the classifier contributed more than changing the score in either order. Restricting scoring to the four observed tissues raised Macro-F1 in Jean-Baptiste."),
        ("Cell selection and tissue composition in the four diagnostic studies.",
         "A, Cell records retained after deduplication, library selection and quality control (QC). WT indicates wild type. B, Tissue proportions and endodermal cell counts. C, Numbers of training and test cells in each outer fold. The suffix k denotes thousands.",
         f"Of {original+outside:,} retained cells, {original:,} had one of six tissue labels and {outside:,} were assessed separately."),
        ("Detection of suberin-associated markers in endodermal cells.",
         "Bars count cells expressing at least two of six markers. Parentheses give counts below this threshold. The dashed line marks the minimum of 50 cells for a subgroup analysis.",
         "Only Zhang had enough endodermal cells expressing at least two markers for the planned subgroup analysis."),
        ("Root cap assignments and endodermal predictions.",
         "A, ResidualMLP assignments as percentages of each reference tissue, rounded independently. Abbreviations follow Figure 1. B, Endodermal average precision on random splits (circles) and LODO splits (squares). C, Study means for F1, precision and recall. Cent. and ens. denote the centroid classifier and ensemble.",
         "ResidualMLP also showed opposing root cap disagreements in Ryu and Denyer. Endodermal precision exceeded recall for each classifier."),
        ("Classification within and across the four diagnostic studies.",
         "A, Macro-F1 on random splits (open circles) and held-out studies (squares). B, Mean paired losses (bars) and individual study losses (symbols). C, Mean F1 by tissue, with abbreviations as in Figure 1.",
         "Macro-F1 fell in every paired comparison when a study was held out. Columella and lateral root cap had the lowest mean F1 for each classifier."),
        ("Calibration of predicted probabilities across studies.",
         "A, Observed accuracy by mean ResidualMLP confidence. Open symbols mark bins with fewer than 20 cells. Insets show temperatures and expected calibration errors for the two scaling schemes. B, Bars show means and points show individual studies for three measures of calibration.",
         "Confidence and accuracy were more closely aligned after calibration on held-out studies, although the size of the change varied by study."),
        ("How calibration changes which cells receive labels.",
         "Stacked bars show cells newly accepted by ResidualMLP after replacing in-domain calibration with calibration on held-out studies. Adjacent bars and points show changes in membership when both schemes accept 90% of cells.",
         "More cells changed acceptance status when coverage could vary than when both schemes retained the same fraction of cells."),
        ("Transfer of a cutoff targeting 90% acceptance.",
         f"A, ResidualMLP risk and coverage under three calibration schemes. The dotted line marks the target. B, Absolute coverage deviation and signed endodermal gap. The mean gap changed from {within[12]} pp with in-domain calibration to {held[12]} pp with held-out studies ({mlp[8]} pp). C, Endodermal acceptance and recall after calibration on held-out studies. Dashes mark the lowest possible endodermal acceptance at the observed coverage. Pink bars and triangles indicate acceptance outside the six classes.",
         "Cutoffs set on held-out studies brought mean acceptance closer to the target. Endodermal acceptance remained above average in Ryu and Denyer and below average in Zhang and Wendrich."),
        ("Rejection across 24 combinations of test study and omitted tissue.",
         "A, Rejection gain over the same classifier with MSP. Circles represent studies. B, Rejection at matched coverage and with locked cutoffs. Mahal. denotes Mahalanobis distance. C, Distance alone or with MSP in neural or principal component space. The dashed line marks matched neural MSP. D, Rejection by tissue, with averages for the four non-cap and two root cap tissues. Abbreviations follow Figure 1.",
         "Both combined neural rules fell short of the ten-point target. LightGBM max-logit rejected fewer cells from omitted root cap tissues than from other omitted tissues."),
        ("Effects of count structure, sequencing depth and label source.",
         "A, Rejection with locked cutoffs (bars) and at matched coverage (circles). Swaps preserve cell and gene totals. B, Locked rejection by leaf library, with median UMI counts in parentheses. C, Relative thinning and absolute depth targets for roots. The star marks TMMp mesophyll cells. QC indicates at least 200 detected genes. D, Label agreement and matched gains after training on FACS projections. The dashed line marks the diagnostic target.",
         "Reducing root counts increased false rejection. Gene counts alone distinguished many shallow leaf profiles, and sorted reference projections agreed least often with the atlas labels."),
        ("Attribution stability and sensitivity to gene removal.",
         "A, Median and 95th percentile (P95) integration residuals. GL denotes Gauss–Legendre quadrature, f32 single precision and f64 double precision. B, Spearman rank correlation (ρ) and overlap of the top 50 genes for four summaries of attribution. The Jaccard index divides the number shared by the size of the union. C, Training HVGs removed and ranges across splits. D, F1 changes relative to the full model. Circles and lines show means and ranges for matched deletions. The star marks the three-seed mean.",
         "Transformed quadrature reduced integration residuals. The protoplasting panel removed more highly variable genes than either of the other two panels."),
    ]
    section("Figure legends and Alt text")
    for i in range(4):
        blocks.append(("legend", i))
    section("Figures")
    for i in range(4):
        blocks.append(("figure", i))
    section("Tables")
    for i in range(1, 5):
        blocks.append(("table", str(i)))
    section("Supplementary Material")
    sub("Supplemental Methods")
    sub("Library selection and overlap")
    p("Of the 14 root entries, five were ineligible. SRP330542 comprised brassinosteroid receptor mutants and rescue lines, SRP273996 and SRP285040 profiled nuclei or chromatin, and SRP148288 and SRP332285 used induced or sorted material. Within the diagnostic studies, we excluded rhd6, gl2 and shr-3 mutant libraries.")
    p("The five additional studies contributed two Jean-Baptiste controls, ten Shulse Drop-seq libraries (A to C with 1% sucrose and D to J without added sucrose), 13 Shahan libraries, two unbent Gala controls and four untreated Nolan controls. To prevent overlap, we excluded three Shahan libraries that reused runs from Ryu or Denyer and one Nolan library that reused a Shahan run.")
    p("Checks of accessions and count profiles covered 36 study pairs and 780 pairs of eligible libraries (40 libraries, 279 cross-cohort pairs). Including three excluded mutant libraries increased the total to 903 pairs (372 cross-cohort pairs). We found no shared identifiers or duplicate profiles across studies and retained the authors’ filtering indicators for subgroup analyses.")

    sub("Timing of the analysis plans")
    p("DigiCert issued an RFC 3161 timestamp for Amendment 1 at fold 113 of 277, during training and before unblinding. The exploratory plan, evaluator and positive control received a separate timestamp after unblinding but before calculation of the exploratory metrics. The root cap marker analysis and the screening of secondary scores against the four criteria were post hoc.")

    sub("Root cap layers and maturation")
    p("Shahan et al. (2022) grouped the two outermost root cap layers as distal and the layers nearer the quiescent center as proximal. Their spatial analysis associated AT3G61930 with distal columella and AT1G33280 with distal LRC, and associated AT2G04025 and AT1G78520 with proximal columella and AT1G79580 with proximal LRC. Their subsequent annotation used AT3G61930 for both columella regions. Their Figure 1B identifies AT1G33280 and AT1G79580 as root cap markers.")
    p("For each locus, we counted cells with at least one raw UMI within each combination of study, reference label and LightGBM assignment (Supplemental Table S20). Archived predictions reproduced the diagnostic confusion matrices. All five loci were detected in both reference groups. The atlas shares libraries with the diagnostic studies, and transcript detection varies with depth and developmental stage. These counts cannot resolve columella versus LRC identity.")
    p(f"Among Ryu cells labeled as columella, AT3G61930 was detected in {detected(STUDIES[0],'Columella','LRC','AT3G61930')}% of cells assigned to LRC and {detected(STUDIES[0],'Columella','Columella','AT3G61930')}% of those assigned to columella. Among Denyer cells labeled as LRC, AT1G33280 was detected in {detected(STUDIES[1],'LRC','Columella','AT1G33280')}% of cells assigned to columella and {detected(STUDIES[1],'LRC','LRC','AT1G33280')}% of those assigned to LRC.")

    sub("Calibration and rejection scores")
    p("Negative log-likelihood (NLL) averages the negative log probability of the reference class. The Brier score sums squared probability errors across classes. Expected calibration error (ECE) averages the absolute difference between confidence and accuracy across 15 bins weighted by cell count. The area under the risk–coverage curve (AURC) summarizes selective risk across acceptance levels.")
    p("Energy is the negative logarithm of the sum of exponentiated logits. Additional scores included Shannon entropy, distance to a class center adjusted for covariance, the number of detected genes and the fraction of molecules assigned to HVGs. For each proposed label, we compared its probability with the calibration probabilities for that class, either pooling cells or averaging study-specific p-values. Conformal sets retained labels with p-values above 0.10. We evaluated empty sets separately from the ranking by one minus the largest conformal p-value.")
    p("Nearest-neighbor distance (kNN) used the 50th closest training cell in either the 128-dimensional neural representation or 50 principal components (PCA), with and without scaling vectors to unit length (L2 normalization). For the 5+5 rule, distance and then MSP each excluded 5% of the original calibration weight. The 8+2 rule assigned 8% to distance and 2% to MSP. Comparisons with MSP alone used the same folds and a diagnostic target of 10 pp greater rejection.")
    p(f"Using held-out studies to set cutoffs reduced coverage MAD from {mlp[5]} to {mlp[6]} pp for ResidualMLP and from {tree[5]} to {tree[6]} pp for LightGBM (Supplemental Figure S7). Without temperature scaling, held-out-study cutoffs gave deviations of {base[1][7]}, {tree[7]}, {mlp[7]} and {base[4][7]} pp for LogReg, LightGBM, ResidualMLP and the ensemble, respectively.")
    p(f"For ResidualMLP, NLL was {raw[4]} without scaling, {within[4]} with in-domain scaling and {held[4]} with scaling on held-out studies. The latter reduced ECE from {raw[6]} to {held[6]} (Supplemental Figure S5 and Supplemental Table S4), although the signed endodermal gap ranged from {fmt_pp(min(mlp_gaps),True)} to {fmt_pp(max(mlp_gaps),True)} pp. Even at equal coverage, the calibration schemes retained different cells (Supplemental Figure S6).")
    p(f"At matched coverage, neural Mahalanobis distance rejected {rejection('mlp11','mahal_mlp')}% of unknown cells and widened the absolute endodermal gap by {fmt_pp(score_gap('mahal_mlp')-score_gap('msp_b'))} pp relative to neural MSP. With locked cutoffs it rejected {rejection('mlp11','mahal_mlp','root_deployed')}%. LightGBM rejected {rejection('lightgbm','msp_b')}% with MSP and {fmt_pct(maxlog['root_matched'])}% with max-logit at matched coverage, compared with {rejection('lightgbm','msp_b','root_deployed')}% and {fmt_pct(maxlog['root_deployed'])}%, respectively, under locked cutoffs. Matched max-logit rejection averaged {cap_group('separate_four')}% outside the root cap and {cap_group('near_pair')}% within it.")

    sub("Training and numerical checks")
    p("LogReg used an L2 penalty with inverse strength 1 and a limited-memory Broyden–Fletcher–Goldfarb–Shanno optimizer for up to 1,000 iterations. LightGBM ran for 200 rounds at a learning rate of 0.05, with 31 leaves, at least 20 samples per leaf, 80% feature sampling and no row sampling. ResidualMLP used widths of 256 and 128, layer normalization, sigmoid linear units, dropout of 0.2 and a bias-free linear skip connection. Training used AdamW for 30 epochs with batches of 512, a learning rate of 0.001 and weight decay of 0.0001. No classifier used class weights.")
    accepted = read_csv("results/v2/cpu_sixclass_acceptance.csv", 4)
    ties = read_csv("results/v2/hvg_welford_boundary_100splits.csv", 100)
    p(f"Diagnostic classification and calibration used the original network fits on a graphics processor, whereas tissue exclusions, controls and integrated gradients used separate fits on a central processor. The latter network achieved mean Macro-F1 of {statistics.mean(float(r['mlp11']) for r in accepted):.4f} in four studies. Two ways of accumulating variance selected identical features in {sum(r['shared']==r['selected'] for r in ties)} of {len(ties)} splits. The remaining splits shared at least {min(int(r['shared']) for r in ties):,} of {loci:,} genes. The nine-study analysis included 216 inner, 52 outer and nine closed-set splits, each with three classifiers.")
    p("The combined rejection rule used a distance limit estimated from the study-weighted calibration distribution. Among cells within this limit, the probability cutoff retained the whole tie group nearest the target. For matched coverage, each cell received the larger of two scores, the excess distance divided by the distance limit and the probability shortfall divided by one minus the probability limit. Denominators had a lower bound of one trillionth. At deployment, cells had to satisfy both limits.")
    p(f"With unit-length normalization of the 128-dimensional representation, distance increased matched rejection over calibrated neural MSP by {gate('mlp11',5).lstrip('+')} pp under the 5+5 rule and {gate('mlp11',8).lstrip('+')} pp under the 8+2 rule. Conformal methods returned empty sets for {fmt_pct(min(sets))}% to {fmt_pct(max(sets))}% of withheld cells.")

    sub("Label projections and integrated gradients")
    p("After excluding WOX5 and SCR, the sorted reference comprised 39 libraries from 13 lines in PRJNA323955. Nine control arrays from GSE7631 served only to screen lateral root cap markers. Label projection used Pearson correlation across 1,120 genes. Refitting under projected labels required 200 fits. Gene panel controls comprised 756 single-panel fits, 120 matched random fits and 16 additional neural fits.")
    p(f"Integrated gradients sum contributions along the path from a reference profile to a cell. We measured the absolute discrepancy between this sum and the change in logit, divided by the larger of one and the absolute logit change. The initial 1% of the path accounted for a median of {fmt_pct(early['zero_share'])}% of variation from a zero reference but only {fmt_pct(early['real_share'],2)}% from real profiles. For {endo:,} endodermal cells, the 64-step midpoint rule gave a 95th percentile (P95) residual of {float(zero['uniform64_f32']['protocol_p95']):.4f}. Raising the integration coordinate to the fourth power and weighting by its derivative concentrated nodes near zero. With 256 nodes and double precision, every cell met the 5% threshold (Supplemental Table S15).")
    p(f"Using 50 stratified training cells per fold as references yielded {paths:,} paths across both networks. Comparing real and zero references across the union of training features with equal study weights gave Spearman correlations of {float(rank['spearman']):.3f} for absolute and {float(ranks['positive']['spearman']):.3f} for signed mean contributions. The absolute rankings shared {rank['overlap']} of the top 50 genes. Attribution measures contributions to predictions and does not establish gene function.")

    sub("Software for the exploratory comparisons")
    p(ex["details"])
    sub("Supplemental Figures")
    for i in range(4, len(legends)):
        blocks.append(("figure", i))
    sub("Supplemental Tables")
    for key in SUPPLEMENT_TABLE_KEYS:
        blocks.append(("table", key))
    return blocks, legends



def sort_key(pair):
    author = pair[1].split(",")[0]
    return (unicodedata.normalize("NFKD", author).encode("ascii", "ignore").decode().lower(),
            re.search(r"\d{4}", pair[0])[0])


def citation(pair):
    key, ref = pair
    name = ref.split(",")[0]
    second = {"Serra2022": "Geldner", "Khatri2022": "Bonn", "Rabanser2025": "Papernot",
              "Hendrycks2017": "Gimpel", "Benjamini1995": "Hochberg"}
    name += " and " + second[key] if key in second else "" if key == "Du2026" else " et al."
    return name + ", " + re.search(r"\d{4}", key)[0]


REFERENCES.sort(key=sort_key)
CITATIONS = {k: citation((k, r)) for k, r in REFERENCES}


def format_reference(ref):
    authors, year, article = re.split(r" \((\d{4})\)\. ", ref, maxsplit=1)
    authors = re.sub(r", ((?:[A-Z]\.(?:[ -](?=[A-Z]\.))?)+)", lambda m: " " + m[1].replace(".", "").replace(" ", ""), authors)
    authors = authors.replace("& ", "").replace("et al.", "et al")
    article = re.sub(r", (\d+(?:\(\d+\))?), ([\w.]+(?:–[\w.]+)?)\.", r". \1:\2.", article)
    article = article.replace("DOI: ", "doi:").replace("URL: ", "").replace("scConform; ", "scConform, ")
    return f"{authors}. {year}. {article}"


CITE_PATTERN = r"(?<!\w)@[a-zA-Z0-9]+(?: @[a-zA-Z0-9]+)*"


def cited(text, latex=False):
    def group(match):
        keys = [arg[1:] for arg in match[0].split()]
        return "(" + "; ".join((r"\hyperlink{ref" + k + "}{" + CITATIONS[k] + "}") if latex
                                else CITATIONS[k] for k in keys) + ")"
    return re.sub(CITE_PATTERN, group, text)


def plain(text):
    return cited(text)


def styled(text):
    text = tex_escape(text)
    text = text.replace("⁴", "$^4$").replace("<", "$<$").replace(">", "$>$")
    text = text.replace("Arabidopsis thaliana", r"\textit{Arabidopsis thaliana}")
    text = cited(text, True)
    return text


def notes(tables, d):
    matched_rates = {row[0]: row[1] for row in tables["2"].rows}
    gap = fmt_pp_raw(d["k9"]["dec"]["secondary_study_equal_gap_pp"], 3)
    return {
        "1": f"Changes in percentage points compare LightGBM max-logit with ResidualMLP MSP. Amendment 1 compares max-logit with MSP within LightGBM. Rejection and risk use 28 rotations at 90% known-cell acceptance. The absolute gap uses the 23 rotations retaining endodermis. Its primary estimate weights omitted tissues equally, whereas the interval refers to the separate study-weighted estimate ({gap} pp). Coverage MAD is the mean absolute deviation from 90% with cutoffs set in eight inner folds. Parentheses give the number of studies with a positive gain.",
        "2": f"Exploratory comparison planned after unblinding in the five additional studies. Subsampled LightGBM max-logit and Seurat used identical reference cells (up to 2,000 per study and tissue), rejecting {matched_rates['Subsampled LightGBM max-logit']}% and {matched_rates['Seurat']}% of unknown cells, respectively. Other methods used the full reference. Rejected and Risk give the percentage of unknown cells left unassigned and the error rate among accepted known cells, respectively. Both use 28 rotations. Gap is the tissue-weighted absolute difference between endodermal acceptance and 90% in the 23 eligible rotations. AUROC summarizes ranking across thresholds. The secondary SingleR score is negative delta.next.",
        "3": "Exploratory comparison planned after unblinding. These operating points cannot rank methods because known-cell acceptance and calibration differ. Table 2 compares scores at matched coverage. The 0.5 Seurat threshold is customary. Users supply this cutoff separately from the software defaults. Both SingleR scores share the same pruning decision. External tools had no inner calibration folds and the subsampled LightGBM control had no locked cutoff.",
        "4": "Exploratory estimates in percentage points. Paired resampling of query cells holds the studies, fitted models and locked cutoffs fixed. Ranges span the five study estimates. The last four contrasts partition the gain in rejection by changing the classifier and then the score, or by reversing the order. Each pair sums to the same gain before rounding.",
        "S2": "R and L denote random and leave-one-study-out splits. Drop is random minus LODO Macro-F1. Balanced accuracy (BA) averages recall and the Matthews correlation coefficient (MCC) accounts for class frequencies. Endodermal average precision (AP) weights precision by successive increases in recall. NA denotes unavailable probabilities. Pooled estimates weight cells equally and means weight studies equally. Seeds identify separate fits.",
        "S4": "T denotes temperature and τ the MSP cutoff. NLL, Brier score and ECE quantify probability error. AURC summarizes risk across coverage levels. Cover, Risk, Endo and Recall are proportions for overall acceptance, selective risk, endodermal acceptance and endodermal recall, respectively. MAD and the signed gap are in percentage points.",
        "S5": "Match gives rejection at 90% known-cell acceptance. Cover and Locked give acceptance of known cells and rejection of unknown cells under fixed cutoffs. Rates are percentages and gains are percentage points relative to the same classifier with calibrated MSP. PCA50 uses 50 components. L2 denotes unit length. The two budgets refer to distance and probability, respectively.",
        "S11": "UMI and gene counts are medians. Each pair gives percent rejection at matched coverage and with a fixed cutoff, respectively. Genes only uses the number of detected genes. Tree denotes LightGBM and logit denotes max-logit. Reporter suffixes distinguish replicates.",
        "S15": "The integration rule specifies the reference, nodes and precision. For transformed integration, the path coordinate α equals t raised to the fourth power as t runs from zero to one. GL denotes Gauss–Legendre quadrature. P95 gives the 95th percentile of relative residuals with the denominator bounded below by one. Raw P95 removes this bound. The final column counts cells or paths with residuals of at least 5%.",
        "S16": "M/N gives the number of markers among the training features. Entries show hits among 50 genes, the adjusted p-value q and whether q meets the 5% false discovery threshold. Only neural attributions vary with the reference and integration rule. Uniform uses 64 steps, zero uses 256 nodes and real uses 50 training references.",
        "S8": "Gain, risk and gap compare LightGBM max-logit with ResidualMLP MSP in percentage points. Amendment compares max-logit with MSP within LightGBM. The primary gap gives equal weight to omitted tissues. A dash indicates an unreported contrast.",
        "S7": "AUROC summarizes ranking. Match, Risk and Gap give rejection, selective risk and the study-weighted absolute endodermal gap at 90% known-cell acceptance in the five additional studies. Cover, MAD and Locked describe coverage, mean absolute deviation and rejection with fixed cutoffs. Original gives matched rejection in the four diagnostic studies. Rates are percentages. Gap and MAD are in percentage points. The post hoc comparison with ResidualMLP MSP weights omitted tissues equally for the gap, so subtracting the displayed study-weighted gaps gives a different contrast.",
        "S9": "Each model used the other eight studies for training. The three Macro-F1 scores include all six tissues. For Jean-Baptiste, the last column also gives Macro-F1 for the four tissues present, in the same model order. The diagnostic mean in the Discussion uses unrounded estimates.",
        "S14": "Changes from the full model are in percentage points. Net corrects for the effect of a matched random deletion. Random gives the mean change for ten deletions matched to the protoplasting panel by HVG count. Difference compares that panel with the random mean. Both counts studies in which removing the panel outperformed both controls.",
        "S1": "The column labeled Rows gives the number of original records. Closed and Outside distinguish cells with and without the six shared labels. Training excludes the test study. Panel counts separate endodermal cells above and below the threshold of two suberin-associated markers.",
        "S3": "AP denotes endodermal average precision. Within, Held out and Unscaled give mean absolute coverage deviations in percentage points. Changes in gap and risk compare held-out-study calibration with in-domain calibration.",
        "S6": "Match gives rejection at matched coverage. Own and MLP give gains over the same classifier with MSP and over ResidualMLP MSP, respectively. Cover, MAD and Locked give coverage, mean absolute deviation and rejection with fixed cutoffs. Rates are percentages. Gains and MAD are in percentage points.",
        "S10": "Each pair gives percent rejection at matched coverage and with locked cutoffs, respectively. Root denotes cells from omitted root tissues. Gene and Cell denote shuffling within genes and within cells.",
        "S12": "Failed gives the percentage of cells with fewer than 200 detected genes after thinning. Retained compares the same cells before and after thinning. Parentheses show changes in percentage points. Tree denotes LightGBM max-logit and MLP denotes ResidualMLP MSP.",
        "S13": "Agreement is relative to scPlantDB. MLP and Tree give Macro-F1. Shahan includes three reused libraries and CellBlaster shares the upstream labels. Sorted denotes FACS projections, evaluated with fixed predictions or after refitting. A, B and C denote the neural 5+5 rule, the neural 8+2 rule and LightGBM max-logit. Gains over ResidualMLP MSP and coverage MAD are in percentage points. MSP MAD refers to ResidualMLP. Dashes mark subsets without paired contrasts.",
        "S17": "Exploratory study means for the five additional studies and all nine studies. All-class means use six classes. Present-class means include only tissues represented in each query. Jean-Baptiste lacks both root cap labels.",
        "S18": "Exploratory paired differences and coverage MAD in percentage points. The steps correspond to the two orders of changing classifier and score in Table 4.",
        "S19": "Exploratory estimates in percentage points. Each column omits one test study without refitting. Omitted tissues retain equal weight in the gap calculation.",
        "S20": "Counts give cells with at least one raw UMI per locus. The Cells column gives the denominator. Col denotes columella and LRC lateral root cap. The five loci reflect root cap layer or maturation patterns described by Shahan et al. (2022). Each was detected under both labels, so these counts cannot distinguish columella from LRC. Only nonempty combinations of the two reference and predicted labels are shown. A cell can express multiple loci.",
    }


# Relative column widths, in the order of the editable source tables.
WIDTHS = {
    "1": [28, 22, 17, 18, 15], "2": [36, 16, 14, 14, 14], "3": [27, 34, 18, 18], "4": [28, 16, 25, 26],
    "S2": [12, 23, 6, 6, 7, 6, 6, 7, 7, 6, 6], "S4": [18, 12, 5, 5, 5, 6, 6, 7, 6, 6, 6, 6, 6, 6],
    "S5": [17, 17, 14, 10, 8, 8, 8, 8, 8], "S11": [12, 17, 7, 7, 7, 12, 12, 12, 12],
    "S15": [16, 32, 10, 11, 11, 11, 8], "S16": [12, 13, 8, 15, 26, 26],
    "S8": [32, 11, 14, 13, 13, 12], "S7": [34, 10, 7, 7, 7, 8, 7, 7, 10],
    "S9": [31, 10, 8, 12, 9, 30], "S14": [14, 8, 15, 15, 12, 10, 15, 7],
    "S1": [13, 18, 10, 10, 10, 14, 10, 12], "S3": [24, 9, 8, 8, 7, 8, 9, 10, 9, 9],
    "S6": [24, 13, 9, 8, 7, 7, 7, 7, 8, 12], "S10": [24, 12, 12, 12, 12, 12, 12],
    "S12": [19, 8, 14, 22, 14, 22], "S13": [13, 8, 8, 6, 6, 6, 7, 7, 7, 7, 7, 7, 9],
    "S17": [30, 14, 17, 14, 17], "S18": [19, 20, 14, 14, 14, 14], "S19": [19, 20, 14, 14, 14, 14],
    "S20": [12, 13, 8, 8, 15, 15, 15, 15, 15],
}

def table_tex(key, t, title, note):
    weights = WIDTHS[key]
    main = not key.startswith("S")
    font = 9.6 if main else (8.3 if key in ("S2", "S4", "S16", "S6", "S13") else 8.6)
    pad = 3.5 if main else (2.35 if key in ("S16", "S7", "S6", "S13") else 1.85)
    available = 7.08*72.27 - 2*pad*(len(weights)-1) - 0.7
    left = {0}
    if key in ("3", "S2", "S4", "S5", "S11", "S15", "S16", "S1", "S6"):
        left.add(1)
    if key in ("1", "S9", "S6"):
        left.add(len(weights)-1)
    if key == "S16":
        left.update({2,3,4,5})
    spec = "".join((r">{\raggedright\arraybackslash}" if j in left else r">{\raggedleft\arraybackslash}") +
                   "p{" + f"{w*available/sum(weights):.2f}pt" + "}" for j, w in enumerate(weights))
    def line(cells, bold=False):
        parts = []
        for cell in cells:
            val = styled(cell)
            val = val.replace("TMMp\\_rep", "TMMp-")
            if key in ("S9", "S6") and len(parts) == len(weights)-1:
                val = r"\hspace*{2pt}" + val
            parts.append(r"\textbf{" + val + "}" if bold else val)
        return " & ".join(parts) + r" \\"
    out = [r"\par\noindent\begin{minipage}{\linewidth}\raggedright",
           r"{\color{ink}\bfseries " + styled(title) + r"\par}\vspace{3pt}",
           rf"\fontsize{{{font}}}{{{font*1.19:.1f}}}\selectfont\setlength{{\tabcolsep}}{{{pad}pt}}",
           r"\renewcommand{\arraystretch}{" + ("1.38" if main else "1.08") + "}",
           r"\begin{tabular}{@{}"+spec+r"@{}}\toprule", line(t.headers, True), r"\midrule"]
    for i, row in enumerate(t.rows):
        if (key == "S16" and i and i % 3 == 0) or (key == "S15" and i == 8) or (key == "S5" and i == 12) or (key=="S2" and i and i%7==0) or (key=="S4" and i and i%3==0) or (key=="S7" and i in (6,12)) or (key=="S6" and i in (3,6,8,10,13)) or (key=="4" and i==4) or (key=="3" and i==3) or (key=="1" and i in (4,5)):
            out.append(r"\midrule")
        out.append(line(row))
    out += [r"\bottomrule\end{tabular}\par\vspace{3pt}", (r"\fontsize{9.2}{11.3}\selectfont " if main else r"\fontsize{8.5}{10.3}\selectfont ")+styled(note),
            r"\par\end{minipage}\par\vspace{12pt}"]
    return "\n".join(out)


def figure_name(i):
    return "Figure " + str(i+1) if i < 4 else "Supplemental Figure S" + str(i-3)


def plate(legends, i):
    title, caption, _ = legends[i]
    width = [6.47, 6.95, 6.97, 6.59, 6.80, 5.35, 6.50, 7.03, 6.32, 5.50, 6.81, 7.02, 6.72, 6.76][i]
    return "\n".join([r"\begin{minipage}[t]{7.08in}\vspace{0pt}\centering",
                      rf"\includegraphics[width={width}in]{{../figures/{FIG_STEMS[i]}.pdf}}\par",
                      r"\vspace{7pt}\raggedright\small\textbf{" + figure_name(i) + ". " + styled(title) +
                      "} " + styled(caption) + r"\par\end{minipage}"])


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,textwidth=7.08in,top=0.67in,bottom=0.74in,footskip=0.37in]{geometry}
\usepackage{amsmath,graphicx,booktabs,array,xcolor}
\usepackage[unicode,hidelinks]{hyperref}
\definecolor{ink}{HTML}{154B4D}
\definecolor{slate}{HTML}{334C5A}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.0pt plus 0.3pt minus 0.5pt}
\setlength{\emergencystretch}{2em}
\linespread{1.00}
\raggedbottom
\clubpenalty=10000
\widowpenalty=10000
\makeatletter
\renewcommand\section{\@startsection{section}{1}{\z@}{-9pt plus -2pt minus -2pt}{3pt}{\color{ink}\large\bfseries}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-5pt plus -1pt minus -1pt}{1pt}{\color{slate}\normalsize\bfseries}}
\makeatother
\begin{document}
"""


def render_document(ctx, d, ex, tables, blocks, legends):
    foot = notes(tables, d)
    n_hits = sum(int(r["v2_zero256_sig"]) for r in ctx["v2_enrichment"])
    foot["S16"] += f" With 256 nodes and a zero reference, {n_hits}/{len(ctx['v2_enrichment'])} tests met the threshold."
    from score_audit import audit
    values = audit()
    comparisons = [("LightGBM MSP", "lightgbm:msp_b"), ("LightGBM entropy", "lightgbm:entropy"),
                   ("ResidualMLP 8+2", "mlp11:8+2"), ("ResidualMLP Mahalanobis", "mlp11:mahal_mlp")]
    foot["S7"] += (" In the post hoc screen, the following scores met the four numerical criteria. "
                   "Values give the rejection gain, risk change, tissue-weighted gap change and locked MAD in pp. "
                   + " ".join(f"{label} ({v['gain']:+.2f}, {v['risk']:+.2f}, {v['gap']:+.2f}, {v['mad']:.2f})."
                              for label, key in comparisons for v in [values[key]]).replace("-", "−"))
    md, tex = [], [PREAMBLE + r"\hypersetup{pdftitle={" + MANUSCRIPT_TITLE + r"},pdfauthor={Mu Liang}}"]
    supplement = {}
    mode = ""
    for kind, value in blocks:
        if kind in ("section", "sub"):
            if value in ("Figures", "Supplemental Figures", "Supplemental Tables"):
                md.append(("## " if kind == "section" else "### ") + value)
                continue
            if value in ("Tables", "Supplemental Tables"):
                tex.append(r"\clearpage\special{papersize=210mm,297mm}")
            if value in ("References", "Figure legends and Alt text", "Supplementary Material"):
                tex.append(r"\clearpage")
            if value == "Figure legends and Alt text":
                tex.append(r"\endgroup")
            if value == "Title Page":
                md.append("## " + value)
                tex.append(r"{\color{ink}\bfseries analysis report\hfill Plant Physiology\par}\vspace{11pt}\hrule\vspace{22pt}")
                mode = value
                continue
            if value == "Abstract":
                tex.append(r"\vspace{11pt}\hrule\vspace{11pt}")
            if value == "Introduction":
                tex.append(r"\clearpage")
            md.append(("## " if kind == "section" else "### ") + value)
            tex.append(("\\section*{" if kind=="section" else "\\subsection*{") + styled(value) + "}")
            if value == "References":
                tex.append(r"\begingroup\raggedright\fontsize{9.2}{11.2}\selectfont\setlength{\parskip}{4pt}")
            if kind == "section":
                mode = value
        elif kind == "title":
            md.append("# "+value)
            tex.append(r'{\raggedright\font\displaytitle="[lmroman12-bold]:mapping=tex-text" at 19pt\displaytitle\baselineskip=24pt '+styled(value).replace(" vary across ",r"\\vary across ").replace("Arabidopsis",r'{\font\planttitle="[lmroman12-bold]:mapping=tex-text;slant=0.18" at 19pt\planttitle Arabidopsis}')+r"\par}\vspace{9pt}")
        elif kind == "p":
            md.append(plain(value))
            line = styled(value)
            if mode == "Code availability":
                url = "https://github.com/Mu0531/RootCellAI/tree/v2.2.0"
                line = line.replace(url, r"\url{" + url + "}")
            if mode=="Title Page":
                if value=="Mu Liang":
                    line=r"\vspace{15pt}{\large\textbf{Mu Liang}}"
                elif value.startswith(("Short title", "ORCID", "Keywords", "Corresponding author")):
                    label, txt = line.split(": ",1)
                    line = r"\textbf{"+label+":} "+txt
            if mode=="Abstract":
                line=r"{\fontsize{10.5}{15}\selectfont "+line+r"\par}"
            tex.append(line+r"\par")
        elif kind == "reference":
            key, entry = value
            ref = format_reference(entry)
            md.append(ref)
            tex.append(r"\hangindent=1.35em\hangafter=1\hypertarget{ref"+key+"}{}"+styled(ref)+r"\par")
        elif kind == "legend":
            title, caption, alt = legends[value]
            label = figure_name(value)+". "+title
            md.extend(["**"+label+"** "+caption, "**Alt text:** "+alt])
            tex.append(r"\noindent\begin{minipage}{\linewidth}\textbf{"+styled(label)+"} "+styled(caption)+
                       r"\par\vspace{3pt}{\color{slate}\textbf{Alt text:} "+styled(alt)+r"\par}\end{minipage}\par\vspace{7pt}")
        elif kind == "figure":
            title, caption, alt = legends[value]
            md.append(f"![{alt or title}](../figures/{FIG_STEMS[value]}.png)")
            md.append("**"+figure_name(value)+". "+title+"** "+caption)
            if value % 2 == 0:
                head = "Figures" if value < 4 else "Supplemental Figures"
                tex.append(r"\clearpage\special{papersize=420mm,297mm}\thispagestyle{empty}")
                tex.append(r"\makebox[0pt][l]{\makebox[15.27in][s]{\color{ink}\large\bfseries "+head+
                           r"\hfill\small\thepage}}\par\vspace{10pt}")
                tex.append(r"\makebox[0pt][l]{"+plate(legends, value)+r"\hspace{1.1in}"+plate(legends, value+1)+"}")
        elif kind == "table":
            t = tables[value]
            number = value
            title = ("Supplemental " if value.startswith("S") else "") + "Table " + number + ". " + t.title + "."
            md.append("#### "+title)
            md.append("\n".join("| "+" | ".join(row)+" |" for row in [t.headers,["---"]*len(t.headers),*t.rows]))
            md.append(foot[value])
            if not value.startswith("S"):
                if value == "3":
                    tex.append(r"\clearpage")
                tex.append(table_tex(value, t, title, foot[value]))
            else:
                supplement[number] = table_tex(value, t, title, foot[value])
    spreads = [([1, 2], [3, 4]), ([5, 6], [7, 8]), ([9, 10, 11], [12, 13, 14]), ([15, 16], [17, 18, 19, 20])]
    def table_column(keys):
        parts = [supplement[f"S{j}"] for j in keys]
        return (r"\begin{minipage}[t]{7.08in}\vspace{0pt}" + "\n".join(parts) + r"\end{minipage}")
    for left, right in spreads:
        tex.append(r"\clearpage\special{papersize=420mm,297mm}\thispagestyle{empty}")
        tex.append(r"\makebox[0pt][l]{\makebox[15.26in][s]{\color{ink}\large\bfseries Supplemental Tables\hfill\small\thepage}}\par\vspace{8pt}")
        tex.append(r"\makebox[0pt][l]{"+table_column(left)+r"\hspace{1.1in}"+table_column(right)+"}")
    # The extended supplement uses the same full-size facing columns as the figure plates.
    left = tex.index(r"\section*{Supplementary Material}")
    middle = next(i for i in range(left, len(tex)) if tex[i].startswith("For ResidualMLP, NLL was"))
    right = next(j for j in range(middle, len(tex)) if "papersize=420mm" in tex[j])
    def methods_column(content):
        return (r"\begin{minipage}[t]{7.08in}\vspace{0pt}\setlength{\parskip}{3pt}" +
                "\n".join(content) + r"\end{minipage}")
    tex[left:right] = [r"\special{papersize=420mm,297mm}\thispagestyle{empty}",
                       r"\makebox[0pt][l]{\makebox[15.26in][r]{\color{ink}\small\bfseries\thepage}}\par",
                       r"\makebox[0pt][l]{" + methods_column(tex[left:middle]) + r"\hspace{1.1in}" +
                       methods_column(tex[middle:right]) + "}"]
    for key in ("prereg_md_sha", "prereg_zip_sha", "a1_zip_sha"):
        md.append("<!-- "+ctx[key]+" -->")
        tex.append("% "+ctx[key])
    tex.append(r"\end{document}")
    return "\n\n".join(md)+"\n", "\n".join(tex)+"\n"


def build_sources():
    ctx = load_context()
    data = build_report_data(ctx)
    ex = exploratory_report.build()
    tables = article_tables(ctx, data, ex)
    blocks, legends = manuscript(ctx, data, ex, tables)
    md, tex = render_document(ctx, data, ex, tables, blocks, legends)
    check_text_hygiene(md, "RootCellAI_Report.md")
    check_text_hygiene(tex, "RootCellAI_Report.tex")
    return md, tex


def metrics(md):
    abstract = md.split("\n## Abstract\n")[1].split("\n## Introduction\n")[0].strip()
    main = md.split("\n## Abstract\n")[1].split("\n## References\n")[0]
    return abstract, len(re.sub(r"(?m)^#+ ", "", main).split())



def check_text_hygiene(content: str, label: str) -> None:
    require(not re.search(r"[\u4e00-\u9fff]", content), f"Chinese characters found in {label}")
    uname = (os.environ.get("USERNAME") or getpass.getuser()).strip().lower()
    if uname and len(uname) >= 3:
        require(uname not in content.lower(), f"Local username leaked in {label}")
    require(not re.search(r"\b[a-zA-Z]:[\\/]", content), f"Drive path leaked in {label}")
    require("file:///" not in content.lower(), f"Local file URI leaked in {label}")
    require(".local/" not in content and ".local\\" not in content, f".local path leaked in {label}")
    require(not re.search(r"\bGate\s+[0-5]\b", content, flags=re.IGNORECASE), f"Internal Gate label found in {label}")
    require(not re.search(r"\bD(?:0[1-9]|[1-3][0-9]|4[0-6])\b", content), f"Internal D-code found in {label}")

    ts_hits = set(re.findall(r"\b\d{2}:\d{2}:\d{2}\b", content))
    bad_ts = sorted(ts_hits - ALLOWED_RFC3161_TIMESTAMPS)
    require(not bad_ts, f"Disallowed second-level timestamp(s) {bad_ts} found in {label}")

    require(
        not re.search(r"\bAT[1-5MC]G\d{5}\b\}?`?\s*[\(\[]\s*[A-Za-z0-9/-]{2,12}\s*[\)\]]", content),
        f"Hand-written gene symbol bracketed after AGI ID in {label}",
    )
    for internal in (
        "RECONCILIATION_v121_to_v2.md",
        "PROTOCOL_v2.md",
        "PROTOCOL_v2_AMENDMENT",
        "ENGINEERING_TURBO_NOTE",
        "FINAL_K9_REPORT_CN",
    ):
        require(internal not in content, f"Internal document name '{internal}' leaked in {label}")

    for bad_tok in (
        "GSE89340",
        "SRP307271",
        "kiag113",
        "i158",
        "4-Sep",
        "31,910",
        "2,581",
        "+ +2.32",
        "public preregistration",
        "prospective validation",
        "prospective evaluation",
        "prospective nine-study",
        "AI-assisted",
        "brassinosteroid-treated",
        "0.803–0.894",
        "0.803--0.894",
    ):
        require(bad_tok.lower() not in content.lower(), f"Forbidden/obsolete phrase '{bad_tok}' found in {label}")

    if label.endswith(".tex"):
        bad_math_commas = [
            m.group(0)
            for m in re.finditer(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", content)
            if re.search(r"\d,\d{3}", m.group(1))
        ]
        require(not bad_math_commas, f"Math-mode thousands comma found in {label}: {bad_math_commas[:3]}")
        require(r"\texttt{SRX10136412--14}" not in content, f"Literal double-hyphen in texttt found in {label}")


def find_tectonic_exe() -> str:
    env_bin = os.environ.get("TECTONIC", "").strip()
    if env_bin:
        cand = Path(env_bin)
        require(cand.exists(), f"TECTONIC points to missing binary: {cand}")
        return str(cand)
    found = shutil.which("tectonic")
    require(found is not None, "Could not locate tectonic executable; set TECTONIC or add tectonic to PATH")
    return found


def normalize_pdf_determinism(pdf_path: Path) -> None:
    raw = pdf_path.read_bytes()
    m = re.search(rb"/ID\s*\[\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\]", raw)
    if m:
        len1, len2 = len(m.group(1)), len(m.group(2))
        stripped = raw[: m.start()] + raw[m.end() :]
        digest = hashlib.sha256(stripped).hexdigest().upper().encode("ascii")
        rep1 = (digest * ((len1 // 64) + 2))[:len1]
        rep2 = (digest * ((len2 // 64) + 2))[:len2]
        fixed_id = m.group(0).replace(m.group(1), rep1, 1)
        prefix_end = m.group(0).find(b">") + 1
        fixed_id = fixed_id[:prefix_end] + fixed_id[prefix_end:].replace(m.group(2), rep2, 1)
        require(len(fixed_id) == len(m.group(0)), "PDF /ID normalization changed byte length")
        raw = raw[: m.start()] + fixed_id + raw[m.end() :]
        pdf_path.write_bytes(raw)


def compile_tectonic(tex_path: Path, pdf_path: Path) -> str:
    tectonic_exe = find_tectonic_exe()
    env = os.environ.copy()
    cache_env = env.get("TECTONIC_CACHE_DIR", "").strip()
    cmd = [tectonic_exe, "-X", "compile"]
    if cache_env:
        cache_dir = Path(cache_env)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_str = str(cache_dir.resolve())
        env["TECTONIC_CACHE_DIR"] = cache_str
        env["XDG_CACHE_HOME"] = cache_str
        env["LOCALAPPDATA"] = cache_str
        cmd.append("--only-cached")
    env["SOURCE_DATE_EPOCH"] = "1797998552"
    cmd.extend([str(tex_path), "--outdir", str(pdf_path.parent)])
    res = subprocess.run(cmd, cwd=str(tex_path.parent), env=env, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        sys.stderr.write(res.stdout + "\n" + res.stderr + "\n")
        raise RuntimeError(f"Tectonic compilation failed with exit code {res.returncode}")
    require(pdf_path.exists(), "Tectonic exited 0 but PDF was not created")
    if res.stderr.strip():
        sys.stderr.write(res.stderr)
    normalize_pdf_determinism(pdf_path)
    return res.stdout + "\n" + res.stderr



def main():
    argparse.ArgumentParser(description="Build the RootCellAI v2.2.0 analysis report.").parse_args()
    md, tex = build_sources()
    abstract, words = metrics(md)
    require(len(MANUSCRIPT_TITLE) <= 110 and len(SHORT_TITLE) <= 60, "Title length")
    require(0 < len(abstract.split()) <= 250 and words <= 7000, "Word budget")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "RootCellAI_Report"
    for suffix, content in [(".md", md), (".tex", tex)]:
        out.with_suffix(suffix).write_bytes(content.encode("utf-8"))
    log = compile_tectonic(out.with_suffix(".tex"), out.with_suffix(".pdf"))
    over = log.count(r"Overfull \hbox")
    print(f"Title: {len(MANUSCRIPT_TITLE)} | Abstract words: {len(abstract.split())} | Main: {words} | References: {len(REFERENCES)} | Overfull hboxes: {over}")
    files = []
    for suffix in (".md", ".tex", ".pdf"):
        path = out.with_suffix(suffix)
        files.append(path)
        print(f"{sha256_file(path)}  report/{path.name}")
    require(not re.search(r"Overfull \\[hv]box|Missing character|undefined references", log, re.I), "Typesetting check")
    files.extend(FIG_DIR / f"{stem}.{ext}" for stem in FIG_STEMS for ext in ("pdf", "png", "svg"))
    manifest = "".join(f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files)
    (REPORT_DIR / "SHA256SUMS").write_bytes(manifest.encode("utf-8"))


if __name__ == "__main__":
    main()
