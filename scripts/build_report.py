"""Single-source-of-truth v2.0.0 technical report builder for RootCellAI.

Programmatically loads verified aggregate CSV/JSON tables under
results/gate0..gate4/, results/v2/, results/k9/, and preregistration/amendment1/,
verifies all 36 figure deliverables (12 stems x svg/png/pdf) and locked K=9
protocol/amendment archives, emits synchronized report/RootCellAI_Report.md and
report/RootCellAI_Report.tex, and compiles a byte-deterministic
report/RootCellAI_Report.pdf via Tectonic.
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
    "fig1_cohort_splits",
    "fig2_rq1_generalization",
    "fig3_confusion_pr",
    "fig4_calibration_reliability",
    "fig5_rq2_selective_transfer",
    "fig6_ood_rejection_benchmark",
    "fig7_controls_depth_labels",
    "fig8_k9_validation",
    "figS1_lgbm_confusion",
    "figS2_suberin_subgroup",
    "figS3_threshold_switches",
    "figS4_ig_ablation",
)

MANUSCRIPT_TITLE = (
    "Cross-Study Calibration, Unseen-Tissue Rejection, and Nine-Study Validation "
    "in Arabidopsis thaliana Root Single-Cell Annotation"
)
MANUSCRIPT_TITLE_TEX = (
    r"Cross-Study Calibration, Unseen-Tissue Rejection, and Nine-Study Validation "
    r"in {\titlebi Arabidopsis thaliana} Root Single-Cell Annotation"
)

ALLOWED_RFC3161_TIMESTAMPS = {"20:28:55", "12:28:55"}

# 38 verified references (original 30 + 8 foundational method/data references)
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
        "v2_enr_s4": read_csv("results/v2/enrichment_table_s4_reconciled.csv", 12),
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

    # Table 1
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

    # Table 2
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

    # Table 3
    crit_map = {(r["model"], r["budget"]): r for r in ctx["v2_crit"]}
    dual_map = {(r["model"], r["score"]): r for r in ctx["v2_dual"]}
    axis_mean = {(r["model"], r["score"]): r for r in ctx["v2_axis"] if r["axis"] == "study_mean" and r["value"] == "all"}
    t3_specs = [
        ("mlp11", "msp_b", "ResidualMLP MSP (held-out scaling)", "Baseline", "Reference"),
        ("mlp11", "mlp_l2_gate5", "ResidualMLP L2-kNN + MSP (5+5)", "Primary gate", "Below +10 pp"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2-kNN + MSP (8+2)", "Primary gate", "Below +10 pp"),
        ("mlp16", "msp_b", "2-layer residual variant MSP", "Variant base", "Reference"),
        ("mlp16", "mlp_l2_gate5", "2-layer residual L2-kNN + MSP (5+5)", "Variant gate", "Below +10 pp"),
        ("mlp16", "mlp_l2_gate8", "2-layer residual L2-kNN + MSP (8+2)", "Variant gate", "Below +10 pp"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahalanobis (128D)", "Secondary*", "Not promoted*"),
        ("mlp11", "p90_equal", "ResidualMLP conformal 1-max p", "Secondary", "—"),
        ("logreg", "msp_b", "LogReg MSP (held-out scaling)", "Aux. base", "Reference"),
        ("logreg", "pca_raw_gate5", "LogReg PCA50 + MSP (5+5)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "msp_b", "LightGBM MSP (held-out scaling)", "Aux. base", "Reference"),
        ("lightgbm", "pca_raw_gate5", "LightGBM PCA50 + MSP (5+5)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "pca_raw_gate8", "LightGBM PCA50 + MSP (8+2)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "max_logit", "LightGBM −max(raw_logits)", "Exploratory**", "Tested at K=9**"),
        ("lightgbm", "energy", "LightGBM −logsumexp", "Exploratory", "—"),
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

    # Table 4
    t4_scorers = [
        ("mlp11", "msp_b", "ResidualMLP MSP"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2-kNN + MSP (8+2)"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahalanobis"),
        ("logreg", "msp_b", "LogReg MSP"),
        ("lightgbm", "msp_b", "LightGBM MSP"),
        ("lightgbm", "max_logit", "LightGBM −max(raw_logits)"),
        ("mlp11", "detected", "Trivial: Detected AGIs"),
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

    # Table 5
    thin_map = {(r["model"], r["score"], r["scope"], r["level"]): r for r in ctx["v2_thin"]}
    p442_map = {(r["model"], r["score"], r["scope"]): r for r in ctx["v2_p442"]}
    qc_map = {r["level"]: r for r in ctx["v2_thin_qc"]}
    t5_rows = []
    for lv_key, lv_lbl in (
        ("p100", "100% UMI (unthinned)"),
        ("p050", "50% binomial UMI"),
        ("p025", "25% binomial UMI"),
        ("p010", "10% binomial UMI"),
        ("ATML1p", "ATML1p (2,628 target; 2,403 med.)"),
        ("TMMp", "TMMp target (450 UMI)"),
        ("p442", "Pooled TMMp median (442 UMI)"),
    ):
        if lv_key == "p442":
            qc_fail = "0.2%"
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
    for mk, mlbl in (("logreg", "LogReg"), ("mlp", "2-layer residual variant"), ("lightgbm", "LightGBM")):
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

    # Endodermis post-hoc direction across 23 rotations
    endo_lgb = [100.0 * float(rot_matched[("lightgbm:max_logit", s, h)]["endo"]) for s in S_NEW for h in sorted(held_by_study[s]) if h != "Endodermis"]
    endo_mlp = [100.0 * float(rot_matched[("mlp11:msp_b", s, h)]["endo"]) for s in S_NEW for h in sorted(held_by_study[s]) if h != "Endodermis"]
    require(len(endo_lgb) == 23 and sum(v > 90.0 for v in endo_lgb) == 22, "Endodermis post-hoc check failed")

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
            "endo_lgb_gt90": sum(v > 90.0 for v in endo_lgb),
            "endo_mlp_gt90": sum(v > 90.0 for v in endo_mlp),
            "endo_lgb_mean": statistics.mean(endo_lgb),
            "endo_mlp_mean": statistics.mean(endo_mlp),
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


def render_abstract_plain(d: dict[str, object]) -> str:
    """Clean, ~250-word academic Abstract with clear narrative flow and concise closing takeaway."""
    return (
        "Automated cell-type annotation in plant single-cell RNA sequencing is usually evaluated on random splits, "
        "masking cross-laboratory generalization error, threshold drift, unseen-tissue misacceptance, and label "
        "sensitivity. We conducted a two-stage benchmark restricted to Arabidopsis thaliana root droplet datasets "
        "harmonized in scPlantDB. First, across four diagnostic studies (52,384 six-tissue cells), five-fold pooled "
        "random splits overstated unseen-study leave-one-study-out Macro-F1 in every model (mean drops +0.105 to "
        "+0.191), driven largely by bidirectional Columella and lateral root cap confusion. At 90% target coverage, "
        "held-out-study cutoffs stabilized realized coverage, whereas temperature scaling improved calibration without "
        "removing Endodermis gaps. Across 24 leave-one-tissue rotations, calibrated ResidualMLP rejected only 30.7% "
        "of unseen root cells at matched 90% acceptance (26.1% deployed), and L2-kNN dual gates gained only +1.1 to "
        "+2.8 percentage points, far below the +10 percentage-point criterion. Count permutations, leaf controls, UMI "
        "thinning, and FACS-label retraining further exposed depth confounding and logit scale drift. Second, we "
        "tested exploratory LightGBM negative maximum raw logit against calibrated ResidualMLP across five held-out "
        "A. thaliana root studies (208,755 cells, 28 rotations) under a frozen protocol with a pre-unblinding "
        "timestamped amendment. Matched unseen-tissue rejection rose by +16.392 percentage points (5/5 studies), "
        "selective risk changed by −0.240 percentage points, and locked deployment coverage deviation was 4.640 "
        "percentage points. However, the Endodermis coverage gap widened by +2.017 percentage points, exceeding the "
        "2.0 percentage-point limit. The primary hypothesis therefore remained unconfirmed, showing that stronger "
        "unseen-tissue separation via raw logits does not guarantee stable class-level coverage across laboratories."
    )


def render_markdown(ctx: dict[str, object], d: dict[str, object]) -> str:
    k9 = d["k9"]
    dec = k9["dec"]
    a1 = k9["a1"]
    sens = k9["sens"]
    cop = k9["cop"]
    se_new = k9["se_new"]
    se_old = k9["se_old"]
    tg_new = k9["tg_new"]
    st_lk = k9["st_lookup"]
    bs_new = k9["bs_new"]
    sc_new = k9["sc_new"]
    cl_all = k9["cl_all"]
    rc5 = d["rc5"]

    lines: list[str] = []
    a = lines.append

    a(f"# {MANUSCRIPT_TITLE}")
    a("")
    a("**Mu Liang**¹,*")
    a("")
    a("¹ Independent Researcher, Beijing, China  ")
    a("\\* Correspondence: mu@stillmargin.com | ORCID: 0009-0009-6996-8611")
    a("")
    a("---")
    a("")
    a("## Abstract")
    a("")
    a(render_abstract_plain(d))
    a("")
    a("**Keywords:** *Arabidopsis thaliana* root; single-cell RNA sequencing; cross-study generalization; calibration; out-of-distribution rejection; frozen evaluation protocol")
    a("")
    a("---")
    a("")
    a("## 1. Introduction")
    a("")
    a(
        "Transferring single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to "
        "simultaneous shifts in protoplast dissociation, developmental sampling, reporter backgrounds, sequencing depth, and "
        "reference annotation granularity [Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026]. "
        "Although supervised classifiers and plant-specific transformer architectures perform strongly under within-study "
        "cross-validation [Abdelaal et al., 2019; Lu et al., 2026], recent cross-domain benchmarking of plant scRNA-seq "
        "foundation models on stress prediction documented 20–30 AUROC drops across unseen experimental protocols [Fernandez "
        "Burda et al., 2026]. Reliable cross-study deployment in *Arabidopsis thaliana* root scRNA-seq therefore demands four "
        "properties beyond random-split accuracy: stable closed-set transfer across laboratories, transferable probability "
        "calibration and selective acceptance cutoffs [Guo et al., 2017; Yu et al., 2022; Jones et al., 2021; Rabanser & "
        "Papernot, 2025], reliable rejection of unmodeled root tissues [Hendrycks & Gimpel, 2017; Khatri & Bonn, 2022; "
        "Lopez-De-Castro et al., 2025; Corbetta et al., 2026, which constrains conformal sets with cell-type ontology graphs], "
        "and robustness to reference-label provenance and sequencing depth."
    )
    a("")
    a(
        "To test these properties systematically, we developed a two-stage benchmark restricted to *Arabidopsis thaliana* "
        "root droplet scRNA-seq. In Stage 1, four diagnostic studies characterize closed-set generalization, 90%-target "
        "threshold transfer, leave-one-tissue unseen-tissue rejection, synthetic count permutations, external leaf controls "
        "[Lopez-Anido et al., 2021], UMI thinning, multi-source label concordance [Du, 2026; Shahan et al., 2022] with "
        "independent FACS-reference retraining [Li et al., 2016; Gifford et al., 2008], gene ablations, and feature attributions. "
        "In Stage 2, we froze a nine-study evaluation protocol before fitting any outer-test model on five additional *A. thaliana* "
        "root studies to test whether exploratory LightGBM negative maximum raw logit [Ke et al., 2017; Hendrycks et al., 2022] "
        "outperforms calibrated ResidualMLP maximum softmax probability across unseen laboratories."
    )
    a("")
    a("## 2. Cohorts and Screening")
    a("")
    a("### 2.1 Four-Study Diagnostic Cohort")
    a("")
    a(
        "Four untreated wild-type and approved developmental-reporter *A. thaliana* root studies from scPlantDB [He et al., 2024] "
        "formed the diagnostic cohort (Table 1, Figure 1): Ryu et al. (2019) (SRP171040), Denyer et al. (2019) (SRP173393), "
        "Zhang et al. (2019) (SRP182008), and Wendrich et al. (2020) (SRP235541), totaling 9 physical wild-type/reporter libraries. "
        "A fifth screened root dataset (SRP330542 [Graeff et al., 2021]) contained only brassinosteroid receptor triple mutant "
        "(bri_TRIPLE) and transgenic rescue (bri_T-RESCUE) lines without untreated wild-type controls and was excluded before "
        "modeling. Deduplicating composite cell keys, removing mutant libraries (rhd6, gl2, shr-3), and applying conservative "
        "quality control (≥ 200 detected genes, > 0 UMI) on 32,241 shared AGI loci retained 60,324 cells."
    )
    a("")
    a("![Figure 1: Diagnostic cohort filtering, tissue composition, and outer LODO split sizes](../figures/fig1_cohort_splits.png)")
    a("")
    a("| Study | Source reference | Raw rows | Closed-set n | Outside n | Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in d["t1_rows"]:
        a(f"| {r['study']} | {r['author']} | {r['h5ad']} | {r['closed']} | {r['outside']} | {r['endo_n']} ({r['endo_pct']}) | {r['lodo_train']} | {r['suberin']} |")
    a("| **Total (4 studies)** | **9 admitted libraries** | **88,520** | **52,384** | **7,940** | **4,879 (9.3%)** | **—** | **90 / 4,789** |")
    a("")
    a(
        "Ontology harmonization separated those 60,324 cells into 52,384 closed-set cells spanning six universally represented "
        "root tissues (Columella, Cortex, Endodermis, Epidermis, lateral root cap [LRC], and Stele) and 7,940 outside-closed-set "
        "cells. Because 96.8% of outside cells represent cell-cycle phases, meristematic progenitors, unassigned clusters (raw "
        "scPlantDB label \"Unknow\"), or unresolved parent Root cap labels rather than distinct mature tissues, they cannot serve "
        "as a clean unseen-tissue benchmark. Descriptive counts for the 6-locus suberin-associated Endodermis panel [Serra & "
        "Geldner, 2022] (≥ 2 detected loci) were 3, 0, 84, and 3 across the four studies (Supplementary Figure S2); because only "
        "one study reached the 50-cell support floor, suberin subgroup modeling was not performed and no causal inference regarding "
        "protoplasting resistance is drawn."
    )
    a("")
    a("### 2.2 Nine-Study Expansion Screening and Overlap Audit")
    a("")
    a(
        "Auditing all 14 *A. thaliana* root entries in scPlantDB's 30-entry catalog admitted five additional wild-type droplet "
        "studies alongside the four diagnostic studies and excluded five ineligible entries (SRP330542 BR receptor mutant/rescue, "
        "two single-nucleus/ATAC datasets SRP273996 and SRP285040, and two non-wild-type inducible or phloem-sorted reporter "
        "datasets SRP148288 and SRP332285). The five expansion studies are Jean-Baptiste et al. (2019) (SRP166333; 2 libraries, "
        "10,668 six-class cells across 4 annotated classes lacking Columella and LRC), Shulse et al. (2019) (SRP169576; Drop-seq, "
        "10 libraries, 22,747 cells, including 1% sucrose libraries A–C alongside no-sucrose libraries D–J tracked in stratification), "
        "Shahan et al. (2022) (SRP267870; 13 fresh wild-type atlas libraries, 115,344 cells), Gala et al. (2021) (SRP285817; 2 "
        "unbent 00 h control libraries, 5,575 cells), and Nolan et al. (2023) (SRP394711; 4 untreated control libraries, 54,421 "
        "cells). Perturbation, heat-shock, bulk, bent-root, mutant, and cross-study reused libraries were removed before modeling."
    )
    a("")
    a(
        "Explicit provenance checks excluded three Shahan libraries reusing diagnostic runs (pp1 from Ryu; dc1 and dc2 from Denyer) "
        "and one Nolan library reusing Shahan's sc_1. Across all 36 study pairs and all 780 admitted physical-library pairs (40 "
        "admitted libraries: 9 diagnostic and 31 expansion; 279 cross-cohort pairs)—as well as all 903 pre-filtering library pairs "
        "including the 3 excluded diagnostic mutant libraries (12 diagnostic and 31 expansion; 372 cross-cohort pairs)—automated "
        "accession and raw count-profile checks verified zero identifier or expression-profile overlap. The admitted nine-study "
        "cohort contains 261,139 six-class cells (208,755 in the five expansion studies) sharing 30,766 expressed AGI loci across "
        "all nine studies on the fixed 32,241-AGI axis (1,475 loci are absent in Drop-seq Shulse and had zero overlap with training "
        "HVGs in all Shulse fits)."
    )
    a("")
    a("## 3. Methods")
    a("")
    a("### 3.1 Splits, Preprocessing, Classifiers, and Calibration")
    a("")
    a(
        "In the four-study closed-set benchmark, we compared 5-fold pooled stratified random splits (stratified jointly by study "
        "and cell type across all four studies) against leave-one-study-out (LODO) evaluation holding out one entire study at a "
        "time. Within each outer LODO training pool, inner calibration splits used either three in-domain random folds or three "
        "inner-LODO held-out-study folds (minimum Endodermis training support 3,903 random, 2,649 outer LODO, 1,637 in-domain "
        "inner, and 1,306 held-out-study inner). Inside every training partition independently, we selected 2,000 highly variable "
        "genes (HVGs) on raw UMI counts via Seurat v3 [Stuart et al., 2019] (`batch_key=\"study\"` when multiple training studies "
        "were present), applied CP10K normalization and log1p transformation, and standardized each gene using training-set mean "
        "and standard deviation clipped to [−10, +10]."
    )
    a("")
    a(
        "We evaluated five classifier configurations using identical learner hyperparameters across the four-study closed-set "
        "baseline, the four-study unseen-tissue experiments, and the nine-study validation: nearest-centroid classification "
        "(Centroid; Pearson correlation to class-mean profiles), L2-regularized multinomial logistic regression (LogReg; C = 1.0, "
        "L-BFGS solver, max_iter = 1,000, unweighted), LightGBM [Ke et al., 2017] (200 boosting rounds, learning rate 0.05, 31 "
        "leaves, min_child_samples = 20, column subsampling 0.8, no row subsampling, unweighted), a single-seed ResidualMLP "
        "([256, 128] hidden widths with LayerNorm, SiLU, Dropout 0.2, bias-free linear skip 256 → 128, AdamW lr = 10⁻³, weight "
        "decay 10⁻⁴, batch size 512, 30 epochs, standard unweighted cross-entropy loss), and a three-seed ResidualMLP probability "
        "ensemble. A two-layer residual MLP variant (four-study LODO mean 0.758) was included as an architectural sensitivity "
        "control on the four-study cohort. Weight provenance and numerical implementation details are documented in Appendix A.1."
    )
    a("")
    a(
        "For probability calibration and selective acceptance at a 90% coverage target, we compared three calibration states on "
        "each outer fold: in-domain temperature scaling [Guo et al., 2017] (temperature T and 90% maximum softmax probability [MSP] "
        "[Hendrycks & Gimpel, 2017] cutoff τ fitted on in-domain inner out-of-fold logits), held-out-study temperature scaling "
        "[Yu et al., 2022] (T and τ fitted on inner-LODO logits), and uncalibrated scores with a held-out-study cutoff (T = 1, τ "
        "from inner-LODO logits)."
    )
    a("")
    a("### 3.2 Unseen-Tissue Rejection Benchmark and Operating Conventions")
    a("")
    a(
        "To test whether classifiers reject unmodeled root tissues under simultaneous laboratory and tissue shift, each study "
        "and each canonical tissue were held out jointly (24 leave-one-tissue × leave-one-study rotations in the four-study "
        "cohort, each calibrated with three inner-LODO folds). Every out-of-distribution (OOD) scorer was evaluated under two "
        "complementary conventions: matched 90% known-tissue acceptance (an oracle per-rotation cutoff holding held-out known-cell "
        "acceptance at exactly 90% to isolate ranking separation, selective risk, Endodermis acceptance, and Endodermis absolute "
        "coverage gap |acceptance − 90%|) and locked deployment (cutoffs fixed strictly on inner training studies without accessing "
        "the held-out study to measure realized known acceptance, mean absolute coverage deviation [MAD = mean |coverage − 90%|], "
        "and deployed unseen-tissue rejection)."
    )
    a("")
    a(
        "Pre-specified primary dual gates combined held-out-study calibrated MSP with k-nearest-neighbor distance (k = 50 in "
        "L2-normalized 128-dimensional ResidualMLP embeddings [Sun et al., 2022] or raw 50-component PCA space) by splitting the "
        "10% calibration abstention budget into 5% distance + 5% MSP (5+5) or 2% distance + 8% MSP (8+2), tested against a "
        "pre-specified +10.0 pp matched rejection improvement criterion. Secondary and exploratory scorers included penultimate "
        "Mahalanobis distance [Lee et al., 2018], class-conditional conformal prediction sets [Khatri & Bonn, 2022; Lopez-De-Castro "
        "et al., 2025], negative maximum raw logit (−max_c z_c [Hendrycks et al., 2022]), negative logsumexp energy [Liu et al., "
        "2020], Shannon entropy, and two sequencing-depth baselines (detected AGI count and expression fraction)."
    )
    a("")
    a("### 3.3 Confounding Controls, Label Audits, Ablations, and Attributions")
    a("")
    a(
        "Positive controls tested three count-matrix permutations applied exclusively to held-out known-tissue cells within each "
        "fold's 2,000 training HVGs (bi-marginal count swaps preserving cell and gene totals, gene-wise column shuffling, and "
        "within-cell shuffling) plus 5,349 external *A. thaliana* leaf cells from GSE167135 / SRP307169 [Lopez-Anido et al., 2021] "
        "(1,938 mesophyll and 3,411 guard cells across one deep ATML1p library and three shallow TMMp libraries). To separate "
        "sequencing depth from organ shift, all 52,384 known-root cells were binomially thinned to 50%, 25%, and 10% UMI as well "
        "as absolute medians matching ATML1p mesophyll (2,628 UMI target; realized root median 2,403 UMI), TMMp mesophyll (450 "
        "UMI), and pooled TMMp depth (442 UMI), evaluated on both all cells and the paired subset retaining ≥ 200 detected genes."
    )
    a("")
    a(
        "To audit reference-label dependence, scPlantDB annotations were compared against CellBlaster [Du, 2026] (48,532 shared "
        "cells), Shahan et al. (2022) (11,002 cells across three reused libraries), and cluster-free FACS-sorted bulk projections "
        "from Li et al. (2016) (PRJNA323955; 39 sorted root RNA-seq libraries across 13 lines, excluding WOX5 and SCR) with nine "
        "KCl-control ATH1 microarrays from Gifford et al. (2008) (GSE7631: E4722 LRC, E1001 epidermis+cortex, WOL stele) used "
        "solely to screen LRC markers because GSE7631 lacks Columella and merges populations. Cells were assigned by 1,120-gene "
        "Pearson correlation on the same single-cell expression matrix, so FACS-retrained closed-set Macro-F1 reflects "
        "predictability of expression-derived labels rather than independent ground truth. Single-category deletions of organellar "
        "(120 loci), cytosolic 80S ribosomal (246 loci [Salih et al., 2020]), and protoplasting-induced genes (3,533 loci [Denyer "
        "et al., 2019]) were compared against 10 HVG-matched random deletions and three-seed MLP pairing. Endodermis attributions "
        "used standardized feature-coefficient products for LogReg, native TreeSHAP [Lundberg et al., 2020] for LightGBM, and "
        "converged Integrated Gradients [Sundararajan et al., 2017] for ResidualMLP, tested for 6-AGI marker enrichment [Shahan "
        "et al., 2022] with Benjamini–Hochberg FDR correction [Benjamini & Hochberg, 1995] (details in Appendix A.1)."
    )
    a("")
    a("### 3.4 Nine-Study Frozen Evaluation Protocol and Amendment 1")
    a("")
    a(
        "Before fitting any outer-test model on the five expansion studies, we froze the nine-study evaluation protocol locally "
        "(Appendix A.1). Each outer rotation trained on 8 studies (5 known tissues) and calibrated thresholds across 8 inner-LODO "
        "folds (each trained on 7 studies), yielding 28 primary rotations on the five expansion studies (23 rotations where "
        "Endodermis is a known class) plus 24 rotations on the four diagnostic studies. Confirming the primary hypothesis comparing "
        "LightGBM negative maximum raw logit against calibrated ResidualMLP MSP required passing four criteria simultaneously on "
        "the five expansion studies: (1) study-equal matched-90% unseen-tissue rejection gain ≥ +10.0 pp with at least 4 of 5 "
        "studies positive; (2) study-equal matched-90% selective risk change ≤ +1.0 pp; (3) tissue-equal matched-90% Endodermis "
        "absolute coverage gap change ≤ +2.0 pp across the 23 Endodermis-known rotations; and (4) locked 8-inner-fold deployment "
        "coverage MAD ≤ 5.0 pp."
    )
    a("")
    a(
        "Before any held-out evaluation folds were unblinded, a timestamped amendment added a fifth condition requiring LightGBM "
        "negative maximum raw logit to exceed LightGBM calibrated MSP by more than 3.0 pp on the expansion cohort (a threshold "
        "selected knowing the four-study difference of +6.7 pp; cryptographic verification details in Appendix A.1). Because the "
        "five expansion studies are existing public datasets, this evaluation is a frozen-protocol validation rather than a "
        "prospective clinical or wet-lab study. To reflect small-study uncertainty across the five expansion studies, we also "
        "report two-sided 95% t-intervals (df = 4) alongside point estimates."
    )
    a("")
    a("## 4. Results")
    a("")
    a("### 4.1 Random Splits Overstate Cross-Study Generalization and Root-Cap Labels Dominate Errors")
    a("")
    a(
        "Pooled random splits systematically overestimated cross-study classification accuracy across every model and study "
        "(Table 2, Figure 2, Supplementary Table S1). Across all 20 study-by-model comparisons, leave-one-study-out Macro-F1 fell "
        f"by {d['pair_drop_min']} to {d['pair_drop_max']} per study (+0.260 across all individual MLP seeds), with four-study mean "
        "drops from +0.105 (Centroid) to +0.191 (LightGBM). More than two-thirds of LightGBM's random-split margin over Centroid "
        "vanished on unseen studies (+0.122 to +0.036)."
    )
    a("")
    a("![Figure 2: Random-split vs. unseen-study Macro-F1, paired drops, and per-class F1](../figures/fig2_rq1_generalization.png)")
    a("")
    a("| Model (4-study baseline) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | In-dom. |c−90%| (pp) | Held-out |c−90%| (pp) | Uncal. |c−90%| (pp) | Endo gap Δ (pp) | Risk Δ (pp) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["t2_rows"]:
        a(f"| {r['model']} | {r['f1_r']} | {r['f1_l']} | {r['df1']} | {r['ap_l']} | {r['dev_a']} | {r['dev_b']} | {r['dev_u']} | {r['d_gap']} | {r['d_risk']} |")
    a("")
    a(
        "Cross-study errors concentrated along the Columella and LRC boundary, whose dominant confusion direction reversed across "
        "laboratories (Figure 3a, Supplementary Figure S1). In Ryu, 78% of ResidualMLP-classified Columella cells (82% for "
        "LightGBM) were predicted as LRC, whereas in Denyer 65% of LRC cells (77% for LightGBM) were predicted as Columella; "
        "meanwhile, Centroid achieved the highest unseen-study Endodermis F1 (0.90 vs. 0.82–0.84; Figure 3b–c). Aggregating the "
        "published confusion matrices into a five-class schema that merges Columella and LRC into a single Root cap class eliminated "
        f"more than half of the Random-to-LODO drop in every learner (LightGBM drop falling from +0.191 to +{rc5['lgbm']['drop']:.3f} "
        f"with LODO F1 rising to {rc5['lgbm']['LODO']:.3f} and Root cap F1 {rc5['lgbm']['LODO_rc']:.3f}; ResidualMLP drop falling "
        f"from +0.185 to +{rc5['mlp_20261222']['drop']:.3f}), yet a +{rc5['centroid']['drop']:.3f} to +{rc5['mlp_20261222']['drop']:.3f} "
        "generalization gap persisted across the remaining four tissues."
    )
    a("")
    a("![Figure 3: ResidualMLP LODO confusion matrices and Endodermis Average Precision and F1 metrics](../figures/fig3_confusion_pr.png)")
    a("")
    a("### 4.2 Held-Out-Study Cutoffs Stabilize Coverage While Temperature Scaling Improves Calibration")
    a("")
    a(
        "Comparing in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs at 90% target coverage "
        "separated threshold transfer from probability calibration (Figures 4–5, Supplementary Table S2). Selecting the 90% "
        "cutoff on held-out training studies stabilized realized outer coverage regardless of temperature scaling, lowering "
        "ResidualMLP coverage deviation from 7.7 pp (in-domain) to 2.4 pp (held-out scaling) and 2.2 pp (uncalibrated held-out "
        "cutoff), with LightGBM showing an even sharper drop from 15.6 pp to 3.4 pp. Held-out-study temperature scaling instead "
        "improved probabilistic accuracy, cutting ResidualMLP negative log-likelihood from 1.66 (uncalibrated) and 0.79 (in-domain) "
        "to 0.63 and 15-bin ECE from 0.166 to 0.075 (Figure 4), while leaving study-specific Endodermis coverage gaps (−8.8 to "
        "+6.5 pp) unresolved and accepting most outside-closed-set cells (Figure 5, Supplementary Figure S3)."
    )
    a("")
    a("![Figure 4: ResidualMLP reliability diagrams and four-model NLL, ECE, and Brier scores](../figures/fig4_calibration_reliability.png)")
    a("")
    a("![Figure 5: Selective risk-coverage operating points, coverage deviations, and Endodermis recall](../figures/fig5_rq2_selective_transfer.png)")
    a("")
    a("### 4.3 Calibrated Neural Softmax and Dual Gates Under-Reject Unseen Root Tissues")
    a("")
    a(
        "Across 24 leave-one-tissue × leave-one-study rotations on the diagnostic cohort, calibrated ResidualMLP MSP rejected "
        "only 30.7% of held-out unseen root cells at matched 90% known acceptance and 26.1% under locked deployment (Table 3, "
        "Figure 6a–b). Pre-specified L2-kNN + MSP dual gates fell far short of the +10.0 pp criterion: ResidualMLP 5+5 and 8+2 "
        "gained only +1.1 pp and +2.8 pp (two-layer residual variant: +0.5 and +1.6 pp). Across the full 2×2 embedding-by-normalization "
        "grid (Figure 6c, Supplementary Table S3), no ResidualMLP dual gate exceeded +3.9 pp, PCA50 gates degraded under deployment "
        "drift (reducing LightGBM matched rejection by −3.9 and −9.3 pp for 5+5 and 8+2), and class-conditional conformal empty sets "
        "(α = 0.10) rejected at most 1.4% of unseen cells."
    )
    a("")
    a("![Figure 6: Four-study leave-one-tissue OOD rejection benchmark, dual conventions, distance grid, and tissue breakdown](../figures/fig6_ood_rejection_benchmark.png)")
    a("")
    a("| Model & OOD scorer (24 rotations) | Role | AUROC | Match (%) | Δ Own (pp) | Δ MLP (pp) | Dep. Cov (%) | MAD (pp) | Dep. Rej (%) | Status |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in d["t3_rows"]:
        a(f"| {r['scorer']} | {r['role']} | {r['auroc']} | {r['m_rej']} | {r['gain_same']} | {r['gain_mlp']} | {r['d_cov']} | {r['d_mad']} | {r['d_rej']} | {r['verdict']} |")
    a("")
    a(
        "Among secondary and exploratory scorers, deployment shrinkage and class-level coverage separated strong rankings from "
        "deployable gates. Secondary ResidualMLP Mahalanobis distance reached 45.4% matched rejection (+14.8 pp) but shrank to "
        "34.6% under locked deployment (92.9% known coverage) and widened the matched Endodermis coverage gap by +2.3 pp (> 2.0 "
        "pp), preventing promotion. Exploratory LightGBM negative maximum raw logit reached 54.2% matched and 55.2% deployed "
        "rejection (+23.5 pp over ResidualMLP MSP, MAD 3.0 pp) and was locked for nine-study testing; LightGBM negative logsumexp "
        "performed comparably (54.8% matched, 51.4% deployed, MAD 2.3 pp). Across models, rejection was substantially higher on "
        "the four non-root-cap tissues than on Columella or LRC (63.8% vs. 34.8% for LightGBM negative maximum raw logit; Figure 6d)."
    )
    a("")
    a("### 4.4 Positive Controls, Sequencing-Depth Confounding, and Multi-Source Label Sensitivity")
    a("")
    a(
        "Synthetic count permutations and external leaf controls revealed two major pitfalls: bi-marginal permutation failure and "
        "within-study depth confounding (Table 4, Figure 7a–b, Supplementary Table S4). When raw integer swaps preserved cell and "
        "gene count totals, both LightGBM negative maximum raw logit (41.3% vs. 54.2% real unseen root) and ResidualMLP "
        "Mahalanobis (39.3% vs. 45.4%) rejected fewer permuted cells than genuine unseen root tissues, rising sharply only when "
        "within-cell co-expression was destroyed. On GSE167135 leaf controls, LightGBM negative maximum raw logit rejected 89.1% "
        "of mesophyll and 93.7% of guard cells, but the trivial Detected AGIs baseline alone rejected 58.3% of guard cells under "
        "deployment—jumping from 2.9% in deep ATML1p (median 5,409 guard UMI) to 92.7%–96.4% across the three shallow TMMp "
        "libraries (473–510 UMI)—showing that organ and depth are confounded in GSE167135."
    )
    a("")
    a("![Figure 7: Count permutations, leaf depth confounding, UMI thinning, and multi-source label concordance](../figures/fig7_controls_depth_labels.png)")
    a("")
    a("| Model & scorer (Matched 90% / Deployed %) | Held-out Root | Bi-marg. Perm. | Gene Perm. | Cell Perm. | Leaf Mesophyll | Leaf Guard Cell |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for r in d["t4_rows"]:
        a(f"| {r['scorer']} | {r['root']} | {r['joint']} | {r['col']} | {r['cell']} | {r['meso']} | {r['guard']} |")
    a("")
    a(
        "Binomial UMI thinning of all 52,384 known-root cells directly quantified logit scale sensitivity while showing that "
        "cross-organ leaf rejection is not solely a depth artifact (Table 5, Figure 7c). Thinning to 10% UMI increased LightGBM "
        "negative maximum raw logit false rejection by +20.9 pp across all cells (+7.2 pp on paired cells retaining ≥ 200 genes), "
        "compared with +5.2 pp (+2.5 pp retained) for ResidualMLP MSP. Yet at TMMp mesophyll median depth (450 and 442 UMI), "
        "thinned root false rejection stayed at 19.5%–19.6%, well below LightGBM's 92.3% deployed rejection on same-depth TMMp "
        "leaf mesophyll (n = 155 cells across the three shallow libraries)."
    )
    a("")
    a("| Binomial UMI thinning level (52,384 root cells) | <200 AGI fail | ResidualMLP All (Δ pp) | ResidualMLP QC≥200 (base → thin, Δ) | LGBM max-logit All (Δ pp) | LGBM max-logit QC≥200 (base → thin, Δ) |")
    a("|---|---:|---:|---:|---:|---:|")
    for r in d["t5_rows"]:
        a(f"| {r['level']} | {r['qc_fail']} | {r['mlp_all']} | {r['mlp_ret']} | {r['lgb_all']} | {r['lgb_ret']} |")
    a("")
    a(
        "Auditing external annotation sources showed that reference labels strongly shape both accuracy and deployment stability "
        "(Table 6, Figure 7d). CellBlaster [Du, 2026] agreed on 100.0% (κ = 1.000) of 48,532 shared cells, confirming shared "
        "upstream provenance with scPlantDB, whereas Shahan et al. (2022) agreed on 87.7% (κ = 0.845) of 11,002 cells across "
        "three reused libraries and cluster-free FACS projections agreed on only 60.4% (κ = 0.524; chiefly reassigning 58.0% of "
        "scPlantDB Columella to LRC). Retraining both model families on FACS labels yielded higher closed-set Macro-F1 (0.854 "
        "ResidualMLP, 0.879 LightGBM) on those expression-projected targets, kept ResidualMLP dual gates below +10 pp (+1.9 and "
        "+3.7 pp), and reduced LightGBM negative maximum raw logit's matched rejection gain from +23.5 pp to +13.6 pp while "
        "pushing deployment coverage MAD above 5.0 pp for both LightGBM (7.9 pp) and ResidualMLP 8+2 (5.3 pp)."
    )
    a("")
    a("| Label source & weights | Shared n | Agreement | Cohen's κ | MLP F1 | LGBM F1 | Matched-90% OOD gain vs. MLP MSP | Deployed MAD |")
    a("|---|---:|---:|---:|---:|---:|---|---|")
    a("| scPlantDB (CPU baseline) | 52,384 | 100.0% | 1.000 | 0.763 | 0.763 | MLP 8+2: +2.8 pp; LGBM: +23.5 pp | 2.4 / 3.0 pp |")
    a("| CellBlaster (shared origin) | 48,532 | 100.0% | 1.000 | 0.769 | 0.768 | Identical on shared cells | Non-independent |")
    a("| Shahan 2022 (3 reused libs) | 11,002 | 87.7% | 0.845 | 0.755 | 0.768 | Fixed-weight subset check | High-UMI subset |")
    a("| FACS (fixed scPlantDB weights) | 52,384 | 60.4% | 0.524 | 0.554 | 0.554 | MLP 8+2: +1.8 pp; LGBM: +16.1 pp | 2.8 / 5.5 pp |")
    a("| **FACS (retrained models)** | **52,384** | **60.4%** | **0.524** | **0.854** | **0.879** | **MLP 5+5/8+2: +1.9/+3.7; LGBM: +13.6 pp** | **5.3 / 7.9 pp (>5)** |")
    a("")
    a(
        "Controlled single-panel gene ablations and converged attributions further narrowed earlier v1 interpretations "
        "(Supplementary Figure S4, Supplementary Tables S5, S6, and S10). Organellar genes never entered the 2,000 training HVGs "
        "(0 in 33/33 splits) and ribosomal genes entered 0–27 HVGs, whereas protoplasting-induced genes entered 460–597 HVGs. "
        "Deleting protoplasting-induced genes outperformed all 10 HVG-matched random deletions across LogReg (+1.2 pp), the "
        "two-layer residual variant (+1.5 pp), and LightGBM (+0.9 pp), yet relative to full features only LightGBM gained (+0.4 pp) "
        "while LogReg (−0.9 pp) and three-seed MLP (−0.3 pp) declined, showing that removing protoplasting genes does not "
        "consistently improve cross-study transfer. Resolving MLP Integrated Gradients numerical residuals (Appendix A.1) updated "
        "6-AGI Endodermis marker enrichment from 6/12 to 7/12 significant BH-FDR tests without altering non-causal interpretation."
    )
    a("")
    a("### 4.5 Nine-Study Frozen-Protocol Validation and Amendment 1")
    a("")
    a(
        "Across the five held-out expansion studies (208,755 six-class cells, 28 primary rotations; Table 7, Figure 8, Supplementary "
        "Table S7), the pre-specified primary hypothesis comparing LightGBM negative maximum raw logit against calibrated "
        "ResidualMLP MSP was **unconfirmed**: three of four v1.0 thresholds passed, while the Endodermis absolute coverage gap "
        "exceeded the 2.0 pp upper bound. Matched unseen-tissue rejection rose by **+16.392 pp** (76.2% vs. 59.8%; 95% t-CI "
        f"[{k9['ci_c1'][0]:+.1f}, {k9['ci_c1'][1]:+.1f}]; positive in all 5/5 studies, +8.6 to +23.1 pp), selective risk changed "
        f"by **−0.240 pp** (95% t-CI [{k9['ci_c2'][0]:+.1f}, {k9['ci_c2'][1]:+.1f}]), and locked 8-inner-fold deployment MAD was "
        f"**4.640 pp** (95% t-CI [{k9['ci_c4'][0]:.1f}, {k9['ci_c4'][1]:.1f}]; deployed rejection 70.9% vs. 43.5%). However, "
        "across the 23 Endodermis-known rotations, the Endodermis absolute coverage gap increased by **+2.017 pp** (tissue-equal "
        f"primary; study-equal +2.062 pp, 95% t-CI [{k9['ci_c3_stu'][0]:+.1f}, {k9['ci_c3_stu'][1]:+.1f}]), exceeding the 2.0 pp "
        "limit. Post-hoc inspection showed that this excess did not stem from over-rejecting Endodermis cells: LightGBM accepted "
        f"> 90% of Endodermis cells in {k9['endo_lgb_gt90']}/23 rotations (mean {k9['endo_lgb_mean']:.1f}%, vs. "
        f"{k9['endo_mlp_gt90']}/23 and {k9['endo_mlp_mean']:.1f}% for ResidualMLP), widening the two-sided distance from 90%."
    )
    a("")
    a("![Figure 8: Nine-study per-study gains, two-order decomposition, and nine-study closed-set LODO Macro-F1](../figures/fig8_k9_validation.png)")
    a("")
    a("| Confirmatory criterion (5 expansion studies, 28 rotations) | Threshold | Observed | 95% t-CI (df = 4) | Status |")
    a("|---|---:|---:|---:|---|")
    a(f"| Matched-90% unseen-tissue rejection gain | ≥ +10.0 pp (≥ 4/5 pos.) | +16.392 pp (5/5) | [{k9['ci_c1'][0]:+.1f}, {k9['ci_c1'][1]:+.1f}] | Pass |")
    a(f"| Matched-90% known selective risk change | ≤ +1.0 pp | −0.240 pp | [{k9['ci_c2'][0]:+.1f}, {k9['ci_c2'][1]:+.1f}] | Pass |")
    a(f"| Matched-90% Endodermis abs. coverage gap Δ (23 rot.) | ≤ +2.0 pp | +2.017 pp | [{k9['ci_c3_stu'][0]:+.1f}, {k9['ci_c3_stu'][1]:+.1f}]* | **Fail (> 2.0)** |")
    a(f"| Locked 8-inner-fold deployment coverage MAD | ≤ 5.0 pp | 4.640 pp | [{k9['ci_c4'][0]:.1f}, {k9['ci_c4'][1]:.1f}] | Pass |")
    a(f"| Amendment 1: LGBM max-logit − LGBM MSP | > +3.0 pp | +4.875 pp (5/5) | [{k9['ci_a1'][0]:+.1f}, {k9['ci_a1'][1]:+.1f}] | Pass** |")
    a("| **Overall confirmatory verdict** | **All simultaneously** | **3/4 v1.0 (+ Amend. 1)** | — | **Unconfirmed** |")
    a("")
    a(
        "*Notes on Table 7:* \\* Study-level 95% t-CI around the study-equal Endodermis gap change (+2.062 pp; primary gate uses "
        "tissue-equal weighting across 23 Endodermis-known rotations). \\*\\* Amendment 1 met its +3.0 pp margin alone while the "
        "overall verdict remains unconfirmed."
    )
    a("")
    a(
        "The pre-unblinding Amendment 1 check measured **+4.875 pp** (positive in 5/5 studies, +0.4 to +8.7 pp; 95% t-CI "
        f"[{k9['ci_a1'][0]:+.1f}, {k9['ci_a1'][1]:+.1f}]), satisfying its +3.0 pp condition alone without altering the unconfirmed "
        "verdict. Descriptively decomposing the +16.4 pp total contrast across both factor orderings (Figure 8b) yielded +11.5 pp "
        "(model) plus +4.9 pp (score) when switching model first, versus +1.3 pp (score, using ResidualMLP negative maximum raw "
        "logit from Supplementary Table S8) plus +15.1 pp (model) when switching score first. Post-hoc inspection of Supplementary "
        "Table S8 reveals two critical qualifications: LightGBM calibrated MSP alone passed all four v1.0 thresholds (+11.5 pp "
        f"gain, −0.8 pp risk, +{k9['post_lgb_msp_c3']:.2f} pp tissue-equal Endodermis gap, 4.0 pp MAD)—meaning the max-logit "
        "score shift is what pushed the Endodermis gap past 2.0 pp—while ResidualMLP penultimate Mahalanobis distance reached "
        "75.9% matched rejection (nearly matching LightGBM's 76.2%, though still lower under locked deployment at 61.2% vs. "
        "70.9%). Consequently, the conclusion that model-family choice drives most of the gain applies specifically between MSP "
        "and negative maximum raw logit, not across all neural distance scorers."
    )
    a("")
    a(
        "Sensitivity analyses highlighted how close the Endodermis and MAD boundaries sit to sampling variation (Supplementary "
        "Table S7). Grouping the two shared-laboratory studies (Shahan and Nolan) into one laboratory cluster (K_cluster = 4) "
        f"passed all four v1.0 thresholds simultaneously (+15.470 pp gain, −0.242 pp risk, +1.702 pp Endodermis gap, 4.490 pp "
        f"MAD) as well as the Amendment 1 score-shift margin (+{k9['a1_lab_cluster']:.3f} pp), showing that the unconfirmed "
        "primary verdict is sensitive to equal-study versus laboratory-cluster weighting. Restricting to 10x studies (excluding "
        "Drop-seq Shulse) lowered the Endodermis gap to +1.673 pp (pass) but pushed deployment MAD to 5.265 pp (> 5.0 pp, fail). "
        "Within-study stratifications—which report rejection rates rather than the four-gate composite—showed consistent LightGBM "
        "gains across Shulse sucrose strata (1% sucrose 67.8%/70.5% vs. no-sucrose 70.4%/72.0%) and author COPILOT subsets "
        "(Shahan 74.2%/65.5%; Nolan 73.7%/57.2%)."
    )
    a("")
    a(
        "Evaluating the four original diagnostic studies inside the nine-study runs (24 paired rotations, training on 8 rather "
        "than 3 studies; Supplementary Table S8) separated training-cohort expansion from test-cohort differences. On the exact "
        "same four diagnostic studies, expanding training studies raised matched unseen-tissue rejection for ResidualMLP MSP "
        f"(30.7% → {100*float(se_old[('mlp11:msp_b','matched')]['unknown_reject']):.1f}%), ResidualMLP 8+2 "
        f"(33.5% → {100*float(se_old[('mlp11:8+2','matched')]['unknown_reject']):.1f}%, boosting its gain over MSP from +2.8 pp "
        f"to +{100*(float(se_old[('mlp11:8+2','matched')]['unknown_reject'])-float(se_old[('mlp11:msp_b','matched')]['unknown_reject'])):.1f} pp), "
        f"ResidualMLP Mahalanobis (45.4% → {100*float(se_old[('mlp11:mahal_mlp','matched')]['unknown_reject']):.1f}%), and "
        f"LightGBM negative maximum raw logit (54.2% → {100*float(se_old[('lightgbm:max_logit','matched')]['unknown_reject']):.1f}%). "
        "Thus, adding five training studies substantially improved unseen-tissue separation across every learner, while the "
        "further jump to 59.8%–76.2% on the expansion cohort reflects higher-depth atlas composition in the five newer studies. "
        "Closed-set LODO Macro-F1 across all nine studies rose correspondingly, with LightGBM leading or tying ResidualMLP in "
        "8/9 studies (0.763–0.894 on the diagnostic cohort and 0.884–0.938 on the four six-class expansion studies; Figure 8c, "
        "Supplementary Table S9)."
    )
    a("")
    a("## 5. Discussion and Limitations")
    a("")
    a(
        "Across both stages of this *Arabidopsis thaliana* root benchmark, broader training diversity substantially narrowed "
        "closed-set domain shift—lifting LightGBM LODO Macro-F1 on the four diagnostic studies from 0.764 mean (three training "
        "studies) to 0.763–0.894 (eight training studies) and reaching 0.884–0.938 on six-class expansion studies—yet reliable "
        "open-set deployment remained unsolved. Under the frozen nine-study protocol, LightGBM negative maximum raw logit "
        "delivered a consistent +16.4 pp unseen-tissue rejection gain with lower selective risk (−0.2 pp) and acceptable overall "
        "coverage deviation (4.640 pp), but breached the 2.0 pp Endodermis coverage-gap bound (+2.017 pp) by accepting 95.5% of "
        "Endodermis cells on average. Combined with its +20.9 pp false-rejection drift at 10% UMI thinning and deployment MAD "
        "breaches under 10x-only restriction (5.265 pp) and FACS retraining (7.9 pp), raw unnormalized logit cutoffs do not "
        "guarantee uniform class-level coverage across heterogeneous protocols."
    )
    a("")
    a(
        "Five limitations bound these conclusions. First, all findings apply specifically to *A. thaliana* root droplet scRNA-seq "
        "across six major tissues from public datasets and should not be extrapolated to other organs, nuclei assays, or species. "
        "Second, both LightGBM negative maximum raw logit (41.3% vs. 54.2%) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) "
        "rejected fewer bi-marginal count permutations than real unseen root tissues, showing that tissue separation does not "
        "guarantee rejection of structure-disrupted count profiles preserving marginal totals. Third, with only five expansion "
        "studies, 95% t-intervals for both Endodermis gap change ([−0.6, +4.7] pp) and deployment MAD ([1.9, 7.4] pp) straddle "
        "their pre-specified bounds, matching the fact that laboratory-cluster weighting passes all criteria while equal-study "
        "weighting fails by 0.017 pp. Fourth, label harmonization remains a major confounder: merging Columella and LRC into "
        "Root cap halved closed-set cross-study F1 drops, and independent FACS projections disagreed on 39.6% of cells; full "
        "five-class retraining and head-to-head comparison against dedicated scRNA-seq annotation tools (such as SingleR, "
        "CellTypist, or scPlantAnnotate) remain important next steps. Fifth, while LightGBM and convex logistic regression are "
        "deterministic given fixed inputs, ResidualMLP used a single fixed initialization seed in the nine-study run (three-seed "
        f"four-study LODO SD was {d['gpu_3seed_sd_pp']} pp), and all nine-study fits ran on one target workstation; cross-host "
        "numerical sensitivity diagnostics are recorded in Appendix A.1."
    )
    a("")
    a("## 6. Declarations")
    a("")
    a(
        "**Data availability.** All underlying *A. thaliana* scRNA-seq and sorted-lineage datasets are publicly available from "
        "NCBI SRA/GEO (diagnostic studies: SRP171040 / GSE123013, SRP173393 / GSE123818, SRP182008 / PRJNA517021, SRP235541 / "
        "GSE141730; expansion studies: SRP166333 / GSE121619, SRP169576 / GSE122687, SRP267870 / GSE152766, SRP285817 / "
        "GSE158761, SRP394711 / GSE212230; leaf control: SRP307169 / GSE167135; FACS bulk references: PRJNA323955 and GSE7631), "
        "with harmonized H5AD matrices distributed via scPlantDB (https://biobigdata.nju.edu.cn/scplantdb) [He et al., 2024] and "
        "CellBlaster metadata via Zenodo (https://doi.org/10.5281/zenodo.19347241) [Du, 2026]. No raw count matrices, model "
        "weights, or cell-level third-party annotations are redistributed."
    )
    a("")
    a(
        "**Code availability and prior archive.** Analysis code, aggregate summary tables, deterministic figure and report build "
        "scripts, verification tests, the locally SHA-256-frozen nine-study protocol (which does not carry an independent "
        "third-party timestamp), and the pre-unblinding RFC 3161-timestamped Amendment 1 archive (whose manifest also locks the "
        "v1.0 protocol digest) are publicly available under the MIT License at https://github.com/Mu0531/RootCellAI (release tag "
        "`v2.0.0`; prior `original-release` tag preserved). The prior version 1 preprint (*Cross-Study Calibration and "
        "Cell-Type-Specific Reliability of Plant Single-Cell Annotation*) is archived on Research Square "
        "(https://doi.org/10.21203/rs.3.rs-12240588/v1) and Zenodo (https://doi.org/10.5281/zenodo.25632035); the `v2.0.0` "
        "archival snapshot is submitted concurrently to Zenodo."
    )
    a("")
    a("**Funding.** This research received no external funding.")
    a("")
    a("**Competing interests.** The author declares no competing interests.")
    a("")
    a("## References")
    a("")
    for idx, (_, ref_txt) in enumerate(REFERENCES, start=1):
        a(f"{idx}. {ref_txt.replace('--', '–')}")
    a("")
    a("---")
    a("")
    a("## Appendix A. Supplementary Technical Notes, Figures, and Tables")
    a("")
    a("### A.1 Technical, Provenance, and Verification Notes")
    a("")
    a(
        "- **Weight provenance and HVG tie-boundary audit (K = 4):** Closed-set Tables 2 and S1–S2 retain the original K = 4 "
        "deterministic GPU baseline weights (3-seed ResidualMLP LODO F1 SD 0.26 pp). All K = 4 leave-one-tissue OOD, permutation, "
        "leaf, UMI-thinning, FACS-retraining, and converged attribution experiments use deterministic CPU-retrained ResidualMLP "
        "weights (outer-LODO Macro-F1: 0.7086, 0.7151, 0.7405, 0.8869; mean 0.7628, within 1.0 pp of the 3-seed GPU reference in "
        "4/4 studies). Auditing cohort sum-of-squares against Scanpy Welford variance accumulation across 100 closed-set and "
        "leave-tissue training splits verified 2,000/2,000 identical HVGs in 96/100 splits and a single tie-boundary swap "
        "(1,999/2,000 shared HVGs, 100% identical standardization on shared genes) in 4/100 splits."
    )
    a(
        "- **Frozen K = 9 protocol, Amendment 1 cryptographic timestamps, and execution environment:** The v1.0 protocol "
        "(`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 "
        f"`{ctx['prereg_md_sha']}`; 15-file archive `RootCellAI_v2_PREREG_v1.0_EN.zip`, SHA-256 `{ctx['prereg_zip_sha']}`) "
        "was frozen locally prior to outer-fold evaluation without a third-party timestamp. At fold 113 of 277 (216 inner + 52 "
        "outer + 9 closed splits × 3 models = 831 fits), prior to unblinding any expansion-cohort outer evaluation, Amendment 1 "
        "received a DigiCert RFC 3161 timestamp (`2026-12-30 20:28:55 UTC+8` / `12:28:55 UTC`; archive "
        f"`preregistration/amendment1/amendment1_bundle.zip`, SHA-256 `{ctx['a1_zip_sha']}`), locking `AMENDMENT_1_2026-12-30.md`, "
        "`amendment1_check.py`, the v1.0 protocol files, and run `identity.json` (which records the SHA-256 of `sparse64.cu`). "
        "All 831 fits ran in a single deterministic process on an AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU workstation "
        "(CPU LightGBM with 48-column histogram panels concurrently with GPU ResidualMLP and blocked float64 L-BFGS-B LogReg via "
        "`sparse64.cu`) after passing a 53/53 forward-versus-reversed blind bitwise parity check on SRP171040 ↔ SRP173393."
    )
    a(
        "- **Cross-host numerical diagnostics (CPU vs. RTX 5060 GPU):** On the blind AB inner fold (202,079 train, 28,381 query "
        "cells), L-BFGS LogReg optimized the same C = 1.0 objective to gtol < 10⁻⁴ (9.61 × 10⁻⁵ vs. 9.82 × 10⁻⁵; 99.32% class "
        "agreement, max-logit Spearman 0.9998), with stopping-point differences shifting raw logits up to 7.28 (median "
        "uncalibrated MSP diff 1.32 × 10⁻⁶, P95 3.50 pp, max 25.95 pp). For secondary ResidualMLP Mahalanobis (pooled "
        "within-class covariance with n − 5 denominator and symmetric pseudoinverse rcond = 10⁻¹²), inverting the near-singular "
        "covariance matrix amplified floating-point differences (precision matrix max diff 314.78, query distance Spearman 0.9416, "
        "median relative diff 11.28%)."
    )
    a(
        "- **Integrated Gradients numerical convergence and ablation counts:** Along zero-baseline paths across 4,879 Endodermis "
        "cells, α ≤ 0.01 carried 71.5% of Endodermis-logit variation near the first LayerNorm, causing 64-step uniform float32 "
        "midpoint residuals to reach P95 = 0.6722 (3,814/4,879 ≥ 5%). Applying α = t⁴ (dα = 4t³ dt) with 256-point composite "
        "Gauss–Legendre float64 quadrature lowered ResidualMLP zero-baseline P95 to 2.17 × 10⁻¹⁵ (0/4,879 ≥ 5%; native float32 "
        "endpoints 3.81 × 10⁻⁷). Switching to 50 stratified real training references per fold (243,950 paths per MLP; 487,900 "
        "across ResidualMLP and the two-layer variant) lowered α ≤ 0.01 variation to 0.39% (baseline effect) with path P95 "
        "9.52 × 10⁻¹⁶, Spearman ρ = 0.915 (absolute) and 0.601 (signed), and 40/50 Top-50 overlap. Controlled ablations comprised "
        "756 single-category fits, 120 HVG-matched random control fits, and 16 three-seed MLP fits; FACS retraining comprised "
        "200 fits (4 closed + 96 leave-tissue per model)."
    )
    a("")
    a("### A.2 Supplementary Figures")
    a("")
    a("![Supplementary Figure S1: LightGBM four-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)")
    a("")
    a("![Supplementary Figure S2: Descriptive 6-locus suberin-panel Endodermis counts](../figures/figS2_suberin_subgroup.png)")
    a("")
    a("![Supplementary Figure S3: Threshold-transfer cell shifts vs. 90% equal-budget swaps](../figures/figS3_threshold_switches.png)")
    a("")
    a("![Supplementary Figure S4: Converged MLP Integrated Gradients and single-panel gene ablations (three-seed MLP protoplasting ablation mean −0.26 pp)](../figures/figS4_ig_ablation.png)")
    a("")
    a("### A.3 Supplementary Tables")
    a("")
    a("#### Supplementary Table S1. Four-Study Closed-Set Classification Summary")
    a("")
    a("| Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random Endo AP | LODO Endo AP |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    scope_lbl = {**{s: s for s in STUDIES}, "equal_mean": "4-study mean", "pooled": "Pooled"}
    for scope in (*STUDIES, "equal_mean", "pooled"):
        for m_key in ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_20261223", "mlp_20261224", "mlp_ens"):
            r = d["g2_s"][(scope, m_key)]
            a(
                f"| {scope_lbl[scope]} | {MODEL_DISPLAY[m_key]} | {fmt(r['random_f1'], 3)} | {fmt(r['lodo_f1'], 3)} | "
                f"{fmt(r['delta_f1'], 3, signed=True)} | {fmt(r['random_ba'], 3)} | {fmt(r['lodo_ba'], 3)} | "
                f"{fmt(r['random_mcc'], 3)} | {fmt(r['lodo_mcc'], 3)} | {fmt(r['random_ap'], 3)} | {fmt(r['lodo_ap'], 3)} |"
            )
    a("")
    a("#### Supplementary Table S2. Four-Study Equal-Mean Calibration and Threshold Transfer")
    a("")
    a("| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage | |c−90%| (pp) | Risk | Endo Acc. | Endo Gap (pp) | Endo Recall |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    state_names = {"U": "Uncalibrated", "A": "In-domain", "B": "Held-out-study"}
    for m_key in ("logreg", "lgbm", "mlp_20261222", "mlp_ens"):
        for st_code in ("U", "A", "B"):
            def _g3v(tbl: str, met: str, pol: str = "") -> float:
                crit = {"table": tbl, "model": m_key, "state": st_code, "metric": met}
                if pol:
                    crit["policy"] = pol
                return float(find_one(ctx["g3_sum"], f"{m_key} {st_code} {met}", **crit)["mean"])

            a(
                f"| {MODEL_DISPLAY[m_key]} | {state_names[st_code]} | {_g3v('calibration', 'T'):.2f} & {_g3v('calibration', 'tau'):.2f} | "
                if False else
                f"| {MODEL_DISPLAY[m_key]} | {state_names[st_code]} | {_g3v('calibration', 'T'):.2f} | {_g3v('calibration', 'tau'):.2f} | "
                f"{_g3v('calibration', 'nll'):.2f} | {_g3v('calibration', 'brier'):.2f} | {_g3v('calibration', 'ece'):.3f} | "
                f"{_g3v('calibration', 'aurc'):.3f} | {_g3v('selective', 'c', 'locked'):.3f} | "
                f"{fmt_pp(_g3v('selective', 'deviation', 'locked'))} | {_g3v('selective', 'risk', 'locked'):.3f} | "
                f"{_g3v('selective', 'C_endo', 'locked'):.3f} | {fmt_pp(_g3v('selective', 'gap', 'locked'), signed=True)} | "
                f"{_g3v('selective', 'R_endo', 'locked'):.3f} |"
            )
    a("")
    a("#### Supplementary Table S3. Complete 2×2 Embedding × Normalization Distance Grid (K = 4)")
    a("")
    a("| Model | Representation & Norm | Budget | AUROC | Match Rej. (%) | Match Δ (pp) | Dep. Cov. (%) | Dep. Rej. (%) | Dep. Δ (pp) |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|")
    mod_s3 = {"mlp11": "ResidualMLP", "mlp16": "2-layer residual variant"}
    view_s3 = {"mlp_l2": "MLP 128D L2", "mlp_raw": "MLP 128D Raw", "pca_l2": "PCA50 L2", "pca_raw": "PCA50 Raw"}
    for r in ctx["v2_grid"]:
        if r["axis"] == "study_mean" and r["value"] == "all":
            b_lbl = {"0": "0+10 (kNN only)", "5": "5+5 dual gate", "8": "8+2 dual gate"}[r["budget"]]
            a(
                f"| {mod_s3.get(r['model'], r['model'])} | {view_s3.get(r['view'], r['view'])} | {b_lbl} | {fmt(r['auroc'], 3)} | "
                f"{fmt_pct(r['matched_unknown_reject'], 1)} | {fmt_pp_raw(r['matched_rejection_gain_pp'], 1)} | "
                f"{fmt_pct(r['deployed_coverage'], 1)} | {fmt_pct(r['deployed_unknown_reject'], 1)} | {fmt_pp_raw(r['deployed_rejection_gain_pp'], 1)} |"
            )
    a("")
    a("#### Supplementary Table S4. GSE167135 Per-Library Depth Confounding")
    a("")
    a("| Leaf Cell Type | Library (Reporter) | Cells n | Med. UMI | Med. AGIs | Detected AGIs (M/D %) | MLP MSP (M/D %) | LGBM MSP (M/D %) | LGBM max-logit (M/D %) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    leaf_lookup = {(r["model"], r["score"], r["control"], r["library"]): r for r in ctx["v2_leaf_lib"]}
    for ctrl in ("Mesophyll", "Leaf guard cell"):
        for lib in ("SRX10136411", "SRX10136412", "SRX10136413", "SRX10136414"):
            rd = leaf_lookup[("mlp11", "detected", ctrl, lib)]
            rm = leaf_lookup[("mlp11", "msp_b", ctrl, lib)]
            rl_msp = leaf_lookup[("lightgbm", "msp_b", ctrl, lib)]
            rl_mx = leaf_lookup[("lightgbm", "max_logit", ctrl, lib)]
            a(
                f"| {ctrl} | {lib} ({rd['reporter']}) | {int(rd['cells_n']):,} | {float(rd['umi_median']):.0f} | "
                f"{float(rd['detected_agi_median']):.0f} | "
                f"{fmt_pct(rd['matched_unknown_reject'], 1)} / {fmt_pct(rd['deployed_unknown_reject'], 1)} | "
                f"{fmt_pct(rm['matched_unknown_reject'], 1)} / {fmt_pct(rm['deployed_unknown_reject'], 1)} | "
                f"{fmt_pct(rl_msp['matched_unknown_reject'], 1)} / {fmt_pct(rl_msp['deployed_unknown_reject'], 1)} | "
                f"{fmt_pct(rl_mx['matched_unknown_reject'], 1)} / {fmt_pct(rl_mx['deployed_unknown_reject'], 1)} |"
            )
    a("")
    a("#### Supplementary Table S5. Integrated Gradients Quadrature Convergence")
    a("")
    a("| Model | Baseline & Quadrature Rule | Count | Protocol Med. | Protocol P95 | Raw P95 | ≥ 5% |")
    a("|---|---|---:|---:|---:|---:|---:|")
    mod_name_ig = {"mlp11": "ResidualMLP", "mlp16": "2-layer residual variant"}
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
                a(f"| {mod_name_ig[mod]} | {ig_rule_md.get(r['method'], r['method'])} | {int(r['n']):,} | {float(r['protocol_median']):.2e} | {float(r['protocol_p95']):.2e} | {float(r['unfloored_p95']):.2e} | {int(r['above_5pct']):,} |")
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(f"| {mod_name_ig[mod]} | {ig_lvl_md.get(r['level'], r['level'])} | {int(r['n']):,} | {float(r['protocol_median']):.2e} | {float(r['protocol_p95']):.2e} | {float(r['unfloored_p95']):.2e} | {int(r['above_5pct']):,} |")
    a("")
    a("#### Supplementary Table S6. Positive Top-50 Endodermis Marker Enrichment (12 BH-FDR Tests)")
    a("")
    a("| Study | Model | M / N | 64-pt uniform (x/50, q, Sig.) | 256-pt Zero (x/50, AGIs, q, Sig.) | 256-pt 50-Real-Ref (x/50, AGIs, q, Sig.) |")
    a("|---|---|---:|---|---|---|")
    for r in ctx["v2_enr_s4"]:
        m_disp = {"logreg": "LogReg", "lgbm": "LightGBM", "mlp11": "ResidualMLP"}[r["model"]]
        z_agis = "None" if r["v2_zero256_loci"] == "NA" else r["v2_zero256_loci"].replace("|", ", ")
        r_agis = "None" if r["v2_real50_loci"] == "NA" else r["v2_real50_loci"].replace("|", ", ")
        a(
            f"| {r['study']} | {m_disp} | {r['M']}/{r['N']} | {r['v121_x']}/50 (q={float(r['v121_q']):.3g}, {'Yes' if r['v121_sig']=='1' else 'No'}) | "
            f"{r['v2_zero256_x']}/50 ({z_agis}; q={float(r['v2_zero256_q']):.3g}, {'Yes' if r['v2_zero256_sig']=='1' else 'No'}) | "
            f"{r['v2_real50_x']}/50 ({r_agis}; q={float(r['v2_real50_q']):.3g}, {'Yes' if r['v2_real50_sig']=='1' else 'No'}) |"
        )
    a("")
    a("#### Supplementary Table S7. Nine-Study Per-Study Primary Contrasts, Amendment 1, and Sensitivity Analyses")
    a("")
    a("| Study / Sensitivity Analysis | Matched Gain Δ (pp) | Amend. 1 Δ (pp) | Risk Δ (pp) | Endo Gap Δ (pp) | Deployed MAD (pp) |")
    a("|---|---:|---:|---:|---:|---:|")
    for s in S_NEW:
        a(
            f"| {STUDY_SHORT[s]} | {fmt_pp_raw(k9['ps_tot'][s], 3)} | {fmt_pp_raw(k9['ps_o1_sco'][s], 3)} | "
            f"{fmt_pp_raw(sc_new[(s, 'matched')]['risk'], 3)} | {fmt_pp_raw(sc_new[(s, 'matched')]['gap'], 3)} | "
            f"{100.0 * float(bs_new[(s, 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f} |"
        )
    a(
        f"| **Primary 5-study mean (28 rot.)** | **{fmt_pp_raw(dec['rejection_improvement_pp'], 3)}** | "
        f"**{fmt_pp_raw(a1['difference_pp'], 3)}** | **{fmt_pp_raw(dec['risk_delta_pp'], 3)}** | "
        f"**{fmt_pp_raw(dec['gap_delta_pp'], 3)}** | **{float(dec['locked_mad_pp']):.3f}** |"
    )
    a(
        f"| Sensitivity 1: Lab clusters (K_cluster = 4; all pass) | {fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3)} | "
        f"{fmt_pp_raw(k9['a1_lab_cluster'], 3)} | {fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3)} | "
        f"{fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3)} | {float(sens['laboratory_clusters']['locked_mad_pp']):.3f} |"
    )
    a(
        f"| Sensitivity 2: 10x-only (excl. Shulse; MAD > 5) | {fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3)} | — | "
        f"{fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3)} | {fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3)} | "
        f"{float(sens['ten_x_only']['locked_mad_pp']):.3f} |"
    )
    a("")
    a("#### Supplementary Table S8. Nine-Study All 21 Model × Scorer Combinations on Expansion Cohort (and Diagnostic Cohort Paired Means)")
    a("")
    a("| Model & Scorer | AUROC | Exp. Match Rej. (%) | Exp. Risk (%) | Exp. Endo Gap (%) | Exp. Dep. Cov. (%) | Exp. MAD (pp) | Exp. Dep. Rej. (%) | Diag. Match Rej. (%) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    k9_mod_lbl = {"lightgbm": "LightGBM", "logreg": "LogReg", "mlp11": "ResidualMLP"}
    k9_sco_lbl = {
        "detected": "Detected AGIs (trivial)",
        "energy": "−logsumexp energy",
        "entropy": "Shannon entropy",
        "fraction": "Expression fraction (trivial)",
        "max_logit": "−max(raw_logits)",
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
        disp = f"{k9_mod_lbl.get(m_part, m_part)} — {k9_sco_lbl.get(s_part, s_part)}"
        a(
            f"| {disp} | {float(rm['auroc']):.3f} | {fmt_pct(rm['unknown_reject'], 1)} | {fmt_pct(rm['risk'], 1)} | "
            f"{fmt_pct(rm['gap'], 1)} | {fmt_pct(rd['coverage'], 1)} | {100.0 * float(rd['abs_miss']):.1f} | "
            f"{fmt_pct(rd['unknown_reject'], 1)} | {fmt_pct(ro['unknown_reject'], 1)} |"
        )
    a("")
    a("#### Supplementary Table S9. Nine-Study Closed-Set LODO Macro-F1 (8 Training Studies per Fold)")
    a("")
    a("| Study (Cohort) | Cells n | ResidualMLP F1 | LightGBM F1 | LogReg F1 | Note |")
    a("|---|---:|---:|---:|---:|---|")
    for s in ALL_K9:
        coh = "Diagnostic" if s in STUDIES else "Expansion"
        rm, rl, rg = cl_all[(s, "mlp11")], cl_all[(s, "lightgbm")], cl_all[(s, "logreg")]
        note = f"4 present classes: {float(rm['macro_F1_present']):.3f} / {float(rl['macro_F1_present']):.3f} / {float(rg['macro_F1_present']):.3f}" if s == "SRP166333" else "6 classes"
        a(f"| {STUDY_SHORT[s]} ({coh}) | {int(rm['n']):,} | {float(rm['macro_F1']):.3f} | {float(rl['macro_F1']):.3f} | {float(rg['macro_F1']):.3f} | {note} |")
    a("")
    a("#### Supplementary Table S10. Single-Panel Gene Ablations and HVG-Matched Random Controls (K = 4 LODO)")
    a("")
    a("| Model | Full F1 | Del. Organellar Δ (pp) | Del. Ribosomal Δ (pp) | Del. Protoplasting Δ (pp) | HVG-Matched Rand. (pp) | Prot. − Rand. (Rank) | > Full & Rand. |")
    a("|---|---:|---|---|---|---|---|---|")
    for r in d["ab_rows"]:
        a(f"| {r['model']} | {r['full']} | {r['del_b']} | {r['del_c']} | {r['del_d']} | {r['a1_rand']} | {r['d_vs_a1']} | {r['both_pos']} |")
    a("")
    a("## Appendix B. Version Changes from v1")
    a("")
    a(
        "Relative to version 1 (*Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation*; "
        "Research Square DOI 10.21203/rs.3.rs-12240588/v1; Zenodo DOI 10.5281/zenodo.25632035; GitHub tag `original-release`), "
        "version 2.0.0 adds the 24-rotation unseen-tissue rejection benchmark, positive controls, UMI thinning, multi-source label "
        "audits with FACS retraining, and the nine-study frozen-protocol validation with pre-unblinding Amendment 1, while "
        "correcting three v1 methodological interpretations (single-panel HVG-matched gene ablations, descriptive-only suberin "
        "counts, and converged float64 MLP Integrated Gradients updating marker enrichment from 6/12 to 7/12)."
    )

    return "\n".join(lines) + "\n"


def render_latex(ctx: dict[str, object], d: dict[str, object]) -> str:
    k9 = d["k9"]
    dec = k9["dec"]
    a1 = k9["a1"]
    sens = k9["sens"]
    se_new = k9["se_new"]
    se_old = k9["se_old"]
    bs_new = k9["bs_new"]
    sc_new = k9["sc_new"]
    cl_all = k9["cl_all"]
    rc5 = d["rc5"]

    L: list[str] = []
    a = L.append

    a(r"\documentclass[10pt,letterpaper]{article}")
    a(r"\usepackage[letterpaper,left=0.68in,right=0.68in,top=0.56in,bottom=0.58in]{geometry}")
    a(r"\usepackage{amsmath}")
    a(r"\DeclareMathSizes{9}{9}{7}{5}")
    a(r"\DeclareMathSizes{8}{8}{7}{5}")
    a(r"\usepackage{graphicx}")
    a(r"\usepackage{booktabs}")
    a(r"\usepackage{array}")
    a(r"\usepackage{xcolor}")
    a(r"\usepackage{caption}")
    a(r"\usepackage{enumitem}")
    a(r"\def\UrlBreaks{\do\/\do-\do.\do\_}")
    a(
        r"\usepackage[hidelinks,"
        rf"pdftitle={{{MANUSCRIPT_TITLE}}},"
        r"pdfauthor={Mu Liang},"
        r"pdfsubject={RootCellAI Benchmark Technical Report v2.0.0},"
        r"pdfkeywords={Arabidopsis thaliana root, scRNA-seq, cross-study generalization, calibration, out-of-distribution rejection, frozen evaluation protocol}"
        r"]{hyperref}"
    )
    a(r"\captionsetup{font=footnotesize,labelfont=bf,skip=3pt}")
    a(r"\linespread{0.965}\selectfont")
    a(r"\setlength{\parskip}{2.6pt}")
    a(r"\setlength{\parindent}{0pt}")
    a(r"\setlength{\emergencystretch}{2.2em}")
    a(r"\setlength{\textfloatsep}{6pt plus 2pt minus 2pt}")
    a(r"\setlength{\floatsep}{5pt plus 2pt minus 2pt}")
    a(r"\setlength{\intextsep}{5pt plus 2pt minus 2pt}")
    a(r"\renewcommand{\topfraction}{0.95}")
    a(r"\renewcommand{\bottomfraction}{0.90}")
    a(r"\renewcommand{\textfraction}{0.04}")
    a(r"\renewcommand{\floatpagefraction}{0.88}")
    a(r"\setcounter{topnumber}{2}")
    a(r"\setcounter{bottomnumber}{2}")
    a(r"\setcounter{totalnumber}{3}")
    a(r"\makeatletter")
    a(r"\renewcommand\section{\@startsection{section}{1}{\z@}{-7.5pt plus -1.5pt minus -1pt}{2.8pt}{\large\bfseries}}")
    a(r"\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-5.5pt plus -1pt minus -1pt}{2.0pt}{\normalsize\bfseries}}")
    a(r"\makeatother")
    a(r"\begin{document}")
    a(r"\font\titlebi=" + '"' + r"[lmroman12-bold]:mapping=tex-text;slant=0.18" + '"' + r" at 14.4pt")
    a("")

    # Front page matching v1 preprint layout
    a(r"{\raggedright\Large\bfseries " + MANUSCRIPT_TITLE_TEX + r"\par}")
    a(r"\vspace{5pt}")
    a(r"{\normalsize\textbf{Mu Liang}\textsuperscript{1,*}\par}")
    a(r"\vspace{2pt}")
    a(r"{\small\textsuperscript{1}Independent Researcher, Beijing, China\par}")
    a(r"{\small\textsuperscript{*}Correspondence: \href{mailto:mu@stillmargin.com}{mu@stillmargin.com} \quad|\quad ORCID: \href{https://orcid.org/0009-0009-6996-8611}{0009-0009-6996-8611}\par}")
    a(r"\vspace{5pt}\hrule\vspace{6pt}")

    # Abstract & Keywords
    abs_tex = tex_escape(render_abstract_plain(d))
    abs_tex = abs_tex.replace("Arabidopsis thaliana", r"\textit{Arabidopsis thaliana}")
    abs_tex = abs_tex.replace("A. thaliana", r"\textit{A.\ thaliana}")
    a(rf"\noindent\small\textbf{{Abstract.}} {abs_tex}")
    a(r"\par\vspace{5pt}")
    a(r"\noindent\small\textbf{Keywords:} \textit{Arabidopsis thaliana} root; single-cell RNA sequencing; cross-study generalization; calibration; out-of-distribution rejection; frozen evaluation protocol")
    a(r"\par\vspace{6pt}\hrule\vspace{6pt}\normalsize")

    # Section 1
    a(r"\section{Introduction}")
    a(
        r"Transferring single-cell transcriptomic classifiers across independent plant biology laboratories exposes models "
        r"to simultaneous shifts in protoplast dissociation, developmental sampling, reporter backgrounds, sequencing depth, "
        r"and reference annotation granularity \cite{Denyer2019,Shahan2022,He2024,Eekhout2026}. Although supervised "
        r"classifiers and plant-specific transformer architectures perform strongly under within-study cross-validation "
        r"\cite{Abdelaal2019,Lu2026}, recent cross-domain benchmarking of plant scRNA-seq foundation models on stress "
        r"prediction documented 20--30 AUROC drops across unseen experimental protocols \cite{FernandezBurda2026}. Reliable "
        r"cross-study deployment in \textit{Arabidopsis thaliana} root scRNA-seq therefore demands four properties beyond "
        r"random-split accuracy: stable closed-set transfer across laboratories, transferable probability calibration and "
        r"selective acceptance cutoffs \cite{Guo2017,Yu2022,Jones2021,Rabanser2025}, reliable rejection of unmodeled root "
        r"tissues \cite{Hendrycks2017,Khatri2022,LopezDeCastro2025,Corbetta2026} (where \cite{Corbetta2026} constrains "
        r"conformal sets using cell-type ontology graphs), and robustness to reference-label provenance and sequencing depth."
    )
    a("")
    a(
        r"We conducted a two-stage benchmark restricted to \textit{A.\ thaliana} root droplet scRNA-seq. In Stage~1, four "
        r"diagnostic studies characterize closed-set generalization, 90\%-target threshold transfer, leave-one-tissue "
        r"unseen-tissue rejection, synthetic count permutations, external leaf controls \cite{LopezAnido2021}, UMI thinning, "
        r"multi-source label concordance \cite{Du2026,Shahan2022} with independent FACS-reference retraining "
        r"\cite{Li2016,Gifford2008}, single-panel gene ablations, and feature attributions. In Stage~2, we froze a "
        r"nine-study evaluation protocol before fitting any outer-test model on five additional \textit{A.\ thaliana} root "
        r"studies to test whether exploratory LightGBM negative maximum raw logit \cite{Ke2017,Hendrycks2022} outperforms "
        r"calibrated ResidualMLP maximum softmax probability across unseen laboratories."
    )

    # Section 2
    a(r"\section{Cohorts and Screening}")
    a(r"\subsection{Four-Study Diagnostic Cohort}")
    a(
        r"Four untreated wild-type and approved developmental-reporter \textit{A.\ thaliana} root studies from scPlantDB "
        r"\cite{He2024} formed the diagnostic cohort (Table~\ref{tab:cohort}, Figure~\ref{fig:fig1}): Ryu et al.\ "
        r"\cite{Ryu2019} (SRP171040), Denyer et al.\ \cite{Denyer2019} (SRP173393), Zhang et al.\ \cite{Zhang2019} "
        r"(SRP182008), and Wendrich et al.\ \cite{Wendrich2020} (SRP235541), comprising 9 physical wild-type/reporter "
        r"libraries. A fifth screened root dataset (SRP330542 \cite{Graeff2021}) contained only brassinosteroid receptor "
        r"triple mutant (\texttt{bri\_TRIPLE}) and transgenic rescue (\texttt{bri\_T-RESCUE}) lines without untreated "
        r"wild-type controls and was excluded before modeling. Deduplicating composite cell keys, removing mutant libraries "
        r"(rhd6, gl2, shr-3), and applying conservative quality control ($\geq 200$ detected genes, $>0$ UMI) on 32,241 "
        r"shared AGI loci retained 60,324 cells."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.8pt}")
    a(r"\caption{Four-study \textit{A.\ thaliana} root diagnostic cohort (9 admitted libraries, 32,241 shared AGI loci) and descriptive suberin counts.}\label{tab:cohort}")
    a(r"\begin{tabular}{@{}llrrrrrr@{}}\toprule")
    a(r"Study & Publication & Raw rows & Closed $n$ & Outside $n$ & Endodermis (\%) & LODO train $N$ & Suberin $+ / -$ \\\midrule")
    for r in d["t1_rows"]:
        a(f"{r['study']} & {tex_escape(r['author'])} & {r['h5ad']} & {r['closed']} & {r['outside']} & {r['endo_n']} ({tex_escape(r['endo_pct'])}) & {r['lodo_train']} & {r['suberin']} \\\\")
    a(r"\midrule\textbf{Total (4 studies)} & \textbf{9 admitted libraries} & \textbf{88,520} & \textbf{52,384} & \textbf{7,940} & \textbf{4,879 (9.3\%)} & --- & \textbf{90 / 4,789} \\")
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.96\textwidth]{../figures/fig1_cohort_splits.pdf}")
    a(r"\caption{\textbf{Diagnostic cohort filtering, tissue composition, and outer LODO split sizes.} (a) Filtering of 88,520 scPlantDB rows into 52,384 closed-set six-tissue cells and 7,940 outside-closed-set cells (Unassigned corresponds to the raw scPlantDB label ``Unknow''; 32,241 shared AGI loci). (b) Per-study tissue proportions with Endodermis cell counts and shares. (c) Outer leave-one-study-out training and held-out pool sizes (minimum 2,649 training Endodermis cells).}\label{fig:fig1}\end{figure}")
    a("")

    a(
        r"Ontology harmonization separated those 60,324 cells into 52,384 closed-set cells spanning six universally "
        r"represented root tissues (Columella, Cortex, Endodermis, Epidermis, lateral root cap [LRC], and Stele) and 7,940 "
        r"outside-closed-set cells. Because 96.8\% of outside cells represent cell-cycle phases, meristematic progenitors, "
        r"unassigned clusters, or unresolved parent Root cap labels rather than distinct mature tissues, they cannot serve "
        r"as a clean unseen-tissue benchmark. Descriptive counts for the 6-locus suberin-associated Endodermis panel "
        r"\cite{Serra2022} ($\geq 2$ detected loci) were 3, 0, 84, and 3 across the four studies (Supplementary "
        r"Figure~\ref{fig:figs2}); because only one study reached the 50-cell support floor, suberin subgroup modeling was "
        r"not performed and no causal protoplasting claim is drawn."
    )

    a(r"\subsection{Nine-Study Expansion Screening and Overlap Audit}")
    a(
        r"Auditing all 14 \textit{A.\ thaliana} root entries in scPlantDB's 30-entry catalog admitted five additional "
        r"wild-type droplet studies alongside the four diagnostic studies and excluded five ineligible entries (SRP330542 BR "
        r"receptor mutant/rescue, two single-nucleus/ATAC datasets SRP273996 and SRP285040, and two non-wild-type inducible "
        r"or phloem-sorted reporter datasets SRP148288 and SRP332285). The five expansion studies are Jean-Baptiste et al.\ "
        r"\cite{JeanBaptiste2019} (SRP166333; 2 libraries, 10,668 six-class cells across 4 annotated classes lacking Columella "
        r"and LRC), Shulse et al.\ \cite{Shulse2019} (SRP169576; Drop-seq, 10 libraries, 22,747 cells, including 1\% sucrose "
        r"libraries A--C alongside no-sucrose libraries D--J tracked in stratification), Shahan et al.\ \cite{Shahan2022} "
        r"(SRP267870; 13 fresh wild-type atlas libraries, 115,344 cells), Gala et al.\ \cite{Gala2021} (SRP285817; 2 unbent "
        r"00~h control libraries, 5,575 cells), and Nolan et al.\ \cite{Nolan2023} (SRP394711; 4 untreated control libraries, "
        r"54,421 cells). Perturbation, heat-shock, bulk, bent-root, mutant, and reused libraries were excluded before modeling."
    )
    a("")
    a(
        r"Explicit provenance checks excluded three Shahan libraries reusing diagnostic runs (pp1 from Ryu; dc1 and dc2 from "
        r"Denyer) and one Nolan library reusing Shahan's sc\_1. Across all 36 study pairs and all 780 admitted physical-library "
        r"pairs (40 admitted libraries: 9 diagnostic and 31 expansion; 279 cross-cohort pairs)---as well as all 903 "
        r"pre-filtering library pairs including the 3 excluded diagnostic mutant libraries (12 diagnostic and 31 expansion; 372 "
        r"cross-cohort pairs)---automated accession and raw count-profile checks verified zero identifier or expression-profile "
        r"overlap. The admitted nine-study cohort contains 261,139 six-class cells (208,755 in the five expansion studies) "
        r"sharing 30,766 expressed AGI loci across all nine studies on the fixed 32,241-AGI axis (1,475 loci are absent in "
        r"Drop-seq Shulse and had zero overlap with training HVGs in all Shulse fits)."
    )

    # Section 3
    a(r"\section{Methods}")
    a(r"\subsection{Splits, Preprocessing, Classifiers, and Calibration}")
    a(
        r"In the four-study closed-set benchmark, we compared 5-fold pooled stratified random splits (stratified jointly by "
        r"study and cell type across all four studies) against leave-one-study-out (LODO) evaluation holding out one entire "
        r"study at a time. Within each outer LODO training pool, inner calibration splits used either three in-domain random "
        r"folds or three inner-LODO held-out-study folds (minimum Endodermis training support 3,903 random, 2,649 outer "
        r"LODO, 1,637 in-domain inner, and 1,306 held-out-study inner). Inside every training partition independently, we "
        r"selected 2,000 highly variable genes (HVGs) on raw UMI counts via Seurat~v3 \cite{Stuart2019} "
        r"(\texttt{batch\_key=" + '"study"' + r"} when multiple training studies were present), applied CP10K normalization and "
        r"$\log(1+x)$ transformation, and standardized each gene using training-set mean and standard deviation clipped to "
        r"$[-10,+10]$."
    )
    a("")
    a(
        r"We evaluated five classifier configurations using identical learner hyperparameters across the four-study closed-set "
        r"baseline, the four-study unseen-tissue experiments, and the nine-study validation: nearest-centroid classification "
        r"(Centroid; Pearson correlation to class-mean profiles), L2-regularized multinomial logistic regression (LogReg; "
        r"$C=1.0$, L-BFGS solver, $\texttt{max\_iter}=1{,}000$, unweighted), LightGBM \cite{Ke2017} (200 boosting rounds, "
        r"learning rate 0.05, 31 leaves, $\texttt{min\_child\_samples}=20$, column subsampling 0.8, no row subsampling, "
        r"unweighted), a single-seed ResidualMLP ([256, 128] hidden widths with LayerNorm, SiLU, Dropout 0.2, bias-free "
        r"linear skip $256\rightarrow 128$, AdamW learning rate $10^{-3}$, weight decay $10^{-4}$, batch size 512, 30 epochs, "
        r"standard unweighted cross-entropy loss), and a three-seed ResidualMLP probability ensemble. A two-layer residual MLP "
        r"variant (four-study LODO mean 0.758) served as an architectural sensitivity control on the four-study cohort. Weight "
        r"provenance and numerical implementation details are documented in Appendix~A.1."
    )
    a("")
    a(
        r"For probability calibration and selective acceptance at a 90\% coverage target, we compared three calibration states "
        r"on each outer fold: in-domain temperature scaling \cite{Guo2017} (temperature $T$ and 90\% maximum softmax "
        r"probability [MSP] \cite{Hendrycks2017} cutoff $\tau$ fitted on in-domain inner out-of-fold logits), held-out-study "
        r"temperature scaling \cite{Yu2022} ($T$ and $\tau$ fitted on inner-LODO logits), and uncalibrated scores with a "
        r"held-out-study cutoff ($T=1$, $\tau$ from inner-LODO logits)."
    )

    a(r"\subsection{Unseen-Tissue Rejection Benchmark and Operating Conventions}")
    a(
        r"To test whether classifiers reject unmodeled root tissues under simultaneous laboratory and tissue shift, each study "
        r"and each canonical tissue were held out jointly (24 leave-one-tissue $\times$ leave-one-study rotations in the "
        r"four-study cohort, calibrated with three inner-LODO folds). Every out-of-distribution (OOD) scorer was evaluated "
        r"under two complementary conventions: matched 90\% known-tissue acceptance (an oracle per-rotation cutoff holding "
        r"held-out known-cell acceptance at exactly 90\% to isolate ranking separation, selective risk, Endodermis acceptance, "
        r"and Endodermis absolute coverage gap $|\text{acceptance}-90\%|$) and locked deployment (cutoffs fixed strictly on "
        r"inner training studies without accessing the held-out study to measure realized known acceptance, mean absolute "
        r"coverage deviation [MAD = $\text{mean}\,|\text{coverage}-90\%|$], and deployed unseen-tissue rejection)."
    )
    a("")
    a(
        r"Pre-specified primary dual gates combined held-out-study calibrated MSP with $k$-nearest-neighbor distance ($k=50$ "
        r"in L2-normalized 128-dimensional ResidualMLP embeddings \cite{Sun2022} or raw 50-component PCA space) by splitting "
        r"the 10\% calibration abstention budget into 5\% distance + 5\% MSP (5+5) or 2\% distance + 8\% MSP (8+2), tested "
        r"against a pre-specified $+10.0$~pp matched rejection improvement criterion. Secondary and exploratory scorers "
        r"included penultimate Mahalanobis distance \cite{Lee2018}, class-conditional conformal prediction sets "
        r"\cite{Khatri2022,LopezDeCastro2025}, negative maximum raw logit ($-\max_c z_c$ \cite{Hendrycks2022}), negative "
        r"logsumexp energy \cite{Liu2020}, Shannon entropy, and two sequencing-depth baselines (detected AGI count and "
        r"expression fraction)."
    )

    a(r"\subsection{Confounding Controls, Label Audits, Ablations, and Attributions}")
    a(
        r"Positive controls tested three count-matrix permutations applied exclusively to held-out known-tissue cells within "
        r"each fold's 2,000 training HVGs (bi-marginal count swaps preserving cell and gene totals, gene-wise column "
        r"shuffling, and within-cell shuffling) plus 5,349 external \textit{A.\ thaliana} leaf cells from GSE167135 / "
        r"SRP307169 \cite{LopezAnido2021} (1,938 mesophyll and 3,411 guard cells across one deep ATML1p library and three "
        r"shallow TMMp libraries). To separate sequencing depth from organ shift, all 52,384 known-root cells were binomially "
        r"thinned to 50\%, 25\%, and 10\% UMI as well as absolute medians matching ATML1p mesophyll (2,628 UMI target; "
        r"realized root median 2,403 UMI), TMMp mesophyll (450 UMI), and pooled TMMp depth (442 UMI), evaluated on both all "
        r"cells and the paired subset retaining $\geq 200$ detected genes."
    )
    a("")
    a(
        r"To audit reference-label dependence, scPlantDB annotations were compared against CellBlaster \cite{Du2026} (48,532 "
        r"shared cells), Shahan et al.\ \cite{Shahan2022} (11,002 cells across three reused libraries), and cluster-free "
        r"FACS-sorted bulk projections from Li et al.\ \cite{Li2016} (PRJNA323955; 39 sorted root RNA-seq libraries across "
        r"13 lines, excluding WOX5 and SCR) with nine KCl-control ATH1 microarrays from Gifford et al.\ \cite{Gifford2008} "
        r"(GSE7631: E4722 LRC, E1001 epidermis+cortex, WOL stele) used solely to screen LRC markers because GSE7631 lacks "
        r"Columella and merges populations. Cells were assigned by 1,120-gene Pearson correlation on the same single-cell "
        r"matrix, so FACS-retrained closed-set Macro-F1 reflects predictability of expression-derived targets rather than "
        r"independent ground truth. Single-category deletions of organellar (120 loci), cytosolic 80S ribosomal (246 loci "
        r"\cite{Salih2020}), and protoplasting-induced genes (3,533 loci \cite{Denyer2019}) were benchmarked against 10 "
        r"HVG-matched random deletions and three-seed MLP pairing. Endodermis attributions used standardized "
        r"feature-coefficient products for LogReg, native TreeSHAP \cite{Lundberg2020} for LightGBM, and converged "
        r"Integrated Gradients \cite{Sundararajan2017} for ResidualMLP, tested for 6-AGI marker enrichment \cite{Shahan2022} "
        r"with Benjamini--Hochberg FDR correction \cite{Benjamini1995} (Appendix~A.1)."
    )

    a(r"\subsection{Nine-Study Frozen Evaluation Protocol and Amendment 1}")
    a(
        r"Before fitting any outer-test model on the five expansion studies, we froze the nine-study evaluation protocol "
        r"locally (Appendix~A.1). Each outer rotation trained on 8 studies (5 known tissues) and calibrated thresholds across "
        r"8 inner-LODO folds (each trained on 7 studies), yielding 28 primary rotations on the five expansion studies (23 "
        r"rotations where Endodermis is a known class) plus 24 rotations on the four diagnostic studies. Confirming the "
        r"primary hypothesis comparing LightGBM negative maximum raw logit against calibrated ResidualMLP MSP required "
        r"passing four criteria simultaneously on the five expansion studies: (1) study-equal matched-90\% unseen-tissue "
        r"rejection gain $\geq +10.0$~pp with at least 4 of 5 studies positive; (2) study-equal matched-90\% selective risk "
        r"change $\leq +1.0$~pp; (3) tissue-equal matched-90\% Endodermis absolute coverage gap change $\leq +2.0$~pp across "
        r"the 23 Endodermis-known rotations; and (4) locked 8-inner-fold deployment coverage MAD $\leq 5.0$~pp."
    )
    a("")
    a(
        r"Before any held-out evaluation folds were unblinded, a timestamped amendment added a fifth condition requiring "
        r"LightGBM negative maximum raw logit to exceed LightGBM calibrated MSP by more than 3.0~pp on the expansion cohort "
        r"(a margin selected knowing the four-study difference of $+6.7$~pp; cryptographic verification details in "
        r"Appendix~A.1). Because the five expansion studies are existing public datasets, this evaluation is a "
        r"frozen-protocol validation rather than a prospective study. To reflect small-study uncertainty across the five "
        r"expansion studies, we also report two-sided 95\% $t$-intervals ($\text{df}=4$) alongside point estimates."
    )

    # Section 4
    a(r"\section{Results}")
    a(r"\subsection{Random Splits Overstate Cross-Study Generalization and Root-Cap Labels Dominate Errors}")
    a(
        r"Pooled random splits systematically overestimated cross-study classification accuracy across every model and study "
        r"(Table~\ref{tab:rq12}, Figure~\ref{fig:fig2}, Supplementary Table~\ref{tab:s1}). Across all 20 study-by-model "
        rf"comparisons, leave-one-study-out Macro-F1 fell by {tex_escape(d['pair_drop_min'])} to "
        rf"{tex_escape(d['pair_drop_max'])} per study ($+0.260$ across all individual MLP seeds), with four-study mean drops "
        r"from $+0.105$ (Centroid) to $+0.191$ (LightGBM). More than two-thirds of LightGBM's random-split margin over "
        r"Centroid vanished on unseen studies ($+0.122$ to $+0.036$)."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.8pt}")
    a(r"\caption{Four-study closed-set Macro-F1 (5-fold pooled random vs.\ outer LODO) and 90\%-target MSP threshold transfer.}\label{tab:rq12}")
    a(r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule")
    a(r"Model (4-study baseline) & Rand F1 & LODO F1 & Drop & Endo AP & In-dom $|c-90|$ & Held-out $|c-90|$ & Uncal $|c-90|$ & Endo gap $\Delta$ & Risk $\Delta$ \\\midrule")
    for r in d["t2_rows"]:
        a(f"{tex_escape(r['model'])} & {r['f1_r']} & {r['f1_l']} & {tex_escape(r['df1'])} & {r['ap_l']} & {r['dev_a']} & {r['dev_b']} & {r['dev_u']} & {tex_escape(r['d_gap'])} & {tex_escape(r['d_risk'])} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.96\textwidth]{../figures/fig2_rq1_generalization.pdf}")
    a(r"\caption{\textbf{Closed-set generalization across four diagnostic studies.} (a) Five-fold pooled random splits (open circles) vs.\ unseen-study LODO (filled squares) Macro-F1. (b) Four-study mean paired drops with individual studies as open markers and three-seed MLP range bar. (c) Per-class unseen-study LODO F1.}\label{fig:fig2}\end{figure}")
    a("")

    a(
        r"Cross-study errors concentrated along the Columella and LRC boundary, whose dominant confusion direction reversed "
        r"across laboratories (Figure~\ref{fig:fig3}a, Supplementary Figure~\ref{fig:figs1}). In Ryu, 78\% of "
        r"ResidualMLP-classified Columella cells (82\% for LightGBM) were predicted as LRC, whereas in Denyer 65\% of LRC "
        r"cells (77\% for LightGBM) were predicted as Columella; meanwhile, Centroid achieved the highest unseen-study "
        r"Endodermis F1 (0.90 vs.\ 0.82--0.84; Figure~\ref{fig:fig3}b--c). Aggregating the published confusion matrices into "
        r"a five-class schema merging Columella and LRC into a single Root cap class eliminated more than half of the "
        rf"Random-to-LODO drop in every learner (LightGBM drop falling from $+0.191$ to $+{rc5['lgbm']['drop']:.3f}$ with "
        rf"LODO F1 rising to {rc5['lgbm']['LODO']:.3f} and Root cap F1 {rc5['lgbm']['LODO_rc']:.3f}; ResidualMLP drop falling "
        rf"from $+0.185$ to $+{rc5['mlp_20261222']['drop']:.3f}$), yet a $+{rc5['centroid']['drop']:.3f}$ to "
        rf"$+{rc5['mlp_20261222']['drop']:.3f}$ generalization gap persisted across the remaining four tissues."
    )

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.95\textwidth]{../figures/fig3_confusion_pr.pdf}")
    a(r"\caption{\textbf{ResidualMLP LODO confusion matrices and Endodermis performance.} (a) Row-normalized LODO confusion percentages across the four diagnostic studies, showing reversed Columella $\leftrightarrow$ LRC errors. (b) Endodermis random (open circles) vs.\ LODO (filled squares) Average Precision. (c) Four-study mean unseen-study Endodermis F1, precision, and recall (Centroid leads F1 at 0.90).}\label{fig:fig3}\end{figure}")

    a(r"\subsection{Held-Out-Study Cutoffs Stabilize Coverage While Temperature Scaling Improves Calibration}")
    a(
        r"Comparing in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs at 90\% target "
        r"coverage separated threshold transfer from probability calibration (Figures~\ref{fig:fig4}--\ref{fig:fig5}, "
        r"Supplementary Table~\ref{tab:s2}). Selecting the 90\% cutoff on held-out training studies stabilized realized outer "
        r"coverage regardless of temperature scaling, lowering ResidualMLP coverage deviation from 7.7~pp (in-domain) to "
        r"2.4~pp (held-out scaling) and 2.2~pp (uncalibrated held-out cutoff), with LightGBM dropping from 15.6~pp to 3.4~pp. "
        r"Held-out-study temperature scaling instead improved probabilistic accuracy, cutting ResidualMLP negative "
        r"log-likelihood from 1.66 (uncalibrated) and 0.79 (in-domain) to 0.63 and 15-bin ECE from 0.166 to 0.075 "
        r"(Figure~\ref{fig:fig4}), while leaving study-specific Endodermis coverage gaps ($-8.8$ to $+6.5$~pp) unresolved "
        r"and accepting most outside-closed-set cells (Figure~\ref{fig:fig5}, Supplementary Figure~\ref{fig:figs3})."
    )

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.95\textwidth]{../figures/fig4_calibration_reliability.pdf}")
    a(r"\caption{\textbf{Cross-study probability calibration on the four diagnostic studies.} (a) 15-bin reliability diagrams for ResidualMLP (filled connected markers: bin $n\geq 20$; open markers: $n<20$; inset reports in-domain vs.\ held-out-study temperature $T$ and 15-bin ECE). (b) Four-study mean NLL, 15-bin ECE, and multiclass Brier score with individual studies overlaid.}\label{fig:fig4}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig5_rq2_selective_transfer.pdf}")
    a(r"\caption{\textbf{90\%-target selective threshold transfer on the four diagnostic studies.} (a) Selective risk--coverage curve for ResidualMLP with locked operating points for uncalibrated, in-domain, and held-out-study cutoffs. (b) Realized target coverage deviation (mean improvement $-5.3$~pp from in-domain to held-out-study scaling) and signed Endodermis coverage gap (mean $-0.3$~pp). (c) Held-out-study Endodermis acceptance, effective recall, acceptance lower bound, and outside-set acceptance.}\label{fig:fig5}\end{figure}")

    a(r"\subsection{Calibrated Neural Softmax and Dual Gates Under-Reject Unseen Root Tissues}")
    a(
        r"Across 24 leave-one-tissue $\times$ leave-one-study rotations on the diagnostic cohort, calibrated ResidualMLP MSP "
        r"rejected only 30.7\% of held-out unseen root cells at matched 90\% known acceptance and 26.1\% under locked "
        r"deployment (Table~\ref{tab:ood}, Figure~\ref{fig:fig6}a--b). Pre-specified L2-kNN + MSP dual gates fell far short "
        r"of the $+10.0$~pp criterion: ResidualMLP 5+5 and 8+2 gained only $+1.1$~pp and $+2.8$~pp (two-layer residual "
        r"variant: $+0.5$ and $+1.6$~pp). Across the full $2\times 2$ embedding-by-normalization grid (Figure~\ref{fig:fig6}c, "
        r"Supplementary Table~\ref{tab:s3}), no ResidualMLP dual gate exceeded $+3.9$~pp, PCA50 gates degraded under "
        r"deployment drift (reducing LightGBM matched rejection by $-3.9$ and $-9.3$~pp for 5+5 and 8+2), and "
        r"class-conditional conformal empty sets ($\alpha=0.10$) rejected at most 1.4\% of unseen cells."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}")
    a(r"\caption{Four-study leave-one-tissue OOD rejection across 24 rotations under matched 90\% known acceptance and locked deployment.}\label{tab:ood}")
    a(r"\begin{tabular}{@{}llrrrrrrrrl@{}}\toprule")
    a(r"Model \& Scorer & Role & AUROC & Match\% & $\Delta$Own & $\Delta$MLP & DepCov\% & MAD & DepRej\% & Status \\\midrule")
    for r in d["t3_rows"]:
        a(f"{tex_escape(r['scorer'])} & {tex_escape(r['role'])} & {r['auroc']} & {r['m_rej']} & {tex_escape(r['gain_same'])} & {tex_escape(r['gain_mlp'])} & {r['d_cov']} & {r['d_mad']} & {r['d_rej']} & {tex_escape(r['verdict'])} \\\\")
    a(r"\bottomrule\end{tabular}")
    a(r"\par\smallskip\noindent\raggedright\scriptsize\textit{Notes:} *Secondary ResidualMLP Mahalanobis shrank from 45.4\% matched to 34.6\% deployed and widened matched Endodermis gap by $+2.3$~pp ($>2.0$~pp); not promoted. **Exploratory LightGBM $-\max(\mathrm{raw\_logits})$ was locked for nine-study validation (Section~4.5).")
    a(r"\end{table}")
    a("")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.95\textwidth]{../figures/fig6_ood_rejection_benchmark.pdf}")
    a(r"\caption{\textbf{Four-study leave-one-tissue OOD rejection benchmark (24 rotations).} (a) Pre-specified dual-gate matched-90\% gains against the $+10$~pp criterion (open circles: individual studies). (b) Matched-90\% (solid) vs.\ locked-deployment (hatched) unseen-tissue rejection colored by model family; ResidualMLP Mahalanobis is a pre-specified secondary scorer not promoted due to deployment shrinkage and Endodermis gap expansion. (c) $2\times 2$ embedding $\times$ normalization grid on ResidualMLP. (d) Per-tissue rejection and non-root-cap (4) vs.\ root-cap (2) subgroup means.}\label{fig:fig6}\end{figure}")
    a("")

    a(
        r"Among secondary and exploratory scorers, deployment shrinkage and class-level coverage separated strong rankings "
        r"from deployable gates. Secondary ResidualMLP Mahalanobis distance reached 45.4\% matched rejection ($+14.8$~pp) "
        r"but shrank to 34.6\% under locked deployment (92.9\% known coverage) and widened the matched Endodermis coverage "
        r"gap by $+2.3$~pp ($>2.0$~pp), preventing promotion. Exploratory LightGBM negative maximum raw logit reached 54.2\% "
        r"matched and 55.2\% deployed rejection ($+23.5$~pp over ResidualMLP MSP, MAD 3.0~pp) and was locked for nine-study "
        r"testing; LightGBM negative logsumexp performed comparably (54.8\% matched, 51.4\% deployed, MAD 2.3~pp). Across "
        r"models, rejection was substantially higher on the four non-root-cap tissues than on Columella or LRC (63.8\% vs.\ "
        r"34.8\% for LightGBM negative maximum raw logit; Figure~\ref{fig:fig6}d)."
    )

    a(r"\subsection{Positive Controls, Sequencing-Depth Confounding, and Multi-Source Label Sensitivity}")
    a(
        r"Synthetic count permutations and external leaf controls revealed two major pitfalls: bi-marginal permutation "
        r"failure and within-study depth confounding (Table~\ref{tab:controls}, Figure~\ref{fig:fig7}a--b, Supplementary "
        r"Table~\ref{tab:s4}). When raw integer swaps preserved cell and gene count totals, both LightGBM negative maximum "
        r"raw logit (41.3\% vs.\ 54.2\% real unseen root) and ResidualMLP Mahalanobis (39.3\% vs.\ 45.4\%) rejected fewer "
        r"permuted cells than genuine unseen root tissues, rising sharply only when within-cell co-expression was destroyed. "
        r"On GSE167135 leaf controls, LightGBM negative maximum raw logit rejected 89.1\% of mesophyll and 93.7\% of guard "
        r"cells, but the trivial Detected AGIs baseline alone rejected 58.3\% of guard cells under deployment---jumping from "
        r"2.9\% in deep ATML1p (median 5,409 guard UMI) to 92.7\%--96.4\% across the three shallow TMMp libraries (473--510 "
        r"UMI)---showing that organ and depth are confounded in GSE167135."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Positive controls (permutations on held-out known cells and GSE167135 leaf cells): Matched 90\% / Deployed \% rejection.}\label{tab:controls}")
    a(r"\begin{tabular}{@{}lrrrrrr@{}}\toprule")
    a(r"Model \& Scorer & Held Root & Bi-marg.\ Perm & Gene Perm & Cell Perm & Leaf Mesophyll & Leaf Guard Cell \\\midrule")
    for r in d["t4_rows"]:
        a(f"{tex_escape(r['scorer'])} & {r['root']} & {r['joint']} & {r['col']} & {r['cell']} & {r['meso']} & {r['guard']} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.95\textwidth]{../figures/fig7_controls_depth_labels.pdf}")
    a(r"\caption{\textbf{Positive controls, leaf depth confounding, UMI thinning, and multi-source label sensitivity.} (a) Count permutations and GSE167135 leaf controls (bars: locked deployment; open circles: matched 90\%). (b) Deployed rejection across deep ATML1p vs.\ shallow TMMp leaf libraries (parentheses: median UMI). (c) Known-root binomial UMI thinning split into relative thinning (left) and matched leaf-depth targets (right, with TMMp leaf mesophyll $n=155$ shown as star at 92.3\%). (d) Multi-source label concordance with scPlantDB (top) and FACS-retrained OOD gains with deployed MAD in axis labels (bottom; MAD $>5$~pp for MLP 8+2 and LightGBM).}\label{fig:fig7}\end{figure}")
    a("")

    a(
        r"Binomial UMI thinning of all 52,384 known-root cells directly quantified logit scale sensitivity while showing that "
        r"cross-organ leaf rejection is not solely a depth artifact (Table~\ref{tab:thin}, Figure~\ref{fig:fig7}c). Thinning "
        r"to 10\% UMI increased LightGBM negative maximum raw logit false rejection by $+20.9$~pp across all cells ($+7.2$~pp "
        r"on paired cells retaining $\geq 200$ genes), compared with $+5.2$~pp ($+2.5$~pp retained) for ResidualMLP MSP. Yet "
        r"at TMMp mesophyll median depth (450 and 442 UMI), thinned root false rejection stayed at 19.5\%--19.6\%, well below "
        r"LightGBM's 92.3\% deployed rejection on same-depth TMMp leaf mesophyll ($n=155$ cells across three TMMp libraries)."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}")
    a(r"\caption{Known-root binomial UMI thinning (52,384 cells): deployed false rejection and paired drift ($\Delta$~pp vs.\ unthinned; QC$\geq 200$ reports paired unthinned $\rightarrow$ thinned rates).}\label{tab:thin}")
    a(r"\begin{tabular}{@{}lrrrrr@{}}\toprule")
    a(r"Thinning Level & $<200$ & ResidualMLP All & MLP QC$\geq 200$ & LGBM max-logit All & LGBM QC$\geq 200$ \\\midrule")
    for r in d["t5_rows"]:
        a(f"{tex_escape(r['level'])} & {tex_escape(r['qc_fail'])} & {tex_escape(r['mlp_all'])} & {tex_escape(r['mlp_ret'])} & {tex_escape(r['lgb_all'])} & {tex_escape(r['lgb_ret'])} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(
        r"Auditing external annotation sources showed that reference labels strongly shape both accuracy and deployment "
        r"stability (Table~\ref{tab:labels}, Figure~\ref{fig:fig7}d). CellBlaster \cite{Du2026} agreed on 100.0\% "
        r"($\kappa=1.000$) of 48,532 shared cells, confirming shared upstream provenance with scPlantDB, whereas Shahan et "
        r"al.\ \cite{Shahan2022} agreed on 87.7\% ($\kappa=0.845$) of 11,002 cells across three reused libraries and "
        r"cluster-free FACS projections agreed on only 60.4\% ($\kappa=0.524$; chiefly reassigning 58.0\% of scPlantDB "
        r"Columella to LRC). Retraining both model families on FACS labels yielded higher closed-set Macro-F1 (0.854 "
        r"ResidualMLP, 0.879 LightGBM) on those expression-projected targets, kept ResidualMLP dual gates below $+10$~pp "
        r"($+1.9$ and $+3.7$~pp), and reduced LightGBM negative maximum raw logit's matched rejection gain from $+23.5$~pp "
        r"to $+13.6$~pp while pushing deployment coverage MAD above 5.0~pp for both LightGBM (7.9~pp) and ResidualMLP 8+2 "
        r"(5.3~pp)."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.6pt}")
    a(r"\caption{Multi-source 6-class label concordance with scPlantDB and independent FACS retraining sensitivity.}\label{tab:labels}")
    a(r"\begin{tabular}{@{}lrrrrrll@{}}\toprule")
    a(r"Label Source \& Weights & $n$ & Agree\% & $\kappa$ & MLP & LGBM & Match-90\% $\Delta$ vs.\ MLP MSP & Dep.\ MAD \\\midrule")
    a(r"scPlantDB (CPU base) & 52,384 & 100.0 & 1.000 & 0.763 & 0.763 & MLP 8+2: $+2.8$; LGBM: $+23.5$~pp & 2.4 / 3.0~pp \\")
    a(r"CellBlaster (shared) & 48,532 & 100.0 & 1.000 & 0.769 & 0.768 & Identical on shared cells & Non-indep. \\")
    a(r"Shahan 2022 (3 libs) & 11,002 & 87.7 & 0.845 & 0.755 & 0.768 & Fixed-weight subset check & High-UMI \\")
    a(r"FACS (fixed scPlantDB) & 52,384 & 60.4 & 0.524 & 0.554 & 0.554 & MLP 8+2: $+1.8$; LGBM: $+16.1$~pp & 2.8 / 5.5~pp \\")
    a(r"\textbf{FACS (retrained)} & \textbf{52,384} & \textbf{60.4} & \textbf{0.524} & \textbf{0.854} & \textbf{0.879} & \textbf{MLP 5+5/8+2: $+1.9$/$+3.7$; LGBM $+13.6$} & \textbf{5.3 / 7.9~pp ($>5$)} \\")
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(
        r"Controlled single-panel gene ablations and converged attributions further narrowed earlier v1 interpretations "
        r"(Supplementary Figure~\ref{fig:figs4}, Supplementary Tables~\ref{tab:s5}, \ref{tab:s6}, and \ref{tab:s10}). "
        r"Organellar genes never entered the 2,000 training HVGs (0 in 33/33 splits) and ribosomal genes entered 0--27 HVGs, "
        r"whereas protoplasting-induced genes entered 460--597 HVGs. Deleting protoplasting-induced genes outperformed all "
        r"10 HVG-matched random deletions across LogReg ($+1.2$~pp), the two-layer residual variant ($+1.5$~pp), and LightGBM "
        r"($+0.9$~pp), yet relative to full features only LightGBM gained ($+0.4$~pp) while LogReg ($-0.9$~pp) and "
        r"three-seed MLP ($-0.3$~pp) declined, showing that removing protoplasting genes does not consistently improve "
        r"cross-study transfer. Resolving MLP Integrated Gradients numerical residuals (Appendix~A.1) updated 6-AGI "
        r"Endodermis marker enrichment from 6/12 to 7/12 significant BH-FDR tests without altering non-causal interpretation."
    )

    a(r"\subsection{Nine-Study Frozen-Protocol Validation and Amendment 1}")
    a(
        r"Across the five held-out expansion studies (208,755 six-class cells, 28 primary rotations; Table~\ref{tab:k9}, "
        r"Figure~\ref{fig:fig8}, Supplementary Table~\ref{tab:s7}), the pre-specified primary hypothesis comparing LightGBM "
        r"negative maximum raw logit against calibrated ResidualMLP MSP was \textbf{unconfirmed}: three of four v1.0 "
        r"thresholds passed, while the Endodermis absolute coverage gap exceeded the 2.0~pp upper bound. Matched "
        r"unseen-tissue rejection rose by \textbf{+16.392~pp} (76.2\% vs.\ 59.8\%; 95\% $t$-CI "
        rf"$[{k9['ci_c1'][0]:+.1f}, {k9['ci_c1'][1]:+.1f}]$; positive in 5/5 studies, $+8.6$ to $+23.1$~pp), selective risk "
        rf"changed by \textbf{{$-$0.240~pp}} (95\% $t$-CI $[{k9['ci_c2'][0]:+.1f}, {k9['ci_c2'][1]:+.1f}]$), and locked "
        rf"8-inner-fold deployment MAD was \textbf{{4.640~pp}} (95\% $t$-CI $[{k9['ci_c4'][0]:.1f}, {k9['ci_c4'][1]:.1f}]$; "
        r"deployed rejection 70.9\% vs.\ 43.5\%). However, across the 23 Endodermis-known rotations, the Endodermis absolute "
        r"coverage gap increased by \textbf{+2.017~pp} (tissue-equal primary; study-equal $+2.062$~pp, 95\% $t$-CI "
        rf"$[{k9['ci_c3_stu'][0]:+.1f}, {k9['ci_c3_stu'][1]:+.1f}]$), exceeding the 2.0~pp limit. Post-hoc inspection showed "
        r"that this excess did not stem from over-rejecting Endodermis cells: LightGBM accepted $>90\%$ of Endodermis cells "
        rf"in {k9['endo_lgb_gt90']}/23 rotations (mean {k9['endo_lgb_mean']:.1f}\%, vs.\ {k9['endo_mlp_gt90']}/23 and "
        rf"{k9['endo_mlp_mean']:.1f}\% for ResidualMLP), widening the two-sided distance from 90\%."
    )
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Nine-study frozen-protocol confirmatory criteria and pre-unblinding Amendment~1 outcome (LightGBM $-\max(\mathrm{raw\_logits})$ vs.\ ResidualMLP MSP across five expansion studies, 28 rotations, 208,755 cells).}\label{tab:k9}")
    a(r"\begin{tabular}{@{}lrrrl@{}}\toprule")
    a(r"Confirmatory Criterion (LGBM max-logit vs.\ MLP MSP) & Threshold & Observed & 95\% $t$-CI & Status \\\midrule")
    a(rf"Matched-90\% unseen-tissue rejection gain & $\geq +10.0$~pp ($\geq 4/5$) & $+16.392$~pp (5/5) & $[{k9['ci_c1'][0]:+.1f}, {k9['ci_c1'][1]:+.1f}]$ & Pass \\")
    a(rf"Matched-90\% known selective risk change & $\leq +1.0$~pp & $-0.240$~pp & $[{k9['ci_c2'][0]:+.1f}, {k9['ci_c2'][1]:+.1f}]$ & Pass \\")
    a(rf"Matched-90\% Endodermis abs.\ coverage gap $\Delta$ (23 rot.) & $\leq +2.0$~pp & $+2.017$~pp & $[{k9['ci_c3_stu'][0]:+.1f}, {k9['ci_c3_stu'][1]:+.1f}]$* & \textbf{{Fail ($>2.0$)}} \\")
    a(rf"Locked 8-inner-fold deployment coverage MAD & $\leq 5.0$~pp & $4.640$~pp & $[{k9['ci_c4'][0]:.1f}, {k9['ci_c4'][1]:.1f}]$ & Pass \\")
    a(rf"Amendment 1: LGBM max-logit $-$ LGBM MSP & $> +3.0$~pp & $+4.875$~pp (5/5) & $[{k9['ci_a1'][0]:+.1f}, {k9['ci_a1'][1]:+.1f}]$ & Pass** \\")
    a(r"\midrule\textbf{Overall confirmatory verdict} & \textbf{All simultaneously} & \textbf{3/4 v1.0 (+ Amend.\ 1)} & --- & \textbf{Unconfirmed} \\")
    a(r"\bottomrule\end{tabular}")
    a(r"\par\smallskip\noindent\raggedright\scriptsize\textit{Notes:} *Study-level 95\% $t$-CI ($\text{df}=4$) around the study-equal Endodermis gap change ($+2.062$~pp; primary gate uses tissue-equal weighting across 23 Endodermis-known rotations). **Amendment 1 met its $+3.0$~pp margin alone while the overall verdict remains unconfirmed.")
    a(r"\end{table}")
    a("")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.95\textwidth]{../figures/fig8_k9_validation.pdf}")
    a(r"\caption{\textbf{Nine-study frozen-protocol validation.} (a) Per-study matched-90\% unseen-tissue rejection gains of LightGBM $-\max(\mathrm{raw\_logits})$ over calibrated ResidualMLP MSP across the five expansion studies (open circles: 28 individual rotations; all 5/5 studies positive; mean $+16.392$~pp). (b) Descriptive two-order decomposition of the $+16.4$~pp contrast into model-family and score-function shifts. (c) Nine-study closed-set LODO Macro-F1 across diagnostic and expansion cohorts (open diamonds on Jean-Baptiste: 4-present-class Macro-F1).}\label{fig:fig8}\end{figure}")
    a("")

    a(
        rf"The pre-unblinding Amendment~1 check measured \textbf{{+4.875~pp}} (positive in 5/5 studies, $+0.4$ to $+8.7$~pp; "
        rf"95\% $t$-CI $[{k9['ci_a1'][0]:+.1f}, {k9['ci_a1'][1]:+.1f}]$), satisfying its $+3.0$~pp condition alone without "
        r"altering the unconfirmed verdict. Descriptively decomposing the $+16.4$~pp total contrast across both factor "
        r"orderings (Figure~\ref{fig:fig8}b) yielded $+11.5$~pp (model) plus $+4.9$~pp (score) when switching model first, "
        r"versus $+1.3$~pp (score, using ResidualMLP negative maximum raw logit from Supplementary Table~\ref{tab:s8}) plus "
        r"$+15.1$~pp (model) when switching score first. Post-hoc inspection of Supplementary Table~\ref{tab:s8} reveals two "
        r"critical qualifications: LightGBM calibrated MSP alone passed all four v1.0 thresholds ($+11.5$~pp gain, $-0.8$~pp "
        rf"risk, $+{k9['post_lgb_msp_c3']:.2f}$~pp tissue-equal Endodermis gap, 4.0~pp MAD)---meaning the max-logit score "
        r"shift pushed the Endodermis gap past 2.0~pp---while ResidualMLP penultimate Mahalanobis distance reached 75.9\% "
        r"matched rejection (nearly matching LightGBM's 76.2\%, though still lower under locked deployment at 61.2\% vs.\ "
        r"70.9\%). Thus, the advantage of switching model family holds specifically between MSP and negative maximum raw "
        r"logit, not across all neural distance scorers."
    )
    a("")
    a(
        r"Sensitivity analyses highlighted how close the Endodermis and MAD boundaries sit to sampling variation "
        r"(Supplementary Table~\ref{tab:s7}). Grouping the two shared-laboratory studies (Shahan and Nolan) into one "
        r"laboratory cluster ($K_{\mathrm{cluster}}=4$) passed all four v1.0 thresholds simultaneously ($+15.470$~pp gain, "
        r"$-0.242$~pp risk, $+1.702$~pp Endodermis gap, 4.490~pp MAD) as well as the Amendment~1 score-shift margin "
        rf"($+{k9['a1_lab_cluster']:.3f}$~pp), showing that the unconfirmed primary verdict is sensitive to equal-study "
        r"versus laboratory-cluster weighting. Restricting to 10x studies (excluding Drop-seq Shulse) lowered the Endodermis "
        r"gap to $+1.673$~pp (pass) but pushed deployment MAD to 5.265~pp ($>5.0$~pp, fail). Within-study stratifications---"
        r"which report rejection rates rather than the four-gate composite---showed consistent LightGBM gains across Shulse "
        r"sucrose strata (1\% sucrose 67.8\%/70.5\% vs.\ no-sucrose 70.4\%/72.0\%) and author COPILOT subsets (Shahan "
        r"74.2\%/65.5\%; Nolan 73.7\%/57.2\%)."
    )
    a("")
    a(
        r"Evaluating the four original diagnostic studies inside the nine-study runs (24 paired rotations, training on 8 "
        r"rather than 3 studies; Supplementary Table~\ref{tab:s8}) separated training-cohort expansion from test-cohort "
        r"differences. On the exact same four diagnostic studies, expanding training studies raised matched unseen-tissue "
        rf"rejection for ResidualMLP MSP (30.7\% $\rightarrow$ {100*float(se_old[('mlp11:msp_b','matched')]['unknown_reject']):.1f}\%), "
        rf"ResidualMLP 8+2 (33.5\% $\rightarrow$ {100*float(se_old[('mlp11:8+2','matched')]['unknown_reject']):.1f}\%, lifting "
        rf"its gain over MSP from $+2.8$~pp to $+{100*(float(se_old[('mlp11:8+2','matched')]['unknown_reject'])-float(se_old[('mlp11:msp_b','matched')]['unknown_reject'])):.1f}$~pp), "
        rf"ResidualMLP Mahalanobis (45.4\% $\rightarrow$ {100*float(se_old[('mlp11:mahal_mlp','matched')]['unknown_reject']):.1f}\%), "
        rf"and LightGBM negative maximum raw logit (54.2\% $\rightarrow$ {100*float(se_old[('lightgbm:max_logit','matched')]['unknown_reject']):.1f}\%). "
        r"Thus, adding five training studies substantially improved unseen-tissue separation across every learner, while the "
        r"further jump to 59.8\%--76.2\% on the expansion cohort reflects higher-depth atlas composition in the five newer "
        r"studies. Closed-set LODO Macro-F1 across all nine studies rose correspondingly, with LightGBM leading or tying "
        r"ResidualMLP in 8/9 studies (0.763--0.894 on the diagnostic cohort and 0.884--0.938 on the four six-class expansion "
        r"studies; Figure~\ref{fig:fig8}c, Supplementary Table~\ref{tab:s9})."
    )

    # Section 5
    a(r"\section{Discussion and Limitations}")
    a(
        r"Across both stages of this \textit{A.\ thaliana} root benchmark, broader training diversity substantially narrowed "
        r"closed-set domain shift---lifting LightGBM LODO Macro-F1 on the four diagnostic studies from 0.764 mean (three "
        r"training studies) to 0.763--0.894 (eight training studies) and reaching 0.884--0.938 on six-class expansion "
        r"studies---yet reliable open-set deployment remained unsolved. Under the frozen nine-study protocol, LightGBM negative "
        r"maximum raw logit delivered a consistent $+16.4$~pp unseen-tissue rejection gain with lower selective risk "
        r"($-0.2$~pp) and acceptable overall coverage deviation (4.640~pp), but breached the 2.0~pp Endodermis coverage-gap "
        r"bound ($+2.017$~pp) by accepting 95.5\% of Endodermis cells on average. Combined with its $+20.9$~pp false-rejection "
        r"drift at 10\% UMI thinning and deployment MAD breaches under 10x-only restriction (5.265~pp) and FACS retraining "
        r"(7.9~pp), raw unnormalized logit cutoffs do not guarantee uniform class-level coverage across heterogeneous protocols."
    )
    a("")
    a(
        r"Five limitations bound these conclusions. First, all findings apply specifically to \textit{A.\ thaliana} root "
        r"droplet scRNA-seq across six major tissues from public datasets and should not be extrapolated to other organs, "
        r"nuclei assays, or species. Second, both LightGBM negative maximum raw logit (41.3\% vs.\ 54.2\%) and ResidualMLP "
        r"Mahalanobis (39.3\% vs.\ 45.4\%) rejected fewer bi-marginal count permutations than real unseen root tissues, "
        r"showing that tissue separation does not guarantee rejection of structure-disrupted count profiles preserving "
        r"marginal totals. Third, with only five expansion studies, 95\% $t$-intervals for both Endodermis gap change "
        r"($[-0.6, +4.7]$~pp) and deployment MAD ($[1.9, 7.4]$~pp) straddle their pre-specified bounds, matching the fact "
        r"that laboratory-cluster weighting passes all criteria while equal-study weighting fails by 0.017~pp. Fourth, label "
        r"harmonization remains a major confounder: merging Columella and LRC into Root cap halved closed-set cross-study F1 "
        r"drops, and independent FACS projections disagreed on 39.6\% of cells; full five-class retraining and head-to-head "
        r"comparison against dedicated scRNA-seq annotation tools (such as SingleR, CellTypist, or scPlantAnnotate) remain "
        r"important next steps. Fifth, while LightGBM and convex logistic regression are deterministic given fixed inputs, "
        r"ResidualMLP used a single fixed initialization seed in the nine-study run (three-seed four-study LODO SD was "
        rf"{d['gpu_3seed_sd_pp']}~pp), and all nine-study fits ran on one target workstation; cross-host numerical "
        r"sensitivity diagnostics are recorded in Appendix~A.1."
    )

    # Section 6: Declarations
    a(r"\section{Declarations}")
    a(
        r"\textbf{Data availability.} Underlying \textit{A.\ thaliana} scRNA-seq and sorted-lineage datasets are publicly "
        r"available from NCBI SRA/GEO (diagnostic: SRP171040 / GSE123013, SRP173393 / GSE123818, SRP182008 / PRJNA517021, "
        r"SRP235541 / GSE141730; expansion: SRP166333 / GSE121619, SRP169576 / GSE122687, SRP267870 / GSE152766, SRP285817 / "
        r"GSE158761, SRP394711 / GSE212230; leaf control: SRP307169 / GSE167135; FACS references: PRJNA323955 and GSE7631), "
        r"with harmonized H5AD matrices via scPlantDB (\url{https://biobigdata.nju.edu.cn/scplantdb}) \cite{He2024} and "
        r"CellBlaster metadata via Zenodo (\url{https://doi.org/10.5281/zenodo.19347241}) \cite{Du2026}. No raw count "
        r"matrices, model weights, or cell-level third-party annotations are redistributed."
    )
    a("")
    a(
        r"\textbf{Code availability and prior archive.} Analysis code, aggregate summary tables, deterministic figure and "
        r"report build scripts, verification tests, the locally SHA-256-frozen nine-study protocol (which does not carry an "
        r"independent third-party timestamp), and the pre-unblinding RFC~3161-timestamped Amendment~1 archive (whose manifest "
        r"also locks the v1.0 protocol digest) are publicly available under the MIT License at "
        r"\url{https://github.com/Mu0531/RootCellAI} (release tag \texttt{v2.0.0}; prior \texttt{original-release} tag "
        r"preserved). The prior version~1 preprint (\textit{Cross-Study Calibration and Cell-Type-Specific Reliability of "
        r"Plant Single-Cell Annotation}) is archived on Research Square (\url{https://doi.org/10.21203/rs.3.rs-12240588/v1}) "
        r"and Zenodo (\url{https://doi.org/10.5281/zenodo.25632035}); the \texttt{v2.0.0} archive is submitted concurrently "
        r"to Zenodo."
    )
    a("")
    a(r"\textbf{Funding.} This research received no external funding.")
    a("")
    a(r"\textbf{Competing interests.} The author declares no competing interests.")

    # References (flows directly after Declarations to avoid a mostly blank page)
    a(r"\vspace{4pt}")
    a(r"\phantomsection\addcontentsline{toc}{section}{References}")
    a(r"\begin{thebibliography}{99}\small\setlength{\itemsep}{0.6pt}\setlength{\parskip}{0pt}")
    for key, ref_txt in REFERENCES:
        a(rf"\bibitem{{{key}}} {tex_escape(ref_txt)}")
    a(r"\end{thebibliography}")

    # Appendix A
    a(r"\clearpage")
    a(r"\appendix")
    a(r"\renewcommand{\thetable}{S\arabic{table}}\setcounter{table}{0}")
    a(r"\renewcommand{\thefigure}{S\arabic{figure}}\setcounter{figure}{0}")
    a(r"\section{Supplementary Technical Notes, Figures, and Tables}")

    a(r"\subsection{Technical, Provenance, and Verification Notes}")
    p_md_brk = r"\allowbreak ".join(ctx["prereg_md_sha"][i : i + 16] for i in range(0, 64, 16))
    p_zip_brk = r"\allowbreak ".join(ctx["prereg_zip_sha"][i : i + 16] for i in range(0, 64, 16))
    a1_zip_brk = r"\allowbreak ".join(ctx["a1_zip_sha"][i : i + 16] for i in range(0, 64, 16))
    a(
        r"\textbf{Weight provenance and HVG tie-boundary audit ($K=4$).} Closed-set Tables~\ref{tab:rq12} and "
        r"\ref{tab:s1}--\ref{tab:s2} retain the original $K=4$ deterministic GPU baseline weights (3-seed ResidualMLP LODO "
        r"F1 SD 0.26~pp). All $K=4$ leave-one-tissue OOD, permutation, leaf, UMI-thinning, FACS-retraining, and converged "
        r"attribution experiments use deterministic CPU-retrained ResidualMLP weights (outer-LODO Macro-F1: 0.7086, 0.7151, "
        r"0.7405, 0.8869; mean 0.7628, within 1.0~pp of the 3-seed GPU reference in 4/4 studies). Auditing cohort "
        r"sum-of-squares against Scanpy Welford variance accumulation across 100 closed-set and leave-tissue training splits "
        r"verified 2,000/2,000 identical HVGs in 96/100 splits and a single tie-boundary swap (1,999/2,000 shared HVGs, "
        r"identical standardization on all shared genes) in 4/100 splits."
    )
    a("")
    a(
        r"\textbf{Frozen $K=9$ protocol, Amendment~1 cryptographic timestamps, and execution environment.} The v1.0 protocol "
        r"(\texttt{preregistration/\allowbreak PROTOCOL\_\allowbreak v2\_\allowbreak EXPANSION\_\allowbreak v1.0\_\allowbreak PREREG\_\allowbreak EN.md}, "
        rf"SHA-256 \texttt{{{p_md_brk}}}; 15-file archive \texttt{{RootCellAI\_\allowbreak v2\_\allowbreak PREREG\_\allowbreak v1.0\_\allowbreak EN.zip}}, "
        rf"SHA-256 \texttt{{{p_zip_brk}}}) was frozen locally prior to outer-fold evaluation without a third-party timestamp. At "
        r"fold 113 of 277 (216 inner + 52 outer + 9 closed splits $\times$ 3 models = 831 fits), prior to unblinding any "
        r"expansion-cohort outer evaluation, Amendment~1 received a DigiCert RFC~3161 timestamp (2026-12-30 20:28:55 UTC+8 / "
        r"12:28:55 UTC; archive \texttt{preregistration/\allowbreak amendment1/\allowbreak amendment1\_\allowbreak bundle.zip}, "
        rf"SHA-256 \texttt{{{a1_zip_brk}}}), locking \texttt{{AMENDMENT\_\allowbreak 1\_\allowbreak 2026-12-30.md}}, "
        r"\texttt{amendment1\_\allowbreak check.py}, the v1.0 protocol files, and run \texttt{identity.json} (which records "
        r"the SHA-256 of \texttt{sparse64.cu}). All 831 fits ran in a single deterministic process on an AMD Ryzen~9 8940HX "
        r"+ NVIDIA RTX~5060 Laptop GPU workstation (CPU LightGBM with 48-column histogram panels concurrently with GPU "
        r"ResidualMLP and blocked \texttt{float64} L-BFGS-B LogReg via \texttt{sparse64.cu}) after passing a 53/53 "
        r"forward-versus-reversed blind bitwise parity check on SRP171040 $\leftrightarrow$ SRP173393."
    )
    a("")
    a(
        r"\textbf{Cross-host numerical diagnostics (CPU vs.\ RTX 5060 GPU).} On the blind AB inner fold (202,079 train, 28,381 "
        r"query cells), L-BFGS LogReg optimized the same $C=1.0$ objective to $\text{gtol}<10^{-4}$ ($9.61\times 10^{-5}$ "
        r"vs.\ $9.82\times 10^{-5}$; 99.32\% class agreement, max-logit Spearman 0.9998), with stopping-point differences "
        r"shifting raw logits up to 7.28 (median uncalibrated MSP diff $1.32\times 10^{-6}$, P95 3.50~pp, max 25.95~pp). For "
        r"secondary ResidualMLP Mahalanobis (pooled within-class covariance with $n-5$ denominator and symmetric "
        r"pseudoinverse $\text{rcond}=10^{-12}$), inverting the near-singular covariance matrix amplified floating-point "
        r"differences (precision matrix max diff 314.78, query distance Spearman 0.9416, median relative diff 11.28\%)."
    )
    a("")
    a(
        r"\textbf{Integrated Gradients numerical convergence and ablation counts.} Along zero-baseline paths across 4,879 "
        r"Endodermis cells, $\alpha\leq 0.01$ carried 71.5\% of Endodermis-logit variation near the first LayerNorm, causing "
        r"64-step uniform \texttt{float32} midpoint residuals to reach P95 = 0.6722 (3,814/4,879 $\geq 5\%$). Applying "
        r"$\alpha=t^4$ ($\mathrm{d}\alpha=4t^3\,\mathrm{d}t$) with 256-point composite Gauss--Legendre \texttt{float64} "
        r"quadrature lowered ResidualMLP zero-baseline P95 to $2.17\times 10^{-15}$ (0/4,879 $\geq 5\%$; native "
        r"\texttt{float32} endpoints $3.81\times 10^{-7}$). Switching to 50 stratified real training references per fold "
        r"(243,950 paths per MLP; 487,900 across ResidualMLP and the two-layer variant) lowered $\alpha\leq 0.01$ variation "
        r"to 0.39\% (baseline effect) with path P95 $9.52\times 10^{-16}$, Spearman $\rho=0.915$ (absolute) and 0.601 "
        r"(signed), and 40/50 Top-50 overlap. Controlled ablations comprised 756 single-category fits, 120 HVG-matched random "
        r"control fits, and 16 three-seed MLP fits; FACS retraining comprised 200 fits (4 closed + 96 leave-tissue per model)."
    )

    a(r"\clearpage")
    a(r"\subsection{Supplementary Figures}")
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.92\textwidth]{../figures/figS1_lgbm_confusion.pdf}")
    a(r"\caption{\textbf{LightGBM four-study LODO row-normalized confusion matrices (\%).} Companion to Figure~\ref{fig:fig3}a.}\label{fig:figs1}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.68\textwidth]{../figures/figS2_suberin_subgroup.pdf}")
    a(r"\caption{\textbf{Suberin-panel Endodermis counts ($\geq 2$ of 6 loci detected).} Only 1 of 4 diagnostic studies reached the 50-cell minimum support floor; reported descriptively without causal protoplasting inference.}\label{fig:figs2}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.74\textwidth]{../figures/figS3_threshold_switches.pdf}")
    a(r"\caption{\textbf{Threshold-transfer cell shifts vs.\ 90\% equal-budget swaps.} Number of cells newly accepted when moving from in-domain to held-out-study 90\% cutoffs (stacked bars) compared with cell swaps at fixed 90\% budget across ResidualMLP (51--66 cells, $<0.75\%$), LightGBM, and LogReg.}\label{fig:figs3}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/figS4_ig_ablation.pdf}")
    a(r"\caption{\textbf{Converged ResidualMLP Integrated Gradients and single-panel gene ablations.} (a) Relative completeness residuals across quadrature rules ($n=4{,}879$ Endodermis cells and 243,950 real-reference paths). (b) Zero vs.\ 50-real-reference ranking concordance across 2,494 union HVGs (updating 6-AGI marker enrichment from 6/12 to 7/12 at $q\leq 0.05$; early $\alpha\leq 0.01$ variation 71.5\% zero vs.\ 0.39\% real). (c) Training HVG overlap across 33 splits for organellar, ribosomal, and protoplasting-induced panels. (d) Single-panel LODO Macro-F1 changes vs.\ 10 HVG-matched random controls and three-seed MLP ($-0.26$~pp).}\label{fig:figs4}\end{figure}")

    a(r"\clearpage")
    a(r"\subsection{Supplementary Tables}")

    # Table S1
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}")
    a(r"\caption{Four-study closed-set Random vs.\ LODO classification metrics (AP columns report Endodermis Average Precision).}\label{tab:s1}")
    a(r"\begin{tabular}{@{}llrrrrrrrrr@{}}\toprule")
    a(r"Scope & Model & Rand F1 & LODO F1 & Drop & Rand BA & LODO BA & Rand MCC & LODO MCC & Rand AP & LODO AP \\\midrule")
    short_m = {
        "centroid": "Centroid",
        "logreg": "LogReg",
        "lgbm": "LightGBM",
        "mlp_20261222": "ResidualMLP (22)",
        "mlp_20261223": "ResidualMLP (23)",
        "mlp_20261224": "ResidualMLP (24)",
        "mlp_ens": "MLP ensemble",
    }
    scope_tex = {**{s: s for s in STUDIES}, "equal_mean": "4-study mean", "pooled": "Pooled"}
    for scope in (*STUDIES, "equal_mean", "pooled"):
        for m_key in ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_20261223", "mlp_20261224", "mlp_ens"):
            r = d["g2_s"][(scope, m_key)]
            a(
                f"{tex_escape(scope_tex[scope])} & {tex_escape(short_m[m_key])} & {fmt(r['random_f1'], 3)} & "
                f"{fmt(r['lodo_f1'], 3)} & {tex_escape(fmt(r['delta_f1'], 3, signed=True))} & {fmt(r['random_ba'], 3)} & "
                f"{fmt(r['lodo_ba'], 3)} & {fmt(r['random_mcc'], 3)} & {fmt(r['lodo_mcc'], 3)} & "
                f"{fmt(r['random_ap'], 3)} & {fmt(r['lodo_ap'], 3)} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S2
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}")
    a(r"\caption{Four-study equal-weight calibration and 90\%-target threshold transfer across uncalibrated, in-domain, and held-out-study scaling.}\label{tab:s2}")
    a(r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}\toprule")
    a(r"Model & State & $T$ & $\tau$ & NLL & Brier & ECE & AURC & Cov & $|c-90|$ & Risk & EndoAcc & Gap & EndoRec \\\midrule")
    st_lbls = {"U": "Uncal.", "A": "In-dom.", "B": "Held-out"}
    for m_key in ("logreg", "lgbm", "mlp_20261222", "mlp_ens"):
        for st_code in ("U", "A", "B"):
            def _g3v(tbl: str, met: str, pol: str = "") -> float:
                crit = {"table": tbl, "model": m_key, "state": st_code, "metric": met}
                if pol:
                    crit["policy"] = pol
                return float(find_one(ctx["g3_sum"], f"{m_key} {st_code} {met}", **crit)["mean"])

            a(
                f"{tex_escape(short_m[m_key])} & {st_lbls[st_code]} & {_g3v('calibration', 'T'):.2f} & {_g3v('calibration', 'tau'):.2f} & "
                f"{_g3v('calibration', 'nll'):.2f} & {_g3v('calibration', 'brier'):.2f} & {_g3v('calibration', 'ece'):.3f} & "
                f"{_g3v('calibration', 'aurc'):.3f} & {_g3v('selective', 'c', 'locked'):.3f} & "
                f"{fmt_pp(_g3v('selective', 'deviation', 'locked'))} & {_g3v('selective', 'risk', 'locked'):.3f} & "
                f"{_g3v('selective', 'C_endo', 'locked'):.3f} & "
                f"{tex_escape(fmt_pp(_g3v('selective', 'gap', 'locked'), signed=True))} & "
                f"{_g3v('selective', 'R_endo', 'locked'):.3f} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S3
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Complete $2\times 2$ (MLP 128D vs.\ PCA50 $\times$ Raw vs.\ L2) kNN and dual-gate ablation ($K=4$).}\label{tab:s3}")
    a(r"\begin{tabular}{@{}lllrrrrrr@{}}\toprule")
    a(r"Model & Representation & Budget & AUROC & Match\% & Match $\Delta$ & DepCov\% & DepRej\% & Dep $\Delta$ \\\midrule")
    mod_s3 = {"mlp11": "ResidualMLP", "mlp16": "2-layer res."}
    view_s3 = {"mlp_l2": "MLP 128D L2", "mlp_raw": "MLP 128D Raw", "pca_l2": "PCA50 L2", "pca_raw": "PCA50 Raw"}
    for r in ctx["v2_grid"]:
        if r["axis"] == "study_mean" and r["value"] == "all":
            b_lbl = {"0": "0+10 (kNN)", "5": "5+5 gate", "8": "8+2 gate"}[r["budget"]]
            a(
                f"{tex_escape(mod_s3.get(r['model'], r['model']))} & {tex_escape(view_s3.get(r['view'], r['view']))} & {b_lbl} & {fmt(r['auroc'], 3)} & "
                f"{fmt_pct(r['matched_unknown_reject'], 1)} & {tex_escape(fmt_pp_raw(r['matched_rejection_gain_pp'], 1))} & "
                f"{fmt_pct(r['deployed_coverage'], 1)} & {fmt_pct(r['deployed_unknown_reject'], 1)} & "
                f"{tex_escape(fmt_pp_raw(r['deployed_rejection_gain_pp'], 1))} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S4
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.8pt}")
    a(r"\caption{Within-GSE167135 library depth confounding across deep ATML1p and shallow TMMp replicates (Matched 90\% / Deployed \%).}\label{tab:s4}")
    a(r"\begin{tabular}{@{}llrrrrrrr@{}}\toprule")
    a(r"Leaf Type & Library (Reporter) & $n$ & Med.\ UMI & Med.\ AGIs & Detected AGIs & MLP MSP & LGBM MSP & LGBM max-logit \\\midrule")
    leaf_lookup = {(r["model"], r["score"], r["control"], r["library"]): r for r in ctx["v2_leaf_lib"]}
    for ctrl in ("Mesophyll", "Leaf guard cell"):
        for lib in ("SRX10136411", "SRX10136412", "SRX10136413", "SRX10136414"):
            rd = leaf_lookup[("mlp11", "detected", ctrl, lib)]
            rm = leaf_lookup[("mlp11", "msp_b", ctrl, lib)]
            rl_msp = leaf_lookup[("lightgbm", "msp_b", ctrl, lib)]
            rl_mx = leaf_lookup[("lightgbm", "max_logit", ctrl, lib)]
            a(
                f"{tex_escape(ctrl)} & {lib} ({tex_escape(rd['reporter'])}) & {int(rd['cells_n']):,} & "
                f"{float(rd['umi_median']):.0f} & {float(rd['detected_agi_median']):.0f} & "
                f"{fmt_pct(rd['matched_unknown_reject'], 1)}/{fmt_pct(rd['deployed_unknown_reject'], 1)} & "
                f"{fmt_pct(rm['matched_unknown_reject'], 1)}/{fmt_pct(rm['deployed_unknown_reject'], 1)} & "
                f"{fmt_pct(rl_msp['matched_unknown_reject'], 1)}/{fmt_pct(rl_msp['deployed_unknown_reject'], 1)} & "
                f"{fmt_pct(rl_mx['matched_unknown_reject'], 1)}/{fmt_pct(rl_mx['deployed_unknown_reject'], 1)} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S5
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Integrated Gradients numerical completeness convergence across zero-baseline and 487,900 real-reference paths.}\label{tab:s5}")
    a(r"\begin{tabular}{@{}llrrrrr@{}}\toprule")
    a(r"Model & Baseline \& Quadrature Rule & Count & Protocol Med. & Protocol P95 & Raw P95 & $\geq 5\%$ \\\midrule")
    mod_name_ig = {"mlp11": "ResidualMLP", "mlp16": "2-layer res."}
    ig_rule_tex = {
        "uniform64_f32": r"Zero: 64-pt uniform (float32)",
        "uniform64_f64": r"Zero: 64-pt uniform (float64)",
        "power4_gl128": r"Zero: $\alpha = t^4$ GL-128 (float64)",
        "power4_gl256": r"Zero: $\alpha = t^4$ GL-256 (float64)",
        "power4_gl512": r"Zero: $\alpha = t^4$ GL-512 (float64)",
        "power4_gl256_native_endpoints": r"Zero: $\alpha = t^4$ GL-256 (native float32)",
    }
    ig_lvl_tex = {"path": r"50-real: $\alpha = t^4$ GL-256 (per-path)", "per_cell_mean": r"50-real: $\alpha = t^4$ GL-256 (per-cell mean)"}
    for mod in ("mlp11", "mlp16"):
        for r in ctx["v2_ig_zero"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(f"{mod_name_ig[mod]} & {ig_rule_tex.get(r['method'], tex_escape(r['method']))} & {int(r['n']):,} & {float(r['protocol_median']):.2e} & {float(r['protocol_p95']):.2e} & {float(r['unfloored_p95']):.2e} & {int(r['above_5pct']):,} \\\\")
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(f"{mod_name_ig[mod]} & {ig_lvl_tex.get(r['level'], tex_escape(r['level']))} & {int(r['n']):,} & {float(r['protocol_median']):.2e} & {float(r['protocol_p95']):.2e} & {float(r['unfloored_p95']):.2e} & {int(r['above_5pct']):,} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S6
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.6pt}")
    a(r"\caption{Positive Top-50 Endodermis 6-AGI marker hypergeometric enrichment across 12 BH-FDR tests (updating 6/12 to 7/12 at $q\leq 0.05$).}\label{tab:s6}")
    a(r"\begin{tabular}{@{}lll>{\raggedright\arraybackslash}p{0.96in}>{\raggedright\arraybackslash}p{1.88in}>{\raggedright\arraybackslash}p{1.88in}@{}}\toprule")
    a(r"Study & Model & $M/N$ & 64-pt & 256-pt Zero ($x$, AGIs, $q$) & 256-pt Real50 ($x$, AGIs, $q$) \\\midrule")
    for r in ctx["v2_enr_s4"]:
        m_disp = {"logreg": "LogReg", "lgbm": "LGBM", "mlp11": "ResMLP"}[r["model"]]
        z_agis = "None" if r["v2_zero256_loci"] == "NA" else r["v2_zero256_loci"].replace("|", ", ")
        r_agis = "None" if r["v2_real50_loci"] == "NA" else r["v2_real50_loci"].replace("|", ", ")
        old_s = f"{r['v121_x']}/50 ({float(r['v121_q']):.2g}, {'Y' if r['v121_sig']=='1' else 'N'})"
        z_s = f"{r['v2_zero256_x']} ({z_agis}; {float(r['v2_zero256_q']):.2g}, {'Y' if r['v2_zero256_sig']=='1' else 'N'})"
        r_s = f"{r['v2_real50_x']} ({r_agis}; {float(r['v2_real50_q']):.2g}, {'Y' if r['v2_real50_sig']=='1' else 'N'})"
        a(f"{r['study']} & {m_disp} & {r['M']}/{r['N']} & {old_s} & {z_s} & {r_s} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S7
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Nine-study ($K=9$) per-study primary contrasts on the expansion cohort, Amendment~1, and sensitivity analyses (all $\Delta$ in pp).}\label{tab:s7}")
    a(r"\begin{tabular}{@{}lrrrrr@{}}\toprule")
    a(r"Study / Sensitivity Analysis & Match Gain $\Delta$ & Amend.\ 1 $\Delta$ & Risk $\Delta$ & Endo Gap $\Delta$ & Dep.\ MAD \\\midrule")
    for s in S_NEW:
        a(
            f"{tex_escape(STUDY_SHORT[s])} & {tex_escape(fmt_pp_raw(k9['ps_tot'][s], 3))} & "
            f"{tex_escape(fmt_pp_raw(k9['ps_o1_sco'][s], 3))} & {tex_escape(fmt_pp_raw(sc_new[(s, 'matched')]['risk'], 3))} & "
            f"{tex_escape(fmt_pp_raw(sc_new[(s, 'matched')]['gap'], 3))} & "
            f"{100.0 * float(bs_new[(s, 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f} \\\\"
        )
    a(r"\midrule")
    a(
        rf"\textbf{{Primary 5-study mean (28 rot.)}} & \textbf{{{tex_escape(fmt_pp_raw(dec['rejection_improvement_pp'], 3))}}} & "
        rf"\textbf{{{tex_escape(fmt_pp_raw(a1['difference_pp'], 3))}}} & \textbf{{{tex_escape(fmt_pp_raw(dec['risk_delta_pp'], 3))}}} & "
        rf"\textbf{{{tex_escape(fmt_pp_raw(dec['gap_delta_pp'], 3))}}} & \textbf{{{float(dec['locked_mad_pp']):.3f}}} \\"
    )
    a(
        rf"Sensitivity 1: Lab clusters ($K_{{\mathrm{{cluster}}}}=4$; all pass) & "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3))} & "
        rf"{tex_escape(fmt_pp_raw(k9['a1_lab_cluster'], 3))} & "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3))} & "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3))} & "
        rf"{float(sens['laboratory_clusters']['locked_mad_pp']):.3f} \\"
    )
    a(
        rf"Sensitivity 2: 10x-only (excl.\ Shulse; MAD $>5$) & "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3))} & --- & "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3))} & "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3))} & "
        rf"{float(sens['ten_x_only']['locked_mad_pp']):.3f} \\"
    )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S8 (includes paired Diagnostic-cohort matched rejection column!)
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}")
    a(r"\caption{Nine-study ($K=9$) study-equal OOD metrics across all 21 model $\times$ scorer combinations on the expansion cohort, plus paired matched rejection on the four diagnostic studies (24 rotations).}\label{tab:s8}")
    a(r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule")
    a(r"Model \& Scorer & AUROC & ExpMatch\% & ExpRisk\% & ExpGap\% & DepCov\% & MAD & DepRej\% & DiagMatch\% \\\midrule")
    k9_mod_tex = {"lightgbm": "LightGBM", "logreg": "LogReg", "mlp11": "ResidualMLP"}
    k9_sco_tex = {
        "detected": "Detected AGIs (trivial)",
        "energy": r"$-\mathrm{logsumexp}$ energy",
        "entropy": "Shannon entropy",
        "fraction": "Expression fraction (trivial)",
        "max_logit": r"$-\max(\mathrm{raw\_logits})$",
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
        disp = f"{k9_mod_tex.get(m_part, tex_escape(m_part))}: {k9_sco_tex.get(s_part, tex_escape(s_part))}"
        a(
            f"{disp} & {float(rm['auroc']):.3f} & {fmt_pct(rm['unknown_reject'], 1)} & "
            f"{fmt_pct(rm['risk'], 1)} & {fmt_pct(rm['gap'], 1)} & {fmt_pct(rd['coverage'], 1)} & "
            f"{100.0 * float(rd['abs_miss']):.1f} & {fmt_pct(rd['unknown_reject'], 1)} & {fmt_pct(ro['unknown_reject'], 1)} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S9
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.4pt}")
    a(r"\caption{Nine-study closed-set LODO Macro-F1 (8 training studies per fold across diagnostic and expansion cohorts).}\label{tab:s9}")
    a(r"\begin{tabular}{@{}lrrrrl@{}}\toprule")
    a(r"Study (Cohort) & Cells $n$ & ResidualMLP & LightGBM & LogReg & Note \\\midrule")
    for s in ALL_K9:
        coh = "Diagnostic" if s in STUDIES else "Expansion"
        rm, rl, rg = cl_all[(s, "mlp11")], cl_all[(s, "lightgbm")], cl_all[(s, "logreg")]
        note = f"4 present classes: {float(rm['macro_F1_present']):.3f} / {float(rl['macro_F1_present']):.3f} / {float(rg['macro_F1_present']):.3f}" if s == "SRP166333" else "6 classes"
        a(f"{tex_escape(STUDY_SHORT[s])} ({coh}) & {int(rm['n']):,} & {float(rm['macro_F1']):.3f} & {float(rl['macro_F1']):.3f} & {float(rg['macro_F1']):.3f} & {note} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S10 (Gene ablations moved cleanly to Supplementary!)
    a(r"\begin{table}[!ht]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}")
    a(r"\caption{Single-panel organellar, ribosomal, and protoplasting-induced gene ablations vs.\ HVG-matched random controls ($K=4$ LODO, $\Delta$ in pp).}\label{tab:s10}")
    a(r"\begin{tabular}{@{}lrllllll@{}}\toprule")
    a(r"Model & Full & Organellar $\Delta$ & Ribosomal $\Delta$ & Protoplast.\ $\Delta$ & HVG-Rand & Prot.\ $-$ Rand (Rank) & $>$Full\&Rand \\\midrule")
    for r in d["ab_rows"]:
        a(
            f"{tex_escape(r['model'])} & {r['full']} & {tex_escape(r['del_b'])} & {tex_escape(r['del_c'])} & "
            f"{tex_escape(r['del_d'])} & {tex_escape(r['a1_rand'])} & {tex_escape(r['d_vs_a1'])} & {r['both_pos']} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    # Appendix B: Concise 4-line Version Changes from v1 (after flushing all Appendix A tables)
    a(r"\clearpage")
    a(r"\section{Version Changes from v1}")
    a(
        r"Relative to version~1 (\textit{Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell "
        r"Annotation}; Research Square DOI \texttt{10.21203/rs.3.rs-12240588/v1}; Zenodo DOI "
        r"\texttt{10.5281/zenodo.25632035}; GitHub tag \texttt{original-release}), version~\texttt{v2.0.0} adds the "
        r"24-rotation unseen-tissue rejection benchmark, positive controls, UMI thinning, multi-source label audits with "
        r"FACS retraining, and the nine-study frozen-protocol validation with pre-unblinding Amendment~1, while correcting "
        r"three v1 interpretations (single-panel HVG-matched gene ablations, descriptive-only suberin counts, and converged "
        r"\texttt{float64} MLP Integrated Gradients updating marker enrichment from 6/12 to 7/12)."
    )

    a(r"\end{document}")
    return "\n".join(L) + "\n"


def check_text_hygiene(content: str, label: str) -> None:
    require(not re.search(r"[\u4e00-\u9fff]", content), f"Chinese characters found in {label}")
    require("wk0531" not in content.lower(), f"Forbidden username found in {label}")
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
        "AGENTS.md",
        "STATUS.md",
        "DECISIONS.md",
        "EXPERIMENTS.md",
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
        "AI Usage",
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
    normalize_pdf_determinism(pdf_path)
    return res.stdout + "\n" + res.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RootCellAI v2.0.0 Markdown, LaTeX, and PDF technical report.")
    parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    data = build_report_data(ctx)

    md_text = render_markdown(ctx, data)
    tex_text = render_latex(ctx, data)

    check_text_hygiene(md_text, "RootCellAI_Report.md")
    check_text_hygiene(tex_text, "RootCellAI_Report.tex")

    md_path = REPORT_DIR / "RootCellAI_Report.md"
    tex_path = REPORT_DIR / "RootCellAI_Report.tex"
    pdf_path = REPORT_DIR / "RootCellAI_Report.pdf"

    md_path.write_bytes(md_text.replace("\r\n", "\n").encode("utf-8"))
    tex_path.write_bytes(tex_text.replace("\r\n", "\n").encode("utf-8"))
    log_txt = compile_tectonic(tex_path, pdf_path)
    overfull = re.findall(r"Overfull \\hbox[^\n]*", log_txt)
    if overfull:
        sys.stderr.write(f"WARNING: {len(overfull)} Overfull hbox line(s):\n" + "\n".join(overfull[:10]) + "\n")

    for p in (md_path, tex_path, pdf_path):
        print(f"{sha256_file(p)}  report/{p.name}")


if __name__ == "__main__":
    main()
