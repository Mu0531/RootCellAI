"""Single-source-of-truth v2.0.0 technical report builder for RootCellAI.

Programmatically loads verified aggregate CSV/JSON tables under
results/gate0..gate4/, results/v2/, results/k9/, and preregistration/amendment1/,
verifies all 33 figure deliverables (11 stems x svg/png/pdf) and locked K=9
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
    "mlp_20261222": "Single-seed MLP (seed 20261222)",
    "mlp_20261223": "Single-seed MLP (seed 20261223)",
    "mlp_20261224": "Single-seed MLP (seed 20261224)",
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
    "fig8_ig_ablation_corrections",
    "fig9_k9_validation",
    "figS1_lgbm_confusion",
    "figS2_suberin_subgroup",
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
        "Graeff, M., Rana, S., Wendrich, J. R., Dorier, J., Eekhout, T., Aliaga Fandino, A. C., et al. (2021). A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant, 14(12), 1985--1999. DOI: 10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded perturbation-only cohort).",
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
        "SerraGeldner2022",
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
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(rel_path: str, expected_total: int | None = None) -> list[dict[str, str]]:
    path = ROOT / rel_path
    require(path.exists(), f"Missing CSV: {rel_path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if expected_total is not None:
        require(len(rows) == expected_total, f"{rel_path}: expected {expected_total} rows, got {len(rows)}")
    return rows


def read_json(rel_path: str) -> dict:
    path = ROOT / rel_path
    require(path.exists(), f"Missing JSON: {rel_path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def find_one(rows: list[dict[str, str]], label: str, **criteria: str) -> dict[str, str]:
    matched = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    require(len(matched) == 1, f"Expected 1 row for {label}, got {len(matched)}")
    return matched[0]


def tex_escape(text: str) -> str:
    out = text
    for src, dst in (
        ("\\", r"\textbackslash{}"),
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
        out = out.replace(src, dst)
    out = (
        out.replace("−", "$-$")
        .replace("–", "--")
        .replace("—", "---")
        .replace("≥", r"$\geq$")
        .replace("≤", r"$\leq$")
        .replace("±", r"$\pm$")
        .replace("×", r"$\times$")
        .replace("∪", r"$\cup$")
        .replace("↔", r"$\leftrightarrow$")
        .replace("→", r"$\rightarrow$")
        .replace(" -> ", r" $\rightarrow$ ")
        .replace("Δ", r"$\Delta$")
        .replace("τ", r"$\tau$")
        .replace("ρ", r"$\rho$")
        .replace("κ", r"$\kappa$")
        .replace("α", r"$\alpha$")
    )
    return out


def break_hex(h: str) -> str:
    return r"{\allowbreak}".join(f"\\texttt{{{h[i:i+8]}}}" for i in range(0, len(h), 8))


def fmt(val: str | float, digits: int = 3, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    num = float(val)
    spec = f"{'+' if signed else ''}.{digits}f"
    s = format(num, spec)
    return s.replace("-", "−") if s.startswith("-") else s


def fmt_pct(val: str | float, digits: int = 2, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    return fmt(100.0 * float(val), digits=digits, signed=signed)


def fmt_pp_raw(val: str | float, digits: int = 2, signed: bool = True) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    return fmt(float(val), digits=digits, signed=signed)


def fmt_pp(val: str | float, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    pp = 100.0 * float(val)
    dec = 1 if abs(pp) >= 1.0 else 2
    return fmt(pp, digits=dec, signed=signed)


def load_context() -> dict[str, object]:
    for stem in FIG_STEMS:
        for ext in ("svg", "png", "pdf"):
            fpath = FIG_DIR / f"{stem}.{ext}"
            require(fpath.exists() and fpath.stat().st_size > 0, f"Missing figure file: {fpath}")

    prereg_md = PREREG_DIR / "PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md"
    prereg_zip = PREREG_DIR / "RootCellAI_v2_PREREG_v1.0_EN.zip"
    a1_zip = PREREG_DIR / "amendment1" / "amendment1_bundle.zip"
    a1_chk = PREREG_DIR / "amendment1" / "amendment1_check.py"
    require(prereg_md.exists() and prereg_zip.exists(), "Missing frozen K=9 protocol files in preregistration/")
    require(a1_zip.exists() and a1_chk.exists(), "Missing Amendment 1 files in preregistration/amendment1/")

    return {
        "prereg_md_sha": sha256_file(prereg_md),
        "prereg_zip_sha": sha256_file(prereg_zip),
        "a1_zip_sha": sha256_file(a1_zip),
        "a1_chk_sha": sha256_file(a1_chk),
        "flow": read_csv("results/gate0/v12/flow.csv", 4),
        "g0_excl": read_csv("results/gate0/v12/exclusions.csv", 123),
        "g0_classes": read_csv("results/gate0/v12/classes.csv", 4),
        "g0_fracs": read_csv("results/gate0/v12/class_fractions.csv", 4),
        "g0_folds": read_csv("results/gate0/v12/folds.csv", 33),
        "g0_sub": [r for r in read_csv("results/gate0/v12/subgroup.csv", 8) if r["min_detected"] == "2"],
        "g2_study": read_csv("results/gate2/classification/study.csv", 42),
        "g2_class": read_csv("results/gate2/classification/class.csv", 420),
        "g3_locked": read_csv("results/gate3/locked.csv", 48),
        "g3_sw": read_csv("results/gate3/switches.csv", 48),
        "g3_sum": read_csv("results/gate3/summary.csv", 7034),
        "v2_acc": read_csv("results/v2/cpu_sixclass_acceptance.csv", 4),
        "v2_hvg100": read_csv("results/v2/hvg_welford_boundary_100splits.csv", 100),
        "v2_crit": read_csv("results/v2/ood_criteria.csv", 8),
        "v2_dual": read_csv("results/v2/ood_dual_matrix.csv", 72),
        "v2_axis": read_csv("results/v2/ood_scores_by_axis.csv", 936),
        "v2_sub42": read_csv("results/v2/ood_subgroups_4plus2.csv", 1080),
        "v2_grid": read_csv("results/v2/ood_distance_grid_means.csv", 312),
        "v2_conf_sets": read_csv("results/v2/ood_conformal_sets_means.csv", 208),
        "v2_leaf_lib": read_csv("results/v2/leaf_library_confounding.csv"),
        "v2_thin": read_csv("results/v2/umi_thinning_summary.csv", 192),
        "v2_p442": read_csv("results/v2/umi_thinning_pooled442.csv", 32),
        "v2_thin_qc": read_csv("results/v2/umi_thinning_qc.csv", 6),
        "v2_lbl_agr": read_csv("results/v2/label_source_agreement.csv", 111),
        "v2_lbl_cls": read_csv("results/v2/label_closed_f1.csv", 80),
        "v2_lbl_sens": read_csv("results/v2/label_ood_sensitivity.csv", 30),
        "v2_hvg33": read_csv("results/v2/ablation_hvg_hits_33splits.csv", 33),
        "v2_bcd": read_csv("results/v2/ablation_single_bcd.csv", 63),
        "v2_a1": read_csv("results/v2/ablation_a1_hvg_matched.csv", 42),
        "v2_3seed": read_csv("results/v2/ablation_mlp_3seed.csv", 21),
        "v2_ig_zero": read_csv("results/v2/ig_zero_residuals.csv", 60),
        "v2_ig_path": read_csv("results/v2/ig_real_path_residuals.csv", 20),
        "v2_ig_early": read_csv("results/v2/ig_early_variation.csv", 40),
        "v2_ig_stab": read_csv("results/v2/ig_ranking_stability.csv", 56),
        "v2_enr_s4": read_csv("results/v2/enrichment_table_s4_reconciled.csv", 12),
        "k9_dec": read_json("results/k9/decision.json"),
        "k9_sens": read_json("results/k9/sensitivities.json"),
        "k9_cop": read_json("results/k9/copilot.json"),
        "k9_a1": read_json("preregistration/amendment1/amendment1_check.json"),
        "k9_rot": read_csv("results/k9/rotations.csv"),
        "k9_exact": read_csv("results/k9/primary_exact.csv"),
        "k9_se": read_csv("results/k9/study_equal.csv"),
        "k9_bs": read_csv("results/k9/by_study.csv"),
        "k9_sc": read_csv("results/k9/study_contrasts_pp.csv"),
        "k9_tg": read_csv("results/k9/tissue_groups.csv"),
        "k9_st": read_csv("results/k9/strata_by_study.csv"),
        "k9_cl": read_csv("results/k9/closed.csv"),
        "k9_hvg": read_csv("results/k9/hvg.csv"),
    }


def build_report_data(ctx: dict[str, object]) -> dict[str, object]:
    flow = ctx["flow"]
    g0_cls = {r["study"]: r for r in ctx["g0_classes"]}
    g0_frac = {r["study"]: r for r in ctx["g0_fracs"]}
    g0_sub = {r["study"]: r for r in ctx["g0_sub"]}
    g0_lodo = {r["outer"]: r for r in ctx["g0_folds"] if r["design"] == "LODO"}
    g2_s = {(r["study"], r["model"]): r for r in ctx["g2_study"]}
    g3_locked = ctx["g3_locked"]
    g3_sum = ctx["g3_sum"]

    # Verify HVG Welford audit counts
    exact_100 = sum(1 for r in ctx["v2_hvg100"] if r["shared"] == "2000")
    diff1_100 = sum(1 for r in ctx["v2_hvg100"] if r["shared"] == "1999")
    scaler_ok = sum(1 for r in ctx["v2_hvg100"] if r["shared_scaler_exact"] == "True")
    require((exact_100, diff1_100, scaler_ok) == (96, 4, 100), "Unexpected Welford HVG boundary counts")

    # CPU 6-class acceptance mean & 3-seed GPU SD
    cpu_f1s = [float(r["mlp11"]) for r in ctx["v2_acc"]]
    require(len(cpu_f1s) == 4 and abs(statistics.mean(cpu_f1s) - 0.76277) < 1e-4, "Unexpected CPU ResidualMLP F1 mean")
    gpu_3seed_f1s = [float(g2_s[("equal_mean", sm)]["lodo_f1"]) for sm in ("mlp_20261222", "mlp_20261223", "mlp_20261224")]
    gpu_3seed_sd_pp = 100.0 * statistics.stdev(gpu_3seed_f1s)

    # Per-study drops across the 20 Table-2 study x model pairs
    table2_models = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    pair_drops = [float(g2_s[(st, m)]["delta_f1"]) for st in STUDIES for m in table2_models]
    pair_drop_min, pair_drop_max = min(pair_drops), max(pair_drops)

    centroid_endo_f1 = statistics.mean(
        float(r["f1"])
        for r in ctx["g2_class"]
        if r["model"] == "centroid" and r["design"] == "LODO" and r["study"] in STUDIES and r["label"] == "Endodermis"
    )

    # Table 1: K=4 diagnostic cohort summary
    t1_rows = []
    for st in STUDIES:
        f_r = next(r for r in flow if r["study"] == st)
        c_r = g0_cls[st]
        fr_r = g0_frac[st]
        sb_r = g0_sub[st]
        ld_r = g0_lodo[st]
        t1_rows.append(
            {
                "study": st,
                "author": STUDY_AUTHORS[st],
                "h5ad": f"{int(f_r['h5ad_rows']):,}",
                "closed": f"{int(f_r['closed']):,}",
                "outside": f"{int(f_r['outside_closed']):,}",
                "endo_n": f"{int(c_r['Endodermis']):,}",
                "endo_pct": f"{100.0 * float(fr_r['Endodermis']):.1f}%",
                "lodo_train": f"{int(ld_r['train_n']):,}",
                "suberin": f"{int(sb_r['positive'])} / {int(sb_r['negative']):,}",
            }
        )

    # Table 2: Closed-set generalization & calibration baseline (K=4 GPU weights)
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
            dev_pp = {}
            for st_code in ("A", "B", "U"):
                sub = [float(r["deviation"]) for r in g3_locked if r["model"] == m_key and r["state"] == st_code]
                dev_pp[st_code] = 100.0 * statistics.mean(sub)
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
                    "d_gap": fmt_pp(d_gap["mean"], signed=True),
                    "d_risk": fmt_pp(d_risk["mean"], signed=True),
                }
            )

    # Table 3: K=4 leave-tissue OOD benchmark (includes LightGBM PCA50+MSP 8+2 per P0.8!)
    crit_map = {(r["model"], r["budget"]): r for r in ctx["v2_crit"]}
    dual_map = {(r["model"], r["score"]): r for r in ctx["v2_dual"]}
    axis_mean = {(r["model"], r["score"]): r for r in ctx["v2_axis"] if r["axis"] == "study_mean" and r["value"] == "all"}

    t3_specs = [
        ("mlp11", "msp_b", "ResidualMLP MSP (held-out scaling)", "Baseline", "Reference"),
        ("mlp11", "mlp_l2_gate5", "ResidualMLP L2-kNN + MSP (5+5)", "Primary gate", "Below +10 pp"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2-kNN + MSP (8+2)", "Primary gate", "Below +10 pp"),
        ("mlp16", "msp_b", "2-layer residual variant MSP", "Arch. baseline", "Reference"),
        ("mlp16", "mlp_l2_gate5", "2-layer residual L2-kNN + MSP (5+5)", "Arch. control", "Below +10 pp"),
        ("mlp16", "mlp_l2_gate8", "2-layer residual L2-kNN + MSP (8+2)", "Arch. control", "Below +10 pp"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahalanobis (128D)", "Secondary*", "Not promoted*"),
        ("mlp11", "p90_equal", "ResidualMLP conformal 1-max p", "Secondary", "—"),
        ("logreg", "msp_b", "LogReg MSP (held-out scaling)", "Aux. baseline", "Reference"),
        ("logreg", "pca_raw_gate5", "LogReg PCA50 + MSP (5+5)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "msp_b", "LightGBM MSP (held-out scaling)", "Aux. baseline", "Reference"),
        ("lightgbm", "pca_raw_gate5", "LightGBM PCA50 + MSP (5+5)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "pca_raw_gate8", "LightGBM PCA50 + MSP (8+2)", "Aux. gate", "Below +10 pp"),
        ("lightgbm", "max_logit", "LightGBM -max(raw_logits)", "Exploratory**", "Tested at K=9**"),
        ("lightgbm", "energy", "LightGBM -logsumexp", "Exploratory", "—"),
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
                "m_rej": fmt_pct(dr["root_matched"], 2),
                "gain_same": fmt_pp_raw(gain_same, 2, signed=True),
                "gain_mlp": fmt_pp_raw(gain_mlp, 2, signed=True),
                "d_cov": fmt_pct(dr["deployed_coverage"], 2),
                "d_mad": f"{mad_pp:.2f}",
                "d_rej": fmt_pct(dr["root_deployed"], 2),
                "verdict": verdict,
            }
        )

    # Table 4: Positive controls (permutations + GSE167135 leaf)
    t4_scorers = [
        ("mlp11", "msp_b", "ResidualMLP MSP"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2-kNN + MSP (8+2)"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahalanobis"),
        ("logreg", "msp_b", "LogReg MSP"),
        ("lightgbm", "msp_b", "LightGBM MSP"),
        ("lightgbm", "max_logit", "LightGBM -max(raw_logits)"),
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

    # Table 5: Known-root binomial UMI thinning (fixed ATML1p target 2,628 UMI + paired QC>=200 baseline per P0.15/P1.6!)
    thin_map = {(r["model"], r["score"], r["scope"], r["level"]): r for r in ctx["v2_thin"]}
    p442_map = {(r["model"], r["score"], r["scope"]): r for r in ctx["v2_p442"]}
    qc_map = {r["level"]: r for r in ctx["v2_thin_qc"]}
    t5_rows = []
    for lv_key, lv_lbl in (
        ("p100", "100% UMI (unthinned)"),
        ("p050", "50% binomial UMI"),
        ("p025", "25% binomial UMI"),
        ("p010", "10% binomial UMI"),
        ("ATML1p", "ATML1p target (2,628 UMI; med. 2,403)"),
        ("TMMp", "TMMp target (450 UMI)"),
        ("p442", "Pooled TMMp median (442 UMI)"),
    ):
        if lv_key == "p442":
            qc_fail = "0.24%"
            m_all = p442_map[("mlp11", "msp_b", "all")]
            m_ret = p442_map[("mlp11", "msp_b", "retained")]
            l_all = p442_map[("lightgbm", "max_logit", "all")]
            l_ret = p442_map[("lightgbm", "max_logit", "retained")]
        else:
            qc_fail = f"{100.0 * float(qc_map[lv_key]['study_equal_failure']):.2f}%"
            m_all = thin_map[("mlp11", "msp_b", "all", lv_key)]
            m_ret = thin_map[("mlp11", "msp_b", "retained", lv_key)]
            l_all = thin_map[("lightgbm", "max_logit", "all", lv_key)]
            l_ret = thin_map[("lightgbm", "max_logit", "retained", lv_key)]

        def _fmt_ret(row: dict[str, str]) -> str:
            rej_pct = 100.0 * float(row["rejection"])
            drift = float(row["drift_pp"])
            base_pct = rej_pct - drift
            if lv_key == "p100":
                return f"{rej_pct:.2f}% (+0.00)"
            return f"{base_pct:.2f}% → {rej_pct:.2f}% ({fmt_pp_raw(drift, 2)})"

        t5_rows.append(
            {
                "level": lv_lbl,
                "qc_fail": qc_fail,
                "mlp_all": f"{fmt_pct(m_all['rejection'], 2)}% ({fmt_pp_raw(m_all['drift_pp'], 2)})",
                "mlp_ret": _fmt_ret(m_ret),
                "lgb_all": f"{fmt_pct(l_all['rejection'], 2)}% ({fmt_pp_raw(l_all['drift_pp'], 2)})",
                "lgb_ret": _fmt_ret(l_ret),
            }
        )

    # Table 7: Gene ablation decomposition (accurately label two-layer residual variant per P0.9!)
    bcd_f1 = {(r["model"], r["panel"]): r for r in ctx["v2_bcd"] if r["metric"] == "macro_f1"}
    a1_hvg = {r["model"]: r for r in ctx["v2_a1"] if r["family"] == "expression_hvg" and r["metric"] == "macro_f1"}
    mlp_3s_d = find_one(ctx["v2_3seed"], "mlp 3s delta", metric="macro_f1", field="delta_pp")

    t7_rows = []
    for mk, mlbl in (("logreg", "LogReg"), ("mlp", "2-layer residual variant (0.758)"), ("lightgbm", "LightGBM")):
        rb = bcd_f1[(mk, "B")]
        rc = bcd_f1[(mk, "C")]
        rd = bcd_f1[(mk, "D")]
        ra1 = a1_hvg[mk]
        t7_rows.append(
            {
                "model": mlbl,
                "full": fmt(ra1["full"], 3),
                "del_b": f"{fmt_pp_raw(rb['delta_pp'], 2)} (net {fmt_pp_raw(rb['net_pp'], 2)})",
                "del_c": f"{fmt_pp_raw(rc['delta_pp'], 2)} (net {fmt_pp_raw(rc['net_pp'], 2)})",
                "del_d": fmt_pp_raw(rd["delta_pp"], 2),
                "a1_rand": fmt_pp_raw(ra1["random_delta_pp"], 2),
                "d_vs_a1": f"{fmt_pp_raw(ra1['D_minus_random_pp'], 2)} (rank {int(float(ra1['rank']))}/11)",
                "both_pos": f"{ra1['studies_both']}/4 studies",
            }
        )

    # K=9 exact verification & decomposition directly from results/k9/rotations.csv + decision.json + amendment1_check.json
    dec = ctx["k9_dec"]
    a1_res = ctx["k9_a1"]
    sens = ctx["k9_sens"]
    cop = ctx["k9_cop"]
    rot_matched: dict[tuple[str, str, str], dict[str, str]] = {}
    rot_deployed: dict[tuple[str, str, str], dict[str, str]] = {}
    held_by_study: dict[str, list[str]] = {s: [] for s in S_NEW}
    for r in ctx["k9_rot"]:
        if r["study"] in S_NEW:
            key = (r["method"], r["study"], r["held"])
            if r["mode"] == "matched":
                rot_matched[key] = r
                if r["method"] == "lightgbm:max_logit":
                    held_by_study[r["study"]].append(r["held"])
            elif r["mode"] == "deployed":
                rot_deployed[key] = r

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
    k9_interact = k9_o1_sco - k9_o2_sco

    require(abs(k9_tot - float(dec["rejection_improvement_pp"])) < 1e-6, "K=9 total gain mismatch")
    require(abs(k9_o1_sco - float(a1_res["difference_pp"])) < 1e-6, "K=9 Amendment 1 mismatch")
    require(abs((k9_o1_mod + k9_o1_sco) - k9_tot) < 1e-9, "K=9 Order 1 decomposition sum mismatch")
    require(abs((k9_o2_sco + k9_o2_mod) - k9_tot) < 1e-9, "K=9 Order 2 decomposition sum mismatch")

    # Endodermis post-hoc direction across the 23 Endodermis-known rotations on S_new
    endo_lgb = []
    endo_mlp = []
    for s in S_NEW:
        for h in sorted(held_by_study[s]):
            if h == "Endodermis":
                continue
            endo_lgb.append(100.0 * float(rot_matched[("lightgbm:max_logit", s, h)]["endo"]))
            endo_mlp.append(100.0 * float(rot_matched[("mlp11:msp_b", s, h)]["endo"]))
    require(len(endo_lgb) == 23 and len(endo_mlp) == 23, "Expected 23 Endodermis-known rotations")
    endo_lgb_gt90 = sum(1 for v in endo_lgb if v > 90.0)
    endo_mlp_gt90 = sum(1 for v in endo_mlp if v > 90.0)
    endo_lgb_mean = statistics.mean(endo_lgb)
    endo_mlp_mean = statistics.mean(endo_mlp)
    require(endo_lgb_gt90 == 22 and endo_mlp_gt90 == 20, "Unexpected Endodermis >90% rotation count")

    # Verify exact rational match on K=9 primary criteria from primary_exact.csv
    ex_map: dict[tuple[str, str, str], dict[str, str]] = {
        (r["study"], r["held"], r["method"]): r for r in ctx["k9_exact"] if r["study"] in S_NEW
    }
    f_gain = sum(
        sum(
            Fraction(ex_map[(s, h, "lightgbm:max_logit")]["matched_unknown_reject"])
            - Fraction(ex_map[(s, h, "mlp11:msp_b")]["matched_unknown_reject"])
            for h in sorted(held_by_study[s])
        ) / len(held_by_study[s])
        for s in S_NEW
    ) * 100 / len(S_NEW)
    require(abs(float(f_gain) - float(dec["rejection_improvement_pp"])) < 1e-12, "Exact rational K=9 gain mismatch")

    # Shulse absent HVG audit
    shulse_hvg_hits = [int(r["hvg_absent"]) for r in ctx["k9_hvg"]]
    require(len(shulse_hvg_hits) == 7 and max(shulse_hvg_hits) == 0, "Unexpected Shulse absent HVG overlap")

    # Shulse sucrose & COPILOT strata
    st_lookup = {(r["study"], r["stratum"], r["method"], r["mode"]): r for r in ctx["k9_st"]}
    se_new = {(r["method"], r["mode"]): r for r in ctx["k9_se"] if r["cohort"] == "new"}
    tg_new = {(r["tissue_group"], r["method"], r["mode"]): r for r in ctx["k9_tg"] if r["cohort"] == "new"}
    bs_new = {(r["study"], r["method"], r["mode"]): r for r in ctx["k9_bs"] if r["cohort"] == "new"}
    sc_new = {(r["study"], r["mode"]): r for r in ctx["k9_sc"] if r["cohort"] == "new"}
    cl_all = {(r["study"], r["model"]): r for r in ctx["k9_cl"] if r["stratum"] == "all"}

    return {
        "t1_rows": t1_rows,
        "t2_rows": t2_rows,
        "t3_rows": t3_rows,
        "t4_rows": t4_rows,
        "t5_rows": t5_rows,
        "t7_rows": t7_rows,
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
            "sens": sens,
            "cop": cop,
            "o1_mod": k9_o1_mod,
            "o1_sco": k9_o1_sco,
            "o2_sco": k9_o2_sco,
            "o2_mod": k9_o2_mod,
            "interact": k9_interact,
            "ps_tot": k9_ps_tot,
            "ps_o1_mod": k9_ps_o1_mod,
            "ps_o1_sco": k9_ps_o1_sco,
            "ps_o2_sco": k9_ps_o2_sco,
            "ps_o2_mod": k9_ps_o2_mod,
            "endo_lgb_gt90": endo_lgb_gt90,
            "endo_mlp_gt90": endo_mlp_gt90,
            "endo_lgb_mean": endo_lgb_mean,
            "endo_lgb_min": min(endo_lgb),
            "endo_lgb_max": max(endo_lgb),
            "endo_mlp_mean": endo_mlp_mean,
            "endo_mlp_min": min(endo_mlp),
            "endo_mlp_max": max(endo_mlp),
            "st_lookup": st_lookup,
            "se_new": se_new,
            "tg_new": tg_new,
            "bs_new": bs_new,
            "sc_new": sc_new,
            "cl_all": cl_all,
        },
    }


def render_abstract_plain(d: dict[str, object]) -> str:
    """Clean, ~275-word academic Abstract (zero bold, zero nested parens, zero em-dashes, zero internal jargon)."""
    k9 = d["k9"]
    dec = k9["dec"]
    a1 = k9["a1"]
    return (
        "Automated cell-type annotation in plant single-cell RNA sequencing is commonly benchmarked on random data splits, "
        "leaving cross-laboratory transfer, confidence calibration, unseen-tissue rejection, and reference-label dependence "
        "poorly characterized. We first conducted a diagnostic benchmark across four Arabidopsis thaliana root droplet "
        "datasets harmonized in scPlantDB comprising 52,384 closed-set cells across six major root tissues on 32,241 shared "
        "AGI loci plus 7,940 outside-closed-set cells. Five-fold pooled stratified random splits overstated unseen-study "
        "leave-one-study-out Macro-F1 across all 20 study-by-model pairs, with four-study mean drops from +0.105 to +0.191 "
        "driven mainly by bidirectional Columella and lateral root cap confusion, while nearest-centroid classification led "
        f"unseen-study Endodermis F1 ({d['centroid_endo_f1']}). At 90% target coverage, selecting maximum softmax probability "
        "cutoffs on held-out training studies stabilized target-coverage error, whereas temperature scaling improved probability "
        "calibration without removing study-specific Endodermis coverage gaps. Across 24 leave-one-tissue by leave-one-study "
        "rotations, calibrated ResidualMLP rejected only 30.66% of unseen root tissue cells at matched 90% known acceptance "
        "(26.09% under locked deployment), and L2-kNN dual gates gained only +1.07 to +2.84 percentage points, falling below "
        "the pre-specified +10 percentage-point criterion. Binomial UMI thinning, external leaf controls, and 200-model "
        "retraining on independent FACS bulk projections further exposed depth confounding and logit scale drift. We then "
        "evaluated exploratory LightGBM negative maximum raw logit against calibrated ResidualMLP across five held-out "
        "Arabidopsis thaliana root studies (208,755 six-class cells, 28 rotations, 30,766 shared loci across nine studies) "
        "under a SHA-256-frozen protocol with a pre-unblinding RFC 3161 timestamped amendment. The pre-specified primary "
        f"hypothesis was unconfirmed: although matched unseen-tissue rejection rose by {fmt_pp_raw(dec['rejection_improvement_pp'], 3)} "
        f"percentage points across all five studies, selective risk changed by {fmt_pp_raw(dec['risk_delta_pp'], 3)} percentage "
        f"points, locked deployment coverage MAD was {float(dec['locked_mad_pp']):.3f} percentage points, and the Amendment 1 "
        f"score-shift check reached {fmt_pp_raw(a1['difference_pp'], 3)} percentage points, the Endodermis absolute coverage "
        f"gap increased by {fmt_pp_raw(dec['gap_delta_pp'], 3)} percentage points, exceeding the 2 percentage-point upper bound."
    )


def render_markdown(ctx: dict[str, object], d: dict[str, object]) -> str:
    k9 = d["k9"]
    dec = k9["dec"]
    a1 = k9["a1"]
    sens = k9["sens"]
    cop = k9["cop"]
    se_new = k9["se_new"]
    tg_new = k9["tg_new"]
    st_lk = k9["st_lookup"]
    bs_new = k9["bs_new"]
    sc_new = k9["sc_new"]
    cl_all = k9["cl_all"]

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
    a("## 1. Introduction and Related Work")
    a("")
    a(
        "Deploying single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to "
        "simultaneous shifts in protoplast dissociation protocols, developmental zone sampling, reporter backgrounds, sequencing "
        "depth, and reference annotation granularity [Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026]. "
        "While supervised machine learning classifiers and transformer-based annotation architectures report high accuracy under "
        "within-study cross-validation [Abdelaal et al., 2019; Lu et al., 2026], recent cross-domain evaluation of plant scRNA-seq "
        "foundation models on stress prediction demonstrated substantial degradation under experimental shift, with performance "
        "dropping by 20–30 AUROC points across unseen protocols [Fernandez Burda et al., 2026]. Reliable cross-study annotation in "
        "*Arabidopsis thaliana* root scRNA-seq therefore requires four properties beyond random-split accuracy: (1) stable closed-set "
        "classification on unseen laboratories; (2) transferable probability calibration and selective-acceptance cutoffs [Guo et al., "
        "2017; Yu et al., 2022; Jones et al., 2021; Rabanser & Papernot, 2025]; (3) rejection of genuinely unmodeled root tissues "
        "under simultaneous study and lineage shift [Khatri & Bonn, 2022; Lopez-De-Castro et al., 2025; Corbetta et al., 2026, "
        "which applies graph- and ontology-constrained conformal prediction sets]; and (4) robustness to silver-standard reference "
        "label provenance and library-depth confounding."
    )
    a("")
    a(
        "We present a two-stage benchmark restricted to *Arabidopsis thaliana* root droplet scRNA-seq. First, across four diagnostic "
        "studies (52,384 closed-set cells across six major root tissues plus 7,940 outside-closed-set cells), we evaluate closed-set "
        "generalization, 90%-target confidence-threshold transfer, unseen-tissue rejection across 24 leave-one-tissue × leave-one-study "
        "rotations, synthetic count permutations, external leaf controls [Lopez-Anido et al., 2021], binomial UMI thinning, multi-source "
        "label concordance with 200-model retraining on independent FACS-sorted references [Li et al., 2016; Gifford et al., 2008], "
        "single-category confounder gene ablations, and numerically converged neural feature attributions. Second, because exploratory "
        "screening on the four diagnostic studies highlighted LightGBM negative maximum raw logit as a candidate unseen-tissue scorer, "
        "we locked a frozen nine-study evaluation protocol (SHA-256 checksum recorded before any outer-fold evaluation on five held-out "
        "*A. thaliana* root studies; 208,755 six-class cells, 28 rotations) together with a pre-unblinding RFC 3161 timestamped "
        "amendment, and report the complete nine-study outcome alongside all pre-specified sensitivity analyses."
    )
    a("")
    a("## 2. Cohorts, Screening Criteria, and Overlap Audit")
    a("")
    a("### 2.1 Four-Study Diagnostic Cohort (K = 4)")
    a("")
    a(
        "Five candidate *A. thaliana* root droplet scRNA-seq datasets cataloged in scPlantDB [He et al., 2024] were screened "
        "prior to modeling. SRP330542 [Graeff et al., 2021] contained exclusively brassinosteroid-treated libraries with zero "
        "untreated wild-type controls and was excluded before modeling. Across the four eligible studies—SRP171040 [Ryu et al., 2019], "
        "SRP173393 [Denyer et al., 2019], SRP182008 [Zhang et al., 2019], and SRP235541 [Wendrich et al., 2020] (9 Col-0 wild-type "
        "or developmental GFP/YFP reporter libraries across 19 sequencing runs)—88,520 H5AD records were deduplicated by composite "
        "cell key (13,116 consistent duplicates collapsed to highest UMI; 316 label-conflicting rows removed) and filtered to remove "
        "14,764 mutant records (rhd6, gl2, shr-3). All 60,324 retained cells passed conservative quality control (≥ 200 detected genes, "
        "> 0 UMI) on the shared 32,241-gene TAIR10/Araport11 AGI universe (Figure 1a, Table 1)."
    )
    a("")
    a("![Figure 1: Diagnostic cohort selection, parallel closed/outside partition, tissue mix, and split sizes](../figures/fig1_cohort_splits.png)")
    a("")
    a("| Study | Source reference | H5AD rows | Closed-set n | Outside n | Ref. Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in d["t1_rows"]:
        a(
            f"| {r['study']} | {r['author']} | {r['h5ad']} | {r['closed']} | {r['outside']} | "
            f"{r['endo_n']} ({r['endo_pct']}) | {r['lodo_train']} | {r['suberin']} |"
        )
    a("| **Total (K = 4)** | **4 eligible studies** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | **—** | **90 / 4,789 (1/4 ≥ 50)** |")
    a("")
    a(
        "Ontology harmonization (`configs/cell_ontology_map.csv`) partitioned the 60,324 QC-passing cells into 52,384 closed-set "
        "cells across six universally represented root tissues (Columella, Cortex, Endodermis [4,879 cells], Epidermis, LRC, Stele; "
        "Figure 1b) and 7,940 outside-closed-set cells (3,584 cell-cycle phase [G2/M phase 1,619, S phase 1,425, G1/G0 phase 540], "
        "1,795 Meristematic cell, 1,393 Unknow, 911 unresolved parent Root cap, and 257 Stem cell niche). Because 96.8% of those "
        "7,940 cells represent cell-cycle states, meristematic progenitors, unassigned clusters, or parent Root cap labels subsuming "
        "Columella and LRC, they cannot serve as a controlled unseen-tissue test, motivating the leave-one-tissue × leave-one-study "
        "design in Section 3.2. Descriptive counts for the 6-locus suberin-associated Endodermis panel (AT3G11430, AT5G58860, "
        "AT5G41040, AT5G22500, AT3G44540, AT3G44550 [Serra & Geldner, 2022]; ≥ 2 of 6 detected) were 3, 0, 84, and 3 across the "
        "four studies (Supplementary Figure S2); because only 1 of 4 studies met the 50-cell support floor, suberin subgroup "
        "modeling was not performed and no causal inference regarding protoplasting resistance is drawn."
    )
    a("")
    a("### 2.2 Nine-Study Expansion Screening and Sample-Overlap Audit (K = 9)")
    a("")
    a(
        "All 14 *A. thaliana* root entries in scPlantDB's 30-entry *A. thaliana* atlas catalog were audited before protocol freeze. "
        "Beyond the four diagnostic studies (S_old) and excluded SRP330542, five candidate entries were excluded because they lacked "
        "untreated wild-type droplet root libraries (mutants only, single-nucleus RNA-seq, or reporter-sorted subsets). Five "
        "independent wild-type droplet studies met all admission criteria as the held-out evaluation cohort (S_new): SRP166333 "
        "[Jean-Baptiste et al., 2019; 2 libraries, 10,668 six-class cells, 4 present classes lacking Columella and LRC], SRP169576 "
        "[Shulse et al., 2019; Drop-seq, 10 libraries, 22,747 cells], SRP267870 [Shahan et al., 2022; 11 fresh wild-type libraries, "
        "115,344 cells], SRP285817 [Gala et al., 2021; 2 untreated control libraries, 5,575 cells], and SRP394711 [Nolan et al., 2023; "
        "6 untreated control libraries, 54,421 cells]. Heat-shock, bulk, bent-root, brassinosteroid/solvent-treated, mutant, and "
        "cross-study reused libraries were filtered out before modeling. In SRP169576, libraries A–C (1% sucrose, 13,807 cells) were "
        "admitted prior to protocol lock alongside libraries D–J (no sucrose, 8,940 cells) to harmonize basal growth medium with the "
        "remaining studies and were tracked in a pre-specified sucrose stratification."
    )
    a("")
    a(
        "Explicit provenance and leakage auditing excluded three libraries in SRP267870 that reused S_old runs (pp1 / GSM3490689 "
        "from SRP171040, and dc1 / GSM3511858 and dc2 / GSM3511859 from SRP173393) and one library in SRP394711 that reused an "
        "earlier atlas run (sc_1 / GSM4625993). Across all 36 study pairs and all 903 physical-library pairs in the admitted K = 9 "
        "cohort (including all 156 SRP267870 × S_old and 372 S_old × S_new library pairs), automated accession and expression-hash "
        "checks verified zero GSM, SRX, BioSample, and SRR overlaps (28/36 study pairs GSM-comparable because SRP182008 carries no "
        "GEO GSM entries) and zero identical 32,241-AGI raw count profiles. The admitted K = 9 cohort totals 40 libraries (119 SRR "
        "runs) and 261,139 six-class cells (S_new: 31 libraries, 100 SRR runs, 208,755 six-class cells), sharing 30,766 expressed "
        "AGI loci across all nine studies while modeled on the fixed 32,241-AGI feature axis (1,475 loci are structurally zero in "
        "Drop-seq SRP169576 and had 0/2,000 overlap with training HVGs in all 7/7 SRP169576 fits)."
    )
    a("")
    a("## 3. Methods")
    a("")
    a("### 3.1 Partition Design, Preprocessing, Classifiers, and Calibration")
    a("")
    a(
        "**Closed-set split structure (K = 4).** Across the 52,384 closed-set cells, 33 splits were constructed: 5 pooled "
        "stratified random splits (stratified jointly by study and canonical cell type across all four studies), 4 outer "
        "leave-one-study-out (LODO) folds, 12 capacity-matched in-domain inner folds (3 random splits per outer training pool), "
        "and 12 held-out-study inner folds (3 inner-LODO folds per outer training pool). Minimum training Endodermis support was "
        "3,903 cells (random), 2,649 (outer LODO), 1,637 (in-domain inner), and 1,306 (held-out-study inner). Within every training "
        "partition independently, top 2,000 highly variable genes (HVGs) were selected strictly on training raw integer UMI counts "
        "via Seurat v3 (`flavor=\"seurat_v3\"`, `batch_key=\"study\"` whenever ≥ 2 training studies were present), followed by "
        "full-axis CP10K normalization, log1p transformation, and training-fitted per-gene z-score standardization clipped to "
        "[−10, +10]. Auditing cohort sum-of-squares against upstream Scanpy Welford variance accumulation across 100 closed-set "
        "and leave-tissue training splits confirmed 2,000/2,000 identical HVGs in 96/100 splits and a single tie-boundary swap "
        "(1,999/2,000 shared HVGs, 100% identical standardization on shared genes) in 4/100 splits."
    )
    a("")
    a(
        "**Model families and weight provenance.** Five closed-set configurations were benchmarked on K = 4 using deterministic "
        "GPU/CPU weights: Centroid (L2-normalized class-mean cosine baseline), L2-regularized multinomial logistic regression "
        "(LogReg; L-BFGS, C = 1.0, max_iter = 200, balanced class weights), LightGBM (300 trees, learning rate 0.05, 31 leaves, "
        "min_child_samples = 20, row/feature subsampling 0.8, balanced class weights, seed 20261222), single-seed ResidualMLP "
        "(seed 20261222; 579,462 parameters on 2,000 HVGs: [256, 128] with LayerNorm, SiLU, Dropout 0.2, and a bias-free linear "
        "skip 256 → 128 summed with the main projection; AdamW lr = 10⁻³, weight decay 10⁻⁴, batch size 512, 30 epochs, "
        "class-weighted cross-entropy), and a 3-seed ResidualMLP probability ensemble (seeds 20261222–20261224). Closed-set "
        "Tables 2 and S1–S2 retain the original K = 4 GPU baseline weights; all K = 4 leave-tissue OOD, permutation, leaf, "
        "UMI-thinning, FACS-retraining, and converged attribution experiments use deterministic CPU-retrained ResidualMLP weights "
        "whose four-study outer-LODO Macro-F1 (0.7086, 0.7151, 0.7405, 0.8869; mean 0.7628) matched the 3-seed GPU reference "
        "within 1.0 pp in all 4/4 studies. A two-layer residual variant (four-study closed-set mean 0.7580) is reported alongside "
        "ResidualMLP as an architecture control."
    )
    a("")
    a(
        "**Calibration and selective acceptance.** For every probabilistic classifier on each outer LODO fold, three calibration "
        "states were compared at 90% target coverage: in-domain scaling (temperature T ∈ [0.05, 20] fitted by NLL and 90% MSP "
        "cutoff τ selected on the 3-fold in-domain inner out-of-fold logits), held-out-study scaling (T ∈ [0.05, 20] and τ "
        "selected on inner-LODO held-out-study logits), and uncalibrated with held-out-study cutoff (T = 1, τ selected on the same "
        "inner-LODO held-out-study logits). Cells were accepted when calibrated MSP ≥ τ."
    )
    a("")
    a("### 3.2 Leave-One-Tissue × Leave-One-Study OOD Benchmark and Operating Conventions")
    a("")
    a(
        "To evaluate unseen-tissue rejection under simultaneous laboratory and tissue shift, each study s and each root tissue t "
        "were held out together. In K = 4 this yields 24 outer rotations (3 inner-LODO calibration folds each; 72 inner + 24 outer "
        "= 96 fits per model family). Every scorer is evaluated under two parallel conventions: (1) **Matched 90% known-tissue "
        "acceptance**, setting an oracle per-rotation cutoff on held-out known queries at exact 90.0% known acceptance to isolate "
        "ranking separation (unknown rejection rate, selective risk, Endodermis acceptance C_endo, and absolute gap |C_endo − 90%|); "
        "and (2) **Locked inner-LODO deployment**, freezing thresholds strictly on inner-LODO training folds without accessing the "
        "held-out study to measure realized known acceptance, target deviation MAD (mean |c − 90%|), and deployed unseen-tissue "
        "rejection. Primary K = 4 dual gates combined held-out-study MSP with k-nearest-neighbor distance (k = 50 in L2-normalized "
        "128D ResidualMLP penultimate embeddings or raw 50-component PCA space) by splitting the 10% abstention budget on calibration "
        "known cells into 5% MSP + 5% kNN (denoted 5+5) or 8% MSP + 2% kNN (denoted 8+2), tested against a pre-specified +10.0 pp "
        "matched rejection criterion. Secondary scorers included 128D penultimate Mahalanobis distance (pooled within-class covariance "
        "with n − 5 denominator and symmetric pseudoinverse rcond = 10⁻¹²), class-conditional conformal prediction sets (α = 0.10 "
        "and 1 − max_c p_c), negative maximum raw logit (−max_c z_c), negative logsumexp energy, Shannon entropy, and two trivial "
        "sequencing-depth baselines (detected AGI count and expression fraction)."
    )
    a("")
    a("### 3.3 Positive Controls, UMI Thinning, Multi-Source Label Audit, Attribution, and Ablations")
    a("")
    a(
        "**Synthetic permutations and external leaf controls.** Three count-matrix permutations were applied exclusively to "
        "known-tissue cells of each held-out outer study restricted to the fold's 2,000 training HVGs: bi-marginal swaps (8-pass "
        "raw integer count swaps preserving exact cell and gene totals), gene-wise column shuffling in log1p(CP10K), and within-cell "
        "raw HVG integer shuffling. External cross-organ controls comprised 5,349 wild-type *A. thaliana* leaf cells from GSE167135 "
        "/ SRP307169 [Lopez-Anido et al., 2021; 1,938 Mesophyll and 3,411 Leaf guard cells across deep ATML1p library SRX10136411 "
        "and three shallow TMMp libraries SRX10136412–14]. To decouple depth sensitivity from organ shift, all 52,384 known-root "
        "cells underwent binomial UMI thinning to 50%, 25%, and 10% UMI, as well as absolute target medians matching ATML1p "
        "mesophyll (2,628 UMI target; realized root thinned median 2,403 UMI), TMMp mesophyll (450 UMI), and pooled TMMp median "
        "(442 UMI), evaluated on both all cells and the paired subset retaining ≥ 200 detected AGIs."
    )
    a("")
    a(
        "**Multi-source label audit and 200-model FACS retraining.** Cell-level scPlantDB annotations were audited against "
        "CellBlaster (48,532 matched six-class cells), Shahan et al. (2022) (11,002 matched cells on three reused SRP171040 and "
        "SRP173393 libraries), and a cluster-free FACS-sorted bulk reference constructed from 39 sorted root RNA-seq libraries in "
        "Li et al. (2016) (PRJNA323955; 13 reporter lines × 3 replicates, excluding WOX5 and SCR). Nine KCl-control ATH1 microarrays "
        "in Gifford et al. (2008) (GSE7631: GSM184476–78 E4722 LRC, GSM184485–87 E1001 Epidermis+Cortex, GSM184522–24 WOL Stele) "
        "were used exclusively to screen WER-derived LRC markers because GSE7631 lacks Columella and merges populations. Each cell "
        "was assigned by 1,120-gene Pearson correlation to the bulk tissue profiles computed on the same single-cell expression "
        "matrix; consequently, FACS-retrained closed-set Macro-F1 (200 fits across 4 closed + 96 leave-tissue splits for ResidualMLP "
        "and LightGBM) reflects predictability of expression-derived targets and is not directly comparable to scPlantDB closed-set F1."
    )
    a("")
    a(
        "**Feature attributions and single-category gene ablations.** Unscaled Endodermis scores across all 4,879 reference "
        "Endodermis cells were attributed via standardized feature-coefficient products (x · coef for LogReg, signed by coef and "
        "weighted by |x · coef| for absolute ranking), native TreeSHAP (`pred_contrib=True`) for LightGBM [Lundberg et al., 2020], "
        "and Integrated Gradients [Sundararajan et al., 2017] for ResidualMLP. To resolve 64-step uniform midpoint quadrature "
        "non-convergence near the first LayerNorm, we applied the substitution α = t⁴ (dα = 4 t³ dt) with 256-point composite "
        "Gauss–Legendre quadrature in float64 from both the zero baseline (4,879 cells) and 50 stratified real training-cell "
        "references per outer fold (243,950 paths per MLP architecture; 487,900 paths across ResidualMLP and the two-layer variant), "
        "updating 12-test Benjamini–Hochberg FDR hypergeometric enrichment [Benjamini & Hochberg, 1995] against the 6-AGI Shahan "
        "et al. (2022) Endodermis panel (AT1G16390, AT1G30750, AT3G54220, AT4G16270, AT5G46600, AT5G57620). Single-category "
        "deletions of organellar (120 ATMG/ATCG loci), cytosolic 80S ribosomal (246 loci [Salih et al., 2020]), and bulk "
        "protoplasting-induced genes (3,533 loci [Denyer et al., 2019]) were evaluated on LogReg, the two-layer residual MLP "
        "variant, and LightGBM against 10 expression-matched random draws (756 fits), 10 training-HVG-matched random controls "
        "(120 fits), and 3-seed paired MLP fits (16 fits)."
    )
    a("")
    a("### 3.4 Frozen Nine-Study Evaluation Protocol and Pre-Unblinding Amendment 1 (K = 9)")
    a("")
    a(
        "Prior to any outer-fold model fit or metric evaluation on S_new, the K = 9 evaluation protocol was cryptographically "
        "frozen (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 "
        f"`{ctx['prereg_md_sha']}`; 15-file archive `RootCellAI_v2_PREREG_v1.0_EN.zip`, SHA-256 `{ctx['prereg_zip_sha']}`). "
        "Each outer rotation in K = 9 trains on 8 studies (5 known tissues) and calibrates thresholds across 8 inner-LODO folds "
        "(each trained on 7 studies), totaling 216 inner + 52 outer + 9 closed splits = 277 splits × 3 models (831 model fits). "
        "On S_new (28 primary rotations; 23 rotations where Endodermis is a known class), confirming the primary hypothesis "
        "comparing frozen LightGBM −max(raw_logits) against frozen ResidualMLP held-out-study MSP required passing all four "
        "criteria simultaneously: (1) equal-study matched-90% unknown rejection gain ≥ +10.0 pp with ≥ 4/5 S_new studies positive; "
        "(2) equal-study matched-90% selective risk change ≤ +1.0 pp; (3) tissue-equal matched-90% Endodermis absolute coverage "
        "gap change ≤ +2.0 pp across the 23 Endodermis-known rotations; and (4) locked 8-inner-fold deployed known-acceptance "
        "MAD ≤ 5.0 pp."
    )
    a("")
    a(
        "Prior to unblinding any S_new outer evaluation, at fold 113 of 277, Amendment 1 was filed and timestamped via DigiCert "
        "RFC 3161 (`2026-12-30 20:28:55 UTC+8`, `12:28:55 UTC`; archive `preregistration/amendment1/amendment1_bundle.zip`, "
        f"SHA-256 `{ctx['a1_zip_sha']}`), adding a fifth condition requiring LightGBM −max(raw_logits) to exceed LightGBM "
        "held-out-study MSP by strictly more than +3.0 pp on S_new (a margin chosen knowing the K = 4 difference of +6.69 pp). "
        "The full K = 9 run executed in a single deterministic process on an AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU "
        "workstation after passing a 53/53 forward-versus-reversed blind bitwise parity check on SRP171040 ↔ SRP173393, running "
        "CPU LightGBM concurrently with GPU ResidualMLP and float64 L-BFGS LogReg (`sparse64.cu`, whose digest is locked in "
        "`identity.json` inside the RFC 3161-timestamped Amendment 1 archive)."
    )
    a("")
    a("## 4. Results")
    a("")
    a("### 4.1 Closed-Set Generalization and Threshold Transfer on the Diagnostic Cohort (K = 4)")
    a("")
    a(
        f"Across all 20 study-by-model pairs on identical closed-set cells (Table 2, Figure 2a–c, Supplementary Table S1), "
        f"5-fold pooled stratified random splits overstated unseen-study LODO Macro-F1, with per-study drops ranging from "
        f"{d['pair_drop_min']} to {d['pair_drop_max']} (+0.260 across all three individual MLP seeds) and four-study equal-mean "
        f"drops of +0.105 (Centroid, 0.833 → 0.728), +0.167 (LogReg, 0.920 → 0.753), +0.185 (single-seed MLP, 0.940 → 0.755), "
        f"+0.184 (3-seed MLP ensemble, 0.944 → 0.760), and +0.191 (LightGBM, 0.955 → 0.764). Roughly 71% of LightGBM's random-split "
        f"advantage over Centroid vanished on unseen studies (+0.122 → +0.036). Errors concentrated in bidirectional Columella ↔ LRC "
        f"confusion whose dominant direction reversed between SRP171040 (78% Columella → LRC in single-seed MLP, 82% in LightGBM) "
        f"and SRP173393 (65% LRC → Columella in single-seed MLP, 77% in LightGBM; Figure 3a, Supplementary Figure S1), while "
        f"Centroid led unseen-study Endodermis F1 ({d['centroid_endo_f1']} vs. 0.82–0.84; Figure 3b–c)."
    )
    a("")
    a("![Figure 2: Pooled random splits vs. unseen-study (LODO) Macro-F1, paired drop, and per-class F1](../figures/fig2_rq1_generalization.png)")
    a("")
    a("| Model (K = 4 closed-set baseline) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | In-domain |c−0.90| (pp) | Held-out |c−0.90| (pp) | Uncal. |c−0.90| (pp) | Held-out − In-dom. Endo gap (pp) | Held-out − In-dom. Risk (pp) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["t2_rows"]:
        a(
            f"| {r['model']} | {r['f1_r']} | {r['f1_l']} | {r['df1']} | {r['ap_l']} | "
            f"{r['dev_a']} | {r['dev_b']} | {r['dev_u']} | {r['d_gap']} | {r['d_risk']} |"
        )
    a("")
    a("![Figure 3: Single-seed MLP four-study LODO confusion matrices and Endodermis AP/F1 comparison](../figures/fig3_confusion_pr.png)")
    a("")
    a(
        "Under 90%-target MSP threshold transfer (Figure 4, Figure 5, Supplementary Table S2), comparing in-domain scaling, "
        "held-out-study scaling, and uncalibrated held-out-study cutoffs separated two mechanisms: selecting the cutoff on held-out "
        "training studies stabilized coverage (cutting single-seed MLP mean |c − 0.90| from 7.7 pp under in-domain scaling to "
        "2.4 pp with held-out-study scaling and 2.2 pp without temperature scaling; 51–66 equal-budget cell swaps per study, "
        "< 0.75%), whereas held-out-study temperature scaling specifically improved probability calibration (reducing single-seed "
        "MLP NLL from 1.66 uncalibrated and 0.79 in-domain to 0.63, and 15-bin ECE from 0.166 and 0.130 to 0.075), while leaving "
        "study-specific Endodermis coverage gaps (−8.8 to +6.5 pp) unresolved."
    )
    a("")
    a("![Figure 4: Reliability diagrams and four-model NLL, ECE, and Brier comparison](../figures/fig4_calibration_reliability.png)")
    a("")
    a("![Figure 5: Selective risk-coverage trajectories, deviation and Endodermis gap, and threshold switches](../figures/fig5_rq2_selective_transfer.png)")
    a("")
    a("### 4.2 Unseen-Tissue Rejection Failure and Scorer Contrasts (K = 4)")
    a("")
    a(
        "Across 24 leave-one-tissue × leave-one-study rotations on CPU-retrained ResidualMLP (Table 3, Figure 6a–b), held-out-study "
        "calibrated ResidualMLP MSP rejected only 30.66% of unseen root tissue cells at matched 90% known acceptance (69.34% "
        "misaccepted as known tissues; study means 23.61%–37.81%) and 26.09% under locked deployment (91.46% realized known "
        "acceptance, MAD 2.40 pp). Pre-specified L2-kNN + MSP dual gates did not meet the pre-specified +10.0 pp criterion: "
        "ResidualMLP 5+5 and 8+2 gained only +1.07 pp (31.72%, 4/4 studies positive, risk −0.13 pp, Endodermis abs. gap +0.38 pp, "
        "deployed MAD 2.32 pp) and +2.84 pp (33.50%, 4/4 positive, risk −0.21 pp, Endodermis abs. gap +0.68 pp, deployed MAD "
        "2.35 pp, deployed rejection 29.61%). The two-layer residual architecture control confirmed the same result (MSP 31.22% / "
        "26.99%; 5+5 +0.46 pp; 8+2 +1.58 pp)."
    )
    a("")
    a("![Figure 6: Cross-study leave-tissue OOD rejection benchmark, dual conventions, 2x2 distance grid, and subgroups](../figures/fig6_ood_rejection_benchmark.png)")
    a("")
    a("| Model & OOD scorer (24 rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. own MSP (pp) | Δ vs. ResidualMLP MSP (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Status |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in d["t3_rows"]:
        a(
            f"| {r['scorer']} | {r['role']} | {r['auroc']} | {r['m_rej']} | {r['gain_same']} | "
            f"{r['gain_mlp']} | {r['d_cov']} | {r['d_mad']} | {r['d_rej']} | {r['verdict']} |"
        )
    a("")
    a(
        "*Notes on Table 3:* \\* ResidualMLP Mahalanobis was pre-specified as a secondary diagnostic score; under locked deployment "
        "its gain over MSP shrank from +14.77 pp (45.42%) to +8.53 pp (34.63%) as known coverage drifted to 92.91%, and its matched "
        "Endodermis absolute coverage gap widened by +2.32 pp (> 2.0 pp), so it was not promoted. \\*\\* LightGBM −max(raw_logits) "
        "emerged during exploratory screening (54.17% / 55.24% rejection, +23.51 pp matched gain over ResidualMLP MSP, deployed "
        "known acceptance 89.71%, MAD 3.01 pp) and was locked for independent K = 9 testing (Section 4.6)."
    )
    a("")
    a(
        "**2×2 representation grid, conformal sets, and tissue routing (Figure 6c–d, Supplementary Table S3).** Across all eight "
        "dual-gate combinations of MLP 128D vs. PCA50 and Raw vs. L2 normalization on ResidualMLP, matched gains never exceeded "
        "+3.87 pp (MLP 128D Raw 8+2 at 34.52% / 30.65%). Standalone MLP 128D kNN reached 38.64% / 33.05% (Raw) and 38.09% / 32.07% "
        "(L2), whereas PCA50 gates suffered severe cross-study scale drift under deployment (16.45% Raw 8+2 and 16.15% L2 8+2 on "
        "ResidualMLP; on LightGBM, PCA50 + MSP 5+5 and 8+2 reduced matched rejection by −3.86 and −9.26 pp [43.62% and 38.23% vs. "
        "47.48%] and reduced deployed rejection by −9.49 and −19.64 pp [41.54% and 31.39% vs. 51.03%]). Class-conditional conformal "
        "sets at α = 0.10 produced empty-set rejection on only 0.10%–1.41% of unseen-tissue cells across all four models (expanding "
        "set size instead), while 1 − max_c p_c gained +2.83 pp matched on ResidualMLP (33.49%) but dropped −3.29 pp under "
        "deployment (22.80% at 93.08% known coverage). Stratifying held-out tissues into the four non-root-cap tissues (Cortex, "
        "Endodermis, Epidermis, Stele) versus the root-cap pair (Columella, LRC; Figure 6d) showed stronger matched rejection on "
        "the four non-root-cap tissues (34.05% vs. 23.86% on ResidualMLP MSP; 63.84% vs. 34.83% on LightGBM −max(raw_logits)), "
        "as misaccepted unseen Columella cells routed predominantly to LRC, unseen LRC routed to Columella and Epidermis, and "
        "unseen Cortex or Endodermis routed to adjacent ground tissues."
    )
    a("")
    a("### 4.3 Positive Controls, Leaf Depth Confounding, and Known-Root UMI Thinning")
    a("")
    a(
        "Evaluating synthetic count permutations and external GSE167135 leaf cells in both operating conventions (Table 4, "
        "Figure 7a–b, Supplementary Table S4) exposed both a permutation-control failure and strong within-study depth confounding. "
        "On bi-marginal permutations preserving cell and gene count totals, ResidualMLP MSP rejected 30.90% / 26.15% (matching "
        "real held-out root tissues at 30.66% / 26.09%), while both LightGBM −max(raw_logits) (41.3% matched vs. 54.2% real unseen "
        "root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected *fewer* bi-marginal permutations than real unseen root tissues; "
        "rejection rose sharply only when within-cell HVG co-expression was destroyed (49.99% / 43.03% for ResidualMLP MSP; "
        "84.92% / 84.45% for LightGBM −max(raw_logits)). On GSE167135 leaf cells (1,938 Mesophyll and 3,411 Leaf guard cells), "
        "ResidualMLP MSP rejected 28.16% / 23.84% of mesophyll and 48.78% / 41.52% of guard cells (LightGBM MSP: 57.40% / 57.38% "
        "and 82.34% / 83.71%; LightGBM −max(raw_logits): 89.15% / 89.01% and 93.72% / 92.91%). However, GSE167135 is heavily "
        "depth-confounded across reporter libraries: the trivial Detected AGIs baseline alone rejected 58.37% matched / 58.27% "
        "deployed of guard cells (20.37% / 16.81% on mesophyll), jumping from 2.90% deployed guard-cell rejection in deep ATML1p "
        "(SRX10136411, median 5,409 guard / 2,628 mesophyll UMI) to 92.71%–96.42% across the three shallow TMMp libraries "
        "(SRX10136412–14, median 473–510 guard / 406–475 mesophyll UMI; Figure 7b). Because GSE167135 is a single external study, "
        "organ, study, reporter line, and sequencing depth remain confounded."
    )
    a("")
    a("![Figure 7: Permutations, GSE167135 leaf depth confounding, known-root UMI thinning, and multi-source label audit](../figures/fig7_controls_depth_labels.png)")
    a("")
    a("| Model & scorer (Matched 90% / Deployed %) | Held-out Root | Bi-marg. Perm. | Gene Perm. | Cell Perm. | Leaf Mesophyll | Leaf Guard Cell |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for r in d["t4_rows"]:
        a(f"| {r['scorer']} | {r['root']} | {r['joint']} | {r['col']} | {r['cell']} | {r['meso']} | {r['guard']} |")
    a("")
    a(
        "**Known-root binomial UMI thinning (Table 5, Figure 7c).** Thinning all 52,384 known-root cells directly measured false "
        "rejection induced by depth loss under locked deployment cutoffs. At 10% UMI retention (42.70% equal-study secondary QC "
        "failure < 200 genes), LightGBM −max(raw_logits) deployed false rejection drifted by +20.91 pp (10.29% → 31.20%) across all "
        "cells and +7.22 pp (8.49% → 15.71%) on the paired QC-retained subset (ResidualMLP MSP: +5.15 pp all / +2.51 pp "
        "QC-retained), confirming that unnormalized tree logits are sensitive to depth attenuation. Conversely, at TMMp mesophyll "
        "median depth (450 UMI, 0.21% QC failure; pooled 442 UMI, 0.24% QC failure), LightGBM −max(raw_logits) rejected 19.47% "
        "(450 UMI) and 19.63% (442 UMI) of thinned root cells—72.85 pp below its 92.31% deployed rejection on same-depth TMMp leaf "
        "mesophyll (n = 155 cells across the three TMMp libraries: 46 + 63 + 46)—showing that cross-organ mesophyll rejection is "
        "not driven by UMI depth alone."
    )
    a("")
    a("| Binomial UMI thinning level (n = 52,384 root) | Equal-study <200 AGI fail | ResidualMLP MSP All (Δ pp) | ResidualMLP MSP QC≥200 (base → thin, Δ pp) | LGBM max-logit All (Δ pp) | LGBM max-logit QC≥200 (base → thin, Δ pp) |")
    a("|---|---:|---:|---:|---:|---:|")
    for r in d["t5_rows"]:
        a(f"| {r['level']} | {r['qc_fail']} | {r['mlp_all']} | {r['mlp_ret']} | {r['lgb_all']} | {r['lgb_ret']} |")
    a("")
    a("### 4.4 Multi-Source Label Independence Audit and 200-Model FACS Retraining")
    a("")
    a(
        "Cell-level concordance auditing across external annotation sources (Table 6, Figure 7d) established three findings: "
        "(1) CellBlaster is non-independent of scPlantDB, agreeing on 100.00% (κ = 1.000) of all 48,532 shared six-class cells "
        "(49,679/49,679 extended cells); (2) Shahan et al. (2022) agrees on 87.75% (κ = 0.845) of 11,002 shared six-class cells "
        "across three reused SRP171040 and SRP173393 libraries, with disagreement concentrated in Columella → LRC (57.03%) and "
        "overlap skewed toward deeper cells (matched median 11,205.5 UMI vs. 1,533 UMI unmatched); and (3) cluster-free FACS bulk "
        "projections (PRJNA323955 + GSE7631 LRC screen) agree with scPlantDB on 60.42% (κ = 0.524) of all 52,384 cells, driven "
        "primarily by root-cap boundary reassignment (58.02% of scPlantDB Columella assigned to FACS LRC)."
    )
    a("")
    a("| Label source & training scope | Shared 6-class n | Concordance (%) | Cohen's κ | ResidualMLP F1 | LightGBM F1 | Matched-90% OOD Δ vs. ResidualMLP MSP | Deployed Known Acc. MAD |")
    a("|---|---:|---:|---:|---:|---:|---|---|")
    a("| scPlantDB (K = 4 CPU baseline) | 52,384 | 100.00% | 1.000 | 0.763 | 0.763 | MLP 8+2: +2.84 pp; LGBM max-logit: +23.51 pp | MLP 8+2: 2.35 pp; LGBM: 3.01 pp |")
    a("| CellBlaster vs. scPlantDB (shared origin) | 48,532 | 100.00% | 1.000 | 0.769 | 0.768 | Identical to scPlantDB on shared cells | Non-independent source |")
    a("| Shahan 2022 vs. scPlantDB (3 reused libs) | 11,002 | 87.75% | 0.845 | 0.755 | 0.768 | Fixed-weight subset check (K = 2) | High-UMI subset (11.2k med.) |")
    a("| FACS reference (fixed scPlantDB weights) | 52,384 | 60.42% | 0.524 | 0.554 | 0.554 | MLP 5+5 / 8+2: +0.61 / +1.81; LGBM: +16.13 pp | MLP 8+2: 2.81 pp; LGBM: 5.47 pp |")
    a("| **FACS reference (200-model full retrain)** | **52,384** | **60.42%** | **0.524** | **0.854** | **0.879** | **MLP 5+5 / 8+2: +1.94 / +3.75; LGBM: +13.59 pp** | **MLP 8+2: 5.34 pp (>5); LGBM: 7.86 pp (>5)** |")
    a("")
    a(
        "Full 200-model retraining under FACS labels yielded closed-set LODO Macro-F1 of 0.854 (ResidualMLP) and 0.879 (LightGBM) "
        "on these expression-projected targets. Primary OOD ordering persisted while revealing deployment instability in both model "
        "families: FACS-retrained ResidualMLP dual gates remained below the +10 pp criterion (+1.94 pp for 5+5, +3.75 pp for 8+2, "
        "3/4 studies positive), with ResidualMLP 8+2 breaching the 5.0 pp deployment MAD limit (5.34 pp > 5.0 pp). FACS-retrained "
        "LightGBM −max(raw_logits) retained a +13.59 pp matched-90% gain over FACS-retrained ResidualMLP MSP (4/4 positive, "
        "+12.33 to +14.81 pp, selective risk −1.17 pp, Endodermis gap +0.01 pp), while its locked deployment MAD rose to 7.86 pp "
        "(> 5.0 pp) due to cross-study logit scale drift."
    )
    a("")
    a("### 4.5 Single-Category Gene Ablations and Converged Neural Attributions")
    a("")
    a(
        "**Single-category gene ablations and HVG-matched controls (Table 7, Figure 8c–d).** Auditing HVG overlap across all 33 "
        "K = 4 splits showed that organellar genes (120 loci) entered 0 training HVGs in all 33/33 splits, cytosolic 80S ribosomal "
        "genes (246 loci) entered 0–27 HVGs (1, 17, 20, 17 on outer LODO folds), and Denyer bulk protoplasting-induced genes "
        "(3,533 loci) entered 460–597 HVGs (554, 496, 490, 540), establishing that feature replacement in the 3,873-gene union "
        "ablation was driven almost entirely by protoplasting-induced genes. Across single-category deletions (756 fits), 10 "
        "training-HVG-matched random controls (120 fits), and 3-seed paired MLP fits (16 fits) evaluated on LogReg, the two-layer "
        "residual MLP variant (baseline 0.758), and LightGBM, deleting protoplasting-induced genes outperformed all 10/10 "
        "HVG-matched random deletions of identical HVG footprint (+1.48 pp on the two-layer MLP variant, +1.15 pp on LogReg, "
        "+0.94 pp on LightGBM; rank 1/11 in every model). Relative to the unablated baseline, however, deleting protoplasting-induced "
        f"genes lowered LODO Macro-F1 on LogReg (−0.91 pp) and on the two-layer MLP variant (−0.41 pp primary seed; {d['mlp_3s_delta']} pp "
        "3-seed study-equal mean, 2 studies up and 2 down), and increased LightGBM by +0.41 pp (beating both full and matched random "
        "mean in only 2/4 studies). Thus deleting protoplasting-induced genes does not consistently improve cross-study closed-set "
        "transfer over full features."
    )
    a("")
    a("![Figure 8: MLP IG quadrature convergence, 487,900 real-reference paths, HVG hit decomposition, and HVG-matched controls](../figures/fig8_ig_ablation_corrections.png)")
    a("")
    a("| Model (K = 4 equal-study LODO Macro-F1) | Full F1 | Del. Organellar Δ (net) | Del. Ribosomal Δ (net) | Del. Protoplasting Δ (pp) | HVG-Matched Rand Δ (pp) | Protoplast. − Rand (rank) | > Full & Rand Mean |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["t7_rows"]:
        a(
            f"| {r['model']} | {r['full']} | {r['del_b']} | {r['del_c']} | {r['del_d']} | "
            f"{r['a1_rand']} | {r['d_vs_a1']} | {r['both_pos']} |"
        )
    a("")
    a(
        "**Converged Integrated Gradients and updated marker enrichment (Figure 8a–b, Supplementary Tables S5–S6).** Along the "
        "zero-baseline segment, the initial 1% of path length (α ≤ 0.01) carried a median 71.53% of total Endodermis-logit "
        "variation across all 4,879 Endodermis cells (64.45% on the two-layer variant) due to rapid rescaling near the origin in "
        "the first LayerNorm, causing 64-point uniform midpoint quadrature to fail (ResidualMLP protocol relative residual median "
        "0.1554, P95 0.6722, 3,814/4,879 cells ≥ 5%). Applying α = t⁴ with 256-point composite Gauss–Legendre float64 quadrature "
        "lowered ResidualMLP zero-baseline protocol residual P95 to 2.17 × 10⁻¹⁵ across all 4,879 cells (median 3.57 × 10⁻¹⁶, "
        "unfloored P95 2.20 × 10⁻¹⁵, 0/4,879 cells ≥ 5%; native float32 endpoint check P95 3.81 × 10⁻⁷; two-layer variant float64 "
        "P95 1.89 × 10⁻¹³; native LightGBM TreeSHAP exact within 1.0 × 10⁻¹¹). Switching from the zero baseline to 50 stratified "
        "real training-cell references per outer fold (243,950 ResidualMLP paths; 487,900 paths across both MLP variants) reduced "
        "early α ≤ 0.01 variation from 71.53% to 0.39% (an effect of baseline choice rather than quadrature) and yielded ResidualMLP "
        "path protocol residual P95 9.52 × 10⁻¹⁶. Across the 2,494-gene four-study HVG union on ResidualMLP, zero-baseline and "
        "real-reference rankings correlated at Spearman ρ = 0.915 (mean |IG|), 0.854 (max(IG, 0)), 0.921 (path magnitude), and "
        "0.601 (signed mean IG), sharing 40/50 Top-50 loci (Jaccard 0.667). Re-evaluating the 12 primary BH-FDR hypergeometric "
        "enrichment tests against the 6-AGI Shahan et al. (2022) panel (Supplementary Table S6) updated SRP171040 ResidualMLP from "
        "unconverged 64-step 1/50 (AT1G16390, p = 0.0964, q = 0.129) to 2/50 (AT1G16390, AT5G57620, p = 0.00356, q = 0.00610 ≤ 0.05) "
        "under both converged zero-baseline and 50-real-reference IG (SRP182008: 0/50 zero vs. 1/50 [AT5G57620, q = 0.119] on real "
        "references), increasing significant tests from 6/12 to 7/12. Numerical path conservation and baseline stability quantify "
        "model sensitivity and do not establish biological causality."
    )
    a("")
    a("### 4.6 Nine-Study Frozen-Protocol Validation and Amendment 1 Outcome (K = 9)")
    a("")
    a(
        f"Evaluating the frozen LightGBM −max(raw_logits) versus ResidualMLP held-out-study MSP contrast across all five held-out "
        f"expansion studies (S_new: 208,755 six-class cells, 28 primary rotations, 23 rotations where Endodermis is a known class; "
        f"Table 8, Figure 9a–c, Supplementary Table S7) resulted in an **unconfirmed** primary hypothesis: three of the four "
        f"pre-specified criteria passed, while the Endodermis absolute coverage gap exceeded the 2 pp upper bound:"
    )
    a("")
    a(
        f"1. **Matched-90% unseen-tissue rejection gain (Pass):** LightGBM −max(raw_logits) reached "
        f"{fmt_pct(se_new[('lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% versus "
        f"{fmt_pct(se_new[('mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% for ResidualMLP MSP, a gain of "
        f"**{fmt_pp_raw(dec['rejection_improvement_pp'], 3)} pp** (gate ≥ +10.0 pp) with positive gains in **5/5** studies "
        f"(gate ≥ 4/5): Jean-Baptiste {fmt_pp_raw(k9['ps_tot']['SRP166333'], 3)}, Shulse {fmt_pp_raw(k9['ps_tot']['SRP169576'], 3)}, "
        f"Shahan {fmt_pp_raw(k9['ps_tot']['SRP267870'], 3)}, Gala {fmt_pp_raw(k9['ps_tot']['SRP285817'], 3)}, and "
        f"Nolan {fmt_pp_raw(k9['ps_tot']['SRP394711'], 3)} pp (Figure 9a)."
    )
    a(
        f"2. **Matched-90% known-class selective risk change (Pass):** Equal-study selective risk changed by "
        f"**{fmt_pp_raw(dec['risk_delta_pp'], 3)} pp** (gate ≤ +1.0 pp; per-study "
        f"{fmt_pp_raw(sc_new[('SRP166333', 'matched')]['risk'], 3)}, {fmt_pp_raw(sc_new[('SRP169576', 'matched')]['risk'], 3)}, "
        f"{fmt_pp_raw(sc_new[('SRP267870', 'matched')]['risk'], 3)}, {fmt_pp_raw(sc_new[('SRP285817', 'matched')]['risk'], 3)}, "
        f"and {fmt_pp_raw(sc_new[('SRP394711', 'matched')]['risk'], 3)} pp)."
    )
    a(
        f"3. **Matched-90% Endodermis absolute coverage gap change (Fail — exceeds 2 pp upper bound):** Across the 23 "
        f"Endodermis-known rotations (tissue-equal mean across the five non-Endodermis held tissues), the absolute coverage gap "
        f"|C_endo − 90%| increased by **{fmt_pp_raw(dec['gap_delta_pp'], 3)} pp** (gate ≤ +2.0 pp; secondary study-equal nesting "
        f"{fmt_pp_raw(dec['secondary_study_equal_gap_pp'], 3)} pp; per-study "
        f"{fmt_pp_raw(sc_new[('SRP166333', 'matched')]['gap'], 3)}, {fmt_pp_raw(sc_new[('SRP169576', 'matched')]['gap'], 3)}, "
        f"{fmt_pp_raw(sc_new[('SRP267870', 'matched')]['gap'], 3)}, {fmt_pp_raw(sc_new[('SRP285817', 'matched')]['gap'], 3)}, "
        f"and {fmt_pp_raw(sc_new[('SRP394711', 'matched')]['gap'], 3)} pp). As a post-hoc descriptive check, this excess did not "
        f"stem from over-rejection of Endodermis cells: LightGBM −max(raw_logits) accepted more than 90% of Endodermis cells in "
        f"{k9['endo_lgb_gt90']}/23 rotations (unweighted mean {k9['endo_lgb_mean']:.2f}%, range {k9['endo_lgb_min']:.2f}%–"
        f"{k9['endo_lgb_max']:.2f}%, versus {k9['endo_mlp_gt90']}/23 rotations and mean {k9['endo_mlp_mean']:.2f}% for ResidualMLP "
        f"MSP), widening the two-sided absolute distance |C_endo − 90%|."
    )
    a(
        f"4. **Locked 8-inner-fold deployment known-acceptance MAD (Pass):** Realized deployment MAD for LightGBM −max(raw_logits) "
        f"was **{float(dec['locked_mad_pp']):.3f} pp** (gate ≤ 5.0 pp; per-study "
        f"{100.0 * float(bs_new[('SRP166333', 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f}, "
        f"{100.0 * float(bs_new[('SRP169576', 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f}, "
        f"{100.0 * float(bs_new[('SRP267870', 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f}, "
        f"{100.0 * float(bs_new[('SRP285817', 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f}, and "
        f"{100.0 * float(bs_new[('SRP394711', 'lightgbm:max_logit', 'deployed')]['abs_miss']):.3f} pp; deployed rejection "
        f"{fmt_pct(se_new[('lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}% vs. "
        f"{fmt_pct(se_new[('mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}% for ResidualMLP MSP)."
    )
    a("")
    a("![Figure 9: Nine-study K=9 validation gains, two-order decomposition, confirmatory criteria, and 9-study closed-set LODO F1](../figures/fig9_k9_validation.png)")
    a("")
    a("| Pre-specified K = 9 Criterion (S_new, 28 rotations) | Threshold | Observed | Status |")
    a("|---|---:|---:|---|")
    a(f"| C1: Matched-90% unseen-tissue rejection gain | ≥ +10.0 pp & ≥ 4/5 pos. | {fmt_pp_raw(dec['rejection_improvement_pp'], 3)} pp (5/5 pos.) | Pass |")
    a(f"| C2: Matched-90% known selective risk Δ | ≤ +1.0 pp | {fmt_pp_raw(dec['risk_delta_pp'], 3)} pp | Pass |")
    a(f"| C3: Matched-90% Endodermis abs. gap Δ (23 rot.) | ≤ +2.0 pp | {fmt_pp_raw(dec['gap_delta_pp'], 3)} pp | **Fail (> 2 pp)** |")
    a(f"| C4: Locked 8-inner-fold deployment MAD | ≤ 5.0 pp | {float(dec['locked_mad_pp']):.3f} pp | Pass |")
    a(f"| Amendment 1: LGBM max-logit − LGBM MSP (pre-unblinding) | > +3.0 pp | {fmt_pp_raw(a1['difference_pp'], 3)} pp (5/5 pos.) | Pass* |")
    a("| **Overall Confirmatory Verdict (v1.0 & Amended)** | **All criteria simultaneously** | **3/4 v1.0 (+ Amend. 1)** | **Unconfirmed** |")
    a("")
    a(
        f"**Amendment 1 and descriptive two-order decomposition (Figure 9b).** Under pre-unblinding Amendment 1 (fold 113/277; "
        f"DigiCert RFC 3161 timestamp 2026-12-30 20:28:55 UTC+8; archive SHA-256 `{ctx['a1_zip_sha']}`), LightGBM −max(raw_logits) "
        f"exceeded LightGBM held-out-study MSP by **{fmt_pp_raw(a1['difference_pp'], 3)} pp** (5/5 studies positive: "
        f"{fmt_pp_raw(k9['ps_o1_sco']['SRP166333'], 3)} to {fmt_pp_raw(k9['ps_o1_sco']['SRP394711'], 3)} pp), exceeding the "
        f"3.0 pp margin alone while leaving the overall verdict **unconfirmed**. Descriptively decomposing the total "
        f"{fmt_pp_raw(dec['rejection_improvement_pp'], 3)} pp contrast under both factor orderings—using ResidualMLP "
        f"−max(raw_logits) from the secondary scorer table for the reverse order—yielded {fmt_pp_raw(k9['o1_mod'], 3)} pp (model "
        f"shift: LightGBM MSP minus ResidualMLP MSP) plus {fmt_pp_raw(k9['o1_sco'], 3)} pp (score shift: LightGBM max-logit minus "
        f"LightGBM MSP) in Order 1, versus {fmt_pp_raw(k9['o2_sco'], 3)} pp (score shift: ResidualMLP max-logit minus ResidualMLP "
        f"MSP) plus {fmt_pp_raw(k9['o2_mod'], 3)} pp (model shift: LightGBM max-logit minus ResidualMLP max-logit) in Order 2. "
        f"Under both orderings, switching model family accounts for the majority of the matched-90% rejection gain, while "
        f"replacing MSP with negative maximum raw logit adds a smaller positive increment in all five studies, with a positive "
        f"model-by-score interaction ({fmt_pp_raw(k9['interact'], 3)} pp)."
    )
    a("")
    a(
        f"**Pre-specified sensitivity analyses, secondary scorers, and nine-study closed-set LODO (Supplementary Tables S7–S9).** "
        f"None of the four sensitivity analyses alter the unconfirmed primary verdict: (1) laboratory-cluster weighting "
        f"(K_cluster = 4, assigning half weight each to SRP267870 and SRP394711) yielded {fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3)} pp "
        f"gain, {fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3)} pp risk, {fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3)} pp "
        f"Endodermis gap, and {float(sens['laboratory_clusters']['locked_mad_pp']):.3f} pp MAD; (2) 10x-only restriction "
        f"(K = 4, excluding Drop-seq SRP169576) yielded {fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3)} pp gain, "
        f"{fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3)} pp risk, {fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3)} pp "
        f"Endodermis gap, and {float(sens['ten_x_only']['locked_mad_pp']):.3f} pp MAD (> 5.0 pp); (3) within SRP169576, matched / "
        f"deployed rejection was {fmt_pct(st_lk[('SRP169576', 'A_to_C', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP169576', 'A_to_C', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}% (1% sucrose A–C, 13,807 cells) and "
        f"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}% (no sucrose D–J, 8,940 cells) for "
        f"LightGBM −max(raw_logits) versus {fmt_pct(st_lk[('SRP169576', 'A_to_C', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP169576', 'A_to_C', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}% and "
        f"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}% for ResidualMLP MSP; and "
        f"(4) on author COPILOT barcode subsets, LightGBM −max(raw_logits) achieved "
        f"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}% on SRP267870 "
        f"({cop['SRP267870']['six_retained']:,}/{cop['SRP267870']['six_n']:,} six-class cells; vs. "
        f"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}% ResidualMLP MSP) and "
        f"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}% on SRP394711 "
        f"({cop['SRP394711']['six_retained']:,}/{cop['SRP394711']['six_n']:,} six-class cells; vs. "
        f"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}%). "
        f"Across all 21 secondary model × scorer rows on S_new (Supplementary Table S8), LightGBM energy matched LightGBM max-logit "
        f"({fmt_pct(se_new[('lightgbm:energy', 'matched')]['unknown_reject'], 2)}% / {fmt_pct(se_new[('lightgbm:energy', 'deployed')]['unknown_reject'], 2)}%, "
        f"AUROC {float(se_new[('lightgbm:energy', 'matched')]['auroc']):.3f}), ResidualMLP Mahalanobis reached "
        f"{fmt_pct(se_new[('mlp11:mahal_mlp', 'matched')]['unknown_reject'], 2)}% matched (AUROC {float(se_new[('mlp11:mahal_mlp', 'matched')]['auroc']):.3f}) "
        f"but shrank to {fmt_pct(se_new[('mlp11:mahal_mlp', 'deployed')]['unknown_reject'], 2)}% deployed (94.70% known coverage), "
        f"ResidualMLP 8+2 reached {fmt_pct(se_new[('mlp11:8+2', 'matched')]['unknown_reject'], 2)}% / {fmt_pct(se_new[('mlp11:8+2', 'deployed')]['unknown_reject'], 2)}%, "
        f"LogReg max-logit reached {fmt_pct(se_new[('logreg:max_logit', 'matched')]['unknown_reject'], 2)}% / {fmt_pct(se_new[('logreg:max_logit', 'deployed')]['unknown_reject'], 2)}%, "
        f"and trivial baselines remained near chance (detected AGIs {fmt_pct(se_new[('lightgbm:detected', 'matched')]['unknown_reject'], 2)}% / "
        f"{fmt_pct(se_new[('lightgbm:detected', 'deployed')]['unknown_reject'], 2)}%). Non-root-cap versus root-cap rejection on "
        f"S_new mirrored K = 4 ({fmt_pct(tg_new[('four_separable', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% vs. "
        f"{fmt_pct(tg_new[('Columella_LRC', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}% matched for LightGBM max-logit; "
        f"{fmt_pct(tg_new[('four_separable', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% vs. "
        f"{fmt_pct(tg_new[('Columella_LRC', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}% for ResidualMLP MSP). "
        f"In nine-study closed-set LODO (trained on 8 studies per fold; Figure 9d, Supplementary Table S9), LightGBM led or tied "
        f"ResidualMLP across 8 of 9 studies (6-class Macro-F1 0.763–0.938 on 6-class studies; 0.653 on 4-class SRP166333, where "
        f"4-present-class Macro-F1 reached 0.979)."
    )
    a("")
    a("## 5. Discussion and Limitations")
    a("")
    a(
        "Across both the four-study diagnostic cohort and the nine-study frozen-protocol evaluation, *Arabidopsis thaliana* root "
        "single-cell annotation reveals a sharp gap between closed-set classification and open-set reliability. Adding four "
        "training studies raised closed-set LODO Macro-F1 substantially on every S_old study (e.g., LightGBM rising from 0.764 "
        "mean at K = 4 to 0.803–0.894 at K = 9 and reaching 0.884–0.938 on six-class S_new studies), confirming that broader "
        "laboratory diversity narrows closed-set domain shift. Yet even with eight training studies, the primary K = 9 confirmatory "
        "hypothesis was **unconfirmed**: LightGBM −max(raw_logits) delivered a large, consistent unseen-tissue rejection gain "
        f"({fmt_pp_raw(dec['rejection_improvement_pp'], 3)} pp across 5/5 studies) without inflating selective risk "
        f"({fmt_pp_raw(dec['risk_delta_pp'], 3)} pp) and met the 5 pp deployment MAD criterion ({float(dec['locked_mad_pp']):.3f} pp), "
        f"but widened the two-sided Endodermis absolute coverage gap by {fmt_pp_raw(dec['gap_delta_pp'], 3)} pp (> 2 pp upper "
        "bound) because Endodermis cells were accepted at higher rates than the 90% overall target (22/23 rotations above 90%, "
        "mean 95.53%). Simultaneously, LightGBM −max(raw_logits) exhibited substantial false-rejection sensitivity under 10% UMI "
        "thinning (+20.91 pp) and breached deployment MAD under 10x-only restriction (5.265 pp) and FACS retraining (7.86 pp), "
        "showing that unnormalized raw logit cutoffs do not guarantee uniform class-level coverage across heterogeneous protocols."
    )
    a("")
    a("Five methodological boundaries govern interpretation of these results:")
    a("")
    a(
        "1. **Taxonomic and organ scope:** All primary analyses evaluate *Arabidopsis thaliana* root droplet scRNA-seq across six "
        "major tissues using existing public datasets; results should not be extrapolated to other plant organs, nuclei assays, "
        "or non-model species without direct benchmarking."
    )
    a(
        "2. **Permutation-control failure:** On bi-marginal count permutations preserving cell and gene totals, both LightGBM "
        "−max(raw_logits) (41.3% matched vs. 54.2% real unseen root) and ResidualMLP Mahalanobis (39.3% vs. 45.4%) rejected fewer "
        "permuted cells than real held-out root tissues. High rejection on held-out tissues therefore does not guarantee "
        "rejection of structure-disrupted count profiles that preserve marginal totals."
    )
    a(
        "3. **Annotation provenance and single-study leaf confounding:** CellBlaster shares 100.00% identity with scPlantDB on "
        "overlapping cells, while cluster-free FACS bulk projections diverge on 39.58% of cells (mostly along the continuous "
        "Columella ↔ LRC boundary). In external GSE167135 leaf controls, organ, study, reporter line, and sequencing depth are "
        "inseparable (58.27% deployed guard-cell rejection from Detected AGIs alone)."
    )
    a(
        "4. **Hardware environment, single neural seed, and cross-host numerical diagnostics:** LightGBM and convex L-BFGS LogReg "
        "are deterministic given fixed training data; only ResidualMLP uses random weight initialization (single fixed seed "
        f"20261222 in K = 9, where K = 4 three-seed LODO Macro-F1 SD was {d['gpu_3seed_sd_pp']} pp < 0.3 pp), and the primary K = 9 "
        "evaluation ran on a single target hardware environment (AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU). Cross-host "
        "diagnostics comparing CPU and RTX 5060 GPU executions on the blind AB inner fold (202,079 training cells, 28,381 query "
        "cells) confirmed that L-BFGS LogReg optimized the same C = 1 objective to gtol < 10⁻⁴ (9.61 × 10⁻⁵ vs. 9.82 × 10⁻⁵) with "
        "99.32% class agreement and max-logit Spearman 0.9998, while minor stopping-point differences shifted individual raw logits "
        "by up to 7.28 (median uncalibrated MSP difference 1.32 × 10⁻⁶, P95 3.50 pp, max 25.95 pp); for secondary ResidualMLP "
        "Mahalanobis, inversion of the near-singular covariance matrix amplified cross-host floating-point differences (precision "
        "matrix max element difference 314.78, query distance Spearman 0.9416, median relative difference 11.28%)."
    )
    a(
        "5. **Non-causal feature attributions:** Exact float64 path conservation (2.17 × 10⁻¹⁵ P95) and zero- versus real-reference "
        "ranking stability (ρ = 0.915 / 0.601) establish numerical fidelity of model sensitivity rather than wet-lab causal mechanism."
    )
    a("")
    a("## 6. Declarations: Data Availability, Code Availability, Funding, and Competing Interests")
    a("")
    a(
        "**Data availability.** All underlying *A. thaliana* sequencing datasets are publicly available from NCBI SRA/GEO—K = 4 "
        "diagnostic studies: SRP171040 / GSE123013, SRP173393 / GSE123818, SRP182008 / PRJNA517021, SRP235541 / GSE141730; "
        "external leaf control: SRP307169 / GSE167135; FACS bulk references: PRJNA323955 and GSE7631; K = 9 expansion studies: "
        "SRP166333 / GSE121619, SRP169576 / GSE122687, SRP267870 / GSE152766, SRP285817 / GSE158761, SRP394711 / GSE212230—with "
        "harmonized single-cell H5AD matrices distributed by scPlantDB (https://biobigdata.nju.edu.cn/scplantdb) [He et al., 2024]. "
        "In accordance with source data governance, no raw expression matrices, fitted weights, or cell-level prediction/label "
        "tables are redistributed (see `DATA.md` and `LICENSE`)."
    )
    a("")
    a(
        "**Code availability and prior archive.** Analysis code, aggregate summary tables (`results/gate0..gate4/`, `results/v2/`, "
        "`results/k9/`), the frozen K = 9 protocol (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`, SHA-256 "
        f"`{ctx['prereg_md_sha']}`; `preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`, SHA-256 `{ctx['prereg_zip_sha']}`), "
        f"the RFC 3161-timestamped Amendment 1 package (`preregistration/amendment1/amendment1_bundle.zip`, SHA-256 "
        f"`{ctx['a1_zip_sha']}`), deterministic figure/report build scripts (`scripts/make_figures.py`, `scripts/build_report.py`), "
        "and verification suites (`scripts/check_release.py`, `tests/`) are publicly available under the MIT License at "
        "https://github.com/Mu0531/RootCellAI (release tag `v2.0.0`; prior `original-release` tag preserved). The prior version 1 "
        "preprint (*Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation*) is available on "
        "Research Square (DOI: https://doi.org/10.21203/rs.3.rs-12240588/v1) and archived on Zenodo "
        "(DOI: https://doi.org/10.5281/zenodo.25632035); the `v2.0.0` archival package is submitted concurrently to Zenodo."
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
    a("## Appendix A. Supplementary Figures and Tables")
    a("")
    a("### Supplementary Figure S1. LightGBM Four-Study LODO Confusion Matrices")
    a("")
    a("![Supplementary Figure S1: LightGBM 4-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)")
    a("")
    a("### Supplementary Figure S2. Descriptive Six-Locus Suberin-Panel Endodermis Counts")
    a("")
    a("![Supplementary Figure S2: Descriptive 6-locus suberin-panel counts across K = 4 studies](../figures/figS2_suberin_subgroup.png)")
    a("")
    a("### Supplementary Table S1. Four-Study Closed-Set Classification Summary")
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
    a("### Supplementary Table S2. Four-Study Equal-Mean Calibration and Threshold Transfer")
    a("")
    a("| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage c | |c−0.90| (pp) | Sel. Risk | C_endo | Endo Gap (pp) | R_endo |")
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
                f"| {MODEL_DISPLAY[m_key]} | {state_names[st_code]} | {_g3v('calibration', 'T'):.2f} | {_g3v('calibration', 'tau'):.2f} | "
                f"{_g3v('calibration', 'nll'):.2f} | {_g3v('calibration', 'brier'):.2f} | {_g3v('calibration', 'ece'):.3f} | "
                f"{_g3v('calibration', 'aurc'):.3f} | {_g3v('selective', 'c', 'locked'):.3f} | "
                f"{fmt_pp(_g3v('selective', 'deviation', 'locked'))} | {_g3v('selective', 'risk', 'locked'):.3f} | "
                f"{_g3v('selective', 'C_endo', 'locked'):.3f} | {fmt_pp(_g3v('selective', 'gap', 'locked'), signed=True)} | "
                f"{_g3v('selective', 'R_endo', 'locked'):.3f} |"
            )
    a("")
    a("### Supplementary Table S3. Complete 2×2 Embedding × Normalization Distance Grid (K = 4)")
    a("")
    a("| Model | Representation & Norm | Budget | AUROC | Matched-90% Rej. (%) | Matched Δ vs. MSP (pp) | Deployed Known Acc. (%) | Deployed Rej. (%) | Deployed Δ vs. MSP (pp) |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|")
    mod_s3 = {"mlp11": "ResidualMLP", "mlp16": "2-layer residual variant"}
    view_s3 = {"mlp_l2": "MLP 128D L2", "mlp_raw": "MLP 128D Raw", "pca_l2": "PCA50 L2", "pca_raw": "PCA50 Raw"}
    for r in ctx["v2_grid"]:
        if r["axis"] == "study_mean" and r["value"] == "all":
            b_lbl = {"0": "0+10 (kNN only)", "5": "5+5 dual gate", "8": "8+2 dual gate"}[r["budget"]]
            a(
                f"| {mod_s3.get(r['model'], r['model'])} | {view_s3.get(r['view'], r['view'])} | {b_lbl} | {fmt(r['auroc'], 3)} | {fmt_pct(r['matched_unknown_reject'], 2)} | "
                f"{fmt_pp_raw(r['matched_rejection_gain_pp'], 2)} | {fmt_pct(r['deployed_coverage'], 2)} | "
                f"{fmt_pct(r['deployed_unknown_reject'], 2)} | {fmt_pp_raw(r['deployed_rejection_gain_pp'], 2)} |"
            )
    a("")
    a("### Supplementary Table S4. GSE167135 Per-Library Depth Confounding")
    a("")
    a("| Leaf Cell Type | Library (Reporter) | Cells n | Median UMI | Median Detected AGIs | Detected AGIs Rej. (M / D %) | ResidualMLP MSP Rej. (M / D %) | LGBM MSP Rej. (M / D %) | LGBM max-logit Rej. (M / D %) |")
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
    a("### Supplementary Table S5. Integrated Gradients Quadrature Convergence")
    a("")
    a("| Model | Baseline & Quadrature Rule | Count | Protocol Rel. Median | Protocol Rel. P95 | Raw Rel. P95 | Cells/Paths ≥ 5% |")
    a("|---|---|---:|---:|---:|---:|---:|")
    mod_name_ig = {"mlp11": "ResidualMLP", "mlp16": "2-layer residual variant"}
    ig_rule_md = {
        "uniform64_f32": "Zero: 64-pt uniform (float32)",
        "uniform64_f64": "Zero: 64-pt uniform (float64)",
        "power4_gl128": "Zero: α = t⁴ GL-128 (float64)",
        "power4_gl256": "Zero: α = t⁴ GL-256 (float64)",
        "power4_gl512": "Zero: α = t⁴ GL-512 (float64)",
        "power4_gl256_native_endpoints": "Zero: α = t⁴ GL-256 (native float32 endpoints)",
    }
    ig_lvl_md = {"path": "50 real refs: α = t⁴ GL-256 (per-path)", "per_cell_mean": "50 real refs: α = t⁴ GL-256 (per-cell mean)"}
    for mod in ("mlp11", "mlp16"):
        for r in ctx["v2_ig_zero"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"| {mod_name_ig[mod]} | {ig_rule_md.get(r['method'], r['method'])} | {int(r['n']):,} cells | "
                    f"{float(r['protocol_median']):.2e} | {float(r['protocol_p95']):.2e} | "
                    f"{float(r['unfloored_p95']):.2e} | {int(r['above_5pct']):,} |"
                )
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"| {mod_name_ig[mod]} | {ig_lvl_md.get(r['level'], r['level'])} | {int(r['n']):,} | "
                    f"{float(r['protocol_median']):.2e} | {float(r['protocol_p95']):.2e} | "
                    f"{float(r['unfloored_p95']):.2e} | {int(r['above_5pct']):,} |"
                )
    a("")
    a("### Supplementary Table S6. Reconciled Positive Top-50 Endodermis Marker Enrichment (12 BH-FDR Tests)")
    a("")
    a("| Study | Model | M / N | 64-pt uniform (x/50, q, Sig.) | 256-pt Zero (x/50, AGIs, q, Sig.) | 256-pt 50-Real-Ref (x/50, AGIs, q, Sig.) |")
    a("|---|---|---:|---|---|---|")
    for r in ctx["v2_enr_s4"]:
        m_disp = {"logreg": "LogReg", "lgbm": "LightGBM", "mlp11": "ResidualMLP"}[r["model"]]
        z_agis = "None" if r["v2_zero256_loci"] == "NA" else r["v2_zero256_loci"].replace("|", ", ")
        r_agis = "None" if r["v2_real50_loci"] == "NA" else r["v2_real50_loci"].replace("|", ", ")
        old_s = f"{r['v121_x']}/50 (q={float(r['v121_q']):.3g}, {'Yes' if r['v121_sig']=='1' else 'No'})"
        z_s = f"{r['v2_zero256_x']}/50 ({z_agis}; q={float(r['v2_zero256_q']):.3g}, {'Yes' if r['v2_zero256_sig']=='1' else 'No'})"
        r_s = f"{r['v2_real50_x']}/50 ({r_agis}; q={float(r['v2_real50_q']):.3g}, {'Yes' if r['v2_real50_sig']=='1' else 'No'})"
        a(f"| {r['study']} | {m_disp} | {r['M']}/{r['N']} | {old_s} | {z_s} | {r_s} |")
    a("")
    a("### Supplementary Table S7. K = 9 Per-Study Primary Contrasts, Amendment 1, and Sensitivity Analyses")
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
        f"| **Primary S_new mean (5 studies, 28 rot.)** | **{fmt_pp_raw(dec['rejection_improvement_pp'], 3)}** | "
        f"**{fmt_pp_raw(a1['difference_pp'], 3)}** | **{fmt_pp_raw(dec['risk_delta_pp'], 3)}** | "
        f"**{fmt_pp_raw(dec['gap_delta_pp'], 3)}** | **{float(dec['locked_mad_pp']):.3f}** |"
    )
    a(
        f"| Sensitivity 1: Lab clusters (K_cluster = 4) | {fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3)} | — | "
        f"{fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3)} | {fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3)} | "
        f"{float(sens['laboratory_clusters']['locked_mad_pp']):.3f} |"
    )
    a(
        f"| Sensitivity 2: 10x-only (K = 4, excl. Shulse) | {fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3)} | — | "
        f"{fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3)} | {fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3)} | "
        f"{float(sens['ten_x_only']['locked_mad_pp']):.3f} (> 5) |"
    )
    a("")
    a("### Supplementary Table S8. K = 9 All 21 Model × Scorer Combinations on S_new (Study-Equal Mean)")
    a("")
    a("| Model & Scorer | AUROC | Matched Rej. (%) | Matched Risk (%) | Matched Endo Gap (%) | Deployed Cov. (%) | Deployed MAD (pp) | Deployed Rej. (%) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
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
    methods_k9 = sorted({m for (m, _) in se_new.keys()})
    for meth in methods_k9:
        rm = se_new[(meth, "matched")]
        rd = se_new[(meth, "deployed")]
        m_part, s_part = meth.split(":", 1)
        disp = f"{k9_mod_lbl.get(m_part, m_part)} — {k9_sco_lbl.get(s_part, s_part)}"
        a(
            f"| {disp} | {float(rm['auroc']):.3f} | {fmt_pct(rm['unknown_reject'], 2)} | {fmt_pct(rm['risk'], 2)} | "
            f"{fmt_pct(rm['gap'], 2)} | {fmt_pct(rd['coverage'], 2)} | {100.0 * float(rd['abs_miss']):.2f} | {fmt_pct(rd['unknown_reject'], 2)} |"
        )
    a("")
    a("### Supplementary Table S9. Nine-Study Closed-Set LODO Macro-F1 (8 Training Studies per Fold)")
    a("")
    a("| Study (Cohort) | Cells n | ResidualMLP F1 | LightGBM F1 | LogReg F1 | Note |")
    a("|---|---:|---:|---:|---:|---|")
    for s in ALL_K9:
        coh = "S_old" if s in STUDIES else "S_new"
        rm = cl_all[(s, "mlp11")]
        rl = cl_all[(s, "lightgbm")]
        rg = cl_all[(s, "logreg")]
        note = (
            f"4 present classes: {float(rm['macro_F1_present']):.3f} / {float(rl['macro_F1_present']):.3f} / {float(rg['macro_F1_present']):.3f}"
            if s == "SRP166333"
            else "6 classes"
        )
        a(
            f"| {STUDY_SHORT[s]} ({coh}) | {int(rm['n']):,} | {float(rm['macro_F1']):.3f} | "
            f"{float(rl['macro_F1']):.3f} | {float(rg['macro_F1']):.3f} | {note} |"
        )
    a("")
    a("## Appendix B. Version Changes from v1")
    a("")
    a(
        "Relative to the initial published version 1 preprint (*Cross-Study Calibration and Cell-Type-Specific Reliability of "
        "Plant Single-Cell Annotation*; Research Square DOI: 10.21203/rs.3.rs-12240588/v1; Zenodo DOI: 10.5281/zenodo.25632035; "
        "GitHub tag `original-release`), this `v2.0.0` revision retains the four-study closed-set generalization and calibration "
        "baselines while adding: (1) the 24-rotation leave-one-tissue × leave-one-study unseen-tissue rejection benchmark, "
        "positive controls, and GSE167135 leaf depth-confounding audit; (2) known-root binomial UMI thinning across 52,384 cells; "
        "(3) multi-source reference label concordance auditing and 200-model full retraining on independent FACS bulk projections; "
        "(4) the complete nine-study frozen-protocol evaluation (K = 9, 261,139 cells across 30,766 shared loci) with pre-unblinding "
        "RFC 3161 timestamped Amendment 1; and (5) three methodological corrections to v1—decomposing HVG hits in the 3,873-gene "
        "ablation with HVG-matched random controls and 3-seed MLP runs, restricting sparse suberin-panel counts (3 / 0 / 84 / 3) "
        "to descriptive reporting without protoplasting-resistance claims, and resolving MLP Integrated Gradients non-convergence "
        "via α = t⁴ 256-point Gauss–Legendre float64 quadrature across 487,900 real-reference paths (updating marker enrichment "
        "from 6/12 to 7/12)."
    )
    a("")
    return "\n".join(lines) + "\n"


def render_latex(ctx: dict[str, object], d: dict[str, object]) -> str:
    k9 = d["k9"]
    dec = k9["dec"]
    a1 = k9["a1"]
    sens = k9["sens"]
    cop = k9["cop"]
    se_new = k9["se_new"]
    tg_new = k9["tg_new"]
    st_lk = k9["st_lookup"]
    bs_new = k9["bs_new"]
    sc_new = k9["sc_new"]
    cl_all = k9["cl_all"]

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
    a(r"\setlength{\parskip}{2.2pt}")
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

    # Front page matching v1 preprint layout: Title, Mu Liang^{1,*}, affiliation, correspondence/ORCID, rule, Abstract, Keywords, rule
    a(r"{\raggedright\Large\bfseries " + MANUSCRIPT_TITLE_TEX + r"\par}")
    a(r"\vspace{5pt}")
    a(r"{\normalsize\textbf{Mu Liang}\textsuperscript{1,*}\par}")
    a(r"\vspace{2pt}")
    a(r"{\small\textsuperscript{1}Independent Researcher, Beijing, China\par}")
    a(r"{\small\textsuperscript{*}Correspondence: \href{mailto:mu@stillmargin.com}{mu@stillmargin.com} \quad|\quad ORCID: 0009-0009-6996-8611\par}")
    a(r"\vspace{5pt}\hrule\vspace{6pt}")

    # Clean plain Abstract (no bold inside body, no math-mode commas)
    abs_tex = tex_escape(render_abstract_plain(d)).replace("Arabidopsis thaliana", r"\textit{Arabidopsis thaliana}")
    a(r"{\small\textbf{Abstract.} " + abs_tex + r"\par}")
    a(r"\vspace{4pt}")
    a(
        r"{\small\textbf{Keywords:} \textit{Arabidopsis thaliana} root; single-cell RNA sequencing; "
        r"cross-study generalization; calibration; out-of-distribution rejection; frozen evaluation protocol\par}"
    )
    a(r"\vspace{5pt}\hrule\vspace{5pt}")

    # Section 1
    a(r"\section{Introduction and Related Work}")
    a(
        r"Deploying single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to "
        r"simultaneous shifts in protoplast dissociation protocols, developmental zone sampling, reporter backgrounds, sequencing "
        r"depth, and reference annotation granularity \cite{Denyer2019,Shahan2022,He2024,Eekhout2026}. While supervised classifiers "
        r"and transformer-based annotation architectures report high accuracy under within-study cross-validation "
        r"\cite{Abdelaal2019,Lu2026}, recent cross-domain evaluation of plant scRNA-seq foundation models on stress prediction "
        r"demonstrated pronounced sensitivity to experimental shift, with performance falling by 20--30 AUROC points across unseen "
        r"protocols \cite{FernandezBurda2026}. Reliable cross-study annotation in \textit{Arabidopsis thaliana} root scRNA-seq "
        r"requires four properties beyond random-split accuracy: (1) stable closed-set classification on unseen laboratories; "
        r"(2) transferable probability calibration and selective-acceptance cutoffs \cite{Guo2017,Yu2022,Jones2021,Rabanser2025}; "
        r"(3) rejection of genuinely unmodeled root tissues under simultaneous study and lineage shift "
        r"\cite{Khatri2022,LopezDeCastro2025,Corbetta2026} (where \cite{Corbetta2026} develops graph- and ontology-constrained "
        r"conformal prediction sets); and (4) robustness to silver-standard reference label provenance and depth confounding."
    )
    a("")
    a(
        r"We present a two-stage benchmark restricted to \textit{A.\ thaliana} root droplet scRNA-seq. First, across four "
        r"diagnostic studies (52,384 closed-set cells across six major root tissues plus 7,940 outside-closed-set cells), we "
        r"evaluate closed-set generalization, 90\%-target confidence-threshold transfer, unseen-tissue rejection across 24 "
        r"leave-one-tissue $\times$ leave-one-study rotations, synthetic count permutations, external leaf controls "
        r"\cite{LopezAnido2021}, binomial UMI thinning, multi-source label concordance with 200-model retraining on independent "
        r"FACS-sorted bulk references \cite{Li2016,Gifford2008}, single-category gene ablations, and numerically converged neural "
        r"feature attributions. Second, because exploratory screening on the diagnostic cohort highlighted LightGBM negative "
        r"maximum raw logit as a candidate unseen-tissue scorer, we froze a nine-study evaluation protocol by SHA-256 prior to any "
        r"outer-fold evaluation on five held-out \textit{A.\ thaliana} root studies (208,755 six-class cells, 28 rotations) "
        r"together with a pre-unblinding RFC 3161 timestamped amendment, and report the complete nine-study outcome alongside all "
        r"pre-specified sensitivity analyses."
    )

    # Section 2
    a(r"\section{Cohorts, Screening Criteria, and Overlap Audit}")
    a(r"\subsection{Four-Study Diagnostic Cohort ($K = 4$)}")
    a(
        r"Five candidate \textit{A.\ thaliana} root droplet scRNA-seq datasets cataloged in scPlantDB \cite{He2024} were screened "
        r"prior to modeling. SRP330542 \cite{Graeff2021} contained exclusively brassinosteroid-treated libraries (0 untreated "
        r"wild-type controls) and was excluded before modeling. Across the four eligible studies---SRP171040 \cite{Ryu2019}, "
        r"SRP173393 \cite{Denyer2019}, SRP182008 \cite{Zhang2019}, and SRP235541 \cite{Wendrich2020} (9 Col-0 wild-type or "
        r"developmental GFP/YFP reporter libraries across 19 runs)---88,520 H5AD records were deduplicated by composite cell key "
        r"(13,116 consistent duplicates collapsed to highest UMI; 316 label-conflicting rows removed) and filtered to remove "
        r"14,764 mutant records (rhd6, gl2, shr-3). All 60,324 retained cells passed conservative quality control ($\geq 200$ "
        r"detected genes, $>0$ UMI) on the shared 32,241-gene TAIR10/Araport11 AGI universe (Figure~\ref{fig:fig1}a, Table~\ref{tab:cohort})."
    )

    # Table 1
    a(r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{3.4pt}")
    a(r"\caption{Four-study \textit{A.\ thaliana} root diagnostic cohort (32,241 shared AGI loci), outer-LODO training pool sizes, and descriptive suberin counts.}")
    a(r"\label{tab:cohort}")
    a(r"\begin{tabular}{@{}llrrrrrr@{}}\toprule")
    a(r"Study & Publication & H5AD rows & Closed $n$ & Outside $n$ & Ref.\ Endo (\%) & LODO train $N$ & Suberin $+ / -$ \\\midrule")
    for r in d["t1_rows"]:
        a(
            f"{r['study']} & {tex_escape(r['author'])} & {r['h5ad']} & {r['closed']} & {r['outside']} & "
            f"{r['endo_n']} ({tex_escape(r['endo_pct'])}) & {r['lodo_train']} & {r['suberin']} \\\\"
        )
    a(r"\midrule")
    a(r"\textbf{Total ($K=4$)} & \textbf{4 eligible studies} & \textbf{88,520} & \textbf{52,384} & \textbf{7,940} & \textbf{4,879 (9.3\%)} & --- & \textbf{90 / 4,789 (1/4 $\geq 50$)} \\\bottomrule")
    a(r"\end{tabular}\end{table}")

    # Fig 1
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.92\textwidth]{../figures/fig1_cohort_splits.pdf}")
    a(
        r"\caption{\textbf{Diagnostic cohort selection ($K = 4$), tissue composition, and outer-LODO split sizes.} "
        r"\textbf{(a)} Record flow from 88,520 scPlantDB H5AD rows into 52,384 closed-set six-tissue cells and 7,940 "
        r"outside-closed-set cells (96.8\% cell-cycle, meristematic, unassigned, or unresolved Root cap). "
        r"\textbf{(b)} Tissue proportions and reference Endodermis support. "
        r"\textbf{(c)} Outer-LODO training and held-out study sizes (minimum 2,649 training Endodermis cells).}"
    )
    a(r"\label{fig:fig1}\end{figure}")

    a(
        r"Ontology harmonization (\texttt{configs/cell\_ontology\_map.csv}) partitioned the 60,324 QC-passing cells into 52,384 "
        r"closed-set cells across six major root tissues (Columella, Cortex, Endodermis [4,879 cells], Epidermis, LRC, Stele; "
        r"Figure~\ref{fig:fig1}b) and 7,940 outside-closed-set cells (3,584 cell-cycle phase, 1,795 Meristematic cell, 1,393 Unknow, "
        r"911 unresolved Root cap, and 257 Stem cell niche). Because 96.8\% of outside cells represent cell-cycle states, "
        r"meristematic progenitors, unassigned clusters, or parent Root cap labels subsuming Columella and LRC, they cannot serve "
        r"as a controlled unseen-tissue benchmark. Descriptive counts for the 6-locus suberin-associated Endodermis panel "
        r"(AT3G11430, AT5G58860, AT5G41040, AT5G22500, AT3G44540, AT3G44550 \cite{SerraGeldner2022}; $\geq 2/6$ detected) were "
        r"3, 0, 84, and 3 across the four studies (Supplementary Figure~\ref{fig:figs2}); with only 1/4 studies meeting the "
        r"50-cell floor, suberin subgroup modeling was not executed and no causal protoplasting claim is drawn."
    )

    a(r"\subsection{Nine-Study Expansion Screening and Sample-Overlap Audit ($K = 9$)}")
    a(
        r"All 14 \textit{A.\ thaliana} root entries in scPlantDB's 30-entry atlas catalog were audited before protocol freeze. "
        r"Beyond the four diagnostic studies ($S_{\mathrm{old}}$) and excluded SRP330542, five candidate entries lacked untreated "
        r"wild-type droplet root libraries (mutants, nuclei, or reporter-only subsets). Five independent wild-type droplet studies "
        r"met all admission criteria as the held-out evaluation cohort ($S_{\mathrm{new}}$): SRP166333 \cite{JeanBaptiste2019} "
        r"(2 libraries, 10,668 six-class cells, 4 present classes lacking Columella and LRC), SRP169576 \cite{Shulse2019} (Drop-seq, "
        r"10 libraries, 22,747 cells), SRP267870 \cite{Shahan2022} (11 fresh wild-type libraries, 115,344 cells), SRP285817 "
        r"\cite{Gala2021} (2 untreated control libraries, 5,575 cells), and SRP394711 \cite{Nolan2023} (6 untreated control libraries, "
        r"54,421 cells). Heat-shock, bulk, bent-root, brassinosteroid/solvent-treated, mutant, and reused libraries were excluded "
        r"before modeling. In SRP169576, libraries A--C (1\% sucrose, 13,807 cells) were admitted before protocol freeze alongside "
        r"libraries D--J (no sucrose, 8,940 cells) to harmonize basal medium and tracked in a pre-specified sucrose stratification."
    )
    a("")
    a(
        r"Provenance and leakage auditing explicitly excluded three libraries in SRP267870 reusing $S_{\mathrm{old}}$ runs "
        r"(pp1 / GSM3490689 from SRP171040; dc1 / GSM3511858 and dc2 / GSM3511859 from SRP173393) and one reused library in "
        r"SRP394711 (sc\_1 / GSM4625993). Automated checks across all 36 study pairs and all 903 physical-library pairs (including "
        r"all 156 SRP267870 $\times$ $S_{\mathrm{old}}$ and 372 $S_{\mathrm{old}} \times S_{\mathrm{new}}$ library pairs) "
        r"confirmed zero GSM, SRX, BioSample, and SRR overlaps (28/36 study pairs GSM-comparable because SRP182008 lacks GSM "
        r"accessions) and zero identical 32,241-AGI raw count profiles. The admitted $K=9$ cohort comprises 40 libraries (119 SRR "
        r"runs) and 261,139 six-class cells ($S_{\mathrm{new}}$: 31 libraries, 100 SRR runs, 208,755 cells), sharing 30,766 "
        r"expressed AGI loci across all nine studies while modeled on the fixed 32,241-AGI feature axis (1,475 loci are "
        r"structurally zero in Drop-seq SRP169576 and had 0/2,000 overlap with training HVGs in all 7/7 SRP169576 fits)."
    )

    # Section 3
    a(r"\section{Methods}")
    a(r"\subsection{Partition Design, Preprocessing, Classifiers, and Calibration}")
    a(
        r"\textbf{Closed-set splits and preprocessing ($K = 4$).} Across the 52,384 closed-set cells, 33 splits were constructed: "
        r"5 pooled stratified random splits (stratified jointly by study and canonical cell type across all four studies), 4 outer "
        r"LODO folds, 12 capacity-matched in-domain inner folds (3 random splits per outer training pool), and 12 held-out-study "
        r"inner folds (3 inner-LODO folds per pool; minimum training Endodermis: 3,903 random, 2,649 outer LODO, 1,637 in-domain "
        r"inner, 1,306 held-out-study inner). Inside every training partition independently, top 2,000 HVGs were selected strictly "
        r"on training raw integer UMI counts via Seurat v3 (\texttt{flavor=" + '"' + r"seurat\_v3" + '"' + r"}, \texttt{batch\_key=" + '"' + r"study" + '"' + r"} "
        r"when $\geq 2$ studies), followed by CP10K normalization, $\log(1+x)$ transformation, and training-fitted per-gene "
        r"$z$-score standardization clipped to $[-10, +10]$. Comparing cohort sum-of-squares against Scanpy Welford variance "
        r"accumulation across 100 closed-set and leave-tissue splits verified 2,000/2,000 identical HVGs in 96/100 splits and a "
        r"single tie-boundary swap (1,999/2,000 shared HVGs, identical standardization on all shared columns) in 4/100 splits."
    )
    a("")
    a(
        r"\textbf{Models, weight provenance, and calibration.} Five closed-set configurations were benchmarked on $K=4$: Centroid "
        r"(L2-normalized class-mean cosine baseline), L2-regularized multinomial logistic regression (LogReg; L-BFGS, $C=1.0$, "
        r"\texttt{max\_iter}=200, balanced weights), LightGBM (300 trees, learning rate 0.05, 31 leaves, \texttt{min\_child\_samples}=20, "
        r"row/feature subsampling 0.8, balanced weights, seed 20261222), single-seed ResidualMLP (seed 20261222; 579,462 parameters "
        r"on 2,000 HVGs: $[256, 128]$ with LayerNorm, SiLU, Dropout 0.2, and a bias-free linear skip $256 \rightarrow 128$ summed "
        r"with the main projection; AdamW $\mathrm{lr}=10^{-3}$, weight decay $10^{-4}$, batch size 512, 30 epochs, class-weighted "
        r"cross-entropy), and a 3-seed ResidualMLP probability ensemble (seeds 20261222--20261224). Tables~\ref{tab:rq12} and "
        r"\ref{tab:s1}--\ref{tab:s2} retain the original $K=4$ GPU baseline weights; all $K=4$ leave-tissue OOD, permutation, leaf, "
        r"UMI-thinning, FACS-retraining, and converged attribution experiments use deterministic CPU-retrained ResidualMLP weights "
        r"(outer-LODO Macro-F1: 0.7086, 0.7151, 0.7405, 0.8869; mean 0.7628, within 1.0~pp of 3-seed GPU intervals in 4/4 studies). "
        r"A two-layer residual variant (four-study mean 0.7580) is reported alongside as an architecture control. At 90\% target "
        r"coverage on each outer LODO fold, three calibration states were compared: \textit{in-domain scaling} ($T \in [0.05, 20]$ "
        r"and 90\% MSP cutoff $\tau$ fitted on 3-fold in-domain out-of-fold logits), \textit{held-out-study scaling} ($T$ and $\tau$ "
        r"fitted on inner-LODO held-out-study logits), and \textit{uncalibrated with held-out-study cutoff} ($T=1$, $\tau$ from "
        r"inner-LODO held-out-study logits)."
    )

    a(r"\subsection{Leave-One-Tissue $\times$ Leave-One-Study OOD Design and Operating Conventions}")
    a(
        r"Each study $s$ and root tissue $t$ were held out jointly (24 outer rotations in $K=4$, 3 inner-LODO calibration folds "
        r"each; 96 fits per model family). Every scorer is reported under two parallel conventions: (1) \textbf{Matched 90\% "
        r"known-tissue acceptance} (oracle per-rotation cutoff at exact 90.0\% known acceptance isolating score ranking: unknown "
        r"rejection rate, selective risk, Endodermis acceptance $C_{\mathrm{endo}}$, and $|C_{\mathrm{endo}} - 90\%|$); and "
        r"(2) \textbf{Locked inner-LODO deployment} (thresholds frozen strictly on inner-LODO folds without seeing the held-out "
        r"study, measuring realized known acceptance, target deviation MAD $= \mathrm{mean}|c - 90\%|$, and deployed rejection). "
        r"Primary $K=4$ dual gates paired held-out-study MSP with $k$-nearest-neighbor distance ($k=50$ in L2-normalized 128D "
        r"ResidualMLP embeddings or raw PCA50) by splitting the 10\% calibration abstention budget into 5\% MSP + 5\% kNN (5+5) "
        r"or 8\% MSP + 2\% kNN (8+2) against a pre-specified $+10.0$~pp matched rejection criterion. Secondary scorers comprised "
        r"128D penultimate Mahalanobis distance (pooled within-class covariance with $n-5$ denominator and symmetric pseudoinverse "
        r"\texttt{rcond}$=10^{-12}$), class-conditional conformal prediction sets ($\alpha=0.10$ and $1-\max_c p_c$), negative "
        r"maximum raw logit ($-\max_c z_c$), negative logsumexp energy, Shannon entropy, and two trivial depth baselines "
        r"(detected AGI count and expression fraction)."
    )

    a(r"\subsection{Controls, UMI Thinning, Multi-Source Label Audit, Attributions, and Ablations}")
    a(
        r"\textbf{Permutations, leaf controls, and UMI thinning.} Three permutations acted strictly on known-tissue cells of each "
        r"held-out study restricted to the fold's 2,000 training HVGs: bi-marginal swaps (8-pass raw integer swaps preserving cell "
        r"and gene totals), gene-wise column shuffling in $\log(1+\mathrm{CP10K})$, and within-cell raw HVG shuffling. External "
        r"leaf controls comprised 5,349 wild-type \textit{A.\ thaliana} cells from GSE167135 / SRP307169 \cite{LopezAnido2021} "
        r"(1,938 Mesophyll and 3,411 Leaf guard cells across deep ATML1p SRX10136411 and three shallow TMMp libraries "
        r"SRX10136412--14). All 52,384 known-root cells were thinned binomially to 50\%, 25\%, and 10\% UMI and to target medians "
        r"matching ATML1p mesophyll (2,628 UMI target; realized root thinned median 2,403 UMI), TMMp mesophyll (450 UMI), and "
        r"pooled TMMp median (442 UMI), evaluated across all cells and the paired QC-retained ($\geq 200$ AGI) subset."
    )
    a("")
    a(
        r"\textbf{Multi-source labels, attributions, and ablations.} Cell-level scPlantDB labels were audited against CellBlaster "
        r"(48,532 shared six-class cells), Shahan et al.\ \cite{Shahan2022} (11,002 cells on three reused libraries), and a "
        r"cluster-free FACS reference built from 39 sorted root RNA-seq libraries in Li et al.\ \cite{Li2016} (PRJNA323955; 13 "
        r"lines $\times$ 3 replicates, excluding WOX5 and SCR), using nine KCl-control ATH1 microarrays in Gifford et al.\ "
        r"\cite{Gifford2008} (GSE7631: GSM184476--78 E4722 LRC, GSM184485--87 E1001 Epi+Cortex, GSM184522--24 WOL Stele) solely "
        r"to screen WER-derived LRC markers (GSE7631 lacks Columella and merges populations). Each cell was projected by 1,120-gene "
        r"Pearson correlation on the same single-cell matrix; FACS-retrained closed-set Macro-F1 (200 fits across 4 closed + 96 "
        r"leave-tissue splits) therefore reflects expression-derived targets and is not directly comparable to scPlantDB F1. "
        r"Unscaled Endodermis scores across all 4,879 reference Endodermis cells were attributed via standardized feature-coefficient "
        r"products ($x \cdot \mathrm{coef}$, LogReg), native TreeSHAP (\texttt{pred\_contrib=True}, LightGBM \cite{Lundberg2020}), "
        r"and Integrated Gradients (ResidualMLP \cite{Sundararajan2017}) using $\alpha=t^4$ ($d\alpha=4t^3\,dt$) with 256-point "
        r"composite Gauss--Legendre \texttt{float64} quadrature from the zero baseline (4,879 cells) and 50 stratified real "
        r"training references per fold (243,950 paths per MLP; 487,900 total paths), updating 12-test BH-FDR hypergeometric "
        r"enrichment \cite{Benjamini1995} against the 6-AGI Shahan panel (AT1G16390, AT1G30750, AT3G54220, AT4G16270, AT5G46600, "
        r"AT5G57620). Single-category deletions of organellar (120 loci), cytosolic 80S ribosomal (246 loci \cite{Salih2020}), and "
        r"protoplasting-induced genes (3,533 loci \cite{Denyer2019}) were tested on LogReg, the two-layer residual MLP variant, and "
        r"LightGBM against 10 expression-matched draws (756 fits), 10 HVG-matched random controls (120 fits), and 3-seed paired MLP "
        r"(16 fits)."
    )

    a(r"\subsection{Frozen Nine-Study Protocol and Pre-Unblinding Amendment 1 ($K = 9$)}")
    a(
        r"Before any outer-fold model fit or evaluation on $S_{\mathrm{new}}$, the $K=9$ protocol was cryptographically frozen "
        r"(\texttt{preregistration/PROTOCOL\_v2\_EXPANSION\_v1.0\_PREREG\_EN.md}, SHA-256 "
        + break_hex(ctx["prereg_md_sha"])
        + r"; 15-file bundle \texttt{RootCellAI\_v2\_PREREG\_v1.0\_EN.zip}, SHA-256 "
        + break_hex(ctx["prereg_zip_sha"])
        + r"). Each outer rotation trains on 8 studies (5 known tissues) and calibrates across 8 inner-LODO folds (each trained "
        r"on 7 studies; 216 inner + 52 outer + 9 closed = 277 splits $\times$ 3 models = 831 fits). Confirming frozen LightGBM "
        r"$-\max(\mathrm{raw\_logits})$ over ResidualMLP held-out-study MSP on $S_{\mathrm{new}}$ (28 primary rotations, 23 "
        r"Endodermis-known rotations) required passing four criteria simultaneously: (1) equal-study matched-90\% rejection gain "
        r"$\geq +10.0$~pp with $\geq 4/5$ studies positive; (2) matched-90\% selective risk $\Delta \leq +1.0$~pp; (3) "
        r"tissue-equal matched-90\% Endodermis absolute gap $\Delta \leq +2.0$~pp (23 rotations); and (4) locked 8-inner-fold "
        r"deployed MAD $\leq 5.0$~pp. At fold 113/277 prior to unblinding, Amendment 1 received a DigiCert RFC 3161 timestamp "
        r"(2026-12-30 20:28:55 UTC+8, 12:28:55 UTC; \texttt{preregistration/amendment1/amendment1\_bundle.zip}, SHA-256 "
        + break_hex(ctx["a1_zip_sha"])
        + r"), adding the condition LightGBM $-\max(\mathrm{raw\_logits}) - \mathrm{LightGBM\ MSP} > +3.0$~pp (margin chosen "
        r"knowing the $K=4$ difference $+6.69$~pp). The $K=9$ run executed in a single deterministic process on an AMD Ryzen 9 "
        r"8940HX + NVIDIA RTX 5060 Laptop GPU workstation after passing a 53/53 forward-versus-reversed blind bitwise parity check "
        r"on SRP171040 $\leftrightarrow$ SRP173393, running CPU LightGBM concurrently with GPU ResidualMLP and \texttt{float64} "
        r"L-BFGS LogReg (\texttt{sparse64.cu}, locked in \texttt{identity.json} inside the RFC 3161-timestamped Amendment 1 archive)."
    )

    # Section 4
    a(r"\section{Results}")
    a(r"\subsection{Closed-Set Generalization and Threshold Transfer ($K = 4$)}")
    a(
        rf"Across all 20 study-by-model pairs on identical closed-set cells (Table~\ref{{tab:rq12}}, Figure~\ref{{fig:fig2}}a--c, "
        rf"Supplementary Table~\ref{{tab:s1}}), 5-fold pooled stratified random splits overstated unseen-study LODO Macro-F1, with "
        rf"per-study drops from {tex_escape(d['pair_drop_min'])} to {tex_escape(d['pair_drop_max'])} ($+0.260$ across all three "
        rf"individual MLP seeds) and four-study equal-mean drops of $+0.105$ (Centroid, 0.833 $\rightarrow$ 0.728), $+0.167$ "
        rf"(LogReg, 0.920 $\rightarrow$ 0.753), $+0.185$ (single-seed MLP, 0.940 $\rightarrow$ 0.755), $+0.184$ (3-seed MLP "
        rf"ensemble, 0.944 $\rightarrow$ 0.760), and $+0.191$ (LightGBM, 0.955 $\rightarrow$ 0.764). Roughly 71\% of LightGBM's "
        rf"random-split margin over Centroid vanished on unseen studies ($+0.122 \rightarrow +0.036$). Errors concentrated in "
        rf"bidirectional Columella $\leftrightarrow$ LRC confusion whose dominant direction reversed between SRP171040 (78\% "
        rf"Columella $\rightarrow$ LRC in single-seed MLP, 82\% in LightGBM) and SRP173393 (65\% LRC $\rightarrow$ Columella in "
        rf"single-seed MLP, 77\% in LightGBM; Figure~\ref{{fig:fig3}}a, Supplementary Figure~\ref{{fig:figs1}}), while Centroid "
        rf"led unseen-study Endodermis F1 (\textbf{{{d['centroid_endo_f1']}}} vs.\ 0.82--0.84; Figure~\ref{{fig:fig3}}b--c)."
    )

    # Table 2
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.6pt}")
    a(r"\caption{Four-study closed-set Macro-F1 (5-fold pooled random vs.\ outer LODO) and 90\%-target MSP threshold-transfer summary.}")
    a(r"\label{tab:rq12}")
    a(r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule")
    a(r"Model ($K=4$ baseline) & Rand F1 & LODO F1 & Drop & Endo AP & In-dom $|c-.9|$ & Held-out $|c-.9|$ & Uncal $|c-.9|$ & Endo gap $\Delta$ & Risk $\Delta$ \\\midrule")
    for r in d["t2_rows"]:
        a(
            f"{tex_escape(r['model'])} & {r['f1_r']} & {r['f1_l']} & {tex_escape(r['df1'])} & {r['ap_l']} & "
            f"{r['dev_a']} & {r['dev_b']} & {r['dev_u']} & {tex_escape(r['d_gap'])} & {tex_escape(r['d_risk'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Fig 2 & Fig 3
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.88\textwidth]{../figures/fig2_rq1_generalization.pdf}")
    a(
        r"\caption{\textbf{Closed-set generalization on $K=4$ studies.} \textbf{(a)} 5-fold pooled random splits (open circles) "
        r"vs.\ outer-LODO (filled squares) Macro-F1. \textbf{(b)} Four-study equal-mean paired drops (individual studies as open "
        r"symbols; 3-seed MLP range bar shown). \textbf{(c)} Per-class unseen-study LODO F1.}"
    )
    a(r"\label{fig:fig2}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.84\textwidth]{../figures/fig3_confusion_pr.pdf}")
    a(
        r"\caption{\textbf{Single-seed MLP LODO confusion matrices and Endodermis performance.} \textbf{(a)} Row-normalized LODO "
        r"confusion matrices showing bidirectional Columella $\leftrightarrow$ LRC reversal. \textbf{(b)} Endodermis LODO vs.\ "
        r"random AP. \textbf{(c)} Unseen-study Endodermis F1, precision, and recall (Centroid leads F1 at 0.90).}"
    )
    a(r"\label{fig:fig3}\end{figure}")

    a(
        r"Under 90\%-target MSP threshold transfer (Figures~\ref{fig:fig4}--\ref{fig:fig5}, Supplementary Table~\ref{tab:s2}), "
        r"comparing in-domain scaling, held-out-study scaling, and uncalibrated held-out-study cutoffs separated two mechanisms: "
        r"selecting cutoffs on held-out training studies stabilized target coverage (cutting single-seed MLP mean $|c - 0.90|$ from "
        r"7.7~pp under in-domain scaling to 2.4~pp with held-out-study scaling and 2.2~pp without temperature scaling; 51--66 "
        r"equal-budget swaps per study, $<0.75\%$), whereas held-out-study temperature scaling specifically improved probability "
        r"calibration (reducing single-seed MLP NLL from 1.66 uncalibrated and 0.79 in-domain to 0.63, and 15-bin ECE from 0.166 "
        r"and 0.130 to 0.075), while leaving study-specific Endodermis coverage gaps ($-8.8$ to $+6.5$~pp) unresolved."
    )

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.88\textwidth]{../figures/fig4_calibration_reliability.pdf}")
    a(
        r"\caption{\textbf{Cross-study probability calibration on $K=4$ studies.} \textbf{(a)} 15-bin reliability diagrams for "
        r"single-seed MLP (filled connected bins: $n\geq 20$; open markers: $n<20$). \textbf{(b)} Four-study equal-mean NLL, "
        r"15-bin ECE, and multiclass Brier score across uncalibrated, in-domain, and held-out-study scaling.}"
    )
    a(r"\label{fig:fig4}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.82\textwidth]{../figures/fig5_rq2_selective_transfer.pdf}")
    a(
        r"\caption{\textbf{90\%-target selective threshold transfer on $K=4$ studies.} \textbf{(a)} Selective risk-coverage "
        r"trajectories. \textbf{(b)} Target coverage deviation $|c-0.90|$ and signed Endodermis gap across in-domain, "
        r"held-out-study, and uncalibrated held-out-study cutoffs. \textbf{(c)} Endodermis acceptance $C_{\mathrm{endo}}$, "
        r"effective recall $R_{\mathrm{endo}}$, and outside-set acceptance. \textbf{(d)} Threshold transfer vs.\ 90\% equal-budget swaps.}"
    )
    a(r"\label{fig:fig5}\end{figure}")

    # Section 4.2
    a(r"\subsection{Unseen-Tissue Rejection Failure and Scorer Contrasts ($K = 4$)}")
    a(
        r"Across 24 leave-one-tissue $\times$ leave-one-study rotations on CPU-retrained ResidualMLP (Table~\ref{tab:ood}, "
        r"Figure~\ref{fig:fig6}a--b), held-out-study calibrated ResidualMLP MSP rejected only \textbf{30.66\%} of unseen root "
        r"tissue cells at matched 90\% known acceptance (69.34\% misaccepted; study means 23.61\%--37.81\%) and \textbf{26.09\%} "
        r"under locked deployment (91.46\% known acceptance, MAD 2.40~pp). Pre-specified L2-kNN + MSP dual gates did not meet the "
        r"$+10.0$~pp criterion: ResidualMLP 5+5 and 8+2 gained only \textbf{+1.07~pp} (31.72\%, 4/4 positive, risk $-0.13$~pp, "
        r"Endodermis gap $+0.38$~pp, deployed MAD 2.32~pp) and \textbf{+2.84~pp} (33.50\%, 4/4 positive, risk $-0.21$~pp, "
        r"Endodermis gap $+0.68$~pp, deployed MAD 2.35~pp, deployed rejection 29.61\%). The two-layer residual architecture control "
        r"confirmed the same result (MSP 31.22\% / 26.99\%; 5+5 $+0.46$~pp; 8+2 $+1.58$~pp)."
    )

    # Table 3
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.8pt}")
    a(r"\caption{Cross-study leave-one-tissue OOD rejection across 24 rotations ($K=4$): matched 90\% known acceptance and locked inner-LODO deployment.}")
    a(r"\label{tab:ood}")
    a(r"\begin{tabular}{@{}llrrrrrrrrl@{}}\toprule")
    a(r"Model \& Scorer & Role & AUROC & Match\% & $\Delta$Own & $\Delta$MLP & DepCov\% & MAD & DepRej\% & Status \\\midrule")
    for r in d["t3_rows"]:
        a(
            f"{tex_escape(r['scorer'])} & {tex_escape(r['role'])} & {r['auroc']} & {r['m_rej']} & "
            f"{tex_escape(r['gain_same'])} & {tex_escape(r['gain_mlp'])} & {r['d_cov']} & {r['d_mad']} & {r['d_rej']} & {tex_escape(r['verdict'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}")
    a(
        r"\vspace{2pt}\parbox{\textwidth}{\scriptsize \textit{Notes:} *Secondary ResidualMLP Mahalanobis shrank from 45.42\% "
        r"matched to 34.63\% deployed (92.91\% known coverage) and widened matched Endodermis absolute gap by $+2.32$~pp ($>2.0$~pp); "
        r"not promoted. **Exploratory LightGBM $-\max(\mathrm{raw\_logits})$ (54.17\% / 55.24\%, $+23.51$~pp vs.\ ResidualMLP MSP, "
        r"deployed MAD 3.01~pp) was locked as the single candidate for independent $K=9$ validation (Section~4.6).}"
    )
    a(r"\end{table}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.88\textwidth]{../figures/fig6_ood_rejection_benchmark.pdf}")
    a(
        r"\caption{\textbf{Cross-study unseen-root-tissue rejection benchmark ($K=4$, 24 rotations).} \textbf{(a)} Pre-specified "
        r"dual-gate matched-90\% gains against the $+10.0$~pp criterion. \textbf{(b)} Matched-90\% vs.\ locked-deployment "
        r"rejection and realized known coverage. \textbf{(c)} $2\times 2$ embedding $\times$ normalization ablation on ResidualMLP. "
        r"\textbf{(d)} Per-tissue rejection and non-root-cap (4) vs.\ root-cap (2) subgroup means.}"
    )
    a(r"\label{fig:fig6}\end{figure}")

    a(
        r"\textbf{2$\times$2 representation grid, conformal sets, and tissue routing (Figure~\ref{fig:fig6}c--d, Supplementary "
        r"Table~\ref{tab:s3}).} Across all eight MLP 128D vs.\ PCA50 $\times$ Raw vs.\ L2 dual gates on ResidualMLP, matched gains "
        r"never exceeded $+3.87$~pp (MLP 128D Raw 8+2 at 34.52\% / 30.65\%); standalone MLP 128D kNN reached 38.64\% / 33.05\% "
        r"(Raw) and 38.09\% / 32.07\% (L2), while PCA50 gates suffered severe deployment drift (16.45\% Raw 8+2 and 16.15\% L2 8+2 "
        r"on ResidualMLP; on LightGBM, PCA50 + MSP 5+5 and 8+2 lowered matched rejection by $-3.86$ and $-9.26$~pp [43.62\% and "
        r"38.23\% vs.\ 47.48\%] and lowered deployed rejection by $-9.49$ and $-19.64$~pp [41.54\% and 31.39\% vs.\ 51.03\%]). "
        r"Class-conditional conformal sets ($\alpha=0.10$) produced empty-set rejection on only 0.10\%--1.41\% of unseen-tissue "
        r"cells across all models, while $1-\max_c p_c$ gained $+2.83$~pp matched (33.49\%) but fell $-3.29$~pp deployed (22.80\% "
        r"at 93.08\% coverage). Matched rejection was higher on the four non-root-cap tissues (Cortex, Endodermis, Epidermis, "
        r"Stele) than on the Columella/LRC root-cap pair (34.05\% vs.\ 23.86\% for ResidualMLP MSP; 63.84\% vs.\ 34.83\% for "
        r"LightGBM $-\max(\mathrm{raw\_logits})$)."
    )

    # Section 4.3
    a(r"\subsection{Positive Controls, Leaf Depth Confounding, and Known-Root UMI Thinning}")
    a(
        r"Evaluating count permutations and external GSE167135 leaf cells in both conventions (Table~\ref{tab:controls}, "
        r"Figure~\ref{fig:fig7}a--b, Supplementary Table~\ref{tab:s4}) exposed both a permutation-control failure and severe "
        r"within-study depth confounding. On bi-marginal permutations preserving cell and gene totals, ResidualMLP MSP rejected "
        r"30.90\% / 26.15\% (matching real unseen root at 30.66\% / 26.09\%), while both LightGBM $-\max(\mathrm{raw\_logits})$ "
        r"(41.3\% matched vs.\ 54.2\% real unseen root) and ResidualMLP Mahalanobis (39.3\% vs.\ 45.4\%) rejected \textit{fewer} "
        r"bi-marginal permutations than real unseen root tissues; rejection rose sharply only when within-cell HVG co-expression was "
        r"destroyed (49.99\% / 43.03\% ResidualMLP MSP; 84.92\% / 84.45\% LightGBM $-\max(\mathrm{raw\_logits})$). On GSE167135 "
        r"leaf cells (1,938 Mesophyll and 3,411 guard cells), ResidualMLP MSP rejected 28.16\% / 23.84\% of mesophyll and 48.78\% / "
        r"41.52\% of guard cells (LightGBM $-\max(\mathrm{raw\_logits})$: 89.15\% / 89.01\% and 93.72\% / 92.91\%). However, "
        r"GSE167135 is heavily depth-confounded: the trivial Detected AGIs baseline alone rejected \textbf{58.37\% matched / "
        r"58.27\% deployed} of guard cells (20.37\% / 16.81\% mesophyll), jumping from 2.90\% deployed guard-cell rejection in "
        r"deep ATML1p (SRX10136411, median 5,409 guard / 2,628 mesophyll UMI) to 92.71\%--96.42\% across the three shallow TMMp "
        r"libraries (SRX10136412--14, median 473--510 guard / 406--475 mesophyll UMI; Figure~\ref{fig:fig7}b)."
    )

    # Table 4
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.6pt}")
    a(r"\caption{Positive controls (permutations on held-out known cells and GSE167135 leaf cells): Matched 90\% / Deployed \% rejection.}")
    a(r"\label{tab:controls}")
    a(r"\begin{tabular}{@{}lrrrrrr@{}}\toprule")
    a(r"Model \& Scorer & Held Root & Bi-marg.\ Perm & Gene Perm & Cell Perm & Leaf Mesophyll & Leaf Guard Cell \\\midrule")
    for r in d["t4_rows"]:
        a(f"{tex_escape(r['scorer'])} & {r['root']} & {r['joint']} & {r['col']} & {r['cell']} & {r['meso']} & {r['guard']} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table 5
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.6pt}")
    a(r"\caption{Known-root binomial UMI thinning (52,384 cells): deployed false rejection and paired drift ($\Delta$~pp vs.\ unthinned baseline; QC$\geq 200$ shows paired unthinned $\rightarrow$ thinned rates).}")
    a(r"\label{tab:thinning}")
    a(r"\begin{tabular}{@{}lrrrrr@{}}\toprule")
    a(r"Thinning Level & $<200$ & ResidualMLP All & MLP QC$\geq 200$ & LGBM max-logit All & LGBM QC$\geq 200$ \\\midrule")
    for r in d["t5_rows"]:
        lv_tex = r["level"].replace("ATML1p target (2,628 UMI; med. 2,403)", "ATML1p (2,628 target; 2,403 med.)")
        a(
            f"{tex_escape(lv_tex)} & {tex_escape(r['qc_fail'])} & {tex_escape(r['mlp_all'])} & "
            f"{tex_escape(r['mlp_ret'])} & {tex_escape(r['lgb_all'])} & {tex_escape(r['lgb_ret'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    a(
        r"\textbf{Known-root UMI thinning (Table~\ref{tab:thinning}, Figure~\ref{fig:fig7}c).} At 10\% UMI retention (42.70\% "
        r"secondary QC failure $<200$ genes), LightGBM $-\max(\mathrm{raw\_logits})$ deployed false rejection drifted by "
        r"\textbf{+20.91~pp} (10.29\% $\rightarrow$ 31.20\%) across all cells and \textbf{+7.22~pp} (8.49\% $\rightarrow$ 15.71\%) "
        r"on paired QC-retained cells (ResidualMLP MSP: $+5.15$~pp all / $+2.51$~pp QC-retained). At TMMp mesophyll median depth "
        r"(450 UMI, 0.21\% QC failure; pooled 442 UMI, 0.24\% fail), LightGBM $-\max(\mathrm{raw\_logits})$ rejected 19.47\% "
        r"(450 UMI) and 19.63\% (442 UMI) of thinned root cells---72.85~pp below its 92.31\% deployed rejection on same-depth "
        r"TMMp leaf mesophyll ($n=155$ cells across three TMMp libraries: $46+63+46$)."
    )

    # Fig 7
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.90\textwidth]{../figures/fig7_controls_depth_labels.pdf}")
    a(
        r"\caption{\textbf{Positive controls, GSE167135 library depth confounding, UMI thinning, and multi-source label audit.} "
        r"\textbf{(a)} Permutations and GSE167135 leaf rejection (bars: deployed; circles: matched 90\%). "
        r"\textbf{(b)} ATML1p vs.\ TMMp depth confounding in guard cells and mesophyll. "
        r"\textbf{(c)} Known-root binomial UMI thinning vs.\ same-depth TMMp leaf mesophyll ($n=155$, 92.3\%). "
        r"\textbf{(d)} Multi-source 6-class concordance ($\kappa$) and 200-model FACS retraining sensitivity.}"
    )
    a(r"\label{fig:fig7}\end{figure}")

    # Section 4.4
    a(r"\subsection{Multi-Source Label Independence Audit and 200-Model FACS Retraining}")
    a(
        r"Auditing scPlantDB against external annotation sources (Table~\ref{tab:labels}, Figure~\ref{fig:fig7}d) established "
        r"that CellBlaster is \textbf{100.00\% identical ($\kappa=1.000$)} on all 48,532 shared closed-set cells (shared upstream "
        r"origin), Shahan et al.\ \cite{Shahan2022} agrees on \textbf{87.75\% ($\kappa=0.845$)} of 11,002 shared cells across three "
        r"reused libraries (skewed toward deep cells: matched median 11,205.5 vs.\ 1,533 UMI unmatched), and cluster-free FACS bulk "
        r"projections (PRJNA323955 \cite{Li2016} + GSE7631 LRC screen \cite{Gifford2008}) agree on \textbf{60.42\% ($\kappa=0.524$)} "
        r"across all 52,384 cells (58.02\% of scPlantDB Columella assigned to FACS LRC). Full 200-model retraining under FACS "
        r"labels yielded closed-set LODO Macro-F1 of 0.854 (ResidualMLP) and 0.879 (LightGBM) on expression-derived targets, kept "
        r"ResidualMLP dual gates below the $+10$~pp criterion ($+1.94 / +3.75$~pp, with ResidualMLP 8+2 breaching 5.0~pp MAD at "
        r"\textbf{5.34~pp}), and preserved LightGBM $-\max(\mathrm{raw\_logits})$'s matched gain (\textbf{+13.59~pp}, 4/4 "
        r"positive, $+12.33$ to $+14.81$~pp, risk $-1.17$~pp, Endodermis gap $+0.01$~pp) while raising its deployed MAD to "
        r"\textbf{7.86~pp} ($>5.0$~pp)."
    )

    # Table 6
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.8pt}")
    a(r"\caption{Multi-source 6-class label concordance against scPlantDB and 200-model independent FACS retraining sensitivity.}")
    a(r"\label{tab:labels}")
    a(r"\begin{tabular}{@{}lrrrrrll@{}}\toprule")
    a(r"Label Source \& Weights & $n$ & Agree\% & $\kappa$ & MLP & LGBM & Match-90\% $\Delta$ vs.\ MLP MSP & Dep.\ MAD \\\midrule")
    a(r"scPlantDB (K=4 CPU base) & 52,384 & 100.00 & 1.000 & 0.763 & 0.763 & MLP 8+2: $+2.84$; LGBM: $+23.51$~pp & 2.35 / 3.01~pp \\")
    a(r"CellBlaster (shared) & 48,532 & 100.00 & 1.000 & 0.769 & 0.768 & Identical on shared 6-class cells & Non-indep. \\")
    a(r"Shahan 2022 (3 libs) & 11,002 & 87.75 & 0.845 & 0.755 & 0.768 & Fixed-weight subset check ($K=2$) & High-UMI \\")
    a(r"FACS (fixed scPlantDB) & 52,384 & 60.42 & 0.524 & 0.554 & 0.554 & MLP 5+5/8+2: $+0.61$/$+1.81$; LGBM $+16.13$ & 2.81 / 5.47~pp \\")
    a(r"\textbf{FACS (200-fit retrain)} & \textbf{52,384} & \textbf{60.42} & \textbf{0.524} & \textbf{0.854} & \textbf{0.879} & \textbf{MLP 5+5/8+2: $+1.94$/$+3.75$; LGBM $+13.59$} & \textbf{5.34 / 7.86~pp ($>$5)} \\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Section 4.5
    a(r"\subsection{Single-Category Gene Ablations and Converged Neural Attributions}")
    a(
        r"\textbf{Single-category gene ablations and HVG-matched controls (Table~\ref{tab:ablation}, Figure~\ref{fig:fig8}c--d).} "
        r"Across all 33 $K=4$ splits, organellar genes (120 loci) entered \textbf{0 HVGs in 33/33 splits}, ribosomal genes (246 "
        r"loci) entered 0--27 HVGs (1, 17, 20, 17 on outer LODO folds), and Denyer bulk protoplasting-induced genes (3,533 loci) "
        r"entered 460--597 HVGs (554, 496, 490, 540), showing that feature replacement in the 3,873-gene union ablation was driven "
        r"by protoplasting-induced genes. Evaluated on LogReg, the two-layer residual MLP variant (baseline 0.758), and LightGBM "
        r"(756 single-category fits, 120 HVG-matched random control fits, and 16 three-seed MLP fits), deleting protoplasting-induced "
        r"genes beat all 10/10 HVG-matched random deletions ($+1.48$/$+1.15$/$+0.94$~pp; rank 1/11 in every model), yet relative to "
        rf"full features LogReg ($-0.91$~pp) and the two-layer MLP variant ($-0.41$~pp primary seed; \textbf{{{tex_escape(d['mlp_3s_delta'])}~pp}} "
        r"3-seed mean, 2 studies up / 2 down) declined while LightGBM gained $+0.41$~pp (2/4 studies above both full and random "
        r"mean). Deleting protoplasting-induced genes thus does not consistently improve cross-study generalization."
    )

    # Table 7
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.1pt}")
    a(r"\caption{Single-category organellar, ribosomal, and protoplasting-induced LODO Macro-F1 ablations (756 fits) and HVG-matched random controls (120 fits; $\Delta$ in pp).}")
    a(r"\label{tab:ablation}")
    a(r"\begin{tabular}{@{}lrrrrrll@{}}\toprule")
    a(r"Model ($K=4$ LODO) & Full & Organellar $\Delta$ & Ribosomal $\Delta$ & Protoplast.\ $\Delta$ & HVG-Rand & Prot.\ $-$ Rand (Rank) & $>$ Full \& Rand \\\midrule")
    for r in d["t7_rows"]:
        a(
            f"{tex_escape(r['model'])} & {r['full']} & {tex_escape(r['del_b'])} & {tex_escape(r['del_c'])} & "
            f"{tex_escape(r['del_d'])} & {tex_escape(r['a1_rand'])} & {tex_escape(r['d_vs_a1'])} & {tex_escape(r['both_pos'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    a(
        r"\textbf{Converged Integrated Gradients and marker enrichment (Figure~\ref{fig:fig8}a--b, Supplementary "
        r"Tables~\ref{tab:s5}--\ref{tab:s6}).} Along zero-baseline paths, $\alpha \leq 0.01$ carried a median 71.53\% of total "
        r"Endodermis-logit variation across 4,879 cells due to early LayerNorm rescaling, explaining 64-step uniform midpoint "
        r"failure (ResidualMLP P95 residual \textbf{0.6722}, 3,814/4,879 cells $\geq 5\%$). Applying $\alpha=t^4$ + 256-point "
        r"Gauss--Legendre \texttt{float64} quadrature reduced ResidualMLP zero-baseline protocol residual P95 to "
        r"\textbf{$2.17\times 10^{-15}$} (0/4,879 $\geq 5\%$; native \texttt{float32} endpoint check $3.81\times 10^{-7}$; "
        r"two-layer variant $1.89\times 10^{-13}$). Switching from zero baseline to 50 stratified real training-cell references "
        r"per fold (243,950 ResidualMLP paths; 487,900 paths across both MLP variants) reduced early $\alpha\leq 0.01$ variation "
        r"from 71.53\% to \textbf{0.39\%} (baseline effect rather than quadrature) with path P95 \textbf{$9.52\times 10^{-16}$}, "
        r"four-study equal-union Spearman $\rho=$ \textbf{0.915} (absolute) and \textbf{0.601} (signed), and 40/50 Top-50 overlap "
        r"(Jaccard 0.667). Reconciled 12-test BH-FDR enrichment updated SRP171040 ResidualMLP from unconverged 1/50 (AT1G16390, "
        r"$q=0.129$) to \textbf{2/50 (AT1G16390, AT5G57620, $p=0.00356, q=0.00610 \leq 0.05$)} under both converged zero and "
        r"real-reference IG, raising significant tests from 6/12 to \textbf{7/12}."
    )

    # Fig 8
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.84\textwidth]{../figures/fig8_ig_ablation_corrections.pdf}")
    a(
        r"\caption{\textbf{Converged MLP Integrated Gradients and controlled single-category gene ablations.} "
        r"\textbf{(a)} ResidualMLP IG relative completeness residuals ($n = 4{,}879$ cells and 243,950 real paths). "
        r"\textbf{(b)} Zero vs.\ 50-real-reference ranking concordance (487,900 paths across MLPs) and reconciled 7/12 enrichment. "
        r"\textbf{(c)} HVG replacement counts across 33 splits (organellar $=0$, ribosomal 0--27, protoplasting 460--597). "
        r"\textbf{(d)} Single-category Macro-F1 deltas, HVG-matched random controls ($10\times$), and 3-seed MLP ($-0.26$~pp).}"
    )
    a(r"\label{fig:fig8}\end{figure}")

    # Section 4.6 (NEW K=9 Results!)
    a(r"\subsection{Nine-Study Frozen-Protocol Validation and Amendment 1 Outcome ($K = 9$)}")
    a(
        rf"Across the five held-out expansion studies ($S_{{\mathrm{{new}}}}$: 208,755 six-class cells, 28 primary rotations, "
        rf"23 Endodermis-known rotations; Table~\ref{{tab:k9}}, Figure~\ref{{fig:fig9}}a--c, Supplementary Table~\ref{{tab:s7}}), "
        rf"the pre-specified primary hypothesis comparing frozen LightGBM $-\max(\mathrm{{raw\_logits}})$ against ResidualMLP "
        rf"held-out-study MSP was \textbf{{unconfirmed}}: three of four v1.0 criteria passed, while the Endodermis absolute "
        rf"coverage gap exceeded the 2~pp upper bound. Matched-90\% unseen-tissue rejection increased by "
        rf"\textbf{{{tex_escape(fmt_pp_raw(dec['rejection_improvement_pp'], 3))}~pp}} "
        rf"({fmt_pct(se_new[('lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\% vs.\ "
        rf"{fmt_pct(se_new[('mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\%; gate $\geq +10.0$~pp) with \textbf{{5/5}} studies "
        rf"positive (Jean-Baptiste {tex_escape(fmt_pp_raw(k9['ps_tot']['SRP166333'], 3))}, "
        rf"Shulse {tex_escape(fmt_pp_raw(k9['ps_tot']['SRP169576'], 3))}, "
        rf"Shahan {tex_escape(fmt_pp_raw(k9['ps_tot']['SRP267870'], 3))}, "
        rf"Gala {tex_escape(fmt_pp_raw(k9['ps_tot']['SRP285817'], 3))}, "
        rf"Nolan {tex_escape(fmt_pp_raw(k9['ps_tot']['SRP394711'], 3))}~pp; \textbf{{Pass}}). "
        rf"Matched-90\% selective risk changed by \textbf{{{tex_escape(fmt_pp_raw(dec['risk_delta_pp'], 3))}~pp}} (gate $\leq +1.0$~pp; "
        rf"\textbf{{Pass}}), and locked 8-inner-fold deployment MAD was \textbf{{{float(dec['locked_mad_pp']):.3f}~pp}} "
        rf"(gate $\leq 5.0$~pp; deployed rejection {fmt_pct(se_new[('lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}\% vs.\ "
        rf"{fmt_pct(se_new[('mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}\%; \textbf{{Pass}}). "
        rf"However, the matched-90\% Endodermis absolute coverage gap $|C_{{\mathrm{{endo}}}} - 90\%|$ widened by "
        rf"\textbf{{{tex_escape(fmt_pp_raw(dec['gap_delta_pp'], 3))}~pp}} across the 23 Endodermis-known rotations (gate $\leq +2.0$~pp; "
        rf"secondary study-equal nesting {tex_escape(fmt_pp_raw(dec['secondary_study_equal_gap_pp'], 3))}~pp; \textbf{{Fail}}). "
        rf"As a post-hoc descriptive check, this excess did not result from over-rejection of Endodermis cells: LightGBM "
        rf"$-\max(\mathrm{{raw\_logits}})$ accepted $>90\%$ of Endodermis cells in {k9['endo_lgb_gt90']}/23 rotations (unweighted "
        rf"mean {k9['endo_lgb_mean']:.2f}\%, range {k9['endo_lgb_min']:.2f}\%--{k9['endo_lgb_max']:.2f}\%, vs.\ "
        rf"{k9['endo_mlp_gt90']}/23 and mean {k9['endo_mlp_mean']:.2f}\% for ResidualMLP MSP), widening the two-sided absolute "
        rf"distance $|C_{{\mathrm{{endo}}}} - 90\%|$."
    )

    # Table 8: K=9 Primary Criteria & Amendment 1
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{4.0pt}")
    a(r"\caption{Nine-study frozen-protocol confirmatory criteria and pre-unblinding Amendment 1 outcome on $S_{\mathrm{new}}$ (28 rotations, 208,755 cells).}")
    a(r"\label{tab:k9}")
    a(r"\begin{tabular}{@{}lrrl@{}}\toprule")
    a(r"Criterion (LightGBM $-\max(\mathrm{raw\_logits})$ vs.\ ResidualMLP MSP) & Gate & Observed & Status \\\midrule")
    a(rf"C1: Matched-90\% unseen-tissue rejection gain & $\geq +10.0$~pp \& $\geq 4/5$ pos. & {tex_escape(fmt_pp_raw(dec['rejection_improvement_pp'], 3))}~pp (5/5 pos.) & Pass \\")
    a(rf"C2: Matched-90\% known selective risk $\Delta$ & $\leq +1.0$~pp & {tex_escape(fmt_pp_raw(dec['risk_delta_pp'], 3))}~pp & Pass \\")
    a(rf"C3: Matched-90\% Endodermis abs.\ gap $\Delta$ (23 rot.) & $\leq +2.0$~pp & {tex_escape(fmt_pp_raw(dec['gap_delta_pp'], 3))}~pp & \textbf{{Fail ($>2$~pp)}} \\")
    a(rf"C4: Locked 8-inner-fold deployment MAD & $\leq 5.0$~pp & {float(dec['locked_mad_pp']):.3f}~pp & Pass \\")
    a(rf"Amendment 1: LGBM max-logit $-$ LGBM MSP (fold 113/277) & $> +3.0$~pp & {tex_escape(fmt_pp_raw(a1['difference_pp'], 3))}~pp (5/5 pos.) & Pass* \\")
    a(r"\midrule\textbf{Overall Confirmatory Verdict (v1.0 \& Amended)} & \textbf{All simultaneously} & \textbf{3/4 v1.0 (+ Amend.\ 1)} & \textbf{Unconfirmed} \\\bottomrule")
    a(r"\end{tabular}\end{table}")

    # Fig 9
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.86\textwidth]{../figures/fig9_k9_validation.pdf}")
    a(
        r"\caption{\textbf{Nine-study frozen-protocol validation ($K=9$).} \textbf{(a)} Per-study paired matched-90\% rejection "
        r"gains on $S_{\mathrm{new}}$ (28 rotations, 5/5 positive; open circles: individual rotations). \textbf{(b)} Descriptive "
        r"two-order decomposition of the $+16.392$~pp contrast into model-family and score-function shifts. \textbf{(c)} Four "
        r"confirmatory v1.0 criteria plus pre-unblinding Amendment 1 (verdict: unconfirmed because C3 $= +2.017$~pp $> 2$~pp). "
        r"\textbf{(d)} Nine-study closed-set LODO Macro-F1 (open diamonds on Jean-Baptiste: 4-present-class Macro-F1).}"
    )
    a(r"\label{fig:fig9}\end{figure}")

    a(
        rf"\textbf{{Amendment 1 and two-order decomposition (Figure~\ref{{fig:fig9}}b).}} Pre-unblinding Amendment 1 (fold "
        rf"113/277; DigiCert RFC 3161 timestamp 2026-12-30 20:28:55 UTC+8; archive SHA-256 "
        + break_hex(ctx["a1_zip_sha"])
        + rf") measured \textbf{{{tex_escape(fmt_pp_raw(a1['difference_pp'], 3))}~pp}} (5/5 positive: "
        rf"{tex_escape(fmt_pp_raw(k9['ps_o1_sco']['SRP166333'], 3))} to {tex_escape(fmt_pp_raw(k9['ps_o1_sco']['SRP394711'], 3))}~pp), "
        rf"passing the 3.0~pp margin alone while the overall verdict remains \textbf{{unconfirmed}}. Descriptively decomposing "
        rf"the $+16.392$~pp contrast under both factor orderings (using ResidualMLP $-\max(\mathrm{{raw\_logits}})$ from "
        rf"Supplementary Table~\ref{{tab:s8}} for Order 2) yielded {tex_escape(fmt_pp_raw(k9['o1_mod'], 3))}~pp (model) plus "
        rf"{tex_escape(fmt_pp_raw(k9['o1_sco'], 3))}~pp (score) in Order 1 versus {tex_escape(fmt_pp_raw(k9['o2_sco'], 3))}~pp "
        rf"(score) plus {tex_escape(fmt_pp_raw(k9['o2_mod'], 3))}~pp (model) in Order 2. Under both orderings, switching model "
        rf"family drives the majority of the gain while max-logit adds a smaller positive increment in all five studies "
        rf"(interaction {tex_escape(fmt_pp_raw(k9['interact'], 3))}~pp)."
    )
    a("")
    a(
        rf"\textbf{{Sensitivity analyses, secondary scorers, and 9-study closed-set LODO (Supplementary Tables~\ref{{tab:s7}}--\ref{{tab:s9}}).}} "
        rf"None of the four pre-specified sensitivity analyses alter the unconfirmed verdict: laboratory-cluster weighting "
        rf"($K_{{\mathrm{{cluster}}}}=4$: {tex_escape(fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3))}~pp "
        rf"gain, {tex_escape(fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3))}~pp risk, "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3))}~pp Endo gap, "
        rf"{float(sens['laboratory_clusters']['locked_mad_pp']):.3f}~pp MAD); 10x-only restriction ($K=4$, excl.\ Shulse: "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3))}~pp gain, "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3))}~pp risk, "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3))}~pp Endo gap, "
        rf"{float(sens['ten_x_only']['locked_mad_pp']):.3f}~pp MAD $>5$~pp); Shulse sucrose stratification (LightGBM max-logit "
        rf"matched/deployed {fmt_pct(st_lk[('SRP169576', 'A_to_C', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP169576', 'A_to_C', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}\% on 1\% sucrose A--C "
        rf"[13,807 cells] and {fmt_pct(st_lk[('SRP169576', 'D_to_J', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}\% on no-sucrose D--J "
        rf"[8,940 cells] vs.\ ResidualMLP MSP {fmt_pct(st_lk[('SRP169576', 'A_to_C', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP169576', 'A_to_C', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}\% and "
        rf"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP169576', 'D_to_J', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}\%); and author COPILOT "
        rf"barcode subsets (SRP267870: {cop['SRP267870']['six_retained']:,}/{cop['SRP267870']['six_n']:,} six-class cells, "
        rf"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}\% vs.\ "
        rf"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP267870', 'COPILOT', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}\%; SRP394711: "
        rf"{cop['SRP394711']['six_retained']:,}/{cop['SRP394711']['six_n']:,} cells, "
        rf"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'lightgbm:max_logit', 'deployed')]['unknown_reject'], 2)}\% vs.\ "
        rf"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\%/"
        rf"{fmt_pct(st_lk[('SRP394711', 'COPILOT', 'mlp11:msp_b', 'deployed')]['unknown_reject'], 2)}\%). "
        rf"Across all 21 secondary scorers (Supplementary Table~\ref{{tab:s8}}), LightGBM energy matched max-logit "
        rf"({fmt_pct(se_new[('lightgbm:energy', 'matched')]['unknown_reject'], 2)}\%/{fmt_pct(se_new[('lightgbm:energy', 'deployed')]['unknown_reject'], 2)}\%), "
        rf"ResidualMLP Mahalanobis shrank from {fmt_pct(se_new[('mlp11:mahal_mlp', 'matched')]['unknown_reject'], 2)}\% matched "
        rf"to {fmt_pct(se_new[('mlp11:mahal_mlp', 'deployed')]['unknown_reject'], 2)}\% deployed (94.70\% coverage), ResidualMLP "
        rf"8+2 reached {fmt_pct(se_new[('mlp11:8+2', 'matched')]['unknown_reject'], 2)}\%/{fmt_pct(se_new[('mlp11:8+2', 'deployed')]['unknown_reject'], 2)}\%, "
        rf"LogReg max-logit reached {fmt_pct(se_new[('logreg:max_logit', 'matched')]['unknown_reject'], 2)}\%/{fmt_pct(se_new[('logreg:max_logit', 'deployed')]['unknown_reject'], 2)}\%, "
        rf"and non-root-cap vs.\ root-cap matched rejection was "
        rf"{fmt_pct(tg_new[('four_separable', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\% vs.\ "
        rf"{fmt_pct(tg_new[('Columella_LRC', 'lightgbm:max_logit', 'matched')]['unknown_reject'], 2)}\% for LightGBM max-logit "
        rf"({fmt_pct(tg_new[('four_separable', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\% vs.\ "
        rf"{fmt_pct(tg_new[('Columella_LRC', 'mlp11:msp_b', 'matched')]['unknown_reject'], 2)}\% for ResidualMLP MSP). "
        rf"In 9-study closed-set LODO (Figure~\ref{{fig:fig9}}d, Supplementary Table~\ref{{tab:s9}}), LightGBM led or tied "
        rf"ResidualMLP in 8/9 studies (6-class Macro-F1 0.763--0.938; 0.653 on 4-class SRP166333, 4-present-class F1 0.979)."
    )

    # Section 5
    a(r"\section{Discussion and Limitations}")
    a(
        rf"Across the four-study diagnostic cohort and the nine-study frozen-protocol evaluation, \textit{{A.\ thaliana}} root "
        rf"single-cell annotation exhibits a persistent divide between closed-set classification and open-set reliability. "
        rf"Expanding the training pool from three to eight studies raised closed-set LODO Macro-F1 on every $S_{{\mathrm{{old}}}}$ "
        rf"study (LightGBM rising from 0.764 mean at $K=4$ to 0.803--0.894 at $K=9$ and 0.884--0.938 on six-class "
        rf"$S_{{\mathrm{{new}}}}$ studies). Even so, the primary $K=9$ confirmatory hypothesis was \textbf{{unconfirmed}}: "
        rf"LightGBM $-\max(\mathrm{{raw\_logits}})$ achieved a large unseen-tissue rejection gain "
        rf"({tex_escape(fmt_pp_raw(dec['rejection_improvement_pp'], 3))}~pp across 5/5 studies), reduced selective risk "
        rf"({tex_escape(fmt_pp_raw(dec['risk_delta_pp'], 3))}~pp), and met the 5~pp deployment MAD limit "
        rf"({float(dec['locked_mad_pp']):.3f}~pp), but widened the two-sided Endodermis absolute coverage gap by "
        rf"{tex_escape(fmt_pp_raw(dec['gap_delta_pp'], 3))}~pp ($>2$~pp upper bound) through elevated Endodermis acceptance "
        rf"(22/23 rotations $>90\%$, mean 95.53\%). Together with false-rejection drift under 10\% UMI thinning ($+20.91$~pp) and "
        rf"deployment MAD breaches under 10x-only restriction (5.265~pp) and FACS retraining (7.86~pp), unnormalized raw logit "
        rf"cutoffs do not guarantee uniform class-level coverage across heterogeneous protocols."
    )
    a("")
    a(
        r"Five boundaries govern interpretation: "
        r"(1) \textbf{Taxonomic and organ scope:} findings apply specifically to \textit{A.\ thaliana} root droplet scRNA-seq "
        r"across six major tissues from existing public datasets and should not be extrapolated to other plant organs, nuclei "
        r"assays, or species without direct testing; "
        r"(2) \textbf{Permutation-control failure:} bi-marginal permutations yielded lower rejection than real unseen root tissues "
        r"for both LightGBM $-\max(\mathrm{raw\_logits})$ (41.3\% vs.\ 54.2\%) and ResidualMLP Mahalanobis (39.3\% vs.\ 45.4\%), "
        r"showing that unseen-tissue separation does not guarantee rejection of structure-disrupted count profiles preserving "
        r"marginal totals; "
        r"(3) \textbf{Label provenance and leaf depth confounding:} CellBlaster is 100.00\% identical to scPlantDB on shared cells, "
        r"cluster-free FACS projections diverge on 39.58\% of cells (chiefly Columella $\leftrightarrow$ LRC), and GSE167135 "
        r"confounds organ, study, reporter, and sequencing depth (58.27\% guard-cell rejection from Detected AGIs alone); "
        rf"(4) \textbf{{Hardware, single neural seed, and cross-host diagnostics:}} LightGBM and convex L-BFGS LogReg are "
        rf"deterministic given fixed training data; only ResidualMLP uses random initialization (single fixed seed 20261222 in "
        rf"$K=9$, where $K=4$ three-seed LODO Macro-F1 SD was {d['gpu_3seed_sd_pp']}~pp $<0.3$~pp), and the primary $K=9$ run "
        rf"executed on a single target hardware environment (AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU). Cross-host CPU vs.\ "
        rf"RTX 5060 diagnostics on the blind AB inner fold (202,079 train, 28,381 query cells) verified that L-BFGS LogReg "
        rf"optimized the same $C=1$ objective to $\mathrm{{gtol}}<10^{{-4}}$ ($9.61\times 10^{{-5}}$ vs.\ $9.82\times 10^{{-5}}$; "
        rf"99.32\% class agreement, max-logit Spearman 0.9998), with stopping-point differences shifting raw logits up to 7.28 "
        rf"(median uncalibrated MSP diff $1.32\times 10^{{-6}}$, P95 3.50~pp, max 25.95~pp), while secondary ResidualMLP "
        rf"Mahalanobis amplified cross-host floating-point differences via near-singular covariance inversion (precision max diff "
        rf"314.78, query distance Spearman 0.9416, median relative diff 11.28\%); and "
        r"(5) \textbf{Non-causal attributions:} converged \texttt{float64} path conservation ($2.17\times 10^{-15}$ P95) and "
        r"baseline ranking stability ($\rho=0.915 / 0.601$) quantify model sensitivity rather than wet-lab mechanism."
    )

    # Section 6: Declarations
    a(r"\section{Declarations}")
    a(
        r"\textbf{Data availability.} Underlying \textit{A.\ thaliana} scRNA-seq datasets are publicly available from NCBI SRA/GEO "
        r"($K=4$: SRP171040 / GSE123013, SRP173393 / GSE123818, SRP182008 / PRJNA517021, SRP235541 / GSE141730; leaf control: "
        r"SRP307169 / GSE167135; FACS bulk references: PRJNA323955 and GSE7631; $K=9$ expansion: SRP166333 / GSE121619, "
        r"SRP169576 / GSE122687, SRP267870 / GSE152766, SRP285817 / GSE158761, SRP394711 / GSE212230), with harmonized H5AD "
        r"matrices hosted by scPlantDB (\url{https://biobigdata.nju.edu.cn/scplantdb}) \cite{He2024}. Raw expression matrices, "
        r"fitted weights, and cell-level prediction/label tables are not redistributed (\texttt{DATA.md}, \texttt{LICENSE})."
    )
    a("")
    a(
        r"\textbf{Code availability and prior archive.} Analysis code, aggregate summary tables (\texttt{results/\allowbreak gate0..gate4/}, "
        r"\texttt{results/\allowbreak v2/}, \texttt{results/\allowbreak k9/}), the frozen $K=9$ protocol (\texttt{preregistration/}, protocol SHA-256 "
        + break_hex(ctx["prereg_md_sha"])
        + r"; bundle SHA-256 "
        + break_hex(ctx["prereg_zip_sha"])
        + r"), the RFC 3161-timestamped Amendment 1 package (\texttt{preregistration/\allowbreak amendment1/}, bundle SHA-256 "
        + break_hex(ctx["a1_zip_sha"])
        + r"), deterministic figure/report scripts (\texttt{scripts/\allowbreak make\_figures.py}, \texttt{scripts/\allowbreak build\_report.py}), and "
        r"verification suites (\texttt{scripts/\allowbreak check\_release.py}, \texttt{tests/}) are publicly available under the MIT License at "
        r"\url{https://github.com/Mu0531/RootCellAI} (release tag \texttt{v2.0.0}; prior \texttt{original-release} tag preserved). "
        r"The version 1 preprint (\textit{Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell "
        r"Annotation}) is available on Research Square (\url{https://doi.org/10.21203/rs.3.rs-12240588/v1}) and archived on "
        r"Zenodo (\url{https://doi.org/10.5281/zenodo.25632035}); the \texttt{v2.0.0} archive is submitted concurrently to Zenodo."
    )
    a("")
    a(r"\textbf{Funding.} This research received no external funding.")
    a("")
    a(r"\textbf{Competing interests.} The author declares no competing interests.")

    # References
    a(r"\clearpage")
    a(r"\phantomsection\addcontentsline{toc}{section}{References}")
    a(r"\begin{thebibliography}{99}\small\setlength{\itemsep}{1.8pt}")
    for key, ref_txt in REFERENCES:
        a(rf"\bibitem{{{key}}} {tex_escape(ref_txt)}")
    a(r"\end{thebibliography}")

    # Appendix A
    a(r"\clearpage")
    a(r"\appendix")
    a(r"\renewcommand{\thetable}{S\arabic{table}}\setcounter{table}{0}")
    a(r"\renewcommand{\thefigure}{S\arabic{figure}}\setcounter{figure}{0}")
    a(r"\section{Supplementary Figures and Tables}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.88\textwidth]{../figures/figS1_lgbm_confusion.pdf}")
    a(r"\caption{\textbf{LightGBM four-study LODO row-normalized confusion matrices (\%).} Companion to Figure~\ref{fig:fig3}a.}\label{fig:figs1}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.60\textwidth]{../figures/figS2_suberin_subgroup.pdf}")
    a(r"\caption{\textbf{Descriptive 6-locus suberin-panel Endodermis counts ($\geq 2$ of 6 loci detected).} Only 1/4 studies reached the 50-cell floor; reported descriptively without causal protoplasting inference.}\label{fig:figs2}\end{figure}")

    # Table S1
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.6pt}")
    a(r"\caption{Four-study closed-set Random vs.\ LODO classification metrics (AP columns report Endodermis Average Precision).}\label{tab:s1}")
    a(r"\begin{tabular}{@{}llrrrrrrrrr@{}}\toprule")
    a(r"Scope & Model & Rand F1 & LODO F1 & Drop & Rand BA & LODO BA & Rand MCC & LODO MCC & Rand Endo AP & LODO Endo AP \\\midrule")
    short_m = {
        "centroid": "Centroid",
        "logreg": "LogReg",
        "lgbm": "LightGBM",
        "mlp_20261222": "1-seed MLP (22)",
        "mlp_20261223": "1-seed MLP (23)",
        "mlp_20261224": "1-seed MLP (24)",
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
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}")
    a(r"\caption{Four-study equal-weight calibration and 90\%-target threshold transfer across uncalibrated, in-domain, and held-out-study scaling.}\label{tab:s2}")
    a(r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}\toprule")
    a(r"Model & State & $T$ & $\tau$ & NLL & Brier & ECE & AURC & $c$ & $|c-.9|$ & Risk & $C_{\mathrm{endo}}$ & Gap & $R_{\mathrm{endo}}$ \\\midrule")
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
                f"{fmt_pct(r['matched_unknown_reject'], 2)} & {tex_escape(fmt_pp_raw(r['matched_rejection_gain_pp'], 2))} & "
                f"{fmt_pct(r['deployed_coverage'], 2)} & {fmt_pct(r['deployed_unknown_reject'], 2)} & "
                f"{tex_escape(fmt_pp_raw(r['deployed_rejection_gain_pp'], 2))} \\\\"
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
    ig_lvl_tex = {
        "path": r"50-real: $\alpha = t^4$ GL-256 (per-path)",
        "per_cell_mean": r"50-real: $\alpha = t^4$ GL-256 (per-cell mean)",
    }
    for mod in ("mlp11", "mlp16"):
        for r in ctx["v2_ig_zero"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"{mod_name_ig[mod]} & {ig_rule_tex.get(r['method'], tex_escape(r['method']))} & {int(r['n']):,} & "
                    f"{float(r['protocol_median']):.2e} & {float(r['protocol_p95']):.2e} & "
                    f"{float(r['unfloored_p95']):.2e} & {int(r['above_5pct']):,} \\\\"
                )
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"{mod_name_ig[mod]} & {ig_lvl_tex.get(r['level'], tex_escape(r['level']))} & {int(r['n']):,} & "
                    f"{float(r['protocol_median']):.2e} & {float(r['protocol_p95']):.2e} & "
                    f"{float(r['unfloored_p95']):.2e} & {int(r['above_5pct']):,} \\\\"
                )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S6
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.6pt}")
    a(r"\caption{Reconciled positive Top-50 Endodermis 6-AGI marker hypergeometric enrichment across 12 BH-FDR tests (updating 6/12 to 7/12 at $q\leq 0.05$).}\label{tab:s6}")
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

    # Table S7: K=9 per-study & sensitivities
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Nine-study ($K=9$) per-study primary contrasts on $S_{\mathrm{new}}$, Amendment 1, and sensitivity analyses (all $\Delta$ in pp).}\label{tab:s7}")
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
        rf"\textbf{{Primary $S_{{\mathrm{{new}}}}$ mean (5 studies, 28 rot.)}} & "
        rf"\textbf{{{tex_escape(fmt_pp_raw(dec['rejection_improvement_pp'], 3))}}} & "
        rf"\textbf{{{tex_escape(fmt_pp_raw(a1['difference_pp'], 3))}}} & "
        rf"\textbf{{{tex_escape(fmt_pp_raw(dec['risk_delta_pp'], 3))}}} & "
        rf"\textbf{{{tex_escape(fmt_pp_raw(dec['gap_delta_pp'], 3))}}} & "
        rf"\textbf{{{float(dec['locked_mad_pp']):.3f}}} \\"
    )
    a(
        rf"Sensitivity 1: Lab clusters ($K_{{\mathrm{{cluster}}}}=4$) & "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['rejection_improvement_pp'], 3))} & --- & "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['risk_delta_pp'], 3))} & "
        rf"{tex_escape(fmt_pp_raw(sens['laboratory_clusters']['gap_delta_pp'], 3))} & "
        rf"{float(sens['laboratory_clusters']['locked_mad_pp']):.3f} \\"
    )
    a(
        rf"Sensitivity 2: 10x-only ($K=4$, excl.\ Shulse) & "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['rejection_improvement_pp'], 3))} & --- & "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['risk_delta_pp'], 3))} & "
        rf"{tex_escape(fmt_pp_raw(sens['ten_x_only']['gap_delta_pp'], 3))} & "
        rf"{float(sens['ten_x_only']['locked_mad_pp']):.3f} ($>5$) \\"
    )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S8: K=9 all 21 secondary scorers on S_new
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Nine-study ($K=9$) study-equal OOD metrics across all 21 model $\times$ scorer combinations on $S_{\mathrm{new}}$.}\label{tab:s8}")
    a(r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule")
    a(r"Model \& Scorer & AUROC & MatchRej\% & MatchRisk\% & EndoGap\% & DepCov\% & DepMAD & DepRej\% \\\midrule")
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
        m_part, s_part = meth.split(":", 1)
        disp = f"{k9_mod_tex.get(m_part, tex_escape(m_part))} -- {k9_sco_tex.get(s_part, tex_escape(s_part))}"
        a(
            f"{disp} & {float(rm['auroc']):.3f} & {fmt_pct(rm['unknown_reject'], 2)} & "
            f"{fmt_pct(rm['risk'], 2)} & {fmt_pct(rm['gap'], 2)} & {fmt_pct(rd['coverage'], 2)} & "
            f"{100.0 * float(rd['abs_miss']):.2f} & {fmt_pct(rd['unknown_reject'], 2)} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S9: Nine-study closed-set LODO Macro-F1
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.4pt}")
    a(r"\caption{Nine-study closed-set LODO Macro-F1 (8 training studies per fold across $S_{\mathrm{old}}$ and $S_{\mathrm{new}}$).}\label{tab:s9}")
    a(r"\begin{tabular}{@{}lrrrrl@{}}\toprule")
    a(r"Study (Cohort) & Cells $n$ & ResidualMLP & LightGBM & LogReg & Note \\\midrule")
    for s in ALL_K9:
        coh = r"$S_{\mathrm{old}}$" if s in STUDIES else r"$S_{\mathrm{new}}$"
        rm = cl_all[(s, "mlp11")]
        rl = cl_all[(s, "lightgbm")]
        rg = cl_all[(s, "logreg")]
        note = (
            f"4 present classes: {float(rm['macro_F1_present']):.3f} / {float(rl['macro_F1_present']):.3f} / {float(rg['macro_F1_present']):.3f}"
            if s == "SRP166333"
            else "6 classes"
        )
        a(
            f"{tex_escape(STUDY_SHORT[s])} ({coh}) & {int(rm['n']):,} & {float(rm['macro_F1']):.3f} & "
            f"{float(rl['macro_F1']):.3f} & {float(rg['macro_F1']):.3f} & {note} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Appendix B: Version Changes from v1 (P2.5) — flush Appendix A floats first!
    a(r"\clearpage")
    a(r"\section{Version Changes from v1}")
    a(
        r"Relative to the initial published version 1 preprint (\textit{Cross-Study Calibration and Cell-Type-Specific "
        r"Reliability of Plant Single-Cell Annotation}; Research Square DOI \texttt{10.21203/rs.3.rs-12240588/v1}; Zenodo DOI "
        r"\texttt{10.5281/zenodo.25632035}; GitHub tag \texttt{original-release}), this \texttt{v2.0.0} revision retains the "
        r"four-study closed-set generalization and calibration baselines while adding: (1) the 24-rotation leave-one-tissue "
        r"$\times$ leave-one-study unseen-tissue rejection benchmark, positive controls, and GSE167135 leaf depth-confounding "
        r"audit; (2) known-root binomial UMI thinning across 52,384 cells; (3) multi-source label concordance auditing and "
        r"200-model full retraining on independent FACS bulk projections; (4) the complete nine-study frozen-protocol evaluation "
        r"($K=9$, 261,139 cells across 30,766 shared loci) with pre-unblinding RFC 3161 timestamped Amendment 1; and (5) three "
        r"methodological corrections to v1---decomposing HVG hits in the 3,873-gene ablation with HVG-matched random controls and "
        r"3-seed MLP runs, restricting sparse suberin-panel counts (3 / 0 / 84 / 3) to descriptive reporting without protoplasting "
        r"claims, and resolving MLP Integrated Gradients non-convergence via $\alpha=t^4$ 256-point Gauss--Legendre \texttt{float64} "
        r"quadrature across 487,900 real-reference paths (updating marker enrichment from 6/12 to 7/12)."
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

    # Allow ONLY the verified DigiCert RFC 3161 timestamp (20:28:55 / 12:28:55)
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

    # Guard against fixed P0/P2/P3 errors ever sneaking back in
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
    ):
        require(bad_tok.lower() not in content.lower(), f"Forbidden/obsolete phrase '{bad_tok}' found in {label}")

    # In LaTeX, guard against math-mode comma thousands separators and \texttt{SRX10136412--14}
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
    """Normalize any variable trailer /ID [<hex> <hex>] while preserving exact byte length & xref offsets."""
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
