"""Single-source-of-truth v2 technical report builder for RootCellAI.

Programmatically loads verified aggregate CSV tables under results/gate0..gate4/
and results/v2/, verifies all 30 figure deliverables under figures/ and the
formal K=9 preregistration artifacts under preregistration/, emits synchronized
report/RootCellAI_Report.md and report/RootCellAI_Report.tex, and compiles a
byte-deterministic report/RootCellAI_Report.pdf via Tectonic.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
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
STUDY_AUTHORS = {
    "SRP171040": "Ryu et al. (2019)",
    "SRP173393": "Denyer et al. (2019)",
    "SRP182008": "Zhang et al. (2019)",
    "SRP235541": "Wendrich et al. (2020)",
}
CLASSES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")

MODEL_DISPLAY = {
    "centroid": "Centroid",
    "logreg": "LogReg",
    "lgbm": "LightGBM",
    "mlp_20261222": "MLP P0 (seed 20261222)",
    "mlp_20261223": "MLP (seed 20261223)",
    "mlp_20261224": "MLP (seed 20261224)",
    "mlp_ens": "MLP ensemble",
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
    "figS1_lgbm_confusion",
    "figS2_suberin_subgroup",
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(rel_path: str, expected_total: int | None = None) -> list[dict[str, str]]:
    path = ROOT / rel_path
    require(path.exists(), f"Missing CSV: {rel_path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if expected_total is not None:
        require(len(rows) == expected_total, f"{rel_path}: expected {expected_total} rows, got {len(rows)}")
    return rows


def find_one(rows: list[dict[str, str]], label: str, **criteria: str) -> dict[str, str]:
    matched = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    require(len(matched) == 1, f"Expected 1 row for {label}, got {len(matched)}")
    return matched[0]


def tex_escape(text: str) -> str:
    out = text
    replacements = [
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
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)
    out = (
        out.replace("−", "-")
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


def fmt(val: str | float, digits: int = 3, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    num = float(val)
    spec = f"{'+' if signed else ''}.{digits}f"
    return format(num, spec)


def fmt_pct(val: str | float, digits: int = 2, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    num = 100.0 * float(val)
    spec = f"{'+' if signed else ''}.{digits}f"
    return format(num, spec)


def fmt_pp_raw(val: str | float, digits: int = 2, signed: bool = True) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    num = float(val)
    spec = f"{'+' if signed else ''}.{digits}f"
    return format(num, spec)


def fmt_pp(val: str | float, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    pp = 100.0 * float(val)
    dec = 1 if abs(pp) >= 1.0 else 2
    spec = f"{'+' if signed else ''}.{dec}f"
    return format(pp, spec)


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
        "ICLR2026PlantFM",
        "On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental Shift (2026). International Conference on Learning Representations (ICLR 2026). URL: https://iclr.cc/virtual/2026/10017745.",
    ),
    (
        "Lu2026",
        "Lu, C., Immadi, M. S., Chan, Y. O., Dhakal, S., Xu, D., Libault, M., & Joshi, T. (2026). scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research, 88, 719--730. DOI: 10.1016/j.jare.2026.01.035.",
    ),
    (
        "Eekhout2026",
        "Eekhout, T., et al. (2026). Benchmarking sample preparation methods for plant single-cell transcriptomics. Plant Physiology, kiag113. DOI: 10.1093/plphys/kiag113.",
    ),
    (
        "Corbetta2024",
        "Corbetta, D., et al. (2024). Conformal prediction for cell-type annotation and out-of-distribution detection in single-cell transcriptomics (scConform). Bioinformatics, 40(Supplement_2), i158--i166.",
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
        "Lopez-Anido, C. B., Vaten, A., Smoot, N. K., Sharma, N., Guo, V., Gong, Y., et al. (2021). Single-cell resolution of lineage trajectories in the Arabidopsis stomatal lineage and developing leaf. Developmental Cell, 56(7), 1043--1055.e4. DOI: 10.1016/j.devcel.2021.03.014 (GSE167135 / SRP307271).",
    ),
    (
        "Li2016",
        "Li, S., Yamada, M., Han, X., Ohler, U., & Benfey, P. N. (2016). High-resolution expression map of the Arabidopsis root reveals alternative splicing and lincRNA regulation. Developmental Cell, 39(4), 508--522. DOI: 10.1016/j.devcel.2016.10.012 (PRJNA323955 / GSE89340).",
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


def load_context() -> dict[str, object]:
    for stem in FIG_STEMS:
        for ext in ("svg", "png", "pdf"):
            fpath = FIG_DIR / f"{stem}.{ext}"
            require(fpath.exists() and fpath.stat().st_size > 0, f"Missing figure file: {fpath}")

    prereg_md = PREREG_DIR / "PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md"
    prereg_zip = PREREG_DIR / "RootCellAI_v2_PREREG_v1.0_EN.zip"
    require(prereg_md.exists() and prereg_zip.exists(), "Missing formal preregistration files in preregistration/")

    return {
        "prereg_md_sha": sha256_file(prereg_md),
        "prereg_zip_sha": sha256_file(prereg_zip),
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
        "g4_prov": read_csv("results/gate4/provenance.csv", 4),
        "g4_conf": read_csv("results/gate4/confidence.csv", 16),
        "g4_ig_old": read_csv("results/gate4/ig_residuals.csv", 25),
        "g4_sum": read_csv("results/gate4/summary.csv", 9397),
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

    # CPU 6-class acceptance mean
    cpu_f1s = [float(r["mlp11"]) for r in ctx["v2_acc"]]
    require(len(cpu_f1s) == 4 and abs(statistics.mean(cpu_f1s) - 0.76277) < 1e-4, "Unexpected CPU MLP-11 F1 mean")

    # Centroid Endodermis LODO F1
    centroid_endo_f1 = statistics.mean(
        float(r["f1"])
        for r in ctx["g2_class"]
        if r["model"] == "centroid" and r["design"] == "LODO" and r["study"] in STUDIES and r["label"] == "Endodermis"
    )

    # Table 1: Cohort summary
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

    # Table 2: Retained v1.2.1 RQ1 & RQ2 summary (protocol-v1.2.1 GPU weights)
    t2_rows = []
    for m_key in ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens"):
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

    # Table 3: RQ3 Primary Go/No-Go and Dual-Convention Scorers (24 leave-tissue x leave-study rotations)
    crit_map = {(r["model"], r["budget"]): r for r in ctx["v2_crit"]}
    dual_map = {(r["model"], r["score"]): r for r in ctx["v2_dual"]}
    axis_mean = {(r["model"], r["score"]): r for r in ctx["v2_axis"] if r["axis"] == "study_mean" and r["value"] == "all"}
    sens_sc = {(r["model"], r["score"]): r for r in ctx["v2_lbl_sens"] if r["weights"] == "fixed" and r["source"] == "scPlantDB"}

    t3_specs = [
        ("mlp11", "msp_b", "MLP-11 MSP-B (baseline)", "Reference", "—"),
        ("mlp11", "mlp_l2_gate5", "MLP-11 L2-kNN + MSP (5+5)", "Primary gate", "No-Go"),
        ("mlp11", "mlp_l2_gate8", "MLP-11 L2-kNN + MSP (8+2)", "Primary gate", "No-Go"),
        ("mlp16", "msp_b", "MLP-16 MSP-B (arch. ctrl)", "Dev. baseline", "—"),
        ("mlp16", "mlp_l2_gate5", "MLP-16 L2-kNN + MSP (5+5)", "Dev. control", "No-Go"),
        ("mlp16", "mlp_l2_gate8", "MLP-16 L2-kNN + MSP (8+2)", "Dev. control", "No-Go"),
        ("mlp11", "mahal_mlp", "MLP-11 Mahalanobis (128D)", "Secondary*", "Not promoted*"),
        ("mlp11", "p90_equal", "MLP-11 conformal 1-max p", "Secondary", "—"),
        ("logreg", "msp_b", "LogReg MSP-B", "Aux. baseline", "—"),
        ("logreg", "pca_raw_gate5", "LogReg PCA50 + MSP (5+5)", "Aux. gate", "No-Go"),
        ("lightgbm", "msp_b", "LightGBM MSP-B", "Aux. baseline", "—"),
        ("lightgbm", "pca_raw_gate5", "LightGBM PCA50 + MSP (5+5)", "Aux. gate", "No-Go"),
        ("lightgbm", "max_logit", "LightGBM -max(raw_logits)", "Exploratory**", "Prereg. K=9**"),
        ("lightgbm", "energy", "LightGBM -logsumexp", "Exploratory", "—"),
        ("lightgbm", "entropy", "LightGBM Shannon entropy", "Exploratory", "—"),
    ]
    t3_rows = []
    for mod, sc, disp, role, verdict in t3_specs:
        dr = dual_map[(mod, sc)]
        ar = axis_mean[(mod, sc)]
        # Gain vs same-model MSP-B (or vs MLP-11 MSP-B for cross-model rows)
        base_m = float(dual_map[(mod, "msp_b")]["root_matched"])
        gain_same = 100.0 * (float(dr["root_matched"]) - base_m)
        gain_vs_mlp11 = 100.0 * (float(dr["root_matched"]) - float(dual_map[("mlp11", "msp_b")]["root_matched"]))
        mad_pp = 100.0 * float(ar["deploy_deviation"])
        t3_rows.append(
            {
                "scorer": disp,
                "role": role,
                "auroc": fmt(ar["auroc"], 3),
                "m_rej": fmt_pct(dr["root_matched"], 2),
                "gain_same": fmt_pp_raw(gain_same, 2, signed=True),
                "gain_mlp11": fmt_pp_raw(gain_vs_mlp11, 2, signed=True),
                "d_cov": fmt_pct(dr["deployed_coverage"], 2),
                "d_mad": f"{mad_pp:.2f}",
                "d_rej": fmt_pct(dr["root_deployed"], 2),
                "verdict": verdict,
            }
        )

    # Table 4: Positive controls (permutations + GSE167135 leaf) & UMI binomial thinning summary
    t4_scorers = [
        ("mlp11", "msp_b", "MLP-11 MSP-B"),
        ("mlp11", "mlp_l2_gate8", "MLP-11 L2 8+2"),
        ("mlp11", "mahal_mlp", "MLP-11 Mahalanobis"),
        ("logreg", "msp_b", "LogReg MSP-B"),
        ("lightgbm", "msp_b", "LightGBM MSP-B"),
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

    # Table 5: Known-root UMI binomial thinning summary (MLP-11 MSP-B vs LightGBM -max(raw_logits))
    thin_map = {(r["model"], r["score"], r["scope"], r["level"]): r for r in ctx["v2_thin"]}
    p442_map = {(r["model"], r["score"], r["scope"]): r for r in ctx["v2_p442"]}
    qc_map = {r["level"]: r for r in ctx["v2_thin_qc"]}
    t5_rows = []
    for lv_key, lv_lbl in (
        ("p100", "100% UMI (unthinned)"),
        ("p050", "50% binomial UMI"),
        ("p025", "25% binomial UMI"),
        ("p010", "10% binomial UMI"),
        ("ATML1p", "ATML1p depth (2,581 med. UMI)"),
        ("TMMp", "TMMp depth (450 med. UMI)"),
        ("p442", "Pooled TMMp med. (442 UMI)"),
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
        t5_rows.append(
            {
                "level": lv_lbl,
                "qc_fail": qc_fail,
                "mlp_all": f"{fmt_pct(m_all['rejection'], 2)}% ({fmt_pp_raw(m_all['drift_pp'], 2)})",
                "mlp_ret": f"{fmt_pct(m_ret['rejection'], 2)}% ({fmt_pp_raw(m_ret['drift_pp'], 2)})",
                "lgb_all": f"{fmt_pct(l_all['rejection'], 2)}% ({fmt_pp_raw(l_all['drift_pp'], 2)})",
                "lgb_ret": f"{fmt_pct(l_ret['rejection'], 2)}% ({fmt_pp_raw(l_ret['drift_pp'], 2)})",
            }
        )

    # Table 6: Multi-source label agreement & 200-model FACS retraining sensitivity
    agr_all = {(r["right"], r["scope"]): r for r in ctx["v2_lbl_agr"] if r["study"] == "all" and r["left"] == "scPlantDB"}
    cls_sum = {(r["weights"], r["source"], r["model"]): r for r in ctx["v2_lbl_cls"] if r["subset"] == "all"}
    sens_map = {(r["weights"], r["source"], r["model"], r["score"]): r for r in ctx["v2_lbl_sens"]}

    # Table 7: Gene ablation decomposition (B/C/D single-category + A1 HVG-matched controls + 3-seed MLP)
    bcd_f1 = {(r["model"], r["panel"]): r for r in ctx["v2_bcd"] if r["metric"] == "macro_f1"}
    a1_hvg = {r["model"]: r for r in ctx["v2_a1"] if r["family"] == "expression_hvg" and r["metric"] == "macro_f1"}
    mlp_3s_d = find_one(ctx["v2_3seed"], "mlp 3s delta", metric="macro_f1", field="delta_pp")

    t7_rows = []
    for mk, mlbl in (("logreg", "LogReg"), ("mlp", "MLP-11 (seed 20261222)"), ("lightgbm", "LightGBM")):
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

    return {
        "t1_rows": t1_rows,
        "t2_rows": t2_rows,
        "t3_rows": t3_rows,
        "t4_rows": t4_rows,
        "t5_rows": t5_rows,
        "t7_rows": t7_rows,
        "agr_all": agr_all,
        "cls_sum": cls_sum,
        "sens_map": sens_map,
        "crit_map": crit_map,
        "dual_map": dual_map,
        "mlp_3s_delta": fmt_pp_raw(mlp_3s_d["study_mean"], 2),
        "centroid_endo_f1": f"{centroid_endo_f1:.2f}",
        "g2_s": g2_s,
    }


def render_markdown(ctx: dict[str, object], d: dict[str, object]) -> str:
    lines: list[str] = []
    a = lines.append

    a("# Cross-Study Calibration, Unseen-Tissue Rejection Failure, and Multi-Source Label Sensitivity in Plant Single-Cell Annotation")
    a("")
    a("**RootCellAI Benchmark Technical Report (v2.0) · Mu Liang**")
    a("")
    a("## Abstract")
    a("")
    a(
        "Automated cell-type annotation in plant single-cell RNA sequencing (scRNA-seq) is routinely benchmarked on within-study "
        "random splits, leaving cross-laboratory generalization, confidence-threshold transfer, unseen-tissue rejection, and "
        "silver-standard label dependence insufficiently audited. Across four independent *Arabidopsis thaliana* root droplet "
        "scRNA-seq studies harmonized in scPlantDB (`SRP171040`, `SRP173393`, `SRP182008`, `SRP235541`; `K = 4`, `52,384` six-tissue "
        "closed-set cells on `32,241` TAIR10/Araport11 AGI loci plus `7,940` outside-closed-set cells), we report a unified "
        "four-question diagnostic benchmark (`RQ1`–`RQ4`) and preregister a prospective nine-study expansion (`K = 9`, `261,139` "
        "six-class cells). "
        "First (**RQ1**, `v1.2.1` deterministic GPU weights), 5-fold pooled random-split Macro-F1 overstated leave-one-study-out "
        "(LODO) Macro-F1 across all 20 study-by-model comparisons (`0.833`–`0.955` random vs. `0.728`–`0.764` LODO; drops of `+0.105` "
        "to `+0.191`), driven by bidirectional `Columella` ↔ `LRC` confusion whose dominant direction reversed across studies while "
        f"nearest-centroid classification led unseen-study `Endodermis` F1 (`{d['centroid_endo_f1']}`). "
        "Second (**RQ2**, `v1.2.1` GPU weights), selecting 90%-target maximum softmax probability (MSP) cutoffs on held-out training "
        "studies—rather than temperature scaling itself—stabilized outer target-coverage error `|c − 0.90|` (`A / B / U` in percentage "
        "points: `LogReg` `4.6 / 3.1 / 1.9`, `LightGBM` `15.6 / 3.4 / 3.5`, `MLP P0` `7.7 / 2.4 / 2.2`, `MLP ensemble` `9.4 / 2.8 / 2.4`), "
        "whereas inner-LODO temperature scaling (`B`) reduced `MLP P0` negative log-likelihood (`1.66` → `0.79` → `0.63`) and 15-bin "
        "expected calibration error (`0.166` → `0.130` → `0.075`) without removing study-specific `Endodermis` coverage gaps (`−8.8` to `+6.5` pp). "
        "Third (**RQ3**, `v2` CPU-retrained exact 11-tensor `ResidualMLP` across 24 leave-one-tissue × leave-one-study rotations, "
        "with a 16-tensor two-layer residual block reported alongside as an architectural-deviation sensitivity control), `MLP-11 MSP-B` "
        "rejected only **30.66%** of held-out unseen root tissue cells at matched 90% known-tissue acceptance (**26.09%** under locked "
        "inner-LODO deployment at **91.46%** known acceptance), misaccepting **69.34%** of unseen-tissue cells. Pre-specified "
        "L2-kNN + MSP dual gates (`5+5` and `8+2`) improved matched rejection by only **+1.07 pp** and **+2.84 pp** (`< 10.0 pp` "
        "threshold; **No-Go**; `16-tensor`: `+0.46` / `+1.58` pp). Reporting matched-90% and locked-deployment conventions side by "
        "side across all scorers exposed severe deployment threshold shrinkage on secondary `MLP-11 Mahalanobis` (`45.42%` matched to "
        "`34.63%` deployed, with `+2.32 pp` wider `Endodermis` gap), library-depth confounding in external `GSE167135` leaf controls "
        "(where detected AGI count alone rejected **58.27%** of guard cells under deployment across `ATML1p` vs. `TMMp` libraries), and "
        "**+20.91 pp** (`+7.22 pp` QC-retained) false-rejection drift on `LightGBM -max(raw_logits)` under 10% binomial UMI thinning "
        "(though thinned root rejection at `450` / `442` UMI remained **19.47%** / **19.63%** vs. **92.31%** on same-depth `TMMp` leaf mesophyll). "
        "Fourth (**RQ4**), multi-source auditing confirmed `100.00%` concordance (`κ = 1.000`) between `CellBlaster` and `scPlantDB` "
        "(shared annotation origin), `87.75%` (`κ = 0.845`) with `Shahan` on three reused libraries, and `60.42%` (`κ = 0.524`) against "
        "independent FACS-sorted references (`PRJNA323955` + `GSE7631`); across 200 FACS-retrained models, `MLP-11` dual gates remained "
        "No-Go (`+1.94` / `+3.75` pp) while `LightGBM -max(raw_logits)` achieved `+13.59 pp` matched gain but breached deployment "
        "coverage stability (`7.86 pp > 5.0 pp` MAD). Finally, we correct three historical `v1.2.1` interpretations—decomposing "
        "`B ∪ C ∪ D` HVG hits (`B = 0` in 33/33 splits, `C = 0–27`, `D = 460–597`) with HVG-matched random controls (`A1`) and 3-seed "
        f"`MLP` (`{d['mlp_3s_delta']} pp`), replacing causal suberin-protoplasting claims with descriptive counts, and resolving `MLP-11` "
        "Integrated Gradients non-convergence via `α = t^4` 256-point Gauss–Legendre quadrature (`P95: 0.6722 → 2.17 × 10⁻¹⁵` across "
        "`4,879` cells and `487,900` real-reference paths across `MLP-11`/`MLP-16`, updating primary marker enrichment from `6/12` to `7/12`)—"
        "and commit a locked public preregistration (`PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`) for prospective `K = 9` evaluation "
        "with zero prior outer-fold fits on the five expansion studies."
    )
    a("")
    a("## 1. Introduction and Related Work")
    a("")
    a(
        "Deploying single-cell transcriptomic classifiers across independent plant biology laboratories exposes models to simultaneous "
        "shifts in protoplast dissociation protocols, developmental zone sampling, reporter backgrounds, sequencing depth, and "
        "reference annotation granularity [Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026]. "
        "While supervised deep learning, gradient-boosted trees, and large pre-trained foundation models achieve high accuracy under "
        "within-study cross-validation [Abdelaal et al., 2019; Lu et al., 2026], recent cross-domain benchmarks of plant scRNA-seq "
        "foundation models at ICLR 2026 demonstrate pronounced sensitivity to experimental domain shift when evaluated across "
        "unseen studies and protocols [On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental "
        "Shift, 2026]. Reliable cross-study deployment requires three properties beyond closed-set top-1 accuracy (**RQ1**): "
        "(i) transferable confidence calibration and selective-acceptance cutoffs (**RQ2**) [Guo et al., 2017; Yu et al., 2022; "
        "Jones et al., 2021; Rabanser & Papernot, 2025]; (ii) rejection of genuinely unmodeled tissues or out-of-distribution (OOD) "
        "cell states when both the tissue and the laboratory are unseen (**RQ3**) [Khatri & Bonn, 2022; Corbetta et al., 2024; "
        "Lopez-De-Castro et al., 2025]; and (iii) robustness to silver-standard reference label provenance and technical confounders (**RQ4**)."
    )
    a("")
    a(
        "This v2 technical report consolidates and extends the RootCellAI *A. thaliana* root benchmark (`K = 4` diagnostic studies, "
        "`52,384` closed-set cells) across four bounded research questions while issuing three methodological corrections to our initial "
        "`v1.2.1` report and preregistering a prospective `K = 9` expansion:"
    )
    a("")
    a(
        "- **RQ1–RQ2 (Retained closed-set generalization and threshold-transfer baseline; `v1.2.1` GPU weights):** Quantifying the "
        "paired 5-fold random vs. outer-LODO Macro-F1 drop across five model configurations and separating held-out-study threshold "
        "selection (`U` vs. `A`) from multi-domain temperature scaling (`B` vs. `U`) at 90% target coverage."
    )
    a(
        "- **RQ3 (New cross-study unseen-tissue rejection benchmark; `v2` CPU-retrained 11-tensor `ResidualMLP`):** Testing whether "
        "calibrated `MSP-B`, pre-specified L2-kNN + MSP dual gates (`5+5`, `8+2`), 2×2 embedding × normalization variants, Mahalanobis "
        "distance, class-conditional conformal prediction sets, or tree/linear scorers can reject held-out root tissues across 24 "
        "leave-one-tissue × leave-one-study rotations—reported strictly under **both** matched-90% known-acceptance and locked "
        "inner-LODO deployment conventions, alongside synthetic count permutations, external `GSE167135` leaf controls [Lopez-Anido "
        "et al., 2021], and known-root binomial UMI thinning."
    )
    a(
        "- **RQ4 (Multi-source label audit and 200-model FACS retraining sensitivity):** Auditing cell-by-cell concordance of "
        "`scPlantDB` against `CellBlaster`, `Shahan et al. (2022)`, and cluster-free FACS-sorted bulk references (`Li et al., 2016` "
        "[`PRJNA323955`] + `Gifford et al., 2008` [`GSE7631`]), followed by full 200-model retraining under independent FACS labels."
    )
    a(
        "- **Historical `v1.2.1` corrections and `K = 9` public preregistration (`v1.0`):** (1) Decomposing the `3,873`-locus "
        "`B ∪ C ∪ D` deletion (`B = 0` HVGs in all 33 splits; `D = 460–597` HVGs) with training-HVG-matched random controls (`A1`) "
        "and 3-seed `MLP` verification; (2) removing unsupported causal claims linking sparse suberin-panel counts (`3 / 0 / 84 / 3`) "
        "to protoplasting resistance; (3) resolving `MLP` Integrated Gradients completeness residuals (`67.22% → 2.17 × 10⁻¹⁵` P95) via "
        "`α = t^4` 256-point Gauss–Legendre quadrature across `487,900` real-reference paths and updating marker enrichment (`6/12 → 7/12`); "
        "and (4) publishing a cryptographically locked preregistration (`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`) for "
        "prospective evaluation across five untouched expansion studies (`S_new`, `208,755` six-class cells; `K = 9` total `261,139` cells)."
    )
    a("")
    a("## 2. Diagnostic Cohort (`K = 4`), Provenance, and Split Design")
    a("")
    a(
        "Five candidate *A. thaliana* root droplet scRNA-seq studies in scPlantDB [He et al., 2024] were screened (`DATA.md`). "
        "`SRP330542` [Graeff et al., 2021] contained only brassinosteroid-perturbed libraries (0 untreated wild-type controls) and was "
        "excluded prior to modeling. Across the four eligible studies (`SRP171040` [Ryu et al., 2019], `SRP173393` [Denyer et al., 2019], "
        "`SRP182008` [Zhang et al., 2019], `SRP235541` [Wendrich et al., 2020]; 9 Col-0 wild-type or developmental GFP/YFP reporter "
        "libraries across 19 runs), `88,520` H5AD records were deduplicated by composite cell key (`13,116` consistent duplicates "
        "collapsed to highest UMI; `316` label-conflicting rows removed) and filtered to remove `14,764` mutant records (`rhd6`, `gl2`, "
        "`shr-3`). All `60,324` retained cells satisfied conservative QC (`≥ 200` detected genes, `> 0` UMI) on the shared `32,241`-gene "
        "TAIR10/Araport11 AGI universe (Figure 1a, Table 1)."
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
    a(
        "| **Total** | **K = 4 diagnostic** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | "
        "**33 closed + 24 OOD** | **1/4 ≥ 50 (descriptive)** |"
    )
    a("")
    a(
        "Ontology harmonization (`configs/cell_ontology_map.csv`) partitioned the `60,324` QC-passing cells into **52,384 closed-set "
        "cells** across six universally supported root tissues (`Columella`, `Cortex`, `Endodermis` [`4,879` cells], `Epidermis`, `LRC`, "
        "`Stele`; Figure 1b) and **7,940 outside-closed-set cells** (`3,584` cell-cycle phase [`G2/M phase` `1,619`, `S phase` `1,425`, "
        "`G1/G0 phase` `540`], `1,795` `Meristematic cell`, `1,393` `Unknow`, `911` parent-level unresolved `Root cap`, and `257` "
        "`Stem cell niche`). Because `96.8%` of these `7,940` cells represent cell-cycle states, meristematic progenitors, unassigned "
        "clusters, or parent `Root cap` labels subsuming `Columella` and `LRC`, they cannot serve as a controlled unseen-tissue OOD "
        "benchmark—motivating our 24-rotation leave-one-tissue × leave-one-study design in Section 3.2. For the 6-locus "
        "suberin-associated `Endodermis` panel (`AT3G11430`, `AT5G58860`, `AT5G41040`, `AT5G22500`, `AT3G44540`, `AT3G44550` [Serra & "
        "Geldner, 2022]; positive defined as `≥ 2/6` detected loci), descriptive counts were `3`, `0`, `84`, and `3` across the four "
        "studies (Supplementary Figure S2); because only `1/4` studies reached the pre-specified `≥ 50` support floor, suberin subgroup "
        "modeling was not executed, and no causal inference regarding protoplasting resistance is drawn from these counts."
    )
    a("")
    a("## 3. Methods")
    a("")
    a("### 3.1 Fold-Isolated Preprocessing, Model Provenance, and HVG Variance Audit")
    a("")
    a(
        "Within every training partition independently, top `2,000` highly variable genes (HVGs) were selected strictly on training-set "
        "raw integer UMI counts via Seurat v3 (`flavor=\"seurat_v3\"`, `batch_key=\"study\"` whenever `≥ 2` training studies were "
        "present), followed by full-32,241-AGI CP10K normalization, `log1p` transformation, and training-fitted per-gene z-score "
        "standardization (`StandardScaler`, clipped to `[−10, +10]`). "
        "**Weight provenance transparency:** Closed-set `RQ1` and `RQ2` tables (Table 2, Supplementary Tables S1–S2) retain the sealed "
        "`v1.2.1` deterministic GPU weights (`protocol-v1.2.1`; `Centroid`, `L2 LogReg`, `LightGBM`, single-seed `MLP P0` [seed `20261222`], "
        "and 3-seed `MLP ensemble` across 33 closed-set partitions). All `v2` leave-tissue OOD (`RQ3`), positive-control, UMI-thinning, "
        "FACS-retraining (`RQ4`), and converged Integrated Gradients analyses use CPU-retrained weights (`PyTorch+cpu` deterministic "
        "float32) of the **exact restored `v1.2.1` 11-tensor `ResidualMLP`** (`579,462` parameters on `2,000` HVGs: `[256, 128]` with "
        "`LayerNorm`, `SiLU`, `Dropout(0.2)`, and a bias-free linear skip `256 → 128` summed with the main `256 → 128` projection; "
        "AdamW `lr = 10⁻³`, `weight_decay = 10⁻⁴`, batch size `512`, `30` epochs). On the four outer-LODO 6-class folds, CPU-retrained "
        "`MLP-11` achieved Macro-F1 of `0.7086`, `0.7151`, `0.7405`, and `0.8869` (four-study equal mean `0.7628`, `results/v2/cpu_sixclass_acceptance.csv`), "
        "passing the pre-specified hard acceptance gate (within `1.0 pp` of the original 3-seed GPU intervals in all `4/4` studies). "
        "An initial `v2` port that used a 16-tensor two-layer residual block (`MLP-16`, four-study closed-set mean `0.7580`) is "
        "retained and reported transparently alongside `MLP-11` as an architectural-deviation sensitivity control. "
        "Auditing cohort sum-of-squares vs. upstream Scanpy Welford variance accumulation across all `100` closed-set and leave-tissue "
        "training splits (`results/v2/hvg_welford_boundary_100splits.csv`) confirmed `2,000/2,000` identical HVGs in **96/100 splits** "
        "and a single tie-boundary HVG swap (`1,999/2,000` shared HVGs, `100%` byte-identical standardization on all shared columns) "
        "in **4/100 splits**."
    )
    a("")
    a("### 3.2 Leave-One-Tissue × Leave-One-Study OOD Design and Dual Operating Conventions (`RQ3`)")
    a("")
    a(
        "To evaluate unseen-tissue rejection under genuine cross-laboratory shift, each of the `4` studies and each of the `6` root "
        "tissues was held out in turn (**24 outer rotations**). In rotation `(s, t)`, study `s` is completely unseen during training "
        "and calibration, and tissue `t` is deleted from all three remaining training studies so every model fits a 5-class classifier "
        "with zero exposure to tissue `t` or study `s`. Inner-LODO temperature `T_B` and 90%-target thresholds `τ` are fitted across "
        "the `3` inner leave-one-training-study-out folds (`72` inner + `24` outer = **96 fits per model family**). On held-out study `s`, "
        "cells belonging to the 5 trained tissues constitute **known queries** (`n_known`), and cells of held-out tissue `t` constitute "
        "**unseen-tissue OOD queries** (`n_unknown`). Every model and scorer is reported under two parallel conventions:"
    )
    a("")
    a(
        "1. **Matched 90% known-tissue acceptance (threshold-free fairness comparison):** Setting the test threshold at the exact "
        "empirical 90% acceptance quantile of known queries in `(s, t)` so rejection rates compare intrinsic score separability at "
        "identical `90.00%` known-tissue coverage."
    )
    a(
        "2. **Locked inner-LODO deployment (operational transfer):** Applying the threshold `τ_dep` locked solely on inner-LODO "
        "known-tissue out-of-fold scores from the 3 training studies, recording both deployed unseen-tissue rejection and realized "
        "known-tissue coverage `c_dep` (with target-coverage error `MAD = |c_dep − 0.90|`)."
    )
    a("")
    a(
        "For `MLP-11` (and `MLP-16`), the pre-specified primary dual gates (`5+5` and `8+2`) combine an inner-LODO-calibrated L2-normalized "
        "128D penultimate-layer `kNN` distance veto (`k = 15`, rejecting the top 5% or 8% farthest queries) with a calibrated `MSP-B` "
        "threshold tuned on the remaining inner-LODO known cells so combined inner-LODO known acceptance equals 90%. Pre-specified "
        "**Go** criteria required **simultaneously**: (C1) four-study equal-mean matched-90% unseen-tissue rejection gain `≥ +10.0 pp` "
        "over `MSP-B`, (C2) positive gain in `≥ 3/4` studies, (C3) known-class selective risk increase `≤ +1.0 pp` and `Endodermis` "
        "absolute coverage-gap widening `≤ +2.0 pp` (across the 20 rotations where `Endodermis` is known), and (C4) locked deployment "
        "`MAD ≤ 5.0 pp`. Secondary and exploratory analyses span the full **2×2 embedding × normalization grid** (`MLP 128D` vs. "
        "training-fitted `PCA50` × `Raw` vs. `L2-normalized`, budgets `0+10`, `5+5`, `8+2`), **regularized Mahalanobis distance** "
        "(shrinkage `λ = 10⁻²`), **class-conditional inductive conformal prediction sets** (`α = 0.10` empty-set rejection and `1 − max_c p_c` "
        "90%-budget lock), and logit/probability scorers (`-max(raw_logits)`, `-logsumexp` energy, Shannon entropy) across `MLP`, `LightGBM`, and `LogReg`."
    )
    a("")
    a("### 3.3 Positive Controls, `GSE167135` Cross-Organ Leaf Test, and Known-Root UMI Thinning")
    a("")
    a(
        "Each outer rotation was additionally evaluated without refitting on three synthetic negative-biology permutations of the "
        "held-out study's raw integer count matrix—(i) **bi-marginal permutation** (preserving exact per-cell UMI totals and per-gene "
        "marginal count totals), (ii) **gene-wise permutation** across cells, and (iii) **within-cell HVG count permutation**—and on "
        "**5,349 external *A. thaliana* leaf cells** from `GSE167135` [Lopez-Anido et al., 2021] (`1,938` `Mesophyll` and `3,411` "
        "`Leaf guard cell` across `SRX10136411` [`ATML1p`, deep] and `SRX10136412–14` [`TMMp` replicates 1–3, shallow]), benchmarked "
        "against trivial depth scorers (`Detected AGIs` and `HVG UMI fraction`). To isolate library-depth drift from organ identity, "
        "all `52,384` known-root cells underwent deterministic per-cell binomial UMI thinning (`p ∈ {1.00, 0.50, 0.25, 0.10}`) and "
        "exact target-median thinning to `ATML1p` (`2,581` UMI), per-library `TMMp` mesophyll median (`450` UMI), and pooled `TMMp` "
        "mesophyll empirical median (`442` UMI), evaluated across both all cells and the paired QC-retained (`≥ 200` detected genes) subset."
    )
    a("")
    a("### 3.4 Multi-Source Label Audit, 200-Model FACS Retraining, IG Quadrature, and Gene Ablation")
    a("")
    a(
        "**Multi-source label audit (`RQ4`).** Cell-level `scPlantDB` annotations on the `52,384` closed-set cells were audited against "
        "`CellBlaster` (`48,532` matched 6-class cells), `Shahan et al. (2022)` (`11,002` matched 6-class cells across three reused "
        "`SRP171040`/`SRP173393` libraries), and an independent **cluster-free FACS-sorted bulk reference** constructed from `39` "
        "sorted root-lineage RNA-seq libraries in `Li et al. (2016)` (`PRJNA323955`) cross-checked directionally against same-batch "
        "FACS microarrays in `Gifford et al. (2008)` (`GSE7631`). Both `MLP-11` and `LightGBM` were then **completely retrained from "
        "scratch** under FACS labels across all `4` closed-set LODO folds and all `96` inner/outer leave-tissue splits (**200 model fits**). "
        "**Converged Integrated Gradients and controlled gene ablations.** To resolve 64-step uniform midpoint IG non-convergence "
        "near the first `LayerNorm`, we applied the power substitution `α = t^4` (`dα = 4 t^3 dt`, concentrating quadrature nodes near "
        "`α → 0`) with 256-point composite Gauss–Legendre quadrature in `float64` across all `4,879` reference `Endodermis` cells from "
        "both the zero standardized baseline and `50` stratified real training-cell references per outer split (`243,950` paths per "
        "MLP architecture; `487,900` paths total across `MLP-11` and `MLP-16`), updating 12-test BH-FDR hypergeometric enrichment "
        "against the 6-AGI `Shahan et al. (2022)` panel (`AT1G16390`, `AT1G30750`, `AT3G54220`, `AT4G16270`, `AT5G46600`, `AT5G57620`; "
        "all genes reported strictly by verified TAIR10/Araport11 AGI identifier). Finally, single-category deletions of `B` (`120` "
        "ATMG/ATCG organelle loci), `C` (`246` cytosolic 80S ribosomal loci [Salih et al., 2020]), and `D` (`3,533` Denyer bulk "
        "protoplasting-induced loci [Denyer et al., 2019]) were evaluated against `10` expression-matched random draws (`756` fits), "
        "`10` training-HVG-identity × expression-bin exact-matched random draws (`A1`, `120` fits), and 3-seed paired `MLP` (`16` fits)."
    )
    a("")
    a("## 4. Results")
    a("")
    a("### 4.1 Retained Closed-Set Baseline (`RQ1`–`RQ2`, `v1.2.1` GPU Provenance)")
    a("")
    a(
        "Across all `20/20` paired study-by-model comparisons on identical closed-set cells (`Table 2`, Figure 2a–c, Supplementary "
        "Table S1; `v1.2.1` deterministic GPU weights), 5-fold pooled random-split Macro-F1 overstated unseen-study LODO Macro-F1 by "
        "`+0.105` (`Centroid`, `0.833 → 0.728`), `+0.167` (`LogReg`, `0.920 → 0.753`), `+0.185` (`MLP P0`, `0.940 → 0.755`), `+0.184` "
        "(`MLP ensemble`, `0.944 → 0.760`), and `+0.191` (`LightGBM`, `0.955 → 0.764`). Roughly `71%` of `LightGBM`'s random-split margin "
        "over `Centroid` vanished on unseen studies (`+0.122 → +0.036`), and cross-study errors concentrated in **bidirectional "
        "`Columella ↔ LRC` confusion** that reversed dominant direction between `SRP171040` (`78%` `Columella → LRC` in `MLP P0`, `82%` "
        "in `LightGBM`) and `SRP173393` (`65%` `LRC → Columella` in `MLP P0`, `77%` in `LightGBM`; Figure 3a, Supplementary Figure S1), "
        f"while `Centroid` achieved the highest unseen-study `Endodermis` F1 (**{d['centroid_endo_f1']}** vs. `0.82–0.84`; Figure 3b–c)."
    )
    a("")
    a("![Figure 2: Random splits vs. unseen-study (LODO) Macro-F1, paired drop, and per-class F1](../figures/fig2_rq1_generalization.png)")
    a("")
    a("| Model (`v1.2.1` GPU provenance) | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | A |c−0.90| (pp) | B |c−0.90| (pp) | U |c−0.90| (pp) | B−A Endo gap (pp) | B−A Sel. risk (pp) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["t2_rows"]:
        a(
            f"| {r['model']} | {r['f1_r']} | {r['f1_l']} | {r['df1']} | {r['ap_l']} | "
            f"{r['dev_a']} | {r['dev_b']} | {r['dev_u']} | {r['d_gap']} | {r['d_risk']} |"
        )
    a("")
    a("![Figure 3: MLP P0 4-study LODO confusion matrices and Endodermis AP/F1 comparison](../figures/fig3_confusion_pr.png)")
    a("")
    a(
        "Under 90%-target MSP threshold transfer (`RQ2`, Figure 4, Figure 5, Supplementary Table S2), comparing `A` (in-domain random "
        "folds), `B` (inner-LODO temperature scaling + threshold), and `U` (`T = 1` unscaled, threshold selected on the same inner-LODO "
        "held-out training studies) separated two distinct mechanisms: **selecting the cutoff on held-out studies stabilized coverage** "
        "(cutting `MLP P0` mean `|c − 0.90|` from `7.7` pp under `A` to `2.4` pp under `B` and `2.2` pp under `U`; `51–66` equal-budget "
        "cell swaps per study, `< 0.75%`), whereas **held-out-study temperature scaling (`B`) specifically improved probability "
        "calibration** (reducing `MLP P0` NLL from `1.66` [`U`] and `0.79` [`A`] to `0.63` [`B`], and 15-bin ECE from `0.166` and `0.130` "
        "to `0.075`), leaving study-specific `Endodermis` coverage gaps (`−8.8` to `+6.5` pp under `B`) unresolved."
    )
    a("")
    a("![Figure 4: Reliability diagrams for MLP P0 and four-model U/A/B NLL, ECE, and Brier comparison](../figures/fig4_calibration_reliability.png)")
    a("")
    a("![Figure 5: RQ2 selective risk-coverage trajectories, A vs. B deviation and Endodermis gap, and switches](../figures/fig5_rq2_selective_transfer.png)")
    a("")
    a("### 4.2 `RQ3`: Unseen-Tissue Rejection Failure, Pre-Specified Dual-Gate No-Go, and Scorer Contrasts")
    a("")
    a(
        "When evaluated across all `24` leave-one-tissue × leave-one-study rotations on CPU-retrained exact 11-tensor `ResidualMLP` "
        "(`Table 3`, Figure 6a–b), inner-LODO-calibrated `MLP-11 MSP-B` rejected only **30.66%** of unseen root tissue cells at "
        "matched 90% known-tissue acceptance (**69.34%** misaccepted as known lineages; study means `23.61%`–`37.81%`), and only "
        "**26.09%** under locked inner-LODO deployment (where known-tissue acceptance averaged **91.46%**, `MAD = 2.40 pp`). "
        "The pre-specified L2-kNN + MSP dual gates **failed the `+10.0 pp` primary efficacy threshold (No-Go)**: `MLP-11 5+5` and "
        "`8+2` achieved matched-90% rejection gains of only **+1.07 pp** (`31.72%`, `4/4` studies positive, risk `−0.13 pp`, `Endodermis` "
        "abs. gap `+0.38 pp`, deployed `MAD = 2.32 pp`) and **+2.84 pp** (`33.50%`, `4/4` studies positive, risk `−0.21 pp`, `Endodermis` "
        "abs. gap `+0.68 pp`, deployed `MAD = 2.35 pp`, deployed rejection `29.61%`). The 16-tensor sensitivity control confirmed the "
        "same No-Go outcome (`MSP-B` `31.22% / 26.99%`; `5+5` **+0.46 pp**; `8+2` **+1.58 pp**)."
    )
    a("")
    a("![Figure 6: Cross-study leave-tissue OOD rejection benchmark, dual conventions, 2x2 distance grid, and subgroups](../figures/fig6_ood_rejection_benchmark.png)")
    a("")
    a("| Model & OOD scorer (`24` rotations) | Role | AUROC | Matched-90% Rej. (%) | Δ vs. own MSP-B (pp) | Δ vs. MLP-11 MSP-B (pp) | Deployed Known Acc. (%) | Deploy MAD (pp) | Deployed Rej. (%) | Decision / Status |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in d["t3_rows"]:
        a(
            f"| {r['scorer']} | {r['role']} | {r['auroc']} | {r['m_rej']} | {r['gain_same']} | "
            f"{r['gain_mlp11']} | {r['d_cov']} | {r['d_mad']} | {r['d_rej']} | {r['verdict']} |"
        )
    a("")
    a(
        "*Notes on Table 3:* `*` `MLP-11 Mahalanobis` was pre-specified as a secondary diagnostic score; under locked deployment its "
        "gain over `MSP-B` shrinks from `+14.77 pp` (`45.42%`) to `+8.53 pp` (`34.63%`) as known coverage drifts to `92.91%`, and its "
        "matched `Endodermis` absolute coverage gap widens by `+2.32 pp > 2.0 pp`, so it cannot be retroactively promoted. "
        "`**` `LightGBM -max(raw_logits)` was identified during exploratory post-No-Go screening (`54.17% / 55.24%` rejection, `+23.51 pp` "
        "matched gain over `MLP-11 MSP-B`, deployed known acceptance `89.71%`, `MAD = 3.01 pp`) and is locked as the single prospective "
        "candidate for independent `K = 9` validation (Section 5.3)."
    )
    a("")
    a(
        "**2×2 distance decomposition, conformal prediction sets, and lineage routing (Figure 6c–d).** Across the `2×2` (`MLP 128D` vs. "
        "`PCA50` × `Raw` vs. `L2`) ablation on `MLP-11`, all eight dual gates remained below `+4.0 pp` matched gain (maximum `+3.87 pp` "
        "for `MLP 128D Raw 8+2` at `34.52% / 30.65%`); standalone `MLP 128D` kNN (`0+10`) reached `38.64% / 33.05%` (`Raw`) and `38.09% / "
        "32.07%` (`L2`), whereas `PCA50` gates suffered severe cross-study scale drift under deployment (`16.45%` `Raw 8+2`, `16.15%` "
        "`L2 8+2`, and `-3.86 / -9.26 pp` on `LightGBM PCA50`). Class-conditional conformal sets at `α = 0.10` (`results/v2/ood_conformal_sets_means.csv`) "
        "yielded empty-set rejection on only `0.10%–1.41%` of unseen-tissue cells across all four models (instead expanding prediction-set "
        "size), while locking `1 − max_c p_c` at a 90% inner-LODO budget gained `+2.83 pp` matched on `MLP-11` (`33.49%`) but lost "
        "`−3.29 pp` under deployment (`22.80%` at `93.08%` known coverage). Stratifying the 6 tissues into the `4` ontogenetically "
        "distinct lineages (`Cortex`, `Endodermis`, `Epidermis`, `Stele`) vs. the `Columella/LRC` root-cap pair (`Figure 6d`) showed "
        "higher matched rejection on the 4 distinct lineages (`34.05%` vs. `23.86%` on `MLP-11 MSP-B`; `63.84%` vs. `34.83%` on "
        "`LightGBM -max(raw_logits)`), as misaccepted unseen `Columella` cells routed predominantly to `LRC`, unseen `LRC` routed to "
        "`Columella`/`Epidermis`, and unseen `Cortex`/`Endodermis` routed to adjacent ground tissues (`results/v2/ood_routes_summary.csv`)."
    )
    a("")
    a("### 4.3 Positive Controls, `GSE167135` Leaf Depth Confounding, and Known-Root UMI Thinning")
    a("")
    a(
        "Evaluating synthetic count permutations and external `GSE167135` leaf cells in both operating conventions (`Table 4`, Figure 7a–b) "
        "revealed a stark contrast between softmax/neural scores and unnormalized tree logits—alongside an essential sequencing-depth "
        "confounding warning. On bi-marginal permutations preserving exact cell and gene count totals, `MLP-11 MSP-B` rejected only "
        "`30.90% / 26.15%` (virtually identical to real held-out root tissues at `30.66% / 26.09%`), rising only when within-cell HVG "
        "co-expression was destroyed (`49.99% / 43.03%`; `84.92% / 84.45%` for `LightGBM -max(raw_logits)`). On `GSE167135` leaf cells "
        "(`1,938` `Mesophyll` + `3,411` `Leaf guard cell`), `MLP-11 MSP-B` rejected only **28.16% / 23.84%** of mesophyll and "
        "**48.78% / 41.52%** of guard cells (`LightGBM MSP-B`: **57.40% / 57.38%** and **82.34% / 83.71%**; `LightGBM -max(raw_logits)`: "
        "**89.15% / 89.01%** and **93.72% / 92.91%**). **Crucially, however, `GSE167135` is severely depth-confounded across reporter "
        "libraries**: the trivial `Detected AGIs` baseline alone achieved **58.37% matched / 58.27% deployed** rejection on leaf guard "
        "cells (`20.37% / 16.81%` on mesophyll), jumping from **2.90%** deployed guard-cell rejection in deep `ATML1p` (`SRX10136411`, "
        "median `5,409` guard / `2,628` mesophyll UMI) to **92.71%–96.42%** across the three shallow `TMMp` libraries (`SRX10136412–14`, "
        "median `473–510` guard / `406–475` mesophyll UMI; Figure 7b). Because `GSE167135` represents a single external study and "
        "platform, organ, study, reporter line, and library depth remain inseparable, and all leaf results are strictly exploratory."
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
        "**Known-root binomial UMI thinning (`Table 5`, Figure 7c).** Thinning all `52,384` real known-root cells directly quantified "
        "how sequencing-depth loss inflates false OOD rejection under locked deployment thresholds. At extreme `10%` UMI retention "
        "(`42.70%` equal-study secondary QC failure `< 200` genes), `LightGBM -max(raw_logits)` deployed false rejection drifted by "
        "**+20.91 pp** (`10.29% → 31.20%`) across all cells and **+7.22 pp** on the paired QC-retained subset (`MLP-11 MSP-B`: "
        "`+5.15 pp` all / `+2.51 pp` QC-retained), proving that unnormalized tree logits are materially sensitive to library-depth "
        "attenuation. At the same time, when known-root cells were thinned to match `TMMp` leaf mesophyll median depth (`450 UMI`, "
        "`0.21%` QC failure; and supplementary pooled `442 UMI`, `0.24%` QC failure), `LightGBM -max(raw_logits)` rejected **19.47%** "
        "(`450 UMI`) and **19.63%** (`442 UMI`) of thinned root cells—**72.85 pp lower** than its **92.31%** deployed rejection on "
        "same-depth `TMMp` leaf mesophyll (`Table 5`, Figure 7c)—demonstrating that cross-organ rejection on `Mesophyll` cannot be "
        "reduced to UMI count alone, while underscoring why deployment coverage stability (`MAD ≤ 5.0 pp`) must be enforced."
    )
    a("")
    a("| Binomial UMI thinning level (`n = 52,384` root) | Equal-study `<200` AGI fail | MLP-11 MSP-B All (Δ pp) | MLP-11 MSP-B QC≥200 (Δ pp) | LGBM max-logit All (Δ pp) | LGBM max-logit QC≥200 (Δ pp) |")
    a("|---|---:|---:|---:|---:|---:|")
    for r in d["t5_rows"]:
        a(f"| {r['level']} | {r['qc_fail']} | {r['mlp_all']} | {r['mlp_ret']} | {r['lgb_all']} | {r['lgb_ret']} |")
    a("")
    a("### 4.4 `RQ4`: Multi-Source Label Independence Audit and 200-Model FACS Retraining Sensitivity")
    a("")
    a(
        "Cross-source cell-by-cell auditing (`Table 6`, Figure 7d, `results/v2/label_source_agreement.csv`) established three structural "
        "properties of *A. thaliana* root reference annotations: "
        "(1) **`CellBlaster` is non-independent of `scPlantDB`**, exhibiting **100.00% agreement (`κ = 1.000`)** across all `48,532` "
        "shared closed-set 6-class cells (`49,679/49,679` extended cells); "
        "(2) **`Shahan et al. (2022)` agrees at 87.75% (`κ = 0.845`)** on `11,002` shared 6-class cells across three reused `SRP171040`/"
        "`SRP173393` libraries (with residual disagreement concentrated in `Columella → LRC` at `57.03%`, and coverage strongly "
        "skewed toward high-depth cells: matched median `11,205.5` UMI vs. `1,533` UMI on unmatched cells); and "
        "(3) **Independent FACS-sorted bulk projections (`Li et al., 2016` [`PRJNA323955`] + `Gifford et al., 2008` [`GSE7631`]) agree "
        "with `scPlantDB` on only 60.42% (`κ = 0.524`)** of all `52,384` closed-set cells, driven primarily by root-cap boundary "
        "reassignment (`58.02%` of `scPlantDB Columella` assigned to `FACS LRC`)."
    )
    a("")
    a("| Comparison / Retraining Audit Scope | Shared 6-class n | Concordance (%) | Cohen's κ | MLP-11 Closed F1 | LGBM Closed F1 | OOD Gain vs. MLP-11 MSP-B (Matched 90%) | Deployed Known Acc. MAD |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    a("| `scPlantDB` reference (baseline weights) | 52,384 | 100.00% | 1.000 | 0.763 | 0.763 | `MLP-11 8+2`: +2.84 pp / `LGBM max-logit`: +23.51 pp | `MLP-11 8+2`: 2.35 pp / `LGBM`: 3.01 pp |")
    a("| `CellBlaster` vs. `scPlantDB` (shared origin) | 48,532 | 100.00% | 1.000 | 0.769 | 0.768 | Identical to `scPlantDB` on shared cells | Non-independent source |")
    a("| `Shahan 2022` vs. `scPlantDB` (3 reused libs) | 11,002 | 87.75% | 0.845 | 0.755 | 0.768 | Fixed-weight subset check only (`K = 2` studies) | High-UMI subset (`11.2k` med.) |")
    a("| Indep. FACS (`PRJNA323955` + `GSE7631`, fixed wts) | 52,384 | 60.42% | 0.524 | 0.554 | 0.554 | `MLP-11 5+5 / 8+2`: +0.61 / +1.81 pp (`LGBM`: +16.13 pp) | `MLP-11 8+2`: 2.81 pp / `LGBM`: 5.47 pp |")
    a("| **Indep. FACS (200-model full retraining)** | **52,384** | **60.42%** | **0.524** | **0.854** | **0.879** | **`MLP-11 5+5 / 8+2`: +1.94 / +3.75 pp (`LGBM`: +13.59 pp)** | **`MLP-11 8+2`: 5.34 pp / `LGBM`: 7.86 pp (>5)** |")
    a("")
    a(
        "Retraining all `200` closed-set and leave-tissue models from scratch under independent FACS labels (`Table 6`, Figure 7d) "
        "raised closed-set LODO Macro-F1 against FACS targets to **0.854** (`MLP-11`) and **0.879** (`LightGBM`), confirming internal "
        "cross-study learnability of FACS-defined tissue signatures. Crucially, the primary OOD conclusions persisted while exposing a "
        "deployment vulnerability: FACS-retrained `MLP-11` dual gates remained **No-Go** (`+1.94 pp` for `5+5`, `+3.75 pp` for `8+2`, "
        "`3/4` studies positive), whereas FACS-retrained `LightGBM -max(raw_logits)` retained a **+13.59 pp** matched-90% rejection "
        "advantage over FACS-retrained `MLP-11 MSP-B` (`4/4` studies positive, `+12.33` to `+14.81` pp, selective risk `−1.17 pp`, "
        "`Endodermis` gap `+0.01 pp`), **but its locked inner-LODO deployment known-acceptance MAD increased to `7.86 pp` (`> 5.0 pp` "
        "ceiling)** due to cross-study logit scale drift."
    )
    a("")
    a("### 4.5 Methodological Corrections to `v1.2.1`: Gene Ablation Decomposition and Converged MLP Attribution")
    a("")
    a(
        "**Correction 1 — Decomposing `B ∪ C ∪ D` and HVG-matched random controls (`Table 7`, Figure 8c–d).** Auditing `results/gate4/hvg.csv` "
        "across all `33` `v1.2.1` partitions (`results/v2/ablation_hvg_hits_33splits.csv`) revealed that **`B` (`120` organelle loci) "
        "hit `0` training HVGs in all `33/33` splits**, **`C` (`246` cytosolic 80S ribosomal loci) hit only `0–27` HVGs** (`1, 17, 20, 17` "
        "on the 4 outer LODO folds), and **`D` (`3,533` Denyer protoplasting-induced loci) hit `460–597` HVGs** (`554, 496, 490, 540`). "
        "This corrects our `v1.2.1` statement that the `B ∪ C ∪ D` joint ablation could not be attributed to a single category: "
        "feature replacement in `v1.2.1` was overwhelmingly driven by `D`. Evaluating single-category `B`, `C`, and `D` deletions "
        "(`756` fits), `10` training-HVG-identity × expression-bin exact-matched random deletions (`A1`, `120` fits), and 3-seed paired "
        "`MLP` (`16` fits; `Table 7`, Figure 8d) showed two simultaneous facts: deleting `D` outperformed all `10/10` HVG-matched "
        "random deletions of equal HVG impact (`+1.48 pp` on `MLP-11`, `+1.15 pp` on `LogReg`, `+0.94 pp` on `LightGBM`; rank `1/11` in "
        "every model), confirming that random HVG removal degrades Macro-F1 more than removing `D`; yet relative to the unablated "
        "`full` baseline, deleting `D` **reduced** LODO Macro-F1 on `LogReg` (`−0.91 pp`) and `MLP` (`−0.41 pp` primary seed; "
        f"**{d['mlp_3s_delta']} pp** 3-seed study-first equal mean, `2` studies up / `2` down) and yielded only `+0.41 pp` on `LightGBM` "
        "(beating both `full` and matched random mean in only `2/4` studies). Accordingly, **we find no consistent evidence that "
        "deleting group-D protoplasting-induced genes improves cross-study closed-set generalization over the full-gene baseline**."
    )
    a("")
    a("![Figure 8: MLP IG quadrature convergence, 487,900 real-reference paths, B/C/D HVG decomposition, and HVG-matched controls](../figures/fig8_ig_ablation_corrections.png)")
    a("")
    a("| Model (`K = 4` equal-study LODO Macro-F1) | Full F1 | Delete B Δ (net vs. rand) | Delete C Δ (net vs. rand) | Delete D Δ (pp) | A1 HVG-Matched Rand Δ (pp) | D minus A1 Rand (rank) | D > Full & A1 Mean |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["t7_rows"]:
        a(
            f"| {r['model']} | {r['full']} | {r['del_b']} | {r['del_c']} | {r['del_d']} | "
            f"{r['a1_rand']} | {r['d_vs_a1']} | {r['both_pos']} |"
        )
    a("")
    a(
        "**Correction 2 — Resolving MLP Integrated Gradients non-convergence and updating marker enrichment (Figure 8a–b, "
        "Supplementary Table S6).** Path-variation profiling along the zero-baseline segment (`results/v2/ig_early_variation.csv`) "
        "revealed that the initial `1%` of path length (`α ≤ 0.01`) carried a median **71.53%** of total `Endodermis`-logit variation "
        "across all `4,879` reference `Endodermis` cells (`64.45%` on `MLP-16`) due to rapid rescaling near the origin in the first "
        "`LayerNorm`, explaining why 64-point uniform midpoint quadrature failed (`MLP-11` floored protocol relative residual median "
        "`0.1554`, **P95 `0.6722`**, `3,814/4,879` cells `≥ 5%`; original GPU `v1.2.1` P95 `0.7580`). Applying `α = t^4` substitution "
        "with 256-point composite Gauss–Legendre `float64` quadrature reduced `MLP-11` protocol relative residual P95 across all "
        "`4,879` cells to **2.17 × 10⁻¹⁵** (median `3.57 × 10⁻¹⁶`, unfloored P95 `2.20 × 10⁻¹⁵`, **0/4,879 cells ≥ 5%**; native "
        "`float32` endpoint check P95 **3.81 × 10⁻⁷**; `MLP-16` `float64` P95 `1.89 × 10⁻¹³`; native `LightGBM` TreeSHAP exact within "
        "`1.0 × 10⁻¹¹`). Integrating across **487,900 real training-cell reference paths** (`243,950` paths on `MLP-11` and `243,950` "
        "on `MLP-16`, `50` stratified references × `4,879` cells) reduced early `α ≤ 0.01` variation share to **0.39%** (`MLP-11` path "
        "protocol residual P95 **9.52 × 10⁻¹⁶**). Across the `2,494`-gene four-study equal-weight HVG union on `MLP-11`, zero-baseline "
        "and 50-real-reference gene rankings correlated at Spearman **ρ = 0.915** (mean `|IG|`), **0.854** (`max(IG, 0)`), **0.921** "
        "(path magnitude), and **0.601** (signed mean `IG`), sharing **40/50** Top-50 loci (`Jaccard = 0.667`). Re-evaluating the "
        "12 primary BH-FDR hypergeometric enrichment tests against the 6-AGI `Shahan et al. (2022)` panel (`Supplementary Table S6`, "
        "updating `v1.2.1` Table S4) updated `SRP171040` `MLP-11` from un-converged 64-step `1/50` (`AT1G16390`, `p = 0.0964, q = 0.129`, "
        "`No`) to **2/50 (`AT1G16390`, `AT5G57620`, `p = 0.00356, q = 0.00610 ≤ 0.05`, `Yes`)** under both converged 256-point "
        "zero-baseline and 50-real-reference IG (while `SRP182008` `MLP-11` was `0/50` on zero-baseline and `1/50` [`AT5G57620`, "
        "`p = 0.119, q = 0.119`, `No`] on 50-real-reference IG), increasing significant tests from **6/12 to 7/12**. Because marker "
        "panels and reference annotations share community atlas lineage—and numerical path conservation plus baseline ranking stability "
        "quantify model sensitivity rather than wet-lab mechanism—**these attributions do not establish biological causality**."
    )
    a("")
    a("## 5. Discussion, Limitations, and Locked `K = 9` Study-Expansion Preregistration")
    a("")
    a("### 5.1 Synthesis of Diagnostic Findings (`K = 4`)")
    a("")
    a(
        "Taken together, `RQ1`–`RQ4` demonstrate that plant single-cell annotation reliability breaks down along distinct axes as "
        "deployment moves further from within-study cross-validation. Within closed-set tissues (`RQ1`–`RQ2`), random splits inflate "
        "Macro-F1 by `+0.105` to `+0.191`, simple centroid matching leads unseen-study `Endodermis` F1 (`0.90`), and selecting "
        "selective-acceptance thresholds on held-out studies (`U` or `B`)—rather than in-domain folds (`A`)—is necessary to achieve "
        "target 90% coverage, while inner-LODO temperature scaling (`B`) specifically improves probability calibration (`NLL`, `ECE`). "
        "However, when an unseen study also contains an unmodeled root lineage (`RQ3`), calibrated neural softmax confidence (`MLP-11 "
        "MSP-B`) misaccepts **69.34%** of unseen-tissue cells at 90% known acceptance (`73.91%` under locked deployment), and adding "
        "penultimate-layer L2-kNN distance gates (`5+5`, `8+2`) yields `< 3 pp` improvement (**No-Go**). While unnormalized tree "
        "max-logits (`LightGBM -max(raw_logits)`) raise unseen-root rejection to `54.17% / 55.24%` on `scPlantDB` labels, our UMI "
        "binomial thinning (`+20.91 pp` drift at `10%` UMI) and 200-model independent FACS retraining (`+13.59 pp` matched gain but "
        "`7.86 pp > 5.0 pp` deployment MAD; `RQ4`) prove that uncalibrated logit magnitudes carry real cross-study threshold-transfer risk."
    )
    a("")
    a("### 5.2 Methodological Limitations")
    a("")
    a(
        "1. **Diagnostic study replication (`K = 4`):** In `RQ1`–`RQ4`, the independent replication unit is the study (`K = 4`), "
        "precluding study-level p-values on the diagnostic cohort and motivating our prospective `K = 9` expansion below."
    )
    a(
        "2. **Annotation provenance and root-cap boundary ambiguity:** `CellBlaster` and `scPlantDB` are `100.00%` identical on shared "
        "6-class cells, whereas cluster-free FACS projections diverge on `39.58%` of cells (`κ = 0.524`), predominantly along the "
        "continuous `Columella ↔ LRC` developmental boundary."
    )
    a(
        "3. **Inseparable confounding in `GSE167135` leaf controls and descriptive suberin counts:** External leaf rejection reflects "
        "a single study with strong within-study `ATML1p` vs. `TMMp` depth differences (`58.27%` guard-cell rejection from `Detected "
        "AGIs` alone), and sparse suberin-panel `Endodermis` counts (`3 / 0 / 84 / 3`) confound developmental zone, seedling age, "
        "thresholding, and dropout without isolating protoplasting mechanics."
    )
    a(
        "4. **Non-causal boundary of converged feature attributions:** Exact `float64` path conservation (`2.17 × 10⁻¹⁵` P95) and "
        "cross-baseline ranking stability (`ρ = 0.915 / 0.601`) establish numerical fidelity of `MLP-11` attributions, not causal "
        "gene-regulatory function."
    )
    a("")
    a("### 5.3 Formal Public Preregistration (`v1.0`) for Prospective `K = 9` Study Expansion")
    a("")
    a(
        "Because `LightGBM -max(raw_logits)` emerged during post-No-Go exploratory screening on `K = 4` (`S_old`), claiming "
        "confirmatory superiority on `S_old` would constitute post-hoc selection (`HARKing`). We therefore publish and cryptographically "
        "lock a formal prospective preregistration package in this repository prior to any outer-fold model fitting or metric "
        "evaluation on five additional *A. thaliana* root droplet scRNA-seq studies harmonized in scPlantDB (`S_new`: `SRP166333` "
        "[Jean-Baptiste et al., 2019], `SRP169576` [Shulse et al., 2019], `SRP267870` [Shahan et al., 2022; fresh wild-type droplet "
        "libraries disjoint from `S_old`], `SRP285817` [Gala et al., 2021], and `SRP394711` [Nolan et al., 2023]):"
    )
    a("")
    a(
        f"- **Locked protocol:** [`preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md`](../preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md) "
        f"(SHA-256: `{ctx['prereg_md_sha']}`)"
    )
    a(
        f"- **Self-verifying archive (15 companion files):** [`preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip`](../preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip) "
        f"(SHA-256: `{ctx['prereg_zip_sha']}`)"
    )
    a("")
    a(
        "Local zero-training admission auditing verified zero `GSM/SRX/SAM/SRR` accession overlap and zero raw-count profile SHA-256 "
        "collisions across all `9` studies (`K = 9`: `40` wild-type/reporter libraries, `261,139` six-class cells across `31,910` "
        "shared TAIR10/Araport11 AGI loci; `S_new`: `31` libraries, `208,755` six-class cells, `28` evaluable primary `(study, tissue)` "
        "rotations, `23` `Endodermis`-applicable rotations). **As of this preregistration release, the number of outer-fold model "
        "fits, predictions, and metric evaluations executed on `S_new` is strictly zero (`0`).** The single confirmatory hypothesis "
        "tests frozen `LightGBM -max(raw_logits)` (exact raw margin before softmax, with zero post-hoc normalization or threshold "
        "patching) against frozen `MLP-11 MSP-B` (`v1.2.1` 11-tensor architecture) trained on 8 studies (`5` known tissues) and "
        "evaluated on `S_new`, requiring **all four hard gates simultaneously**: (1) equal-study matched-90% unseen-tissue rejection "
        "gain `≥ +10.0 pp` across `S_new`, (2) positive gain in `≥ 4/5` `S_new` studies, (3) equal-study known-class selective risk "
        "increase `≤ +1.0 pp` (`28` rotations) and `Endodermis` absolute coverage-gap widening `≤ +2.0 pp` (`23` rotations), and "
        "(4) locked inner-LODO (`7` inner folds per rotation) deployed known-tissue acceptance `MAD ≤ 5.0 pp` across `S_new`. "
        "Prior to unlocking any formal `K = 9` fold on the target single-process deterministic execution workstation (`AMD Ryzen 9 "
        "8940HX + NVIDIA RTX 5060 Laptop GPU`), the runner must pass the **Target-Host Bitwise Parity Gate** (`53/53` permanent "
        "arrays `bitwise_equal == True` between forward `AB` and reversed `BA` blind runs on `SRP171040 ↔ SRP173393` without decoding "
        "query labels, recorded in `environment_host.json` and `bitwise_receipt_host.json`)."
    )
    a("")
    a("## 6. Reproducibility, Data Availability, and Governance")
    a("")
    a(
        "Underlying scRNA-seq count matrices and harmonized cell-type annotations remain subject to original authors' terms and "
        "scPlantDB academic governance [He et al., 2024]; **no raw expression matrices, fitted weights, or cell-level prediction/label "
        "tables are redistributed in this repository** (`DATA.md`, `LICENSE`). From the published aggregate CSV tables under "
        "`results/gate0..gate4/` and `results/v2/` plus the locked preregistration bundle under `preregistration/`, this repository "
        "directly supports: (1) pure-Python-stdlib release, link, numerical, hygiene, and preregistration verification "
        "(`python -B scripts/check_release.py`), (2) deterministic regeneration of all 10 figure sets (`30` vector/300-DPI files; "
        "`python -B scripts/make_figures.py`), (3) deterministic Markdown/LaTeX/PDF report compilation (`python -B scripts/build_report.py`), "
        "and (4) cross-platform synthetic unit and negative-control testing (`python -B -m pytest tests`)."
    )
    a("")
    a("## References")
    a("")
    for idx, (_, ref_txt) in enumerate(REFERENCES, start=1):
        a(f"{idx}. {ref_txt.replace('--', '–')}")
    a("")
    a("---")
    a("")
    a("## Appendix and Supplementary Materials")
    a("")
    a("### Supplementary Figure S1. LightGBM Four-Study LODO Confusion Matrices (`v1.2.1` GPU Provenance)")
    a("")
    a("![Supplementary Figure S1: LightGBM 4-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)")
    a("")
    a("### Supplementary Figure S2. Descriptive Six-Locus Suberin-Panel `Endodermis` Counts")
    a("")
    a("![Supplementary Figure S2: Descriptive 6-locus suberin-panel counts across K = 4 studies](../figures/figS2_suberin_subgroup.png)")
    a("")
    a("### Supplementary Table S1. Closed-Set Classification Summary (`results/gate2/classification/study.csv`, `v1.2.1` GPU Provenance)")
    a("")
    a("| Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random AP | LODO AP |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for scope in (*STUDIES, "equal_mean", "pooled"):
        for m_key in ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_20261223", "mlp_20261224", "mlp_ens"):
            r = d["g2_s"][(scope, m_key)]
            a(
                f"| {scope} | {MODEL_DISPLAY[m_key]} | {fmt(r['random_f1'], 3)} | {fmt(r['lodo_f1'], 3)} | "
                f"{fmt(r['delta_f1'], 3, signed=True)} | {fmt(r['random_ba'], 3)} | {fmt(r['lodo_ba'], 3)} | "
                f"{fmt(r['random_mcc'], 3)} | {fmt(r['lodo_mcc'], 3)} | {fmt(r['random_ap'], 3)} | {fmt(r['lodo_ap'], 3)} |"
            )
    a("")
    a("### Supplementary Table S2. Four-Study Equal-Mean Calibration and Threshold Transfer (`results/gate3/summary.csv`, `v1.2.1` GPU Provenance)")
    a("")
    a("| Model | State | T | τ | NLL | Brier | 15-bin ECE | AURC | Coverage c | |c−0.90| (pp) | Sel. Risk | C_endo | Endo Gap (pp) | R_endo |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m_key in ("logreg", "lgbm", "mlp_20261222", "mlp_ens"):
        for st_code in ("U", "A", "B"):
            def _g3v(tbl: str, met: str, pol: str = "") -> float:
                crit = {"table": tbl, "model": m_key, "state": st_code, "metric": met}
                if pol:
                    crit["policy"] = pol
                return float(find_one(ctx["g3_sum"], f"{m_key} {st_code} {met}", **crit)["mean"])

            a(
                f"| {MODEL_DISPLAY[m_key]} | {st_code} | {_g3v('calibration', 'T'):.2f} | {_g3v('calibration', 'tau'):.2f} | "
                f"{_g3v('calibration', 'nll'):.2f} | {_g3v('calibration', 'brier'):.2f} | {_g3v('calibration', 'ece'):.3f} | "
                f"{_g3v('calibration', 'aurc'):.3f} | {_g3v('selective', 'c', 'locked'):.3f} | "
                f"{fmt_pp(_g3v('selective', 'deviation', 'locked'))} | {_g3v('selective', 'risk', 'locked'):.3f} | "
                f"{_g3v('selective', 'C_endo', 'locked'):.3f} | {fmt_pp(_g3v('selective', 'gap', 'locked'), signed=True)} | "
                f"{_g3v('selective', 'R_endo', 'locked'):.3f} |"
            )
    a("")
    a("### Supplementary Table S3. Complete 2×2 Embedding × Normalization Distance Grid (`results/v2/ood_distance_grid_means.csv`, `v2` CPU Provenance)")
    a("")
    a("| Model | Representation & Norm | Budget | AUROC | Matched-90% Rej. (%) | Matched Δ vs. MSP-B (pp) | Deployed Known Acc. (%) | Deployed Rej. (%) | Deployed Δ vs. MSP-B (pp) |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in ctx["v2_grid"]:
        if r["axis"] == "study_mean" and r["value"] == "all":
            b_lbl = {"0": "0+10 (kNN only)", "5": "5+5 dual gate", "8": "8+2 dual gate"}[r["budget"]]
            a(
                f"| {r['model']} | `{r['view']}` | {b_lbl} | {fmt(r['auroc'], 3)} | {fmt_pct(r['matched_unknown_reject'], 2)} | "
                f"{fmt_pp_raw(r['matched_rejection_gain_pp'], 2)} | {fmt_pct(r['deployed_coverage'], 2)} | "
                f"{fmt_pct(r['deployed_unknown_reject'], 2)} | {fmt_pp_raw(r['deployed_rejection_gain_pp'], 2)} |"
            )
    a("")
    a("### Supplementary Table S4. `GSE167135` Per-Library Depth Confounding (`results/v2/leaf_library_confounding.csv`)")
    a("")
    a("| Leaf Cell Type | Library (`Reporter`) | Cells n | Median UMI | Median Detected AGIs | Detected AGIs Rej. (M / D %) | MLP-11 MSP-B Rej. (M / D %) | LGBM MSP-B Rej. (M / D %) | LGBM max-logit Rej. (M / D %) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    leaf_lookup = {(r["model"], r["score"], r["control"], r["library"]): r for r in ctx["v2_leaf_lib"]}
    for ctrl in ("Mesophyll", "Leaf guard cell"):
        for lib in ("SRX10136411", "SRX10136412", "SRX10136413", "SRX10136414"):
            rd = leaf_lookup[("mlp11", "detected", ctrl, lib)]
            rm = leaf_lookup[("mlp11", "msp_b", ctrl, lib)]
            rl_msp = leaf_lookup[("lightgbm", "msp_b", ctrl, lib)]
            rl_mx = leaf_lookup[("lightgbm", "max_logit", ctrl, lib)]
            a(
                f"| {ctrl} | `{lib}` (`{rd['reporter']}`) | {int(rd['cells_n']):,} | {float(rd['umi_median']):.0f} | "
                f"{float(rd['detected_agi_median']):.0f} | "
                f"{fmt_pct(rd['matched_unknown_reject'], 1)} / {fmt_pct(rd['deployed_unknown_reject'], 1)} | "
                f"{fmt_pct(rm['matched_unknown_reject'], 1)} / {fmt_pct(rm['deployed_unknown_reject'], 1)} | "
                f"{fmt_pct(rl_msp['matched_unknown_reject'], 1)} / {fmt_pct(rl_msp['deployed_unknown_reject'], 1)} | "
                f"{fmt_pct(rl_mx['matched_unknown_reject'], 1)} / {fmt_pct(rl_mx['deployed_unknown_reject'], 1)} |"
            )
    a("")
    a("### Supplementary Table S5. Integrated Gradients Quadrature Convergence (`results/v2/ig_zero_residuals.csv`, `ig_real_path_residuals.csv`)")
    a("")
    a("| Model | Baseline & Quadrature Rule | Paths / Cells | Protocol Rel. Median | Protocol Rel. P95 | Unfloored Rel. P95 | Cells/Paths ≥ 5% |")
    a("|---|---|---:|---:|---:|---:|---:|")
    for mod in ("mlp11", "mlp16"):
        for r in ctx["v2_ig_zero"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"| `{mod}` | Zero baseline: `{r['method']}` | {int(r['n']):,} cells | "
                    f"{float(r['protocol_median']):.2e} | {float(r['protocol_p95']):.2e} | "
                    f"{float(r['unfloored_p95']):.2e} | {int(r['above_5pct']):,} |"
                )
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"| `{mod}` | 50 real refs: `power4_gl256` (`{r['level']}`) | {int(r['n']):,} | "
                    f"{float(r['protocol_median']):.2e} | {float(r['protocol_p95']):.2e} | "
                    f"{float(r['unfloored_p95']):.2e} | {int(r['above_5pct']):,} |"
                )
    a("")
    a("### Supplementary Table S6. Reconciled Positive Top-50 `Endodermis` Marker Enrichment (`results/v2/enrichment_table_s4_reconciled.csv`, Updating Historical `Table S4`)")
    a("")
    a("| Study | Model | M / N | `v1.2.1` 64-pt (x/50, q, Sig.) | `v2` 256-pt Zero (x/50, AGIs, q, Sig.) | `v2` 256-pt 50-Real-Ref (x/50, AGIs, q, Sig.) |")
    a("|---|---|---:|---|---|---|")
    for r in ctx["v2_enr_s4"]:
        m_disp = {"logreg": "LogReg", "lgbm": "LightGBM", "mlp11": "MLP-11"}[r["model"]]
        z_agis = "None" if r["v2_zero256_loci"] == "NA" else r["v2_zero256_loci"].replace("|", ", ")
        r_agis = "None" if r["v2_real50_loci"] == "NA" else r["v2_real50_loci"].replace("|", ", ")
        old_s = f"{r['v121_x']}/50 (q={float(r['v121_q']):.3g}, {'Yes' if r['v121_sig']=='1' else 'No'})"
        z_s = f"{r['v2_zero256_x']}/50 ({z_agis}; q={float(r['v2_zero256_q']):.3g}, {'Yes' if r['v2_zero256_sig']=='1' else 'No'})"
        r_s = f"{r['v2_real50_x']}/50 ({r_agis}; q={float(r['v2_real50_q']):.3g}, {'Yes' if r['v2_real50_sig']=='1' else 'No'})"
        a(f"| {r['study']} | {m_disp} | {r['M']}/{r['N']} | {old_s} | {z_s} | {r_s} |")
    a("")
    return "\n".join(lines) + "\n"


def render_latex(ctx: dict[str, object], d: dict[str, object]) -> str:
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
    a(r"\usepackage{tabularx}")
    a(r"\usepackage{xcolor}")
    a(r"\usepackage{caption}")
    a(r"\usepackage{enumitem}")
    a(
        r"\usepackage[hidelinks,"
        r"pdftitle={Cross-Study Calibration, Unseen-Tissue Rejection Failure, and Multi-Source Label Sensitivity in Plant Single-Cell Annotation},"
        r"pdfauthor={Mu Liang},"
        r"pdfsubject={RootCellAI Benchmark Technical Report v2.0},"
        r"pdfkeywords={Arabidopsis thaliana, scRNA-seq, cross-study generalization, OOD rejection, calibration, preregistration}"
        r"]{hyperref}"
    )
    a(r"\captionsetup{font=footnotesize,labelfont=bf,skip=3pt}")
    a(r"\linespread{0.97}\selectfont")
    a(r"\setlength{\parskip}{2.4pt}")
    a(r"\setlength{\parindent}{0pt}")
    a(r"\setlength{\emergencystretch}{2.0em}")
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
    a(r"\renewcommand\section{\@startsection{section}{1}{\z@}{-7pt plus -1.5pt minus -1pt}{2.5pt}{\large\bfseries}}")
    a(r"\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-5pt plus -1pt minus -1pt}{2pt}{\normalsize\bfseries}}")
    a(r"\makeatother")

    a(r"\begin{document}")
    a(r"{\centering")
    a(r"{\large\bfseries Cross-Study Calibration, Unseen-Tissue Rejection Failure, and Multi-Source Label Sensitivity in Plant Single-Cell Annotation\par}")
    a(r"\vspace{4pt}")
    a(r"{\normalsize\textbf{Mu Liang} $\cdot$ RootCellAI Benchmark Technical Report (v2.0: Phase 1/1b Diagnostic Benchmark \& $K=9$ Preregistration)\par}")
    a(r"\vspace{5pt}\hrule\vspace{5pt}}")

    # Abstract
    # Abstract (use \small with plain roman instead of \texttt so 9pt roman + 7pt math superscripts hit cached fonts)
    a(
        r"\begin{quote}\small\textbf{Abstract.} Automated cell-type annotation in plant single-cell RNA sequencing (scRNA-seq) "
        r"is routinely benchmarked on within-study random splits, leaving cross-laboratory generalization, confidence-threshold "
        r"transfer, unseen-tissue rejection, and silver-standard label dependence insufficiently audited. Across four independent "
        r"\textit{Arabidopsis thaliana} root droplet scRNA-seq studies harmonized in scPlantDB (SRP171040, SRP173393, "
        r"SRP182008, SRP235541; $K=4$, $52,384$ six-tissue closed-set cells on $32,241$ TAIR10/Araport11 AGI loci "
        r"plus $7,940$ outside-closed-set cells), we report a unified four-question diagnostic benchmark (RQ1--RQ4) and preregister a "
        r"prospective nine-study expansion ($K=9$, $261,139$ six-class cells). "
        r"First (\textbf{RQ1}, v1.2.1 deterministic GPU weights), 5-fold random-split Macro-F1 overstated leave-one-study-out "
        r"(LODO) Macro-F1 across all $20$ study-by-model comparisons ($0.833\text{--}0.955$ vs.\ $0.728\text{--}0.764$; drops of "
        r"$+0.105$ to $+0.191$), driven by bidirectional Columella $\leftrightarrow$ LRC confusion whose dominant direction reversed "
        rf"across studies while Centroid led unseen-study Endodermis F1 (${d['centroid_endo_f1']}$). "
        r"Second (\textbf{RQ2}, v1.2.1 GPU weights), selecting $90\%$-target maximum softmax probability (MSP) cutoffs on "
        r"held-out training studies---rather than temperature scaling itself---stabilized outer target-coverage error $|c - 0.90|$ "
        r"($A/B/U$ in percentage points [pp]: LogReg $4.6/3.1/1.9$, LightGBM $15.6/3.4/3.5$, MLP P0 $7.7/2.4/2.2$, MLP ensemble "
        r"$9.4/2.8/2.4$), whereas inner-LODO temperature scaling ($B$) reduced MLP P0 NLL ($1.66 \rightarrow 0.79 \rightarrow 0.63$) "
        r"and 15-bin ECE ($0.166 \rightarrow 0.130 \rightarrow 0.075$) without eliminating study-specific Endodermis coverage gaps. "
        r"Third (\textbf{RQ3}, v2 CPU-retrained exact 11-tensor ResidualMLP across $24$ leave-one-tissue $\times$ "
        r"leave-one-study rotations, with a 16-tensor block disclosed alongside as an architectural-deviation sensitivity control), "
        r"MLP-11 MSP-B rejected only \textbf{30.66\%} of held-out unseen root tissue cells at matched $90\%$ known acceptance "
        r"(\textbf{26.09\%} under locked deployment at \textbf{91.46\%} known acceptance), misaccepting \textbf{69.34\%} of unseen-tissue "
        r"cells; pre-specified L2-kNN + MSP dual gates ($5+5$ and $8+2$) gained only \textbf{+1.07~pp} and \textbf{+2.84~pp} "
        r"($<10.0$~pp threshold; \textbf{No-Go}; 16-tensor: $+0.46 / +1.58$~pp). Dual-convention reporting exposed deployment shrinkage "
        r"on secondary MLP-11 Mahalanobis ($45.42\% \rightarrow 34.63\%$, $+2.32$~pp wider Endodermis gap), within-study depth "
        r"confounding in external GSE167135 leaf controls (Detected AGIs alone rejected \textbf{58.27\%} of guard cells "
        r"across ATML1p vs.\ TMMp libraries), and \textbf{+20.91~pp} (\textbf{+7.22~pp} QC-retained) false-rejection "
        r"drift on LightGBM $-\max(\mathrm{raw\_logits})$ at $10\%$ binomial UMI thinning (while thinned root rejection at $450/442$~UMI "
        r"remained \textbf{19.47\%}/\textbf{19.63\%} vs.\ \textbf{92.31\%} on same-depth TMMp leaf mesophyll). "
        r"Fourth (\textbf{RQ4}), multi-source auditing confirmed $100.00\%$ concordance ($\kappa=1.000$) between CellBlaster and "
        r"scPlantDB (shared origin), $87.75\%$ ($\kappa=0.845$) with Shahan on three reused libraries, and $60.42\%$ ($\kappa=0.524$) "
        r"against independent FACS references (PRJNA323955 + GSE7631); across $200$ FACS-retrained models, "
        r"MLP-11 dual gates remained No-Go ($+1.94/+3.75$~pp) while LightGBM $-\max(\mathrm{raw\_logits})$ achieved $+13.59$~pp "
        r"matched gain but breached deployment MAD ($7.86 > 5.0$~pp). Finally, we correct three historical v1.2.1 statements---"
        r"decomposing $B \cup C \cup D$ HVG hits ($B=0$ in $33/33$ splits, $C=0\text{--}27$, $D=460\text{--}597$) with HVG-matched "
        rf"random controls and 3-seed MLP (${tex_escape(d['mlp_3s_delta'])}$~pp), removing causal suberin-protoplasting claims, and "
        r"resolving MLP Integrated Gradients residuals via $\alpha=t^4$ 256-point Gauss--Legendre quadrature ($\mathrm{P95}: 0.6722 "
        r"\rightarrow 2.17\times 10^{-15}$ across $4,879$ cells and $487,900$ real-reference paths, updating enrichment from $6/12$ to "
        r"$7/12$)---and lock a public preregistration (PROTOCOL\_v2\_EXPANSION\_v1.0\_PREREG\_EN.md) for prospective $K=9$ "
        r"evaluation with zero prior outer evaluations on the five expansion studies.\end{quote}"
    )

    # Section 1
    a(r"\section{Introduction and Related Work}")
    a(
        r"Cross-laboratory deployment of plant single-cell RNA-seq classifiers confronts simultaneous shifts in protoplast dissociation, "
        r"developmental zone sampling, reporter lines, sequencing depth, and reference annotation granularity "
        r"\cite{Denyer2019,Shahan2022,He2024,Eekhout2026}. Although supervised classifiers and foundation models score above $0.90$ "
        r"Macro-F1 on within-study splits \cite{Abdelaal2019,Lu2026}, recent ICLR~2026 benchmarking of plant scRNA-seq foundation models "
        r"under cross-domain experimental shift highlights substantial vulnerability to unseen laboratory protocols \cite{ICLR2026PlantFM}. "
        r"Operational reliability requires more than closed-set top-1 accuracy (\textbf{RQ1}): laboratories automating acceptance at "
        r"a target coverage such as $90\%$ need transferable probability calibration and thresholds (\textbf{RQ2}) "
        r"\cite{Guo2017,Yu2022,Jones2021,Rabanser2025}, effective abstention when an unseen study contains unmodeled cell types "
        r"(\textbf{RQ3}) \cite{Khatri2022,Corbetta2024,LopezDeCastro2025}, and auditability against independent non-clustering reference "
        r"labels and technical confounders (\textbf{RQ4}) \cite{Li2016,Gifford2008}."
    )
    a("")
    a(
        r"This v2 report unifies our retained \texttt{v1.2.1} closed-set classification and calibration benchmark (\textbf{RQ1--RQ2}) "
        r"with a comprehensive cross-study unseen-tissue rejection and confounding diagnosis (\textbf{RQ3--RQ4}), three explicit "
        r"corrections to \texttt{v1.2.1} (single-category $B/C/D$ HVG decomposition with HVG-matched controls, descriptive-only suberin "
        r"reporting, and converged $\alpha=t^4$ 256-point Gauss--Legendre Integrated Gradients across $487,900$ real-reference paths), "
        r"and a cryptographically locked public preregistration (\texttt{v1.0}) for prospective $K=9$ validation."
    )

    # Section 2
    a(r"\section{Diagnostic Cohort (K = 4), Provenance, and Split Design}")
    a(
        r"Auditing five candidate \textit{A.\ thaliana} root studies in scPlantDB \cite{He2024} excluded perturbation-only "
        r"\texttt{SRP330542} \cite{Graeff2021} ($0$ untreated wild-type controls). Across the four eligible studies "
        r"(\texttt{SRP171040} \cite{Ryu2019}, \texttt{SRP173393} \cite{Denyer2019}, \texttt{SRP182008} \cite{Zhang2019}, "
        r"\texttt{SRP235541} \cite{Wendrich2020}; $9$ Col-0 wild-type/reporter libraries across $19$ runs), $88,520$ H5AD rows were "
        r"deduplicated ($13,116$ consistent duplicates collapsed; $316$ conflicting rows removed) and filtered ($14,764$ mutant rows "
        r"excluded) to $60,324$ QC-passing cells ($\geq 200$ detected genes, $>0$ UMI) on $32,241$ shared TAIR10/Araport11 AGI loci "
        r"(Figure~\ref{fig:fig1}a, Table~\ref{tab:cohort}): \textbf{52,384 closed-set cells} across six root tissues (\texttt{Columella}, "
        r"\texttt{Cortex}, \texttt{Endodermis} [$4,879$], \texttt{Epidermis}, \texttt{LRC}, \texttt{Stele}) and \textbf{7,940 "
        r"outside-closed-set cells} ($3,584$ cell-cycle phase, $1,795$ \texttt{Meristematic cell}, $1,393$ \texttt{Unknow}, $911$ "
        r"unresolved parent \texttt{Root cap}, and $257$ \texttt{Stem cell niche}). Because $96.8\%$ of those $7,940$ cells represent "
        r"cell-cycle/progenitor states, unassigned clusters, or parent \texttt{Root cap} annotations subsuming \texttt{Columella}/\texttt{LRC}, "
        r"they cannot evaluate true unseen-tissue rejection. For the 6-locus suberin-associated Endodermis panel (\texttt{AT3G11430}, "
        r"\texttt{AT5G58860}, \texttt{AT5G41040}, \texttt{AT5G22500}, \texttt{AT3G44540}, \texttt{AT3G44550} \cite{SerraGeldner2022}; "
        r"$\geq 2/6$ detected), descriptive counts were $3, 0, 84, 3$ (Supplementary Figure~\ref{fig:figs2}); subgroup modeling was not "
        r"pursued ($<3$ studies with $\geq 50$ cells), and no causal protoplasting claim is inferred from these counts."
    )

    # Table 1
    a(r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4.2pt}")
    a(r"\caption{Four-study ($K=4$) diagnostic \textit{A.\ thaliana} root cohort summary across $32,241$ shared TAIR10/Araport11 AGI loci.}")
    a(r"\label{tab:cohort}")
    a(r"\begin{tabular}{@{}llrrrrrr@{}}\toprule")
    a(r"Study & Publication & H5AD rows & Closed $n$ & Outside $n$ & Endodermis ($\%$) & LODO train $N$ & Suberin $\geq 2/6$ ($+/-$) \\\midrule")
    for r in d["t1_rows"]:
        a(
            f"{r['study']} & {tex_escape(r['author'])} & {r['h5ad']} & {r['closed']} & {r['outside']} & "
            f"{r['endo_n']} ({tex_escape(r['endo_pct'])}) & {r['lodo_train']} & {tex_escape(r['suberin'])} \\\\"
        )
    a(r"\midrule\textbf{Total} & \textbf{$K=4$ studies} & \textbf{88,520} & \textbf{52,384} & \textbf{7,940} & \textbf{4,879 (9.3\%)} & \textbf{33 + 24 splits} & \textbf{1/4 $\geq 50$ (descr.)} \\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Fig 1
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.95\textwidth]{../figures/fig1_cohort_splits.pdf}")
    a(
        r"\caption{\textbf{Diagnostic cohort filtering, parallel closed/outside partition, tissue composition, and LODO split sizes.} "
        r"\textbf{(a)} Record deduplication and filtering from $88,520$ H5AD rows to $52,384$ closed-set and $7,940$ outside-closed-set cells. "
        r"\textbf{(b)} Six-tissue closed-set mix and Endodermis counts. "
        r"\textbf{(c)} Outer-LODO training vs.\ held-out validation sizes (minimum $1,306$ training Endodermis cells across all $33$ closed splits).}"
    )
    a(r"\label{fig:fig1}\end{figure}")

    # Section 3
    a(r"\section{Methods}")
    a(
        r"\textbf{Fold-isolated preprocessing, model provenance, and Welford HVG audit.} Within every split independently, top $2,000$ "
        r"HVGs were selected on training raw integer counts via Seurat~v3 (\texttt{batch\_key='study'}), normalized by full-32,241-AGI "
        r"CP10K + \texttt{log1p}, and standardized via training-fitted z-scores clipped to $[-10, +10]$. Retained RQ1--RQ2 summaries "
        r"(Table~\ref{tab:rq12}, Supplementary Tables~\ref{tab:s1}--\ref{tab:s2}) report sealed \texttt{v1.2.1} deterministic GPU weights "
        r"(\texttt{protocol-v1.2.1}: Centroid, L2 LogReg, LightGBM, single-seed MLP P0 [seed \texttt{20261222}], and 3-seed MLP ensemble). "
        r"All \texttt{v2} RQ3--RQ4, positive-control, UMI-thinning, and converged IG analyses use deterministic CPU-retrained weights "
        r"of the \textbf{exact restored \texttt{v1.2.1} 11-tensor \texttt{ResidualMLP}} (\texttt{MLP-11}, $579,462$ parameters on $2,000$ "
        r"HVGs: $[256, 128]$ with \texttt{LayerNorm}, \texttt{SiLU}, \texttt{Dropout(0.2)}, and a bias-free linear skip $256\rightarrow 128$; "
        r"AdamW $\mathrm{lr}=10^{-3}$, weight decay $10^{-4}$, batch size $512$, $30$ epochs), which achieved outer-LODO 6-class "
        r"Macro-F1 of $0.7086, 0.7151, 0.7405, 0.8869$ (equal mean $0.7628$, within $1.0$~pp of original 3-seed GPU intervals in $4/4$ "
        r"studies; \texttt{results/v2/cpu\_sixclass\_acceptance.csv}); a 16-tensor two-layer residual block (\texttt{MLP-16}, mean $0.7580$) "
        r"is disclosed alongside as an architectural-deviation sensitivity control. Auditing cohort sum-of-squares vs.\ Scanpy Welford "
        r"variance across all $100$ training splits (\texttt{hvg\_welford\_boundary\_100splits.csv}) showed $2,000/2,000$ identical HVGs "
        r"in $96/100$ splits and $1$ tie-boundary HVG swap ($1,999/2,000$ shared columns byte-identical) in $4/100$ splits."
    )
    a("")
    a(
        r"\textbf{Leave-one-tissue $\times$ leave-one-study OOD design and dual conventions (RQ3).} Holding out each of $4$ studies and "
        r"$6$ tissues defines $24$ outer rotations ($72$ inner-LODO + $24$ outer = $96$ 5-class fits per model family), ensuring zero "
        r"training or calibration exposure to held-out study $s$ or held-out tissue $t$. Every scorer is reported under both "
        r"\textbf{Matched 90\% known acceptance} (test threshold set at $90.00\%$ known-query acceptance in $(s,t)$) and \textbf{Locked "
        r"inner-LODO deployment} (threshold locked on inner-LODO known out-of-fold scores from the $3$ training studies, tracking "
        r"deployed rejection and known coverage error $\mathrm{MAD} = |c_{\mathrm{dep}} - 0.90|$). Pre-specified primary dual gates "
        r"($5+5$ and $8+2$) combine an inner-LODO L2-normalized 128D penultimate-layer $15$-NN distance veto ($5\%$ or $8\%$) with a "
        r"re-tuned \texttt{MSP-B} threshold targeting $90\%$ combined inner-LODO known acceptance; \textbf{Go} required simultaneously: "
        r"(C1) four-study equal-mean matched-$90\%$ rejection gain $\geq +10.0$~pp over \texttt{MSP-B}, (C2) gain $>0$ in $\geq 3/4$ "
        r"studies, (C3) selective risk $\Delta \leq +1.0$~pp and Endodermis abs.\ gap $\Delta \leq +2.0$~pp, and (C4) deployed "
        r"$\mathrm{MAD} \leq 5.0$~pp. Secondary/exploratory scorers span the $2\times 2$ (\texttt{MLP 128D} vs.\ \texttt{PCA50} $\times$ "
        r"\texttt{Raw} vs.\ \texttt{L2}) grid, regularized Mahalanobis ($\lambda=10^{-2}$), class-conditional conformal sets ($\alpha=0.10$), "
        r"and raw logit/energy/entropy scores."
    )
    a("")
    a(
        r"\textbf{Controls, UMI thinning, multi-source labels (RQ4), converged IG, and controlled ablations.} Without refitting, all "
        r"outer models scored bi-marginal, gene-wise, and within-cell HVG count permutations plus $5,349$ external \textit{A.\ thaliana} "
        r"leaf cells from \texttt{GSE167135} \cite{LopezAnido2021} ($1,938$ \texttt{Mesophyll}, $3,411$ \texttt{Leaf guard cell} across "
        r"deep \texttt{ATML1p} [\texttt{SRX10136411}] and shallow \texttt{TMMp} [\texttt{SRX10136412--14}]), benchmarked against trivial "
        r"\texttt{Detected AGIs}. All $52,384$ known-root cells underwent binomial UMI thinning ($100\%, 50\%, 25\%, 10\%$, plus "
        r"\texttt{ATML1p} [$2,581$], \texttt{TMMp} [$450$], and pooled \texttt{TMMp} [$442$~UMI] target medians) across all cells and "
        r"paired QC-retained ($\geq 200$ genes) subsets. Cell-level \texttt{scPlantDB} labels were audited against \texttt{CellBlaster} "
        r"($48,532$ shared 6-class cells), \texttt{Shahan} \cite{Shahan2022} ($11,002$ cells across $3$ reused libraries), and "
        r"cluster-free FACS-sorted bulk references (\texttt{PRJNA323955} \cite{Li2016}, $39$ libraries + \texttt{GSE7631} \cite{Gifford2008}), "
        r"followed by full $200$-model retraining of \texttt{MLP-11} and \texttt{LightGBM} under FACS labels. For attribution, "
        r"$\alpha = t^4$ power substitution with 256-point composite Gauss--Legendre \texttt{float64} quadrature was evaluated on all "
        r"$4,879$ Endodermis cells from zero baseline and $50$ real training references ($487,900$ paths across \texttt{MLP-11}/\texttt{MLP-16}), "
        r"updating 12-test BH-FDR enrichment against the 6-AGI Shahan panel (\texttt{AT1G16390}, \texttt{AT1G30750}, \texttt{AT3G54220}, "
        r"\texttt{AT4G16270}, \texttt{AT5G46600}, \texttt{AT5G57620}; all genes reported strictly as verified AGI IDs). Single-category "
        r"$B$ ($120$ organelle), $C$ ($246$ ribosomal \cite{Salih2020}), and $D$ ($3,533$ Denyer protoplasting \cite{Denyer2019}) "
        r"deletions were tested against $10$ expression-matched random draws ($756$ fits), $10$ HVG-identity $\times$ expression-bin "
        r"exact-matched draws ($A1$, $120$ fits), and 3-seed paired MLP ($16$ fits)."
    )

    # Section 4.1
    a(r"\section{Results}")
    a(r"\subsection{Retained Closed-Set Baseline (RQ1--RQ2, \texttt{v1.2.1} GPU Provenance)}")
    a(
        r"Across all $20/20$ study-by-model comparisons (Table~\ref{tab:rq12}, Figures~\ref{fig:fig2}--\ref{fig:fig3}, Supplementary "
        r"Table~\ref{tab:s1}; \texttt{v1.2.1} GPU weights), 5-fold random Macro-F1 exceeded LODO Macro-F1 by $+0.105$ (Centroid, "
        r"$0.833 \rightarrow 0.728$) to $+0.191$ (LightGBM, $0.955 \rightarrow 0.764$; MLP P0 $0.940 \rightarrow 0.755$). Errors "
        r"concentrated in bidirectional Columella $\leftrightarrow$ LRC confusion reversing direction between \texttt{SRP171040} "
        r"($78\%$ Columella $\rightarrow$ LRC in MLP P0) and \texttt{SRP173393} ($65\%$ LRC $\rightarrow$ Columella), while Centroid "
        rf"led unseen-study Endodermis F1 (\textbf{{{d['centroid_endo_f1']}}} vs.\ $0.82\text{{--}}0.84$). Under $90\%$-target MSP "
        r"transfer (RQ2, Figures~\ref{fig:fig4}--\ref{fig:fig5}, Supplementary Table~\ref{tab:s2}), selecting thresholds on held-out "
        r"training studies stabilized coverage ($|c-0.90|$ under $A/B/U$: MLP P0 $7.7/2.4/2.2$~pp, LightGBM $15.6/3.4/3.5$~pp; "
        r"$51\text{--}66$ equal-budget swaps), whereas inner-LODO temperature scaling ($B$) improved probability calibration "
        r"(MLP P0 NLL $1.66 \rightarrow 0.79 \rightarrow 0.63$, ECE $0.166 \rightarrow 0.130 \rightarrow 0.075$) without removing "
        r"study-specific Endodermis coverage gaps ($-8.8$ to $+6.5$~pp)."
    )

    # Table 2
    a(r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{3.6pt}")
    a(
        r"\caption{Retained four-study equal-weight ($K=4$) RQ1 classification and RQ2 $90\%$-target threshold transfer "
        r"(\textbf{provenance: \texttt{v1.2.1} deterministic GPU weights, \texttt{protocol-v1.2.1}}; $|c-0.90|$ and $B-A$ deltas in pp).}"
    )
    a(r"\label{tab:rq12}")
    a(r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule")
    a(r"Model (\texttt{v1.2.1} GPU) & Rand F1 & LODO F1 & Drop & Endo AP & $A$ $|c-.9|$ & $B$ $|c-.9|$ & $U$ $|c-.9|$ & $B-A$ gap & $B-A$ risk \\\midrule")
    for r in d["t2_rows"]:
        m_lbl = "MLP P0" if r["model"].startswith("MLP P0") else r["model"]
        a(
            f"{tex_escape(m_lbl)} & {r['f1_r']} & {r['f1_l']} & {tex_escape(r['df1'])} & {r['ap_l']} & "
            f"{r['dev_a']} & {r['dev_b']} & {r['dev_u']} & {tex_escape(r['d_gap'])} & {tex_escape(r['d_risk'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Figs 2-5 (compact placement)
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.92\textwidth]{../figures/fig2_rq1_generalization.pdf}")
    a(r"\caption{\textbf{RQ1 within-study random splits vs.\ unseen-study (LODO) generalization ($K=4$, \texttt{v1.2.1} GPU weights).} \textbf{(a)} Paired Macro-F1. \textbf{(b)} Equal-mean drops and 3-seed MLP span. \textbf{(c)} Unseen-study F1 by cell type.}\label{fig:fig2}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.92\textwidth]{../figures/fig3_confusion_pr.pdf}")
    a(r"\caption{\textbf{Cross-study confusion structure and Endodermis performance (\texttt{v1.2.1} GPU weights).} \textbf{(a)} MLP P0 LODO row-$\%$ confusion matrices (LightGBM in Supplementary Figure~\ref{fig:figs1}). \textbf{(b)} Endodermis LODO vs.\ Random AP. \textbf{(c)} Unseen-study Endodermis F1, precision, and recall.}\label{fig:fig3}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.92\textwidth]{../figures/fig4_calibration_reliability.pdf}")
    a(r"\caption{\textbf{RQ2 cross-study probability calibration across $U$, $A$, and $B$ (\texttt{v1.2.1} GPU weights).} \textbf{(a)} 15-bin MLP P0 reliability diagrams. \textbf{(b)} Four-study equal-mean NLL, 15-bin ECE, and Brier score.}\label{fig:fig4}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.92\textwidth]{../figures/fig5_rq2_selective_transfer.pdf}")
    a(r"\caption{\textbf{RQ2 selective threshold transfer and Endodermis/outside acceptance (\texttt{v1.2.1} GPU weights).} \textbf{(a)} MLP P0 selective risk--coverage trajectories across operating policies. \textbf{(b)} Target deviation and Endodermis gap. \textbf{(c)} Inner-LODO ($B$) Endodermis recall and descriptive $7,940$-cell outside acceptance. \textbf{(d)} Unidirectional $B-A$ expansion vs.\ $90\%$ equal-budget swaps.}\label{fig:fig5}\end{figure}")

    # Section 4.2
    a(r"\subsection{RQ3: Unseen-Tissue Rejection Failure, Dual-Gate No-Go, and Scorer Contrasts}")
    a(
        r"Across all $24$ leave-one-tissue $\times$ leave-one-study rotations on CPU-retrained exact 11-tensor \texttt{ResidualMLP} "
        r"(Table~\ref{tab:ood}, Figure~\ref{fig:fig6}a--b), \texttt{MLP-11 MSP-B} rejected only \textbf{30.66\%} of held-out unseen "
        r"root tissue cells at matched $90\%$ known acceptance (\textbf{69.34\%} misaccepted; locked deployment rejection \textbf{26.09\%} "
        r"at \textbf{91.46\%} known acceptance, $\mathrm{MAD}=2.40$~pp). Pre-specified L2-kNN + MSP dual gates $5+5$ and $8+2$ "
        r"improved matched rejection by only \textbf{+1.07~pp} and \textbf{+2.84~pp} ($4/4$ studies positive, deployed $\mathrm{MAD} = "
        r"2.32/2.35$~pp), falling well short of the $+10.0$~pp Go threshold (\textbf{No-Go}; 16-tensor sensitivity control: $+0.46$ "
        r"and $+1.58$~pp). Secondary \texttt{MLP-11 Mahalanobis} reached $45.42\%$ matched rejection ($+14.77$~pp) but shrank under "
        r"locked deployment to $34.63\%$ ($+8.53$~pp as known acceptance drifted to $92.91\%$) while widening matched Endodermis "
        r"absolute coverage gap by $+2.32 > 2.0$~pp, and therefore cannot be retroactively promoted. Across the $2\times 2$ distance "
        r"grid (Figure~\ref{fig:fig6}c, Supplementary Table~\ref{tab:s3}), maximum dual-gate matched gain was $+3.87$~pp "
        r"(\texttt{MLP 128D Raw 8+2}), while \texttt{PCA50} gates degraded under deployment ($16.45\%$ Raw / $16.15\%$ L2; "
        r"$-3.86/-9.26$~pp on LightGBM). Class-conditional conformal sets ($\alpha=0.10$) produced only $0.10\%\text{--}1.41\%$ empty "
        r"sets on unseen tissues, and locking $1 - \max_c p_c$ at $90\%$ gained $+2.83$~pp matched but lost $-3.29$~pp deployed on "
        r"\texttt{MLP-11}. Rejection was higher on the $4$ ontogenetically distinct lineages than on the \texttt{Columella}/\texttt{LRC} "
        r"pair ($34.05\%$ vs.\ $23.86\%$ on \texttt{MLP-11 MSP-B}; Figure~\ref{fig:fig6}d), with misaccepted \texttt{Columella} routing "
        r"to \texttt{LRC} and \texttt{Cortex}/\texttt{Endodermis} routing to adjacent ground tissues."
    )

    # Table 3
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.9pt}")
    a(
        r"\caption{Cross-study leave-one-tissue $\times$ leave-one-study ($24$ rotations) unseen-root-tissue rejection under "
        r"\textbf{Matched 90\%} and \textbf{Locked inner-LODO Deployment} conventions (\textbf{provenance: \texttt{v2} CPU-retrained weights}). "
        r"*Secondary score (not promoted: deployment shrinkage + $+2.32$~pp Endodermis gap). **Exploratory lead locked for $K=9$ preregistration.}"
    )
    a(r"\label{tab:ood}")
    a(r"\begin{tabular}{@{}llrrrrrrrl@{}}\toprule")
    a(r"Model \& Scorer & Role & AUROC & Match Rej\% & $\Delta$ Own & $\Delta$ MLP11 & Dep Cov\% & MAD & Dep Rej\% & Status \\\midrule")
    for r in d["t3_rows"]:
        a(
            f"{tex_escape(r['scorer'])} & {tex_escape(r['role'])} & {r['auroc']} & {r['m_rej']} & "
            f"{tex_escape(r['gain_same'])} & {tex_escape(r['gain_mlp11'])} & {r['d_cov']} & "
            f"{r['d_mad']} & {r['d_rej']} & {tex_escape(r['verdict'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Fig 6
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.93\textwidth]{../figures/fig6_ood_rejection_benchmark.pdf}")
    a(
        r"\caption{\textbf{RQ3 cross-study unseen-root-tissue OOD rejection benchmark ($24$ rotations, \texttt{v2} CPU weights).} "
        r"\textbf{(a)} Pre-specified dual-gate matched-$90\%$ gains vs.\ $+10.0$~pp Go threshold (No-Go). "
        r"\textbf{(b)} Dual-convention Matched-$90\%$ vs.\ Locked-deployment rejection and deployed known coverage $c$. "
        r"\textbf{(c)} $2\times 2$ (\texttt{MLP 128D} vs.\ \texttt{PCA50} $\times$ \texttt{Raw} vs.\ \texttt{L2}) ablation on \texttt{MLP-11}. "
        r"\textbf{(d)} Held-out tissue and $4+2$ subgroup rejection.}"
    )
    a(r"\label{fig:fig6}\end{figure}")

    # Section 4.3
    a(r"\subsection{Positive Controls, \texttt{GSE167135} Leaf Depth Confounding, and Known-Root UMI Thinning}")
    a(
        r"On bi-marginal count permutations preserving exact cell and gene integer marginals (Table~\ref{tab:controls}, "
        r"Figure~\ref{fig:fig7}a), \texttt{MLP-11 MSP-B} rejected only $30.90\% / 26.15\%$ (virtually no higher than real unseen root "
        r"tissue at $30.66\% / 26.09\%$), rising only under within-cell HVG shuffling ($49.99\% / 43.03\%$). On $5,349$ external "
        r"\texttt{GSE167135} leaf cells \cite{LopezAnido2021}, \texttt{MLP-11 MSP-B} rejected $28.16\% / 23.84\%$ (\texttt{Mesophyll}) "
        r"and $48.78\% / 41.52\%$ (\texttt{Leaf guard cell}), compared with $57.40\% / 57.38\%$ and $82.34\% / 83.71\%$ for "
        r"\texttt{LightGBM MSP-B} and $89.15\% / 89.01\%$ and $93.72\% / 92.91\%$ for \texttt{LightGBM -max(raw\_logits)}. "
        r"\textbf{Depth-confounding warning:} the trivial \texttt{Detected AGIs} scorer alone rejected \textbf{58.37\% matched / "
        r"58.27\% deployed} of leaf guard cells, driven by the sequencing-depth gulf between deep \texttt{ATML1p} (\texttt{SRX10136411}, "
        r"$2.90\%$ deployed guard rejection, median $5,409$ guard / $2,628$ mesophyll~UMI) and three shallow \texttt{TMMp} replicates (\texttt{SRX10136412--14}, "
        r"$92.71\%\text{--}96.42\%$, median $473\text{--}510$ guard / $406\text{--}475$ mesophyll~UMI; Figure~\ref{fig:fig7}b, Supplementary Table~\ref{tab:s4}), keeping "
        r"study, platform, reporter, and organ inseparable and exploratory."
    )
    a("")
    a(
        r"Binomial UMI thinning of all $52,384$ known-root cells (Table~\ref{tab:thinning}, Figure~\ref{fig:fig7}c) demonstrated that "
        r"\texttt{LightGBM} \texttt{-max(raw\_\allowbreak logits)} suffers \textbf{+20.91~pp} deployed false-rejection drift at $10\%$ UMI (\textbf{+7.22~pp} "
        r"on paired QC-retained $\geq 200$-gene cells; \texttt{MLP-11 MSP-B}: $+5.15 / +2.51$~pp); yet at \texttt{TMMp} mesophyll median "
        r"depth ($450$~UMI, and pooled empirical $442$~UMI), thinned root rejection was \textbf{19.47\%} and \textbf{19.63\%}---"
        r"\textbf{72.85~pp below} same-depth \texttt{TMMp} leaf mesophyll (\textbf{92.31\%})---showing that leaf rejection exceeds "
        r"depth loss alone while confirming the depth sensitivity of raw max-logits."
    )

    a("")
    # Tables 4 & 5
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.2pt}")
    a(r"\caption{Synthetic permutations and external \texttt{GSE167135} leaf test reported as \textbf{Matched 90\% / Locked Deployment (\%)} rejection rates.}")
    a(r"\label{tab:controls}")
    a(r"\begin{tabular}{@{}lrrrrrr@{}}\toprule")
    a(r"Model \& Scorer & Held Root & Bi-marg.\ Perm & Gene Perm & Cell Perm & Leaf Mesophyll & Leaf Guard Cell \\\midrule")
    for r in d["t4_rows"]:
        a(f"{tex_escape(r['scorer'])} & {r['root']} & {r['joint']} & {r['col']} & {r['cell']} & {r['meso']} & {r['guard']} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.8pt}")
    a(r"\caption{Known-root binomial UMI thinning ($52,384$ cells): deployed false-rejection rate and paired drift ($\Delta$~pp vs.\ unthinned baseline).}")
    a(r"\label{tab:thinning}")
    a(r"\begin{tabular}{@{}lrrrrr@{}}\toprule")
    a(r"Thinning Level & $<200$ AGI Fail & MLP-11 MSP-B All & MLP-11 QC$\geq 200$ & LGBM max-logit All & LGBM QC$\geq 200$ \\\midrule")
    for r in d["t5_rows"]:
        a(
            f"{tex_escape(r['level'])} & {tex_escape(r['qc_fail'])} & {tex_escape(r['mlp_all'])} & "
            f"{tex_escape(r['mlp_ret'])} & {tex_escape(r['lgb_all'])} & {tex_escape(r['lgb_ret'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Fig 7
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.93\textwidth]{../figures/fig7_controls_depth_labels.pdf}")
    a(
        r"\caption{\textbf{Positive controls, \texttt{GSE167135} library depth confounding, known-root UMI thinning, and label-source audit.} "
        r"\textbf{(a)} Permutations and \texttt{GSE167135} leaf rejection (bars: deployed; open dots: matched $90\%$). "
        r"\textbf{(b)} \texttt{ATML1p} vs.\ \texttt{TMMp} library depth confounding. "
        r"\textbf{(c)} Known-root binomial UMI thinning ($100\%\rightarrow 10\%$ and $450/442$~UMI vs.\ $92.31\%$ \texttt{TMMp} leaf mesophyll). "
        r"\textbf{(d)} Multi-source 6-class concordance ($\kappa$) and $200$-model FACS retraining sensitivity.}"
    )
    a(r"\label{fig:fig7}\end{figure}")

    # Section 4.4
    a(r"\subsection{RQ4: Multi-Source Label Audit and 200-Model FACS Retraining Sensitivity}")
    a(
        r"Auditing \texttt{scPlantDB} against three external annotation sources (Table~\ref{tab:labels}, Figure~\ref{fig:fig7}d) "
        r"established that \texttt{CellBlaster} is \textbf{100.00\% identical ($\kappa=1.000$)} on all $48,532$ shared closed-set "
        r"cells (shared upstream provenance), \texttt{Shahan} \cite{Shahan2022} agrees on \textbf{87.75\% ($\kappa=0.845$)} of $11,002$ "
        r"shared cells across three reused libraries (skewed toward high depth: matched median $11,205.5$ vs.\ unmatched $1,533$~UMI), "
        r"and independent cluster-free FACS-sorted references (\texttt{PRJNA323955} \cite{Li2016} + \texttt{GSE7631} \cite{Gifford2008}) "
        r"agree on \textbf{60.42\% ($\kappa=0.524$)} across all $52,384$ cells ($58.02\%$ \texttt{scPlantDB Columella} $\rightarrow$ "
        r"\texttt{FACS LRC}). Complete $200$-model retraining under FACS labels yielded closed-set LODO Macro-F1 of $0.854$ (\texttt{MLP-11}) "
        r"and $0.879$ (\texttt{LightGBM}), kept \texttt{MLP-11} dual gates \textbf{No-Go} ($+1.94 / +3.75$~pp), and preserved "
        r"\texttt{LightGBM -max(raw\_logits)}'s matched rejection advantage (\textbf{+13.59~pp}, $4/4$ studies positive, $+12.33$ to "
        r"$+14.81$~pp, risk $-1.17$~pp, Endodermis gap $+0.01$~pp) while raising its deployed known-acceptance MAD to \textbf{7.86~pp} "
        r"($>5.0$~pp limit)."
    )

    # Table 6
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.8pt}")
    a(r"\caption{Multi-source 6-class label concordance against \texttt{scPlantDB} and $200$-model independent FACS retraining sensitivity.}")
    a(r"\label{tab:labels}")
    a(r"\begin{tabular}{@{}lrrrrrll@{}}\toprule")
    a(r"Label Source \& Weights & $n$ & Agree\% & $\kappa$ & MLP11 & LGBM & Match-90\% $\Delta$ vs.\ MLP11 MSP-B & Dep.\ MAD \\\midrule")
    a(r"\texttt{scPlantDB} (base CPU) & 52,384 & 100.00 & 1.000 & 0.763 & 0.763 & MLP $8+2$: $+2.84$; LGBM: $+23.51$~pp & $2.35 / 3.01$~pp \\")
    a(r"\texttt{CellBlaster} (shared) & 48,532 & 100.00 & 1.000 & 0.769 & 0.768 & Identical on shared 6-class cells & Non-indep. \\")
    a(r"\texttt{Shahan} (3 libs) & 11,002 & 87.75 & 0.845 & 0.755 & 0.768 & Subset fixed-weight check ($K=2$) & High-UMI \\")
    a(r"FACS (fixed \texttt{scPlantDB}) & 52,384 & 60.42 & 0.524 & 0.554 & 0.554 & MLP $5+5/8+2$: $+0.61/+1.81$; LGBM $+16.13$ & $2.81 / 5.47$~pp \\")
    a(r"\textbf{FACS (200-fit retrain)} & \textbf{52,384} & \textbf{60.42} & \textbf{0.524} & \textbf{0.854} & \textbf{0.879} & \textbf{MLP $5+5/8+2$: $+1.94/+3.75$; LGBM $+13.59$} & \textbf{$5.34 / 7.86$~pp} \\")
    a(r"\bottomrule\end{tabular}\end{table}")

    # Section 4.5
    a(r"\subsection{Corrections to \texttt{v1.2.1}: Gene Ablation Decomposition and Converged MLP Attribution}")
    a(
        r"\textbf{Correction 1: $B \cup C \cup D$ HVG decomposition and HVG-matched controls (Table~\ref{tab:ablation}, Figure~\ref{fig:fig8}c--d).} "
        r"Across all $33$ \texttt{v1.2.1} partitions (\texttt{ablation\_hvg\_hits\_33splits.csv}), $B$ ($120$ organelle loci) hit "
        r"\textbf{0 HVGs in 33/33 splits}, $C$ ($246$ ribosomal loci) hit \textbf{0--27 HVGs} ($1, 17, 20, 17$ on outer LODO folds), "
        r"and $D$ ($3,533$ Denyer protoplasting loci) hit \textbf{460--597 HVGs} ($554, 496, 490, 540$), correcting our \texttt{v1.2.1} "
        r"statement that the joint ablation could not be attributed to a single category. Across single-panel $B/C/D$ deletions "
        r"($756$ fits), $10$ HVG-identity $\times$ expression-bin exact-matched random draws ($A1$, $120$ fits), and 3-seed paired MLP "
        r"($16$ fits), deleting $D$ beat all $10/10$ HVG-matched random deletions ($+1.48/+1.15/+0.94$~pp; rank $1/11$ in every model), "
        rf"yet relative to the unablated \texttt{{full}} baseline, LogReg ($-0.91$~pp) and MLP ($-0.41$~pp primary seed; \textbf{{{tex_escape(d['mlp_3s_delta'])}~pp}} "
        r"3-seed study-equal mean, $2$ up / $2$ down) still declined while LightGBM gained $+0.41$~pp ($2/4$ studies beating both "
        r"\texttt{full} and matched random mean). Thus, \textbf{we find no consistent evidence that deleting group-$D$ genes improves "
        r"cross-study closed-set generalization over the full-gene baseline}."
    )
    a("")

    # Table 7
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.4pt}")
    a(r"\caption{Single-category $B/C/D$ LODO Macro-F1 ablations ($756$ fits) and $A1$ training-HVG-matched random controls ($120$ fits; deltas in pp).}")
    a(r"\label{tab:ablation}")
    a(r"\begin{tabular}{@{}lrrrrrll@{}}\toprule")
    a(r"Model ($K=4$ LODO) & Full & Del $B$ $\Delta$ & Del $C$ $\Delta$ & Del $D$ $\Delta$ & $A1$ Rand & $D - A1$ (Rank) & $D > \mathrm{Full}\land A1$ \\\midrule")
    for r in d["t7_rows"]:
        a(
            f"{tex_escape(r['model'])} & {r['full']} & {tex_escape(r['del_b'])} & {tex_escape(r['del_c'])} & "
            f"{tex_escape(r['del_d'])} & {tex_escape(r['a1_rand'])} & {tex_escape(r['d_vs_a1'])} & {tex_escape(r['both_pos'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")
    a("")

    a(
        r"\textbf{Correction 2: Converged $\alpha=t^4$ 256-point Gauss--Legendre IG and updated marker enrichment (Figure~\ref{fig:fig8}a--b, "
        r"Supplementary Tables~\ref{tab:s5}--\ref{tab:s6}).} Along zero-baseline paths, $\alpha \leq 0.01$ carried a median \textbf{71.53\%} "
        r"of total Endodermis-logit variation across all $4,879$ Endodermis cells due to early \texttt{LayerNorm} rescaling. Applying "
        r"$\alpha = t^4$ + 256-point Gauss--Legendre \texttt{float64} quadrature reduced \texttt{MLP-11} protocol relative residual P95 "
        r"from \textbf{0.6722} ($3,814/4,879$ cells $\geq 5\%$) to \textbf{$2.17\times 10^{-15}$} ($0/4,879$ cells $\geq 5\%$; native "
        r"\texttt{float32} endpoint check \textbf{$3.81\times 10^{-7}$}; \texttt{MLP-16} P95 $1.89\times 10^{-13}$). Across \textbf{487,900 "
        r"real training-cell reference paths} ($243,950$ per MLP architecture), early $\alpha \leq 0.01$ variation share dropped to "
        r"\textbf{0.39\%} (\texttt{MLP-11} path P95 $9.52\times 10^{-16}$), with four-study equal-union ($2,494$ HVGs) zero- vs.\ "
        r"real-reference Spearman $\rho =$ \textbf{0.915} (absolute) and \textbf{0.601} (signed mean) and \textbf{40/50} Top-50 "
        r"overlap ($\mathrm{Jaccard}=0.667$). Reconciled 12-test BH-FDR enrichment (Supplementary Table~\ref{tab:s6}) updated "
        r"\texttt{SRP171040} \texttt{MLP-11} from un-converged 64-step $1/50$ (\texttt{AT1G16390}, $p=0.0964, q=0.129$, No) to "
        r"\textbf{2/50 (\texttt{AT1G16390, AT5G57620}, $p=0.00356, q=0.00610 \leq 0.05$, Yes)} under both converged zero-baseline and "
        r"50-real-reference IG (\texttt{SRP182008}: $0/50$ zero vs.\ $1/50$ [\texttt{AT5G57620}, $p=0.119, q=0.119$, No] on 50-real-ref), "
        r"raising significant tests from \textbf{6/12 to 7/12}. Numerical conservation and baseline stability do not imply biological causality."
    )

    # Fig 8
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.83\textwidth]{../figures/fig8_ig_ablation_corrections.pdf}")
    a(
        r"\caption{\textbf{Methodological corrections to \texttt{v1.2.1}: converged MLP Integrated Gradients and single-category $B/C/D$ ablations.} "
        r"\textbf{(a)} \texttt{MLP-11} IG relative completeness residuals across quadrature rules ($n=4,879$ cells and $243,950$ real paths). "
        r"\textbf{(b)} Zero vs.\ 50-real-reference ranking concordance ($487,900$ paths across MLPs) and reconciled $7/12$ enrichment. "
        r"\textbf{(c)} $B/C/D$ HVG replacement counts across all $33$ splits ($B=0$, $C=0\text{--}27$, $D=460\text{--}597$). "
        r"\textbf{(d)} Single-panel $B/C/D$ Macro-F1 deltas, $A1$ HVG-matched random controls ($10\times$), and 3-seed MLP ($-0.26$~pp).}"
    )
    a(r"\label{fig:fig8}\end{figure}")

    # Section 5 & 6
    a(r"\section{Discussion, Limitations, and Locked K = 9 Public Preregistration}")
    a(
        r"Across RQ1--RQ4, plant single-cell annotation degrades progressively from closed-set cross-study classification ($0.73\text{--}0.76$ "
        r"Macro-F1, where held-out-study threshold selection stabilizes $90\%$ coverage and temperature scaling improves NLL/ECE) to "
        r"unseen-tissue OOD deployment, where calibrated \texttt{MLP-11 MSP-B} misaccepts $69.34\%$ of unseen-lineage cells and "
        r"penultimate-layer L2-kNN dual gates fail (\textbf{No-Go}, $+1.07 / +2.84$~pp). Four boundaries govern interpretation: "
        r"(1) effective replication on the diagnostic cohort is $K=4$ studies; (2) \texttt{CellBlaster} shares $100.00\%$ provenance "
        r"with \texttt{scPlantDB}, whereas cluster-free FACS projections agree at $60.42\%$ ($\kappa=0.524$), reflecting root-cap "
        r"boundary ambiguity; (3) \texttt{GSE167135} leaf rejection is confounded by within-study \texttt{ATML1p}/\texttt{TMMp} library "
        r"depth ($58.27\%$ guard-cell rejection from \texttt{Detected AGIs} alone), and sparse suberin counts ($3/0/84/3$) are purely "
        r"descriptive; and (4) converged attributions establish numerical path fidelity, not biological causality."
    )
    def break_hex(h: str) -> str:
        return r"{\allowbreak}".join(f"\\texttt{{{h[i:i+8]}}}" for i in range(0, len(h), 8))

    a("")
    a(
        r"\textbf{Prospective $K=9$ study-expansion preregistration (\texttt{v1.0}).} Because \texttt{LightGBM -max(raw\_logits)} was "
        r"identified during exploratory post-No-Go screening on $S_{\mathrm{old}}$ ($K=4$) and exhibits real depth/FACS-deployment drift "
        r"($+20.91$~pp at $10\%$ UMI; $7.86$~pp FACS deployment MAD), we lock a formal prospective preregistration in "
        r"\texttt{preregistration/PROTOCOL\_v2\_EXPANSION\_v1.0\_PREREG\_EN.md} (SHA-256: "
        + break_hex(ctx["prereg_md_sha"])
        + r") and \texttt{preregistration/RootCellAI\_v2\_PREREG\_v1.0\_EN.zip} (SHA-256: "
        + break_hex(ctx["prereg_zip_sha"])
        + r") testing frozen "
        r"\texttt{LightGBM -max(raw\_logits)} (zero post-hoc logit normalization) against frozen \texttt{MLP-11 MSP-B} trained on $8$ "
        r"studies and evaluated across five untouched scPlantDB root studies ($S_{\mathrm{new}}$: \texttt{SRP166333} \cite{JeanBaptiste2019}, "
        r"\texttt{SRP169576} \cite{Shulse2019}, \texttt{SRP267870} \cite{Shahan2022}, \texttt{SRP285817} \cite{Gala2021}, "
        r"\texttt{SRP394711} \cite{Nolan2023}; $31$ libraries, $208,755$ six-class cells, $28$ primary rotations, $23$ Endodermis-applicable "
        r"rotations; $K=9$ total $261,139$ cells on $31,910$ shared AGI loci). \textbf{As of publication, outer-fold fits and metric "
        r"evaluations on $S_{\mathrm{new}}$ equal strictly zero ($0$).} Confirmatory success requires all four gates simultaneously on "
        r"$S_{\mathrm{new}}$: matched-$90\%$ rejection gain $\geq +10.0$~pp, positive gain in $\geq 4/5$ $S_{\mathrm{new}}$ studies, "
        r"selective risk $\Delta \leq +1.0$~pp and Endodermis abs.\ gap $\Delta \leq +2.0$~pp, and locked inner-LODO ($7$-fold) deployed "
        r"known-acceptance $\mathrm{MAD} \leq 5.0$~pp, unlocked only after passing the Target-Host Bitwise Parity Gate ($53/53$ "
        r"\texttt{AB/BA} arrays \texttt{bitwise\_equal == True} on \texttt{SRP171040} $\leftrightarrow$ \texttt{SRP173393} blind run on "
        r"the single-process \texttt{AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop GPU} execution host)."
    )

    a(r"\section{Reproducibility, Data Availability, and Governance}")
    a(
        r"Raw/harmonized expression matrices and cell-level labels remain governed by original study and scPlantDB academic terms "
        r"\cite{He2024} and are \textbf{not redistributed} (\texttt{DATA.md}, \texttt{LICENSE}). From published aggregate CSV summaries "
        r"(\texttt{results/gate0..gate4/}, \texttt{results/v2/}) and \texttt{preregistration/}, this repository directly reproduces "
        r"stdlib release/preregistration verification (\texttt{python -B scripts/check\_release.py}), all $30$ figure files "
        r"(\texttt{python -B scripts/make\_figures.py}), deterministic report compilation (\texttt{python -B scripts/build\_report.py}), "
        r"and synthetic unit tests (\texttt{python -B -m pytest tests}). Full SHA-256 digests: protocol "
        + break_hex(ctx["prereg_md_sha"])
        + r"; archive "
        + break_hex(ctx["prereg_zip_sha"])
        + r"."
    )

    # References
    a(r"\clearpage")
    a(r"\phantomsection\addcontentsline{toc}{section}{References}")
    a(r"\begin{thebibliography}{99}\small\setlength{\itemsep}{1.8pt}")
    for key, ref_txt in REFERENCES:
        a(rf"\bibitem{{{key}}} {tex_escape(ref_txt)}")
    a(r"\end{thebibliography}")

    # Appendix
    a(r"\clearpage")
    a(r"\appendix")
    a(r"\renewcommand{\thetable}{S\arabic{table}}\setcounter{table}{0}")
    a(r"\renewcommand{\thefigure}{S\arabic{figure}}\setcounter{figure}{0}")
    a(r"\section{Supplementary Figures and Tables}")

    # Fig S1 & S2
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.90\textwidth]{../figures/figS1_lgbm_confusion.pdf}")
    a(r"\caption{\textbf{LightGBM four-study LODO row-normalized confusion matrices ($\%$, \texttt{v1.2.1} GPU provenance).} Companion to Figure~\ref{fig:fig3}a.}\label{fig:figs1}\end{figure}")

    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.62\textwidth]{../figures/figS2_suberin_subgroup.pdf}")
    a(r"\caption{\textbf{Descriptive 6-locus suberin-panel Endodermis counts ($\geq 2$ of $6$ loci detected).} Only $1/4$ studies reached the $50$-cell per-study support floor; reported descriptively without causal protoplasting inference.}\label{fig:figs2}\end{figure}")

    # Table S1
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.2pt}")
    a(r"\caption{Closed-set Random vs.\ LODO classification metrics (\texttt{results/gate2/classification/study.csv}, \textbf{provenance: \texttt{v1.2.1} GPU weights}).}\label{tab:s1}")
    a(r"\begin{tabular}{@{}llrrrrrrrrr@{}}\toprule")
    a(r"Scope & Model & Rand F1 & LODO F1 & Drop & Rand BA & LODO BA & Rand MCC & LODO MCC & Rand AP & LODO AP \\\midrule")
    for scope in (*STUDIES, "equal_mean", "pooled"):
        for m_key in ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_20261223", "mlp_20261224", "mlp_ens"):
            r = d["g2_s"][(scope, m_key)]
            m_lbl = "MLP P0" if m_key == "mlp_20261222" else MODEL_DISPLAY[m_key]
            a(
                f"{tex_escape(scope)} & {tex_escape(m_lbl)} & {fmt(r['random_f1'], 3)} & "
                f"{fmt(r['lodo_f1'], 3)} & {tex_escape(fmt(r['delta_f1'], 3, signed=True))} & {fmt(r['random_ba'], 3)} & "
                f"{fmt(r['lodo_ba'], 3)} & {fmt(r['random_mcc'], 3)} & {fmt(r['lodo_mcc'], 3)} & "
                f"{fmt(r['random_ap'], 3)} & {fmt(r['lodo_ap'], 3)} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S2
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{2.8pt}")
    a(r"\caption{Four-study equal-weight calibration and $90\%$-target threshold-transfer metrics across $U$, $A$, and $B$ (\texttt{results/gate3/summary.csv}, \textbf{provenance: \texttt{v1.2.1} GPU weights}).}\label{tab:s2}")
    a(r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}\toprule")
    a(r"Model & St & $T$ & $\tau$ & NLL & Brier & ECE & AURC & $c$ & $|c-.9|$ & Risk & $C_{\mathrm{endo}}$ & Gap & $R_{\mathrm{endo}}$ \\\midrule")
    for m_key in ("logreg", "lgbm", "mlp_20261222", "mlp_ens"):
        m_lbl = "MLP P0" if m_key == "mlp_20261222" else MODEL_DISPLAY[m_key]
        for st_code in ("U", "A", "B"):
            def _g3v(tbl: str, met: str, pol: str = "") -> float:
                crit = {"table": tbl, "model": m_key, "state": st_code, "metric": met}
                if pol:
                    crit["policy"] = pol
                return float(find_one(ctx["g3_sum"], f"{m_key} {st_code} {met}", **crit)["mean"])

            a(
                f"{tex_escape(m_lbl)} & {st_code} & {_g3v('calibration', 'T'):.2f} & {_g3v('calibration', 'tau'):.2f} & "
                f"{_g3v('calibration', 'nll'):.2f} & {_g3v('calibration', 'brier'):.2f} & {_g3v('calibration', 'ece'):.3f} & "
                f"{_g3v('calibration', 'aurc'):.3f} & {_g3v('selective', 'c', 'locked'):.3f} & "
                f"{fmt_pp(_g3v('selective', 'deviation', 'locked'))} & {_g3v('selective', 'risk', 'locked'):.3f} & "
                f"{_g3v('selective', 'C_endo', 'locked'):.3f} & "
                f"{tex_escape(fmt_pp(_g3v('selective', 'gap', 'locked'), signed=True))} & "
                f"{_g3v('selective', 'R_endo', 'locked'):.3f} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S3: 2x2 Distance Grid
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.4pt}")
    a(r"\caption{Complete $2\times 2$ (\texttt{MLP 128D} vs.\ \texttt{PCA50} $\times$ \texttt{Raw} vs.\ \texttt{L2}) kNN and dual-gate ablation (\texttt{results/v2/ood\_distance\_grid\_means.csv}, \texttt{v2} CPU provenance).}\label{tab:s3}")
    a(r"\begin{tabular}{@{}lllrrrrrr@{}}\toprule")
    a(r"Model & View & Budget & AUROC & Match Rej\% & Match $\Delta$ (pp) & Dep Cov\% & Dep Rej\% & Dep $\Delta$ (pp) \\\midrule")
    for r in ctx["v2_grid"]:
        if r["axis"] == "study_mean" and r["value"] == "all":
            b_lbl = {"0": "0+10 (kNN)", "5": "5+5 gate", "8": "8+2 gate"}[r["budget"]]
            a(
                f"{tex_escape(r['model'])} & \\texttt{{{tex_escape(r['view'])}}} & {b_lbl} & {fmt(r['auroc'], 3)} & "
                f"{fmt_pct(r['matched_unknown_reject'], 2)} & {tex_escape(fmt_pp_raw(r['matched_rejection_gain_pp'], 2))} & "
                f"{fmt_pct(r['deployed_coverage'], 2)} & {fmt_pct(r['deployed_unknown_reject'], 2)} & "
                f"{tex_escape(fmt_pp_raw(r['deployed_rejection_gain_pp'], 2))} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S4: GSE167135 library depth confounding
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.0pt}")
    a(r"\caption{Within-\texttt{GSE167135} library depth confounding across deep \texttt{ATML1p} and shallow \texttt{TMMp} replicates (Matched 90\% / Deployed $\%$ rejection).}\label{tab:s4}")
    a(r"\begin{tabular}{@{}llrrrrrrr@{}}\toprule")
    a(r"Leaf Type & Library (Reporter) & $n$ & Med.\ UMI & Med.\ AGIs & Detected AGIs & MLP-11 MSP-B & LGBM MSP-B & LGBM max-logit \\\midrule")
    leaf_lookup = {(r["model"], r["score"], r["control"], r["library"]): r for r in ctx["v2_leaf_lib"]}
    for ctrl in ("Mesophyll", "Leaf guard cell"):
        for lib in ("SRX10136411", "SRX10136412", "SRX10136413", "SRX10136414"):
            rd = leaf_lookup[("mlp11", "detected", ctrl, lib)]
            rm = leaf_lookup[("mlp11", "msp_b", ctrl, lib)]
            rl_msp = leaf_lookup[("lightgbm", "msp_b", ctrl, lib)]
            rl_mx = leaf_lookup[("lightgbm", "max_logit", ctrl, lib)]
            a(
                f"{tex_escape(ctrl)} & \\texttt{{{lib}}} ({tex_escape(rd['reporter'])}) & {int(rd['cells_n']):,} & "
                f"{float(rd['umi_median']):.0f} & {float(rd['detected_agi_median']):.0f} & "
                f"{fmt_pct(rd['matched_unknown_reject'], 1)}/{fmt_pct(rd['deployed_unknown_reject'], 1)} & "
                f"{fmt_pct(rm['matched_unknown_reject'], 1)}/{fmt_pct(rm['deployed_unknown_reject'], 1)} & "
                f"{fmt_pct(rl_msp['matched_unknown_reject'], 1)}/{fmt_pct(rl_msp['deployed_unknown_reject'], 1)} & "
                f"{fmt_pct(rl_mx['matched_unknown_reject'], 1)}/{fmt_pct(rl_mx['deployed_unknown_reject'], 1)} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S5: IG convergence
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{3.6pt}")
    a(r"\caption{Integrated Gradients numerical completeness convergence across zero-baseline and $487,900$ real-reference paths (\texttt{ig\_zero\_residuals.csv}, \texttt{ig\_real\_path\_residuals.csv}).}\label{tab:s5}")
    a(r"\begin{tabular}{@{}llrrrrr@{}}\toprule")
    a(r"Model & Baseline \& Quadrature Rule & Count & Protocol Median & Protocol P95 & Unfloored P95 & $\geq 5\%$ \\\midrule")
    for mod in ("mlp11", "mlp16"):
        for r in ctx["v2_ig_zero"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"\\texttt{{{mod}}} & Zero: \\texttt{{{tex_escape(r['method'])}}} & {int(r['n']):,} & "
                    f"{float(r['protocol_median']):.2e} & {float(r['protocol_p95']):.2e} & "
                    f"{float(r['unfloored_p95']):.2e} & {int(r['above_5pct']):,} \\\\"
                )
        for r in ctx["v2_ig_path"]:
            if r["model"] == mod and r["study"] == "pooled":
                a(
                    f"\\texttt{{{mod}}} & 50-real: \\texttt{{power4\\_gl256}} ({tex_escape(r['level'])}) & {int(r['n']):,} & "
                    f"{float(r['protocol_median']):.2e} & {float(r['protocol_p95']):.2e} & "
                    f"{float(r['unfloored_p95']):.2e} & {int(r['above_5pct']):,} \\\\"
                )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S6: Side-by-side Reconciled Endodermis Marker Enrichment
    a(r"\begin{table}[!htbp]\centering\scriptsize\setlength{\tabcolsep}{1.9pt}")
    a(r"\caption{Reconciled positive Top-50 Endodermis 6-AGI marker hypergeometric enrichment across $12$ BH-FDR tests (\texttt{enrichment\_table\_s4\_reconciled.csv}, updating historical \texttt{v1.2.1} Table~S4 from $6/12$ to $7/12$ at $q\leq 0.05$).}\label{tab:s6}")
    a(r"\begin{tabular}{@{}lllcll@{}}\toprule")
    a(r"Study & Model & $M/N$ & \texttt{v1.2.1} 64-pt & \texttt{v2} 256-pt Zero ($x$, AGIs, $q$) & \texttt{v2} 256-pt Real50 ($x$, AGIs, $q$) \\\midrule")
    for r in ctx["v2_enr_s4"]:
        m_disp = {"logreg": "LogReg", "lgbm": "LGBM", "mlp11": "MLP-11"}[r["model"]]
        z_agis = "None" if r["v2_zero256_loci"] == "NA" else r["v2_zero256_loci"].replace("|", ",")
        r_agis = "None" if r["v2_real50_loci"] == "NA" else r["v2_real50_loci"].replace("|", ",")
        old_s = f"{r['v121_x']}/50 ({float(r['v121_q']):.2g}, {'Y' if r['v121_sig']=='1' else 'N'})"
        z_s = f"{r['v2_zero256_x']} (\\texttt{{{z_agis}}}; {float(r['v2_zero256_q']):.2g}, {'Y' if r['v2_zero256_sig']=='1' else 'N'})"
        r_s = f"{r['v2_real50_x']} (\\texttt{{{r_agis}}}; {float(r['v2_real50_q']):.2g}, {'Y' if r['v2_real50_sig']=='1' else 'N'})"
        a(f"{r['study']} & {m_disp} & {r['M']}/{r['N']} & {old_s} & {z_s} & {r_s} \\\\")
    a(r"\bottomrule\end{tabular}\end{table}")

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
    require(not re.search(r"\b\d{2}:\d{2}:\d{2}\b", content), f"Second-level timestamp found in {label}")
    # Enforce zero hand-written gene symbols next to AGI IDs (e.g. AT3G54220 [SCR] or AT3G11430 (GPAT5))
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
    ):
        require(internal not in content, f"Internal document name '{internal}' leaked in {label}")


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
    # Replace variable trailer /ID [<N-hex> <N-hex>] with deterministic SHA-256 derived hex of identical length
    m = re.search(rb"/ID\s*\[\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\]", raw)
    if m:
        len1, len2 = len(m.group(1)), len(m.group(2))
        stripped = raw[: m.start()] + raw[m.end() :]
        digest = hashlib.sha256(stripped).hexdigest().upper().encode("ascii")
        rep1 = (digest * ((len1 // 64) + 2))[:len1]
        rep2 = (digest * ((len2 // 64) + 2))[:len2]
        fixed_id = m.group(0).replace(m.group(1), rep1, 1)
        # Replace second hex group cleanly
        prefix_end = m.group(0).find(b">") + 1
        fixed_id = fixed_id[:prefix_end] + fixed_id[prefix_end:].replace(m.group(2), rep2, 1)
        require(len(fixed_id) == len(m.group(0)), "PDF /ID normalization changed byte length")
        raw = raw[: m.start()] + fixed_id + raw[m.end() :]
        pdf_path.write_bytes(raw)


def compile_tectonic(tex_path: Path, pdf_path: Path) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RootCellAI v2 Markdown, LaTeX, and PDF technical report.")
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
    compile_tectonic(tex_path, pdf_path)

    for p in (md_path, tex_path, pdf_path):
        print(f"{sha256_file(p)}  report/{p.name}")


if __name__ == "__main__":
    main()
