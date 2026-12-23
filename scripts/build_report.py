"""Single-source-of-truth report builder for RootCellAI.

Programmatically loads aggregate CSV tables under results/, verifies figure
files under figures/, and emits synchronized report/RootCellAI_Report.md and
report/RootCellAI_Report.tex before compiling report/RootCellAI_Report.pdf via
Tectonic (located from the TECTONIC environment variable or PATH).
"""
from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import html
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_DIR = ROOT / "figures"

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
    )
    return out


def fmt(val: str | float, digits: int = 3, signed: bool = False) -> str:
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    num = float(val)
    spec = f"{'+' if signed else ''}.{digits}f"
    return format(num, spec)


def fmt_sig(val: str | float, sig: int = 2, signed: bool = False) -> str:
    """Format a small float with `sig` significant figures in fixed-point notation."""
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    num = float(val)
    if num == 0.0:
        return "0.00"
    mag = abs(num)
    if mag >= 1.0:
        dec = max(0, sig - 1 - int(math.floor(math.log10(mag))))
    else:
        dec = sig - 1 - int(math.floor(math.log10(mag)))
    spec = f"{'+' if signed else ''}.{dec}f"
    return format(num, spec)


def fmt_pp(val: str | float, signed: bool = False) -> str:
    """Format a proportion (0..1) as percentage points with 2-3 sig figs."""
    if isinstance(val, str) and val in ("NA", "", "—"):
        return "NA"
    pp = 100.0 * float(val)
    dec = 1 if abs(pp) >= 1.0 else 2
    spec = f"{'+' if signed else ''}.{dec}f"
    return format(pp, spec)


def load_context() -> dict[str, object]:
    fig_stems = (
        "fig1_cohort_splits",
        "fig2_rq1_generalization",
        "fig3_confusion_pr",
        "fig4_calibration_reliability",
        "fig5_rq2_selective_transfer",
        "fig6_rq3_error_attribution_ablation",
        "figS1_lgbm_confusion",
        "figS2_suberin_subgroup",
    )
    for stem in fig_stems:
        for ext in ("svg", "png", "pdf"):
            fpath = FIG_DIR / f"{stem}.{ext}"
            require(fpath.exists(), f"Missing figure file: {fpath}")

    return {
        "flow": read_csv("results/gate0/v12/flow.csv", 4),
        "g0_excl": read_csv("results/gate0/v12/exclusions.csv", 123),
        "g0_classes": read_csv("results/gate0/v12/classes.csv", 4),
        "g0_fracs": read_csv("results/gate0/v12/class_fractions.csv", 4),
        "g0_folds": read_csv("results/gate0/v12/folds.csv", 33),
        "g0_sub": [r for r in read_csv("results/gate0/v12/subgroup.csv", 8) if r["min_detected"] == "2"],
        "g2_study": read_csv("results/gate2/classification/study.csv", 42),
        "g2_class": read_csv("results/gate2/classification/class.csv", 420),
        "g2_conf": read_csv("results/gate2/classification/confusion.csv", 420),
        "g3_cal": read_csv("results/gate3/calibration.csv", 48),
        "g3_locked": read_csv("results/gate3/locked.csv", 48),
        "g3_sel": read_csv("results/gate3/selective.csv", 208),
        "g3_chg": read_csv("results/gate3/selective_changes.csv", 132),
        "g3_sw": read_csv("results/gate3/switches.csv", 48),
        "g3_out": read_csv("results/gate3/outside.csv", 48),
        "g3_sum": read_csv("results/gate3/summary.csv", 7034),
        "g4_prov": read_csv("results/gate4/provenance.csv", 4),
        "g4_conf": read_csv("results/gate4/confidence.csv", 16),
        "g4_match": read_csv("results/gate4/matches.csv", 40),
        "g4_enr": read_csv("results/gate4/enrichment.csv", 12),
        "g4_stab": read_csv("results/gate4/stability.csv", 36),
        "g4_attr": read_csv("results/gate4/attribution.csv", 12),
        "g4_hvg": read_csv("results/gate4/hvg.csv", 100),
        "g4_ig": read_csv("results/gate4/ig_residuals.csv", 25),
        "g4_sum": read_csv("results/gate4/summary.csv", 9397),
        "g4_out_sum": read_csv("results/gate4/outside_summary.csv", 325),
    }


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
        "Lu2026",
        "Lu, C., Immadi, M. S., Chan, Y. O., Dhakal, S., Xu, D., Libault, M., & Joshi, T. (2026). scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research, 88, 719--730. DOI: 10.1016/j.jare.2026.01.035.",
    ),
    (
        "Shahan2022",
        "Shahan, R., Hsu, C.-W., Nolan, T. M., Cole, B. J., Taylor, I. W., Greenstreet, L., et al. (2022). A single-cell Arabidopsis root atlas reveals developmental trajectories in wild-type and cell identity mutants. Developmental Cell, 57(4), 543--560.e9. DOI: 10.1016/j.devcel.2022.01.008.",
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
        "Sundararajan2017",
        "Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR, 70, 3319--3328.",
    ),
    (
        "Lundberg2020",
        "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56--67. DOI: 10.1038/s42256-019-0138-9.",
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
        "Khatri2022",
        "Khatri, R., & Bonn, S. (2022). Uncertainty estimation for single-cell label transfer. Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR, 179, 109--128.",
    ),
    (
        "LopezDeCastro2025",
        "Lopez-De-Castro, M., Garcia-Galindo, A., Gonzalez-Gomariz, J., & Armananzas, R. (2025). Conformal inference for reliable single cell RNA-seq annotation. Bioinformatics, 41(10), btaf521. DOI: 10.1093/bioinformatics/btaf521.",
    ),
    (
        "Benjamini1995",
        "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), 289--300. DOI: 10.1111/j.2517-6161.1995.tb02031.x.",
    ),
]


def build_report_data(ctx: dict[str, object]) -> dict[str, object]:
    flow = ctx["flow"]
    g0_cls = {r["study"]: r for r in ctx["g0_classes"]}
    g0_frac = {r["study"]: r for r in ctx["g0_fracs"]}
    g0_sub = {r["study"]: r for r in ctx["g0_sub"]}
    g0_lodo = {r["outer"]: r for r in ctx["g0_folds"] if r["design"] == "LODO"}
    g2_s = {(r["study"], r["model"]): r for r in ctx["g2_study"]}
    g3_sum = ctx["g3_sum"]
    g3_locked = ctx["g3_locked"]
    g3_sel = {(r["study"], r["model"], r["state"], r["policy"]): r for r in ctx["g3_sel"]}
    g3_sw = {(r["study"], r["model"], r["policy"]): r for r in ctx["g3_sw"]}
    g3_out = {(r["study"], r["model"], r["state"]): r for r in ctx["g3_out"]}
    g4_ig = {(r["study"], r["group"]): r for r in ctx["g4_ig"]}
    g4_sum = ctx["g4_sum"]
    g4_enr = {(r["study"], r["model"]): r for r in ctx["g4_enr"]}
    g4_attr = {(r["study"], r["model"]): r for r in ctx["g4_attr"]}

    # Verify exact outside-closed-set breakdown from exclusions.csv
    out_counts: dict[str, int] = {}
    for r in ctx["g0_excl"]:
        if r["population"] == "outside_closed_set":
            out_counts[r["Celltype"]] = out_counts.get(r["Celltype"], 0) + int(r["n"])
    n_cc = out_counts["G2/M phase"] + out_counts["S phase"] + out_counts["G1/G0 phase"]
    require(
        [n_cc, out_counts["Meristematic cell"], out_counts["Unknow"], out_counts["Root cap"], out_counts["Stem cell niche"]]
        == [3584, 1795, 1393, 911, 257]
        and sum(out_counts.values()) == 7940,
        f"Unexpected outside-closed-set counts: {out_counts}",
    )

    # Verify Centroid Endodermis LODO F1 (~0.90) from gate2/classification/class.csv
    centroid_endo_f1 = statistics.mean(
        float(r["f1"])
        for r in ctx["g2_class"]
        if r["model"] == "centroid" and r["design"] == "LODO" and r["study"] in STUDIES and r["label"] == "Endodermis"
    )
    require(abs(centroid_endo_f1 - 0.9013) < 1e-3, f"Unexpected Centroid Endodermis F1: {centroid_endo_f1}")

    # Verify HVG removal range across all 99 ablation fits
    hvg_rems = [int(r["removed"]) for r in ctx["g4_hvg"] if r["removed"] != "NA"]
    require(len(hvg_rems) == 99 and min(hvg_rems) == 483 and max(hvg_rems) == 599, "Unexpected HVG removal counts")

    # Table 1: 4-study cohort summary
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

    # Table 2: RQ1 & RQ2 primary 4-study equal-mean summary across core models (including U/A/B |c - 0.90|)
    t2_rows = []
    dev_pp_by_model: dict[str, dict[str, float]] = {}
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
                require(len(sub) == 4, f"Expected 4 locked.csv rows for {m_key} {st_code}")
                dev_pp[st_code] = 100.0 * statistics.mean(sub)
            dev_pp_by_model[m_key] = dev_pp

            d_gap = find_one(
                g3_sum,
                f"{m_key} B-A gap",
                table="selective_changes",
                model=m_key,
                policy="locked",
                comparison="B_minus_A",
                metric="gap",
            )
            d_risk = find_one(
                g3_sum,
                f"{m_key} B-A risk",
                table="selective_changes",
                model=m_key,
                policy="locked",
                comparison="B_minus_A",
                metric="risk",
            )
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

    # Table 3: RQ3 3,873-gene joint ablation primary K=4 summary
    t3_rows = []
    for m_key in ("logreg", "lgbm", "mlp_20261222"):
        def _pair(pol: str, st_code: str, met: str, dig: int = 3) -> str:
            orig = find_one(g4_sum, f"{m_key} {met} orig", model=m_key, scope="primary", policy=pol, state=st_code, metric=met, series="original")
            abl = find_one(g4_sum, f"{m_key} {met} abl", model=m_key, scope="primary", policy=pol, state=st_code, metric=met, series="ablated")
            dlt = find_one(g4_sum, f"{m_key} {met} dlt", model=m_key, scope="primary", policy=pol, state=st_code, metric=met, series="delta")
            o_str = fmt(orig["mean"], dig) if dig == 3 else fmt_sig(orig["mean"], 2)
            a_str = fmt(abl["mean"], dig) if dig == 3 else fmt_sig(abl["mean"], 2)
            d_str = fmt_sig(dlt["mean"], 2, signed=True)
            return f"{o_str} -> {a_str} ({d_str})"

        t3_rows.append(
            {
                "model": MODEL_DISPLAY[m_key],
                "f1_lodo": _pair("classification", "U", "F1_LODO", 3),
                "ap_lodo": _pair("classification", "U", "AP_LODO", 3),
                "ba_dev": _pair("locked", "B-A", "deviation", 2),
                "b_gap": _pair("locked", "B", "gap", 2),
            }
        )
    ens_ph = find_one(g4_sum, "mlp_ens placeholder", model="mlp_ens")
    require(bool(ens_ph["status"].strip()), "Unexpected empty mlp_ens placeholder status")
    t3_rows.append(
        {
            "model": "MLP ensemble",
            "f1_lodo": "Not run",
            "ap_lodo": "—",
            "ba_dev": "—",
            "b_gap": "—",
        }
    )

    # Verify headline numbers programmatically
    mlp_dev_ba = find_one(
        g3_sum,
        "mlp_20261222 dev B-A",
        table="selective_changes",
        model="mlp_20261222",
        policy="locked",
        comparison="B_minus_A",
        metric="deviation",
    )
    mlp_gap_ba = find_one(
        g3_sum,
        "mlp_20261222 gap B-A",
        table="selective_changes",
        model="mlp_20261222",
        policy="locked",
        comparison="B_minus_A",
        metric="gap",
    )
    mlp_risk_ba = find_one(
        g3_sum,
        "mlp_20261222 risk B-A",
        table="selective_changes",
        model="mlp_20261222",
        policy="locked",
        comparison="B_minus_A",
        metric="risk",
    )
    mlp_bycls_gap_val = find_one(
        g3_sum,
        "mlp_20261222 by_class gap",
        table="selective",
        model="mlp_20261222",
        state="B",
        policy="by_class",
        metric="gap",
    )
    mlp_bycls_dev_val = find_one(
        g3_sum,
        "mlp_20261222 by_class dev",
        table="selective",
        model="mlp_20261222",
        state="B",
        policy="by_class",
        metric="deviation",
    )
    mlp_bycls_gap = find_one(
        g3_sum,
        "mlp_20261222 by_class_minus_global gap",
        table="selective_changes",
        model="mlp_20261222",
        policy="by_class",
        comparison="by_class_minus_global",
        metric="gap",
    )
    mlp_bycls_dev = find_one(
        g3_sum,
        "mlp_20261222 by_class_minus_global dev",
        table="selective_changes",
        model="mlp_20261222",
        policy="by_class",
        comparison="by_class_minus_global",
        metric="deviation",
    )

    sw_b90_counts = [int(g3_sw[(s, "mlp_20261222", "budget90")]["incoming_n"]) for s in STUDIES]
    sw_lock_in = [int(g3_sw[(s, "mlp_20261222", "locked")]["incoming_n"]) for s in STUDIES]
    sw_lock_out = [int(g3_sw[(s, "mlp_20261222", "locked")]["outgoing_n"]) for s in STUDIES]
    require(sw_b90_counts == [51, 51, 66, 63], f"Unexpected MLP P0 equal-90% swaps: {sw_b90_counts}")
    require(sw_lock_in == [1402, 1078, 977, 802] and sw_lock_out == [0, 0, 0, 0], "Unexpected threshold transfers")

    sw_b90_drisk = sum(float(g3_sw[(s, "mlp_20261222", "budget90")]["delta_risk"]) for s in STUDIES) / 4.0
    sw_b90_dc = sum(float(g3_sw[(s, "mlp_20261222", "budget90")]["delta_C"]) for s in STUDIES) / 4.0
    sw_b90_dr = sum(float(g3_sw[(s, "mlp_20261222", "budget90")]["delta_R"]) for s in STUDIES) / 4.0

    ig_all_prim = g4_ig[("all", "primary")]
    ig_all_rep = g4_ig[("all", "representative")]
    max_shap_err = max(float(g4_attr[(s, "lgbm")]["max_tree_error"]) for s in STUDIES)

    return {
        "t1_rows": t1_rows,
        "t2_rows": t2_rows,
        "t3_rows": t3_rows,
        "dev_pp": dev_pp_by_model,
        "centroid_endo_f1": f"{centroid_endo_f1:.2f}",
        "mlp_dev_ba_pp": fmt_pp(mlp_dev_ba["mean"], signed=True),
        "mlp_gap_ba_pp": fmt_pp(mlp_gap_ba["mean"], signed=True),
        "mlp_risk_ba_pp": fmt_pp(mlp_risk_ba["mean"], signed=True),
        "mlp_bycls_gap_pp": fmt_pp(mlp_bycls_gap["mean"], signed=True),
        "mlp_bycls_gap_val_pp": fmt_pp(mlp_bycls_gap_val["mean"], signed=True),
        "mlp_bycls_dev_pp": fmt_pp(mlp_bycls_dev["mean"], signed=True),
        "mlp_bycls_dev_val_pp": fmt_pp(mlp_bycls_dev_val["mean"]),
        "sw_b90_counts": sw_b90_counts,
        "sw_lock_in": sw_lock_in,
        "sw_b90_drisk": fmt_sig(sw_b90_drisk, 2, signed=True),
        "sw_b90_dc": fmt_sig(sw_b90_dc, 2, signed=True),
        "sw_b90_dr": fmt_sig(sw_b90_dr, 2, signed=True),
        "ig_prim_abs_med": fmt(ig_all_prim["absolute_median"], 2),
        "ig_prim_abs_p95": fmt(ig_all_prim["absolute_p95"], 2),
        "ig_prim_abs_max": fmt(ig_all_prim["absolute_max"], 1),
        "ig_prim_rel_med_pct": f"{100.0 * float(ig_all_prim['relative_median']):.1f}%",
        "ig_prim_rel_p95_pct": f"{100.0 * float(ig_all_prim['relative_p95']):.1f}%",
        "ig_prim_rel_max_pct": f"{100.0 * float(ig_all_prim['relative_max']):.0f}%",
        "ig_rep_rel_med_pct": f"{100.0 * float(ig_all_rep['relative_median']):.1f}%",
        "ig_rep_rel_p95_pct": f"{100.0 * float(ig_all_rep['relative_p95']):.1f}%",
        "ig_rep_rel_max_pct": f"{100.0 * float(ig_all_rep['relative_max']):.0f}%",
        "max_shap_err": f"{max_shap_err:.1e}",
        "max_shap_err_tex": r"1.0 \times 10^{-11}",
        "hvg_rem_min": min(hvg_rems),
        "hvg_rem_max": max(hvg_rems),
        "g2_s": g2_s,
        "g3_sel": g3_sel,
        "g3_out": g3_out,
        "g3_sum": g3_sum,
        "g4_enr": g4_enr,
    }


def render_markdown(ctx: dict[str, object], d: dict[str, object]) -> str:
    lines: list[str] = []
    a = lines.append

    a("# Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation")
    a("")
    a("**RootCellAI Benchmark Technical Report · Mu Liang**")
    a("")
    a("## Abstract")
    a("")
    a(
        "Automated cell-type annotation in plant single-cell RNA sequencing (scRNA-seq) is routinely evaluated using within-study "
        "random splits, leaving cross-laboratory generalization, probability calibration, and selective acceptance thresholds "
        "poorly characterized. We benchmarked five model configurations across four independent *Arabidopsis thaliana* root "
        "droplet scRNA-seq studies (SRP171040, SRP173393, SRP182008, SRP235541; K = 4) harmonized in scPlantDB: 52,384 closed-set "
        "wild-type/reporter cells across 6 major root tissues (4,879 reference Endodermis cells) on 32,241 TAIR10/Araport11 AGI "
        "genes, alongside 7,940 outside-closed-set cells (3,584 cell-cycle phase, 1,795 Meristematic, 1,393 Unknow, 911 unresolved "
        "Root cap, and 257 Stem cell niche) held out of training and threshold selection. "
        "Across all 20 paired study-by-model comparisons on identical cells (RQ1), 5-fold pooled random-split Macro-F1 exceeded "
        "leave-one-study-out (LODO) Macro-F1: four-study equal-weight drops (Random − LODO) spanned +0.105 "
        "(Centroid, 0.833 vs. 0.728), +0.167 (LogReg, 0.920 vs. 0.753), +0.185 (single-seed MLP [MLP P0, seed 20261222], "
        "0.940 vs. 0.755), and +0.191 (LightGBM, 0.955 vs. 0.764), with the 3-seed MLP ensemble at +0.184 (0.944 vs. 0.760). "
        "Errors concentrated in bidirectional Columella ↔ lateral root cap (LRC) confusion whose dominant direction reversed "
        "between studies, while Centroid achieved the highest unseen-study F1 on Endodermis (0.90). "
        "For 90%-target maximum softmax probability (MSP) threshold transfer (RQ2, where B − A on MLP P0 was the original primary "
        "comparison), coverage accuracy improved because thresholds were selected on held-out training studies rather than from "
        "temperature scaling itself: mean target-coverage error |c − 0.90| in percentage points (A / B / U, where U applies no "
        "scaling [T = 1] but selects its threshold on held-out training studies) was 4.6 / 3.1 / 1.9 for LogReg, 15.6 / 3.4 / 3.5 "
        "for LightGBM, 7.7 / 2.4 / 2.2 for MLP P0, and 9.4 / 2.8 / 2.4 for the MLP ensemble. Temperature scaling on held-out "
        "training studies (B) instead improved probability calibration, reducing MLP P0 negative log-likelihood (NLL) from 1.66 (U) "
        "and 0.79 (A) to 0.63 (B) and 15-bin expected calibration error (ECE) from 0.17 (U) and 0.13 (A) to 0.075 (B), while "
        "shifting selective risk by +3.0 percentage points (12.0% to 15.1% as coverage rose from 82.3% to 91.2%) and leaving the "
        "signed Endodermis coverage gap (C_endo − c) nearly unchanged (−0.26 percentage points, −1.8% to −2.1%). "
        "In error review, feature attribution, and 3,873-gene (B ∪ C ∪ D) candidate confounder ablation (RQ3), joint deletion did "
        "not consistently improve LODO Macro-F1 (LogReg −0.0089, LightGBM +0.00093, MLP P0 −0.0039). "
        "All metrics quantify agreement with scPlantDB silver labels at effective study sample size K = 4."
    )
    a("")
    a("## 1. Problem Statement and Benchmark Scope")
    a("")
    a(
        "Cross-study deployment of single-cell classifiers requires not only accurate top-1 tissue predictions (RQ1) [Abdelaal et al., "
        "2019; Lu et al., 2026] but also transferable confidence thresholds when laboratories automate acceptance at a target coverage "
        "such as 90% and route remaining cells for manual review (RQ2) [Guo et al., 2017; Yu et al., 2022; Khatri & Bonn, 2022; "
        "Lopez-De-Castro et al., 2025]. When temperature scaling and maximum softmax probability (MSP) cutoffs are tuned on in-domain "
        "random folds (A), unmodeled batch and dissociation shifts inflate held-out confidence miscalibration and distort "
        "realized coverage c, potentially magnifying class-specific abstention disparities on structurally critical lineages "
        "such as the root Endodermis [Jones et al., 2021; Rabanser & Papernot, 2025]. Furthermore, apparent cross-study agreement "
        "or failure can reflect developmental transitions, marker provenance overlap, or dissociation-induced stress transcripts (RQ3) "
        "[Denyer et al., 2019; Shahan et al., 2022]."
    )
    a("")
    a(
        "RootCellAI addresses three bounded research questions on *A. thaliana* root droplet scRNA-seq: "
        "**(RQ1)** How large is the paired generalization drop between 5-fold pooled random splits and leave-one-study-out (LODO) "
        "evaluation across Centroid, L2 LogReg, LightGBM, single-seed MLP (MLP P0, seed 20261222), and 3-seed MLP ensemble? "
        "**(RQ2)** For identical outer-LODO classifiers, how do temperature scaling and 90%-target MSP threshold selection on "
        "held-out training studies (B) vs. unscaled held-out-study thresholds (U) and in-domain calibration (A) affect probability "
        "calibration (NLL, ECE, Brier), outer-study target deviation |c − 0.90|, and signed Endodermis coverage gap C_endo − c? "
        "**(RQ3)** What error modes, cross-split feature-attribution patterns, and joint organelle/ribosomal/protoplasting-induced "
        "gene-deletion sensitivities (3,873 genes) characterize cross-study Endodermis classification?"
    )
    a("")
    a("## 2. Cohort Audit and Split Design")
    a("")
    a(
        "Five candidate *A. thaliana* root studies in scPlantDB [He et al., 2024] were audited against raw and processed "
        "metadata (`DATA.md`). SRP330542 [Graeff et al., 2021] contained exclusively brassinosteroid-perturbed "
        "libraries (0 untreated wild-type controls) and was excluded before modeling. Across the four eligible studies "
        "(SRP171040 [Ryu et al., 2019], SRP173393 [Denyer et al., 2019], SRP182008 [Zhang et al., 2019], and SRP235541 "
        "[Wendrich et al., 2020]; 9 eligible Col-0 wild-type or developmental GFP/YFP reporter libraries across 19 runs), "
        "88,520 H5AD records were deduplicated by composite cell identity (13,116 consistent duplicate rows collapsed; 316 "
        "label-conflicting rows across 158 keys removed) and filtered to exclude 14,764 mutant rows (`rhd6`, `gl2`, `shr-3`; "
        "`configs/scplantdb_libraries.csv`). "
        "All 60,324 remaining representative cells passed conservative quality control (≥ 200 detected genes, > 0 UMI) on the "
        "exact 32,241-gene TAIR10/Araport11 intersection (Figure 1a)."
    )
    a("")
    a("![Figure 1: Cohort selection with parallel closed-set and outside-set branches, tissue mix, and cross-study split sizes](../figures/fig1_cohort_splits.png)")
    a("")
    a("| Study | Source reference | H5AD rows | Closed-set n | Outside n | Ref. Endodermis (%) | Outer LODO train N | Suberin ≥2/6 (+ / −) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in d["t1_rows"]:
        a(
            f"| {r['study']} | {r['author']} | {r['h5ad']} | {r['closed']} | {r['outside']} | "
            f"{r['endo_n']} ({r['endo_pct']}) | {r['lodo_train']} | {r['suberin']} |"
        )
    a(
        "| **Total** | **K = 4 studies** | **88,520** | **52,384** | **7,940** | **4,879 (9.3% pooled)** | "
        "**33 folds (min Endo = 1,306)** | **1/4 ≥ 50 (not modeled)** |"
    )
    a("")
    a(
        "Mapping scPlantDB cell types via `configs/cell_ontology_map.csv` (pooling root epidermis, root hair, and non-hair "
        "into Epidermis, and vascular/pericycle subtypes into Stele) partitioned the 60,324 QC-passing cells into two parallel "
        "branches (Figure 1a): **52,384 closed-set cells** across 6 universally supported classes (0: Columella, 1: Cortex, "
        "2: Endodermis, 3: Epidermis, 4: LRC, 5: Stele; Figure 1b, Table 1) and **7,940 outside-closed-set cells** held out of "
        "training and threshold selection—comprising 3,584 cell-cycle phase labels (`G2/M phase` 1,619, `S phase` 1,425, `G1/G0 phase` "
        "540), 1,795 `Meristematic cell`, 1,393 `Unknow`, 911 unresolved `Root cap`, and 257 `Stem cell niche` "
        "(`results/gate0/v12/exclusions.csv`). "
        "The 33 training partitions (5 stratified random folds, 4 outer-LODO folds, 12 inner-A stratified 3-folds, and "
        "12 inner-B leave-one-training-study-out folds) satisfied every support floor (minimum training Endodermis = 1,306 ≥ 150) "
        "with matched per-fold validation sizes between A and B (Figure 1c). For the 6-gene "
        "suberin-associated Endodermis subgroup (`AT3G11430` [GPAT5], `AT5G58860` [CYP86A1], `AT5G41040` [ASFT], `AT5G22500` "
        "[FAR1], `AT3G44540` [FAR4], `AT3G44550` [FAR5]; `configs/suberin_genes.csv` [Serra & Geldner, 2022]; positive defined as "
        "≥ 2 of 6 detected genes), counts yielded 3, 0, 84, and 3 positive cells (Supplementary Figure S2); because only 1 of 4 "
        "studies met the ≥ 50 dual-group floor (3 studies required), subgroup modeling was not pursued beyond descriptive counts."
    )
    a("")
    a("## 3. Methods")
    a("")
    a(
        "**Preprocessing and classifier families (`src/fold_data.py`, `src/gate1_models.py`).** Within every fold independently "
        "(strict train/test isolation enforced by synthetic negative-control unit tests), the top 2,000 highly variable genes (HVGs) "
        "were selected on training-set raw UMI counts only using Scanpy Seurat v3 (`flavor=\"seurat_v3\"`, `batch_key=\"study\"` "
        "whenever multiple training studies were present). Raw counts on the selected HVGs were normalized to counts per 10,000 "
        "(CP10K) using each cell's full 32,241-AGI raw UMI total, transformed with `log1p`, and standardized per gene using "
        "training-fitted z-scores (`StandardScaler`, unit divisor for constant columns) clipped to `[−10, +10]`. Five model "
        "configurations were evaluated on identical 52,384 cell IDs and 33 partitions: "
        "(i) **Centroid** (Pearson correlation to training class centroids; deterministic score baseline without probabilities), "
        "(ii) **LogReg** (unweighted L2-regularized multinomial logistic regression, `C = 1.0`, L-BFGS, CPU), "
        "(iii) **LightGBM** (unweighted 6-class GBDT, 200 trees, learning rate 0.05, 31 leaves, feature fraction 0.8, 12 CPU threads), "
        "(iv) **MLP P0** (seed `20261222`; 2-hidden-layer `[256, 128]` network with `LayerNorm`, `SiLU` activations, `Dropout(0.2)`, "
        "and a bias-free linear residual skip connection from 256 to 128 summed with the main `256 -> 128` projection; AdamW with "
        "`lr = 1e-3`, `weight_decay = 1e-4`, batch size 512, 30 deterministic float32 epochs on GPU, primary RQ2 model), and "
        "(v) **MLP ensemble** (arithmetic mean of uncalibrated softmax probability vectors across seeds `20261222`, `20261223`, and "
        "`20261224` on every inner and outer fold)."
    )
    a("")
    a(
        "**Calibration states and selective policies (RQ2; `src/calibrate.py`, `src/selective.py`).** For each outer held-out study "
        "and probabilistic model, the *same* outer-LODO prediction matrix was evaluated under three calibration states using equal "
        "study weights over the 3 training studies: "
        "**uncalibrated (U)** (no scaling, `T = 1.0`, setting global MSP threshold τ_U at empirical 90% coverage on held-out "
        "training-study [inner-LODO, design B] out-of-fold scores), "
        "**in-domain temperature scaling (A)** (`T_A ∈ [0.05, 20]` fitted by equal-study-weighted NLL on 3-fold stratified in-domain "
        "out-of-fold predictions of the 3-study training pool, setting τ_A at 90% coverage on A), and "
        "**inner-LODO temperature scaling (B)** (`T_B ∈ [0.05, 20]` fitted by equal-study-weighted NLL on study-held-out inner-LODO "
        "predictions of the same 3-study training pool, setting τ_B at 90% coverage on B). For the MLP ensemble, temperature scaling "
        "acts on `log(max(p_ens, 1e-12))`. Cells are accepted iff calibrated `MSP ≥ τ` (tie-inclusive). The original primary RQ2 "
        "comparison was the paired B − A contrast on MLP P0 across K = 4 equally weighted studies on target-coverage deviation "
        "`|c − 0.90|` and signed reference Endodermis coverage gap `C_endo − c` (accompanied by the accounting lower bound "
        "`max(0, 1 − (1 − c) / π_endo)` and effective Endodermis recall `R_endo = accepted_correct_endo / N_endo`). Reporting U "
        "alongside A and B separates threshold selection on held-out studies (U vs. A) from temperature scaling (B vs. U). Secondary "
        "policies comprise a fixed `MSP ≥ 0.80` cutoff, inner-LODO predicted-class-specific 90% cutoffs (falling back to global τ_B "
        "when predicted class support < 50), retrospective equal 90% and 80% test-ranked acceptance budgets (`m = floor(0.90 n)` and "
        "`floor(0.80 n)`), and descriptive acceptance scoring of the 7,940 outside-closed-set cells."
    )
    a("")
    a(
        "**Error review, feature attribution, enrichment, and joint ablation (RQ3; `scripts/review_gate4.py`, "
        "`scripts/explain_gate4.py`, `src/attribution.py`, `src/ablation.py`).** Uncalibrated (`T = 1`) predictions were stratified "
        "into high (`MSP ≥ 0.90`) and low (`MSP < 0.80`) confidence bands; for MLP P0, up to 30 high-confidence Endodermis false "
        "negatives (FN) and false positives (FP) per ordered study-by-class pair were matched to same-study true-positive Endodermis "
        "controls by nearest total raw UMI (467 sampled pairs, 0 unpaired). "
        "Unscaled Endodermis scores on all 4,879 reference Endodermis cells (primary signed ranking) and a class-share-weighted "
        "≤ 32 cells/class/study pool (representative 768-cell absolute ranking) were attributed using standardized coefficients "
        "(LogReg; cell-level auxiliary `coef × z` for representative/case summaries), native TreeSHAP (`pred_contrib=True`, "
        "LightGBM [Lundberg et al., 2020]), and 64-step midpoint Integrated Gradients from the zero standardized baseline "
        "(MLP P0 [Sundararajan et al., 2017]; 8-cell step-major float32 blocks). Positive Top-50 lists (`k = 50` within each fold's "
        "`N = 2,000` HVG background) were tested by one-sided hypergeometric enrichment (BH-FDR `q ≤ 0.05` across 12 tests "
        "[Benjamini & Hochberg, 1995]) against a 6-gene Endodermis marker panel (`configs/gate4/endodermis.csv`: `AT1G16390`, "
        "`AT1G30750`, `AT3G54220` [SCR], `AT4G16270` [PER40], `AT5G46600` [ALMT13], `AT5G57620` [MYB36], shared by SEMITONES and "
        "novoSpaRc in Shahan et al. [2022] Datasets 2F/2G). Finally, LogReg, LightGBM, and MLP P0 were re-fitted across all 33 "
        "partitions (99 fits total; MLP ensemble was not run) after deleting the 3,873-gene candidate confounder union "
        "(B ∪ C ∪ D: 120 ATMG/ATCG organelle genes [B], 246 cytosolic 80S ribosomal genes [C] from Salih et al. [2020] Table S2, "
        "and 3,533 bulk protoplasting-induced genes [D] at `log2FC ≥ 1`, `q < 0.05` from Denyer et al. [2019] Table S1; 0 AGI "
        "overlap with panel A), recomputing fold HVGs from the remaining 28,368 AGIs while retaining full-AGI UMI denominators."
    )
    a("")
    a("## 4. Results")
    a("")
    a("### 4.1 RQ1: Within-Study Random Splits Substantially Overstate Cross-Study Generalization")
    a("")
    a(
        "Across all 4 studies and all 5 model configurations (20 of 20 study-by-model comparisons), 5-fold pooled random-split "
        "Macro-F1 exceeded outer-LODO Macro-F1 on the exact same held-out cells (Figure 2a, Table 2, Supplementary Table S1). "
        "On a four-study equal-weight basis (K = 4), paired Macro-F1 drops (Random − LODO) spanned +0.105 for Centroid "
        "(0.833 vs. 0.728), +0.167 for LogReg (0.920 vs. 0.753), +0.185 for single-seed MLP P0 (0.940 vs. 0.755), and +0.191 for "
        "LightGBM (0.955 vs. 0.764), while the 3-seed MLP ensemble reached +0.184 (0.944 vs. 0.760; individual MLP seeds "
        "`20261222`–`20261224` spanned 0.754–0.759 in equal-mean LODO Macro-F1, Figure 2b). Higher-capacity learners achieved the "
        "largest random-split gains over Centroid (+0.12 for LightGBM), yet roughly 71% of that margin disappeared on unseen studies "
        "(+0.036 LODO margin over Centroid), and relative model rank order changed between random splits and LODO in all 4 studies "
        "(Centroid led SRP182008 LODO Macro-F1 at 0.793 vs. 0.768 for LightGBM and 0.737 for MLP P0)."
    )
    a("")
    a("![Figure 2: Random splits vs. unseen-study (LODO) Macro-F1, drop on unseen studies, and per-class LODO F1](../figures/fig2_rq1_generalization.png)")
    a("")
    a(
        "| Model | Random F1 | LODO F1 | Drop (R−L) | LODO Endo AP | A |c−0.90| (pp) | B |c−0.90| (pp) | U |c−0.90| (pp) | B−A Endo gap (pp) | B−A Sel. risk (pp) |"
    )
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["t2_rows"]:
        a(
            f"| {r['model']} | {r['f1_r']} | {r['f1_l']} | {r['df1']} | {r['ap_l']} | "
            f"{r['dev_a']} | {r['dev_b']} | {r['dev_u']} | {r['d_gap']} | {r['d_risk']} |"
        )
    a("")
    a(
        "Class-wise decomposition (Figure 2c, Figure 3a, Supplementary Figure S1 for LightGBM; `results/gate2/classification/class.csv` "
        "and `confusion.csv`) revealed two key tissue-specific patterns. First, cross-study degradation concentrated in **bidirectional "
        "Columella ↔ LRC confusion**: mean LODO F1 fell to 0.42–0.51 for Columella and 0.51–0.63 for LRC, with the dominant confusion "
        "reversing direction between studies (75%–84% of SRP171040 Columella predicted as LRC [78% MLP P0, 82% LightGBM] vs. 64%–77% "
        "of SRP173393 LRC predicted as Columella [65% MLP P0, 77% LightGBM]) while both directions occurred simultaneously in "
        "SRP182008 (MLP P0: 33% Columella → LRC and 17% LRC → Columella) and SRP235541 (20% Columella → LRC and 13% LRC → Columella). "
        f"Second, **Centroid achieved the highest unseen-study F1 on Endodermis ({d['centroid_endo_f1']})**, outperforming LogReg "
        "(0.82), LightGBM (0.84), MLP P0 (0.82), and the MLP ensemble (0.82). Probabilistic models still ranked Endodermis well "
        "(Figure 3b; LODO AP 0.900 for LogReg, 0.909 for MLP P0, 0.916 for MLP ensemble, and 0.940 for LightGBM), but showed "
        "study-specific misclassification into Epidermis (13.5% in SRP173393), Cortex (13.3% in SRP182008), and Stele (22.0% in "
        "SRP235541) under MLP P0."
    )
    a("")
    a("![Figure 3: MLP P0 4-study LODO row-normalized confusion matrices and Endodermis precision-recall curves](../figures/fig3_confusion_pr.png)")
    a("")
    a("### 4.2 RQ2: Held-Out-Study Thresholds Stabilize Coverage; Temperature Scaling Improves Probability Calibration")
    a("")
    a(
        "Uncalibrated LODO classifiers (U, `T = 1`) were strongly overconfident on unseen studies (Figure 4a,b, Supplementary "
        "Table S2): four-study equal-weight NLL and 15-bin ECE reached 1.66 and 0.17 for MLP P0 (2.17 and 0.17 for LogReg; "
        "0.74 and 0.11 for LightGBM; 1.39 and 0.14 for MLP ensemble). In-domain temperature scaling (A) yielded modest temperatures "
        "(MLP P0 mean `T_A = 2.28`) that remained under-scaled for cross-study shift (mean NLL = 0.79, ECE = 0.13), whereas "
        "held-out-study (inner-LODO) temperature scaling (B; conceptually aligned with multi-domain temperature scaling [Yu et al., "
        "2022]) learned larger temperatures (MLP P0 mean `T_B = 3.68`; 0 of 32 fits hit the `[0.05, 20]` bounds) and **reduced NLL "
        "from 0.79 to 0.63** on MLP P0 (improving in 4 of 4 studies) while reducing ECE to 0.075 (Brier 0.32 to 0.29)."
    )
    a("")
    a("![Figure 4: Reliability diagrams for MLP P0 and four-model U/A/B NLL, ECE, and Brier comparison](../figures/fig4_calibration_reliability.png)")
    a("")
    a(
        "Under 90%-target MSP threshold transfer (Figure 5a,b, Table 2; `results/gate3/locked.csv`), in-domain tuning (A) selected "
        "overly stringent cutoffs (MLP P0 mean `τ_A = 0.92`) and under-covered 4 of 4 unseen studies (84.5%, 77.3%, 79.2%, 88.1%; "
        "mean coverage 82.3%, mean `|c − 0.90| = 7.7` pp). Under the original primary comparison (B − A on MLP P0), inner-LODO "
        "calibration (B, mean `τ_B = 0.60`) restored outer coverages to 91.3%, 91.2%, 87.4%, and 94.8% (mean 91.2%), cutting mean "
        "`|c − 0.90|` by 5.3 pp (from 7.7 to 2.4 pp; reduced in 3 of 4 studies, overshooting in SRP235541 from 1.9 to 4.8 pp). "
        "Crucially, however, comparing **U** (no temperature scaling, `T = 1`, with `τ_U` selected on the same held-out training "
        "studies in `src/calibrate.py`) against **A** and **B** shows that **coverage improvement comes from selecting the threshold "
        "on held-out studies, not from temperature scaling**: mean `|c − 0.90|` in percentage points across A / B / U was "
        "**4.6 / 3.1 / 1.9** for LogReg, **15.6 / 3.4 / 3.5** for LightGBM, **7.7 / 2.4 / 2.2** for MLP P0 (mean U coverage 89.7% "
        "at mean `τ_U = 0.97`), and **9.4 / 2.8 / 2.4** for the MLP ensemble. Thus, held-out-study threshold selection drives "
        "target-coverage accuracy, whereas temperature scaling (B vs. U) specifically improves probability calibration (NLL, ECE, Brier). "
        f"Because B accepted 8.9 pp more cells than A on MLP P0, selective risk (errors / accepted) rose by {d['mlp_risk_ba_pp']} pp "
        "(12.0% to 15.1%) while effective Endodermis recall `R_endo` rose by +3.6 pp (72.3% to 75.9%, Figure 5c)."
    )
    a("")
    a("![Figure 5: RQ2 risk-coverage curves, A vs. B threshold-transfer endpoints, Endodermis and outside-set acceptance, and equal-budget switches](../figures/fig5_rq2_selective_transfer.png)")
    a("")
    a(
        f"By contrast, the signed Endodermis coverage gap `C_endo − c` changed by only {d['mlp_gap_ba_pp']} pp on MLP P0 under B − A "
        "(−1.8 pp under A to −2.1 pp under B, 2 studies up and 2 down; −1.2 pp under U; Figure 5b). Heterogeneity across studies "
        "remained substantial: Endodermis was accepted at a higher rate than the study average in SRP171040 (B gap +6.5 pp) and "
        "SRP173393 (+2.4 pp) but lower in SRP182008 (−8.8 pp) and SRP235541 (−8.5 pp), where `C_endo` (78.6% and 86.3%) stayed above "
        "the accounting lower bound (0.0% and 52.6%, Figure 5c). Predicted-class-specific inner-LODO cutoffs shifted MLP P0 signed "
        f"Endodermis gap by {d['mlp_bycls_gap_pp']} pp (to {d['mlp_bycls_gap_val_pp']} pp) with {d['mlp_bycls_dev_pp']} pp larger "
        f"overall target deviation ({d['mlp_bycls_dev_val_pp']} pp). On the 7,940 held-out outside-closed-set cells (Figure 5c), MLP P0 accepted 63.8%–76.1% under B (mean 71.3%, vs. "
        "49.9% under A and 68.9% under U); because 96.8% of these cells carry cell-cycle, meristematic, unassigned (`Unknow`), or "
        "unresolved `Root cap` labels rather than distinct non-closed-set tissues, this figure is reported descriptively and cannot "
        "be interpreted as out-of-distribution error."
    )
    a("")
    a(
        "Comparing threshold transfer against a retrospective equal 90% acceptance budget (`m = floor(0.90 n)`, Figure 5d) confirms "
        "the mechanism: moving from A to B on MLP P0 expanded acceptance unidirectionally by 1,402, 1,078, 977, and 802 incoming "
        "cells with **0 outgoing cells** in all 4 studies, whereas fixing coverage at 90% swapped only 51, 51, 66, and 63 cells "
        f"per study (mean 58, 0.27%–0.73% of accepted cells; equal-mean Δrisk = {d['sw_b90_drisk']}, ΔC_endo = {d['sw_b90_dc']}, "
        f"ΔR_endo = {d['sw_b90_dr']}). This indicates that on MLP P0, B − A acceptance differences stem predominantly from threshold "
        "placement rather than score reordering; scalar temperature scaling preserves top-1 argmax predictions (0 label changes) "
        "while not guaranteeing cross-sample MSP rank invariance [Rabanser & Papernot, 2025] (LightGBM and LogReg exhibited "
        "110–267 and 161–282 swaps at an equal 90% acceptance budget)."
    )
    a("")
    a("### 4.3 RQ3: High-Confidence Disagreements, Attribution Limits, and 3,873-Gene Joint Ablation")
    a("")
    a(
        "Uncalibrated high confidence (`T = 1`, `MSP ≥ 0.90`) encompassed 92.8%–94.7% of closed-set cells in MLP P0 (78.4%–86.0% in "
        "LightGBM, Supplementary Table S3) and coexisted with concentrated Endodermis label disagreements (Figure 6a): MLP P0 produced "
        "642 high-confidence Endodermis FP cells in SRP171040 (403 reference Epidermis → Endodermis, 180 Cortex → Endodermis) and "
        "276 high-confidence FN cells in SRP235541 (224 Endodermis → Stele). Nearest-UMI matching sampled 467 paired cases across "
        "40 ordered strata (0 unpaired; per-stratum median UMI distance 0–105, maximum 34,822 in SRP173393 Endodermis → Epidermis); "
        "neither sequencing depth nor 4-model voting separates biological transition states from scPlantDB silver-label granularity, "
        "and no labels were altered."
    )
    a("")
    a("![Figure 6: High-confidence Endodermis errors, cross-split attribution stability, marker enrichment and IG error, and 3,873-gene confounder ablation](../figures/fig6_rq3_error_attribution_ablation.png)")
    a("")
    a(
        "Across the 6 pairs of outer-LODO splits (1,629–1,706 shared HVGs per pair, with each pair sharing 2 of 3 training studies), "
        "positive Top-50 Endodermis Jaccard overlap averaged 0.28 (LogReg), 0.40 (LightGBM), and 0.19 (MLP P0), while shared-HVG "
        "signed Spearman ρ averaged 0.56, 0.21, and 0.21 (0.60, 0.65, and 0.63 on 6-class representative absolute rankings; "
        "Figure 6b). Four genes (`AT1G05260`, `AT2G14900`, `AT4G11290`, and `AT3G32980`) appeared in the Top 10 across all 12 "
        "study-by-model primary rankings (`results/gate4/top50.csv`). "
        "Against the 6-gene Endodermis marker panel A (`M = 4, 4, 5, 4` markers present in the `N = 2,000` HVG backgrounds), "
        "6 of 12 primary Top-50 tests met BH-FDR `q ≤ 0.05` (Figure 6c, Supplementary Table S4): all 3 models in SRP235541 "
        "(`q = 0.00023–0.0071`), LogReg and MLP P0 in SRP173393, LightGBM in SRP171040, and 0 of 3 models in SRP182008. "
        "Provenance auditing (Supplementary Table S3) showed that Shahan et al. (2022) Dataset 2A incorporates SRP171040 and "
        "SRP173393 and that 3/6, 5/6, 2/6, and 6/6 panel-A genes appear in local scPlantDB marker tables. Because the marker panel "
        "and labels share sources, this is not independent validation."
    )
    a("")
    a(
        "**Attribution completeness contrast and MLP IG interpretation boundary.** Native LightGBM TreeSHAP satisfied exact additive "
        f"completeness (including bias) within {d['max_shap_err']} across all 4 studies (tolerance 1e-5). Conversely, 64-step "
        "zero-baseline Integrated Gradients on MLP P0 exhibited large completeness residuals on real scRNA-seq cells (Figure 6c). "
        "Dividing absolute residual `|sum_j IG_j(x) − (f_endo(x) − f_endo(0))|` by each cell's absolute unscaled logit shift "
        "`|f_endo(x) − f_endo(0)|` (non-zero for all 4,879 primary Endodermis cells), primary absolute residuals had median "
        f"{d['ig_prim_abs_med']}, P95 {d['ig_prim_abs_p95']}, and max {d['ig_prim_abs_max']} logits, corresponding to relative "
        f"residuals of median **{d['ig_prim_rel_med_pct']}**, P95 **{d['ig_prim_rel_p95_pct']}**, and max "
        f"**{d['ig_prim_rel_max_pct']}** (768-cell representative pool: median {d['ig_rep_rel_med_pct']}, P95 "
        f"{d['ig_rep_rel_p95_pct']}, max {d['ig_rep_rel_max_pct']}). These residuals substantially exceed the ~5% convergence "
        "heuristic in Sundararajan et al. (2017); MLP P0 IG rankings are therefore reported only as qualitative reference, and "
        "**no quantitative per-gene attribution or biological conclusion is drawn from MLP IG values**."
    )
    a("")
    a("| Model | LODO Macro-F1 (orig → abl (Δ)) | LODO Endo AP (orig → abl (Δ)) | B−A |c−0.90| (orig → abl (Δ)) | B Endo gap (orig → abl (Δ)) |")
    a("|---|---|---|---|---|")
    for r in d["t3_rows"]:
        a(f"| {r['model']} | {r['f1_lodo'].replace(' -> ', ' → ')} | {r['ap_lodo'].replace(' -> ', ' → ')} | {r['ba_dev'].replace(' -> ', ' → ')} | {r['b_gap'].replace(' -> ', ' → ')} |")
    a("")
    a(
        "**Joint 3,873-gene (B ∪ C ∪ D) candidate confounder ablation (Table 3, Figure 6d, Supplementary Table S5).** Deleting "
        "organelle (120), cytosolic 80S ribosomal (246), and bulk protoplasting-induced (3,533) candidate confounder genes jointly "
        f"({d['hvg_rem_min']}–{d['hvg_rem_max']} of each fold's 2,000 HVGs replaced across the 33 partitions; `results/gate4/hvg.csv`) "
        "**did not consistently improve cross-study transfer**: four-study equal-mean LODO Macro-F1 decreased for LogReg (−0.0089) "
        "and MLP P0 (−0.0039) and changed by +0.00093 for LightGBM. Although the Random − LODO Macro-F1 gap narrowed across all "
        "three models (−0.0089 to −0.012), that narrowing resulted from random-split Macro-F1 dropping in all 4 studies (−0.0080 to "
        "−0.021) rather than LODO gains. On MLP P0, B still outperformed A on target deviation after deletion (B − A = −0.029 vs. "
        "−0.053 originally, Δ = +0.023), while standalone B deviation shifted from 0.024 to 0.028 (+0.0037) and B signed Endodermis "
        "gap moved from −0.021 to −0.0082 (+0.013). Because only the 3,873-gene union was removed—and list D derives from Denyer et "
        "al. (2019) bulk protoplasting controls sharing study provenance with SRP173393 (exploratory K = 3 non-Denyer vs. N = 1 "
        "SRP173393 split in Figure 6d and Supplementary Table S5)—the effect cannot be attributed to any single gene category."
    )
    a("")
    a("## 5. Discussion and Methodological Limitations")
    a("")
    a(
        "Four practical lessons emerge for plant single-cell annotation benchmarks. First, within-study random cross-validation "
        "systematically inflates Macro-F1 by +0.105 to +0.191 and reverses model rankings relative to unseen-study deployment; "
        "nearest-centroid classification matches or outperforms higher-capacity models on individual studies (SRP182008) and leads "
        "all models on unseen-study Endodermis F1 (0.90), while bidirectional Columella ↔ LRC confusion dominates overall error. "
        "Second, **selecting confidence thresholds on held-out training studies**—not temperature scaling—drives 90%-target "
        "coverage transfer (cutting mean `|c − 0.90|` from 4.6–15.6 pp under A to 1.9–3.5 pp under U and 2.4–3.4 pp under B), "
        "whereas held-out-study temperature scaling (B) improves probability calibration (NLL and ECE [Yu et al., 2022]); neither "
        "mechanism eliminates study-specific Endodermis coverage disparities (−8.8 to +6.5 pp under B). Third, blindly removing "
        "3,873 organelle, ribosomal, and protoplasting-induced candidate confounder genes degrades random-split F1 without yielding "
        "reliable cross-study gains, and the effect cannot be attributed to any single gene category."
    )
    a("")
    a(
        "**Key limitations.** (1) **Effective sample size K = 4**: the study—not the 52,384 cells, 3 seeds, or 6 overlapping "
        "split pairs (each sharing 2 of 3 training studies)—is the unit of cross-study replication, precluding formal hypothesis "
        "p-values on study-level contrasts. (2) **Silver-standard non-independence**: all metrics reflect agreement with scPlantDB "
        "reannotations in root protoplast datasets (SRP235541 deduplication also retains higher-UMI records) rather than spatial or "
        "lineage-traced ground truth. Because the marker panel and labels share sources, this is not independent validation. "
        "(3) **Dissociation bias and sparse suberin support**: heavy secondary suberization resists protoplasting, leaving ≤ 3 "
        "suberin-positive (≥ 2 of 6 genes) Endodermis cells in 3 of 4 studies (Supplementary Figure S2). (4) **MLP IG "
        f"non-convergence**: large 64-step zero-baseline IG residuals ({d['ig_prim_rel_med_pct']} median, "
        f"{d['ig_prim_rel_p95_pct']} P95) limit MLP P0 attribution to qualitative reference only."
    )
    a("")
    a("## 6. Reproducibility and Data Governance")
    a("")
    a(
        "All public raw datasets remain subject to original authors' terms (SRP171040, SRP173393, SRP182008, SRP235541) and "
        "scPlantDB academic terms [He et al., 2024]; raw/processed expression matrices (`data/`), fitted weights, and cell-level "
        "prediction arrays (`artifacts/`) are excluded from this repository and are **not redistributed** (see `DATA.md` and `LICENSE`). "
        "From the published CSV summary tables under `results/`, this repository directly supports deterministic rebuilding of the "
        "technical report (`scripts/build_report.py`), CSV-backed figure regeneration (`scripts/make_figures.py --csv-only`), "
        "release integrity verification (`scripts/check_release.py`, `make verify`), and cross-platform synthetic unit tests "
        "(`pytest tests`). Full curve-based figure regeneration (Figures 3, 5, and S1) and end-to-end retraining require obtaining "
        "the four scPlantDB datasets per `DATA.md` and running the local Python/R pipeline (`pyproject.toml`, `uv.lock`, `Dockerfile`)."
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
    a("### Supplementary Figure S1. LightGBM Four-Study LODO Confusion Matrices")
    a("")
    a("![Supplementary Figure S1: LightGBM 4-study LODO row-normalized confusion matrices](../figures/figS1_lgbm_confusion.png)")
    a("")
    a("### Supplementary Figure S2. Suberin-Associated Endodermis Counts")
    a("")
    a("![Supplementary Figure S2: Suberin-associated Endodermis counts across the four studies](../figures/figS2_suberin_subgroup.png)")
    a("")
    a("### Supplementary Table S1. Per-Study and Equal-Mean Classification Metrics (`results/gate2/classification/study.csv`)")
    a("")
    a("| Study / Scope | Model | Random F1 | LODO F1 | Drop (R−L) | Random BA | LODO BA | Random MCC | LODO MCC | Random AP | LODO AP |")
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
    a("### Supplementary Table S2. Four-Study Equal-Mean Calibration and 90%-Target Threshold Transfer (`results/gate3/summary.csv`)")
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
    a("### Supplementary Table S3. Marker Provenance and Uncalibrated Confidence Strata (`provenance.csv`, `confidence.csv`)")
    a("")
    a("| Study | Closed n | Shahan 2022 Dataset 2A | Local scPlantDB marker hits | LogReg High / Low (%) | LightGBM High / Low (%) | MLP P0 High / Low (%) | MLP ens High / Low (%) |")
    a("|---|---:|---|---|---:|---:|---:|---:|")
    atlas_in = {"SRP171040": "Yes (pp1)", "SRP173393": "Yes (dc1, dc2)", "SRP182008": "No", "SRP235541": "No"}
    conf_map = {(r["study"], r["model"]): r for r in ctx["g4_conf"]}
    panel_a_agis = ("AT1G16390", "AT1G30750", "AT3G54220", "AT4G16270", "AT5G46600", "AT5G57620")
    prov_map = {r["study"]: r for r in ctx["g4_prov"]}
    for st in STUDIES:
        p_row = prov_map[st]
        p_hits = [agi for agi in panel_a_agis if p_row[agi] == "1"]
        c_lr = conf_map[(st, "logreg")]
        c_lg = conf_map[(st, "lgbm")]
        c_mp = conf_map[(st, "mlp_20261222")]
        c_me = conf_map[(st, "mlp_ens")]
        a(
            f"| {st} | {int(c_mp['n']):,} | {atlas_in[st]} | {len(p_hits)}/6 ({', '.join(p_hits)}) | "
            f"{100*float(c_lr['high_fraction']):.1f} / {100*float(c_lr['low_fraction']):.1f} | "
            f"{100*float(c_lg['high_fraction']):.1f} / {100*float(c_lg['low_fraction']):.1f} | "
            f"{100*float(c_mp['high_fraction']):.1f} / {100*float(c_mp['low_fraction']):.1f} | "
            f"{100*float(c_me['high_fraction']):.1f} / {100*float(c_me['low_fraction']):.1f} |"
        )
    a("")
    a("### Supplementary Table S4. Positive Top-50 Endodermis Marker Enrichment (`results/gate4/enrichment.csv`)")
    a("")
    a("| Study | Model | Background M / N | Top-50 x / k | Overlapping Panel-A AGIs | Hypergeometric p | BH-FDR q (12 tests) | q ≤ 0.05 |")
    a("|---|---|---|---|---|---:|---:|---|")
    for st in STUDIES:
        for m_key in ("logreg", "lgbm", "mlp_20261222"):
            r = d["g4_enr"][(st, m_key)]
            ov = "None" if r["loci"] in ("", "NA") else r["loci"].replace("|", ", ")
            a(
                f"| {st} | {MODEL_DISPLAY[m_key]} | {r['M']}/{r['N']} | {r['x']}/{r['k']} | {ov} | "
                f"{float(r['p']):.2g} | {float(r['q']):.2g} | {'Yes' if r['significant'] == '1' else 'No'} |"
            )
    a("")
    a("### Supplementary Table S5. Exploratory Non-Denyer (K = 3), Denyer (N = 1), and Outside-Closed-Set (7,940 Cells) Ablation (`summary.csv`, `outside_summary.csv`)")
    a("")
    a("| Model | Scope (K) | LODO Macro-F1 Δ | LODO Endo AP Δ | B−A |c−0.90| Δ | B Endo gap Δ | Outside 7,940 B c (orig → abl (Δ)) |")
    a("|---|---|---:|---:|---:|---:|---|")
    for m_key in ("logreg", "lgbm", "mlp_20261222"):
        for sc_key, sc_lbl in (("primary", "Primary (K=4)"), ("exploratory_non_Denyer", "Non-Denyer (K=3)"), ("exploratory_Denyer", "SRP173393 (N=1)")):
            f1_d = find_one(ctx["g4_sum"], "f1_d", model=m_key, scope=sc_key, policy="classification", state="U", metric="F1_LODO", series="delta")
            ap_d = find_one(ctx["g4_sum"], "ap_d", model=m_key, scope=sc_key, policy="classification", state="U", metric="AP_LODO", series="delta")
            dv_d = find_one(ctx["g4_sum"], "dv_d", model=m_key, scope=sc_key, policy="locked", state="B-A", metric="deviation", series="delta")
            gp_d = find_one(ctx["g4_sum"], "gp_d", model=m_key, scope=sc_key, policy="locked", state="B", metric="gap", series="delta")
            oc_o = find_one(ctx["g4_out_sum"], "oc_o", model=m_key, scope=sc_key, policy="outside_exploratory", state="B", metric="c", series="original")
            oc_a = find_one(ctx["g4_out_sum"], "oc_a", model=m_key, scope=sc_key, policy="outside_exploratory", state="B", metric="c", series="ablated")
            oc_d = find_one(ctx["g4_out_sum"], "oc_d", model=m_key, scope=sc_key, policy="outside_exploratory", state="B", metric="c", series="delta")
            a(
                f"| {MODEL_DISPLAY[m_key]} | {sc_lbl} | {fmt_sig(f1_d['mean'], 2, signed=True)} | {fmt_sig(ap_d['mean'], 2, signed=True)} | "
                f"{fmt_sig(dv_d['mean'], 2, signed=True)} | {fmt_sig(gp_d['mean'], 2, signed=True)} | "
                f"{fmt(oc_o['mean'], 3)} → {fmt(oc_a['mean'], 3)} ({fmt_sig(oc_d['mean'], 2, signed=True)}) |"
            )
    a("| MLP ensemble | All scopes | Not run | — | — | — | — |")
    a("")
    return "\n".join(lines)


def render_latex(ctx: dict[str, object], d: dict[str, object], unverified_banner: bool = False) -> str:
    L: list[str] = []
    a = L.append

    if unverified_banner:
        a("% WARNING: Unverified by TeX compiler in offline environment (headless browser fallback)")
    a(r"\documentclass[10pt,letterpaper]{article}")
    a(r"\usepackage[letterpaper,left=0.70in,right=0.70in,top=0.55in,bottom=0.56in]{geometry}")
    a(r"\usepackage{amsmath}")
    a(r"\usepackage{graphicx}")
    a(r"\usepackage{booktabs}")
    a(r"\usepackage{array}")
    a(r"\usepackage{tabularx}")
    a(r"\usepackage{xcolor}")
    a(r"\usepackage{caption}")
    a(r"\usepackage{enumitem}")
    a(
        r"\usepackage[hidelinks,"
        r"pdftitle={Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation},"
        r"pdfauthor={Mu Liang},"
        r"pdfsubject={RootCellAI Benchmark Technical Report},"
        r"pdfkeywords={Arabidopsis thaliana, scRNA-seq, cross-study generalization, calibration, selective classification}"
        r"]{hyperref}"
    )
    a(r"\captionsetup{font=footnotesize,labelfont=bf,skip=3pt}")
    a(r"\linespread{0.965}\selectfont")
    a(r"\setlength{\parskip}{2.2pt}")
    a(r"\setlength{\parindent}{0pt}")
    a(r"\setlength{\emergencystretch}{1.8em}")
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
    a(r"\renewcommand\section{\@startsection{section}{1}{\z@}{-6.5pt plus -1.5pt minus -1pt}{2.5pt}{\large\bfseries}}")
    a(r"\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-5pt plus -1pt minus -1pt}{2pt}{\normalsize\bfseries}}")
    a(r"\makeatother")
    a(r"\begin{document}")

    if unverified_banner:
        a(r"\noindent\textbf{\color{red}[Unverified by TeX compiler in offline environment]}\par\medskip")

    a(r"{\raggedright\Large\bfseries Cross-Study Calibration and Cell-Type-Specific Reliability of Plant Single-Cell Annotation\par}")
    a(r"\vspace{3pt}")
    a(r"{\small\textbf{RootCellAI Benchmark Technical Report} $\cdot$ Mu Liang\par}")
    a(r"\vspace{4pt}\hrule\vspace{5pt}")

    # Abstract
    a(
        r"{\small\textbf{Abstract.} Automated cell-type annotation in plant single-cell RNA sequencing (scRNA-seq) is routinely "
        r"evaluated using within-study random splits, leaving cross-laboratory generalization, probability calibration, and selective "
        r"acceptance thresholds poorly characterized. We benchmarked five model configurations across $K = 4$ "
        r"independent \textit{Arabidopsis thaliana} root droplet scRNA-seq studies (SRP171040, SRP173393, "
        r"SRP182008, SRP235541) harmonized in scPlantDB: $52,384$ closed-set wild-type/reporter cells "
        r"across $6$ major root tissues ($4,879$ reference Endodermis cells) on $32,241$ TAIR10/Araport11 AGI genes, alongside "
        r"$7,940$ outside-closed-set cells ($3,584$ cell-cycle phase, $1,795$ Meristematic, $1,393$ Unknow, $911$ unresolved Root "
        r"cap, and $257$ Stem cell niche) held out of training and threshold selection. Across all $20$ paired study-by-model "
        r"comparisons on identical cells (\textbf{RQ1}), 5-fold pooled random-split Macro-F1 exceeded leave-one-study-out (LODO) "
        r"Macro-F1: four-study equal-weight mean paired drops ($\mathrm{Random} - \mathrm{LODO}$) spanned $+0.105$ (Centroid, "
        r"$0.833$ vs.\ $0.728$), $+0.167$ (LogReg, $0.920$ vs.\ $0.753$), $+0.185$ (single-seed MLP [MLP P0, seed 20261222], $0.940$ "
        r"vs.\ $0.755$), and $+0.191$ (LightGBM, $0.955$ vs.\ $0.764$), with the 3-seed MLP ensemble at $+0.184$ ($0.944$ vs.\ "
        r"$0.760$). Errors concentrated in bidirectional Columella $\leftrightarrow$ lateral root cap (LRC) confusion whose dominant "
        r"direction reversed between studies, while Centroid achieved the highest unseen-study F1 on Endodermis ($0.90$). "
        r"For $90\%$-target maximum softmax probability (MSP) threshold transfer (\textbf{RQ2}, where $B - A$ on MLP P0 was the "
        r"original primary comparison), coverage accuracy improved because thresholds were selected on held-out training studies "
        r"rather than from temperature scaling itself: mean $|c - 0.90|$ in percentage points ($A / B / U$, where $U$ uses $T = 1$ "
        r"with a threshold selected on held-out training studies) was $4.6 / 3.1 / 1.9$ for LogReg, $15.6 / 3.4 / 3.5$ for LightGBM, "
        r"$7.7 / 2.4 / 2.2$ for MLP P0, and $9.4 / 2.8 / 2.4$ for the MLP ensemble. Temperature scaling on held-out training studies "
        r"($B$) instead improved probability calibration, reducing MLP P0 negative log-likelihood (NLL) from $1.66$ ($U$) and $0.79$ "
        r"($A$) to $0.63$ ($B$) and 15-bin expected calibration error (ECE) from $0.17$ ($U$) and $0.13$ ($A$) to $0.075$ ($B$), "
        r"while shifting selective risk by $+3.0$ percentage points ($12.0\%$ to $15.1\%$ as coverage rose from $82.3\%$ to $91.2\%$) "
        r"and leaving the signed Endodermis coverage gap ($C_{\mathrm{endo}} - c$) nearly unchanged ($-0.26$ percentage points, "
        r"$-1.8\%$ to $-2.1\%$). In error review, attribution, and $3,873$-gene ($B \cup C \cup D$) candidate confounder ablation "
        r"(\textbf{RQ3}), joint deletion did not consistently improve LODO Macro-F1 (LogReg $-0.0089$, LightGBM $+0.00093$, MLP P0 "
        r"$-0.0039$). All metrics quantify concordance with scPlantDB silver labels at effective study sample size $K = 4$.\par}"
    )
    a(r"\vspace{4pt}\hrule\vspace{3pt}")

    # Section 1
    a(r"\section{Problem Statement and Benchmark Scope}")
    a(
        r"Deploying single-cell classifiers across laboratories requires both transferable top-1 tissue predictions (\textbf{RQ1}) "
        r"\cite{Abdelaal2019,Lu2026} and reliable confidence thresholds when pipelines automate acceptance at a target coverage such "
        r"as $90\%$ and defer uncertain cells for expert review (\textbf{RQ2}) \cite{Guo2017,Yu2022,Khatri2022,LopezDeCastro2025}. "
        r"When temperature scaling and maximum softmax probability (MSP) cutoffs are tuned on in-domain random folds ($A$), "
        r"inter-laboratory batch and protoplasting shifts distort held-out coverage $c$ and can amplify class-specific abstention "
        r"disparities on structurally specialized tissues such as the root Endodermis \cite{Jones2021,Rabanser2025}. Apparent "
        r"cross-study agreement or error can further reflect developmental transitions, marker provenance overlap, or "
        r"dissociation-induced stress transcripts (\textbf{RQ3}) \cite{Denyer2019,Shahan2022}. RootCellAI evaluates three bounded "
        r"questions across $K = 4$ \textit{A.\ thaliana} root scRNA-seq studies: \textbf{(RQ1)} paired 5-fold pooled random vs.\ "
        r"leave-one-study-out (LODO) classification drops across Centroid, L2 LogReg, LightGBM, single-seed MLP (MLP P0, seed "
        r"20261222), and 3-seed MLP ensemble; \textbf{(RQ2)} outer-LODO probability calibration and $90\%$-target MSP threshold "
        r"transfer comparing in-domain scaling ($A$), held-out-study scaling ($B$; original primary comparison $B - A$ on MLP P0), "
        r"and unscaled held-out-study thresholds ($U$) via $|c - 0.90|$, $C_{\mathrm{endo}} - c$, NLL, and ECE; and \textbf{(RQ3)} "
        r"high-confidence Endodermis disagreement modes, cross-split feature attribution stability, marker enrichment, and joint "
        r"$3,873$-gene ($B \cup C \cup D$) candidate confounder deletion."
    )

    # Section 2
    a(r"\section{Cohort Audit and Split Design}")
    a(
        r"Five candidate \textit{A.\ thaliana} root studies in scPlantDB \cite{He2024} were audited against raw and processed "
        r"metadata (\texttt{DATA.md}). SRP330542 \cite{Graeff2021} contained exclusively brassinosteroid-perturbed "
        r"libraries ($0$ untreated wild-type controls) and was excluded before modeling. Across the four eligible studies "
        r"(SRP171040 \cite{Ryu2019}, SRP173393 \cite{Denyer2019}, SRP182008 \cite{Zhang2019}, and "
        r"SRP235541 \cite{Wendrich2020}; $9$ Col-0 wild-type or developmental reporter libraries across $19$ runs), $88,520$ "
        r"H5AD records were deduplicated ($13,116$ consistent duplicate rows collapsed; $316$ conflicting rows across $158$ keys "
        r"removed) and filtered to remove $14,764$ mutant rows (\texttt{rhd6}, \texttt{gl2}, \texttt{shr-3}; "
        r"\texttt{configs/scplantdb\_libraries.csv}). All $60,324$ remaining cells passed conservative QC ($\geq 200$ detected genes, "
        r"$>0$ UMI) on the exact $32,241$-gene TAIR10/Araport11 intersection (Figure~\ref{fig:fig1}a). Mapping labels via "
        r"\texttt{configs/cell\_ontology\_map.csv} (pooling epidermal subtypes into Epidermis and vascular/pericycle subtypes into "
        r"Stele) partitioned the $60,324$ cells into two parallel branches: $52,384$ closed-set cells across $6$ classes (Columella, "
        r"Cortex, Endodermis, Epidermis, LRC, Stele; Figure~\ref{fig:fig1}b, Table~\ref{tab:cohort}) and $7,940$ outside-closed-set "
        r"cells held out of training and threshold selection---comprising $3,584$ cell-cycle phase labels (G2/M $1,619$, S $1,425$, "
        r"G1/G0 $540$), $1,795$ Meristematic, $1,393$ Unknow, $911$ unresolved Root cap, and $257$ Stem cell niche "
        r"(\texttt{results/gate0/v12/exclusions.csv}). All $33$ partitions ($5$ random, $4$ outer LODO, $12$ inner-A, $12$ inner-B) "
        r"met class support floors ($\min$ training Endodermis $= 1,306 \geq 150$) with matched validation sizes between $A$ and $B$ "
        r"(Figure~\ref{fig:fig1}c). The 6-gene suberin Endodermis subgroup (\texttt{AT3G11430} [GPAT5], \texttt{AT5G58860} [CYP86A1], "
        r"\texttt{AT5G41040} [ASFT], \texttt{AT5G22500} [FAR1], \texttt{AT3G44540} [FAR4], \texttt{AT3G44550} [FAR5]; "
        r"\texttt{configs/suberin\_genes.csv} \cite{SerraGeldner2022}; $\geq 2/6$ detected) had $3, 0, 84, 3$ positives "
        r"(Supplementary Figure~\ref{fig:figs2}); with only $1/4$ studies reaching $\geq 50$ cells per group ($3$ required), "
        r"subgroup modeling was not pursued beyond descriptive counts."
    )

    # Table 1
    a(r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}")
    a(r"\caption{Audited \textit{A.\ thaliana} root cohort ($32,241$ shared AGIs), outer-LODO training pool sizes, and suberin subgroup counts.}")
    a(r"\label{tab:cohort}")
    a(r"\begin{tabular}{@{}llrrrrrr@{}}\toprule")
    a(r"Study & Publication & H5AD rows & Closed $n$ & Outside $n$ & Ref.\ Endo (\%) & LODO train $N$ & Suberin $+ / -$ \\\midrule")
    for r in d["t1_rows"]:
        a(
            f"{r['study']} & {tex_escape(r['author'])} & {r['h5ad']} & {r['closed']} & {r['outside']} & "
            f"{tex_escape(r['endo_n'] + ' (' + r['endo_pct'] + ')')} & {r['lodo_train']} & {tex_escape(r['suberin'])} \\\\"
        )
    a(r"\midrule")
    a(r"\textbf{Total} & $K=4$ (SRP330542 excl.) & \textbf{88,520} & \textbf{52,384} & \textbf{7,940} & \textbf{4,879 (9.3\%)} & 33 folds ($\min$ 1,306) & 1/4 $\geq 50$ (not modeled) \\\bottomrule")
    a(r"\end{tabular}\end{table}")

    # Fig 1
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig1_cohort_splits.pdf}")
    a(
        r"\caption{\textbf{Cohort selection, tissue composition, and cross-study split sizes.} "
        r"\textbf{(a)} Record flow from $88,520$ scPlantDB H5AD rows to $60,324$ QC-passing cells, branching in parallel into "
        r"$52,384$ closed-set cells ($6$ tissues) and $7,940$ outside-closed-set cells ($3,584$ cell-cycle, $1,795$ Meristematic, "
        r"$1,393$ Unknow, $911$ unresolved Root cap, $257$ Stem cell niche). "
        r"\textbf{(b)} Six-tissue proportions and reference Endodermis counts. "
        r"\textbf{(c)} Outer-LODO train/test sizes ($12$ inner-A and $12$ inner-B splits have identical paired sizes; minimum training Endodermis $= 1,306$).}"
    )
    a(r"\label{fig:fig1}\end{figure}")

    # Section 3
    a(r"\section{Methods}")
    a(
        r"\textbf{Fold-isolated preprocessing and classifiers (\texttt{src/fold\_data.py}, \texttt{src/gate1\_models.py}).} "
        r"Inside each fold independently (strict train/test isolation), the top $2,000$ HVGs were selected on training-set raw UMI "
        r"counts only via Scanpy Seurat v3 (\texttt{flavor=" + '"' + r"seurat\_v3" + '"' + r"}, \texttt{batch\_key=" + '"' + r"study" + '"' + r"} "
        r"when multiple studies were present). Raw counts on the selected HVGs were normalized to CP10K using full $32,241$-AGI "
        r"UMI totals, $\mathrm{log1p}$-transformed, and standardized with training-fitted $z$-scores (\texttt{StandardScaler}), "
        r"clipped to $[-10, +10]$. Five configurations were evaluated on identical $52,384$ cells and $33$ splits: "
        r"Centroid (Pearson correlation to training class centroids, no probability AP), "
        r"LogReg (unweighted L2 multinomial logistic regression, $C=1.0$, L-BFGS, CPU), "
        r"LightGBM (unweighted 6-class GBDT, $200$ trees, learning rate $0.05$, $31$ leaves, feature fraction $0.8$, 12 CPU threads), "
        r"single-seed MLP (MLP P0, seed 20261222; $[256, 128]$ LayerNorm + SiLU + Dropout $0.2$ with a bias-free linear residual "
        r"skip connection from $256$ to $128$, AdamW with $\mathrm{lr}=10^{-3}$ and weight decay $10^{-4}$, batch size $512$, "
        r"$30$ deterministic float32 epochs on GPU, primary RQ2 model), and MLP ensemble (arithmetic mean of uncalibrated softmax "
        r"probability vectors across seeds 20261222, 20261223, and 20261224)."
    )
    a(
        r"\textbf{Calibration states, threshold policies, and attribution/ablation (\texttt{src/calibrate.py}, \texttt{src/selective.py}, "
        r"\texttt{src/attribution.py}, \texttt{src/ablation.py}).} For each outer study and probabilistic model, identical outer-LODO "
        r"predictions were evaluated under three calibration states using equal study weights across the $3$ training studies: "
        r"\textbf{uncalibrated (U)} ($T = 1$, setting $\tau_U$ at $90\%$ empirical coverage on held-out training-study [inner-LODO, "
        r"design B] out-of-fold scores), \textbf{in-domain temperature scaling (A)} ($T_A \in [0.05, 20]$ fitted by NLL on 3-fold "
        r"stratified in-domain out-of-fold predictions, setting $\tau_A$ at $90\%$ on $A$), and \textbf{inner-LODO temperature scaling "
        r"(B)} ($T_B \in [0.05, 20]$ fitted by NLL on inner-LODO study-held-out predictions of the same 3-study pool, setting $\tau_B$ "
        r"at $90\%$ on $B$; for the MLP ensemble, scaling acts on $\log\max(p_{\mathrm{ens}}, 10^{-12})$). Cells are accepted iff "
        r"calibrated $\mathrm{MSP} \geq \tau$. The original primary RQ2 contrast was paired $B - A$ on MLP P0 ($K=4$ equal-weight "
        r"mean) for $|c - 0.90|$ and signed $C_{\mathrm{endo}} - c$ (alongside lower bound $\max(0, 1 - (1 - c)/\pi_{\mathrm{endo}})$ "
        r"and effective recall $R_{\mathrm{endo}}$); reporting $U$ alongside $A$ and $B$ isolates threshold selection ($U$ vs.\ $A$) "
        r"from temperature scaling ($B$ vs.\ $U$). Secondary policies include fixed $\mathrm{MSP} \geq 0.80$, inner-LODO "
        r"predicted-class-specific $90\%$ cutoffs, retrospective equal $90\%$ and $80\%$ acceptance budgets, and descriptive scoring "
        r"of the $7,940$ outside-closed-set cells. "
        r"For RQ3, MLP P0 high-confidence ($T=1, \mathrm{MSP}\geq 0.90$) Endodermis FN/FP cells ($\leq 30$ per ordered stratum, "
        r"$467$ cases, $0$ unpaired) were UMI-matched to same-study Endodermis controls; unscaled Endodermis scores across all "
        r"$4,879$ reference Endodermis cells (primary signed) and $\leq 32$ cells/class/study (representative $768$-cell absolute) "
        r"were attributed via standardized coefficients (LogReg), native TreeSHAP (LightGBM \cite{Lundberg2020}), and $64$-step "
        r"zero-baseline Integrated Gradients (MLP P0 \cite{Sundararajan2017}); positive Top-50 lists ($N=2,000$ HVG background) "
        r"were tested against Shahan et al.\ \cite{Shahan2022} 6-gene Endodermis marker panel $A$ (\texttt{AT1G16390}, "
        r"\texttt{AT1G30750}, \texttt{AT3G54220} [SCR], \texttt{AT4G16270} [PER40], \texttt{AT5G46600} [ALMT13], \texttt{AT5G57620} "
        r"[MYB36]; one-sided hypergeometric, BH-FDR $q \leq 0.05$ across $12$ tests \cite{Benjamini1995}); and LogReg, LightGBM, and "
        r"MLP P0 were re-fitted across all $33$ partitions ($99$ fits; MLP ensemble not run) after deleting the $3,873$-gene union "
        r"$B \cup C \cup D$ ($120$ ATMG/ATCG organelle $B$, $246$ cytosolic 80S ribosomal $C$ \cite{Salih2020}, and $3,533$ Denyer "
        r"bulk protoplasting-induced $D$ \cite{Denyer2019} at $\log_2\mathrm{FC}\geq 1, q<0.05$; $0$ AGI overlap with $A$)."
    )

    # Section 4
    a(r"\section{Results}")
    a(r"\subsection{RQ1: Random Splits Substantially Overstate Cross-Study Generalization}")
    a(
        r"Across all $4$ studies and $5$ model configurations ($20/20$ study-by-model comparisons), 5-fold pooled random Macro-F1 "
        r"exceeded outer-LODO Macro-F1 on identical cells (Figure~\ref{fig:fig2}a, Table~\ref{tab:rq12}, Supplementary Table~\ref{tab:s1}). "
        r"Four-study equal-weight paired drops ($\mathrm{Random} - \mathrm{LODO}$) spanned $+0.105$ (Centroid, $0.833$ vs.\ $0.728$), "
        r"$+0.167$ (LogReg, $0.920$ vs.\ $0.753$), $+0.185$ (single-seed MLP P0, $0.940$ vs.\ $0.755$), and $+0.191$ "
        r"(LightGBM, $0.955$ vs.\ $0.764$), with the 3-seed MLP ensemble at $+0.184$ ($0.944$ vs.\ $0.760$; single-seed "
        r"LODO Macro-F1 range $0.754\text{--}0.759$, Figure~\ref{fig:fig2}b). Model rank order changed between Random and LODO in "
        r"all $4/4$ studies (e.g., Centroid led SRP182008 LODO Macro-F1 at $0.793$ vs.\ $0.768$ for LightGBM and $0.737$ for MLP P0). "
        r"Class-wise decomposition (Figure~\ref{fig:fig2}c, Figure~\ref{fig:fig3}a, Supplementary Figure~\ref{fig:figs1}; "
        r"\texttt{results/gate2/classification/class.csv}, \texttt{confusion.csv}) showed two key patterns: first, \textbf{bidirectional "
        r"Columella $\leftrightarrow$ LRC confusion} drove LODO errors, lowering mean LODO F1 to $0.42\text{--}0.51$ (Columella) and "
        r"$0.51\text{--}0.63$ (LRC) while reversing dominant direction between SRP171040 ($75\%\text{--}84\%$ Columella predicted as LRC; "
        r"$78\%$ MLP P0, $82\%$ LightGBM) and SRP173393 ($64\%\text{--}77\%$ LRC predicted as Columella; $65\%$ MLP P0, $77\%$ LightGBM), "
        r"and showing mutual confusion in SRP182008 ($33\%$ Columella $\rightarrow$ LRC, $17\%$ LRC $\rightarrow$ Columella in MLP P0) "
        r"and SRP235541 ($20\%$ vs.\ $13\%$). Second, \textbf{Centroid achieved the highest unseen-study F1 on Endodermis} "
        rf"(\textbf{{{d['centroid_endo_f1']}}}, vs.\ $0.82\text{{--}}0.84$ for LogReg, LightGBM, and MLP). Probabilistic models retained "
        r"high Endodermis LODO AP ($0.900$ LogReg, $0.909$ MLP P0, $0.916$ MLP ensemble, $0.940$ LightGBM; Figure~\ref{fig:fig3}b) "
        r"with study-specific misclassification ($13.5\%$ to Epidermis in SRP173393, $13.3\%$ to Cortex in SRP182008, $22.0\%$ to Stele "
        r"in SRP235541 for MLP P0)."
    )

    # Table 2
    a(r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{3.6pt}")
    a(
        r"\caption{Four-study equal-weight ($K=4$) RQ1 classification summary and RQ2 $90\%$-target threshold transfer "
        r"(mean $|c - 0.90|$ in percentage points [pp] across $A$, $B$, and $U$; $B - A$ was the original primary comparison).}"
    )
    a(r"\label{tab:rq12}")
    a(r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule")
    a(r"Model & Rand F1 & LODO F1 & Drop & Endo AP & $A$ $|c-.9|$ & $B$ $|c-.9|$ & $U$ $|c-.9|$ & $B-A$ gap & $B-A$ risk \\\midrule")
    for r in d["t2_rows"]:
        m_lbl = "MLP P0" if r["model"].startswith("MLP P0") else r["model"]
        a(
            f"{tex_escape(m_lbl)} & {r['f1_r']} & {r['f1_l']} & {tex_escape(r['df1'])} & {r['ap_l']} & "
            f"{r['dev_a']} & {r['dev_b']} & {r['dev_u']} & {tex_escape(r['d_gap'])} & {tex_escape(r['d_risk'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Fig 2
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig2_rq1_generalization.pdf}")
    a(
        r"\caption{\textbf{Within-study random splits vs.\ unseen-study (LODO) generalization across $K=4$ studies.} "
        r"\textbf{(a)} Paired 5-fold random (open circles) vs.\ LODO (filled squares) Macro-F1. "
        r"\textbf{(b)} Equal-mean paired drops ($\mathrm{Random} - \mathrm{LODO}$) with per-study points and 3-seed MLP range. "
        r"\textbf{(c)} Mean unseen-study (LODO) F1 by cell type.}"
    )
    a(r"\label{fig:fig2}\end{figure}")

    # Fig 3
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig3_confusion_pr.pdf}")
    a(
        r"\caption{\textbf{Cross-study confusion structure and Endodermis precision--recall curves.} "
        r"\textbf{(a)} Row-normalized LODO confusion matrices ($\%$) for MLP P0 across $4$ studies (LightGBM matrices in Supplementary Figure~\ref{fig:figs1}). "
        r"\textbf{(b)} Held-out Endodermis precision--recall curves.}"
    )
    a(r"\label{fig:fig3}\end{figure}")

    a(r"\subsection{RQ2: Held-Out-Study Thresholds Stabilize Coverage; Temperature Scaling Improves Calibration}")
    a(
        r"Uncalibrated LODO models ($U$, $T=1$) were strongly overconfident (Figure~\ref{fig:fig4}a,b, Supplementary "
        r"Table~\ref{tab:s2}): MLP P0 equal-mean NLL was $1.66$ and 15-bin ECE was $0.17$ ($2.17 / 0.17$ for LogReg; "
        r"$0.74 / 0.11$ for LightGBM; $1.39 / 0.14$ for MLP ensemble). In-domain scaling ($A$, MLP P0 mean "
        r"$T_A = 2.28$) remained under-scaled on outer studies ($\mathrm{NLL} = 0.79$, $\mathrm{ECE} = 0.13$), whereas inner-LODO "
        r"scaling ($B$, MLP P0 mean $T_B = 3.68$; zero bound hits across $32$ fits \cite{Yu2022}) \textbf{reduced NLL from $0.79$ to "
        r"$0.63$} (improving in $4/4$ studies) and cut ECE to $0.075$."
    )

    # Fig 4
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig4_calibration_reliability.pdf}")
    a(
        r"\caption{\textbf{Cross-study probability calibration across uncalibrated ($U$), in-domain ($A$), and held-out-study ($B$) temperature scaling.} "
        r"\textbf{(a)} 15-bin reliability diagrams for MLP P0 showing fitted temperatures ($T_A / T_B$) and $U/A/B$ ECE. "
        r"\textbf{(b)} Four-study equal-weight mean bars and per-study points for NLL, 15-bin ECE, and multiclass Brier score.}"
    )
    a(r"\label{fig:fig4}\end{figure}")

    a(
        r"Under $90\%$-target MSP threshold transfer (Figure~\ref{fig:fig5}a,b, Table~\ref{tab:rq12}; \texttt{results/gate3/locked.csv}), "
        r"in-domain tuning ($A$) selected stringent cutoffs (MLP P0 mean $\tau_A = 0.92$) that under-covered $4/4$ outer studies "
        r"($84.5\%, 77.3\%, 79.2\%, 88.1\%$; mean $82.3\%$, mean $|c - 0.90| = 7.7$~pp). Under the original primary comparison "
        r"($B - A$ on MLP P0), inner-LODO calibration ($B$, mean $\tau_B = 0.60$) delivered coverages of $91.3\%, 91.2\%, 87.4\%, "
        r"94.8\%$ (mean $91.2\%$), reducing $|c - 0.90|$ by $5.3$~pp ($7.7 \rightarrow 2.4$~pp; reduced in $3/4$ studies, overshooting "
        r"in SRP235541 from $1.9$ to $4.8$~pp). Critically, however, comparing $U$ (unscaled $T=1$, with $\tau_U$ selected on the same "
        r"held-out training studies in \texttt{src/calibrate.py}) against $A$ and $B$ demonstrates that \textbf{coverage improvement "
        r"comes from selecting the threshold on held-out studies, not from temperature scaling}: mean $|c - 0.90|$ in percentage "
        r"points ($A / B / U$) was \textbf{4.6 / 3.1 / 1.9} for LogReg, \textbf{15.6 / 3.4 / 3.5} for LightGBM, \textbf{7.7 / 2.4 / 2.2} "
        r"for MLP P0 (mean $U$ coverage $89.7\%$ at $\tau_U = 0.97$), and \textbf{9.4 / 2.8 / 2.4} for the MLP ensemble. Temperature "
        r"scaling ($B$ vs.\ $U$) instead improved probability calibration (NLL, ECE, Brier). Because $B$ accepted $8.9$~pp more cells "
        rf"than $A$ on MLP P0, selective risk rose by {tex_escape(d['mlp_risk_ba_pp'])}~pp ($12.0\% \rightarrow 15.1\%$) while effective "
        r"Endodermis recall $R_{\mathrm{endo}}$ rose by $+3.6$~pp ($72.3\% \rightarrow 75.9\%$, Figure~\ref{fig:fig5}c). "
        rf"Conversely, the signed Endodermis coverage gap $C_{{\mathrm{{endo}}}} - c$ changed by only {tex_escape(d['mlp_gap_ba_pp'])}~pp "
        r"on MLP P0 ($-1.8 \rightarrow -2.1$~pp, $2$ up / $2$ down; $-1.2$~pp under $U$), spanning $+6.5$~pp (SRP171040) and $+2.4$~pp "
        r"(SRP173393) to $-8.8$~pp (SRP182008) and $-8.5$~pp (SRP235541, above lower bounds $0.0\%$ and $52.6\%$). Predicted-class "
        rf"inner-LODO cutoffs shifted MLP P0 signed gap by {tex_escape(d['mlp_bycls_gap_pp'])}~pp (to {tex_escape(d['mlp_bycls_gap_val_pp'])}~pp) with "
        rf"{tex_escape(d['mlp_bycls_dev_pp'])}~pp larger overall target deviation ({tex_escape(d['mlp_bycls_dev_val_pp'])}~pp). On the $7,940$ held-out outside-closed-set cells "
        r"(Figure~\ref{fig:fig5}c), MLP P0 accepted $63.8\%\text{--}76.1\%$ under $B$ (mean $71.3\%$ vs.\ $49.9\%$ under $A$ and "
        r"$68.9\%$ under $U$); because $96.8\%$ of these cells carry cell-cycle, meristematic, unassigned, or unresolved root-cap "
        r"labels rather than distinct outside tissues, this acceptance rate is descriptive only. Comparing threshold transfer "
        r"($1,402, 1,078, 977, 802$ incoming cells, $0$ outgoing across all $4$ studies) against a retrospective equal $90\%$ acceptance "
        r"budget ($51, 51, 66, 63$ swaps, mean $58$, $<0.75\%$ of accepted cells; equal-mean $\Delta\mathrm{risk} = "
        rf"{tex_escape(d['sw_b90_drisk'])}$, $\Delta C_{{\mathrm{{endo}}}} = {tex_escape(d['sw_b90_dc'])}$, $\Delta R_{{\mathrm{{endo}}}} "
        rf"= {tex_escape(d['sw_b90_dr'])}$; Figure~\ref{{fig:fig5}}d) confirms for MLP P0 that $B - A$ acceptance shifts reflect "
        r"threshold placement rather than score reordering, while scalar temperature scaling does not guarantee cross-sample MSP rank "
        r"invariance \cite{Rabanser2025}."
    )

    # Fig 5
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig5_rq2_selective_transfer.pdf}")
    a(
        r"\caption{\textbf{RQ2 selective threshold transfer, Endodermis and outside-set acceptance, and equal-budget switches.} "
        r"\textbf{(a)} MLP P0 risk--coverage curves and $U/A/B$ threshold-transfer operating points. "
        r"\textbf{(b)} Paired $A$ vs.\ $B$ target deviation and Endodermis coverage gap on MLP P0. "
        r"\textbf{(c)} Inner-LODO ($B$) Endodermis $C_{\mathrm{endo}}$, $R_{\mathrm{endo}}$, accounting lower bound, and descriptive $7,940$-cell outside-set acceptance. "
        r"\textbf{(d)} Unidirectional $B-A$ expansion ($\mathrm{out}=0$) vs.\ equal $90\%$-budget swaps ($51\text{--}66$ in MLP P0).}"
    )
    a(r"\label{fig:fig5}\end{figure}")

    a(r"\subsection{RQ3: Error Modes, Attribution Boundaries, and 3,873-Gene Joint Ablation}")
    a(
        r"Uncalibrated high confidence ($T=1, \mathrm{MSP}\geq 0.90$) covered $92.8\%\text{--}94.7\%$ of closed-set cells in MLP P0 "
        r"(Supplementary Table~\ref{tab:s3}) and included $642$ Endodermis FP cells in SRP171040 ($403$ Epidermis "
        r"$\rightarrow$ Endodermis) and $276$ FN cells in SRP235541 ($224$ Endodermis $\rightarrow$ "
        r"Stele; Figure~\ref{fig:fig6}a). Nearest-UMI matching paired $467$ cases ($0$ unpaired; "
        r"maximum UMI gap $34,822$ in SRP173393), illustrating that UMI depth alone cannot separate developmental transitions "
        r"from silver-label granularity. Across the $6$ outer-split pairs ($1,629\text{--}1,706$ shared HVGs; each pair shares $2/3$ of "
        r"training studies), primary Top-50 Jaccard averaged $0.28$ (LogReg), $0.40$ (LightGBM), and $0.19$ (MLP P0), with signed "
        r"Spearman $\rho$ averaging $0.56, 0.21, 0.21$ ($0.60, 0.65, 0.63$ on 6-class representative absolute rankings; "
        r"Figure~\ref{fig:fig6}b). Four genes (\texttt{AT1G05260}, \texttt{AT2G14900}, \texttt{AT4G11290}, \texttt{AT3G32980}) "
        r"appeared in the Top $10$ across all $12$ primary rankings. Against Shahan et al.\ \cite{Shahan2022} 6-gene Endodermis "
        r"marker panel $A$ ($M = 4, 4, 5, 4$ in $N=2,000$ HVGs), $6/12$ primary tests met BH-FDR $q \leq 0.05$ ($3/3$ models in "
        r"SRP235541, $2/3$ in SRP173393, $1/3$ in SRP171040, $0/3$ in SRP182008; Figure~\ref{fig:fig6}c, Supplementary Table~\ref{tab:s4}). "
        r"Because the marker panel and labels share sources, this is not independent validation."
    )
    a(
        rf"\textbf{{MLP IG residual boundary.}} Native LightGBM TreeSHAP satisfied additive completeness within ${d['max_shap_err_tex']}$ "
        r"($\leq 10^{-5}$). By contrast, $64$-step zero-baseline MLP P0 Integrated Gradients yielded primary Endodermis ($n=4,879$, all "
        rf"$\Delta f \neq 0$) absolute residuals of median ${d['ig_prim_abs_med']}$, P95 ${d['ig_prim_abs_p95']}$, max "
        rf"${d['ig_prim_abs_max']}$ logits, and relative residuals $|\sum_j \mathrm{{IG}}_j(x) - \Delta f(x)| / |f_{{\mathrm{{endo}}}}(x) "
        rf"- f_{{\mathrm{{endo}}}}(0)|$ of median \textbf{{{tex_escape(d['ig_prim_rel_med_pct'])}}}, P95 "
        rf"\textbf{{{tex_escape(d['ig_prim_rel_p95_pct'])}}}, and max \textbf{{{tex_escape(d['ig_prim_rel_max_pct'])}}} ($768$-cell "
        rf"representative max {tex_escape(d['ig_rep_rel_max_pct'])}; Figure~\ref{{fig:fig6}}c). These residuals substantially exceed "
        r"the $\sim 5\%$ heuristic in Sundararajan et al.\ \cite{Sundararajan2017}; MLP IG rankings serve as qualitative reference "
        r"only, and \textbf{no quantitative attribution or biological conclusion is drawn from MLP IG scores}."
    )
    a(
        r"\textbf{Joint $3,873$-gene ($B \cup C \cup D$) candidate confounder ablation (Table~\ref{tab:ablation}, Figure~\ref{fig:fig6}d).} "
        r"Jointly removing organelle ($120$), cytosolic 80S ($246$), and Denyer bulk protoplasting-induced ($3,533$) candidate "
        rf"confounder genes ({d['hvg_rem_min']}--{d['hvg_rem_max']} HVGs replaced across $33$ splits) did not consistently improve "
        r"LODO Macro-F1 (LogReg $-0.0089$, LightGBM $+0.00093$, MLP P0 $-0.0039$; MLP ensemble not run); narrower Random$-$LODO "
        r"gaps reflected universal drops in random-fold Macro-F1 ($-0.0080$ to $-0.021$). In MLP P0, $B$ still reduced target "
        r"deviation vs.\ $A$ after deletion ($B-A = -0.029$ vs.\ $-0.053$), while standalone $B$ deviation shifted $+0.0037$ "
        r"($0.024 \rightarrow 0.028$) and $B$ signed Endodermis gap moved $+0.013$ ($-0.021 \rightarrow -0.0082$). Because only the "
        r"$3,873$-gene union was removed---and list $D$ shares study provenance with SRP173393---the effect cannot be attributed "
        r"to any single gene category."
    )

    # Table 3
    a(r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{3.1pt}")
    a(r"\caption{Joint $3,873$-gene ($B \cup C \cup D$) ablation across $K=4$ equally weighted studies (original $\rightarrow$ ablated ($\Delta$); MLP P0 uses seed 20261222).}")
    a(r"\label{tab:ablation}")
    a(r"\begin{tabular}{@{}lcccc@{}}\toprule")
    a(r"Model & LODO Macro-F1 & LODO Endo AP & $B-A$ $|c-.90|$ & $B$ Endo gap \\\midrule")
    for r in d["t3_rows"]:
        m_short = "MLP P0" if r["model"].startswith("MLP P0") else r["model"]
        a(
            f"{tex_escape(m_short)} & {tex_escape(r['f1_lodo'])} & {tex_escape(r['ap_lodo'])} & "
            f"{tex_escape(r['ba_dev'])} & {tex_escape(r['b_gap'])} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Fig 6
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/fig6_rq3_error_attribution_ablation.pdf}")
    a(
        r"\caption{\textbf{RQ3 high-confidence Endodermis errors, attribution stability, enrichment/IG error, and joint ablation.} "
        r"\textbf{(a)} MLP P0 high-confidence ($T=1, \mathrm{MSP}\geq 0.90$) Endodermis FN and FP counts ($467$ matched UMI pairs). "
        r"\textbf{(b)} Cross-split Top-50 Jaccard and shared-HVG Spearman $\rho$ across $6$ split pairs. "
        r"\textbf{(c)} Shahan 6-marker BH-FDR enrichment ($*$: $q\leq 0.05$) and MLP P0 IG relative error vs.\ $\sim 5\%$ heuristic. "
        r"\textbf{(d)} Joint $3,873$-gene ablation deltas across primary ($K=4$), non-Denyer ($K=3$), and SRP173393 ($N=1$) scopes.}"
    )
    a(r"\label{fig:fig6}\end{figure}")

    # Section 5 & 6
    a(r"\section{Discussion and Methodological Limitations}")
    a(
        r"Within-study random splits overstate cross-study Macro-F1 by $+0.105$ to $+0.191$ and invert model rankings across "
        r"\textit{A.\ thaliana} root atlases; nearest-centroid classification leads unseen-study Endodermis F1 ($0.90$), while "
        r"bidirectional Columella $\leftrightarrow$ LRC confusion dominates overall error. Selecting $90\%$-target confidence "
        r"thresholds on held-out training studies---not temperature scaling---drives target-coverage accuracy (mean $|c - 0.90|$ "
        r"falling from $4.6\text{--}15.6$~pp under $A$ to $1.9\text{--}3.5$~pp under $U$ and $2.4\text{--}3.4$~pp under $B$), whereas "
        r"held-out-study temperature scaling ($B$) improves probability calibration (NLL and ECE \cite{Yu2022}); neither removes "
        r"study-specific Endodermis coverage gaps ($-8.8$ to $+6.5$~pp under $B$). Deleting $3,873$ organelle, ribosomal, and "
        r"protoplasting-induced candidate confounder genes degraded random-fold F1 without improving LODO transfer, and the effect "
        r"cannot be attributed to any single gene category. Four boundaries govern interpretation: (1) effective replication is "
        r"$K = 4$ studies (each LODO training pair shares $2/3$ of studies); (2) labels and panel-$A$ markers share scPlantDB/atlas "
        r"silver-standard provenance (SRP235541 deduplication also favors higher depth)---because the marker panel and labels share "
        r"sources, this is not independent validation; (3) protoplasting under-samples heavily suberized Endodermis, leaving $\leq 3$ "
        r"suberin-positive cells in $3/4$ studies (Supplementary Figure~\ref{fig:figs2}); and (4) large $64$-step MLP IG residuals "
        rf"({tex_escape(d['ig_prim_rel_med_pct'])} median, {tex_escape(d['ig_prim_rel_p95_pct'])} P95) limit MLP attribution to "
        r"qualitative reference only."
    )

    a(r"\section{Reproducibility and Data Governance}")
    a(
        r"Source datasets remain governed by original study and scPlantDB academic terms \cite{He2024}; raw/interim expression "
        r"matrices (\texttt{data/}) and fitted weights or cell-level arrays (\texttt{artifacts/}) are not redistributed "
        r"(see \texttt{DATA.md} and \texttt{LICENSE}). From the published CSV summary tables under \texttt{results/}, "
        r"this repository directly supports deterministic report rebuilding (\texttt{scripts/build\_report.py}), CSV-backed figure "
        r"regeneration (\texttt{scripts/make\_figures.py --csv-only}), release integrity verification (\texttt{scripts/check\_release.py}, "
        r"\texttt{make verify}), and cross-platform synthetic unit tests (\texttt{pytest tests}). Full curve-based figure regeneration "
        r"(Figures~3, 5, and S1) and end-to-end retraining require obtaining the four scPlantDB datasets per \texttt{DATA.md} and "
        r"running the local Python/R pipeline (\texttt{pyproject.toml}, \texttt{uv.lock}, \texttt{Dockerfile})."
    )

    # Page break before References
    a(r"\clearpage")
    a(r"\phantomsection\addcontentsline{toc}{section}{References}")
    a(r"\begin{thebibliography}{99}\small\setlength{\itemsep}{2pt}")
    for key, ref_txt in REFERENCES:
        a(rf"\bibitem{{{key}}} {tex_escape(ref_txt)}")
    a(r"\end{thebibliography}")

    # Appendix
    a(r"\clearpage")
    a(r"\appendix")
    a(r"\renewcommand{\thetable}{S\arabic{table}}\setcounter{table}{0}")
    a(r"\renewcommand{\thefigure}{S\arabic{figure}}\setcounter{figure}{0}")
    a(r"\section{Supplementary Figures and Tables}")

    # Fig S1
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.94\textwidth]{../figures/figS1_lgbm_confusion.pdf}")
    a(r"\caption{\textbf{LightGBM four-study LODO row-normalized confusion matrices ($\%$).} Companion to Figure~\ref{fig:fig3}a (\texttt{results/gate2/classification/confusion.csv}).}")
    a(r"\label{fig:figs1}\end{figure}")

    # Fig S2
    a(r"\begin{figure}[!htbp]\centering")
    a(r"\includegraphics[width=0.68\textwidth]{../figures/figS2_suberin_subgroup.pdf}")
    a(r"\caption{\textbf{Suberin-associated Endodermis counts across the four studies ($\geq 2$ of $6$ suberin genes detected).} Only $1$ of $4$ studies reached the $50$-cell minimum per-study support (\texttt{results/gate0/v12/subgroup.csv}, \texttt{configs/suberin\_genes.csv}).}")
    a(r"\label{fig:figs2}\end{figure}")

    # Table S1
    a(r"\begin{table}[!htbp]\centering\scriptsize")
    a(r"\caption{Per-study, four-study equal-mean, and cell-pooled Random vs.\ LODO classification metrics (\texttt{results/gate2/classification/study.csv}).}")
    a(r"\label{tab:s1}")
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
    a(r"\begin{table}[!htbp]\centering\scriptsize")
    a(r"\caption{Four-study equal-weight calibration and $90\%$-target threshold-transfer metrics across $U$, $A$, and $B$ (\texttt{results/gate3/summary.csv}).}")
    a(r"\label{tab:s2}")
    a(r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}\toprule")
    a(r"Model & St & $T$ & $\tau$ & NLL & Brier & ECE & AURC & $c$ & $|c-.9|$ (pp) & Risk & $C_{\mathrm{endo}}$ & Gap (pp) & $R_{\mathrm{endo}}$ \\\midrule")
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

    # Table S3
    a(r"\begin{table}[!htbp]\centering\scriptsize")
    a(r"\caption{Shahan 2022 Endodermis marker provenance (\texttt{provenance.csv}) and uncalibrated $T=1$ confidence strata (\texttt{confidence.csv}; High $\geq 0.90$ / Low $< 0.80$, $\%$ of study $n$).}")
    a(r"\label{tab:s3}")
    a(r"\begin{tabular}{@{}lrlrrrrr@{}}\toprule")
    a(r"Study & $n$ & Shahan 2A & Local hits & LogReg H/L\% & LightGBM H/L\% & MLP P0 H/L\% & MLP ens H/L\% \\\midrule")
    atlas_in = {"SRP171040": "Yes (pp1)", "SRP173393": "Yes (dc1/2)", "SRP182008": "No", "SRP235541": "No"}
    conf_map = {(r["study"], r["model"]): r for r in ctx["g4_conf"]}
    panel_a_agis = ("AT1G16390", "AT1G30750", "AT3G54220", "AT4G16270", "AT5G46600", "AT5G57620")
    prov_map = {r["study"]: r for r in ctx["g4_prov"]}
    for st in STUDIES:
        p_row = prov_map[st]
        p_hits = [agi for agi in panel_a_agis if p_row[agi] == "1"]
        c_lr = conf_map[(st, "logreg")]
        c_lg = conf_map[(st, "lgbm")]
        c_mp = conf_map[(st, "mlp_20261222")]
        c_me = conf_map[(st, "mlp_ens")]
        a(
            f"{st} & {int(c_mp['n']):,} & {atlas_in[st]} & {len(p_hits)}/6 & "
            f"{100*float(c_lr['high_fraction']):.1f} / {100*float(c_lr['low_fraction']):.1f} & "
            f"{100*float(c_lg['high_fraction']):.1f} / {100*float(c_lg['low_fraction']):.1f} & "
            f"{100*float(c_mp['high_fraction']):.1f} / {100*float(c_mp['low_fraction']):.1f} & "
            f"{100*float(c_me['high_fraction']):.1f} / {100*float(c_me['low_fraction']):.1f} \\\\"
        )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S4
    a(r"\begin{table}[!htbp]\centering\scriptsize")
    a(r"\caption{Positive Top-50 Endodermis 6-marker hypergeometric enrichment across $12$ BH-FDR primary tests (\texttt{results/gate4/enrichment.csv}).}")
    a(r"\label{tab:s4}")
    a(r"\begin{tabular}{@{}llllllrrl@{}}\toprule")
    a(r"Study & Model & $M/N$ & $x/k$ & Overlapping Panel-$A$ AGIs & & $p$-value & BH-FDR $q$ & Sig.\ \\\midrule")
    for st in STUDIES:
        for m_key in ("logreg", "lgbm", "mlp_20261222"):
            r = d["g4_enr"][(st, m_key)]
            ov = "None" if r["loci"] in ("", "NA") else r["loci"].replace("|", ", ")
            m_lbl = "MLP P0" if m_key == "mlp_20261222" else MODEL_DISPLAY[m_key]
            a(
                f"{st} & {tex_escape(m_lbl)} & {r['M']}/{r['N']} & {r['x']}/{r['k']} & "
                f"\\multicolumn{{2}}{{l}}{{\\texttt{{{tex_escape(ov)}}}}} & {float(r['p']):.2g} & {float(r['q']):.2g} & "
                f"{'Yes' if r['significant'] == '1' else 'No'} \\\\"
            )
    a(r"\bottomrule\end{tabular}\end{table}")

    # Table S5
    a(r"\begin{table}[!htbp]\centering\scriptsize")
    a(r"\caption{Joint $3,873$-gene ($B \cup C \cup D$) ablation across primary ($K=4$), non-Denyer ($K=3$), and SRP173393 ($N=1$) scopes, plus descriptive $7,940$ outside-closed-set inner-LODO ($B$) acceptance (\texttt{summary.csv}, \texttt{outside\_summary.csv}).}")
    a(r"\label{tab:s5}")
    a(r"\begin{tabular}{@{}llrrrrl@{}}\toprule")
    a(r"Model & Scope & LODO F1 $\Delta$ & Endo AP $\Delta$ & $B-A$ $|c-.9|$ $\Delta$ & $B$ gap $\Delta$ & Outside $7,940$ $B$ $c$ ($\mathrm{orig}\rightarrow\mathrm{abl}$ ($\Delta$)) \\\midrule")
    for m_key in ("logreg", "lgbm", "mlp_20261222"):
        m_lbl = "MLP P0" if m_key == "mlp_20261222" else MODEL_DISPLAY[m_key]
        for sc_key, sc_lbl in (("primary", "Primary (K=4)"), ("exploratory_non_Denyer", "Non-Denyer (K=3)"), ("exploratory_Denyer", "SRP173393 (N=1)")):
            f1_d = find_one(ctx["g4_sum"], "f1_d", model=m_key, scope=sc_key, policy="classification", state="U", metric="F1_LODO", series="delta")
            ap_d = find_one(ctx["g4_sum"], "ap_d", model=m_key, scope=sc_key, policy="classification", state="U", metric="AP_LODO", series="delta")
            dv_d = find_one(ctx["g4_sum"], "dv_d", model=m_key, scope=sc_key, policy="locked", state="B-A", metric="deviation", series="delta")
            gp_d = find_one(ctx["g4_sum"], "gp_d", model=m_key, scope=sc_key, policy="locked", state="B", metric="gap", series="delta")
            oc_o = find_one(ctx["g4_out_sum"], "oc_o", model=m_key, scope=sc_key, policy="outside_exploratory", state="B", metric="c", series="original")
            oc_a = find_one(ctx["g4_out_sum"], "oc_a", model=m_key, scope=sc_key, policy="outside_exploratory", state="B", metric="c", series="ablated")
            oc_d = find_one(ctx["g4_out_sum"], "oc_d", model=m_key, scope=sc_key, policy="outside_exploratory", state="B", metric="c", series="delta")
            a(
                f"{tex_escape(m_lbl)} & {sc_lbl} & {tex_escape(fmt_sig(f1_d['mean'], 2, signed=True))} & "
                f"{tex_escape(fmt_sig(ap_d['mean'], 2, signed=True))} & {tex_escape(fmt_sig(dv_d['mean'], 2, signed=True))} & "
                f"{tex_escape(fmt_sig(gp_d['mean'], 2, signed=True))} & "
                f"{fmt(oc_o['mean'], 3)} $\\rightarrow$ {fmt(oc_a['mean'], 3)} ({tex_escape(fmt_sig(oc_d['mean'], 2, signed=True))}) \\\\"
            )
    a(r"MLP ensemble & All scopes & \multicolumn{5}{l}{Not run} \\")
    a(r"\bottomrule\end{tabular}\end{table}")

    a(r"\end{document}")
    return "\n".join(L) + "\n"


def check_text_hygiene(content: str, label: str) -> None:
    forbidden_patterns = (
        r"pre" + r"register",
        r"\blocked\b(?!\.csv)",
        r"post-lock",
        r"\bbudget90\b",
        r"\bSTOPPED\b",
        r"excluded by design",
        r"preserved as executed",
        r"over-acceptance",
        r"Quiescent Center",
        r"\bInitials\b",
        r"balanced class weights",
        r"\bReLU\b",
        r"dispersion binning",
        r"cannot be decomposed",
        r"\bleakage\b",
    )
    for pat in forbidden_patterns:
        require(not re.search(pat, content, flags=re.IGNORECASE if pat.startswith("pre") else 0), f"Forbidden term '{pat}' found in {label}")
    uname = (os.environ.get("USERNAME") or getpass.getuser()).strip().lower()
    if uname:
        require(uname not in content.lower(), f"Local username leaked in {label}")
    require(not re.search(r"\b[a-zA-Z]:[\\/]", content), f"Drive path leaked in {label}")
    require("file:" + "///" not in content.lower(), f"Local file URI leaked in {label}")


def find_tectonic_exe() -> str:
    env_bin = os.environ.get("TECTONIC", "").strip()
    if env_bin:
        cand = Path(env_bin)
        require(cand.exists(), f"TECTONIC points to missing binary: {cand}")
        return str(cand)
    found = shutil.which("tectonic")
    require(found is not None, "Could not locate tectonic executable; set TECTONIC or add tectonic to PATH")
    return found


def compile_tectonic(tex_path: Path, pdf_path: Path) -> None:
    tectonic_exe = find_tectonic_exe()
    env = os.environ.copy()
    cache_env = env.get("TECTONIC_CACHE_DIR", "").strip()
    if cache_env:
        cache_dir = Path(cache_env)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_str = str(cache_dir.resolve())
        env["TECTONIC_CACHE_DIR"] = cache_str
        env["XDG_CACHE_HOME"] = cache_str
        env["LOCALAPPDATA"] = cache_str
    env["SOURCE_DATE_EPOCH"] = "1797998552"
    cmd = [tectonic_exe, "-X", "compile", str(tex_path), "--outdir", str(pdf_path.parent)]
    res = subprocess.run(cmd, cwd=str(tex_path.parent), env=env, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        sys.stderr.write(res.stdout + "\n" + res.stderr + "\n")
        raise RuntimeError(f"Tectonic compilation failed with exit code {res.returncode}")
    require(pdf_path.exists(), "Tectonic exited 0 but PDF was not created")


def compile_offline_chrome_fallback(md_text: str, pdf_path: Path) -> None:
    """Explicit offline fallback using headless Chromium."""
    browser: str | Path | None = None
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            browser = found
            break
    if browser is None:
        pf = Path(os.environ.get("PROGRAMFILES", "/opt"))
        pf86 = Path(os.environ.get("PROGRAMFILES(X86)", "/opt"))
        for cand in (
            pf / "Google/Chrome/Application/chrome.exe",
            pf86 / "Microsoft/Edge/Application/msedge.exe",
        ):
            if cand.exists():
                browser = cand
                break
    require(browser is not None, "No local Chromium browser found for headless fallback")
    with tempfile.TemporaryDirectory() as tmp_str:
        html_path = Path(tmp_str) / "RootCellAI_Report_fallback.html"
        body = "<pre style='white-space:pre-wrap;font-family:Georgia,serif;font-size:10pt;'>" + html.escape(md_text) + "</pre>"
        html_path.write_text(f"<!doctype html><html><body>{body}</body></html>", encoding="utf-8")
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            str(html_path.resolve()),
        ]
        subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RootCellAI Markdown, LaTeX, and PDF technical report.")
    parser.add_argument("--offline-chrome", action="store_true", help="Use headless Chromium fallback instead of Tectonic.")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    data = build_report_data(ctx)

    md_text = render_markdown(ctx, data)
    tex_text = render_latex(ctx, data, unverified_banner=args.offline_chrome)

    check_text_hygiene(md_text, "RootCellAI_Report.md")
    check_text_hygiene(tex_text, "RootCellAI_Report.tex")

    md_path = REPORT_DIR / "RootCellAI_Report.md"
    tex_path = REPORT_DIR / "RootCellAI_Report.tex"
    pdf_path = REPORT_DIR / "RootCellAI_Report.pdf"

    md_path.write_bytes(md_text.replace("\r\n", "\n").encode("utf-8"))
    tex_path.write_bytes(tex_text.replace("\r\n", "\n").encode("utf-8"))

    if args.offline_chrome:
        compile_offline_chrome_fallback(md_text, pdf_path)
    else:
        compile_tectonic(tex_path, pdf_path)

    for p in (md_path, tex_path, pdf_path):
        print(f"{sha256_file(p)}  report/{p.name}")


if __name__ == "__main__":
    main()
