"""Deterministic publication figure generator for RootCellAI.

Reads verified aggregate CSV tables under results/ and, unless --csv-only is
passed, local precision-recall and risk-coverage curve archives under
--artifacts-dir (default: artifacts/).

Enforces SHA-256 checks on published summary tables, exact row-count checks on
every filtered query, and AP/AURC numerical back-checks (<= 1e-12) when curve
archives are loaded. Outputs deterministic .svg, 300 DPI .png, and vector .pdf
figures into figures/ at 1:1 physical print width (6.95 in) with all text
sizes >= 7.5 pt.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

# Pin SOURCE_DATE_EPOCH before importing matplotlib for deterministic PDF/SVG output.
os.environ["SOURCE_DATE_EPOCH"] = "1797998552"

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
CLASSES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")
CLASS_ABBR = ("Col", "Cor", "End", "Epi", "LRC", "Ste")

MODEL_LABELS = {
    "centroid": "Centroid",
    "logreg": "LogReg",
    "lgbm": "LightGBM",
    "mlp_20261222": "MLP",
    "mlp_ens": "MLP ens.",
}
# Colorblind-safe Okabe-Ito / Tol palette with clear hue separation across all models.
MODEL_COLORS = {
    "centroid": "#70777e",
    "logreg": "#0072B2",
    "lgbm": "#D55E00",
    "mlp_20261222": "#009E73",
    "mlp_ens": "#7B4B94",
}
STATE_COLORS = {
    "U": "#70777e",
    "A": "#D55E00",
    "B": "#0072B2",
}
STATE_LABELS = {
    "U": "Uncalibrated (U, T = 1)",
    "A": "In-domain scaling (A)",
    "B": "Held-out-study scaling (B)",
}
CLASS_COLORS = {
    "Columella": "#4E79A7",
    "Cortex": "#E69F00",
    "Endodermis": "#009E73",
    "Epidermis": "#CC4C4C",
    "LRC": "#56B4E9",
    "Stele": "#8C6BB1",
}

# Published SHA-256 checksums for the 17 attribution/ablation summary CSVs and provenance table.
SUMMARY_SHA256 = {
    "attribution.csv": "5fb0760e8a4bd92a016ac52c13ab66fe307e6b1b52d2afd979458c1d7e54ccf0",
    "case_features.csv": "63c3d2c0a8d2e613dc735baa7cf9cb0f58c87b61366ba19955e0086573e5ef95",
    "class_thresholds.csv": "e99c80d6af7d2f6d8817c3dc19556e5c1de282413be287623d709648c20e72f6",
    "confidence.csv": "0c541031d5b1f9864d2bda78ffbaba1c398d51344ef01466efe735e116cbc27c",
    "confusion.csv": "45cd2348b431ee205ae2d396ddec47d0de0dad3f0df0f021fe8c03e76b1601fc",
    "distributions.csv": "c42a24461be0fc137e83edd5f98ae4268986f7225d94303f4191f3ee00c49044",
    "enrichment.csv": "74e9e5c83983c7c2c87ed259d349fb27da291ca8d7124ff2a3312ea431e3c7e9",
    "hvg.csv": "d21a0130f362bf9d67ef60a2c04de6fe67edc4329e9feda21e4bc469b0392fd3",
    "ig_residuals.csv": "baee8b8e90cfc36545ad1d2e4fffb3327bb9da4605f87e517629aa5dd0661765",
    "matches.csv": "7fb1fda787596b806c1ca2e3058cc1ccf12f45aabc5ddb912347f5757a54d152",
    "outside.csv": "4d372e323d5d9cdf953cf3df996ffb463ad5f68cec2fa51575513c58acc611ef",
    "outside_summary.csv": "5023a4c94910de86543d616c3cf0a99975a7ad0bdf3a84935d7cd3665f1714e2",
    "paired.csv": "7e59607af09b30388ed55e356795842a855486488eeb50bd0924f7e457f46d36",
    "representatives.csv": "45f8874ee541eb05f6ef83ec8b0d1f4cb0c705207689c42c55d4be6b9c259825",
    "stability.csv": "bfc22f95677ac6654913ce9581690691f72eea5e25da6a811d0b22d850d0e20b",
    "summary.csv": "b0b26fa8e445301cba5c2820028bd4ecf2884d2645c21b8706dc06badd6ecb53",
    "top50.csv": "95e41a7d02f35fd14249dc55ce75b7aa1347dacbfa2006a3b116f5cea08c3f5b",
}
PROVENANCE_SHA256 = "9dff0902fca4e9cc151cabcf4cc9038d24e412e459aabbf9c049d96824479c81"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.5,
            "figure.titlesize": 9.6,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.35,
            "svg.hashsalt": "RootCellAI-v1.2.1",
            "svg.fonttype": "path",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_csv_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def read_csv(rel_path: str, expected_total: int | None = None) -> list[dict[str, str]]:
    path = ROOT / rel_path
    require(path.exists(), f"Missing input CSV: {rel_path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if expected_total is not None:
        require(
            len(rows) == expected_total,
            f"{rel_path}: expected {expected_total} rows, found {len(rows)}",
        )
    return rows


def filter_rows(
    rows: list[dict[str, str]],
    expected_count: int,
    label: str,
    **criteria: str | tuple[str, ...],
) -> list[dict[str, str]]:
    matched = []
    for row in rows:
        ok = True
        for key, val in criteria.items():
            if isinstance(val, tuple):
                if row[key] not in val:
                    ok = False
                    break
            elif row[key] != val:
                ok = False
                break
        if ok:
            matched.append(row)
    require(
        len(matched) == expected_count,
        f"Filter assertion failed for {label}: expected {expected_count} rows, got {len(matched)}",
    )
    return matched


def verify_all_input_hashes() -> None:
    """Verify integrity of published summary CSV tables."""
    g4_dir = ROOT / "results/gate4"
    for name, expected in SUMMARY_SHA256.items():
        fpath = g4_dir / name
        actual = sha256_file(fpath)
        if actual != expected:
            actual = sha256_csv_lf(fpath)
        require(actual == expected, f"SHA-256 mismatch on results/gate4/{name}: {actual} != {expected}")
    prov_path = g4_dir / "provenance.csv"
    require(
        PROVENANCE_SHA256 in (sha256_file(prov_path), sha256_csv_lf(prov_path)),
        "SHA-256 mismatch on results/gate4/provenance.csv",
    )

    for v_rel in (
        "results/gate1/classification/verification.json",
        "results/gate2/classification/verification.json",
        "results/gate3/verification.json",
    ):
        v_path = ROOT / v_rel
        if not v_path.exists():
            continue
        v_obj = json.loads(v_path.read_text(encoding="utf-8"))
        outputs = v_obj.get("outputs", {})
        for out_name, out_sha in outputs.items():
            target = v_path.parent / out_name
            if target.exists():
                require(sha256_file(target) == out_sha, f"Hash mismatch for {v_rel} -> {out_name}")


def load_verified_pr_curves(artifacts_dir: Path) -> dict[str, np.ndarray]:
    """Load precision-recall curves with manifest SHA-256 and AP integral checks."""
    curves: dict[str, np.ndarray] = {}
    for manifest_rel in (
        "gate1/cpu/assembled/manifest.json",
        "gate2/mlp/assembled/manifest.json",
    ):
        m_path = artifacts_dir / manifest_rel
        require(m_path.exists(), f"Missing local manifest required for Fig 3b: {m_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        pr_path = m_path.parent / "pr.npz"
        require(pr_path.exists(), f"Missing local pr.npz required for Fig 3b: {pr_path}")
        expected_sha = manifest["arrays"]["pr.npz"]
        actual_sha = sha256_file(pr_path)
        require(actual_sha == expected_sha, f"SHA-256 mismatch on {pr_path}: {actual_sha} != {expected_sha}")
        with np.load(pr_path, allow_pickle=False) as archive:
            for key in archive.files:
                arr = np.array(archive[key], dtype=np.float64)
                require(arr.ndim == 2 and arr.shape[0] == 2, f"Unexpected PR array shape for {key}: {arr.shape}")
                curves[key] = arr

    g2_study = read_csv("results/gate2/classification/study.csv", expected_total=42)
    study_rows = [r for r in g2_study if r["study"] in STUDIES and r["model"] != "centroid"]
    require(len(study_rows) == 24, f"Expected 24 study-model rows, got {len(study_rows)}")
    checked = 0
    max_err = 0.0
    for row in study_rows:
        study = row["study"]
        model = row["model"]
        for design, col_name in (("random", "random_ap"), ("LODO", "lodo_ap")):
            key = f"{study}_{model}_{design}"
            require(key in curves, f"Missing PR curve key {key}")
            arr = curves[key]
            recall = arr[0, :]
            precision = arr[1, :]
            ap_int = float(-np.sum(np.diff(recall) * precision[:-1]))
            ap_ref = float(row[col_name])
            err = abs(ap_int - ap_ref)
            max_err = max(max_err, err)
            require(err <= 1e-12, f"PR curve AP back-check failed for {key}: err={err:.3e}")
            checked += 1
    require(checked == 48, f"Expected 48 PR curve checks, ran {checked}")
    print(f"[PR OK] Verified {checked}/48 PR curves; max abs AP err = {max_err:.3e}")
    return curves


def load_verified_rc_curves(artifacts_dir: Path) -> dict[tuple[str, str, str], np.ndarray]:
    """Load risk-coverage curves with SHA-256 and AURC integral checks."""
    cal_rows = read_csv("results/gate3/calibration.csv", expected_total=48)
    cal_lookup = {(r["study"], r["model"], r["state"]): float(r["aurc"]) for r in cal_rows}
    require(len(cal_lookup) == 48, "Expected 48 calibration rows")

    idx_path = artifacts_dir / "gate3/evaluate/index.json"
    require(idx_path.exists(), f"Missing evaluation index required for Fig 5a: {idx_path}")
    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))

    allowed_models = ("logreg", "lgbm", "mlp_20261222", "mlp_ens")
    allowed_states = ("U", "A", "B")
    curves: dict[tuple[str, str, str], np.ndarray] = {}
    max_err = 0.0

    for study in STUDIES:
        comp_path = artifacts_dir / "gate3/evaluate" / study / "complete.json"
        require(sha256_file(comp_path) == idx_obj["jobs"][study], f"Evaluation marker mismatch for {study}")
        comp_obj = json.loads(comp_path.read_text(encoding="utf-8"))
        trace_path = comp_path.parent / "trace.npz"
        require(trace_path.exists(), f"Missing trace.npz for {study}")
        require(
            sha256_file(trace_path) == comp_obj["outputs"]["trace.npz"],
            f"SHA-256 mismatch on {trace_path}",
        )
        with np.load(trace_path, allow_pickle=False) as archive:
            for model in allowed_models:
                for state in allowed_states:
                    curve_key = f"{model}_{state}_curve"
                    arr = np.array(archive[curve_key], dtype=np.float64)
                    # Columns: [0=tau, 1=accepted, 2=errors, 3=coverage, 4=risk]
                    require(arr.ndim == 2 and arr.shape[1] == 5, f"Invalid RC curve shape {arr.shape}")
                    coverage = arr[:, 3]
                    risk = arr[:, 4]
                    aurc_int = float(np.dot(np.diff(np.r_[0.0, coverage]), risk))
                    aurc_ref = cal_lookup[(study, model, state)]
                    err = abs(aurc_int - aurc_ref)
                    max_err = max(max_err, err)
                    require(err <= 1e-12, f"RC curve AURC back-check failed for {study} {curve_key}: err={err:.3e}")
                    curves[(study, model, state)] = arr

    require(len(curves) == 48, f"Expected 48 RC curves, loaded {len(curves)}")
    print(f"[RC OK] Verified 48/48 RC curves; max abs AURC err = {max_err:.3e}")
    return curves


def wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score interval (lower, upper) for proportion p over n trials."""
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def save_deterministic_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    """Save deterministic .svg, 300 DPI .png, and vector .pdf into figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}

    svg_buf = io.StringIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight", pad_inches=0.06)
    svg_text = svg_buf.getvalue()
    svg_text = re.sub(r"<dc:date>[^<]*</dc:date>", "", svg_text)
    svg_text = svg_text.replace("\r\n", "\n")
    svg_path = FIG_DIR / f"{stem}.svg"
    svg_path.write_bytes(svg_text.encode("utf-8"))
    digests[f"{stem}.svg"] = sha256_file(svg_path)

    pdf_buf = io.BytesIO()
    fig.savefig(
        pdf_buf,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={
            "Title": f"RootCellAI {stem}",
            "Author": "Mu Liang",
            "Creator": "RootCellAI make_figures.py",
            "Producer": "Matplotlib",
            "CreationDate": None,
        },
    )
    pdf_bytes = pdf_buf.getvalue()
    pdf_bytes = re.sub(rb"/CreationDate\s*\([^)]*\)", b"", pdf_bytes)
    pdf_bytes = re.sub(rb"/ModDate\s*\([^)]*\)", b"", pdf_bytes)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    pdf_path.write_bytes(pdf_bytes)
    digests[f"{stem}.pdf"] = sha256_file(pdf_path)

    png_raw = io.BytesIO()
    fig.savefig(png_raw, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    png_raw.seek(0)
    with Image.open(png_raw) as img:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "RootCellAI make_figures.py")
        png_path = FIG_DIR / f"{stem}.png"
        img.save(png_path, format="PNG", dpi=(300, 300), pnginfo=meta, optimize=False)
    digests[f"{stem}.png"] = sha256_file(png_path)

    plt.close(fig)
    return digests


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.08, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111827",
    )


def make_fig1() -> dict[str, str]:
    """Fig 1: Cohort flow with parallel closed-set / outside-set branches, tissue mix, and split sizes."""
    flow_rows = read_csv("results/gate0/v12/flow.csv", expected_total=4)
    excl_rows = read_csv("results/gate0/v12/exclusions.csv", expected_total=123)
    class_rows = read_csv("results/gate0/v12/classes.csv", expected_total=4)
    frac_rows = read_csv("results/gate0/v12/class_fractions.csv", expected_total=4)
    fold_rows = read_csv("results/gate0/v12/folds.csv", expected_total=33)

    n_h5ad = sum(int(r["h5ad_rows"]) for r in flow_rows)
    n_unique = sum(int(r["source_unique_keys"]) for r in flow_rows) - sum(int(r["conflict_keys"]) for r in flow_rows)
    n_qc = sum(int(r["qc_pass"]) for r in flow_rows)
    n_closed = sum(int(r["closed"]) for r in flow_rows)
    n_outside = sum(int(r["outside_closed"]) for r in flow_rows)
    require([n_h5ad, n_unique, n_qc, n_closed, n_outside] == [88520, 75088, 60324, 52384, 7940], "Unexpected flow totals")
    require(n_closed + n_outside == n_qc, "Closed + outside must equal QC-passing total")

    out_counts: dict[str, int] = {}
    for r in excl_rows:
        if r["population"] == "outside_closed_set":
            out_counts[r["Celltype"]] = out_counts.get(r["Celltype"], 0) + int(r["n"])
    n_cell_cycle = out_counts["G2/M phase"] + out_counts["S phase"] + out_counts["G1/G0 phase"]
    n_meristem = out_counts["Meristematic cell"]
    n_unknow = out_counts["Unknow"]
    n_rootcap = out_counts["Root cap"]
    n_scn = out_counts["Stem cell niche"]
    require(
        [n_cell_cycle, n_meristem, n_unknow, n_rootcap, n_scn] == [3584, 1795, 1393, 911, 257]
        and sum(out_counts.values()) == n_outside,
        f"Unexpected outside-closed-set breakdown: {out_counts}",
    )

    fig = plt.figure(figsize=(6.95, 6.85))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.52, 1.00], hspace=0.44, wspace=0.38)

    # Panel a: Cohort filtering flow with parallel closed-set & outside-set branches
    ax_a = fig.add_subplot(gs[0, :])
    panel_tag(ax_a, "a", x=-0.04, y=1.03)
    ax_a.set_xlim(0.0, 10.4)
    ax_a.set_ylim(0.0, 4.55)
    ax_a.axis("off")
    ax_a.set_title("Cohort selection and parallel label partition (32,241 shared Arabidopsis genes)", fontsize=8.6, pad=6)

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str = "#1f2937",
        title_col: str = "#111827",
        title_fs: float = 7.6,
        body_fs: float = 7.5,
    ) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.09",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.9,
        )
        ax_a.add_patch(patch)
        ax_a.text(x + w / 2, y + h * 0.77, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col)
        ax_a.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=body_fs, color="#1f2937", linespacing=1.30)

    draw_box(0.06, 1.48, 1.72, 1.72, "scPlantDB", f"{n_h5ad:,} rows\n4 studies\nSRP330542 excl.", "#edf2f7", "#4a6572")
    draw_box(1.98, 1.48, 1.66, 1.72, "Deduplicated", f"{n_unique:,} cells\n−13,116 dup.\n−316 conflict", "#e3edf5", "#4a6572")
    draw_box(3.84, 1.48, 1.72, 1.72, "WT & reporters", f"{n_qc:,} cells\n−14,764 mut.\nQC passed", "#d9ebf5", "#0072B2")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.20,head_length=0.26", color="#374151", lw=1.05)
    ax_a.annotate("", xy=(1.94, 2.34), xytext=(1.82, 2.34), arrowprops=arrow_kw)
    ax_a.annotate("", xy=(3.80, 2.34), xytext=(3.68, 2.34), arrowprops=arrow_kw)

    fork_x0 = 5.61
    fork_xm = 5.76
    ax_a.plot([fork_x0, fork_xm], [2.34, 2.34], color="#374151", lw=1.05)
    ax_a.plot([fork_xm, fork_xm], [1.30, 3.55], color="#374151", lw=1.05)
    ax_a.annotate("", xy=(5.94, 3.55), xytext=(fork_xm, 3.55), arrowprops=arrow_kw)
    ax_a.annotate("", xy=(5.94, 1.30), xytext=(fork_xm, 1.30), arrowprops=arrow_kw)

    draw_box(
        5.98,
        2.80,
        4.36,
        1.52,
        f"Closed-set 6 tissues: {n_closed:,} (86.8%)",
        "Columella · Cortex · Endodermis (4,879)\nEpidermis · LRC · Stele (model benchmark)",
        "#e0f4ee",
        "#009E73",
        "#00664b",
        title_fs=7.7,
        body_fs=7.5,
    )

    # Lower parallel branch: Outside closed set (7,940) + monotonic stacked bar + swatch legend
    out_box = mpatches.FancyBboxPatch(
        (5.98, 0.12),
        4.36,
        2.36,
        boxstyle="round,pad=0.05,rounding_size=0.09",
        facecolor="#f4effa",
        edgecolor="#7B4B94",
        linewidth=0.9,
    )
    ax_a.add_patch(out_box)
    ax_a.text(
        8.16,
        2.22,
        f"Outside closed set: {n_outside:,} (13.2%)",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#4a2863",
    )

    out_parts = [
        (f"Cell cycle: {n_cell_cycle:,}", n_cell_cycle, "#4a2863"),
        (f"Meristematic: {n_meristem:,}", n_meristem, "#734e99"),
        (f'"Unknow": {n_unknow:,}', n_unknow, "#9b7bc2"),
        (f"Root cap: {n_rootcap:,}", n_rootcap, "#c2aee0"),
        (f"Stem cell niche: {n_scn:,}", n_scn, "#e4daf3"),
    ]
    bar_x0, bar_w, bar_y, bar_h = 6.14, 4.04, 1.64, 0.30
    cursor = bar_x0
    for _, cnt, col in out_parts:
        seg_w = bar_w * (cnt / n_outside)
        ax_a.add_patch(
            mpatches.Rectangle(
                (cursor, bar_y),
                seg_w,
                bar_h,
                facecolor=col,
                edgecolor="#4a2863",
                linewidth=0.45,
            )
        )
        cursor += seg_w

    # Two-column color-swatch legend explicitly matching each stacked segment
    legend_coords = [
        (6.14, 1.25),
        (8.12, 1.25),
        (6.14, 0.80),
        (8.12, 0.80),
        (6.14, 0.35),
    ]
    for (lbl, _, col), (lx, ly) in zip(out_parts, legend_coords):
        ax_a.add_patch(
            mpatches.Rectangle(
                (lx, ly - 0.10),
                0.17,
                0.20,
                facecolor=col,
                edgecolor="#4a2863",
                linewidth=0.5,
            )
        )
        ax_a.text(lx + 0.23, ly, lbl, ha="left", va="center", fontsize=7.5, color="#1f2937")

    # Panel b: Per-study 6-class composition & Endodermis share
    ax_b = fig.add_subplot(gs[1, 0])
    panel_tag(ax_b, "b", x=-0.18, y=1.10)
    y_s = np.arange(len(STUDIES))[::-1]
    left_acc = np.zeros(len(STUDIES))
    frac_map = {r["study"]: r for r in frac_rows}
    cnt_map = {r["study"]: r for r in class_rows}
    for cls in CLASSES:
        vals = np.array([100.0 * float(frac_map[s][cls]) for s in STUDIES])
        ax_b.barh(
            y_s,
            vals,
            left=left_acc,
            height=0.58,
            color=CLASS_COLORS[cls],
            label=cls,
            edgecolor="white",
            linewidth=0.4,
        )
        left_acc += vals
    ax_b.set_yticks(y_s)
    ax_b.set_yticklabels(STUDIES, fontsize=7.6)
    ax_b.set_xlim(0, 162)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Share of closed-set cells (%)", fontsize=7.8)
    ax_b.set_title("Tissue mix and Endodermis count", fontsize=8.4)
    for idx, s in enumerate(STUDIES):
        endo_n = int(cnt_map[s]["Endodermis"])
        endo_pct = 100.0 * float(frac_map[s]["Endodermis"])
        ax_b.text(
            102.0,
            y_s[idx],
            f"{endo_n:,} ({endo_pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=7.5,
            color="#00664b",
            fontweight="bold",
        )
    ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.25),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        handlelength=1.0,
        columnspacing=0.8,
    )

    # Panel c: Outer leave-one-study-out split sizes (exact 4 outer splits)
    ax_c = fig.add_subplot(gs[1, 1])
    panel_tag(ax_c, "c", x=-0.18, y=1.10)
    a_folds = filter_rows(fold_rows, 12, "folds design==A", design="A")
    b_folds = filter_rows(fold_rows, 12, "folds design==B", design="B")
    lodo_folds = filter_rows(fold_rows, 4, "folds design==LODO", design="LODO")
    b_map = {(r["outer"], r["fold"]): r for r in b_folds}
    for r_a in a_folds:
        r_b = b_map[(r_a["outer"], r_a["fold"])]
        require(
            r_a["train_n"] == r_b["train_n"] and r_a["validation_n"] == r_b["validation_n"],
            "Matched A/B fold capacity mismatch",
        )
    min_endo_train = min(int(r["train_Endodermis"]) for r in fold_rows)
    require(min_endo_train == 1306, f"Expected min train Endodermis 1306, got {min_endo_train}")

    x_idx = np.arange(len(STUDIES))
    outer_train = [int(next(r for r in lodo_folds if r["outer"] == s)["train_n"]) for s in STUDIES]
    outer_val = [int(next(r for r in lodo_folds if r["outer"] == s)["validation_n"]) for s in STUDIES]

    w = 0.34
    ax_c.bar(x_idx - 0.20, outer_train, width=w, color="#0072B2", alpha=0.90, label="Training studies (3)")
    b2 = ax_c.bar(x_idx + 0.20, outer_val, width=w, color="#D55E00", alpha=0.90, label="Held-out study (1)")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_c.set_xlim(-0.56, 3.72)
    ax_c.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_c.set_ylabel("Closed-set cells", fontsize=7.8)
    ax_c.set_ylim(0, 54000)
    ax_c.set_yticks([0, 15000, 30000, 45000])
    ax_c.set_yticklabels(["0", "15k", "30k", "45k"], fontsize=7.6)
    ax_c.set_title("Outer LODO split sizes", fontsize=8.4)
    ax_c.grid(axis="y")
    for rect in b2:
        h = int(rect.get_height())
        ax_c.text(
            rect.get_x() + rect.get_width() / 2.0 + 0.03,
            h + 900,
            f"{h:,}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#111827",
            bbox={"boxstyle": "square,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
        )
    ax_c.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.25),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=1.1,
        columnspacing=0.9,
    )

    return save_deterministic_figure(fig, "fig1_cohort_splits")


def make_figS2() -> dict[str, str]:
    """Supplementary Fig S2: Suberin-associated Endodermis counts across the four studies."""
    sub_rows = filter_rows(
        read_csv("results/gate0/v12/subgroup.csv", expected_total=8),
        expected_count=4,
        label="subgroup min_detected==2",
        min_detected="2",
    )
    sub_map = {r["study"]: r for r in sub_rows}
    pos_counts = [int(sub_map[s]["positive"]) for s in STUDIES]
    neg_counts = [int(sub_map[s]["negative"]) for s in STUDIES]
    require(pos_counts == [3, 0, 84, 3], f"Unexpected suberin counts: {pos_counts}")

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    x_d = np.arange(len(STUDIES))
    bars_pos = ax.bar(x_d, pos_counts, width=0.52, color="#009E73", edgecolor="#111827", linewidth=0.5)
    ax.axhline(50, color="#b91c1c", linestyle="--", linewidth=1.0, label="Minimum per-study support (50 cells)")
    ax.set_xticks(x_d)
    ax.set_xticklabels(STUDIES, fontsize=7.8)
    ax.set_xlabel("Study (suberin-negative Endodermis: 452–2,227 cells)", fontsize=8.0)
    ax.set_ylabel("Suberin-positive Endodermis (≥ 2 of 6 genes)", fontsize=8.0)
    ax.set_ylim(0, 122)
    ax.set_title("Suberin-associated Endodermis counts (1 of 4 studies ≥ 50)", fontsize=8.6)
    ax.grid(axis="y")
    for rect, p_val, n_val in zip(bars_pos, pos_counts, neg_counts):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            p_val + 2.5,
            f"{p_val}\n(neg {n_val:,})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#111827",
        )
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    return save_deterministic_figure(fig, "figS2_suberin_subgroup")


def make_fig2() -> dict[str, str]:
    """Fig 2: Random vs. LODO Macro-F1, paired generalization drop & per-class LODO F1."""
    study_rows = read_csv("results/gate2/classification/study.csv", expected_total=42)
    class_rows = read_csv("results/gate2/classification/class.csv", expected_total=420)

    models_order = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    s_lookup = {(r["study"], r["model"]): r for r in study_rows}

    fig = plt.figure(figsize=(6.95, 5.65))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.10, 1.00], hspace=0.54, wspace=0.38)

    # Panel a: Paired Random vs LODO Macro-F1 across 4 studies + equal mean
    ax_a = fig.add_subplot(gs[0, :])
    panel_tag(ax_a, "a", x=-0.07, y=1.10)
    groups = [*STUDIES, "equal_mean"]
    group_labels = ["SRP171040", "SRP173393", "SRP182008", "SRP235541", "4-Study Equal Mean"]
    x_base = np.arange(len(groups))
    offsets = np.linspace(-0.30, 0.30, len(models_order))

    for m_idx, model in enumerate(models_order):
        xs = x_base + offsets[m_idx]
        r_vals = [float(s_lookup[(g, model)]["random_f1"]) for g in groups]
        l_vals = [float(s_lookup[(g, model)]["lodo_f1"]) for g in groups]
        col = MODEL_COLORS[model]
        for x_pt, rv, lv in zip(xs, r_vals, l_vals):
            ax_a.plot([x_pt, x_pt], [lv, rv], color=col, linewidth=1.25, alpha=0.72, zorder=2)
        ax_a.scatter(
            xs,
            r_vals,
            marker="o",
            s=28,
            facecolor="white",
            edgecolor=col,
            linewidth=1.35,
            zorder=3,
        )
        ax_a.scatter(
            xs,
            l_vals,
            marker="s",
            s=28,
            color=col,
            label=MODEL_LABELS[model],
            zorder=4,
        )

    ax_a.axvline(3.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels(group_labels, fontsize=7.8)
    ax_a.set_ylabel("Macro-F1 (6 classes)", fontsize=8.0)
    ax_a.set_ylim(0.58, 1.02)
    ax_a.set_title(
        "Random splits (open circles) vs. unseen-study LODO (filled squares) Macro-F1",
        fontsize=8.5,
    )
    ax_a.grid(axis="y")
    handles, labels = ax_a.get_legend_handles_labels()
    ax_a.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.17),
        ncol=5,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.0,
        handletextpad=0.3,
    )

    # Panel b: Paired generalization gap (F1_random - F1_LODO) + 3-seed MLP span
    ax_b = fig.add_subplot(gs[1, 0])
    panel_tag(ax_b, "b", x=-0.20, y=1.10)
    y_m = np.arange(len(models_order))[::-1]
    mean_deltas = [float(s_lookup[("equal_mean", m)]["delta_f1"]) for m in models_order]
    bars_b = ax_b.barh(
        y_m,
        mean_deltas,
        height=0.55,
        color=[MODEL_COLORS[m] for m in models_order],
        alpha=0.88,
        edgecolor="#111827",
        linewidth=0.5,
    )
    markers_st = ["o", "^", "D", "v"]
    for s_i, st in enumerate(STUDIES):
        st_vals = [float(s_lookup[(st, m)]["delta_f1"]) for m in models_order]
        ax_b.scatter(
            st_vals,
            y_m + (s_i - 1.5) * 0.08,
            marker=markers_st[s_i],
            s=18,
            color="#111827",
            facecolor="white",
            linewidth=0.9,
            zorder=4,
            label=st.replace("SRP", ""),
        )
    seed_deltas = [
        float(s_lookup[("equal_mean", sm)]["delta_f1"])
        for sm in ("mlp_20261222", "mlp_20261223", "mlp_20261224")
    ]
    mlp_y = y_m[models_order.index("mlp_20261222")]
    ax_b.plot(
        [min(seed_deltas), max(seed_deltas)],
        [mlp_y, mlp_y],
        color="#111827",
        linewidth=2.0,
        zorder=5,
    )
    for m_idx, (bar, val) in enumerate(zip(bars_b, mean_deltas)):
        mod_key = models_order[m_idx]
        rightmost = max(val, *(float(s_lookup[(st, mod_key)]["delta_f1"]) for st in STUDIES))
        ax_b.text(
            rightmost + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"+{val:.3f}",
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold",
        )
    ax_b.set_yticks(y_m)
    ax_b.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=7.6)
    ax_b.set_xlim(0.0, 0.355)
    ax_b.set_xlabel("Macro-F1 drop (Random − LODO)", fontsize=7.8)
    ax_b.set_title("Drop on unseen studies (4-study mean)", fontsize=8.3)
    ax_b.grid(axis="x")
    ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.26),
        fontsize=7.5,
        ncol=4,
        frameon=False,
        columnspacing=0.6,
        handletextpad=0.2,
    )

    # Panel c: Four-study equal-weight LODO per-class F1 heatmap
    ax_c = fig.add_subplot(gs[1, 1])
    panel_tag(ax_c, "c", x=-0.20, y=1.10)
    lodo_cls = filter_rows(
        class_rows,
        expected_count=4 * 7 * 6,
        label="class.csv LODO 4 studies",
        design="LODO",
        study=STUDIES,
    )
    mat = np.zeros((len(models_order), len(CLASSES)))
    for i, m in enumerate(models_order):
        for j, c_name in enumerate(CLASSES):
            vals = [float(r["f1"]) for r in lodo_cls if r["model"] == m and r["label"] == c_name]
            require(len(vals) == 4, f"Expected 4 study F1s for {m} {c_name}")
            mat[i, j] = float(np.mean(vals))
    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.40, vmax=0.98, aspect="auto")
    ax_c.set_xticks(np.arange(len(CLASSES)))
    ax_c.set_xticklabels(CLASS_ABBR, fontsize=7.6)
    ax_c.set_yticks(np.arange(len(models_order)))
    ax_c.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=7.6)
    ax_c.set_title("Unseen-study (LODO) F1 by cell type", fontsize=8.3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 0.76 else "#111827"
            ax_c.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.045, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5)

    return save_deterministic_figure(fig, "fig2_rq1_generalization")


def _plot_confusion_grid(
    conf_rows: list[dict[str, str]],
    model_key: str,
    model_title: str,
    axes: list[plt.Axes],
) -> None:
    sub = filter_rows(
        conf_rows,
        expected_count=24,
        label=f"confusion {model_key} LODO 4 studies",
        model=model_key,
        design="LODO",
        study=STUDIES,
    )
    label_col = "label" if "label" in sub[0] else "true_class"
    by_study_cls = {(r["study"], r[label_col]): r for r in sub}

    for idx, study in enumerate(STUDIES):
        ax = axes[idx]
        mat = np.zeros((6, 6), dtype=np.float64)
        supports = []
        for i, true_c in enumerate(CLASSES):
            row = by_study_cls[(study, true_c)]
            supports.append(int(row["support"]))
            for j, pred_c in enumerate(CLASSES):
                mat[i, j] = 100.0 * float(row[f"fraction_{pred_c}"])
        ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(CLASS_ABBR, fontsize=7.5)
        ax.set_yticks(np.arange(6))
        ax.set_yticklabels(CLASS_ABBR, fontsize=7.5)
        if idx % 2 == 0:
            ax.set_ylabel("Reference class", fontsize=7.8)
        if idx >= 2:
            ax.set_xlabel("Predicted class", fontsize=7.8)
        ax.set_title(f"{study} ({model_title}, n={sum(supports):,})", fontsize=8.1, pad=5)
        for i in range(6):
            for j in range(6):
                pct = mat[i, j]
                label_txt = "100" if pct >= 99.95 else (f"{pct:.0f}" if pct >= 10.0 else (f"{pct:.1f}" if pct >= 0.1 else "0"))
                col = "white" if pct >= 52.0 else "#111827"
                ax.text(j, i, label_txt, ha="center", va="center", fontsize=7.5, color=col)


def make_figS1() -> dict[str, str]:
    """Supplementary Fig S1: LightGBM 4-study LODO row-normalized confusion matrices."""
    conf_g2 = read_csv("results/gate2/classification/confusion.csv", expected_total=420)
    fig_s1 = plt.figure(figsize=(6.95, 5.20))
    gs_s1 = gridspec.GridSpec(2, 2, figure=fig_s1, hspace=0.36, wspace=0.28)
    s1_axes = [fig_s1.add_subplot(gs_s1[r, c]) for r in range(2) for c in range(2)]
    _plot_confusion_grid(conf_g2, "lgbm", "LightGBM row-%", s1_axes)
    return save_deterministic_figure(fig_s1, "figS1_lgbm_confusion")


def make_fig3(pr_curves: dict[str, np.ndarray]) -> dict[str, str]:
    """Fig 3: MLP 4-study LODO confusion matrices + Endodermis PR curves."""
    conf_g2 = read_csv("results/gate2/classification/confusion.csv", expected_total=420)
    study_g2 = read_csv("results/gate2/classification/study.csv", expected_total=42)
    s_lookup = {(r["study"], r["model"]): r for r in study_g2}

    fig = plt.figure(figsize=(6.95, 7.90))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.90, 0.90], hspace=0.40)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.38, wspace=0.28)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.26)

    top_axes = [fig.add_subplot(gs_top[r, c]) for r in range(2) for c in range(2)]
    panel_tag(top_axes[0], "a", x=-0.54, y=1.15)
    _plot_confusion_grid(conf_g2, "mlp_20261222", "MLP row-%", top_axes)

    pr_axes = [fig.add_subplot(gs_bot[0, c]) for c in range(4)]
    panel_tag(pr_axes[0], "b", x=-0.34, y=1.18)
    pr_models = [
        ("logreg", "LogReg LODO", "-", 1.25),
        ("lgbm", "LightGBM LODO", "-", 1.30),
        ("mlp_20261222", "MLP LODO", "-", 1.45),
        ("mlp_ens", "MLP ens. LODO", "--", 1.25),
    ]
    for idx, study in enumerate(STUDIES):
        ax = pr_axes[idx]
        for m_key, m_lbl, ls, lw in pr_models:
            arr = pr_curves[f"{study}_{m_key}_LODO"]
            ax.plot(arr[0, :], arr[1, :], color=MODEL_COLORS[m_key], linestyle=ls, linewidth=lw, label=m_lbl)
        arr_rnd = pr_curves[f"{study}_mlp_20261222_random"]
        ax.plot(arr_rnd[0, :], arr_rnd[1, :], color="#111827", linestyle=":", linewidth=1.05, label="MLP Random")
        prev = float(s_lookup[(study, "mlp_20261222")]["endodermis_fraction"])
        ap_mlp = float(s_lookup[(study, "mlp_20261222")]["lodo_ap"])
        ap_lgb = float(s_lookup[(study, "lgbm")]["lodo_ap"])
        ax.axhline(prev, color="#6b7280", linestyle="-.", linewidth=0.85, label="Prevalence")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.04)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        if idx == 0:
            ax.set_ylabel("Endodermis precision", fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Recall", fontsize=7.8)
        ax.set_title(f"{study}\nprev={100*prev:.1f}%", fontsize=8.0)
        ax.grid(True)
        ax.text(
            0.05,
            0.18,
            f"AP (LODO):\nMLP {ap_mlp:.3f}\nLGB {ap_lgb:.3f}",
            transform=ax.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.92},
        )
    handles, labels = pr_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=6,
        frameon=False,
        fontsize=7.5,
        handlelength=1.4,
        columnspacing=0.8,
    )

    return save_deterministic_figure(fig, "fig3_confusion_pr")


def make_fig4() -> dict[str, str]:
    """Fig 4: 15-bin reliability diagrams (MLP) & 4-model U/A/B NLL, ECE, Brier comparison."""
    bins_rows = read_csv("results/gate3/bins.csv", expected_total=720)
    cal_rows = read_csv("results/gate3/calibration.csv", expected_total=48)
    sum_rows = read_csv("results/gate3/summary.csv", expected_total=7034)

    min_bin_n = 20

    fig = plt.figure(figsize=(6.95, 6.25))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.00], hspace=0.72)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.22)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.30)

    cal_lookup = {(r["study"], r["model"], r["state"]): r for r in cal_rows}
    rel_axes = [fig.add_subplot(gs_top[0, i]) for i in range(4)]
    panel_tag(rel_axes[0], "a", x=-0.32, y=1.14)

    for idx, study in enumerate(STUDIES):
        ax = rel_axes[idx]
        ax.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=0.9, zorder=1)
        for state, marker in (("U", "o"), ("A", "^"), ("B", "s")):
            b_sub = filter_rows(
                bins_rows,
                expected_count=15,
                label=f"bins {study} mlp_20261222 {state}",
                study=study,
                model="mlp_20261222",
                state=state,
            )
            dense = [r for r in b_sub if int(r["n"]) >= min_bin_n]
            sparse = [r for r in b_sub if 0 < int(r["n"]) < min_bin_n]

            confs = [float(r["confidence"]) for r in dense]
            accs = [float(r["accuracy"]) for r in dense]
            lows, highs = [], []
            for r in dense:
                lo, hi = wilson_ci(float(r["accuracy"]), int(r["n"]))
                lows.append(float(r["accuracy"]) - lo)
                highs.append(hi - float(r["accuracy"]))

            ax.errorbar(
                confs,
                accs,
                yerr=[lows, highs],
                fmt="none",
                ecolor=STATE_COLORS[state],
                elinewidth=0.75,
                alpha=0.45,
                capsize=1.5,
                zorder=2,
            )
            ax.plot(
                confs,
                accs,
                marker=marker,
                markersize=3.6,
                linewidth=1.25,
                color=STATE_COLORS[state],
                label=STATE_LABELS[state],
                zorder=3,
            )
            if sparse:
                s_confs = [float(r["confidence"]) for r in sparse]
                s_accs = [float(r["accuracy"]) for r in sparse]
                ax.scatter(
                    s_confs,
                    s_accs,
                    marker=marker,
                    s=14,
                    facecolor="white",
                    edgecolor=STATE_COLORS[state],
                    linewidth=0.85,
                    alpha=0.65,
                    zorder=2,
                )

        c_u = cal_lookup[(study, "mlp_20261222", "U")]
        c_a = cal_lookup[(study, "mlp_20261222", "A")]
        c_b = cal_lookup[(study, "mlp_20261222", "B")]
        ece_str = "/".join(f"{float(c['ece']):.2f}".lstrip("0") for c in (c_u, c_a, c_b))
        ax.text(
            0.96,
            0.04,
            f"T: {float(c_a['T']):.2f} / {float(c_b['T']):.2f}\nECE: {ece_str}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.90},
        )
        ax.set_xlim(0.18, 1.03)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks([0.2, 0.6, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        if idx == 0:
            ax.set_ylabel("Observed accuracy", fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Mean MSP", fontsize=7.8)
        ax.set_title(f"{study} (MLP)", fontsize=8.1)
        ax.grid(True)

    handles_top, labels_top = rel_axes[0].get_legend_handles_labels()
    fig.legend(
        handles_top,
        labels_top,
        loc="center",
        bbox_to_anchor=(0.50, 0.502),
        ncol=3,
        frameon=False,
        fontsize=7.6,
    )
    fig.text(
        0.50,
        0.466,
        "Connected filled markers: bins with n ≥ 20 cells (95% Wilson CI); open markers: n < 20 (unconnected)",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#4b5563",
    )

    # Panel b: 4-model U/A/B NLL, 15-bin ECE, Brier score
    models_prob = ("logreg", "lgbm", "mlp_20261222", "mlp_ens")
    metrics_cfg = [
        ("nll", "Negative log-likelihood (NLL)", (0.0, 3.25)),
        ("ece", "Calibration error (ECE)", (0.0, 0.25)),
        ("brier", "Multiclass Brier score", (0.0, 0.50)),
    ]
    bot_axes = [fig.add_subplot(gs_bot[0, i]) for i in range(3)]
    panel_tag(bot_axes[0], "b", x=-0.26, y=1.14)

    for m_i, (met, met_title, ylims) in enumerate(metrics_cfg):
        ax = bot_axes[m_i]
        x_m = np.arange(len(models_prob))
        w = 0.25
        for s_i, state in enumerate(("U", "A", "B")):
            means = []
            for mod in models_prob:
                s_row = filter_rows(
                    sum_rows,
                    expected_count=1,
                    label=f"summary calibration {mod} {state} {met}",
                    table="calibration",
                    model=mod,
                    state=state,
                    metric=met,
                )[0]
                means.append(float(s_row["mean"]))
            pos = x_m + (s_i - 1) * w
            ax.bar(pos, means, width=w, color=STATE_COLORS[state], alpha=0.88, edgecolor="#111827", linewidth=0.4)
            for mod_idx, mod in enumerate(models_prob):
                pts = [float(cal_lookup[(st, mod, state)][met]) for st in STUDIES]
                ax.scatter(
                    np.full(4, pos[mod_idx]),
                    pts,
                    s=10,
                    color="#111827",
                    alpha=0.75,
                    zorder=4,
                )
        ax.set_xticks(x_m)
        ax.set_xticklabels(["LogReg", "LGBM", "MLP", "MLP ens."], fontsize=7.5, rotation=15)
        ax.set_ylim(*ylims)
        ax.set_title(met_title, fontsize=8.0)
        ax.grid(axis="y")

    return save_deterministic_figure(fig, "fig4_calibration_reliability")


def make_fig5(rc_curves: dict[tuple[str, str, str], np.ndarray]) -> dict[str, str]:
    """Fig 5: Risk-Coverage curves, threshold transfer, Endodermis/outside acceptance & budget swaps."""
    sel_rows = read_csv("results/gate3/selective.csv", expected_total=208)
    chg_rows = read_csv("results/gate3/selective_changes.csv", expected_total=132)
    sw_rows = read_csv("results/gate3/switches.csv", expected_total=48)
    out_rows = read_csv("results/gate3/outside.csv", expected_total=48)
    sum_rows = read_csv("results/gate3/summary.csv", expected_total=7034)

    by_cls_actual = filter_rows(
        chg_rows,
        expected_count=16,
        label="selective_changes by_class_minus_global",
        policy="by_class",
        comparison="by_class_minus_global",
    )
    require(len(by_cls_actual) == 16, "Expected 16 rows for policy=='by_class' & by_class_minus_global")

    fig = plt.figure(figsize=(6.95, 9.10))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.95, 1.05, 1.15], hspace=0.68)
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.23)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.38)
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.38)

    locked_mlp = filter_rows(
        sel_rows,
        expected_count=12,
        label="selective mlp_20261222 locked",
        model="mlp_20261222",
        policy="locked",
    )
    locked_lookup = {(r["study"], r["state"]): r for r in locked_mlp}

    # Panel a: 4-study Risk-Coverage curves for MLP with transferred U/A/B operating points
    rc_axes = [fig.add_subplot(gs_r1[0, i]) for i in range(4)]
    panel_tag(rc_axes[0], "a", x=-0.32, y=1.14)
    for idx, study in enumerate(STUDIES):
        ax = rc_axes[idx]
        ax.axvline(0.90, color="#111827", linestyle=":", linewidth=0.9, label="90% target" if idx == 0 else None)
        for state, ls, mk in (("U", ":", "o"), ("A", "--", "^"), ("B", "-", "s")):
            arr = rc_curves[(study, "mlp_20261222", state)]
            ax.plot(
                arr[:, 3],
                arr[:, 4],
                color=STATE_COLORS[state],
                linestyle=ls,
                linewidth=1.2,
                label=f"{state} curve" if idx == 0 else None,
            )
            op = locked_lookup[(study, state)]
            ax.scatter(
                [float(op["c"])],
                [float(op["risk"])],
                color=STATE_COLORS[state],
                marker=mk,
                s=34,
                edgecolor="white",
                linewidth=0.6,
                zorder=5,
                label=f"{state} cutoff" if idx == 0 else None,
            )
        ax.set_xlim(0.40, 1.03)
        ax.set_ylim(0.0, 0.31)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.1, 0.2, 0.3])
        if idx == 0:
            ax.set_ylabel("Selective risk", fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Coverage (c)", fontsize=7.8)
        ax.set_title(f"{study} (MLP)", fontsize=8.1)
        ax.grid(True)

    handles_a, labels_a = rc_axes[0].get_legend_handles_labels()
    fig.legend(
        handles_a,
        labels_a,
        loc="center",
        bbox_to_anchor=(0.50, 0.658),
        ncol=7,
        frameon=False,
        fontsize=7.5,
        handlelength=1.1,
        columnspacing=0.65,
    )

    # Panel b: Paired A vs B target-coverage error and Endodermis coverage gap (MLP)
    ax_b1 = fig.add_subplot(gs_r2[0, 0])
    ax_b2 = fig.add_subplot(gs_r2[0, 1])
    panel_tag(ax_b1, "b", x=-0.22, y=1.11)

    y_rows = np.arange(5)[::-1]
    row_names = ["SRP171040", "SRP173393", "SRP182008", "SRP235541", "Equal Mean"]

    a_devs = [100.0 * float(locked_lookup[(s, "A")]["deviation"]) for s in STUDIES]
    b_devs = [100.0 * float(locked_lookup[(s, "B")]["deviation"]) for s in STUDIES]
    a_devs.append(float(np.mean(a_devs)))
    b_devs.append(float(np.mean(b_devs)))

    a_gaps = [100.0 * float(locked_lookup[(s, "A")]["gap"]) for s in STUDIES]
    b_gaps = [100.0 * float(locked_lookup[(s, "B")]["gap"]) for s in STUDIES]
    a_gaps.append(float(np.mean(a_gaps)))
    b_gaps.append(float(np.mean(b_gaps)))

    dev_chg = filter_rows(
        sum_rows,
        expected_count=1,
        label="summary selective_changes mlp_20261222 locked B_minus_A deviation",
        table="selective_changes",
        model="mlp_20261222",
        policy="locked",
        comparison="B_minus_A",
        metric="deviation",
    )[0]
    require(abs((b_devs[-1] - a_devs[-1]) / 100.0 - float(dev_chg["mean"])) <= 1e-12, "Deviation mean mismatch")

    for y_i, av, bv in zip(y_rows, a_devs, b_devs):
        ax_b1.plot([av, bv], [y_i, y_i], color="#9ca3af", linewidth=1.6, zorder=2)
    ax_b1.scatter(a_devs, y_rows, color=STATE_COLORS["A"], marker="^", s=38, zorder=4)
    ax_b1.scatter(b_devs, y_rows, color=STATE_COLORS["B"], marker="s", s=36, zorder=4)
    ax_b1.axvline(0.0, color="#111827", linestyle=":", linewidth=0.8)
    ax_b1.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_b1.set_yticks(y_rows)
    ax_b1.set_yticklabels(row_names, fontsize=7.6)
    ax_b1.set_xlim(-0.5, 14.5)
    ax_b1.set_xlabel("|c − 0.90| (percentage points)", fontsize=7.8)
    ax_b1.set_title("Coverage error |c − 0.90| (−5.3 pp)", fontsize=8.2)
    ax_b1.grid(axis="x")

    for y_i, av, bv in zip(y_rows, a_gaps, b_gaps):
        ax_b2.plot([av, bv], [y_i, y_i], color="#9ca3af", linewidth=1.6, zorder=2)
    ax_b2.scatter(a_gaps, y_rows, color=STATE_COLORS["A"], marker="^", s=38, label="In-domain scaling (A)", zorder=4)
    ax_b2.scatter(b_gaps, y_rows, color=STATE_COLORS["B"], marker="s", s=36, label="Held-out-study scaling (B)", zorder=4)
    ax_b2.axvline(0.0, color="#111827", linestyle=":", linewidth=0.8)
    ax_b2.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_b2.set_yticks(y_rows)
    ax_b2.set_yticklabels(row_names, fontsize=7.6)
    ax_b2.set_xlim(-13.5, 16.5)
    ax_b2.set_xlabel(r"Signed $C_{\mathrm{endo}} - c$ (percentage points)", fontsize=7.8)
    ax_b2.set_title("Endodermis coverage gap (−0.26 pp)", fontsize=8.2)
    ax_b2.grid(axis="x")

    handles_b, labels_b = ax_b2.get_legend_handles_labels()
    fig.legend(
        handles_b,
        labels_b,
        loc="center",
        bbox_to_anchor=(0.50, 0.360),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.6,
    )

    # Panel c: Endodermis coverage, effective recall, accounting lower bound & outside-set acceptance
    ax_c = fig.add_subplot(gs_r3[0, 0])
    panel_tag(ax_c, "c", x=-0.20, y=1.09)
    out_mlp = filter_rows(out_rows, 12, "outside mlp_20261222", model="mlp_20261222")
    out_map = {(r["study"], r["state"]): float(r["c"]) for r in out_mlp}

    x_st = np.arange(len(STUDIES))
    w_c = 0.25
    c_endo_b = [float(locked_lookup[(s, "B")]["C_endo"]) for s in STUDIES]
    r_endo_b = [float(locked_lookup[(s, "B")]["R_endo"]) for s in STUDIES]
    lower_b = [float(locked_lookup[(s, "B")]["lower"]) for s in STUDIES]
    out_b = [out_map[(s, "B")] for s in STUDIES]
    out_a = [out_map[(s, "A")] for s in STUDIES]

    h_c_cov = ax_c.bar(x_st - w_c, c_endo_b, width=w_c, color="#009E73", label="Endo coverage (B)")
    h_c_rec = ax_c.bar(x_st, r_endo_b, width=w_c, color="#56B4E9", label="Endo eff. recall (B)")
    h_c_outb = ax_c.bar(x_st + w_c, out_b, width=w_c, color="#7B4B94", alpha=0.88, label="Outside-set acc. (B)")
    h_c_low = ax_c.scatter(x_st - w_c, lower_b, marker="_", s=95, color="#111827", linewidth=2.0, zorder=5, label="Min. possible cov.")
    h_c_outa = ax_c.scatter(x_st + w_c, out_a, marker="^", s=26, color="#D55E00", edgecolor="white", linewidth=0.4, zorder=5, label="Outside-set acc. (A)")
    ax_c.set_xticks(x_st)
    ax_c.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_ylabel("Proportion", fontsize=7.8)
    ax_c.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_c.set_title("Endodermis & outside-set acceptance (MLP)", fontsize=8.1)
    ax_c.grid(axis="y")
    ax_c.legend(
        handles=[h_c_cov, h_c_rec, h_c_low, h_c_outb, h_c_outa],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.25),
        ncol=2,
        fontsize=7.5,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.1,
    )

    # Panel d: Unidirectional cutoff-transfer expansion vs. fixed 90% equal-budget swaps
    ax_d = fig.add_subplot(gs_r3[0, 1])
    panel_tag(ax_d, "d", x=-0.20, y=1.09)
    sw_locked = filter_rows(sw_rows, 4, "switches mlp_20261222 locked", model="mlp_20261222", policy="locked")
    sw_b90_all = filter_rows(sw_rows, 16, "switches all models budget90", policy="budget90")
    sw_lock_map = {r["study"]: r for r in sw_locked}
    sw_b90_map = {(r["study"], r["model"]): r for r in sw_b90_all}

    for st in STUDIES:
        require(int(sw_lock_map[st]["outgoing_n"]) == 0, f"Expected 0 outgoing under locked for {st}")

    lock_hits = [int(sw_lock_map[s]["incoming_hits"]) for s in STUDIES]
    lock_other_ok = [
        int(sw_lock_map[s]["incoming_n"]) - int(sw_lock_map[s]["incoming_errors"]) - int(sw_lock_map[s]["incoming_hits"])
        for s in STUDIES
    ]
    lock_errs = [int(sw_lock_map[s]["incoming_errors"]) for s in STUDIES]
    b90_mlp = [int(sw_b90_map[(s, "mlp_20261222")]["incoming_n"]) for s in STUDIES]
    b90_lgb = [int(sw_b90_map[(s, "lgbm")]["incoming_n"]) for s in STUDIES]
    b90_lr = [int(sw_b90_map[(s, "logreg")]["incoming_n"]) for s in STUDIES]

    x_d = np.arange(len(STUDIES))
    w_d = 0.32
    h_d_eh = ax_d.bar(x_d - w_d / 2, lock_hits, width=w_d, color="#009E73", label="Transfer B−A: +Endo hits")
    h_d_oh = ax_d.bar(
        x_d - w_d / 2,
        lock_other_ok,
        bottom=lock_hits,
        width=w_d,
        color="#56B4E9",
        label="Transfer B−A: +other hits",
    )
    h_d_er = ax_d.bar(
        x_d - w_d / 2,
        lock_errs,
        bottom=np.array(lock_hits) + np.array(lock_other_ok),
        width=w_d,
        color="#E67E51",
        label="Transfer B−A: +errors",
    )
    h_d_mlp = ax_d.bar(x_d + w_d / 2, b90_mlp, width=w_d, color="#111827", label="Fixed 90% swaps: MLP")
    h_d_lgb = ax_d.scatter(x_d + w_d / 2 - 0.06, b90_lgb, marker="D", s=22, color=MODEL_COLORS["lgbm"], zorder=5, label="Fixed 90% swaps: LGBM")
    h_d_lr = ax_d.scatter(x_d + w_d / 2 + 0.06, b90_lr, marker="o", s=22, color=MODEL_COLORS["logreg"], zorder=5, label="Fixed 90% swaps: LogReg")

    for idx, val in enumerate(b90_mlp):
        ax_d.text(x_d[idx] + w_d + 0.02, val + 12, f"{val}", ha="left", va="center", fontsize=7.5, fontweight="bold")

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_d.set_xlim(-0.55, 3.82)
    ax_d.set_ylim(0, 1620)
    ax_d.set_yticks([0, 400, 800, 1200, 1600])
    ax_d.set_ylabel("Cells transferred / swapped", fontsize=7.8)
    ax_d.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_d.set_title("Cutoff transfer vs. fixed 90% swaps", fontsize=8.1)
    ax_d.grid(axis="y")
    ax_d.legend(
        handles=[h_d_eh, h_d_oh, h_d_er, h_d_mlp, h_d_lgb, h_d_lr],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.25),
        ncol=2,
        fontsize=7.5,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.05,
    )

    return save_deterministic_figure(fig, "fig5_rq2_selective_transfer")


def make_fig6() -> dict[str, str]:
    """Fig 6: High-confidence disagreements, fold-pair stability, enrichment + IG error, confounder ablation."""
    match_rows = read_csv("results/gate4/matches.csv", expected_total=40)
    stab_rows = read_csv("results/gate4/stability.csv", expected_total=36)
    enr_rows = read_csv("results/gate4/enrichment.csv", expected_total=12)
    ig_rows = read_csv("results/gate4/ig_residuals.csv", expected_total=25)
    g4_sum = read_csv("results/gate4/summary.csv", expected_total=9397)

    fig = plt.figure(figsize=(6.95, 8.70))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.00, 1.05], hspace=0.58, wspace=0.38)

    # Panel a: Uncalibrated T=1 MSP >= 0.90 Endodermis FN & FP counts (MLP)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.18, y=1.10)
    other_classes = [c for c in CLASSES if c != "Endodermis"]
    other_colors = [CLASS_COLORS[c] for c in other_classes]
    x_st = np.arange(len(STUDIES))
    w_a = 0.34

    fn_bottom = np.zeros(len(STUDIES))
    fp_bottom = np.zeros(len(STUDIES))
    m_lookup = {(r["study"], r["reference"], r["predicted"]): r for r in match_rows}
    total_sampled = sum(int(r["sampled"]) for r in match_rows)
    total_unpaired = sum(int(r["unpaired"]) for r in match_rows)
    require(total_sampled == 467 and total_unpaired == 0, f"Unexpected match totals: {total_sampled}, {total_unpaired}")

    for cls, col in zip(other_classes, other_colors):
        fn_vals = np.array([int(m_lookup[(s, "Endodermis", cls)]["eligible"]) for s in STUDIES])
        fp_vals = np.array([int(m_lookup[(s, cls, "Endodermis")]["eligible"]) for s in STUDIES])
        ax_a.bar(x_st - w_a / 2, fn_vals, bottom=fn_bottom, width=w_a, color=col, edgecolor="white", linewidth=0.3, label=cls)
        ax_a.bar(x_st + w_a / 2, fp_vals, bottom=fp_bottom, width=w_a, color=col, edgecolor="#111827", linewidth=0.4, hatch="//")
        fn_bottom += fn_vals
        fp_bottom += fp_vals

    for idx in range(len(STUDIES)):
        ax_a.text(x_st[idx] - w_a / 2, fn_bottom[idx] + 12, f"FN\n{int(fn_bottom[idx])}", ha="center", va="bottom", fontsize=7.5)
        ax_a.text(x_st[idx] + w_a / 2, fp_bottom[idx] + 12, f"FP\n{int(fp_bottom[idx])}", ha="center", va="bottom", fontsize=7.5)

    ax_a.set_xticks(x_st)
    ax_a.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_a.set_ylim(0, 825)
    ax_a.set_ylabel("Cells (uncalibrated MSP ≥ 0.90)", fontsize=7.8)
    ax_a.set_xlabel("Held-out study (467 UMI-matched pairs)", fontsize=7.6)
    ax_a.set_title("High-confidence Endodermis errors (MLP)", fontsize=8.2)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", ncol=2, columnspacing=0.6, handlelength=1.0)

    # Panel b: Cross-study LODO Top-50 Jaccard & shared-HVG Spearman across 6 split pairs
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.18, y=1.10)
    single_models = ("logreg", "lgbm", "mlp_20261222")
    x_b = np.arange(len(single_models))
    w_b = 0.19
    series_b = [
        ("primary", "jaccard", "Top-50 Jaccard (Endo)", "#009E73"),
        ("representative", "jaccard", "Top-50 Jaccard (all)", "#85b6b2"),
        ("primary", "spearman", "Shared-HVG ρ (Endo)", "#0072B2"),
        ("representative", "spearman", "Shared-HVG ρ (all)", "#E69F00"),
    ]
    for s_idx, (rk, col_name, lbl, col) in enumerate(series_b):
        means = []
        pos = x_b + (s_idx - 1.5) * w_b
        for m_idx, mod in enumerate(single_models):
            sub_s = filter_rows(stab_rows, 6, f"stability {mod} {rk}", model=mod, ranking=rk)
            vals = [float(r[col_name]) for r in sub_s]
            means.append(float(np.mean(vals)))
            ax_b.scatter(np.full(6, pos[m_idx]), vals, s=11, color="#111827", alpha=0.7, zorder=4)
        ax_b.bar(pos, means, width=w_b, color=col, alpha=0.88, edgecolor="#111827", linewidth=0.4, label=lbl)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["LogReg", "LightGBM", "MLP"], fontsize=7.8)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_ylabel("Overlap / rank correlation", fontsize=7.8)
    ax_b.set_xlabel("6 split pairs (each shares 2 of 3 training studies)", fontsize=7.6)
    ax_b.set_title("Attribution stability across study splits", fontsize=8.2)
    ax_b.grid(axis="y")
    ax_b.legend(loc="upper left", ncol=1, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94)

    # Panel c: Shahan 6-marker BH-FDR enrichment + row-aligned MLP IG relative completeness error
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.05, 1.15], wspace=0.22)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    panel_tag(ax_c1, "c", x=-0.36, y=1.15)

    enr_map = {(r["model"], r["study"]): r for r in enr_rows}
    q_mat = np.zeros((4, 3))
    for i, st in enumerate(STUDIES):
        for j, mod in enumerate(single_models):
            q_mat[i, j] = -np.log10(float(enr_map[(mod, st)]["q"]))
    ax_c1.imshow(q_mat, cmap="Greens", vmin=0.0, vmax=3.8, aspect="auto")
    ax_c1.set_xticks(np.arange(3))
    ax_c1.set_xticklabels(["LR", "LGB", "MLP"], fontsize=7.5)
    ax_c1.set_yticks(np.arange(4))
    ax_c1.set_yticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_c1.set_ylim(3.5, -0.5)
    ax_c1.set_title("Marker enrichment\n(x / M, *q ≤ 0.05)", fontsize=7.9)
    for i, st in enumerate(STUDIES):
        for j, mod in enumerate(single_models):
            r_e = enr_map[(mod, st)]
            sig = "*" if r_e["significant"] == "1" else ""
            txt_c = "white" if q_mat[i, j] >= 2.1 else "#111827"
            ax_c1.text(
                j,
                i,
                f"{r_e['x']}/{r_e['M']}{sig}",
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=txt_c,
            )

    ig_prim = filter_rows(ig_rows, 5, "ig_residuals primary", group="primary")
    ig_map = {r["study"]: r for r in ig_prim}
    pooled_med = 100.0 * float(ig_map["all"]["relative_median"])
    pooled_p95 = 100.0 * float(ig_map["all"]["relative_p95"])
    require(abs(pooled_med - 14.052598) < 1e-3 and abs(pooled_p95 - 75.798386) < 1e-3, "IG pooled stats mismatch")

    y_ig = np.arange(len(STUDIES))
    med_pct = [100.0 * float(ig_map[s]["relative_median"]) for s in STUDIES]
    p95_pct = [100.0 * float(ig_map[s]["relative_p95"]) for s in STUDIES]

    h_ig_med = ax_c2.barh(y_ig, med_pct, height=0.52, color="#E69F00", edgecolor="#111827", linewidth=0.45, label="Median")
    h_ig_p95 = ax_c2.scatter(p95_pct, y_ig, marker="D", s=24, color="#b91c1c", zorder=4, label="P95")
    h_ig_ref = ax_c2.axvline(5.0, color="#111827", linestyle="--", linewidth=1.0, label="5% ref.")
    ax_c2.set_yticks(y_ig)
    ax_c2.set_yticklabels([])
    ax_c2.set_ylim(3.5, -0.5)
    ax_c2.set_xlim(0, 122)
    ax_c2.set_xticks([0, 50, 100])
    ax_c2.set_xlabel(f"Rel. error (%)\nPooled: {pooled_med:.1f}% / {pooled_p95:.1f}%", fontsize=7.5)
    ax_c2.set_title("MLP IG error\n(n = 4,879)", fontsize=7.9)
    ax_c2.grid(axis="x")
    ax_c2.legend(
        handles=[h_ig_med, h_ig_p95, h_ig_ref],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.27),
        ncol=2,
        fontsize=7.5,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.7,
    )

    # Panel d: 3,873-gene (B u C u D) joint ablation paired changes
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.18, y=1.10)
    ens_placeholder = filter_rows(g4_sum, 1, "summary mlp_ens placeholder", model="mlp_ens")
    require(ens_placeholder[0]["status"] == "not run (excluded by design)", "Missing mlp_ens placeholder")

    ab_items = [
        ("classification", "U", "F1_LODO", "LODO\nF1"),
        ("classification", "U", "AP_LODO", "Endo\nAP"),
        ("locked", "B-A", "deviation", "B−A\n|c−0.90|"),
        ("locked", "B", "gap", "B Endo\ngap"),
    ]
    x_ab = np.arange(len(ab_items))
    w_ab = 0.24
    h_d_models, h_d_pts = [], []
    for m_i, mod in enumerate(single_models):
        pos = x_ab + (m_i - 1) * w_ab
        prim_deltas = []
        non_denyer_deltas = []
        denyer_deltas = []
        for pol, st_code, met, _ in ab_items:
            r_p = filter_rows(
                g4_sum,
                1,
                f"g4_sum {mod} primary {pol} {st_code} {met} delta",
                model=mod,
                scope="primary",
                policy=pol,
                state=st_code,
                metric=met,
                series="delta",
            )[0]
            r_nd = filter_rows(
                g4_sum,
                1,
                f"g4_sum {mod} non_Denyer {pol} {st_code} {met} delta",
                model=mod,
                scope="exploratory_non_Denyer",
                policy=pol,
                state=st_code,
                metric=met,
                series="delta",
            )[0]
            r_d = filter_rows(
                g4_sum,
                1,
                f"g4_sum {mod} Denyer {pol} {st_code} {met} delta",
                model=mod,
                scope="exploratory_Denyer",
                policy=pol,
                state=st_code,
                metric=met,
                series="delta",
            )[0]
            prim_deltas.append(float(r_p["mean"]))
            non_denyer_deltas.append(float(r_nd["mean"]))
            denyer_deltas.append(float(r_d["mean"]))
        h_d_models.append(
            ax_d.bar(
                pos,
                prim_deltas,
                width=w_ab,
                color=MODEL_COLORS[mod],
                alpha=0.88,
                edgecolor="#111827",
                linewidth=0.45,
                label=f"{MODEL_LABELS[mod]} (K=4)",
            )
        )
        p_nd = ax_d.scatter(
            pos,
            non_denyer_deltas,
            marker="o",
            s=18,
            facecolor="white",
            edgecolor="#111827",
            linewidth=0.9,
            zorder=4,
            label="Non-Denyer (K=3)" if m_i == 0 else None,
        )
        p_d = ax_d.scatter(
            pos,
            denyer_deltas,
            marker="x",
            s=22,
            color="#b91c1c",
            linewidth=1.15,
            zorder=5,
            label="SRP173393 (N=1)" if m_i == 0 else None,
        )
        if m_i == 0:
            h_d_pts.extend([p_nd, p_d])

    ax_d.axhline(0.0, color="#111827", linestyle=":", linewidth=0.9)
    ax_d.set_xticks(x_ab)
    ax_d.set_xticklabels([it[3] for it in ab_items], fontsize=7.5)
    ax_d.set_ylim(-0.042, 0.068)
    ax_d.set_ylabel("Change (ablated − original)", fontsize=7.8)
    ax_d.set_xlabel("3,873-gene union (B ∪ C ∪ D)", fontsize=7.6)
    ax_d.set_title("Removing 3,873 candidate confounder genes", fontsize=8.2)
    ax_d.grid(axis="y")
    ax_d.legend(
        handles=[*h_d_models, *h_d_pts],
        loc="upper center",
        bbox_to_anchor=(0.48, -0.27),
        ncol=2,
        fontsize=7.5,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.0,
    )

    return save_deterministic_figure(fig, "fig6_rq3_error_attribution_ablation")


def build_all_figures(csv_only: bool = False, artifacts_dir: Path | None = None) -> dict[str, str]:
    configure_style()
    verify_all_input_hashes()

    all_digests: dict[str, str] = {}
    all_digests.update(make_fig1())
    all_digests.update(make_figS1())
    all_digests.update(make_figS2())
    all_digests.update(make_fig2())
    all_digests.update(make_fig4())
    all_digests.update(make_fig6())

    if not csv_only:
        art_root = artifacts_dir if artifacts_dir is not None else (ROOT / "artifacts")
        pr_curves = load_verified_pr_curves(art_root)
        rc_curves = load_verified_rc_curves(art_root)
        all_digests.update(make_fig3(pr_curves))
        all_digests.update(make_fig5(rc_curves))
        require(len(all_digests) == 24, f"Expected 24 figure files (8x3 formats), got {len(all_digests)}")
    else:
        require(len(all_digests) == 18, f"Expected 18 CSV-backed figure files (6x3 formats), got {len(all_digests)}")

    for fname in sorted(all_digests):
        print(f"{all_digests[fname]}  figures/{fname}")
    return all_digests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate RootCellAI figures.")
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Regenerate only figures backed strictly by results/ CSVs (Fig 1, 2, 4, 6, S1, S2).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional path to local artifacts/ directory containing PR and risk-coverage curve archives.",
    )
    args = parser.parse_args()
    build_all_figures(csv_only=args.csv_only, artifacts_dir=args.artifacts_dir)
