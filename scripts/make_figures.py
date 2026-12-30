"""Deterministic publication figure generator for RootCellAI v2.0.0.

Reads exclusively verified aggregate CSV/JSON summary tables under
results/gate0..gate4/, results/v2/, and results/k9/ (zero raw count matrices,
zero cell-level prediction tables). Verifies SHA-256 manifests for legacy
Gate 4 CSVs, results/v2/SHA256SUMS, and results/k9/SHA256SUMS, enforces
rendered font size >= 7.5 pt across every Matplotlib Text artist, and emits
byte-deterministic .svg, 300-DPI .png, and vector .pdf deliverables for all
11 figure sets (fig1..fig9, figS1, figS2 = 33 files) into figures/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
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
import matplotlib.text as mtext
import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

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

STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
S_NEW = ("SRP166333", "SRP169576", "SRP267870", "SRP285817", "SRP394711")
ALL_K9 = (*STUDIES, *S_NEW)
STUDY_SHORT = {
    "SRP171040": "Ryu",
    "SRP173393": "Denyer",
    "SRP182008": "Zhang",
    "SRP235541": "Wendrich",
    "SRP166333": "Jean-Bapt.",
    "SRP169576": "Shulse",
    "SRP267870": "Shahan",
    "SRP285817": "Gala",
    "SRP394711": "Nolan",
}
CLASSES = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele")
CLASS_ABBR = ("Col", "Cor", "End", "Epi", "LRC", "Ste")

MODEL_LABELS = {
    "centroid": "Centroid",
    "logreg": "LogReg",
    "lgbm": "LightGBM",
    "mlp_20261222": "Single-seed MLP",
    "mlp_ens": "MLP ensemble",
}
# Distinct Okabe-Ito-based palette so LogReg (teal) and Single-seed MLP (blue) separate cleanly.
MODEL_COLORS = {
    "centroid": "#6e7781",
    "logreg": "#009e73",
    "lgbm": "#d55e00",
    "mlp_20261222": "#0072b2",
    "mlp_ens": "#8250df",
}
STATE_COLORS = {
    "U": "#6e7781",
    "A": "#d55e00",
    "B": "#007b6a",
}
STATE_LABELS = {
    "U": "Uncalibrated (T = 1)",
    "A": "In-domain scaling",
    "B": "Held-out-study scaling",
}
CLASS_COLORS = {
    "Columella": "#5778a4",
    "Cortex": "#e69f00",
    "Endodermis": "#009e73",
    "Epidermis": "#d55e00",
    "LRC": "#56b4e9",
    "Stele": "#cc79a7",
}

G4_BASELINE_SHA256 = {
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
    "provenance.csv": "9dff0902fca4e9cc151cabcf4cc9038d24e412e459aabbf9c049d96824479c81",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.5,
            "figure.titlesize": 9.4,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.35,
            "svg.hashsalt": "RootCellAI-v2.0.0",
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
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if expected_total is not None:
        require(len(rows) == expected_total, f"{rel_path}: expected {expected_total} rows, found {len(rows)}")
    return rows


def read_json(rel_path: str) -> dict:
    path = ROOT / rel_path
    require(path.exists(), f"Missing input JSON: {rel_path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def filter_rows(
    rows: list[dict[str, str]],
    expected_count: int | None,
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
    if expected_count is not None:
        require(len(matched) == expected_count, f"Filter failed for {label}: expected {expected_count}, got {len(matched)}")
    return matched


def find_one(rows: list[dict[str, str]], label: str, **criteria: str) -> dict[str, str]:
    return filter_rows(rows, 1, label, **criteria)[0]


def verify_sha256sums(sums_rel: str, folder_rel: str) -> None:
    sums_path = ROOT / sums_rel
    require(sums_path.exists(), f"Missing {sums_rel}")
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fpath = ROOT / folder_rel / fname.strip()
        require(fpath.exists(), f"Missing {folder_rel}/{fname}")
        require(
            expected in (sha256_file(fpath), sha256_csv_lf(fpath)),
            f"SHA-256 mismatch on {folder_rel}/{fname}",
        )


def verify_all_input_hashes() -> None:
    g4_dir = ROOT / "results/gate4"
    for name, expected in G4_BASELINE_SHA256.items():
        fpath = g4_dir / name
        require(fpath.exists(), f"Missing results/gate4/{name}")
        require(expected in (sha256_file(fpath), sha256_csv_lf(fpath)), f"SHA-256 mismatch on results/gate4/{name}")

    verify_sha256sums("results/v2/SHA256SUMS", "results/v2")
    verify_sha256sums("results/k9/SHA256SUMS", "results/k9")


def assert_min_fontsize(fig: plt.Figure, stem: str, min_pt: float = 7.5) -> None:
    fig.canvas.draw()
    for artist in fig.findobj(mtext.Text):
        if not artist.get_visible():
            continue
        txt = artist.get_text().strip()
        if not txt:
            continue
        fs = float(artist.get_fontsize())
        require(
            fs + 1e-6 >= min_pt,
            f"{stem}: text artist {txt!r} has fontsize {fs:.2f} pt < {min_pt:.2f} pt",
        )


def save_deterministic_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    assert_min_fontsize(fig, stem, min_pt=7.5)
    digests: dict[str, str] = {}

    # 1. Deterministic SVG
    svg_buf = io.StringIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight", pad_inches=0.06)
    svg_text = re.sub(r"<dc:date>[^<]*</dc:date>", "", svg_buf.getvalue()).replace("\r\n", "\n")
    svg_path = FIG_DIR / f"{stem}.svg"
    svg_path.write_bytes(svg_text.encode("utf-8"))
    digests[f"{stem}.svg"] = sha256_file(svg_path)

    # 2. Deterministic vector PDF (strip CreationDate, ModDate, and variable /ID)
    pdf_buf = io.BytesIO()
    fig.savefig(
        pdf_buf,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={
            "Title": f"RootCellAI v2.0.0 {stem}",
            "Author": "RootCellAI Benchmark",
            "Creator": "RootCellAI make_figures.py",
            "Producer": "Matplotlib deterministic PDF",
            "CreationDate": None,
        },
    )
    pdf_bytes = pdf_buf.getvalue()
    pdf_bytes = re.sub(rb"/CreationDate\s*\([^)]*\)", b"", pdf_bytes)
    pdf_bytes = re.sub(rb"/ModDate\s*\([^)]*\)", b"", pdf_bytes)
    pdf_bytes = re.sub(rb"/ID\s*\[\s*<[0-9a-fA-F]+>\s*<[0-9a-fA-F]+>\s*\]", b"", pdf_bytes)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    pdf_path.write_bytes(pdf_bytes)
    digests[f"{stem}.pdf"] = sha256_file(pdf_path)

    # 3. Deterministic 300-DPI PNG
    png_raw = io.BytesIO()
    fig.savefig(png_raw, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    png_raw.seek(0)
    with Image.open(png_raw) as img:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "RootCellAI make_figures.py (v2.0.0)")
        png_path = FIG_DIR / f"{stem}.png"
        img.save(png_path, format="PNG", dpi=(300, 300), pnginfo=meta, optimize=False)
    digests[f"{stem}.png"] = sha256_file(png_path)

    plt.close(fig)
    return digests


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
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
    """Fig 1: K=4 diagnostic cohort flow, parallel closed/outside split, tissue mix, and outer-LODO split sizes."""
    flow_rows = read_csv("results/gate0/v12/flow.csv", 4)
    excl_rows = read_csv("results/gate0/v12/exclusions.csv", 123)
    class_rows = read_csv("results/gate0/v12/classes.csv", 4)
    frac_rows = read_csv("results/gate0/v12/class_fractions.csv", 4)
    fold_rows = read_csv("results/gate0/v12/folds.csv", 33)

    n_h5ad = sum(int(r["h5ad_rows"]) for r in flow_rows)
    n_unique = sum(int(r["source_unique_keys"]) for r in flow_rows) - sum(int(r["conflict_keys"]) for r in flow_rows)
    n_qc = sum(int(r["qc_pass"]) for r in flow_rows)
    n_closed = sum(int(r["closed"]) for r in flow_rows)
    n_outside = sum(int(r["outside_closed"]) for r in flow_rows)
    require([n_h5ad, n_unique, n_qc, n_closed, n_outside] == [88520, 75088, 60324, 52384, 7940], "Flow mismatch")

    out_counts: dict[str, int] = {}
    for r in excl_rows:
        if r["population"] == "outside_closed_set":
            out_counts[r["Celltype"]] = out_counts.get(r["Celltype"], 0) + int(r["n"])
    n_cc = out_counts["G2/M phase"] + out_counts["S phase"] + out_counts["G1/G0 phase"]
    n_mer = out_counts["Meristematic cell"]
    n_unk = out_counts["Unknow"]
    n_rc = out_counts["Root cap"]
    n_scn = out_counts["Stem cell niche"]

    lodo_folds = filter_rows(fold_rows, 4, "folds LODO", design="LODO")
    min_outer_endo = min(int(r["train_Endodermis"]) for r in lodo_folds)
    require(min_outer_endo == 2649, f"Unexpected min outer-LODO train Endodermis: {min_outer_endo}")

    fig = plt.figure(figsize=(7.20, 6.75))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.38, 1.00], hspace=0.52, wspace=0.40)

    ax_a = fig.add_subplot(gs[0, :])
    panel_tag(ax_a, "a", x=-0.05, y=1.06)
    ax_a.set_xlim(0.0, 10.68)
    ax_a.set_ylim(0.0, 4.35)
    ax_a.axis("off")
    ax_a.set_title("Diagnostic cohort selection and parallel partition (K = 4, 32,241 shared AGI loci)", fontsize=8.5, pad=8)

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_col: str = "#111827") -> None:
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
        ax_a.text(x + w / 2, y + h * 0.77, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=title_col)
        ax_a.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=7.5, color="#1f2937", linespacing=1.22)

    # Generous padding inside every box so no text touches box borders
    draw_box(0.06, 1.25, 1.66, 1.85, "scPlantDB\nrecords", f"{n_h5ad:,} rows\n4 studies\n(excl. 330542)", "#e8eef5", "#4c6a88")
    draw_box(1.96, 1.25, 1.54, 1.85, "Deduplicated\ncells", f"{n_unique:,} cells\n−13,116 dup.\n−316 conflict", "#dde8f3", "#4c6a88")
    draw_box(3.74, 1.25, 1.62, 1.85, "WT & approved\nreporters", f"{n_qc:,} cells\n−14,764 mutant\nQC ≥ 200 genes", "#d2e6f2", "#0072b2")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#374151", lw=1.0)
    ax_a.annotate("", xy=(1.90, 2.18), xytext=(1.78, 2.18), arrowprops=arrow_kw)
    ax_a.annotate("", xy=(3.68, 2.18), xytext=(3.56, 2.18), arrowprops=arrow_kw)

    fork_x0, fork_xm = 5.42, 5.60
    ax_a.plot([fork_x0, fork_xm], [2.18, 2.18], color="#374151", lw=1.0)
    ax_a.plot([fork_xm, fork_xm], [1.08, 3.30], color="#374151", lw=1.0)
    ax_a.annotate("", xy=(5.82, 3.30), xytext=(fork_xm, 3.30), arrowprops=arrow_kw)
    ax_a.annotate("", xy=(5.82, 1.08), xytext=(fork_xm, 1.08), arrowprops=arrow_kw)

    draw_box(
        5.88,
        2.44,
        4.72,
        1.72,
        f"Closed-set 6 root tissues: {n_closed:,} (86.8%)",
        "Columella, Cortex, Endodermis (4,879)\nEpidermis, LRC, Stele · 33 closed + 24 OOD",
        "#daf0ec",
        "#007b6a",
        "#005a4e",
    )

    out_box = mpatches.FancyBboxPatch(
        (5.88, 0.10),
        4.72,
        2.06,
        boxstyle="round,pad=0.05,rounding_size=0.09",
        facecolor="#f2eef8",
        edgecolor="#7c5ca8",
        linewidth=0.9,
    )
    ax_a.add_patch(out_box)
    ax_a.text(8.24, 1.90, f"Outside closed set: {n_outside:,} (13.2%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#4c2f78")
    out_parts = [
        (n_cc, "#6b5b95"),
        (n_mer, "#9a82c4"),
        (n_unk, "#b9a6d9"),
        (n_rc, "#d6c8eb"),
        (n_scn, "#4a3b69"),
    ]
    bar_x0, bar_w, bar_y, bar_h = 6.08, 4.32, 1.38, 0.23
    cursor = bar_x0
    for cnt, col in out_parts:
        seg_w = bar_w * (cnt / n_outside)
        ax_a.add_patch(mpatches.Rectangle((cursor, bar_y), seg_w, bar_h, facecolor=col, edgecolor="white", linewidth=0.5))
        cursor += seg_w
    ax_a.text(
        8.24,
        0.70,
        f"Cell cycle: {n_cc:,} | Meristem: {n_mer:,}\n"
        f"Root cap: {n_rc:,} | SCN: {n_scn:,} | 'Unknow': {n_unk:,}",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#1f2937",
        linespacing=1.28,
    )

    # Panel b: tissue mix
    ax_b = fig.add_subplot(gs[1, 0])
    panel_tag(ax_b, "b", x=-0.18, y=1.10)
    y_s = np.arange(len(STUDIES))[::-1]
    left_acc = np.zeros(len(STUDIES))
    frac_map = {r["study"]: r for r in frac_rows}
    cnt_map = {r["study"]: r for r in class_rows}
    for cls in CLASSES:
        vals = np.array([100.0 * float(frac_map[s][cls]) for s in STUDIES])
        ax_b.barh(y_s, vals, left=left_acc, height=0.58, color=CLASS_COLORS[cls], label=cls, edgecolor="white", linewidth=0.4)
        left_acc += vals
    ax_b.set_yticks(y_s)
    ax_b.set_yticklabels(STUDIES, fontsize=7.6)
    ax_b.set_xlim(0, 158)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Share of closed-set cells (%)", fontsize=7.8)
    ax_b.set_title("Tissue mix and Endodermis count", fontsize=8.4)
    for idx, s in enumerate(STUDIES):
        endo_n = int(cnt_map[s]["Endodermis"])
        endo_pct = 100.0 * float(frac_map[s]["Endodermis"])
        ax_b.text(102.2, y_s[idx], f"{endo_n:,} ({endo_pct:.1f}%)", va="center", ha="left", fontsize=7.5, color="#005a4e", fontweight="bold")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=3, frameon=False, fontsize=7.5, handlelength=1.0, columnspacing=0.8)

    # Panel c: outer-LODO split sizes (min 2,649 train Endo; clean non-overlapping bar labels)
    ax_c = fig.add_subplot(gs[1, 1])
    panel_tag(ax_c, "c", x=-0.18, y=1.10)
    x_idx = np.arange(len(STUDIES))
    outer_train = [int(next(r for r in lodo_folds if r["outer"] == s)["train_n"]) for s in STUDIES]
    outer_val = [int(next(r for r in lodo_folds if r["outer"] == s)["validation_n"]) for s in STUDIES]
    w = 0.34
    ax_c.bar(x_idx - w / 2 - 0.02, outer_train, width=w, color="#0072b2", label="Training studies (3)")
    b2 = ax_c.bar(x_idx + w / 2 + 0.02, outer_val, width=w, color="#d55e00", label="Held-out study (1)")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_c.set_xlim(-0.56, 3.88)
    ax_c.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_c.set_ylabel("Closed-set cells", fontsize=7.8)
    ax_c.set_ylim(0, 56000)
    ax_c.set_yticks([0, 15000, 30000, 45000])
    ax_c.set_yticklabels(["0", "15k", "30k", "45k"], fontsize=7.5)
    ax_c.set_title(f"Outer-LODO split sizes (min {min_outer_endo:,} train Endo)", fontsize=8.2)
    ax_c.grid(axis="y")
    for rect in b2:
        h = int(rect.get_height())
        # Left-align cleanly at the orange bar's left edge so it never overlaps the blue bar
        ax_c.text(rect.get_x(), h + 1100, f"{h/1000:.1f}k", ha="left", va="bottom", fontsize=7.5, color="#8a3800", fontweight="bold")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=7.5)

    return save_deterministic_figure(fig, "fig1_cohort_splits")


def make_fig2() -> dict[str, str]:
    """Fig 2: RQ1 Pooled Random vs LODO Macro-F1, paired drop, and per-class LODO F1."""
    study_rows = read_csv("results/gate2/classification/study.csv", 42)
    class_rows = read_csv("results/gate2/classification/class.csv", 420)
    models_order = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    s_lookup = {(r["study"], r["model"]): r for r in study_rows}

    fig = plt.figure(figsize=(7.10, 5.70))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.08, 1.0], hspace=0.56, wspace=0.42)

    ax_a = fig.add_subplot(gs[0, :])
    panel_tag(ax_a, "a", x=-0.06, y=1.09)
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
            ax_a.plot([x_pt, x_pt], [lv, rv], color=col, linewidth=1.15, alpha=0.70, zorder=2)
        ax_a.scatter(xs, r_vals, marker="o", s=28, facecolor="white", edgecolor=col, linewidth=1.35, zorder=3)
        ax_a.scatter(xs, l_vals, marker="s", s=28, color=col, label=MODEL_LABELS[model], zorder=4)

    ax_a.axvline(3.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels(group_labels, fontsize=7.8)
    ax_a.set_ylabel("Macro-F1 (6 classes)", fontsize=8.0)
    ax_a.set_ylim(0.58, 1.02)
    ax_a.set_title("Pooled random splits (open circles) vs. unseen-study LODO (filled squares) Macro-F1", fontsize=8.4)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, fontsize=7.5, columnspacing=0.8, handletextpad=0.3)

    # Panel b: Value labels cleanly placed right of all scatter markers & bar tips (zero overlaps!)
    ax_b = fig.add_subplot(gs[1, 0])
    panel_tag(ax_b, "b", x=-0.22, y=1.10)
    y_m = np.arange(len(models_order))[::-1]
    mean_deltas = [float(s_lookup[("equal_mean", m)]["delta_f1"]) for m in models_order]
    bars_b = ax_b.barh(y_m, mean_deltas, height=0.56, color=[MODEL_COLORS[m] for m in models_order], alpha=0.88, edgecolor="#111827", linewidth=0.5)
    markers_st = ["o", "^", "D", "v"]
    max_per_model = list(mean_deltas)
    for s_i, st in enumerate(STUDIES):
        st_vals = [float(s_lookup[(st, m)]["delta_f1"]) for m in models_order]
        for m_i, sv in enumerate(st_vals):
            max_per_model[m_i] = max(max_per_model[m_i], sv)
        ax_b.scatter(st_vals, y_m - 0.12 + s_i * 0.04, marker=markers_st[s_i], s=18, color="#111827", facecolor="white", linewidth=0.9, zorder=5, label=st.replace("SRP", ""))
    seed_deltas = [float(s_lookup[("equal_mean", sm)]["delta_f1"]) for sm in ("mlp_20261222", "mlp_20261223", "mlp_20261224")]
    mlp_y = y_m[models_order.index("mlp_20261222")]
    ax_b.plot([min(seed_deltas), max(seed_deltas)], [mlp_y + 0.17, mlp_y + 0.17], color="#111827", linewidth=2.0, zorder=6)
    for m_i, (bar, val) in enumerate(zip(bars_b, mean_deltas)):
        ax_b.text(
            max_per_model[m_i] + 0.009,
            bar.get_y() + bar.get_height() / 2,
            f"+{val:.3f}",
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold",
            color="#111827",
            zorder=6,
        )
    ax_b.set_yticks(y_m)
    ax_b.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=7.5)
    ax_b.set_xlim(0.0, 0.345)
    ax_b.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax_b.set_xlabel("Macro-F1 drop (Random − LODO)", fontsize=7.8)
    ax_b.set_title("Drop on unseen studies (4-study mean)", fontsize=8.3)
    ax_b.grid(axis="x")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), fontsize=7.5, ncol=4, frameon=False, columnspacing=0.6, handletextpad=0.2)

    ax_c = fig.add_subplot(gs[1, 1])
    panel_tag(ax_c, "c", x=-0.22, y=1.10)
    lodo_cls = filter_rows(class_rows, 168, "gate2 LODO 4 studies", design="LODO", study=STUDIES)
    mat = np.zeros((len(models_order), len(CLASSES)))
    for i, m in enumerate(models_order):
        for j, c_name in enumerate(CLASSES):
            vals = [float(r["f1"]) for r in lodo_cls if r["model"] == m and r["label"] == c_name]
            mat[i, j] = float(np.mean(vals))
    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.40, vmax=0.98, aspect="auto")
    ax_c.set_xticks(np.arange(len(CLASSES)))
    ax_c.set_xticklabels(CLASS_ABBR, fontsize=7.6)
    ax_c.set_yticks(np.arange(len(models_order)))
    ax_c.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=7.5)
    ax_c.set_title("Unseen-study (LODO) F1 by cell type", fontsize=8.3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 0.76 else "#111827"
            ax_c.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.045, pad=0.03)
    cbar.ax.tick_params(labelsize=7.5)

    return save_deterministic_figure(fig, "fig2_rq1_generalization")


def _plot_confusion_grid(conf_rows: list[dict[str, str]], model_key: str, model_title: str, axes: list[plt.Axes]) -> None:
    sub = filter_rows(conf_rows, 24, f"confusion {model_key}", model=model_key, design="LODO", study=STUDIES)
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
        ax.set_title(f"{study} ({model_title}, n={sum(supports):,})", fontsize=7.9)
        for i in range(6):
            for j in range(6):
                pct = mat[i, j]
                label_txt = "100" if pct >= 99.95 else (f"{pct:.0f}" if pct >= 10.0 else (f"{pct:.1f}" if pct >= 0.1 else "0"))
                col = "white" if pct >= 52.0 else "#111827"
                ax.text(j, i, label_txt, ha="center", va="center", fontsize=7.5, color=col)


def make_fig3_and_figS1() -> dict[str, str]:
    """Fig 3: Single-seed MLP LODO confusion + dot plots (no truncated bars!) for Endodermis AP & F1/Prec/Rec; Fig S1: LightGBM."""
    conf_g2 = read_csv("results/gate2/classification/confusion.csv", 420)
    study_g2 = read_csv("results/gate2/classification/study.csv", 42)
    class_g2 = read_csv("results/gate2/classification/class.csv", 420)
    s_lookup = {(r["study"], r["model"]): r for r in study_g2}
    c_lookup = {(r["study"], r["model"], r["design"], r["label"]): r for r in class_g2}

    fig = plt.figure(figsize=(7.05, 7.80))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.50, 1.04], hspace=0.46)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.36, wspace=0.28)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.36)

    top_axes = [fig.add_subplot(gs_top[r, c]) for r in range(2) for c in range(2)]
    panel_tag(top_axes[0], "a", x=-0.38, y=1.16)
    _plot_confusion_grid(conf_g2, "mlp_20261222", "1-seed MLP row-%", top_axes)

    # Panel b (left): Dot/dumbbell plot (replaces truncated bar chart) for Endodermis Random vs LODO AP
    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax_b1, "b", x=-0.20, y=1.12)
    prob_models = ("logreg", "lgbm", "mlp_20261222", "mlp_ens")
    x_s = np.arange(len(STUDIES))
    offs_b = np.linspace(-0.24, 0.24, len(prob_models))
    for m_i, mod in enumerate(prob_models):
        pos = x_s + offs_b[m_i]
        lodo_aps = [float(s_lookup[(st, mod)]["lodo_ap"]) for st in STUDIES]
        rand_aps = [float(s_lookup[(st, mod)]["random_ap"]) for st in STUDIES]
        col = MODEL_COLORS[mod]
        for xp, lv, rv in zip(pos, lodo_aps, rand_aps):
            ax_b1.plot([xp, xp], [lv, rv], color=col, linewidth=1.15, alpha=0.65, zorder=2)
        ax_b1.scatter(pos, rand_aps, marker="o", s=22, facecolor="white", edgecolor=col, linewidth=1.2, zorder=3, label="Random AP" if m_i == 0 else None)
        ax_b1.scatter(pos, lodo_aps, marker="s", s=26, color=col, edgecolor="#111827", linewidth=0.45, zorder=4, label=MODEL_LABELS[mod])
    ax_b1.set_xticks(x_s)
    ax_b1.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_b1.set_ylim(0.80, 1.02)
    ax_b1.set_ylabel("Endodermis AP", fontsize=7.8)
    ax_b1.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_b1.set_title("Endodermis LODO (squares) vs. Random (circles) AP", fontsize=8.0)
    ax_b1.grid(axis="y")
    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7.5, frameon=False, columnspacing=0.6, handletextpad=0.3)

    # Panel c (right): Dot plot (replaces truncated bar chart) for Endodermis LODO F1, Precision, Recall
    ax_b2 = fig.add_subplot(gs_bot[0, 1])
    panel_tag(ax_b2, "c", x=-0.20, y=1.12)
    all_models = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    x_m = np.arange(len(all_models))
    offs_c = (-0.16, 0.0, 0.16)
    for k_i, (col_key, lbl, col_hex, mk) in enumerate(
        (
            ("f1", "LODO F1", "#009e73", "s"),
            ("precision", "Precision", "#0072b2", "^"),
            ("recall", "Recall", "#d55e00", "o"),
        )
    ):
        vals = [float(np.mean([float(c_lookup[(st, mod, "LODO", "Endodermis")][col_key]) for st in STUDIES])) for mod in all_models]
        for xm_i, v in zip(x_m + offs_c[k_i], vals):
            ax_b2.plot([xm_i, xm_i], [0.74, v], color=col_hex, linewidth=0.9, alpha=0.45, zorder=2)
        ax_b2.scatter(x_m + offs_c[k_i], vals, marker=mk, s=36, color=col_hex, edgecolor="#111827", linewidth=0.5, label=lbl, zorder=4)
    ax_b2.set_xticks(x_m)
    ax_b2.set_xticklabels(["Cent.", "LogReg", "LGBM", "1-seed\nMLP", "MLP\nens."], fontsize=7.5)
    ax_b2.set_ylim(0.74, 0.96)
    ax_b2.set_ylabel("4-study equal mean", fontsize=7.8)
    ax_b2.set_xlabel("Model (Centroid leads F1: 0.90)", fontsize=7.6)
    ax_b2.set_title("Unseen-study Endodermis F1 / Prec. / Rec.", fontsize=8.0)
    ax_b2.grid(axis="y")
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=7.5, frameon=False, columnspacing=0.6, handletextpad=0.3)

    digests = save_deterministic_figure(fig, "fig3_confusion_pr")

    fig_s1 = plt.figure(figsize=(6.95, 5.45))
    gs_s1 = gridspec.GridSpec(2, 2, figure=fig_s1, hspace=0.46, wspace=0.34)
    s1_axes = [fig_s1.add_subplot(gs_s1[r, c]) for r in range(2) for c in range(2)]
    for idx_s1, letter_s1 in enumerate(("a", "b", "c", "d")):
        panel_tag(s1_axes[idx_s1], letter_s1, x=-0.28, y=1.15)
    _plot_confusion_grid(conf_g2, "lgbm", "LightGBM row-%", s1_axes)
    digests.update(save_deterministic_figure(fig_s1, "figS1_lgbm_confusion"))
    return digests


def make_fig4() -> dict[str, str]:
    """Fig 4: 15-bin reliability diagrams (n>=20 connected, n<20 open markers) & 4-model NLL/ECE/Brier."""
    bins_rows = read_csv("results/gate3/bins.csv", 720)
    cal_rows = read_csv("results/gate3/calibration.csv", 48)
    sum_rows = read_csv("results/gate3/summary.csv", 7034)

    fig = plt.figure(figsize=(7.05, 6.20))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.14, 1.0], hspace=0.70)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.22)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.32)

    cal_lookup = {(r["study"], r["model"], r["state"]): r for r in cal_rows}
    rel_axes = [fig.add_subplot(gs_top[0, i]) for i in range(4)]
    panel_tag(rel_axes[0], "a", x=-0.32, y=1.14)

    for idx, study in enumerate(STUDIES):
        ax = rel_axes[idx]
        ax.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=0.9, zorder=1)
        for state, marker in (("U", "o"), ("A", "^"), ("B", "s")):
            b_sub = filter_rows(bins_rows, 15, f"bins {study} {state}", study=study, model="mlp_20261222", state=state)
            large = [r for r in b_sub if int(r["n"]) >= 20]
            small = [r for r in b_sub if 0 < int(r["n"]) < 20]
            if large:
                ax.plot(
                    [float(r["confidence"]) for r in large],
                    [float(r["accuracy"]) for r in large],
                    marker=marker,
                    markersize=3.6,
                    linewidth=1.2,
                    color=STATE_COLORS[state],
                    label=STATE_LABELS[state],
                    zorder=3,
                )
            if small:
                ax.scatter(
                    [float(r["confidence"]) for r in small],
                    [float(r["accuracy"]) for r in small],
                    marker=marker,
                    s=16,
                    facecolor="white",
                    edgecolor=STATE_COLORS[state],
                    linewidth=0.9,
                    alpha=0.80,
                    zorder=2,
                )
        c_u = cal_lookup[(study, "mlp_20261222", "U")]
        c_a = cal_lookup[(study, "mlp_20261222", "A")]
        c_b = cal_lookup[(study, "mlp_20261222", "B")]
        ax.text(
            0.97,
            0.04,
            f"T: {float(c_a['T']):.1f}/{float(c_b['T']):.1f}\n"
            f"ECE: {float(c_u['ece']):.2f}/{float(c_b['ece']):.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.92},
        )
        ax.set_xlim(0.15, 1.03)
        ax.set_ylim(0.0, 1.05)
        ax.set_xticks([0.2, 0.6, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        if idx == 0:
            ax.set_ylabel("Observed accuracy", fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Mean MSP", fontsize=7.8)
        ax.set_title(f"{study}\n(open: n < 20)", fontsize=7.9)
        ax.grid(True)

    handles_top, labels_top = rel_axes[0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc="center", bbox_to_anchor=(0.5, 0.478), ncol=3, frameon=False, fontsize=7.6)

    models_prob = ("logreg", "lgbm", "mlp_20261222", "mlp_ens")
    metrics_cfg = [
        ("nll", "Negative log-likelihood (NLL)", (0.0, 3.25)),
        ("ece", "15-bin calibration error (ECE)", (0.0, 0.25)),
        ("brier", "Multiclass Brier score", (0.0, 0.50)),
    ]
    bot_axes = [fig.add_subplot(gs_bot[0, i]) for i in range(3)]
    panel_tag(bot_axes[0], "b", x=-0.26, y=1.14)

    for m_i, (met, met_title, ylims) in enumerate(metrics_cfg):
        ax = bot_axes[m_i]
        x_m = np.arange(len(models_prob))
        w = 0.25
        for s_i, state in enumerate(("U", "A", "B")):
            means = [float(find_one(sum_rows, f"{mod} {state} {met}", table="calibration", model=mod, state=state, metric=met)["mean"]) for mod in models_prob]
            pos = x_m + (s_i - 1) * w
            ax.bar(pos, means, width=w, color=STATE_COLORS[state], alpha=0.86, edgecolor="#111827", linewidth=0.4)
            for mod_idx, mod in enumerate(models_prob):
                pts = [float(cal_lookup[(st, mod, state)][met]) for st in STUDIES]
                ax.scatter(np.full(4, pos[mod_idx]), pts, s=10, color="#111827", alpha=0.75, zorder=4)
        ax.set_xticks(x_m)
        ax.set_xticklabels(["LogReg", "LGBM", "1-seed\nMLP", "MLP\nens."], fontsize=7.5)
        ax.set_ylim(*ylims)
        ax.set_title(met_title, fontsize=7.9)
        ax.grid(axis="y")

    return save_deterministic_figure(fig, "fig4_calibration_reliability")


def make_fig5() -> dict[str, str]:
    """Fig 5 (P4 PRIORITY): Clean legends outside data area, U plotted on panel b right, unclipped y-label on c."""
    sel_rows = read_csv("results/gate3/selective.csv", 208)
    cal_rows = read_csv("results/gate3/calibration.csv", 48)
    sw_rows = read_csv("results/gate3/switches.csv", 48)
    out_rows = read_csv("results/gate3/outside.csv", 48)

    fig = plt.figure(figsize=(7.15, 8.95))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.96, 1.04, 1.12], hspace=0.68)
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.22)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.38)
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.38)

    sel_map = {(r["study"], r["model"], r["state"], r["policy"]): r for r in sel_rows}
    cal_map = {(r["study"], r["model"], r["state"]): r for r in cal_rows}

    # Panel a: Per-study selective risk vs coverage
    rc_axes = [fig.add_subplot(gs_r1[0, i]) for i in range(4)]
    panel_tag(rc_axes[0], "a", x=-0.34, y=1.14)
    for idx, study in enumerate(STUDIES):
        ax = rc_axes[idx]
        ax.axvline(0.90, color="#111827", linestyle=":", linewidth=0.9, label="90% target")
        for state, ls, mk, slbl in (
            ("U", ":", "o", "Uncalibrated"),
            ("A", "--", "^", "In-domain"),
            ("B", "-", "s", "Held-out-study"),
        ):
            pts = []
            for pol in ("budget80", "fixed80", "locked", "budget90"):
                row = sel_map[(study, "mlp_20261222", state, pol)]
                pts.append((float(row["c"]), float(row["risk"])))
            full_risk = float(sel_map[(study, "mlp_20261222", state, "locked")]["random_risk"])
            pts.append((1.0, full_risk))
            pts.sort(key=lambda xy: xy[0])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=STATE_COLORS[state], linestyle=ls, linewidth=1.15, label=f"{slbl} curve" if idx == 0 else None)
            op = sel_map[(study, "mlp_20261222", state, "locked")]
            ax.scatter([float(op["c"])], [float(op["risk"])], color=STATE_COLORS[state], marker=mk, s=34, edgecolor="white", linewidth=0.6, zorder=5, label=f"{slbl} cutoff" if idx == 0 else None)
        aurc_b = float(cal_map[(study, "mlp_20261222", "B")]["aurc"])
        ax.text(0.05, 0.80, f"AURC\n{aurc_b:.3f}", transform=ax.transAxes, fontsize=7.5, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.90})
        ax.set_xlim(0.73, 1.03)
        ax.set_ylim(0.0, 0.30)
        ax.set_xticks([0.75, 0.90, 1.00])
        ax.set_yticks([0.0, 0.1, 0.2, 0.3])
        if idx == 0:
            ax.set_ylabel("Selective risk", fontsize=7.8)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Coverage (c)", fontsize=7.8)
        ax.set_title(f"{study}\n(1-seed MLP)", fontsize=8.0)
        ax.grid(True)

    handles_a, labels_a = rc_axes[0].get_legend_handles_labels()
    fig.legend(handles_a, labels_a, loc="center", bbox_to_anchor=(0.5, 0.654), ncol=4, frameon=False, fontsize=7.5, handlelength=1.1, columnspacing=0.8)

    # Panel b: Target coverage deviation & Endodermis coverage gap — plot U on BOTH panels, single shared legend below!
    ax_b1 = fig.add_subplot(gs_r2[0, 0])
    ax_b2 = fig.add_subplot(gs_r2[0, 1])
    panel_tag(ax_b1, "b", x=-0.24, y=1.11)

    y_rows = np.arange(5)[::-1]
    row_names = ["SRP171040", "SRP173393", "SRP182008", "SRP235541", "Equal Mean"]
    a_devs = [100.0 * float(sel_map[(s, "mlp_20261222", "A", "locked")]["deviation"]) for s in STUDIES]
    b_devs = [100.0 * float(sel_map[(s, "mlp_20261222", "B", "locked")]["deviation"]) for s in STUDIES]
    u_devs = [100.0 * float(sel_map[(s, "mlp_20261222", "U", "locked")]["deviation"]) for s in STUDIES]
    a_devs.append(float(np.mean(a_devs)))
    b_devs.append(float(np.mean(b_devs)))
    u_devs.append(float(np.mean(u_devs)))

    a_gaps = [100.0 * float(sel_map[(s, "mlp_20261222", "A", "locked")]["gap"]) for s in STUDIES]
    b_gaps = [100.0 * float(sel_map[(s, "mlp_20261222", "B", "locked")]["gap"]) for s in STUDIES]
    u_gaps = [100.0 * float(sel_map[(s, "mlp_20261222", "U", "locked")]["gap"]) for s in STUDIES]
    a_gaps.append(float(np.mean(a_gaps)))
    b_gaps.append(float(np.mean(b_gaps)))
    u_gaps.append(float(np.mean(u_gaps)))

    for y_i, av, bv in zip(y_rows, a_devs, b_devs):
        ax_b1.plot([av, bv], [y_i, y_i], color="#9ca3af", linewidth=1.6, zorder=2)
    ax_b1.scatter(a_devs, y_rows, color=STATE_COLORS["A"], marker="^", s=38, zorder=4, label="In-domain scaling")
    ax_b1.scatter(b_devs, y_rows, color=STATE_COLORS["B"], marker="s", s=36, zorder=4, label="Held-out-study scaling")
    ax_b1.scatter(u_devs, y_rows, color=STATE_COLORS["U"], marker="o", s=26, zorder=5, label="Uncalibrated (held-out cutoff)")
    ax_b1.axvline(0.0, color="#111827", linestyle=":", linewidth=0.8)
    ax_b1.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_b1.set_yticks(y_rows)
    ax_b1.set_yticklabels(row_names, fontsize=7.6)
    ax_b1.set_xlim(-0.5, 14.5)
    ax_b1.set_xlabel("|c − 0.90| (percentage points)", fontsize=7.8)
    ax_b1.set_title("Target coverage deviation (−5.3 pp)", fontsize=8.1)
    ax_b1.grid(axis="x")

    for y_i, av, bv in zip(y_rows, a_gaps, b_gaps):
        ax_b2.plot([av, bv], [y_i, y_i], color="#9ca3af", linewidth=1.6, zorder=2)
    ax_b2.scatter(a_gaps, y_rows, color=STATE_COLORS["A"], marker="^", s=38, zorder=4)
    ax_b2.scatter(b_gaps, y_rows, color=STATE_COLORS["B"], marker="s", s=36, zorder=4)
    ax_b2.scatter(u_gaps, y_rows, color=STATE_COLORS["U"], marker="o", s=26, zorder=5)
    ax_b2.axvline(0.0, color="#111827", linestyle=":", linewidth=0.8)
    ax_b2.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_b2.set_yticks(y_rows)
    ax_b2.set_yticklabels(row_names, fontsize=7.6)
    ax_b2.set_xlim(-13.5, 15.0)
    ax_b2.set_xlabel("Signed (C_endo − c) in percentage points", fontsize=7.8)
    ax_b2.set_title("Endodermis coverage gap (−0.26 pp)", fontsize=8.1)
    ax_b2.grid(axis="x")

    handles_b, labels_b = ax_b1.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="center", bbox_to_anchor=(0.5, 0.342), ncol=3, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.0)

    # Panel c: Endodermis recall & outside acceptance — legend moved OUTSIDE below plot, zero bar overlap, unclipped y-label
    ax_c = fig.add_subplot(gs_r3[0, 0])
    panel_tag(ax_c, "c", x=-0.22, y=1.10)
    out_mlp = filter_rows(out_rows, 12, "outside mlp_20261222", model="mlp_20261222")
    out_map = {(r["study"], r["state"]): float(r["c"]) for r in out_mlp}
    x_st = np.arange(len(STUDIES))
    w_c = 0.24
    c_endo_b = [float(sel_map[(s, "mlp_20261222", "B", "locked")]["C_endo"]) for s in STUDIES]
    r_endo_b = [float(sel_map[(s, "mlp_20261222", "B", "locked")]["R_endo"]) for s in STUDIES]
    lower_b = [float(sel_map[(s, "mlp_20261222", "B", "locked")]["lower"]) for s in STUDIES]
    out_b = [out_map[(s, "B")] for s in STUDIES]
    out_a = [out_map[(s, "A")] for s in STUDIES]

    ax_c.bar(x_st - w_c, c_endo_b, width=w_c, color="#009e73", label="Held-out C_endo")
    ax_c.bar(x_st, r_endo_b, width=w_c, color="#56b4e9", label="Held-out R_endo")
    ax_c.bar(x_st + w_c, out_b, width=w_c, color="#8250df", alpha=0.85, label="Held-out outside c")
    ax_c.scatter(x_st - w_c, lower_b, marker="_", s=95, color="#111827", linewidth=2.0, zorder=5, label="C_endo lower bound")
    ax_c.scatter(x_st + w_c, out_a, marker="^", s=26, color="#d55e00", zorder=5, label="In-domain outside c")
    ax_c.set_xticks(x_st)
    ax_c.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_ylabel("Proportion", fontsize=7.8, labelpad=4)
    ax_c.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_c.set_title("Endodermis recall & outside acceptance", fontsize=8.1)
    ax_c.grid(axis="y")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.7, handlelength=1.0)

    # Panel d: Threshold transfer vs equal-budget swaps — legend moved OUTSIDE below plot, zero bar overlap
    ax_d = fig.add_subplot(gs_r3[0, 1])
    panel_tag(ax_d, "d", x=-0.22, y=1.10)
    sw_locked = filter_rows(sw_rows, 4, "switches mlp_20261222 locked", model="mlp_20261222", policy="locked")
    sw_b90_all = filter_rows(sw_rows, 16, "switches budget90", policy="budget90")
    sw_lock_map = {r["study"]: r for r in sw_locked}
    sw_b90_map = {(r["study"], r["model"]): r for r in sw_b90_all}

    lock_hits = [int(sw_lock_map[s]["incoming_hits"]) for s in STUDIES]
    lock_other_ok = [int(sw_lock_map[s]["incoming_n"]) - int(sw_lock_map[s]["incoming_errors"]) - int(sw_lock_map[s]["incoming_hits"]) for s in STUDIES]
    lock_errs = [int(sw_lock_map[s]["incoming_errors"]) for s in STUDIES]
    b90_mlp = [int(sw_b90_map[(s, "mlp_20261222")]["incoming_n"]) for s in STUDIES]
    b90_lgb = [int(sw_b90_map[(s, "lgbm")]["incoming_n"]) for s in STUDIES]
    b90_lr = [int(sw_b90_map[(s, "logreg")]["incoming_n"]) for s in STUDIES]

    x_d = np.arange(len(STUDIES))
    w_d = 0.32
    ax_d.bar(x_d - w_d / 2, lock_hits, width=w_d, color="#009e73", label="Cutoff shift: +Endo hits")
    ax_d.bar(x_d - w_d / 2, lock_other_ok, bottom=lock_hits, width=w_d, color="#56b4e9", label="Cutoff shift: +other hits")
    ax_d.bar(x_d - w_d / 2, lock_errs, bottom=np.array(lock_hits) + np.array(lock_other_ok), width=w_d, color="#d55e00", alpha=0.85, label="Cutoff shift: +errors")
    ax_d.bar(x_d + w_d / 2, b90_mlp, width=w_d, color="#111827", label="90% swaps: 1-seed MLP")
    ax_d.scatter(x_d + w_d / 2 - 0.06, b90_lgb, marker="D", s=22, color="#d55e00", edgecolor="#111827", linewidth=0.4, zorder=5, label="90% swaps: LightGBM")
    ax_d.scatter(x_d + w_d / 2 + 0.06, b90_lr, marker="o", s=22, color="#009e73", edgecolor="#111827", linewidth=0.4, zorder=5, label="90% swaps: LogReg")
    for idx, val in enumerate(b90_mlp):
        ax_d.text(x_d[idx] + w_d + 0.03, val + 25, f"{val}", ha="left", va="center", fontsize=7.5, fontweight="bold")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([s.replace("SRP", "") for s in STUDIES], fontsize=7.6)
    ax_d.set_xlim(-0.55, 3.68)
    ax_d.set_ylim(0, 1600)
    ax_d.set_ylabel("Cells transferred / swapped", fontsize=7.8)
    ax_d.set_xlabel("Held-out study (SRP accession)", fontsize=7.8)
    ax_d.set_title("Threshold transfer vs. 90% equal-budget swaps", fontsize=8.1)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=1.0)

    return save_deterministic_figure(fig, "fig5_rq2_selective_transfer")


def make_fig6() -> dict[str, str]:
    """Fig 6: K=4 leave-tissue OOD rejection — bar-end labels on a, wide margin on b, outside legend on c, Non-cap/Root cap on d."""
    crit_rows = read_csv("results/v2/ood_criteria.csv", 8)
    dual_rows = read_csv("results/v2/ood_dual_matrix.csv", 72)
    grid_rows = read_csv("results/v2/ood_distance_grid_means.csv", 312)
    axis_rows = read_csv("results/v2/ood_scores_by_axis.csv", 936)
    sub_rows = read_csv("results/v2/ood_subgroups_4plus2.csv", 1080)

    crit_map = {(r["model"], r["budget"]): r for r in crit_rows}
    dual_map = {(r["model"], r["score"]): r for r in dual_rows}

    fig = plt.figure(figsize=(7.25, 8.35))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.06, 1.06], hspace=0.66, wspace=0.48)

    # Panel a: Pre-specified dual-gate evaluation — place value labels cleanly at BAR ENDS (not farthest scatter dot!)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.28, y=1.10)
    gate_specs = [
        ("mlp11", "5", "ResidualMLP\n5+5 (primary)", "#0072b2"),
        ("mlp11", "8", "ResidualMLP\n8+2 (primary)", "#004c7a"),
        ("mlp16", "5", "2-layer res.\n5+5 (arch. ctrl)", "#8250df"),
        ("mlp16", "8", "2-layer res.\n8+2 (arch. ctrl)", "#5f32b8"),
        ("logreg", "5", "LogReg 5+5\n(PCA50)", "#009e73"),
        ("lightgbm", "5", "LightGBM 5+5\n(PCA50)", "#d55e00"),
    ]
    y_g = np.arange(len(gate_specs))[::-1]
    means_g = [float(crit_map[(m, b)]["unknown_reduction_pp"]) for m, b, _, _ in gate_specs]
    cols_g = [c for _, _, _, c in gate_specs]
    ax_a.barh(y_g, means_g, height=0.56, color=cols_g, alpha=0.86, edgecolor="#111827", linewidth=0.45)
    for idx, (m, b, _, _) in enumerate(gate_specs):
        r = crit_map[(m, b)]
        st_pts = [float(r[s]) for s in STUDIES]
        # Offset study dots slightly below bar center so bar-end label above/beside bar tip is unambiguous
        ax_a.scatter(st_pts, np.full(4, y_g[idx] - 0.16), s=14, color="#111827", facecolor="white", linewidth=0.8, zorder=4)
        val = float(r["unknown_reduction_pp"])
        if val >= 0:
            ax_a.text(val + 0.35, y_g[idx] + 0.10, f"{val:+.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#111827")
        else:
            ax_a.text(val - 0.35, y_g[idx] + 0.10, f"{val:+.2f}", va="center", ha="right", fontsize=7.5, fontweight="bold", color="#111827")
    ax_a.axvline(10.0, color="#b91c1c", linestyle="--", linewidth=1.1, label="+10.0 pp criterion")
    ax_a.axvline(0.0, color="#6b7280", linestyle=":", linewidth=0.8)
    ax_a.set_yticks(y_g)
    ax_a.set_yticklabels([lbl for _, _, lbl, _ in gate_specs], fontsize=7.5)
    ax_a.set_xlim(-10.2, 12.2)
    ax_a.set_xlabel("Matched-90% gain vs. held-out MSP (pp)", fontsize=7.7)
    ax_a.set_title("Pre-specified dual gates (< +10 pp criterion)", fontsize=8.0)
    ax_a.grid(axis="x")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=7.5, frameon=False)

    # Panel b: Dual-convention rejection — generous right padding so "(c=89.7%)" never touches right border
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.26, y=1.10)
    scorer_specs = [
        ("mlp11", "msp_b", "ResidualMLP MSP"),
        ("mlp11", "mlp_l2_gate8", "ResidualMLP L2 8+2"),
        ("mlp11", "mahal_mlp", "ResidualMLP Mahal.*"),
        ("logreg", "msp_b", "LogReg MSP"),
        ("lightgbm", "msp_b", "LightGBM MSP"),
        ("lightgbm", "max_logit", "LightGBM max-logit"),
    ]
    y_sc = np.arange(len(scorer_specs))[::-1]
    h_b = 0.34
    m_rej = [100.0 * float(dual_map[(m, s)]["root_matched"]) for m, s, _ in scorer_specs]
    d_rej = [100.0 * float(dual_map[(m, s)]["root_deployed"]) for m, s, _ in scorer_specs]
    d_cov = [100.0 * float(dual_map[(m, s)]["deployed_coverage"]) for m, s, _ in scorer_specs]
    ax_b.barh(y_sc + h_b / 2, m_rej, height=h_b, color="#0072b2", edgecolor="#111827", linewidth=0.4, label="Matched (90%)")
    ax_b.barh(y_sc - h_b / 2, d_rej, height=h_b, color="#e69f00", edgecolor="#111827", linewidth=0.4, label="Deployed")
    for idx, (mv, dv, cv) in enumerate(zip(m_rej, d_rej, d_cov)):
        ax_b.text(max(mv, dv) + 1.5, y_sc[idx], f"{mv:.1f}/{dv:.1f}% (c={cv:.1f}%)", va="center", ha="left", fontsize=7.5)
    ax_b.set_yticks(y_sc)
    ax_b.set_yticklabels([lbl for _, _, lbl in scorer_specs], fontsize=7.5)
    ax_b.set_xlim(0, 126)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Unseen-root-tissue rejection rate (%)", fontsize=7.7)
    ax_b.set_title("Matched 90% vs. locked deployment (*sec.)", fontsize=8.0)
    ax_b.grid(axis="x")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.46, -0.22), ncol=2, fontsize=7.5, frameon=False)

    # Panel c: 2x2 Embedding x Normalization grid — legend OUTSIDE below so y-tick 50 is never covered, proper × symbol
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.20, y=1.10)
    grid_sub = [r for r in grid_rows if r["model"] == "mlp11" and r["axis"] == "study_mean" and r["value"] == "all"]
    g_map = {(r["view"], r["budget"]): r for r in grid_sub}
    views = [("mlp_l2", "MLP 128D\nL2"), ("mlp_raw", "MLP 128D\nRaw"), ("pca_l2", "PCA50\nL2"), ("pca_raw", "PCA50\nRaw")]
    x_v = np.arange(len(views))
    w_v = 0.20
    bars_cfg = [
        ("8", "matched_unknown_reject", "8+2 Matched", "#0072b2"),
        ("8", "deployed_unknown_reject", "8+2 Deployed", "#56b4e9"),
        ("0", "matched_unknown_reject", "kNN-only Match", "#009e73"),
        ("0", "deployed_unknown_reject", "kNN-only Deploy", "#e69f00"),
    ]
    for b_i, (bud, col_k, lbl, col_h) in enumerate(bars_cfg):
        vals = [100.0 * float(g_map[(vk, bud)][col_k]) for vk, _ in views]
        ax_c.bar(x_v + (b_i - 1.5) * w_v, vals, width=w_v, color=col_h, alpha=0.88, edgecolor="#111827", linewidth=0.4, label=lbl)
    ax_c.axhline(30.66, color="#111827", linestyle="--", linewidth=0.9, label="Held-out MSP (30.7%)")
    ax_c.set_xticks(x_v)
    ax_c.set_xticklabels([vl for _, vl in views], fontsize=7.5)
    ax_c.set_ylim(0, 46)
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.set_ylabel("Unseen-root rejection (%)", fontsize=7.8)
    ax_c.set_title("2×2 embedding × normalization (ResidualMLP)", fontsize=8.0)
    ax_c.grid(axis="y")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=1.0)

    # Panel d: Per-tissue & subgroup rejection — Non-cap (4) and Root cap (2)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.20, y=1.10)
    held_map = {(r["model"], r["score"], r["value"]): r for r in axis_rows if r["axis"] == "held"}
    sub_map = {(r["model"], r["score"], r["subset"]): r for r in sub_rows if r["study"] == "mean"}
    cats = [*CLASSES, "Non-cap (4)", "Root cap (2)"]
    cat_short = ["Col", "Cor", "End", "Epi", "LRC", "Ste", "Non-cap (4)", "Root cap (2)"]
    x_t = np.arange(len(cats))
    w_t = 0.27
    for s_i, (mod, sc, lbl, col_h) in enumerate(
        (
            ("mlp11", "msp_b", "ResidualMLP MSP", "#0072b2"),
            ("mlp11", "mlp_l2_gate8", "ResidualMLP L2 8+2", "#8250df"),
            ("lightgbm", "max_logit", "LightGBM max-logit", "#d55e00"),
        )
    ):
        vals = [100.0 * float(held_map[(mod, sc, c)]["matched_unknown_reject"]) for c in CLASSES]
        vals.append(100.0 * float(sub_map[(mod, sc, "separate_four")]["matched_unknown_reject"]))
        vals.append(100.0 * float(sub_map[(mod, sc, "near_pair")]["matched_unknown_reject"]))
        ax_d.bar(x_t + (s_i - 1) * w_t, vals, width=w_t, color=col_h, alpha=0.88, edgecolor="#111827", linewidth=0.35, label=lbl)
    ax_d.axvline(5.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_d.set_xticks(x_t)
    ax_d.set_xticklabels(cat_short, fontsize=7.5, rotation=32, ha="right")
    ax_d.set_ylim(0, 95)
    ax_d.set_ylabel("Matched-90% rejection (%)", fontsize=7.8)
    ax_d.set_title("Per-tissue & subgroup rejection (K = 4)", fontsize=8.0)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=1.0)

    return save_deterministic_figure(fig, "fig6_ood_rejection_benchmark")


def make_fig7() -> dict[str, str]:
    """Fig 7: Permutations, separated guard/mesophyll leaf depth shift, unlinked thinning/UMI c, split-axis label audit d."""
    dual_rows = read_csv("results/v2/ood_dual_matrix.csv", 72)
    leaf_rows = read_csv("results/v2/leaf_library_confounding.csv")
    thin_rows = read_csv("results/v2/umi_thinning_summary.csv", 192)
    p442_rows = read_csv("results/v2/umi_thinning_pooled442.csv", 32)
    agr_rows = read_csv("results/v2/label_source_agreement.csv", 111)
    sens_rows = read_csv("results/v2/label_ood_sensitivity.csv", 30)

    dual_map = {(r["model"], r["score"]): r for r in dual_rows}

    fig = plt.figure(figsize=(7.35, 8.65))
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.08, 1.12], hspace=0.58, wspace=0.40)

    # Panel a: Permutations & GSE167135 cross-organ leaf test
    ax_a = fig.add_subplot(outer[0, 0])
    panel_tag(ax_a, "a", x=-0.20, y=1.09)
    conds = [
        ("root", "Root\nOOD"),
        ("joint", "Bi-marg.\nPerm"),
        ("column", "Gene\nPerm"),
        ("cell", "Cell\nPerm"),
        ("Mesophyll", "Leaf\nMeso"),
        ("Leaf guard cell", "Leaf\nGuard"),
    ]
    x_c = np.arange(len(conds))
    w_c = 0.21
    series_a = [
        ("mlp11", "msp_b", "ResidualMLP MSP", "#0072b2"),
        ("lightgbm", "msp_b", "LightGBM MSP", "#e69f00"),
        ("lightgbm", "max_logit", "LightGBM max-logit", "#d55e00"),
        ("mlp11", "detected", "Detected AGIs", "#6e7781"),
    ]
    for s_i, (mod, sc, lbl, col_h) in enumerate(series_a):
        r = dual_map[(mod, sc)]
        dep_vals = [100.0 * float(r[f"{ck}_deployed"]) for ck, _ in conds]
        mat_vals = [100.0 * float(r[f"{ck}_matched"]) for ck, _ in conds]
        pos = x_c + (s_i - 1.5) * w_c
        ax_a.bar(pos, dep_vals, width=w_c, color=col_h, alpha=0.88, edgecolor="#111827", linewidth=0.35, label=lbl)
        ax_a.scatter(pos, mat_vals, marker="o", s=11, facecolor="white", edgecolor="#111827", linewidth=0.7, zorder=4)
    ax_a.axvline(3.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_a.set_xticks(x_c)
    ax_a.set_xticklabels([cl for _, cl in conds], fontsize=7.5)
    ax_a.set_ylim(0, 108)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Rejection % (bar=deploy, dot=90%)", fontsize=7.6)
    ax_a.set_title("Permutations & GSE167135 leaf controls", fontsize=8.0)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=0.9)

    # Panel b: Split cleanly into Guard Cells (top) and Mesophyll (bottom) with accurate library UMI medians!
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.58)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])
    panel_tag(ax_b1, "b", x=-0.20, y=1.22)
    leaf_map = {(r["model"], r["score"], r["control"], r["library"]): r for r in leaf_rows}

    libs_guard = [("SRX10136411", "ATML1p\n(5.4k)"), ("SRX10136412", "TMMp-1\n(510)"), ("SRX10136413", "TMMp-2\n(474)"), ("SRX10136414", "TMMp-3\n(473)")]
    libs_meso = [("SRX10136411", "ATML1p\n(2.6k)"), ("SRX10136412", "TMMp-1\n(475)"), ("SRX10136413", "TMMp-2\n(446)"), ("SRX10136414", "TMMp-3\n(406)")]
    x_l = np.arange(4)
    w_l = 0.25
    b_series = [
        ("mlp11", "detected", "Detected AGIs", "#6e7781"),
        ("mlp11", "msp_b", "ResidualMLP MSP", "#0072b2"),
        ("lightgbm", "max_logit", "LGBM max-logit", "#d55e00"),
    ]
    for ax_sub, ctrl, lib_list, sub_title in (
        (ax_b1, "Leaf guard cell", libs_guard, "GSE167135 guard cells (med. UMI)"),
        (ax_b2, "Mesophyll", libs_meso, "GSE167135 mesophyll (med. UMI)"),
    ):
        for s_i, (mod, sc, lbl, col_h) in enumerate(b_series):
            vals = [100.0 * float(leaf_map[(mod, sc, ctrl, lk)]["deployed_unknown_reject"]) for lk, _ in lib_list]
            ax_sub.bar(x_l + (s_i - 1) * w_l, vals, width=w_l, color=col_h, alpha=0.88, edgecolor="#111827", linewidth=0.35, label=lbl if ctrl == "Mesophyll" else None)
        ax_sub.set_xticks(x_l)
        ax_sub.set_xticklabels([ll for _, ll in lib_list], fontsize=7.5)
        ax_sub.set_ylim(0, 108)
        ax_sub.set_yticks([0, 50, 100])
        ax_sub.set_ylabel("Deploy %", fontsize=7.6)
        ax_sub.set_title(sub_title, fontsize=7.8)
        ax_sub.grid(axis="y")
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.42), ncol=3, fontsize=7.5, frameon=False, columnspacing=0.5, handlelength=0.9)

    # Panel c: Known-root UMI thinning — DO NOT connect relative % (100%-10%) to absolute UMI (2,628 / 450 / 442)!
    ax_c = fig.add_subplot(outer[1, 0])
    panel_tag(ax_c, "c", x=-0.20, y=1.09)
    thin_map = {(r["model"], r["score"], r["scope"], r["level"]): r for r in thin_rows}
    p442_map = {(r["model"], r["score"], r["scope"]): r for r in p442_rows}
    rel_levels = [("p100", "100%"), ("p050", "50%"), ("p025", "25%"), ("p010", "10%")]
    abs_levels = [("ATML1p", "2,628\nUMI"), ("TMMp", "450\nUMI"), ("p442", "442\nUMI")]

    x_rel = np.arange(len(rel_levels))
    x_abs = np.arange(len(abs_levels)) + len(rel_levels) + 0.35

    def get_vals(mod: str, sc: str, scope: str, lvls: list[tuple[str, str]]) -> list[float]:
        out = []
        for lk, _ in lvls:
            if lk == "p442":
                out.append(100.0 * float(p442_map[(mod, sc, scope)]["rejection"]))
            else:
                out.append(100.0 * float(thin_map[(mod, sc, scope, lk)]["rejection"]))
        return out

    cfg_c = [
        ("lightgbm", "max_logit", "all", "s", "#d55e00", "-", "LGBM max-logit (all)"),
        ("lightgbm", "max_logit", "retained", "o", "#d55e00", "--", "LGBM max-logit (QC ≥ 200)"),
        ("mlp11", "msp_b", "all", "^", "#0072b2", "-", "ResidualMLP MSP (all)"),
        ("mlp11", "msp_b", "retained", "v", "#0072b2", "--", "ResidualMLP MSP (QC ≥ 200)"),
    ]
    for mod, sc, scope, mk, col_h, ls, lbl in cfg_c:
        # Connected lines ONLY across relative thinning levels
        ax_c.plot(x_rel, get_vals(mod, sc, scope, rel_levels), marker=mk, markersize=4.8, color=col_h, linestyle=ls, label=lbl)
        # Disconnected points for absolute target-depth levels
        ax_c.scatter(x_abs, get_vals(mod, sc, scope, abs_levels), marker=mk, s=28, color=col_h, edgecolor="#111827", linewidth=0.45, zorder=5)

    tmmp_leaf_rej = 100.0 * float(thin_map[("lightgbm", "max_logit", "all", "TMMp")]["leaf_rejection"])
    ax_c.scatter([x_abs[1]], [tmmp_leaf_rej], marker="*", s=95, color="#991b1b", zorder=6, label=f"TMMp leaf meso. (n=155, {tmmp_leaf_rej:.1f}%)")
    ax_c.axvline(3.675, color="#6b7280", linestyle="--", linewidth=0.9)
    ax_c.set_xticks(list(x_rel) + list(x_abs))
    ax_c.set_xticklabels([ll for _, ll in rel_levels] + [ll for _, ll in abs_levels], fontsize=7.5)
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Deployed rejection (%)", fontsize=7.7)
    ax_c.set_xlabel("Relative thinning (%)   |   Target leaf UMI", fontsize=7.6)
    ax_c.set_title("Known-root UMI thinning vs. leaf shift", fontsize=8.0)
    ax_c.grid(True)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=1.2)

    # Panel d: SPLIT into TWO SEPARATE AXES — top: Concordance (%), bottom: FACS-retrained OOD gain (pp) with proper κ & both MAD > 5!
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], height_ratios=[1.15, 1.0], hspace=0.62)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])
    panel_tag(ax_d1, "d", x=-0.26, y=1.22)

    agr_all = {(r["right"], r["scope"]): r for r in agr_rows if r["study"] == "all" and r["left"] == "scPlantDB"}
    sens_map = {(r["weights"], r["source"], r["model"], r["score"]): r for r in sens_rows}

    conc_items = [
        ("CellBlaster\n(48.5k)", 100.0 * float(agr_all[("CellBlaster", "six")]["agreement"]), float(agr_all[("CellBlaster", "six")]["kappa"]), "#6e7781"),
        ("Shahan 2022\n(11.0k)", 100.0 * float(agr_all[("Shahan", "six")]["agreement"]), float(agr_all[("Shahan", "six")]["kappa"]), "#0072b2"),
        ("FACS ref.\n(52.4k)", 100.0 * float(agr_all[("bulk", "six")]["agreement"]), float(agr_all[("bulk", "six")]["kappa"]), "#009e73"),
    ]
    y_d1 = np.arange(len(conc_items))[::-1]
    ax_d1.barh(y_d1, [x[1] for x in conc_items], height=0.58, color=[x[3] for x in conc_items], alpha=0.86, edgecolor="#111827", linewidth=0.4)
    for yi, (_, ag, kp, _) in zip(y_d1, conc_items):
        ax_d1.text(ag + 2.0, yi, f"{ag:.1f}% (κ={kp:.3f})", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax_d1.set_yticks(y_d1)
    ax_d1.set_yticklabels([x[0] for x in conc_items], fontsize=7.5)
    ax_d1.set_xlim(0, 205)
    ax_d1.set_xticks([0, 50, 100])
    ax_d1.set_xlabel("Label concordance with scPlantDB (%)", fontsize=7.6)
    ax_d1.set_title("Multi-source label independence", fontsize=7.9)
    ax_d1.grid(axis="x")

    r_mlp5 = sens_map[("retrained", "bulk", "mlp11", "mlp_l2_gate5")]
    r_mlp8 = sens_map[("retrained", "bulk", "mlp11", "mlp_l2_gate8")]
    r_lgbm = sens_map[("retrained", "bulk", "lightgbm", "max_logit")]
    gain_items = [
        ("MLP 5+5", float(r_mlp5["matched_unknown_reject_delta_pp"]), float(r_mlp5["deploy_mad_pp"]), "#56b4e9", False),
        ("MLP 8+2", float(r_mlp8["matched_unknown_reject_delta_pp"]), float(r_mlp8["deploy_mad_pp"]), "#0072b2", True),
        ("LGBM\nmax-logit", float(r_lgbm["matched_unknown_reject_delta_pp"]), float(r_lgbm["deploy_mad_pp"]), "#d55e00", True),
    ]
    y_d2 = np.arange(len(gain_items))[::-1]
    ax_d2.barh(y_d2, [x[1] for x in gain_items], height=0.58, color=[x[3] for x in gain_items], alpha=0.86, edgecolor="#111827", linewidth=0.4)
    ax_d2.axvline(10.0, color="#b91c1c", linestyle="--", linewidth=0.9)
    for yi, (_, gn, md, _, over5) in zip(y_d2, gain_items):
        mad_str = f"MAD {md:.2f} > 5" if over5 else f"MAD {md:.2f}"
        ax_d2.text(gn + 0.6, yi, f"+{gn:.2f} pp ({mad_str})", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#991b1b" if over5 else "#111827")
    ax_d2.set_yticks(y_d2)
    ax_d2.set_yticklabels([x[0] for x in gain_items], fontsize=7.5)
    ax_d2.set_xlim(0, 44)
    ax_d2.set_xticks([0, 10, 20, 30])
    ax_d2.set_xlabel("Matched-90% OOD gain (pp)", fontsize=7.6)
    ax_d2.set_title("200-model FACS retraining sensitivity", fontsize=7.9)
    ax_d2.grid(axis="x")

    return save_deterministic_figure(fig, "fig7_controls_depth_labels")


def make_fig8() -> dict[str, str]:
    """Fig 8: Clean IG convergence (no meaningless bar to 1e0, proper Unicode), separated titles, padded 0 (33/33), clean ablations."""
    zero_rows = read_csv("results/v2/ig_zero_residuals.csv", 60)
    path_rows = read_csv("results/v2/ig_real_path_residuals.csv", 20)
    stab_rows = read_csv("results/v2/ig_ranking_stability.csv", 56)
    enr_rows = read_csv("results/v2/enrichment_table_s4_reconciled.csv", 12)
    hvg33_rows = read_csv("results/v2/ablation_hvg_hits_33splits.csv", 33)
    bcd_rows = read_csv("results/v2/ablation_single_bcd.csv", 63)
    a1_rows = read_csv("results/v2/ablation_a1_hvg_matched.csv", 42)
    seed_rows = read_csv("results/v2/ablation_mlp_3seed.csv", 21)

    fig = plt.figure(figsize=(7.25, 8.20))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.04, 1.06], hspace=0.66, wspace=0.46)

    # Panel a: IG relative completeness residual P95 & median (NO shaded bar to 1e0! Clean stem connecting median to P95!)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.26, y=1.10)
    z_map = {(r["model"], r["method"]): r for r in zero_rows if r["study"] == "pooled"}
    p_path = find_one(path_rows, "mlp11 pooled path", model="mlp11", study="pooled", level="path")
    ig_methods = [
        ("64-pt uniform\n(zero, f32)", float(z_map[("mlp11", "uniform64_f32")]["protocol_median"]), float(z_map[("mlp11", "uniform64_f32")]["protocol_p95"])),
        ("t⁴ GL-256\n(native f32)", float(z_map[("mlp11", "power4_gl256_native_endpoints")]["protocol_median"]), float(z_map[("mlp11", "power4_gl256_native_endpoints")]["protocol_p95"])),
        ("t⁴ GL-128\n(zero, f64)", float(z_map[("mlp11", "power4_gl128")]["protocol_median"]), float(z_map[("mlp11", "power4_gl128")]["protocol_p95"])),
        ("t⁴ GL-256\n(zero, f64)", float(z_map[("mlp11", "power4_gl256")]["protocol_median"]), float(z_map[("mlp11", "power4_gl256")]["protocol_p95"])),
        ("t⁴ GL-256\n(243,950 real)", float(p_path["protocol_median"]), float(p_path["protocol_p95"])),
    ]
    y_ig = np.arange(len(ig_methods))[::-1]
    p95_log = [np.log10(m[2]) for m in ig_methods]
    med_log = [np.log10(m[1]) for m in ig_methods]
    for yi, ml, pl in zip(y_ig, med_log, p95_log):
        ax_a.plot([ml, pl], [yi, yi], color="#4b5563", linewidth=1.6, zorder=3)
    ax_a.scatter(p95_log, y_ig, marker="D", s=32, color="#b91c1c", edgecolor="#111827", linewidth=0.4, zorder=5, label="Protocol P95")
    ax_a.scatter(med_log, y_ig, marker="o", s=30, color="#0072b2", edgecolor="#111827", linewidth=0.4, zorder=5, label="Protocol median")
    ax_a.axvline(np.log10(0.05), color="#111827", linestyle="--", linewidth=1.0, label="5% heuristic")
    ax_a.set_yticks(y_ig)
    ax_a.set_yticklabels([m[0] for m in ig_methods], fontsize=7.5)
    ax_a.set_xlim(-17.4, 1.2)
    ax_a.set_xticks([-15, -10, -5, 0])
    ax_a.set_xticklabels(["10⁻¹⁵", "10⁻¹⁰", "10⁻⁵", "10⁰"], fontsize=7.5)
    ax_a.set_xlabel("Relative completeness residual (log scale)", fontsize=7.7)
    ax_a.set_title("ResidualMLP IG quadrature convergence", fontsize=8.0)
    ax_a.grid(True, axis="both", alpha=0.35)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6)

    # Panel b: Zero vs 50-real-reference ranking stability & early-variation note (baseline effect, not quadrature!)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.20, y=1.10)
    st_map = {(r["model"], r["ranking"]): r for r in stab_rows if r["scope"] == "equal_union"}
    rk_types = [
        ("absolute", "Abs.\n|IG|"),
        ("positive", "Signed\nmean"),
        ("positive_part", "Pos.\npart"),
        ("mean_path_magnitude", "Path\nmag."),
    ]
    x_rk = np.arange(len(rk_types))
    w_rk = 0.25
    rho_vals = [float(st_map[("mlp11", rk)]["spearman"]) for rk, _ in rk_types]
    top_frac = [int(st_map[("mlp11", rk)]["overlap"]) / 50.0 for rk, _ in rk_types]
    jac_vals = [float(st_map[("mlp11", rk)]["jaccard"]) for rk, _ in rk_types]
    ax_b.bar(x_rk - w_rk, rho_vals, width=w_rk, color="#0072b2", alpha=0.88, edgecolor="#111827", linewidth=0.4, label="Spearman ρ (2,494 HVGs)")
    ax_b.bar(x_rk, top_frac, width=w_rk, color="#009e73", alpha=0.88, edgecolor="#111827", linewidth=0.4, label="Top-50 overlap / 50")
    ax_b.bar(x_rk + w_rk, jac_vals, width=w_rk, color="#e69f00", alpha=0.88, edgecolor="#111827", linewidth=0.4, label="Top-50 Jaccard")

    sig_old = sum(int(r["v121_sig"]) for r in enr_rows)
    sig_new = sum(int(r["v2_zero256_sig"]) for r in enr_rows)
    ax_b.text(
        0.025,
        0.96,
        f"Enrichment q ≤ 0.05: {sig_old}/12 → {sig_new}/12\n"
        f"α ≤ 0.01 var: 71.5% (zero) → 0.39% (real)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.94},
    )
    ax_b.set_xticks(x_rk)
    ax_b.set_xticklabels([lbl for _, lbl in rk_types], fontsize=7.5)
    ax_b.set_ylim(0.0, 1.36)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_ylabel("Zero vs. 50-real-ref concordance", fontsize=7.7)
    ax_b.set_title("Baseline stability (487,900 paths)", fontsize=8.0)
    ax_b.grid(axis="y")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6)

    # Panel c: HVG hit decomposition across 33 splits — padded left margin so "0 (33/33)" never touches y-axis, proper ∪ symbol
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.20, y=1.10)
    b_hits = [int(r["organelle_B"]) for r in hvg33_rows]
    c_hits = [int(r["ribosome_C"]) for r in hvg33_rows]
    d_hits = [int(r["protoplasting_D"]) for r in hvg33_rows]
    u_hits = [int(r["union_BCD"]) for r in hvg33_rows]
    require(max(b_hits) == 0 and min(d_hits) == 460 and max(d_hits) == 597, "Unexpected B/D HVG hit counts")

    cats_c = ["Organelle\n(120)", "Ribosome\n(246)", "Protoplast.\n(3,533)", "Union\n(3,873)"]
    means_c = [float(np.mean(b_hits)), float(np.mean(c_hits)), float(np.mean(d_hits)), float(np.mean(u_hits))]
    mins_c = [min(b_hits), min(c_hits), min(d_hits), min(u_hits)]
    maxs_c = [max(b_hits), max(c_hits), max(d_hits), max(u_hits)]
    x_hc = np.arange(4)
    ax_c.bar(x_hc, means_c, width=0.48, color=["#6e7781", "#0072b2", "#d55e00", "#8250df"], alpha=0.88, edgecolor="#111827", linewidth=0.45)
    for idx, (mn, mx) in enumerate(zip(mins_c, maxs_c)):
        ax_c.plot([idx, idx], [mn, mx], color="#111827", linewidth=1.6, zorder=4)
        lbl_txt = "0\n(33/33)" if idx == 0 else f"{mn}–{mx}"
        ax_c.text(idx, mx + 18, lbl_txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_c.set_xticks(x_hc)
    ax_c.set_xticklabels(cats_c, fontsize=7.5)
    ax_c.set_xlim(-0.68, 3.68)
    ax_c.set_ylim(0, 700)
    ax_c.set_ylabel("Training HVGs replaced (of 2,000)", fontsize=7.8)
    ax_c.set_title("HVG hits across 33 splits (protoplasting drives union)", fontsize=7.9)
    ax_c.grid(axis="y")

    # Panel d: Single-category deletions & HVG-matched random controls (explicit 2-layer MLP label per P0.9!)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.20, y=1.10)
    a1_hvg = {r["model"]: r for r in a1_rows if r["family"] == "expression_hvg" and r["metric"] == "macro_f1"}
    bcd_f1 = {(r["model"], r["panel"]): r for r in bcd_rows if r["metric"] == "macro_f1"}
    mlp_3s = find_one(seed_rows, "mlp 3-seed delta_pp", metric="macro_f1", field="delta_pp")

    mods_d = [("logreg", "LogReg"), ("mlp", "2-layer\nMLP"), ("lightgbm", "LightGBM")]
    x_md = np.arange(len(mods_d))
    w_md = 0.24
    for p_i, (pan, lbl, col_h) in enumerate((("B", "Del. Organellar", "#6e7781"), ("C", "Del. Ribosomal", "#0072b2"), ("D", "Del. Protoplast.", "#d55e00"))):
        vals = [float(bcd_f1[(mk, pan)]["delta_pp"]) for mk, _ in mods_d]
        ax_d.bar(x_md + (p_i - 1) * w_md, vals, width=w_md, color=col_h, alpha=0.88, edgecolor="#111827", linewidth=0.4, label=lbl)

    for m_i, (mk, _) in enumerate(mods_d):
        r_a1 = a1_hvg[mk]
        full_v = float(r_a1["full"])
        r_mean_pp = float(r_a1["random_delta_pp"])
        r_min_pp = 100.0 * (float(r_a1["random_min"]) - full_v)
        r_max_pp = 100.0 * (float(r_a1["random_max"]) - full_v)
        xpos = x_md[m_i] + w_md
        ax_d.plot([xpos, xpos], [r_min_pp, r_max_pp], color="#111827", linewidth=1.6, zorder=5)
        ax_d.scatter([xpos], [r_mean_pp], marker="o", s=26, facecolor="white", edgecolor="#111827", linewidth=1.1, zorder=6, label="HVG-matched rand. (10×)" if m_i == 0 else None)

    ax_d.scatter([1 + w_md], [float(mlp_3s["study_mean"])], marker="*", s=70, color="#009e73", edgecolor="#111827", linewidth=0.5, zorder=7, label="3-seed MLP (−0.26 pp)")
    ax_d.axhline(0.0, color="#111827", linestyle=":", linewidth=0.9)
    ax_d.set_xticks(x_md)
    ax_d.set_xticklabels([ml for _, ml in mods_d], fontsize=7.6)
    ax_d.set_ylim(-2.95, 1.35)
    ax_d.set_ylabel("LODO Macro-F1 change vs. full (pp)", fontsize=7.7)
    ax_d.set_title("Single-panel deletions & HVG-matched controls", fontsize=7.9)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.5, handlelength=0.9)

    return save_deterministic_figure(fig, "fig8_ig_ablation_corrections")


def make_fig9() -> dict[str, str]:
    """Fig 9 (NEW): K=9 study-expansion results — per-study gains, 2-order decomposition, 4 gates + Amend. 1, 9-study closed F1."""
    dec = read_json("results/k9/decision.json")
    a1 = read_json("preregistration/amendment1/amendment1_check.json")
    rot_rows = read_csv("results/k9/rotations.csv")
    closed_rows = read_csv("results/k9/closed.csv")

    # Gather matched-90% rejection per (study, held) for S_new
    rot_map: dict[tuple[str, str, str], float] = {}
    held_by_study: dict[str, list[str]] = {s: [] for s in S_NEW}
    for r in rot_rows:
        if r["study"] in S_NEW and r["mode"] == "matched":
            rot_map[(r["method"], r["study"], r["held"])] = 100.0 * float(r["unknown_reject"])
            if r["method"] == "lightgbm:max_logit":
                held_by_study[r["study"]].append(r["held"])

    def eq_study_diff(m1: str, m2: str) -> tuple[float, dict[str, float]]:
        ps = {}
        for s in S_NEW:
            hs = sorted(held_by_study[s])
            ps[s] = float(np.mean([rot_map[(m1, s, h)] - rot_map[(m2, s, h)] for h in hs]))
        return float(np.mean(list(ps.values()))), ps

    tot_gain, ps_tot = eq_study_diff("lightgbm:max_logit", "mlp11:msp_b")
    o1_mod, _ = eq_study_diff("lightgbm:msp_b", "mlp11:msp_b")
    o1_sco, _ = eq_study_diff("lightgbm:max_logit", "lightgbm:msp_b")
    o2_sco, _ = eq_study_diff("mlp11:max_logit", "mlp11:msp_b")
    o2_mod, _ = eq_study_diff("lightgbm:max_logit", "mlp11:max_logit")
    require(abs(tot_gain - float(dec["rejection_improvement_pp"])) < 1e-6, "Fig 9 total gain mismatch")
    require(abs(o1_sco - float(a1["difference_pp"])) < 1e-6, "Fig 9 Amendment 1 mismatch")

    fig = plt.figure(figsize=(7.30, 8.35))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.08], hspace=0.60, wspace=0.44)

    # Panel a: Per-study paired matched-90% rejection gains on S_new (5/5 positive) + per-rotation dots
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.24, y=1.09)
    y_s = np.arange(len(S_NEW) + 1)[::-1]
    labels_a = [f"{STUDY_SHORT[s]}\n({len(held_by_study[s])} rot.)" for s in S_NEW] + ["5-Study\nMean"]
    vals_a = [ps_tot[s] for s in S_NEW] + [tot_gain]
    cols_a = ["#0072b2"] * len(S_NEW) + ["#d55e00"]
    ax_a.barh(y_s, vals_a, height=0.56, color=cols_a, alpha=0.86, edgecolor="#111827", linewidth=0.45)
    for idx, s in enumerate(S_NEW):
        pts = [rot_map[("lightgbm:max_logit", s, h)] - rot_map[("mlp11:msp_b", s, h)] for h in sorted(held_by_study[s])]
        ax_a.scatter(pts, np.full(len(pts), y_s[idx] - 0.16), s=14, color="#111827", facecolor="white", linewidth=0.75, zorder=4)
        ax_a.text(vals_a[idx] + 0.6, y_s[idx] + 0.13, f"+{vals_a[idx]:.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax_a.text(tot_gain + 0.6, y_s[-1], f"+{tot_gain:.3f} pp", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#991b1b")
    ax_a.axvline(10.0, color="#b91c1c", linestyle="--", linewidth=1.0, label="+10.0 pp gate (5/5 > 0)")
    ax_a.axvline(0.0, color="#6b7280", linestyle=":", linewidth=0.8)
    ax_a.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_a.set_yticks(y_s)
    ax_a.set_yticklabels(labels_a, fontsize=7.5)
    ax_a.set_xlim(-6.5, 42.5)
    ax_a.set_xlabel("Matched-90% rejection gain (pp)", fontsize=7.7)
    ax_a.set_title(r"Per-study paired gains on $\mathit{S}_{\mathrm{new}}$ (28 rot.)", fontsize=8.0)
    ax_a.grid(axis="x")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=7.5, frameon=False)

    # Panel b: Descriptive two-order decomposition of +16.392 pp
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.24, y=1.09)
    y_dec = np.array([1.2, 0.2])
    # Order 1: Model first (+11.517), then Score (+4.875)
    # Order 2: Score first (+1.328), then Model (+15.065)
    ax_b.barh(y_dec[0], o1_mod, height=0.42, color="#0072b2", edgecolor="#111827", linewidth=0.45, label="Model shift (LGBM vs. MLP)")
    ax_b.barh(y_dec[0], o1_sco, left=o1_mod, height=0.42, color="#e69f00", edgecolor="#111827", linewidth=0.45, label="Score shift (max-logit vs. MSP)")
    ax_b.barh(y_dec[1], o2_sco, height=0.42, color="#e69f00", edgecolor="#111827", linewidth=0.45)
    ax_b.barh(y_dec[1], o2_mod, left=o2_sco, height=0.42, color="#0072b2", edgecolor="#111827", linewidth=0.45)

    ax_b.text(o1_mod / 2, y_dec[0], f"+{o1_mod:.3f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
    ax_b.text(o1_mod + o1_sco / 2, y_dec[0], f"+{o1_sco:.3f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111827")
    ax_b.text(0.25, y_dec[1] + 0.29, f"+{o2_sco:.3f}", ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#8a5a00")
    ax_b.text(o2_sco + o2_mod / 2, y_dec[1], f"+{o2_mod:.3f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
    for yi in y_dec:
        ax_b.text(tot_gain + 0.45, yi, f"= +{tot_gain:.3f}", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#111827")

    ax_b.set_yticks(y_dec)
    ax_b.set_yticklabels(["Order 1:\nModel → Score", "Order 2:\nScore → Model"], fontsize=7.5)
    ax_b.set_ylim(-0.35, 1.85)
    ax_b.set_xlim(0, 26.2)
    ax_b.set_xticks([0, 5, 10, 15, 20])
    ax_b.set_xlabel("Matched-90% rejection gain (pp, descriptive)", fontsize=7.7)
    ax_b.set_title("Two-order gain decomposition (5/5 pos.)", fontsize=8.0)
    ax_b.grid(axis="x")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.46, -0.22), ncol=1, fontsize=7.5, frameon=False)

    # Panel c: Four v1.0 confirmatory criteria + Amendment 1 scorecard — zero overlap over bars or threshold lines!
    gs_c = gridspec.GridSpecFromSubplotSpec(5, 1, subplot_spec=gs[1, 0], hspace=0.58)
    c_specs = [
        ("C1 Rej. gain (≥10)", float(dec["rejection_improvement_pp"]), 10.0, (0.0, 38.0), True, f"+{float(dec['rejection_improvement_pp']):.3f} pp (PASS)"),
        ("C2 Risk Δ (≤+1)", float(dec["risk_delta_pp"]), 1.0, (-0.75, 3.60), True, f"{float(dec['risk_delta_pp']):+.3f} pp (PASS)"),
        ("C3 Endo gap Δ (≤2)", float(dec["gap_delta_pp"]), 2.0, (0.0, 4.90), False, f"+{float(dec['gap_delta_pp']):.3f} pp (FAIL)"),
        ("C4 Deploy MAD (≤5)", float(dec["locked_mad_pp"]), 5.0, (0.0, 11.8), True, f"{float(dec['locked_mad_pp']):.3f} pp (PASS)"),
        ("Amend. 1 (>3.0)", float(a1["difference_pp"]), 3.0, (0.0, 11.8), True, f"+{float(a1['difference_pp']):.3f} pp (PASS*)"),
    ]
    for idx, (lbl, val, thr, xlims, passed, txt) in enumerate(c_specs):
        ax_m = fig.add_subplot(gs_c[idx, 0])
        if idx == 0:
            panel_tag(ax_m, "c", x=-0.28, y=1.40)
            ax_m.set_title("v1.0 gates & Amendment 1 (verdict: unconfirmed)", fontsize=7.8, pad=6)
        bar_col = "#009e73" if passed else "#d55e00"
        ax_m.barh([0], [val], height=0.58, color=bar_col, alpha=0.88, edgecolor="#111827", linewidth=0.45)
        ax_m.axvline(thr, color="#b91c1c", linestyle="--", linewidth=1.15)
        if xlims[0] < 0:
            ax_m.axvline(0.0, color="#111827", linestyle="-", linewidth=0.75)
            ax_m.spines["left"].set_visible(False)
        ax_m.set_xlim(*xlims)
        ax_m.set_yticks([0])
        ax_m.set_yticklabels([lbl], fontsize=7.5)
        ax_m.set_xticks([])
        for sp in ("top", "right", "bottom"):
            ax_m.spines[sp].set_visible(False)
        tx_x = max(val, thr) + (xlims[1] - xlims[0]) * 0.035
        ax_m.text(tx_x, 0, txt, ha="left", va="center", fontsize=7.5, fontweight="bold", color="#991b1b" if not passed else "#111827")

    # Panel d: Nine-study closed-set LODO Macro-F1 (8 training studies per fold)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.22, y=1.09)
    cl_map = {(r["study"], r["model"]): r for r in closed_rows if r["stratum"] == "all"}
    x_k9 = np.arange(len(ALL_K9))
    offs_d = (-0.22, 0.0, 0.22)
    for m_i, (mk, ml, col_h, mk_sym) in enumerate(
        (
            ("mlp11", "ResidualMLP", "#0072b2", "s"),
            ("lightgbm", "LightGBM", "#d55e00", "o"),
            ("logreg", "LogReg", "#009e73", "^"),
        )
    ):
        f1s = [float(cl_map[(s, mk)]["macro_F1"]) for s in ALL_K9]
        pos = x_k9 + offs_d[m_i]
        for xp, fv in zip(pos, f1s):
            ax_d.plot([xp, xp], [0.58, fv], color=col_h, linewidth=0.85, alpha=0.40, zorder=2)
        ax_d.scatter(pos, f1s, marker=mk_sym, s=26, color=col_h, edgecolor="#111827", linewidth=0.4, label=ml, zorder=4)
        # For Jean-Baptiste (4 present classes only), also show present-class Macro-F1 as open diamond
        jb_pres = float(cl_map[("SRP166333", mk)]["macro_F1_present"])
        ax_d.scatter([4 + offs_d[m_i]], [jb_pres], marker="D", s=24, facecolor="white", edgecolor=col_h, linewidth=1.0, zorder=5,
                     label="4-present-class F1 (Jean-Bapt.)" if m_i == 0 else None)

    ax_d.axvline(3.5, color="#6b7280", linestyle="--", linewidth=0.9)
    ax_d.set_xticks(x_k9)
    ax_d.set_xticklabels([STUDY_SHORT[s] for s in ALL_K9], fontsize=7.5, rotation=32, ha="right")
    ax_d.set_ylim(0.58, 1.03)
    ax_d.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d.set_ylabel("Closed-set LODO Macro-F1", fontsize=7.7)
    ax_d.set_title(r"Nine-study closed-set LODO ($\mathit{S}_{\mathrm{old}}$ | $\mathit{S}_{\mathrm{new}}$)", fontsize=8.0)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=2, fontsize=7.5, frameon=False, columnspacing=0.6, handletextpad=0.3)

    return save_deterministic_figure(fig, "fig9_k9_validation")


def make_figS2() -> dict[str, str]:
    """Supplementary Fig S2: Descriptive suberin-associated Endodermis counts across K = 4 studies."""
    sub_rows = filter_rows(read_csv("results/gate0/v12/subgroup.csv", 8), 4, "subgroup >=2", min_detected="2")
    sub_map = {r["study"]: r for r in sub_rows}
    pos_counts = [int(sub_map[s]["positive"]) for s in STUDIES]
    neg_counts = [int(sub_map[s]["negative"]) for s in STUDIES]
    require(pos_counts == [3, 0, 84, 3], f"Unexpected suberin counts: {pos_counts}")

    fig, ax = plt.subplots(figsize=(4.9, 3.20))
    x_d = np.arange(len(STUDIES))
    bars_pos = ax.bar(x_d, pos_counts, width=0.52, color="#009e73", edgecolor="#111827", linewidth=0.5)
    ax.axhline(50, color="#b91c1c", linestyle="--", linewidth=1.0, label="Minimum per-study support (50 cells)")
    ax.set_xticks(x_d)
    ax.set_xticklabels(STUDIES, fontsize=7.8)
    ax.set_xlabel("Study (suberin-negative Endodermis: 452–2,227 cells)", fontsize=8.0)
    ax.set_ylabel("Endodermis with ≥ 2 of 6 loci", fontsize=8.0)
    ax.set_ylim(0, 124)
    ax.set_title("Descriptive 6-locus suberin-panel counts (1 of 4 ≥ 50)", fontsize=8.5)
    ax.grid(axis="y")
    for rect, p_val, n_val in zip(bars_pos, pos_counts, neg_counts):
        ax.text(rect.get_x() + rect.get_width() / 2, p_val + 2.5, f"{p_val}\n(neg {n_val:,})", ha="center", va="bottom", fontsize=7.6, color="#111827")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    return save_deterministic_figure(fig, "figS2_suberin_subgroup")


def clean_stale_figures() -> None:
    if not FIG_DIR.exists():
        return
    valid = {f"{stem}.{ext}" for stem in FIG_STEMS for ext in ("svg", "png", "pdf")}
    for p in FIG_DIR.iterdir():
        if p.is_file() and p.name not in valid:
            p.unlink()


def build_all_figures() -> dict[str, str]:
    configure_style()
    verify_all_input_hashes()
    clean_stale_figures()

    all_digests: dict[str, str] = {}
    all_digests.update(make_fig1())
    all_digests.update(make_fig2())
    all_digests.update(make_fig3_and_figS1())
    all_digests.update(make_fig4())
    all_digests.update(make_fig5())
    all_digests.update(make_fig6())
    all_digests.update(make_fig7())
    all_digests.update(make_fig8())
    all_digests.update(make_fig9())
    all_digests.update(make_figS2())

    require(len(all_digests) == len(FIG_STEMS) * 3, f"Expected {len(FIG_STEMS) * 3} figure files, got {len(all_digests)}")
    for fname in sorted(all_digests):
        print(f"{all_digests[fname]}  figures/{fname}")
    return all_digests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate deterministic RootCellAI v2.0.0 figures from published summaries.")
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Compatibility flag (all figures are 100% backed by published results/ summaries).",
    )
    parser.parse_args()
    build_all_figures()
