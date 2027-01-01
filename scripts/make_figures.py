"""Deterministic publication figure generator for RootCellAI v2.2.0.

Reads exclusively verified aggregate CSV/JSON summary tables under
results/gate0..gate4/, results/v2/, and results/k9/ (zero raw count matrices,
zero cell-level prediction tables). Verifies SHA-256 manifests for legacy
Gate 4 CSVs, results/v2/SHA256SUMS, and results/k9/SHA256SUMS, enforces
rendered font size >= 8.0 pt across every Matplotlib Text artist (guaranteeing
>= 7.5 pt at printed page width), uses a single fixed color per model family
throughout, keeps titles/axis labels purely descriptive, and emits
byte-deterministic .svg, 300-DPI .png, and vector .pdf deliverables for all
14 figure sets (fig1..fig4, figS1..figS10 = 42 files) into figures/.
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

STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
S_NEW = ("SRP166333", "SRP169576", "SRP267870", "SRP285817", "SRP394711")
ALL_K9 = (*STUDIES, *S_NEW)
STUDY_SHORT = {
    "SRP171040": "Ryu",
    "SRP173393": "Denyer",
    "SRP182008": "Zhang",
    "SRP235541": "Wendrich",
    "SRP166333": "Jean-Baptiste",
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
    "mlp_20261222": "ResidualMLP",
    "mlp_ens": "MLP ensemble",
}

# Fixed color per model family across the entire paper (Okabe-Ito colorblind-safe):
MODEL_COLORS = {
    "centroid": "#6e7781",      # slate gray
    "logreg": "#009e73",        # teal green
    "lgbm": "#d55e00",          # vermilion
    "lightgbm": "#d55e00",      # vermilion
    "mlp_20261222": "#0072b2",  # deep blue
    "mlp11": "#0072b2",         # deep blue
    "mlp_ens": "#cc79a7",       # purple
    "mlp16": "#cc79a7",         # purple (2-layer residual variant)
}
# Secondary lighter shades within the same model hue for within-family contrasts
MODEL_LIGHT = {
    "mlp11": "#56b4e9",
    "lightgbm": "#e69f00",
    "logreg": "#66c7a8",
    "mlp16": "#e6bad4",
}

# Calibration state colors (distinct from model colors where shown together)
STATE_COLORS = {
    "U": "#6e7781",
    "A": "#e69f00",
    "B": "#0072b2",
}
STATE_LABELS = {
    "U": "Uncalibrated (T = 1)",
    "A": "In-domain scaling",
    "B": "Held-out-study scaling",
}
CLASS_COLORS = {
    "Columella": "#0072b2",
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
            "font.size": 8.4,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "figure.titlesize": 9.4,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.35,
            "svg.hashsalt": "RootCellAI-v2.2.0",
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
    verify_sha256sums("results/manuscript/SHA256SUMS", "results/manuscript")
    g4_dir = ROOT / "results/gate4"
    for name, expected in G4_BASELINE_SHA256.items():
        fpath = g4_dir / name
        require(fpath.exists(), f"Missing results/gate4/{name}")
        require(expected in (sha256_file(fpath), sha256_csv_lf(fpath)), f"SHA-256 mismatch on results/gate4/{name}")

    verify_sha256sums("results/v2/SHA256SUMS", "results/v2")
    verify_sha256sums("results/k9/SHA256SUMS", "results/k9")


def assert_min_fontsize(fig: plt.Figure, stem: str, min_pt: float = 8.0) -> None:
    fig.canvas.draw()
    for artist in fig.findobj(mtext.Text):
        if not artist.get_visible():
            continue
        txt = artist.get_text().strip()
        if not txt:
            continue
        require(r"\n" not in txt, f"{stem}: literal line escape in {txt!r}")
        fs = float(artist.get_fontsize())
        require(
            fs + 1e-6 >= min_pt,
            f"{stem}: text artist {txt!r} has fontsize {fs:.2f} pt < {min_pt:.2f} pt",
        )


def save_deterministic_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for label in fig.findobj(match=matplotlib.text.Text):
        label.set_text(re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "−", label.get_text()))
    assert_min_fontsize(fig, stem, min_pt=8.0)
    digests: dict[str, str] = {}

    # 1. Deterministic SVG
    svg_buf = io.StringIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight", pad_inches=0.05)
    svg_text = re.sub(r"<dc:date>[^<]*</dc:date>", "", svg_buf.getvalue()).replace("\r\n", "\n")
    svg_path = FIG_DIR / f"{stem}.svg"
    svg_text = "\n".join(line.rstrip() for line in svg_text.rstrip().splitlines()) + "\n"
    svg_path.write_bytes(svg_text.encode("utf-8"))
    digests[f"{stem}.svg"] = sha256_file(svg_path)

    # 2. Deterministic vector PDF
    pdf_buf = io.BytesIO()
    fig.savefig(
        pdf_buf,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={
            "Title": f"RootCellAI v2.2.0 {stem}",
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
    fig.savefig(png_raw, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    png_raw.seek(0)
    with Image.open(png_raw) as img:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "RootCellAI make_figures.py (v2.2.0)")
        png_path = FIG_DIR / f"{stem}.png"
        img.save(png_path, format="PNG", dpi=(300, 300), pnginfo=meta, optimize=False)
    digests[f"{stem}.png"] = sha256_file(png_path)

    plt.close(fig)
    return digests


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        letter.upper(),
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111827",
    )


def make_figS1() -> dict[str, str]:
    """Fig S1: Diagnostic cohort filtering, tissue composition, and outer-LODO split sizes."""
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

    fig = plt.figure(figsize=(7.65, 6.65))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.30, 1.00], hspace=0.40, wspace=0.42)

    # Panel a: generous padding inside every box, matched purple segment order + 3-row swatch legend (zero overlap!)
    ax_a = fig.add_subplot(gs[0, :])
    panel_tag(ax_a, "a", x=-0.04, y=1.04)
    ax_a.set_xlim(0.0, 11.92)
    ax_a.set_ylim(0.06, 4.35)
    ax_a.axis("off")
    ax_a.set_title("Diagnostic cohort filtering and partition", fontsize=8.8, pad=6)

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_col: str = "#111827") -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.9,
        )
        ax_a.add_patch(patch)
        ax_a.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=title_col, linespacing=1.12)
        ax_a.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=8.0, color="#1f2937", linespacing=1.18)

    draw_box(0.06, 1.04, 1.76, 2.30, "scPlantDB\nrecords", f"{n_h5ad:,} rows\n4 studies", "#e8eef5", "#4c6a88")
    draw_box(2.06, 1.04, 1.78, 2.30, "Deduplicated\ncells", f"{n_unique:,} cells\n−{sum(int(r['redundant_rows']) for r in flow_rows):,} dup.\n−{2 * sum(int(r['conflict_keys']) for r in flow_rows):,} conflicts", "#dde8f3", "#4c6a88")
    draw_box(4.08, 1.04, 2.14, 2.30, "WT & approved\nreporters", f"{n_qc:,} cells\n−{sum(int(r['excluded_library_rows']) for r in flow_rows):,} mutant\nQC ≥ 200 genes", "#d2e6f2", "#0072b2")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#374151", lw=1.0)
    ax_a.annotate("", xy=(2.00, 2.19), xytext=(1.87, 2.19), arrowprops=arrow_kw)
    ax_a.annotate("", xy=(4.02, 2.19), xytext=(3.89, 2.19), arrowprops=arrow_kw)

    fork_x0, fork_xm = 6.27, 6.45
    ax_a.plot([fork_x0, fork_xm], [2.19, 2.19], color="#374151", lw=1.0)
    ax_a.plot([fork_xm, fork_xm], [1.26, 3.44], color="#374151", lw=1.0)
    ax_a.annotate("", xy=(6.65, 3.44), xytext=(fork_xm, 3.44), arrowprops=arrow_kw)
    ax_a.annotate("", xy=(6.65, 1.26), xytext=(fork_xm, 1.26), arrowprops=arrow_kw)

    draw_box(
        6.71,
        2.68,
        5.12,
        1.52,
        f"Closed-set 6 tissues: {n_closed:,} ({n_closed/n_qc:.1%})",
        f"Columella, Cortex, Endodermis ({sum(int(r['Endodermis']) for r in class_rows):,})\nEpidermis, LRC, Stele",
        "#daf0ec",
        "#009e73",
        "#005a4e",
    )

    out_box = mpatches.FancyBboxPatch(
        (6.71, 0.14),
        5.12,
        2.32,
        boxstyle="round,pad=0.04,rounding_size=0.09",
        facecolor="#f2eef8",
        edgecolor="#cc79a7",
        linewidth=0.9,
    )
    ax_a.add_patch(out_box)
    ax_a.text(9.27, 2.24, f"Outside closed set: {n_outside:,} ({n_outside/n_qc:.1%})", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#4c2f78")

    # Segment order matches legend order left-to-right: Cell cycle, Meristem, Unassigned, Root cap, SCN
    out_parts = [
        ("Cell cycle", n_cc, "#5b4b8a"),
        ("Meristem", n_mer, "#8268b8"),
        ("Unassigned", n_unk, "#ab94d6"),
        ("Root cap", n_rc, "#d0c1eb"),
        ("Stem cell niche", n_scn, "#352954"),
    ]
    bar_x0, bar_w, bar_y, bar_h = 6.90, 4.74, 1.72, 0.24
    cursor = bar_x0
    for _, cnt, col in out_parts:
        seg_w = bar_w * (cnt / n_outside)
        ax_a.add_patch(mpatches.Rectangle((cursor, bar_y), seg_w, bar_h, facecolor=col, edgecolor="white", linewidth=0.5))
        cursor += seg_w

    # 3 clean rows of color-matched swatches in exact bar segment order (zero horizontal crowding!)
    swatch_layout = [
        (6.88, 1.32, out_parts[0]),
        (9.56, 1.32, out_parts[1]),
        (6.88, 0.84, out_parts[2]),
        (9.56, 0.84, out_parts[3]),
        (6.88, 0.36, out_parts[4]),
    ]
    for x_pos, y_pos, (lbl, cnt, col) in swatch_layout:
        ax_a.add_patch(mpatches.Rectangle((x_pos, y_pos - 0.08), 0.17, 0.17, facecolor=col, edgecolor="#374151", linewidth=0.4))
        ax_a.text(x_pos + 0.24, y_pos, f"{lbl}: {cnt:,}", ha="left", va="center", fontsize=8.0, color="#1f2937")

    # Panel b: tissue mix (wider xlim so right labels clear border cleanly)
    ax_b = fig.add_subplot(gs[1, 0])
    panel_tag(ax_b, "b", x=-0.22, y=1.08)
    y_s = np.arange(len(STUDIES))[::-1]
    left_acc = np.zeros(len(STUDIES))
    frac_map = {r["study"]: r for r in frac_rows}
    cnt_map = {r["study"]: r for r in class_rows}
    for cls in CLASSES:
        vals = np.array([100.0 * float(frac_map[s][cls]) for s in STUDIES])
        ax_b.barh(y_s, vals, left=left_acc, height=0.58, color=CLASS_COLORS[cls], label=cls, edgecolor="white", linewidth=0.4)
        left_acc += vals
    ax_b.set_yticks(y_s)
    ax_b.set_yticklabels([STUDY_SHORT[s] for s in STUDIES], fontsize=8.0)
    ax_b.set_xlim(0, 180)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Share of closed-set cells (%)", fontsize=8.2)
    ax_b.set_title("Tissue composition", fontsize=8.6)
    for idx, s in enumerate(STUDIES):
        endo_n = int(cnt_map[s]["Endodermis"])
        endo_pct = 100.0 * float(frac_map[s]["Endodermis"])
        ax_b.text(102.5, y_s[idx], f"{endo_n:,} ({endo_pct:.1f}%)", va="center", ha="left", fontsize=8.0, color="#005a4e", fontweight="bold")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=3, frameon=False, fontsize=8.0, handlelength=1.0, columnspacing=0.8)

    # Panel c: outer-LODO split sizes
    ax_c = fig.add_subplot(gs[1, 1])
    panel_tag(ax_c, "c", x=-0.20, y=1.08)
    x_idx = np.arange(len(STUDIES))
    outer_train = [int(next(r for r in lodo_folds if r["outer"] == s)["train_n"]) for s in STUDIES]
    outer_val = [int(next(r for r in lodo_folds if r["outer"] == s)["validation_n"]) for s in STUDIES]
    w = 0.28
    ax_c.bar(x_idx - w / 2 - 0.09, outer_train, width=w, color="#0072b2", label="Training (3 studies)")
    b2 = ax_c.bar(x_idx + w / 2 + 0.045, outer_val, width=w, color="#d55e00", label="Held-out (1 study)")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels([STUDY_SHORT[s] for s in STUDIES], fontsize=8.0)
    ax_c.set_xlim(-0.55, 3.75)
    ax_c.set_xlabel("Held-out study", fontsize=8.2)
    ax_c.set_ylabel("Closed-set cells", fontsize=8.2)
    ax_c.set_ylim(0, 56000)
    ax_c.set_yticks([0, 15000, 30000, 45000])
    ax_c.set_yticklabels(["0", "15k", "30k", "45k"], fontsize=8.0)
    ax_c.set_title("Outer LODO split sizes", fontsize=8.6)
    ax_c.grid(axis="y")
    for rect in b2:
        h = int(rect.get_height())
        ax_c.text(rect.get_x() + rect.get_width()/2 + 0.08, h + 900, f"{h/1000:.1f}k", ha="center", va="bottom", fontsize=8.0, color="#8a3800", fontweight="bold")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=2, frameon=False, fontsize=8.0, columnspacing=0.6)

    return save_deterministic_figure(fig, "figS1_cohort_splits")


def make_figS4() -> dict[str, str]:
    """Fig S4: Random-split vs. LODO Macro-F1, paired drop (bar-end mean labels), and per-class F1 (colorbar labeled F1)."""
    study_rows = read_csv("results/gate2/classification/study.csv", 42)
    class_rows = read_csv("results/gate2/classification/class.csv", 420)
    models_order = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    s_lookup = {(r["study"], r["model"]): r for r in study_rows}

    fig = plt.figure(figsize=(7.35, 6.3))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.58, wspace=0.44)

    ax_a = fig.add_subplot(gs[0, :])
    panel_tag(ax_a, "a", x=-0.06, y=1.08)
    groups = [*STUDIES, "equal_mean"]
    group_labels = [STUDY_SHORT[s] for s in STUDIES] + ["4-study mean"]
    x_base = np.arange(len(groups))
    offsets = np.linspace(-0.30, 0.30, len(models_order))

    for m_idx, model in enumerate(models_order):
        xs = x_base + offsets[m_idx]
        r_vals = [float(s_lookup[(g, model)]["random_f1"]) for g in groups]
        l_vals = [float(s_lookup[(g, model)]["lodo_f1"]) for g in groups]
        col = MODEL_COLORS[model]
        for x_pt, rv, lv in zip(xs, r_vals, l_vals):
            ax_a.plot([x_pt, x_pt], [lv, rv], color=col, linewidth=1.15, alpha=0.72, zorder=2)
        ax_a.scatter(xs, r_vals, marker="o", s=28, facecolor="white", edgecolor=col, linewidth=1.35, zorder=3)
        ax_a.scatter(xs, l_vals, marker="s", s=28, color=col, label=MODEL_LABELS[model], zorder=4)

    ax_a.axvline(3.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels(group_labels, fontsize=8.0)
    ax_a.set_ylabel("Macro-F1 (6 classes)", fontsize=8.2)
    ax_a.set_ylim(0.58, 1.02)
    ax_a.set_title("Random-split vs. unseen-study Macro-F1", fontsize=8.6)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=8.0, columnspacing=0.7, handletextpad=0.25)

    # Panel b: Mean labels placed cleanly at the BAR END (above bar center, away from study markers placed along bottom edge of bar)
    ax_b = fig.add_subplot(gs[1, 0])
    panel_tag(ax_b, "b", x=-0.26, y=1.10)
    y_m = np.arange(len(models_order))[::-1]
    mean_deltas = [float(s_lookup[("equal_mean", m)]["delta_f1"]) for m in models_order]
    bars_b = ax_b.barh(y_m, mean_deltas, height=0.52, color=[MODEL_COLORS[m] for m in models_order], alpha=0.85, edgecolor="#111827", linewidth=0.5)
    markers_st = ["o", "^", "D", "v"]
    for s_i, st in enumerate(STUDIES):
        st_vals = [float(s_lookup[(st, m)]["delta_f1"]) for m in models_order]
        ax_b.scatter(st_vals, y_m - 0.18 - s_i * 0.058, marker=markers_st[s_i], s=18, color="#111827", facecolor="white", linewidth=0.9, zorder=5, label=STUDY_SHORT[st])
    seed_deltas = [float(s_lookup[("equal_mean", sm)]["delta_f1"]) for sm in ("mlp_20261222", "mlp_20261223", "mlp_20261224")]
    mlp_y = y_m[models_order.index("mlp_20261222")]
    ax_b.plot([min(seed_deltas), max(seed_deltas)], [mlp_y + 0.16, mlp_y + 0.16], color="#111827", linewidth=2.0, zorder=6)
    for bar, val in zip(bars_b, mean_deltas):
        ax_b.text(
            val + 0.008,
            bar.get_y() + bar.get_height() * 0.60,
            f"+{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#111827",
            bbox={"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
            zorder=7,
        )
    ax_b.set_yticks(y_m)
    ax_b.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=8.0)
    ax_b.set_xlim(0.0, 0.305)
    ax_b.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax_b.set_xlabel("Macro-F1 drop (Random − LODO)", fontsize=8.2)
    ax_b.set_title("Paired Macro-F1 drop", fontsize=8.6)
    ax_b.grid(axis="x")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.27), fontsize=8.0, ncol=4, frameon=False, columnspacing=0.45, handletextpad=0.15)

    # Panel c: Per-class F1 heatmap with explicit colorbar label "F1"
    ax_c = fig.add_subplot(gs[1, 1])
    panel_tag(ax_c, "c", x=-0.24, y=1.10)
    lodo_cls = filter_rows(class_rows, 168, "gate2 LODO 4 studies", design="LODO", study=STUDIES)
    mat = np.zeros((len(models_order), len(CLASSES)))
    for i, m in enumerate(models_order):
        for j, c_name in enumerate(CLASSES):
            vals = [float(r["f1"]) for r in lodo_cls if r["model"] == m and r["label"] == c_name]
            mat[i, j] = float(np.mean(vals))
    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.40, vmax=0.98, aspect="auto")
    ax_c.set_xticks(np.arange(len(CLASSES)))
    ax_c.set_xticklabels(CLASS_ABBR, fontsize=8.0)
    ax_c.set_yticks(np.arange(len(models_order)))
    ax_c.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=8.0)
    ax_c.set_title("Unseen-study F1 by cell type", fontsize=8.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 0.76 else "#111827"
            ax_c.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.050, pad=0.04)
    cbar.set_label("F1", fontsize=8.2)
    cbar.ax.tick_params(labelsize=8.0)

    return save_deterministic_figure(fig, "figS4_generalization")


def _plot_confusion_grid(conf_rows: list[dict[str, str]], model_key: str, axes: list[plt.Axes]) -> None:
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
        ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(CLASS_ABBR, fontsize=8.0)
        ax.set_yticks(np.arange(6))
        ax.set_yticklabels(CLASS_ABBR, fontsize=8.0)
        if idx % 2 == 0:
            ax.set_ylabel("Reference class", fontsize=8.2)
        if idx >= 2:
            ax.set_xlabel("Predicted class", fontsize=8.2)
        ax.set_title(f"{STUDY_SHORT[study]} ({study}, n = {sum(supports):,})", fontsize=8.2)
        for i in range(6):
            for j in range(6):
                pct = mat[i, j]
                label_txt = "100" if pct >= 99.95 else (f"{pct:.0f}" if pct >= 10.0 else (f"{pct:.1f}" if pct >= 0.1 else "0"))
                col = "white" if pct >= 52.0 else "#111827"
                ax.text(j, i, label_txt, ha="center", va="center", fontsize=8.0, color=col)


def make_fig1_and_figS3() -> dict[str, str]:
    """Fig S3: ResidualMLP confusion matrices + Endodermis AP & pure dot plot (no stems from truncated y-axis); Fig 1: LightGBM."""
    conf_g2 = read_csv("results/gate2/classification/confusion.csv", 420)
    study_g2 = read_csv("results/gate2/classification/study.csv", 42)
    class_g2 = read_csv("results/gate2/classification/class.csv", 420)
    s_lookup = {(r["study"], r["model"]): r for r in study_g2}
    c_lookup = {(r["study"], r["model"], r["design"], r["label"]): r for r in class_g2}

    fig = plt.figure(figsize=(7.50, 8.80))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.50, 1.02], hspace=0.48)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.47, wspace=0.30)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.36)

    top_axes = [fig.add_subplot(gs_top[r, c]) for r in range(2) for c in range(2)]
    panel_tag(top_axes[0], "a", x=-0.23, y=1.15)
    _plot_confusion_grid(conf_g2, "mlp_20261222", top_axes)

    # Panel b: Endodermis AP dumbbell plot
    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax_b1, "b", x=-0.22, y=1.12)
    prob_models = ("logreg", "lgbm", "mlp_20261222", "mlp_ens")
    x_s = np.arange(len(STUDIES))
    offs_b = np.linspace(-0.24, 0.24, len(prob_models))
    for m_i, mod in enumerate(prob_models):
        pos = x_s + offs_b[m_i]
        lodo_aps = [float(s_lookup[(st, mod)]["lodo_ap"]) for st in STUDIES]
        rand_aps = [float(s_lookup[(st, mod)]["random_ap"]) for st in STUDIES]
        col = MODEL_COLORS[mod]
        for xp, lv, rv in zip(pos, lodo_aps, rand_aps):
            ax_b1.plot([xp, xp], [lv, rv], color=col, linewidth=1.15, alpha=0.68, zorder=2)
        ax_b1.scatter(pos, rand_aps, marker="o", s=24, facecolor="white", edgecolor=col, linewidth=1.2, zorder=3, label="Random" if m_i == 0 else None)
        ax_b1.scatter(pos, lodo_aps, marker="s", s=28, color=col, edgecolor="#111827", linewidth=0.45, zorder=4, label=MODEL_LABELS[mod])
    ax_b1.set_xticks(x_s)
    ax_b1.set_xticklabels([STUDY_SHORT[s] for s in STUDIES], fontsize=8.0)
    ax_b1.set_ylim(0.80, 1.02)
    ax_b1.set_ylabel("Endodermis AP", fontsize=8.2)
    ax_b1.set_xlabel("Held-out study", fontsize=8.2)
    ax_b1.set_title("Endodermis Average Precision", fontsize=8.4)
    ax_b1.grid(axis="y")
    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=3, fontsize=8.0, frameon=False, columnspacing=0.5, handletextpad=0.2)

    # Panel c: PURE DOT PLOT (no stem lines from truncated y-axis, no conclusion in x-label, no "1-seed")
    ax_b2 = fig.add_subplot(gs_bot[0, 1])
    panel_tag(ax_b2, "c", x=-0.22, y=1.12)
    all_models = ("centroid", "logreg", "lgbm", "mlp_20261222", "mlp_ens")
    x_m = np.arange(len(all_models))
    offs_c = (-0.18, 0.0, 0.18)
    for k_i, (col_key, lbl, col_hex, mk) in enumerate(
        (
            ("f1", "F1", "#111827", "s"),
            ("precision", "Precision", "#0072b2", "^"),
            ("recall", "Recall", "#d55e00", "o"),
        )
    ):
        vals = [float(np.mean([float(c_lookup[(st, mod, "LODO", "Endodermis")][col_key]) for st in STUDIES])) for mod in all_models]
        ax_b2.scatter(x_m + offs_c[k_i], vals, marker=mk, s=42, color=col_hex, edgecolor="white", linewidth=0.5, label=lbl, zorder=4)
    ax_b2.set_xticks(x_m)
    ax_b2.set_xticklabels(["Cent.", "LogReg", "LGBM", "MLP", "MLP\nens."], fontsize=8.0)
    ax_b2.set_ylim(0.74, 0.96)
    ax_b2.set_ylabel("4-study mean", fontsize=8.2)
    ax_b2.set_xlabel("Model", fontsize=8.2)
    ax_b2.set_title("Unseen-study Endodermis metrics", fontsize=8.4)
    ax_b2.grid(axis="y")
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=3, fontsize=8.0, frameon=False, columnspacing=0.6, handletextpad=0.2)

    digests = save_deterministic_figure(fig, "figS3_confusion_pr")

    fig_main1 = plt.figure(figsize=(7.40, 6.20))
    gs_main1 = gridspec.GridSpec(2, 2, figure=fig_main1, hspace=0.46, wspace=0.34)
    main1_axes = [fig_main1.add_subplot(gs_main1[r, c]) for r in range(2) for c in range(2)]
    for idx_main1, letter_main1 in enumerate(("a", "b", "c", "d")):
        panel_tag(main1_axes[idx_main1], letter_main1, x=-0.26, y=1.14)
    _plot_confusion_grid(conf_g2, "lgbm", main1_axes)
    digests.update(save_deterministic_figure(fig_main1, "fig1_lgbm_confusion"))
    return digests


def make_figS5() -> dict[str, str]:
    """Fig S5: Reliability diagrams (BOTH T and ECE are in-domain / held-out!) and 4-model NLL/ECE/Brier."""
    bins_rows = read_csv("results/gate3/bins.csv", 720)
    cal_rows = read_csv("results/gate3/calibration.csv", 48)
    sum_rows = read_csv("results/gate3/summary.csv", 7034)

    fig = plt.figure(figsize=(7.40, 6.45))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.0], hspace=0.68)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.20)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.34)

    cal_lookup = {(r["study"], r["model"], r["state"]): r for r in cal_rows}
    rel_axes = [fig.add_subplot(gs_top[0, i]) for i in range(4)]
    panel_tag(rel_axes[0], "a", x=-0.34, y=1.32)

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
        c_a = cal_lookup[(study, "mlp_20261222", "A")]
        c_b = cal_lookup[(study, "mlp_20261222", "B")]
        ax.text(
            0.50,
            1.035,
            f"In-domain / held-out\n"
            f"T: {float(c_a['T']):.1f} / {float(c_b['T']):.1f}\n"
            f"ECE: {float(c_a['ece']):.2f} / {float(c_b['ece']):.2f}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.94},
        )
        ax.set_xlim(0.15, 1.03)
        ax.set_ylim(-0.04, 1.05)
        ax.set_xticks([0.2, 0.6, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        if idx == 0:
            ax.set_ylabel("Observed accuracy", fontsize=8.2)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Mean MSP", fontsize=8.2)
        ax.set_title(STUDY_SHORT[study], fontsize=8.4, pad=41)
        ax.grid(True)

    handles_top, labels_top = rel_axes[0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc="center", bbox_to_anchor=(0.5, 0.482), ncol=3, frameon=False, fontsize=8.0)

    models_prob = ("logreg", "lgbm", "mlp_20261222", "mlp_ens")
    metrics_cfg = [
        ("nll", "Negative log-likelihood", (0.0, 3.25)),
        ("ece", "15-bin ECE", (0.0, 0.25)),
        ("brier", "Multiclass Brier score", (0.0, 0.50)),
    ]
    bot_axes = [fig.add_subplot(gs_bot[0, i]) for i in range(3)]
    panel_tag(bot_axes[0], "b", x=-0.28, y=1.12)

    for m_i, (met, met_title, ylims) in enumerate(metrics_cfg):
        ax = bot_axes[m_i]
        x_m = np.arange(len(models_prob))
        w = 0.25
        for s_i, state in enumerate(("U", "A", "B")):
            means = [float(find_one(sum_rows, f"{mod} {state} {met}", table="calibration", model=mod, state=state, metric=met)["mean"]) for mod in models_prob]
            pos = x_m + (s_i - 1) * w
            ax.bar(pos, means, width=w, color=STATE_COLORS[state], alpha=0.88, edgecolor="#111827", linewidth=0.4)
            for mod_idx, mod in enumerate(models_prob):
                pts = [float(cal_lookup[(st, mod, state)][met]) for st in STUDIES]
                ax.scatter(np.full(4, pos[mod_idx]), pts, s=11, color="#111827", alpha=0.75, zorder=4)
        ax.set_xticks(x_m)
        ax.set_xticklabels(["Log\nReg", "LGBM", "MLP", "MLP\nens."], fontsize=8.0)
        ax.set_ylim(*ylims)
        ax.set_title(met_title, fontsize=8.3)
        ax.grid(axis="y")

    return save_deterministic_figure(fig, "figS5_calibration_reliability")


def make_figS7_and_figS6() -> dict[str, str]:
    """Fig S7 (a, b, c only): Single curve + 3 operating points in a; clean non-crowding legend in b; no internal names in c.
    Fig S6: Threshold-transfer incoming cells vs. equal-budget swaps.
    """
    sel_rows = read_csv("results/gate3/selective.csv", 208)
    cal_rows = read_csv("results/gate3/calibration.csv", 48)
    sw_rows = read_csv("results/gate3/switches.csv", 48)
    out_rows = read_csv("results/gate3/outside.csv", 48)

    sel_map = {(r["study"], r["model"], r["state"], r["policy"]): r for r in sel_rows}
    cal_map = {(r["study"], r["model"], r["state"]): r for r in cal_rows}

    fig = plt.figure(figsize=(7.45, 8.60))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.95, 1.05, 1.05], hspace=0.80)
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.20)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.40)

    # Panel a: ONE risk-coverage curve + THREE locked operating points
    rc_axes = [fig.add_subplot(gs_r1[0, i]) for i in range(4)]
    panel_tag(rc_axes[0], "a", x=-0.34, y=1.14)
    for idx, study in enumerate(STUDIES):
        ax = rc_axes[idx]
        ax.axvline(0.90, color="#9ca3af", linestyle=":", linewidth=1.0, label="90% target" if idx == 0 else None)
        # Draw single risk-coverage trajectory from held-out-study ordering (identical curve across temperature states)
        pts = []
        for pol in ("budget80", "fixed80", "locked", "budget90"):
            row = sel_map[(study, "mlp_20261222", "B", pol)]
            pts.append((float(row["c"]), float(row["risk"])))
        full_risk = float(sel_map[(study, "mlp_20261222", "B", "locked")]["random_risk"])
        pts.append((1.0, full_risk))
        pts.sort(key=lambda xy: xy[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#374151", linewidth=1.4, zorder=2, label="Risk–coverage curve" if idx == 0 else None)

        for state, mk, slbl in (
            ("U", "o", "Uncalibrated cutoff"),
            ("A", "^", "In-domain cutoff"),
            ("B", "s", "Held-out-study cutoff"),
        ):
            op = sel_map[(study, "mlp_20261222", state, "locked")]
            ax.scatter([float(op["c"])], [float(op["risk"])], color=STATE_COLORS[state], marker=mk, s=42, edgecolor="white", linewidth=0.65, zorder=5, label=slbl if idx == 0 else None)

        aurc_b = float(cal_map[(study, "mlp_20261222", "B")]["aurc"])
        ax.text(0.05, 0.80, f"AURC\n{aurc_b:.3f}", transform=ax.transAxes, fontsize=8.0, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.90})
        ax.set_xlim(0.73, 1.03)
        ax.set_ylim(0.0, 0.30)
        ax.set_xticks([0.75, 0.90, 1.00])
        ax.set_yticks([0.0, 0.1, 0.2, 0.3])
        if idx == 0:
            ax.set_ylabel("Selective risk", fontsize=8.2)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Coverage", fontsize=8.2)
        ax.set_title(STUDY_SHORT[study], fontsize=8.4)
        ax.grid(True)

    handles_a, labels_a = rc_axes[0].get_legend_handles_labels()
    fig.legend(handles_a, labels_a, loc="center", bbox_to_anchor=(0.5, 0.640), ncol=3, frameon=False, fontsize=8.0, handlelength=1.2, columnspacing=0.9)

    # Panel b: Target coverage deviation & Endodermis coverage gap (legend placed cleanly BELOW panel b with ample space above c!)
    ax_b1 = fig.add_subplot(gs_r2[0, 0])
    ax_b2 = fig.add_subplot(gs_r2[0, 1])
    panel_tag(ax_b1, "b", x=-0.26, y=1.10)

    y_rows = np.arange(5)[::-1]
    row_names = [STUDY_SHORT[s] for s in STUDIES] + ["4-study mean"]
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
        ax_b1.plot([av, bv], [y_i + 0.16, y_i], color="#9ca3af", linewidth=1.6, zorder=2)
    ax_b1.scatter(a_devs, y_rows + 0.16, color=STATE_COLORS["A"], marker="^", s=32, zorder=4, label="In-domain scaling")
    ax_b1.scatter(b_devs, y_rows, color=STATE_COLORS["B"], marker="s", s=30, zorder=4, label="Held-out-study scaling")
    ax_b1.scatter(u_devs, y_rows - 0.16, color=STATE_COLORS["U"], marker="o", s=28, zorder=5, label="Uncalibrated (held-out cutoff)")
    ax_b1.axvline(0.0, color="#111827", linestyle=":", linewidth=0.8)
    ax_b1.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_b1.set_yticks(y_rows)
    ax_b1.set_yticklabels(row_names, fontsize=8.0)
    ax_b1.set_xlim(-0.5, 14.5)
    ax_b1.set_xlabel("|Coverage − 90%| (pp)", fontsize=8.2)
    ax_b1.set_title("Target coverage deviation", fontsize=8.4)
    ax_b1.grid(axis="x")

    for y_i, av, bv in zip(y_rows, a_gaps, b_gaps):
        ax_b2.plot([av, bv], [y_i + 0.16, y_i], color="#9ca3af", linewidth=1.6, zorder=2)
    ax_b2.scatter(a_gaps, y_rows + 0.16, color=STATE_COLORS["A"], marker="^", s=32, zorder=4)
    ax_b2.scatter(b_gaps, y_rows, color=STATE_COLORS["B"], marker="s", s=30, zorder=4)
    ax_b2.scatter(u_gaps, y_rows - 0.16, color=STATE_COLORS["U"], marker="o", s=28, zorder=5)
    ax_b2.axvline(0.0, color="#111827", linestyle=":", linewidth=0.8)
    ax_b2.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_b2.set_yticks(y_rows)
    ax_b2.set_yticklabels(row_names, fontsize=8.0)
    ax_b2.set_xlim(-13.5, 15.0)
    ax_b2.set_xlabel("Endodermis − overall acceptance (pp)", fontsize=8.2)
    ax_b2.set_title("Endodermis coverage gap", fontsize=8.4)
    ax_b2.grid(axis="x")

    handles_b, labels_b = ax_b1.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="center", bbox_to_anchor=(0.5, 0.348), ncol=3, frameon=False, fontsize=8.0, handletextpad=0.25, columnspacing=0.9)

    # Panel c: Centered across row 3 with zero internal jargon (Endodermis acceptance, Endodermis recall, Outside-set acceptance)
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], width_ratios=[0.12, 0.76, 0.12])
    ax_c = fig.add_subplot(gs_r3[0, 1])
    panel_tag(ax_c, "c", x=-0.16, y=1.08)
    out_mlp = filter_rows(out_rows, 12, "outside mlp_20261222", model="mlp_20261222")
    out_map = {(r["study"], r["state"]): float(r["c"]) for r in out_mlp}
    x_st = np.arange(len(STUDIES))
    w_c = 0.24
    c_endo_b = [float(sel_map[(s, "mlp_20261222", "B", "locked")]["C_endo"]) for s in STUDIES]
    r_endo_b = [float(sel_map[(s, "mlp_20261222", "B", "locked")]["R_endo"]) for s in STUDIES]
    lower_b = [float(sel_map[(s, "mlp_20261222", "B", "locked")]["lower"]) for s in STUDIES]
    out_b = [out_map[(s, "B")] for s in STUDIES]
    out_a = [out_map[(s, "A")] for s in STUDIES]

    ax_c.bar(x_st - w_c, c_endo_b, width=w_c, color="#009e73", label="Endodermis acceptance (held-out)")
    ax_c.bar(x_st, r_endo_b, width=w_c, color="#56b4e9", label="Endodermis recall (held-out)")
    ax_c.bar(x_st + w_c, out_b, width=w_c, color="#cc79a7", alpha=0.85, label="Outside-set acceptance (held-out)")
    ax_c.scatter(x_st - w_c, lower_b, marker="_", s=110, color="#111827", linewidth=2.2, zorder=5, label="Endodermis acceptance lower bound")
    ax_c.scatter(x_st + w_c, out_a, marker="^", s=30, color="#e69f00", edgecolor="#111827", linewidth=0.4, zorder=5, label="Outside-set acceptance (in-domain)")
    ax_c.set_xticks(x_st)
    ax_c.set_xticklabels([STUDY_SHORT[s] for s in STUDIES], fontsize=8.0)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_ylabel("Proportion", fontsize=8.2)
    ax_c.set_xlabel("Held-out study", fontsize=8.2)
    ax_c.set_title("Endodermis recall and outside-set acceptance", fontsize=8.4)
    ax_c.grid(axis="y")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, -0.26), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.9, handlelength=1.1)

    digests = save_deterministic_figure(fig, "figS7_selective_transfer")

    # Supplementary Figure S6: Threshold transfer vs equal-budget swaps
    fig_s6, ax_d = plt.subplots(figsize=(5.40, 3.85))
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
    ax_d.bar(x_d - w_d / 2, lock_hits, width=w_d, color="#009e73", label="Cutoff shift: Endodermis hits")
    ax_d.bar(x_d - w_d / 2, lock_other_ok, bottom=lock_hits, width=w_d, color="#56b4e9", label="Cutoff shift: other hits")
    ax_d.bar(x_d - w_d / 2, lock_errs, bottom=np.array(lock_hits) + np.array(lock_other_ok), width=w_d, color="#d55e00", alpha=0.85, label="Cutoff shift: errors")
    ax_d.bar(x_d + w_d / 2, b90_mlp, width=w_d, color=MODEL_COLORS["mlp_20261222"], label="Equal-budget swaps: ResidualMLP")
    ax_d.scatter(x_d + w_d / 2 - 0.06, b90_lgb, marker="D", s=26, color=MODEL_COLORS["lgbm"], edgecolor="#111827", linewidth=0.45, zorder=5, label="Equal-budget swaps: LightGBM")
    ax_d.scatter(x_d + w_d / 2 + 0.06, b90_lr, marker="o", s=26, color=MODEL_COLORS["logreg"], edgecolor="#111827", linewidth=0.45, zorder=5, label="Equal-budget swaps: LogReg")
    for idx, val in enumerate(b90_mlp):
        ax_d.text(x_d[idx] + w_d + 0.04, val + 25, f"{val}", ha="left", va="center", fontsize=8.0, fontweight="bold")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([STUDY_SHORT[s] for s in STUDIES], fontsize=8.0)
    ax_d.set_xlim(-0.55, 3.65)
    ax_d.set_ylim(0, 1600)
    ax_d.set_ylabel("Cells transferred or swapped", fontsize=8.2)
    ax_d.set_xlabel("Held-out study", fontsize=8.2)
    ax_d.set_title("Threshold-transfer shifts vs. 90% equal-budget swaps", fontsize=8.6)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.7, handlelength=1.1)

    digests.update(save_deterministic_figure(fig_s6, "figS6_threshold_switches"))
    return digests


def make_figS8() -> dict[str, str]:
    """Fig S8: K=4 leave-one-tissue OOD rejection — matched and locked scores."""
    crit_rows = read_csv("results/v2/ood_criteria.csv", 8)
    dual_rows = read_csv("results/v2/ood_dual_matrix.csv", 72)
    grid_rows = read_csv("results/v2/ood_distance_grid_means.csv", 312)
    axis_rows = read_csv("results/v2/ood_scores_by_axis.csv", 936)
    sub_rows = read_csv("results/v2/ood_subgroups_4plus2.csv", 1080)

    crit_map = {(r["model"], r["budget"]): r for r in crit_rows}
    dual_map = {(r["model"], r["score"]): r for r in dual_rows}

    fig = plt.figure(figsize=(7.20, 8.65))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[0.96, 1.04], hspace=0.68, wspace=0.70)

    # Panel a: Pre-specified dual-gate gains — consistent model colors, no "arch. ctrl" or "< +10 pp criterion"
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.42, y=1.09)
    gate_specs = [
        ("mlp11", "5", "ResidualMLP 5+5", MODEL_COLORS["mlp11"]),
        ("mlp11", "8", "ResidualMLP 8+2", MODEL_COLORS["mlp11"]),
        ("mlp16", "5", "Two-layer MLP 5+5", MODEL_COLORS["mlp16"]),
        ("mlp16", "8", "Two-layer MLP 8+2", MODEL_COLORS["mlp16"]),
        ("logreg", "5", "LogReg 5+5", MODEL_COLORS["logreg"]),
        ("lightgbm", "5", "LightGBM 5+5", MODEL_COLORS["lightgbm"]),
    ]
    y_g = np.arange(len(gate_specs))[::-1]
    means_g = [float(crit_map[(m, b)]["unknown_reduction_pp"]) for m, b, _, _ in gate_specs]
    cols_g = [c for _, _, _, c in gate_specs]
    ax_a.barh(y_g, means_g, height=0.52, color=cols_g, alpha=0.86, edgecolor="#111827", linewidth=0.45)
    for idx, (m, b, _, _) in enumerate(gate_specs):
        r = crit_map[(m, b)]
        st_pts = [float(r[s]) for s in STUDIES]
        ax_a.scatter(st_pts, np.full(4, y_g[idx] - 0.18), s=15, color="#111827", facecolor="white", linewidth=0.8, zorder=4)
        val = float(r["unknown_reduction_pp"])
        if val >= 0:
            ax_a.text(val + 0.4, y_g[idx] + 0.10, f"{val:+.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#111827")
        else:
            ax_a.text(val - 0.4, y_g[idx] + 0.10, f"{val:+.1f}", va="center", ha="right", fontsize=8.0, fontweight="bold", color="#111827")
    ax_a.axvline(10.0, color="#a43c00", linestyle="--", linewidth=1.1, label="+10 pp criterion")
    ax_a.axvline(0.0, color="#6b7280", linestyle=":", linewidth=0.8)
    ax_a.set_yticks(y_g)
    ax_a.set_yticklabels([lbl for _, _, lbl, _ in gate_specs], fontsize=8.0)
    ax_a.set_xlim(-9.8, 12.2)
    ax_a.set_xticks([-10, -5, 0, 5, 10])
    ax_a.set_xlabel("Matched-90% gain vs. MSP (pp)", fontsize=8.2)
    ax_a.set_title("Dual-gate rejection gain", fontsize=8.4)
    ax_a.grid(axis="x")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=8.0, frameon=False)

    # Panel b: Dual-convention rejection — fixed per-model colors (solid = Matched 90%, hatched light = Locked deployment), wide wspace!
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.42, y=1.09)
    scorer_specs = [
        ("mlp11", "msp_b", "MLP MSP"),
        ("mlp11", "mlp_l2_gate8", "MLP L2 8+2"),
        ("mlp11", "mahal_mlp", "MLP Mahal."),
        ("logreg", "msp_b", "LogReg MSP"),
        ("lightgbm", "msp_b", "LGBM MSP"),
        ("lightgbm", "max_logit", "LGBM max-logit"),
    ]
    y_sc = np.arange(len(scorer_specs))[::-1]
    h_b = 0.34
    m_rej = [100.0 * float(dual_map[(m, s)]["root_matched"]) for m, s, _ in scorer_specs]
    d_rej = [100.0 * float(dual_map[(m, s)]["root_deployed"]) for m, s, _ in scorer_specs]
    for idx, ((m, _, _), mv, dv) in enumerate(zip(scorer_specs, m_rej, d_rej)):
        col = MODEL_COLORS[m]
        lcol = MODEL_LIGHT[m]
        ax_b.barh(y_sc[idx] + h_b / 2, mv, height=h_b, color=col, edgecolor="#111827", linewidth=0.4)
        ax_b.barh(y_sc[idx] - h_b / 2, dv, height=h_b, color=lcol, edgecolor="#111827", linewidth=0.4, hatch="///")
        ax_b.text(max(mv, dv) + 1.8, y_sc[idx], f"{mv:.1f} / {dv:.1f}%", va="center", ha="left", fontsize=8.0)
    # Neutral legend patches for convention
    p_mat = mpatches.Patch(facecolor="#4b5563", edgecolor="#111827", linewidth=0.4, label="Matched 90%")
    p_dep = mpatches.Patch(facecolor="#d1d5db", edgecolor="#111827", linewidth=0.4, hatch="///", label="Deployed")
    ax_b.set_yticks(y_sc)
    ax_b.set_yticklabels([lbl for _, _, lbl in scorer_specs], fontsize=8.0)
    ax_b.set_xlim(0, 96)
    ax_b.set_xticks([0, 25, 50, 75])
    ax_b.set_xlabel("Unseen-tissue rejection (%)", fontsize=8.2)
    ax_b.set_title("Matched vs. deployed rejection", fontsize=8.4)
    ax_b.grid(axis="x")
    ax_b.legend(handles=[p_mat, p_dep], loc="upper center", bbox_to_anchor=(0.46, -0.22), ncol=2, fontsize=8.0, frameon=False)

    # Panel c: 2x2 embedding x normalization — spacious x-tick labels, fixed MLP blue palette
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.26, y=1.09)
    grid_sub = [r for r in grid_rows if r["model"] == "mlp11" and r["axis"] == "study_mean" and r["value"] == "all"]
    g_map = {(r["view"], r["budget"]): r for r in grid_sub}
    views = [("mlp_l2", "128D\nL2"), ("mlp_raw", "128D\nRaw"), ("pca_l2", "PCA50\nL2"), ("pca_raw", "PCA50\nRaw")]
    x_v = np.arange(len(views)) * 1.15
    w_v = 0.21
    bars_cfg = [
        ("8", "matched_unknown_reject", "8+2 Matched", MODEL_COLORS["mlp11"], None),
        ("8", "deployed_unknown_reject", "8+2 Deployed", MODEL_LIGHT["mlp11"], "///"),
        ("0", "matched_unknown_reject", "kNN Matched", "#374151", None),
        ("0", "deployed_unknown_reject", "kNN Deployed", "#9ca3af", "///"),
    ]
    for b_i, (bud, col_k, lbl, col_h, hch) in enumerate(bars_cfg):
        vals = [100.0 * float(g_map[(vk, bud)][col_k]) for vk, _ in views]
        ax_c.bar(x_v + (b_i - 1.5) * w_v, vals, width=w_v, color=col_h, alpha=0.90, edgecolor="#111827", linewidth=0.4, hatch=hch, label=lbl)
    ax_c.axhline(100 * float(dual_map[("mlp11", "msp_b")]["root_matched"]), color="#111827", linestyle="--", linewidth=0.9, label="MLP MSP baseline")
    ax_c.set_xticks(x_v)
    ax_c.set_xticklabels([vl for _, vl in views], fontsize=8.0)
    ax_c.set_ylim(0, 46)
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.set_ylabel("Unseen-tissue rejection (%)", fontsize=8.2)
    ax_c.set_title("Embedding and normalization grid", fontsize=8.4)
    ax_c.grid(axis="y")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6, handlelength=1.0)

    # Panel d: Per-tissue & subgroup rejection
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.26, y=1.09)
    held_map = {(r["model"], r["score"], r["value"]): r for r in axis_rows if r["axis"] == "held"}
    sub_map = {(r["model"], r["score"], r["subset"]): r for r in sub_rows if r["study"] == "mean"}
    cats = [*CLASSES, "Non-cap (4)", "Root cap (2)"]
    cat_short = ["Col", "Cor", "End", "Epi", "LRC", "Ste", "Non-cap", "Root cap"]
    x_t = np.arange(len(cats))
    w_t = 0.27
    for s_i, (mod, sc, lbl, col_h) in enumerate(
        (
            ("mlp11", "msp_b", "ResidualMLP MSP", MODEL_COLORS["mlp11"]),
            ("mlp11", "mlp_l2_gate8", "ResidualMLP 8+2", MODEL_LIGHT["mlp11"]),
            ("lightgbm", "max_logit", "LightGBM max-logit", MODEL_COLORS["lightgbm"]),
        )
    ):
        vals = [100.0 * float(held_map[(mod, sc, c)]["matched_unknown_reject"]) for c in CLASSES]
        vals.append(100.0 * float(sub_map[(mod, sc, "separate_four")]["matched_unknown_reject"]))
        vals.append(100.0 * float(sub_map[(mod, sc, "near_pair")]["matched_unknown_reject"]))
        ax_d.bar(x_t + (s_i - 1) * w_t, vals, width=w_t, color=col_h, alpha=0.90, edgecolor="#111827", linewidth=0.35, label=lbl)
    ax_d.axvline(5.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_d.set_xticks(x_t)
    ax_d.set_xticklabels(cat_short, fontsize=8.0, rotation=32, ha="right")
    ax_d.set_ylim(0, 95)
    ax_d.set_ylabel("Matched-90% rejection (%)", fontsize=8.2)
    ax_d.set_title("Rejection by held-out tissue", fontsize=8.4)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6, handlelength=1.0)

    return save_deterministic_figure(fig, "figS8_ood_rejection_benchmark")


def make_figS9() -> dict[str, str]:
    """Fig S9: Permutations & leaf controls (a), leaf library depth (b), SPLIT relative vs target-UMI thinning (c),
    and Label concordance with scPlantDB + non-overlapping +10 line in FACS retraining (d).
    """
    dual_rows = read_csv("results/v2/ood_dual_matrix.csv", 72)
    leaf_rows = read_csv("results/v2/leaf_library_confounding.csv")
    thin_rows = read_csv("results/v2/umi_thinning_summary.csv", 192)
    p442_rows = read_csv("results/v2/umi_thinning_pooled442.csv", 32)
    agr_rows = read_csv("results/v2/label_source_agreement.csv", 111)
    sens_rows = read_csv("results/v2/label_ood_sensitivity.csv", 30)

    dual_map = {(r["model"], r["score"]): r for r in dual_rows}

    fig = plt.figure(figsize=(7.55, 9.15))
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.08, 1.12], hspace=0.69, wspace=0.48)

    # Panel a: Permutations & GSE167135 leaf controls
    ax_a = fig.add_subplot(outer[0, 0])
    panel_tag(ax_a, "a", x=-0.22, y=1.08)
    conds = [
        ("root", "Root"),
        ("joint", "Swaps"),
        ("column", "Gene shuffle"),
        ("cell", "Cell shuffle"),
        ("Mesophyll", "Mesophyll"),
        ("Leaf guard cell", "Guard cells"),
    ]
    x_c = np.arange(len(conds))
    w_c = 0.21
    series_a = [
        ("mlp11", "msp_b", "ResidualMLP MSP", MODEL_COLORS["mlp11"]),
        ("lightgbm", "msp_b", "LightGBM MSP", MODEL_LIGHT["lightgbm"]),
        ("lightgbm", "max_logit", "LightGBM max-logit", MODEL_COLORS["lightgbm"]),
        ("mlp11", "detected", "Detected AGIs", "#6e7781"),
    ]
    for s_i, (mod, sc, lbl, col_h) in enumerate(series_a):
        r = dual_map[(mod, sc)]
        dep_vals = [100.0 * float(r[f"{ck}_deployed"]) for ck, _ in conds]
        mat_vals = [100.0 * float(r[f"{ck}_matched"]) for ck, _ in conds]
        pos = x_c + (s_i - 1.5) * w_c
        ax_a.bar(pos, dep_vals, width=w_c, color=col_h, alpha=0.90, edgecolor="#111827", linewidth=0.35, label=lbl)
        ax_a.scatter(pos, mat_vals, marker="o", s=12, facecolor="white", edgecolor="#111827", linewidth=0.7, zorder=4)
    ax_a.axvline(3.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax_a.set_xticks(x_c)
    ax_a.set_xticklabels([cl for _, cl in conds], fontsize=8.0, rotation=40, ha="right", rotation_mode="anchor")
    ax_a.set_ylim(0, 108)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Rejection (%)", fontsize=8.2)
    ax_a.set_title("Permutations and leaf controls", fontsize=8.4)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.29), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6, handlelength=0.9)

    # Panel b: Guard cells & mesophyll by library
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.60)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])
    panel_tag(ax_b1, "b", x=-0.22, y=1.22)
    leaf_map = {(r["model"], r["score"], r["control"], r["library"]): r for r in leaf_rows}

    def library_labels(control):
        entries = []
        for i, lib in enumerate(sorted({r["library"] for r in leaf_rows})):
            r = leaf_map[("mlp11", "detected", control, lib)]
            count = float(r["umi_median"])
            name = r["reporter"].replace("_rep", "-")
            entries.append((lib, f"{name}\n({count:,.0f})"))
        return entries

    libs_guard = library_labels("Leaf guard cell")
    libs_meso = library_labels("Mesophyll")
    x_l = np.arange(4)
    w_l = 0.25
    b_series = [
        ("mlp11", "detected", "Detected AGIs", "#6e7781"),
        ("mlp11", "msp_b", "MLP MSP", MODEL_COLORS["mlp11"]),
        ("lightgbm", "max_logit", "LGBM max-logit", MODEL_COLORS["lightgbm"]),
    ]
    for ax_sub, ctrl, lib_list, sub_title in (
        (ax_b1, "Leaf guard cell", libs_guard, "Leaf guard cells by library"),
        (ax_b2, "Mesophyll", libs_meso, "Leaf mesophyll by library"),
    ):
        for s_i, (mod, sc, lbl, col_h) in enumerate(b_series):
            vals = [100.0 * float(leaf_map[(mod, sc, ctrl, lk)]["deployed_unknown_reject"]) for lk, _ in lib_list]
            ax_sub.bar(x_l + (s_i - 1) * w_l, vals, width=w_l, color=col_h, alpha=0.90, edgecolor="#111827", linewidth=0.35, label=lbl if ctrl == "Mesophyll" else None)
        ax_sub.set_xticks(x_l)
        ax_sub.set_xticklabels([ll for _, ll in lib_list], fontsize=8.0)
        ax_sub.set_ylim(0, 108)
        ax_sub.set_yticks([0, 50, 100])
        ax_sub.set_ylabel("Deployed (%)", fontsize=8.0)
        ax_sub.set_title(sub_title, fontsize=8.2)
        ax_sub.grid(axis="y")
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.46), ncol=3, fontsize=8.0, frameon=False, columnspacing=0.45, handlelength=0.85)

    # Panel c: SPLIT INTO TWO SUB-PANELS (c1: Relative binomial thinning %; c2: Target leaf UMI depth + TMMp mesophyll)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], width_ratios=[1.12, 1.0], wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)
    panel_tag(ax_c1, "c", x=-0.34, y=1.08)

    thin_map = {(r["model"], r["score"], r["scope"], r["level"]): r for r in thin_rows}
    p442_map = {(r["model"], r["score"], r["scope"]): r for r in p442_rows}
    rel_levels = [("p100", "100%"), ("p050", "50%"), ("p025", "25%"), ("p010", "10%")]
    targets = read_json("results/manuscript/thinning_targets.json")
    abs_levels = [(key, f"{targets[key]:,}") for key in ("ATML1p", "TMMp", "p442")]

    def get_vals(mod: str, sc: str, scope: str, lvls: list[tuple[str, str]]) -> list[float]:
        out = []
        for lk, _ in lvls:
            if lk == "p442":
                out.append(100.0 * float(p442_map[(mod, sc, scope)]["rejection"]))
            else:
                out.append(100.0 * float(thin_map[(mod, sc, scope, lk)]["rejection"]))
        return out

    cfg_c = [
        ("lightgbm", "max_logit", "all", "s", MODEL_COLORS["lightgbm"], "-", "LGBM (all)"),
        ("lightgbm", "max_logit", "retained", "o", MODEL_COLORS["lightgbm"], "--", "LGBM (QC ≥ 200)"),
        ("mlp11", "msp_b", "all", "^", MODEL_COLORS["mlp11"], "-", "MLP (all)"),
        ("mlp11", "msp_b", "retained", "v", MODEL_COLORS["mlp11"], "--", "MLP (QC ≥ 200)"),
    ]
    x_rel = np.arange(len(rel_levels))
    x_abs = np.arange(len(abs_levels))
    for mod, sc, scope, mk, col_h, ls, lbl in cfg_c:
        ax_c1.plot(x_rel, get_vals(mod, sc, scope, rel_levels), marker=mk, markersize=4.8, color=col_h, linestyle=ls, label=lbl)
        ax_c2.scatter(x_abs, get_vals(mod, sc, scope, abs_levels), marker=mk, s=28, color=col_h, edgecolor="#111827", linewidth=0.45, zorder=5)

    tmmp_leaf_rej = 100.0 * float(thin_map[("lightgbm", "max_logit", "all", "TMMp")]["leaf_rejection"])
    h_star = ax_c2.scatter([1], [tmmp_leaf_rej], marker="*", s=100, color="#991b1b", zorder=6, label="Leaf meso. (TMMp)")

    ax_c1.set_xticks(x_rel)
    ax_c1.set_xticklabels([ll for _, ll in rel_levels], fontsize=8.0, rotation=35, ha="right")
    ax_c1.set_ylim(0, 108)
    ax_c1.set_ylabel("Deployed rejection (%)", fontsize=8.2)
    ax_c1.set_xlabel("Relative UMI", fontsize=8.0)
    ax_c1.set_title("Relative thinning", fontsize=8.1)
    ax_c1.grid(True)

    ax_c2.set_xticks(x_abs)
    ax_c2.set_xticklabels([ll for _, ll in abs_levels], fontsize=8.0, rotation=35, ha="right")
    ax_c2.set_xlim(-0.45, 2.45)
    plt.setp(ax_c2.get_yticklabels(), visible=False)
    ax_c2.set_xlabel("Target UMI", fontsize=8.0)
    ax_c2.set_title("Matched depth", fontsize=8.1)
    ax_c2.grid(True)

    h1, l1 = ax_c1.get_legend_handles_labels()
    ax_c1.legend(h1 + [h_star], l1 + ["Leaf meso. (TMMp)"], loc="upper center", bbox_to_anchor=(1.02, -0.28), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6, handlelength=1.1)

    # Panel d: Top = "Label concordance with scPlantDB"; Bottom = FACS retraining gain (zero +10 line overlap with numbers!)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], height_ratios=[1.05, 1.15], hspace=0.68)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])
    panel_tag(ax_d1, "d", x=-0.34, y=1.24)

    agr_all = {(r["right"], r["scope"]): r for r in agr_rows if r["study"] == "all" and r["left"] == "scPlantDB"}
    sens_map = {(r["weights"], r["source"], r["model"], r["score"]): r for r in sens_rows}

    conc_items = [
        ("CellBlaster", 100.0 * float(agr_all[("CellBlaster", "six")]["agreement"]), float(agr_all[("CellBlaster", "six")]["kappa"]), "#6e7781"),
        ("Shahan 2022", 100.0 * float(agr_all[("Shahan", "six")]["agreement"]), float(agr_all[("Shahan", "six")]["kappa"]), "#0072b2"),
        ("FACS ref.", 100.0 * float(agr_all[("bulk", "six")]["agreement"]), float(agr_all[("bulk", "six")]["kappa"]), "#009e73"),
    ]
    y_d1 = np.arange(len(conc_items))[::-1]
    ax_d1.barh(y_d1, [x[1] for x in conc_items], height=0.58, color=[x[3] for x in conc_items], alpha=0.88, edgecolor="#111827", linewidth=0.4)
    for yi, (_, ag, kp, _) in zip(y_d1, conc_items):
        ax_d1.text(ag + 2.5, yi, f"{ag:.1f}% (κ={kp:.3f})", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax_d1.set_yticks(y_d1)
    ax_d1.set_yticklabels([x[0] for x in conc_items], fontsize=8.0)
    ax_d1.set_xlim(0, 224)
    ax_d1.set_xticks([0, 50, 100])
    ax_d1.set_xlabel("Agreement (%)", fontsize=8.0)
    ax_d1.set_title("Label concordance with scPlantDB", fontsize=8.2)
    ax_d1.grid(axis="x")

    r_mlp5 = sens_map[("retrained", "bulk", "mlp11", "mlp_l2_gate5")]
    r_mlp8 = sens_map[("retrained", "bulk", "mlp11", "mlp_l2_gate8")]
    r_lgbm = sens_map[("retrained", "bulk", "lightgbm", "max_logit")]
    # Keep the deployment deviations separate from the matched gains.
    gain_items = [
        (f"MLP 5+5\n(MAD {float(r_mlp5['deploy_mad_pp']):.1f})", float(r_mlp5["matched_unknown_reject_delta_pp"]), MODEL_LIGHT["mlp11"]),
        (f"MLP 8+2\n(MAD {float(r_mlp8['deploy_mad_pp']):.1f})", float(r_mlp8["matched_unknown_reject_delta_pp"]), MODEL_COLORS["mlp11"]),
        (f"LGBM\n(MAD {float(r_lgbm['deploy_mad_pp']):.1f})", float(r_lgbm["matched_unknown_reject_delta_pp"]), MODEL_COLORS["lightgbm"]),
    ]
    y_d2 = np.arange(len(gain_items))[::-1]
    ax_d2.barh(y_d2, [x[1] for x in gain_items], height=0.58, color=[x[2] for x in gain_items], alpha=0.88, edgecolor="#111827", linewidth=0.4)
    ax_d2.axvline(10.0, color="#a43c00", linestyle="--", linewidth=1.0)
    for yi, (_, gn, _) in zip(y_d2, gain_items):
        ax_d2.text(gn + 0.5, yi, f"+{gn:.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#111827")
    ax_d2.set_yticks(y_d2)
    ax_d2.set_yticklabels([x[0] for x in gain_items], fontsize=8.0)
    ax_d2.set_xlim(0, 21.0)
    ax_d2.set_xticks([0, 5, 10, 15, 20])
    ax_d2.set_xlabel("Matched-90% OOD gain (pp)", fontsize=8.0)
    ax_d2.set_title("FACS-retrained OOD gain", fontsize=8.2)
    ax_d2.grid(axis="x")

    return save_deterministic_figure(fig, "figS9_controls_depth_labels")


def make_fig4() -> dict[str, str]:
    """Figure 4. Paired gains, two orders of substitution and closed-set Macro-F1."""
    dec = read_json("results/k9/decision.json")
    a1 = read_json("preregistration/amendment1/amendment1_check.json")
    rot_rows = read_csv("results/k9/rotations.csv")
    closed_rows = read_csv("results/k9/closed.csv")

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
    require(abs(tot_gain - float(dec["rejection_improvement_pp"])) < 1e-6, "Fig 6 K9 total gain mismatch")
    require(abs(o1_sco - float(a1["difference_pp"])) < 1e-6, "Fig 6 K9 Amendment 1 mismatch")

    fig = plt.figure(figsize=(7.25, 7.55))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.00], hspace=0.62)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.05, 1.0], wspace=0.44)

    # Panel a: Per-study paired gains — numeric labels placed INSIDE bars (crisp white bold) so +8.6 never touches x=10 line!
    ax_a = fig.add_subplot(gs_top[0, 0])
    panel_tag(ax_a, "a", x=-0.28, y=1.08)
    y_s = np.arange(len(S_NEW) + 1)[::-1]
    labels_a = [f"{STUDY_SHORT[s]}" for s in S_NEW] + ["5-study mean"]
    vals_a = [ps_tot[s] for s in S_NEW] + [tot_gain]
    cols_a = [MODEL_COLORS["lightgbm"]] * len(S_NEW) + ["#9a3412"]
    ax_a.barh(y_s, vals_a, height=0.56, color=cols_a, alpha=0.88, edgecolor="#111827", linewidth=0.45)
    for idx, s in enumerate(S_NEW):
        pts = [rot_map[("lightgbm:max_logit", s, h)] - rot_map[("mlp11:msp_b", s, h)] for h in sorted(held_by_study[s])]
        ax_a.scatter(pts, np.full(len(pts), y_s[idx] - 0.22), s=15, color="#111827", facecolor="white", linewidth=0.8, zorder=5)
        ax_a.text(
            vals_a[idx] - 0.7,
            y_s[idx] + 0.04,
            f"+{vals_a[idx]:.1f}",
            va="center",
            ha="right",
            fontsize=8.0,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "square,pad=0.05", "facecolor": cols_a[idx], "edgecolor": "none"},
            zorder=7,
        )
    ax_a.text(
        tot_gain - 0.7,
        y_s[-1],
        f"+{tot_gain:.1f}",
        va="center",
        ha="right",
        fontsize=8.0,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "square,pad=0.05", "facecolor": cols_a[-1], "edgecolor": "none"},
        zorder=7,
    )
    ax_a.axvline(10.0, color="#a43c00", linestyle="--", linewidth=1.05, label="+10 pp threshold")
    ax_a.axvline(0.0, color="#6b7280", linestyle=":", linewidth=0.8)
    ax_a.axhline(0.5, color="#d1d5db", linestyle="--", linewidth=0.7)
    ax_a.set_yticks(y_s)
    ax_a.set_yticklabels(labels_a, fontsize=8.0)
    ax_a.set_xlim(-7.5, 39.5)
    ax_a.set_xticks([0, 10, 20, 30])
    ax_a.set_xlabel("Matched-90% rejection gain (pp)", fontsize=8.2)
    ax_a.set_title("Per-study paired rejection gain", fontsize=8.4)
    ax_a.grid(axis="x")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=8.0, frameon=False)

    # Panel b: Two-order decomposition
    ax_b = fig.add_subplot(gs_top[0, 1])
    panel_tag(ax_b, "b", x=-0.28, y=1.08)
    y_dec = np.array([1.2, 0.2])
    ax_b.barh(y_dec[0], o1_mod, height=0.42, color=MODEL_COLORS["lightgbm"], edgecolor="#111827", linewidth=0.45, label="Model shift (LGBM vs. MLP)")
    ax_b.barh(y_dec[0], o1_sco, left=o1_mod, height=0.42, color="#56b4e9", edgecolor="#111827", linewidth=0.45, label="Score shift (max-logit vs. MSP)")
    ax_b.barh(y_dec[1], o2_sco, height=0.42, color="#56b4e9", edgecolor="#111827", linewidth=0.45)
    ax_b.barh(y_dec[1], o2_mod, left=o2_sco, height=0.42, color=MODEL_COLORS["lightgbm"], edgecolor="#111827", linewidth=0.45)

    ax_b.text(o1_mod / 2, y_dec[0], f"+{o1_mod:.1f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
    ax_b.text(o1_mod + o1_sco / 2, y_dec[0], f"+{o1_sco:.1f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111827")
    ax_b.text(0.25, y_dec[1] + 0.29, f"+{o2_sco:.1f}", ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#005580")
    ax_b.text(o2_sco + o2_mod / 2, y_dec[1], f"+{o2_mod:.1f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
    for yi in y_dec:
        ax_b.text(tot_gain + 0.5, yi, f"= +{tot_gain:.1f}", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#111827")

    ax_b.set_yticks(y_dec)
    ax_b.set_yticklabels(["Order 1:\nModel → Score", "Order 2:\nScore → Model"], fontsize=8.0)
    ax_b.set_ylim(-0.35, 1.85)
    ax_b.set_xlim(0, 24.5)
    ax_b.set_xticks([0, 5, 10, 15, 20])
    ax_b.set_xlabel("Matched-90% rejection gain (pp)", fontsize=8.2)
    ax_b.set_title("Two-order gain decomposition", fontsize=8.4)
    ax_b.grid(axis="x")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, fontsize=8.0, frameon=False)

    # Panel c: Nine-study closed-set LODO Macro-F1 (PURE dot plot, NO stem lines from truncated y-axis!)
    ax_c = fig.add_subplot(outer[1])
    panel_tag(ax_c, "c", x=-0.08, y=1.08)
    cl_map = {(r["study"], r["model"]): r for r in closed_rows if r["stratum"] == "all"}
    x_k9 = np.arange(len(ALL_K9))
    offs_c = (-0.20, 0.0, 0.20)
    for m_i, (mk, ml, mk_sym) in enumerate(
        (
            ("mlp11", "ResidualMLP", "s"),
            ("lightgbm", "LightGBM", "o"),
            ("logreg", "LogReg", "^"),
        )
    ):
        col_h = MODEL_COLORS[mk]
        f1s = [float(cl_map[(s, mk)]["macro_F1"]) for s in ALL_K9]
        pos = x_k9 + offs_c[m_i]
        ax_c.scatter(pos, f1s, marker=mk_sym, s=38, color=col_h, edgecolor="#111827", linewidth=0.45, label=ml, zorder=4)
        jb_pres = float(cl_map[("SRP166333", mk)]["macro_F1_present"])
        ax_c.scatter(
            [4 + offs_c[m_i]],
            [jb_pres],
            marker="D",
            s=32,
            facecolor="white",
            edgecolor=col_h,
            linewidth=1.15,
            zorder=5,
            label="4-present-class F1 (Jean-Baptiste)" if m_i == 0 else None,
        )

    ax_c.axvline(3.5, color="#6b7280", linestyle="--", linewidth=0.9)
    ax_c.text(1.5, 1.005, "Diagnostic cohort (4 studies)", ha="center", va="top", fontsize=8.0, color="#374151")
    ax_c.text(6.0, 1.005, "Expansion cohort (5 studies)", ha="center", va="top", fontsize=8.0, color="#374151")
    ax_c.set_xticks(x_k9)
    ax_c.set_xticklabels([STUDY_SHORT[s] for s in ALL_K9], fontsize=8.0, rotation=32, ha="right", rotation_mode="anchor")
    ax_c.set_ylim(0.60, 1.03)
    ax_c.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_c.set_ylabel("Closed-set LODO Macro-F1", fontsize=8.2)
    ax_c.set_xlabel("Held-out study", fontsize=8.2)
    ax_c.set_title("Nine-study closed-set LODO Macro-F1", fontsize=8.6)
    ax_c.grid(axis="y")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, -0.39), ncol=4, fontsize=8.0, frameon=False, columnspacing=0.8, handletextpad=0.25)

    return save_deterministic_figure(fig, "fig4_k9_validation")


def make_figS10_ig_ablation() -> dict[str, str]:
    """Supplementary Fig S10: IG convergence & single-panel ablations."""
    zero_rows = read_csv("results/v2/ig_zero_residuals.csv", 60)
    path_rows = read_csv("results/v2/ig_real_path_residuals.csv", 20)
    stab_rows = read_csv("results/v2/ig_ranking_stability.csv", 56)
    hvg33_rows = read_csv("results/v2/ablation_hvg_hits_33splits.csv", 33)
    bcd_rows = read_csv("results/v2/ablation_single_bcd.csv", 63)
    a1_rows = read_csv("results/v2/ablation_a1_hvg_matched.csv", 42)
    seed_rows = read_csv("results/v2/ablation_mlp_3seed.csv", 21)

    fig = plt.figure(figsize=(7.30, 8.45))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.04, 1.06], hspace=0.66, wspace=0.48)

    # Panel a: IG relative completeness residual P95 & median
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.34, y=1.09)
    z_map = {(r["model"], r["method"]): r for r in zero_rows if r["study"] == "pooled"}
    p_path = find_one(path_rows, "mlp11 pooled path", model="mlp11", study="pooled", level="path")
    ig_methods = [
        ("64-pt uniform\n(zero, f32)", float(z_map[("mlp11", "uniform64_f32")]["protocol_median"]), float(z_map[("mlp11", "uniform64_f32")]["protocol_p95"])),
        ("t⁴ GL-256\n(native f32)", float(z_map[("mlp11", "power4_gl256_native_endpoints")]["protocol_median"]), float(z_map[("mlp11", "power4_gl256_native_endpoints")]["protocol_p95"])),
        ("t⁴ GL-128\n(zero, f64)", float(z_map[("mlp11", "power4_gl128")]["protocol_median"]), float(z_map[("mlp11", "power4_gl128")]["protocol_p95"])),
        ("t⁴ GL-256\n(zero, f64)", float(z_map[("mlp11", "power4_gl256")]["protocol_median"]), float(z_map[("mlp11", "power4_gl256")]["protocol_p95"])),
        ("t⁴ GL-256\n(real refs)", float(p_path["protocol_median"]), float(p_path["protocol_p95"])),
    ]
    y_ig = np.arange(len(ig_methods))[::-1]
    p95_log = [np.log10(m[2]) for m in ig_methods]
    med_log = [np.log10(m[1]) for m in ig_methods]
    for yi, ml, pl in zip(y_ig, med_log, p95_log):
        ax_a.plot([ml, pl], [yi, yi], color="#4b5563", linewidth=1.6, zorder=3)
    ax_a.scatter(p95_log, y_ig, marker="D", s=34, color="#a43c00", edgecolor="#111827", linewidth=0.4, zorder=5, label="P95 residual")
    ax_a.scatter(med_log, y_ig, marker="o", s=32, color=MODEL_COLORS["mlp11"], edgecolor="#111827", linewidth=0.4, zorder=5, label="Median residual")
    ax_a.axvline(np.log10(0.05), color="#111827", linestyle="--", linewidth=1.0, label="5% threshold")
    ax_a.set_yticks(y_ig)
    ax_a.set_yticklabels([m[0] for m in ig_methods], fontsize=8.0)
    ax_a.set_xlim(-17.4, 1.2)
    ax_a.set_xticks([-15, -10, -5, 0])
    ax_a.set_xticklabels(["10⁻¹⁵", "10⁻¹⁰", "10⁻⁵", "10⁰"], fontsize=8.0)
    ax_a.set_xlabel("Relative completeness residual", fontsize=8.0)
    ax_a.set_title("IG quadrature convergence", fontsize=8.4)
    ax_a.grid(True, axis="both", alpha=0.35)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6)

    # Panel b: Zero vs 50-real-reference ranking concordance (conclusions/numbers moved to caption!)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.22, y=1.09)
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
    ax_b.bar(x_rk - w_rk, rho_vals, width=w_rk, color=MODEL_COLORS["mlp11"], alpha=0.88, edgecolor="#111827", linewidth=0.4, label="Spearman ρ")
    ax_b.bar(x_rk, top_frac, width=w_rk, color="#009e73", alpha=0.88, edgecolor="#111827", linewidth=0.4, label="Top-50 overlap / 50")
    ax_b.bar(x_rk + w_rk, jac_vals, width=w_rk, color="#e69f00", alpha=0.88, edgecolor="#111827", linewidth=0.4, label="Top-50 Jaccard")
    ax_b.set_xticks(x_rk)
    ax_b.set_xticklabels([lbl for _, lbl in rk_types], fontsize=8.0)
    ax_b.set_ylim(0.0, 1.08)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_ylabel("Concordance", fontsize=8.2)
    ax_b.set_title("Zero vs. real-reference stability", fontsize=8.4)
    ax_b.grid(axis="y")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6)

    # Panel c: HVG hits across 33 splits — ONLY 3 panels (Organellar, Ribosomal, Protoplasting; Union removed, zero label overlap!)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.24, y=1.09)
    b_hits = [int(r["organelle_B"]) for r in hvg33_rows]
    c_hits = [int(r["ribosome_C"]) for r in hvg33_rows]
    d_hits = [int(r["protoplasting_D"]) for r in hvg33_rows]
    require(max(b_hits) == 0 and min(d_hits) == 460 and max(d_hits) == 597, "Unexpected B/D HVG hit counts")

    cats_c = [f"{label}\n({len(read_csv('configs/gate4/' + panel + '.csv')):,})"
              for panel, label in [("organelle","Organellar"), ("ribosome","Ribosomal"), ("protoplasting","Protoplast.")]]
    means_c = [float(np.mean(b_hits)), float(np.mean(c_hits)), float(np.mean(d_hits))]
    mins_c = [min(b_hits), min(c_hits), min(d_hits)]
    maxs_c = [max(b_hits), max(c_hits), max(d_hits)]
    x_hc = np.arange(3)
    ax_c.bar(x_hc, means_c, width=0.46, color=["#6e7781", "#0072b2", "#d55e00"], alpha=0.88, edgecolor="#111827", linewidth=0.45)
    for idx, (mn, mx) in enumerate(zip(mins_c, maxs_c)):
        ax_c.plot([idx, idx], [mn, mx], color="#111827", linewidth=1.6, zorder=4)
        lbl_txt = f"0 ({len(b_hits)}/{len(b_hits)})" if idx == 0 else f"{mn}–{mx}"
        ax_c.text(idx, mx + 20, lbl_txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_c.set_xticks(x_hc)
    ax_c.set_xticklabels(cats_c, fontsize=8.0)
    ax_c.set_xlim(-0.62, 2.62)
    ax_c.set_ylim(0, 690)
    ax_c.set_ylabel("Training HVGs replaced", fontsize=8.2)
    ax_c.set_title("HVG overlap by gene panel", fontsize=8.4)
    ax_c.grid(axis="y")

    # Panel d: Single-panel deletions & HVG-matched controls (no conclusion number in legend)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.24, y=1.09)
    a1_hvg = {r["model"]: r for r in a1_rows if r["family"] == "expression_hvg" and r["metric"] == "macro_f1"}
    bcd_f1 = {(r["model"], r["panel"]): r for r in bcd_rows if r["metric"] == "macro_f1"}
    mlp_3s = find_one(seed_rows, "mlp 3-seed delta_pp", metric="macro_f1", field="delta_pp")

    mods_d = [("logreg", "LogReg"), ("mlp", "2-layer\nMLP"), ("lightgbm", "LightGBM")]
    x_md = np.arange(len(mods_d))
    w_md = 0.24
    for p_i, (pan, lbl, col_h) in enumerate((("B", "Organellar", "#6e7781"), ("C", "Ribosomal", "#0072b2"), ("D", "Protoplasting", "#d55e00"))):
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
        ax_d.scatter([xpos], [r_mean_pp], marker="o", s=26, facecolor="white", edgecolor="#111827", linewidth=1.1, zorder=6, label="HVG-matched random" if m_i == 0 else None)

    ax_d.scatter([1 + w_md], [float(mlp_3s["study_mean"])], marker="*", s=74, color="#009e73", edgecolor="#111827", linewidth=0.5, zorder=7, label="3-seed MLP mean")
    ax_d.axhline(0.0, color="#111827", linestyle=":", linewidth=0.9)
    ax_d.set_xticks(x_md)
    ax_d.set_xticklabels([ml for _, ml in mods_d], fontsize=8.0)
    ax_d.set_ylim(-2.95, 1.35)
    ax_d.set_ylabel("LODO Macro-F1 change (pp)", fontsize=8.2)
    ax_d.set_title("Single-panel gene ablations", fontsize=8.4)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.29), ncol=2, fontsize=8.0, frameon=False, columnspacing=0.6, handlelength=0.9)

    return save_deterministic_figure(fig, "figS10_ig_ablation")


def make_figS2() -> dict[str, str]:
    """Supplementary Fig S2: Suberin-panel Endodermis counts across K = 4 studies."""
    sub_rows = filter_rows(read_csv("results/gate0/v12/subgroup.csv", 8), 4, "subgroup >=2", min_detected="2")
    sub_map = {r["study"]: r for r in sub_rows}
    pos_counts = [int(sub_map[s]["positive"]) for s in STUDIES]
    neg_counts = [int(sub_map[s]["negative"]) for s in STUDIES]
    require(pos_counts == [3, 0, 84, 3], f"Unexpected suberin counts: {pos_counts}")

    fig, ax = plt.subplots(figsize=(5.0, 3.25))
    x_d = np.arange(len(STUDIES))
    bars_pos = ax.bar(x_d, pos_counts, width=0.50, color="#009e73", edgecolor="#111827", linewidth=0.5)
    ax.axhline(50, color="#a43c00", linestyle="--", linewidth=1.0, label="50-cell minimum support")
    ax.set_xticks(x_d)
    ax.set_xticklabels([STUDY_SHORT[s] for s in STUDIES], fontsize=8.0)
    ax.set_xlabel("Study", fontsize=8.2)
    ax.set_ylabel("Endodermis cells (≥ 2 of 6 loci)", fontsize=8.2)
    ax.set_ylim(0, 122)
    ax.set_title("Suberin-panel Endodermis counts", fontsize=8.6)
    ax.grid(axis="y")
    for rect, p_val, n_val in zip(bars_pos, pos_counts, neg_counts):
        ax.text(rect.get_x() + rect.get_width() / 2, p_val + 2.5, f"{p_val}\n({n_val:,} neg.)", ha="center", va="bottom", fontsize=8.0, color="#111827")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    return save_deterministic_figure(fig, "figS2_suberin_subgroup")


def make_fig2_and_fig3():
    """Draw tissue-specific transfer and routing from the archived diagnostic tables."""
    table = read_csv("results/gate3/selective.csv")
    use = {r["study"]: r for r in table if r["state"] == "B" and r["policy"] == "locked"
           and r["model"] == "mlp_20261222"}
    labels = ["Ryu", "Denyer", "Zhang", "Wendrich"]
    overall = np.array([float(use[s]["c"]) for s in STUDIES])*100
    endo = np.array([float(use[s]["C_endo"]) for s in STUDIES])*100
    y = np.arange(len(labels))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.72, 3.04), gridspec_kw={"width_ratios": [1.26, 1]})
    fig.subplots_adjust(wspace=.22, bottom=.26, left=.14, right=.97)
    ink, green, orange = "#18344a", "#00796b", "#b34e22"
    for ax in (a, b):
        ax.set_ylim(-.65, 3.65)
        ax.grid(axis="x", color="#dde4e8", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(labelsize=9, length=0, pad=5)
    a.set_yticks(y, labels)
    a.set_xlim(min(75, np.floor(min(endo.min(), overall.min())/5)*5-1), 101)
    a.axvline(90, ls=":", color="#677887")
    for v, w, j in zip(overall, endo, y):
        a.plot([v, w], [j, j], color="#8595a3", lw=1.6)
    a.scatter(overall, y, s=48, facecolor="white", edgecolor=ink, lw=1.4, zorder=4, label="All tissues")
    a.scatter(endo, y, marker="D", s=35, color=green, zorder=5, label="Endodermis")
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2, fontsize=9, frameon=False,
             handlelength=1.1, columnspacing=1.2)
    a.set_title("A   Accepted cells (%)", fontsize=11, loc="left", weight="bold", color=ink, pad=10)
    b.set_title("B   Difference (pp)", fontsize=11, loc="left", weight="bold", color=ink, pad=10)
    b.set_yticks([])
    b.set_xticks([-10, -5, 0, 5, 10])
    b.set_xlim(-13, 13)
    b.axvline(0, lw=1, color=ink)
    for j, delta in zip(y, endo-overall):
        b.barh(j, delta, height=.47, color=green if delta>0 else orange)
        b.text(delta+(.55 if delta>0 else -.55), j, f"{delta:+.1f}", va="center",
               ha="left" if delta>0 else "right", fontsize=9, color=ink)
    b.set_xlabel("Endodermis minus all tissues", fontsize=9, labelpad=9)
    out = save_deterministic_figure(fig, "fig2_endodermis")

    rows = [r for r in read_csv("results/v2/ood_routes_summary.csv")
            if r["model"] == "lightgbm" and r["score"] == "msp_b" and r["mode"] == "deployed"]
    tissues = ["Columella", "LRC", "Cortex", "Endodermis", "Epidermis", "Stele"]
    require(len(rows) == len(STUDIES)*6*5, "Missing route")
    matrix = np.zeros((6, 7))
    for i, tissue in enumerate(tissues):
        for s in STUDIES:
            sub = [r for r in rows if r["study"] == s and r["held"] == tissue]
            require({r["assigned"] for r in sub} == set(tissues)-{tissue}, "Destination labels")
            for r in sub:
                matrix[i, tissues.index(r["assigned"])] += float(r["fraction_of_unknown"])/len(STUDIES)
            matrix[i, -1] += (1-float(sub[0]["accepted"])/float(sub[0]["n"]))/len(STUDIES)
    require(np.allclose(matrix.sum(axis=1), 1), "Inconsistent denominators")
    fig, ax = plt.subplots(figsize=(6.8, 3.84))
    fig.subplots_adjust(left=.18, right=.99, top=.87, bottom=.2)
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            color = (orange if j == 6 else green)
            ax.add_patch(mpatches.Rectangle((j-.49, i-.48), .98, .96, ec="none",
                                            fc="#eef1f3" if i == j else color,
                                            alpha=1 if i == j else .055+.945*val))
            label = "–" if i == j else ("<0.1" if 0 < 100*val < .05 else f"{100*val:.1f}")
            ax.text(j, i, label, ha="center", va="center", fontsize=10, color="white" if val>.6 else ink)
    ax.set_xlim(-.5, 6.5)
    ax.set_ylim(5.5, -.5)
    ax.set_xticks(range(7), ["Col", "LRC", "Cor", "End", "Epi", "Ste", "Rejected"])
    ax.set_yticks(range(6), tissues)
    ax.tick_params(length=0, labelsize=9.5, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_title("Where cells from a missing tissue were assigned (%)", loc="left", fontsize=11,
                 color=ink, weight="bold", pad=12)
    ax.set_ylabel("Withheld tissue", fontsize=9.5)
    ax.set_xlabel("Assigned label or rejection", fontsize=9.5, labelpad=8)
    out.update(save_deterministic_figure(fig, "fig3_missing_tissue"))
    return out



def build_all_figures() -> dict[str, str]:
    configure_style()
    verify_all_input_hashes()

    all_digests: dict[str, str] = {}
    all_digests.update(make_figS1())
    all_digests.update(make_figS4())
    all_digests.update(make_fig1_and_figS3())
    all_digests.update(make_figS5())
    all_digests.update(make_figS7_and_figS6())
    all_digests.update(make_figS8())
    all_digests.update(make_figS9())
    all_digests.update(make_fig4())
    all_digests.update(make_fig2_and_fig3())
    all_digests.update(make_figS2())
    all_digests.update(make_figS10_ig_ablation())

    require(len(all_digests) == len(FIG_STEMS) * 3, f"Expected {len(FIG_STEMS) * 3} figure files, got {len(all_digests)}")
    for fname in sorted(all_digests):
        print(f"{all_digests[fname]}  figures/{fname}")
    return all_digests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate deterministic RootCellAI v2.2.0 figures from published summaries.")
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Compatibility flag (all figures are 100% backed by published results/ summaries).",
    )
    parser.parse_args()
    build_all_figures()
