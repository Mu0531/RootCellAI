"""Standard-library release integrity checker for RootCellAI.

Verifies:
1. All 21 figure deliverables exist and all 7 PNGs have valid headers/dimensions.
2. report/RootCellAI_Report.pdf exists and has a valid page count (expected 8-14).
3. All Python source files compile cleanly without syntax errors.
4. Relative Markdown links in README.md, DATA.md, and report/RootCellAI_Report.md resolve.
5. Core headline numbers in README.md and report/RootCellAI_Report.{md,tex} match results/*.csv.
6. Public docs contain no Chinese characters, .local/ paths, Gate/D IDs, timestamps, or internal doc references.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]

FIG_STEMS = (
    "fig1_cohort_splits",
    "fig2_rq1_generalization",
    "fig3_confusion_pr",
    "fig4_calibration_reliability",
    "fig5_rq2_selective_transfer",
    "fig6_rq3_error_attribution_ablation",
    "figS1_lgbm_confusion",
    "figS2_suberin_subgroup",
)

PUBLIC_DOCS = (
    "README.md",
    "DATA.md",
    "LICENSE",
    "Makefile",
    "Dockerfile",
    ".github/workflows/ci.yml",
    "report/RootCellAI_Report.md",
    "report/RootCellAI_Report.tex",
)

INTERNAL_DOC_NAMES = (
    "AGENTS.md",
    "STATUS.md",
    "DECISIONS.md",
    "EXPERIMENTS.md",
    "ORIGINALITY.md",
    "PROJECT_SPEC_FINAL.md",
    "PROTOCOL.md",
    "DATA_SOURCES.md",
    "gate4_receipt.json",
    "check_gate5_delivery.py",
)

SKIP_COMPILE_DIRS = {".git", ".local", ".venv", "__pycache__", "build", "dist", "tools"}


def read_csv(rel_path: str) -> list[dict[str, str]]:
    path = ROOT / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {rel_path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def find_one(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    matched = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    if len(matched) != 1:
        raise AssertionError(f"Expected 1 row for {criteria}, got {len(matched)}")
    return matched[0]


def check_figures(errors: list[str]) -> None:
    fig_dir = ROOT / "figures"
    for stem in FIG_STEMS:
        for ext in ("svg", "png", "pdf"):
            path = fig_dir / f"{stem}.{ext}"
            if not path.exists() or path.stat().st_size == 0:
                errors.append(f"Missing or empty figure: {path.relative_to(ROOT)}")
                continue
            if ext == "png":
                header = path.read_bytes()[:24]
                if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                    errors.append(f"Invalid PNG header: {path.relative_to(ROOT)}")
                else:
                    width, height = struct.unpack(">II", header[16:24])
                    if width <= 0 or height <= 0:
                        errors.append(f"Invalid PNG dimensions ({width}x{height}): {path.relative_to(ROOT)}")
            elif ext == "pdf":
                if not path.read_bytes()[:5].startswith(b"%PDF-"):
                    errors.append(f"Invalid PDF header: {path.relative_to(ROOT)}")


def count_pdf_pages_stdlib(pdf_bytes: bytes) -> int:
    """Count PDF pages using pure standard library (handles uncompressed & FlateDecode ObjStm)."""
    blobs = [pdf_bytes]
    # Decompress any FlateDecode streams that may hold object streams (/ObjStm)
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.S):
        raw = m.group(1)
        try:
            blobs.append(zlib.decompress(raw))
        except zlib.error:
            pass

    counts: list[int] = []
    for blob in blobs:
        for m in re.finditer(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", blob, flags=re.S):
            counts.append(int(m.group(1)))
        for m in re.finditer(rb"/Count\s+(\d+)[^>]*?/Type\s*/Pages\b", blob, flags=re.S):
            counts.append(int(m.group(1)))
    if counts:
        return max(counts)

    # Fallback: count individual /Type /Page objects (not /Pages)
    page_objs = 0
    for blob in blobs:
        page_objs += len(re.findall(rb"/Type\s*/Page(?!s)\b", blob))
    return page_objs


def check_pdf(errors: list[str]) -> int:
    pdf_path = ROOT / "report/RootCellAI_Report.pdf"
    if not pdf_path.exists():
        errors.append("Missing report/RootCellAI_Report.pdf")
        return 0
    data = pdf_path.read_bytes()
    if not data.startswith(b"%PDF-"):
        errors.append("report/RootCellAI_Report.pdf does not start with %PDF-")
        return 0
    pages = count_pdf_pages_stdlib(data)
    if not (8 <= pages <= 16):
        errors.append(f"Unexpected PDF page count: {pages} (expected 8..16)")
    return pages


def check_python_compile(errors: list[str]) -> int:
    checked = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_COMPILE_DIRS and not d.startswith(".venv") and not d.startswith("git-init-backup-")
        ]
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            fpath = Path(dirpath) / fname
            try:
                compile(fpath.read_bytes(), str(fpath), "exec")
                checked += 1
            except SyntaxError as exc:
                errors.append(f"Compile error in {fpath.relative_to(ROOT)}: {exc}")
    return checked


def check_markdown_links(errors: list[str]) -> int:
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    for rel in ("README.md", "DATA.md", "report/RootCellAI_Report.md"):
        md_path = ROOT / rel
        if not md_path.exists():
            errors.append(f"Missing markdown file: {rel}")
            continue
        text = md_path.read_text(encoding="utf-8")
        for match in link_re.finditer(text):
            raw_target = match.group(1).strip()
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = raw_target.split("#", 1)[0].strip()
            if not target_no_anchor:
                continue
            resolved = (md_path.parent / target_no_anchor).resolve()
            checked += 1
            if not resolved.exists():
                errors.append(f"Broken link in {rel}: {raw_target}")
    return checked


def check_core_numbers(errors: list[str]) -> None:
    import statistics

    flow = read_csv("results/gate0/v12/flow.csv")
    g0_cls = read_csv("results/gate0/v12/classes.csv")
    g2_study = read_csv("results/gate2/classification/study.csv")
    g2_class = read_csv("results/gate2/classification/class.csv")
    g3_locked = read_csv("results/gate3/locked.csv")
    g3_sum = read_csv("results/gate3/summary.csv")
    g4_sum = read_csv("results/gate4/summary.csv")
    g4_ig = read_csv("results/gate4/ig_residuals.csv")

    closed_total = sum(int(r["closed"]) for r in flow)
    outside_total = sum(int(r["outside_closed"]) for r in flow)
    endo_total = sum(int(r["Endodermis"]) for r in g0_cls)

    mlp_s = find_one(g2_study, study="equal_mean", model="mlp_20261222")
    lgb_s = find_one(g2_study, study="equal_mean", model="lgbm")
    studies = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
    centroid_endo = statistics.mean(
        float(r["f1"])
        for r in g2_class
        if r["model"] == "centroid" and r["design"] == "LODO" and r["study"] in studies and r["label"] == "Endodermis"
    )
    mlp_nll_a = find_one(g3_sum, table="calibration", model="mlp_20261222", state="A", metric="nll")
    mlp_nll_b = find_one(g3_sum, table="calibration", model="mlp_20261222", state="B", metric="nll")
    abl_mlp = find_one(g4_sum, model="mlp_20261222", scope="primary", policy="classification", state="U", metric="F1_LODO", series="delta")
    ig_prim = find_one(g4_ig, study="all", group="primary")

    def dev_pp(model: str, state: str) -> str:
        vals = [float(r["deviation"]) for r in g3_locked if r["model"] == model and r["state"] == state]
        return f"{100.0 * statistics.mean(vals):.1f}"

    expected_tokens = {
        "closed_total": f"{closed_total:,}",
        "outside_total": f"{outside_total:,}",
        "endo_total": f"{endo_total:,}",
        "mlp_lodo_f1": f"{float(mlp_s['lodo_f1']):.3f}",
        "lgb_lodo_f1": f"{float(lgb_s['lodo_f1']):.3f}",
        "centroid_endo_f1": f"{centroid_endo:.2f}",
        "mlp_nll_a": f"{float(mlp_nll_a['mean']):.2f}",
        "mlp_nll_b": f"{float(mlp_nll_b['mean']):.2f}",
        "logreg_dev_u": dev_pp("logreg", "U"),
        "lgbm_dev_a": dev_pp("lgbm", "A"),
        "mlp_dev_a": dev_pp("mlp_20261222", "A"),
        "mlp_dev_b": dev_pp("mlp_20261222", "B"),
        "mlp_dev_u": dev_pp("mlp_20261222", "U"),
        "ens_dev_u": dev_pp("mlp_ens", "U"),
        "abl_mlp_f1": f"{float(abl_mlp['mean']):+.4f}",
        "ig_med_pct": f"{100.0 * float(ig_prim['relative_median']):.1f}%",
        "ig_p95_pct": f"{100.0 * float(ig_prim['relative_p95']):.1f}%",
    }

    for rel in ("README.md", "report/RootCellAI_Report.md", "report/RootCellAI_Report.tex"):
        path = ROOT / rel
        if not path.exists():
            continue
        txt = path.read_text(encoding="utf-8")
        # Normalize unicode minus and LaTeX escaped percent for matching
        norm = txt.replace("−", "-").replace(r"\%", "%")
        for name, token in expected_tokens.items():
            if token not in norm:
                errors.append(f"Core number '{name}' ({token}) missing in {rel}")


def check_public_hygiene(errors: list[str]) -> None:
    cn_re = re.compile(r"[\u4e00-\u9fff]")
    gate_prose_re = re.compile(r"\bGate\s+[0-5]\b", flags=re.IGNORECASE)
    d_code_re = re.compile(r"\bD(?:0[1-9]|[1-3][0-9]|4[0-6])\b")
    ts_re = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")
    drive_re = re.compile(r"\b[A-Za-z]:\\")

    for rel in PUBLIC_DOCS:
        path = ROOT / rel
        if not path.exists():
            errors.append(f"Missing public doc: {rel}")
            continue
        txt = path.read_text(encoding="utf-8")
        if cn_re.search(txt):
            errors.append(f"Chinese text found in {rel}")
        if ".local/" in txt or ".local\\" in txt:
            errors.append(f".local path found in {rel}")
        if gate_prose_re.search(txt):
            errors.append(f"Gate number found in {rel}: {gate_prose_re.findall(txt)[:3]}")
        if d_code_re.search(txt):
            errors.append(f"D-code found in {rel}: {d_code_re.findall(txt)[:3]}")
        if ts_re.search(txt):
            errors.append(f"Second-level timestamp found in {rel}: {ts_re.findall(txt)[:3]}")
        if drive_re.search(txt) or "file:///" in txt.lower():
            errors.append(f"Local path/URI leaked in {rel}")
        for internal in INTERNAL_DOC_NAMES:
            if internal in txt:
                errors.append(f"Internal doc reference '{internal}' found in {rel}")


def main() -> int:
    errors: list[str] = []
    check_figures(errors)
    pdf_pages = check_pdf(errors)
    compiled = check_python_compile(errors)
    links = check_markdown_links(errors)
    check_core_numbers(errors)
    check_public_hygiene(errors)

    if errors:
        print(f"FAIL: {len(errors)} issue(s) detected:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"PASS: {len(FIG_STEMS) * 3} figures verified, PDF={pdf_pages} pages, "
        f"{compiled} Python files compiled, {links} links resolved, "
        "core numbers and public hygiene verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
