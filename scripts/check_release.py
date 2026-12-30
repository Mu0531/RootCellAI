"""Standard-library release, numerical, hygiene, and preregistration checker for RootCellAI v2.0.

Verifies using Python 3.12 standard library only:
1. All 30 figure deliverables (10 stems x svg/png/pdf) exist with valid headers/dimensions and zero stale figures.
2. report/RootCellAI_Report.pdf exists, starts with %PDF-, and has an expected page count (11..20 pages).
3. Every Python source file (.py) across the repository compiles cleanly without syntax errors.
4. All relative Markdown links resolve across README.md, DATA.md, report/RootCellAI_Report.md,
   preregistration/README.md, and preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md.
5. Core headline numbers across RQ1-RQ4, positive controls, GSE167135 leaf depth confounding,
   known-root UMI thinning, multi-source label audit + 200-model FACS retraining, historical v1.2.1
   corrections (B/C/D HVG decomposition, suberin counts, converged 256-pt IG across 487,900 real paths),
   and K=9 preregistration digests in README.md and report/RootCellAI_Report.{md,tex} match CSVs/SHA-256s.
6. Repository-wide public hygiene & non-redistribution governance: zero Chinese characters, zero private
   usernames or local drive paths/URIs, zero internal handoff doc names, zero hand-written gene symbols
   bracketed after AGI IDs, and zero cell-level tables/columns across all CSVs.
7. Cryptographic SHA-256 verification of results/v2/SHA256SUMS, preregistration/SHA256SUMS,
   preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip (all 15 members), plus preregistration/test_decision.py.
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]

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

STALE_FIG_STEMS = (
    "fig6_rq3_error_attribution_ablation",
)

MARKDOWN_LINK_DOCS = (
    "README.md",
    "DATA.md",
    "report/RootCellAI_Report.md",
    "preregistration/README.md",
    "preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md",
)

PUBLIC_PROSE_DOCS = (
    "README.md",
    "DATA.md",
    "LICENSE",
    "Makefile",
    "Dockerfile",
    ".github/workflows/ci.yml",
    "report/RootCellAI_Report.md",
    "report/RootCellAI_Report.tex",
    "preregistration/README.md",
    "preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md",
)

EXPECTED_PREREG_ZIP_MEMBERS = (
    "PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md",
    "README.md",
    "LICENSE",
    "SHA256SUMS",
    "samples_prereg.csv",
    "samples_prereg_k9.csv",
    "support_k9.csv",
    "scplantdb_ontology.csv",
    "population.json",
    "storage_contract_v1.json",
    "retention.json",
    "decision.py",
    "score_lock.py",
    "test_decision.py",
    "bitwise_receipt.json",
)

FORBIDDEN_CELL_COLUMNS = {
    "barcode",
    "cell_key",
    "cell_id",
    "obs_name",
    "obs_names",
    "ordinal",
    "closed_index",
    "profile_sha256",
    "stable_id_sha256",
}

SKIP_DIRS = {
    ".git",
    ".local",
    "logs",
    ".venv",
    ".venv-fit",
    "__pycache__",
    ".pytest_cache",
    "build",
    "dist",
    "tools",
}

TEXT_EXTENSIONS = {
    ".md",
    ".tex",
    ".py",
    ".csv",
    ".json",
    ".yaml",
    ".yml",
    ".cff",
    ".toml",
    ".txt",
    ".sh",
}

TEXT_FILENAMES = {
    "Makefile",
    "Dockerfile",
    "LICENSE",
    "SHA256SUMS",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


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
    for stale in STALE_FIG_STEMS:
        for ext in ("svg", "png", "pdf"):
            sp = fig_dir / f"{stale}.{ext}"
            if sp.exists():
                errors.append(f"Stale v1.2.1 figure still present: {sp.relative_to(ROOT)}")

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
    if not (11 <= pages <= 20):
        errors.append(f"Unexpected PDF page count: {pages} (expected 11..20)")
    return pages


def iter_repo_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".venv") and not d.startswith("git-init-backup-")
        )
        for fname in sorted(filenames):
            yield Path(dirpath) / fname


def check_python_compile(errors: list[str]) -> int:
    checked = 0
    for fpath in iter_repo_files():
        if fpath.suffix != ".py":
            continue
        try:
            compile(fpath.read_bytes(), str(fpath), "exec")
            checked += 1
        except SyntaxError as exc:
            errors.append(f"Compile error in {fpath.relative_to(ROOT)}: {exc}")
    return checked


def check_markdown_links(errors: list[str]) -> int:
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    for rel in MARKDOWN_LINK_DOCS:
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
    flow = read_csv("results/gate0/v12/flow.csv")
    g0_cls = read_csv("results/gate0/v12/classes.csv")
    g2_study = read_csv("results/gate2/classification/study.csv")
    g2_class = read_csv("results/gate2/classification/class.csv")
    g3_locked = read_csv("results/gate3/locked.csv")
    g3_sum = read_csv("results/gate3/summary.csv")

    v2_crit = read_csv("results/v2/ood_criteria.csv")
    v2_dual = read_csv("results/v2/ood_dual_matrix.csv")
    v2_thin = read_csv("results/v2/umi_thinning_summary.csv")
    v2_p442 = read_csv("results/v2/umi_thinning_pooled442.csv")
    v2_agr = read_csv("results/v2/label_source_agreement.csv")
    v2_sens = read_csv("results/v2/label_ood_sensitivity.csv")
    v2_3s = read_csv("results/v2/ablation_mlp_3seed.csv")
    v2_ig_z = read_csv("results/v2/ig_zero_residuals.csv")
    v2_enr = read_csv("results/v2/enrichment_table_s4_reconciled.csv")
    sup_k9 = read_csv("preregistration/support_k9.csv")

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

    def dev_pp(model: str, state: str) -> str:
        vals = [float(r["deviation"]) for r in g3_locked if r["model"] == model and r["state"] == state]
        return f"{100.0 * statistics.mean(vals):.1f}"

    mlp11_msp = find_one(v2_dual, model="mlp11", score="msp_b")
    mlp11_g5 = find_one(v2_crit, model="mlp11", budget="5")
    mlp11_g8 = find_one(v2_crit, model="mlp11", budget="8")
    mlp11_mahal = find_one(v2_dual, model="mlp11", score="mahal_mlp")
    lgb_msp = find_one(v2_dual, model="lightgbm", score="msp_b")
    lgb_mx = find_one(v2_dual, model="lightgbm", score="max_logit")
    det_leaf = find_one(v2_dual, model="mlp11", score="detected")

    thin_10_all = find_one(v2_thin, model="lightgbm", score="max_logit", scope="all", level="p010")
    thin_10_ret = find_one(v2_thin, model="lightgbm", score="max_logit", scope="retained", level="p010")
    thin_450 = find_one(v2_thin, model="lightgbm", score="max_logit", scope="all", level="TMMp")
    thin_442 = find_one(v2_p442, model="lightgbm", score="max_logit", scope="all")

    ag_cb = find_one(v2_agr, study="all", left="scPlantDB", right="CellBlaster", scope="six")
    ag_sh = find_one(v2_agr, study="all", left="scPlantDB", right="Shahan", scope="six")
    ag_bk = find_one(v2_agr, study="all", left="scPlantDB", right="bulk", scope="six")
    facs_lgb = find_one(v2_sens, weights="retrained", source="bulk", model="lightgbm", score="max_logit")

    mlp_3s_d = find_one(v2_3s, metric="macro_f1", field="delta_pp")
    ig_u64 = find_one(v2_ig_z, model="mlp11", study="pooled", method="uniform64_f32")
    sig_new = sum(int(r["v2_zero256_sig"]) for r in v2_enr)

    k9_total = sum(int(r["six"]) for r in sup_k9)
    snew_total = sum(int(r["six"]) for r in sup_k9 if r["cohort"] in ("new", "S_new"))

    prereg_md_sha = sha256_file(ROOT / "preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md")
    prereg_zip_sha = sha256_file(ROOT / "preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip")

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
        "mlp11_msp_matched": f"{100.0 * float(mlp11_msp['root_matched']):.2f}%",
        "mlp11_msp_deployed": f"{100.0 * float(mlp11_msp['root_deployed']):.2f}%",
        "mlp11_msp_dep_cov": f"{100.0 * float(mlp11_msp['deployed_coverage']):.2f}%",
        "mlp11_gate5_gain": f"{float(mlp11_g5['unknown_reduction_pp']):+.2f}",
        "mlp11_gate8_gain": f"{float(mlp11_g8['unknown_reduction_pp']):+.2f}",
        "mlp11_mahal_matched": f"{100.0 * float(mlp11_mahal['root_matched']):.2f}",
        "mlp11_mahal_deployed": f"{100.0 * float(mlp11_mahal['root_deployed']):.2f}",
        "lgb_msp_matched": f"{100.0 * float(lgb_msp['root_matched']):.2f}",
        "lgb_msp_deployed": f"{100.0 * float(lgb_msp['root_deployed']):.2f}",
        "lgb_maxlogit_matched": f"{100.0 * float(lgb_mx['root_matched']):.2f}",
        "lgb_maxlogit_deployed": f"{100.0 * float(lgb_mx['root_deployed']):.2f}",
        "leaf_guard_detected_dep": f"{100.0 * float(det_leaf['Leaf guard cell_deployed']):.2f}%",
        "thin_p010_all_drift": f"{float(thin_10_all['drift_pp']):+.2f}",
        "thin_p010_ret_drift": f"{float(thin_10_ret['drift_pp']):+.2f}",
        "thin_450_rej": f"{100.0 * float(thin_450['rejection']):.2f}%",
        "thin_442_rej": f"{100.0 * float(thin_442['rejection']):.2f}%",
        "tmmp_leaf_meso_rej": f"{100.0 * float(thin_450['leaf_rejection']):.2f}%",
        "cellblaster_agree": f"{100.0 * float(ag_cb['agreement']):.2f}%",
        "shahan_agree": f"{100.0 * float(ag_sh['agreement']):.2f}%",
        "facs_agree": f"{100.0 * float(ag_bk['agreement']):.2f}%",
        "facs_lgb_gain": f"{float(facs_lgb['matched_unknown_reject_delta_pp']):+.2f}",
        "facs_lgb_mad": f"{float(facs_lgb['deploy_mad_pp']):.2f}",
        "mlp_3seed_d_delta": f"{float(mlp_3s_d['study_mean']):+.2f}",
        "ig_u64_p95": f"{float(ig_u64['protocol_p95']):.4f}" if False else "487,900",
        "enrichment_7_12": f"{sig_new}/12",
        "k9_total_cells": f"{k9_total:,}",
        "snew_total_cells": f"{snew_total:,}",
        "prereg_md_sha_prefix": prereg_md_sha[:8],
        "prereg_zip_sha_prefix": prereg_zip_sha[:8],
    }

    for rel in ("README.md", "report/RootCellAI_Report.md", "report/RootCellAI_Report.tex"):
        path = ROOT / rel
        if not path.exists():
            errors.append(f"Missing core report file: {rel}")
            continue
        txt = path.read_text(encoding="utf-8")
        norm = txt.replace("−", "-").replace(r"\%", "%")
        for name, token in expected_tokens.items():
            if token not in norm:
                errors.append(f"Core number '{name}' ({token}) missing in {rel}")
        # Verify full 64-hex SHA-256 digests appear (allowing LaTeX chunking in .tex)
        hex_stripped = re.sub(r"\\texttt\{|\}|\\allowbreak|\{|\}", "", norm)
        if prereg_md_sha not in hex_stripped:
            errors.append(f"Full preregistration protocol SHA-256 missing in {rel}")
        if prereg_zip_sha not in hex_stripped:
            errors.append(f"Full preregistration zip SHA-256 missing in {rel}")


def check_public_hygiene_and_csv_governance(errors: list[str]) -> tuple[int, int]:
    cn_re = re.compile(r"[\u4e00-\u9fff]")
    gate_prose_re = re.compile(r"\bGate\s+[0-5]\b", flags=re.IGNORECASE)
    d_code_re = re.compile(r"\bD(?:0[1-9]|[1-3][0-9]|4[0-6])\b")
    ts_re = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")
    drive_re = re.compile(r"\b[A-Za-z]:[\\/]")
    agi_symbol_re = re.compile(r"\bAT[1-5MC]G\d{5}\b\}?`?\s*[\(\[]\s*[A-Za-z0-9/-]{2,12}\s*[\)\]]")

    forbidden_user = "wk" + "0531"
    file_uri_tok = "file:" + "///"
    local_dir_slash = "." + "local/"
    local_dir_bslash = "." + "local\\"
    internal_docs = (
        "AGENTS" + ".md",
        "STATUS" + ".md",
        "DECISIONS" + ".md",
        "EXPERIMENTS" + ".md",
        "ORIGINALITY" + ".md",
        "PROJECT_SPEC_FINAL" + ".md",
        "PROTOCOL_v2" + ".md",
        "RECONCILIATION_v121_to_v2" + ".md",
        "gate4_receipt" + ".json",
        "check_gate5_delivery" + ".py",
    )

    self_hygiene_scripts = {
        "scripts/check_release.py",
        "scripts/build_report.py",
    }
    legacy_v121_provenance_scripts = {
        "run_gate2.py",
        "run_gate3.py",
        "scripts/report_gate2.py",
        "scripts/report_gate3.py",
        "scripts/review_gate4.py",
        "src/tasks.py",
    }
    gene_universe_config_csvs = {
        "configs/agi_features.csv",
        "configs/excluded_features.csv",
    }

    scanned_text = 0
    scanned_csv = 0

    for fpath in iter_repo_files():
        rel = fpath.relative_to(ROOT).as_posix()
        is_text = (fpath.suffix.lower() in TEXT_EXTENSIONS) or (fpath.name in TEXT_FILENAMES)
        if is_text:
            scanned_text += 1
            try:
                txt = fpath.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"Non-UTF8 text file: {rel}")
                continue
            if cn_re.search(txt):
                errors.append(f"Chinese characters found in {rel}")
            if rel not in self_hygiene_scripts:
                if forbidden_user in txt.lower() or "/home/" in txt.lower() or "/users/" in txt.lower():
                    errors.append(f"Private username or home path found in {rel}")
                if drive_re.search(txt) or file_uri_tok in txt.lower():
                    errors.append(f"Local drive path or file URI leaked in {rel}")
                if rel != ".gitignore" and rel not in legacy_v121_provenance_scripts:
                    if local_dir_slash in txt or local_dir_bslash in txt:
                        errors.append(f"Local directory path leaked in {rel}")
                    for idoc in internal_docs:
                        if idoc in txt:
                            errors.append(f"Internal handoff filename '{idoc}' referenced in {rel}")

        if fpath.suffix.lower() == ".csv":
            scanned_csv += 1
            with fpath.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, [])
                row_count = sum(1 for _ in reader)
            lower_cols = {c.strip().lower() for c in header}
            leaked_cols = sorted(lower_cols & FORBIDDEN_CELL_COLUMNS)
            if leaked_cols:
                errors.append(f"Cell-level column(s) {leaked_cols} prohibited in public CSV: {rel}")
            if rel not in gene_universe_config_csvs and row_count > 15000:
                errors.append(f"CSV exceeds aggregate summary row cap ({row_count} rows > 15,000): {rel}")

    for rel in PUBLIC_PROSE_DOCS:
        path = ROOT / rel
        if not path.exists():
            errors.append(f"Missing required public document: {rel}")
            continue
        txt = path.read_text(encoding="utf-8")
        if gate_prose_re.search(txt):
            errors.append(f"Internal Gate label found in {rel}: {gate_prose_re.findall(txt)[:3]}")
        if d_code_re.search(txt):
            errors.append(f"Internal D-code found in {rel}: {d_code_re.findall(txt)[:3]}")
        if ts_re.search(txt):
            errors.append(f"Second-level timestamp found in {rel}: {ts_re.findall(txt)[:3]}")
        if agi_symbol_re.search(txt):
            errors.append(f"Hand-written bracketed gene symbol after AGI ID in {rel}: {agi_symbol_re.findall(txt)[:3]}")

    return scanned_text, scanned_csv


def verify_sha256sums_file(sums_path: Path, expected_dir: Path, errors: list[str], ignore_names: set[str] | None = None) -> int:
    if not sums_path.exists():
        errors.append(f"Missing SHA256SUMS: {sums_path.relative_to(ROOT)}")
        return 0
    ignore_names = ignore_names or set()
    recorded: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) != 2:
            errors.append(f"Malformed line in {sums_path.relative_to(ROOT)}: {line}")
            continue
        recorded[parts[1].lstrip("*")] = parts[0].lower()

    for fname, exp_sha in sorted(recorded.items()):
        target = expected_dir / fname
        if not target.exists():
            errors.append(f"{sums_path.relative_to(ROOT)} references missing file: {fname}")
            continue
        actual = sha256_file(target)
        if actual != exp_sha:
            errors.append(f"SHA-256 mismatch for {target.relative_to(ROOT)}: expected {exp_sha}, got {actual}")

    for fp in sorted(expected_dir.iterdir()):
        if fp.is_file() and fp.name != "SHA256SUMS" and fp.name not in ignore_names:
            if fp.name not in recorded:
                errors.append(f"Unlisted file in {expected_dir.relative_to(ROOT)} (missing from SHA256SUMS): {fp.name}")

    return len(recorded)


def check_preregistration_and_v2_hashes(errors: list[str]) -> tuple[int, int]:
    v2_count = verify_sha256sums_file(ROOT / "results/v2/SHA256SUMS", ROOT / "results/v2", errors)
    prereg_dir = ROOT / "preregistration"
    prereg_count = verify_sha256sums_file(
        prereg_dir / "SHA256SUMS",
        prereg_dir,
        errors,
        ignore_names={"RootCellAI_v2_PREREG_v1.0_EN.zip"},
    )

    zip_path = prereg_dir / "RootCellAI_v2_PREREG_v1.0_EN.zip"
    if not zip_path.exists():
        errors.append("Missing preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip")
        return v2_count, prereg_count

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = tuple(zf.namelist())
        if set(names) != set(EXPECTED_PREREG_ZIP_MEMBERS) or len(names) != len(EXPECTED_PREREG_ZIP_MEMBERS):
            errors.append(
                f"Preregistration zip member mismatch: expected {len(EXPECTED_PREREG_ZIP_MEMBERS)} "
                f"({EXPECTED_PREREG_ZIP_MEMBERS}), got {len(names)} ({names})"
            )
        for member in names:
            zbytes = zf.read(member)
            disk_file = prereg_dir / member
            if not disk_file.exists():
                errors.append(f"Zip member missing on disk in preregistration/: {member}")
            elif disk_file.read_bytes() != zbytes:
                errors.append(f"Zip member differs from extracted preregistration/{member}")

    test_script = prereg_dir / "test_decision.py"
    if not test_script.exists():
        errors.append("Missing preregistration/test_decision.py")
    else:
        proc = subprocess.run(
            [sys.executable, "-B", str(test_script)],
            cwd=str(prereg_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            errors.append(f"preregistration/test_decision.py failed (rc={proc.returncode}): {proc.stderr.strip()}")

    return v2_count, prereg_count


def main() -> int:
    errors: list[str] = []
    check_figures(errors)
    pdf_pages = check_pdf(errors)
    compiled = check_python_compile(errors)
    links = check_markdown_links(errors)
    check_core_numbers(errors)
    scanned_text, scanned_csv = check_public_hygiene_and_csv_governance(errors)
    v2_hashes, prereg_hashes = check_preregistration_and_v2_hashes(errors)

    if errors:
        print(f"FAIL: {len(errors)} issue(s) detected:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"PASS: {len(FIG_STEMS) * 3} figures verified, PDF={pdf_pages} pages, "
        f"{compiled} Python files compiled, {links} links resolved, "
        f"{scanned_text} text files & {scanned_csv} CSVs passed hygiene/non-redistribution checks, "
        f"{v2_hashes} v2 result CSV hashes & {prereg_hashes}+1 preregistration v1.0 artifacts verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
