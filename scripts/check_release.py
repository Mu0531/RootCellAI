"""Verify the published summaries, figures, tables, analyses and protocol with Python 3.12."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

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

STALE_FIG_STEMS = (
    "fig1_cohort_splits",
    "fig2_rq1_generalization",
    "fig3_confusion_pr",
    "fig4_calibration_reliability",
    "fig5_rq2_selective_transfer",
    "fig6_ood_rejection_benchmark",
    "fig7_controls_depth_labels",
    "fig8_k9_validation",
    "figS1_lgbm_confusion",
    "figS4_suberin_subgroup",
    "figS3_threshold_switches",
    "figS4_ig_ablation",

    "fig6_rq3_error_attribution_ablation",
    "fig8_ig_ablation_corrections",
    "fig9_k9_validation",
)

MARKDOWN_LINK_DOCS = (
    "README.md",
    "RESULTS.md",
    "ANALYSIS.md",
    "DATA.md",
    "protocols/four-study.md",
    "rootcell-annotate/README.md",
    "scripts/exploratory_v1/README.md",
    "tables/README.md",
    "report/RootCellAI_Report.md",
    "preregistration/README.md",
    "preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md",
    "preregistration/amendment1/README.md",
    "preregistration/amendment1/AMENDMENT_1_2026-12-30.md",
)

PUBLIC_PROSE_DOCS = (
    "README.md",
    "RESULTS.md",
    "ANALYSIS.md",
    "DATA.md",
    "LICENSE",
    "Makefile",
    "Dockerfile",
    ".github/workflows/ci.yml",
    "report/RootCellAI_Report.md",
    "report/RootCellAI_Report.tex",
    "preregistration/README.md",
    "preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md",
    "preregistration/amendment1/README.md",
    "preregistration/amendment1/AMENDMENT_1_2026-12-30.md",
)

UPDATED_V2_PROSE_DOCS = (
    "README.md",
    "RESULTS.md",
    "ANALYSIS.md",
    "DATA.md",
    "report/RootCellAI_Report.md",
    "report/RootCellAI_Report.tex",
)

ALLOWED_RFC3161_TIMESTAMPS = {"20:28:55", "12:28:55"}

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

EXPECTED_AMENDMENT1_ZIP_SHA256 = "0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0"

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
    ".cmd",
    ".ps1",
    ".cpp",
    ".cu",
    ".r",
    ".svg",
    ".lock",
}

TEXT_FILENAMES = {
    "Makefile",
    "Dockerfile",
    ".gitattributes",
    ".dockerignore",
    ".gitignore",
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
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(rel_path: str) -> dict | list:
    path = ROOT / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON: {rel_path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def find_one(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    matched = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    if len(matched) != 1:
        raise AssertionError(f"Expected 1 row for {criteria}, got {len(matched)}")
    return matched[0]


def check_figures(errors: list[str]) -> None:
    fig_dir = ROOT / "figures"
    if set(STALE_FIG_STEMS).intersection(FIG_STEMS):
        errors.append("A current figure was also marked as superseded")
    for stale in STALE_FIG_STEMS:
        for ext in ("svg", "png", "pdf"):
            sp = fig_dir / f"{stale}.{ext}"
            if sp.exists():
                errors.append(f"Superseded figure still present: {sp.relative_to(ROOT)}")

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
    if not (15 <= pages <= 24):
        errors.append(f"Unexpected PDF page count: {pages} (expected 15..24)")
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
            if raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            target, _, anchor = raw_target.partition("#")
            resolved = (md_path.parent / target).resolve() if target else md_path
            checked += 1
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                errors.append(f"Broken link in {rel}: {raw_target}")
                continue
            if anchor and resolved.suffix == ".md":
                source = resolved.read_text(encoding="utf-8")
                headings = re.findall(r"^#{1,6}\s+(.+)$", source, re.M)
                slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                if anchor not in slugs and f'id="{anchor}"' not in source:
                    errors.append(f"Missing heading in {rel}: {raw_target}")
    return checked


def check_core_numbers(errors: list[str]) -> None:
    flow = read_csv("results/cohort_audit/v12/flow.csv")
    cohort_counts = read_csv("results/cohort_audit/v12/classes.csv")
    classification_by_study = read_csv("results/neural_models/classification/study.csv")
    classification_by_class = read_csv("results/neural_models/classification/class.csv")
    fixed_thresholds = read_csv("results/calibration/locked.csv")
    calibration_summary = read_csv("results/calibration/summary.csv")

    v2_crit = read_csv("results/v2/ood_criteria.csv")
    v2_dual = read_csv("results/v2/ood_dual_matrix.csv")
    v2_thin = read_csv("results/v2/umi_thinning_summary.csv")
    v2_p442 = read_csv("results/v2/umi_thinning_pooled442.csv")
    v2_agr = read_csv("results/v2/label_source_agreement.csv")
    v2_sens = read_csv("results/v2/label_ood_sensitivity.csv")
    v2_3s = read_csv("results/v2/ablation_mlp_3seed.csv")
    v2_enr = read_csv("results/v2/enrichment_table_s4_reconciled.csv")
    sup_k9 = read_csv("preregistration/support_k9.csv")

    k9_dec = read_json("results/k9/decision.json")
    k9_sens = read_json("results/k9/sensitivities.json")
    k9_a1 = read_json("preregistration/amendment1/amendment1_check.json")

    closed_total = sum(int(r["closed"]) for r in flow)
    outside_total = sum(int(r["outside_closed"]) for r in flow)
    endo_total = sum(int(r["Endodermis"]) for r in cohort_counts)

    mlp_s = find_one(classification_by_study, study="equal_mean", model="mlp_20261222")
    lgb_s = find_one(classification_by_study, study="equal_mean", model="lgbm")
    studies = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
    centroid_endo = statistics.mean(
        float(r["f1"])
        for r in classification_by_class
        if r["model"] == "centroid" and r["design"] == "LODO" and r["study"] in studies and r["label"] == "Endodermis"
    )
    mlp_nll_a = find_one(calibration_summary, table="calibration", model="mlp_20261222", state="A", metric="nll")
    mlp_nll_b = find_one(calibration_summary, table="calibration", model="mlp_20261222", state="B", metric="nll")

    def dev_pp(model: str, state: str) -> str:
        vals = [float(r["deviation"]) for r in fixed_thresholds if r["model"] == model and r["state"] == state]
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
    sig_new = sum(int(r["v2_zero256_sig"]) for r in v2_enr)

    k9_total = sum(int(r["six"]) for r in sup_k9)
    snew_total = sum(int(r["six"]) for r in sup_k9 if r["cohort"] in ("new", "S_new"))

    prereg_md_sha = sha256_file(ROOT / "preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md")
    prereg_zip_sha = sha256_file(ROOT / "preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip")
    a1_zip_sha = sha256_file(ROOT / "preregistration/amendment1/amendment1_bundle.zip")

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
        "mlp11_msp_matched": f"{100.0 * float(mlp11_msp['root_matched']):.1f}%",
        "mlp11_msp_deployed": f"{100.0 * float(mlp11_msp['root_deployed']):.1f}%",
        "mlp11_msp_dep_cov": f"{100.0 * float(mlp11_msp['deployed_coverage']):.1f}",
        "mlp11_gate5_gain": f"{float(mlp11_g5['unknown_reduction_pp']):+.1f}",
        "mlp11_gate8_gain": f"{float(mlp11_g8['unknown_reduction_pp']):+.1f}",
        "mlp11_mahal_matched": f"{100.0 * float(mlp11_mahal['root_matched']):.1f}",
        "mlp11_mahal_deployed": f"{100.0 * float(mlp11_mahal['root_deployed']):.1f}",
        "lgb_msp_matched": f"{100.0 * float(lgb_msp['root_matched']):.1f}",
        "lgb_msp_deployed": f"{100.0 * float(lgb_msp['root_deployed']):.1f}",
        "lgb_maxlogit_matched": f"{100.0 * float(lgb_mx['root_matched']):.1f}",
        "lgb_maxlogit_deployed": f"{100.0 * float(lgb_mx['root_deployed']):.1f}",
        "leaf_guard_detected_dep": f"{100.0 * float(det_leaf['Leaf guard cell_deployed']):.1f}%",
        "thin_p010_all_drift": f"{float(thin_10_all['drift_pp']):+.1f}",
        "thin_p010_ret_drift": f"{float(thin_10_ret['drift_pp']):+.1f}",
        "thin_450_rej": f"{100.0 * float(thin_450['rejection']):.1f}%",
        "thin_442_rej": f"{100.0 * float(thin_442['rejection']):.1f}%",
        "tmmp_leaf_meso_rej": f"{100.0 * float(thin_450['leaf_rejection']):.1f}%",
        "cellblaster_agree": f"{100.0 * float(ag_cb['agreement']):.1f}%",
        "shahan_agree": f"{100.0 * float(ag_sh['agreement']):.1f}%",
        "facs_agree": f"{100.0 * float(ag_bk['agreement']):.1f}%",
        "facs_lgb_gain": f"{float(facs_lgb['matched_unknown_reject_delta_pp']):+.1f}",
        "facs_lgb_mad": f"{float(facs_lgb['deploy_mad_pp']):.1f}",
        "mlp_3seed_d_delta": f"{float(mlp_3s_d['study_mean']):+.2f}",
        "ig_real_paths": "487,900",
        "enrichment_7_12": f"{sig_new}/12",
        "k9_total_cells": f"{k9_total:,}",
        "snew_total_cells": f"{snew_total:,}",
        "k9_shared_loci": "30,766",
        "k9_c1_gain": f"{float(k9_dec['rejection_improvement_pp']):+.3f}",
        "k9_c2_risk": f"{float(k9_dec['risk_delta_pp']):+.3f}",
        "k9_c3_gap": f"{float(k9_dec['gap_delta_pp']):+.3f}",
        "k9_c4_mad": f"{float(k9_dec['locked_mad_pp']):.3f}",
        "k9_amend1_diff": f"{float(k9_a1['difference_pp']):+.3f}",
        "k9_lab_cluster_gain": f"{float(k9_sens['laboratory_clusters']['rejection_improvement_pp']):+.3f}",
        "k9_lab_cluster_gap": f"{float(k9_sens['laboratory_clusters']['gap_delta_pp']):+.3f}",
        "k9_lab_cluster_mad": f"{float(k9_sens['laboratory_clusters']['locked_mad_pp']):.3f}",
        "merged_rootcap_lgb_f1": "0.887",
        "k9_verdict": "unconfirmed",
        "prereg_md_sha_prefix": prereg_md_sha[:8],
        "prereg_zip_sha_prefix": prereg_zip_sha[:8],
        "a1_zip_sha_prefix": a1_zip_sha[:8],
    }

    review = (ROOT / "README.md").read_text(encoding="utf-8").replace("−", "-")
    for name in ("snew_total_cells", "k9_c1_gain", "k9_c2_risk", "k9_c3_gap", "k9_c4_mad", "k9_verdict"):
        if expected_tokens[name] not in review:
            errors.append(f"README.md does not match the primary analysis for {name}")
    for rel in ("RESULTS.md", "report/RootCellAI_Report.md", "report/RootCellAI_Report.tex"):
        path = ROOT / rel
        if not path.exists():
            errors.append(f"Missing core report file: {rel}")
            continue
        txt = path.read_text(encoding="utf-8")
        norm = txt.replace("−", "-").replace("$-$", "-").replace(r"\%", "%")
        for name, token in expected_tokens.items():
            if token.lower() not in norm.lower():
                errors.append(f"Core number '{name}' ({token}) missing in {rel}")
        hex_stripped = re.sub(r"\\texttt\{|\\allowbreak\s*|\{|\}", "", norm)
        if prereg_md_sha not in hex_stripped:
            errors.append(f"Full preregistration protocol SHA-256 missing in {rel}")
        if prereg_zip_sha not in hex_stripped:
            errors.append(f"Full preregistration zip SHA-256 missing in {rel}")
        if a1_zip_sha not in hex_stripped:
            errors.append(f"Full Amendment 1 zip SHA-256 missing in {rel}")

def check_article(errors: list[str]) -> str:
    """Validate both renderings, the author-year graph and the supporting study summaries."""
    import tomllib
    import build_report as article

    for directory, count in [("exploratory_v1", 24), ("manuscript", 2), ("rootcap_v22", 1)]:
        path = ROOT / "results" / directory
        size = verify_sha256sums_file(path / "SHA256SUMS", path, errors)
        if size != count:
            errors.append(f"Expected {count} inputs in {directory}, got {size}")
    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/verify_exploratory.py")],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if result.returncode or "PASS" not in result.stdout:
        errors.append("Exploratory verification failed: " + result.stderr[-500:])
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    records = tomllib.loads((ROOT / "uv.lock").read_text("utf-8"))["package"]
    if project["version"] != "2.2.0" or [r["version"] for r in records if r["name"] == "rootcellai"] != ["2.2.0"]:
        errors.append("Project or lockfile version mismatch")
    md = (ROOT / "report/RootCellAI_Report.md").read_text("utf-8")
    tex = (ROOT / "report/RootCellAI_Report.tex").read_text("utf-8")
    expected = ["Title Page", "Abstract", "Introduction", "Materials and methods", "Results", "Discussion",
                "Author contributions", "Computational reproducibility", "Funding", "Conflicts of interest", "Data availability",
                "Code availability", "References", "Figure legends and Alt text", "Figures", "Tables", "Supplementary Material"]
    if re.findall(r"^## (.+)$", md, re.M) != expected:
        errors.append("Unexpected section order")
        return "Invalid manuscript structure"
    title = re.findall(r"^# (.+)$", md, re.M)
    short = re.findall(r"^Short title: (.+)$", md, re.M)
    if len(title) != 1 or not 0 < len(title[0]) <= 110 or len(short) != 1 or not 0 < len(short[0]) <= 60:
        errors.append("Title or short title length")
    if article.MATERIALS not in md.split("## Abstract")[0] or md.count(article.PIPELINE) != 1:
        errors.append("Missing distribution or computational reproducibility statement")
    abstract, words = article.metrics(md)
    if not 0 < len(abstract.split()) <= 250 or "\n" in abstract or words > 7000:
        errors.append("Abstract structure or word limit")
    tokens = re.findall(r"[A-Za-z]+[A-Za-z0-9]*", abstract)
    initials = re.findall(r"(?:^|[.!?] )([A-Z][a-z]*)\b", abstract)
    # Permit the named models and distance measure in the corrected abstract.
    tools = ("ResidualMLP", "LightGBM", "Mahalanobis")
    if any(name in abstract for name in ("Seurat", "SingleR", "CellTypist")):
        errors.append("Exploratory methods appear in the archived report abstract")
    if not all(name in abstract for name in tools):
        errors.append("Missing model attribution in abstract")
    for token in tokens:
        if token not in tools and ((token not in ("Arabidopsis", *initials) and not token.islower())
                                   or re.search(r"[A-Z0-9]", token[1:])):
            errors.append(f"Possible abbreviation in abstract: {token}")
    if re.search(r"\b[A-Za-z]\.|\b(?:et al|e\.g|i\.e|pp|vs|kNN|logreg|auc|rna|doi)\b|[\[\]@()]|\b(?:19|20)\d\d\b", abstract, re.I):
        errors.append("Citation or abbreviation in abstract")
    if "post hoc" not in abstract or "three others" not in abstract:
        errors.append("Missing scope of the post hoc assessment")
    if "cannot be used to rank the methods" not in md.split("## Results")[1].split("## Discussion")[0]:
        errors.append("Unqualified comparison of unmatched decision rules")
    from export_tables import payload
    for filename, contents in payload():
        path = ROOT / "tables" / filename
        if not path.is_file() or path.read_bytes() != contents:
            errors.append(f"Missing or changed table export {filename}")
    if "rootcell-annotate" not in md or not (ROOT / "rootcell-annotate/src/rootcell_annotate/build.py").is_file():
        errors.append("Missing model rebuild entry point")

    if "unconfirmed" not in abstract or "unconfirmed" not in md.split("## Results")[1].split("## References")[0]:
        errors.append("Missing primary outcome")
    if re.search(r"\b(?:first|collapse)\b", md, re.I):
        errors.append("Report terminology differs from the archived analysis")
    if any(w in md.split("## References")[0] for w in ("k-means", "RFC 3161", "fold 113", "blockwise")):
        errors.append("Implementation details in main text")
    if not all(w in article.PIPELINE for w in ("scripted pipelines", "hardware", "library versions")):
        errors.append("Missing numerical reproducibility limits")
    # Recover the actual visible sentences, independently of the generator.
    md_body = md.split("## Abstract\n")[1].split("\n## References")[0]
    tx_body = tex.split(r"\section*{Abstract}")[1].split(r"\section*{References}")[0]
    tx_body = re.sub(r"\\(?:sub)?section\*\{([^}]+)\}", r"\1", tx_body)
    tx_body = re.sub(r"\\hyperlink\{ref\w+\}\{([^}]+)\}", r"\1", tx_body)
    tx_body = re.sub(r"\\textit\{([^}]+)\}", r"\1", tx_body)
    tx_body = re.sub(r"\\url\{([^}]+)\}", r"\1", tx_body)
    for macro, char in [(r"\par", " "), (r"\clearpage", " "), (r"{\fontsize{10.5}{15}\selectfont ", ""),
                        ("}", ""), (r"\%", "%"), ("$-$", "−"), ("--", "–"), (r"$\kappa$", "κ"),
                        (r"$\tau$", "τ"), (r"$\geq$", "≥"), (r"$\leq$", "≤"), ("$>$", ">"), ("$<$", "<")]:
        tx_body = tx_body.replace(macro, char)
    md_words = re.sub(r"^#+ ", "", md_body, flags=re.M).split()
    if md_words != tx_body.split():
        errors.append("Markdown and LaTeX body sentences differ")
    for ext, raw in [("md", md), ("tex", tex)]:
        article.check_text_hygiene(raw, "." + ext)
        prose = raw.split("## References" if ext == "md" else r"\section*{References}")[0]
        after = raw.split("## Figure legends" if ext == "md" else r"\section*{Figure legends")[-1]
        visible = re.sub(r"(?m)^(?:% |<!-- )[0-9a-f]{64}.*$", "", prose + "\n" + after)
        if re.search(r"preregist|\bv1\b|v2\.0\.0|prior preprint|this revision|appendix B|sparse64|identity\.json|"
                     r"MLP-11|MSP-B|S_?new|cap2000|2-layer var\.|\b[0-9a-f]{64}\b|one-sentence summary", visible, re.I):
            errors.append("Unexplained abbreviation or obsolete wording in " + ext)
    if re.search(r"(?<![A-Za-z0-9])-\d", md_body + md.split("## Tables\n")[1]):
        errors.append("ASCII minus sign in results")
    entries = re.findall(r"\\hypertarget\{ref(\w+)\}\{\}", tex)
    cites = re.findall(r"\\hyperlink\{ref(\w+)\}\{([^}]+)\}", tex)
    bibs = set(entries)
    cited_keys = {key for key, label in cites}
    if len(entries) != 43 or len(bibs) != 43 or entries != list(article.CITATIONS):
        errors.append("Expected 43 unique alphabetized references")
    if bibs - cited_keys:
        errors.append(f"Uncited bibliography entries: {sorted(bibs - cited_keys)}")
    if cited_keys - bibs:
        errors.append(f"Undefined citations: {sorted(cited_keys - bibs)}")
    if any(article.CITATIONS.get(k) != label or label not in md_body for k, label in cites):
        errors.append("Inconsistent author-year labels")
    refs = md.split("## References\n")[1].split("\n## Figure legends")[0].strip().split("\n\n")
    if refs != [article.format_reference(r.replace("--", "–")) for k, r in sorted(article.REFERENCES, key=article.sort_key)]:
        errors.append("Markdown reference content or alphabetical order")
    md_citations = re.findall(r"\(([^()]+,\s*(?:19|20)\d\d)\)", md_body)
    if [item for group in md_citations for item in group.split("; ")] != [v for k,v in cites]:
        errors.append("Markdown citation coverage or order")
    if re.findall(r"^#### (?:Supplemental )?Table (S?\d+)\.", md, re.M) != [str(n) for n in range(1,5)]+[f"S{n}" for n in range(1,21)]:
        errors.append("Table numbering")
    for noun, count in (("Figure", 10), ("Table", 20)):
        mentions = re.findall(r"Supplemental " + noun + r"s? (S\d+(?:(?:, | and )S\d+)*)", md_body)
        order = list(dict.fromkeys(re.findall(r"S\d+", " ".join(mentions))))
        if order != [f"S{i}" for i in range(1, count+1)]:
            errors.append(f"Supplemental {noun} citation order: {order}")
    for noun, count, sup in [("Figure",4,False), ("Figure",10,True), ("Table",4,False), ("Table",20,True)]:
        for i in range(1, count+1):
            token = ("Supplemental " if sup else "") + noun
            num = ("S" if sup else "") + str(i)
            if not re.search(r"\b"+token+r"s? (?:S?\d+(?:, | and ))*"+num+r"\b", md_body):
                errors.append("No body callout for " + token + " " + num)
    legends = md.split("## Figure legends and Alt text\n")[1].split("\n## Figures\n")[0]
    if re.findall(r"^\*\*Figure (\d+)\..*\n\n\*\*Alt text:\*\* .+$", legends, re.M) != list("1234"):
        errors.append("Each main figure must have an adjacent alt description")
    for ext, raw, suffix in [("md", md, "png"), ("tex", tex, "pdf")]:
        if re.findall(r"\.\./figures/(fig\w+)\."+suffix, raw) != list(FIG_STEMS):
            errors.append("Unexpected figure order or names in "+ext)
    if {p.name for p in (ROOT/"figures").iterdir() if p.is_file()} != {f"{stem}.{x}" for stem in FIG_STEMS for x in ("png","pdf","svg")}:
        errors.append("Unexpected figure inventory")
    output_names = [f"report/RootCellAI_Report.{ext}" for ext in ("md","tex","pdf")]
    output_names += [f"figures/{stem}.{ext}" for stem in FIG_STEMS for ext in ("pdf","png","svg")]
    sums = ROOT / "report/SHA256SUMS"
    if not sums.is_file() or sums.read_text("utf-8").splitlines() != [
            f"{sha256_file(ROOT / rel)}  {rel}" for rel in output_names if (ROOT / rel).is_file()]:
        errors.append("Figure or report digest mismatch in report/SHA256SUMS")
    # Reconstruct both files from aggregate inputs, including all tables, legends, notes and citations.
    try:
        expected_md, expected_tex = article.build_sources()
        if (md, tex) != (expected_md, expected_tex):
            errors.append("Report differs from the verified aggregate reconstruction")
    except Exception as exc:
        errors.append(f"Reconstruction failed: {exc}")
    return (f"v2.2.0 report | {words} words in the main text, "
            "43 references, 24 tables and 45 output hashes verified.")



def check_public_hygiene_and_csv_governance(errors: list[str]) -> tuple[int, int]:
    cn_re = re.compile(r"[\u4e00-\u9fff]")
    gate_prose_re = re.compile(r"\bGate\s+[0-5]\b", flags=re.IGNORECASE)
    d_code_re = re.compile(r"\bD(?:0[1-9]|[1-3][0-9]|4[0-6])\b")
    ts_re = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")
    drive_re = re.compile(r"\b[A-Za-z]:[\\/]")
    agi_symbol_re = re.compile(r"\bAT[1-5MC]G\d{5}\b\}?`?\s*[\(\[]\s*[A-Za-z0-9/-]{2,12}\s*[\)\]]")

    sensitive = re.compile(
        r"(?i)-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_)[\w-]{25,}"
        r"|https?://[^/\s:@]+:[^/\s@]+@|(?:AKIA|ASIA)[A-Z0-9]{16}"
        r"|(?:access_token|api_key|password)\s*=\s*['\"][a-z0-9_./+=-]{12,}['\"]"
    )
    obsolete_v2_tokens = (
        "GSE89340",
        "SRP307271",
        "kiag113",
        "i158",
        "4-Sep",
        "31,910",
        "2,581",
        "+ +2.32",
        "0.803–0.894",
        "0.803--0.894",
        "brassinosteroid-treated",
        "300 trees",
        "class_weight",
        "public preregistration",
        "prospective validation",
    )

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
                txt = fpath.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                errors.append(f"Non-UTF8 text file: {rel}")
                continue
            if cn_re.search(txt):
                errors.append(f"Unexpected script in English text: {rel}")
            if sensitive.search(txt):
                errors.append(f"Possible credential in {rel}")
            if re.search(r"(?<!\w)/(?:home|users)/[\w.-]+/", txt, re.I):
                errors.append(f"Home directory in {rel}")
            if drive_re.search(txt) or re.search(r"file:/{3}", txt, re.I):
                errors.append(f"Machine-specific path in {rel}")
            if rel != ".gitignore" and re.search(r"\.local[\\/]", txt):
                errors.append(f"Local directory reference in {rel}")
            if re.search(r"[\u200b\u202a-\u202e\u2066-\u2069\ufffd]", txt):
                errors.append(f"Unexpected formatting character in {rel}")

        if fpath.suffix.lower() == ".csv":
            scanned_csv += 1
            with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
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
            errors.append(f"Undefined workflow label in {rel}: {gate_prose_re.findall(txt)[:3]}")
        if d_code_re.search(txt):
            errors.append(f"Undefined reference code in {rel}: {d_code_re.findall(txt)[:3]}")
        bad_ts = sorted(set(ts_re.findall(txt)) - ALLOWED_RFC3161_TIMESTAMPS)
        if bad_ts:
            errors.append(f"Disallowed second-level timestamp found in {rel}: {bad_ts[:3]}")
        if agi_symbol_re.search(txt):
            errors.append(f"Hand-written bracketed gene symbol after AGI ID in {rel}: {agi_symbol_re.findall(txt)[:3]}")

    for rel in UPDATED_V2_PROSE_DOCS:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for tok in obsolete_v2_tokens:
            if tok in txt:
                errors.append(f"Obsolete/fixed token '{tok}' found in {rel}")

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
        name = parts[1].lstrip("*")
        if (name in recorded or name in {".", ".."} or Path(name).name != name
                or "\\" in name or not re.fullmatch(r"[a-fA-F0-9]{64}", parts[0])):
            errors.append(f"Invalid or duplicate manifest entry in {sums_path.relative_to(ROOT)}: {name}")
            continue
        recorded[name] = parts[0].lower()

    for fname, exp_sha in sorted(recorded.items()):
        target = expected_dir / fname
        if not target.is_file() or target.is_symlink():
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


def scan_zip_hygiene(zip_path: Path, errors: list[str]) -> None:
    cn_re = re.compile(r"[\u4e00-\u9fff]")
    drive_re = re.compile(r"\b[A-Za-z]:[\\/]")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            raw = zf.read(member)
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if cn_re.search(txt):
                errors.append(f"Unexpected script in English text: {zip_path.name}:{member}")
            if re.search(r"(?<!\w)/(?:home|users)/[\w.-]+/", txt, re.I):
                errors.append(f"Home directory in {zip_path.name}:{member}")
            if drive_re.search(txt) or re.search(r"file:/{3}", txt, re.I):
                errors.append(f"Local drive path/URI inside {zip_path.name}:{member}")


def check_preregistration_k9_and_hashes(errors: list[str]) -> tuple[int, int, int, int]:
    v2_count = verify_sha256sums_file(ROOT / "results/v2/SHA256SUMS", ROOT / "results/v2", errors)

    k9_dir = ROOT / "results/k9"
    k9_count = verify_sha256sums_file(k9_dir / "SHA256SUMS", k9_dir, errors)
    if k9_count != 17 or any(not p.is_file() for p in k9_dir.iterdir()):
        errors.append("Expected exactly 17 aggregate files and one manifest in results/k9")
    if v2_count != 27:
        errors.append("Expected 27 four-study summaries")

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
    else:
        scan_zip_hygiene(zip_path, errors)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = tuple(zf.namelist())
            if set(names) != set(EXPECTED_PREREG_ZIP_MEMBERS) or len(names) != len(EXPECTED_PREREG_ZIP_MEMBERS):
                errors.append(
                    f"Preregistration zip member mismatch: expected {len(EXPECTED_PREREG_ZIP_MEMBERS)}, got {len(names)}"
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

    # Verify Amendment 1 directory, ZIP SHA-256, hygiene, extracted file identity, and frozen checker
    a1_dir = prereg_dir / "amendment1"
    a1_count = verify_sha256sums_file(a1_dir / "SHA256SUMS", a1_dir, errors)
    a1_zip = a1_dir / "amendment1_bundle.zip"
    if not a1_zip.exists():
        errors.append("Missing preregistration/amendment1/amendment1_bundle.zip")
    else:
        actual_a1_sha = sha256_file(a1_zip)
        if actual_a1_sha != EXPECTED_AMENDMENT1_ZIP_SHA256:
            errors.append(f"amendment1_bundle.zip SHA-256 mismatch: {actual_a1_sha} != {EXPECTED_AMENDMENT1_ZIP_SHA256}")
        scan_zip_hygiene(a1_zip, errors)
        with zipfile.ZipFile(a1_zip, "r") as zf:
            for member in ("AMENDMENT_1_2026-12-30.md", "amendment1_check.py"):
                if member not in zf.namelist():
                    errors.append(f"Missing {member} inside amendment1_bundle.zip")
                elif (a1_dir / member).read_bytes() != zf.read(member):
                    errors.append(f"Extracted {member} differs from amendment1_bundle.zip")

    if a1_zip.exists() and actual_a1_sha == EXPECTED_AMENDMENT1_ZIP_SHA256:
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(a1_zip, "r") as zf:
                zf.extractall(tmpdir)
            proc = subprocess.run(
                [sys.executable, "-B", str(Path(tmpdir) / "amendment1_check.py"), str(k9_dir)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        if proc.returncode != 0:
            errors.append(f"amendment1_check.py failed (rc={proc.returncode}): {proc.stderr.strip()}")
        else:
            out = json.loads(proc.stdout)
            if abs(float(out["difference_pp"]) - 4.875102124125449) > 1e-9:
                errors.append(f"Unexpected amendment1 difference_pp: {out['difference_pp']}")
            if float(out["rounding_bound_pp"]) != 0.0:
                errors.append(f"Unexpected amendment1 rounding_bound_pp: {out['rounding_bound_pp']}")
            if out["amended_confirmed"] is not False:
                errors.append(f"Expected amended_confirmed=False, got {out['amended_confirmed']}")

    return v2_count, k9_count, prereg_count, a1_count


def check_decision_and_inputs(errors: list[str]) -> None:
    """Check the numerical screen, study totals, and tissue classifier settings offline."""
    from score_audit import audit

    scores = audit()
    decision = read_json("results/k9/decision.json")
    primary = scores["lightgbm:max_logit"]
    if len(scores) != 21 or list(primary["criteria"]) != decision["criteria"] or decision["confirmed"]:
        errors.append("Score inventory or prespecified decision changed")
    for field, key in (("gain", "rejection_improvement_pp"), ("risk", "risk_delta_pp"),
                       ("gap", "gap_delta_pp"), ("mad", "locked_mad_pp")):
        if abs(primary[field] - decision[key]) > 1e-10:
            errors.append(f"Score contrast disagrees with the primary decision for {key}")

    settings = "rootcell-annotate/src/rootcell_annotate/settings/"
    studies = read_json(settings + "studies.json")
    rule = read_json(settings + "rule.json")
    counts = {study["study"]: sum(study["libraries"].values()) for study in studies}
    if (len(studies) != 9 or len(counts) != 9 or sum(counts.values()) != 261139
            or sum(len(study["libraries"]) for study in studies) != 40 or counts != rule["study_counts"]):
        errors.append("Inconsistent study or library totals for the annotation utility")
    for study in studies:
        if not study["url"].endswith("/" + study["study"] + ".h5ad.gz"):
            errors.append(f"Archive name mismatch for {study['study']}")
        for key in ("sha256", "h5ad_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", study[key]):
                errors.append(f"Invalid archive digest for {study['study']}")
    guide = (ROOT / "rootcell-annotate/README.md").read_text(encoding="utf-8")
    if any(str(rule[k]) not in guide for k in ("threshold", "temperature")):
        errors.append("Annotation guide differs from the fixed calibration settings")


def main() -> int:
    errors: list[str] = []
    check_figures(errors)
    pdf_pages = check_pdf(errors)
    compiled = check_python_compile(errors)
    links = check_markdown_links(errors)
    check_core_numbers(errors)
    check_decision_and_inputs(errors)
    details = check_article(errors)
    scanned_text, scanned_csv = check_public_hygiene_and_csv_governance(errors)
    v2_hashes, k9_hashes, prereg_hashes, a1_hashes = check_preregistration_k9_and_hashes(errors)

    if errors:
        print(f"FAIL: {len(errors)} issue(s) detected:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"PASS | Published results verified with Python {sys.version_info.major}.{sys.version_info.minor}\n"
        f"{details}\n"
        f"{len(FIG_STEMS) * 3} figure files, PDF={pdf_pages} pages, "
        f"{compiled} Python files compiled, {links} links resolved, "
        f"{scanned_text} text files including {scanned_csv} CSVs checked.\n"
        f"{v2_hashes} four-study and {k9_hashes} nine-study summary hashes, "
        f"{prereg_hashes} protocol files, protocol archive and {a1_hashes} amendment files verified.\n"
        "Primary hypothesis unconfirmed. Three of four prespecified criteria passed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
