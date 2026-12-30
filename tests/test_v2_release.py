"""Unit tests for RootCellAI v2.0.0 aggregate summaries, frozen K=9 protocol, K=9 results, and Amendment 1."""
from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v2_preregistration_decision_engine() -> None:
    prereg_dir = ROOT / "preregistration"
    proc = subprocess.run(
        [sys.executable, "-B", str(prereg_dir / "test_decision.py")],
        cwd=str(prereg_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"test_decision.py failed:\n{proc.stdout}\n{proc.stderr}"


def test_v2_preregistration_zip_and_checksums() -> None:
    prereg_dir = ROOT / "preregistration"
    zip_path = prereg_dir / "RootCellAI_v2_PREREG_v1.0_EN.zip"
    assert zip_path.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 15
        for name in names:
            disk_file = prereg_dir / name
            assert disk_file.exists(), f"Missing extracted prereg file: {name}"
            assert disk_file.read_bytes() == zf.read(name), f"Byte mismatch on {name}"

    for line in (prereg_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp_sha, fname = line.strip().split()
        assert _sha256(prereg_dir / fname) == exp_sha


def test_v2_aggregate_csv_checksums_and_governance() -> None:
    v2_dir = ROOT / "results" / "v2"
    sums_path = v2_dir / "SHA256SUMS"
    assert sums_path.exists()

    forbidden = {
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
    recorded = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp_sha, fname = line.strip().split()
        recorded[fname] = exp_sha

    assert len(recorded) == 27
    for fname, exp_sha in recorded.items():
        fpath = v2_dir / fname
        assert fpath.exists()
        assert _sha256(fpath) == exp_sha
        with fpath.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            rows = sum(1 for _ in reader)
        assert not ({c.strip().lower() for c in header} & forbidden), f"Cell column in {fname}"
        assert 1 <= rows <= 15000, f"Unexpected row count {rows} in {fname}"


def test_k9_summaries_checksums_governance_and_recomputation() -> None:
    k9_dir = ROOT / "results" / "k9"
    sums_path = k9_dir / "SHA256SUMS"
    assert sums_path.exists()

    for excluded in ("verification.json", "FINAL_K9_REPORT_CN.md", "ENGINEERING_TURBO_NOTE.md"):
        assert not (k9_dir / excluded).exists(), f"Excluded file found in results/k9/: {excluded}"

    forbidden = {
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
    recorded = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp_sha, fname = line.strip().split()
        recorded[fname] = exp_sha

    assert len(recorded) == 17
    for fname, exp_sha in recorded.items():
        fpath = k9_dir / fname
        assert fpath.exists()
        assert _sha256(fpath) == exp_sha
        if fpath.suffix == ".csv":
            with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                rows = sum(1 for _ in reader)
            assert not ({c.strip().lower() for c in header} & forbidden), f"Cell column in {fname}"
            assert 1 <= rows <= 15000, f"Unexpected row count {rows} in {fname}"

    # Independent exact rational recomputation of all four v1.0 criteria from primary_exact.csv
    dec = json.loads((k9_dir / "decision.json").read_text(encoding="utf-8-sig"))
    with (k9_dir / "primary_exact.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        ex_rows = list(csv.DictReader(handle))

    s_new = ("SRP166333", "SRP169576", "SRP267870", "SRP285817", "SRP394711")
    ex = {(r["study"], r["held"], r["method"]): r for r in ex_rows}
    rotations = sorted({(r["study"], r["held"]) for r in ex_rows if r["study"] in s_new})
    assert len(rotations) == 28

    c1 = sum(
        sum(
            Fraction(ex[(s, h, "lightgbm:max_logit")]["matched_unknown_reject"])
            - Fraction(ex[(s, h, "mlp11:msp_b")]["matched_unknown_reject"])
            for (st, h) in rotations if st == s
        ) / sum(1 for (st, _) in rotations if st == s)
        for s in s_new
    ) * 100 / len(s_new)

    c2 = sum(
        sum(
            Fraction(ex[(s, h, "lightgbm:max_logit")]["matched_risk"])
            - Fraction(ex[(s, h, "mlp11:msp_b")]["matched_risk"])
            for (st, h) in rotations if st == s
        ) / sum(1 for (st, _) in rotations if st == s)
        for s in s_new
    ) * 100 / len(s_new)

    non_endo_tissues = ("Columella", "Cortex", "Epidermis", "LRC", "Stele")
    c3 = sum(
        sum(
            abs(Fraction(ex[(s, hh, "lightgbm:max_logit")]["matched_endo"]) - Fraction(9, 10))
            - abs(Fraction(ex[(s, hh, "mlp11:msp_b")]["matched_endo"]) - Fraction(9, 10))
            for (s, hh) in rotations if hh == t
        ) / sum(1 for (_, hh) in rotations if hh == t)
        for t in non_endo_tissues
    ) * 100 / len(non_endo_tissues)

    c4 = sum(
        sum(
            abs(Fraction(ex[(s, h, "lightgbm:max_logit")]["deployed_coverage"]) - Fraction(9, 10))
            for (st, h) in rotations if st == s
        ) / sum(1 for (st, _) in rotations if st == s)
        for s in s_new
    ) * 100 / len(s_new)

    assert abs(float(c1) - float(dec["rejection_improvement_pp"])) < 1e-12
    assert abs(float(c2) - float(dec["risk_delta_pp"])) < 1e-12
    assert abs(float(c3) - float(dec["gap_delta_pp"])) < 1e-12
    assert abs(float(c4) - float(dec["locked_mad_pp"])) < 1e-12
    assert dec["confirmed"] is False
    assert dec["criteria"] == [True, True, False, True]


def test_amendment1_bundle_hygiene_and_checker() -> None:
    a1_dir = ROOT / "preregistration" / "amendment1"
    a1_zip = a1_dir / "amendment1_bundle.zip"
    assert a1_zip.exists()
    assert _sha256(a1_zip) == "0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0"

    for line in (a1_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp_sha, fname = line.strip().split()
        assert _sha256(a1_dir / fname) == exp_sha

    cn_re = re.compile(r"[\u4e00-\u9fff]")
    drive_re = re.compile(r"\b[A-Za-z]:[\\/]")
    with zipfile.ZipFile(a1_zip, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            raw = zf.read(member)
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            assert not cn_re.search(txt), f"Chinese in amendment1_bundle.zip:{member}"
            assert not drive_re.search(txt), f"Drive path in amendment1_bundle.zip:{member}"
            assert ("wk" + "0531") not in txt.lower(), f"Username in amendment1_bundle.zip:{member}"
        for extracted in ("AMENDMENT_1_2026-12-30.md", "amendment1_check.py"):
            assert (a1_dir / extracted).read_bytes() == zf.read(extracted)

    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(a1_zip, "r") as zf:
            zf.extractall(tmpdir)
        proc = subprocess.run(
            [sys.executable, "-B", str(Path(tmpdir) / "amendment1_check.py"), str(ROOT / "results" / "k9")],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    assert proc.returncode == 0, f"amendment1_check.py failed:\n{proc.stdout}\n{proc.stderr}"
    out = json.loads(proc.stdout)
    assert abs(float(out["difference_pp"]) - 4.875102124125449) < 1e-12
    assert float(out["rounding_bound_pp"]) == 0.0
    assert out["strictly_greater_than_3pp"] is True
    assert out["amended_confirmed"] is False
