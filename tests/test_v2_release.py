"""Unit tests for RootCellAI v2.0 aggregate summary tables and K=9 preregistration package."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
import sys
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
