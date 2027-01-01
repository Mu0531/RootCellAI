"""Checks for the public source archive and the summaries it references."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_distribution_paths():
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        pytest.skip("This check needs the Git index")
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    documents = {
        "README.md", "ANALYSIS.md", "RESULTS.md", "DATA.md",
        "protocols/four-study.md", "report/RootCellAI_Report.md",
        "rootcell-annotate/README.md", "scripts/exploratory_v1/README.md", "tables/README.md",
    }
    archives = {
        "preregistration/RootCellAI_v2_PREREG_v1.0_EN.zip",
        "preregistration/amendment1/amendment1_bundle.zip",
    }
    local_formats = {
        ".h5ad", ".h5", ".hdf5", ".mtx", ".npz", ".npy", ".rds", ".rdata", ".pkl",
        ".pickle", ".joblib", ".pt", ".pth", ".onnx", ".parquet", ".feather", ".bin",
        ".log", ".docx", ".xlsx", ".key", ".pem", ".gz", ".7z", ".whl", ".tsv",
    }
    for name in filter(None, files):
        path = Path(name)
        assert not (ROOT / path).is_symlink(), name
        assert not set(path.parts) & {"artifacts", "logs", "private", "weights", "raw", "interim", "processed"}, name
        assert path.suffix.lower() not in local_formats, name
        if name.startswith("data/"):
            assert name.startswith("data/metadata/"), name
        if path.suffix.lower() == ".md":
            assert name in documents or name.startswith("preregistration/"), name
        if path.suffix.lower() == ".zip":
            assert name in archives, name
        if any(part.startswith(".") for part in path.parts):
            assert name in {".gitattributes", ".gitignore", ".dockerignore", ".github/workflows/ci.yml"}, name


def test_four_study_inputs():
    """Check the distributed subset of the cohort inventory against checkout bytes."""
    path = ROOT / "results/cohort_audit/v12/inputs.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    available = 0
    for row in rows:
        if row["path"].startswith("data/interim/"):
            continue
        data = (ROOT / row["path"]).read_bytes()
        assert len(data) == int(row["bytes"]), row["path"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]
        available += 1
    assert available == 9


def test_annotation_study_counts():
    settings = ROOT / "rootcell-annotate/src/rootcell_annotate/settings"
    studies = json.loads((settings / "studies.json").read_text(encoding="utf-8"))
    with (ROOT / "preregistration/support_k9.csv").open(encoding="utf-8-sig", newline="") as stream:
        expected = {row["study"]: int(row["six"]) for row in csv.DictReader(stream)}
    assert len(expected) == 9
    assert {s["study"]: sum(s["libraries"].values()) for s in studies} == expected
