"""Compare complete LODO selections against independent archived overlap counts."""
import csv
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rootcellai.cohort import ROOT, STUDIES, Cohort, verify
import numpy as np

verify()
data = Cohort()
members = []
with (ROOT / "configs/agi_features.csv").open() as fp:
    axis = {r["h5ad_id"]:int(r["agi_col0"]) for r in csv.DictReader(fp)}
for name in ("organelle","ribosome","protoplasting","union"):
    with (ROOT / f"configs/gene_sets/{name}.csv").open() as fp:
        members.append({axis[r["agi"]] for r in csv.DictReader(fp)})
with (ROOT / "configs/reference_hvg.csv").open() as fp:
    expected = {row["outer"]: tuple(int(row[key]) for key in
                ("organelle","ribosome","protoplasting","union")) for row in csv.DictReader(fp)}
for outer, study in enumerate(STUDIES):
    genes = set(data.features(np.flatnonzero(data.study != outer)))
    observed = tuple(len(genes & m) for m in members)
    print(study, len(genes), observed, expected[study], flush=True)
    if len(genes) != 2000 or observed != expected[study]:
        raise ValueError("Reference overlap mismatch")
