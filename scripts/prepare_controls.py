"""Reproduce archived split IDs and construct fixed, training-only gene controls."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from reference_splits import build

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rootcellai.cohort import Cohort, DATA, STUDIES, GENES, sha

DEST = ROOT / "artifacts/controls/plan"
CATALOG = ROOT / "configs/gene_sets"
PANELS = {"B": ("organelle", 120), "C": ("ribosome", 246), "D": ("protoplasting", 3533)}
SPLITS = {
    "outer": "089b8e4585524940e95fa4c439d741e7ef69c0bb77ebe3bc8e310d1e037ccf0f",
    "inner": "d30f4e78023002b6673a123adcd3602983f05d098f61db0e16c02eeba4b0bb60",
}


def split_data():
    cells = pd.read_csv(DATA / "closed.csv").set_index("stable_id")
    outer, inner = build(cells)[:2]
    for name, df in (("outer", outer), ("inner", inner)):
        raw = df.to_csv(index=False, lineterminator="\n").encode()
        if hashlib.sha256(raw).hexdigest() != SPLITS[name]:
            raise ValueError(f"Unverified {name} membership")
    if not np.array_equal(outer.stable_id, cells.index):
        raise ValueError("Column order")
    folds = {}
    for i, s in enumerate(STUDIES):
        held = outer.study.eq(s).to_numpy()
        folds[f"out{i}"] = np.where(held, 1, 0).astype("i1")
        sub = inner[inner.outer == s]
        if not np.array_equal(sub.stable_id, cells.index[~held]):
            raise ValueError("Inner fold order")
        for mode in ["A","B"]:
            for j, q in enumerate(STUDIES):
                if i == j:
                    continue
                code = np.full(len(cells), -1, dtype="i1")
                code[~held] = sub[mode].eq(q).to_numpy()
                folds[f"{mode}{i}_{j}"] = code
    for j in range(1,6):
        folds[f"strat{j}"] = outer.random_fold.eq(j).to_numpy(dtype="i1")
    if len(folds) != 33:
        raise ValueError("Wrong fold count")
    return folds


def panels():
    with (ROOT / "configs/agi_features.csv").open() as f:
        names = [r["h5ad_id"] for r in csv.DictReader(f)]
    axis = {s:i for i,s in enumerate(names)}
    if len(axis) != GENES:
        raise ValueError("Wrong gene axis")
    for line in (CATALOG / "SHA256SUMS").read_text().splitlines():
        digest, key = line.split()
        if hashlib.sha256((CATALOG / key).read_bytes().replace(b"\r\n",b"\n")).hexdigest() != digest:
            raise ValueError("Changed gene panel " + key)
    masks = {}
    for name, (path, size) in PANELS.items():
        with (CATALOG / (path + ".csv")).open() as fp:
            genes = np.array(sorted(axis[r["agi"]] for r in csv.DictReader(fp)))
        if len(genes) != size or len(np.unique(genes)) != size:
            raise ValueError("Invalid reference panel")
        masks[name] = genes
    with (CATALOG / "union.csv").open() as fp:
        union = sorted(axis[r["agi"]] for r in csv.DictReader(fp))
    if len(union) != 3873 or not np.array_equal(np.unique(np.concatenate(list(masks.values()))), union):
        raise ValueError("Invalid gene union")
    return np.array(names), masks


def matched(mean, masks, outer):
    # Zero expression has its own stratum. Identical means always stay together.
    bounds = np.unique(np.quantile(mean[mean>0], np.arange(1,20)/20))
    bins = np.where(mean == 0, 0, np.searchsorted(bounds, mean, side="right")+1)
    allowed = np.ones(len(mean), dtype=bool)
    allowed[np.concatenate(list(masks.values()))] = False
    groups = np.unique(bins)
    pool = {g:np.flatnonzero(allowed & (bins == g)) for g in groups}
    derived = {}
    for number, (key, panel) in enumerate(sorted(masks.items())):
        target = np.bincount(bins[panel], minlength=int(bins.max())+1)
        if any(target[g] > len(pool[g]) for g in groups):
            raise ValueError("Insufficient eligible controls")
        for rep in range(10):
            seed = 2026122700 + outer*100 + number*10 + rep
            rng = np.random.default_rng(seed)
            genes = np.sort(np.concatenate([rng.choice(pool[g], int(target[g]), replace=False)
                                            for g in groups]))
            if (len(np.unique(genes)) != len(panel) or not allowed[genes].all()
                    or not np.array_equal(np.sort(bins[genes]), np.sort(bins[panel]))):
                raise ValueError("Expression match failed")
            derived[f"{key}{rep:02d}"] = (seed, genes)
    return bins, derived


def main():
    if (DEST / "manifest.json").exists():
        raise RuntimeError("Existing frozen plan. Verify it instead of regenerating.")
    DEST.mkdir(parents=True, exist_ok=True)
    c = Cohort()
    folds = split_data()
    print("Verified both split hashes, 33 folds", flush=True)
    names, masks = panels()
    totals = np.zeros((4,GENES))
    for i, study in enumerate(STUDIES):
        for _, x in c.blocks(np.flatnonzero(c.study == i)):
            totals[i] += np.bincount(x.indices, x.data.astype(float), minlength=GENES)
        print("Aggregated", study, flush=True)
    draws, seeds, strata = {}, {}, {}
    for outer in range(4):
        train = folds[f"out{outer}"] == 0
        if not np.array_equal(train, c.study != outer):
            raise ValueError("Holdout leak")
        means = totals[np.arange(4) != outer].sum(axis=0) / train.sum()
        bins, panel_draws = matched(means, masks, outer)
        strata[f"mean{outer}"], strata[f"bin{outer}"] = means, bins
        for name, (seed, genes) in panel_draws.items():
            key = f"out{outer}_{name}"
            draws[key], seeds[key] = genes, seed
    np.savez(DEST / "splits.npz", **folds)
    np.savez(DEST / "deletions.npz", **masks, **draws)
    np.savez(DEST / "training_means.npz", **strata)
    with (DEST / "random_genes.csv").open("w", newline="") as fp:
        out = csv.writer(fp, lineterminator="\n")
        out.writerow(["split_panel_draw","seed","agi","agi_col0","expression_bin"])
        for key, indices in draws.items():
            for idx in indices:
                out.writerow([key, seeds[key], names[idx], idx, strata["bin"+key[3]][idx]])
    files = ["splits.npz", "deletions.npz", "training_means.npz", "random_genes.csv"]
    proof = dict(reference_splits=SPLITS, inputs=sha(DATA/"closed.csv"), seeds=seeds,
                 genes={key:len(v) for key,v in masks.items()}, draws=len(draws),
                 files={f:sha(DEST/f) for f in files})
    tmp = DEST / "manifest.json.tmp"
    tmp.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    tmp.replace(DEST / "manifest.json")
    print("Matched", len(draws), "study-specific panels", flush=True)


if __name__ == "__main__":
    main()
