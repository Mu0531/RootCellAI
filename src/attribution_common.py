"""Authenticated file access for the prespecified attribution analyses."""
import csv
import io
import os
from pathlib import Path
import numpy as np

from .calibration_common import CPU, GPU, SINGLE_SEED_MLP, ENS, MODELS, STUDIES, checked, index, load_npz, manifest
from .records import CLASSES, key, read_json, save
from .runtime import ROOT, SEED, digest, require

ATTRIBUTION_DIR = ROOT / "artifacts/attribution"
FIT = ATTRIBUTION_DIR / "ablation"
REPORT = ROOT / "results/attribution"
FROZEN = ROOT / "configs/attribution"
SINGLE = MODELS[:-1]
SKIP = "not run (excluded by design)"
PIN = "8ca49de3d9d9d6816bb1d2b5279bfa4d84c21ac4edd12578df9334e576f997e7"


def jobs(base):
    data = read_json(checked(FIT/"index.json", PIN)) if base == FIT else index(base)
    out = {}
    for j in data["jobs"]:
        if j["model"] == "centroid" or j.get("seed", SEED) != SEED:
            continue
        name = SINGLE_SEED_MLP if j["model"] == "mlp" else j["model"]
        out[name, j["design"], j["outer"], j["fold"]] = j
    return out


def task(base, job):
    path = base / "tasks" / job["id"]
    meta = read_json(checked(path/"complete.json", job["marker_sha256"]))
    spec = meta["task"]
    require(meta["status"] == "complete" and key(spec) == job["id"] and
            (spec["model"], spec["split_type"], spec["outer_fold"], spec["inner_fold"],
             spec["seed"]) == (job["model"], job["design"], job["outer"], job["fold"], SEED),
            "Fit identity")
    return checked(path/"fit.npz", meta["outputs"]["fit.npz"])


def original(model):
    return GPU if model.startswith("mlp") else CPU


def assembled(base, name):
    return load_npz(checked(base/"assembled"/name, manifest(base)[name]))


def truth():
    a = assembled(CPU, "truth.npz")
    require(len(set(a["ids"])) == len(a["ids"]) == 52384 and
            np.array_equal(a["classes"], CLASSES), "Closed cohort")
    return a


def get_scores(model, design="LODO"):
    a = assembled(original(model), f"{model}-{design}-all.npz")
    return a["ids"], a["probability" if model == ENS else "raw"].astype(float)


def collect(model, design, held, ids, slots):
    out = np.empty((len(ids), 6), float)
    table = jobs(FIT)
    for f in np.unique(slots):
        use = slots == f
        outer = f if design == "LODO" else held
        j = table[model, design, outer, str(f)]
        a = load_npz(task(FIT, j), ["ids", "scores", "classes"])
        require(np.array_equal(a["ids"], ids[use]) and np.array_equal(a["classes"], CLASSES)
                and a["scores"].shape == (use.sum(), 6), "Out-of-fold identity")
        out[use] = a["scores"]
    require(np.isfinite(out).all(), "Nonfinite logits")
    return out


def table(name, rows, ablation=False):
    rows = list(rows)
    if ablation:
        rows = [dict(r, status="done") for r in rows] + [dict(model=ENS, status=SKIP)]
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n", restval="NA")
    w.writeheader()
    for row in rows:
        w.writerow({k: "NA" if v is None else v for k, v in row.items()})
    p = REPORT / (name + ".csv")
    tmp = p.with_suffix(".part")
    tmp.write_bytes(buf.getvalue().encode("utf8"))
    os.replace(tmp, p)
    return digest(p)


def locks():
    path = ATTRIBUTION_DIR/"lock.json"
    marker = read_json(ATTRIBUTION_DIR/"locked.json")
    require(marker["index"] == PIN, "Fit index")
    return read_json(checked(path, marker["sha256"]))
