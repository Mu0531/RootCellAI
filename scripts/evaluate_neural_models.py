"""Assemble all member logits and mean probabilities, scoring outer designs only."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import precision_recall_curve

from run_neural_models import CPU, INDEX, RUN, SEEDS, inputs, packets
from scripts.evaluate_baselines import STUDIES, save_csv
from src.evaluate import classify, ensemble, probabilities
from src.records import CLASSES, completed, key, now, read_json, save
from src.runtime import ROOT, digest, require
from src.tasks import resources, serial

PACK = RUN / "assembled"
OUT = ROOT / "results/neural_models/classification"
NAMES = {seed: f"mlp_{seed}" for seed in SEEDS}
MODELS = (*NAMES.values(), "mlp_ens")


def fit_row(folder, job, meta):
    return dict(seed=job["seed"], design=job["design"], outer=job["outer"], fold=job["fold"],
                task_id=folder.name, **{k: meta[k] for k in (
                    "train_n", "inference_n", "start", "finished", "wall_s", "peak_working_set",
                    "peak_vram_allocated", "peak_vram_reserved", "min_available_ram",
                    "attempt", "output_sha256")}, **{k + "_s": v for k, v in meta["seconds"].items()},
                **{k: meta["environment"][k] for k in (
                    "device", "cuda_build", "deterministic", "matmul_precision", "cublas", "precision")})


def assemble(jobs, index, paths, ids, slots, seed, fits):
    raw = np.empty((len(ids), 6), dtype=np.float32)
    seen = np.zeros(len(ids), bool)
    for job in jobs:
        split = job["design"], job["outer"], job["fold"]
        tr, va, a, b = paths[split]
        folder = RUN / "tasks" / job["id"]
        marker = folder / "complete.json"
        require(digest(marker) == job["marker_sha256"], "Marker")
        task = read_json(marker)["task"]
        require(task["code_revision"] == index["revision"] and key(task) == job["id"] and
                task["inputs"] == dict(index["inputs"], packet=a, query=b) and
                task["seed"] == seed and task["model"] == "mlp" and
                (task["split_type"], task["outer_fold"], task["inner_fold"]) == split, "Task")
        mask = slots == job["fold"]
        with np.load(tr) as train, np.load(va) as query:
            require(mask.any() and not seen[mask].any() and "y" not in query and
                    np.array_equal(query["ids"], ids[mask]) and
                    completed(folder, task, train["ids"], ids[mask]), "Fold coverage")
        with np.load(folder / "fit.npz") as f:
            require(f["scores"].dtype == np.float32, "Logit precision")
            raw[mask] = f["scores"]
        seen[mask] = True
        fits.append(fit_row(folder, job, read_json(folder / "metadata.json")))
    require(seen.all(), "Missing fold")
    return dict(ids=ids, fold=slots, classes=np.array(CLASSES), raw=raw, probability=probabilities(raw))


def score(data, model, design, truth, curves):
    reports = {}
    y, ids, study = truth["labels"], truth["ids"], truth["studies"]
    for s in (*STUDIES, "pooled"):
        mask = study == s if s != "pooled" else np.ones(len(y), bool)
        values = data["probability" if model == "mlp_ens" else "raw"]
        reports[s] = classify(data["ids"][mask], values[mask], ids[mask], y[mask], model)
        if s != "pooled":
            p, r, _ = precision_recall_curve(y[mask] == 2, data["probability"][mask, 2])
            curves[f"{s}_{model}_{design}"] = np.stack([r, p])
    return reports


def main():
    start = now()
    resources(False)
    index = read_json(INDEX)
    require(index["status"] == "complete" and len(index["jobs"]) == 99 and
            index["inputs"] == inputs(), "Invalid index")
    paths = packets()
    base = CPU / "assembled"
    locked = read_json(base / "manifest.json")["arrays"]
    require(all(digest(base / k) == sha for k, sha in locked.items()), "CPU array changed")
    with np.load(base / "truth.npz") as z:
        truth = dict(z)
    groups = defaultdict(lambda: defaultdict(list))
    for job in index["jobs"]:
        d = job["design"]
        groups[d, job["outer"] if d in ("A", "B") else "all"][job["seed"]].append(job)
    require(len(groups) == 10, "Missing design")
    fits, files, curves = [], {}, {}
    reports = {m: {} for m in MODELS}
    for (d, h), jobs in sorted(groups.items()):
        with np.load(base / f"logreg-{d}-{h}.npz") as ref:
            ids, slots = ref["ids"], ref["fold"]
            require(np.array_equal(ref["classes"], CLASSES) and
                    np.array_equal(ids, truth["ids"][truth["studies"] != h]), "CPU IDs")
        members = {seed: assemble(jobs[seed], index, paths, ids, slots, seed, fits)
                   for seed in SEEDS}
        data = {NAMES[k]: v for k, v in members.items()}
        data["mlp_ens"] = ensemble(members)
        for m, output in data.items():
            name = f"{m}-{d}-{h}.npz"
            files[name] = save(PACK / name, output)
            if h == "all":
                reports[m][d] = score(output, m, d, truth, curves)
    require(len(fits) == 99 and len(curves) == 32, "Incomplete outputs")
    files["pr.npz"] = save(PACK / "pr.npz", curves)
    OUT.mkdir(exist_ok=True, parents=True)
    save_csv(OUT / "fits.csv", fits)
    save(OUT / "metrics.json", reports)
    save(PACK / "manifest.json", dict(start=start, end=now(), command=sys.orig_argv,
         inputs=digest(INDEX), arrays=files, truth=locked["truth.npz"],
         evaluation_script=digest(Path(__file__)), aggregation="mean of uncalibrated probabilities",
         outputs={name: digest(OUT / name) for name in ("metrics.json", "fits.csv")}))
    print("99 fits, 30 member and 10 ensemble groups, 32 PR curves, 40 outer metric sets.")


if __name__ == "__main__":
    with serial():
        main()
