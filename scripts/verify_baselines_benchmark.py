"""Recount local benchmark evidence without fitting a model or reading any truth table."""
import csv

import numpy as np

from src.runtime import ROOT, digest, require
from src.records import completed, key, read_json


def main():
    report = read_json(ROOT / "results/baselines/benchmark.json")
    prefix = ROOT / "artifacts/baselines"
    outer = ROOT / "artifacts/splits/outer.csv"
    held = report["omitted"]
    require(held == "SRP173393", "Unexpected omitted study")
    with outer.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    fit_ids = np.array(sorted(r["stable_id"] for r in rows if r["study"] != held))
    omitted = {r["stable_id"] for r in rows if r["study"] == held}
    require(len(omitted) == 7750 and len(set(fit_ids)) == len(fit_ids) == 44634
            and not omitted.intersection(fit_ids), "Unexpected split")
    packet = prefix / "inputs/benchmark/train.npz"
    with np.load(packet, allow_pickle=False) as f:
        require(np.array_equal(f["ids"], fit_ids), "Wrong benchmark input order")
    transforms = []
    elapsed = {}
    models = ("centroid", "logreg", "lgbm", "mlp")
    for model in models:
        summary = report["measurements"][model]
        folder = prefix / "benchmarks" / summary["id"]
        task = summary["task"]
        require(key(task) == folder.name and task["model"] == model and
                task["outer_fold"] == held and task["split_type"] == "benchmark",
                "Wrong task")
        require(digest(packet) == task["inputs"]["packet"] and
                digest(outer) == task["inputs"]["splits"]["outer.csv"], "Source mismatch")
        require(completed(folder, task, fit_ids, fit_ids[:7750]), "Invalid completion marker")
        meta = read_json(folder / "metadata.json")
        require(meta["inference_input"] == "training slice" and meta["peak_working_set"] > 0
                and meta["config"]["environment_sha256"] == key(meta["environment"])
                and task["config_hash"] == key(meta["config"]), "Metadata mismatch")
        require(all(summary[k] == meta[k] for k in summary.keys() & meta.keys()), "Summary mismatch")
        require(meta["environment"]["lightgbm_threads"] == 12 and
                set(meta["environment"]["threads"].values()) == {12}, "Thread count")
        if model == "mlp":
            require(len(meta["model_size"]["train_loss"]) == 30 and
                    meta["peak_vram_reserved"] >= meta["peak_vram_allocated"] > 0, "GPU fit")
        with np.load(folder / "fit.npz", allow_pickle=False) as f:
            transforms.append([f[k] for k in ("hvg", "mean", "scale")])
            require(not ({"truth", "y", "labels"} & set(f.files)), "Unexpected labels in output")
        elapsed[model] = summary["wall_s"]
    for selection, mean, scale in transforms[1:]:
        np.testing.assert_array_equal(selection, transforms[0][0])
        for value, ref in zip((mean, scale), transforms[0][1:], strict=True):
            np.testing.assert_allclose(value, ref, atol=1e-6, rtol=1e-5)
    single_seed = sum(elapsed[k] * (9 if k == "centroid" else 33) for k in models)
    three_seeds = elapsed["mlp"] * 99
    budget = report["budget"]
    require(budget["single_seed_fits"] == 108 and np.isclose(single_seed, budget["single_seed_s"])
            and np.isclose(three_seeds, budget["three_seeds"]["full_s"])
            and budget["three_seeds"]["eligible"] == (three_seeds <= 86400), "Time budget mismatch")
    print("Verified 4 completed tasks, matched transforms, 44634 training IDs,",
          "7750 training-only query IDs, no omitted IDs, 108 initial fits and 99 neural network fits projected.")


if __name__ == "__main__":
    main()
