"""Independent replay of neural network classification including the frozen CPU comparison."""
from pathlib import Path

import numpy as np

from run_neural_models import INDEX, RUN, inputs
from scripts import verify_baselines_classification as cpu
from src.records import key, now, read_json, save, validate_arrays
from src.runtime import ROOT, digest, require
from src.tasks import serial
from src.verify_results import verify_classification, verify_ensemble

PACK = RUN / "assembled"
OUT = ROOT / "results/neural_models/classification"
SEEDS = (20261222, 20261223, 20261224)


def verify_fits(index, ref, groups, baseline_jobs):
    config = read_json(ROOT / "results/baselines/benchmark.json")["measurements"]["mlp"]["config"]
    env = read_json(ROOT / "results/baselines/environment.json")
    table = list(cpu.rows(OUT / "fits.csv"))
    costs = {row["task_id"]: row for row in table}
    require(len(table) == len(costs) == len(index["jobs"]) == 99, "Resource records")
    baseline = {(j["design"], j["outer"], j["fold"]): cpu.RUN / "tasks" / j["id"]
                for j in baseline_jobs if j["model"] == "logreg"}
    work = {}
    intervals = []
    for job in index["jobs"]:
        d, h, j, seed = (job[k] for k in ("design", "outer", "fold", "seed"))
        split = d, h, j
        query = groups[split]
        pool = set(ref) if d in ("LODO", "random") else set(ref) - groups["LODO", h, h]
        tr, va = sorted(pool - query), sorted(query)
        folder = RUN / "tasks" / job["id"]
        row = costs.pop(job["id"])
        require(digest(folder / "complete.json") == job["marker_sha256"], "Marker hash")
        marker = read_json(folder / "complete.json")
        meta = read_json(folder / "metadata.json")
        task = marker["task"]
        packet = cpu.RUN / "inputs" / f"{d}-{h}-{j}"
        expected = dict(index["inputs"], packet=digest(packet / "train.npz"),
                        query=digest(packet / "query.npz"))
        require(key(task) == job["id"] == marker["id"] and meta["task"] == task and
                marker["status"] == meta["status"] == "complete" and
                marker["outputs"] == {k: digest(folder / k) for k in ("metadata.json", "fit.npz")}
                and marker["outputs"]["fit.npz"] == meta["output_sha256"], "Task checksum")
        require(task["model"] == job["model"] == "mlp" and task["inputs"] == expected and
                task["data_version"] == expected["data_version"] and
                task["protocol_version"] == "v1.2.1" and task["code_revision"] == index["revision"]
                and task["seed"] == seed and seed in SEEDS and
                (task["split_type"], task["outer_fold"], task["inner_fold"]) == split and
                task["calibration"] == task["ablation"] == "none", "Task fields")
        losses = meta["model_size"]["train_loss"]
        require(meta["config"] == dict(config, query_rows=len(va)) and
                task["config_hash"] == key(meta["config"]) and len(losses) == 30 and
                np.isfinite(losses).all() and meta["environment"] == env and
                meta["inference_input"] == "blind query" and meta["train_n"] == len(tr) and
                meta["inference_n"] == len(va) and meta["peak_working_set"] > 0 and
                meta["peak_vram_reserved"] >= meta["peak_vram_allocated"] > 0, "Fit metadata")
        intervals.append((meta["start"], meta["finished"]))
        for name, value in row.items():
            if name == "task_id":
                continue
            if name in job:
                expected_value = job[name]
            elif name in meta:
                expected_value = meta[name]
            elif name in env:
                expected_value = env[name]
            else:
                expected_value = meta["seconds"][name.removesuffix("_s")]
            require(value == str(expected_value), f"Resource {name}")
        validate_arrays(folder / "fit.npz", "mlp", tr, va)
        with np.load(folder / "fit.npz") as fit, np.load(baseline[split] / "fit.npz") as cpu_fit:
            require(fit["scores"].dtype == np.float32 and
                    not {"labels", "truth", "y"}.intersection(fit.files) and
                    sum(fit[k].size for k in fit.files if k.startswith("model_")) ==
                    meta["model_size"]["parameters"], "MLP archive")
            for k in ("ids", "fit_ids", "classes", "hvg", "scaler_ids", "hvg_ids"):
                require(np.array_equal(cpu_fit[k], fit[k]), "Baseline mismatch " + k)
            for k in ("mean", "scale"):
                cpu.close_array(cpu_fit[k], fit[k])
        work[seed, d, h, j] = folder
    intervals.sort()
    require(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "Overlapping workers")
    require(set(work) == {(s, *k) for s in SEEDS for k in groups}, "Missing seed or split")
    return work


def verify_outer(data, values, name, d, ref, reports, curves):
    ids = data["ids"]
    expected = np.array(sorted(ref))
    labels = np.array([ref[k][1] for k in expected])
    study = np.array([ref[k][0] for k in expected])
    for s in (*cpu.STUDIES, "pooled"):
        mask = study == s if s != "pooled" else np.ones(len(ids), bool)
        verify_classification(reports[name][d][s], ids[mask], labels[mask], expected[mask],
                              values[mask], data["classes"], name)
        if s != "pooled":
            cpu.check_curves(curves.pop(f"{s}_{name}_{d}"), labels[mask], data["probability"][mask, 2])


def verify_groups(work, ref, groups, reports):
    with np.load(PACK / "pr.npz") as z:
        curves = dict(z)
    require(len(curves) == 32, "Curve count")
    count = 0
    designs = [("random", "all"), ("LODO", "all")]
    designs.extend((d, h) for d in ("A", "B") for h in cpu.STUDIES)
    for d, h in designs:
        ids = sorted(k for k in ref if ref[k][0] != h)
        lookup = {k: j for (design, outer, j), cells in groups.items()
                  if d == design and (outer == h or d == "LODO") for k in cells}
        folds = np.array([lookup[k] for k in ids])
        for m in cpu.MODELS if h == "all" else cpu.MODELS[1:]:
            with np.load(cpu.PACK / f"{m}-{d}-{h}.npz") as base:
                require(base["ids"].tolist() == ids and base["classes"].tolist() == cpu.LABELS
                        and np.array_equal(base["fold"], folds), "CPU fold mismatch")
        members = {}
        for seed in SEEDS:
            with np.load(PACK / f"mlp_{seed}-{d}-{h}.npz") as z:
                members[seed] = dict(z)
            for j in np.unique(folds):
                folder = work[seed, d, j if d == "LODO" else h, j]
                with np.load(folder / "fit.npz") as fit:
                    require(np.array_equal(fit["scores"], members[seed]["raw"][folds == j]),
                            "Logits changed")
        with np.load(PACK / f"mlp_ens-{d}-{h}.npz") as z:
            combined = dict(z)
        p = verify_ensemble(members, combined, ids, folds)
        count += len(ids)
        if h == "all":
            for seed, member in members.items():
                verify_outer(member, member["raw"], f"mlp_{seed}", d, ref, reports, curves)
            verify_outer(combined, p, "mlp_ens", d, ref, reports, curves)
    require(not curves and count == 8 * len(ref), "Incomplete replay")
    return count


def main():
    index, manifest = read_json(INDEX), read_json(PACK / "manifest.json")
    require(index["status"] == "complete" and index["inputs"] == inputs() and
            manifest["inputs"] == digest(INDEX) and manifest["evaluation_script"] ==
            digest(ROOT / "scripts/evaluate_neural_models.py") and
            manifest["truth"] == digest(cpu.PACK / "truth.npz"), "Provenance")
    cpu_manifest = read_json(cpu.PACK / "manifest.json")
    for receipt, pack, out, n, t in ((cpu_manifest, cpu.PACK, cpu.OUT, 24, 8),
                                     (manifest, PACK, OUT, 41, 2)):
        for field, path, size in (("arrays", pack, n), ("outputs", out, t)):
            require(len(receipt[field]) == size and all(digest(path / k) == v
                    for k, v in receipt[field].items()), "Changed arrays or results")
    ref = cpu.load_truth()
    groups = cpu.assignments(ref)
    baseline = read_json(cpu.RUN / "index.json")
    covered = cpu.verify_jobs(baseline, ref, groups)
    scores = read_json(cpu.OUT / "metrics.json")
    cpu.verify_scores(covered, ref, scores)
    cpu.verify_exports(scores)
    print(now(), "Verified baseline CPU results, independent labels and all 33 partitions.", flush=True)
    work = verify_fits(index, ref, groups, baseline["jobs"])
    n = verify_groups(work, ref, groups, read_json(OUT / "metrics.json"))
    stats = dict(fits=len(work), partitions=len(groups), cohort=len(ref), member_rows=3*n,
                 ensemble_rows=n, outer_groups=8, inner_groups=32, metric_sets=40, pr_curves=32,
                 cpu_fits=75, atol=1e-6, rtol=1e-5, source=digest(ROOT / "src/verify_results.py"),
                 audit_driver=digest(Path(__file__)), manifest=digest(PACK / "manifest.json"),
                 result_hashes=manifest["outputs"])
    save(OUT / "verification.json", stats)
    print(now(), "Verified", stats)


if __name__ == "__main__":
    with serial():
        main()
