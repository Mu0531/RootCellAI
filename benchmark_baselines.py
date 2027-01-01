"""Training-side resource measurements only. No held-out scores or labels."""
from collections import Counter
import json
from time import perf_counter

from src.baselines_inputs import AUDIT, DATA, OUT, benchmark_input, rows
from src.records import now, read_json, save
from src.runtime import ROOT, require
from src.tasks import dispatch, resources

MODELS = ("centroid", "logreg", "lgbm", "mlp")


def budget(records):
    counts = Counter(r["design"] for r in rows(AUDIT / "folds.csv"))
    require(counts == {"LODO": 4, "random": 5, "A": 12, "B": 12}, "Frozen fit counts")
    estimates = {}
    for model in MODELS:
        by = {k: v if model != "centroid" or k in ("LODO", "random") else 0
              for k, v in counts.items()}
        n = sum(by.values())
        estimates[model] = dict(by_design=by, fits=n, projection_s=n * records[model]["wall_s"])
    single = records["mlp"]["wall_s"]
    matched = estimates["mlp"]["fits"]
    total = 3 * matched * single
    return dict(single_seed=estimates, single_seed_fits=sum(e["fits"] for e in estimates.values()),
                single_seed_s=sum(e["projection_s"] for e in estimates.values()),
                baselines_cpu_s=sum(estimates[m]["projection_s"] for m in MODELS[:3]),
                three_seeds=dict(matched_seeds=3, full_fits=3 * matched, full_s=total,
                        additional_fits=2 * matched, additional_s=2 * matched * single,
                        lodo_and_calibration_only_fits=3 * (matched - counts["random"]),
                        lodo_and_calibration_only_s=3 * (matched - counts["random"]) * single,
                        ceiling_s=86400, eligible=total <= 86400))


def main():
    start = now()
    free = resources(True)
    print("Free bytes before input checks", free, flush=True)
    t0 = perf_counter()
    path, provenance, held, n = benchmark_input()
    setup_s = perf_counter() - t0
    print("LODO omitted", held, "training-slice inference rows", n, flush=True)
    records = {}
    for model in MODELS:
        print(model, "pre-dispatch free bytes", resources(True), flush=True)
        folder, action = dispatch(directory=OUT / "benchmarks", model=model, source=DATA,
                                  train=path, inputs=provenance, design="benchmark",
                                  outer=held, fold=None, inference_rows=n)
        m = read_json(folder / "metadata.json")
        require(m["train_n"] == 44634 and m["inference_n"] == 7750 and
                m["inference_input"] == "training slice", "Benchmark cohort")
        if model == "mlp":
            require(len(m["model_size"]["train_loss"]) == 30 and m["peak_vram_allocated"] > 0,
                    "Incomplete GPU benchmark")
        kept = ("seconds", "wall_s", "runtime_s", "free_before", "min_available_ram",
                "peak_working_set", "peak_vram_allocated", "peak_vram_reserved", "train_n",
                "inference_n", "inference_input", "output_sha256", "start", "finished",
                "config", "task", "attempt")
        records[model] = {k: m[k] for k in kept}
        records[model]["id"] = folder.name
        records[model]["size"] = {k: v for k, v in m["model_size"].items() if k != "train_loss"}
        if model == "mlp":
            records[model]["epochs_run"] = len(m["model_size"]["train_loss"])
        print(model, action, "wall_s", round(m["wall_s"], 3),
              "peak working set", m["peak_working_set"], flush=True)
    summary = dict(start=start, end=now(), omitted=held, initial_free_bytes=free,
                   input_check_and_pack_s=setup_s, measurements=records, budget=budget(records))
    save(ROOT / "results/baselines/benchmark.json", summary)
    print(json.dumps(summary["budget"], indent=2))


if __name__ == "__main__":
    main()
