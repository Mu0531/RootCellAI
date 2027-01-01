"""One isolated fit. The label table and evaluation code are outside this interface."""
import gc
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import psutil

from .fold_data import check_scope, preprocess, read_counts, read_packet, transform
from .baselines_models import fit, raw_scores
from .records import CLASSES, key, now, read_json, save, validate_arrays
from .runtime import ROOT, check_env, configure_cuda, digest, peak_memory_bytes, require


def restrict_inputs(job, folder):
    # This audit hook catches accidental Python file reads. Training only takes one
    # labeled packet, optional blind query rows, and label-free count arrays.
    source = Path(job["source"]).resolve()
    allowed = {Path(job["train"]).resolve()}
    if job["query"]:
        allowed.add(Path(job["query"]).resolve())
    private = [ROOT / k for k in ("data", "artifacts", "results", "tests")]
    private.append(source.parent)

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        if not any(path.is_relative_to(d) for d in private):
            return
        path = path.resolve()
        if (path in allowed or path.is_relative_to(folder)
                or (path.parent == source and path.suffix == ".bin")):
            return
        raise PermissionError("Training cannot read reference or unrelated fold files")
    sys.addaudithook(guard)


def run(job_file):
    check_env()
    proc = psutil.Process()
    start, clock = now(), perf_counter()
    job = read_json(job_file)
    folder = Path(job_file).resolve().parent
    task, source = job["task"], Path(job["source"])
    require(key(task) == folder.name, "Task ID")
    restrict_inputs(job, folder)
    model, width = task["model"], job["width"]
    bench = task["split_type"] == "benchmark"
    require(bench == (job["query"] is None), "Blind query or benchmark required")
    torch = None
    if model == "mlp":
        torch = configure_cuda(task["seed"])
        torch.cuda.reset_peak_memory_stats()
    timings = dict(preprocess=0., train=0., inference=0., disk=0.)
    peaks = {}

    def stage(name, fn, *args, **kwargs):
        if torch is not None:
            torch.cuda.synchronize()
        t = perf_counter()
        value = fn(*args, **kwargs)
        if torch is not None:
            torch.cuda.synchronize()
        timings[name] += perf_counter() - t
        peaks[name] = peak_memory_bytes(proc)
        return value

    def load(path, is_train):
        expected = task["inputs"]["packet" if is_train else "query"]
        require(digest(path) == expected, "Changed packet")
        return read_packet(path, train=is_train)

    train = stage("disk", load, job["train"], True)
    blind = None if bench else stage("disk", load, job["query"], False)
    ids = train["ids"]
    excluded = [] if bench else blind["ids"]
    check_scope(ids, excluded)
    if bench:
        require(task["outer_fold"] not in set(train["studies"]), "Test study in benchmark")
    counts = stage("disk", read_counts, train, source, width)
    exclude = ()
    if task["ablation"] != "none":
        from .ablation import frozen_columns
        require(width == 32241 and task["ablation"] == "BCD" and
                task["config_hash"] == key(job["config"]) and
                task["union_sha256"] == job["config"]["union_sha256"], "Ablation config")
        exclude = frozen_columns(task["union_sha256"], task["inputs"]["agi"])
    x, state = stage("preprocess", preprocess, counts, ids, exclude)
    check_scope(ids, excluded, hvg=state["hvg_ids"], scaler=state["scaler_ids"], model=counts.ids)
    del counts
    gc.collect()
    model_obj, parameters, size = stage("train", fit, model, x, train["y"], task["seed"])
    if bench:
        n = job["inference_rows"]
        require(0 < n <= len(ids), "Invalid training slice")
        xq, qids = x[:n], ids[:n]
    else:
        q = stage("disk", read_counts, blind, source, width)
        xq = stage("preprocess", transform, q, state)
        qids = q.ids
        del q
    scores = stage("inference", raw_scores, model, model_obj, xq)
    out = dict(**state, fit_ids=ids, ids=qids, scores=scores, classes=np.array(CLASSES),
               width=np.array(width), **{"model_" + k: v for k, v in parameters.items()})
    checksum = stage("disk", save, folder / "fit.npz", out,
                     lambda f: validate_arrays(f, model, ids, qids))
    info = dict(task=task, status="complete", command=sys.orig_argv, start=start, end=now(),
                runtime_s=perf_counter() - clock, seconds=timings, peaks_after_stage_bytes=peaks,
                peak_working_set=peak_memory_bytes(proc),
                peak_vram_allocated=torch.cuda.max_memory_allocated() if torch else 0,
                peak_vram_reserved=torch.cuda.max_memory_reserved() if torch else 0,
                environment=job["environment"], config=job["config"], model_size=size,
                output_sha256=checksum, output_path=str(folder / "fit.npz"),
                inference_input="training slice" if bench else "blind query",
                train_n=len(x), inference_n=len(xq), attempt=job["attempt"])
    save(folder / "metadata.json", info)


if __name__ == "__main__":
    run(sys.argv[1])
