"""Serial cross-platform dispatcher. Keep failure records outside the completion marker."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import warnings

import psutil

from .fold_data import check_scope, read_packet
from .gate1_models import PARAMS
from .records import completed, key, now, read_json, save, validate_arrays
from .runtime import ROOT, SEED, check_env, digest, peak_memory_bytes, require


def revision():
    git = shutil.which("git")
    commit = "unknown"
    history_dir = ROOT / ".local/rootcellai-history.git"
    if git and history_dir.exists():
        try:
            commit = subprocess.check_output(
                [git, "--git-dir=.local/rootcellai-history.git", "--work-tree=.", "log", "-1",
                 "--format=%H", "--", "src", "gate1.cmd", "uv.lock", "benchmark_gate1.py"],
                cwd=ROOT, text=True).strip()
        except subprocess.CalledProcessError:
            warnings.warn("Could not read revision from .local/rootcellai-history.git; skipping git commit pin.", stacklevel=2)
    elif git and (ROOT / ".git").exists():
        try:
            commit = subprocess.check_output(
                [git, "log", "-1", "--format=%H"],
                cwd=ROOT, text=True).strip()
        except subprocess.CalledProcessError:
            warnings.warn("Could not read revision from .git; skipping git commit pin.", stacklevel=2)
    else:
        warnings.warn("Missing git executable or repository history; skipping git commit provenance check.", stacklevel=2)
    candidates = [*sorted((ROOT / "src").rglob("*.py")), ROOT / "gate1.cmd", ROOT / "benchmark_gate1.py"]
    code = {p.relative_to(ROOT).as_posix(): digest(p) for p in candidates if p.exists()}
    return {"commit": commit, "tree_sha256": key(code)}


def resources(benchmark):
    free = dict(ram=psutil.virtual_memory().available, disk=shutil.disk_usage(ROOT).free)
    require(free["ram"] >= (6_000_000_000 if benchmark else 2 * 1024**3),
            f"Insufficient available RAM: {free}")
    require(free["disk"] >= 2 * 1024**3, f"Insufficient disk space for task outputs: {free}")
    return free


@contextmanager
def serial():
    # A second launcher cannot enter while a worker is alive.
    lock_path = ROOT / ".local/gate1.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def dispatch(*, directory, model, source, train, inputs, design, outer, fold,
             query=None, width=32241, inference_rows=None, seed=SEED):
    with serial():
        return _dispatch(directory, model, source, train, inputs, design, outer,
                         fold, query, width, inference_rows, seed)


def _dispatch(directory, model, source, train, inputs, design, outer,
              fold, query, width, inference_rows, seed):
    check_env()
    bench = design == "benchmark"
    require(bench == (query is None), "Benchmark cannot receive a held-out query")
    env_path = ROOT / "results/gate1/environment.json"
    lock_path = ROOT / "uv.lock"
    if env_path.exists():
        baseline = read_json(env_path)
        if lock_path.exists():
            require(baseline["lock_sha256"] == digest(lock_path), "Environment lock changed")
        else:
            warnings.warn("Missing uv.lock; skipping lock provenance check.", stacklevel=2)
    else:
        warnings.warn("Missing results/gate1/environment.json; skipping baseline provenance check.", stacklevel=2)
        baseline = {"lock_sha256": digest(lock_path) if lock_path.exists() else "missing"}
    require(digest(train) == inputs["packet"], "Training packet digest")
    tr = read_packet(train, train=True)
    ids = tr["ids"]
    if bench:
        qids = ids[:inference_rows]
    else:
        require(digest(query) == inputs["query"], "Query packet digest")
        qids = read_packet(query, train=False)["ids"]
        check_scope(ids, qids)
    config = dict(params=PARAMS[model], hvg=2000, flavor="seurat_v3", batch_key="study",
                  scale_target=10000, clip=10, features=width, query_rows=len(qids),
                  environment_sha256=key(baseline))
    if "union_sha256" in inputs:
        config.update(ablation="BCD", union_sha256=inputs["union_sha256"])
    task = dict(data_version=inputs["data_version"], protocol_version="v1.2.1",
                code_revision=revision(), model=model, split_type=design, outer_fold=outer,
                inner_fold=fold, seed=seed, calibration="none", ablation="none",
                config_hash=key(config), inputs=inputs)
    if "union_sha256" in inputs:
        task.update(ablation="BCD", union_sha256=inputs["union_sha256"])
    label = key(task)
    folder = directory / label
    folder.mkdir(parents=True, exist_ok=True)
    if completed(folder, task, ids, qids):
        return folder, "reused"
    attempt = len(list(folder.glob("request-*.json"))) + 1
    prior = folder / "complete.json"
    if prior.exists():
        require(task["ablation"] == "none", "Invalid ablation completion marker or output")
        os.replace(prior, folder / f"rejected-{attempt}.json")
    if task["ablation"] != "none":
        require(not (folder / "fit.npz").exists(), "Uncertified ablation fit")
    request = folder / f"request-{attempt}.json"
    cmd = [sys.executable, "-m", "src.train", str(request)]
    log = ROOT / "logs" / f"{label}-{attempt}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    job = dict(task=task, config=config, environment=baseline, source=str(source.resolve()),
               train=str(train.resolve()), query=str(query.resolve()) if query else None,
               inference_rows=inference_rows, width=width, attempt=attempt, command=cmd,
               log=str(log), start=now(), status="running")
    save(request, job)
    t0 = time.perf_counter()
    peak = 0
    low = psutil.virtual_memory().available
    try:
        free = resources(bench)
        with log.open("wb") as fh:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            try:
                monitored = psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:
                        peak = max(peak, peak_memory_bytes(monitored))
                    except psutil.NoSuchProcess:
                        break
                    low = min(low, psutil.virtual_memory().available)
                    time.sleep(0.1)
                require(proc.wait() == 0, f"Worker exited {proc.returncode}. See {log}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        meta = read_json(folder / "metadata.json")
        validate_arrays(folder / "fit.npz", model, ids, qids)
        require(meta["task"] == task and meta["status"] == "complete" and
                digest(folder / "fit.npz") == meta["output_sha256"], "Integrity failure")
        meta.update(wall_s=time.perf_counter() - t0, free_before=free, min_available_ram=low,
                    peak_working_set=max(peak, meta["peak_working_set"]), finished=now())
        sha = save(folder / "metadata.json", meta)
        save(prior, dict(task=task, id=label, status="complete", attempt=attempt,
                         outputs={"fit.npz": meta["output_sha256"], "metadata.json": sha}))
        return folder, "ran"
    except BaseException:
        save(folder / f"failure-{attempt}.json", dict(job, status="failed", end=now(),
             peak_working_set=peak, min_available_ram=low, runtime_s=time.perf_counter() - t0,
             error=traceback.format_exc(), tail=log.read_bytes()[-4096:].decode("utf8", "replace")
             if log.exists() else ""))
        raise
