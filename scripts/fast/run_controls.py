"""Fold-local CPU scheduler. One training token and at most one data-only lookahead."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import psutil

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
import run_controls as base
from queue_runner import retry_io

ROOT, OUT, GiB = base.main.ROOT, base.OUT, base.main.GIB
BENCH = ROOT / "artifacts/cpu-comparison.json"
RUNTIME = OUT / "runtime"
OLD_ID = "e94748875a6e7fdf7d9c48595af2289872feef22b45356d82322709b0db24049"
MARK = "@control-result "


def choose(report):
    tests = report["runs"]
    baseline = tests[0]["train_digest"]
    times = {}
    for n in (4,6,8):
        group = [t for t in tests if t["threads"] == n]
        if len(group) != 2 or not all(t["seconds"] > 0 for t in group):
            raise ValueError("Incomplete timing comparison")
        if all(t["train_digest"] == baseline for t in group):
            times[n] = sum(t["seconds"] for t in group)/len(group)
    if 4 not in times:
        raise ValueError("Inconsistent reference output")
    n = min(times, key=times.get)
    return n if times[n] < .98*times[4] else 4


def signature():
    return {"scheduler":base.main.sha(HERE), "benchmark":base.main.sha(BENCH),
            "trainer":base.main.sha(OUT/"identity.json"),
            "threads":choose(base.read(BENCH)), "prefetch":1, "max_training_workers":1}


def matrix_digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def lightgbm(x, y, q, threads):
    from lightgbm import LGBMClassifier
    from rootcellai.cohort import SEED
    learner = LGBMClassifier(objective="multiclass", num_class=6, n_estimators=200,
                             learning_rate=.05, num_leaves=31, min_child_samples=20,
                             feature_fraction=.8, deterministic=True, force_col_wise=True,
                             device_type="cpu", n_jobs=threads, verbosity=-1, random_state=SEED)
    learner.fit(x,y)
    return learner.predict(q, raw_score=True, num_threads=threads), {}


def save(task, arrays):
    import numpy as np
    path = OUT / ("-".join(task) + ".npz")
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    with np.load(tmp, allow_pickle=False) as output:
        for key, values in arrays.items():
            if not np.isfinite(values).all() or not np.array_equal(output[key], values):
                raise ValueError("Invalid checkpoint: " + key)
    retry_io(lambda: tmp.replace(path), attempts=24, label=path.name)


def batch(split, deletion, threads):
    """Read exactly one split/deletion pair. Fitting requires an explicit stdin command."""
    import numpy as np
    from rootcellai import controls
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        c = controls.Cohort()
        tr, query = controls.partition(c,split)
        excluded = controls.deletion_indices(split,deletion)
        x,q,preproc = controls.design(c,tr,query,excluded)
        y = c.label[tr]
        digest = matrix_digest(x, q, y, tr, query, excluded, preproc["genes"],
                               preproc["mean"], preproc["scale"])
    prep = time.perf_counter()-started
    print("prepared", split, deletion, len(tr), len(query), len(excluded), round(prep,2), flush=True)
    common = dict(train=tr, query=query, excluded=excluded, **preproc)
    used = set()
    for request in sys.stdin:
        task = tuple(json.loads(request))
        if task[:2] != (split,deletion) or task not in set(controls.jobs()) or task in used:
            raise ValueError("Invalid fit request")
        if os.name == "nt":
            try:
                psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
            except psutil.AccessDenied:
                print("Process priority unchanged", flush=True)
        model = task[-1]
        t0 = time.perf_counter()
        if model == "lightgbm" and threads != 4:
            z, weights = lightgbm(x,y,q,threads)
        else:
            z, weights = controls.classify(model,x,y,q)
        fit_seconds = time.perf_counter() - t0
        if z.shape != (len(query),6) or not np.isfinite(z).all():
            raise ValueError("Invalid score array")
        if matrix_digest(x, q, y, tr, query, excluded, preproc["genes"],
                         preproc["mean"], preproc["scale"]) != digest:
            raise ValueError("Prepared features changed during fit")
        if deletion != "full" or split not in controls.OUTER:
            weights = {}
        save(task, dict(**common, logits=z, **weights))
        info = dict(task=task, input_sha256=digest, preparation_s=round(prep,3),
                    reused=bool(used), fit_s=round(fit_seconds,3),
                    threads=threads if model=="lightgbm" else 4)
        print(MARK + json.dumps(info), flush=True)
        used.add(task)
        del z, weights


class Batch:
    def __init__(self, key, threads, ahead):
        self.key = key
        self.ahead = ahead
        self.replies = queue.Queue()
        self.process = subprocess.Popen(
            [sys.executable,"-X","utf8","-u",str(HERE),"--batch",*key,"--threads",str(threads)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            cwd=ROOT, bufsize=1)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.process.stdout:
            if line.startswith(MARK):
                self.replies.put(json.loads(line[len(MARK):]))
            else:
                print(base.main.now(), self.key, line.strip(), flush=True)

    def close(self, abort=False):
        with contextlib.suppress(OSError):
            self.process.stdin.close()
        if abort and self.process.poll() is None:
            base.terminate_worker(self.process)
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            base.terminate_worker(self.process)


class Pipeline:
    def __init__(self, runtime, budget):
        self.runtime = runtime
        self.version = signature()
        self.remaining = budget
        self.current = self.ahead = None
        self.tasks = None

    def close(self):
        if self.ahead:
            self.ahead.close(abort=True)
            self.ahead = None
        if self.current:
            self.current.close()
            self.current = None

    def __call__(self, task, update):
        if signature() != self.version:
            raise RuntimeError("Runtime configuration changed")
        if self.tasks is None:
            from rootcellai.controls import jobs
            self.tasks = [t for t in jobs() if not (OUT / ("-".join(t)+".json")).exists()]
            if self.remaining:
                self.tasks = self.tasks[:self.remaining]
        if self.tasks.pop(0) != task:
            raise RuntimeError("Queue mismatch")
        following = self.tasks[0][:2] if self.tasks else None
        key = task[:2]
        stem = "-".join(task)
        rss, free, disk = base.resources()
        budget = min(4*GiB, rss+free-2*GiB)
        if free < 2*GiB or budget < 2*GiB or disk < 15*GiB:
            update("resource_pause",active=None,worker=None,note="Insufficient free resources.")
            return False
        started = time.monotonic()
        if self.current is None:
            if self.ahead and self.ahead.process.poll() is not None:
                self.ahead.close()
                self.ahead = None
            self.current, self.ahead = self.ahead, None
            if self.current is None:
                self.current = Batch(key,self.version["threads"],False)
        child = self.current
        if child.key != key:
            raise RuntimeError("Cross-fold reuse blocked")
        print(base.main.now(),"dispatch",stem,"pid",child.process.pid,flush=True)
        child.process.stdin.write(json.dumps(task)+"\n")
        child.process.stdin.flush()
        peak, minimum, last, allow = 0, free, -10., True
        while True:
            try:
                info = child.replies.get(timeout=.4)
                break
            except queue.Empty:
                if child.process.poll() is not None:
                    raise RuntimeError(f"Control worker {stem} exited: {child.process.returncode}")
            rss, free, disk = base.resources()
            peak, minimum = max(peak,rss), min(minimum,free)
            elapsed = time.monotonic()-started
            if self.ahead and (rss > budget-.35*GiB or free < 2.5*GiB or disk < 15*GiB):
                self.ahead.close(abort=True)
                self.ahead, allow = None, False
                rss, free, disk = base.resources()
            if rss > budget or free < 2*GiB or disk < 15*GiB:
                child.close(abort=True)
                self.current = None
                update("resource_pause",active=stem,worker=None,note="Resource floor reached.")
                return False
            # Only prepare the NEXT fold during a long final fit. No fit command is sent.
            if (allow and task[-1]=="lightgbm" and following and following != key
                    and not self.ahead and elapsed >= 14 and free >= 4*GiB and
                    budget - rss >= 1.45*GiB and not base.pause_requested()):
                self.ahead = Batch(following,self.version["threads"],True)
                print(base.main.now(),"prefetch only",following,self.ahead.process.pid,flush=True)
            if elapsed-last >= 5:
                extra = self.ahead.process.pid if self.ahead else None
                note = "One active model fit. Fold-local feature reuse."
                if extra:
                    note += f" Preparing inputs only for {following}."
                update("running",active=stem,worker=child.process.pid,elapsed_s=round(elapsed,1),
                       peak_mib=round(peak/2**20,1),min_free_gib=round(minimum/GiB,2),
                       note=note,lookahead_pid=extra,threads=self.version["threads"] if task[-1]=="lightgbm" else 4)
                last = elapsed
        if info["task"] != list(task):
            raise ValueError("Mismatched worker response")
        if following != key:
            child.close()
            self.current = None
        result = dict(**info, finished=base.main.now(), seconds=round(time.monotonic()-started,2),
                      peak_mib=round(peak/2**20,1),min_free_gib=round(minimum/GiB,2),
                      runtime=self.runtime, prefetched=child.ahead,
                      sha256=base.main.sha(OUT/(stem+".npz")))
        base.store(OUT/(stem+".json"),result)
        print(base.main.now(),"received",stem,result,flush=True)
        return True


def supervise(limit):
    version = signature()
    if version["trainer"] != OLD_ID:
        raise RuntimeError("Original run fingerprint changed")
    RUNTIME.mkdir(parents=True,exist_ok=True)
    record = RUNTIME / (version["scheduler"][:16]+"-"+version["benchmark"][:16]+".json")
    if not record.exists():
        base.store(record,version)
    if base.read(record) != version:
        raise RuntimeError("Runtime fingerprint mismatch")
    print("CPU settings",version,flush=True)
    pipeline = Pipeline(record.name,limit)
    try:
        # Keep the original locks, split checks and per-task receipt reconciliation.
        base.run_task = pipeline
        base.supervise(limit)
    finally:
        pipeline.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--threads",type=int,choices=(4,6,8),default=4)
    parser.add_argument("--limit",type=int,default=0)
    args = parser.parse_args()
    if args.batch:
        batch(*args.batch,args.threads)
    else:
        supervise(args.limit)
