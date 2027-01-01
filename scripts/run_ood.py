"""Sequential, resumable nested study and tissue holdouts on CPU."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/ood"
STATE = ART / "state.json"
MODELS = ("mlp", "logreg", "lightgbm")
GIB = 2**30
sys.path.insert(0, str(ROOT / "src"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "4"
os.environ.update(PYTHONHASHSEED="20261222", OMP_MAX_ACTIVE_LEVELS="1",
                  TEMP=str(ROOT / "artifacts/tmp"), TMP=str(ROOT / "artifacts/tmp"))


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity():
    files = ["cohort.py", "models.py", "uncertainty/distance.py"]
    inputs = [ROOT / "src/rootcellai" / name for name in files]
    inputs += [ROOT / "configs/core-cpu.txt", ROOT / "data/processed/verified.json",
               ROOT / "artifacts/registration/four-study.txt", ROOT / "scripts/run_ood.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in inputs}


def write(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def jobs():
    for model in MODELS:
        for outer in range(4):
            for tissue in range(6):
                for inner in [i for i in range(4) if i != outer] + [-1]:
                    yield model, outer, tissue, inner


def name(task):
    m, o, t, i = task
    return f"{m}-s{o}-t{t}-" + (f"inner{i}" if i >= 0 else "outer")


def fit_one(task):
    import numpy as np
    from rootcellai.cohort import Cohort, LABELS, STUDIES, split
    from rootcellai.models import fit
    from rootcellai.uncertainty.distance import kth_distance
    model, o, t, i = task
    dest = ART / (name(task) + ".npz")
    start = time.perf_counter()
    c = Cohort()
    tr, q = split(c.study, c.label, o, t, i)
    print(now(), name(task), STUDIES[o], LABELS[t], "training", len(tr), "query", len(q), flush=True)
    x, query, state = c.prepare(tr, q)
    t1 = time.perf_counter()
    print(now(), "preprocessed", round(t1-start, 2), flush=True)
    z, a, b, weights = fit(model, x, c.label[tr], query)
    t2 = time.perf_counter()
    dist = kth_distance(a,b)
    if z.shape != (len(q),5) or not np.isfinite(z).all() or not np.isfinite(dist).all():
        raise ValueError("Invalid scores")
    tmp = dest.with_suffix(".npz.tmp")
    with tmp.open("wb") as out:
        np.savez(out, train=tr, query=q, classes=np.unique(c.label[tr]), logits=z, distance=dist,
                 seconds=[t1-start, t2-t1, time.perf_counter()-t2], **state, **weights)
    with np.load(tmp, allow_pickle=False) as output:
        for key in output.files:
            if not np.isfinite(output[key]).all():
                raise ValueError(key)
    tmp.replace(dest)
    print(now(), "worker finished", name(task), flush=True)


def check_run():
    from importlib.metadata import version
    for line in (ROOT / "configs/core-cpu.txt").read_text().splitlines():
        key, value = line.split("==")
        if version(key) != value:
            raise ValueError("Environment drift: " + key)
    if sha(ROOT / "artifacts/registration/four-study.txt") != (ROOT / "artifacts/registration/four-study.txt.sha256").read_text().split()[0]:
        raise ValueError("Protocol checksum mismatch")
    from rootcellai.cohort import verify
    verify()


def locked():
    f = (ART / "queue.lock").open("a+b")
    if os.name == "nt":
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def supervise(limit):
    ART.mkdir(exist_ok=True, parents=True)
    lock = locked()
    if STATE.exists():
        prev = json.loads(STATE.read_text())
        pid = prev.get("worker")
        if pid and psutil.pid_exists(pid):
            try:
                if any("run_ood.py" in s for s in psutil.Process(pid).cmdline()):
                    raise RuntimeError("Previous worker still active")
            except psutil.NoSuchProcess:
                pass
    stamp = ART / "identity.json"
    frozen = identity()
    if stamp.exists() and json.loads(stamp.read_text()) != frozen:
        raise RuntimeError("Different training code or input version. Preserve this run separately.")
    if not stamp.exists():
        write(stamp, frozen)
    queue = list(jobs())
    state = dict(pid=os.getpid(), total=len(queue), done=0, active=None, worker=None)
    def update(status, **kw):
        state.update(status=status, time=now(), **kw)
        write(STATE, state)
    def memory():
        owner = psutil.Process()
        rss = owner.memory_info().rss
        for child in owner.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return rss, psutil.virtual_memory().available
    def stop_child(proc):
        try:
            children = psutil.Process(proc.pid).children(recursive=True)
            for child in reversed(children):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    try:
        update("verifying")
        check_run()
        todo = []
        for task in queue:
            code = name(task)
            receipt = ART / (code + ".json")
            if not receipt.exists():
                todo.append(task)
                continue
            result = json.loads(receipt.read_text())
            if result["task"] != list(task) or result["sha256"] != sha(ART / (code + ".npz")):
                raise ValueError("Invalid checkpoint: " + code)
            state["done"] += 1
        update("ready")
        for num, task in enumerate(todo):
            if (ART / "STOP").exists() or (limit and num >= limit):
                update("paused", active=None, worker=None)
                return
            if frozen != identity():
                raise ValueError("Inputs or code changed while running")
            code = name(task)
            rss, free = memory()
            budget = min(4*GIB, free-2*GIB)
            if budget < 2*GIB or shutil.disk_usage(ROOT).free < 15*GIB:
                update("resource_pause", active=None, worker=None, free_bytes=free)
                return
            print(now(), "start", code, "completed", state["done"], flush=True)
            begin = time.monotonic()
            proc = subprocess.Popen([sys.executable, "-u", __file__, "--worker", *map(str,task)], cwd=ROOT)
            peak, minimum, last = 0, free, -100.
            try:
                while proc.poll() is None:
                    rss, free = memory()
                    peak, minimum = max(peak, rss), min(minimum, free)
                    elapsed = time.monotonic()-begin
                    if elapsed-last >= 5:
                        update("running", active=code, worker=proc.pid, elapsed_s=round(elapsed,2),
                               peak_mib=round(peak/2**20,1), min_free_gib=round(minimum/GIB,2))
                        last = elapsed
                    if rss > budget or free < 2*GIB or shutil.disk_usage(ROOT).free < 15*GIB:
                        stop_child(proc)
                        update("resource_pause", worker=None, peak_mib=round(peak/2**20,1),
                               min_free_gib=round(minimum/GIB,2))
                        return
                    time.sleep(.4)
            except BaseException:
                stop_child(proc)
                raise
            if proc.returncode:
                raise RuntimeError(f"Worker {code} exited with {proc.returncode}")
            result = dict(task=task, finished=now(), seconds=round(time.monotonic()-begin, 2),
                          peak_mib=round(peak/2**20,1), min_free_gib=round(minimum/GIB,2),
                          sha256=sha(ART / (code + ".npz")))
            write(ART / (code + ".json"), result)
            update("checkpoint", done=state["done"]+1, active=None, worker=None, last=code)
            print(now(), code, result, flush=True)
        update("complete", active=None, worker=None)
    except BaseException:
        update("failed", error=traceback.format_exc(), worker=None)
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Maximum new fits, 0 runs all")
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker:
        fit_one((options.worker[0], *map(int, options.worker[1:])))
    else:
        supervise(options.limit)
