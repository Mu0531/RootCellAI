"""Serial Gate 3 stages. Run with gate1.cmd. All observations stay local."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np
import psutil

from src.gate3_common import (CPU, GPU, RUN, PINS, STUDIES, MODELS, STATES, SEEDS, checked,
                              index, load_npz, lodo_task)
from src.records import key, now, read_json, save
from src.runtime import ROOT, digest, environment, peak_memory_bytes, require
from src.tasks import resources, serial

STAGES = ("lock", "outside", "evaluate", "verify")


def guard_fit(held):
    """Reject any observation file outside the per-holdout read allowlist."""
    folder, _ = lodo_task(held, "logreg")
    allowed = {folder/"complete.json", CPU/"inputs"/f"LODO-{held}-{held}/train.npz",
               ROOT/"artifacts/splits/inner.csv"}
    for base in (CPU, GPU):
        allowed.update((base/"index.json", base/"assembled/manifest.json"))
        allowed.update(base/"assembled"/f"{m}-{d}-{held}.npz" for d in "AB" for m in MODELS)
    allowed = {p.resolve() for p in allowed}

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(ROOT/"data") or p.is_relative_to(ROOT/"results") or (
                p.is_relative_to(ROOT/"artifacts") and p not in allowed and
                not p.is_relative_to(RUN/"lock"/held)):
            raise PermissionError(f"Disallowed calibration read: {p}")
    sys.addaudithook(audit)


def location(stage, held):
    return RUN/stage/held


def inspection(stage, held, task=None):
    folder = location(stage, held)
    record = read_json(folder/"complete.json")
    require(record["status"] == "complete" and key(record["task"]) == record["id"] and
            (task is None or record["task"] == task), "Stale completion")
    files = {"result.json"}
    if stage in ("outside", "evaluate"):
        files.add("trace.npz")
    require(files == set(record["outputs"]), "Output names")
    for filename, sha in record["outputs"].items():
        checked(folder/filename, sha)
    result = read_json(folder/"result.json")
    if stage == "verify":
        require(result["status"] == "verified" and result["study"] == held, "Replay")
    else:
        require(set(result) == set(MODELS), "Models")
        for m in MODELS:
            data = result[m]["calibration"] if stage == "evaluate" else result[m]
            require(set(data) == set(STATES), "States")
            if stage == "lock":
                require(len(data["B"]["classes"]) == 6 and
                        all(.05 <= v["T"] <= 20 and 0 <= v["tau"] <= 1
                            for v in data.values()), "Lock schema")
        if "trace.npz" in files:
            with np.load(folder/"trace.npz") as z:
                require("ids" in z and "classes" in z and len(z["ids"]) > 0 and
                        all((m if stage == "outside" else m+"_pred") in z for m in MODELS),
                        "Trace schema")
    return record


def stage_record(stage):
    record = read_json(RUN/stage/"index.json")
    require(record["stage"] == stage and set(record["jobs"]) == set(STUDIES), "Stage incomplete")
    for h, sha in record["jobs"].items():
        checked(location(stage, h)/"complete.json", sha)
        inspection(stage, h)
    return record


def worker(stage, held, request):
    folder = location(stage, held)
    job = read_json(request)
    task = job["task"]
    require(held in STUDIES and stage in STAGES and task["outer_fold"] == held
            and task["stage"] == stage, "Job context")
    t0 = time.perf_counter()
    extra = {}
    arrays = None
    if stage == "lock":
        from src.calibrate import lock
        guard_fit(held)
        result = lock(held)
    else:
        for prev, expected in task["prior"].items():
            checked(RUN/prev/"index.json", expected)
            stage_record(prev)
        require(set(task["prior"]) == set(STAGES[:STAGES.index(stage)]), "Stage barrier")
        locks = read_json(location("lock", held)/"result.json")
        if stage == "outside":
            from src.outside import run_outside
            result, arrays, extra = run_outside(held, locks)
        elif stage == "evaluate":
            from scripts.evaluate_gate3 import evaluate
            result, arrays = evaluate(held, locks)
        else:
            from scripts.verify_gate3 import verify
            args = []
            for prev in ("evaluate", "outside"):
                place = location(prev, held)
                args += [read_json(place/"result.json"), load_npz(place/"trace.npz")]
            evidence = read_json(location("outside", held)/"complete.json")["evidence"]
            result = verify(held, locks, *args, evidence)
    hashes = {"result.json": save(folder/"result.json", result)}
    if arrays is not None:
        hashes["trace.npz"] = save(folder/"trace.npz", arrays)
    gpu = sys.modules.get("torch") if stage == "outside" else None
    job.update(status="complete", end=now(), worker_s=time.perf_counter()-t0,
               peak_ram=peak_memory_bytes(), peak_vram=gpu.cuda.max_memory_allocated() if gpu else 0,
               reserved=gpu.cuda.max_memory_reserved() if gpu else 0,
               outputs=hashes, evidence=extra)
    save(folder/"complete.json", job)


def code_revision():
    git = shutil.which("git")
    if not git:
        warnings.warn("Missing git executable; skipping code revision provenance check.", stacklevel=2)
        return "unknown"
    history_dir = ROOT / ".local/rootcellai-history.git"
    if history_dir.exists():
        cmd = [git, "--git-dir=.local/rootcellai-history.git", "--work-tree=."]
    elif (ROOT / ".git").exists():
        cmd = [git]
    else:
        warnings.warn("Missing git history directory; skipping code revision provenance check.", stacklevel=2)
        return "unknown"
    candidate_paths = ["src", "scripts/evaluate_gate3.py", "scripts/verify_gate3.py", "run_gate3.py",
                       "preregistration/decision.py", "gate1.cmd", "uv.lock"]
    paths = [p for p in candidate_paths if (ROOT / p).exists()]
    missing = [p for p in candidate_paths if not (ROOT / p).exists()]
    if missing:
        warnings.warn(f"Missing provenance paths {missing}; skipping them in code_revision.", stacklevel=2)
    require(not subprocess.check_output([*cmd, "status", "--porcelain", "--", *paths], cwd=ROOT), "Dirty code")
    return subprocess.check_output([*cmd, "log", "-1", "--format=%H", "--", *paths],
                                   cwd=ROOT, text=True).strip()


def dispatch(task, env):
    stage, held = task["stage"], task["outer_fold"]
    folder = location(stage, held)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/"complete.json"
    attempt = 1 + len(list(folder.glob("request-*.json")))
    if marker.exists():
        try:
            inspection(stage, held, task)
        except (ValueError, OSError, KeyError, TypeError):
            os.replace(marker, folder/f"rejected-{attempt}.json")
        else:
            print("Verified reuse", stage, held)
            return digest(marker)
    request = folder/f"request-{attempt}.json"
    cmd = [sys.executable, "run_gate3.py", "worker", stage, held, str(request)]
    info = dict(start=now(), id=key(task), task=task, command=cmd, environment=env,
                attempt=attempt, status="running", free_start=resources(False))
    save(request, info)
    print(now(), stage, held, "start", flush=True)
    try:
        subprocess.run(cmd, check=True)
        record = inspection(stage, held, task)
        print(now(), stage, held, "complete", record["worker_s"], flush=True)
        return digest(marker)
    except BaseException:
        info.update(status="failed", end=now(), error=traceback.format_exc())
        save(folder/f"failure-{attempt}.json", info)
        raise


def main(stage):
    require(stage in STAGES, "Use lock, outside, evaluate or verify")
    revision = code_revision()
    env = environment()
    env_path = ROOT/"results/gate1/environment.json"
    if env_path.exists():
        baseline = read_json(env_path)
        require(all(baseline[k] == v for k, v in env.items()), "Environment mismatch")
    else:
        warnings.warn(f"Missing provenance file {env_path}; skipping environment check.", stacklevel=2)
    for p, sha in index(GPU)["inputs"]["locks"].items():
        if (ROOT/p).exists():
            checked(ROOT/p, sha)
        else:
            warnings.warn(f"Missing provenance file {p}; skipping checksum check.", stacklevel=2)
    prior = {}
    for prev in STAGES[:STAGES.index(stage)]:
        old = stage_record(prev)
        require(old["revision"] == revision and old["prior"] == prior, "Changed prior stage")
        prior[prev] = digest(RUN/prev/"index.json")
    inputs = index(CPU)["inputs"]
    decisions_path = ROOT/"preregistration/decision.py"
    protocol_path = ROOT/"preregistration/PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md"
    decisions_sha = digest(decisions_path) if decisions_path.exists() else "missing"
    protocol_sha = digest(protocol_path) if protocol_path.exists() else "missing"
    if decisions_sha == "missing" or protocol_sha == "missing":
        warnings.warn("A protocol provenance file is missing.", stacklevel=2)
    config = dict(models=list(MODELS), members=list(SEEDS), states=list(STATES),
                  precision="float64 calibration, float32 MLP", decisions=decisions_sha,
                  protocol=protocol_sha, pins=[list(x) for x in PINS.values()])
    record = dict(stage=stage, revision=revision, prior=prior, jobs={})
    for held in STUDIES:
        require(revision == code_revision(), "Source changed")
        task = dict(data_version=inputs["data_version"], protocol_version="v1.2.1",
                    code_revision=revision, model=list(MODELS), split_type="LODO",
                    outer_fold=held, inner_fold=["A", "B"], seed=list(SEEDS), calibration=list(STATES),
                    ablation="none", config_hash=key(config), config=config, splits=inputs["splits"],
                    stage=stage, prior=prior)
        record["jobs"][held] = dispatch(task, env)
    save(RUN/stage/"index.json", record)
    stage_record(stage)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        with serial():
            main(sys.argv[1])
