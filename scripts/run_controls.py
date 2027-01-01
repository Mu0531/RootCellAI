"""Run paired controls serially after the OOD queue and its evaluation have finished."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil
import run_ood as main
from queue_runner import retry_io
from progress import live as main_alive

OUT = main.ROOT / "artifacts/controls"
STATE = OUT / "state.json"
PLAN = OUT / "plan"
PAGE = main.ROOT / "artifacts/controls-progress.md"
PRIMARY = main.ROOT / "artifacts/evaluation/primary.json"
PROOF = "6f0c054eedcc76d6ef5213d54e8d9a68a74878babf3ec216f651dae5656acc8b"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def store(path, value, optional=False):
    retry_io(lambda: main.write(path, value), attempts=5 if optional else 24,
             label=path.name, optional=optional)


def publish(state):
    text = (f"# Paired control training\n\n{state['time']} | PID {state['pid']}\n\n"
            f"**{state['status']}** | {state['done']}/{state['total']} fits completed\n\n"
            f"Active task: {state.get('active') or 'none'}\n\n"
            f"{state.get('note','')}\n\n"
            "[Main queue](ood/state.json) | [Detailed state](../artifacts/controls/state.json) | "
            "[Analysis](../README.md)\n")
    def replace():
        temp = PAGE.with_suffix(".md.tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(PAGE)
    retry_io(replace, attempts=5, label=PAGE.name, optional=True)


def identity():
    files = [Path(__file__).resolve(), main.ROOT / "src/rootcellai/controls.py",
             main.ROOT / "scripts/prepare_controls.py", main.ROOT / "scripts/reference_splits.py",
             main.ROOT / "scripts/queue_runner.py", main.ROOT / "scripts/evaluate_ood.py",
             main.ROOT / "src/rootcellai/uncertainty/selection.py",
             main.ROOT / "scripts/watch_queue.py", main.ROOT / "scripts/progress.py",
             PLAN / "manifest.json"]
    return {**main.identity(), **{str(p.relative_to(main.ROOT)):main.sha(p) for p in files}}


def validate_plan():
    if main.sha(PLAN / "manifest.json") != PROOF:
        raise ValueError("Changed controls manifest")
    plan = read(PLAN / "manifest.json")
    if plan["inputs"] != main.sha(main.ROOT / "data/processed/closed.csv"):
        raise ValueError("Changed cell order")
    for filename, digest in plan["files"].items():
        if main.sha(PLAN / filename) != digest:
            raise ValueError("Plan hash mismatch: " + filename)
    if read(main.ART / "identity.json") != main.identity():
        raise ValueError("Changed reference training code")


def ready(state, primary_exists):
    return (state.get("status") == "complete" and state.get("done") == state.get("total") == 288
            and primary_exists)


def recover_evaluation():
    # If the monitor exited before publishing the report, use its original scoring path.
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").lower() not in ("python.exe", "python", "python3"):
            continue
        try:
            if any(Path(s).name in ("watch_queue.py", "evaluate_ood.py") for s in proc.cmdline()):
                return
        except psutil.Error:
            continue
    if not PRIMARY.exists():
        print(main.now(), "finishing missing primary evaluation", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-u", "scripts/watch_queue.py"],
                       cwd=main.ROOT, check=True)


def pause_requested():
    return (OUT / "STOP").exists() or (main.ART / "STOP").exists()


def verify_primary():
    from progress import snapshot
    if snapshot(check=True) != "complete":
        raise RuntimeError("Main queue incomplete")
    proof = read(PRIMARY)
    # Eligibility never depends on the metric values or primary decision.
    if (proof["run_identity"] != main.sha(main.ART / "identity.json")
            or proof["scoring"] != main.sha(main.ROOT / "src/rootcellai/uncertainty/selection.py")
            or proof["evaluator"] != main.sha(main.ROOT / "scripts/evaluate_ood.py")):
        raise ValueError("Evaluation provenance mismatch")


def receipts(tasks):
    pending = []
    for task in tasks:
        stem = "-".join(task)
        path = OUT / (stem + ".json")
        if not path.exists():
            pending.append(task)
            continue
        entry = read(path)
        if entry["task"] != list(task) or entry["sha256"] != main.sha(OUT / (stem + ".npz")):
            raise ValueError("Bad control checkpoint: " + stem)
    return pending


def active(pid):
    try:
        return bool(pid) and any(Path(s).name == "run_controls.py"
                                 for s in psutil.Process(pid).cmdline())
    except (psutil.Error, OSError):
        return False


def lock_queue():
    file = (OUT / "queue.lock").open("a+b")
    if os.name == "nt":
        import msvcrt
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return file


def resources():
    owner = psutil.Process()
    rss = owner.memory_info().rss
    for proc in owner.children(recursive=True):
        try:
            rss += proc.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return rss, psutil.virtual_memory().available, shutil.disk_usage(OUT).free


def terminate_worker(proc):
    try:
        for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass
    if proc.poll() is None:
        proc.terminate()
    proc.wait()


def run_task(task, update):
    stem = "-".join(task)
    _, free, disk = resources()
    ceiling = min(4*main.GIB, free-2*main.GIB)
    if ceiling < 2*main.GIB or disk < 15*main.GIB:
        update("resource_pause", active=None, worker=None, note="Insufficient free RAM or disk.")
        return False
    started = time.monotonic()
    print(main.now(), "starting", stem, flush=True)
    proc = subprocess.Popen([sys.executable, "-X", "utf8", "-u", __file__, "--worker", *task],
                            cwd=main.ROOT)
    peak, minimum, last = 0, free, -10.
    try:
        while proc.poll() is None:
            rss, free, disk = resources()
            peak, minimum = max(peak, rss), min(minimum, free)
            elapsed = time.monotonic()-started
            if rss > ceiling or free < 2*main.GIB or disk < 15*main.GIB:
                terminate_worker(proc)
                update("resource_pause", active=stem, worker=None, peak_mib=round(peak/2**20,1),
                       note="Resource floor reached. Retry this task after checking the machine.")
                return False
            if elapsed-last >= 5:
                update("running", active=stem, worker=proc.pid, elapsed_s=round(elapsed,1),
                       peak_mib=round(peak/2**20,1), min_free_gib=round(minimum/main.GIB,2),
                       note="Only one control fit is active.")
                last = elapsed
            time.sleep(.4)
    except BaseException:
        terminate_worker(proc)
        raise
    if proc.returncode:
        raise RuntimeError(f"{stem} exited with code {proc.returncode}")
    result = dict(task=task, finished=main.now(), seconds=round(time.monotonic()-started,2),
                  peak_mib=round(peak/2**20,1), min_free_gib=round(minimum/main.GIB,2),
                  sha256=main.sha(OUT / (stem+".npz")))
    store(OUT / (stem+".json"), result)
    print(main.now(), "received", stem, result, flush=True)
    return True


def supervise(limit):
    local_lock = lock_queue()
    if STATE.exists() and active(read(STATE).get("worker")):
        raise RuntimeError("Another worker remains active")
    state = dict(pid=os.getpid(), done=0, total=756, worker=None, active=None)
    def update(status, **kw):
        state.update(status=status, time=main.now(), **kw)
        store(STATE, state, optional=status in ("waiting","running"))
        publish(state)
    try:
        validate_plan()
        frozen = identity()
        stamp = OUT / "identity.json"
        if stamp.exists() and read(stamp) != frozen:
            raise RuntimeError("Different code or plan. Preserve the prior run.")
        if not stamp.exists():
            store(stamp, frozen)
        last = None
        while True:
            if pause_requested():
                update("paused", note="Pause marker present.")
                return
            current = read(main.STATE)
            if current["status"] == "complete" and not PRIMARY.exists() and not main_alive(current.get("pid")):
                if identity() != frozen:
                    raise RuntimeError("Evaluator version changed while waiting")
                recover_evaluation()
            if ready(current, PRIMARY.exists()) and not main_alive(current.get("pid")):
                break
            if current["status"] in {"failed","resource_pause","paused"}:
                update("upstream_pause", note="Check the main queue before resuming controls.")
                return
            if current["status"] != "complete" and not main_alive(current.get("pid")):
                update("upstream_pause", note="Main supervisor no longer active.")
                return
            note = f"Waiting for the main queue ({current['done']}/288) and primary.json. No control fits running."
            update("waiting", note=note)
            if last != note:
                print(main.now(), note, flush=True)
                last = note
            time.sleep(20)
        # Holding both locks prevents any new OOD supervisor during control fitting.
        with main.locked():
            update("verifying", note="Checking the completed main run and control plan.")
            if identity() != frozen:
                raise RuntimeError("Job definitions changed while waiting")
            validate_plan()
            verify_primary()
            main.check_run()
            from rootcellai.controls import jobs
            tasks = list(jobs())
            if len(tasks) != 756 or len(set(tasks)) != 756:
                raise ValueError("Incomplete control plan")
            todo = receipts(tasks)
            state["done"] = len(tasks)-len(todo)
            for number, task in enumerate(todo):
                if pause_requested() or (limit and number >= limit):
                    update("paused", active=None, worker=None, note="Stopped at a checkpoint.")
                    return
                if identity() != frozen:
                    raise RuntimeError("Changed code or inputs")
                if not run_task(task, update):
                    return
                update("checkpoint", done=state["done"]+1, active=None, worker=None,
                       last="-".join(task), note="Checkpoint saved.")
            if receipts(tasks):
                raise ValueError("Incomplete output set")
            update("complete", active=None, worker=None, note="All control fits verified. Analysis remains.")
    except BaseException:
        update("failed", error=traceback.format_exc(), worker=None, note="Inspect the error log before resuming.")
        raise
    finally:
        local_lock.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args.add_argument("--limit", type=int, default=0)
    args.add_argument("--verify", action="store_true")
    opt = args.parse_args()
    if opt.worker:
        from rootcellai.controls import fit_task
        fit_task(tuple(opt.worker), OUT / ("-".join(opt.worker) + ".npz"))
    elif opt.verify:
        validate_plan()
        if (OUT / "identity.json").exists() and identity() != read(OUT / "identity.json"):
            raise RuntimeError("Control version mismatch")
        from rootcellai.controls import jobs
        tasks = list(jobs())
        todo = receipts(tasks)
        print("Verified control fits", len(tasks)-len(todo), "/", len(tasks))
        if STATE.exists():
            status = read(STATE)
            print("Supervisor alive:", active(status["pid"]))
            print(json.dumps(status, indent=2))
    else:
        supervise(opt.limit)
