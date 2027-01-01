"""Read-only checks for both archived queues and shared single-worker resource limits."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import json
import os
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_controls as base
from fast import run_controls as fast

GIB = 2**30
OUT = ROOT / "artifacts/diagnostics"
PRE = OUT / "preflight"
OLD = base.OUT
sha, read, now = base.main.sha, base.read, base.main.now


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cpu_only():
    require(Path(sys.executable).resolve() == (ROOT / ".venv-fit/Scripts/python.exe").resolve(),
            "Use the pinned CPU environment")
    require(sys.dont_write_bytecode, "Use -B to leave the archived source tree intact")
    require(sys.flags.optimize == 0, "Do not disable assertions")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def frozen():
    cpu_only()
    base.validate_plan()
    require(base.identity() == read(OLD / "identity.json"), "Control identity mismatch")
    sig = fast.signature()
    runtime = fast.RUNTIME / (sig["scheduler"][:16] + "-" + sig["benchmark"][:16] + ".json")
    require(sig == read(runtime) and sig["trainer"] == fast.OLD_ID and sig["threads"] == 8,
            "Unexpected accelerated runtime")
    require(sha(ROOT / "artifacts/registration/four-study.txt") == (ROOT / "artifacts/registration/four-study.txt.sha256").read_text().split()[0],
            "Protocol checksum")
    for state, total in [(base.main.STATE, 288), (base.STATE, 756)]:
        info = read(state)
        require(info["status"] == "complete" and info["done"] == info["total"] == total and
                not any(info.get(k) for k in ("worker", "active", "lookahead_pid")), state)
    return dict(main=sha(base.main.ART/"identity.json"), controls=sig["trainer"],
                runtime=sha(runtime), protocol=sha(ROOT/"artifacts/registration/four-study.txt"),
                runtime_file=runtime.name, runtime_settings=sig)


def verify_all():
    meta = frozen()
    base.verify_primary()
    base.main.check_run()
    from rootcellai.controls import jobs
    tasks = list(jobs())
    require(len(set(tasks)) == len(tasks) == 756 and not base.receipts(tasks), "Control receipts")
    require(len(list(base.main.ART.glob("*.npz"))) == 288, "OOD files")
    require(len(list(OLD.glob("*.npz"))) == 756, "Control files")
    stamps = []
    for i, task in enumerate(tasks, 1):
        receipt = read(OLD / ("-".join(task) + ".json"))
        stamps.append(receipt["finished"])
        if i <= 30:
            require("runtime" not in receipt and "threads" not in receipt, task)
        else:
            require(receipt["runtime"] == meta["runtime_file"] and
                    receipt["threads"] == (8 if task[2] == "lightgbm" else 4), task)
    require(stamps == sorted(stamps), "Actual completion order differs from job order")
    return meta


@contextmanager
def exclusive():
    """Use the archived byte ranges in read-only mode. No new files in either queue."""
    import msvcrt
    with ExitStack() as stack:
        for path in (OLD / "queue.lock", base.main.ART / "queue.lock"):
            file = stack.enter_context(path.open("rb"))
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        require(not base.pause_requested(), "Archived stop marker")
        me = psutil.Process()
        skip = {me.pid, *(p.pid for p in me.parents())}
        for p in psutil.process_iter(["name"]):
            if p.pid in skip or not (p.info["name"] or "").lower().startswith("python"):
                continue
            try:
                names = {Path(a).name.lower() for a in p.cmdline()}
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            require(not names.intersection({"run_ood.py", "run_controls.py", "queue_runner.py",
                                            "replay.py", "run_hvg.py"}), f"Other worker {p.pid}")
        yield


def monitor(proc, available, started, stop, heartbeat=None):
    """Monitor one worker, including the Windows launcher and its children."""
    ceiling = min(4*GIB, available-2*GIB)
    low, peak, last = available, 0, -10
    try:
        while proc.poll() is None:
            rss, free, disk = base.resources()
            low, peak = min(low, free), max(peak, rss)
            require(peak <= ceiling and free >= 2*GIB and disk >= 15*GIB,
                    f"Resource limit: {peak=} {free=} {disk=} {ceiling=}")
            elapsed = time.monotonic()-started
            if elapsed-last >= 5:
                if heartbeat:
                    heartbeat(proc.pid, elapsed, peak, low)
                last = elapsed
            if stop.exists() or base.pause_requested():
                raise InterruptedError("Stop marker")
            time.sleep(.35)
        require(proc.returncode == 0, f"Worker exit {proc.returncode}")
    except BaseException:
        if proc.poll() is None:
            base.terminate_worker(proc)
        raise
    return dict(seconds=round(time.monotonic()-started, 2), peak_mib=round(peak/2**20, 2),
                min_free_gib=round(low/GIB, 3))


def budget():
    rss, free, disk = base.resources()
    require(free >= 4*GIB and disk >= 15*GIB and rss < 4*GIB,
            f"Insufficient available memory or disk: {rss=} {free=} {disk=}")
    return free


def save_json(path, data):
    path = path.resolve()
    require(any(path.is_relative_to(d.resolve()) for d in (OUT, ROOT/"artifacts/controls_hvg")),
            "Refusing output outside diagnostic directories")
    path.parent.mkdir(parents=True, exist_ok=True)
    base.store(path, data)
