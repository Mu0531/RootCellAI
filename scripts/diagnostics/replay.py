"""Replay only two archived batches, comparing all arrays before deleting temporary copies."""
from pathlib import Path
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time

from guard import (PRE, OLD, ROOT, base, fast, exclusive, frozen, verify_all, budget,
                   monitor, now, sha, read, require, save_json)

HERE = Path(__file__).resolve()
DIR = PRE / "replay"
CASES = (("out0", "full"), ("out2", "D"))


def worker(idx, folder):
    from rootcellai import controls as cc
    import numpy as np
    info = frozen()
    split, deletion = CASES[idx]
    path = Path(folder).resolve(strict=True)
    require(path.parent == DIR.resolve() and path.name.startswith("tmp") and not any(path.iterdir()),
            "Unsafe scratch path")
    os.environ.update(TMP=str(path), TEMP=str(path))
    tasks = [(split, deletion, m) for m in cc.MODELS]
    order = list(cc.jobs())
    require([order.index(t)+1 for t in tasks] == ([1,2,3] if idx == 0 else [43,44,45]),
            "Unexpected archived fit numbers")
    # Only this worker's copy of the output directory changes. Do not call the supervisor.
    fast.OUT = path
    sys.stdin = io.StringIO("".join(json.dumps(t)+"\n" for t in tasks))
    events = []
    class Stream:
        def write(self, text):
            if text.startswith(fast.MARK):
                events.append(json.loads(text[len(fast.MARK):]))
            return sys.__stdout__.write(text)

        def flush(self):
            sys.__stdout__.flush()

    with redirect_stdout(Stream()):
        fast.batch(split, deletion, 8)
    require(len(events) == 3 and len({e["input_sha256"] for e in events}) == 1, "Input reuse")
    require([e["reused"] for e in events] == [False, True, True], "Unexpected reuse flags")
    import torch
    require(torch.version.cuda is None and torch.get_num_threads() == 4 and
            torch.get_num_interop_threads() == 1 and torch.are_deterministic_algorithms_enabled(),
            "Torch CPU configuration")
    rows = []
    for task, event in zip(tasks, events, strict=True):
        stem = "-".join(task)
        src, dst = OLD / (stem+".npz"), path / (stem+".npz")
        receipt = read(src.with_suffix(".json"))
        require(event["task"] == receipt["task"] == list(task) and sha(src) == receipt["sha256"],
                "Archived receipt: " + stem)
        if "input_sha256" in receipt:
            require(receipt["input_sha256"] == event["input_sha256"], "Input drift")
        with np.load(src, allow_pickle=False) as a, np.load(dst, allow_pickle=False) as b:
            require(set(a.files) == set(b.files), "Different array inventory")
            same = {}
            for key in a.files:
                u, v = a[key], b[key]
                same[key] = u.dtype == v.dtype and u.shape == v.shape and u.tobytes() == v.tobytes()
            z, r = a["logits"], b["logits"]
            dig = lambda x: hashlib.sha256(x.tobytes()).hexdigest()
            rows.append(dict(number=order.index(task)+1, original_threads=receipt.get("threads",4),
                        archived_sha256=receipt["sha256"], temporary_sha256=sha(dst),
                        original_logits_sha256=dig(z), replay_logits_sha256=dig(r),
                        shape=list(z.shape), logits_max_abs=float(np.abs(z-r).max()),
                        argmax_changes=int((z.argmax(1)!=r.argmax(1)).sum()), arrays_identical=same,
                        array_count=len(same), **event))
    (path/"comparison.json").write_text(json.dumps(dict(archive=info, rows=rows, torch=str(torch.__version__),
        device="cpu", deterministic=True, interop=1), allow_nan=False), encoding="utf-8")


def main():
    with exclusive():
        archive = verify_all()
        DIR.mkdir(parents=True, exist_ok=True)
        code = {p.name:sha(p) for p in (HERE, HERE.with_name("guard.py"))}
        for idx, case in enumerate(CASES):
            dest = DIR/("-".join(case)+".json")
            if dest.exists():
                record = read(dest)
                require(record["archive"] == archive and record["code"] == code and record["pass"],
                        "Review the existing comparison")
                print("Verified saved replay", case, flush=True)
                continue
            with tempfile.TemporaryDirectory(dir=DIR) as folder:
                log = DIR / ("-".join(case)+"-"+str(time.time_ns())+".log")
                free, start = budget(), time.monotonic()
                print(now(), "Replaying", case, log, flush=True)
                with log.open("xb") as fp:
                    proc = subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-u", str(HERE),
                        "--worker", str(idx), folder], cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT)
                    def beat(pid, elapsed, peak, low):
                        save_json(DIR/"state.json",dict(status="running", pid=pid, time=now(),
                                  batch=case, elapsed_s=round(elapsed,1), peak_mib=round(peak/2**20,1),
                                  min_free_gib=round(low/2**30,2), log=log.name))
                    stats = monitor(proc, free, start, DIR/"STOP", beat)
                report = read(Path(folder)/"comparison.json")
                require(report["archive"] == archive == frozen(), "Provenance drift")
                passed = len(report["rows"]) == 3 and all(all(r["arrays_identical"].values())
                                                           for r in report["rows"])
                report.update(code=code, finished=now(), stats=stats, log=log.name, log_sha256=sha(log))
                report["pass"] = passed
                save_json(dest, report)
                print(now(), case, "all arrays bitwise equal", passed, stats, flush=True)
                require(passed, "Numerical mismatch in " + dest.name)
        save_json(DIR/"state.json",dict(status="verified", pid=None, time=now(), count=6,
                  results={p.name:sha(p) for p in DIR.glob("out*.json")}))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1:] == ["--archived-only"]:
        try:
            main()
        except BaseException as exc:
            print(now(), "Replay stopped", repr(exc), flush=True)
            raise
    else:
        raise SystemExit("Explicitly select --archived-only to replay the six historical fits.")
