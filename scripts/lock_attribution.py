"""Fit calibration temperatures from inner scores in four isolated holdout processes."""
import os
from pathlib import Path
import subprocess
import sys

from src.calibrate import inputs, lock_model
from src.calibration_common import lodo_task
from src.attribution_common import CPU, FIT, ATTRIBUTION_DIR, PIN, SINGLE, STUDIES, collect, jobs
from src.records import now, read_json, save
from src.runtime import ROOT, require
from src.tasks import resources, serial


def one(h):
    folder, _ = lodo_task(h, "logreg")
    allow = {folder/"complete.json", CPU/"inputs"/f"LODO-{h}-{h}/train.npz",
             ROOT/"artifacts/splits/inner.csv", CPU/"index.json", FIT/"index.json"}
    for (_, d, held, _), j in jobs(FIT).items():
        if d in ("A", "B") and held == h:
            allow.update(FIT/"tasks"/j["id"]/f for f in ("complete.json", "fit.npz"))
    output = ATTRIBUTION_DIR/"locks"/h

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if any(p.is_relative_to(ROOT/k) for k in ("data", "results", "artifacts")):
            if p not in allow and not p.is_relative_to(output):
                raise PermissionError(p)
    sys.addaudithook(guard)
    packet, folds = inputs(h)

    def source(held, model, design, ids, slots):
        require(held == h and design in ("A", "B"), "Calibration leakage")
        return collect(model, design, held, ids, slots)
    result = {m: lock_model(h, m, packet, folds, source) for m in SINGLE}
    print(h, len(packet["ids"]), save(output/"result.json", result), flush=True)


def main():
    with serial():
        require(not (ATTRIBUTION_DIR/"locked.json").exists(), "Already locked")
        out = {}
        for h in STUDIES:
            print(now(), resources(False), flush=True)
            subprocess.run([sys.executable, "-m", "scripts.lock_attribution", h], check=True)
            out[h] = read_json(ATTRIBUTION_DIR/"locks"/h/"result.json")
        sha = save(ATTRIBUTION_DIR/"lock.json", out)
        save(ATTRIBUTION_DIR/"locked.json", dict(sha256=sha, index=PIN, time=now()))
        print(now(), "Locked 24 temperatures, 36 global and 72 class thresholds", sha)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        one(sys.argv[1])
