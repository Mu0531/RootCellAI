"""Read-only snapshot of the local queue. Never starts a training task."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import psutil

from run_ood import ART, STATE, MODELS, jobs, name, identity, sha


def live(pid):
    if not pid:
        return False
    try:
        return any(Path(s).name in {"run_ood.py", "queue_runner.py"} for s in psutil.Process(pid).cmdline())
    except (psutil.Error, OSError):
        return False


def snapshot(check=False):
    state = json.loads(STATE.read_text())
    receipts = []
    for task in jobs():
        stem = name(task)
        path = ART / (stem + ".json")
        if path.exists():
            r = json.loads(path.read_text())
            output = ART / (stem + ".npz")
            if r["task"] != list(task) or not output.exists() or (check and sha(output) != r["sha256"]):
                raise ValueError(f"Bad checkpoint {stem}")
            receipts.append(r)
    counts = Counter(r["task"][0] for r in receipts)
    alive = live(state["pid"])
    active_worker = live(state.get("worker"))
    health = state["status"]
    if not alive and health in ("running", "ready", "verifying", "checkpoint"):
        health = "orphan worker" if active_worker else "interrupted"
    if identity() != json.loads((ART / "identity.json").read_text()):
        raise RuntimeError("Training inputs or code changed")
    print(f"Queue {health} | {len(receipts)}/{state['total']} | last heartbeat {state['time']}")
    print("Supervisor", state["pid"], "alive" if alive else "not running",
          "| worker", state.get("worker"), "alive" if active_worker else "not running")
    print(" | ".join(f"{m} {counts[m]}/96" for m in MODELS))
    if receipts:
        print("Latest receipt", max(r["finished"] for r in receipts),
              "| max sampled RSS", max(r["peak_mib"] for r in receipts), "MiB",
              "| min available", min(r["min_free_gib"] for r in receipts), "GiB")
    if state.get("active"):
        print("Current or last attempted job", state["active"])
    if state.get("error"):
        print(state["error"])
    if (ART / "STOP").exists():
        print("Pause requested")
    if check:
        print("Verified SHA-256 for", len(receipts), "result files")
    return health


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    snapshot(args.verify)
