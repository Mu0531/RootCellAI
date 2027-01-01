"""Pinned baseline and neural network metadata, with no access to observations at import time."""
import numpy as np

from .records import CLASSES, key, read_json
from .runtime import ROOT, digest, require

CPU = ROOT / "artifacts/baselines/cpu"
GPU = ROOT / "artifacts/neural_models/mlp"
RUN = ROOT / "artifacts/calibration"
REPORT = ROOT / "results/calibration"
STUDIES = ("SRP171040", "SRP173393", "SRP182008", "SRP235541")
SEEDS = (20261222, 20261223, 20261224)
SINGLE_SEED_MLP = "mlp_20261222"
ENS = "mlp_ens"
MODELS = ("logreg", "lgbm", SINGLE_SEED_MLP, ENS)
STATES = ("U", "A", "B")
PINS = {
    CPU: ("c91c575add818f6d41ba655b8c5e52eac228901805d572a32a652364796e1c3a",
          "e6f46e9f97131386409691b2577e5b76b66e3368ca7a16a70967a51b3808cd7d"),
    GPU: ("5c2ec20fd2ceabd6d4020926b30412b88e376bcc1b01e3ecc5e2ca5b5e5daae9",
          "58cc9a11b20d3b97b3e846244461017daab9cbf26c8ac4a1f3ba044ba43575ca"),
}


def checked(path, expected):
    require(digest(path) == expected, f"Checksum mismatch {path}")
    return path


def index(base):
    return read_json(checked(base / "index.json", PINS[base][0]))


def manifest(base):
    m = read_json(checked(base / "assembled/manifest.json", PINS[base][1]))
    require(m["inputs"] == PINS[base][0], "Manifest provenance")
    return m["arrays"]


def lodo_task(held, model, seed=20261222):
    base = GPU if model == "mlp" else CPU
    job, = (j for j in index(base)["jobs"] if j["model"] == model and j["design"] == "LODO"
            and j["fold"] == j["outer"] == held and j.get("seed", 20261222) == seed)
    path = base / "tasks" / job["id"]
    record = read_json(checked(path / "complete.json", job["marker_sha256"]))
    task = record["task"]
    require(record["status"] == "complete" and key(task) == job["id"] and
            (task["model"], task["seed"], task["split_type"], task["outer_fold"],
             task["inner_fold"]) == (model, seed, "LODO", held, held), "Wrong saved model")
    return path, record


def load_npz(path, fields=None):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (z.files if fields is None else fields)}


def validate_scores(a, ids, fold, ensemble):
    n = len(ids)
    expect = {"ids", "classes", "fold", "probability"}
    if not ensemble:
        expect.add("raw")
    require(set(a) == expect and np.array_equal(a["ids"], ids) and
            np.array_equal(a["classes"], CLASSES) and np.array_equal(a["fold"], fold),
            "Score schema, IDs, class order or split")
    p = a["probability"]
    require(p.shape == (n, 6) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 and
            np.allclose(p.sum(1), 1, atol=1e-6, rtol=1e-5), "Probability distribution")
    if ensemble:
        return p
    z = a["raw"].astype(float)
    require(z.shape == (n, 6) and np.isfinite(z).all(), "Raw scores")
    e = np.exp(z - z.max(1, keepdims=True))
    require(np.allclose(e / e.sum(1, keepdims=True), p, atol=1e-6, rtol=1e-5), "Raw vs stored")
    return z


def native(obj):
    if isinstance(obj, dict):
        return {k: native(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [native(v) for v in obj]
    return obj.item() if isinstance(obj, np.generic) else obj
