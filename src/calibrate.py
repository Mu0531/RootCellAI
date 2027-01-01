"""One holdout per process. The only observations here are training-pool OOF rows."""
import csv
from math import lcm
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from .calibration_common import (CPU, GPU, ENS, MODELS, STUDIES, checked, index, load_npz,
                           lodo_task, manifest, native, validate_scores)
from .runtime import ROOT, require


def inputs(held):
    require(held in STUDIES, "Unknown holdout")
    _, c = lodo_task(held, "logreg")
    path = CPU / "inputs" / f"LODO-{held}-{held}" / "train.npz"
    packet = load_npz(checked(path, c["task"]["inputs"]["packet"]), ("ids", "studies", "y"))
    split = checked(ROOT / "artifacts/splits/inner.csv", index(CPU)["inputs"]["splits"]["inner.csv"])
    with split.open(encoding="utf8", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["outer"] == held]
    folds = {k: np.array([r[k] for r in records]) for k in ("stable_id", "A", "B")}
    check_pool(held, packet, folds)
    return packet, folds


def check_pool(held, packet, folds):
    require(set(packet) == {"ids", "studies", "y"} and set(folds) == {"stable_id", "A", "B"},
            "Unexpected calibration fields")
    ids, s, y = (packet[k] for k in ("ids", "studies", "y"))
    expected = set(STUDIES) - {held}
    require(held in STUDIES and ids.ndim == 1 and len(set(ids)) == len(ids) and
            s.shape == y.shape == ids.shape and y.dtype.kind in "iu" and np.isin(y, range(6)).all()
            and np.array_equal(folds["stable_id"], ids) and set(s) == expected and
            np.array_equal(folds["B"], s) and set(folds["A"]) == expected and
            all((s == j).sum() == (folds["A"] == j).sum() and
                set(s[folds["A"] != j]) == expected for j in expected),
            "Leakage, wrong IDs or mismatched inner partitions")


def inner(held, model, design, ids, slots):
    require(design in ("A", "B") and held in STUDIES and model in MODELS, "Not an inner score")
    base = GPU if model.startswith("mlp") else CPU
    name = f"{model}-{design}-{held}.npz"
    a = load_npz(checked(base / "assembled" / name, manifest(base)[name]))
    return validate_scores(a, ids, slots, model == ENS)


def logits(values, ensemble):
    x = np.asarray(values, dtype=np.float64)
    return np.log(np.maximum(x, 1e-12)) if ensemble else x


def temperature(z, y, studies):
    masks = [studies == s for s in np.unique(studies)]
    rows = np.arange(len(y))

    def nll(t):
        py = softmax(z / t, axis=1)[rows, y]
        losses = -np.log(np.maximum(py, 1e-12))
        return float(np.mean([losses[m].mean() for m in masks]))

    fit = minimize_scalar(lambda u: nll(np.exp(u)), method="bounded",
                          bounds=(np.log(.05), np.log(20.)),
                          options={"xatol": 1e-10, "maxiter": 500})
    require(fit.success and np.isfinite(fit.fun), "Temperature optimization failed")
    return min((1., .05, 20., float(np.exp(fit.x))), key=lambda t: (nll(t), abs(np.log(t)), t))


def threshold(scores, studies):
    """Integer weights avoid rounding down an exact 90% boundary."""
    _, group, counts = np.unique(studies, return_inverse=True, return_counts=True)
    unit = lcm(*map(int, counts))
    require(0 < len(counts) <= 3 and 10 * unit * len(counts) < 2**63, "Study weights")
    order = np.argsort(-scores, kind="stable")
    cumulative = np.cumsum((unit // counts)[group[order]])
    k = np.searchsorted(cumulative * 10, 9 * len(counts) * unit)
    return scores[order[k]]


def lock_model(held, model, packet, folds, source=inner):
    check_pool(held, packet, folds)
    ids, s, y = (packet[k] for k in ("ids", "studies", "y"))
    out = {}
    for d in ("A", "B"):
        raw = source(held, model, d, ids, folds[d])
        z = logits(raw, model == ENS)
        t = temperature(z, y, s)
        for state, value in ([(d, t)] if d == "A" else [("U", 1.), (d, t)]):
            p = softmax(z / value, axis=1)
            pred, msp = p.argmax(1), p.max(1)
            require(np.array_equal(pred, raw.argmax(1)), "Changed Top-1")
            tau = threshold(msp, s)
            out[state] = dict(T=value, tau=tau, boundary=value in (.05, 20.))
            if state == "B":
                out[state]["classes"] = []
                for k in range(6):
                    mask = pred == k
                    n = int(mask.sum())
                    cut = tau if n < 50 else threshold(msp[mask], s[mask])
                    out[state]["classes"].append(dict(n=n, fallback=n < 50, tau=cut))
    return native(out)


def lock(held):
    packet, folds = inputs(held)
    return {m: lock_model(held, m, packet, folds) for m in MODELS}
