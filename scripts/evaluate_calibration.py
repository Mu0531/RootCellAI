"""Outer study evaluation after immutable locks have been registered."""
import numpy as np

from src.baselines_inputs import SPLITS, rows
from src.calibration_common import (CPU, GPU, CLASSES, ENS, MODELS, checked, index,
                              load_npz, manifest, validate_scores)
from src.runtime import require
from src.selective import score_model


def evaluate(held, locks):
    path = checked(SPLITS/"outer.csv", index(CPU)["inputs"]["splits"]["outer.csv"])
    outer = list(rows(path))
    ids = np.array([r["stable_id"] for r in outer])
    study = np.array([r["lodo_holdout"] for r in outer])
    use = study == held
    ref = load_npz(checked(CPU/"assembled/truth.npz", manifest(CPU)["truth.npz"]))
    require(len(ids) == len(set(ids)) == 52384 and np.array_equal(ref["ids"], ids)
            and np.array_equal(ref["studies"], study) and np.array_equal(ref["classes"], CLASSES),
            "Closed cohort alignment")
    report, traces = {}, dict(ids=ids[use], y=ref["labels"][use], classes=np.array(CLASSES))
    for model in MODELS:
        base = GPU if model.startswith("mlp") else CPU
        name = f"{model}-LODO-all.npz"
        a = load_npz(checked(base/"assembled"/name, manifest(base)[name]))
        raw = validate_scores(a, ids, study, model == ENS)
        report[model], details = score_model(model, locks[model], ids[use], traces["y"], raw[use])
        traces.update({model+"_"+k: v for k, v in details.items()})
    return report, traces
