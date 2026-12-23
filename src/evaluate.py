"""Evaluation only. Match raw predictions to an independently supplied truth vector."""
import numpy as np
from scipy.special import softmax
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef)

from .records import CLASSES
from .runtime import require


def probabilities(raw):
    require(raw.ndim == 2 and raw.shape[1] == len(CLASSES) and np.isfinite(raw).all(),
            "Invalid logits")
    p = softmax(raw.astype(np.float64), axis=1)
    check_probabilities(p)
    return p


def check_probabilities(p):
    require(np.isfinite(p).all() and p.ndim == 2 and p.shape[1] == len(CLASSES)
            and ((p >= 0) & (p <= 1)).all()
            and np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=1e-5), "Invalid probabilities")


def ensemble(members):
    """Join three aligned member outputs without access to labels."""
    require(tuple(sorted(members)) == (20261222, 20261223, 20261224), "Member seeds")
    first = members[20261222]
    ids = first["ids"]
    require(ids.ndim == 1 and len(set(ids)) == len(ids) > 0 and
            first["fold"].shape == ids.shape and np.array_equal(first["classes"], CLASSES),
            "Member identity")
    result = {k: first[k] for k in ("ids", "classes", "fold")}
    parts = []
    for seed in sorted(members):
        member = members[seed]
        require(all(np.array_equal(member[k], v) for k, v in result.items()) and
                member["raw"].shape == (len(ids), 6), "Member alignment")
        p = member["probability"]
        check_probabilities(p)
        require(np.array_equal(probabilities(member["raw"]), p), "Member probability")
        parts.append(p)
    result["probability"] = np.mean(parts, axis=0)
    check_probabilities(result["probability"])
    return result


def classify(ids, scores, truth_ids, truth, model):
    require(np.array_equal(ids, truth_ids) and len(set(ids)) == len(ids) == len(truth)
            and len(ids) > 0, "Unmatched IDs")
    require(scores.shape == (len(ids), len(CLASSES)) and np.isfinite(scores).all()
            and np.isin(truth, np.arange(6)).all(), "Invalid classification input")
    if model == "mlp_ens":
        check_probabilities(scores)
    pred = scores.argmax(axis=1)
    labels = np.arange(len(CLASSES))
    c = confusion_matrix(truth, pred, labels=labels)
    support = c.sum(axis=1)
    present = support > 0
    f = f1_score(truth, pred, labels=labels, average=None, zero_division=0)
    ap = None
    if model != "centroid" and 0 < support[2] < len(ids):
        p = scores if model == "mlp_ens" else probabilities(scores)
        ap = float(average_precision_score(truth == 2, p[:, 2]))
    return dict(n=len(ids), support=support.tolist(), confusion=c.tolist(),
                normalized=[(row / n).tolist() if n else [None] * 6 for row, n in zip(c, support)],
                f1=[float(v) if n else None for v, n in zip(f, support)],
                macro_f1=float(f[present].mean()),
                balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                mcc=float(matthews_corrcoef(truth, pred)) if
                present.sum() > 1 and np.count_nonzero(c.sum(axis=0)) > 1 else None,
                endodermis_ap=ap, endodermis_fraction=float(support[2] / len(ids)))
