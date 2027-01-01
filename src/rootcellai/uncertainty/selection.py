"""Fit equal-study calibration on known OOF rows and read fixed operating points."""
from math import lcm

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def fit_thresholds(logits, true_column, distance, domain):
    z = np.asarray(logits, dtype=float)
    y = np.asarray(true_column)
    d = np.asarray(distance)
    n = len(y)
    if (z.ndim != 2 or z.shape[0] != n or d.shape != (n,) or domain.shape != (n,)
            or not np.isfinite(z).all() or not np.isfinite(d).all() or np.any(d < 0)
            or y.dtype.kind not in "iu" or (y < 0).any() or (y >= z.shape[1]).any()):
        raise ValueError("Expected aligned, known-only OOF scores")
    _, group, counts = np.unique(domain, return_inverse=True, return_counts=True)
    unit = lcm(*map(int, counts))
    if not len(counts) or 100*unit*len(counts) >= 2**63:
        raise ValueError("Invalid study weights")
    weights = (unit // counts)[group]
    total = unit*len(counts)

    def nll(temp):
        scores = z/temp
        losses = logsumexp(scores, axis=1)-scores[np.arange(n), y]
        return float(np.average(losses, weights=weights))

    fit = minimize_scalar(lambda u: nll(np.exp(u)), method="bounded",
                          bounds=(np.log(.05), np.log(20.)), options={"xatol":1e-10})
    if not fit.success:
        raise ValueError("Temperature optimization failed")
    temp = min((1., .05, 20., float(np.exp(fit.x))), key=lambda t: (nll(t), abs(np.log(t)), t))
    p = softmax(z/temp, axis=1).max(axis=1)
    result = {}
    for budget in (0,5,8):
        cap = None
        keep = np.ones(n, dtype=bool)
        if budget:
            order = np.argsort(d, kind="stable")
            k = np.searchsorted(100*np.cumsum(weights[order]), (100-budget)*total)
            cap = float(d[order[k]])
            keep = d <= cap
        order = np.flatnonzero(keep)
        order = order[np.argsort(-p[order], kind="stable")]
        end = np.flatnonzero(np.r_[p[order[1:]] != p[order[:-1]], True])
        mass = np.cumsum(weights[order])[end]
        # The single-score baseline retains its original inclusive quantile rule.
        k = np.argmin(abs(10*mass-9*total)) if budget else np.searchsorted(10*mass, 9*total)
        threshold = float(p[order[end[k]]])
        result[budget] = dict(T=temp, D=cap, P=threshold, coverage=float(mass[k]/total))
    return result


def acceptance_weights(score, known):
    """First 90% coverage crossing, with one fraction for the entire boundary tie."""
    if score.shape != known.shape or not np.isfinite(score).all() or not known.any():
        raise ValueError("No known rows or invalid scores")
    n = int(known.sum())
    boundary = np.partition(score[known], (9*n-1)//10)[(9*n-1)//10]
    below, tied = score < boundary, score == boundary
    fraction = (9*n-10*np.sum(below & known))/(10*np.sum(tied & known))
    return below.astype(float) + fraction*tied


def evaluate(logits, distance, labels, classes, policy, focus):
    proba = softmax(np.asarray(logits, dtype=float)/policy["T"], axis=1)
    p = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    known = np.isin(labels, classes)
    if known.all() or not known.any():
        raise ValueError("Both known and held-out rows required")
    cap, threshold = policy["D"], policy["P"]
    if cap is None:
        score, fixed = 1-p, p >= threshold
    else:
        score = np.maximum((distance-cap)/max(cap,1e-12), (threshold-p)/max(1-threshold,1e-12))
        fixed = (distance <= cap) & (p >= threshold)
    def metrics(w):
        total = w[known].sum()
        coverage = float(w[known].mean())
        subset = known & (labels == focus)
        return dict(coverage=coverage, unknown_accept=float(w[~known].mean()),
                    risk=float(w[known & (pred != labels)].sum()/total) if total else None,
                    gap=abs(float(w[subset].mean())-coverage) if subset.any() else None)
    return dict(matched=metrics(acceptance_weights(score, known)), deployed=metrics(fixed))
