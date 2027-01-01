"""Post-lock scoring. No calibration or threshold search is imported here."""
import hashlib
import numpy as np
from scipy.special import softmax

from .calibration_common import ENS, STATES, native
from .runtime import require


def scaled(raw, model, temperature):
    z = np.asarray(raw, float)
    if model == ENS:
        z = np.log(np.maximum(z, 1e-12))
    p = softmax(z / temperature, axis=1)
    require(np.isfinite(p).all() and np.array_equal(p.argmax(1), raw.argmax(1)), "Changed Top-1")
    return p


def ratio(a, b):
    return a / b if b else None


def reliability(y, p):
    s, correct = p.max(1), p.argmax(1) == y
    bins = []
    groups = np.searchsorted(np.arange(1, 15) / 15, s, side="right")
    ece = 0.
    for j in range(15):
        use = groups == j
        n = int(use.sum())
        acc, avg = ratio(correct[use].sum(), n), ratio(s[use].sum(), n)
        bins.append(dict(n=n, accuracy=acc, confidence=avg))
        if n:
            ece += n * abs(acc - avg) / len(y)
    order = np.argsort(-s, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(s[order])), len(y)-1]
    accepted = end + 1
    errors = np.cumsum(~correct[order])[end]
    curve = np.column_stack((s[order[end]], accepted, errors, accepted/len(y), errors/accepted))
    aurc = np.dot(np.diff(np.r_[0, accepted]), errors / accepted) / len(y)
    return dict(n=len(y), nll=-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean(),
                brier=np.square(p - np.eye(6)[y]).sum(1).mean(), ece=ece, aurc=aurc,
                bins=bins), curve


def selective(y, pred, mask):
    n, a = len(y), int(mask.sum())
    correct = y == pred
    errors = int((mask & ~correct).sum())
    c = a / n
    classes = []
    for k in range(6):
        ref = y == k
        nk, ak = int(ref.sum()), int((ref & mask).sum())
        hits = int((ref & mask & correct).sum())
        classes.append(dict(n=nk, accepted=ak, hits=hits, errors=ak-hits, share=nk/n,
                            coverage=ratio(ak, nk), rejection=ratio(nk-ak, nk),
                            recall=ratio(hits, nk), risk=ratio(ak-hits, ak),
                            lower=ratio(max(0, nk-n+a), nk)))
    e = classes[2]
    ne, ae = e["n"], e["accepted"]
    return dict(n=n, accepted=a, errors=errors, c=c, deviation=abs(c-.9), risk=ratio(errors, a),
                endo_n=ne, endo_accepted=ae, endo_hits=e["hits"], endo_share=e["share"],
                lower=e["lower"], C_endo=e["coverage"], R_endo=e["recall"],
                gap=ratio(ae*n-a*ne, ne*n), relative_rejection=ratio((ne-ae)*n, ne*(n-a)),
                random_C=c if ne else None, random_R=ratio(c*((y == 2) & correct).sum(), ne),
                random_risk=(~correct).mean() if a else None, classes=classes)


def ranked(ids, s, ties):
    return np.lexsort((ids, ties, -s))


def changes(y, pred, first, second, budget):
    def counts(mask):
        return dict(n=mask.sum(), errors=(mask & (pred != y)).sum(),
                    endo=(mask & (y == 2)).sum(), hits=(mask & (y == 2) & (pred == y)).sum())
    i, o = counts(second & ~first), counts(first & ~second)
    out = dict(incoming=i, outgoing=o, both=(first & second).sum(), neither=(~first & ~second).sum())
    if budget:
        require(i["n"] == o["n"], "Unequal exchanges")
        m, ne = int(first.sum()), int((y == 2).sum())
        out.update(delta_risk=ratio(i["errors"]-o["errors"], m),
                   delta_C=ratio(i["endo"]-o["endo"], ne), delta_R=ratio(i["hits"]-o["hits"], ne))
    return out


def score_model(model, lock, ids, y, raw):
    require(len(set(ids)) == len(ids) == len(y) == len(raw) > 0 and np.isin(y, range(6)).all(),
            "Missing or duplicate observations")
    ties = np.array([hashlib.sha256(f"20261222|{uid}".encode()).hexdigest() for uid in ids])
    pred = raw.argmax(1)
    result = dict(calibration={}, policies={}, switches={})
    traces = {"pred": pred}
    for state in STATES:
        config = lock[state]
        p = scaled(raw, model, config["T"])
        s = p.max(1)
        metrics, curve = reliability(y, p)
        result["calibration"][state] = dict(metrics, **config)
        traces[state+"_curve"] = curve
        traces[state+"_p"] = p
        masks = {"locked": s >= config["tau"], "fixed80": s >= .8}
        order = ranked(ids, s, ties)
        for q in (90, 80):
            keep = np.zeros(len(y), bool)
            keep[order[:q*len(y)//100]] = True
            masks[f"budget{q}"] = keep
        if state == "B":
            cuts = np.array([v["tau"] for v in config["classes"]])
            masks["by_class"] = s >= cuts[pred]
        for policy, mask in masks.items():
            result["policies"].setdefault(policy, {})[state] = selective(y, pred, mask)
            traces[state+"_"+policy] = mask
    for policy in ("locked", "budget90", "budget80"):
        result["switches"][policy] = changes(y, pred, traces["A_"+policy], traces["B_"+policy],
                                             policy.startswith("budget"))
    return native(result), traces


def outside_scores(model, lock, raw):
    out = {}
    for state in STATES:
        cfg = lock[state]
        accepted = scaled(raw, model, cfg["T"]).max(1) >= cfg["tau"]
        out[state] = dict(n=len(raw), accepted=int(accepted.sum()), c=ratio(accepted.sum(), len(raw)))
    return native(out)
