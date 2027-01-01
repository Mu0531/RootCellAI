"""Independent classification checks from raw scores, frozen IDs and separate truth."""
import numpy as np


def check_distribution(p, n):
    if (p.shape != (n, 6) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=1e-5)):
        raise ValueError("Probability check")


def verify_ensemble(members, combined, ids, folds):
    """Reconstruct all three distributions directly from aligned raw logits."""
    if set(members) != {20261222, 20261223, 20261224} or len(set(ids)) != len(ids):
        raise ValueError("Seeds or IDs")
    total = np.zeros((len(ids), 6), dtype=np.float64)
    for seed in (20261222, 20261223, 20261224, None):
        data = combined if seed is None else members[seed]
        fields = {"ids", "classes", "fold", "probability"}
        if seed is not None:
            fields.add("raw")
        if (set(data) != fields or not np.array_equal(data["ids"], ids)
                or not np.array_equal(data["fold"], folds)
                or data["classes"].tolist() != "Columella Cortex Endodermis Epidermis LRC Stele".split()):
            raise ValueError("OOF schema or alignment")
        check_distribution(data["probability"], len(ids))
        if seed is None:
            expected = total / 3
        else:
            raw = data["raw"]
            if raw.dtype != np.float32 or raw.shape != total.shape or not np.isfinite(raw).all():
                raise ValueError("Invalid logits")
            ex = np.exp(raw.astype(float) - raw.max(1)[:, None])
            expected = ex / ex.sum(1)[:, None]
            total += expected
        if not np.allclose(data["probability"], expected, atol=1e-6, rtol=1e-5):
            raise ValueError("Probability reconstruction")
    return total / 3


def verify_classification(report, ids, labels, expected_ids, scores, classes, model):
    if list(classes) != "Columella Cortex Endodermis Epidermis LRC Stele".split():
        raise ValueError("Class order")
    n = len(expected_ids)
    if (not n or list(ids) != list(expected_ids) or len(set(ids)) != n or len(labels) != n
            or not np.isin(labels, range(6)).all() or scores.shape != (n, 6)
            or not np.isfinite(scores).all()):
        raise ValueError("Wrong IDs, labels or score matrix")
    if model == "mlp_ens":
        check_distribution(scores, n)
    c = np.zeros((6, 6), np.int64)
    for row, y in zip(scores, labels):
        c[y, max(range(6), key=row.__getitem__)] += 1
    t, p = c.sum(axis=1), c.sum(axis=0)
    d = c.diagonal()
    denom = np.sqrt(float(n*n - t @ t) * float(n*n - p @ p))
    ap = None
    if model != "centroid" and 0 < t[2] < n:
        z = np.asarray(scores, dtype=np.float64)
        if model == "mlp_ens":
            prob = z
        else:
            ex = np.exp(z - z.max(axis=1, keepdims=True))
            prob = ex / ex.sum(axis=1, keepdims=True)
        if not (np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
                and np.allclose(prob.sum(1), 1, atol=1e-6, rtol=1e-5)):
            raise ValueError("Probability check")
        order = np.argsort(-prob[:, 2], kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(prob[order, 2])), n - 1]
        hits = np.cumsum(np.asarray(labels)[order] == 2)[ends]
        ap = np.sum(np.diff(np.r_[0, hits]) * hits / (ends + 1)) / t[2]
    f1 = [2 * ok / (a + b) if a else None for ok, a, b in zip(d, t, p)]
    expected = dict(f1=f1, macro_f1=np.mean([f for f in f1 if f is not None]),
                    balanced_accuracy=np.mean([d[i] / t[i] for i in range(6) if t[i]]),
                    mcc=(n * d.sum() - t @ p) / denom if denom else None,
                    endodermis_ap=ap, endodermis_fraction=t[2] / n,
                    normalized=[list(row / m) if m else [None] * 6 for row, m in zip(c, t)])
    if report["n"] != n or report["support"] != t.tolist() or report["confusion"] != c.tolist():
        raise ValueError("Counts")

    def match(a, b):
        if isinstance(b, list):
            return isinstance(a, list) and len(a) == len(b) and all(map(match, a, b))
        if b is None:
            return a is None
        return a is not None and np.isfinite(a) and np.isclose(a, b, atol=1e-6, rtol=1e-5)
    for name, v in expected.items():
        if not match(report[name], v):
            raise ValueError(f"Classification mismatch: {name}")


# Calibration replay uses the original inputs and no production fitting or scoring functions.
def verify_values(actual, expected, path="result"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{path} fields")
        for k, v in expected.items():
            verify_values(actual[k], v, f"{path}.{k}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path} length")
        for i, v in enumerate(expected):
            verify_values(actual[i], v, f"{path}[{i}]")
        return
    if isinstance(expected, (float, np.floating)):
        if actual is None or not np.isfinite(actual) or not np.isclose(
                actual, expected, atol=1e-6, rtol=1e-5):
            raise ValueError(f"{path}: numeric mismatch")
    elif actual != expected:
        raise ValueError(f"{path}: exact mismatch")


def _distribution(raw, ensemble, t):
    if ensemble:
        check_distribution(raw, len(raw))
        raw = np.log(np.clip(raw, 1e-12, None))
    a = raw.astype(np.float64) / t
    e = np.exp(a - a.max(axis=1)[:, None])
    p = e / e.sum(axis=1)[:, None]
    check_distribution(p, len(raw))
    if not np.array_equal(p.argmax(1), raw.argmax(1)):
        raise ValueError("Changed prediction")
    return p


def _verify_tau(s, groups):
    """Binary search over distinct cutoffs using exact fractional acceptance."""
    from fractions import Fraction
    strata = [np.sort(s[groups == k]) for k in sorted(set(groups))]
    levels = np.unique(s)
    lo, hi = 0, len(levels)
    while hi-lo > 1:
        mid = (lo+hi)//2
        rejected = sum(Fraction(int(a.searchsorted(levels[mid])), len(a)) for a in strata)
        if rejected * 10 <= len(strata):
            lo = mid
        else:
            hi = mid
    return levels[lo]


def verify_locks(lock, scores, y, studies, ensemble):
    from scipy.optimize import minimize_scalar
    group_ids = [np.flatnonzero(studies == j) for j in sorted(set(studies))]
    if set(lock) != {"A", "B", "U"} or set(scores) != {"A", "B"}:
        raise ValueError("State coverage")
    for name in ("A", "B", "U"):
        raw = scores["A" if name == "A" else "B"]

        def objective(t):
            p = _distribution(raw, ensemble, t)
            losses = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))
            return np.mean([np.mean(losses[g]) for g in group_ids])

        t = 1.
        if name != "U":
            opt = minimize_scalar(lambda x: objective(np.exp(x)), bounds=np.log([.05, 20.]),
                                  method="bounded", options=dict(xatol=1e-10, maxiter=500))
            if not opt.success:
                raise ValueError("Replay optimization failure")
            _, _, t = min((objective(v), abs(np.log(v)), v)
                          for v in [np.exp(opt.x), 20., .05, 1.])
        p = _distribution(raw, ensemble, t)
        s = p.max(1)
        tau = _verify_tau(s, studies)
        expected = dict(T=t, tau=tau, boundary=t in (.05, 20.))
        if name == "B":
            expected["classes"] = []
            for k in range(6):
                select = p.argmax(1) == k
                n = int(select.sum())
                v = tau if n < 50 else _verify_tau(s[select], studies[select])
                expected["classes"].append(dict(tau=v, n=n, fallback=n < 50))
        verify_values(lock[name], expected, name)
        stored = lock[name]
        if (name == "U" and stored["T"] != 1) or not .05 <= stored["T"] <= 20:
            raise ValueError("Temperature bounds")
        applied = _distribution(raw, ensemble, stored["T"]).max(1)
        if stored["tau"] != _verify_tau(applied, studies):
            raise ValueError("Inexact locked cutoff")
        if name == "B":
            for k, item in enumerate(stored["classes"]):
                mask = raw.argmax(1) == k
                cut = stored["tau"] if mask.sum() < 50 else _verify_tau(applied[mask], studies[mask])
                if item["tau"] != cut:
                    raise ValueError("Inexact class cutoff")


def _recount(y, pred, mask):
    def frac(x, n):
        return float(x)/n if n else None

    n, a = len(y), int(mask.sum())
    full = np.bincount(y, minlength=6)
    matrix = np.bincount((6*y+pred)[mask], minlength=36).reshape(6, 6)
    classes = []
    for k, total in enumerate(full):
        kept, hit = int(matrix[k].sum()), int(matrix[k, k])
        share = total/n
        classes.append(dict(n=total, accepted=kept, hits=hit, errors=kept-hit, share=share,
                            coverage=frac(kept, total), rejection=frac(total-kept, total),
                            recall=frac(hit, total), risk=frac(kept-hit, kept),
                            lower=max(0., 1-(1-a/n)/share) if total else None))
    e = classes[2]
    wrong = a-matrix.trace()
    c = a/n
    return dict(classes=classes, n=n, accepted=a, errors=wrong, risk=frac(wrong, a), c=c,
                deviation=abs(c-.90), endo_n=e["n"], endo_accepted=e["accepted"],
                endo_hits=e["hits"], endo_share=e["share"], lower=e["lower"],
                C_endo=e["coverage"], R_endo=e["recall"],
                gap=e["coverage"]-c if full[2] else None,
                relative_rejection=frac(e["rejection"], 1-c) if full[2] else None,
                random_C=c if full[2] else None,
                random_R=c*np.mean(pred[y == 2] == 2) if full[2] else None,
                random_risk=np.mean(pred != y) if a else None)


def verify_selective(result, traces, lock, ids, y, raw, ensemble):
    import hashlib
    pred = raw.argmax(1)
    if len(set(ids)) != len(y) or not np.array_equal(traces["pred"], pred):
        raise ValueError("Prediction identity")
    expected = dict(calibration={}, policies={}, switches={})
    masks = {}
    n = len(y)
    correct = pred == y
    hashes = [hashlib.sha256(("20261222|" + str(i)).encode("utf-8")).digest() for i in ids]
    for state in ("U", "A", "B"):
        cfg = lock[state]
        p = _distribution(raw, ensemble, cfg["T"])
        saved = traces[state+"_p"]
        check_distribution(saved, n)
        if not np.allclose(p, saved, atol=1e-6, rtol=1e-5):
            raise ValueError("Calibrated distribution")
        s = p.max(1)
        bins = []
        ece = 0.
        for j in range(15):
            use = (s >= j/15) & ((s < (j+1)/15) if j < 14 else True)
            size = int(use.sum())
            acc = conf = None
            if size:
                conf = s[use].mean()
                acc = correct[use].mean()
                ece += abs(correct[use].sum()-s[use].sum())/n
            bins.append(dict(n=size, confidence=conf, accuracy=acc))
        levels, inverse, sizes = np.unique(s, return_inverse=True, return_counts=True)
        errors = np.bincount(inverse, weights=~correct, minlength=len(levels))[::-1].cumsum()
        a = sizes[::-1].cumsum()
        risk = errors/a
        curve = np.stack([levels[::-1], a, errors, a/n, risk], axis=1)
        stored = traces[state+"_curve"]
        if (curve.shape != stored.shape or not np.array_equal(curve[:, 1:3], stored[:, 1:3])
                or not np.allclose(curve, stored, atol=1e-6, rtol=1e-5)):
            raise ValueError("Risk coverage sequence")
        true_p = np.take_along_axis(p, y[:, None], axis=1).ravel()
        expected["calibration"][state] = dict(
            cfg, bins=bins, n=n, nll=-np.log(np.clip(true_p, 1e-12, 1)).sum()/n,
            brier=(1-2*true_p+(p*p).sum(1)).mean(), ece=ece, aurc=(risk*sizes[::-1]).sum()/n)
        order = sorted(range(n), key=lambda i: (-s[i], hashes[i], ids[i]))
        decisions = dict(locked=s >= cfg["tau"], fixed80=s >= .8)
        for percent in (80, 90):
            decisions[f"budget{percent}"] = np.isin(np.arange(n), order[:n*percent//100])
        if state == "B":
            decisions["by_class"] = np.array([v >= cfg["classes"][k]["tau"]
                                              for v, k in zip(s, pred)])
        for policy, keep in decisions.items():
            k = state+"_"+policy
            if not np.array_equal(keep, traces[k]):
                raise ValueError(f"Acceptance mask {k}")
            masks[k] = keep
            expected["policies"].setdefault(policy, {})[state] = _recount(y, pred, keep)

    for policy in ("locked", "budget90", "budget80"):
        a, b = masks["A_"+policy], masks["B_"+policy]
        record = dict(both=int(np.sum(a & b)), neither=int(np.sum(~(a | b))))
        for name, mask in (("incoming", b & ~a), ("outgoing", a & ~b)):
            record[name] = dict(n=int(mask.sum()), errors=int((~correct[mask]).sum()),
                                endo=int((y[mask] == 2).sum()),
                                hits=int(((y[mask] == 2) & correct[mask]).sum()))
        if policy != "locked":
            if record["incoming"]["n"] != record["outgoing"]["n"]:
                raise ValueError("Unbalanced budget")
            for col, name in (("risk", "delta_risk"), ("C_endo", "delta_C"), ("R_endo", "delta_R")):
                vals = expected["policies"][policy]
                record[name] = None if vals["A"][col] is None else vals["B"][col]-vals["A"][col]
        expected["switches"][policy] = record
    verify_values(result, expected)


def verify_outside(report, raw, ensemble, lock):
    expected = {}
    for state in ("U", "A", "B"):
        p = _distribution(raw, ensemble, lock[state]["T"])
        count = np.count_nonzero(np.any(p >= lock[state]["tau"], axis=1))
        expected[state] = dict(n=len(raw), accepted=count, c=count/len(raw) if len(raw) else None)
    verify_values(report, expected)
