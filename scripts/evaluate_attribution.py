"""Paired score replay and post-lock exploratory outside inference."""
from collections import defaultdict
import numpy as np

from run_calibration import stage_record
from src.ablation import movements
from src.evaluate import classify
from src.fold_data import read_counts, transform
from src.baselines_inputs import DATA, SPLITS, rows
from src.calibration_common import RUN, STATES, native
from src.attribution_common import (CPU, FIT, FROZEN, ATTRIBUTION_DIR, SINGLE_SEED_MLP, SINGLE, STUDIES, checked, collect,
                              get_scores, index, jobs, load_npz, locks, original, table, task, truth)
from src.outside import check_route, forward, outside_packet
from src.records import read_json, save, now
from src.runtime import SEED, configure_cuda, require
from src.selective import outside_scores, score_model
from src.tasks import resources, serial


def difference(b, a):
    return None if b is None or a is None else b - a


def metrics(classification, result):
    random, lodo = classification["random"], classification["LODO"]
    out = {("classification", "U", "F1_random"): random["macro_f1"],
           ("classification", "U", "F1_LODO"): lodo["macro_f1"],
           ("classification", "U", "F1_gap"): random["macro_f1"] - lodo["macro_f1"],
           ("classification", "U", "AP_random"): random["endodermis_ap"],
           ("classification", "U", "AP_LODO"): lodo["endodermis_ap"]}
    for state, rec in result["calibration"].items():
        for k in ("T", "tau", "nll", "brier", "ece", "aurc"):
            out["calibration", state, k] = rec[k]
    for policy, states in result["policies"].items():
        for state, rec in states.items():
            for k in ("n", "accepted", "errors", "c", "deviation", "risk", "endo_n",
                      "endo_accepted", "endo_hits", "gap", "C_endo", "R_endo",
                      "relative_rejection", "lower", "random_C", "random_R", "random_risk"):
                out[policy, state, k] = rec[k]
    for policy, rec in result["switches"].items():
        for k in ("both", "neither"):
            out[policy, "switch", k] = rec[k]
        for direction in ("incoming", "outgoing"):
            for k, v in rec[direction].items():
                out[policy, "switch", direction+"_"+k] = v
    return out


def pair(rows_out, m, h, before, after):
    require(before.keys() == after.keys(), "Pair fields")
    for vals in (before, after):
        for (p, state, k), b in list(vals.items()):
            if state == "B" and (p, "A", k) in vals:
                vals[p, "B-A", k] = difference(b, vals[p, "A", k])
    for (p, state, k), x in before.items():
        y = after[p, state, k]
        rows_out.append(dict(model=m, study=h, policy=p, state=state, metric=k,
                             original=x, ablated=y, delta=difference(y, x)))


def summary(pairs):
    by = defaultdict(dict)
    for r in pairs:
        by[r["model"], r["policy"], r["state"], r["metric"]][r["study"]] = r
    for (m, policy, state, metric), values in by.items():
        require(set(values) == set(STUDIES), "Study coverage")
        for scope, group in [("primary", STUDIES), ("exploratory_non_Denyer", STUDIES[:1]+STUDIES[2:]),
                             ("exploratory_Denyer", STUDIES[1:2])]:
            for col in ("original", "ablated", "delta"):
                a = {s: values[s][col] for s in group if values[s][col] is not None}
                v = list(a.values())
                lo, hi = min(v, default=None), max(v, default=None)
                yield dict(model=m, scope=scope, policy=policy, state=state, metric=metric,
                           series=col, K=len(v), mean=np.mean(v) if v else None,
                           sd=np.std(v, ddof=1) if len(v)>1 else None,
                           minimum=lo, maximum=hi, span=difference(hi, lo),
                           studies_min="|".join(s for s in a if a[s]==lo) or None,
                           studies_max="|".join(s for s in a if a[s]==hi) or None,
                           up=sum(z>0 for z in v), down=sum(z<0 for z in v), ties=v.count(0))


def hvg():
    genes = [r["h5ad_id"] for r in rows(FROZEN.parent/"agi_features.csv")]
    masks = {name: {r["agi"] for r in rows(FROZEN/(name+".csv"))}
             for name in ("organelle", "ribosome", "protoplasting", "union")}
    old = {k: v for base in {original(m) for m in SINGLE} for k,v in jobs(base).items()}
    for key, j in jobs(FIT).items():
        m,d,h,f = key
        def features(base, job):
            return [genes[i] for i in load_npz(task(base, job), ["hvg"])["hvg"]]
        a = features(original(m), old[key])
        b = features(FIT, j)
        yield dict(model=m, design=d, outer=h, fold=f, **movements(a, b, masks["union"]),
                   **{k:len(set(a)&v) for k,v in masks.items()}, new_n=len(b),
                   new_overlap=len(set(b)&masks["union"]))


def evaluate():
    cuts = locks()
    stage_record("lock")
    stage_record("outside")
    ref = truth()
    splits = index(CPU)["inputs"]["splits"]
    outer = list(rows(checked(SPLITS/"outer.csv", splits["outer.csv"])))
    ids = ref["ids"]
    require(np.array_equal(ids, [r["stable_id"] for r in outer]) and
            np.array_equal(ref["studies"], [r["study"] for r in outer]), "Outer alignment")
    random = np.array([r["random_fold"] for r in outer])
    pairs, extra, thresholds = [], [], []
    for m in SINGLE:
        before, after = {}, {}
        for d, slots in [("random", random), ("LODO", ref["studies"])]:
            u, before[d] = get_scores(m, d)
            require(np.array_equal(u, ids), "Original ID alignment")
            after[d] = collect(m, d, "all", ids, slots)
        for h in STUDIES:
            sel = ref["studies"] == h
            uid, y = ids[sel], ref["labels"][sel]
            values = []
            old = read_json(RUN/"lock"/h/"result.json")[m]
            for label, z, lock in [("original", before, old), ("ablated", after, cuts[h][m])]:
                cls = {d: classify(uid, a[sel], uid, y, m) for d,a in z.items()}
                res, tr = score_model(m, lock, uid, y, z["LODO"][sel])
                base = ATTRIBUTION_DIR/"closed"/h/m/label
                save(base/"result.json", dict(classification=cls, selective=res))
                save(base/"trace.npz", dict(ids=uid, y=y, **tr))
                values.append(metrics(cls, res))
                for k, c in enumerate(lock["B"]["classes"]):
                    thresholds.append(dict(model=m, study=h, series=label, predicted=k, **c))
            pair(pairs, m, h, *values)
        print(now(), "Closed", m, flush=True)
    table("paired", pairs, True)
    table("summary", summary(pairs), True)
    table("class_thresholds", thresholds, True)
    table("hvg", hvg(), True)
    outside = list(rows(checked(SPLITS/"outside.csv", splits["outside.csv"])))
    out_ids = {r["stable_id"] for r in outside}
    require(len(out_ids)==len(outside)==7940 and out_ids.isdisjoint(ids), "Outside leakage")
    group = jobs(FIT)
    torch = configure_cuda(SEED)
    for h in STUDIES:
        uid = np.array([r["stable_id"] for r in outside if r["study"] == h])
        counts = read_counts(outside_packet(h, uid), DATA)
        prior = read_json(RUN/"outside"/h/"result.json")
        arrays, results = dict(ids=uid), {}
        for m in SINGLE:
            a = load_npz(task(FIT, group[m, "LODO", h, h]))
            check_route(h, counts, uid, ids[ref["studies"]!=h], a)
            x = transform(counts, a)
            weights = {k[6:]:v for k,v in a.items() if k.startswith("model_")}
            arrays[m] = forward("mlp" if m == SINGLE_SEED_MLP else m, x, weights, torch)
            results[m] = outside_scores(m, cuts[h][m], arrays[m])
            def flatten(v):
                return {("outside_exploratory", s, k): v[s][k] for s in STATES for k in ("n","accepted","c")}
            pair(extra, m, h, flatten(prior[m]), flatten(results[m]))
        save(ATTRIBUTION_DIR/"outside"/h/"trace.npz", arrays)
        save(ATTRIBUTION_DIR/"outside"/h/"result.json", results)
        print(now(), "Outside", h, len(uid), flush=True)
    table("outside", extra, True)
    table("outside_summary", summary(extra), True)


if __name__ == "__main__":
    with serial():
        print(now(), resources(False), flush=True)
        evaluate()
