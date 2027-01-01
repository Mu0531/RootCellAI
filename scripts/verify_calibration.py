"""Recompute calibration metrics using archived scores and independent labels."""
import numpy as np

from src.baselines_inputs import DATA, SPLITS, rows
from src.calibration_common import (CPU, GPU, CLASSES, ENS, SINGLE_SEED_MLP, MODELS, SEEDS, checked, index,
                              load_npz, manifest, lodo_task)
from src.runtime import require
from src.verify_results import (check_distribution, verify_ensemble, verify_locks,
                                verify_selective, verify_outside)


def replay_inputs(d, h, ids, slots):
    def load(model):
        base = GPU if model.startswith("mlp") else CPU
        name = f"{model}-{d}-{h}.npz"
        a = load_npz(checked(base/"assembled"/name, manifest(base)[name]))
        require(np.array_equal(a["ids"], ids) and np.array_equal(a["fold"], slots) and
                a["classes"].tolist() == CLASSES, "Replay ID, class or fold mismatch")
        check_distribution(a["probability"], len(ids))
        if model != ENS:
            z = a["raw"].astype(float)
            ex = np.exp(z - z.max(1)[:, None])
            require(np.isfinite(z).all() and np.allclose(ex/ex.sum(1)[:, None], a["probability"],
                    atol=1e-6, rtol=1e-5), "Source logits")
        return a

    mlp = {seed: load(f"mlp_{seed}") for seed in SEEDS}
    combined = verify_ensemble(mlp, load(ENS), ids, slots)
    return {"logreg": load("logreg")["raw"], "lgbm": load("lgbm")["raw"],
            SINGLE_SEED_MLP: mlp[SEEDS[0]]["raw"], ENS: combined}


def verify(held, locks, outer, traces, supplement, outside, evidence):
    meta = index(CPU)["inputs"]

    def split(name):
        return list(rows(checked(SPLITS/name, meta["splits"][name])))

    # Rebuild references from the audited disposition table, independently of both packets.
    ref = {}
    for row in rows(checked(DATA/"dispositions.csv", meta["dispositions"])):
        if row["population"] == "closed":
            uid = row["stable_id"]
            require(uid not in ref, "Duplicate reference")
            ref[uid] = row["study"], CLASSES.index(row["canonical_label"])
    ids = np.array(sorted(ref))
    studies = np.array([ref[i][0] for i in ids])
    y = np.array([ref[i][1] for i in ids])
    use = studies == held
    frozen = split("outer.csv")
    require(len(ref) == 52384 and [r["stable_id"] for r in frozen] == ids.tolist()
            and [r["lodo_holdout"] for r in frozen] == studies.tolist()
            and np.array_equal(traces["ids"], ids[use]) and np.array_equal(traces["y"], y[use])
            and np.array_equal(traces["classes"], CLASSES), "Closed references")
    ins = [r for r in split("inner.csv") if r["outer"] == held]
    require([r["stable_id"] for r in ins] == ids[~use].tolist() and
            [r["B"] for r in ins] == studies[~use].tolist(), "Calibration scope")
    fold = {d: replay_inputs(d, held, ids[~use], np.array([r[d] for r in ins])) for d in "AB"}
    scores = replay_inputs("LODO", "all", ids, studies)
    all_out = split("outside.csv")
    outside_ids = [r["stable_id"] for r in all_out if r["study"] == held]
    require(len(all_out) == len({r["stable_id"] for r in all_out}) == 7940 and
            not set(outside_ids).intersection(ref) and outside_ids == outside["ids"].tolist() and
            outside["classes"].tolist() == CLASSES, "Outside scope")
    components = []
    for name in ("logreg", "lgbm", *(f"mlp_{s}" for s in SEEDS)):
        model, seed = ("mlp", int(name[4:])) if name.startswith("mlp") else (name, SEEDS[0])
        folder, marker = lodo_task(held, model, seed)
        proof = evidence[name]
        require(proof["task"] == folder.name and proof["sha256"] == marker["outputs"]["fit.npz"]
                and proof["repeat_equal"], "Outside model evidence")
        with np.load(checked(folder/"fit.npz", proof["sha256"])) as fit:
            require(all(np.array_equal(fit[k], ids[~use]) for k in ("fit_ids", "scaler_ids", "hvg_ids"))
                    and np.array_equal(fit["ids"], ids[use]), "Outside routing")
        z = outside[name].astype(float)
        require(z.shape == (len(outside_ids), 6) and np.isfinite(z).all(), "Outside scores")
        if model == "mlp":
            ex = np.exp(z - z.max(1, keepdims=True))
            components.append(ex/ex.sum(1, keepdims=True))
    q = sum(components)/3
    check_distribution(outside[ENS], len(q))
    require(np.allclose(q, outside[ENS], atol=1e-6, rtol=1e-5), "Outside matched ensemble")
    for m in MODELS:
        verify_locks(locks[m], {d: fold[d][m] for d in "AB"}, y[~use], studies[~use], m == ENS)
        details = {k[len(m)+1:]: a for k, a in traces.items() if k.startswith(m+"_")}
        verify_selective(outer[m], details, locks[m], ids[use], y[use], scores[m][use], m == ENS)
        verify_outside(supplement[m], q if m == ENS else outside[m], m == ENS, locks[m])
    return dict(study=held, n=int(use.sum()), calibration_n=int((~use).sum()),
                outside_n=len(outside_ids), models=len(MODELS), temperatures=2*len(MODELS),
                locked_thresholds=3*len(MODELS), class_thresholds=6*len(MODELS),
                masks=sum(len(v) for r in outer.values() for v in r["policies"].values()),
                curve_points=sum(len(v) for k, v in traces.items() if k.endswith("_curve")),
                status="verified")
