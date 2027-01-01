"""Compute the preregistered primary comparisons after all fits are complete."""
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from run_ood import ART, MODELS, ROOT, check_run, name, sha, write
from progress import snapshot
from rootcellai.cohort import STUDIES, LABELS, Cohort, split
from rootcellai.uncertainty.selection import fit_thresholds, evaluate


def packet(c, model, outer, tissue, inner):
    task = model,outer,tissue,inner
    tr, query = split(c.study, c.label, outer, tissue, inner)
    with np.load(ART / (name(task) + ".npz"), allow_pickle=False) as data:
        if not (np.array_equal(data["train"], tr) and np.array_equal(data["query"], query)
                and np.array_equal(data["classes"], np.unique(c.label[tr]))):
            raise ValueError("Fold identity mismatch")
        return query, data["logits"], data["distance"]


def compare(c, model, outer, tissue, dest):
    parts = [packet(c, model, outer, tissue, i) for i in range(4) if i != outer]
    rows, z, d = [np.concatenate(a) for a in zip(*parts)]
    pool, _ = split(c.study, c.label, outer, tissue, -1)
    if not np.array_equal(np.sort(rows), pool):
        raise ValueError("Wrong inner OOF membership")
    classes, y = np.unique(c.label[rows], return_inverse=True)
    locks = fit_thresholds(z, y, d, c.study[rows])
    filename = f"{model}-{STUDIES[outer]}-{LABELS[tissue]}"
    write(dest / (filename+".lock.json"), locks)
    q, z, d = packet(c, model, outer, tissue, -1)
    return {budget: evaluate(z, d, c.label[q], classes, policy, LABELS.index("Endodermis"))
            for budget, policy in locks.items()}


def summarize(grid, budget):
    def matrix(b, target, metric):
        return np.array([[row[b][target][metric] for row in study] for study in grid], dtype=float)
    improvement = 100*(matrix(0,"matched","unknown_accept")-matrix(budget,"matched","unknown_accept"))
    delta_risk = 100*(matrix(budget,"matched","risk")-matrix(0,"matched","risk"))
    gap = 100*(matrix(budget,"matched","gap")-matrix(0,"matched","gap"))
    deployment = 100*abs(matrix(budget,"deployed","coverage")-.9)
    focus = LABELS.index("Endodermis")
    if not np.isnan(gap[:,focus]).all():
        raise ValueError("Endodermis must be unknown in the corresponding rotation")
    gap = np.delete(gap, focus, axis=1)
    if not all(np.isfinite(x).all() for x in (improvement,delta_risk,gap,deployment)):
        raise ValueError("Incomplete metrics")
    by_study = improvement.mean(axis=1)
    reducing = int((by_study > 0).sum())
    separated = [LABELS.index(s) for s in ("Endodermis","Cortex","Epidermis","Stele")]
    neighbors = [LABELS.index(s) for s in ("Columella","LRC")]
    mean = float(by_study.mean())
    risk = float(delta_risk.mean(axis=1).mean())
    endo = float(gap.mean(axis=0).mean())
    dev = float(deployment.mean(axis=1).mean())
    return dict(unknown_reduction_pp=mean, per_study_pp=by_study.tolist(),
                separate_four_pp=improvement[:,separated].mean(axis=1).tolist(),
                neighboring_pair_pp=improvement[:,neighbors].mean(axis=1).tolist(),
                improving_studies=reducing, risk_change_pp=risk, endo_abs_gap_change_pp=endo,
                deployment_error_pp=dev, meets_all=bool(mean >= 10 and reducing >= 3
                                                        and risk <= 1 and endo <= 2 and dev <= 5))


def main():
    if snapshot(check=True) != "complete":
        raise SystemExit("Incomplete training queue. No evaluation performed.")
    check_run()
    dest = ROOT / "artifacts/evaluation"
    dest.mkdir(parents=True,exist_ok=True)
    c = Cohort()
    summary = {}
    for model in MODELS:
        grid = [[compare(c, model, o, t, dest) for t in range(6)] for o in range(4)]
        write(dest / (model+".json"), grid)
        summary[model] = {b:summarize(grid,b) for b in (5,8)}
    write(dest / "primary.json", dict(studies=STUDIES, tissues=LABELS, models=summary,
          go=any(r["meets_all"] for r in summary["mlp"].values()),
          run_identity=sha(ART / "identity.json"), evaluator=sha(Path(__file__)),
          scoring=sha(ROOT / "src/rootcellai/uncertainty/selection.py")))


if __name__ == "__main__":
    main()
