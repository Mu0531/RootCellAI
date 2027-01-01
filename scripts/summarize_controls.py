"""Read-only checks of all fits and paired summaries for outer six-class predictions."""
import csv
import hashlib
from pathlib import Path
from statistics import fmean

import numpy as np

import run_controls as queue
from rootcellai import controls as cc
from rootcellai.cohort import STUDIES, LABELS

DEST = queue.main.ROOT / "artifacts/evaluation/controls"


def scores(y, logits):
    n = len(LABELS)
    if logits.shape != (len(y), n) or not np.isfinite(logits).all():
        raise ValueError("Invalid scores")
    pred = logits.argmax(axis=1)
    cm = np.bincount(n*y+pred, minlength=n*n).reshape(n,n)
    denom = cm.sum(0)+cm.sum(1)
    if not np.all(denom > 0):
        raise ValueError("Missing class")
    f1 = 2*np.diag(cm)/denom
    return dict(macro_f1=float(f1.mean()), **dict(zip(LABELS, f1.tolist())))


def save(name, rows):
    path = DEST / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    queue.validate_plan()
    tasks = list(cc.jobs())
    if (queue.read(queue.STATE)["status"] != "complete" or len(set(tasks)) != 756 or
            queue.identity() != queue.read(queue.OUT/"identity.json") or queue.receipts(tasks)):
        raise RuntimeError("Unverified queue")
    c = cc.Cohort()
    design, features, ids, data = {}, {}, {}, {}
    for i, task in enumerate(tasks):
        split, panel, model = task
        stem = "-".join(task)
        receipt = queue.read(queue.OUT/(stem+".json"))
        if split not in design:
            design[split] = cc.partition(c, split)
        train, query = design[split]
        excluded = cc.deletion_indices(split, panel)
        with np.load(queue.OUT/(stem+".npz"), allow_pickle=False) as z:
            for k, expected in (("train",train),("query",query),("excluded",excluded)):
                if not np.array_equal(z[k],expected):
                    raise ValueError((stem,k))
            genes = z["genes"]
            if (len(genes) != 2000 or len(set(genes)) != 2000 or genes.min() < 0
                    or genes.max() >= cc.GENES or np.intersect1d(genes,excluded).size):
                raise ValueError(stem)
            h = hashlib.sha256()
            for field in ("genes","mean","scale"):
                h.update(z[field].tobytes())
            key = split, panel
            if features.setdefault(key,h.hexdigest()) != h.hexdigest():
                raise ValueError("Preprocessing mismatch: "+stem)
            if i >= 30:
                sig = receipt["input_sha256"]
                if ids.setdefault(key,sig) != sig:
                    raise ValueError("Different model inputs: "+stem)
            logits = z["logits"]
            if logits.shape != (len(query),6) or not np.isfinite(logits).all():
                raise ValueError(stem)
            if split in cc.OUTER:
                data[task] = scores(c.label[query],logits)
    if (len(data),len(features),len(ids)) != (408,252,242):
        raise ValueError("Unexpected number of paired groups")
    by_study, combined = [], []
    for model in cc.MODELS:
        for panel in ("B","C","D"):
            for metric in ("macro_f1",*LABELS):
                rows = []
                for i, split in enumerate(cc.OUTER):
                    baseline = data[split,"full",model][metric]
                    actual = data[split,panel,model][metric]
                    random = [data[split,f"{panel}{j:02d}",model][metric] for j in range(10)]
                    rows.append(dict(model=model,panel=panel,metric=metric,study=STUDIES[i],
                                     baseline=baseline,deleted=actual,random_mean=fmean(random),
                                     delta_pp=100*(actual-baseline),
                                     random_delta_pp=100*(fmean(random)-baseline),
                                     net_pp=100*(actual-fmean(random)),
                                     random_min=min(random),random_max=max(random)))
                by_study.extend(rows)
                summary = dict(model=model,panel=panel,metric=metric)
                for key in ("baseline","deleted","random_mean","delta_pp","random_delta_pp","net_pp"):
                    summary[key] = fmean(r[key] for r in rows)
                summary["improved_vs_full"] = sum(r["delta_pp"]>0 for r in rows)
                summary["improved_vs_random"] = sum(r["net_pp"]>0 for r in rows)
                combined.append(summary)
                if metric == "macro_f1":
                    print(model,panel,*(f"{summary[k]:.5f}" for k in ("baseline","deleted","delta_pp",
                          "random_delta_pp","net_pp")),summary["improved_vs_full"],summary["improved_vs_random"])
    DEST.mkdir(exist_ok=True,parents=True)
    save("by_study.csv",by_study)
    save("summary.csv",combined)
    save("outer_scores.csv",[dict(study=STUDIES[cc.OUTER.index(split)],panel=panel,model=model,**row)
                             for (split,panel,model),row in data.items()])
    queue.store(DEST/"audit.json",dict(fits=len(tasks),groups=len(features),input_hash_groups=len(ids),
                outer_fits=len(data),split_count=len(design),time=queue.main.now(),
                source=queue.main.sha(Path(__file__)),identity=queue.main.sha(queue.OUT/"identity.json"),
                outputs={p.name:queue.main.sha(p) for p in DEST.glob("*.csv")}))


if __name__ == "__main__":
    main()
