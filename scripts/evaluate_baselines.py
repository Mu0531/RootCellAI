"""Assemble CPU out-of-fold scores and score only the two outer designs."""
from collections import defaultdict
import csv
import io
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.evaluate import classify, probabilities
from src.baselines_inputs import AUDIT, DATA, OUT, SPLITS, rows, verify_inputs
from src.records import CLASSES, completed, key, now, read_json, save
from src.runtime import ROOT, digest, require
from src.tasks import resources, serial

RUN = OUT / "cpu"
LOCAL = RUN / "assembled"
REPORT = ROOT / "results/baselines/classification"
STUDIES = tuple(r["study"] for r in rows(AUDIT / "classes.csv"))
MODELS = ("centroid", "logreg", "lgbm")
METRICS = ("macro_f1", "balanced_accuracy", "mcc", "endodermis_ap")


def save_csv(name, data):
    path = REPORT / name
    tmp = path.with_suffix(".csv.part")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: v if v is not None else "NA" for k, v in row.items()})
    encoded = stream.getvalue().encode()
    tmp.write_bytes(encoded)
    require(tmp.read_bytes() == encoded and len(list(rows(tmp))) == len(data), f"Failed write: {name}")
    os.replace(tmp, path)


def reference():
    by_id = {}
    for r in rows(DATA / "dispositions.csv"):
        if r["population"] != "closed":
            continue
        uid = r["stable_id"]
        require(uid not in by_id, "Duplicate reference")
        by_id[uid] = (r["study"], CLASSES.index(r["canonical_label"]))
    order = sorted(by_id)
    ids = np.asarray(order)
    studies = np.asarray([by_id[uid][0] for uid in order])
    labels = np.asarray([by_id[uid][1] for uid in order], dtype=np.int64)
    frozen = {r["stable_id"]: r["study"] for r in rows(SPLITS / "outer.csv")}
    require(len(ids) == 52384 and frozen == {uid: v[0] for uid, v in by_id.items()},
            "Reference outside frozen cohort")
    save(LOCAL / "truth.npz", dict(ids=ids, studies=studies, labels=labels, classes=np.array(CLASSES)))
    return ids, studies, labels


def join_group(jobs, expected, model, index, resources_table):
    """Match by ID, reject double writes, and preserve each original score exactly."""
    pos = {uid: i for i, uid in enumerate(expected)}
    assigned = np.zeros(len(expected), dtype=bool)
    raw = None
    slots = np.empty(len(expected), dtype="<U9")
    for job in jobs:
        d, h, j = job["design"], job["outer"], job["fold"]
        folder = RUN / "tasks" / job["id"]
        inputs = RUN / "inputs" / f"{d}-{h}-{j}"
        marker = folder / "complete.json"
        require(digest(marker) == job["marker_sha256"], "Completion marker mismatch")
        task = read_json(marker)["task"]
        require(key(task) == job["id"] and task["code_revision"] == index["revision"] and
                (task["model"], task["split_type"], task["outer_fold"], task["inner_fold"]) ==
                (model, d, h, j), "Task identity mismatch")
        require(task["inputs"] == dict(index["inputs"], packet=digest(inputs / "train.npz"),
                                        query=digest(inputs / "query.npz")), "Stale inputs")
        with np.load(inputs / "train.npz", allow_pickle=False) as tr, np.load(
                inputs / "query.npz", allow_pickle=False) as query:
            require("y" not in query.files and completed(folder, task, tr["ids"], query["ids"]),
                    "Task integrity check")
        meta = read_json(folder / "metadata.json")
        require(meta["inference_input"] == "blind query", "Training slice in production")
        resources_table.append(dict(model=model, design=d, outer=h, fold=j, task_id=job["id"],
                                    train_n=meta["train_n"], query_n=meta["inference_n"],
                                    **{k + "_s": v for k, v in meta["seconds"].items()},
                                    wall_s=meta["wall_s"], peak_ram_bytes=meta["peak_working_set"],
                                    min_free_ram_bytes=meta["min_available_ram"],
                                    attempt=meta["attempt"], output_sha256=meta["output_sha256"]))
        with np.load(folder / "fit.npz", allow_pickle=False) as f:
            ids, scores = f["ids"], f["scores"]
        where = np.array([pos[k] for k in ids])
        require(len(np.unique(where)) == len(ids) and not assigned[where].any(), "Repeated query")
        if raw is None:
            raw = np.empty((len(expected), 6), dtype=scores.dtype)
        require(raw.dtype == scores.dtype, "Score precision changed between folds")
        raw[where], slots[where], assigned[where] = scores, j, True
    require(assigned.all() and np.isfinite(raw).all(), "Missing OOF predictions")
    data = dict(ids=expected, raw=raw, fold=slots, classes=np.array(CLASSES))
    if model != "centroid":
        data["probability"] = probabilities(raw)
    return data


def subtract(a, b):
    return None if a is None or b is None else a - b


def summarize(scores):
    main, by_class, counts, deltas, summary, ranks = [], [], [], [], [], []
    for model in MODELS:
        for study in (*STUDIES, "pooled"):
            r, l = (scores[model][design][study] for design in ("random", "LODO"))
            require(r["support"] == l["support"] and r["n"] == l["n"], "Pair denominators")
            common = dict(model=model, study=study, n=r["n"], endodermis_n=r["support"][2],
                          endodermis_fraction=r["endodermis_fraction"])
            deltas.append(dict(**common, **{m: subtract(r[m], l[m]) for m in METRICS},
                               **{f"f1_{c}": subtract(r["f1"][i], l["f1"][i])
                                  for i, c in enumerate(CLASSES)}))
            for design, rep in (("random", r), ("LODO", l)):
                main.append(dict(**common, design=design, **{m: rep[m] for m in METRICS}))
                for i, name in enumerate(CLASSES):
                    row = rep["confusion"][i]
                    support = rep["support"][i]
                    predictions = sum(v[i] for v in rep["confusion"])
                    by_class.append(dict(model=model, study=study, design=design, label=name,
                                         support=support, predicted=predictions, correct=row[i],
                                         precision=row[i] / predictions if predictions else None,
                                         recall=rep["normalized"][i][i], f1=rep["f1"][i]))
                    counts.append(dict(model=model, study=study, design=design, true_class=name,
                                       support=support, **dict(zip(CLASSES, row, strict=True)),
                                       **{"fraction_" + k: v for k, v in
                                          zip(CLASSES, rep["normalized"][i], strict=True)}))
        for metric in METRICS:
            if metric == "endodermis_ap" and model == "centroid":
                continue
            by_design = {d: np.array([scores[model][d][s][metric] for s in STUDIES], dtype=float)
                         for d in ("random", "LODO")}
            by_design["random_minus_LODO"] = by_design["random"] - by_design["LODO"]
            for d, v in by_design.items():
                require(np.isfinite(v).all(), "Missing required study metric")
                summary.append(dict(model=model, metric=metric, design=d, mean=v.mean(),
                                    sample_sd=v.std(ddof=1), minimum=v.min(), maximum=v.max(),
                                    span=np.ptp(v), min_study=STUDIES[v.argmin()],
                                    max_study=STUDIES[v.argmax()]))
    for s in (*STUDIES, "equal_mean"):
        orders = {}
        for d in ("random", "LODO"):
            values = {m: np.mean([scores[m][d][t]["macro_f1"] for t in STUDIES])
                      if s == "equal_mean" else scores[m][d][s]["macro_f1"] for m in MODELS}
            orders[d] = " > ".join(" = ".join(m for m in MODELS if values[m] == v)
                                   for v in sorted(set(values.values()), reverse=True))
        ranks.append(dict(study=s, **orders, same_order=orders["random"] == orders["LODO"]))
    return {"study.csv": main, "class.csv": by_class, "confusion.csv": counts,
            "paired.csv": deltas, "summary.csv": summary, "ranking.csv": ranks}


def main():
    start = now()
    t0 = time.perf_counter()
    resources(False)
    index = read_json(RUN / "index.json")
    require(index["status"] == "complete" and len(index["jobs"]) == 75, "Incomplete fit index")
    require(index["inputs"] == dict(verify_inputs(), driver=digest(ROOT / "run_baselines.py")),
            "Frozen data or launcher changed")
    REPORT.mkdir(parents=True, exist_ok=True)
    ids, studies, y = reference()
    groups = defaultdict(list)
    for job in index["jobs"]:
        design = job["design"]
        outer = job["outer"] if design in ("A", "B") else "all"
        groups[job["model"], design, outer].append(job)
    expected = {(m, d, "all") for m in MODELS for d in ("random", "LODO")}
    expected.update((m, d, h) for m in MODELS[1:] for d in ("A", "B") for h in STUDIES)
    require(set(groups) == expected, "Unexpected OOF groups")
    scores = {model: {} for model in MODELS}
    curves, tasks, files = {}, [], {"truth.npz": digest(LOCAL / "truth.npz")}
    for (model, design, outer), jobs in sorted(groups.items()):
        is_outer = outer == "all"
        expected_ids = ids if is_outer else ids[studies != outer]
        data = join_group(jobs, expected_ids, model, index, tasks)
        name = f"{model}-{design}-{outer}.npz"
        files[name] = save(LOCAL / name, data)
        if not is_outer:
            continue
        scores[model][design] = {}
        for study in (*STUDIES, "pooled"):
            mask = studies == study if study != "pooled" else np.ones(len(ids), dtype=bool)
            scores[model][design][study] = classify(data["ids"][mask], data["raw"][mask],
                                                     ids[mask], y[mask], model)
            if model != "centroid" and study != "pooled":
                p, r, _ = precision_recall_curve(y[mask] == 2, data["probability"][mask, 2])
                curves[f"{study}_{model}_{design}"] = np.stack([r, p])
    files["pr.npz"] = save(LOCAL / "pr.npz", curves)
    tables = summarize(scores)
    tables["fits.csv"] = tasks
    for name, data in tables.items():
        save_csv(name, data)
    save(REPORT / "metrics.json", scores)
    save(LOCAL / "manifest.json", dict(start=start, end=now(), elapsed_s=time.perf_counter() - t0,
         command=sys.orig_argv, inputs=digest(RUN / "index.json"), arrays=files,
         evaluation_script=digest(Path(__file__)),
         outputs={name: digest(REPORT / name) for name in (*tables, "metrics.json")}))
    print("Assembled 6 outer and 16 inner groups from 75 fits. Wrote 16 PR curves and",
          len(tables["study.csv"]), "classification rows including six pooled rows.")


if __name__ == "__main__":
    with serial():
        main()
