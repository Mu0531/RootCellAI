"""Read-only replay from exported source labels, original assignments and raw scores."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.records import key, now, save
from src.runtime import ROOT, digest, require
from src.tasks import serial
from src.verify_results import verify_classification

RUN = ROOT / "artifacts/baselines/cpu"
PACK = RUN / "assembled"
OUT = ROOT / "results/baselines/classification"
COHORT_DIR = ROOT / "results/cohort_audit/v12"
DATA = ROOT / "data/interim/v12"
SPLITS = ROOT / "artifacts/splits"
LABELS = "Columella Cortex Endodermis Epidermis LRC Stele".split()
STUDIES = ["SRP171040", "SRP173393", "SRP182008", "SRP235541"]
MODELS = ["centroid", "logreg", "lgbm"]
MEASURES = ("macro_f1", "balanced_accuracy", "mcc", "endodermis_ap")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(p):
    with p.open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def require_numbers(actual, expected, name):
    if expected is None:
        require(actual == "NA", name)
    else:
        require(np.isfinite(float(actual)) and
                np.isclose(float(actual), expected, atol=1e-6, rtol=1e-5), name)


def close_array(actual, expected):
    require(actual.shape == expected.shape and np.isfinite(actual).all() and
            np.allclose(actual, expected, atol=1e-6, rtol=1e-5), "Array mismatch")


def indexed(name, *attrs):
    data = {}
    for row in rows(OUT / name):
        k = tuple(row[a] for a in attrs)
        require(k not in data, f"Duplicate in {name}")
        data[k] = row
    return data


def load_truth():
    # Rejoin the retained Cell names to the source export and the ontology map.
    chosen = {(r["study"], r["Cell"]): r["stable_id"] for r in rows(DATA / "dispositions.csv")
              if r["population"] == "closed"}
    libs = {r["ident"]: r for r in rows(ROOT / "configs/scplantdb_libraries.csv")}
    mapping = {(r["study"], r["source_label"]): r["canonical_label"]
               for r in rows(ROOT / "configs/cell_ontology_map.csv")}
    reference = {}
    for s in STUDIES:
        offset = 0
        for row in rows(DATA / f"{s}.csv"):
            n = int(row["agi_n"])
            uid = chosen.pop((s, row["Cell"]), None)
            if uid is not None:
                ident, bc = row["Cell"].split("@@_")
                lib = libs[ident]
                require(s == lib["study"] and uid not in reference and
                        uid == "|".join((s, lib["SRX"], lib["physical_library"], bc)),
                        "Source identity mismatch")
                y = LABELS.index(mapping[s, row["source_label"]])
                reference[uid] = (s, y, offset, n, int(row["agi_umi"]))
            offset += n
        require((DATA / f"{s}.bin").stat().st_size == 8 * offset, "CSR length")
    require(not chosen and len(reference) == 52384, "Reference not exhausted")
    with np.load(PACK / "truth.npz", allow_pickle=False) as truth:
        require(truth["classes"].tolist() == LABELS and truth["ids"].tolist() == sorted(reference),
                "Truth class or ID order")
        require([(reference[k][0], reference[k][1]) for k in sorted(reference)] ==
                list(zip(truth["studies"].tolist(), truth["labels"].tolist(), strict=True)),
                "Exported truth mismatch")
    return reference


def assignments(ref):
    # Use only the immutable CSVs, never the runner's fold selection helper.
    groups = defaultdict(set)
    for r in rows(SPLITS / "outer.csv"):
        uid, study = r["stable_id"], r["study"]
        require(study == ref[uid][0] == r["lodo_holdout"], "Study mismatch")
        groups["random", "all", r["random_fold"]].add(uid)
        groups["LODO", study, study].add(uid)
    for r in rows(SPLITS / "inner.csv"):
        uid, h = r["stable_id"], r["outer"]
        require(ref[uid][0] == r["B"] != h and r["A"] != h, "Inner study mismatch")
        for d in ("A", "B"):
            groups[d, h, r[d]].add(uid)
    require(len(groups) == 33, "Fold count")
    return groups


def check_packet(path, ids, ref, fit):
    with np.load(path, allow_pickle=False) as f:
        fields = {"ids", "studies", "starts", "lengths", "totals"}
        require(set(f.files) == (fields | {"y"} if fit else fields), "Packet columns")
        require(f["ids"].tolist() == ids, "Packet ID order")
        expected = [ref[k] for k in ids]
        for i, k in enumerate(("studies", "y", "starts", "lengths", "totals")):
            if fit or k != "y":
                require(f[k].tolist() == [row[i] for row in expected], f"Packet {k}")


def verify_jobs(index, ref, groups):
    work = {}
    for a in index["jobs"]:
        k = a["design"], a["outer"], a["fold"], a["model"]
        require(k not in work, "Duplicate fit")
        work[k] = a
    require(len(work) == len({r["id"] for r in work.values()}) == 75, "Fit count")
    resources = indexed("fits.csv", "design", "outer", "fold", "model")
    expected_cfg = read(ROOT / "results/baselines/benchmark.json")["measurements"]
    baseline = read(ROOT / "results/baselines/environment.json")
    covered = defaultdict(list)
    previous_end = ""
    for r in rows(COHORT_DIR / "folds.csv"):
        d, h, j = r["design"], r["outer"], r["fold"]
        query = groups[d, h, j]
        pool = set(ref) if d in ("random", "LODO") else set(ref) - groups["LODO", h, h]
        require(query <= pool, "Incorrect holdout")
        tr, va = sorted(pool - query), sorted(query)
        packet = RUN / "inputs" / f"{d}-{h}-{j}"
        check_packet(packet / "train.npz", tr, ref, True)
        check_packet(packet / "query.npz", va, ref, False)
        for part, cells in (("train", tr), ("validation", va)):
            counts = np.bincount([ref[k][1] for k in cells], minlength=6)
            require(len(cells) == int(r[part + "_n"]) and
                    counts.tolist() == [int(r[part + "_" + c]) for c in LABELS], "Class count")
        expected_inputs = dict(index["inputs"], packet=digest(packet / "train.npz"),
                               query=digest(packet / "query.npz"))
        transform = None
        for m in (MODELS if d in ("random", "LODO") else MODELS[1:]):
            job = work.pop((d, h, j, m))
            path = RUN / "tasks" / job["id"]
            require(digest(path / "complete.json") == job["marker_sha256"], "Stale completion")
            marker = read(path / "complete.json")
            task = marker["task"]
            require(key(task) == marker["id"] == job["id"] and marker["status"] == "complete"
                    and (task["split_type"], task["outer_fold"], task["inner_fold"], task["model"])
                    == (d, h, j, m) and task["inputs"] == expected_inputs
                    and task["code_revision"] == index["revision"] and
                    task["protocol_version"] == "v1.2.1" and task["seed"] == 20261222
                    and task["calibration"] == task["ablation"] == "none", "Task fields")
            require(marker["outputs"] == {k: digest(path / k) for k in ("metadata.json", "fit.npz")},
                    "Corrupted task output")
            met = read(path / "metadata.json")
            require(met["task"] == task and met["environment"] == baseline and
                    met["status"] == "complete" and met["inference_input"] == "blind query" and
                    met["config"] == dict(expected_cfg[m]["config"], query_rows=len(va)) and
                    key(met["config"]) == task["config_hash"] and
                    met["output_sha256"] == marker["outputs"]["fit.npz"], "Changed config")
            if job["action"] == "ran":
                require(met["start"] >= previous_end, "Overlapping workers")
                previous_end = met["finished"]
            f = resources.pop((d, h, j, m))
            require(f["task_id"] == job["id"] and int(f["train_n"]) == len(tr) and
                    int(f["query_n"]) == len(va) and f["output_sha256"] == met["output_sha256"]
                    and int(f["peak_ram_bytes"]) == met["peak_working_set"] > 0 and
                    int(f["min_free_ram_bytes"]) == met["min_available_ram"] and
                    int(f["attempt"]) == met["attempt"] and float(f["wall_s"]) == met["wall_s"]
                    and all(float(f[k + "_s"]) == v for k, v in met["seconds"].items()),
                    "Resource table")
            with np.load(path / "fit.npz", allow_pickle=False) as z:
                require(z["classes"].tolist() == LABELS and z["ids"].tolist() == va and
                        all(z[k].tolist() == tr for k in ("fit_ids", "hvg_ids", "scaler_ids"))
                        and not {"truth", "labels", "y"}.intersection(z.files), "Fit ID scope")
                require(z["scores"].shape == (len(va), 6) and np.isfinite(z["scores"]).all(),
                        "Invalid score matrix")
                actual = [z[k] for k in ("hvg", "mean", "scale")]
                if transform is None:
                    transform = actual
                else:
                    require(np.array_equal(transform[0], actual[0]), "Different HVGs")
                    for i in (1, 2):
                        close_array(actual[i], transform[i])
            covered[m, d, h if d in ("A", "B") else "all"].append((path, va, j))
    require(not work and not resources and len(covered) == 22, "Incomplete support")
    return covered


def check_curves(curve, labels, endo_probability):
    positive = labels == 2
    ix = np.argsort(-endo_probability, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(endo_probability[ix]) != 0, True])
    hits = positive[ix].cumsum()[ends]
    p, recall = hits / (1 + ends), hits / positive.sum()
    close_array(curve[0], np.r_[recall[::-1], 0.])
    close_array(curve[1], np.r_[p[::-1], 1.])


def verify_scores(covered, ref, reports):
    count = 0
    seen_curves = set()
    with np.load(PACK / "pr.npz", allow_pickle=False) as curves:
        for (m, design, h), parts in covered.items():
            expected = sorted(k for k, v in ref.items() if v[0] != h)
            pos = {uid: i for i, uid in enumerate(expected)}
            seen = np.zeros(len(pos), dtype=bool)
            with np.load(PACK / f"{m}-{design}-{h}.npz", allow_pickle=False) as z:
                ids, slots, raw = z["ids"], z["fold"], z["raw"]
                require(ids.tolist() == expected and z["classes"].tolist() == LABELS and
                        raw.shape == (len(ids), 6) and slots.shape == ids.shape and
                        np.isfinite(raw).all(), "OOF dimensions")
                for folder, keys, j in parts:
                    idx = np.asarray([pos[k] for k in keys])
                    require(not seen[idx].any() and (slots[idx] == j).all(), "OOF overlap or fold")
                    with np.load(folder / "fit.npz", allow_pickle=False) as part:
                        require(np.array_equal(raw[idx], part["scores"]), "Raw score changed")
                    seen[idx] = True
                require(seen.all(), "Missing OOF score")
                count += len(ids)
                if m != "centroid":
                    exp = np.exp(raw.astype(np.float64) - raw.max(axis=1, keepdims=True))
                    p = z["probability"]
                    close_array(p, exp / exp.sum(axis=1, keepdims=True))
                    close_array(p.sum(axis=1), np.ones(len(ids)))
                    require(p.min() >= 0 and p.max() <= 1, "Probability bounds")
                else:
                    require("probability" not in z.files, "Centroid probability prohibited")
                if h != "all":
                    continue
                study = np.array([ref[k][0] for k in expected])
                labels = np.array([ref[k][1] for k in expected])
                for s in (*STUDIES, "pooled"):
                    mask = study == s if s != "pooled" else np.ones(len(ids), bool)
                    report = reports[m][design][s]
                    verify_classification(report, ids[mask], labels[mask], np.array(expected)[mask],
                                          raw[mask], z["classes"], m)
                    if m != "centroid" and s != "pooled":
                        name = f"{s}_{m}_{design}"
                        check_curves(curves[name], labels[mask], p[mask, 2])
                        seen_curves.add(name)
        require(seen_curves == set(curves.files) and len(seen_curves) == 16, "PR coverage")
    require(count == 52384 * (6 + 2 * 2 * 3), "Prediction total")
    return count


def verify_exports(reports):
    scores = indexed("study.csv", "model", "study", "design")
    by_class = indexed("class.csv", "model", "study", "design", "label")
    matrix = indexed("confusion.csv", "model", "study", "design", "true_class")
    deltas = indexed("paired.csv", "model", "study")
    summary = indexed("summary.csv", "model", "metric", "design")
    ranks = indexed("ranking.csv", "study")
    for m in MODELS:
        for s in (*STUDIES, "pooled"):
            pair = deltas.pop((m, s))
            random, held = reports[m]["random"][s], reports[m]["LODO"][s]
            for d, rep in (("random", random), ("LODO", held)):
                row = scores.pop((m, s, d))
                for table in (row, pair):
                    require(int(table["n"]) == rep["n"] and
                            int(table["endodermis_n"]) == rep["support"][2], "Population")
                    require_numbers(table["endodermis_fraction"], rep["endodermis_fraction"], s)
                for metric in MEASURES:
                    require_numbers(row[metric], rep[metric], metric)
                    diff = random[metric] - held[metric] if random[metric] is not None else None
                    require_numbers(pair[metric], diff, "Paired " + metric)
                c = np.array(rep["confusion"])
                for i, name in enumerate(LABELS):
                    a, b = by_class.pop((m, s, d, name)), matrix.pop((m, s, d, name))
                    n, k = c[i].sum(), c[:, i].sum()
                    require(int(a["support"]) == int(b["support"]) == n and
                            int(a["predicted"]) == k and int(a["correct"]) == c[i, i],
                            "Per-class totals")
                    require_numbers(a["precision"], c[i, i] / k if k else None, "Precision")
                    require_numbers(a["recall"], c[i, i] / n if n else None, "Recall")
                    require_numbers(a["f1"], rep["f1"][i], "Per-class F1")
                    require_numbers(pair["f1_" + name],
                                    random["f1"][i] - held["f1"][i] if n else None, "Paired F1")
                    for j, col in enumerate(LABELS):
                        require(int(b[col]) == c[i, j], "Confusion cell")
                        require_numbers(b["fraction_" + col], c[i, j] / n if n else None,
                                        "Normalized confusion")
        for metric in MEASURES:
            if m == "centroid" and metric == "endodermis_ap":
                continue
            x = [reports[m]["random"][s][metric] for s in STUDIES]
            y = [reports[m]["LODO"][s][metric] for s in STUDIES]
            for d, vals in (("random", x), ("LODO", y),
                            ("random_minus_LODO", [a-b for a, b in zip(x, y, strict=True)])):
                row = summary.pop((m, metric, d))
                for k, v in dict(mean=mean(vals), sample_sd=stdev(vals), minimum=min(vals),
                                 maximum=max(vals), span=max(vals)-min(vals)).items():
                    require_numbers(row[k], v, metric + " " + k)
                require(row["max_study"] == STUDIES[vals.index(max(vals))] and
                        row["min_study"] == STUDIES[vals.index(min(vals))], "Study extrema")
    for s in (*STUDIES, "equal_mean"):
        ranking = ranks.pop((s,))
        for d in ("random", "LODO"):
            vals = {m: mean(reports[m][d][t]["macro_f1"] for t in STUDIES) if s == "equal_mean"
                    else reports[m][d][s]["macro_f1"] for m in MODELS}
            order = sorted(MODELS, key=lambda m: -vals[m])
            ranked = order[0]
            for prev, model in zip(order, order[1:]):
                ranked += (" = " if vals[prev] == vals[model] else " > ") + model
            require(ranking[d] == ranked, "Macro-F1 order")
        require(ranking["same_order"] == str(ranking["random"] == ranking["LODO"]), "Rank stability")
    require(not any((scores, by_class, matrix, deltas, summary, ranks)), "Unexpected table rows")


def main():
    index = read(RUN / "index.json")
    manifest = read(PACK / "manifest.json")
    require(index["status"] == "complete" and manifest["inputs"] == digest(RUN / "index.json")
            and manifest["evaluation_script"] == digest(ROOT / "scripts/evaluate_baselines.py"),
            "Unsealed evaluation")
    source = index["inputs"]
    require(source["preflight"] == digest(COHORT_DIR / "preflight.json") ==
            "3cc0f062dfee31887e294c6056ce09e341090f3cb635a0be3772bc6917088bd3"
            and source["data_version"] == digest(COHORT_DIR / "inputs.csv") and
            source["driver"] == digest(ROOT / "run_baselines.py"), "Data or driver changed")
    for path, sha in read(COHORT_DIR / "preflight.json")["sha256"].items():
        require(digest(ROOT / path) == sha, "Frozen preflight checksum")
    for line in (COHORT_DIR / "split_SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        require(source["splits"][name] == digest(SPLITS / name) == sha, "Frozen split changed")
    for item in rows(COHORT_DIR / "inputs.csv"):
        p = ROOT / item["path"]
        require(p.stat().st_size == int(item["bytes"]) and digest(p) == item["sha256"],
                "Changed frozen data")
    for table, folder, n in (("arrays", PACK, 24), ("outputs", OUT, 8)):
        require(len(manifest[table]) == n and all(digest(folder / k) == v
                for k, v in manifest[table].items()), f"Changed {table}")
    ref = load_truth()
    groups = assignments(ref)
    covered = verify_jobs(index, ref, groups)
    reports = read(OUT / "metrics.json")
    n = verify_scores(covered, ref, reports)
    verify_exports(reports)
    stats = dict(fits=75, partitions=33, cohort=len(ref), raw_score_rows=n,
                 outer_rows=6 * len(ref), inner_rows=n - 6 * len(ref),
                 outer_groups=6, inner_groups=16, per_study_rows=24, pooled_rows=6,
                 per_class_rows=180, confusion_matrices=30, pr_curves=16,
                 atol=1e-6, rtol=1e-5, source=digest(ROOT / "src/verify_results.py"),
                 audit_driver=digest(Path(__file__)), manifest=digest(PACK / "manifest.json"),
                 result_hashes=manifest["outputs"])
    save(OUT / "verification.json", stats)
    print(now(), "Verified frozen source and split membership, 75 fit markers,",
          n, "raw predictions, 30 metric sets and confusion matrices, 16 PR curves,",
          "paired changes, class metrics, means, SDs, ranks and resources.")


if __name__ == "__main__":
    with serial():
        main()
