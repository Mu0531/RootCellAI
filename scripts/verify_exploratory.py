"""Offline checks for the post-unblinding aggregate release. No model or cell inputs."""
from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "exploratory_v1"
CODE = ROOT / "scripts" / "exploratory_v1"
FORMAL = ROOT / "results" / "k9"
MLP, MSP, TREE, RAW = "mlp11:msp_b", "lightgbm:msp_b", "lightgbm:max_logit", "mlp11:max_logit"
CAP = "lightgbm_cap2000:max_logit"
ENDPOINTS = ("rejection_improvement_pp", "risk_delta_pp", "gap_delta_pp", "locked_mad_pp",
             "forward_model_pp", "forward_score_pp", "reverse_score_pp", "reverse_model_pp")
SCORES = ("coverage", "unknown_reject", "risk", "endo", "gap", "abs_miss", "auroc")


def require(condition, label):
    if not condition:
        raise ValueError(f"Exploratory audit failed at {label}")


def close(actual, expected, key):
    require(abs(float(actual) - float(expected)) < 1e-10, (key, actual, expected))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    require(len(rows) == len(result), ("duplicate", keys))
    return result


def load():
    manifest = (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    names = set()
    for line in manifest:
        expected, name = line.split("  ")
        require(name == Path(name).name and name not in names, name)
        require(digest(DATA / name) == expected, name)
        names.add(name)
    require(names == {p.name for p in DATA.iterdir() if p.suffix in (".csv", ".json")}, "manifest")
    for folder, n in ((DATA, 23), (CODE, 24)):
        mapping = csv_rows(folder / "source_map.csv")
        require(len(indexed(mapping, "file")) == n, folder)
        for row in mapping:
            require(digest(folder / row["file"]) == row["public_sha256"], row["file"])
    items = {}
    for name in sorted(names - {"source_map.csv"}):
        path = DATA / name
        if path.suffix == ".csv":
            values = csv_rows(path)
            require(all(r["analysis"] == "post_unblinding_exploratory" for r in values), name)
            items[path.stem] = values
        else:
            items[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return items


def judge_exact():
    kernel = runpy.run_path(str(ROOT / "preregistration" / "decision.py"))
    rows = csv_rows(FORMAL / "primary_exact.csv")
    for row in rows:
        for k, v in row.items():
            if k not in ("study", "held", "method"):
                row[k] = int(v) if k.endswith("_n") else (Fraction(v) if v else None)
    verdict = kernel["judge"](rows)
    require(verdict == json.loads((FORMAL / "decision.json").read_bytes()), "frozen decision")
    require(verdict["criteria"] == [True, True, False, True] and not verdict["confirmed"], "verdict")
    return kernel, verdict


def check_open(data, kernel):
    op = indexed(data["open_summary"], "method", "mode")
    studies = indexed(data["open_by_study"], "method", "mode", "study")
    rotations = indexed(data["open_rotations"], "method", "mode", "study", "held")
    require((len(op), len(studies), len(rotations)) == (19, 95, 532), "open panel")
    new = kernel["NEW"]
    target = float(kernel["TARGET"])
    for (m, mode), summary in op.items():
        per_study, all_rows = [], []
        for s, tissues in kernel["rotations"](new).items():
            subset = [rotations[m, mode, s, t] for t in tissues]
            for r in subset:
                key = (m, mode, s, r["held"])
                require(tuple(int(r[k]) for k in ("known_n", "unknown_n", "endo_n"))
                        == kernel["denominators"](s, r["held"]), key)
                if mode == "matched":
                    close(r["coverage"], target, key)
                close(r["abs_miss"], abs(float(r["coverage"]) - target), key)
                if r["held"] == kernel["ENDO"]:
                    require(not r["gap"] and not r["endo"], key)
                else:
                    close(r["gap"], abs(float(r["endo"]) - float(r["coverage"])), key)
            item = studies[m, mode, s]
            require(len(subset) == int(item["units"]), s)
            for col in SCORES:
                values = [float(r[col]) for r in subset if r[col]]
                for suffix, agg in (("", mean), ("_min", min), ("_max", max)):
                    close(item[col + suffix], agg(values), (m, mode, s, col + suffix))
            all_rows.extend(subset)
            per_study.append(item)
        require(summary["complete"] == "True" and int(summary["studies"]) == len(per_study)
                and int(summary["rotations"]) == len(all_rows)
                and int(summary["applicable_gap"]) == sum(bool(r["gap"]) for r in all_rows), m)
        for col in SCORES:
            field = "gap_study_equal" if col == "gap" else col
            close(summary[field], mean(float(r[col]) for r in per_study), (m, mode, field))
        close(summary["gap_tissue_equal"], gap(all_rows), (m, mode, "gap_tissue_equal"))
    for s in new:
        for t in kernel["rotations"](new)[s]:
            for col in ("coverage", "unknown_reject", "risk", "endo", "gap"):
                require(rotations["SingleR", "native", s, t][col] ==
                        rotations["SingleR:delta.next", "native", s, t][col], ("pruning", col))
    return rotations


def gap(rows):
    holds = {r["held"] for r in rows if r["gap"]}
    return mean(mean(float(r["gap"]) for r in rows if r["held"] == t) for t in holds)


def check_closed(data, kernel):
    individual = indexed(data["closed_studies"], "method", "study")
    summary = indexed(data["closed_summary"], "method", "cohort")
    require(len(individual) == 63 and len(summary) == 14, "closed panel")
    for (method, study), row in individual.items():
        tissues = kernel["TISSUES"]
        for suffix in ("_n", "_pred"):
            require(sum(int(row[t + suffix]) for t in tissues) == int(row["n"]), (study, suffix))
        for supported, col in ((False, "macro_F1"), (True, "macro_F1_present")):
            values = [float(row[t + "_F1"]) for t in tissues if not supported or int(row[t + "_n"])]
            close(row[col], mean(values), (method, study, col))
    for (method, cohort), row in summary.items():
        roster = kernel["NEW"] if cohort == "S_new" else kernel["OLD"] + kernel["NEW"]
        require(row["complete"] == "True" and int(row["studies"]) == len(roster), method)
        for col in ("macro_F1", "macro_F1_present"):
            close(row[col], mean(float(individual[method, s][col]) for s in roster), (method, cohort, col))


def check_effects(data, kernel, verdict, rotations):
    # The reverse path includes a formal auxiliary score absent from the exploratory open panel.
    formal = [r for r in csv_rows(FORMAL / "rotations.csv") if r["cohort"] == "new"]
    for r in formal:
        key = (r["method"], r["mode"], r["study"], r["held"])
        if key in rotations:
            for col in SCORES:
                require(r[col] == rotations[key][col], (key, col))
        elif r["method"] == RAW and r["mode"] == "matched":
            rotations[key] = r
    views = indexed(data["study_and_leave_one_out"], "view", "study")
    require(len(views) == 11 and ("S_new", "") in views, "study views")
    for (view, study), row in views.items():
        selected = [s for s in kernel["NEW"] if view == "S_new" or (s == study) == (view == "study")]
        require(len(selected) == int(row["n_studies"]), (view, study))
        def estimate(method, col="unknown_reject", mode="matched"):
            blocks = [[rotations[method, mode, s, t] for t in ts]
                      for s, ts in kernel["rotations"](selected).items()]
            if col == "gap":
                return gap([r for block in blocks for r in block])
            return mean(mean(float(r[col]) for r in block) for block in blocks)
        a, b, c, h = map(estimate, (MLP, MSP, TREE, RAW))
        effects = [c - a, estimate(TREE, "risk") - estimate(MLP, "risk"),
                   estimate(TREE, "gap") - estimate(MLP, "gap"), estimate(TREE, "abs_miss", "deployed"),
                   b - a, c - b, h - a, c - h]
        for endpoint, effect in zip(ENDPOINTS, effects):
            close(row[endpoint], 100 * effect, (view, study, endpoint))
    intervals = indexed(data["bootstrap_intervals"], "endpoint")
    control = indexed(data["positive_control"], "endpoint")
    for k in ENDPOINTS:
        r = intervals[k,]
        close(r["point_pp"], views["S_new", ""][k], k)
        close(r["point_pp"], control[k,]["source_pp"], k)
        if k in verdict:
            close(r["point_pp"], verdict[k], k)
        require(float(r["lower95_pp"]) <= float(r["upper95_pp"])
                and r["condition"] == "fixed_models_locked_deployment_query_cells_only"
                and int(r["seed"]) == data["compute_lock"]["seed"] and int(r["B"]) == 2000, k)
    tests = data["bootstrap_tests"]
    require(len(tests) == 4 and all(r["exact_fraction_equality"] == "True" for r in tests), "resampling checks")


def verify():
    data = load()
    kernel, verdict = judge_exact()
    panel = indexed(data["panel_checks"], "study", "held")
    scores = indexed(data["score_checks"], "study", "held", "method")
    runtime = indexed(data["runtime_by_split"], "study", "held", "method")
    require(len(panel) == 37 and len(scores) == 148 and scores.keys() == runtime.keys()
            and not data["missing"], "split inventory")
    for (study, held), item in panel.items():
        require(all(item[k] == "True" for k in ("reference_exclusion", "query_blackout", "cap_by_study_class")),
                (study, held))
        for m in ("SingleR", "Seurat", "CellTypist", CAP):
            s = scores[study, held, m]
            require(s["n"] == item["n_query"] and (m != "SingleR" or s["nonfinite_secondary"] == "0"), m)
    rotations = check_open(data, kernel)
    check_closed(data, kernel)
    check_effects(data, kernel, verdict, rotations)
    return data


if __name__ == "__main__":
    verify()
    print("PASS | exact decision unconfirmed | 532 open rotations, 95 study and 19 pooled rows | "
          "63 closed rows and 14 summaries | 8 paired estimates across 11 views | 148 split checks")
