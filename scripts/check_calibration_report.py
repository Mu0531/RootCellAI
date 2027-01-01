"""Audit the exported aggregate values, pairings and phase chronology without scoring."""
from datetime import datetime
import json
import math
from pathlib import Path

from scripts.view_calibration import OUT, digest, records, rows, STUDIES

RUN = Path("artifacts/calibration")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text("utf8"))


def compare(values, ref):
    for k, target in ref.items():
        if isinstance(target, (dict, list)):
            continue
        value = values[k]
        if isinstance(target, float):
            check(float(value) == target, k)
        else:
            check(value == ("NA" if target is None else str(target)), k)


def main():
    proof = load(OUT/"verification.json")
    summary = rows()
    check(json.loads((OUT/"index.html").read_text("utf8").split("const data=", 1)[1].split(
        ", $=id", 1)[0]) == summary, "Viewer source")
    table = {name: records(name) for name in proof["tables"]}
    check({k: len(v) for k, v in table.items()} == proof["tables"], "Table size")
    prev = None
    for stage in ("lock", "outside", "evaluate", "verify"):
        check(digest(RUN/stage/"index.json") == proof["stages"][stage], stage)
        jobs = [r for r in table["tasks"] if r["stage"] == stage]
        check([r["study"] for r in jobs] == STUDIES, stage)
        for r in jobs:
            folder = RUN/stage/r["study"]
            marker = load(folder/"complete.json")
            check(digest(folder/"complete.json") == load(RUN/stage/"index.json")["jobs"][r["study"]],
                  "Changed marker")
            for name, sha in marker["outputs"].items():
                check(digest(folder/name) == sha, "Changed artifact")
            check(prev is None or prev < datetime.fromisoformat(marker["start"]), "Overlapping phases")
            prev = datetime.fromisoformat(marker["end"])
    reports = {s: load(RUN/"evaluate"/s/"result.json") for s in STUDIES}
    supplement = {s: load(RUN/"outside"/s/"result.json") for s in STUDIES}
    labels = "Columella Cortex Endodermis Epidermis LRC Stele".split()
    for name in ("calibration", "bins", "thresholds", "outside", "selective", "classes", "switches"):
        for r in table[name]:
            study, model, state = r["study"], r["model"], r.get("state")
            rep = reports[study][model]
            cfg = rep["calibration"].get(state)
            if name == "calibration":
                compare(r, cfg)
            elif name == "outside":
                compare(r, dict(supplement[study][model][state], T=cfg["T"], tau=cfg["tau"]))
            elif name == "bins":
                compare(r, cfg["bins"][int(r["bin"])])
            elif name == "thresholds":
                compare(r, cfg["classes"][labels.index(r["label"])])
            elif name == "switches":
                change = rep["switches"][r["policy"]]
                compare(r, change)
                for side in ("incoming", "outgoing"):
                    compare(r, {side+"_"+k: v for k, v in change[side].items()})
            else:
                ref = rep["policies"][r["policy"]][state]
                compare(r, ref if name == "selective" else ref["classes"][labels.index(r["label"])])
    for pol in ("locked", "budget90", "budget80", "fixed80", "by_class"):
        check(table[pol] == [r for r in table["selective"] if r["policy"] == pol], pol)
    for r in table["reach"]:
        n, a, source = (int(r[k]) for k in ("closed", "accepted", "source"))
        check(int(r["qc_pass"]) == n+int(r["outside_closed"]) and
              int(r["wt_background_keys"])+int(r["wt_loss"]) == source and
              n-a == int(r["rejected"]) and float(r["product"]) == a/source and
              math.isclose(float(r["inclusion"])*float(r["conditional"]), a/source), "Flow")
    count = 0
    ids = ("study", "model", "state", "policy", "label")
    for base in ("calibration", "selective", "classes", "outside"):
        def identity(r):
            return tuple(r.get(k) for k in ids)
        lookup = {identity(v): v for v in table[base]}
        check(len(lookup) == len(table[base]), "Repeated cells of design")
        for r in table[base+"_changes"]:
            before = {"B_minus_A": dict(state="A"), "ensemble_minus_single_seed": dict(model="mlp_20261222"),
                      "by_class_minus_global": dict(policy="locked")}[r["comparison"]]
            left, right = lookup[identity(r)], lookup[identity(dict(r, **before))]
            for col in set(r)-set(ids)-{"comparison"}:
                a, b = left[col], right[col]
                if "NA" in (a, b):
                    check(r[col] == "NA", col)
                else:
                    check(float(r[col]) == float(a)-float(b), col)
            count += 1
    print("Paired rows", count, "summary rows", len(summary), "stages in order, hashes and CSVs OK")
    print({k: sum(s[k] for s in proof["studies"]) for k in
           ("n", "outside_n", "masks", "curve_points", "temperatures", "locked_thresholds",
            "class_thresholds")})
    print("Peak bytes", {k: max(int(r[k]) for r in table["tasks"]) for k in
                         ("peak_ram", "peak_vram", "reserved")})
    print("Task attempts", sorted({r["attempt"] for r in table["tasks"]}))
    print("Outside repeated passes", sum(v["repeat_equal"] for s in STUDIES for v in
           load(RUN/"outside"/s/"complete.json")["evidence"].values()))


if __name__ == "__main__":
    main()
