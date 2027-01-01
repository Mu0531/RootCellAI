"""Audit exported tables against the independently replayed metrics."""
import numpy as np

from scripts import verify_baselines_classification as cpu
from src.records import read_json
from src.runtime import ROOT, digest, require
from src.tasks import serial

OUT = ROOT / "results/neural_models/classification"
SEEDS = ["mlp_20261222", "mlp_20261223", "mlp_20261224"]


def compare(row, fields):
    for k, v in fields.items():
        cpu.require_numbers(row[k], v, k)


def verify():
    receipt = read_json(OUT / "report_files.json")
    require(receipt["verification"] == digest(OUT / "verification.json") and
            receipt["generator"] == digest(ROOT / "scripts/report_neural_models.py") and
            all(digest(OUT / k) == v for k, v in receipt["files"].items()), "Stale report")
    metrics = {}
    for folder in (cpu.OUT, OUT):
        require(read_json(folder / "verification.json")["result_hashes"]["metrics.json"] ==
                digest(folder / "metrics.json"), "Unverified source")
        metrics.update(read_json(folder / "metrics.json"))
    require(set(metrics) == {*cpu.MODELS, *SEEDS, "mlp_ens"}, "Model coverage")
    values = {}
    for m, reports in metrics.items():
        for s in (*cpu.STUDIES, "pooled"):
            entry = {"endodermis_fraction": reports["LODO"][s]["support"][2] / reports["LODO"][s]["n"]}
            for design in ("random", "LODO"):
                for short, metric in zip(("f1", "ba", "mcc", "ap"), cpu.MEASURES, strict=True):
                    entry[design.lower() + "_" + short] = reports[design][s][metric]
            entry["delta_f1"] = entry["random_f1"] - entry["lodo_f1"]
            values[m, s] = entry
        values[m, "equal_mean"] = {k: np.mean([values[m, t][k] for t in cpu.STUDIES])
                                   if v is not None else None for k, v in entry.items()}
    for r in cpu.rows(OUT / "study.csv"):
        s, m = r["study"], r["model"]
        rep = metrics[m]["LODO"]["pooled" if s == "equal_mean" else s]
        require(int(r["n"]) == rep["n"], "Sample count")
        compare(r, values[m, s])
    def check_rows(name, keys, expected):
        rows = list(cpu.rows(OUT / name))
        actual = {tuple(r[k] for k in keys) for r in rows}
        require(len(actual) == len(rows) and actual == expected, "Coverage " + name)
        return rows
    check_rows("study.csv", ("model", "study"), set(values))
    summary = {(m, k) for m in metrics for k, v in values[m, "equal_mean"].items() if v is not None}
    ranges = {(s, k) for s in (*cpu.STUDIES, "equal_mean") for k in entry if k != "endodermis_fraction"}
    for r in check_rows("summary.csv", ("model", "measure"), summary):
        m, k = r["model"], r["measure"]
        a = [values[m, s][k] for s in cpu.STUDIES]
        compare(r, dict(equal_mean=np.mean(a), sample_sd=np.std(a, ddof=1), minimum=min(a),
                        maximum=max(a), span=np.ptp(a)))
        require(r["min_study"] == cpu.STUDIES[np.argmin(a)] and
                r["max_study"] == cpu.STUDIES[np.argmax(a)], "Extrema")
    for r in check_rows("seed_ranges.csv", ("study", "measure"), ranges):
        a = [values[m, r["study"]][r["measure"]] for m in SEEDS]
        compare(r, dict(sample_sd=np.std(a, ddof=1), minimum=min(a), maximum=max(a), span=np.ptp(a)))
    for r in check_rows("ranking.csv", ("study",), {(s,) for s in (*cpu.STUDIES, "equal_mean")}):
        for k in ("random_f1", "lodo_f1"):
            models = [*cpu.MODELS, SEEDS[0]]
            labels = dict(zip(models, ("Centroid", "LogReg", "LightGBM", "MLP 20261222")))
            scores = {m: values[m, r["study"]][k] for m in models}
            order = sorted(models, key=lambda m: -scores[m])
            expected = labels[order[0]]
            for a, b in zip(order, order[1:]):
                expected += (" > " if scores[a] > scores[b] else " = ") + labels[b]
            require(r[k] == expected, "Ranking")
        require(r["same_order"] == str(r["random_f1"] == r["lodo_f1"]), "Rank change")
    keys = ("model", "design", "study", "label")
    cells = {(m, d, s, label) for m in metrics for d in ("random", "LODO")
             for s in (*cpu.STUDIES, "pooled") for label in cpu.LABELS}
    for name in ("class.csv", "confusion.csv"):
        for r in check_rows(name, keys, cells):
            rep = metrics[r["model"]][r["design"]][r["study"]]
            c = np.array(rep["confusion"])
            i = cpu.LABELS.index(r["label"])
            n, p = c[i].sum(), c[:, i].sum()
            require(int(r["support"]) == n, "Support")
            if name == "class.csv":
                require(int(r["correct"]) == c[i, i] and int(r["predicted"]) == p, "Class count")
                compare(r, dict(f1=rep["f1"][i], precision=c[i, i]/p if p else None,
                                recall=c[i, i]/n if n else None))
            else:
                for j, label in enumerate(cpu.LABELS):
                    require(int(r[label]) == c[i, j], "Matrix count")
                    cpu.require_numbers(r["fraction_" + label], c[i, j]/n if n else None, "Row fraction")
    page = (OUT / "classification.html").read_text(encoding="utf8")
    require(page.count('<table class="matrix">') == 40 and page.count("<polyline ") == 32,
            "Plot coverage")
    print("Verified", len(values), "study/pooled/mean rows,", len(summary), "summary rows,",
          len(ranges), "seed ranges, 5 rankings,", len(cells), "class and confusion rows each,",
          "40 displayed matrices and 32 PR traces.")


if __name__ == "__main__":
    with serial():
        verify()
