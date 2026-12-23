"""Offline study tables and graphics from independently verified classification sets."""
from datetime import datetime
from html import escape
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.evaluate_gate1 import save_csv
from scripts.evaluate_gate2 import MODELS, OUT, PACK
from scripts.report_gate1 import (CLASSES, STYLE, STUDIES, confusion, display_table, fmt,
                                  md_table)
from scripts import verify_gate1_classification as cpu
from src.gate1_inputs import rows
from src.records import read_json, save
from src.runtime import ROOT, digest, require
from src.tasks import serial

NAMES = dict(centroid="Centroid", logreg="LogReg", lgbm="LightGBM",
             mlp_20261222="MLP 20261222 (P0)", mlp_20261223="MLP 20261223",
             mlp_20261224="MLP 20261224", mlp_ens="MLP ensemble")
PRIMARY = (*cpu.MODELS, MODELS[0])
EQUAL = "equal_mean"
MEASURES = ("random_f1", "lodo_f1", "delta_f1", "random_ba", "lodo_ba", "random_mcc",
            "lodo_mcc", "random_ap", "lodo_ap", "endodermis_fraction")
HEAD = ["Model", "F1 R", "F1 L", "ΔF1", "BA R", "BA L", "MCC R", "MCC L", "AP R", "AP L", "Endo share"]
DESIGN = ("random", "LODO")
COLORS = ("#006458", "#98501c", "#8558ab", "#105faf")


def average(values):
    defined = [v for v in values if v is not None]
    return mean(defined) if defined else None


def study_table(metrics):
    output = {}
    for s in (*STUDIES, "pooled", EQUAL):
        for m in NAMES:
            if s == EQUAL:
                data = {k: average([output[t, m][k] for t in STUDIES]) for k in MEASURES}
                n = sum(output[t, m]["n"] for t in STUDIES)
            else:
                r, l = (metrics[m][d][s] for d in DESIGN)
                require(r["support"] == l["support"], "Different study denominators")
                n = r["n"]
                data = dict(random_f1=r["macro_f1"], lodo_f1=l["macro_f1"],
                            delta_f1=r["macro_f1"] - l["macro_f1"],
                            random_ba=r["balanced_accuracy"], lodo_ba=l["balanced_accuracy"],
                            random_mcc=r["mcc"], lodo_mcc=l["mcc"],
                            random_ap=r["endodermis_ap"], lodo_ap=l["endodermis_ap"],
                            endodermis_fraction=l["endodermis_fraction"])
            output[s, m] = dict(study=s, model=m, n=n, **data)
    return output


def tables(metrics, main):
    classes, matrices, summary, stability, ranking = [], [], [], [], []
    for m in NAMES:
        for k in MEASURES:
            values = [main[t, m][k] for t in STUDIES]
            if None in values:
                continue
            summary.append(dict(model=m, measure=k, equal_mean=main[EQUAL, m][k],
                                sample_sd=stdev(values), minimum=min(values), maximum=max(values),
                                span=max(values)-min(values), min_study=STUDIES[values.index(min(values))],
                                max_study=STUDIES[values.index(max(values))]))
        for s in (*STUDIES, "pooled"):
            for d in DESIGN:
                rep = metrics[m][d][s]
                for i, label in enumerate(CLASSES):
                    c = rep["confusion"]
                    denom = sum(row[i] for row in c)
                    fields = dict(model=m, study=s, design=d, label=label, support=rep["support"][i])
                    classes.append(dict(**fields, predicted=denom, correct=c[i][i],
                                        precision=c[i][i]/denom if denom else None,
                                        recall=rep["normalized"][i][i], f1=rep["f1"][i]))
                    matrices.append(dict(**fields, **dict(zip(CLASSES, c[i], strict=True)),
                                         **{"fraction_" + name: rep["normalized"][i][j]
                                            for j, name in enumerate(CLASSES)}))
    for s in (*STUDIES, EQUAL):
        order = {}
        for k in ("random_f1", "lodo_f1"):
            v = {m: main[s, m][k] for m in PRIMARY}
            order[k] = " > ".join(" = ".join(NAMES[m] for m in PRIMARY if v[m] == value)
                                  for value in sorted(set(v.values()), reverse=True))
        ranking.append(dict(study=s, **order, same_order=len(set(order.values())) == 1))
        for k in MEASURES[:-1]:
            a = [main[s, m][k] for m in MODELS[:3]]
            stability.append(dict(study=s, measure=k, minimum=min(a), maximum=max(a),
                                  span=max(a)-min(a), sample_sd=stdev(a)))
    return {"study.csv": list(main.values()), "summary.csv": summary, "class.csv": classes,
            "confusion.csv": matrices, "seed_ranges.csv": stability, "ranking.csv": ranking}


def formatted(main, s):
    return [[name, *(fmt(main[s, m][k], k == "delta_f1") for k in MEASURES)]
            for m, name in NAMES.items()]


def class_f1(metrics, s):
    which = STUDIES if s == EQUAL else [s]
    return [[name, *(fmt(average([metrics[m]["LODO"][t]["f1"][i] for t in which]))
                     for i in range(6))] for m, name in NAMES.items()]


def curve(study, design, arrays, fraction):
    out = [f'<svg viewBox="0 0 520 295" role="img" aria-label="{study} {design} Endodermis PR">',
           '<g transform="translate(55 18)" font-size="12" fill="#334952">']
    for t in (0, .25, .5, .75, 1):
        x, y = t * 440, (1-t) * 220
        out.append(f'<path d="M{x} 0V220 M0 {y}H440" stroke="#dae4e7"/>'
                   f'<text x="{x}" y="240" text-anchor="middle">{t:.0%}</text>'
                   f'<text x="-8" y="{y+4}" text-anchor="end">{t:.0%}</text>')
    out.append('<text x="220" y="263" text-anchor="middle">Recall</text>'
               '<text transform="translate(-42 110) rotate(-90)" text-anchor="middle">Precision</text>'
               f'<path d="M0 {220*(1-fraction)}H440" stroke="#728791" stroke-dasharray="3 4"/>')
    for m, color in zip(MODELS, COLORS, strict=True):
        recall, precision = arrays[f"{study}_{m}_{design}"]
        xy = np.rint(np.column_stack((440*recall, 220*(1-precision))) * 2).astype(int)
        select = np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]
        points = " ".join(f"{a/2:g},{b/2:g}" for a, b in xy[select])
        out.append(f'<polyline stroke="{color}" stroke-width="1.65" fill="none" points="{points}">'
                   f'<title>{NAMES[m]}</title></polyline>')
    return "".join(out) + "</g></svg>"


def render(metrics, arrays, main, data, cost):
    intro = ("P0 uses seed 20261222. D25 reuses it with 20261223 and 20261224. Each covers "
             "five random folds, four outer LODO folds and twelve folds each for A and B "
             "(33 per seed, 99 total under D24). Protocol §8 sets the time limit. The frozen "
             "project specification (§§5.1 and 6.2) defines the ensemble as the arithmetic mean "
             "of the three uncalibrated probability vectors on every fold. Each member retains "
             "its original logits and probabilities.")
    guide = ("R denotes random five-fold predictions reassembled by study. L denotes leave-one-study-out "
             "predictions. F1 is Macro-F1 across supported classes. ΔF1 is R minus L for the same cells. "
             "BA is balanced accuracy. AP uses uncalibrated Endodermis probabilities. The last column gives "
             "the reference Endodermis fraction. Centroid produces correlations and has no probability AP.")
    limits = ("These scores measure agreement with scPlantDB silver labels in four root-tip or near-tip "
              "studies. Training size and study composition differ between designs. The three seeds describe "
              "training variability on the same studies. They do not add independent studies. Classification "
              "alone cannot establish biological correctness or calibration. Gate 2 uses no temperature "
              "scaling, acceptance thresholds or rejection comparisons.")
    title = "Gate 2 · MLP classification"
    md = ["# " + title, intro, "[Study tables, curves and matrices](classification.html) · "
          "[Verification](verification.json) · [Per-fit records](fits.csv) · [Frozen design](../../../PROJECT_SPEC_FINAL.md)",
          "## Four studies, equally weighted", guide, md_table(HEAD, formatted(main, EQUAL))]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>' + title + '</title><style>' +
            STYLE + 'svg{width:100%}section[id^="SRP"]>.scroll:nth-child(3) tr:nth-child(3n),'
            '#pooled>.scroll:nth-child(3) tr:nth-child(3n){background:inherit;color:inherit}'
            '.main tbody tr:nth-child(4){background:#e1f4ed;font-weight:650}</style>'
            '<header id="top"><div class="brand">RootCellAI / Gate 2</div><h1>MLP classification</h1>',
            f'<p>{intro}</p><nav>' + "".join(f'<a href="#{s}">{s}</a>' for s in (*STUDIES, "pooled")) +
            '<a href="study.csv">Scores CSV</a><a href="fits.csv">Resources CSV</a></nav></header><main>',
            '<section><h2>Four studies, equally weighted</h2><p>' + guide + '</p><div class="main">',
            display_table(HEAD, formatted(main, EQUAL)), '</div>']
    for heading, columns, body in [
        ("LODO F1 by class", ["Model", *CLASSES], class_f1(metrics, EQUAL)),
        ("Study variation in LODO Macro-F1", ["Model", "SD", "Lowest study", "Min", "Max", "Span"],
         [[NAMES[r["model"]], fmt(r["sample_sd"]), r["min_study"], fmt(r["minimum"]),
           fmt(r["maximum"]), fmt(r["span"])] for r in data["summary.csv"] if r["measure"] == "lodo_f1"]),
        ("Three single seeds · minimum to maximum", ["Study", "F1 R", "F1 L", "ΔF1", "BA L", "MCC L", "AP L"],
         [[s, *(f'{fmt(r["minimum"])}–{fmt(r["maximum"])}' for r in data["seed_ranges.csv"]
                if r["study"] == s and r["measure"] in ("random_f1", "lodo_f1", "delta_f1",
                                                        "lodo_ba", "lodo_mcc", "lodo_ap"))]
          for s in (*STUDIES, EQUAL)]),
        ("Four primary models ranked by Macro-F1", ["Study", "Random", "LODO", "Same order"],
         [[r["study"], r["random_f1"], r["lodo_f1"], "Yes" if r["same_order"] else "No"]
          for r in data["ranking.csv"]])]:
        md.extend(["### " + heading, md_table(columns, body)])
        html.append(display_table(columns, body, heading))
    md.extend(["[Study statistics and paired differences](summary.csv) · [Seed ranges](seed_ranges.csv) · "
               "[Class metrics](class.csv) · [Counts and row fractions](confusion.csv)", cost])
    html.append(f"<p>{cost}</p></section>")
    for s in (*STUDIES, "pooled"):
        rep = metrics[MODELS[0]]["LODO"][s]
        heading = f'{s} · {rep["n"]:,} cells · {rep["support"][2]:,} Endodermis'
        if s == "pooled":
            heading = "Pooled cells, weighted by cell count · " + heading.split(" · ", 1)[1]
        md.extend(["## " + heading, md_table(HEAD, formatted(main, s)), "### LODO F1 by class",
                   md_table(["Model", *CLASSES], class_f1(metrics, s))])
        html.extend([f'<section id="{s}"><h2>{heading}</h2><div class="main">',
                     display_table(HEAD, formatted(main, s)), '</div>',
                     display_table(["Model", *CLASSES], class_f1(metrics, s), "LODO F1 by class")])
        if s in STUDIES:
            legend = " &nbsp; ".join(f'<b style="color:{c}">{NAMES[m]}</b>'
                                     for m, c in zip(MODELS, COLORS, strict=True))
            html.append('<h3>Endodermis precision–recall</h3><p>' + legend +
                        '</p><p>The dashed line marks prevalence. Curves use half-unit display rounding. '
                        'AP uses full precision.</p><div class="grid">')
            for d in DESIGN:
                html.extend([f'<div><b>{d}</b>', curve(s, d, arrays, rep["endodermis_fraction"]), '</div>'])
            html.append('</div>')
        html.append("<h3>Confusion matrices</h3><p>Rows show reference labels. Each cell gives the "
                    "row percentage and count for a predicted label.</p>")
        for m in MODELS:
            opened = " open" if m == MODELS[0] else ""
            html.append(f'<details{opened}><summary>{NAMES[m]}</summary><div class="grid">' +
                        "".join(confusion(metrics[m][d][s], d) for d in DESIGN) + '</div></details>')
        html.append('<p><a href="#top">Back to overview ↑</a></p></section>')
    html.append('<section><h2>Interpretation</h2><p>' + escape(limits) + '</p></section></main></html>')
    md.extend(["## Interpretation", limits, "The [frozen fold counts](../../gate0/v12/folds.csv) describe "
               "training composition. SD uses the sample standard deviation. The pooled tables give "
               "each cell equal weight."])
    return "\n\n".join(md) + "\n", "\n".join(html)


def main():
    receipt = read_json(OUT / "verification.json")
    require(receipt["manifest"] == digest(PACK / "manifest.json") and
            receipt["source"] == digest(ROOT / "src/verify_results.py") and
            receipt["audit_driver"] == digest(ROOT / "scripts/verify_gate2.py"), "Replay required")
    for path, target in ((cpu.OUT, cpu.PACK), (OUT, PACK)):
        manifest = read_json(target / "manifest.json")
        require(digest(target / "manifest.json") == read_json(path / "verification.json")["manifest"]
                and all(digest(path / k) == v for k, v in manifest["outputs"].items()) and
                digest(target / "pr.npz") == manifest["arrays"]["pr.npz"], "Unverified scores")
    metrics = read_json(cpu.OUT / "metrics.json") | read_json(OUT / "metrics.json")
    scores = study_table(metrics)
    data = tables(metrics, scores)
    fits = list(rows(OUT / "fits.csv"))
    index = read_json(PACK.parent / "index.json")
    seconds = (datetime.fromisoformat(index["end"]) - datetime.fromisoformat(index["start"])).total_seconds()
    def peak(field):
        return max(int(r[field]) for r in fits) / 2**20
    cost = (f'All {len(fits)} serial RTX 5060 Laptop GPU fits used deterministic float32 for 30 epochs. '
            f'The run took {seconds:,.1f} s including checks. Worker wall time summed to '
            f'{sum(float(r["wall_s"]) for r in fits):,.1f} s. Peak working set was '
            f'{peak("peak_working_set"):,.1f} MiB. Peak PyTorch GPU memory was '
            f'{peak("peak_vram_allocated"):,.1f} MiB allocated and {peak("peak_vram_reserved"):,.1f} MiB reserved.')
    with np.load(PACK / "pr.npz") as arrays:
        md, page = render(metrics, arrays, scores, data, cost)
    for name, records in data.items():
        save_csv(OUT / name, records)
    for name, value in (("REPORT.md", md), ("classification.html", page)):
        tmp = OUT / (name + ".part")
        tmp.write_bytes(value.encode())
        require(tmp.read_bytes() == value.encode(), "Report write")
        os.replace(tmp, OUT / name)
    save(OUT / "report_files.json", dict(generator=digest(Path(__file__)),
         verification=digest(OUT / "verification.json"),
         files={k: digest(OUT / k) for k in (*data, "REPORT.md", "classification.html")}))
    print(cost, "Wrote report and six aggregate tables.")


if __name__ == "__main__":
    with serial():
        main()
