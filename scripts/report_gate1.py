"""Render aggregate Gate 1 evidence offline, using verified classification files only."""
import csv
from html import escape
import json
import os

import numpy as np

from src.runtime import ROOT, digest, require
from src.tasks import serial

OUT = ROOT / "results/gate1/classification"
LOCAL = ROOT / "artifacts/gate1/cpu/assembled"
MODELS = {"centroid": "Centroid", "logreg": "LogReg", "lgbm": "LightGBM"}
STUDIES = ["SRP171040", "SRP173393", "SRP182008", "SRP235541"]
CLASSES = ["Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Stele"]
TERMS = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy",
         "mcc": "MCC", "endodermis_ap": "Endodermis AP"}


def write(name, content):
    fn = OUT / name
    part = fn.with_suffix(fn.suffix + ".part")
    part.write_bytes(content.encode())
    require(part.read_bytes() == content.encode(), "Render check")
    os.replace(part, fn)


def table(name):
    with (OUT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(x, signed=False):
    if x is None or x == "NA":
        return "NA"
    return f"{float(x):+.4f}" if signed else f"{float(x):.4f}"


def rank_labels(x):
    for short, title in MODELS.items():
        x = x.replace(short, title)
    return x


def pr_svg(s, arrays, prevalence):
    colors = {"logreg": "#1566ad", "lgbm": "#a84511"}
    w, h = 520, 250
    items = [f'<svg role="img" aria-label="Endodermis precision and recall in {s}" '
             'viewBox="0 0 610 330" xmlns="http://www.w3.org/2000/svg">',
             '<g transform="translate(64 16)" font-size="12" fill="#47596a">']
    for t in (0, .25, .5, .75, 1):
        x, y = t * w, (1 - t) * h
        items.extend([f'<path d="M{x} 0V{h} M0 {y}H{w}" stroke="#dce6e9"/>',
                      f'<text x="{x}" y="{h + 21}" text-anchor="middle">{t:.0%}</text>',
                      f'<text x="-9" y="{y + 4}" text-anchor="end">{t:.0%}</text>'])
    items.extend([f'<text x="{w/2}" y="{h + 48}" text-anchor="middle">Recall</text>',
                  f'<text transform="translate(-48 {h/2}) rotate(-90)" text-anchor="middle">Precision</text>',
                  f'<path d="M0 {(1-prevalence)*h:.2f}H{w}" stroke="#5b7374" stroke-width="1.3" '
                  'stroke-dasharray="2 4"/>'])
    for design in ("LODO", "random"):
        for model, color in colors.items():
            recall, precision = arrays[f"{s}_{model}_{design}"]
            # Keep observed vertices, collapsing consecutive identical display coordinates.
            xy = np.rint(np.column_stack((recall * w, (1 - precision) * h)) * 2).astype(int)
            unique = np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]
            path = " ".join(f"{x/2:g},{y/2:g}" for x, y in xy[unique])
            dash = ' stroke-dasharray="7 4"' if design == "random" else ""
            items.append(f'<polyline points="{path}" fill="none" stroke="{color}"{dash} '
                         f'stroke-width="2" stroke-linejoin="round"><title>{MODELS[model]} '
                         f'{design}</title></polyline>')
    return "".join(items) + "</g></svg>"


def confusion(rep, title):
    columns = ("Col", "Cor", "End", "Epi", "LRC", "Ste")
    head = "".join(f'<th title="{n}">{a}</th>' for n, a in zip(CLASSES, columns, strict=True))
    body = []
    for r, name in enumerate(CLASSES):
        cells = []
        for j, x in enumerate(rep["normalized"][r]):
            count = rep["confusion"][r][j]
            denom = rep["support"][r]
            intensity = (x or 0) ** .65
            rgb = ",".join(str(round(248 - (248 - c) * intensity)) for c in (11, 86, 97))
            color = "white" if intensity >= .67 else "#172932"
            value = f"{x:.1%}" if x is not None else "NA"
            cells.append(f'<td style="background:rgb({rgb});color:{color}" '
                         f'title="{name} → {CLASSES[j]} · {count:,} / {denom:,}">{value}'
                         f'<small>{count:,}</small></td>')
        body.append(f'<tr><th scope="row">{name}</th>{"".join(cells)}</tr>')
    return (f'<div class="scroll"><table class="matrix"><caption>{title}</caption>'
            f'<thead><tr><th>True ↓</th>{head}</tr></thead><tbody>{"".join(body)}</tbody>'
            '</table></div>')


def display_table(headers, body, caption=""):
    heading = "".join(f"<th>{escape(str(c))}</th>" for c in headers)
    rows = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) +
                   "</tr>" for row in body)
    cap = f"<caption>{escape(caption)}</caption>" if caption else ""
    return (f'<div class="scroll"><table>{cap}<thead><tr>{heading}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def paired(metrics, s):
    answer = []
    for model, name in MODELS.items():
        a, b = (metrics[model][d][s] for d in ("random", "LODO"))
        for design, rep in (("Random", a), ("LODO", b)):
            answer.append([name, design, *[fmt(rep[k]) for k in TERMS]])
        answer.append([name, "Difference", *[fmt(a[k] - b[k], True) if a[k] is not None
                                             else "NA" for k in TERMS]])
    return answer


def section(metrics, s, arrays):
    a = metrics["centroid"]["LODO"][s]
    title = s if s != "pooled" else "Pooled cells"
    n, endo, prevalence = a["n"], a["support"][2], a["endodermis_fraction"]
    out = [f'<section id="{s}"><h2>{title}</h2>',
           f'<p>{n:,} cells · {endo:,} reference Endodermis cells ({prevalence:.2%})</p>',
           display_table(["Model", "Design", *TERMS.values()], paired(metrics, s))]
    if s != "pooled":
        out.append('<div class="curve"><div><h3>Endodermis precision–recall</h3>'
                   '<p><b class="blue">LogReg</b> &nbsp; <b class="rust">LightGBM</b></p>'
                   '<p>Solid lines show LODO. Dashed lines show random five-fold predictions. '
                   f'The dotted line marks prevalence ({prevalence:.2%}).</p>'
                   '<p>Each curve uses the uncalibrated probability for Endodermis. '
                   'AP uses the full score ranking, including ties.</p></div>' +
                   pr_svg(s, arrays, prevalence) + '</div>')
    byclass = []
    for i, label in enumerate(CLASSES):
        row = [label, f'{a["support"][i]:,}']
        for m in MODELS:
            row.extend(fmt(metrics[m][d][s]["f1"][i]) for d in ("random", "LODO"))
        byclass.append(row)
    headings = ["Class", "Support", *[m + " " + d for m in MODELS.values()
                                      for d in ("R", "L")]]
    out.append(display_table(headings, byclass, "Class F1 · R = Random, L = LODO"))
    out.append('<p>Confusion matrices show the percentage of each true class, with counts below. '
               'Columns follow the same class order as rows. Expand a model for both designs.</p>')
    for m, name in MODELS.items():
        out.append(f'<details><summary>{name} confusion matrices</summary><div class="grid">' +
                   confusion(metrics[m]["random"][s], "Random") +
                   confusion(metrics[m]["LODO"][s], "LODO") + '</div></details>')
    return "".join(out) + '<p><a href="#top">Back to overview ↑</a></p></section>'


STYLE = """*{box-sizing:border-box}body{margin:0;color:#102f39;background:#f4f7f7;font:16px/1.5 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main,header{max-width:1190px;padding:0 32px;margin:auto}header{padding-top:45px;padding-bottom:20px}main{padding-bottom:52px}
h1,h2,h3{letter-spacing:-.025em;line-height:1.15}h1{font-size:clamp(32px,4vw,50px);margin:12px 0 20px}h2{font-size:28px;margin:0 0 10px}h3{font-size:21px}
p{max-width:84ch;color:#435a63;margin:12px 0 20px}a,.brand{color:#076060;font-weight:650;text-underline-offset:3px}.brand{font-size:13px;letter-spacing:.13em;text-transform:uppercase}
nav{display:flex;gap:10px 24px;flex-wrap:wrap;font-size:15px}section{background:white;border:1px solid #dbe6e5;margin-top:22px;padding:28px;border-radius:12px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;padding:9px 10px;border-bottom:1px solid #dfe6e6;white-space:nowrap}td:first-child,th:first-child{text-align:left;font-weight:600}th{background:#edf4f3;color:#304f57}
caption{text-align:left;padding:18px 0 8px;font-weight:650;font-size:17px}section[id^="SRP"]>.scroll:nth-child(3) tr:nth-child(3n),#pooled>.scroll:nth-child(3) tr:nth-child(3n){background:#f1f6f5;color:#065d5e}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.matrix td,.matrix th{padding:7px 4px;border:1px solid white;font-size:13px}
.matrix th:first-child{min-width:84px}.matrix small{display:block;font-size:11px;opacity:.9}.curve{display:grid;grid-template-columns:1fr 1.6fr;align-items:center;gap:26px;padding:10px 0}.curve svg{width:100%;min-width:0}
.blue{color:#1566ad}.rust{color:#a84511}summary{cursor:pointer;font-weight:600;color:#075e62;padding:10px 0}details{border-top:1px solid #dae5e4}details[open]{padding-bottom:16px}
@media(max-width:1050px){.grid,.curve{grid-template-columns:1fr}.curve{gap:0}.curve svg{max-width:700px;margin:auto}}
@media(max-width:650px){main,header{padding-left:10px;padding-right:10px}section{padding:16px}th,td{padding:9px 6px;font-size:13px}}
@media print{body{background:white}section{break-before:page;padding:0;border:0}details,.curve,table{break-inside:avoid}nav{display:none}}"""

def overview(summary, ranking):
    def row(model, metric, design):
        return next(v for v in summary if (v["model"], v["metric"], v["design"]) ==
                    (model, metric, design))

    rows = []
    for m, name in MODELS.items():
        a, b, diff = (row(m, "macro_f1", k) for k in ("random", "LODO", "random_minus_LODO"))
        rows.append([name, fmt(a["mean"]), fmt(b["mean"]), fmt(diff["mean"], True),
                     fmt(diff["sample_sd"]), fmt(diff["minimum"], True), fmt(diff["maximum"], True),
                     fmt(b["minimum"]), b["min_study"]])
    rank_rows = [[v["study"].replace("equal_mean", "Equal mean"), rank_labels(v["random"]),
                  rank_labels(v["LODO"]), "Yes" if v["same_order"] == "True" else "No"]
                 for v in ranking]
    items = ['<section id="overview"><h2>Study-weighted Macro-F1</h2>',
             '<p>Each of the four studies has weight ¼. Δ is random five-fold minus '
             'leave-one-dataset-out (LODO) for the same cells. A positive difference '
             'means the random design scored higher. SD uses the four paired differences.</p>',
             display_table(["Model", "Random", "LODO", "Mean Δ", "SD of Δ", "Min Δ",
                            "Max Δ", "Lowest LODO", "Study"], rows),
             display_table(["Study", "Random", "LODO", "Same order"], rank_rows,
                           "Model order by Macro-F1"),
             '<p>Only LogReg and LightGBM produce probabilities. Centroid ranks the '
             'six class means by Pearson correlation. Its probability-based AP is undefined. '
             'All labels are scPlantDB silver-standard annotations.</p></section>']
    return "".join(items)


def html_report(metrics, summary, ranking):
    nav = '<nav><a href="#overview">Overview</a>' + "".join(
        f'<a href="#{s}">{s}</a>' for s in STUDIES) + '<a href="#pooled">Pooled cells</a></nav>'
    with np.load(LOCAL / "pr.npz", allow_pickle=False) as arrays:
        panels = "".join(section(metrics, s, arrays) for s in (*STUDIES, "pooled"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RootCellAI • Gate 1 classification</title><style>{STYLE}</style></head>
<body id="top"><header><div class="brand">RootCellAI &nbsp; / &nbsp; Gate 1 &nbsp; / &nbsp; Protocol v1.2.1</div>
<h1>How well do cell labels transfer across studies?</h1>
<p>52,384 Arabidopsis root cells · 4 studies · 6 reference classes · 3 CPU baselines</p>
{nav}</header><main>{overview(summary, ranking)}{panels}
<p>Study support defines the Macro-F1 denominator. Pooled cells weight the studies by their
cell counts. AP means average precision. The accuracy measures describe agreement with a
common reannotation pipeline. They cannot establish biological correctness or confidence reliability.</p>
</main></body></html>
"""


def md_table(head, body):
    def line(row):
        return "| " + " | ".join(str(v) for v in row) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, body)])


def markdown(metrics, summary, ranking, fits):
    rows = []
    for m, title in MODELS.items():
        for d in ("random", "LODO", "random_minus_LODO"):
            values = {v["metric"]: v for v in summary if v["model"] == m and v["design"] == d}
            f = values["macro_f1"]
            rows.append([title, d.replace("random_minus_LODO", "Difference"),
                         *[fmt(values[k]["mean"] if k in values else None, d == "random_minus_LODO")
                           for k in TERMS], fmt(f["sample_sd"]), fmt(f["minimum"]), fmt(f["maximum"]),
                         fmt(f["span"])])
    out = ["# Gate 1 · CPU classification",
           "[Study tables, precision–recall curves and confusion matrices](classification.html) · "
           "[Verification](verification.json) · [Task records](fits.csv)",
           "## Four studies, equally weighted",
           "Differences are random five-fold minus leave-one-dataset-out (LODO) for the same "
           "cells within each study. The four rightmost columns describe the distribution of "
           "Macro-F1 or its paired differences. SD is the sample standard deviation across studies.",
           md_table(["Model", "Design", *TERMS.values(), "SD", "Min", "Max", "Span"], rows),
           md_table(["Study", "Random order", "LODO order", "Same order"],
                    [[x["study"].replace("equal_mean", "Equal mean"), rank_labels(x["random"]),
                      rank_labels(x["LODO"]), "Yes" if x["same_order"] == "True" else "No"]
                     for x in ranking]),
           "The [summary](summary.csv) identifies the lowest and highest studies for each "
           "metric. The [paired table](paired.csv) includes differences for each class.",
           "## Per-study and pooled estimates"]
    for s in (*STUDIES, "pooled"):
        a = metrics["centroid"]["LODO"][s]
        out += ["### " + (s if s != "pooled" else "All cells pooled"),
                f'{a["n"]:,} cells include {a["support"][2]:,} reference Endodermis cells '
                f'({a["endodermis_fraction"]:.2%}).',
                md_table(["Model", "Design", *TERMS.values()], paired(metrics, s)),
                md_table(["Class", "Support"] + [f"{m} {d}" for m in MODELS.values()
                                                for d in ("R", "L")],
                         [[c, a["support"][i]] + [fmt(metrics[m][d][s]["f1"][i])
                          for m in MODELS for d in ("random", "LODO")] for i, c in enumerate(CLASSES)]),
                "Class F1 uses R for random and L for LODO."]
    costs = []
    for m, title in MODELS.items():
        items = [r for r in fits if r["model"] == m]
        costs.append([title, len(items), f'{sum(float(r["wall_s"]) for r in items) / 60:.2f}',
                      f'{max(int(r["peak_ram_bytes"]) for r in items) / 2**20:,.1f}'])
    out += ["## Fit costs", md_table(["Model", "Fits", "Worker minutes", "Peak RAM (MiB)"], costs),
            "Times sum independent serial jobs, including process launch and output checks. "
            "Input packet construction, evaluation and report generation are separate.",
            "## Reading the results",
            "The [class table](class.csv) reports support, predicted counts, true positives, "
            "precision, recall and F1. In the [confusion table](confusion.csv) each row is a "
            "reference class. The first six prediction columns are counts. The fraction columns "
            "divide by row support. Macro-F1 averages classes supported in the study.",
            "Each study contributes one pair. Pooled scores give larger studies more influence. "
            "Endodermis average precision uses the uncalibrated class probability from the raw "
            "LogReg decision function or LightGBM raw score vector. Centroid uses Pearson "
            "correlations and has no probability AP. The curves display observed points rounded "
            "to half an SVG unit. AP uses the full unrounded scores.",
            "The [protocol](../../../PROTOCOL.md) uses a shared [scPlantDB reference](../../../data/DATA_SOURCES.md). "
            "The scores measure agreement with these silver labels in a six-class, closed-set task. "
            "Four root-tip or near-tip studies provide limited replication. Neither biological "
            "correctness nor calibration follows from the classification scores. Gate 1 does not "
            "compare temperatures, acceptance thresholds or rejection policies."]
    return "\n\n".join(out) + "\n"


def main():
    ver = json.loads((OUT / "verification.json").read_text(encoding="utf8"))
    manifest = json.loads((LOCAL / "manifest.json").read_text(encoding="utf8"))
    require(ver["manifest"] == digest(LOCAL / "manifest.json") and
            all(digest(OUT / fn) == sha for fn, sha in ver["result_hashes"].items()) and
            digest(LOCAL / "pr.npz") == manifest["arrays"]["pr.npz"], "Stale evidence")
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf8"))
    summary, ranking, fits = map(table, ("summary.csv", "ranking.csv", "fits.csv"))
    page = html_report(metrics, summary, ranking)
    require(page.count('<table class="matrix">') == 30 and page.count("<svg ") == 4 and
            page.count("<polyline ") == 16 and page.count("<details>") == 15,
            "Missing study panel")
    write("classification.html", page)
    write("REPORT.md", markdown(metrics, summary, ranking, fits))
    print("Rendered 4 PR panels, 30 row-normalized matrices and paired classification tables.")


if __name__ == "__main__":
    with serial():
        main()
