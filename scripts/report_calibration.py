"""Build English reliability tables and a self-contained, local figure viewer."""
from collections import defaultdict
import csv
import io
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np

from run_calibration import STAGES, location, stage_record
from src.baselines_inputs import AUDIT, rows
from src.calibration_common import (CLASSES, ENS, MODELS, SINGLE_SEED_MLP, REPORT, RUN, STATES, STUDIES, checked,
                              CPU, index)
from src.records import now, read_json, save
from src.runtime import digest, require
from src.tasks import resources, serial

HIGH = {"risk", "nll", "brier", "ece", "aurc", "deviation", "rejection", "relative_rejection"}
LOW = {"c", "coverage", "C_endo", "R_endo", "gap", "recall"}
IDENTITY = ("study", "model", "state", "policy", "label", "comparison")
NAMES = {"U": "Uncalibrated", "A": "In-domain TS", "B": "Inner-LODO TS"}
COLORS = ("#66748a", "#b34a1b", "#007b6a")


def values(row):
    return {k: v for k, v in row.items() if not isinstance(v, (dict, list))}


def study_tables(h, result, outside, flow):
    tables = defaultdict(list)
    for m in MODELS:
        rep = result[m]
        for state in STATES:
            ctx = dict(study=h, model=m, state=state)
            cal = rep["calibration"][state]
            tables["calibration"].append(dict(ctx, **values(cal)))
            for i, b in enumerate(cal["bins"]):
                tables["bins"].append(dict(ctx, bin=i, left=i/15, right=(i+1)/15, **b))
            for i, row in enumerate(cal.get("classes", [])):
                tables["thresholds"].append(dict(ctx, label=CLASSES[i], **row))
            tables["outside"].append(dict(ctx, T=cal["T"], tau=cal["tau"], **outside[m][state]))
        for policy, states in rep["policies"].items():
            for state, data in states.items():
                ctx = dict(study=h, model=m, state=state, policy=policy)
                tables["selective"].append(dict(ctx, **values(data)))
                for label, row in zip(CLASSES, data["classes"], strict=True):
                    tables["classes"].append(dict(ctx, label=label, **row))
                n, a = data["n"], data["accepted"]
                require(n == int(flow["closed"]), "Flow denominator")
                source = int(flow["source_unique_keys"])
                stages = {k: int(flow[k]) for k in ("wt_background_keys", "conflict_keys",
                           "matched_retained", "qc_failed", "qc_pass", "outside_closed")}
                tables["reach"].append(dict(ctx, source=source, wt_loss=source-stages["wt_background_keys"],
                       **stages, closed=n, rejected=n-a, accepted=a, inclusion=n/source if source else None,
                       conditional=a/n, product=a/source if source else None))
        for policy, change in rep["switches"].items():
            row = dict(study=h, model=m, policy=policy, both=change["both"], neither=change["neither"])
            for group in ("incoming", "outgoing"):
                row.update({group+"_"+k: v for k, v in change[group].items()})
            for metric in ("delta_risk", "delta_C", "delta_R"):
                row[metric] = change.get(metric)
            tables["switches"].append(row)
    return tables


def contrasts(data):
    lookup = {(r["study"], r["model"], r["state"], r.get("policy", ""), r.get("label","")): r
              for r in data}
    out = []
    for (h, model, state, policy, label), r in lookup.items():
        targets = []
        if state == "B" and policy != "by_class":
            targets.append(("B_minus_A", (h, model, "A", policy, label)))
        if model == ENS:
            targets.append(("ensemble_minus_single_seed", (h, SINGLE_SEED_MLP, state, policy, label)))
        if policy == "by_class":
            targets.append(("by_class_minus_global", (h, model, "B", "locked", label)))
        for comparison, k in targets:
            base = lookup[k]
            row = {i: r[i] for i in IDENTITY if i in r}
            row["comparison"] = comparison
            for col, v in r.items():
                if col not in IDENTITY and col not in ("boundary", "fallback", "T", "tau"):
                    row[col] = None if v is None or base[col] is None else v - base[col]
            out.append(row)
    return out


def distribution(pairs, metric):
    valid = [(h, x) for h, x in pairs if x is not None]
    xs = [x for _, x in valid]
    lo, hi = (min(xs), max(xs)) if xs else (None, None)
    def who(v):
        return "|".join(h for h, x in valid if x == v) or None
    low_id, high_id = who(lo), who(hi)
    return dict(valid_k=len(xs), mean=statistics.mean(xs) if xs else None,
                sample_sd=statistics.stdev(xs) if len(xs) > 1 else None,
                minimum=lo, maximum=hi, span=hi-lo if xs else None,
                min_study=low_id, max_study=high_id,
                worst=high_id if metric in HIGH else low_id if metric in LOW else None,
                positive=sum(x > 0 for x in xs), zero=xs.count(0), negative=sum(x < 0 for x in xs))


def summaries(tables):
    results = []
    for name, data in tables.items():
        if name in ("bins", "reach"):
            continue
        grouped = defaultdict(list)
        for row in data:
            ctx = tuple((k, row[k]) for k in IDENTITY if k in row and k != "study")
            for col, x in row.items():
                if col in IDENTITY or col in ("fallback", "boundary"):
                    continue
                grouped[ctx, col].append((row["study"], x))
        for (ctx, col), pairs in grouped.items():
            require(tuple(h for h, x in pairs) == STUDIES, "Study alignment")
            row = dict(table=name, model="", state="", policy="", label="", comparison="")
            row.update(ctx)
            row.update(metric=col, **distribution(pairs, col))
            results.append(row)
    return results


def audit_summary(tables, summary):
    # Rebuild the group index independently and compare every reported mean, SD and range.
    idx = defaultdict(dict)
    def ident(name, row, metric):
        return (name, *(row.get(k, "") for k in IDENTITY[1:]), metric)
    for name, data in tables.items():
        if name in ("bins", "reach"):
            continue
        for row in data:
            for col in set(row)-set(IDENTITY)-{"fallback", "boundary"}:
                idx[ident(name, row, col)][row["study"]] = row[col]
    for stat in summary:
        d = idx.pop(ident(stat["table"], stat, stat["metric"]))
        valid = {k: v for k, v in d.items() if v is not None}
        x = np.array(list(valid.values()), float)
        require(set(d) == set(STUDIES) and len(x) == stat["valid_k"], "Summary sample")
        for field, fn in (("mean", np.mean), ("minimum", np.min), ("maximum", np.max),
                          ("span", np.ptp), ("sample_sd", lambda v: np.std(v, ddof=1))):
            if len(x) < (2 if field == "sample_sd" else 1):
                require(stat[field] is None, "Summary NA")
            else:
                require(np.isclose(fn(x), stat[field], atol=1e-6, rtol=1e-5), "Summary statistic")
        for field, fn in (("min_study", min), ("max_study", max)):
            names = "|".join(h for h in valid if valid[h] == fn(valid.values())) or None
            require(stat[field] == names, "Summary extrema")
    require(not idx, "Summary completeness")


def put(name, content):
    path = REPORT/name
    tmp = path.with_suffix(path.suffix+".part")
    tmp.write_text(content, encoding="utf8", newline="\n")
    require(tmp.read_text(encoding="utf8") == content, "Write check")
    os.replace(tmp, path)
    return digest(path)


def emit_csv(name, data):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        require(row.keys() == data[0].keys(), "Inconsistent columns")
        writer.writerow({k: v if v is not None else "NA" for k, v in row.items()})
    text = f.getvalue()
    for a, b in zip(csv.DictReader(io.StringIO(text)), data, strict=True):
        require(all(a[k] == ("NA" if v is None else str(v)) for k, v in b.items()), "CSV replay")
    return put(name+".csv", text)


def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:.4f}"


def figure(rep, curve, risk):
    def xy(x, y):
        return f"{48+372*x:.2f},{246-216*y:.2f}"
    xlabel, ylabel = ("Coverage", "Selective risk") if risk else ("Mean MSP", "Accuracy")
    pieces = [f'<svg viewBox="0 0 448 294" role="img" aria-label="{ylabel} by {xlabel}">',
              f'<text x="48" y="16" class="title">{ylabel}</text>',
              f'<text x="234" y="290" text-anchor="middle">{xlabel}</text>']
    for j in range(6):
        x, y = 48+j*74.4, 246-j*43.2
        pieces += [f'<path d="M48 {y}H420 M{x} 30V246" stroke="#dce6e5"/>',
                   f'<text x="39" y="{y+4}" text-anchor="end">{j/5:.1f}</text>',
                   f'<text x="{x}" y="263" text-anchor="middle">{j/5:.1f}</text>']
    if not risk:
        pieces.append('<path d="M48 246L420 30" stroke="#95a3ab" stroke-dasharray="4 4"/>')
    for state, color in zip(STATES, COLORS):
        if risk:
            # Draw every distinct score group. Coalesce coincident screen coordinates.
            points = np.round(curve[state][:, 3:5]*[372, -216]+[48, 246], 1)
            points = points[np.r_[True, (np.diff(points, axis=0) != 0).any(1)]]
            line = " ".join(f"{x},{y}" for x, y in points)
        else:
            dots = []
            for i, b in enumerate(rep["calibration"][state]["bins"]):
                if b["n"]:
                    pt = xy(b["confidence"], b["accuracy"])
                    dots.append(pt)
                    x, y = pt.split(",")
                    pieces.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}">'
                                  f'<title>{state} bin {i+1}, n={b["n"]}</title></circle>')
            line = " ".join(dots)
        pieces.append(f'<polyline points="{line}" stroke="{color}" fill="none" stroke-width="1.6"/>')
    return "".join(pieces)+"</svg>"


def html_page(cards):
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Calibration · Reliability</title>
<style>body{margin:0;background:#f1f5f4;color:#153434;font:15px/1.5 system-ui}
main{max-width:1110px;margin:auto;padding:24px}h1{font-size:32px;margin:8px 0}h2{margin:6px 0}
nav{position:sticky;top:0;background:#f1f5f4;padding:12px 0;z-index:1}
a{color:#006958}button{background:white;border:1px solid #9ab5ad;border-radius:6px;padding:8px 12px;
cursor:pointer;margin:3px}button[aria-pressed=true]{background:#124a40;color:white}
article{background:white;border:1px solid #dce6e5;padding:18px;margin-bottom:18px;border-radius:12px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px}svg{width:100%;font-size:12px;fill:#425959}
.title{font-weight:bold;font-size:14px}table{width:100%;font:14px/1.45 system-ui;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #e5eceb;padding:6px}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto}small{letter-spacing:1px} @media(max-width:760px){.charts{grid-template-columns:1fr}}
</style><main><small>ROOTCELLAI &nbsp; / &nbsp; CALIBRATION &nbsp; / &nbsp; K = 4</small>
<h1>Calibration and selective prediction</h1>
<p>Each view holds out one study. The table uses the training-locked threshold. Curves show all
distinct thresholds. Hover over reliability points for bin counts. Errors refer to scPlantDB silver labels.</p>
<nav>""" + "".join(f'<button onclick="pick(this)" aria-pressed="false">{h}</button>' for h in STUDIES) + """
<a href="bins.csv">Bin counts</a> · <a href="summary.csv">Study summaries</a></nav>""" + "".join(cards) + """
</main><script>function pick(b){document.querySelectorAll('button').forEach(x=>x.setAttribute(
'aria-pressed',x===b));document.querySelectorAll('article').forEach(x=>x.hidden=x.dataset.study!==b.textContent)}
pick(document.querySelector('button'))</script></html>
"""


def card(h, m, rep, z):
    curve = {s: z[m+"_"+s+"_curve"] for s in STATES}
    cols = ["T", "tau", "nll", "brier", "ece", "aurc", "accepted", "c", "deviation", "risk",
            "C_endo", "gap", "R_endo"]
    parts = [f'<article data-study="{h}"><h2>{h} · {m}</h2><div class="charts">',
             figure(rep, curve, False), figure(rep, curve, True),
             '</div><div class="scroll"><table><tr><th>State</th>']
    parts.extend(f"<th>{k}</th>" for k in cols)
    parts.append("</tr>")
    for s, color in zip(STATES, COLORS):
        numbers = {**rep["calibration"][s], **rep["policies"]["locked"][s]}
        parts.append(f'<tr><td style="color:{color}"><b>{s} · {NAMES[s]}</b></td>')
        parts.extend(f"<td>{fmt(numbers[k])}</td>" for k in cols)
        parts.append("</tr>")
    return "".join(parts)+"</table></div></article>"


def markdown(tables, stats):
    lines = ["# Transfer of locked acceptance thresholds across four root studies", "",
             "**Calibration · LODO · protocol v1.2.1**", "",
             "The primary comparison is the single-seed MLP (20261222), paired B minus A. "
             "Smaller absolute deviation means closer transfer to 90%. A negative gap means lower "
             "coverage of reference Endodermis than of the full closed set. A positive change in "
             "the signed gap moves it upward, with no guarantee of a smaller absolute gap.", "",
             "[Reliability and risk–coverage plots](reliability.html) · "
             "[Study results](selective.csv) · [All paired changes](selective_changes.csv) · "
             "[Means, sample SD, range, direction and extremes](summary.csv)", "",
             "## Primary paired results", "",
             "| Study | A deviation | B deviation | Change | A gap | B gap | Change |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    base = [r for r in tables["selective"] if r["model"] == SINGLE_SEED_MLP and r["policy"] == "locked"]
    matrix = []
    for h in STUDIES:
        pair = {r["state"]: r for r in base if r["study"] == h}
        row = []
        for k in ("deviation", "gap"):
            a, b = pair["A"][k], pair["B"][k]
            row.extend([a, b, b-a])
        matrix.append(row)
        lines.append("| "+h+" | "+" | ".join(map(fmt, row))+" |")
    for name, fn in [("Equal mean", statistics.mean), ("Sample SD", statistics.stdev),
                     ("Minimum", min), ("Maximum", max)]:
        lines.append("| "+name+" | "+" | ".join(fmt(fn(v)) for v in zip(*matrix))+" |")
    lines.extend(["", "## Four-study equal means", "",
                  "U uses unscaled B predictions. A uses in-domain out-of-fold predictions. "
                  "B uses inner-LODO predictions. Each state transfers its own training threshold. "
                  "Only the retrospective budgets use the test ranking.", "",
                  "| Model | State | T | τ | NLL | Brier | ECE | AURC | c | Deviation | Risk | C_endo | Gap | R_endo |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for model in MODELS:
        for state in STATES:
            vals = {r["metric"]: r["mean"] for r in stats if r["model"] == model and
                    r["state"] == state and (r["table"] == "calibration" or
                    (r["table"] == "selective" and r["policy"] == "locked"))}
            fields = "T tau nll brier ece aurc c deviation risk C_endo gap R_endo".split()
            lines.append(f"| {model} | {state} | "+" | ".join(fmt(vals[k]) for k in fields)+" |")
    boundary = [f'{r["model"]} {r["study"]} {r["state"]} ({r["T"]})'
                for r in tables["calibration"] if r["boundary"]]
    lines.extend(["", "Boundary temperatures occurred in "+", ".join(boundary)+"." if boundary else
                  "No fitted temperature reached a bound.", "",
                  "## Reading the evidence", "",
                  "- [Calibration](calibration.csv) covers all 52,384 closed-set cells. "
                  "[NLL changes](calibration_changes.csv) use all cells in each study. "
                  "[Bins](bins.csv) include empty bins. The local traces retain thresholds, "
                  "accepted counts, errors, coverage and risk at each distinct score in that order.",
                  "- [Locked transfer](locked.csv), [MSP ≥ 0.80](fixed80.csv), retrospective "
                  "[90%](budget90.csv) and [80%](budget80.csv) use all three states. "
                  "[B by predicted class](by_class.csv) uses [these cutoffs](thresholds.csv). "
                  "See [class results](classes.csv), [class changes](classes_changes.csv), "
                  "[switches](switches.csv) and [source-to-acceptance accounting](reach.csv).",
                  "- Coverage and effective recall divide by all reference cells in the class. "
                  "Selective risk divides by accepted cells. Undefined ratios are NA. "
                  "The lower bound uses actual coverage and class prevalence. Relative rejection "
                  "and gap describe the same disparity. Uniform random acceptance is analytical.",
                  "- Compare mlp_ens with mlp_20261222 at matching states using ensemble_minus_single_seed "
                  "in the change tables. The ensemble averages the three uncalibrated member "
                  "distributions before applying its own temperature to log probabilities floored at 1e-12.",
                  "- [Outside supplement](outside.csv) covers 7,940 additional cells scored only "
                  "by their study's held-out models after locking. Its denominator is separate. "
                  "Automatic acceptance alone cannot establish correct annotation of these cells.",
                  "- [Summary](summary.csv) reports the valid study count, sample SD, extremes and "
                  "all tied worst studies. Positive, zero and negative counts describe signs. "
                  "For quantities without a preferred direction use both extrema. The main "
                  "interpretation concerns the two prespecified endpoints, with other comparisons secondary.",
                  "- [Training sizes](../cohort_audit/v12/training_sizes.csv), [fold support](../cohort_audit/v12/folds.csv) "
                  "and [composition](../cohort_audit/v12/composition.csv) document the matched A/B capacities. "
                  "The source studies contributing to training still differ between designs.",
                  "", "## Scope", "",
                  "K = 4 paired studies. Cells and seeds do not increase K. The measurements describe "
                  "agreement with scPlantDB silver labels. Reannotation errors, the root-tip sampling "
                  "frame, protoplast selection and depth-related deduplication in SRP235541 limit "
                  "interpretation. Heavily suberized cells may be absent. Only one study met the "
                  "[subgroup support rule](../cohort_audit/v12/subgroup.csv), so no subgroup comparison was made.",
                  "", "[Analysis guide](../../ANALYSIS.md) · "
                  "[Independent replay](verification.json) · [Task records](tasks.csv)", ""])
    return "\n".join(lines)


def main():
    resources(False)
    start = now()
    stage_info = {s: stage_record(s) for s in STAGES}
    for j, s in enumerate(STAGES):
        require(stage_info[s]["prior"] == {k: digest(RUN/k/"index.json") for k in STAGES[:j]},
                "Inconsistent stages")
    evidence = index(CPU)["inputs"]
    hashes = read_json(checked(AUDIT/"preflight.json", evidence["preflight"]))["sha256"]
    flow = {r["study"]: r for r in rows(checked(AUDIT/"flow.csv", hashes["results/cohort_audit/v12/flow.csv"]))}
    tables, cards, tasks, checks = defaultdict(list), [], [], []
    for h in STUDIES:
        checks.append(read_json(location("verify", h)/"result.json"))
        result = read_json(location("evaluate", h)/"result.json")
        outside = read_json(location("outside", h)/"result.json")
        for name, data in study_tables(h, result, outside, flow[h]).items():
            tables[name].extend(data)
        with np.load(location("evaluate", h)/"trace.npz") as z:
            cards.extend(card(h, m, result[m], z) for m in MODELS)
        for stage in STAGES:
            r = read_json(location(stage, h)/"complete.json")
            tasks.append(dict(stage=stage, study=h, **{k: r[k] for k in
                ("id", "attempt", "start", "end", "worker_s", "peak_ram", "peak_vram", "reserved")}))
    for name in ("calibration", "selective", "classes", "outside"):
        tables[name+"_changes"] = contrasts(tables[name])
    stats = summaries(tables)
    audit_summary(tables, stats)
    for policy in ("locked", "fixed80", "budget90", "budget80", "by_class"):
        tables[policy] = [r for r in tables["selective"] if r["policy"] == policy]
    tables.update(summary=stats, tasks=tasks)
    outputs = {name+".csv": emit_csv(name, data) for name, data in tables.items()}
    page = html_page(cards)
    require(page.count("<svg ") == 32 and page.count("<polyline ") == 96, "Plot count")
    outputs["reliability.html"] = put("reliability.html", page)
    outputs["REPORT.md"] = put("REPORT.md", markdown(tables, stats))
    counts = {name: len(data) for name, data in tables.items()}
    report = dict(studies=checks, tables=counts, summary_replay=True, plots=32,
                  atol=1e-6, rtol=1e-5, stages={s: digest(RUN/s/"index.json") for s in STAGES},
                  revision=stage_info["verify"]["revision"], start=start, end=now(),
                  command=sys.orig_argv, outputs=outputs)
    save(REPORT/"verification.json", report)
    for name, sha in outputs.items():
        checked(REPORT/name, sha)
    print("Verified", counts, "32 panels")


if __name__ == "__main__":
    with serial():
        main()
