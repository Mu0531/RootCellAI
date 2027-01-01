"""Recompute outer scores, quantify perturbations and validate matched draws without fitting."""
from pathlib import Path
from statistics import fmean, stdev
import csv
import io
import json
import sys

from guard import OLD, PRE, ROOT, verify_all, now, save_json, read, sha, require
from strata import TrainingStrata, digest, TARGET
from rootcellai import controls as cc
from rootcellai.cohort import LABELS, STUDIES
from sklearn.metrics import f1_score
import numpy as np

HERE = Path(__file__).resolve().parent
EVAL = ROOT/"artifacts/evaluation/controls"
METRICS = ("macro_f1", *LABELS)
PANELS = ("full", "B", "C", "D", *(f"{p}{r:02d}" for p in "BCD" for r in range(10)))


def csv_bytes(rows):
    fp = io.StringIO()
    w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return fp.getvalue().encode("utf-8")


def rows_at(path):
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def scores(y, z):
    require(z.shape == (len(y),6) and np.isfinite(z).all(), "Invalid logits")
    pred = z.argmax(1)
    f1 = f1_score(y, pred, labels=np.arange(6), average=None, zero_division=0)
    return dict(zip(METRICS, [float(f1.mean()), *f1.tolist()], strict=True))


def outer_predictions():
    audit = read(EVAL/"audit.json")
    require(sha(ROOT/"scripts/summarize_controls.py") == audit["source"] and
            sha(OLD/"identity.json") == audit["identity"], "Previous summary provenance")
    for f, v in audit["outputs"].items():
        require(sha(EVAL/f) == v, f)
    prior = {(r["study"],r["panel"],r["model"]):r for r in rows_at(EVAL/"outer_scores.csv")}
    cohort = cc.Cohort()
    data, effects = {}, []
    for i, split in enumerate(cc.OUTER):
        tr, q = cc.partition(cohort,split)
        for panel in PANELS:
            exc = cc.deletion_indices(split,panel)
            for m in cc.MODELS:
                name = f"{split}-{panel}-{m}"
                with np.load(OLD/(name+".npz"), allow_pickle=False) as f:
                    require(all(np.array_equal(f[k],arr) for k,arr in
                                [("train",tr), ("query",q), ("excluded",exc)]), name)
                    if m == "mlp":
                        genes, mean, scale = (f[k] for k in ("genes","mean","scale"))
                        require(len(genes) == len(np.unique(genes)) == 2000 and
                                not np.intersect1d(genes,exc).size, name)
                        if panel == "full":
                            original = genes
                        hits = len(np.intersect1d(original,exc))
                        lost = len(np.setdiff1d(original,genes))
                        require(lost >= hits, name)
                        effects.append(dict(fold=split,study=STUDIES[i],panel=panel,
                                       deleted=len(exc),direct_hits=hits,hvg_replaced=lost,
                                       indirect_replacements=lost-hits))
                    else:
                        require(all(np.array_equal(f[k],arr) for k,arr in
                                    [("genes",genes),("mean",mean),("scale",scale)]), name)
                    metrics = scores(cohort.label[q], f["logits"])
                    expected = prior[STUDIES[i],panel,m]
                    require(all(abs(metrics[k]-float(expected[k])) < 1e-14 for k in METRICS), name)
                    data[split,panel,m] = metrics
    require(len(data) == len(prior) == 408 and len(effects) == 136, "Outer row count")
    return data, effects


def blank(data):
    by_study, draws, summary = [], [], []
    for m in cc.MODELS:
        for k in METRICS:
            delta = {}
            for p in ("D", *(f"B{j:02d}" for j in range(10))):
                values = []
                for i, s in enumerate(cc.OUTER):
                    base, score = data[s,"full",m][k], data[s,p,m][k]
                    values.append(100*(score-base))
                    by_study.append(dict(model=m,metric=k,panel=p,fold=s,study=STUDIES[i],
                                         full=base,score=score,delta_pp=values[-1]))
                delta[p] = fmean(values)
                draws.append(dict(model=m,metric=k,panel=p,delta_pp=delta[p],
                                  **dict(zip(cc.OUTER,values))))
            d = delta.pop("D")
            vals = list(delta.values())
            pos = "below" if d < min(vals) else "above" if d > max(vals) else "inside"
            summary.append(dict(model=m, metric=k, B_mean_pp=fmean(vals), B_sd_pp=stdev(vals),
                     B_min_pp=min(vals), B_max_pp=max(vals), D_pp=d, position=pos,
                     below_D=sum(x<d for x in vals), equal_D=sum(x==d for x in vals),
                     above_D=sum(x>d for x in vals)))
    require(len(by_study) == 924 and len(draws) == 231 and len(summary) == 21, "Noise table")
    return by_study, draws, summary


def feasibility():
    counts, merges, trials = [], [], []
    for i, s in enumerate(cc.OUTER):
        st = TrainingStrata(i)
        counts += st.counts
        merges += st.merges
        for j in range(10):
            g = st.draw(j)
            require(np.array_equal(g, st.draw(j)), "Non-reproducible sample")
            a, d = g[st.hvg[g]], st.d[st.hvg[st.d]]
            trials.append(dict(fold=s,draw=f"DH{j:02d}",seed=json.dumps(st.seed(j)),
                    size=len(g), unique=len(np.unique(g)), overlap=int((~st.allowed[g]).sum()),
                    hvg=int(st.hvg[g].sum()),non_hvg=int((~st.hvg[g]).sum()),
                    hvg19=int((st.bins[a]==19).sum()),hvg20=int((st.bins[a]==20).sum()),
                    target19=int((st.bins[d]==19).sum()),target20=int((st.bins[d]==20).sum()),
                    gene_index_sha256=digest(g)))
    require(len({t["gene_index_sha256"] for t in trials}) == 40, "Duplicate panels")
    require(len(counts) == 168, "Strata")
    return counts, merges, trials


def impact_summary(effects):
    out = []
    for fold in (*cc.OUTER, "all"):
        for p in "BCD":
            for rand in (False, True):
                sub = [r for r in effects if (r["fold"] == fold or fold == "all")
                       and r["panel"].startswith(p) and (len(r["panel"]) == 3) == rand]
                row = dict(fold=fold,group=p+("00-09" if rand else ""),n=len(sub))
                for k in ("direct_hits","hvg_replaced","indirect_replacements"):
                    v = [r[k] for r in sub]
                    row.update({k+"_mean":fmean(v), k+"_min":min(v), k+"_max":max(v)})
                out.append(row)
    return out


def check_replays(meta):
    d = PRE / "replay"
    state = read(d/"state.json")
    require(state["status"] == "verified" and state["count"] == 6, "Replay incomplete")
    rows = []
    for name, val in sorted(state["results"].items()):
        r = read(d/name)
        require(val == sha(d/name) and r["pass"] and r["archive"] == meta and
                r["log_sha256"] == sha(d/r["log"]) and
                all(sha(HERE/k) == v for k,v in r["code"].items()), "Replay provenance")
        for a in r["rows"]:
            old = read(OLD/("-".join(a["task"])+".json"))
            require(a["archived_sha256"] == old["sha256"] and
                    a["original_logits_sha256"] == a["replay_logits_sha256"] and
                    all(a["arrays_identical"].values()) and
                    a["logits_max_abs"] == a["argmax_changes"] == 0, "Replay comparison")
            rows.append(dict(fit=a["number"], task="-".join(a["task"]), archive=a["original_threads"],
                             replay=a["threads"], n=a["shape"][0], classes=a["shape"][1],
                             arrays=a["array_count"], max_abs=a["logits_max_abs"],
                             changed=a["argmax_changes"], logits_sha256=a["replay_logits_sha256"]))
    require([r["fit"] for r in rows] == [1,2,3,43,44,45], "Replay scope")
    return rows


def main(verify):
    meta = verify_all()
    data, effects = outer_predictions()
    by_study, draws, summary = blank(data)
    counts, merges, trials = feasibility()
    impact = impact_summary(effects)
    replays = check_replays(meta)
    tables = dict(noise_by_study=by_study,noise_draws=draws,noise=summary,
                  hvg_impact=effects,hvg_summary=impact,bins=counts,merges=merges,
                  dry_run=trials,replay_summary=replays)
    manifest = PRE/"audit.json"
    proofs = {p.name:sha(p) for p in (Path(__file__), HERE/"strata.py", HERE/"guard.py", HERE/"replay.py")}
    info = dict(archive=meta, code=proofs, replay=sha(PRE/"replay/state.json"),
                verified_ood=288, verified_controls=756, verified_outer=len(data),
                evaluated={k:len(v) for k,v in tables.items()}, checksums={})
    for name, rows in tables.items():
        p = PRE/(name+".csv")
        content = csv_bytes(rows)
        if p.exists() or verify:
            require(p.read_bytes() == content, "Mismatch: "+name)
        else:
            p.write_bytes(content)
        info["checksums"][p.name] = sha(p)
    if verify or manifest.exists():
        recorded = read(manifest)
        recorded.pop("time")
        require(recorded == info, "Audit manifest changed")
    else:
        save_json(manifest, dict(time=now(),**info))
    print(now(), "Checks passed", info["evaluated"])
    for r in summary:
        print(r["model"], r["metric"], *(f"{r[k]:+.5f}" for k in
              ("B_mean_pp","B_sd_pp","B_min_pp","B_max_pp","D_pp")), r["position"])
    print("Merges", merges)
    for x in impact[-6:]:
        print(x)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--verify"]), "Unexpected arguments")
    main("--verify" in sys.argv)
