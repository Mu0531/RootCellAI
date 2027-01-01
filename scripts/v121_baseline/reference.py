"""Audit all outer inputs, legacy count fields and archived test expression summaries."""
from origin import (ROOT, HERE, PUBLIC, LEGACY, OUT, REG, INVENTORY, base, rows, sha, read, digest,
                    require, now, array_sha, put, csv_data, store, validate, hashes)
import extract

OLD_CTRL = ROOT/"artifacts/controls"
OLD_MAIN = ROOT/"artifacts/ood"
D = OUT/"reference"
FIELDS = ("train", "query", "genes", "mean", "scale")
PANEL = LEGACY/"configs/attribution"
HVG = LEGACY/"results/attribution/hvg.csv"
HIST = LEGACY/"results/neural_models/classification/study.csv"
RANGES = ((.7025,.7111), (.7100,.7238), (.7243,.7371), (.8603,.8820))


def tasks():
    return [f"out{o}" for o in range(4)]


def sources():
    return [HERE/"extract.py", HERE/"original_cpu.py", PUBLIC/"src/baselines_models.py", PUBLIC/"src/runtime.py",
            ROOT/"src/rootcellai/cohort.py", ROOT/"src/rootcellai/controls.py", ROOT/"configs/agi_features.csv",
            LEGACY/"configs/agi_features.csv", *PANEL.glob("*"), HVG, HIST, LEGACY/"results/attribution/top50.csv",
            LEGACY/"results/cohort_audit/v12/folds.csv", LEGACY/"results/cohort_audit/v12/split_SHA256SUMS",
            LEGACY/"results/attribution/enrichment.csv", LEGACY/"results/neural_models/classification/fits.csv",
            OLD_CTRL/"plan/splits.npz", OLD_CTRL/"plan/manifest.json", ROOT/"scripts/prepare_controls.py",
            ROOT/"scripts/reference_splits.py", *(OLD_CTRL/(j+"-full-mlp.npz") for j in tasks())]


def guard(job):
    require(job in tasks() and extract.check()==read(OUT/"port.json"), "Source port")
    require(sha(LEGACY/"src/baselines_models.py")==sha(PUBLIC/"src/baselines_models.py"), "Legacy network")
    require(sha(LEGACY/"configs/agi_features.csv")==sha(ROOT/"configs/agi_features.csv"), "AGI axis")


def panels():
    axis = {r["h5ad_id"]: int(r["agi_col0"]) for r in rows(ROOT/"configs/agi_features.csv")}
    require(len(axis)==32241, "Gene count")
    groups = {}
    for line in (PANEL/"SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        p = PANEL/name
        require(digest(p.read_bytes().replace(b"\r\n",b"\n"))==h, "Changed panel")
        panel = rows(p)
        groups[p.stem] = {axis[r["agi"]] for r in panel}
        require(all(int(r["agi_col0"])==axis[r["agi"]] for r in panel if "agi_col0" in r), "Marker ID")
    require(len(groups["endodermis"])==6 and len(groups["union"])==3873 and
            groups["union"]==groups["organelle"]|groups["ribosome"]|groups["protoplasting"], "Gene panels")
    return axis,groups


def archived(path):
    import numpy as np
    require(sha(path)==read(path.with_suffix(".json"))["sha256"], path)
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def same_inputs(saved, expected):
    import numpy as np
    result = {}
    for k in FIELDS:
        a,b = saved[k],expected[k]
        require(a.dtype==b.dtype and np.array_equal(a,b) and array_sha(a)==array_sha(b),
                "Preprocessing mismatch: "+k)
        result[k]=array_sha(a)
    require(len(set(saved["genes"]))==2000 and (saved["scale"]>0).all(), "HVG/scaler shape")
    return result


def old_ranges(o):
    from rootcellai.cohort import STUDIES
    values = {r["model"]:float(r["lodo_f1"]) for r in rows(HIST) if r["study"]==STUDIES[o]
              and r["model"] in [f"mlp_{s}" for s in range(20261222,20261225)]}
    require(len(values)==3 and (round(min(values.values()),4),round(max(values.values()),4))==RANGES[o],
            "Historical intervals")
    return values


def reduced_features(c, train, exclude):
    """Prune the gene axis before ranking, as done in upstream select_features."""
    import numpy as np
    from rootcellai.controls import ExclusionView
    omit = np.array(sorted(exclude))
    keep = np.setdiff1d(np.arange(32241),omit)
    view = ExclusionView(c,omit)
    vals = np.stack([view.variance(train[c.study[train]==i])[keep] for i in np.unique(c.study[train])])
    rank = np.argsort(np.argsort(-vals,axis=1),axis=1)
    hit = (rank<2000).sum(0)
    med = np.ma.median(np.ma.masked_greater_equal(rank,2000),axis=0).filled(np.inf)
    return np.sort(keep[np.lexsort((-hit,med))[:2000]])


def recompute(c, train, query, saved):
    x,q,state = c.prepare(train,query)
    audit = same_inputs(saved,dict(train=train,query=query,**state))
    audit.update(x=array_sha(x),q=array_sha(q))
    return x,q,audit


def execute(job):
    import numpy as np
    from rootcellai.cohort import Cohort, LABELS, STUDIES
    from rootcellai.controls import partition
    o = int(job[-1])
    study = STUDIES[o]
    if o==0:
        base.main.check_run()
        from prepare_controls import split_data
        regenerated = split_data()
        with np.load(OLD_CTRL/"plan/splits.npz") as archive:
            require(all(np.array_equal(archive[k],v) for k,v in regenerated.items()) and
                    len(regenerated)==len(archive.files)==33, "Split plan")
        raw = (LEGACY/"results/cohort_audit/v12/split_SHA256SUMS").read_text().splitlines()
        for h,k in (s.split() for s in raw[:2]):
            require(read(OLD_CTRL/"plan/manifest.json")["reference_splits"][k[:-4]]==h, k)
    c = Cohort()
    train,query = partition(c,job)
    p = OLD_CTRL/(job+"-full-mlp.npz")
    saved = archived(p)
    require(saved["excluded"].size==0 and len([k for k in saved if k.startswith("weight_")])==16
            and sum(v.size for k,v in saved.items() if k.startswith("weight_"))==596358, "Deviation weights")
    fold = next(r for r in rows(LEGACY/"results/cohort_audit/v12/folds.csv")
                if r["design"]=="LODO" and r["outer"]==study)
    for scope,ix in [("train",train),("validation",query)]:
        require(len(ix)==int(fold[scope+"_n"]) and
                all((c.label[ix]==j).sum()==int(fold[scope+"_"+l]) for j,l in enumerate(LABELS)), scope)
    fit = next(r for r in rows(LEGACY/"results/neural_models/classification/fits.csv")
               if r["design"]=="LODO" and r["outer"]==study and r["seed"]=="20261222")
    require((len(train),len(query))==(int(fit["train_n"]),int(fit["inference_n"])), "Historical fold")
    print(now(),study,"checking complete inputs",len(train),len(query),flush=True)
    x,q,audit = recompute(c,train,query,saved)
    del x
    axis,groups = panels()
    for model in ("logreg","lightgbm"):
        same_inputs(archived(OLD_CTRL/(job+"-full-"+model+".npz")),saved)
    genes = set(saved["genes"])
    lookup = {g:i for i,g in enumerate(saved["genes"])}
    summary = q[c.label[query]==2].mean(0,dtype=float)
    visible = [r for r in rows(LEGACY/"results/attribution/top50.csv") if r["study"]==study]
    delta = max(abs(summary[lookup[axis[r["agi"]]]]-float(r["mean_z_reference_endo"])) for r in visible)
    require(len(visible)>0 and delta<1e-6, "Historical standardized expression: "+str(delta))
    records = [r for r in rows(LEGACY/"results/attribution/enrichment.csv") if r["study"]==study]
    require(len(records)==3, "Expected three marker sets")
    for r in records:
        primary = {axis[v["agi"]] for v in visible if v["model"]==r["model"] and v["ranking"]=="primary"}
        loci = {axis[k] for k in r["loci"].split("|") if k!="NA"}
        require(int(r["N"])==len(genes) and int(r["M"])==len(groups["endodermis"] & genes)
                and len(primary)==int(r["k"]) and len(loci)==int(r["x"])
                and loci==primary & groups["endodermis"], "Historical HVG marker eligibility")
    del q
    new = set(reduced_features(c,train,groups["union"]))
    metrics = {k:len(genes & groups[k]) for k in ("organelle","ribosome","protoplasting","union")}
    metrics.update(removed=metrics["union"],entered=len(new-genes),
                   dropped_non_list=len(genes-new-groups["union"]),new_n=len(new),
                   new_overlap=len(new & groups["union"]))
    expect = [r for r in rows(HVG) if r["design"]=="LODO" and r["outer"]==study]
    print(now(), study, metrics, "visible max difference",delta,flush=True)
    require(len(expect)==3 and all(r["status"]=="done" and r["fold"]==study and
            all(int(r[k])==v for k,v in metrics.items()) for r in expect), "Old HVG movements")
    results = dict(job=job,study=study,train_n=len(train),query_n=len(query),archive_sha256=sha(p),
                   arrays=audit,all_equal=True,hvg=metrics,old_summary_rows=len(expect),
                   standardized_agi=len(set(r["agi"] for r in visible)),standardized_max_abs=delta,
                   legacy_seeds=old_ranges(o), reference_splits=read(OLD_CTRL/"plan/manifest.json")["reference_splits"])
    dest = D/(job+".json")
    store(dest,results)
    return [dest],results


def completed(job):
    require(read(D/(job+".json"))["all_equal"], "Input gate")


def finish():
    values=[]
    for j in tasks():
        d=read(D/(j+".json"))
        values.append(dict(study=d["study"],train_n=d["train_n"],query_n=d["query_n"],exact=d["all_equal"],
                      standardized_agi=d["standardized_agi"],standardized_max_abs=d["standardized_max_abs"],
                      **d["hvg"],**{k+"_sha256":v for k,v in d["arrays"].items()}))
    put(D/"alignment.csv",csv_data(values))
