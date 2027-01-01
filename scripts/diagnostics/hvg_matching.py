"""Materialize and authenticate training-only matched controls for the approved amendment."""
from pathlib import Path
from itertools import combinations
import csv
import platform
import sys

from guard import ROOT, OLD, PRE, frozen, verify_all, read, require, save_json, sha, now, exclusive
from strata import TrainingStrata, digest, TARGET
from rootcellai import controls as cc
import numpy as np

HERE = Path(__file__).resolve().parent
DIR = ROOT / "artifacts/controls_hvg"
PLAN = DIR / "plan"
FITS, STATE, ID = DIR/"fits", DIR/"state.json", DIR/"identity.json"
MAN = PLAN / "manifest.json"
A1 = ROOT / "artifacts/registration/hvg-amendment.txt"
A1_SHA = "664ede9d8247605a79a799523a0b2af0be1cd24636a491b6baaa3673742017dd"
AUDIT_SHA = "716e0472e466fb44fe58bb55b2fa29f9b54bdd30e1405eafe95c0da6bbc12963"
AXIS = ROOT/"configs/agi_features.csv"
SEEDS = (20261222,20261223,20261224)


def jobs():
    for rep in range(10):
        for fold in cc.OUTER:
            for model in cc.MODELS:
                yield [fold, f"DH{rep:02d}", model, SEEDS[0]]
    for seed in SEEDS[1:]:
        for fold in cc.OUTER:
            for panel in ("full", "D"):
                yield [fold, panel, "mlp", seed]


def stem(task):
    return "-".join(map(str,task))


def source():
    require(sha(A1) == A1_SHA and sha(PRE/"audit.json") == AUDIT_SHA, "Approval or preflight changed")
    audit = read(PRE/"audit.json")
    require(frozen() == audit["archive"], "Historic runtime")
    for name, val in audit["checksums"].items():
        require(sha(PRE/name)==val, name)
    for name,val in audit["code"].items():
        require(sha(HERE/name)==val, name)
    with (PRE/"dry_run.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    require(len(rows)==40,"Preflight draws")
    return {(r["fold"],r["draw"]):r["gene_index_sha256"] for r in rows}


def signature():
    return dict(archive=frozen(), approval=sha(A1), preflight=sha(PRE/"audit.json"),
                plan=sha(MAN), scripts={n:sha(HERE/n) for n in
                ("guard.py","strata.py","hvg_matching.py","run_hvg.py")},
                package_lock=sha(ROOT/"configs/core-cpu.txt"), python=platform.python_version(),
                executable=sha(Path(sys.executable)), axis=sha(AXIS),
                device="cpu", preprocess_threads=1, threads=dict(mlp=4,logreg=4,lightgbm=8),
                priority="AboveNormal", workers=1, prefetch=0, interop=1, seeds=list(SEEDS),
                rss_gib=4, reserve_gib=2, free_disk_gib=15)


def check_identity():
    require(sha(A1)==A1_SHA and sha(PRE/"audit.json")==AUDIT_SHA, "Approval")
    require(signature()==read(ID), "Pinned configuration changed")
    plan = read(MAN)
    require(plan["tasks"]==list(jobs()) and plan["approval"] == A1_SHA, "Unexpected tasks")
    for n,v in plan["files"].items():
        require(sha(PLAN/n)==v,n)
    return sha(ID)


def exclusions(fold, panel):
    if panel in ("full","D"):
        return cc.deletion_indices(fold,panel)
    with np.load(PLAN/"exclusions.npz",allow_pickle=False) as z:
        return z[f"{fold}_{panel}"]


def validate():
    check_identity()
    ref = source()
    tasks = list(jobs())
    require(len(tasks)==len({stem(t) for t in tasks})==136,"Task count")
    for i,fold in enumerate(cc.OUTER):
        st = TrainingStrata(i)
        for j in range(10):
            p = f"DH{j:02d}"
            g = exclusions(fold,p)
            st.validate(g)
            require(digest(g)==ref[fold,p] and np.array_equal(g,st.draw(j)), (fold,p))
    print("Verified 40 panels, 120 matched fits and 16 seed fits", sha(ID),flush=True)


def materialize():
    archive = verify_all()
    ref = source()
    if ID.exists():
        validate()
        return
    require(not MAN.exists() and not FITS.exists(),"Review unsealed plan")
    PLAN.mkdir(parents=True, exist_ok=True)
    with AXIS.open() as fp:
        names = [r["h5ad_id"] for r in csv.DictReader(fp)]
    require(len(set(names))==len(names)==cc.GENES,"AGI axis")
    draws, seeds = {}, {}
    with (PLAN/"genes.csv").open("x",newline="",encoding="utf-8") as g, \
            (PLAN/"overlap.csv").open("x",newline="",encoding="utf-8") as ol:
        out, overlap = csv.writer(g,lineterminator="\n"),csv.writer(ol,lineterminator="\n")
        out.writerow(["fold","panel","agi_col0","agi","original_hvg","bin","stratum"])
        overlap.writerow(["fold","hvg","first_bin","last_bin","need","avail","pairs",
                          "mean_fraction","min_fraction","max_fraction"])
        for i,fold in enumerate(cc.OUTER):
            st = TrainingStrata(i)
            groups = []
            for j in range(10):
                panel = f"DH{j:02d}"
                key = f"{fold}_{panel}"
                genes = st.draw(j)
                require(digest(genes)==ref[fold,panel],key)
                draws[key],seeds[key] = genes,st.seed(j)
                groups.append(genes)
                out.writerows((fold,panel,int(x),names[x],int(st.hvg[x]),st.bins[x],st.group[x])
                              for x in genes)
            for k,(n,pool) in enumerate(st.strata):
                if not n:
                    continue
                sets = [set(x[st.group[x]==k]) for x in groups]
                v = [len(a&b)/n for a,b in combinations(sets,2)]
                overlap.writerow([fold,int(st.hvg[pool[0]]),min(st.bins[pool]),max(st.bins[pool]),
                                  n,len(pool),len(v),np.mean(v),min(v),max(v)])
    with (PLAN/"exclusions.npz").open("xb") as fp:
        np.savez(fp,**draws)
    files = {name:sha(PLAN/name) for name in ("exclusions.npz","genes.csv","overlap.csv")}
    baseline = {f"{s}-{p}-{m}":sha(OLD/f"{s}-{p}-{m}.npz") for s in cc.OUTER
                for p in ("full","D") for m in cc.MODELS}
    save_json(MAN,dict(created=now(),approval=A1_SHA,preflight=AUDIT_SHA,archive=archive,
                 files=files,tasks=list(jobs()),targets=TARGET,draw_seeds=seeds,paired_inputs=baseline))
    FITS.mkdir()
    (DIR/"logs").mkdir()
    save_json(ID,signature())
    save_json(STATE,dict(status="ready",time=now(),done=0,total=136,active=None,worker=None))
    validate()


if __name__=="__main__":
    if sys.argv[1:]==["--seal"]:
        with exclusive():
            materialize()
    elif sys.argv[1:]==["--verify"]:
        validate()
    else:
        raise SystemExit("Use --seal or --verify")
