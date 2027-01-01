"""Descriptive routing of accepted unknowns and depth controls, with no new fitted thresholds."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import sys

from guard import ROOT,OUT,require,sha,read,exclusive
from outputs import HERE,read_csv,verify,publish,grid_means,groups
from ood_cache import CACHE,IDENT,original,cache_files,STUDIES,LABELS,Cohort,verify_cache
from ood_tables import DEST as SUMMARY,MODELS
from leaf_audit import (CHECK,GENES,TYPES,SAMPLES,MATRIX,axes,blocks)
from scoring import probabilities,point
from rootcellai.uncertainty.selection import acceptance_weights
from scipy.stats import spearmanr
from scipy.sparse import vstack
import numpy as np
import h5py

DEST=OUT/"context"
NEIGHBORS={"Columella":"LRC","LRC":"Columella","Cortex":"Endodermis","Endodermis":"Cortex"}


def leaf_counts():
    verify(CHECK)
    roster=read_csv(CHECK/"test_only.csv")
    rows=np.array([int(r["row"]) for r in roster])
    labels=np.array([r["label"] for r in roster])
    libs=np.array([r["srx"] for r in roster])
    parts=[]
    with h5py.File(MATRIX,"r") as f:
        g,lib,types,idx=axes(f)
        require(np.array_equal(lib[rows],libs) and np.array_equal(types[rows],labels),"Leaf mismatch")
        for j,block in blocks(f,idx,g):
            a,b=np.searchsorted(rows,[j[0],j[-1]+1])
            if b>a:
                parts.append(block[rows[a:b]-j[0]])
    counts=vstack(parts,format="csr")
    require(np.array_equal(counts.sum(axis=1).A1,[int(r["umi"]) for r in roster]) and
            np.array_equal(counts.getnnz(axis=1),[int(r["detected"]) for r in roster]),"Leaf depth")
    return counts,labels,libs


def leaf_depth(header,x,known,cutoffs,genes,external,rows):
    counts,labels,libs=external
    totals=counts.sum(axis=1).A1
    for field,values in (("detected",counts.getnnz(axis=1)),
                         ("fraction",counts[:,genes].sum(axis=1,dtype=float).A1/totals)):
        threshold=cutoffs[field]
        root=x[field][known]
        for kind in TYPES:
            for lab in ("all",*SAMPLES):
                sel=(labels==kind)&((libs==lab) if lab!="all" else True)
                v=values[sel]
                s=-np.r_[root,v].astype(float)
                membership=np.arange(len(s))<len(root)
                res=point(s,s<=threshold,membership,membership,np.zeros(len(s),bool))
                rows.append(dict(**header,control=kind,library=lab,score=field,n=len(v),
                     root_median=float(np.median(root)),leaf_median=float(np.median(v)),
                     auroc=res["auroc"],fpr95=res["fpr95"],
                     matched_reject=res["matched_unknown_reject"],
                     deployed_reject=res["deployed_unknown_reject"],
                     known_reject=1-res["deployed_coverage"]))


def routes(c,job,m,policies,x,report,lookup):
    o,t,_=job
    q=x["query"]
    target=LABELS[t]
    known=c.label[q]!=t
    view="mlp_l2" if m=="mlp" else "pca_raw"
    with np.load(original(job,m),allow_pickle=False) as f:
        z=f["logits"]
        classes=f["classes"]
    h=policies[f"{m}-s{o}-t{t}"]["locks"][view]
    p=probabilities(z,h["0"]["T"])
    conf=p.max(1)
    pred=classes[p.argmax(1)]
    for b in (0,5,8):
        locks=h[str(b)]
        score=1-conf
        keep=conf>=locks["P"]
        key="msp_b"
        if b:
            cap,threshold=locks["D"],locks["P"]
            score=np.maximum((x[view]-cap)/max(cap,1e-12),(threshold-conf)/max(1-threshold,1e-12))
            keep=keep&(x[view]<=cap)
            key=f"{view}_gate{b}"
        for mode,w in (("matched",acceptance_weights(score,known)),("deployed",keep.astype(float))):
            u=w[~known]
            count=np.bincount(pred[~known],weights=u,minlength=6)
            expected=lookup[(m,STUDIES[o],target,key)][mode+"_unknown_accept"]
            require(abs(u.mean()-float(expected))<1e-11 and abs(count.sum()-u.sum())<1e-9,"Routing total")
            for j in classes:
                report.append(dict(model=m,study=STUDIES[o],held=target,score=key,mode=mode,
                     assigned=LABELS[j],n=len(u),accept_weight=float(u.sum()),
                     routed_weight=float(count[j]),fraction_of_unknown=float(count[j]/len(u)),
                     share_of_accepted=float(count[j]/u.sum()) if u.sum() else None))


def run():
    verify(SUMMARY)
    verify_cache()
    policies=read(SUMMARY/"policies.json")
    lookup={(r["model"],r["study"],r["held"],r["score"]):r for r in read_csv(SUMMARY/"scores.csv")}
    external=leaf_counts()
    c=Cohort()
    routing,depth,correlation=[],[],[]
    for o,s in enumerate(STUDIES):
        for t,tissue in enumerate(LABELS):
            job=(o,t,-1)
            with np.load(cache_files(job)[0],allow_pickle=False) as f:
                x={k:f[k] for k in ("query","detected","fraction","mlp_raw","mlp_l2","pca_raw","pca_l2")}
            with np.load(original(job,"mlp"),allow_pickle=False) as f:
                genes=f["genes"]
            known=c.label[x["query"]]!=t
            base=dict(study=s,held=tissue)
            for m in MODELS:
                routes(c,job,m,policies,x,routing,lookup)
            leaf_depth(base,x,known,policies[f"mlp-s{o}-t{t}"]["limits"],genes,external,depth)
            for role,mask in (("known",known),("unknown",~known)):
                for v in ("mlp_raw","mlp_l2","pca_raw","pca_l2"):
                    d=x[v][mask]
                    correlation.append(dict(**base,group=role,view=v,n=len(d),
                        rho_detected=float(spearmanr(d,x["detected"][mask]).statistic),
                        rho_fraction=float(spearmanr(d,x["fraction"][mask]).statistic)))
    summary=[]
    for g,items in groups(routing,["model","held","score","mode","assigned"]):
        vals=[r["share_of_accepted"] for r in items if r["share_of_accepted"] is not None]
        require(len(items)==4 and len(vals)>0,"Study coverage")
        summary.append(dict(**g,studies=len(vals),neighbor=int(NEIGHBORS.get(g["held"])==g["assigned"]),
                share_of_accepted=fmean(vals),lo=min(vals),hi=max(vals),
                fraction_of_unknown=fmean(r["fraction_of_unknown"] for r in items)))
    stats=grid_means(depth,["score","control","library"],
              ["root_median","leaf_median","auroc","fpr95","matched_reject","deployed_reject","known_reject"])
    cor=grid_means(correlation,["group","view"],["rho_detected","rho_fraction"])
    require(len(routing)==2160 and len(summary)==540 and len(depth)==480 and len(correlation)==192,
            "Context row counts")
    publish(DEST,dict(unknown_routes=routing,routes_summary=summary,leaf_depth=depth,
                   leaf_depth_means=stats,depth_correlations=correlation,correlation_means=cor),
          [Path(__file__),HERE/"outputs.py",HERE/"scoring.py",SUMMARY/"audit.json",IDENT,
           CHECK/"audit.json",SUMMARY/"policies.json",SUMMARY/"scores.csv"],
           dict(role="descriptive follow-up",direction="raw distance versus positive depth",
                denominators=["all unknown cells","accepted unknown cells"]))


if __name__=="__main__":
    with exclusive():
        run()
