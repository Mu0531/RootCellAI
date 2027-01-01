"""Localize feature-selection differences by crossing moments with clipped-variance formulas."""
import sys
from pathlib import Path
import numpy as np
import json
from scanpy_audit import ROOT,BASE,sha

PUBLIC=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PUBLIC))
from src import fold_data as legacy
from rootcellai.cohort import Cohort,STUDIES,DATA,GENES

DEST=BASE/"review"


def compute_sd(mu,var):
    from skmisc.loess import loess
    use=var>0
    model=loess(np.log10(mu[use]),np.log10(var[use]),span=.3,degree=2)
    model.fit()
    sd=np.ones_like(mu)
    sd[use]=np.sqrt(10**model.outputs.fitted_values)
    return sd


def blocks(x):
    for k in range(0,x.shape[0],512):
        a=x.indptr[k]
        b=x.indptr[min(k+512,x.shape[0])]
        yield x.indices[a:b],x.data[a:b]


def cohort_totals(x):
    total,sq=np.zeros((2,x.shape[1]))
    for j,data in blocks(x):
        vals=data.astype(float)
        total+=np.bincount(j,vals,minlength=len(total))
        sq+=np.bincount(j,vals*vals,minlength=len(total))
    return total,sq


def profile(x):
    import scanpy as sc
    import anndata as ad
    from scanpy.preprocessing._highly_variable_genes import clip_square_sum
    n=x.shape[0]
    matrix=ad.AnnData(x)
    matrix.obs["study"]="batch"
    actual=sc.get.aggregate(matrix,by="study",func=["mean","var"])
    mean1,var1=(np.asarray(actual.layers[k]).ravel() for k in ("mean","var"))
    total,squared=cohort_totals(x)
    mean0=total/n
    var0=(squared/n-mean0**2)*(n/(n-1))
    values={"mean_delta":np.max(abs(mean0-mean1)),"variance_delta":np.max(abs(var0-var1))}
    for key,mu,var in (("C",mean0,var0),("S",mean1,var1)):
        sd=compute_sd(mu,var)
        cap=mu+np.sqrt(n)*sd
        # Match the cohort's per-block accumulation, including its order of additions.
        t=total.copy()
        q=squared.copy()
        for j,data in blocks(x):
            use=data>cap[j]
            ix=j[use]
            vals=data[use].astype(float)
            t+=np.bincount(ix,cap[ix]-vals,minlength=GENES)
            q+=np.bincount(ix,cap[ix]**2-vals**2,minlength=GENES)
        ss,tt=clip_square_sum(x,cap)
        values[key+"C"]=(n*mu**2+q-2*t*mu)/((n-1)*sd**2)
        values[key+"S"]=(1/((n-1)*np.square(sd)))*((n*np.square(mu))+ss-2*tt*mu)
        values["sd_"+key]=sd
    return values


def dataset(c,tr):
    names=np.asarray(STUDIES)[c.study[tr]]
    p=dict(ids=tr,studies=names,starts=c.start[tr],lengths=c.size[tr],totals=c.total[tr])
    counts=legacy.read_counts(p,DATA)
    assert counts.matrix.dtype==np.int32 and counts.matrix.has_canonical_format
    return counts


def trace(i):
    c=Cohort()
    values={}
    # Recompute the moment and clipping choices for every training-study block.
    for t in range(-1,6):
        tr=np.flatnonzero((c.study==i)&(c.label!=t))
        counted=dataset(c,tr)
        result=profile(counted.matrix)
        del counted
        actual=c.variance(tr)
        with np.load(BASE/f"validate_runs/scanpy{i}.npz") as f:
            s=f["variance_"+str(t)]
            assert np.array_equal(f["rows_"+str(t)],tr)
        for n,a,b in (("c",result["CC"],actual),("s",result["SS"],s)):
            result[n+"_maxerror"]=float(np.abs(a-b).max())
            result[n+"_rank_diffs"]=int(np.count_nonzero(np.argsort(-a)!=np.argsort(-b)))
        result["cohort"]=actual
        result["scanpy"]=s
        values.update({k+"_"+str(t):v for k,v in result.items()})
        print(i,t,"cohort / Scanpy reconstruction",result["c_maxerror"],result["s_maxerror"],
              "rank mismatch",result["c_rank_diffs"],result["s_rank_diffs"],flush=True)
    return values


def union(i):
    import csv
    c=Cohort()
    counts=dataset(c,np.flatnonzero(c.study!=i))
    with (ROOT/"configs/agi_features.csv").open() as f:
        axis={r["h5ad_id"]:int(r["agi_col0"]) for r in csv.DictReader(f)}
    with (PUBLIC/"configs/attribution/union.csv").open() as f:
        exclude=[axis[r["agi"]] for r in csv.DictReader(f)]
    assert len(set(exclude))==3873
    return dict(genes=legacy.select_features(counts,counts.ids,exclude=exclude))


def main(job):
    assert Path(sys.executable).resolve()==(ROOT/".venv/Scripts/python.exe").resolve()
    assert Path(legacy.__file__).resolve()==(PUBLIC/"src/fold_data.py").resolve()
    assert sys.dont_write_bytecode and not sys.flags.optimize
    assert job[:-1] in ("moments","union") and int(job[-1]) in range(4)
    i=int(job[-1])
    arrays=trace(i) if job.startswith("moments") else union(i)
    p=DEST/(job+".npz")
    assert not p.exists()
    tmp=p.with_suffix(".part")
    with tmp.open("wb") as out:
        np.savez(out,**arrays)
    tmp.rename(p)
    print(job,sha(p),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
