"""Paired attribution rankings, using AGI IDs with no symbol decoration."""
from origin import (OUT,HERE,ROOT,OLD,require,now,sha,read,hashes,array_sha,put,csv_data,rows,
                    store,validate)
from run import verified
import zero
import multi
import reference

D=OUT/"ranking"
KINDS=("absolute","positive","positive_part","mean_path_magnitude")
SUMMARIES=("equal_union","common_hvg","cell_weighted_union")
BASELINES=("zero","real50")


def tasks():
    return ["genes"]


def sources():
    import integration as ig
    require(verified("multi")==read(multi.D/"complete.json")["receipts"],"Path provenance")
    return [*ig.code(),HERE/"zero.py",HERE/"multi.py",multi.D/"complete.json",zero.D/"complete.json",
            reference.PANEL/"SHA256SUMS",reference.PANEL/"endodermis.csv"]


def guard(job):
    require(job=="genes" and read(multi.D/"complete.json")["paths"]==487900,"Incomplete paths")


def vectors(phi,mean_path=None):
    import numpy as np
    require(phi.ndim==2 and np.isfinite(phi).all(),"Attribution array")
    return dict(absolute=np.abs(phi).mean(0),positive=phi.mean(0),
                positive_part=np.maximum(phi,0).mean(0),
                mean_path_magnitude=np.abs(phi).mean(0) if mean_path is None else mean_path.mean(0))


def fold_vectors(m,o):
    import numpy as np
    import integration as ig
    p=(zero.D if m=="mlp11" else ig.OLDIG)/f"out{o}.npz"
    with np.load(p,allow_pickle=False) as z,np.load(multi.D/f"{m}-out{o}.npz",allow_pickle=False) as r:
        ix=z["query"] if m=="mlp11" else z["query"][z["primary"]]
        require(np.array_equal(ix,r["query"]) and np.array_equal(z["genes"],r["genes"]),"Unpaired attribution set")
        zp=z["phi" if m=="mlp11" else "phi_primary"]
        rp=r["phi"]
        require(rp.shape==zp.shape==(len(ix),2000),"Feature dimensions")
        return dict(genes=z["genes"],n=len(ix),zero=vectors(zp),real50=vectors(rp,r["average_path_magnitude"]))


def combine(items,mode):
    import numpy as np
    assert mode in SUMMARIES
    all_genes=np.concatenate([v["genes"] for v in items])
    genes,counts=np.unique(all_genes,return_counts=True)
    if mode=="common_hvg":
        genes=genes[counts==len(items)]
    den=np.asarray([item["n"] if mode=="cell_weighted_union" else 1 for item in items],dtype=float)
    den/=den.sum()
    merged=dict(genes=genes,n=sum(item["n"] for item in items))
    for b in BASELINES:
        merged[b]={}
        for k in KINDS:
            y=np.zeros(len(genes))
            for item,w in zip(items,den,strict=True):
                _,a,d=np.intersect1d(genes,item["genes"],assume_unique=True,return_indices=True)
                y[a]+=w*item[b][k][d]
            merged[b][k]=y
    return merged


def order(ids,values,kind):
    import numpy as np
    idx=np.lexsort((ids,-values))
    if kind=="positive":
        idx=idx[values[idx]>0]
    return idx


def compare(ids,v,w,kind,panel):
    import numpy as np
    from scipy.stats import spearmanr
    require(len(ids)==len(set(ids))==len(v)==len(w) and np.isfinite(v).all() and np.isfinite(w).all(),
            "Ranking axis")
    a=order(ids,v,kind)[:50]
    b=order(ids,w,kind)[:50]
    require(len(a)==len(b)==50,"Insufficient top-list support")
    x,y=set(ids[a]),set(ids[b])
    common=(v>0)&(w>0)
    rho=float(spearmanr(v,w).statistic)
    rplus=float(spearmanr(v[common],w[common]).statistic) if common.sum()>1 else None
    clip=float(spearmanr(np.maximum(v,0.),np.maximum(w,0.)).statistic)
    require(np.isfinite(rho) and np.isfinite(clip) and (rplus is None or np.isfinite(rplus)),"Spearman")
    return dict(universe=len(ids),spearman=rho,rho_positive_intersection=rplus,
                n_positive_intersection=int(common.sum()),rho_positive_clipped=clip,
                left_positive=int((v>0).sum()),right_positive=int((w>0).sum()),
                overlap=len(x&y),jaccard=len(x&y)/len(x|y),panel_total=len(panel),
                panel_in_axis=len(set(ids)&panel),left_hits=len(x&panel),right_hits=len(y&panel),
                hit_change=len(y&panel)-len(x&panel),left_agi="|".join(sorted(x&panel)),
                right_agi="|".join(sorted(y&panel)),shared_agi="|".join(sorted(x&y&panel)),
                gained_agi="|".join(sorted((y-x)&panel)),lost_agi="|".join(sorted((x-y)&panel)))


def execute(job):
    import integration as ig
    import evaluation as e
    import numpy as np
    from statistics import fmean
    from scipy.stats import rankdata
    axis,groups=reference.panels()
    catalog=np.asarray([k for k,v in sorted(axis.items(),key=lambda x:x[1])])
    markers=set(catalog[list(groups["endodermis"])])
    require(markers=={r["agi"] for r in rows(reference.PANEL/"endodermis.csv")},"Panel lookup")
    tables={k:[] for k in ("stability","all_genes","top50","markers","structural","fold_means")}
    summaries={}
    for m in ig.MODELS:
        study_blocks=[fold_vectors(m,i) for i in range(4)]
        blocks=dict(zip(ig.STUDIES,study_blocks,strict=True))
        blocks.update({mode:combine(study_blocks,mode) for mode in SUMMARIES})
        summaries[m]=blocks
        in_axis=np.bincount(np.concatenate([b["genes"] for b in study_blocks]),minlength=len(catalog))
        for scope,block in blocks.items():
            ids=catalog[block["genes"]]
            for k in KINDS:
                v,w=block["zero"][k],block["real50"][k]
                common=dict(model=m,scope=scope,ranking=k,cells=block["n"])
                tables["stability"].append(dict(**common,**compare(ids,v,w,k,markers)))
                ranked={}
                for b,a in zip(BASELINES,(v,w),strict=True):
                    selected=order(ids,a,k)
                    ranked[b]=np.zeros(len(a),dtype=int)
                    ranked[b][selected]=np.arange(1,len(selected)+1)
                    for rank,idx in enumerate(selected[:50],1):
                        tables["top50"].append(dict(**common,baseline=b,rank=rank,agi=ids[idx],
                              score=float(a[idx]),marker=int(ids[idx] in markers),
                              folds_in_axis=int(in_axis[block["genes"][idx]])))
                rz,rr=rankdata(-v,method="average"),rankdata(-w,method="average")
                for j,name in enumerate(ids):
                    tables["all_genes"].append(dict(**common,agi=name,zero=float(v[j]),real50=float(w[j]),
                        rank_zero=rz[j],rank_real50=rr[j],selected_rank_zero=int(ranked["zero"][j]) or None,
                        selected_rank_real50=int(ranked["real50"][j]) or None,
                        marker=int(name in markers),folds_in_axis=int(in_axis[block["genes"][j]])))
                lookup=dict(zip(ids,range(len(ids))))
                for name in sorted(markers):
                    j=lookup.get(name)
                    z,r=(0,0) if j is None else (int(ranked["zero"][j]),int(ranked["real50"][j]))
                    tables["markers"].append(dict(**common,agi=name,in_axis=int(j is not None),
                          rank_zero=z or None,rank_real50=r or None,top50_zero=int(0<z<=50),
                          top50_real50=int(0<r<=50)))
        for k in KINDS:
            use=[r for r in tables["stability"] if r["model"]==m and r["ranking"]==k and r["scope"] in ig.STUDIES]
            require(len(use)==4,"Study means")
            avg={v:fmean(r[v] for r in use) for v in ("spearman","rho_positive_intersection",
                 "rho_positive_clipped","overlap","jaccard","left_hits","right_hits","hit_change")}
            tables["fold_means"].append(dict(model=m,ranking=k,**avg))
    for scope,a in summaries["mlp11"].items():
        b=summaries["mlp16"][scope]
        require(np.array_equal(a["genes"],b["genes"]),"Cross-architecture input mismatch")
        for baseline in BASELINES:
            for k in KINDS:
                ids=catalog[a["genes"]]
                tables["structural"].append(dict(scope=scope,baseline=baseline,ranking=k,
                     left="mlp11",right="mlp16",**compare(ids,a[baseline][k],b[baseline][k],k,markers)))
    require(len(tables["stability"])==56 and len(tables["top50"])==5600 and len(tables["markers"])==336,
            "Ranking detail coverage")
    return e.publish(D,tables,dict(axis=dict(markers=sorted(markers),catalog=sha(ROOT/"configs/agi_features.csv"),
                    reference=sha(reference.PANEL/"endodermis.csv"),folds=4,external_names=False)))


def completed(job):
    validate(read(D/"audit.json")["sha256"])


def finish():
    for r in rows(D/"stability.csv"):
        if r["scope"]=="equal_union":
            print(r["model"],r["ranking"],r["spearman"],r["overlap"],r["jaccard"],
                  r["left_hits"],r["right_hits"],flush=True)
