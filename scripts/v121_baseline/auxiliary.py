"""Evaluate all fixed policies on three synthetic and two leaf targets."""
from origin import (OUT,HERE,ROOT,OLD,read,sha,require,rows,validate,now,encoded)
from run import verified
import positives
import score

D=OUT/"auxiliary"


def tasks():
    return ["controls"]


def sources():
    import evaluation as e
    require(verified("positives")==read(positives.D/"complete.json")["receipts"],"Positive query integrity")
    verified("score")
    return e.shared_sources()+[HERE/"score.py",HERE/"positives.py",HERE/"restore.py",
           positives.D/"complete.json",score.D/"policies.json",score.D/"scores.csv",
           OLD/"ood_summary/positive.csv",OLD/"ood_summary/leaf.csv",OLD/"context/leaf_depth.csv"]


def guard(job):
    require(job=="controls" and read(positives.D/"complete.json")["tests"]==96,"Missing controls")
    validate(read(score.D/"audit.json")["sha256"])


def packet(f,kind,m):
    p=kind+"_"
    a={k:f[p+k] for k in ("pca_raw","mahal_pca","detected","fraction")}
    a["logits"]=f[p+m+"_logits"]
    if m in ("mlp11","mlp16"):
        a.update(pca_l2=f[p+"pca_l2"],mlp_raw=f[p+m+"_raw"],mlp_l2=f[p+m+"_l2"],
                 mahal_mlp=f[p+m+"_mahal"])
    return a


def paired_point(real,alt,known,correct,focus,take):
    import numpy as np
    from scoring import point
    n=int(take.sum())
    target=np.r_[np.ones(int(known.sum()),bool),np.zeros(n,bool)]
    scores=np.r_[real.score[known],alt.score[take]]
    flags=np.r_[real.keep[known],alt.keep[take]]
    good=np.r_[correct[known],np.zeros(n,bool)]
    endo=np.r_[focus[known],np.zeros(n,bool)]
    return point(scores,flags,target,good,endo)


def archive_tables():
    lookup={}
    for fn in ("positive","leaf"):
        for r in rows(OLD/f"ood_summary/{fn}.csv"):
            idx=r["study"],r["held"],r["control"],r.get("library","all"),r["score"]
            lookup[idx]=(float(r["positive_reject_matched"]),float(r["positive_reject_deployed"]))
    for r in rows(OLD/"context/leaf_depth.csv"):
        lookup[r["study"],r["held"],r["control"],r["library"],r["score"]]=(
                float(r["matched_reject"]),float(r["deployed_reject"]))
    return lookup


def targets(kind,labels,libs,n):
    import numpy as np
    from leaf_audit import TYPES,SAMPLES
    if kind!="leaf":
        return [(kind,"all",np.ones(n,bool))]
    return [(name,lib,labels==j if k<0 else ((labels==j)&(libs==k))) for j,name in enumerate(TYPES)
            for k,lib in [(-1,"all"),*enumerate(SAMPLES)]]


def execute(job):
    import numpy as np
    import evaluation as e
    from scoring import Decision
    c=e.Cohort()
    archived=archive_tables()
    validated=set()
    policies=read(score.D/"policies.json")
    roots={(r["model"],r["study"],r["held"],r["score"]):r for r in rows(score.D/"scores.csv")}
    tables={k:[] for k in ("controls","leaf_libraries","conformal_sets","column_paired_depth")}
    for j in positives.tasks():
        o,t,_=positives.nested.JOBS[j]
        s,h=e.STUDIES[o],e.LABELS[t]
        with np.load(positives.D/(j+".npz"),allow_pickle=False) as f:
            cached={k:f[k] for k in f.files}
        labels,libs=cached["leaf_type"],cached["leaf_library"]
        for m in e.MODELS:
            locked,classes,q,y,pred,x=e.build(c,o,t,m)
            require(encoded(locked.policies())==encoded(policies[f"{m}-s{o}-t{t}"]),"Root policy drift")
            known=y!=t
            good=pred==y
            focus=y==e.ENDO
            require(np.array_equal(q[known],cached["positive_rows"]),"Positive row identity")
            real,sets=locked.apply(x)
            for kind in positives.CONTROLS:
                data=packet(cached,kind,m)
                decisions,pvals=locked.apply(data)
                require(set(decisions)==set(real),"Scorer mismatch")
                for name,library,take in targets(kind,labels,libs,len(data["logits"])):
                    header=dict(model=m,study=s,held=h,control=name,library=library,n=int(take.sum()))
                    for k,p in pvals.items():
                        size=(p[take]>.1).sum(1)
                        tables["conformal_sets"].append(dict(**header,score=k,empty=float((size==0).mean()),
                              mean_size=float(size.mean()),singleton=float((size==1).mean())))
                    for key,alt in decisions.items():
                        result=paired_point(real[key],alt,known,good,focus,take)
                        root=roots[m,s,h,key]
                        for mode in ("matched","deployed"):
                            for fld in ("coverage","risk","gap"):
                                col=mode+"_"+fld
                                e.close(result[col],root[col],"Known control drift")
                        origin=("normalized_proxy" if kind=="column" and key in ("detected","fraction")
                                else "raw_counts" if key in ("detected","fraction") else "model")
                        record=dict(**header,score=key,source=origin,**result,
                                matched_excess_pp=100*(result["matched_unknown_reject"]-.1),
                                deployed_excess_pp=100*(result["deployed_unknown_reject"]+
                                                       result["deployed_coverage"]-1))
                        tables["controls" if library=="all" else "leaf_libraries"].append(record)
                        if m=="mlp16":
                            archived_key={v:k for k,v in e.SET_BUDGET.items()}.get(key,key)
                            index=(s,h,name,library,archived_key)
                            if index in archived:
                                a,b=archived[index]
                                e.close(a,result["matched_unknown_reject"],"Archived matched positive")
                                if key==archived_key:
                                    e.close(b,result["deployed_unknown_reject"],"Archived deployment")
                                validated.add(index)
                        if kind=="column" and key in ("detected","fraction"):
                            v=-cached["paired_"+key].astype(float)
                            paired=Decision(v,v<=locked.raw.limits[key])
                            pair=paired_point(real[key],paired,known,good,focus,take)
                            e.close(pair["matched_unknown_reject"],.1,"Paired depth must be invariant")
                            e.close(pair["deployed_unknown_reject"],1-pair["deployed_coverage"],"Paired deployment")
                            tables["column_paired_depth"].append(dict(**header,score=key,
                                                               source="original_paired_row",**pair))
        print(now(),j,len(tables["controls"]),len(validated),flush=True)
    require(set(archived)==validated, "Incomplete old query replay")
    keys=["model","score","control","library","source"]
    values=[*e.POINT_KEYS,"matched_excess_pp","deployed_excess_pp"]
    for k in ("controls","leaf_libraries"):
        tables[k+"_means"]=e.summarize(tables[k],keys,values)
        tables[k+"_summary"]=[r for r in tables[k+"_means"] if r["axis"]=="study_mean"]
    tables["conformal_means"]=e.summarize(tables["conformal_sets"],keys[:-1],["empty","mean_size","singleton"])
    tables["paired_means"]=e.summarize(tables["column_paired_depth"],keys,e.POINT_KEYS)
    require(len(tables["controls"])==72*5*24 and len(tables["leaf_libraries"])==72*8*24
            and len(tables["controls_summary"])==360 and len(tables["column_paired_depth"])==192
            and len(tables["conformal_sets"])==4*2*13*24, "External coverage")
    return e.publish(D,tables,dict(replay=dict(original_rows=len(validated),budget_changed=["p90_equal","p90_pooled"],
                      paired_depth="column_only",inner_unchanged=True)))


def completed(job):
    validate(read(D/"audit.json")["sha256"])


def finish():
    print(read(D/"audit.json")["rows"],flush=True)
