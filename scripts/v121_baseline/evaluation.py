"""Shared, training-side operating points for known roots and test-only controls."""
from origin import OLD, ROOT, HERE, OUT, sha, require, rows, read, put, store, csv_data, hashes, now
import nested
from reference import OLD_MAIN
import numpy as np
from statistics import fmean
from scoring import Scorer, Decision, probabilities, quantile, point, POINT_KEYS, at
from ood_tables import load_fold, known_metrics, set_metrics, distances, check_reference, SET_KEYS, CLASS_KEYS
from rootcellai.cohort import Cohort, STUDIES, LABELS, split
from rootcellai.uncertainty.selection import evaluate, acceptance_weights
from representations import VIEWS
from outputs import groups, grid_means
from sklearn.metrics import roc_auc_score

MODELS=("mlp11","mlp16","lightgbm","logreg")
MLPS=MODELS[:2]
OLD_NAMES={"mlp16":"mlp","lightgbm":"lightgbm","logreg":"logreg"}
SET_BUDGET={"class_p_equal":"p90_equal","class_p_pooled":"p90_pooled"}
ENDO=LABELS.index("Endodermis")
CONTROL_NAMES=("joint","column","cell","Mesophyll","Leaf guard cell")
AXES={"separate_four":("Endodermis","Cortex","Epidermis","Stele"),
      "near_pair":("Columella","LRC"),"cortex_endo":("Cortex","Endodermis")}


def shared_sources():
    return [HERE/k for k in ("evaluation.py","reference.py","nested.py","acceptance.py","extract.py")] + [
        ROOT/"scripts/diagnostics"/k for k in ("guard.py","scoring.py","ood_cache.py","ood_tables.py",
               "outputs.py","representations.py","leaf_audit.py","permutation.py")] + [
        ROOT/"src/rootcellai/uncertainty/selection.py",ROOT/"scripts/evaluate_ood.py",
        OLD/"ood_summary/audit.json", OLD/"ood_summary/scores.csv", OLD/"ood_summary/policies.json",
        OLD/"ood_cache/identity.json", ROOT/"artifacts/evaluation/primary.json",nested.D/"complete.json",
        OUT/"SCORING_2026-12-28.md"]


def close(a,b,msg,eps=1e-11):
    if a is None or b is None or a=="" or b=="":
        require(a in (None,"") and b in (None,""),msg)
    else:
        require(abs(float(a)-float(b))<=eps,msg)


def views(m):
    return VIEWS if m in MLPS else ("pca_raw",)


def primary_keys(m):
    v=views(m)[0]
    return {"msp_b":0,v+"_gate5":5,v+"_gate8":8}


def load(c,job,m):
    if m in OLD_NAMES:
        return load_fold(c,job,OLD_NAMES[m])
    label=next(k for k,v in nested.JOBS.items() if v==job)
    tr,q=split(c.study,c.label,*job)
    with np.load(nested.D/(label+".npz"),allow_pickle=False) as z:
        require(np.array_equal(z["train"],tr) and np.array_equal(z["query"],q)
                and np.array_equal(z["classes"],np.unique(c.label[tr])),label)
        return q,{k:z[k] for k in ("logits","detected","fraction","mahal_mlp","mahal_pca",*VIEWS)}


class Locked:
    """Separate 90%-budget policies from the empirical 0.1 prediction-set rule."""
    def __init__(self,x,y,domain,m):
        self.raw=Scorer(x,y,domain,views(m))
        self.temp=self.raw.temp
        self.limits={}
        self.coverage={}
        self.reference=self.raw.reference
        p=probabilities(x["logits"],self.temp)
        sets=self.reference.values(p)
        self.counts=[int((domain==k).sum()) for k in np.unique(domain)]
        for name,values in sets.items():
            score=1-values.max(1)
            key=SET_BUDGET[name]
            limit=quantile(score,domain)
            self.limits[key]=limit
            cov=fmean(float((score[domain==k]<=limit).mean()) for k in np.unique(domain))
            below=fmean(float((score[domain==k]<limit).mean()) for k in np.unique(domain))
            require(cov>=.9-1e-14 and below<=.9+1e-14, "Invalid p-value quantile")
            self.coverage[key]=dict(inclusive=cov,strict=below)
        self.locks=self.raw.locks

    def policies(self):
        return dict(**self.raw.policies(),p_budget=self.limits,calibration=self.coverage,
                    inner_counts=self.counts)

    def apply(self,packet):
        decisions,sets=self.raw.apply(packet)
        for old,key in SET_BUDGET.items():
            point=decisions.pop(old)
            require(np.array_equal(point.keep,(sets[old]>.1).any(1)), "Empty set definition")
            decisions[key]=Decision(point.score,point.score<=self.limits[key])
        return decisions,sets


def build(c,o,t,m):
    inner=[load(c,(o,t,i),m) for i in range(4) if i!=o]
    rows=np.concatenate([a for a,_ in inner])
    x={k:np.concatenate([v[k] for _,v in inner]) for k in inner[0][1]}
    expected,q=split(c.study,c.label,o,t,-1)
    require(np.array_equal(np.sort(rows),expected) and not np.intersect1d(q,rows).size,"OOF index coverage")
    classes,y=np.unique(c.label[rows],return_inverse=True)
    require(len(classes)==5 and t not in classes and o not in c.study[rows],"OOF isolation")
    scorer=Locked(x,y,c.study[rows],m)
    if m in OLD_NAMES:
        prior=read(ROOT/f"artifacts/evaluation/{OLD_NAMES[m]}-{STUDIES[o]}-{LABELS[t]}.lock.json")
        for b,policy in scorer.locks[views(m)[0]].items():
            for key,v in policy.items():
                close(v,prior[str(b)][key],"Archived operating point changed",1e-9)
    qr,outer=load(c,(o,t,-1),m)
    require(np.array_equal(qr,q),"Outer identity")
    labels=c.label[q]
    pred=classes[outer["logits"].argmax(1)]
    return scorer,classes,q,labels,pred,outer


def summarize(data,keys,fields):
    return grid_means(data,keys,fields)


def subgroup_scores(scores):
    results=[]
    for group,records in groups(scores,["model","score"]):
        for key,tissues in AXES.items():
            aggregate=[]
            for s in STUDIES:
                use=[v for v in records if v["study"]==s and v["held"] in tissues]
                require(len(use)==len(tissues),"Subgroup rows")
                means={k:fmean(r[k] for r in use if r[k] is not None) for k in POINT_KEYS}
                aggregate.append(means)
                results.append(dict(**group,subset=key,study=s,**means))
            results.append(dict(**group,subset=key,study="mean",
                                **{k:fmean(row[k] for row in aggregate) for k in POINT_KEYS}))
    return results


def class_summary(rows):
    out=[]
    for g,a in groups(rows,["model","known_class"]):
        require(len(a)==20,"Class rotation count")
        vals={s:fmean(x["f1"] for x in a if x["study"]==s) for s in STUDIES}
        out.append(dict(**g,**vals,mean=fmean(vals.values()),lo=min(vals.values()),hi=max(vals.values())))
    return out


def contrast(scores):
    out=[]
    for header,records in groups(scores,["study","held"]):
        index={(r["model"],r["score"]):r for r in records}
        for m in MLPS:
            for name in index:
                a,k=name
                if a!=m and not (a in ("logreg","lightgbm") and k in primary_keys(a)):
                    continue
                ref=index[m,"msp_b"]
                row=index[name]
                out.append(dict(**header,reference=m,model=a,score=k,
                       **{key+"_pp":100*(row[key]-ref[key]) if ref[key] is not None else None
                       for key in POINT_KEYS}))
        for k in [key for model,key in index if model=="mlp11"]:
            ref=index["mlp16",k]
            row=index["mlp11",k]
            out.append(dict(**header,reference="mlp16_same_score",model="mlp11",score=k,
                       **{key+"_pp":100*(row[key]-ref[key]) if ref[key] is not None else None
                       for key in POINT_KEYS}))
    return out


def routing(header,name,d,labels,pred,known,classes):
    data=[]
    for kind,w in [("matched",acceptance_weights(d.score,known)),("deployed",d.keep.astype(float))]:
        a=w[~known]
        for j in classes:
            total=float(a[pred[~known]==j].sum())
            data.append(dict(**header,score=name,mode=kind,assigned=LABELS[j],n=len(a),
                 accepted=float(a.sum()),routed=total,fraction_of_unknown=total/len(a),
                 share_of_accepted=total/a.sum() if a.sum() else None))
    return data


def publish(folder,tables,extras):
    files={}
    for name,table in tables.items():
        require(table and all(set(r)==set(table[0]) for r in table),"Column drift: "+name)
        for r in table:
            require(all(not isinstance(v,(float,np.floating)) or np.isfinite(v) for v in r.values()),
                    "Non-finite output: "+name)
        p=folder/(name+".csv")
        put(p,csv_data(table))
        files[name]=p
    for name,values in extras.items():
        p=folder/(name+".json")
        store(p,values)
        files[name]=p
    summary={k:len(v) for k,v in tables.items()}
    audit=folder/"audit.json"
    store(audit,dict(sha256=hashes(files.values()),rows=summary))
    return [*files.values(),audit],summary
