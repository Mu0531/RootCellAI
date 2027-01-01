"""Reconstruct the locked operating points, then score the paired diagnostic grid."""
from pathlib import Path
import sys
from statistics import fmean

from guard import ROOT,OUT,OLD,base,read,now,sha,exclusive,require
from outputs import HERE,put,encode,publish,groups,grid_means,verify
from ood_cache import (CACHE,IDENT,STATE,METHODS,JOBS,OOD,EVAL,original,cache_files,ready,
                       verify_cache,VIEWS,KINDS,Cohort,split,STUDIES,LABELS)
from scoring import Scorer,classification,point,POINT_KEYS
from leaf_audit import TYPES as LEAF_TYPES, SAMPLES as LEAF_SAMPLES
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np

DEST=OUT/"ood_summary"
MODELS=("mlp","logreg","lightgbm")
FOCUS=LABELS.index("Endodermis")
SCORES=("mlp_l2","mlp_raw","pca_l2","pca_raw")
CLASS_KEYS=("accuracy","macro_f1","nll","brier","ece15","aurc")
POS_KEYS=("auroc","fpr95","fpr95_linear","known_reject_matched","positive_reject_matched",
          "known_reject_deployed","positive_reject_deployed","rejection_gain_pp","risk_known_deployed")
SET_KEYS=("true_in_set","nonempty","empty","size","singleton")


def load_fold(c,job,m):
    with np.load(cache_files(job)[0],allow_pickle=False) as d, np.load(original(job,m),allow_pickle=False) as a:
        tr,q=split(c.study,c.label,*job)
        require(np.array_equal(d["query"],q) and np.array_equal(a["query"],q) and
                np.array_equal(a["train"],tr) and np.array_equal(a["classes"],np.unique(c.label[tr])),
                "Mismatched fold")
        x=dict(logits=a["logits"],detected=d["detected"],fraction=d["fraction"])
        if m=="mlp":
            require(np.array_equal(d["logits"],x["logits"]),"Forward drift")
            for k in (*VIEWS,"mahal_mlp","mahal_pca"):
                x[k]=d[k]
        else:
            x.update(pca_raw=d["pca_raw"],mahal_pca=d["mahal_pca"])
        require(np.array_equal(a["distance"],x["mlp_l2" if m=="mlp" else "pca_raw"]),"Reference drift")
        return q,x


def assemble(c,o,t,m):
    jobs=[(o,t,i) for i in range(4) if i!=o]
    parts=[load_fold(c,j,m) for j in jobs]
    rows=np.concatenate([r for r,_ in parts])
    inner={key:np.concatenate([x[key] for _,x in parts]) for key in parts[0][1]}
    q,outer=load_fold(c,(o,t,-1),m)
    tr,_=split(c.study,c.label,o,t,-1)
    require(np.array_equal(np.sort(rows),tr) and not np.intersect1d(q,rows).size,"OOF scope")
    classes,y=np.unique(c.label[rows],return_inverse=True)
    views=VIEWS if m=="mlp" else ("pca_raw",)
    scorer=Scorer(inner,y,c.study[rows],views)
    lock=read(EVAL/f"{m}-{STUDIES[o]}-{LABELS[t]}.lock.json")
    for b,policy in scorer.locks[views[0]].items():
        for k,v in policy.items():
            prev=lock[str(b)][k]
            require(v==prev or (v is not None and prev is not None and abs(v-prev)<1e-9),
                    f"Original lock {o} {t} {m} {b} {k} {v} {prev}")
    return q,outer,classes,scorer


def known_metrics(top,z,y,classes,temp,result):
    check_f1=f1_score(y,z.argmax(1),labels=np.arange(5),average=None,zero_division=0)
    for kind,T in [("raw",1.),("calibrated",temp)]:
        r,f1,cm,bins=classification(z,y,T)
        require(np.allclose(check_f1,f1,rtol=0,atol=1e-14),"Class F1")
        result["classification"].append(dict(**top,state=kind,T=T,**r))
        for row in bins:
            result["reliability"].append(dict(**top,state=kind,**row))
        if kind=="calibrated":
            for i,label in enumerate(classes):
                result["class_f1"].append(dict(**top,known_class=LABELS[label],n=int(cm[i].sum()),
                    predicted=int(cm[:,i].sum()),hits=int(cm[i,i]),f1=float(f1[i])))
                for j,target in enumerate(classes):
                    result["confusions"].append(dict(**top,truth=LABELS[label],
                                                prediction=LABELS[target],count=int(cm[i,j])))


def set_metrics(top,classes,labels,pvals,out):
    known=np.isin(labels,classes)
    for method,values in pvals.items():
        sizes=(values>.1).sum(1)
        covered=np.zeros(len(known),bool)
        covered[known]=values[known,np.searchsorted(classes,labels[known])]>.1
        for name,mask in [("known",known),("unknown",~known),
                          *((LABELS[j],labels==j) for j in classes)]:
            out.append(dict(**top,score=method,group=name,n=int(mask.sum()),
                  true_in_set=float(covered[mask].mean()) if name!="unknown" else None,
                  nonempty=float((sizes[mask]>0).mean()),empty=float((sizes[mask]==0).mean()),
                  size=float(sizes[mask].mean()),singleton=float((sizes[mask]==1).mean())))


def check_reference(row,old):
    for phase in ("matched","deployed"):
        for key in ("coverage","unknown_accept","risk","gap"):
            x=row[phase+"_"+key]
            y=old[phase][key]
            require(x==y or (x is not None and y is not None and abs(x-y)<1e-11),
                    f"Original metric mismatch {phase} {key}: {x} {y}")


def positive_rows(top,kind,actual,synthetic,known,correct,cells):
    """Use real known controls for both the ranking readout and the locked comparison."""
    records=[]
    n=int(known.sum())
    mask=np.arange(2*n)<n
    good=np.r_[correct[known],np.zeros(n,bool)]
    for name,syn in synthetic.items():
        observed=actual[name]
        real=observed.score[known]
        check=np.r_[real,syn.score]
        flags=np.r_[observed.keep[known],syn.keep]
        require(len(check)==2*n and n==cells,"Synthetic alignment")
        r=point(check,flags,mask,good,np.zeros(2*n,bool))
        records.append(dict(**top,control=kind,score=name,n=n,auroc=r["auroc"],fpr95=r["fpr95"],
                 fpr95_linear=r["fpr95_linear"],known_reject_matched=1-r["matched_coverage"],
                 positive_reject_matched=r["matched_unknown_reject"],
                 known_reject_deployed=1-r["deployed_coverage"],
                 positive_reject_deployed=r["deployed_unknown_reject"],
                 rejection_gain_pp=100*(r["deployed_coverage"]-r["deployed_unknown_accept"]),
                 risk_known_deployed=r["deployed_risk"]))
    return records


def external_rows(top,packet,scorer,observed,known,correct):
    """One shared test-only leaf study. Never treat re-use across models as replication."""
    query={k[5:]:packet[k] for k in packet.files if k.startswith("leaf_")
           and k not in ("leaf_type","leaf_library")}
    choices,_=scorer.apply(query)
    label,library=packet["leaf_type"],packet["leaf_library"]
    rows=[]
    for j,tissue in enumerate(LEAF_TYPES):
        for k,lab in [(-1,"all"),*enumerate(LEAF_SAMPLES)]:
            take=(label==j)&((library==k) if k>=0 else True)
            n=int(take.sum())
            require(n>0,"Expected both labels in every library")
            target=np.r_[np.ones(int(known.sum()),bool),np.zeros(n,bool)]
            good=np.r_[correct[known],np.zeros(n,bool)]
            for name,leaf in choices.items():
                if k>=0 and name not in ("msp_b","mlp_l2","mlp_raw","pca_l2","pca_raw",
                                          "mlp_l2_gate5","mlp_l2_gate8"):
                    continue
                real=observed[name]
                score=np.r_[real.score[known],leaf.score[take]]
                kept=np.r_[real.keep[known],leaf.keep[take]]
                r=point(score,kept,target,good,np.zeros_like(target))
                rows.append(dict(**top,control=tissue,library=lab,score=name,n=n,
                          auroc=r["auroc"],fpr95=r["fpr95"],fpr95_linear=r["fpr95_linear"],
                          known_reject_matched=1-r["matched_coverage"],
                          positive_reject_matched=r["matched_unknown_reject"],
                          known_reject_deployed=1-r["deployed_coverage"],
                          positive_reject_deployed=r["deployed_unknown_reject"],
                          rejection_gain_pp=100*(r["deployed_coverage"]-r["deployed_unknown_accept"]),
                          risk_known_deployed=r["deployed_risk"]))
    return rows


def one(c,o,t,m,tables,old,policies):
    q,x,classes,scorer=assemble(c,o,t,m)
    header=dict(model=m,study=STUDIES[o],held=LABELS[t])
    labels=c.label[q]
    known=labels!=t
    z=x["logits"]
    correct=classes[z.argmax(1)]==labels
    focus=labels==FOCUS
    policies[f"{m}-s{o}-t{t}"]=scorer.policies()
    known_metrics(header,z[known],np.searchsorted(classes,labels[known]),classes,scorer.temp,tables)
    choices,pvals=scorer.apply(x)
    set_metrics(header,classes,labels,pvals,tables["conformal_sets"])
    legacy="mlp_l2" if m=="mlp" else "pca_raw"
    original_names={"msp_b":0,legacy+"_gate5":5,legacy+"_gate8":8}
    for name,d in choices.items():
        r=point(d.score,d.keep,known,correct,focus)
        require(abs(roc_auc_score(known,-d.score)-r["auroc"])<1e-12,"Known-positive AUROC")
        if name in original_names:
            check_reference(r,old[o][t][str(original_names[name])])
        tables["scores"].append(dict(**header,score=name,n_known=int(known.sum()),
                                      n_unknown=int((~known).sum()),**r))
    if m=="mlp":
        job=(o,t,-1)
        path,receipt=cache_files(job)
        details=read(receipt)["controls"]
        with np.load(path,allow_pickle=False) as packet:
            require(np.array_equal(packet["positive_rows"],q[known]),"Positive membership")
            for kind,info in zip(KINDS,details,strict=True):
                require(info["kind"]==kind and info["n"]==int(known.sum()),"Control identity")
                synthetic={k[len(kind)+1:]:packet[k] for k in packet.files if k.startswith(kind+"_")}
                positive,_=scorer.apply(synthetic)
                tables["positive"].extend(positive_rows(header,kind,choices,positive,known,correct,info["n"]))
                tables["permutation_audit"].append(dict(study=STUDIES[o],held=LABELS[t],**info))
            tables["leaf"].extend(external_rows(header,packet,scorer,choices,known,correct))


def pair_msp(scores):
    pairs=[]
    for fields,sub in groups([r for r in scores if r["score"]=="msp_b"],["study","held"]):
        which={r["model"]:r for r in sub}
        require(len(which)==len(sub)==3,"MSP pair")
        for phase in ("matched","deployed"):
            row=dict(**fields,mode=phase)
            for col in ("coverage","unknown_reject","risk","gap"):
                a,b=[which[m][phase+"_"+col] for m in ("mlp","lightgbm")]
                row["mlp_"+col]=a
                row["lightgbm_"+col]=b
                row["difference_"+col+"_pp"]=100*(b-a) if a is not None and b is not None else None
            pairs.append(row)
    return pairs


def distances(scores):
    cells,contrasts=[],[]
    lookup={(r["study"],r["held"],r["score"]):r for r in scores if r["model"]=="mlp"}
    for s in STUDIES:
        for t in LABELS:
            base=lookup[s,t,"msp_b"]
            for b in (0,5,8):
                values={}
                for v in VIEWS:
                    r=lookup[s,t,v+(f"_gate{b}" if b else "")]
                    d={k:r[k] for k in POINT_KEYS}
                    for mode in ("matched","deployed"):
                        d[mode+"_rejection_gain_pp"]=100*(r[mode+"_unknown_reject"]-base[mode+"_unknown_reject"])
                        d[mode+"_risk_change_pp"]=100*(r[mode+"_risk"]-base[mode+"_risk"])
                    values[v]=d
                    cells.append(dict(study=s,held=t,view=v,budget=b,**d))
                for key in ("auroc","fpr95","fpr95_linear","matched_unknown_reject","matched_risk",
                            "deployed_unknown_reject","deployed_risk","deployed_coverage"):
                    ml,mr,pl,pr=[values[v][key] for v in VIEWS]
                    contrasts.append(dict(study=s,held=t,budget=b,metric=key,
                        mlp_l2_minus_raw_pp=100*(ml-mr),pca_l2_minus_raw_pp=100*(pl-pr),
                        raw_mlp_minus_pca_pp=100*(mr-pr),l2_mlp_minus_pca_pp=100*(ml-pl),
                        l2_effect_pp=50*((ml-mr)+(pl-pr)),mlp_effect_pp=50*((ml-pl)+(mr-pr)),
                        interaction_pp=100*((ml-mr)-(pl-pr))))
    return cells,contrasts


def aggregate(tables):
    def add(name,keys,vals):
        tables[name+"_means"]=grid_means(tables[name],keys,vals)
    add("classification",["model","state"],CLASS_KEYS)
    add("scores",["model","score"],POINT_KEYS)
    add("positive",["control","score"],POS_KEYS)
    add("leaf",["control","library","score"],POS_KEYS)
    tables["msp_pairs"]=pair_msp(tables["scores"])
    add("msp_pairs",["mode"],list(tables["msp_pairs"][0])[3:])
    cells,contrasts=distances(tables["scores"])
    tables.update(distance_grid=cells,distance_contrasts=contrasts)
    add("distance_grid",["view","budget"],list(cells[0])[4:])
    add("distance_contrasts",["budget","metric"],list(contrasts[0])[4:])
    tables["set_means"]=grid_means([r for r in tables["conformal_sets"] if r["group"] in
        ("known","unknown")],["model","score","group"],SET_KEYS)
    summary=[]
    for g,sub in groups(tables["class_f1"],["model","known_class"]):
        require(len(sub)==20,"Known rotations per class")
        study=[fmean(v["f1"] for v in sub if v["study"]==s) for s in STUDIES]
        summary.append(dict(**g,**dict(zip(STUDIES,study)),mean=fmean(study),lo=min(study),hi=max(study)))
    tables["class_summary"]=summary
    by_block=[]
    for g,sub in groups(tables["scores"],["model","score"]):
        for name,tissues in (("separate_four",("Endodermis","Cortex","Epidermis","Stele")),
                             ("near_pair",("Columella","LRC")),("cortex_endo",("Cortex","Endodermis"))):
            rows=[]
            for s in STUDIES:
                use=[v for v in sub if v["study"]==s and v["held"] in tissues]
                require(len(use)==len(tissues),"Subgroup coverage")
                rows.append({k:fmean(v[k] for v in use if v[k] is not None) for k in POINT_KEYS})
                by_block.append(dict(**g,subset=name,study=s,**rows[-1]))
            by_block.append(dict(**g,subset=name,study="mean",
                            **{k:fmean(v[k] for v in rows) for k in POINT_KEYS}))
    tables["subgroups"]=by_block


def run():
    ready()
    verify_cache()
    require(read(STATE)["status"]=="complete","Representations pending")
    c=Cohort()
    tables={k:[] for k in ("classification","reliability","class_f1","confusions","scores",
                          "conformal_sets","positive","permutation_audit","leaf")}
    policies={}
    for m in MODELS:
        old=read(EVAL/(m+".json"))
        for o in range(4):
            for t in range(6):
                one(c,o,t,m,tables,old,policies)
            print(now(),"verified",m,STUDIES[o],flush=True)
    require(len(tables["classification"])==144 and len(tables["positive"])>0 and
            len(tables["permutation_audit"])==72 and len(policies)==72,"Grid completeness")
    aggregate(tables)
    audit=[]
    for job in JOBS:
        r=read(cache_files(job)[1])
        audit.append(dict(study=STUDIES[job[0]],held=LABELS[job[1]],inner=job[2],
                 **{k:r[k] for k in ("n_train","n_query","forward_exact","forward_max_abs",
                            "mlp_l2_max_abs","pca_raw_max_abs","sha256")}))
    tables["forward_checks"]=audit
    configs=DEST/"policies.json"
    put(configs,encode(policies))
    inputs=[Path(__file__),HERE/"scoring.py",HERE/"outputs.py",IDENT,METHODS,configs,
            EVAL/"primary.json",*(EVAL/(m+".json") for m in MODELS),
            *sorted(EVAL.glob("*.lock.json")),*(cache_files(job)[1] for job in JOBS)]
    publish(DEST,tables,inputs,dict(known_positive=True,forward_exact=96,verified_original_points=216,
                       folds=24,models=list(MODELS),synthetic_controls=list(KINDS),alpha=.1))


if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:
        print(verify(DEST)["details"])
    else:
        with exclusive():
            run()
