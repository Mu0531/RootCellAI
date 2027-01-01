"""Post-lock evaluation. Only aggregate output leaves this module."""
from policies import (FOLDS,read_policy,raw_scores,kernel,score_lock,softmax,validate_policies,POL_SEAL)
from storage_contract import MODEL_FIELDS,bitwise,array_sha
from common import *
from splits import plan,roster,depth,job,support
from cache import arrays,verify_cache
from retention import read_bundle
from scipy.stats import rankdata
from fractions import Fraction as F
from collections import defaultdict
import math
import numpy as np

B_METHOD="lightgbm:max_logit"
M_METHOD="mlp11:msp_b"
MODES=("matched","deployed")
METRICS=("coverage","unknown_reject","risk","endo","gap","abs_miss","auroc")
TARGET=F(9,10)
TERMINAL=("Columella","LRC")
def divide(a,b):
    return F(a,b) if b else None

def mean(values):
    vals=[x for x in values if x is not None]
    return sum(vals,F(0))/len(vals) if vals else None

def auc(score,known):
    u=int((~known).sum())
    k=len(known)-u
    if not u or not k:
        return None
    r=rankdata(score,method="average")
    return F(int(2*r[~known].sum())-u*(u+1),2*u*k)

def operating(score,accept,y,pred,t):
    require(len(y)>0 and np.isfinite(score).all() and accept.dtype==bool,"Score domain")
    known=y!=t
    endo=known&(y==2)
    wrong=known&(y!=pred)
    nk,nu,ne=map(int,(known.sum(),(~known).sum(),endo.sum()))
    a=auc(score,known)
    def rates(mass):
        kc=mass(known)
        c=divide(kc,nk)
        r=divide(mass(wrong),kc)
        e=divide(mass(endo),ne)
        return dict(coverage=c,unknown_reject=divide(nu-mass(~known),nu),risk=r,endo=e,
                    gap=abs(e-c) if e is not None else None,abs_miss=abs(c-TARGET) if c is not None else None,auroc=a)
    deployed=rates(lambda mask:int(np.count_nonzero(accept&mask)))
    if nk:
        idx=(9*nk-1)//10
        limit=np.partition(score[known],idx)[idx]
        before=score<limit
        tie=score==limit
        alpha=(TARGET*nk-int(np.count_nonzero(before&known)))/int(np.count_nonzero(tie&known))
        require(F(0)<alpha<=1,"Boundary interpolation")
        matched=rates(lambda mask:int(np.count_nonzero(before&mask))+alpha*int(np.count_nonzero(tie&mask)))
        require(matched["coverage"]==TARGET,"90% matching")
    else:
        matched=dict.fromkeys(METRICS,None)
    return dict(known_n=nk,unknown_n=nu,endo_n=ne),dict(matched=matched,deployed=deployed)

def scores(m,a,p,n,f):
    z=a["logits"].astype(np.float64,copy=False)
    for k,v in raw_scores(z,n,f,m).items():
        yield m+":"+k,v,v<=p["limits"][k]
    prob=softmax(z/p["temperature"],axis=1).max(axis=1)
    gate=p["gates"]["0"]
    yield m+":msp_b",1.-prob,prob>=gate["P"]
    if m=="mlp11":
        mahal=a["mahal_mlp"]
        yield "mlp11:mahal_mlp",mahal,mahal<=gate["mahal_limit"]
        d=a["mlp_l2"]
        for g,name in (("5","5+5"),("8","8+2")):
            D,P=p["gates"][g]["D"],p["gates"][g]["P"]
            score=np.maximum((d-D)/max(D,1.e-12),(P-prob)/max(1.-P,1.e-12))
            yield "mlp11:"+name,score,(d<=D)&(prob>=P)

def masks():
    m=load(MAN)
    pop=load(PUB/"population.json")
    subset={}
    audit={}
    for i in (5,6,8):
        s=ORDER[i]
        v=m["masks"][s]
        f=ROOT/v["six"]
        require(sha(f)==pop["sensitivity_masks_sha256"][s]==m["sha256"][v["six"]],"Subset hash")
        mask=np.load(f,allow_pickle=False)
        require(len(mask)==v["six_rows"]==support()[i].sum(),"Mask alignment")
        if i==5:
            subset[i]={"A_to_C":mask==b"A_to_C","D_to_J":mask==b"D_to_J"}
            require([int(v.sum()) for v in subset[i].values()]==[13807,8940],"Shulse")
        else:
            sel=ROOT/v["selected"]
            require(sha(sel)==m["sha256"][v["selected"]],"Selected mask")
            subset[i]={"COPILOT":mask}
            audit[s]=dict(selected=int(np.load(sel,allow_pickle=False).sum()),six_retained=int(mask.sum()),
                selected_n=v["selected_rows"],six_n=len(mask),sha256=sha(f))
            require(mask.dtype==bool and (audit[s]["selected"],int(mask.sum()))==
                    ((91012,79274) if i==6 else (29546,28905)),"COPILOT commitments")
    path=ROOT/m["structural_missing_mask"]
    require(sha(path)==pop["structural_missing_sha256"],"Absent gene mask")
    missing=np.load(path,allow_pickle=False)
    require(missing.dtype==bool and missing.shape==(32241,) and missing.sum()==1475,"Structural zeros")
    return subset,audit,missing

def packet(key,model,study,labels,binding):
    folder=FOLDS/job(key)
    path=folder/(model+".npz")
    s=load(folder/"commit.json")
    require(s["identity_sha256"]==binding and s["files"][path.name]==sha(path),"Outer head binding")
    a=read_bundle(path,model,key[-1])
    i,t=key[1],key[3]
    tr=study!=i
    if t is not None:
        tr &= labels!=t
    require(np.array_equal(a["train"],np.flatnonzero(tr)) and np.array_equal(a["query"],np.flatnonzero(study==i)),
            "Outer support")
    return a

def closed_metrics(y,pred):
    result=dict(n=len(y),accuracy=F(int((y==pred).sum()),len(y)))
    f1=[]
    for k,name in enumerate(TISSUES):
        tp=int(((y==k)&(pred==k)).sum())
        n=int((y==k).sum())
        n_pred=int((pred==k).sum())
        v=F(2*tp,n+n_pred) if n+n_pred else F(0)
        f1.append(v)
        result.update({name+"_n":n,name+"_pred":n_pred,name+"_F1":v})
    result.update(macro_F1=mean(f1),macro_F1_present=mean(v for k,v in enumerate(f1) if (y==k).any()))
    return result

def evaluate(binding,progress):
    unlock=load(OUT/"unblind.lock.json")
    require(sha(IDENT)==binding==unlock["identity"] and unlock["heads"]==831 and unlock["policies"]==156
            and len(unlock["commits"])==277 and unlock["policy_lock"]==validate_policies(binding)==sha(POL_SEAL),
            "Unblind lock")
    for key in plan():
        require(sha(FOLDS/job(key)/"commit.json")==unlock["commits"][job(key)],"Commit index changed")
    verify_cache()
    subset,mask_audit,missing=masks()
    study,labels=roster([])
    n_all=arrays()["agi_n"]
    primary,rows,strata,closed,hits=[],[],[],[],[]
    for key in plan()[216:]:
        _,i,_,t=key
        s=ORDER[i]
        held=TISSUES[t] if t is not None else "closed"
        for model in MODEL_FIELDS:
            a=packet(key,model,study,labels,binding)
            y=labels[a["query"]]
            pred=a["classes"][np.argmax(a["logits"],axis=1)]
            if model=="mlp11":
                genes=a["genes"]
                if i==5:
                    hits.append(dict(study=s,held=held,absent_total=1475,hvg_n=2000,hvg_absent=int(missing[genes].sum())))
                if t is not None:
                    n,f=depth(a["query"],genes)
                    groups=[("all",slice(None),None)]
                    groups.extend((k,v,None) for k,v in subset.get(i,{}).items())
                    for q in (.10,.25):
                        cut=float(np.quantile(n_all[a["train"]],q,method="linear"))
                        if (n<=cut).any():
                            groups.append(("detected_q"+str(int(q*100)),n<=cut,cut))
                        else:
                            groups.append(("detected_q"+str(int(q*100)),np.zeros(len(n),bool),cut))
            else:
                require(bitwise(genes,a["genes"]),"Different fold HVGs")
            if t is None:
                for group,idx in {"all":slice(None),**subset.get(i,{})}.items():
                    closed.append(dict(study=s,model=model,stratum=group,**closed_metrics(y[idx],pred[idx])))
                continue
            p=read_policy(key,model)
            require(p["training_roster_sha256"]==array_sha(a["train"]),"Inner-outer roster")
            for method,score,accept in scores(model,a,p,n,f):
                for group,idx,cut in groups:
                    if len(y[idx]):
                        den,modes=operating(score[idx],accept[idx],y[idx],pred[idx],t)
                    else:
                        den=dict(known_n=0,unknown_n=0,endo_n=0)
                        modes={mode:dict.fromkeys(METRICS,None) for mode in MODES}
                    base=dict(study=s,held=held,method=method,**den)
                    if group=="all" and s in NEW and method in (B_METHOD,M_METHOD):
                        primary.append(dict(base,**{mode+"_"+k:modes[mode][k] for mode in MODES
                            for k in ("coverage","unknown_reject","risk","endo")}))
                    for mode in MODES:
                        r=dict(cohort="new" if s in NEW else "old",**base,mode=mode,**modes[mode])
                        if group=="all":
                            rows.append(r)
                        else:
                            strata.append(dict(r,stratum=group,train_cutoff=cut))
        progress(job(key))
    require(len(primary)==56 and len(rows)==52*21*2 and len(hits)==7 and len(closed)==39,"Complete outputs")
    decision=kernel("decision")
    require(decision.CANDIDATE==B_METHOD and decision.REFERENCE==M_METHOD and decision.NEW==NEW,"Decision lock")
    result=decision.judge(primary)
    sensitivities=decision.descriptive_views(primary)
    return dict(primary=primary,rotations=rows,strata=strata,closed=closed,hvg=hits,copilot=mask_audit,
                decision=result,sensitivities=sensitivities)

def grouped(rows,fields):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[x] for x in fields)].append(r)
    out=[]
    for keys,items in sorted(groups.items()):
        row=dict(zip(fields,keys))
        row["units"]=len(items)
        for k in METRICS:
            vals=[r[k] for r in items if r[k] is not None]
            row[k]=mean(vals)
            row[k+"_min"]=min(vals,default=None)
            row[k+"_max"]=max(vals,default=None)
        out.append(row)
    return out

def summary_tables(r):
    rows=r["rotations"]
    study=grouped(rows,("cohort","study","method","mode"))
    tissue=grouped(rows,("cohort","held","method","mode"))
    pooled=grouped(study,("cohort","method","mode"))
    tissue_equal=grouped(tissue,("cohort","method","mode"))
    for v in rows:
        v["tissue_group"]="Columella_LRC" if v["held"] in TERMINAL else "four_separable"
    tissue_groups=grouped(grouped(rows,("cohort","study","method","mode","tissue_group")),
                          ("cohort","tissue_group","method","mode"))
    both={(v["study"],v["held"],v["mode"],v["method"]):v for v in rows}
    diff=[]
    for (s,t,mode,m),v in both.items():
        if m!=B_METHOD:
            continue
        ref=both[(s,t,mode,M_METHOD)]
        diff.append(dict(cohort=v["cohort"],study=s,held=t,mode=mode,**{k:100*(v[k]-ref[k])
            if v[k] is not None and ref[k] is not None else None for k in METRICS}))
    return dict(by_study=study,by_tissue=tissue,study_equal=pooled,tissue_equal=tissue_equal,
        tissue_groups=tissue_groups,contrasts_pp=diff,study_contrasts_pp=grouped(diff,("cohort","study","mode")),
        tissue_contrasts_pp=grouped(diff,("cohort","held","mode")),
        strata_by_study=grouped(r["strata"],("study","stratum","method","mode")))
