"""Purely synthetic tests for the non-gate branches. No outer heads or labels."""
from common import *
from policies import Mass,temperature,raw_scores
from evaluate import (operating,scores,closed_metrics,B_METHOD,M_METHOD,MODES,METRICS,F)
from report import render
from splits import job,plan
import numpy as np

def run():
    execution()
    from fit import torch,DEVICE,embedding,train_net,linear_logits,train_logreg,threads
    from trees import fit_tree,native,tree_logits
    from storage_contract import check_bundle,MODEL_FIELDS
    from cpu_fit import weights
    from retention import by_view
    validate=load(ENV)["threads"]
    rng=np.random.default_rng(SEED)
    y=np.arange(36,dtype=np.int64)%6
    den,metrics=operating(np.ones(36),np.ones(36,bool),y,y,0)
    require(metrics["matched"]["unknown_reject"]==F(1,10) and metrics["matched"]["auroc"]==F(1,2)
            and metrics["matched"]["gap"]==0 and metrics["matched"]["risk"]==0,"Tie interpolation")
    mass=Mass([2,4,1,3,5,4,6,2])
    a=np.arange(sum(mass.n),dtype=float)%5
    require(mass.limit(a)==4 and mass.limit(a,95)==4 and mass.limit(a,valid=a<=4,nearest=True) in (3,4),"Mass")
    z=rng.standard_normal((len(a),5))
    T=temperature(z,a.astype(int),mass.starts)
    p=dict(temperature=T,limits=dict.fromkeys(("max_logit","entropy","energy","fraction","detected"),0),
           gates={k:dict(P=.4,D=.5,mahal_limit=.6) for k in ("0","5","8")})
    methods=[name for m in MODEL_FIELDS for name,_,_ in scores(m,dict(logits=z,mlp_l2=a,mahal_mlp=a),p,a,a)]
    require(len(set(methods))==21,"Score inventory")
    fake=dict(known_n=30,unknown_n=6,endo_n=6,**dict.fromkeys(METRICS,F(1,2)))
    rotations=[dict(cohort="new" if i>=4 else "old",study=ORDER[i],held=TISSUES[t],method=m,mode=mode,**fake)
               for _,i,_,t in plan()[216:268] for m in methods for mode in MODES]
    closed=[dict(study=s,model=m,stratum="all",**closed_metrics(y,y)) for s in ORDER for m in MODEL_FIELDS]
    summary=dict(rejection_improvement_pp=0.,risk_delta_pp=0.,gap_delta_pp=0.,locked_mad_pp=0.)
    payload,counts=render(dict(rotations=rotations,closed=closed,hvg=[dict(held="closed",hvg_absent=0)],
            primary=[dict(example=F(9,10))],strata=[dict(rotations[0],stratum="COPILOT")],copilot={},
            decision=dict(summary,confirmed=False,criteria=[False]*4,positive=0,secondary_study_equal_gap_pp=0.),
            sensitivities=dict(laboratory_clusters=summary,ten_x_only=summary)))
    require(counts["by_study"]==378 and counts["by_tissue"]==504 and counts["study_equal"]==84
            and counts["contrasts_pp"]==104 and counts["rotations"]==2184 and b"9/10" in payload["primary_exact.csv"],
            "Report shape")
    y=np.arange(768,dtype=np.int64)%6
    x=rng.standard_normal((len(y),2000),dtype=np.float32)
    q=x[:36].copy()
    net,features=train_net(x,y,6)
    _,nn=embedding(net,torch.from_numpy(q).to(DEVICE),query=True)
    packets=dict(mlp11=dict(weights(net),logits=nn))
    del net,features
    torch.cuda.empty_cache()
    with threads(validate["lightgbm"]):
        tree=fit_tree(x,y,validate["lightgbm"],6)
        packets["lightgbm"]=dict(booster=native(tree),logits=tree_logits(tree,q,validate["lightgbm"]))
    with threads(validate["logreg"]):
        from gpu64 import train_gpu
        lr=train_gpu(torch.from_numpy(x).to(DEVICE),y,6)
        packets["logreg"]=dict(lr,logits=linear_logits(lr,q))
    for m,d in packets.items():
        d.update(mean=np.zeros(2000),scale=np.ones(2000),genes=np.arange(2000,dtype=np.int32),
                 query=np.arange(36,dtype=np.int32),train=np.arange(36,36+len(y),dtype=np.int32),
                 classes=np.arange(6,dtype=np.int8))
        check_bundle(m,d,None,full=True)
        require(set(by_view(d,m,{"synthetic":d["query"]},None)["synthetic"])=={"logits"},"Closed view")

if __name__=="__main__":
    run()
