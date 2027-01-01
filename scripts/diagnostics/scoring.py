"""Array-only calibration, selective prediction and detection metrics."""
from dataclasses import dataclass
from math import lcm
from statistics import NormalDist
import numpy as np
from scipy.special import softmax,logsumexp,xlogy
from scipy.stats import rankdata
from rootcellai.uncertainty.selection import fit_thresholds,acceptance_weights

SINGLE=("max_logit","energy","entropy","detected","fraction","mahal_mlp","mahal_pca")
POINT_KEYS=("auroc","fpr95","fpr95_linear","tpr95_step","matched_coverage",
            "matched_unknown_accept","matched_unknown_reject","matched_risk","matched_gap",
            "deployed_coverage","deployed_unknown_accept","deployed_unknown_reject",
            "deployed_risk","deployed_gap","deploy_deviation")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def wilson(hits,n):
    if n==0:
        return None,None
    z=NormalDist().inv_cdf(.975)
    p=hits/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return max(0.,center-half),min(1.,center+half)


def classification(logits,y,temp):
    """Known cells only. y indexes columns in the same order as the logits."""
    z=np.asarray(logits,dtype=np.float64)/temp
    n,k=z.shape
    check(len(y)==n and np.array_equal(np.unique(y),np.arange(k)),"Known classes missing")
    pred=z.argmax(1)
    p=softmax(z,axis=1)
    conf=p.max(axis=1)
    correct=pred==y
    groups=np.searchsorted(np.arange(1,15)/15,conf,side="right")
    bins=[]
    ece=0.
    for j in range(15):
        sel=groups==j
        count=int(sel.sum())
        hits=int(correct[sel].sum())
        low,high=wilson(hits,count)
        acc=hits/count if count else None
        avg=float(conf[sel].mean()) if count else None
        if count:
            ece+=count*abs(acc-avg)/n
        bins.append(dict(bin=j,lower=j/15,upper=(j+1)/15,n=count,correct=hits,confidence=avg,
                         accuracy=acc,wilson_lo=low,wilson_hi=high))
    nll=float((logsumexp(z,axis=1)-z[np.arange(n),y]).mean())
    brier=float(np.square(p-np.eye(k)[y]).sum(1).mean())
    cm=np.bincount(k*y+pred,minlength=k*k).reshape(k,k)
    f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    order=np.argsort(-conf,kind="stable")
    end=np.flatnonzero(np.r_[np.diff(conf[order])!=0,True])+1
    risk=np.cumsum(~correct[order])[end-1]/end
    aurc=float(np.dot(np.diff(np.r_[0,end]),risk)/n)
    return dict(n=n,accuracy=float(correct.mean()),macro_f1=float(f1.mean()),nll=nll,
                brier=brier,ece15=float(ece),aurc=aurc),f1,cm,bins


def quantile(score,domain):
    """First inclusive 90% threshold with exact equal-domain integer weights."""
    check(score.ndim==1 and score.shape==domain.shape and np.isfinite(score).all(),"Calibration shape")
    _,codes,counts=np.unique(domain,return_inverse=True,return_counts=True)
    unit=lcm(*map(int,counts))
    check(len(counts)>0 and 10*unit*len(counts)<2**63,"Domain weights")
    w=(unit//counts)[codes]
    order=np.argsort(score,kind="stable")
    j=np.searchsorted(np.cumsum(w[order])*10,9*unit*len(counts))
    return float(score[order[j]])


def at(score,known,numerator,denominator):
    """Return tie-interpolated acceptance and the inclusive threshold for a target coverage."""
    n=int(known.sum())
    k=(numerator*n-1)//denominator
    edge=np.partition(score[known],k)[k]
    low=score<edge
    eq=score==edge
    f=(numerator*n-denominator*np.sum(low&known))/(denominator*np.sum(eq&known))
    check(0<f<=1,"Invalid interpolation")
    return low.astype(float)+eq*f,edge


def detection(score,known):
    check(score.shape==known.shape and np.isfinite(score).all() and known.any() and not known.all(),
          "Two outcomes required")
    n=int(known.sum())
    auc=(rankdata(-score)[known].sum()-n*(n+1)/2)/(n*(len(known)-n))
    w,edge=at(score,known,19,20)
    return dict(auroc=float(auc),fpr95=float(np.mean(score[~known]<=edge)),
                fpr95_linear=float(w[~known].mean()),tpr95_step=float(np.mean(score[known]<=edge)))


def point(score,accepted,known,correct,focus):
    r=detection(score,known)
    for kind,w in (("matched",acceptance_weights(score,known)),("deployed",accepted.astype(float))):
        total=w[known].sum()
        cov=float(w[known].mean())
        unk=float(w[~known].mean())
        risk=float(w[known&~correct].sum()/total) if total else None
        gap=abs(float(w[known&focus].mean())-cov) if np.any(known&focus) else None
        r.update({kind+"_coverage":cov,kind+"_unknown_accept":unk,kind+"_unknown_reject":1-unk,
                  kind+"_risk":risk,kind+"_gap":gap})
    r["deploy_deviation"]=abs(r["deployed_coverage"]-.9)
    check(abs(r["matched_coverage"]-.9)<1e-12,"Ranking coverage")
    return r


def probabilities(z,t):
    return softmax(np.asarray(z,dtype=np.float64)/t,axis=1)


def component_scores(packet,temp):
    z=np.asarray(packet["logits"],dtype=float)
    p=probabilities(z,temp)
    vals=dict(max_logit=-z.max(1),energy=-temp*logsumexp(z/temp,axis=1),
              entropy=-xlogy(p,p).sum(1))
    for name in ("detected","fraction"):
        if name in packet:
            vals[name]=-np.asarray(packet[name],dtype=float)
    for name in ("mahal_mlp","mahal_pca"):
        if name in packet:
            vals[name]=packet[name]
    return vals


class ClassReference:
    def __init__(self,p,y,domain):
        self.k=p.shape[1]
        self.pooled=[]
        self.separate=[]
        for j in range(self.k):
            self.pooled.append(np.sort(p[y==j,j]))
            self.separate.append([np.sort(p[(y==j)&(domain==s),j]) for s in np.unique(domain)])
        check(all(len(x)>0 for group in self.separate for x in group),"Missing reference class")

    def values(self,p):
        def finite(a,v):
            return (1+np.searchsorted(a,v,side="right"))/(len(a)+1)
        balanced=np.empty_like(p,dtype=float)
        pooled=np.empty_like(p,dtype=float)
        for j in range(self.k):
            balanced[:,j]=np.mean([finite(a,p[:,j]) for a in self.separate[j]],axis=0)
            pooled[:,j]=finite(self.pooled[j],p[:,j])
        return dict(class_p_equal=balanced,class_p_pooled=pooled)


@dataclass
class Decision:
    score: np.ndarray
    keep: np.ndarray


class Scorer:
    """Build only inner-study policies. No query labels or query observations enter this object."""
    def __init__(self,packet,y,domains,views):
        self.views=tuple(views)
        self.locks={v:fit_thresholds(packet["logits"],y,packet[v],domains) for v in views}
        self.msp=self.locks[views[0]][0]
        self.temp=self.msp["T"]
        check(all(lock[0]==self.msp for lock in self.locks.values()),"Unequal MSP policies")
        self.limits={}
        for k,x in component_scores(packet,self.temp).items():
            self.limits[k]=quantile(x,domains)
        for k in self.views:
            self.limits[k]=quantile(packet[k],domains)
        p=probabilities(packet["logits"],self.temp)
        self.reference=ClassReference(p,y,domains)
        pred=p.argmax(1)
        self.predicted=[]
        for j in range(p.shape[1]):
            chosen=pred==j
            n=int(chosen.sum())
            cut=-quantile(-p[chosen,j],domains[chosen]) if n>=50 else self.msp["P"]
            self.predicted.append(dict(n=n,cut=cut,global_fallback=n<50))

    def policies(self):
        return dict(locks=self.locks,limits=self.limits,predicted=self.predicted,
                    p_alpha=.1,class_counts=[list(map(len,group)) for group in self.reference.separate])

    def apply(self,packet):
        p=probabilities(packet["logits"],self.temp)
        conf=p.max(axis=1)
        choices={"msp_b":Decision(1-conf,conf>=self.msp["P"])}
        thresholds=np.array([v["cut"] for v in self.predicted])[p.argmax(1)]
        choices["predicted_msp"]=Decision((thresholds-conf)/np.maximum(1-thresholds,1e-12),
                                           conf>=thresholds)
        for key,val in component_scores(packet,self.temp).items():
            choices[key]=Decision(val,val<=self.limits[key])
        sets=self.reference.values(p)
        for name,v in sets.items():
            best=v.max(1)
            choices[name]=Decision(1-best,best>.1)
        for name in self.views:
            d=packet[name]
            choices[name]=Decision(d,d<=self.limits[name])
            for b in (5,8):
                policy=self.locks[name][b]
                cap,threshold=policy["D"],policy["P"]
                score=np.maximum((d-cap)/max(cap,1e-12),(threshold-conf)/max(1-threshold,1e-12))
                choices[f"{name}_gate{b}"]=Decision(score,(d<=cap)&(conf>=threshold))
        return choices,sets
