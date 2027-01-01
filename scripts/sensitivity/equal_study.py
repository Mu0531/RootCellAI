"""Array-only calibration. Study masses and all boundary comparisons are Python integers."""
import math
from statistics import fmean
import operator
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp,softmax,xlogy

def integer(value):
    if isinstance(value,(bool,np.bool_)):raise ValueError('Integer required')
    try:return int(operator.index(value))
    except TypeError as e:raise ValueError('Integer required') from e

def equal_mass(counts):
    ns=tuple(integer(k) for k in counts)
    if not ns or min(ns)<1:raise ValueError('Nonempty studies required')
    unit=math.lcm(*ns)
    return unit,tuple(unit//n for n in ns)

@dataclass(frozen=True)
class Weights:
    counts: tuple
    unit: int
    total: int
    rows: tuple

    @classmethod
    def build(cls,domain):
        domain=np.asarray(domain)
        if domain.ndim!=1 or not len(domain):raise ValueError('Missing study assignments')
        if domain.dtype.kind in 'fc' and not np.isfinite(domain).all():raise ValueError('Invalid study')
        _,codes,n=np.unique(domain,return_inverse=True,return_counts=True)
        counts=tuple(map(int,n))
        unit,per_row=equal_mass(counts)
        rows=tuple(per_row[j] for j in codes.tolist())
        total=unit*len(counts)
        if sum(rows)!=total:raise ArithmeticError('Unequal study mass')
        return cls(counts,unit,total,rows)

    def loss_weights(self):
        """Only the real-valued calibration loss uses floats. Preserve the old reduction order."""
        if self.total.bit_length()<980:
            return np.fromiter(self.rows,dtype=np.float64,count=len(self.rows))
        return np.fromiter((w/self.unit for w in self.rows),dtype=np.float64,count=len(self.rows))

def cut_ordered(values,weights,total,numerator=9,denominator=10,*,nearest=False):
    """Take the first inclusive crossing, or the nearest whole tie group.

    Input rows have already been ordered from most acceptable to least acceptable.
    A partial sample keeps the original total as its denominator.
    """
    total,n,d=map(integer,(total,numerator,denominator))
    if not 0<n<=d or total<=0 or not len(values) or len(values)!=len(weights):
        raise ValueError('Empty or inconsistent quantile')
    target=n*total
    chosen=None
    distance=None
    mass=0
    for j,w in enumerate(weights):
        w=integer(w)
        if w<=0:raise ValueError('Nonpositive row weight')
        mass+=w
        if j+1<len(values) and values[j]==values[j+1]:continue
        err=d*mass-target
        if nearest and (distance is None or abs(err)<distance):
            distance=abs(err)
            chosen=(float(values[j]),mass)
        if err>=0:
            return chosen if nearest else (float(values[j]),mass)
    if chosen is None:raise ValueError('Coverage not reachable')
    return chosen

def select(values,plan,numerator=9,denominator=10,*,mask=None,high=False,nearest=False):
    x=np.asarray(values,dtype=float)
    if x.shape!=(len(plan.rows),) or not np.isfinite(x).all():
        raise ValueError('Aligned finite score vector required')
    if mask is None:mask=np.ones(len(x),bool)
    if np.shape(mask)!=x.shape or np.asarray(mask).dtype.kind!='b':raise ValueError('Mask')
    ix=np.flatnonzero(mask)
    ix=ix[np.argsort(-x[ix] if high else x[ix],kind='stable')]
    return cut_ordered(x[ix].tolist(),[plan.rows[k] for k in ix.tolist()],plan.total,numerator,denominator,
                       nearest=nearest)

def quantile(score,domain,numerator=9,denominator=10):
    return select(score,Weights.build(domain),numerator,denominator)[0]

def temperature(z,y,plan):
    z=np.asarray(z,dtype=float)
    y=np.asarray(y)
    n=len(plan.rows)
    if (z.ndim!=2 or z.shape[0]!=n or z.shape[1]<2 or y.shape!=(n,)
            or y.dtype.kind not in 'iu' or not np.isfinite(z).all()
            or np.any(y<0) or np.any(y>=z.shape[1])):
        raise ValueError('Expected known-only inner logits')
    weights=plan.loss_weights()
    def nll(t):
        scores=z/t
        loss=logsumexp(scores,axis=1)-scores[np.arange(n),y]
        return float(np.average(loss,weights=weights))
    fit=minimize_scalar(lambda u:nll(np.exp(u)),method='bounded',
                        bounds=(np.log(.05),np.log(20.)),options={'xatol':1e-10})
    if not fit.success:raise ValueError('Temperature optimization failed')
    return min((1.,.05,20.,float(np.exp(fit.x))),key=lambda t:(nll(t),abs(np.log(t)),t))

def gates(p,distance,plan,temp):
    dist=np.asarray(distance)
    if dist.shape!=p.shape or not np.isfinite(dist).all() or np.any(dist<0):raise ValueError('Distance')
    locks={}
    for b in (0,5,8):
        cap=select(dist,plan,100-b,100)[0] if b else None
        passed=dist<=cap if b else None
        limit,mass=select(p,plan,mask=passed,high=True,nearest=bool(b))
        locks[b]=dict(T=temp,D=cap,P=limit,coverage=mass/plan.total)
    return locks

def fit_thresholds(logits,true_column,distance,domain):
    plan=Weights.build(domain)
    temp=temperature(logits,true_column,plan)
    p=softmax(np.asarray(logits,dtype=float)/temp,axis=1).max(axis=1)
    return gates(p,distance,plan,temp)

def fit_policies(packet,y,domain,views,*,allow_partial=False):
    """Input is restricted to internal calibration rows, without outer observations."""
    z=np.asarray(packet['logits'],dtype=float)
    y=np.asarray(y)
    domain=np.asarray(domain)
    views=tuple(views)
    if not views:raise ValueError('No views')
    plan=Weights.build(domain)
    temp=temperature(z,y,plan)
    p=softmax(z/temp,axis=1)
    msp=p.max(1)
    locks={k:gates(msp,packet[k],plan,temp) for k in views}
    score={'max_logit':-z.max(1),'energy':-temp*logsumexp(z/temp,axis=1),'entropy':-xlogy(p,p).sum(1)}
    for k in ('detected','fraction'):
        if k in packet:score[k]=-np.asarray(packet[k],dtype=float)
    for k in (*views,'mahal_mlp','mahal_pca'):
        if k in packet:score[k]=packet[k]
    limits={k:select(v,plan)[0] for k,v in score.items()}
    pred=p.argmax(1)
    by_class=[]
    counts=[]
    best_equal=np.zeros(len(p))
    best_pool=np.zeros(len(p))
    groups=[domain==g for g in np.unique(domain)]
    def prob(a,v):
        return (1+np.searchsorted(np.sort(a),v,side='right'))/(1+len(a))
    for j in range(p.shape[1]):
        chosen=pred==j
        n=int(chosen.sum())
        threshold=-quantile(-p[chosen,j],domain[chosen]) if n>=50 else locks[views[0]][0]['P']
        by_class.append(dict(n=n,cut=threshold,global_fallback=n<50))
        ref=[p[(y==j)&g,j] for g in groups]
        counts.append([len(a) for a in ref])
        if not min(counts[-1]):
            if not allow_partial:raise ValueError('Incomplete class-specific reference')
        else:
            best_equal=np.maximum(best_equal,np.mean([prob(a,p[:,j]) for a in ref],axis=0))
            best_pool=np.maximum(best_pool,prob(p[y==j,j],p[:,j]))
    if any(0 in group for group in counts):
        return dict(locks=locks,limits=limits,predicted=by_class,p_alpha=None,class_counts=counts,
                    p_budget={},calibration={},inner_counts=list(plan.counts),
                    conformal_status='unavailable: incomplete study by class reference')
    p_budget={}
    coverage={}
    for k,v in [('p90_equal',1-best_equal),('p90_pooled',1-best_pool)]:
        limit=select(v,plan)[0]
        p_budget[k]=limit
        coverage[k]=dict(inclusive=fmean(float((v[g]<=limit).mean()) for g in groups),
                         strict=fmean(float((v[g]<limit).mean()) for g in groups))
    return dict(locks=locks,limits=limits,predicted=by_class,p_alpha=.1,class_counts=counts,
                p_budget=p_budget,calibration=coverage,inner_counts=list(plan.counts))
