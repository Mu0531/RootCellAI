"""Native raw-score attribution, fixed ranking and marker enrichment."""
import numpy as np
from scipy.stats import hypergeom, spearmanr

from .runtime import THREADS, require


def ig(torch, net, x, target):
    require(x.is_cuda and x.dtype == torch.float32 and not net.training, "IG precision or mode")
    parts = []
    for batch in x.split(8):
        alpha = (torch.arange(64, device=x.device, dtype=x.dtype) + .5) / 64
        path = (alpha[:, None, None]*batch[None]).flatten(0,1).detach().requires_grad_()
        out = net(path)[:, target]
        grad, = torch.autograd.grad(out.sum(), path)
        parts.append(grad.view(64, *batch.shape).mean(0) * batch)
    phi = torch.cat(parts)
    with torch.no_grad():
        delta = net(x)[:, target] - net(torch.zeros_like(x))[:, target]
    require(torch.isfinite(phi).all().item() and torch.isfinite(delta).all().item(), "Nonfinite IG")
    return phi, delta


def tree(booster, x, target):
    blocks, errors = [], []
    for start in range(0,len(x),128):
        v = x[start:start+128]
        raw = booster.predict(v, raw_score=True, num_threads=THREADS)
        full = booster.predict(v, pred_contrib=True, num_threads=THREADS)
        values = full.reshape(len(v),raw.shape[1],v.shape[1]+1)
        total = values[:,:,:-1].sum(2) + values[:,:,-1]
        np.testing.assert_allclose(total, raw, atol=1e-5, rtol=1e-5)
        blocks.append(values[:,target,:-1].copy())
        errors.append(np.abs(total-raw).max(axis=1))
    return np.vstack(blocks), np.concatenate(errors)


def ranking(genes, score, positive):
    require(len(set(genes)) == len(score) and np.isfinite(score).all(), "Rank input")
    order = np.lexsort((genes, -score))
    if positive:
        order = order[score[order]>0]
    return order[:50]


def stability(a,b):
    ga,gb = set(a["genes"]),set(b["genes"])
    shared = sorted(ga&gb)
    x,y = (dict(zip(r["genes"],r["scores"])) for r in (a,b))
    left,right = ([v[g] for g in shared] for v in (x,y))
    p,q = set(a["top"]),set(b["top"])
    rho = float(spearmanr(left,right).statistic) if min(len(set(left)),len(set(right)))>1 else None
    return dict(shared=len(shared),only_left=len(ga-gb),only_right=len(gb-ga),
                zeros_left=left.count(0),zeros_right=right.count(0),spearman=rho,
                intersection=len(p&q),union=len(p|q),jaccard=len(p&q)/len(p|q) if p|q else None)


def enrichment(background, top, panel):
    bg, selected = set(background), set(top)
    require(selected<=bg and len(selected)==len(top), "Invalid enrichment rank")
    markers = bg & set(panel)
    n,m,k,x = len(bg),len(markers),len(selected),len(selected&markers)
    b,c,d = k-x,m-x,n-m-k+x
    odds = x*d/(b*c) if b*c else ("Inf" if x*d else None)
    valid = 0<m<n and k>0
    p = float(hypergeom.sf(x-1,n,m,k)) if valid else None
    return dict(N=n,M=m,k=k,x=x,loci="|".join(sorted(selected&markers)) or None,
                a=x,b=b,c=c,d=d,odds_ratio=odds,evaluable=int(valid),p=p,
                bh_input=p if valid else 1.)


def bh(p):
    p = np.asarray(p,float)
    order = np.argsort(p,kind="stable")
    adjusted = np.minimum.accumulate((len(p)*p[order]/np.arange(1,len(p)+1))[::-1])[::-1]
    return np.minimum(adjusted,1.)[np.argsort(order)]
