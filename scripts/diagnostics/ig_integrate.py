"""Integrated gradients for a frozen logit, including independent direct-gradient checks."""
from pathlib import Path
from copy import deepcopy
import time
import sys
from guard import OUT,OLD,ROOT,require,sha,read,now,exclusive,verify_all
from outputs import HERE,verify,hashset,publish,encode,put,read_csv
from ig_paths import DEST as PROFILES,CLASS,original_fold,ordering,HISTORIC,STUDIES,LABELS,cc,torch_cpu
import numpy as np

DEST=OUT/"ig_integrals"
METHOD=OUT/"IG_METHOD_2026-12-27.md"
MAIN="power4_gl256"
LOW="power4_gl128"
HIGH="power4_gl512"
LEGACY="uniform64_f32"
UNIFORM="uniform64_f64"
ALL=(UNIFORM,LOW,MAIN)
FOCUS=(LEGACY,UNIFORM,LOW,MAIN,HIGH)
SOURCES=[Path(__file__),METHOD,PROFILES/"audit.json",HERE/"ig_paths.py",
         HERE/"representations.py",HERE/"outputs.py",HERE/"guard.py",
         *(OLD/f"out{i}-full-mlp.npz" for i in range(4))]


def rule(name):
    if name in (LEGACY,UNIFORM):
        return (np.arange(64,dtype=float)+.5)/64,np.full(64,1/64)
    panels={LOW:8,MAIN:16,HIGH:32}[name]
    u,v=np.polynomial.legendre.leggauss(16)
    t=((np.arange(panels)[:,None]+(u+1)/2)/panels).ravel()
    alpha=t**4
    w=np.tile(v/(2*panels),panels)*4*t**3
    require(np.all(np.diff(alpha)>0) and alpha.min()>0 and alpha.max()<1 and np.all(w>0),
            "Quadrature support")
    np.testing.assert_allclose([w.sum(),w@alpha,w@(alpha**2)],[1.,.5,1/3],atol=1e-14,rtol=1e-14)
    return alpha,w


def tensors(name,x):
    import torch
    return tuple(torch.as_tensor(a,dtype=x.dtype) for a in rule(name))


def direct(net,x,name):
    """Backpropagate through all 2,000 input features, with no first-layer factorization."""
    import torch
    a,w=tensors(name,x)
    result=[]
    for batch in x.split(8):
        if name==LEGACY:
            path=(a[:,None,None]*batch[None]).flatten(0,1).detach().requires_grad_()
            f=net(path)[:,CLASS]
            grad,=torch.autograd.grad(f.sum(),path)
            result.append(grad.view(len(a),*batch.shape).mean(0)*batch)
        else:
            acc=torch.zeros_like(batch)
            for av,wv in zip(a.split(16),w.split(16)):
                path=(av[:,None,None]*batch[None]).flatten(0,1).detach().requires_grad_()
                g,=torch.autograd.grad(net(path)[:,CLASS].sum(),path)
                acc+=(g.view(len(av),*batch.shape)*wv[:,None,None]).sum(0)
            result.append(acc*batch)
    return torch.cat(result)


def factored(net,x,name):
    """Move the constant transpose of the first linear map outside the quadrature."""
    import torch
    first,ln,act=net.stem
    signal=torch.nn.functional.linear(x,first.weight)
    a,w=tensors(name,x)
    acc=torch.zeros_like(signal)
    for av,wv in zip(a.split(32),w.split(32)):
        h=(av[:,None,None]*signal+first.bias).detach().requires_grad_()
        z=net.after_stem(act(ln(h.flatten(0,1))))[:,CLASS]
        grad,=torch.autograd.grad(z.sum(),h)
        acc+=(grad*wv[:,None,None]).sum(0)
    return x*(acc@first.weight)


def endpoint(net,x):
    import torch
    with torch.no_grad():
        return net(x)[:,CLASS]-net(torch.zeros_like(x))[:,CLASS]


def stats(values):
    if len(values)==0:
        return dict(median=None,p95=None,maximum=None)
    q=np.quantile(values,[.5,.95,1.],method="linear")
    return dict(zip(("median","p95","maximum"),map(float,q)))


def residuals(change,error):
    check=np.abs(change)>0
    absolute=np.abs(error)
    raw=absolute[check]/np.abs(change[check])
    scaled=absolute/np.maximum(np.abs(change),1.)
    return dict(n=len(change),relative_n=int(check.sum()),zero_delta=int((~check).sum()),
                below_one=int((np.abs(change)<1).sum()),**{key+"_"+op:value for key,v in
                   (("unfloored",raw),("protocol",scaled),("absolute",absolute))
                   for op,value in stats(v).items()},above_5pct=int(np.sum(scaled>=.05)),
                pass_p95=bool(np.quantile(scaled,.95)<.05))


def result_files(i):
    return DEST/f"out{i}.npz",DEST/f"out{i}.json"


def matches(i,sig):
    p,r=result_files(i)
    if not r.exists():
        return False
    report=read(r)
    require(report["sha256"]==sha(p) and report["fold"]==i and report["identity"]==sig,p)
    return True


def process(i,c,sig):
    torch=torch_cpu()
    start=time.monotonic()
    model,x,z,q,ids,labels=original_fold(c,i)
    net=deepcopy(model).double()
    primary=np.flatnonzero(labels==CLASS)
    preview=np.array(ordering(ids,labels==CLASS)[:5])
    recorded=[int(r["closed_row"]) for r in read_csv(PROFILES/"samples.csv") if r["study"]==STUDIES[i]]
    require(np.array_equal(q[preview],recorded),"Preview alignment")
    xp=torch.from_numpy(x[preview]).double()
    qa={}
    for method in (UNIFORM,MAIN):
        g0=direct(net,xp,method)
        g1=factored(net,xp,method)
        torch.testing.assert_close(g0,g1,atol=1e-10,rtol=1e-10)
        qa[method]=dict(max_abs=float((g0-g1).abs().max()),
                        max_sum_abs=float((g0.sum(1)-g1.sum(1)).abs().max()))
    print(now(),STUDIES[i],"direct/factored comparisons",qa,flush=True)
    primary32=torch.from_numpy(x[primary])
    with torch.no_grad():
        delta32=endpoint(model,primary32)
    old=direct(model,primary32,LEGACY)
    with np.load(OLD/f"out{i}-full-mlp.npz",allow_pickle=False) as f:
        genes=f["genes"]
    out=dict(query=q,label=labels,primary=primary,preview=preview,
             delta32=delta32.numpy(),sum32=old.sum(1).numpy(),error32=(old.sum(1)-delta32).numpy(),
             genes=genes)
    del old,primary32
    print(now(),STUDIES[i],"float32 midpoint reference",len(primary),flush=True)
    n=len(q)
    out["delta64"]=np.empty(n,float)
    out["phi_primary"]=np.empty((len(primary),x.shape[1]),float)
    for method in (UNIFORM,LOW,MAIN):
        out["sum_"+method]=np.empty(n,float)
    out["sum_"+HIGH]=np.empty(len(primary),float)
    for name,count in [("coarse",n),("fine",len(primary))]:
        for field in ("l1","max_feature","sum_abs"):
            out[f"{name}_{field}"]=np.empty(count,float)

    def shift(key,idx,less,more):
        err=more-less
        out[key+"_l1"][idx]=err.abs().sum(1).numpy()
        out[key+"_max_feature"][idx]=err.abs().amax(1).numpy()
        out[key+"_sum_abs"][idx]=err.sum(1).abs().numpy()

    for lo in range(0,n,128):
        hi=min(n,lo+128)
        section=slice(lo,hi)
        xb=torch.from_numpy(x[section]).double()
        out["delta64"][section]=endpoint(net,xb).numpy()
        out["sum_"+UNIFORM][section]=factored(net,xb,UNIFORM).sum(1).numpy()
        less=factored(net,xb,LOW)
        phi=factored(net,xb,MAIN)
        out["sum_"+LOW][section]=less.sum(1).numpy()
        out["sum_"+MAIN][section]=phi.sum(1).numpy()
        shift("coarse",section,less,phi)
        a,b=np.searchsorted(primary,[lo,hi])
        if b>a:
            m=primary[a:b]-lo
            more=factored(net,xb[m],HIGH)
            out["phi_primary"][a:b]=phi[m].numpy()
            out["sum_"+HIGH][a:b]=more.sum(1).numpy()
            shift("fine",slice(a,b),phi[m],more)
        if hi==n or hi%2048==0:
            print(now(),STUDIES[i],hi,"/",n,flush=True)
    for key,values in out.items():
        require(np.isfinite(values).all(),key)
    np.testing.assert_allclose(out["phi_primary"].sum(1),out["sum_"+MAIN][primary],
                               rtol=1e-11,atol=1e-11)
    path,r=result_files(i)
    tmp=path.with_suffix(".npz.part")
    with tmp.open("wb") as f:
        np.savez(f,**out)
    with np.load(tmp,allow_pickle=False) as f:
        require(all(np.array_equal(f[k],v) for k,v in out.items()),"Integral save check")
    require(not path.exists() and not r.exists(),"Integral output collision")
    tmp.rename(path)
    info=dict(fold=i,identity=sig,sha256=sha(path),direct_checks=qa,
              n=n,primary_n=len(primary),elapsed_s=round(time.monotonic()-start,2),finished=now(),
              endpoint_difference_max=float(np.max(np.abs(out["delta32"]-out["delta64"][primary]))))
    put(r,encode(info))
    print(now(),STUDIES[i],"verified",info,flush=True)


def summarize(sig):
    grouped={}
    convergence={}
    sources=[*SOURCES,DEST/"identity.json"]
    for i,study in enumerate(STUDIES):
        require(matches(i,sig),"Missing integral packet")
        path,r=result_files(i)
        sources.extend((path,r))
        with np.load(path,allow_pickle=False) as f:
            ix=f["primary"]
            require(np.array_equal(ix,np.flatnonzero(f["label"]==CLASS)),"Index error")
            for method in FOCUS:
                if method==LEGACY:
                    delta,error=f["delta32"].astype(float),f["error32"].astype(float)
                else:
                    delta=f["delta64"][ix] if method==HIGH else f["delta64"]
                    error=f["sum_"+method]-delta
                for group in (["primary"] if method in (LEGACY,HIGH)
                              else ["primary","all_cells",*LABELS]):
                    scale=np.arange(len(delta))
                    if group=="primary" and method not in (LEGACY,HIGH):
                        scale=ix
                    elif group in LABELS:
                        scale=np.flatnonzero(f["label"]==LABELS.index(group))
                    for s in (study,"pooled"):
                        grouped.setdefault((s,group,method),[]).append((delta[scale],error[scale]))
            for key in ("coarse","fine"):
                for group in (["primary"] if key=="fine" else ["primary","all_cells"]):
                    for field in ("l1","max_feature","sum_abs"):
                        a=f[key+"_"+field]
                        if group=="primary" and key=="coarse":
                            a=a[ix]
                        for s in (study,"pooled"):
                            convergence.setdefault((s,group,key,field),[]).append(a)
    reports=[]
    for (s,g,m),arrays in grouped.items():
        delta,error=(np.concatenate(v) for v in zip(*arrays))
        row=dict(study=s,group=g,method=m,**residuals(delta,error))
        reports.append(row)
        if s=="pooled" and g in ("primary","all_cells"):
            require(len(delta)==(4879 if g=="primary" else 52384),"Population")
            print(row,flush=True)
    shifts=[dict(study=s,group=g,comparison="128_to_256" if k=="coarse" else "256_to_512",
                 error=field,**stats(np.concatenate(v))) for (s,g,k,field),v in convergence.items()]
    require(len(reports)==130 and len(shifts)==45,"Coverage")
    publish(DEST,dict(residuals=reports,convergence=shifts),sources,dict(
            cells=52384,primary=4879,main=MAIN,raw_zero_policy="exclude_exact_zeros_only",
            label=LABELS[CLASS],threshold=.05,precision="float64",control_precision="float32"))


def run():
    verify_all()
    verify(PROFILES)
    require(sha(PROFILES/"audit.json")=="ef9e58d9669d39abe17d9f30748c46e322b7d61fba197a802f3f8b3c33bee46e",
            "Verified trajectory provenance")
    ref=read(PROFILES/"v121_reference.json")
    require(all(sha(Path(ref["root"])/p)==h for p,h in ref["sha256"].items()),"Legacy files changed")
    sig=put(DEST/"identity.json",encode(dict(sources=hashset(SOURCES),alpha="t^4",
              nodes=[128,256,512],order=16,midpoint=64,baseline=0,target=CLASS,device="cpu")))
    c=cc.Cohort()
    for i in range(4):
        if not matches(i,sig):
            process(i,c,sig)
    summarize(sig)


if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:
        print(verify(DEST)["details"])
    else:
        with exclusive():
            run()
