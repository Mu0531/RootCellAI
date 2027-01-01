"""Zero-baseline accuracy and convergence for the same 4,879 labeled cells."""
from origin import (OUT,OLD,HERE,ROOT,read,require,sha,array_sha,now,save_npz,store,put,csv_data,rows)
from run import verified
from copy import deepcopy

D=OUT/"zero"


def tasks():
    return [f"out{i}" for i in range(4)]


def sources():
    import integration as ig
    import auxiliary
    verified("score")
    verified("auxiliary")
    return ig.code()+[auxiliary.D/"audit.json",OUT/"score/audit.json"]


def guard(job):
    import acceptance
    acceptance.gate()
    require(job in tasks(),"IG fold")


def execute(job):
    import integration as ig
    import numpy as np
    import torch
    o=int(job[-1])
    net32,x32,_,meta=ig.get_fold(o)
    net=deepcopy(net32).double()
    n=len(x32)
    z0=torch.zeros((1,2000),dtype=torch.float64)
    idx=meta["preview"]
    subset=x32[idx].double()
    diffs={}
    rules={m:ig.quadrature(m) for m in (ig.UNIFORM,ig.LOW,ig.MAIN,ig.HIGH)}
    for method in (ig.UNIFORM,ig.MAIN):
        a=ig.direct(net,subset,method)
        b,_=ig.integrate(net,subset,z0,rules[method])
        torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
        diffs[method]=float((a-b).abs().max())
    with torch.no_grad():
        delta32=ig.endpoint(net32,x32)
    old=ig.direct(net32,x32,ig.MID32)
    data=dict(**meta,delta32=ig.checked_native(delta32),sum32=ig.checked_native(old.sum(1)),
              error32=ig.checked_native(old.sum(1)-delta32),delta64=np.empty(n),
              phi=np.empty((n,2000)),early_abs=np.empty(n))
    del old
    for m in rules:
        data["sum_"+m]=np.empty(n)
    for pair in ("coarse","fine"):
        for col in ("l1","max_feature","sum_abs"):
            data[pair+"_"+col]=np.empty(n)
    for start in range(0,n,128):
        span=slice(start,min(start+128,n))
        x=x32[span].double()
        with torch.no_grad():
            data["delta64"][span]=ig.endpoint(net,x).numpy()
            data["early_abs"][span]=ig.endpoint(net,.01*x).abs().numpy()
        vectors={}
        for m,rule in rules.items():
            phi,_=ig.integrate(net,x,z0,rule)
            data["sum_"+m][span]=phi.sum(1).numpy()
            vectors[m]=phi
        data["phi"][span]=vectors[ig.MAIN].numpy()
        for key,m1,m2 in [("coarse",ig.LOW,ig.MAIN),("fine",ig.MAIN,ig.HIGH)]:
            for col,v in ig.compare_vectors(vectors[m1],vectors[m2]).items():
                data[key+"_"+col][span]=v
        if start%512==0:
            print(now(),job,span.stop,"/",n,flush=True)
    np.testing.assert_allclose(data["sum_"+ig.MAIN],data["phi"].sum(1),atol=1e-11,rtol=1e-11)
    p=D/(job+".npz")
    save_npz(p,data)
    summary=ig.residuals(data["delta64"],data["sum_"+ig.MAIN]-data["delta64"])
    return [p],dict(primary=n,query_sha256=array_sha(meta["query"]),model="mlp11",endpoints="native_and_double",
                    direct_max_abs=diffs,main_protocol_p95=summary["protocol_p95"],pass_p95=summary["pass_p95"])


def completed(job):
    r=read(D/"receipts"/(job+".json"))["details"]
    require(r["primary"]==(2230,452,854,1343)[int(job[-1])] and max(r["direct_max_abs"].values())<1e-9,
            "IG coverage or gradients")


def arrays(o,m):
    import integration as ig
    import numpy as np
    p=(D if m=="mlp11" else ig.OLDIG)/f"out{o}.npz"
    with np.load(p,allow_pickle=False) as f:
        primary=slice(None) if m=="mlp11" else f["primary"]
        phi=f["phi" if m=="mlp11" else "phi_primary"]
        d32,d64=f["delta32"].astype(float),f["delta64"][primary]
        summed=phi.sum(1,dtype=np.float64)
        np.testing.assert_allclose(f["sum_"+ig.MAIN][primary],summed,atol=1e-10,rtol=1e-10)
        errors={}
        for method in ig.FOCUS:
            if method==ig.MID32:
                errors[method]=(d32,f["error32"].astype(float))
            else:
                s=f["sum_"+method]
                errors[method]=(d64,(s if method==ig.HIGH else s[primary])-d64)
        errors[ig.NATIVE]=(d32,summed-d32)
        shifts={}
        for key in ("coarse","fine"):
            for col in ("l1","max_feature","sum_abs"):
                v=f[key+"_"+col]
                shifts[key,col]=v if key=="fine" else v[primary]
        return errors,shifts


def finish():
    import integration as ig
    import numpy as np
    from collections import defaultdict
    slopes=defaultdict(list)
    losses=defaultdict(list)
    for m in ig.MODELS:
        for i,s in enumerate(ig.STUDIES):
            errors,shifts=arrays(i,m)
            for group in (s,"pooled"):
                for method,pair in errors.items():
                    losses[m,group,method].append(pair)
                for (scale,col),v in shifts.items():
                    slopes[m,group,scale,col].append(v)
    checks=[]
    historical={(r["study"],r["method"]):r for r in rows(ig.OLDIG/"residuals.csv") if r["group"]=="primary"}
    for (m,s,k),parts in losses.items():
        change,err=(np.concatenate(v) for v in zip(*parts))
        report=ig.residuals(change,err)
        require(s!="pooled" or len(err)==4879,"IG population")
        if m=="mlp16" and k!=ig.NATIVE:
            for col in ("absolute_p95","protocol_p95","unfloored_p95"):
                np.testing.assert_allclose(report[col],float(historical[s,k][col]),rtol=1e-12,atol=1e-15)
        checks.append(dict(model=m,study=s,method=k,**report))
    convergence=[dict(model=m,study=s,comparison=("128_to_256" if scale=="coarse" else "256_to_512"),
                      metric=col,**ig.stats(np.concatenate(parts))) for (m,s,scale,col),parts in slopes.items()]
    require(len(checks)==60 and len(convergence)==60,"Zero coverage")
    put(D/"residuals.csv",csv_data(checks))
    put(D/"convergence.csv",csv_data(convergence))
    store(D/"complete.json",dict(primary=4879,receipts=verified("zero"),residuals=sha(D/"residuals.csv"),
                                   convergence=sha(D/"convergence.csv")))
    for r in checks:
        if r["study"]=="pooled":
            print(r["model"],r["method"],r["unfloored_p95"],r["protocol_p95"],r["absolute_p95"],flush=True)
