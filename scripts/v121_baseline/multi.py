"""Complete straight-line integration for every target-by-reference pair, with reconstruction."""
from origin import (OUT,HERE,ROOT,require,now,sha,save_npz,read,store,put,csv_data,rows,
                    array_sha,digest)
from run import verified
import zero

D=OUT/"multi"


def tasks():
    return [f"{model}-out{i}" for i in range(4) for model in ("mlp11","mlp16")]


def sources():
    import integration as ig
    require(verified("zero")==read(zero.D/"complete.json")["receipts"],"Zero-baseline receipts")
    return ig.code()+[HERE/"zero.py",zero.D/"complete.json",zero.D/"residuals.csv",
                      *[zero.D/f"out{i}.npz" for i in range(4)]]


def guard(job):
    require(job in tasks() and read(zero.D/"complete.json")["primary"]==4879,"Primary population")


def execute(job):
    import numpy as np
    import integration as ig
    import torch
    m,fold=job.split("-")
    i=int(fold[-1])
    net,x32,b32,meta=ig.get_fold(i,m)
    with np.load(zero.D/(fold+".npz"),allow_pickle=False) as f:
        require(all(np.array_equal(f[k],v) for k,v in meta.items()),"Shared reference rows")
    x,b=x32.double(),b32.double()
    n,r=len(x),len(b)
    preview=meta["preview"]
    net.double()
    aw=ig.quadrature(256)
    with torch.no_grad():
        endpoints=net(x)[:,ig.CLASS]
        starts=net(b)[:,ig.CLASS]
        zero_start=net(torch.zeros_like(x[:1]))[:,ig.CLASS]
        zero_step=net(.01*x)[:,ig.CLASS]-zero_start
        target_norm=x.norm(dim=1)
        baseline_norm=b.norm(dim=1)
    data=dict(**meta,endpoint=endpoints.numpy(),start=starts.numpy(),zero_early_abs=zero_step.abs().numpy(),
              target_norm=target_norm.numpy(),reference_norm=baseline_norm.numpy(),
              x32=x32.numpy(),b32=b32.numpy())
    data["delta"]=(endpoints[:,None]-starts[None,:]).numpy()
    for field in ("summed","minimum_norm","argmin","relative_norm","early_abs"):
        data[field]=np.empty((n,r),dtype=np.float64)
    # A 256-dimensional integrated hidden gradient and W suffice to recover all 2,000 features.
    data["projection_integral"]=np.empty((n,r,256),dtype=np.float64)
    total=torch.zeros_like(x)
    abs_total=torch.zeros_like(x)
    qa=[]
    selected=x[preview]
    fractions,grid,curve=ig.path_variation(net,selected,torch.zeros_like(x[:1]))
    data.update(grid=grid,zero_curve=curve,zero_share=fractions,
                real_curve=np.empty((len(preview),r,len(grid))),real_share=np.empty((len(preview),r)))
    print(now(),job,n,"targets",r,"references",flush=True)
    for j in range(r):
        baseline=b[j:j+1]
        if j in (0,24,49):
            direct=ig.direct_nonzero(net,selected,baseline,aw)
            indirect,_=ig.integrate(net,selected,baseline,aw)
            fine,_=ig.integrate(net,selected,baseline,ig.quadrature(512))
            torch.testing.assert_close(direct,indirect,rtol=1e-10,atol=1e-10)
            qa.append(dict(reference=j,direct_max_abs=float((direct-indirect).abs().max()),
                        fine_max_abs=float((indirect-fine).abs().max()),
                        fine_max_l1=float((indirect-fine).abs().sum(1).max())))
        fraction,g,z=ig.path_variation(net,selected,baseline)
        require(np.array_equal(g,grid),"Path grid")
        data["real_curve"][:,j]=z
        data["real_share"][:,j]=fraction
        with torch.no_grad():
            closest,t,ratio=ig.geometry(x,baseline)
            data["minimum_norm"][:,j]=closest.numpy()
            data["argmin"][:,j]=t.numpy()
            data["relative_norm"][:,j]=ratio.numpy()
            data["early_abs"][:,j]=(net(baseline+.01*(x-baseline))[:,ig.CLASS]-starts[j]).abs().numpy()
        for lo in range(0,n,128):
            span=slice(lo,min(lo+128,n))
            phi,acc=ig.integrate(net,x[span],baseline,aw)
            total[span]+=phi
            abs_total[span]+=phi.abs()
            data["projection_integral"][span,j]=acc.numpy()
            data["summed"][span,j]=phi.sum(1).numpy()
        resid=data["summed"][:,j]-data["delta"][:,j]
        report=ig.residuals(data["delta"][:,j],resid)
        require(report["pass_p95"],"Completeness failure for a real reference")
        if j==0 or (j+1)%5==0:
            print(now(),job,"reference",j+1,"of",r,"protocol p95",report["protocol_p95"],flush=True)
    data["phi"]=(total/r).numpy()
    data["average_path_magnitude"]=(abs_total/r).numpy()
    data["residual"]=data["summed"]-data["delta"]
    data["mean_delta"]=data["delta"].mean(1)
    data["mean_error"]=data["phi"].sum(1)-data["mean_delta"]
    np.testing.assert_allclose(data["summed"].mean(1),data["phi"].sum(1),atol=1e-10,rtol=1e-10)
    check=ig.residuals(data["delta"].ravel(),data["residual"].ravel())
    require(check["pass_p95"] and data["minimum_norm"].min()>0,"Path acceptance")
    # Check every target across the fixed 50 references too, without dropping bad paths.
    scaled=np.abs(data["residual"])/np.maximum(np.abs(data["delta"]),1.)
    max_target_p95=float(np.max(np.quantile(scaled,.95,axis=1)))
    require(max_target_p95<.05,"Target-level P95")
    dest=D/(job+".npz")
    save_npz(dest,data)
    return [dest],dict(paths=n*r,model=m,study=ig.STUDIES[i],primary=n,ref_sha256=array_sha(meta["refs"]),
              query_sha256=array_sha(meta["query"]),input_sha256=array_sha(data["x32"]),
              baseline_sha256=array_sha(data["b32"]),min_norm=float(data["minimum_norm"].min()),
              max_target_p95=max_target_p95,check=check,independent=qa)


def completed(job):
    r=read(D/"receipts"/(job+".json"))["details"]
    require(r["paths"]==r["primary"]*50 and r["check"]["pass_p95"] and r["min_norm"]>0
            and r["max_target_p95"]<.05, "Multi-reference receipt")


def panel(f,study,ids):
    import integration as ig
    records=[]
    for j,(r,k,s) in enumerate(zip(f["refs"],f["ref_class"],f["ref_study"],strict=True)):
        records.append(dict(outer=study,slot=j,closed_index=int(r),stable_id_sha256=digest(ids[r].encode()),
                    label=ig.LABELS[k],source=ig.STUDIES[s],seed=f"20261222,{ig.STUDIES.index(study)},{k}",
                    index_sha256=array_sha(f["refs"])))
    return records


def finish():
    from collections import defaultdict
    import numpy as np
    import integration as ig
    ids=[r["stable_id"] for r in rows(ROOT/"data/processed/closed.csv")]
    path_records=[]
    ref_records=[]
    references=[]
    sample=[]
    positions=[]
    geometry=[]
    for m in ig.MODELS:
        aggregate=defaultdict(list)
        whole=defaultdict(list)
        for o,study in enumerate(ig.STUDIES):
            job=f"{m}-out{o}"
            with np.load(D/(job+".npz"),allow_pickle=False) as f:
                if m=="mlp11":
                    references.extend(panel(f,study,ids))
                delta,err=f["delta"],f["residual"]
                for name,values in [("path",(delta.ravel(),err.ravel())),
                                    ("per_cell_mean",(f["mean_delta"],f["mean_error"]))]:
                    aggregate[name].append(values)
                    path_records.append(dict(model=m,study=study,level=name,**ig.residuals(*values)))
                for j,ref in enumerate(f["refs"]):
                    ref_records.append(dict(model=m,study=study,slot=j,closed_index=int(ref),
                        **ig.residuals(delta[:,j],err[:,j])))
                for k,idx in enumerate(f["preview"]):
                    r=f["real_share"][k]
                    sample.append(dict(model=m,study=study,closed_index=int(f["query"][idx]),
                                  zero_share=f["zero_share"][k],real_median=np.median(r),
                                  real_min=np.min(r),real_max=np.max(r),n=len(r)))
                for key in ("minimum_norm","relative_norm","argmin","target_norm","reference_norm"):
                    a=f[key].ravel()
                    geometry.append(dict(model=m,study=study,measure=key,n=len(a),minimum=float(a.min()),**ig.stats(a)))
                    whole[key].append(a)
                for key in ("zero_share","real_share","zero_early_abs","early_abs"):
                    a=f[key].ravel()
                    positions.append(dict(model=m,study=study,measure=key,n=len(a),**ig.stats(a)))
                    whole[key].append(a)
        for name,chunks in aggregate.items():
            a,b=(np.concatenate(x) for x in zip(*chunks))
            require(len(a)==(243950 if name=="path" else 4879),"Attribution population")
            path_records.append(dict(model=m,study="pooled",level=name,**ig.residuals(a,b)))
        for key,chunks in whole.items():
            a=np.concatenate(chunks)
            q=dict(model=m,study="pooled",measure=key,n=len(a),**ig.stats(a))
            if key in ("zero_share","real_share","zero_early_abs","early_abs"):
                positions.append(q)
            else:
                geometry.append(dict(**q,minimum=float(a.min())))
    require(len(references)==200 and len(path_records)==20 and len(ref_records)==400 and
            all(r["pass_p95"] for r in path_records+ref_records),"Reference coverage")
    tables=dict(references=references,path_residuals=path_records,by_reference=ref_records,
                path_geometry=geometry,early_changes=positions,preview=sample)
    files={k:put(D/(k+".csv"),csv_data(v)) for k,v in tables.items()}
    store(D/"complete.json",dict(receipts=verified("multi"),tables=files,paths=487900,
                                  cells=4879,per_class=10))
    for r in path_records:
        if r["study"]=="pooled":
            print(r,flush=True)
