"""Inspect endodermis logit paths and directional derivatives before choosing integration."""
import csv
import hashlib
from pathlib import Path

from guard import ROOT,OLD,OUT,PRE,require,sha,now,read,exclusive,verify_all
from outputs import HERE,put,encode,verify,publish
from representations import matrix,infer,load_mlp,torch_cpu
from rootcellai import controls as cc
from rootcellai.cohort import STUDIES,LABELS
from figures import Canvas,INK,MUTED,PALETTE,BLUE,RED,ORANGE,GREEN,GRID,axes,linear,nice
import numpy as np

FIRST=OUT/"ig_paths"
DEST=FIRST/"checked"
CLASS=LABELS.index("Endodermis")
REF=Path(__file__).resolve().parents[2]
RAW=ROOT/"data/processed/closed.csv"
HISTORIC=REF/"results/attribution/ig_residuals.csv"


def ordering(ids,mask):
    return sorted(np.flatnonzero(mask),key=lambda j:(
        hashlib.sha256(("20261222|"+ids[j]).encode()).digest(),ids[j]))


def original_fold(cohort,i):
    split=cc.OUTER[i]
    path=OLD/f"{split}-full-mlp.npz"
    require(sha(path)==read(path.with_suffix(".json"))["sha256"],path)
    with np.load(path,allow_pickle=False) as f:
        saved={k:f[k] for k in f.files}
    train,q=cc.partition(cohort,split)
    require(np.array_equal(train,saved["train"]) and np.array_equal(q,saved["query"]) and
            saved["excluded"].size==0 and saved["logits"].shape==(len(q),6),"Full model")
    net=load_mlp(saved)
    x=matrix(cohort,q,saved)
    z,_=infer(net,x,saved["logits"])
    with RAW.open(encoding="utf8",newline="") as fp:
        ids=np.array([r["stable_id"] for r in csv.DictReader(fp)])[q]
    labels=cohort.label[q]
    require(CLASS==2 and int((labels==CLASS).sum())==(2230,452,854,1343)[i],"Legacy subset")
    return net,x,z,q,ids,labels


def curve(net,x,alpha,fixed=False):
    """Pathwise derivative through a frozen network, optionally holding one denominator fixed."""
    torch=torch_cpu()
    x=torch.as_tensor(x,dtype=torch.float64)
    stem,ln,act=net.stem
    signal=torch.nn.functional.linear(x,stem.weight)
    eps=ln.eps
    anchor=signal+stem.bias
    sigma_end=(anchor.var(dim=1,correction=0,keepdim=True)+eps).sqrt()
    zvals,slopes,ratios=[],[],[]
    for a in torch.as_tensor(alpha,dtype=x.dtype).split(80):
        u=a[:,None,None].expand(-1,len(x),1).clone().requires_grad_()
        h=u*signal[None,:,:]+stem.bias
        sigma=(h.var(dim=-1,correction=0,keepdim=True)+eps).sqrt()
        if fixed:
            norm=(h-h.mean(dim=-1,keepdim=True))/sigma_end
            pre=norm*ln.weight+ln.bias
        else:
            pre=ln(h)
        logits=net.after_stem(act(pre).flatten(0,1))[:,CLASS].reshape(len(a),len(x))
        slope,=torch.autograd.grad(logits.sum(),u)
        zvals.append(logits.detach().numpy())
        slopes.append(slope.squeeze(2).numpy())
        ratios.append((sigma.detach()/sigma_end).squeeze(2).numpy())
    out=[np.concatenate(parts) for parts in (zvals,slopes,ratios)]
    require(all(np.isfinite(v).all() for v in out),"Invalid path")
    endpoint=net(x)[:,CLASS].detach().numpy()
    np.testing.assert_allclose(endpoint,out[0][-1],atol=1e-9,rtol=1e-9)
    return out


def path_stats(a,z,d):
    tv=np.r_[0.,np.cumsum(np.abs(np.diff(z)))]
    require(tv[-1]>0,"Constant logit path")
    f=tv/tv[-1]
    return dict(zero=z[0],end=z[-1],delta=z[-1]-z[0],variation=tv[-1],
          share_001=np.interp(.001,a,f),share_01=np.interp(.01,a,f),
          share_05=np.interp(.05,a,f),half_alpha=np.interp(.5,f,a),
          peak_slope=float(np.max(np.abs(d))),peak_at=float(a[np.argmax(np.abs(d))]),
          trapezoid_delta=float(np.trapezoid(d,x=a)))


def logit_plot(alpha,logit,slope):
    c=Canvas(1480,840,"Endodermis logits and slopes")
    c.title("Endodermis logits along the zero-to-input path",
            "Five held-out cells per study. Identical colors link each cell across the two panels within its study.")
    left,w,gap=87,295,61
    logx=lambda a:np.log10(1+1e5*a)/np.log10(100001)
    c.text(35,106,"A     Raw output logit",17,INK,True)
    c.text(35,446,"B     Directional derivative   df / dα",17,INK,True)
    c.text(1438,106,"Orange guide at α = 0.01",14,MUTED,align="right")
    ticks=nice(float(logit.min()),float(logit.max()),5)
    symlog=lambda v:np.sign(v)*np.log10(1+np.abs(v))
    k=int(np.ceil(np.log10(1+abs(slope).max())))
    powers=np.arange(0,k,max(1,int(np.ceil(k/4))))
    sci=[int(10.**j) for j in powers]
    st=[-v for v in reversed(sci)]+[0]+sci
    for j,study in enumerate(STUDIES):
        x=left+j*(w+gap)
        xmap=lambda a:x+w*logx(a)
        c.text(x+w/2,141,study,16,INK,True,"center")
        xt=[(xmap(a),v) for a,v in [(0,"0"),(.0001,"0.0001"),(.001,"0.001"),(.01,"0.01"),(.1,"0.1"),(1,"1")]]
        for row,arr in enumerate([logit,slope]):
            top=166 if not row else 473
            height=226 if not row else 239
            ymap=linear(ticks[0],ticks[-1],top+height,top) if not row else (
                lambda d:top+height/2-symlog(d)*height/(2*k))
            yt=[(ymap(t),f"{t:g}") for t in (ticks if not row else st)]
            axes(c,x,top,w,height,xt,yt,xmap(.01))
            for n in range(5):
                v=arr[:,5*j+n]
                c.line(list(zip(xmap(alpha),ymap(v))),PALETTE[n],1.7,226)
                c.dot(xmap(1.),ymap(v[-1]),2.7,PALETTE[n])
    c.text(740,764,"Path fraction α    ·    log₁₀(1 + 100,000α) spacing",15,INK,True,"center")
    c.text(740,801,"Slope axis uses signed log₁₀(1 + |df / dα|) spacing. Tick labels are in the original units.",
           14,MUTED,align="center")
    c.save(DEST/"logit_paths")


def mechanism_plot(a,z,anchor,sigma):
    c=Canvas(1250,570,"Sensitivity of early changes to stem normalization")
    c.title("How early does the logit change?",
            "Cumulative absolute change for 20 cells. Solid lines show medians and shaded bands show the middle 50%.")
    sets=[]
    for vals in [z,anchor]:
        v=np.vstack([np.zeros(vals.shape[1]),np.abs(np.diff(vals,axis=0)).cumsum(0)])
        sets.append(v/v[-1])
    for k,(start,end) in enumerate([(0.,.05),(0.,1.)]):
        x=81+610*k
        xx=linear(start,end,x,x+505)
        yy=linear(0,1,443,152)
        c.text(x,116,"A     First 5% of path" if k==0 else "B     Complete path",18,INK,True)
        axes(c,x,152,505,291,[(xx(v),f"{v:.2f}" if k==0 else f"{v:.1f}") for v in np.linspace(start,end,6)],
             [(yy(i/5),str(20*i)+"%") for i in range(6)],xx(.01),13)
        idx=a<=end
        for vals,color in zip(sets,[BLUE,RED]):
            lo,mid,hi=np.quantile(vals[idx],[.25,.5,.75],axis=1)
            c.polygon(list(zip(xx(a[idx]),yy(lo)))+list(zip(xx(a[idx]),yy(hi)))[::-1],color,36)
            c.line(list(zip(xx(a[idx]),yy(mid))),color,2.6)
        c.text(x+252,492,"Path fraction α",15,INK,True,"center")
    for x,color,title in [(95,BLUE,"Original model"),(405,RED,"Stem denominator held at α = 1 value"),
                          (910,ORANGE,"Reference at α = 0.01")]:
        c.line([(x,535),(x+26,535)],color,3)
        c.text(x+36,535,title,15)
    c.save(DEST/"stem_sensitivity")


def main():
    verify_all()
    verify(OUT/"ood_summary")
    if (DEST/"audit.json").exists():
        print(verify(DEST)["details"])
        return
    c=cc.Cohort()
    alpha=np.unique(np.r_[0.,np.geomspace(1e-8,.1,601),np.linspace(.1,1.,301),
                          .001,.01,.05,1/128,1/64,1/32])
    samples,curves=[],[]
    logit,denom,slopes,ratios=[],[],[],[]
    for i,study in enumerate(STUDIES):
        net,x,z,q,ids,y=original_fold(c,i)
        pos=np.array(ordering(ids,y==CLASS)[:5])
        net=net.double()
        l,d,r=curve(net,x[pos],alpha)
        al,ad,_=curve(net,x[pos],alpha,True)
        np.testing.assert_allclose(l[-1],al[-1],rtol=1e-9,atol=1e-9)
        for j,k in enumerate(pos):
            s=dict(study=study,within_study=j+1,closed_row=int(q[k]))
            samples.append(dict(**s,sigma_ratio_zero=r[0,j],**path_stats(alpha,l[:,j],d[:,j]),
                    **{"fixed_"+key:v for key,v in path_stats(alpha,al[:,j],ad[:,j]).items()}))
            for t,a in enumerate(alpha):
                curves.append(dict(**s,alpha=a,logit=l[t,j],slope=d[t,j],fixed_logit=al[t,j],
                                  fixed_slope=ad[t,j],sigma_ratio=r[t,j]))
        logit.append(l)
        denom.append(al)
        slopes.append(d)
        ratios.append(r)
        del net,x,z
    l,d,anchor,r=[np.concatenate(group,axis=1) for group in (logit,slopes,denom,ratios)]
    logit_plot(alpha,l,d)
    mechanism_plot(alpha,l,anchor,r)
    checks=[]
    for col in ("sigma_ratio_zero","share_001","share_01","share_05","half_alpha","peak_at",
                "fixed_share_01","fixed_half_alpha","fixed_peak_at"):
        v=[u[col] for u in samples]
        checks.append(dict(measure=col,min=min(v),p25=np.quantile(v,.25),median=np.median(v),
                           p75=np.quantile(v,.75),max=max(v)))
    baseline=DEST/"v121_reference.json"
    normalized=hashlib.sha256(HISTORIC.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    require(normalized=="baee8b8e90cfc36545ad1d2e4fffb3327bb9da4605f87e517629aa5dd0661765",
            "Legacy reference mismatch")
    evidence={p.relative_to(REF).as_posix():sha(p) for p in
              (HISTORIC,REF/"scripts/explain_attribution.py",REF/"src/attribution.py")}
    put(baseline,encode(dict(root=str(REF),sha256=evidence,normalized_residuals_sha256=normalized)))
    sources=[Path(__file__),HERE/"representations.py",HERE/"figures.py",HERE/"outputs.py",
             OUT/"diagnostic-methods.md",OUT/"ood_summary/audit.json",baseline,
             *(OLD/f"{s}-full-mlp.npz" for s in cc.OUTER),
             *(DEST/(k+ext) for k in ("logit_paths","stem_sensitivity") for ext in (".svg",".png"))]
    repeated={}
    for name,records in (("samples",samples),("paths",curves),("summary",checks)):
        prior=FIRST/(name+".csv")
        if not prior.exists():
            continue
        sources.append(prior)
        with prior.open(encoding="utf8",newline="") as fp:
            original=list(csv.DictReader(fp))
        require(len(original)==len(records),"Prior row count")
        errors=[]
        for col in records[0]:
            if col in ("study","measure"):
                require([r[col] for r in records]==[r[col] for r in original],"Prior identity")
                continue
            x=np.array([float(r[col]) for r in original])
            y=np.array([float(r[col]) for r in records])
            np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10)
            errors.append(np.max(np.abs(x-y)))
        repeated[name]=float(max(errors))
    publish(DEST,dict(samples=samples,paths=curves,summary=checks),sources,
            dict(sample_count=20,forward_folds=4,logit_index=CLASS,grid=len(alpha),repeat_max_abs=repeated))
    for row in checks:
        print(row,flush=True)


if __name__=="__main__":
    with exclusive():
        main()
