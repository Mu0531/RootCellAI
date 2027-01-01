"""Identical test-only queries for both neural models and the recovered auxiliary heads."""
from origin import (OUT,ROOT,OLD,HERE,read,require,sha,now,save_npz,store,put,rows,csv_data,array_sha)
from run import verified
import nested
import restore
from reference import OLD_MAIN,archived,same_inputs

D=OUT/"positives"
METHOD=OUT/"SCORING_2026-12-28.md"
CONTROLS=("joint","column","cell","leaf")
NAMES=("mlp11","mlp16","logreg","lightgbm")


def tasks():
    return restore.OUTER


def sources():
    require(verified("restore")==read(restore.D/"complete.json")["receipts"],"Missing heads")
    require(verified("nested")==read(nested.D/"complete.json")["receipt_hashes"],"Missing nested scores")
    return [HERE/k for k in ("reference.py","nested.py","network.py","original_cpu.py","restore.py",
             "extract.py","acceptance.py")] + [METHOD,nested.D/"complete.json",restore.D/"complete.json",
             OLD/"ood_cache/identity.json",OLD/"leaf/eligibility/audit.json",
             OLD/"leaf/eligibility/test_only.csv"] + [
             ROOT/"scripts/diagnostics"/k for k in ("permutation.py","interpret_ood.py","leaf_audit.py",
             "leaf_source.py","representations.py","ood_cache.py","outputs.py")]


def guard(job):
    require(job in tasks() and sha(METHOD)=="71e6c1ae28929e9abe7c3698952d292b032ffce2c88130b6a09df6636171d909",
            "Control scope")
    for m in restore.MODELS:
        restore.completed(m+"-"+job)
    nested.completed(job)


def quantiles(a):
    import numpy as np
    require(len(a)>0 and np.isfinite(a).all(),"Invalid distribution")
    v=np.quantile(a,[0,.05,.25,.5,.75,.95,1],method="linear")
    return dict(mean=float(np.mean(a)),**dict(zip(("min","p05","p25","median","p75","p95","max"),
                                                 map(float,v),strict=True)))


def leaf_inputs(saved,old,header):
    import numpy as np
    from interpret_ood import leaf_counts
    from leaf_audit import TYPES,SAMPLES
    from representations import scale
    from permutation import cp10k
    counts,labels,libs=leaf_counts()
    lab=np.array([TYPES.index(v) for v in labels],dtype=np.int8)
    code=np.array([list(SAMPLES).index(v) for v in libs],dtype=np.int8)
    require(np.array_equal(lab,old["leaf_type"]) and np.array_equal(code,old["leaf_library"])
            and np.array_equal(np.bincount(lab),[1938,3411]), "Leaf roster")
    raw=counts[:,saved["genes"]].toarray()
    total=counts.sum(1,dtype=np.int64).A1
    detected=counts.getnnz(axis=1).astype(np.int64)
    frac=raw.sum(1,dtype=np.int64)/total
    require(raw.shape==(5349,2000) and np.all((frac>=0)&(frac<=1)),"Leaf HVG fraction")
    rows_out=[]
    missing={}
    for j,tissue in enumerate(TYPES):
        for k,lib in [(-1,"all"),*enumerate(SAMPLES)]:
            mask=(lab==j) if k<0 else ((lab==j)&(code==k))
            zero=(raw[mask].sum(0,dtype=np.int64)==0)
            if k<0:
                missing["zero_"+str(j)]=saved["genes"][zero]
            values=dict(fraction=frac[mask],detected=detected[mask],umi=total[mask],
                        hvg_detected=np.count_nonzero(raw[mask],axis=1))
            stats={key+"_"+name:v for key,x in values.items() for name,v in quantiles(x).items()}
            rows_out.append(dict(**header,control=tissue,library=lib,n=int(mask.sum()),hvg=2000,
                                 zero_count=int(zero.sum()),nonzero_count=int((~zero).sum()),**stats))
    return scale(cp10k(raw,total),saved), dict(leaf_type=lab,leaf_library=code,leaf_total=total,
                      leaf_detected=detected,leaf_fraction=frac,**missing),rows_out


def shuffled_depth(c,qr,saved,o,t,query,detected,fraction):
    """Rebuild the pre-scaling column shuffle. Its depth is a proxy, not an integer library."""
    import numpy as np
    from permutation import PSEED,KINDS,raw_block,cp10k
    from representations import scale
    raw=raw_block(c,qr,saved["genes"])
    background=detected-np.count_nonzero(raw,axis=1)
    baseline=cp10k(raw,c.total[qr])
    require(np.array_equal(raw.sum(axis=1,dtype=np.int64)/c.total[qr],fraction),"Original fractions")
    del raw
    transformed=np.random.default_rng([PSEED,o,t,KINDS.index("column")]).permuted(baseline,axis=0)
    del baseline
    result=background+np.count_nonzero(transformed,axis=1)
    mass=np.empty(len(result),dtype=float)
    for i in range(0,len(result),256):
        mass[i:i+256]=np.expm1(transformed[i:i+256].astype(float)).sum(1)/10000
    proxy=mass/(mass+1.-fraction)
    require(np.array_equal(scale(transformed,saved),query),"Column shuffle identity")
    require(np.all((result>=0)&(result<=32241)) and np.all((proxy>=0)&(proxy<=1)), "Proxy bounds")
    return result,proxy,mass


def execute(job):
    import numpy as np
    from rootcellai.cohort import Cohort,STUDIES,LABELS,split
    from representations import load_mlp,infer,mahal_params,mahal_query
    from rootcellai.uncertainty.distance import kth_distance
    from sklearn.preprocessing import normalize
    from permutation import generate
    from leaf_audit import TYPES,SAMPLES
    import network
    o,t,i=nested.JOBS[job]
    c=Cohort()
    tr,q=split(c.study,c.label,o,t,i)
    known=q[c.label[q]!=t]
    head=dict(study=STUDIES[o],held=LABELS[t])
    old=archived(OLD/"ood_cache"/(job+".npz"))
    old_mlp=archived(OLD_MAIN/("mlp-"+job+".npz"))
    with np.load(nested.D/(job+".npz"),allow_pickle=False) as f:
        saved={k:f[k] for k in f.files}
    same_inputs(old_mlp,saved)
    require(np.array_equal(q,saved["query"]) and np.array_equal(tr,saved["train"])
            and np.array_equal(known,old["positive_rows"]) and np.array_equal(old["query"],q),
            "Synthetic alignment")
    receipt=read(OLD/"ood_cache"/(job+".json"))
    net11=network.restore(saved,5)
    net16=load_mlp(old_mlp)
    a=saved["reference_embedding"]
    a_unit=normalize(a)
    mahal=mahal_params(a,c.label[tr])
    auxiliary={}
    for m in restore.MODELS:
        with np.load(restore.D/(m+"-"+job+".npz"),allow_pickle=False) as f:
            require(np.array_equal(f["classes"],saved["classes"]),"Recovered label order")
            auxiliary[m]=restore.unpack(m,f)
    packet=dict(positive_rows=known,genes=saved["genes"])
    checks=[]
    def measure(kind,x):
        print(now(),job,kind,len(x),flush=True)
        prefix=kind+"_"
        z16,h16=infer(net16,x,old[prefix+"logits"])
        z11,h11=network.predict(net11,x)
        packet[prefix+"mlp11_logits"]=z11
        packet[prefix+"mlp16_logits"]=z16
        for m,clf in auxiliary.items():
            packet[prefix+m+"_logits"]=restore.infer(m,clf,x)
        packet[prefix+"mlp11_raw"]=kth_distance(a,h11,50)
        packet[prefix+"mlp11_l2"]=kth_distance(a_unit,normalize(h11),50)
        packet[prefix+"mlp11_mahal"]=mahal_query(mahal,h11)
        for k in ("raw","l2"):
            packet[prefix+"mlp16_"+k]=old[prefix+"mlp_"+k]
            packet[prefix+"pca_"+k]=old[prefix+"pca_"+k]
        packet[prefix+"mlp16_mahal"]=old[prefix+"mahal_mlp"]
        packet[prefix+"mahal_pca"]=old[prefix+"mahal_pca"]
        require(all(packet[prefix+m+"_logits"].shape==(len(x),5) for m in NAMES),"Logit shape")
        checks.append(dict(control=kind,n=len(x),input_sha256=array_sha(x),
                           reproduced16=True,max_logit_diff16=float(abs(z16-old[prefix+"logits"]).max())))
    keep=c.label[q]!=t
    detected,frac=old["detected"][keep],old["fraction"][keep]
    for pos,(kind,x,details) in enumerate(generate(c,known,saved,o,t)):
        previous=receipt["controls"][pos]
        require(kind==CONTROLS[pos] and set(details)==set(previous),"Control order")
        for k,v in details.items():
            if isinstance(v,float):
                require(abs(v-previous[k])<1e-10,k)
            else:
                require(v==previous[k],k)
        if kind=="column":
            dt,fr,mass=shuffled_depth(c,known,saved,o,t,x,detected,frac)
            packet.update(column_detected=dt,column_fraction=fr,column_hvg_mass=mass,
                          paired_detected=detected,paired_fraction=frac)
        else:
            require(details["cells_equal"],"Unpreserved row margin")
            packet[kind+"_detected"]=detected
            packet[kind+"_fraction"]=frac
        measure(kind,x)
        del x
    leaf,meta,summary=leaf_inputs(saved,old,head)
    packet.update(meta)
    measure("leaf",leaf)
    del leaf
    require(len(checks)==4 and len(summary)==10,"Controls incomplete")
    p,tbl=D/(job+".npz"),D/(job+".csv")
    put(tbl,csv_data(summary))
    save_npz(p,packet)
    return [p,tbl],dict(controls=checks,root_rows=len(known),leaf_rows=5349,genes_sha256=array_sha(saved["genes"]),
            zero_by_type=[int(len(meta["zero_"+str(k)])) for k in range(2)],head_count=4)


def completed(job):
    r=read(D/"receipts"/(job+".json"))["details"]
    require(r["leaf_rows"]==5349 and len(r["controls"])==4 and
            all(v["reproduced16"] and v["max_logit_diff16"]==0 for v in r["controls"]), "Control alignment")


def finish():
    detail=[r for j in tasks() for r in rows(D/(j+".csv"))]
    main=[r for r in detail if r["library"]=="all"]
    require(len(main)==48 and len(detail)==240,"Leaf table length")
    put(D/"leaf_features.csv",csv_data(main))
    put(D/"leaf_features_by_library.csv",csv_data(detail))
    audit=[dict(job=j,**r) for j in tasks() for r in read(D/"receipts"/(j+".json"))["details"]["controls"]]
    put(D/"query_checks.csv",csv_data(audit))
    store(D/"complete.json",dict(tests=len(audit),jobs=24,receipts=verified("positives"),
          features=sha(D/"leaf_features.csv"),by_library=sha(D/"leaf_features_by_library.csv")))
