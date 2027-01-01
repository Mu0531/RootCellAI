"""Repeat the registered five-class splits with the original residual block only."""
from origin import (ROOT,HERE,OUT,OLD,require,now,array_sha,read,sha,store,put,csv_data,
                    save_npz,base)
import acceptance as six
import reference as ref
from run import verified

D = OUT/"nested"
JOBS = {base.main.name((m,o,t,i))[4:]:(o,t,i) for m,o,t,i in base.main.jobs() if m=="mlp"}


def tasks():
    require(len(JOBS)==96 and sum(i<0 for _,_,i in JOBS.values())==24,"Task coverage")
    return list(JOBS)


def sources():
    import gate_check
    six.gate()
    require(csv_data(gate_check.verify())==(OUT/"gate_independent.csv").read_bytes(),
            "Independent gate audit")
    checks,_=six.recompute_gate()
    require(csv_data(checks)==six.TABLE.read_bytes(),"Acceptance table")
    return [HERE/f for f in ("acceptance.py","reference.py","network.py","original_cpu.py","extract.py")] + [
        six.PASS, six.TABLE, six.D/"identity.json",ROOT/"src/rootcellai/cohort.py",
        HERE/"gate_check.py", OUT/"gate_independent.csv",
        ROOT/"src/rootcellai/uncertainty/distance.py",ROOT/"scripts/diagnostics/representations.py",
        ROOT/"scripts/diagnostics/ood_cache.py", OLD/"ood_cache/identity.json",
        ref.OLD_MAIN/"identity.json", ROOT/"scripts/run_ood.py"]


def guard(job):
    require(job in JOBS,job)
    six.gate()
    require(read(six.PASS)["table"]==sha(six.TABLE),"Incomplete acceptance")


def compute_distances(a,b,y):
    import numpy as np
    from rootcellai.uncertainty.distance import kth_distance
    from representations import mahal_params,mahal_query
    from sklearn.preprocessing import normalize
    output = {"mahal_mlp":mahal_query(mahal_params(a,y),b)}
    for key,r,q in [("mlp_raw",a,b),("mlp_l2",normalize(a),normalize(b))]:
        output[key]=kth_distance(r,q,k=50)
        sample=np.unique(np.linspace(0,len(q)-1,4,dtype=int))
        for k in sample:
            expected=np.partition(np.linalg.norm(r.astype(float)-q[k],axis=1),49)[49]
            require(abs(output[key][k]-expected)<1e-9,"Brute force neighbor check")
    return output


def execute(job):
    import numpy as np
    from rootcellai.cohort import Cohort, STUDIES, LABELS, split
    from ood_cache import packet,cache_files
    from representations import matrix
    import network
    c=Cohort()
    idx=JOBS[job]
    tr,q=split(c.study,c.label,*idx)
    saved,pcadist,provenance=packet(idx,c)
    x,query,alignment=ref.recompute(c,tr,q,saved)
    del x,query
    x=matrix(c,saved["train"],saved)
    query=matrix(c,saved["query"],saved)
    require(array_sha(x)==alignment["x"] and array_sha(query)==alignment["q"],"Regeneration difference")
    y0=c.label[tr]
    classes,y=np.unique(y0,return_inverse=True)
    require(len(classes)==5 and np.array_equal(classes,saved["classes"]) and idx[1] not in classes,
            "Five training classes required")
    cache,receipt=cache_files(idx)
    require(sha(cache)==read(receipt)["sha256"] and provenance==read(receipt)["source"],"Cache SHA")
    with np.load(cache,allow_pickle=False) as old:
        require(np.array_equal(old["query"],q) and np.array_equal(old["pca_raw"],pcadist)
                and np.array_equal(old["logits"],saved["logits"]), "Previous grid")
        fixed={k:old[k] for k in ("pca_raw","pca_l2","mahal_pca","fraction","detected")}
    print(now(),job,STUDIES[idx[0]],LABELS[idx[1]],"all input arrays identical",flush=True)
    net,weights,info=network.train(x,y.astype(np.int64),5)
    z,b=network.predict(net,query)
    a=network.embed_train(net,x)
    del x
    require(np.array_equal(network.predict(network.restore(weights,5),query,False),z),"Reload mismatch")
    del query
    output={k:saved[k] for k in (*ref.FIELDS,"classes")}
    scores=compute_distances(a,b,y0)
    output.update(**weights,**scores,**fixed,logits=z,embedding=b)
    if idx[2]<0:
        output["reference_embedding"]=a
    p=D/(job+".npz")
    save_npz(p,output)
    return [p],dict(**info,task=list(idx),source=provenance,cache=sha(cache),arrays=alignment,
                    n_train=len(tr),n_query=len(q),logits_sha256=array_sha(z),brute_checks=8)


def completed(job):
    d=read(D/"receipts"/(job+".json"))["details"]
    require(d["parameters"]==579333 and d["tensors"]==11 and d["classes"]==5 and
            d["threads"]==4 and d["interop"]==1 and d["epochs"]==30 and d["seed"]==20261222
            and d["x_sha256"]==d["arrays"]["x"] and d["task"]==list(JOBS[job]), "Job receipt")


def finish():
    rows=[]
    for j in tasks():
        completed(j)
        d=read(D/"receipts"/(j+".json"))["details"]
        rows.append(dict(job=j,n_train=d["n_train"],n_query=d["n_query"],tensors=d["tensors"],
                         parameters=d["parameters"],logits_sha256=d["logits_sha256"],
                         **{k+"_sha256":v for k,v in d["arrays"].items()}))
    put(D/"alignment.csv",csv_data(rows))
    store(D/"complete.json",dict(jobs=len(rows),gate=sha(six.PASS),alignment=sha(D/"alignment.csv"),
                                receipt_hashes=verified("nested")))
