"""Recover only missing outer auxiliary heads for test-only out-of-sample prediction.

Original root scores remain the sole inputs to the root and threshold tables.
Every recovered estimator must exactly reproduce the original outer logits.
"""
import ast
import inspect
from origin import (OUT,HERE,ROOT,require,read,sha,array_sha,now,save_npz,csv_data,put,
                    store,hashes)
import nested
from run import verified
from reference import archived,same_inputs,OLD_MAIN
D = OUT/"restore"
MODELS = ("logreg","lightgbm")
OUTER = [j for j,(_,_,i) in nested.JOBS.items() if i<0]


def tasks():
    return [m+"-"+j for j in OUTER for m in MODELS]


def sources():
    require(verified("nested")==read(nested.D/"complete.json")["receipt_hashes"],"Nested receipts")
    return [HERE/k for k in ("nested.py","acceptance.py","reference.py","extract.py")] + [
        nested.D/"complete.json",nested.D/"identity.json",nested.six.PASS,
        ROOT/"src/rootcellai/models.py",ROOT/"src/rootcellai/cohort.py",
        ROOT/"scripts/diagnostics/representations.py",ROOT/"configs/core-cpu.txt"]


def guard(job):
    require(job in tasks() and read(nested.D/"complete.json")["jobs"]==96, "Incomplete MLP")
    m,j=job.split("-",1)
    require(nested.JOBS[j][-1]==-1, "Outer only")
    require(not (D/(job+".npz")).exists(),"Recovery outputs exist")
    nested.six.gate()


def replay(name,x,y,q):
    """Use the archived function body through the prediction line, returning its estimator."""
    import numpy as np
    from rootcellai import models
    source = inspect.getsource(models.fit)
    prefix = source[:source.index("    pca = PCA(")]
    require(name in MODELS and "model.fit(x, y)" in prefix and "return neural(x, y, q)" in prefix
            and prefix.count("model.fit(x, y)")==2 and "n_jobs=4" in prefix, "Model implementation")
    namespace = dict(models.__dict__)
    body = prefix + "    return model, scores\n"
    exec(compile(ast.parse(body),"<checked-auxiliary-replay>","exec"),namespace)
    return namespace["fit"](name,x,y,q)


def unpack(model, values):
    import numpy as np
    if model=="logreg":
        from sklearn.linear_model import LogisticRegression
        clf=LogisticRegression()
        clf.coef_=values["coef"]
        clf.intercept_=values["intercept"]
        clf.classes_=np.arange(5)
        clf.n_features_in_=clf.coef_.shape[1]
        return clf
    if model=="lightgbm":
        from lightgbm import Booster
        return Booster(model_str=values["booster"].tobytes().decode("utf8"))
    raise ValueError(model)


def infer(model,clf,q):
    if model=="logreg":
        return clf.decision_function(q)
    require(model=="lightgbm","Unknown head")
    return clf.predict(q,raw_score=True,num_threads=4)


def execute(job):
    import numpy as np
    from rootcellai.cohort import split,Cohort
    from representations import matrix
    from threadpoolctl import threadpool_info
    m,j=job.split("-",1)
    p=OLD_MAIN/(job+".npz")
    old=archived(p)
    require(not any(k.startswith(("coef","booster","weight_")) for k in old),
            "An archived head already exists")
    c=Cohort()
    tr,qr=split(c.study,c.label,*nested.JOBS[j])
    with np.load(nested.D/(j+".npz"),allow_pickle=False) as ref:
        alignment=same_inputs(old,ref)
    require(np.array_equal(tr,old["train"]) and np.array_equal(qr,old["query"]), "Split")
    x,q=matrix(c,tr,old),matrix(c,qr,old)
    alignment.update(x=array_sha(x),q=array_sha(q))
    require(alignment==read(nested.D/"receipts"/(j+".json"))["details"]["arrays"],"Input fingerprint")
    print(now(),job,"restoring unavailable head only",len(x),flush=True)
    clf,z=replay(m,x,c.label[tr],q)
    del x
    require(z.dtype==old["logits"].dtype and np.array_equal(z,old["logits"]),
            f"Replay differs: {abs(z-old['logits']).max()}")
    params = (dict(coef=clf.coef_,intercept=clf.intercept_,iterations=clf.n_iter_) if m=="logreg"
              else dict(booster=np.frombuffer(clf.booster_.model_to_string().encode("utf8"),dtype=np.uint8)))
    params["classes"]=old["classes"]
    z2=infer(m,unpack(m,params),q)
    require(np.array_equal(z,z2),"Reloaded head mismatch")
    pools=[(r["internal_api"],int(r["num_threads"])) for r in threadpool_info()]
    require(all(n<=4 for _,n in pools),"Thread overrun")
    dest=D/(job+".npz")
    save_npz(dest,params)
    return [dest],dict(model=m,fold=j,threads=4,device="cpu",seed=20261222,source=sha(p),
            train_n=len(tr),query_n=len(qr),logits_sha256=array_sha(z),reproduced=True,
            max_abs=float(np.max(np.abs(z-old["logits"]))),reloaded=True,threadpools=pools)


def completed(job):
    r=read(D/"receipts"/(job+".json"))["details"]
    require(r["max_abs"]==0 and r["reloaded"] and r["reproduced"],"Replay not identical")


def finish():
    records=[]
    for j in tasks():
        completed(j)
        r=read(D/"receipts"/(j+".json"))["details"]
        records.append({k:v for k,v in r.items() if k!="threadpools"})
    put(D/"replay.csv",csv_data(records))
    store(D/"complete.json",dict(tasks=len(records),receipts=verified("restore"),table=sha(D/"replay.csv")))
