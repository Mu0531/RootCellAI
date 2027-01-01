"""Six-class replication gate. No five-class job can start without four passing receipts."""
from origin import (ROOT,HERE,OUT,require,read,sha,put,csv_data,store,array_sha,save_npz,now,hashes)
from run import verified
import reference as ref

D = OUT/"acceptance"
TABLE = D/"acceptance.csv"
PASS = D/"passed.json"


def tasks():
    return ref.tasks()


def sources():
    verified("reference")
    return [HERE/"reference.py", HERE/"network.py", HERE/"original_cpu.py", HERE/"extract.py",
            ref.D/"identity.json", ref.D/"alignment.csv",*ref.D.glob("out*.json"),
            ROOT/"scripts/diagnostics/representations.py", ref.HIST]


def guard(job):
    ref.guard(job)
    verified("reference")
    require(all(read(ref.D/(j+".json"))["all_equal"] for j in tasks()), "All inputs must pass first")
    for prev in tasks()[:tasks().index(job)]:
        completed(prev)


def f1(y,z):
    import numpy as np
    from sklearn.metrics import f1_score
    matrix = np.bincount(6*y+z.argmax(1),minlength=36).reshape(6,6)
    values = 2*matrix.diagonal()/(matrix.sum(0)+matrix.sum(1))
    check = f1_score(y,z.argmax(1),labels=np.arange(6),average="macro",zero_division=0)
    require(abs(check-values.mean())<1e-14,"Independent F1")
    return float(values.mean())


def compare(o,d,old,c):
    from rootcellai.cohort import STUDIES
    y = c.label[d["query"]]
    new,prior = f1(y,d["logits"]), f1(y,old["logits"])
    a,b = ref.RANGES[o]
    scores = ref.old_ranges(o)
    deviation = max(a-new,new-b,0.)
    return dict(study=STUDIES[o], n=len(y), **scores, low=a, high=b, min_exact=min(scores.values()),
                max_exact=max(scores.values()), mlp11=new, mlp16=prior, outside_pp=100*deviation,
                pass_gate=a-.01<=new<=b+.01,tensors=11,parameters=579462)


def execute(job):
    import numpy as np
    from rootcellai.cohort import Cohort
    from representations import matrix
    import network
    o = int(job[-1])
    c = Cohort()
    proof = read(ref.D/(job+".json"))
    p = ref.OLD_CTRL/(job+"-full-mlp.npz")
    require(sha(p)==proof["archive_sha256"],"Unexpected source")
    old = ref.archived(p)
    d = {k:old[k] for k in ref.FIELDS}
    x,q = [matrix(c,d[k],d) for k in ("train","query")]
    checks = {k:array_sha(v) for k,v in dict(**d,x=x,q=q).items()}
    require(checks==proof["arrays"],"Archive and regenerated matrices differ")
    net,weights,info = network.train(x,c.label[d["train"]].astype(np.int64),6)
    del x
    z,h = network.predict(net,q)
    d.update(**weights,logits=z,classes=np.arange(6),embedding=h)
    require(np.array_equal(network.predict(network.restore(d,6),q,False),z),"Reloaded logits differ")
    result = compare(o,d,old,c)
    dest = D/(job+".npz")
    save_npz(dest,d)
    print(now(),result,flush=True)
    return [dest],dict(**info,arrays=checks,comparison=result,source=sha(p),logits_sha256=array_sha(z))


def completed(job):
    r=read(D/"receipts"/(job+".json"))["details"]
    require(r["parameters"]==579462 and r["tensors"]==11 and r["comparison"]["pass_gate"],
            "HARD STOP: six-class acceptance failed "+job)


def recompute_gate():
    from rootcellai.cohort import Cohort
    import numpy as np
    import network
    receipts=verified("acceptance")
    c=Cohort()
    output=[]
    for o,j in enumerate(tasks()):
        completed(j)
        old=ref.archived(ref.OLD_CTRL/(j+"-full-mlp.npz"))
        with np.load(D/(j+".npz"),allow_pickle=False) as d:
            ref.same_inputs(d,old)
            require(sum(d[k].size for k in network.EXPECTED)==579462 and
                    len([k for k in d.files if "." in k])==11,"Saved architecture")
            row=compare(o,d,old,c)
            require(row==read(D/"receipts"/(j+".json"))["details"]["comparison"] and row["pass_gate"],
                    "HARD STOP: independent recomputation failed")
            output.append(row)
    return output,receipts


def finish():
    rows,receipts=recompute_gate()
    sig=put(TABLE,csv_data(rows))
    store(PASS,dict(accepted=len(rows),all_pass=True,tolerance=.01,table=sig,receipts=receipts))
    print(rows,flush=True)


def gate():
    meta=read(PASS)
    require(meta["accepted"]==4 and meta["all_pass"] and meta["tolerance"]==.01
            and sha(TABLE)==meta["table"] and verified("acceptance")==meta["receipts"],"Gate seal")
    for j in tasks():
        completed(j)
