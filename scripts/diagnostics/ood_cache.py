"""Rebuild query representations and distances for the authenticated nested folds."""
from pathlib import Path
import os
import sys
import time
import subprocess
import traceback

from guard import (ROOT,OUT,OLD,GIB,PRE,base,sha,read,now,require,exclusive,verify_all,
                   monitor,budget,save_json,psutil,frozen)
from outputs import HERE,hashset,put,encode,verify,check_set
from rootcellai.cohort import split,Cohort,LABELS,STUDIES
from representations import Reference, VIEWS, EXTRA, matrix
from permutation import KINDS,generate,hvg_fraction
from leaf_audit import CHECK as LEAF_CHECK, LEAF, query as leaf_query
import numpy as np

OOD=base.main.ART
EVAL=ROOT/"artifacts/evaluation"
PAIRED=ROOT/"artifacts/controls_hvg/analysis"
METHODS=OUT/"diagnostic-methods.md"
CACHE=OUT/"ood_cache"
IDENT=CACHE/"identity.json"
STATE=CACHE/"state.json"
RUN=Path(__file__).resolve()
JOBS=[(o,t,i) for o in range(4) for t in range(6) for i in [j for j in range(4) if j!=o]+[-1]]
CODE=[RUN,*(HERE/k for k in ("representations.py","permutation.py","outputs.py","guard.py",
           "leaf_audit.py","leaf_source.py")),LEAF_CHECK/"audit.json",LEAF/"ELIGIBILITY.md"]


def label(job):
    return base.main.name(("mlp",*job))[4:]


def original(job,m):
    return OOD/(base.main.name((m,*job))+".npz")


def cache_files(job):
    name=label(job)
    return CACHE/(name+".npz"),CACHE/(name+".json")


def provenance():
    return dict(archive=frozen(),code=hashset(CODE),method=sha(METHODS),paired=sha(PAIRED/"audit.json"),
                reference=sha(EVAL/"primary.json"),device="cpu",thread_limit=4,k=50,
                views=list(VIEWS),positive=list(KINDS),jobs=list(map(label,JOBS)))


def ready():
    require(read(ROOT/"artifacts/controls_hvg/state.json")["status"]=="complete","Complete controls first")
    require(verify(PAIRED)["details"]["matched"]==120,"Missing paired report")
    require(sha(METHODS)=="4c3e3792c32d9a2e7bc78a26e719d02e9d7c85d2c2b0a7e9b30b7ecc3632ebb2","Methods")
    require(sha(LEAF_CHECK/"audit.json")=="d2e17caa88c1e6c5effc628df13d8d30add1f37a3ca2134a4c96a6a4284407f1"
            and verify(LEAF_CHECK)["details"]["eligible"]=={"Mesophyll":1938,"Leaf guard cell":3411},
            "Leaf data not eligible")
    verify_all()


def distance_agreement(new,prior):
    require(new.shape==prior.shape and np.isfinite(new).all() and np.all(new>=0),"Distance shape")
    np.testing.assert_allclose(new,prior,atol=2e-7,rtol=1e-6)
    return float(np.abs(new-prior).max())


def packet(job,c):
    o,t,i=job
    tr,q=split(c.study,c.label,o,t,i)
    saved={}
    sums={}
    for m in ("mlp","logreg","lightgbm"):
        p=original(job,m)
        sums[m]=sha(p)
        require(sums[m]==read(p.with_suffix(".json"))["sha256"],p)
        with np.load(p,allow_pickle=False) as z:
            require(np.array_equal(z["train"],tr) and np.array_equal(z["query"],q) and
                    np.array_equal(z["classes"],np.unique(c.label[tr])) and
                    z["logits"].shape==(len(q),5),p)
            if m=="mlp":
                saved={k:z[k] for k in z.files}
            else:
                require(all(np.array_equal(z[k],saved[k]) for k in ("genes","mean","scale")),p)
                if m=="logreg":
                    pca=z["distance"]
                else:
                    require(np.array_equal(pca,z["distance"]),"Auxiliary distance discrepancy")
    require(len(saved["genes"])==len(np.unique(saved["genes"]))==2000,"HVG axis")
    return saved,pca,sums


def measure(job):
    o,t,i=job
    c=Cohort()
    saved,pca,sums=packet(job,c)
    tr,q=saved["train"],saved["query"]
    print(now(),label(job),"train",len(tr),"query",len(q),flush=True)
    x=matrix(c,tr,saved)
    ref=Reference(saved,x,c.label[tr])
    del x
    print(now(),"reference ready",flush=True)
    values=ref.score(matrix(c,q,saved),saved["logits"])
    properties=dict(source=sums,n_train=len(tr),n_query=len(q),forward_max_abs=float(
        np.abs(saved["logits"]-values["logits"]).max()),forward_exact=bool(
        np.array_equal(saved["logits"],values["logits"])),
        mlp_l2_max_abs=distance_agreement(values["mlp_l2"],saved["distance"]),
        pca_raw_max_abs=distance_agreement(values["pca_raw"],pca))
    print(now(),"forward and reference distances verified",properties,flush=True)
    # Preserve original scores at the two archived corners, including any exact ties.
    values["mlp_l2"]=saved["distance"]
    values["pca_raw"]=pca
    values.update(query=q,detected=c.size[q],fraction=hvg_fraction(c,q,saved["genes"]))
    pos=[]
    if i<0:
        known=q[c.label[q]!=t]
        values["positive_rows"]=known
        for kind,control,audit in generate(c,known,saved,o,t):
            print(now(),"checking",kind,audit,flush=True)
            results=ref.score(control)
            values.update({kind+"_"+k:v for k,v in results.items()})
            pos.append(audit)
            del control,results
        print(now(),"scoring audited leaf controls",flush=True)
        leaf,types,libraries=leaf_query(saved)
        values.update({f"leaf_{k}":v for k,v in ref.score(leaf).items()})
        values.update(leaf_type=types,leaf_library=libraries)
        properties["leaf_rows"]=len(types)
        del leaf
    properties["controls"]=pos
    return values,properties


def completed(job,sig):
    path,r=cache_files(job)
    if not r.exists():
        return False
    packet=read(r)
    require(packet["identity"]==sig and packet["job"]==list(job) and packet["forward_exact"]
            and packet["forward_max_abs"]==0 and packet["sha256"]==sha(path),path)
    require(len(packet["controls"])==(3 if job[-1]==-1 else 0),r)
    if job[-1]==-1:
        require(packet["leaf_rows"]==5349,"Leaf coverage")
    for m,val in packet["source"].items():
        require(sha(original(job,m))==val,"Input changed")
    return True


def worker(num,sig):
    job=JOBS[num]
    state=read(STATE)
    proc=psutil.Process()
    require(state["pid"] in {p.pid for p in proc.parents()} and state["active"]==label(job),
            "No controlling process")
    require(provenance()==read(IDENT) and sig==sha(IDENT) and not completed(job,sig), "Cache provenance")
    proc.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    started=now()
    arrays,record=measure(job)
    path,r=cache_files(job)
    tmp=path.with_suffix(".npz.part")
    with tmp.open("wb") as f:
        np.savez(f,**arrays)
    with np.load(tmp,allow_pickle=False) as x:
        for name,value in arrays.items():
            require(np.isfinite(value).all() and np.array_equal(x[name],value),name)
    require(not path.exists() and not r.exists(),"Cache collision")
    pending=r.with_suffix(".pending")
    save_json(pending,dict(identity=sig,job=job,sha256=sha(tmp),started=started,ended=now(),
                    device="cpu",**record))
    tmp.rename(path)
    pending.rename(r)


def reconcile(job,sig):
    p,r=cache_files(job)
    pending,tmp=r.with_suffix(".pending"),p.with_suffix(".npz.part")
    if pending.exists():
        info=read(pending)
        require(info["identity"]==sig and info["job"]==list(job) and not r.exists(),"Pending receipt")
        require(p.exists()!=tmp.exists() and sha(p if p.exists() else tmp)==info["sha256"],p)
        if not p.exists():
            tmp.rename(p)
        pending.rename(r)
    return completed(job,sig)


def verify_cache():
    require(read(IDENT)==provenance(), "Cache source drift")
    sig=sha(IDENT)
    require(all(completed(job,sig) for job in JOBS),"Incomplete representation cache")
    require(len(list(CACHE.glob("*.npz")))==96,"Unexpected cache files")
    print(now(),"Validated all 96 forward passes and distance packets",flush=True)


def supervisor():
    with exclusive():
        ready()
        sig=put(IDENT,encode(provenance()))
        (CACHE/"logs").mkdir(exist_ok=True)
        todo=[j for j in JOBS if not reconcile(j,sig)]
        done=len(JOBS)-len(todo)
        def update(status,active=None,pid=None,**extra):
            save_json(STATE,dict(time=now(),pid=os.getpid(),worker=pid,status=status,
                        done=done,total=96,active=active,identity=sig,**extra))
        try:
            for job in todo:
                if (CACHE/"STOP").exists():
                    update("paused")
                    return
                require(sig==sha(IDENT) and read(IDENT)==provenance(),"Runtime changed")
                free,start=budget(),time.monotonic()
                log=CACHE/"logs"/(label(job)+"-"+str(time.time_ns())+".log")
                def beat(pid,elapsed,peak,low):
                    update("running",label(job),pid,log=log.name,elapsed_s=round(elapsed,1),
                           peak_mib=round(peak/2**20,1),min_free_gib=round(low/GIB,2))
                beat(None,0,0,free)
                with log.open("xb") as out:
                    proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(RUN),
                        "--worker",str(JOBS.index(job)),sig],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
                    stats=monitor(proc,free,start,CACHE/"ABORT",beat)
                require(completed(job,sig), "Missing packet")
                done+=1
                save_json(log.with_suffix(".json"),dict(job=job,stats=stats,sha256=sha(log)))
                update("checkpoint",**stats)
                print(now(),label(job),done,"/ 96",stats,flush=True)
            verify_cache()
            update("complete")
        except BaseException:
            update("failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    if sys.argv[1:]==["--run"]:
        supervisor()
    elif sys.argv[1:]==["--verify"]:
        ready()
        verify_cache()
    elif len(sys.argv)==4 and sys.argv[1]=="--worker":
        worker(int(sys.argv[2]),sys.argv[3])
    else:
        raise SystemExit("Use --run or --verify")
