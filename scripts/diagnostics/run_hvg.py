"""Single-worker CPU runner for the sealed six-class supplementary experiment."""
from pathlib import Path
from itertools import groupby
import os
import subprocess
import sys
import time
import traceback

from guard import (ROOT, OLD, GIB, sha, read, now, save_json, require, exclusive, verify_all,
                   budget, monitor, base, fast, psutil)
from hvg_matching import (DIR, FITS, STATE, ID, MAN, SEEDS, jobs, exclusions, validate, check_identity,
                      stem, cc, np)
from strata import TrainingStrata, digest
from queue_runner import retry_io

HERE = Path(__file__).resolve()
STOP = DIR/"STOP"
TASKS = list(jobs())


def paths(task):
    s = stem(task)
    return FITS/(s+".npz"),FITS/(s+".json")


def completed(task, sig):
    path, receipt = paths(task)
    if not receipt.exists():
        require(not path.exists(), f"Uncommitted output {path}")
        return False
    r = read(receipt)
    require(r["task"]==task and r["identity_sha256"]==sig and
            r["threads"]==read(ID)["threads"][task[2]] and r["device"]=="cpu" and
            r["plan_sha256"]==sha(MAN) and r["worker_code_sha256"]==sha(HERE) and
            sha(path)==r["sha256"],f"Invalid receipt {path}")
    return True


def audit(sig, thorough=False):
    hashes, done = {}, 0
    cohort = cc.Cohort() if thorough else None
    for task in TASKS:
        if not completed(task,sig):
            continue
        path, receipt = paths(task)
        item = read(receipt)
        done += 1
        fold,panel,m,seed = task
        group = fold,panel
        require(hashes.setdefault(group,item["input_sha256"])==item["input_sha256"],"Input mismatch")
        if thorough:
            with np.load(path,allow_pickle=False) as f:
                train,q = cc.partition(cohort,fold)
                exc = exclusions(fold,panel)
                require(np.array_equal(train,f["train"]) and np.array_equal(q,f["query"]) and
                        np.array_equal(exc,f["excluded"]) and digest(exc)==item["exclusion_sha256"] and
                        len(np.unique(f["genes"]))==2000 and not np.intersect1d(f["genes"],exc).size
                        and f["logits"].shape==(len(q),6) and int(f["seed"])==seed
                        and all(np.isfinite(f[k]).all() for k in f.files),path)
    require(len(list(FITS.glob("*.npz")))==done==len(list(FITS.glob("*.json"))),"Unexpected files")
    return done


def fit_batch(indices, sig):
    state = read(STATE)
    require(sig==check_identity() and state["status"]=="running" and
            state["pid"] in {p.pid for p in psutil.Process().parents()} and
            state["indices"]==indices and indices==sorted(set(indices)), "No active supervisor")
    batch = [TASKS[i] for i in indices]
    fold, panel, _, seed = batch[0]
    require(all(t[:2]==[fold,panel] and t[3]==seed for t in batch),"Invalid batch")
    from threadpoolctl import threadpool_limits
    started = time.monotonic()
    with threadpool_limits(limits=1):
        c = cc.Cohort()
        tr,query = cc.partition(c,fold)
        excluded = exclusions(fold,panel)
        if panel.startswith("DH"):
            TrainingStrata(int(fold[-1])).validate(excluded)
        x,q,prep = cc.design(c,tr,query,excluded)
        y = c.label[tr]
    def fingerprint():
        return fast.matrix_digest(x,q,y,tr,query,excluded,prep["genes"],prep["mean"],prep["scale"])
    fp = fingerprint()
    common = dict(train=tr,query=query,excluded=excluded,**prep)
    prep_s = time.monotonic()-started
    if seed != SEEDS[0]:
        name = fold+"-"+panel+"-mlp"
        path = OLD/(name+".npz")
        require(sha(path)==read(MAN)["paired_inputs"][name], "Seed reference changed")
        with np.load(path,allow_pickle=False) as z:
            require(all(np.array_equal(z[k],a) for k,a in common.items()),"Seed preprocessing")
        old = read(path.with_suffix(".json"))
        require(old.get("input_sha256", fp)==fp, "Seed input drift")
    print(now(),"prepared",fold,panel,len(tr),len(query),len(excluded),fp,flush=True)
    process = psutil.Process()
    process.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    for n, task in enumerate(batch):
        if STOP.exists() or base.pause_requested():
            return
        require(sig==check_identity() and not completed(task,sig), "Blocked duplicate")
        model = task[2]
        threads = 8 if model=="lightgbm" else 4
        started_at = now()
        t = time.monotonic()
        print(started_at,"start",stem(task),flush=True)
        if model=="lightgbm":
            z, weights = fast.lightgbm(x,y,q,8)
        elif seed==SEEDS[0]:
            z, weights = cc.classify(model,x,y,q)
        else:
            from rootcellai.models import neural
            require(model=="mlp" and seed in SEEDS[1:], "Seed scope")
            z, _, _, weights = neural(x,y,q,seed=seed)
        seconds = time.monotonic()-t
        require(z.shape==(len(query),6) and np.isfinite(z).all() and fp==fingerprint(),
                "Score or input drift")
        if model=="mlp":
            import torch
            require(torch.version.cuda is None and torch.get_num_threads()==4 and
                    torch.get_num_interop_threads()==1 and torch.are_deterministic_algorithms_enabled(),
                    "Unexpected torch backend")
        arrays = dict(**common,logits=z,seed=np.int64(seed))
        if model=="mlp":
            arrays["loss"] = np.array(weights["loss"])
            require(arrays["loss"].shape==(30,), "Incomplete loss trace")
        path, receipt = paths(task)
        tmp = path.with_suffix(".npz.part")
        with tmp.open("wb") as f:
            np.savez(f,**arrays)
        with np.load(tmp,allow_pickle=False) as f:
            for k,v in arrays.items():
                require(np.isfinite(v).all() and np.array_equal(f[k],v),k)
        require(sha(ID)==sig and not path.exists() and not receipt.exists(), "Output collision")
        result = dict(task=task,device="cpu",seed=seed,threads=threads,priority="AboveNormal",
            started=started_at,finished=now(),worker_pid=os.getpid(),input_sha256=fp,
            exclusion_sha256=digest(excluded),hvg_sha256=digest(prep["genes"]),
            identity_sha256=sig,plan_sha256=sha(MAN),worker_code_sha256=sha(HERE),
            preparation_s=round(prep_s,3),reused=bool(n),fit_s=round(seconds,3),
            peak_mib=round(process.memory_info().peak_wset/2**20,2),sha256=sha(tmp))
        pending = receipt.with_suffix(".pending")
        save_json(pending,result)
        retry_io(lambda:tmp.rename(path),attempts=24,label=path.name)
        retry_io(lambda:pending.rename(receipt),attempts=24,label=receipt.name)
        print(now(),"saved",stem(task),result["sha256"],flush=True)
        del weights,z,arrays


def reconcile(sig):
    for task in TASKS:
        p,r = paths(task)
        pending, tmp = r.with_suffix(".pending"),p.with_suffix(".npz.part")
        if not pending.exists():
            continue
        record = read(pending)
        require(record["task"]==task and record["identity_sha256"]==sig and not r.exists(),
                "Invalid pending receipt")
        require(p.exists()!=tmp.exists() and sha(p if p.exists() else tmp)==record["sha256"],
                "Incomplete pending result")
        if not p.exists():
            tmp.rename(p)
        pending.rename(r)
        require(completed(task,sig),"Recovery")


def supervise():
    import msvcrt
    with exclusive(), (DIR/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        verify_all()
        validate()
        sig = check_identity()
        reconcile(sig)
        done = audit(sig,True)
        def update(status, **p):
            save_json(STATE,dict(status=status,time=now(),pid=os.getpid(),total=len(TASKS),
                        done=done,identity_sha256=sig,**p))
        print(now(),"verified",done,"of",len(TASKS),sig,flush=True)
        try:
            for _, group in groupby(range(len(TASKS)),lambda i:(*TASKS[i][:2],TASKS[i][3])):
                indices = [i for i in group if not completed(TASKS[i],sig)]
                if not indices:
                    continue
                if STOP.exists() or base.pause_requested():
                    update("paused",worker=None,active=None)
                    return
                require(sig==check_identity(),"Identity drift")
                available = budget()
                start = time.monotonic()
                log = DIR/"logs"/(stem(TASKS[indices[0]])+"-"+str(time.time_ns())+".log")
                def beat(pid,elapsed,peak,low):
                    active = [i for i in indices if not paths(TASKS[i])[1].exists()]
                    update("running",indices=indices,worker=pid,active=stem(TASKS[active[0]]) if active else None,
                           completed_in_batch=len(indices)-len(active),log=log.name,elapsed_s=round(elapsed,1),
                           peak_mib=round(peak/2**20,1),min_free_gib=round(low/GIB,3))
                beat(None,0,0,available)
                with log.open("xb") as out:
                    proc = subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(HERE),
                        "--worker",sig,*map(str,indices)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
                    stats = monitor(proc,available,start,DIR/"ABORT",beat)
                committed = [i for i in indices if completed(TASKS[i],sig)]
                done += len(committed)
                save_json(log.with_suffix(".json"),dict(stats=stats,log_sha256=sha(log),
                            completed=committed,finished=now(),identity_sha256=sig))
                print(now(),"verified",done,"of 136",stats,flush=True)
                if len(committed)<len(indices):
                    require(STOP.exists() or base.pause_requested(),"Unexpected partial batch")
                    update("paused",worker=None,active=None)
                    return
                update("checkpoint",worker=None,active=None,**stats)
            require(audit(sig,True)==done==136 and check_identity()==sig,"Incomplete queue")
            update("complete",worker=None,active=None)
            print(now(),"All 136 supplementary receipts verified",flush=True)
        except BaseException:
            done = sum(paths(t)[1].exists() for t in TASKS)
            update("failed",worker=None,active=None,error=traceback.format_exc())
            raise


if __name__=="__main__":
    args = sys.argv[1:]
    if args==["--run"]:
        supervise()
    elif args==["--verify"]:
        validate()
        print("Verified",audit(check_identity(),True),"of 136")
        print(read(STATE))
    elif len(args)>=3 and args[0]=="--worker":
        fit_batch([int(i) for i in args[2:]],args[1])
    else:
        raise SystemExit("Use --run or --verify")
