"""One CPU worker at a time, immutable step identities, fail-closed prerequisites."""
import importlib
import subprocess
import sys
import os
import time
import traceback
from origin import (OUT, ROOT, HERE, REG, INVENTORY, require, base, monitor, read, sha, store,
                    prerequisites, validate, exclusive, hashes, now, psutil, GIB, keyname)

STEPS = ("inputs", "acceptance", "nested", "positives", "restore", "score", "zero", "multi",
         "ranking", "review", "reference", "auxiliary", "validate_runs", "independent")
STATE = OUT / "state.json"


def stage_folder(stage):
    require(stage in STEPS, stage)
    return OUT / stage


def seal(stage):
    folder = stage_folder(stage)
    data = read(folder/"identity.json")
    validate(data["inputs"])
    require(data["jobs"] and data["step"] == stage, "Stage identity")
    return sha(folder/"identity.json"), data["jobs"]


def check_job(stage, job, identity):
    p = stage_folder(stage)/"receipts"/(job+".json")
    if not p.exists():
        return False
    r = read(p)
    require(r["identity"] == identity and r["step"] == stage and r["job"] == job, p)
    require(len(r["outputs"]) > 0, "Empty receipt")
    validate(r["outputs"])
    return True


def verified(stage):
    sig, jobs = seal(stage)
    folder = stage_folder(stage)
    require(all(check_job(stage, j, sig) for j in jobs), f"Incomplete {stage}")
    require(len(list((folder/"receipts").glob("*.json"))) == len(jobs), "Receipt count")
    return hashes([folder/"identity.json", *(folder/"receipts"/(j+".json") for j in jobs)])


def bind(stage, module):
    sources = [HERE/"origin.py", HERE/"run.py", HERE/(stage+".py"), REG, INVENTORY,
               OUT/"port.json", *module.sources()]
    jobs = module.tasks()
    require(jobs and len(set(jobs)) == len(jobs), "Invalid job list")
    require(sha(INVENTORY)=="cf30de77ab684457d6c381ed1433e7a9aa6c9478108bb398695358e1faaa39dd",
            "Original inventory changed")
    return dict(step=stage, jobs=jobs, inputs=hashes(sources), device="cpu", threads=4, interop=1,
                seed=20261222, max_gib=4, min_system_free_gib=2, min_disk_free_gib=15)


def worker(stage, job, sig):
    prerequisites()
    state = read(STATE)
    proc = psutil.Process()
    require(state["pid"] in {p.pid for p in proc.parents()} and state["step"]==stage
            and state["active"]==job and state["identity"]==sig, "Not started by supervisor")
    expected, jobs = seal(stage)
    require(expected == sig and job in jobs and not check_job(stage,job,sig), "Worker identity or rerun")
    module = importlib.import_module(stage)
    module.guard(job)
    t0 = now()
    print(t0, stage, job, "worker", os.getpid(), flush=True)
    products, details = module.execute(job)
    require(products and all(p.resolve().is_relative_to(OUT.resolve()) for p in products), "Output scope")
    require(sha(stage_folder(stage)/"identity.json")==sig, "Changed step")
    receipt = dict(step=stage, job=job, identity=sig, started=t0, ended=now(), worker=os.getpid(),
                   outputs=hashes(products), details=details)
    store(stage_folder(stage)/"receipts"/(job+".json"), receipt)
    print(receipt["ended"], job, details, flush=True)


def supervise(stage):
    with exclusive():
        prerequisites()
        me = psutil.Process()
        skip = {me.pid, *(p.pid for p in me.parents())}
        for proc in psutil.process_iter(["name"]):
            if proc.pid not in skip and (proc.info["name"] or "").lower().startswith("python"):
                try:
                    line = " ".join(proc.cmdline()).replace("\\","/").lower()
                    require("v121_baseline/run.py" not in line, "Other audit process")
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        folder = stage_folder(stage)
        module = importlib.import_module(stage)
        config = bind(stage, module)
        path = folder/"identity.json"
        sig = store(path, config)
        jobs = config["jobs"]
        done = 0
        def update(status, active=None, worker=None, **extra):
            store(STATE, dict(step=stage, time=now(), pid=os.getpid(), worker=worker, active=active,
                              status=status, done=done, total=len(jobs), identity=sig, **extra), True)
        job = None
        try:
            for job in jobs:
                if check_job(stage,job,sig):
                    module.completed(job)
                    done += 1
                    continue
                if (OUT/"STOP").exists() or base.pause_requested():
                    update("paused")
                    return
                require(sha(path)==sig,"Identity file changed")
                module.guard(job)
                rss,free,disk = base.resources()
                if free < 4*GIB or disk < 15*GIB or rss > 4*GIB:
                    update("resource_pause", free=free,disk=disk,rss=rss)
                    raise MemoryError((free,disk,rss))
                log = folder/"logs"/(job+"-"+str(time.time_ns())+".log")
                log.parent.mkdir(exist_ok=True)
                def beat(pid, elapsed, peak, low):
                    update("running",job,pid,log=keyname(log),seconds=round(elapsed,2),
                           peak_mib=round(peak/2**20,2),min_free_gib=round(low/GIB,3))
                beat(None,0,0,free)
                start=time.monotonic()
                with log.open("xb") as out:
                    args = [sys.executable, "-B","-X","utf8","-u",str(HERE/"run.py"),
                            "--worker",stage,job,sig]
                    proc = subprocess.Popen(args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
                    stats = monitor(proc,free,start,OUT/"ABORT",beat)
                require(check_job(stage,job,sig), "Receipt missing")
                store(log.with_suffix(".json"),dict(job=job,stats=stats,sha256=sha(log)))
                module.completed(job)
                done += 1
                update("checkpoint",**stats)
                print(now(),stage,job,done,"/",len(jobs),stats,flush=True)
            verified(stage)
            module.finish()
            update("complete")
        except BaseException as ex:
            update("resource_pause" if isinstance(ex,MemoryError) else "failed",
                   error=traceback.format_exc(), failed_job=job)
            raise


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="--worker":
        worker(*sys.argv[2:])
    elif len(sys.argv)==3 and sys.argv[1]=="--verify":
        prerequisites()
        print(sys.argv[2], len(verified(sys.argv[2]))-1, "verified")
    elif len(sys.argv)==2 and sys.argv[1][2:] in STEPS:
        supervise(sys.argv[1][2:])
    else:
        raise SystemExit("Specify --<step> or --verify <step>")
