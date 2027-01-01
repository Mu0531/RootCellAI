"""Run the immutable upstream Scanpy function on all unique training sets in isolation."""
from origin import *
import subprocess
from guard import budget

D=OUT/"historical"
PRIORITY=("out2","s0-t1-inner1","s2-t3-outer")


def scopes():
    result={}
    by_train={}
    for stage in ("acceptance","nested"):
        folder=OUT/stage
        for j in read(folder/"identity.json")["jobs"]:
            record=read(folder/"receipts"/(j+".json"))
            a=record["details"]["arrays"]
            key=a["train"]
            if key not in by_train:
                by_train[key]=j
                file=folder/(j+".npz")
                result[j]=dict(file=file.relative_to(OUT).as_posix(),sha256=record["outputs"][keyname(file)],
                        train_sha256=key,x_sha256=a["x"],jobs=[])
            entry=result[by_train[key]]
            require(entry["x_sha256"]==a["x"],"Repeated training set differs")
            entry["jobs"].append(j)
    require(len(result)==64 and sum(len(r["jobs"]) for r in result.values())==100,"Training set inventory")
    return result


def run():
    prerequisites()
    with exclusive():
        plans=scopes()
        store(D/"scope.json",plans)
        files=[HERE/"historical_exact.py",HERE/"original_audit.py",HERE/"scanpy_audit.py",HERE/"origin.py",
               ROOT/"scripts/diagnostics/guard.py",D/"scope.json",PUBLIC/"src/fold_data.py",
               PUBLIC/"src/runtime.py",OUT/"validate_runs/identity.json",ROOT/"src/rootcellai/cohort.py"]
        sig=store(D/"identity.json",dict(inputs=hashes(files),fit=False,cpu=4,stage="original_preprocessing"))
        order=list(PRIORITY)+[j for j in plans if j not in PRIORITY]
        def present(j):
            receipt=D/(j+".json")
            if not receipt.exists():
                return False
            r=read(receipt)
            require(r["sha256"]==sha(D/(j+".npz")) and r["train_sha256"]==plans[j]["train_sha256"] and
                    r["shared_scaler_equal"] and r["label"]==j, "Unverified historical replay")
            return True
        done=sum(present(k) for k in order)
        def state(status,**extra):
            store(D/"state.json",dict(time=now(),status=status,done=done,total=len(plans),
                       pid=os.getpid(),signature=sig,**extra),True)
        try:
            groups=[list(PRIORITY),*[order[i:i+5] for i in range(3,len(order),5)]]
            for group in groups:
                use=[j for j in group if not present(j)]
                if not use:
                    continue
                validate(read(D/"identity.json")["inputs"])
                require(sha(D/"identity.json")==sig and not (OUT/"STOP").exists(),"Identity or stop")
                memory=budget()
                log=D/("group-"+use[0]+"-"+str(time.time_ns())+".log")
                def record(pid,seconds,peak,low):
                    state("running",worker=pid,active=use,log=log.name,peak_mib=peak/2**20,
                          min_free_gib=low/GIB,elapsed_s=seconds)
                args=[str(ROOT/".venv/Scripts/python.exe"),"-B","-X","utf8","-u",
                      str(HERE/"historical_exact.py"),*use]
                with log.open("xb") as f:
                    t=time.monotonic()
                    worker=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
                    stats=monitor(worker,memory,t,OUT/"ABORT",record)
                require(all(present(j) for j in use),"Missing group output")
                store(log.with_suffix(".json"),dict(log=log.name,jobs=use,sha256=sha(log),stats=stats))
                done+=len(use)
                print(now(),done,stats,flush=True)
            require(all(present(j) for j in order),"Incomplete upstream replay")
            store(D/"complete.json",dict(identity=sig,jobs=done,records=hashes(D/(j+".json") for j in order)))
            state("complete")
        except BaseException as err:
            state("failed",error=repr(err))
            raise


if __name__=="__main__":
    run()
