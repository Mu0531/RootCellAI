"""Local, hidden, resumable post-unblinding comparisons. No network or dependency installation."""
from inputs import *
from monitor import watch,ct,rcommand,memory
import shutil,msvcrt,contextlib,psutil,ctypes,datetime

LOCK=X/"compute_lock.json"
STORE=X/"commits"
ERRORS=X/"failures"
SCRATCH=X/"work"
LABELS=("SingleR","Seurat","CellTypist","lightgbm_cap2000:max_logit")
VOTE="CellTypist:majority_voting"
def slug(t):return t.replace(":","_")
def unit(key,tool):return splits.job(key)+"__"+slug(tool)
def path_for(key,tool):return STORE/unit(key,tool)
def fail_path(k,m):return ERRORS/(unit(k,m)+".json")
def methods(cfg):
    return list(LABELS)+([VOTE] if cfg["CellTypist"]["majority_voting"] else [])
def log(msg):
    with (LOG/"queue.log").open("a",encoding="utf8") as f:print(now(),msg,file=f,flush=True)
@contextlib.contextmanager
def mutex():
    with (X/"queue.lck").open("a+b") as f:
        if not f.tell():f.write(b"0");f.flush()
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError("Another local queue holds the file lock")
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def config():
    stamp_check()
    require(sha(LOCK)==(X/"compute_lock.sha256").read_text().strip(),"engineering lock")
    cfg=load(LOCK)
    require(all(sha(ROOT/p)==v for p,v in cfg["sources"].items()),"frozen source drift")
    require(sha(X/"summary/bootstrap_intervals.csv")==cfg["bootstrap_sha256"],"bootstrap")
    require(cfg["Seurat"]["cap"]==cfg[LABELS[-1]]["cap"]==2000 and
            cfg["CellTypist"]["cap"]==cfg["SingleR"]["cap"]==0,"roster cap")
    return cfg

def check_result(file,key,tool):
    # Validate ordinals and data types, without decoding any query truth.
    study,black=splits.roster([key[1]])
    require(np.all(black[study==key[1]]==-1),"blackout")
    EVAL=read_predictions(file,key,study,black)
    require(len(EVAL[1])==int(splits.support()[key[1]].sum()),"query count")
def inspect_commit(k,m):
    dest=path_for(k,m)
    rec=load(dest/"commit.json")
    require(rec["lock"]==sha(LOCK) and rec["method"]==m and rec["split"]==splits.job(k) and
            sha(dest/"cells.csv")==rec["prediction_sha256"],"receipt "+unit(k,m))
    return rec
def record_error(key,tool,error,where):
    name=unit(key,tool)
    log("FAIL "+name+" "+str(error))
    dest=LOG/(name+f".{time.time_ns()}.error.txt")
    body=traceback.format_exc()+"\n"
    for w in where:
        if w.exists():body+="\n"+w.name+"\n"+w.read_text(encoding="utf8",errors="replace")
    put(dest,body)
    put(fail_path(key,tool),dict(at=now(),split=splits.job(key),method=tool,detail=dest.name,
                                 error=type(error).__name__,lock=sha(LOCK)))
def commit(key,tool,file,ref_sha,profile):
    check_result(file,key,tool)
    dest=path_for(key,tool)
    if dest.exists():
        inspect_commit(key,tool)
        return
    pending=dest.with_name(dest.name+f".{time.time_ns()}.pending")
    pending.mkdir(parents=True)
    os.replace(file,pending/"cells.csv")
    rec=dict(split=splits.job(key),method=tool,at=now(),train_sha256=ref_sha,lock=sha(LOCK),
             prediction_sha256=sha(pending/"cells.csv"),resources=profile)
    put(pending/"commit.json",rec)
    os.rename(pending,dest)
    log("COMMIT "+unit(key,tool))
def generate(key,m,cfg):
    spec=cfg[m]
    cap=spec["cap"]
    n=spec["threads"]
    name=unit(key,m)+"_"+str(time.time_ns())
    logs=[LOG/(name+".worker.log")]
    work=SCRATCH/splits.job(key)
    out=work/(name+".csv")
    vote=m=="CellTypist" and spec["majority_voting"]
    try:
        work.mkdir(parents=True,exist_ok=True)
        ref=split_for(key,cap)
        sig=identifier(ref)
        if cap:
            other=LABELS[-1] if m=="Seurat" else "Seurat"
            if path_for(key,other).exists():
                require(inspect_commit(key,other)["train_sha256"]==sig,"paired subsample")
        batch=spec["batch"]
        if m==LABELS[-1]:
            cmd=[sys.executable,"-B",HERE/"capped_tree.py",splits.job(key),out,n,cap]
        else:
            kind="raw" if m=="Seurat" else "log"
            h=work/(kind+".h5")
            if not h.exists():
                temp=h.with_suffix(".partial")
                export="export_"+name
                logs.append(LOG/(export+".worker.log"))
                prof=watch([sys.executable,"-B",HERE/"inputs.py",splits.job(key),cap,kind,temp,
                            cfg["io_threads"],cfg["io_chunk"]],export,cfg["io_threads"])
                require(prof["exit_code"]==0,"HDF5 export")
                os.replace(temp,h)
                put(h.with_suffix(".digest"),sha(h))
            else:
                require(sha(h)==h.with_suffix(".digest").read_text(),"shared HDF5 integrity")
            with h5py.File(h) as f:
                require(f.attrs["train_sha256"]==sig and f.attrs["scale"]==kind and f.attrs["cap"]==cap and
                        np.array_equal(f["ref/cell_ordinal"][:],ref.train) and np.array_equal(f["query/cell_ordinal"][:],ref.query)
                        and set(f["query"])=={"cell_ordinal","x","p","i"} and set(f)=={"ref","query","genes"} and
                        len(f["genes"])==(30766 if key[1]==5 else 32241),"HDF5 fields and fold")
            if m=="CellTypist":cmd=[ct,"-B",HERE/"run_ct.py",h,out,n,batch,int(vote)]
            else:cmd=rcommand(h,m,out,n,batch,spec["globals_GiB"])
        log("START "+unit(key,m))
        profile=watch(cmd,name,n,dict(split=splits.job(key),method=m))
        if profile["exit_code"] and not (vote and out.exists()):
            raise RuntimeError("worker exit "+str(profile["exit_code"])+", pressure="+str(profile["pressure_stop"]))
        commit(key,m,out,sig,profile)
        if vote:
            try:
                require(profile["exit_code"]==0,"majority worker failed")
                commit(key,VOTE,out.with_suffix(".vote.csv"),sig,profile)
            except Exception as err: record_error(key,VOTE,err,logs)
    except Exception as err:
        record_error(key,m,err,logs)
        if vote and not path_for(key,VOTE).exists():record_error(key,VOTE,err,logs)
def status(phase,key=None,tool=None):
    d=dict(analysis=TAG,phase=phase,updated=now(),pid=os.getpid(),lock=sha(LOCK),
           split=splits.job(key) if key else None,tool=tool,
           committed=sum(1 for p in STORE.glob("*/commit.json")),failed=len(list(ERRORS.glob("*.json"))),
           expected=37*len(methods(load(LOCK))))
    put(X/"progress.json",d)
    return d
def wake():
    name=os.environ.get("EXPLORATORY_READY")
    if name:
        api=ctypes.windll.kernel32
        api.OpenEventW.restype=ctypes.c_void_p
        h=api.OpenEventW(2,False,ctypes.c_wchar_p(name))
        if h:
            api.SetEvent(ctypes.c_void_p(h))
            api.CloseHandle(ctypes.c_void_p(h))
def cleanup(key):
    work=SCRATCH/splits.job(key)
    require(work.resolve().parent==SCRATCH.resolve() and SCRATCH.resolve().parent==X.resolve(),"work root")
    if work.exists():
        for p in work.iterdir():
            if p.is_file() and p.suffix in (".h5",".partial",".digest",".csv"):
                p.unlink()
        if not list(work.iterdir()):work.rmdir()
def main():
    import finalize
    with mutex():
        try:
            cfg=config()
            E.verify_cache()
            started=False
            status("starting")
            # Detect a worker surviving an interrupted parent before resuming.
            for p in psutil.process_iter(["pid","cmdline"]):
                if p.pid==os.getpid():continue
                args=p.info["cmdline"] or []
                if any(str(HERE/f) in args for f in ("run_ct.py","run_R.R","inputs.py","capped_tree.py")):
                    raise RuntimeError("previous worker still running "+str(p.pid))
            if "--finalize" not in sys.argv:
                tasks=sorted(keys(),key=lambda k:(k[1]!=6,k[3] is None,k[1],-1 if k[3] is None else k[3]))
                for key in tasks:
                    try:cleanup(key)
                    except Exception as err:
                        for m in methods(cfg):
                            if not path_for(key,m).exists():record_error(key,m,err,[])
                        continue
                    for m in ("SingleR","CellTypist","Seurat",LABELS[-1]):
                        dest=path_for(key,m)
                        if dest.exists() or fail_path(key,m).exists():
                            if dest.exists():
                                try:inspect_commit(key,m)
                                except Exception as err:record_error(key,m,err,[])
                            continue
                        before=status("running",key,m)["committed"]
                        generate(key,m,cfg)
                        after=status("running",key,m)["committed"]
                        if not started and after>before:
                            started=True
                            try:
                                finalize.build(cfg,final=False)
                                log("verified first delivery snapshot")
                            except Exception:put(LOG/"snapshot_failure.log",traceback.format_exc())
                            wake()
                    try:cleanup(key)
                    except Exception:put(LOG/(splits.job(key)+"_cleanup.error.log"),traceback.format_exc())
            status("summarizing")
            finalize.build(cfg,final=True)
            outcome=status("completed_with_missing" if finalize.missing_count() else "completed")
            log("END "+str(outcome))
        except Exception:
            put(LOG/"fatal.log",traceback.format_exc())
            status("fatal")
            raise
        finally:wake()
if __name__=="__main__":main()
