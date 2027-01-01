"""Watch one local analysis process and record its resource use, with no retry on failure."""
from pathlib import Path
import subprocess
import sys
import time
import traceback

from guard import (ROOT,OUT,now,cpu_only,sha,monitor,budget,require,save_json,psutil,GIB)

LOG=OUT/"run_logs"
ALLOWED=("paired","ood_tables","interpret_ood","ig_paths","ig_integrate","benchmark_figures",
         "verify_results","plate_report","summary_figures")


def run(key):
    cpu_only()
    require(key in ALLOWED,key)
    path=Path(__file__).with_name(key+".py").resolve(strict=True)
    LOG.mkdir(parents=True,exist_ok=True)
    log=LOG/(key+"-"+str(time.time_ns())+".log")
    signature=dict(task=key,code=sha(path),started=now(),log=log.name)
    def update(status,**args):
        save_json(log.with_suffix(".json"),dict(time=now(),**signature,status=status,**args))
    def heartbeat(pid,elapsed,peak,low):
        update("running",pid=pid,elapsed_s=round(elapsed,2),peak_mib=round(peak/2**20,2),
               min_free_gib=round(low/GIB,3))
    avail=budget()
    t=time.monotonic()
    print(now(),log.name,flush=True)
    try:
        with log.open("xb") as f:
            proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(path)],cwd=ROOT,stdout=f,
                                  stderr=subprocess.STDOUT,creationflags=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
            stats=monitor(proc,avail,t,LOG/"ABORT",heartbeat)
        require(signature["code"]==sha(path),"Script changed during analysis")
        update("complete",stats=stats,sha256=sha(log))
        print(now(),key,stats,flush=True)
    except BaseException:
        update("failed",error=traceback.format_exc())
        if log.exists():
            print(log.read_text(encoding="utf8",errors="replace")[-2200:],flush=True)
        raise


if __name__=="__main__":
    run(sys.argv[1])
