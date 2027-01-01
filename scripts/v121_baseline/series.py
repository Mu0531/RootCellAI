"""Foreground sequence of authorized local steps. The step supervisor owns all workers."""
from origin import HERE,ROOT,OUT,require,prerequisites,read,now,sha,store
from pathlib import Path
import sys
import subprocess
import os
import time

ORDER=("score","restore","positives","auxiliary","zero","multi","ranking","validate_runs","independent")


def sequence(steps):
    prerequisites()
    require(steps and all(s in ORDER for s in steps),"Choose analysis steps only")
    k=ORDER.index(steps[0])
    require(tuple(steps)==ORDER[k:k+len(steps)],"Preserve step order")
    require(not (OUT/"verification.json").exists(),"The delivered run is sealed")
    start=read(OUT/"state.json")
    require(start["status"] in ("complete","failed","paused","resource_pause"),"A worker is already active")
    for step in steps:
        if (OUT/"STOP").exists() or (OUT/"ABORT").exists():
            print(now(),"Pause marker, not starting",step,flush=True)
            return
        stamp=time.strftime("%Y%m%d-%H%M%S")
        root=OUT/(stamp+"-"+step)
        args=[sys.executable,"-B","-X","utf8","-u",str(HERE/"run.py"),"--"+step]
        print(now(),"Launching",step,"sequentially",flush=True)
        with root.with_suffix(".log").open("xb") as stdout, root.with_suffix(".err").open("xb") as stderr:
            result=subprocess.run(args,cwd=ROOT,stdout=stdout,stderr=stderr)
        status=read(OUT/"state.json")
        good=(result.returncode==0 and status["step"]==step and status["status"]=="complete"
              and status["total"]==status["done"] and not status["worker"])
        store(root.with_suffix(".json"),dict(ended=now(),step=step,exit=result.returncode,state=status,
              supervisor_log=sha(root.with_suffix(".log")),supervisor_err=sha(root.with_suffix(".err"))))
        require(good,"Step did not finish cleanly: "+step)
        print(now(),step,"complete",status["done"],flush=True)


if __name__=="__main__":
    sequence(sys.argv[1:])
