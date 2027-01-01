"""Execute the original, diagnostic and new tests with local-only temporary paths."""
from origin import (OUT,ROOT,HERE,require,put,store,read,sha,hashes,prerequisites,exclusive,base,GIB,psutil,
                    now)
from pathlib import Path
import subprocess
import os
import re
import sys
import time

QA=OUT/"qa"
GROUPS={"protocol":"tests","archived_diagnostics":"scripts/diagnostics",
        "baseline":"scripts/v121_baseline/test_v121.py",
        "crosschecks":"scripts/v121_baseline/test_crosschecks.py"}


def suite(record=False):
    prerequisites()
    require(not any(read(ROOT/f"artifacts/{k}/state.json").get("worker") for k in
            ("ood","controls","controls_hvg")),"Old worker")
    state=read(OUT/"state.json")
    require(state["status"] in ("complete","resource_pause","failed","paused") and
            not state.get("worker"),"Wait for the active worker")
    info={}
    paths=[]
    for name,group in GROUPS.items():
        folder=ROOT/group
        paths.extend([folder] if folder.is_file() else sorted(folder.glob("test*.py")))
        env=dict(os.environ)
        env.update(PYTHONHASHSEED="20261222",PYTHONDONTWRITEBYTECODE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                   PYTHONPATH=os.pathsep.join(map(str,[ROOT/"src",ROOT/"scripts/diagnostics",HERE])),
                   OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",BLIS_NUM_THREADS="4",
                   NUMEXPR_NUM_THREADS="4",NUMBA_NUM_THREADS="4",CUDA_VISIBLE_DEVICES="",
                   TMP=str(OUT/"tmp"),TEMP=str(OUT/"tmp"))
        tmp=OUT/"tmp"/("pytest-"+str(time.time_ns()))
        require(not tmp.exists() and tmp.resolve().is_relative_to((OUT/"tmp").resolve()),"Test temp ownership")
        cmd=[sys.executable,"-B","-X","utf8","-m","pytest","-p","no:cacheprovider","-q",
             "--basetemp",str(tmp),group]
        result=subprocess.run(cmd,cwd=ROOT,capture_output=True,env=env,timeout=300)
        raw=result.stdout+result.stderr
        out=raw.decode("utf8",errors="replace")
        print(name,out[-1300:],flush=True)
        match=re.search(r"(\d+) passed",out)
        if result.returncode!=0 or not match:
            if record:
                put(QA/("failed-"+name+"-"+str(time.time_ns())+".log"),raw)
            raise ValueError("Tests failed: "+name)
        count=int(match.group(1))
        require(count>0 and not re.search(r"\d+ (skipped|errors?|xfailed|failed)",out),"Unexpected test status")
        info[name]=count
        if record:
            put(QA/(name+".log"),raw)
    data=dict(passed=sum(info.values()),suites=info,files=hashes(paths))
    if record:
        store(QA/"units.json",data)
    else:
        require(data==read(QA/"units.json"),"Test discovery or sources changed")
    return data


if __name__=="__main__":
    require(sys.argv[1:] in (["--record"],["--verify"]),"Expected --record or --verify")
    with exclusive():
        print(now(),suite(sys.argv[1]=="--record")["suites"])
