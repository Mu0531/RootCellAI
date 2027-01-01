"""Hidden worker, resource log and memory pressure cutoff. No evaluation."""
from pathlib import Path
import sys,subprocess as sp,os,time,json,psutil,ctypes,datetime
here=Path(__file__).resolve().parent
root=here.parents[1]; x=root/"artifacts/exploratory_v1"; logs=x/"logs"
r=Path(os.environ.get("ROOTCELL_RSCRIPT",x/"env/R/app/bin/x64/Rscript.exe"))
ct=Path(os.environ.get("ROOTCELL_CT_PYTHON",x/"env/ct/Scripts/python.exe"))
gb=2**30
def timestamp():return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def memory():
    v=(ctypes.c_ulong*2)()
    buf=ctypes.create_string_buffer(64)
    ctypes.c_uint32.from_buffer(buf).value=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(buf): raise ctypes.WinError()
    return tuple(ctypes.c_uint64.from_buffer(buf,i).value/gb for i in (16,32))
def env(n):
    tmp=str(x/"tmp")
    d=dict(os.environ,LC_ALL="C",R_USER=str(x/"env"),R_LIBS_USER=str(x/"env/R/app/library"),
           R_LIBS_SITE=str(x/"env/R/app/library"),PYTHONHASHSEED="20261222",PYTHONDONTWRITEBYTECODE="1",
           PYTHONUTF8="1",PYTHONIOENCODING="utf-8",CELLTYPIST_FOLDER=tmp+"/cthome",MPLCONFIGDIR=tmp+"/mpl",
           NUMBA_CACHE_DIR=tmp+"/numba",TEMP=tmp,TMP=tmp,TMPDIR=tmp,ROOTCELL_DENSE_STREAM="1",
           VECLIB_MAXIMUM_THREADS=str(n),OMP_NUM_THREADS=str(n),MKL_NUM_THREADS=str(n),
           OPENBLAS_NUM_THREADS=str(n),NUMEXPR_NUM_THREADS=str(n),NUMBA_NUM_THREADS=str(n),
           OMP_WAIT_POLICY="PASSIVE",LOKY_MAX_CPU_COUNT=str(n),PYTHONNOUSERSITE="1")
    return d
def watch(args,name,n,extra=None):
    path=logs/(name+".worker.log")
    before=memory()
    start=time.monotonic()
    d=dict(analysis="post_unblinding_exploratory",run=name,started=timestamp(),threads=n,available_start_gib=before[0],
           peak_rss_gib=0.,peak_private_gib=0.,min_available_gib=before[0],pressure_stop=False)
    if extra:d.update(extra)
    with path.open("wb") as stream,(logs/(name+".resources.jsonl")).open("w",encoding="utf8") as meter:
        p=sp.Popen(list(map(str,args)),cwd=root,env=env(n),stdin=sp.DEVNULL,stdout=stream,stderr=sp.STDOUT,
                   creationflags=sp.CREATE_NO_WINDOW)
        proc=psutil.Process(p.pid)
        d["pid"]=p.pid
        red=0; last=-2
        while p.poll() is None:
            try:
                procs=[proc]+proc.children(recursive=True)
                info=[item.memory_info() for item in procs]
                rss=sum(m.rss for m in info)/gb
                prv=sum(m.private for m in info)/gb
                d["peak_rss_gib"]=max(d["peak_rss_gib"],rss,max(m.peak_wset for m in info)/gb)
                d["peak_private_gib"]=max(d["peak_private_gib"],prv,max(m.peak_pagefile for m in info)/gb)
                av,commit=memory()
                d["min_available_gib"]=min(d["min_available_gib"],av)
                dt=time.monotonic()-start
                # Allow <2 GiB. Intervene only on sustained severe memory pressure or imminent commit exhaustion.
                red=(red+1 if av<.32 or (av<.72 and prv>before[0]+1.35 and rss+1.25<prv) else 0)
                if dt-last>=2:
                    print(json.dumps(dict(t=round(dt,2),pid=p.pid,rss=rss,private=prv,available=av,commit_free=commit,
                                          cpu=sum(sum(a.cpu_times()[:2]) for a in procs))),file=meter,flush=True)
                    last=dt
                if red>=20 or commit<.75:
                    d["pressure_stop"]=True
                    for item in procs[::-1]:
                        try:item.kill()
                        except psutil.NoSuchProcess:pass
                    break
            except psutil.NoSuchProcess:pass
            time.sleep(.25)
        d.update(exit_code=p.wait(),seconds=time.monotonic()-start,finished=timestamp())
    (logs/(name+".resources.json")).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(d,ensure_ascii=False),flush=True)
    return d
def rcommand(file,tool,out,n,batch,globals):
    return [r,"--vanilla",here/"run_R.R",file,tool,out,n,batch,globals]
if __name__=="__main__":
    _,tool,name,file,n,batch,*args=sys.argv
    n=int(n)
    out=x/"tmp"/(name+".csv")
    if tool in ("SingleR","Seurat"):
        cmd=rcommand(x/"tmp"/file,tool,out,n,int(batch),12)
    elif tool=="CellTypist":
        cmd=[ct,"-B",here/"run_ct.py",x/"tmp"/file,out,n,batch,*args]
    else:cmd=[sys.executable,"-B",here/"capped_tree.py",file,out,n,batch]
    result=watch(cmd,name,n,dict(tool=tool,batch=int(batch),input=file))
    sys.exit(int(result["exit_code"]!=0))
