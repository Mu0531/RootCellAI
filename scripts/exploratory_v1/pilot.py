"""Explicit engineering pilot jobs. Resource-only. Does not load query labels."""
from monitor import *
def pilot(tool,d,cap,n,batch,vote=0):
    if tool not in ("SingleR","CellTypist","Seurat","lightgbm"):raise ValueError(tool)
    key="closed_"+dict(G="SRP285817",S="SRP267870")[d]
    lab=dict(G="Gala",S="Shahan")[d]
    kind="raw" if tool=="Seurat" else "log"
    job=tool+d+str(cap)+"_"+str(n)+"_"+str(batch)+("_mv" if vote else "")
    if os.getenv("PILOT_ID"):job+="_"+os.getenv("PILOT_ID")
    h=x/"tmp"/(lab+("_"+str(cap) if cap else "")+"_"+kind+".h5")
    meta=dict(tool=tool,study=lab,cap=cap,batch=batch,voting=vote,input=h.name)
    out=x/"tmp"/(job+".csv")
    if tool!="lightgbm" and not h.exists():
        t=h.with_suffix(".partial")
        rec=watch([sys.executable,"-B",here/"inputs.py",key,cap,kind,t,4,1024],"export_"+job,4,meta)
        if rec["exit_code"]:raise RuntimeError(job+" export")
        os.replace(t,h)
    if tool=="Seurat" and not cap and d=="G":
        import h5py
        with h5py.File(h) as f: nnz=len(f["ref/i"])
        # Minimum resident footprint of live dgCMatrix layers, even assuming shared column pointers and i.
        minimum=nnz*20/gb
        av=memory()[0]
        if minimum>av:
            rec=dict(analysis="post_unblinding_exploratory",run=job,started=timestamp(),threads=n,
                     available_start_gib=av,minimum_gib=minimum,peak_rss_gib=None,peak_private_gib=None,
                     min_available_gib=None,pressure_stop=True,exit_code=None,seconds=None,
                     status="allocation bound counts+normalized (20*nnz bytes) exceeds available RAM",**meta)
            (logs/(job+".resources.json")).write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding="utf8")
            print(rec,flush=True)
            return
    if tool in ("Seurat","SingleR"):args=rcommand(h,tool,out,n,batch,12)
    elif tool=="CellTypist":args=[ct,"-B",here/"run_ct.py",h,out,n,batch,vote]
    else:args=[sys.executable,"-B",here/"capped_tree.py",key,out,n,cap]
    rec=watch(args,job,n,meta)
    if rec["exit_code"]:print("pilot issue",job,flush=True)
if __name__=="__main__":
    for pid in os.getenv("WAIT_FOR","").split():
        try:psutil.Process(int(pid)).wait()
        except psutil.NoSuchProcess:pass
    for case in sys.argv[1:]:
        tool,d,*params=case.split(",")
        pilot(tool,d,*map(int,params))
