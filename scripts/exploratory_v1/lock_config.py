"""Freeze resource-only choices before comparing any new tool predictions."""
from queue_local import *
import platform
def main():
    stamp_check()
    require(not LOCK.exists() and not STORE.exists(),"lock already exists")
    require("PASS 37 keyed splits" in (LOG/"precheck.log").read_text(encoding="utf8"),"preflight")
    require("adapter PASS" in (LOG/"ct_block_parity.log").read_text(encoding="utf8"),"CT parity")
    a={p.name.split(".resources")[0]:load(p) for p in LOG.glob("*.resources.json")}
    selected={"SingleR":["SingleRG0_32_32768_b","SingleRS0_32_32768"],
              "Seurat":["SeuratG2000_16_4096","SeuratS2000_16_4096"],
              "CellTypist":["CellTypistG0_6_8192_c","CellTypistS0_6_8192_c"],
              LABELS[-1]:["lightgbmG2000_8_512_b","lightgbmS2000_8_512_b"]}
    chosen=[]
    for tool,pair in selected.items():
        for run,idx in zip(pair,(7,6)):
            v=a[run]
            require(v["exit_code"]==0 and not v["pressure_stop"],"unstable record "+run)
            check_result(X/"tmp"/(run+".csv"),("closed",idx,None,None),tool)
            chosen.append(run)
    require(a["CellTypistS0_6_8192_mv"]["pressure_stop"] and
            a["SeuratG0_16_4096"]["pressure_stop"],"capacity")
    res=[]
    for run,v in sorted(a.items(),key=lambda z:z[1]["started"]):
        status="completed"
        if v["pressure_stop"]:status="minimum allocation exceeded available memory" if v["seconds"] is None else "sustained memory pressure with full graph after inductive predictions"
        elif v["exit_code"]:status="five-class output interface on closed set, corrected"
        worker=LOG/(run+".worker.log")
        warnings=worker.read_text(encoding="utf8",errors="replace").count("convergence failure for k-means") if worker.exists() else 0
        res.append(dict(run=run,tool=v["tool"],study={"Gala":"SRP285817","Shahan":"SRP267870"}[v.get("study","Gala")],stage="HDF5" if run.startswith("export") else "pilot",
            cap=v.get("cap",0),threads=v["threads"],batch=1024 if run.startswith("export") else v["batch"],voting=v.get("voting",0),
            seconds=v["seconds"],peak_rss_gib=v["peak_rss_gib"],peak_private_gib=v["peak_private_gib"],
            available_start_gib=v["available_start_gib"],min_available_gib=v["min_available_gib"],
            allocation_lower_gib=v.get("minimum_gib"),chosen=run in chosen,status=status,kmeans_warnings=warnings))
    summary("pilot_resources.csv",res)
    timings={k:[a[m]["seconds"] for m in pair] for k,pair in selected.items()}
    # Gala normalized export was launched before the resource monitor. Use the measured phase timestamps.
    timings["HDF5_log"]=[13.806,a["export_SingleRS0_16_16384"]["seconds"]]
    timings["HDF5_raw"]=[a["export_SeuratG2000_16_4096"]["seconds"],a["export_SeuratS2000_16_4096"]["seconds"]]
    timings["orchestration_and_two_log_hashes"]=[12.,12.]
    projected=[]
    for k,(gala,shahan) in timings.items():
        times=[gala+(shahan-gala)*(int(r["n_query"])-5575)/(115344-5575) for r in table(S/"panel_checks.csv")]
        projected.append(dict(component=k,Gala_seconds=gala,Shahan_seconds=shahan,seconds_37=sum(times),
                              low_seconds_37=37*min(gala,shahan),high_seconds_37=37*max(gala,shahan)))
    total={k:sum(v[k] for v in projected) for k in projected[0] if k!="component"}
    summary("runtime_projection.csv",projected+[dict(component="total",**total)])
    sources=[p for p in HERE.iterdir() if p.suffix in {".py",".R",".ps1"}]+[
        SRC/"trees.py",E.NATIVE/"lightgbm/lib/lib_lightgbm.dll",E.OUT/"native/csr_rows.dll",X/"environment.json",
        X/"summary/R_packages.csv",X/"summary/pilot_resources.csv",X/"summary/panel_checks.csv",X/"summary/runtime_projection.csv"]
    sources=[p for p in sources if p.is_file()]+list(E.NATIVE.rglob("lib_lightgbm.dll"))
    cfg=dict(analysis=TAG,locked_at=now(),seed=SEED,preregistered_decision="unconfirmed",selected_pilots=selected,
        io_threads=4,io_chunk=1024,parallel_splits=1,parallel_tools=1,
        SingleR=dict(threads=32,batch=32768,globals_GiB=12,cap=0,pruning="complete_query_once"),
        Seurat=dict(threads=16,batch=4096,globals_GiB=12,cap=2000,prediction="joint_query",future="sequential"),
        CellTypist=dict(threads=6,batch=8192,cap=0,majority_voting=False,blas=1,training_batch=1000,epochs=10,
           batch_number=100,with_mean=True,statistics_rows=4096,feature_selection=True,top_genes=300,use_SGD=True,mini_batch=True),
        pressure_stop="0.25s observations, 20 successive severe pressure samples per monitor.py or commit free under 0.75 GiB",
        projected_hours=total["seconds_37"]/3600,endpoint_range_hours=[total[k]/3600 for k in ("low_seconds_37","high_seconds_37")],
        projection="Linear interpolation by query size between the pilot extremes, summed over 37 splits. Two HDF5 exports share normalized inputs between SingleR and CellTypist. Allow 12 seconds per split for orchestration and hashes. Endpoint ranges are descriptive and ignore reductions in open-set training size.",
        control_sha256=sha(X/"control.json"),bootstrap_sha256=sha(S/"bootstrap_intervals.csv"),
        sources={E.rel(p):sha(p) for p in sorted(set(sources))},
        basis=["One tool and split at a time. SingleR was fastest with 32 threads at both extremes, briefly using over 10 GiB on Gala. Seurat used 16 threads for faster reference processing and joint query mapping.",
               "CellTypist timing compared 1, 3, 6 and 8 threads. Six minimized summed median time across the two stages on an idle host. Only minibatches were dense.",
               "Concurrency increased runtime. Both Shahan stages took about 236 seconds in parallel with the tree. R peak memory limited concurrency. See pilot resource records."],
        sgd_empty_host_ms={"1":[132.40,8.56],"3":[67.38,12.72],"6":[47.49,13.15],"8":[47.60,14.03]},
        role="Pilots evaluated resources only. See the stamped plan for algorithm settings. Zero denotes the full reference.")
    cfg[LABELS[-1]]=dict(threads=8,preprocess_threads=8,cap=2000,batch=512,
         parameters="unchanged scripts/expansion_v1_formal/trees.py params + fit_tree, 200 boosting rounds")
    put(LOCK,cfg)
    put(X/"compute_lock.sha256",sha(LOCK)+"\n")
    config()
    print(now(),"LOCKED",cfg["projected_hours"],cfg["endpoint_range_hours"])
if __name__=="__main__":main()
