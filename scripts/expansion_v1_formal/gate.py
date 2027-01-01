"""Run AB then BA synchronously in fresh interpreters. No policy or evaluation imports."""
from common import *
import subprocess

def binding():
    from fit import core_sources
    return dict(environment=sha(ENV),timing=sha(TIMING),cache=sha(CACHE_R),protocol=PROTO,
                storage=SPEC,sources=core_sources(),reused_cache=sha(REUSE),native=sha(NATIVE_R))

def direction(d):
    a,b=DIRECTIONS[d]
    return ("inner",ORDER.index(a),ORDER.index(b),1)

def worker(d,root):
    execution()
    mon=Monitor(LOG)
    from preflight import validate_host
    from fit import Runner,validate_contract
    validate_contract()
    l=validate_host()
    identity=binding()
    s=Runner(l,mon).run(direction(d),root/d,True,digest(identity))
    require(identity==binding(),"Gate inputs changed")
    sealed(root/(d+".json"),dict(direction=d,pid=os.getpid(),parent=os.getppid(),inputs=identity,resources=mon.close(),
        concurrent=s["concurrent_s"],training_cpu_check=s["lr_verification"],seconds=s["elapsed_s"],commit_sha256=sha(root/d/"commit.json"),query_tissue_decoded=False,
        calibration=False,metrics=False))

def compare(root,workers):
    from fit import audit,bitwise,MODEL_FIELDS,by_view,specs,np
    inputs=binding()
    views={A:np.arange(20631,dtype=np.int32),B:np.arange(20631,28381,dtype=np.int32)}
    runs=[]
    for w in workers:
        d=w["direction"]
        r=load(root/(d+".json"))
        require(w["pid"]==r["pid"] and r["inputs"]==inputs and r["commit_sha256"]==sha(root/d/"commit.json")
                and not any(r[k] for k in ("query_tissue_decoded","metrics","calibration")),"Worker scope")
        require(r["resources"]["os_peak_wset_bytes"]<=5*GIB and r["resources"]["min_available_bytes"]>=3*GIB
            and r["resources"]["min_disk_free_bytes"]>=10*GIB and w["launcher"] in (r["pid"],r["parent"]),
            "Worker scope, RAM or disk")
        w.update(r)
        s,p,m=audit(root/d,direction(d),digest(inputs),True,True)
        require(s["views"]==specs(views) and s["train"]["shape"]==[202079] and s["query"]["shape"]==[28381],
                "Blind population")
        for name,a in p.items():
            require(a["train"].min()>=28381 and m[name]["array_views"]==by_view(a,name,views,1),"Query leakage")
        runs.append((s,p,m))
    (s,x,m),(t,y,n)=runs
    require(s["recipe"]==t["recipe"] and s["pools"]==t["pools"] and
            workers[0]["ended_ns"]<=workers[1]["started_ns"] and workers[0]["pid"]!=workers[1]["pid"],
            "Direction isolation")
    equal={}
    for name in MODEL_FIELDS:
        require(set(x[name])==set(y[name]),"Inventory")
        for k,v in x[name].items():
            require(bitwise(v,y[name][k]),"AB/BA byte drift "+name+"."+k)
            equal[name+"."+k]=dict(m[name]["arrays"][k],bitwise_equal=True)
        for k in ("arrays","array_views","replay_views","full_cache_receipts","reloaded","label_sha256",
                  "training_features_sha256","query_features_sha256","tensor_sha256"):
            require(m[name][k]==n[name][k],"Reconstruction mismatch "+name+"."+k)
    require(len(equal)==53,"53 arrays required")
    elapsed=[w["resources"]["seconds"] for w in workers]
    require(set(elapsed[0])==set(elapsed[1]),"Gate steps")
    avg={k:sum(v[k] for v in elapsed)/2 for k in elapsed[0]}
    concurrent={k:sum(w["concurrent"][k] for w in workers)/2 for k in workers[0]["concurrent"]}
    formal_seconds=sum(v for k,v in avg.items() if not k.startswith(("replay_","gate_")))
    require(formal_seconds<0.8*340.0,"Insufficient speedup")
    require(all(w["training_cpu_check"]["gradient_delta"]<1.e-11 and w["training_cpu_check"]["loss_delta"]<1.e-11
                for w in workers),"Dense reference objective")
    require(all(w["resources"]["os_peak_wset_bytes"]<5*GIB for w in workers),"RSS limit")
    return dict(concurrent_means=concurrent,phase_means=avg,formal_equivalent_seconds=formal_seconds,
        replay_seconds=sum(v for k,v in avg.items() if k.startswith("replay_")),
        attestation_sha256=sha(__file__),inputs=inputs,worker_folder=rel(root),workers=workers,arrays=equal,bitwise_equal=True,
        held="Cortex",query_labels_decoded=False,metrics_computed=False,all_permanent_arrays=53,
        train_shape=[202079,2000],views={A:20631,B:7750},nonoverlap=True,independent_interpreters=True,
        reload_logits_bitwise_equal=True,regenerated_distances_bitwise_equal=True,formal_fits=0,
        mean_fold_seconds=sum(w["seconds"] for w in workers)/2,
        evidence=hashes(p for p in root.rglob("*") if p.is_file()),ended=now())

def validate_gate():
    g=load(GATE)
    require(g["inputs"]==binding() and g["bitwise_equal"] and g["all_permanent_arrays"]==len(g["arrays"])==53
        and all(a["bitwise_equal"] for a in g["arrays"].values()) and not g["metrics_computed"]
        and not g["query_labels_decoded"] and g["independent_interpreters"] and g["nonoverlap"]
        and g["reload_logits_bitwise_equal"] and g["regenerated_distances_bitwise_equal"],"Gate lock")
    check(g["evidence"])
    return g

def main():
    execution()
    with exclusive():
        require(not GATE.exists() and not IDENT.exists(),"Already locked")
        root=OUT/"gate"/str(time.time_ns())
        root.mkdir(parents=True)
        workers=[]
        for d in ("AB","BA"):
            start=time.time_ns()
            with (LOG/("gpu_gate_"+d+".log")).open("wb") as f:
                p=subprocess.Popen([sys.executable,"-B",__file__,d,str(root)],stdout=f,stderr=subprocess.STDOUT)
                require(p.wait()==0,d+" worker failed. See logs/gate_"+d+".log")
            end=time.time_ns()
            pid=load(root/(d+".json"))["pid"]
            trace=hashes([LOG/(str(pid)+".jsonl"),LOG/("gpu_gate_"+d+".log")])
            workers.append(dict(direction=d,pid=pid,launcher=p.pid,started_ns=start,ended_ns=end,trace=trace))
        sealed(GATE,compare(root,workers))
        validate_gate()

if __name__=="__main__":
    if len(sys.argv)==1:
        main()
    else:
        worker(sys.argv[1],Path(sys.argv[2]))
