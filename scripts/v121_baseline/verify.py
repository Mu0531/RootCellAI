"""Read-only verification after publishing. Seal exactly once, inside the revision tree only."""
import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from origin import (ROOT,OUT,OLD,HERE,REG_SHA,OLD_SHA,INVENTORY,now,require,psutil,base,GIB,sha,
                    hashes,read,put,store,rows,csv_data,prerequisites,validate,protect,exclusive)
from run import verified
import audit_progress

SEAL=OUT/"verification.json"
HASH=OUT/"verification.sha256"
DRIFT="cf30de77ab684457d6c381ed1433e7a9aa6c9478108bb398695358e1faaa39dd"


def items():
    files=[p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for p in OUT.rglob("*"):
        if not p.is_file() or p in (SEAL,HASH) or p.is_relative_to(OUT/"tmp"):
            continue
        require(p.suffix not in (".pending",".part",".tmp"),"Unfinished output "+str(p))
        files.append(p)
    return files


def legacy_check():
    prerequisites()
    require(sha(INVENTORY)==DRIFT, "Original inventory changed")
    protect()
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"","PYTHONHASHSEED":"20261222"}
    cmds=[["scripts/progress.py","--verify"],["scripts/run_controls.py","--verify"],
          ["scripts/diagnostics/run_hvg.py","--verify"],["scripts/diagnostics/ig_integrate.py","--verify"],
          ["scripts/diagnostics/verify_results.py","--verify"]]
    for c in cmds:
        result=subprocess.run([sys.executable,"-B","-X","utf8",*c],env=env,cwd=ROOT,capture_output=True,
                              text=True,encoding="utf8",timeout=1000)
        require(result.returncode==0,(c,result.stdout[-1500:],result.stderr[-1500:]))
        print(now(),c[0],result.stdout.strip().splitlines()[-1],flush=True)
        if c==cmds[-1]:
            require(OLD_SHA in result.stdout and "946" in result.stdout,"Legacy seal")
    validate(read(OLD/"report/verification.json")["sha256"])
    require(sha(OLD/"report/verification.json")==OLD_SHA,"Old seal drift")


def stages():
    from independent import REQUIRED
    import review
    from gate_check import verify as gate_verify
    import extract
    import acceptance
    require(extract.check()==read(OUT/"port.json"),"Function source")
    require(csv_data(gate_verify())==(OUT/"gate_independent.csv").read_bytes(),"Gate check")
    acceptance.gate()
    first=read(OUT/"nested/receipts/s0-t0-inner1.json")["started"]
    last=read(OUT/"acceptance/receipts/out3.json")["ended"]
    require(last<=first,"Nested work predates six-class acceptance")
    status=read(OUT/"state.json")
    require(status["status"]=="complete" and not status["active"] and not status["worker"],"Unfinished queue")
    stage_order=[]
    stats={}
    review.check_extra()
    batch=audit_progress.check("validate_runs",True)
    original=audit_progress.historical(True)
    require(batch["done"]==4 and original["done"]==original["jobs"]==64,"Incomplete historical check")
    stats["validate_runs"]=batch
    stats["historical"]=original
    old_failure=read(OUT/"20261228-075358-validate_runs.json")
    require(old_failure["state"]["failed_job"]=="features" and old_failure["exit"]!=0,
            "Initial feature failure must remain traceable")
    require(read(OUT/"review/complete.json")["reconciliation"]["cohort_exact"],"Cohort verification")
    jobs=[]
    for step in (*REQUIRED,"independent"):
        info=audit_progress.check(step,True)
        require(info["done"]==info["jobs"],"Incomplete task "+step)
        receipts=verified(step)
        folder=OUT/step
        if (folder/"audit.json").exists():
            audit=read(folder/"audit.json")
            if "sha256" in audit:
                validate(audit["sha256"])
                for k,n in audit["rows"].items():
                    with (folder/(k+".csv")).open(encoding="utf8") as stream:
                        require(sum(1 for _ in stream)==n+1,(step,k))
        if (folder/"complete.json").exists():
            complete=read(folder/"complete.json")
            require(complete.get("receipts",complete.get("receipt_hashes"))==receipts,"Completed receipts drift")
        stats[step]=info
        stage_order.append((info["first"],info["last"],step))
        for p in (folder/"receipts").glob("*.json"):
            r=read(p)
            jobs.append((r["started"],r["ended"],r["step"],r["job"]))
    jobs.sort()
    require(all(a[1]<=b[0] for a,b in zip(jobs,jobs[1:])),"Cross-step overlap")
    require(stats["nested"]["done"]==96 and stats["restore"]["done"]==48 and stats["acceptance"]["done"]==4,
            "Unexpected fitting counts")
    for p in (OUT/"restore/receipts").glob("*.json"):
        r=read(p)["details"]
        require(r["threads"]==4 and r["device"]=="cpu" and r["max_abs"]==0 and r["reloaded"],
                "Auxiliary head recovery")
    require(len(list((OUT/"nested").glob("*.npz")))==96 and len(list((OUT/"acceptance").glob("*.npz")))==4,
            "Unexpected model files")
    require(len(list((OUT/"restore").glob("*.npz")))==48 and len(list((OUT/"multi").glob("*.npz")))==8,
            "Unexpected auxiliary heads or reference fits")
    return dict(stats=stats,serial_jobs=len(jobs),peak_mib=max(r["peak_mib"] for r in stats.values()),
                min_free_gib=min(r["min_free_gib"] for r in stats.values()))


def report():
    from publication import Report,REPORT,PREFIX,TEXT,TARGETS,MLPS
    from render_v2 import validate_report,paired_top
    artifact=read(REPORT/"audit.json")
    validate(artifact["inputs"])
    validate(artifact["outputs"])
    r=Report().build()
    require(artifact["checks"]==validate_report(r,REPORT,final=SEAL.exists()),"Report validation")
    require((REPORT/"matrix.csv").read_bytes()==csv_data(r.matrix),"Human summary data")
    require((REPORT/"top50_comparison.csv").read_bytes()==paired_top(),"Paired gene list")
    require(len(r.matrix)==72 and all(all(mode+"_"+key in row for mode in ("matched","deployed")
            for key in ["coverage"]) for row in r.matrix),"Summary operating points")
    require(len(r.tables["leaf_folds"][1])==24 and len(r.tables["complete_matrix"][1])==72,
            "Missing summary rows")
    for m in MLPS:
        for s in ("msp_b","mlp_l2_gate5","mlp_l2_gate8","mahal_mlp"):
            require(any(row[0]==TEXT["models"][m] and row[1]==__import__("publication").method(s)
                    for row in r.tables["abstract_matrix"][1]),"Core method missing")
    return artifact["checks"]


def deep_check():
    import audit_scores
    import audit_arrays
    import gate_check
    expected=read(OUT/"independent/audit.json")["checks"]
    operations=dict(native_gate=len(gate_check.verify()),**audit_scores.all_op(),**audit_scores.aggregate())
    require(operations==expected["operating_points"],"Independent operating point replay")
    require(audit_arrays.leaf()==expected["leaf_counts"],"Independent raw leaf replay")
    path=audit_arrays.numeric()
    require(path["paths"]==expected["reference_integrals"]["paths"] and
            path["max_reconstructed_sum_diff"]<1e-9,"Independent reconstruction")
    require(audit_arrays.rankings()==expected["gene_ranks"],"Gene rank replay")
    print(now(),"Repeated independent numerical checks",operations,path,flush=True)


def check_seal():
    require(sha(SEAL)==HASH.read_text().split()[0],"New manifest SHA-256")
    result=read(SEAL)
    require(result["registration"]==REG_SHA and result["original_inventory"]==DRIFT
            and result["prior_manifest"]==OLD_SHA,"Broken seal chain")
    require(hashes(items())==result["sha256"],"Unexpected revision file change")
    return result


def run(seal=False,full=False):
    import unit_suite
    require(sys.flags.optimize==0 and sys.dont_write_bytecode,"Use -B and leave assertions enabled")
    if not seal:
        check_seal()
    legacy_check()
    with exclusive():
        tests=unit_suite.suite(False)
        checks=stages()
        rendered=report()
        if full:
            deep_check()
        review=dict(**checks,report=rendered,tests=tests["passed"],
                    independent=read(OUT/"independent/audit.json")["checks"])
    protect()
    if seal:
        require(not SEAL.exists() and not HASH.exists(),"Never replace a seal")
        result=dict(created=now(),registration=REG_SHA,prior_manifest=OLD_SHA,
                    original_inventory=DRIFT,checks=review,sha256=hashes(items()))
        store(SEAL,result)
        put(HASH,(sha(SEAL)+"  verification.json\n").encode("ascii"))
    result=check_seal()
    require(result["checks"]==review,"Independent evidence changed")
    print(now(),"PASS | protected",len(read(INVENTORY)["files"]),"old",946,"new",len(result["sha256"]),
          "tests",tests["passed"],"full",full,flush=True)
    print("New verification SHA-256",sha(SEAL),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal",action="store_true")
    group.add_argument("--verify",action="store_true")
    ap.add_argument("--full",action="store_true")
    args=ap.parse_args()
    run(args.seal,args.full)
