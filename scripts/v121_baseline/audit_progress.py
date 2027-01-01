"""Read the live local checkpoint, including aggregate resource checks and completed receipts."""
import argparse
from origin import OUT,sha,require,read,validate,psutil,now
from run import STATE


def check(stage,verify=False):
    folder=OUT/stage
    identity=read(folder/"identity.json")
    jobs=identity["jobs"]
    sig=sha(folder/"identity.json")
    require(identity["step"]==stage and len(jobs)==len(set(jobs)),"Job identity")
    if verify:
        validate(identity["inputs"])
    logs={}
    for p in (folder/"logs").glob("*.json"):
        r=read(p)
        require(r["job"] not in logs and r["job"] in jobs,"Duplicate or unknown completion")
        if verify:
            require(sha(p.with_suffix(".log"))==r["sha256"],p)
        logs[r["job"]]=r["stats"]
    records=[]
    for j in jobs:
        if j not in logs:
            break
        r=read(folder/"receipts"/(j+".json"))
        require(r["identity"]==sig and r["job"]==j and r["step"]==stage,"Receipt")
        if verify:
            validate(r["outputs"])
        if records:
            require(records[-1]["ended"]<=r["started"],"Overlapping tasks")
        require(r["started"]<=r["ended"],"Clock drift")
        if stage in ("acceptance","nested"):
            d=r["details"]
            require(d["tensors"]==11 and d["parameters"]==(579462 if stage=="acceptance" else 579333)
                    and d["device"]=="cpu" and d["threads"]==4 and d["interop"]==1
                    and d["seed"]==20261222 and d["epochs"]==30 and d["deterministic"],"Fit settings")
        records.append(r)
    require(len(records)==len(logs),"Checkpoints are not contiguous")
    seconds=sum(r["seconds"] for r in logs.values())
    peak=max([r["peak_mib"] for r in logs.values()] or [0])
    low=min([r["min_free_gib"] for r in logs.values()] or [100])
    require(peak<=4096 and low>=2,"Exceeded budget")
    return dict(step=stage,jobs=len(jobs),done=len(records),elapsed_workers_s=round(seconds,2),
                peak_mib=peak,min_free_gib=low if logs else None,
                first=records[0]["started"] if records else None,last=records[-1]["ended"] if records else None,
                identity=sig)


def show(verify):
    state=read(STATE)
    if (OUT/"historical/state.json").exists() and read(OUT/"historical/state.json")["status"]=="running":
        state=dict(step="historical",**read(OUT/"historical/state.json"))
    active=state["status"]=="running"
    alive=psutil.pid_exists(state["pid"]) if active else False
    print(now(),state["step"],state["status"],state["active"],"supervisor",state["pid"],"alive",alive)
    for p in sorted(OUT.glob("*/identity.json"),key=lambda x:x.stat().st_mtime):
        if p.parent.name=="inputs":
            print("inputs: stopped before fitting; corrected by reference")
            continue
        if p.parent.name=="historical":
            print(historical(verify))
            continue
        if p.parent.name=="validate_runs":
            print("validate_runs: halted at the independent feature comparison; expanded in review")
        print(check(p.parent.name,verify),flush=True)
    if state.get("error"):
        print(state["error"])
    require(not active or alive,"Stale supervisor status")


def historical(verify=True):
    d=OUT/"historical"
    h=sha(d/"identity.json")
    plan=read(d/"scope.json")
    records=[read(p) for p in d.glob("group-*.json")]
    jobs=[j for group in records for j in group["jobs"]]
    require(len(set(jobs))==len(jobs) and set(jobs)<=set(plan),"Historical group overlap")
    if verify:
        validate(read(d/"identity.json")["inputs"])
        for r in records:
            require(sha(d/r["log"])==r["sha256"],"Historical log mismatch")
        for j in jobs:
            r=read(d/(j+".json"))
            require(r["sha256"]==sha(d/(j+".npz")) and r["train_sha256"]==plan[j]["train_sha256"],
                    "Historical input mismatch")
    stats=[r["stats"] for r in records]
    peak=max([r["peak_mib"] for r in stats] or [0])
    low=min([r["min_free_gib"] for r in stats] or [100])
    require(peak<=4096 and low>=2,"Historical budget")
    return dict(step="historical",jobs=len(plan),done=len(jobs),
                elapsed_workers_s=round(sum(r["seconds"] for r in stats),2),peak_mib=peak,
                min_free_gib=low if stats else None,first=None,last=read(d/"state.json")["time"],identity=h)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--verify",action="store_true")
    show(ap.parse_args().verify)
