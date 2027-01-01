"""Resume the nine-study analysis while enforcing the prespecified evaluation order."""
from common import *
import traceback
import statistics
import gc

CHECKPOINTS=OUT/"checkpoints"
UNBLIND=OUT/"unblind.lock.json"
DONE=OUT/"verification.json"
STOP=OUT/"STOP"

def sources():
    return hashes([*HERE.glob("*.cu"),OUT/"native/sparse64.cubin",*HERE.glob("*.cpp"),*HERE.glob("*.py"),*HERE.glob("*.ps1"),PORT,
                   PUB/"decision.py",PUB/"score_lock.py",PUB/"SHA256SUMS",OUT/"native/csr_rows.dll",*NATIVE.rglob("*.py"),NATIVE/"lightgbm/lib/lib_lightgbm.dll"])

def check_binding():
    ident=load(IDENT)
    require(ident["sources"]==sources() and ident["inputs"]==inputs() and ident["protocol"]==PROTO
            and ident["storage"]==SPEC and ident["enabled"]==True,"Formal identity drift")
    return sha(IDENT)

def inputs():
    return hashes([BASELINE/"identity.json",BASELINE/"timing_host.json",BASELINE/"bitwise_receipt_host.json",GATE,ENV,TIMING,CACHE_R,REUSE,NATIVE_R,RUNTIME_RECORD,OUT/"runtime_checks.json",PREVIOUS/"identity.json",PREVIOUS/"environment_host.json",PREVIOUS/"scripts/cache.py",MIG,MAN,OVERLAP,PUB/"storage_contract_v1.json",PUB/"retention.json",
            PUB/"population.json",ROOT/"configs/agi_features.csv",PUB/"PROTOCOL_v2_EXPANSION_v1.0_PREREG_EN.md"])

def ready():
    from gate import validate_gate
    from preflight import validate_host
    from storage_contract import validate_contract
    from splits import plan
    validate_anchor()
    locks=validate_host()
    validate_contract()
    proof=validate_gate()
    require(sha(HERE/"gate.py")==proof["attestation_sha256"],"Gate attestation source")
    for w in proof["workers"]:
        check(w["trace"])
    require(load(REUSE)["current_environment"]==sha(ENV) and load(REUSE)["original_receipt"]==sha(CACHE_R)
            and load(REUSE)["files"]==load(CACHE_R)["files"] and load(REUSE)["creator_identity"]==sha(PREVIOUS/"identity.json"),
            "Cache reuse drift")
    if IDENT.exists():
        require(load(IDENT)["plan_sha256"]==digest(plan()),"Plan mismatch")
        return check_binding(),locks
    require(sys.argv[1:]==["--seal"] and not STATE.exists(),"Explicit one-time seal required")
    from cache import verify_cache
    from evaluate import masks
    verify_cache()
    masks()
    require(not STOP.exists() and not UNBLIND.exists(),"Stopped or unblinded")
    require(not any((OUT/"folds").iterdir()) and not any(CHECKPOINTS.iterdir())
            and not (OUT/"policies.lock.json").exists() and not (OUT/"policies").exists(), "Clean restart required")
    tests=load(OUT/"runtime_checks.json")
    require(tests["passed"] and tests["gate"]==sha(GATE) and tests["sources"]==sources(),"Runtime verification differs from the source inventory")
    sealed(IDENT,dict(schema="rootcellai-expansion-compact-v1.0",enabled=True,created=now(),device="cuda:0",
        seed=SEED,threads=locks,protocol=PROTO,storage=SPEC,sources=sources(),inputs=inputs(),
        gate_sha256=sha(GATE),environment_sha256=sha(ENV),cache_sha256=sha(CACHE_R),manifest_sha256=MAN_SHA,
        ordered_cells_sha256=ROW_SHA,plan_sha256=digest(plan()),splits=277,heads=831,policies=156,
        stop=rel(STOP),gate_fold_seconds=proof["mean_fold_seconds"],formal_estimate_seconds=proof["formal_equivalent_seconds"],
        engineering_amendment_sha256=sha(RUNTIME_RECORD),version="concurrent-cpu-gpu-v2",rss_ceiling=5*GIB,independent_branches="one CPU tree concurrent with one sequential GPU stream",
        replay_scope="gate only; formal full field NPZ reload",ram_floor=3*GIB,disk_floor=10*GIB,
        previous_formal_inner_commits_discarded=1,interrupted_initial_folds=1,prior_S_new_outer_evaluations=0,
        phases=["216 inner","156 policy locks","52 outer","9 closed","full verification","unblind","summaries"],
        descriptive=dict(energy="negative raw logsumexp",entropy="natural log, raw logits, T=1",
            low_depth="training detected AGI q10 and q25 inclusive",copilot="signed six-class masks",
            joint_gate_ties="higher probability cutoff on equal error",f1="six labels, zero division 0; present-label alternative")))
    return check_binding(),locks

class Status:
    def __init__(self):
        self.gate=load(GATE)["formal_equivalent_seconds"]
        self.times=[]
        previous=load(STATE) if STATE.exists() else {}
        self.r=dict(pid=os.getpid(),process_started=PROC.create_time(),started=now(),done=0,total=277,
            heads=0,policies=0,status="starting",fold=1,stage="startup",error=None,previous_error=previous.get("error"),
            gate_mean_seconds=load(GATE)["mean_fold_seconds"],formal_estimate_seconds=self.gate,identity=sha(IDENT),unblinded=UNBLIND.exists())
        self.change()

    def change(self,**kw):
        self.r.update(kw)
        done=len(self.times)
        avg=statistics.mean(self.times) if done else self.gate
        eta=(dt.datetime.now().astimezone()+dt.timedelta(seconds=(277-done)*avg)).isoformat(timespec="seconds")
        self.r.update(done=done,heads=done*3,mean_seconds=round(avg,3),updated=now(),
                      eta=eta if done<277 else None,percent=round(100*done/277,4))
        dump(STATE,self.r,replace=True)

    def pause(self):
        if STOP.exists():
            self.change(status="paused",stage="STOP")
            raise Paused()

    def policies(self):
        from policies import POL
        self.change(policies=len(list(POL.glob("*.json"))))
        self.pause()

class Paused(Exception):
    pass

def verify_all(keys,binding,state):
    from fit import audit
    from policies import FOLDS,validate_policies
    from splits import job
    require(len(keys)==len(state.times)==277 and binding==check_binding(),"Incomplete formal plan")
    state.change(stage="verify_831",status="verifying",fold=None)
    commits={}
    for key in keys:
        state.pause()
        folder=FOLDS/job(key)
        checkpoint=load(CHECKPOINTS/(job(key)+".json"))
        sig=sha(folder/"commit.json")
        require(checkpoint["commit"]==sig and checkpoint["identity"]==binding,"Checkpoint drift")
        s,packs,meta=audit(folder,key,binding,deep=True)
        require(len(packs)==3 and all(meta[m]["arrays"]["logits"]==meta[m]["reloaded"]["logits"]
            and all(meta[m]["arrays"][d]==v for d,v in meta[m]["reloaded"].items()) for m in meta),
            "Logits and distances")
        commits[job(key)]=sig
    require(len(commits)==277 and len(list(CHECKPOINTS.glob("*.json")))==277,"Incomplete index")
    state.change(stage="verify_156")
    policy_sha=validate_policies(binding)
    proof=dict(identity=binding,commits=commits,heads=len(commits)*3,policies=156,policy_lock=policy_sha,
               environment=sha(ENV),gate=sha(GATE),roster=ROW_SHA,protocol=PROTO)
    require(proof["heads"]==831 and check_binding()==binding,"Unblinding guard")
    state.pause()
    if not UNBLIND.exists():
        sealed(UNBLIND,proof)
    require(load(UNBLIND)==proof,"Unblinding proof changed")
    return proof

def execute(state,mon):
    from policies import POL,POL_SEAL,FOLDS,lock_all,validate_policies
    from fit import Runner,audit
    from splits import plan,job
    binding,locks=ready()
    require(binding==state.r["identity"],"Identity")
    keys=plan()
    state.change(status="running",policies=len(list(POL.glob("*.json"))))
    policy_hash=None
    for idx,key in enumerate(keys):
        state.pause()
        if idx==216:
            state.change(status="calibrating",stage="inner_policy_lock",fold=None,split=None)
            require(len(state.times)==216 and binding==check_binding(),"Inner completion")
            policy_hash=lock_all(binding,state.policies)
            state.change(status="running",policies=156)
        if idx>=216:
            require(policy_hash==sha(POL_SEAL),"Outer access before policy lock")
        name=job(key)
        dest=FOLDS/name
        cp=CHECKPOINTS/(name+".json")
        mon.durations.clear()
        state.change(fold=idx+1,stage="resume_check" if dest.exists() else "start_fold",split=name,fold_started=now())
        require(check_binding()==binding,"Source binding")
        if dest.exists():
            s,_,_=audit(dest,key,binding)
        else:
            require(not cp.exists() and not UNBLIND.exists(),"Missing committed split")
            if idx<216:
                require(not POL_SEAL.exists(),"Missing inner split after policy lock")
            s=Runner(locks,mon,lambda step:state.change(stage=step)).run(key,dest,binding=binding)
            require(binding==check_binding(),"Split binding drift")
        receipt=dict(identity=binding,commit=sha(dest/"commit.json"),split=name,elapsed_s=s["elapsed_s"])
        if not cp.exists():
            sealed(cp,receipt)
        require(load(cp)==receipt,"Checkpoint changed")
        state.times.append(s["elapsed_s"])
        gc.collect()
        state.change(stage="committed",last_seconds=s["elapsed_s"],resources=dict(mon.data))
    proof=verify_all(keys,binding,state)
    from evaluate import evaluate
    from report import publish
    state.change(status="unblinding",unblinded=True,stage="aggregate")
    result=evaluate(binding,lambda k:state.change(stage="aggregate",split=k))
    require(binding==check_binding() and validate_policies(binding)==proof["policy_lock"],"Final integrity")
    history={rel(p):sha(p) for p in sorted(CHECKPOINTS.glob("*.json"))}
    require(len(history)==277,"Missing completion record")
    ledger={**load(IDENT)["inputs"],**load(IDENT)["sources"],**history,
            **load(POL_SEAL)["files"],**load(CACHE_R)["files"],**load(GATE)["evidence"],
            **load(NATIVE_R)["files"],**hashes([IDENT,UNBLIND,POL_SEAL])}
    for name,signature in proof["commits"].items():
        folder=FOLDS/name
        ledger[rel(folder/"commit.json")]=signature
        for path,sig in load(folder/"commit.json")["files"].items():
            ledger[rel(folder/path)]=sig
    check(ledger)
    publish(result,dict(unblind_sha256=sha(UNBLIND),commits_sha256=digest(proof["commits"]),
            checkpoint_index_sha256=digest(history),gate_arrays=53,all_reloads_bitwise_equal=True,formal_replay_count=0,gate_full_replay_count=2,
            engineering_note_sha256=sha(RUNTIME_RECORD),peak_rss_bytes=mon.data["os_peak_wset_bytes"],min_free_ram=mon.data["min_available_bytes"],
            policy_signatures=156,inner_directions=416,ordered_rows=261139,cache_sha256=sha(CACHE_R),
            verified_input_and_output_sha256=ledger))
    sealed(OUT/"local_evidence.json",dict(commits=proof["commits"],checkpoints=history,
            verification=sha(DONE),resources=dict(mon.data),identity=binding))
    state.change(status="complete",stage="verified",split=None,completed=now())

def main():
    execution()
    with exclusive():
        if sys.argv[1:]==["--seal"]:
            ready()
            return
        require(sys.argv[1:]==["--run"] and IDENT.exists(),"Use --seal or --run")
        if DONE.exists() and (OUT/"local_evidence.json").exists():
            require(sha(DONE)==load(OUT/"local_evidence.json")["verification"],"Completion drift")
            return
        state=Status()
        mon=Monitor(LOG)
        try:
            state.pause()
            from splits import job,plan
            state.change(stage="verify_locks",split=job(plan()[0]))
            execute(state,mon)
        except Paused:
            return
        except BaseException as exc:
            state.change(status="failed",error=type(exc).__name__+" "+str(exc))
            traceback.print_exc()
            raise
        finally:
            info=mon.close()
            dump(LOG/f"resources_{os.getpid()}.json",info,replace=True)

if __name__=="__main__":
    main()
