"""Post-unblinding exploratory analysis. A single interface to unmodified formal metrics and decision logic."""
from pathlib import Path
import sys, csv, json, os, time, io, hashlib, traceback
from fractions import Fraction as F
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
X = ROOT/"artifacts/exploratory_v1"
S = X/"summary"
LOG = X/"logs"
SRC = ROOT/"scripts/expansion_v1_formal"
PREV = ROOT/"return_to_main_pc"
PUB = PREV/"public_k9_summaries"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))
import evaluate as E
import report as R
import splits, policies
from common import require, sha, load, table, TISSUES, NEW, ORDER, SEED, now
import numpy as np
D = E.kernel("decision")
TAG = "post_unblinding_exploratory"
A,B,C,H = "mlp11:msp_b","lightgbm:msp_b","lightgbm:max_logit","mlp11:max_logit"
BASE = (A,B,C,"logreg:msp_b","logreg:max_logit")
NAMES = ("rejection_improvement_pp","risk_delta_pp","gap_delta_pp","locked_mad_pp",
         "forward_model_pp","forward_score_pp","reverse_score_pp","reverse_model_pp")
PAIRS = ((B,A),(C,B),(H,A),(C,H))
HAND = ("16.392158","-0.240249","2.016954","4.640287","11.517056","4.875102","1.327592","15.064566")
def put(path,data):
    p = Path(path).resolve()
    require(p.is_relative_to(X) and p!=X, "write scope")
    p.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(data,(bytes,str)):
        data=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    tmp=p.with_name(p.name+f".{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("xb") as f:
        f.write(data.encode("utf-8") if isinstance(data,str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
def summary(file,rows,cols=None):
    rows=list(rows)
    if rows:
        raw=R.csv_bytes([dict(analysis=TAG,**r) for r in rows])
    else:
        require(cols, "missing schema")
        raw=("analysis,"+",".join(cols)+"\n").encode("utf-8-sig")
    put(S/file,raw)
def frozen_files():
    paths=[Path(__file__),SRC/"common.py",SRC/"evaluate.py",SRC/"report.py",SRC/"splits.py",
           SRC/"policies.py",SRC/"storage_contract.py",SRC/"retention.py",SRC/"cache.py",SRC/"raw_counts.py",
           E.PUB/"decision.py",E.PUB/"score_lock.py",E.PUB/"support_k9.csv",E.IDENT,E.POL_SEAL,
           E.OUT/"unblind.lock.json",PREV/"amendment1_check.json"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
def checked():
    r=load(X/"control.json")
    require(r["pass"] and r["files"]==frozen_files(),"Positive control invalid or evaluator drift")
    return r
def keys():
    v=[k for k in splits.plan()[216:] if k[3] is None or ORDER[k[1]] in NEW]
    require(len(v)==37 and sum(k[3] is not None for k in v)==28,"split drift")
    return v
def control():
    E.prereg()
    with (LOG/"control_progress.log").open("a",encoding="utf8") as f:
        r=E.evaluate(E.sha(E.IDENT),lambda key:print(now(),key,file=f,flush=True))
    rendered,_=R.render(r)
    names=("decision.json","primary_exact.csv","rotations.csv","study_equal.csv","closed.csv","by_study.csv")
    hashes={}
    for name in names:
        data=rendered[name]
        for folder in (PUB,E.OUT/"results",E.OUT/"public_k9_summaries"):
            require(data==(folder/name).read_bytes(),f"{folder}/{name} differs")
        hashes[name]=sha(PUB/name)
    dec=r["decision"]
    amend=load(PREV/"amendment1_check.json")
    require(dec==amend["v1_0"]==load(PUB/"decision.json") and dec["positive"]==5 and
            dec["confirmed"] is False and amend["amended_confirmed"] is False,"decision drift")
    require(all(hashes[k]==h for k,h in amend["input_sha256"].items()),"amendment inputs")
    lookup={(v["study"],v["held"],v["method"]):v["unknown_reject"] for v in r["rotations"]
            if v["mode"]=="matched" and v["cohort"]=="new"}
    eq={v["method"]:F(v["unknown_reject"]) for v in table(PUB/"study_equal.csv")
        if v["mode"]=="matched" and v["cohort"]=="new"}
    splits_pp=[]
    src=[dec[n] for n in NAMES[:4]]
    for m1,m0 in PAIRS:
        per={s:100*E.mean(lookup[s,t,m1]-lookup[s,t,m0] for t in ts)
             for s,ts in D.rotations(NEW).items()}
        diff=E.mean(per.values())
        source=100*(eq[m1]-eq[m0])
        require(abs(source-diff)<=F(1,10**12),"split mismatch")
        if (m1,m0)==(C,B):
            require(diff==F(amend["exact_difference_pp_fraction"]) and
                    abs(float(diff)-amend["difference_pp"])<=1e-12 and
                    all(abs(float(v)-amend["per_study_pp"][s])<=1e-12 for s,v in per.items()),
                    "amendment discrepancy")
        src.append(float(source))
        splits_pp.append(diff)
    require(sum(splits_pp[:2])==sum(splits_pp[2:]) and
            abs(float(sum(splits_pp[:2]))-dec[NAMES[0]])<=1e-12,"telescoping")
    vals=[dec[k] for k in NAMES[:4]]+list(map(float,splits_pp))
    out=[]
    for name,x,y,h in zip(NAMES,vals,src,HAND):
        require(f"{x:.6f}"==h and abs(x-y)<=1e-12, f"control {name}: {x} {y} {h}")
        out.append(dict(endpoint=name,recomputed_pp=x,source_pp=y,abs_error_pp=abs(x-y),hand_pp=h))
    summary("positive_control.csv",out)
    doc={"analysis":TAG,"pass":True,"at":now(),"files":frozen_files(),"identical_bytes":hashes,
         "decision":dec,"points_pp":dict(zip(NAMES,vals)),"auroc_rows":len(r["rotations"]),
         "study_equal_rows":len(table(PUB/"study_equal.csv")),"closed_both_F1_rows":len(r["closed"]),
         "amendment_exact":True,"tolerance_pp":1e-12}
    put(X/"control.json",doc)
    return doc

def read_predictions(path,key,study,truth):
    """The tool only emits ordinal, assigned class, score, native flag, optional secondary and multi."""
    _,i,_,t=key
    rows=table(path)
    fields={"cell_ordinal","assigned","score","native_reject","secondary","multi"}
    require(rows and set(rows[0])==fields,"prediction columns")
    ids=np.array([int(r["cell_ordinal"]) for r in rows],dtype=np.int64)
    order=np.argsort(ids)
    q=np.flatnonzero(study==i)
    require(np.array_equal(ids[order],q),"missing, duplicate or foreign cells")
    y=truth[q]
    pred=np.array([TISSUES.index(r["assigned"]) for r in rows],dtype=np.int8)[order]
    require(t is None or not np.any(pred==t),"impossible assignment")
    def nums(field):
        return np.array([float(r[field]) if r[field] not in ("","NA") else np.nan for r in rows])[order]
    score=nums("score")
    reject=nums("native_reject")
    multi=nums("multi")
    require(np.isfinite(score).all() and np.isin(reject,[0,1]).all(),"non-finite primary/flag")
    require(np.isnan(multi).all() or np.isin(multi,[0,1]).all(),"multi flag")
    return y,pred,score,reject==0,nums("secondary"),None if np.isnan(multi).all() else F(int(multi.sum()),len(y))

def evaluate_prediction(path,key,method,study,truth):
    y,pred,score,accept,second,multi=read_predictions(path,key,study,truth)
    _,i,_,t=key
    invalid=int((~np.isfinite(second)).sum()) if method=="SingleR" else None
    qc=dict(study=ORDER[i],held=TISSUES[t] if t is not None else "closed",method=method,
            n=len(y),nonfinite_secondary=invalid,multilabel_rate=multi)
    if t is None:
        return [],[dict(study=ORDER[i],method=method,**E.closed_metrics(y,pred))],qc
    opens=[]
    for name,z in [(method,score)]+([("SingleR:delta.next",second)] if invalid==0 else []):
        counts,modes=E.operating(z,accept,y,pred,t)
        for label,mode in (("matched","matched"),("native","deployed")):
            if method.startswith("lightgbm_cap") and label=="native":
                continue
            opens.append(dict(study=ORDER[i],held=TISSUES[t],method=name,mode=label,**counts,**modes[mode]))
    return opens,[],qc

def aggregate(opens,closed):
    """No partial mean masquerading as a full panel. Use decision.py tissue order for primary gap."""
    by=E.grouped(opens,("study","method","mode"))
    op=[]
    for r in E.grouped(by,("method","mode")):
        subset=[v for v in opens if v["method"]==r["method"] and v["mode"]==r["mode"]]
        require(len({(v["study"],v["held"]) for v in subset})==len(subset),"duplicate rotations")
        applicable=[v for v in subset if v["gap"] is not None]
        gap=E.mean(E.mean(v["gap"] for v in applicable if v["held"]==t) for t in TISSUES if t!=D.ENDO)
        op.append(dict(method=r["method"],mode=r["mode"],studies=r["units"],rotations=len(subset),
            complete=len(subset)==28,applicable_gap=len(applicable),coverage=r["coverage"],
            unknown_reject=r["unknown_reject"],risk=r["risk"],auroc=r["auroc"],endo=r["endo"],
            gap_tissue_equal=gap,gap_study_equal=r["gap"],abs_miss=r["abs_miss"]))
    cl=[]
    for m in sorted({r["method"] for r in closed}):
        for cohort,studies in (("S_new",NEW),("K9",ORDER)):
            rows=[v for v in closed if v["method"]==m and v["study"] in studies]
            require(len(rows)==len({v["study"] for v in rows}),"duplicate closed")
            cl.append(dict(method=m,cohort=cohort,studies=len(rows),complete=len(rows)==len(studies),
                      **{k:E.mean(v[k] for v in rows) for k in ("macro_F1","macro_F1_present")}))
    return op,by,cl

if __name__=="__main__":
    try:
        doc=control()
        print("PASS",doc["at"],doc["points_pp"],flush=True)
    except Exception:
        put(LOG/"control_failure.log",traceback.format_exc())
        raise
