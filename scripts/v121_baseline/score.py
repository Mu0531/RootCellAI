"""Root evaluation, both operating points and the unchanged primary decision."""
from origin import (ROOT,OUT,OLD,require,read,rows,sha,now,validate)
from run import verified
import nested
import os

D=OUT/"score"


def tasks():
    return ["root"]


def sources():
    guard("root")
    import evaluation as e
    require(verified("nested")==read(nested.D/"complete.json")["receipt_hashes"], "Nested receipts")
    return e.shared_sources()


def guard(job):
    require(job=="root" and read(nested.D/"complete.json")["jobs"]==96,"Missing folds")
    nested.six.gate()


def primary_summary(grids):
    import evaluation as e
    import numpy as np
    from statistics import fmean
    # Only call the original pure summary. Never use its archived output writer.
    env={k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}
    from evaluate_ood import summarize
    os.environ.update(env)
    primary={"models":{},"primary":"mlp11","sensitivity":"mlp16","extend_analysis":False}
    checks=[]
    old=read(ROOT/"artifacts/evaluation/primary.json")
    for m in e.MODELS:
        by_budget={}
        for b in (5,8):
            result=summarize(grids[m],b)
            if m in e.OLD_NAMES:
                original=old["models"][e.OLD_NAMES[m]][str(b)]
                for k,actual in result.items():
                    np.testing.assert_allclose(actual,original[k],rtol=0,atol=1e-9)
            truth=dict(c1=result["unknown_reduction_pp"]>=10 and result["improving_studies"]>=3,
                       c2=result["risk_change_pp"]<=1,c3=result["endo_abs_gap_change_pp"]<=2,
                       c4=result["deployment_error_pp"]<=5)
            require(all(truth.values())==result["meets_all"],"Decision logic")
            by_budget[b]=dict(**result,**truth)
            checks.append(dict(model=m,budget=b,**{k:v for k,v in result.items() if not isinstance(v,list)},
                         **truth,**dict(zip(e.STUDIES,result["per_study_pp"])),
                         separate_four_mean_pp=fmean(result["separate_four_pp"]),
                         neighboring_pair_mean_pp=fmean(result["neighboring_pair_pp"])))
        primary["models"][m]=by_budget
    primary["go"]=any(r["meets_all"] for r in primary["models"]["mlp11"].values())
    primary["threshold_touched"]=any(r["unknown_reduction_pp"]>=10 for r in primary["models"]["mlp11"].values())
    return primary,checks


def execute(job):
    import evaluation as e
    import numpy as np
    from scipy.stats import spearmanr
    c=e.Cohort()
    tables={k:[] for k in ("scores","classification","class_f1","confusions","reliability",
        "conformal_sets","p_budget_locks","routes","depth_correlations","distance_grid","distance_contrasts")}
    policies={}
    grids={}
    old={(r["model"],r["study"],r["held"],r["score"]):r
         for r in rows(OLD/"ood_summary/scores.csv")}
    checked=0
    for m in e.MODELS:
        grid=[]
        for o,s in enumerate(e.STUDIES):
            study=[]
            for t,tissue in enumerate(e.LABELS):
                head=dict(model=m,study=s,held=tissue)
                locked,classes,q,labels,pred,x=e.build(c,o,t,m)
                known=labels!=t
                good=pred==labels
                focus=labels==e.ENDO
                z=x["logits"]
                policies[f"{m}-s{o}-t{t}"]=locked.policies()
                e.known_metrics(head,z[known],np.searchsorted(classes,labels[known]),classes,locked.temp,tables)
                choices,sets=locked.apply(x)
                e.set_metrics(head,classes,labels,sets,tables["conformal_sets"])
                for key,lim in locked.limits.items():
                    tables["p_budget_locks"].append(dict(**head,score=key,limit=lim,**locked.coverage[key]))
                first=e.views(m)[0]
                original_points={b:e.evaluate(z,x[first],labels,classes,policy,e.ENDO)
                                 for b,policy in locked.locks[first].items()}
                study.append(original_points)
                if m in e.MLPS:
                    for group,mask in [("known",known),("unknown",~known)]:
                        for view in e.VIEWS:
                            a=x[view][mask]
                            tables["depth_correlations"].append(dict(**head,group=group,view=view,n=len(a),
                                 rho_detected=spearmanr(a,x["detected"][mask]).statistic,
                                 rho_fraction=spearmanr(a,x["fraction"][mask]).statistic))
                for name,d in choices.items():
                    r=e.point(d.score,d.keep,known,good,focus)
                    e.close(e.roc_auc_score(known,-d.score),r["auroc"],"Independent AUROC")
                    if name in e.primary_keys(m):
                        e.check_reference(r,original_points[e.primary_keys(m)[name]])
                        tables["routes"].extend(e.routing(head,name,d,labels,pred,known,classes))
                    if m in e.OLD_NAMES:
                        target={v:k for k,v in e.SET_BUDGET.items()}.get(name,name)
                        reference=old[e.OLD_NAMES[m],s,tissue,target]
                        for k,v in r.items():
                            if target!=name and k.startswith("deploy"):
                                continue
                            e.close(v,reference[k],f"Original point drift: {m} {s} {t} {name} {k}")
                        checked+=1
                    tables["scores"].append(dict(**head,score=name,n_known=int(known.sum()),
                                                    n_unknown=int((~known).sum()),**r))
            grid.append(study)
            print(now(),"validated",m,s,len(tables["scores"]),flush=True)
        grids[m]=grid
        if m in e.MLPS:
            selected=[{**r,"model":"mlp"} for r in tables["scores"] if r["model"]==m]
            distances,contrasts=e.distances(selected)
            tables["distance_grid"].extend(dict(model=m,**r) for r in distances)
            tables["distance_contrasts"].extend(dict(model=m,**r) for r in contrasts)
    require(checked==1176 and len(tables["scores"])==1728 and len(policies)==96,"Root grid coverage")
    primary,checks=primary_summary(grids)
    tables["criteria"]=checks
    tables["pairs"]=e.contrast(tables["scores"])
    tables["class_summary"]=e.class_summary(tables["class_f1"])
    tables["subgroups"]=e.subgroup_scores(tables["scores"])
    for k,index,fields in [
            ("scores",["model","score"],e.POINT_KEYS),
            ("classification",["model","state"],e.CLASS_KEYS),
            ("pairs",["reference","model","score"],[key+"_pp" for key in e.POINT_KEYS]),
            ("distance_grid",["model","view","budget"],list(tables["distance_grid"][0])[5:]),
            ("distance_contrasts",["model","budget","metric"],list(tables["distance_contrasts"][0])[5:]),
            ("depth_correlations",["model","group","view"],["rho_detected","rho_fraction"])]:
        tables[k+"_means"]=e.summarize(tables[k],index,fields)
    tables["set_means"]=e.summarize([r for r in tables["conformal_sets"] if r["group"] in
                         ("known","unknown")],["model","score","group"],e.SET_KEYS)
    tables["summary"]=[r for r in tables["scores_means"] if r["axis"]=="study_mean"]
    require(len(tables["summary"])==72 and len(tables["distance_grid"])==576 and
            len(tables["criteria"])==8 and len(tables["reliability"])==2880,"Table size")
    return e.publish(D,tables,dict(primary=primary,policies=policies,operating_points=grids))


def completed(job):
    validate(read(D/"audit.json")["sha256"])
    require(not read(D/"primary.json")["extend_analysis"],"Fixed analysis scope")


def finish():
    print("Primary and sensitivity",read(D/"primary.json")["models"]["mlp11"],flush=True)
