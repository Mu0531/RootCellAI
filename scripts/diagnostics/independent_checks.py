"""Independent numerical checks of the paired six-class estimates and five-class summaries."""
import csv
from pathlib import Path
from statistics import fmean
import numpy as np
from guard import ROOT,OUT,OLD,require,read,sha
from outputs import read_csv,verify,groups
from rootcellai.cohort import Cohort,LABELS,STUDIES

PAIR=ROOT/"artifacts/controls_hvg/analysis"
OOD=OUT/"ood_summary"
BASE=ROOT/"artifacts/evaluation"


def close(a,b,tol=1e-10):
    np.testing.assert_allclose(np.array(a,float),np.array(b,float),rtol=0,atol=tol)


def check_paired():
    verify(PAIR)
    c=Cohort()
    ref={}
    allmetrics=["macro_f1",*LABELS]
    for row in read_csv(PAIR/"outer_scores.csv"):
        s,p,m,seed=row["fold"],row["panel"],row["model"],row["seed"]
        name=f"{s}-{p}-{m}"
        path=(PAIR.parent/"fits"/f"{name}-{seed}.npz"
              if p.startswith("DH") or seed!="20261222" else OLD/(name+".npz"))
        require(sha(path)==read(path.with_suffix(".json"))["sha256"],path)
        with np.load(path,allow_pickle=False) as f:
            pred=f["logits"].argmax(1)
            truth=c.label[f["query"]]
            cm=np.zeros((6,6),dtype=np.int64)
            np.add.at(cm,(truth,pred),1)
            per_class=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
            vals=np.r_[per_class.mean(),per_class]
            close(vals,[row[k] for k in allmetrics])
            ref[int(s[-1]),p,m,int(seed)]=vals
    require(len(ref)==280,"Six-class matrix count")
    for row in read_csv(PAIR/"summary.csv"):
        m=row["model"]
        j=allmetrics.index(row["metric"])
        prefix="D" if row["family"]=="expression" else "DH"
        tab=np.array([[ref[i,p,m,20261222][j] for p in
             ["full","D",*(prefix+format(g,"02d") for g in range(10))]] for i in range(4)])
        values=tab.mean(0)
        rand=values[2:]
        rank=1+np.sum(rand>values[1])+.5*np.sum(rand==values[1])
        close([values[0],values[1],rand.mean(),rand.std(ddof=1),rand.min(),rand.max(),
               100*(values[1]-values[0]),100*(values[1]-rand.mean()),rank],
              [row[k] for k in ("full","D","random_mean","random_sd","random_min","random_max",
                     "delta_pp","D_minus_random_pp","rank")])
        require(int(row["both_positive"])==int(values[1]>max(values[0],rand.mean())),"Decision logic")
    r=read_csv(PAIR/"seed_summary.csv")
    for j,k in enumerate(allmetrics):
        a=np.array([[100*(ref[i,"D","mlp",seed][j]-ref[i,"full","mlp",seed][j])
                     for seed in (20261222,20261223,20261224)] for i in range(4)])
        s=next(x for x in r if x["field"]=="delta_pp" and x["metric"]==k)
        per_study=a.mean(1)
        close([per_study.mean(),per_study.std(ddof=1),a.mean(0).std(ddof=1)],
              [s["study_mean"],s["study_sd"],s["seed_sd"]])
        require(int(s["studies"])==len(per_study)==4,"Replication")
    return dict(scores=len(ref),ranked=42,study_first=7)


def check_ood():
    verify(OOD)
    verify(OUT/"context")
    audit=read_csv(OOD/"forward_checks.csv")
    require(len(audit)==96 and all(float(x["forward_max_abs"])==0 for x in audit),"Forward logits")
    require(len({(x["study"],x["held"],x["inner"]) for x in audit})==96,"Forward folds")
    primary=read(BASE/"primary.json")
    require(not primary["go"],"Changed primary decision")
    cells=read_csv(OOD/"scores.csv")
    for row in cells:
        close(float(row["matched_coverage"]),.9)
        for key in ("auroc","fpr95","fpr95_linear","matched_risk","deployed_risk",
                    "deployed_coverage","deployed_unknown_reject"):
            require(0<=float(row[key])<=1,"Invalid probability")
        require((row["matched_gap"]=="")==(row["held"]=="Endodermis"),"Coverage gap")
        require(float(row["fpr95_linear"])<=float(row["fpr95"])+1e-12,"Tie boundary")
    group=read_csv(OOD/"scores_means.csv")
    def avg(m,v):
        return next(r for r in group if r["model"]==m and r["score"]==v and r["axis"]=="study_mean")
    for m in ("mlp","lightgbm","logreg"):
        key="mlp_l2" if m=="mlp" else "pca_raw"
        root=avg(m,"msp_b")
        for b in ("5","8"):
            ref=primary["models"][m][b]
            a=avg(m,key+"_gate"+b)
            d=[100*(float(a[k])-float(root[k])) for k in
               ("matched_unknown_reject","matched_risk","matched_gap")]
            close(d+[100*float(a["deploy_deviation"])],[ref[x] for x in
                ("unknown_reduction_pp","risk_change_pp","endo_abs_gap_change_pp","deployment_error_pp")])
    cls=read_csv(OOD/"classification.csv")
    bins=read_csv(OOD/"reliability.csv")
    require(len(cls)==144 and len(bins)==2160,"Calibration tables")
    for k,rows in groups(bins,["model","study","held","state"]):
        v=next(r for r in cls if all(r[q]==t for q,t in k.items()))
        require(len(rows)==15 and sum(int(b["n"]) for b in rows)==int(v["n"]),"Binning")
        ece=sum(abs(int(b["correct"])-int(b["n"])*float(b["confidence"])) for b in rows if int(b["n"]))
        close(ece/int(v["n"]),v["ece15"])
    positives=read_csv(OOD/"positive.csv")
    leaf=read_csv(OOD/"leaf.csv")
    for r in positives+leaf:
        close(float(r["known_reject_matched"]),.1)
        close(100*(float(r["positive_reject_deployed"])-float(r["known_reject_deployed"])),
              r["rejection_gain_pp"])
    for keys,rows in groups(leaf,["study","held","control","score"]):
        pooled=next(r for r in rows if r["library"]=="all")
        libs=[r for r in rows if r["library"]!="all"]
        if not libs:
            continue
        require(len(libs)==4 and sum(int(r["n"]) for r in libs)==int(pooled["n"]),"Leaf libraries")
        for k in ("auroc","positive_reject_matched","positive_reject_deployed"):
            close(sum(int(r["n"])*float(r[k]) for r in libs)/int(pooled["n"]),pooled[k])
    return dict(headers=6,operating_rows=len(cells),reliability_bins=len(bins),synthetic=len(positives),
                leaf=len(leaf),forward=len(audit))


if __name__=="__main__":
    print(check_paired())
    if (OUT/"context/audit.json").is_file():
        print(check_ood())
