"""Report matched control ranks and within-study seed contrasts without refitting."""
from pathlib import Path
from statistics import fmean
import sys

from guard import ROOT, OLD, PRE, require, read, sha, now, verify_all, exclusive
from outputs import publish, stats, verify, read_csv, groups, HERE
from hvg_matching import DIR, PLAN, SEEDS, FITS, ID, STATE, A1, MAN, check_identity, validate, cc, np
from run_hvg import audit, paths, TASKS
from preflight import scores, METRICS, STUDIES, EVAL

DEST = DIR/"analysis"
FAMILIES = {"expression":"D", "expression_hvg":"DH"}


def compare(value,base,vs):
    require(len(vs)==10, "Ten draws required")
    high = sum(v>value for v in vs)
    ties = sum(v==value for v in vs)
    avg = fmean(vs)
    return dict(full=base,D=value,delta_pp=100*(value-base),random_mean=avg,
                random_sd=stats(vs)["sd"],random_min=min(vs),random_max=max(vs),
                random_delta_pp=100*(avg-base),D_minus_random_pp=100*(value-avg),
                rank=1+high+ties/2,higher=high,equal=ties,lower=10-high-ties,
                position="above" if value>max(vs) else "below" if value<min(vs) else "inside",
                above_full=int(value>base),above_random_mean=int(value>avg),
                both_positive=int(value>base and value>avg))


def collect():
    verify_all()
    validate()
    require(read(STATE)["status"]=="complete" and audit(check_identity(),True)==136,"Incomplete queue")
    c=cc.Cohort()
    data, impact, provenance, sigs = {}, [], [], {}
    prior={(r["study"],r["panel"],r["model"]):r for r in read_csv(EVAL/"outer_scores.csv")}
    meta=read(EVAL/"audit.json")
    require(sha(EVAL/"outer_scores.csv")==meta["outputs"]["outer_scores.csv"],"Old score table")
    refs={}
    for i,s in enumerate(cc.OUTER):
        with np.load(OLD/f"{s}-full-mlp.npz",allow_pickle=False) as z:
            refs[s]=z["genes"]
        for p in ("full","D",*(f"D{j:02}" for j in range(10))):
            for m in cc.MODELS:
                with np.load(OLD/f"{s}-{p}-{m}.npz",allow_pickle=False) as f:
                    old=scores(c.label[f["query"]],f["logits"])
                    require(all(abs(v-float(prior[STUDIES[i],p,m][k]))<1e-14 for k,v in old.items()),
                            "Historic comparison drift")
                    data[s,p,m,SEEDS[0]]=old
                    if m=="mlp":
                        direct=len(np.intersect1d(refs[s],f["excluded"]))
                        replaced=len(np.setdiff1d(refs[s],f["genes"]))
                        impact.append(dict(study=STUDIES[i],fold=s,panel=p,kind=(
                            p if p in ("full","D") else "expression"),direct=direct,
                            replaced=replaced,indirect=replaced-direct))
    for task in TASKS:
        s,p,m,seed=task
        path,j=paths(task)
        r=read(j)
        source_sha=sha(path)
        require(source_sha==r["sha256"] and r["started"]>=read(MAN)["created"],"Manifest ordering")
        provenance.append(dict(fit=path.stem,receipt_sha256=sha(j),sha256=source_sha,
                    input_sha256=r["input_sha256"],threads=r["threads"],seed=seed,
                    started=r["started"],finished=r["finished"],fit_s=r["fit_s"]))
        with np.load(path,allow_pickle=False) as f:
            data[s,p,m,seed]=scores(c.label[f["query"]],f["logits"])
            signature=tuple(f[k].tobytes() for k in ("genes","mean","scale"))
            require(sigs.setdefault((s,p),signature)==signature,"Fold-local preprocessing")
            direct=len(np.intersect1d(refs[s],f["excluded"]))
            replaced=len(np.setdiff1d(refs[s],f["genes"]))
            if seed==SEEDS[0]:
                require(direct==(554,496,490,540)[cc.OUTER.index(s)] and replaced>=direct,"Hit count")
                if m=="mlp":
                    impact.append(dict(study=STUDIES[cc.OUTER.index(s)],fold=s,panel=p,
                               kind="expression_hvg",direct=direct,replaced=replaced,
                               indirect=replaced-direct))
            else:
                with np.load(OLD/f"{s}-{p}-mlp.npz",allow_pickle=False) as old:
                    require(all(np.array_equal(old[k],f[k]) for k in
                            ("train","query","genes","mean","scale","excluded")), "Unpaired seed")
    require(len(data)==280 and len(impact)==88 and len(sigs)==48,"Table coverage")
    require(all(a["finished"]<=b["started"] for a,b in zip(provenance,provenance[1:])),
            "Overlapping or unordered fits")
    return data,impact,provenance


def matched(data):
    primary,draws,study,cooccur = [],[],[],[]
    def val(s,p,m,k):
        return data[s,p,m,SEEDS[0]][k]
    for model in cc.MODELS:
        for family,prefix in FAMILIES.items():
            panels=[f"{prefix}{j:02d}" for j in range(10)]
            for k in METRICS:
                row=dict(model=model,family=family,metric=k)
                means={p:fmean(val(s,p,model,k) for s in cc.OUTER) for p in ["full","D",*panels]}
                for i,s in enumerate(cc.OUTER):
                    study.append(dict(**row,study=STUDIES[i],fold=s,**compare(
                        val(s,"D",model,k),val(s,"full",model,k),[val(s,p,model,k) for p in panels])))
                references=study[-4:]
                score=compare(means["D"],means["full"],[means[p] for p in panels])
                primary.append(dict(**row,**score,studies_above_full=sum(x["above_full"] for x in references),
                     studies_above_mean=sum(x["above_random_mean"] for x in references),
                     studies_both=sum(x["both_positive"] for x in references),
                     D_study_min=min(x["D"] for x in references),D_study_max=max(x["D"] for x in references),
                     delta_min_pp=min(x["delta_pp"] for x in references),
                     delta_max_pp=max(x["delta_pp"] for x in references)))
                for p in panels:
                    draws.append(dict(**row,panel=p,score=means[p],delta_pp=100*(means[p]-means["full"]),
                                      **{s:val(s,p,model,k) for s in cc.OUTER}))
            for p in ("D",*panels):
                e,l=[100*fmean(val(s,p,model,k)-val(s,"full",model,k) for s in cc.OUTER)
                     for k in ("Endodermis","LRC")]
                cooccur.append(dict(model=model,family=family,panel=p,endo_pp=e,lrc_pp=l,
                                    endo_up_lrc_down=int(e>0 and l<0)))
    require((len(primary),len(study),len(draws))==(42,168,420),"Incomplete contrasts")
    return dict(summary=primary,by_study=study,draws=draws,exploratory_directions=cooccur)


def seed_tables(data):
    cells,within,seed_means,sensitivity = [],[],[],[]
    for k in METRICS:
        for i,s in enumerate(cc.OUTER):
            for seed in SEEDS:
                base,deleted=[data[s,p,"mlp",seed][k] for p in ("full","D")]
                cells.append(dict(metric=k,study=STUDIES[i],fold=s,seed=seed,
                                  full=base,D=deleted,delta_pp=100*(deleted-base)))
            r=dict(metric=k,study=STUDIES[i],fold=s,n_seeds=3)
            for field in ("full","D","delta_pp"):
                r.update({field+"_"+op:v for op,v in stats(x[field] for x in cells[-3:]).items()})
            r["positive_seeds"]=sum(x["delta_pp"]>0 for x in cells[-3:])
            within.append(r)
        units=within[-4:]
        for seed in SEEDS:
            sub=[x for x in cells if x["metric"]==k and x["seed"]==seed]
            seed_means.append(dict(metric=k,seed=seed,
                     **{v:fmean(x[v] for x in sub) for v in ("full","D","delta_pp")},
                     positive_studies=sum(x["delta_pp"]>0 for x in sub)))
        for field in ("full","D","delta_pp"):
            primary=stats(x[field+"_mean"] for x in units)
            noise=stats(x[field] for x in seed_means[-3:])
            require(abs(primary["mean"]-noise["mean"])<1e-12,"Order of averaging")
            sensitivity.append(dict(metric=k,field=field,studies=4,
                **{"study_"+q:v for q,v in primary.items()},
                **{"seed_"+q:v for q,v in noise.items()},
                study_positive=sum(x[field+"_mean"]>0 for x in units) if field=="delta_pp" else None,
                mean_within_study_seed_sd=fmean(x[field+"_sd"] for x in units)))
    return dict(seed_pairs=cells,seed_within_study=within,seed_by_seed=seed_means,seed_summary=sensitivity)


def main():
    data,impact,receipts=collect()
    raw=[dict(study=STUDIES[cc.OUTER.index(s)],fold=s,panel=p,model=m,seed=seed,**v)
         for (s,p,m,seed),v in data.items()]
    hvg_summary=[]
    for keys,items in groups(impact,["kind"]):
        hvg_summary.append(dict(**keys,n=len(items),**{k+"_"+name:v for k in
            ("direct","replaced","indirect") for name,v in stats(z[k] for z in items).items()}))
    tables=dict(outer_scores=raw,hvg_impact=impact,hvg_summary=hvg_summary,receipts=receipts,
                **matched(data),**seed_tables(data))
    archive={(r["model"],r["metric"]):r for r in read_csv(EVAL/"summary.csv") if r["panel"]=="D"}
    for r in tables["summary"]:
        if r["family"]=="expression":
            prev=archive[r["model"],r["metric"]]
            for a,b in [("D","deleted"),("full","baseline"),("random_mean","random_mean"),
                        ("delta_pp","delta_pp"),("D_minus_random_pp","net_pp")]:
                require(abs(r[a]-float(prev[b]))<1e-11,"Original comparison")
    logs=[read(p) for p in (DIR/"logs").glob("*.json")]
    require(sorted(i for x in logs for i in x["completed"])==list(range(136)), "Batch log coverage")
    details=dict(models=list(cc.MODELS),primary_seed=SEEDS[0],studies=4,matched=120,extra_seeds=16,
                 started=receipts[0]["started"],ended=receipts[-1]["finished"],
                 seconds=sum(x["stats"]["seconds"] for x in logs),batches=len(logs),
                 peak_mib=max(x["stats"]["peak_mib"] for x in logs),
                 min_free_gib=min(x["stats"]["min_free_gib"] for x in logs))
    publish(DEST,tables,[Path(__file__),HERE/"outputs.py",HERE/"preflight.py",MAN,ID,A1,
               EVAL/"audit.json",EVAL/"summary.csv",PLAN/"overlap.csv",PRE/"audit.json"],details)
    for r in tables["summary"]:
        if r["metric"]=="macro_f1":
            print(r)
    print(details)


if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:
        print(verify(DEST)["details"])
    else:
        with exclusive():
            main()
