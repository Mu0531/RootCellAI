"""Original-model confidence, confusion and pseudonymous matched review."""
import hashlib
import hmac
import secrets
import numpy as np

from src.baselines_inputs import DATA, rows
from src.attribution_common import CLASSES, ATTRIBUTION_DIR, MODELS, SINGLE_SEED_MLP, STUDIES, get_scores, table, truth
from src.records import save, now
from src.runtime import ROOT, require
from src.selective import scaled
from src.tasks import resources, serial


def order(ids, mask):
    return sorted(np.flatnonzero(mask), key=lambda i: (
        hashlib.sha256(("20261222|"+ids[i]).encode()).digest(), ids[i]))


def match(ids, umi, cases, controls):
    pool = order(ids, controls)
    chosen = order(ids, cases)[:30]
    pairs = [(i, min(pool, key=lambda j: abs(int(umi[i])-int(umi[j]))) if pool else None)
             for i in chosen]
    return pairs


def quant(x, name):
    q = np.quantile(x, [.25,.5,.75], method="linear") if len(x) else [None]*3
    return {name+"_"+k:v for k,v in zip(("q25","median","q75"), q)}


def review():
    ref = truth()
    ids, studies, y = (ref[k] for k in ("ids","studies","labels"))
    info = {r["stable_id"]: (int(r["agi_umi"]),r["Celltype"],r["canonical_label"])
            for r in rows(DATA/"dispositions.csv") if r["population"]=="closed"}
    require(len(info)==len(ids) and all(info[i][2]==CLASSES[t] for i,t in zip(ids,y)), "Review truth")
    umi = np.array([info[i][0] for i in ids])
    mapping = {(r["study"],r["source_label"]): r["ambiguity"]
               for r in rows(ROOT/"configs/cell_ontology_map.csv")}
    preds, msps = {}, {}
    for m in MODELS:
        u, z = get_scores(m)
        require(np.array_equal(u, ids), "Review alignment")
        p = scaled(z, m, 1.)
        preds[m], msps[m] = p.argmax(1), p.max(1)
    path = ROOT/"artifacts/private/attribution-review.key"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(secrets.token_bytes(32))
    secret = path.read_bytes()
    link, details = {}, []
    dist, confusion, matches, levels = [], [], [], []

    def record(i):
        if i is None:
            return None
        code = hmac.new(secret, ids[i].encode(), "sha256").hexdigest()
        link[code] = str(ids[i])
        src = info[ids[i]][1]
        return dict(id=code, study=studies[i], source_label=src, reference=CLASSES[y[i]],
                    mapping=mapping[studies[i],src], umi=int(umi[i]),
                    predictions={m:CLASSES[preds[m][i]] for m in MODELS},
                    msp={m:float(msps[m][i]) for m in MODELS})

    for h in STUDIES:
        study = studies==h
        for m in MODELS:
            pred, s = preds[m], msps[m]
            high, low = s>=.90, s<.80
            n = int(study.sum())
            levels.append(dict(study=h, model=m, n=n, high=int((study&high).sum()),
                               high_fraction=high[study].mean(), low=int((study&low).sum()),
                               low_fraction=low[study].mean()))
            groups = {"closed":study, "reference_endo":study&(y==2), "predicted_endo":study&(pred==2)}
            for a,b in [(a,b) for a in range(6) for b in range(6) if (a==2)!=(b==2)]:
                mask = study & (y==a) & (pred==b)
                denom = int((study&(y==a)).sum())
                base = dict(study=h, model=m, reference=CLASSES[a], predicted=CLASSES[b])
                count = int(mask.sum())
                confusion.append(dict(base, reference_n=denom, n=count,
                                      fraction=count/denom if denom else None,
                                      high=int((mask&high).sum()), low=int((mask&low).sum()),
                                      **quant(s[mask],"msp"), **quant(umi[mask],"umi")))
                groups[CLASSES[a]+"->"+CLASSES[b]] = mask
                if m!=SINGLE_SEED_MLP:
                    continue
                controls = study & (y==2) & (pred==2)
                pairs = match(ids, umi, mask&high, controls)
                used, gaps = [], []
                for i,j in pairs:
                    case = record(i)
                    gap = None if j is None else int(abs(umi[i]-umi[j]))
                    if j is not None:
                        used.append(j)
                        gaps.append(gap)
                    details.append(dict(case=case, control=record(j), distance=gap,
                                        direction="FN" if a==2 else "FP",
                                        supporting_prediction=sum(int(preds[t][i]==b) for t in MODELS),
                                        supporting_reference=sum(int(preds[t][i]==a) for t in MODELS),
                                        interpretation="Silver-label disagreement. Transition and biological identity unresolved."))
                matches.append(dict(base, eligible=int((mask&high).sum()), sampled=len(pairs),
                                    pool=int(controls.sum()), paired=len(used), unpaired=len(pairs)-len(used),
                                    unique_controls=len(set(used)), reuse=len(used)-len(set(used)),
                                    **quant(gaps,"distance"), maximum=max(gaps,default=None)))
            for group, subset in groups.items():
                for band, take in [("high",high),("middle",~(high|low)),("low",low)]:
                    for ok in ([False,True] if "->" not in group else [False]):
                        use = subset & take & ((pred==y)==ok)
                        dist.append(dict(study=h,model=m,group=group,band=band,correct=int(ok),
                                         n=int(use.sum()),**quant(s[use],"msp"),**quant(umi[use],"umi")))
    save(ATTRIBUTION_DIR/"private/link.json", link)
    save(ATTRIBUTION_DIR/"review/cases.json", details)
    for name, data in [("confidence",levels),("confusion",confusion),("distributions",dist),
                       ("matches",matches)]:
        print(name,len(data),table(name,data))
    controls = [r["control"]["id"] for r in details if r["control"]]
    print("Sampled, paired, unique controls",len(details),len(controls),len(set(controls)))


if __name__ == "__main__":
    with serial():
        print(now(), resources(False))
        review()
