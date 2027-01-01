"""Original LODO models only. Keep per-cell attributions in ignored storage."""
from itertools import combinations
import numpy as np

from scripts.review_attribution import order
from src.attribution import bh, enrichment, ig, ranking, stability, tree
from src.fold_data import read_counts, read_packet, transform
from src.baselines_inputs import DATA, rows
from src.baselines_models import PARAMS, residual_mlp
from src.calibration_common import lodo_task
from src.attribution_common import (CLASSES, CPU, FROZEN, ATTRIBUTION_DIR, SINGLE_SEED_MLP, SINGLE, STUDIES, checked, load_npz,
                              table, truth)
from src.records import now, read_json, save
from src.runtime import SEED, configure_cuda, require
from src.tasks import resources, serial


def samples(h, ids, y):
    primary = np.flatnonzero(y==2)
    reps, weights, support = [], [], []
    for k, name in enumerate(CLASSES):
        group = order(ids,y==k)[:32]
        reps.extend(group)
        n = int((y==k).sum())
        if group:
            weights.extend([n/len(y)/len(group)]*len(group))
        support.append(dict(study=h,reference=name,n=n,sampled=len(group),share=n/len(y)))
    case = read_json(ATTRIBUTION_DIR/"review/cases.json")
    link = read_json(ATTRIBUTION_DIR/"private/link.json")
    lookup = {u:i for i,u in enumerate(ids)}
    out = {"primary":primary, "representative":np.array(reps)}
    for kind in ("case","control"):
        out[kind] = np.array([lookup[link[r[kind]["id"]]] for r in case
                              if r[kind] and r["case"]["study"]==h],dtype=int)
    return out, np.array(weights), support


def residuals(h, role, error, delta):
    absolute = np.abs(error)
    valid = delta!=0
    rel = absolute[valid]/np.abs(delta[valid])
    result = dict(study=h,group=role,n=len(error),relative_n=len(rel))
    for name, values in [("absolute",absolute),("relative",rel)]:
        for key, q in [("median",.5),("p95",.95),("max",1.)]:
            result[name+"_"+key] = float(np.quantile(values,q)) if len(values) else None
    return result


def explain():
    import lightgbm as lgb
    torch = configure_cuda(SEED)
    torch.cuda.reset_peak_memory_stats()
    ref = truth()
    axis = np.array([r["h5ad_id"] for r in rows(FROZEN.parent/"agi_features.csv")])
    panel = {r["agi"] for r in rows(FROZEN/"endodermis.csv")}
    require(len(panel)==6 and panel<=set(axis), "Marker coverage")
    stats, ranks, tests, pairs, errors, roster, examples = [], [], [], [], [], [], []
    grouped, all_res = {}, {}
    for h in STUDIES:
        use = ref["studies"]==h
        ids,y = ref["ids"][use], ref["labels"][use]
        groups, weights, support = samples(h, ids, y)
        roster.extend(support)
        take = np.unique(np.concatenate(list(groups.values())))
        pos = {role: np.searchsorted(take, idx) for role,idx in groups.items()}
        packet = read_packet(CPU/"inputs"/f"LODO-{h}-{h}"/"query.npz", train=False)
        require(np.array_equal(packet["ids"],ids), "Attribution IDs")
        counts = read_counts({k:v[take] for k,v in packet.items()},DATA)
        for m in SINGLE:
            folder, mark = lodo_task(h, "mlp" if m==SINGLE_SEED_MLP else m)
            state = load_npz(checked(folder/"fit.npz",mark["outputs"]["fit.npz"]))
            require(np.array_equal(state["ids"],ids), "Attribution fold")
            genes = axis[state["hvg"]]
            x = transform(counts,state)
            extra = {}
            if m=="logreg":
                coef = state["model_coef"][2]
                phi = x*coef
            elif m=="lgbm":
                booster = lgb.Booster(model_str=state["model_booster"].tobytes().decode())
                phi, extra["additivity"] = tree(booster,x,2)
            else:
                net = residual_mlp(torch,2000,PARAMS["mlp"])
                net.load_state_dict({k[6:]:torch.from_numpy(v) for k,v in state.items()
                                     if k.startswith("model_")})
                net.eval()
                attrs, change = ig(torch,net,torch.from_numpy(x).to("cuda:0"),2)
                phi = attrs.cpu().numpy()
                delta = change.cpu().numpy()
                residual = (attrs.sum(1)-change).cpu().numpy()
                extra.update(delta=delta,residual=residual)
                for role,idx in dict(pos,unique=np.arange(len(x))).items():
                    errors.append(residuals(h,role,residual[idx],delta[idx]))
                    all_res.setdefault(role,[]).append((residual[idx],delta[idx]))
            require(phi.shape==x.shape and np.isfinite(phi).all(), "Contribution shape")
            sha = save(ATTRIBUTION_DIR/"explain"/h/(m+".npz"),dict(ids=ids[take],genes=genes,x=x,phi=phi,
                                                       weights=weights,**pos,**extra))
            prim = pos["primary"]
            expr = x[prim].mean(0,dtype=float)
            signed = coef if m=="logreg" else phi[prim].mean(0,dtype=float)
            absolute = weights @ np.abs(phi[pos["representative"]])
            stats.append(dict(study=h,model=m,task=folder.name,sha256=sha,primary=len(prim),
                              representative=len(weights),unique=len(x),
                              max_tree_error=float(extra["additivity"].max()) if m=="lgbm" else None))
            for role in ("case","control"):
                subset = phi[pos[role]]
                if len(subset):
                    score = subset.mean(0,dtype=float)
                    for k,i in enumerate(ranking(genes,score,True)):
                        examples.append(dict(study=h, model=m, role=role, slots=len(subset),
                                             rank=k+1, agi=genes[i], mean_signed=score[i]))
            for role,score in [("primary",signed),("representative",absolute)]:
                top = ranking(genes,score,role=="primary")
                grouped[m,h,role] = dict(genes=genes,scores=score,top=genes[top])
                if role=="primary":
                    tests.append(dict(model=m,study=h,axis_markers=len(panel),
                                      **enrichment(genes,genes[top],panel)))
                for k,i in enumerate(top):
                    ranks.append(dict(study=h,model=m,ranking=role,rank=k+1,agi=genes[i],
                                      score=score[i],mean_z_reference_endo=expr[i]))
            print(now(), h,m,"primary",len(prim),"representative",len(weights),"unique",len(x),flush=True)
    for role, parts in all_res.items():
        errors.append(residuals("all",role,*(np.concatenate(x) for x in zip(*parts))))
    for m in SINGLE:
        for role in ("primary","representative"):
            for a,b in combinations(STUDIES,2):
                pairs.append(dict(model=m,ranking=role,left=a,right=b,
                                  **stability(grouped[m,a,role],grouped[m,b,role])))
    require(len(tests)==12 and sum(r["primary"] for r in stats)==3*4879, "Attribution coverage")
    for r,q in zip(tests,bh([r["bh_input"] for r in tests])):
        r.update(q=q if r["evaluable"] else None, significant=int(q<=.05) if r["evaluable"] else None)
    for name,data in [("attribution",stats),("top50",ranks),("stability",pairs),
                      ("enrichment",tests),("ig_residuals",errors),("representatives",roster),
                      ("case_features",examples)]:
        print(name,len(data),table(name,data))
    print(now(), "Peak VRAM",torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    with serial():
        print(now(), resources(False))
        explain()
