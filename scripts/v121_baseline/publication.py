"""Build every private report table and narrative value from authenticated local outputs."""
from statistics import fmean
from pathlib import Path
from collections import defaultdict
import datetime
import re
import json
import math
from origin import (ROOT, OUT, HERE, OLD, REG, REG_SHA, INVENTORY, read, rows, sha, hashes,
                    require, put, csv_data, store, encoded, validate)
from rootcellai.cohort import STUDIES,LABELS

SOURCE=OUT/"report_source"
REPORT=OUT/"report_v2"
PREFIX="PHASE1_BENCHMARK_v2"
TEXT=read(SOURCE/"zh.json")
COPY=read(SOURCE/"phrases.json")
MODELS=("mlp11","mlp16","lightgbm","logreg")
MLPS=MODELS[:2]
VIEWS=("mlp_l2","mlp_raw","pca_l2","pca_raw")
TARGETS=("root","joint","column","cell","Mesophyll","Leaf guard cell")
METHODS=("uniform64_f32","uniform64_f64","power4_gl128","power4_gl256","power4_gl512",
         "power4_gl256_native_endpoints")
MAIN=OUT/"score"
EXT=OUT/"auxiliary"
RANK=OUT/"ranking"
POS=OUT/"positives"
REF=OUT/"multi"
ZERO=OUT/"zero"
PAIRED=ROOT/"artifacts/controls_hvg/analysis"
MISSING="\u2014"
SLASH=" / "
STEPS=("reference","acceptance","nested","score","restore","positives","auxiliary",
       "zero","multi","ranking","validate_runs","historical","review","independent")


def one(data,**criteria):
    hit=[r for r in data if all(str(r[k])==str(v) for k,v in criteria.items())]
    require(len(hit)==1,(criteria,len(hit)))
    return hit[0]


def by(data,*keys):
    indexed={tuple(r[k] for k in keys):r for r in data}
    require(len(data)==len(indexed),keys)
    return indexed


def pct(x,d=2,mark=False):
    return f"{100*float(x):.{d}f}"+("%" if mark else "") if x not in ("",None) else MISSING


def percent(x):
    return pct(x,2,True)


def value(x,d=3):
    return f"{float(x):.{d}f}" if x not in ("",None) else MISSING


def amount(x):
    return f"{int(x):,}"


def signed(x,d=2):
    return f"{float(x):+.{d}f}" if x not in ("",None) else MISSING


def sci(x):
    if x is None or x=="":
        return MISSING
    z=float(x)
    if z==0:
        return "0"
    return f"{z:.5g}" if .001<=abs(z)<1e3 else f"{z:.3e}"


def triplet(r,key):
    return SLASH.join(sci(r[key+"_"+k]) for k in ("median","p95","maximum"))


def interval(x,y):
    return str(x)+"\u2013"+str(y)


def scope(s):
    return TEXT["scopes"].get(s,s)


def model(m):
    return TEXT["models"][m]


def method(k):
    if "_gate" in k:
        v,num=k.split("_gate")
        return method(v)+" \u00b7 "+budget(num)
    return TEXT["scores"][k]


def budget(b):
    return {"0":TEXT["only"],"5":"5+5","8":"8+2"}[str(b)]


def core(m):
    v="mlp_l2" if m in MLPS else "pca_raw"
    return ("msp_b",v+"_gate5",v+"_gate8")


def pair(r,key="unknown_reject",d=2):
    values=[r[mode+"_"+key] for mode in ("matched","deployed")]
    if all(x in ("",None) for x in values):
        return MISSING
    return SLASH.join(pct(x,d) for x in values)


def pp(r,base,key="unknown_reject",d=2):
    return SLASH.join(signed(100*(float(r[mode+"_"+key])-float(base[mode+"_"+key])),d)
                      for mode in ("matched","deployed"))


def mean(rows_,k):
    return fmean(float(r[k]) for r in rows_ if r[k] not in ("",None))


def score_order(m):
    views=VIEWS if m in MLPS else ("pca_raw",)
    selected=["msp_b",*core(m)[1:]]
    if m in MLPS:
        selected.append("mahal_mlp")
    selected.extend(["predicted_msp","max_logit","energy","entropy","mahal_pca","detected","fraction",
                     "p90_equal","p90_pooled"])
    for v in views:
        for k in (v,v+"_gate5",v+"_gate8"):
            if k not in selected:
                selected.append(k)
    require(len(set(selected))==len(selected)==(23 if m in MLPS else 13),"Method inventory")
    return selected


def collect():
    root=by(rows(MAIN/"summary.csv"),"model","score")
    positive=by(rows(EXT/"controls_summary.csv"),"model","score","control")
    output=[]
    for m in MODELS:
        for k in score_order(m):
            r=root[m,k]
            row=dict(model=m,score=k,matched_coverage=r["matched_coverage"],deployed_coverage=r["deployed_coverage"])
            for target in TARGETS:
                v=r if target=="root" else positive[m,k,target]
                for mode in ("matched","deployed"):
                    require(abs(float(v[mode+"_coverage"])-float(r[mode+"_coverage"]))<1e-11,"Known alignment")
                    row[target+"_"+mode]=v[mode+"_unknown_reject"]
            row["column_depth_proxy"]=k in ("fraction","detected")
            output.append(row)
    require(len(output)==72,"Matrix grid")
    return root,positive,output


class Report:
    def __init__(self):
        self.fields={}
        self.tables={}
        self.cards=[]
        self.root,self.positive,self.matrix=collect()
        self.criteria=rows(MAIN/"criteria.csv")
        self.primary=read(MAIN/"primary.json")

    def table(self,name,kind,data):
        header=TEXT["headers"][kind]
        grid=[[str(x) for x in r] for r in data]
        require(len(grid)>0 and all(len(r)==len(header) for r in grid),(name,len(grid),len(header)))
        require(name not in self.tables,"Duplicate table")
        self.tables[name]=(header,grid)

    def overview(self):
        date=read(OUT/"independent/receipts/gene_ranks.json")["ended"][:10]
        f=self.fields
        f.update(date=date,registration=REG_SHA,decision=COPY["no_go"] if not self.primary["go"]
                 else TEXT["partial"])
        models=self.primary["models"]
        f["threshold_reading"]=(COPY["touch"] if self.primary["threshold_touched"] else COPY["stable"]
          if all(v["unknown_reduction_pp"]<10 for m in MLPS for v in models[m].values()) else COPY["compare"])
        for j,m in enumerate(MLPS):
            f["gain"+m[-2:]]=SLASH.join(signed(models[m][b]["unknown_reduction_pp"],3) for b in ("5","8"))
            f["mahal"+m[-2:]]=pp(self.root[m,"mahal_mlp"],self.root[m,"msp_b"],d=3)
            f["mahalgap"+m[-2:]]=pp(self.root[m,"mahal_mlp"],self.root[m,"msp_b"],key="gap",d=3)
            f["budgetdiff"+m[-2:]]=pp(self.root[m,"p90_equal"],self.root[m,"msp_b"],d=3)
            f["gbmdiff"+m[-2:]]=pp(self.root["lightgbm","msp_b"],self.root[m,"msp_b"],d=3)
            f["gbmcov"+m[-2:]]=signed(100*(float(self.root["lightgbm","msp_b"]["deployed_coverage"])-
                                           float(self.root[m,"msp_b"]["deployed_coverage"])),3)
            f["peak"+m[-2:]]=signed(max(100*(float(self.root[m,v+"_gate"+b]["matched_unknown_reject"])-
                float(self.root[m,"msp_b"]["matched_unknown_reject"])) for v in VIEWS for b in ("5","8")),3)
            f["deploygain"+m[-2:]]=SLASH.join(signed(100*(
                 float(self.root[m,"mlp_l2_gate"+b]["deployed_unknown_reject"])-
                 float(self.root[m,"msp_b"]["deployed_unknown_reject"])),3) for b in ("5","8"))
            for i,b in enumerate(("5","8")):
                r=self.root[m,"mlp_l2_gate"+b]
                self.cards.append([COPY["card"+str(1+j*2+i)],signed(models[m][b]["unknown_reduction_pp"],3)+" pp",
                     COPY["card_copy"],COPY["card_small"].format(known=percent(r["deployed_coverage"]),
                                                                 reject=percent(r["deployed_unknown_reject"]))])
        def summary_row(r):
            return [model(r["model"]),method(r["score"]),pair(r,"coverage"),
                   *(SLASH.join(pct(r[k+"_"+mode]) for mode in ("matched","deployed")) for k in TARGETS)]
        abstract=[r for r in self.matrix if (r["model"] in MLPS and
                 (r["score"] in ("msp_b","mahal_mlp",*VIEWS) or "_gate" in r["score"]))
                 or (r["score"]=="msp_b" and r["model"] not in MLPS)
                 or (r["model"]=="mlp11" and r["score"] in ("detected","fraction"))]
        self.table("abstract_matrix","matrix",map(summary_row,abstract))
        self.table("complete_matrix","matrix",map(summary_row,self.matrix))
        gate=rows(OUT/"acceptance/acceptance.csv")
        self.table("gate","gate",[[r["study"],amount(r["n"]),interval(value(r["low"],4),value(r["high"],4)),
                   value(r["mlp11"],5),value(r["outside_pp"]),value(r["mlp16"],5),
                   TEXT["passed"] if r["pass_gate"]=="True" else TEXT["failed"]] for r in gate])
        require(all(r["pass_gate"]=="True" for r in gate),"Gate")
        f["closed_n"]=amount(sum(int(r["n"]) for r in gate))
        f["gate_note"]=COPY["gate"].format(outside=sum(float(r["outside_pp"])>0 for r in gate),
                                             maximum=value(max(float(r["outside_pp"]) for r in gate)))
        import numpy as np
        for k,source in [("old6",ROOT/"artifacts/controls/out0-full-mlp.npz"),
                         ("old5",ROOT/"artifacts/ood/mlp-s0-t0-outer.npz")]:
            with np.load(source) as old:
                f[k]=amount(sum(old[a].size for a in old if a.startswith("weight_")))
        f["params6"]=amount(gate[0]["parameters"])
        f["params5"]=amount(rows(OUT/"nested/alignment.csv")[0]["parameters"])
        aligned=rows(OUT/"reference/alignment.csv")
        self.table("alignment","alignment",[[r["study"],amount(r["train_n"]),amount(r["query_n"]),
           TEXT["yes"] if r["exact"]=="True" else TEXT["no"],r["removed"],r["entered"],
           r["standardized_agi"],sci(r["standardized_max_abs"])] for r in aligned])
        hv=rows(OUT/"review/scanpy_hvg.csv")
        fw=rows(OUT/"review/forward.csv")
        require(len(hv)==len(fw)==100 and all(r["cohort_rebuilt"]==r["shared_scaler_exact"]=="True"
                for r in hv),"Scanpy report")
        differences=[r for r in hv if r["upstream_inputs_identical"]=="False"]
        f["hvg_changed"]=len(differences)
        f["hvg_total"]=len(hv)
        f["hvg_group"]=len(set(r["unique_training"] for r in differences))
        f["hvg_shared"]=amount(min(int(r["shared"]) for r in differences))
        f["hvg_matched"]=len(hv)-len(differences)
        f["old_count_match"]=COPY["counts_agree" if all(r["all_fields_equal"]=="True" for r in
                rows(OUT/"review/deletion_counts.csv")) else "counts_differ"]
        self.table("feature_delta","drift",[[r["job"],amount(r["shared"]),r["archive_only"],r["upstream_only"],
                TEXT["all_equal"]] for r in differences])
        self.table("variance_cross","cross",[[r["job"],amount(r["shared"]),amount(r["SC_overlap_scanpy"]),
                amount(r["CS_overlap_archive"])] for r in differences])
        blocks=rows(OUT/"review/variance_blocks.csv")
        require(all(float(v["c_maxerror"])==float(v["s_maxerror"])==0 for v in blocks) and
                all(z["SC_overlap_scanpy"]==z["CS_overlap_archive"]==z["selected"] for z in hv),
                "Variance attribution")
        f["variance_explanation"]=COPY["variance"].format(blocks=len(blocks),
             mean=sci(max(float(z["mean_delta"]) for z in blocks)),
             variance=sci(max(float(z["variance_delta"]) for z in blocks)))
        affected=rows(OUT/"review/affected_ranks.csv")
        gene=one(differences,job="out2")["archive_only"]
        a,b=[one(affected,job="out2",method=k,agi=gene) for k in ("cohort","scanpy")]
        batch=next(s for s in STUDIES if a["rank0_"+s] and
              int(a["rank0_"+s])>=2000>int(b["rank0_"+s]))
        f["boundary_note"]=COPY["boundary"].format(gene=gene,study=batch,a=amount(int(a["rank0_"+batch])+1),
             b=amount(int(b["rank0_"+batch])+1),n0=a["batches"],n1=b["batches"],
             p=amount(a["final_rank"]),q=amount(b["final_rank"]))
        f["scanpy_note"]=COPY["scanpy"].format(count=len(hv),same=f["hvg_matched"],changed=len(differences),
                 patterns=f["hvg_group"],hvg=amount(hv[0]["selected"]),
                 queries=amount(sum(int(r["query"]) for r in fw)),
                 raw=sci(max(float(r["raw_max_abs"]) for r in fw if r["raw_max_abs"])),
                 l2=sci(max(float(r["l2_max_abs"]) for r in fw if r["l2_max_abs"])))

    def roots(self):
        r=self.root
        display=[[model(m),method(k),pair(r[m,k],"coverage"),pair(r[m,k]),pair(r[m,k],"unknown_accept"),
            pp(r[m,k],r[m,"msp_b"]),pair(r[m,k],"risk"),pair(r[m,k],"gap")]
            for m in MODELS for k in core(m)]
        self.table("primary_table","score_out",display)
        criteria=[]
        studies=[]
        for a in self.criteria:
            name=[model(a["model"]),budget(a["budget"])]
            criteria.append([*name,signed(a["unknown_reduction_pp"],3),a["improving_studies"]+"/4",
                    signed(a["risk_change_pp"],3),signed(a["endo_abs_gap_change_pp"],3),
                    value(a["deployment_error_pp"]), " ".join("\u2713" if a["c"+str(k)]=="True" else "\u00d7"
                    for k in range(1,5)),TEXT["passed"] if a["meets_all"]=="True" else TEXT["failed"]])
            studies.append([*name,*(signed(a[k],3) for k in (*STUDIES,"separate_four_mean_pp","neighboring_pair_mean_pp"))])
        self.table("criteria","criteria",criteria)
        self.table("by_study","by_study",studies)
        subgroup=by([z for z in rows(MAIN/"subgroups.csv") if z["study"]=="mean"],"model","subset","score")
        self.table("subgroup","subgroup",[[model(m),scope(g),method(k),pair(a,"coverage"),pair(a),pair(a,"risk"),
                 pair(a,"gap")] for m in MLPS for g in ("separate_four","near_pair","cortex_endo")
                 for k in core(m) for a in [subgroup[m,g,k]]])
        routed=rows(MAIN/"routes.csv")
        pairs=[("Columella","LRC"),("LRC","Columella"),("Cortex","Endodermis"),("Endodermis","Cortex")]
        route=[]
        for actual,assigned in pairs:
            record=[actual,assigned]
            for m in MODELS:
                partial=[z for z in routed if z["model"]==m and z["score"]=="msp_b" and z["held"]==actual
                         and z["assigned"]==assigned]
                record.append(SLASH.join(pct(mean([z for z in partial if z["mode"]==mode],
                      "share_of_accepted")) for mode in ("matched","deployed")))
            route.append(record)
        self.table("routes","routes",route)
        ablation=[]
        for m in MLPS:
            for b in (0,5,8):
                for v in VIEWS:
                    a=r[m,v+("_gate"+str(b) if b else "")]
                    ablation.append([model(m),method(v),budget(b),pair(a,"coverage"),pair(a),
                                     pp(a,r[m,"msp_b"]),pair(a,"risk"),pair(a,"gap")])
        self.table("ablation","ablation",ablation)
        more=[]
        contrast=[]
        for m in MODELS:
            for k in score_order(m):
                if k.startswith("p90_") or (m in MLPS and (k in VIEWS or "_gate" in k)):
                    continue
                z=r[m,k]
                more.append([model(m),method(k),pair(z,"coverage"),pair(z),pair(z,"unknown_accept"),
                             pair(z,"risk"),pair(z,"gap"),value(z["auroc"],4),pct(z["fpr95"])+"%"])
            if m in MLPS:
                for alt,key in [(m,"mlp_l2_gate5"),(m,"mlp_l2_gate8"),(m,"mahal_mlp"),(m,"mahal_pca"),
                                ("lightgbm","msp_b"),("logreg","msp_b")]:
                    z=r[alt,key]
                    base=r[m,"msp_b"]
                    name=model(alt) if m==alt else model(alt)+COPY["vs"]+model(m)
                    contrast.append([name,method(key),*[pp(z,base,k,3) for k in ("unknown_reject","risk","gap","coverage")]])
        self.table("secondary","root",more)
        self.table("contrasts","contrast",contrast)
        cls=by([x for x in rows(MAIN/"classification_means.csv") if x["axis"]=="study_mean"],"model","state")
        f1=by(rows(MAIN/"class_summary.csv"),"model","known_class")
        stats=[]
        for m in MODELS:
            a,b=cls[m,"raw"],cls[m,"calibrated"]
            calibrated=lambda key,fn:SLASH.join(fn(x[key]) for x in (a,b))
            stats.append([model(m),percent(b["accuracy"]),value(b["macro_f1"],4),
                     calibrated("nll",value),calibrated("ece15",pct),calibrated("brier",value),value(b["aurc"],4)])
        self.table("classification","classifier",stats)
        self.table("class_f1","per_class",[[model(m),*[value(f1[m,c]["mean"],4) for c in LABELS]] for m in MODELS])
        sets=by([x for x in rows(MAIN/"set_means.csv") if x["axis"]=="study_mean"],"model","score","group")
        pvals=rows(MAIN/"p_budget_locks.csv")
        prediction=[]
        ranks=[]
        for m in MODELS:
            for suffix in ("equal","pooled"):
                name="class_p_"+suffix
                known,unknown=sets[m,name,"known"],sets[m,name,"unknown"]
                prediction.append([model(m),method(name),pct(known["true_in_set"]),pct(known["empty"],3),
                        pct(known["nonempty"],3),value(known["size"]),pct(known["singleton"]),pct(unknown["empty"])])
                key="p90_"+suffix
                locks=[x for x in pvals if x["model"]==m and x["score"]==key]
                lim=[float(x["limit"]) for x in locks]
                a=r[m,key]
                ranks.append([model(m),method(key),interval(value(min(lim)),value(max(lim))),pct(mean(locks,"inclusive")),
                              pair(a,"coverage"),pair(a),pair(a,"risk"),pair(a,"gap")])
        self.table("sets","sets",prediction)
        self.table("pbudget","budget",ranks)
        empty=[float(sets["mlp16","class_p_"+k,"known"]["empty"]) for k in ("equal","pooled")]
        self.fields["empty16"]=interval(pct(min(empty),1),pct(max(empty),1))+"%"

    def controls(self):
        f=self.fields
        audit=rows(OLD/"ood_summary/permutation_audit.csv")
        checks=[]
        for kind in ("joint","column","cell"):
            records=[r for r in audit if r["kind"]==kind]
            require(len(records)==24,"Permutation audit")
            flags=[TEXT["yes"] if all(r[k]=="True" for r in records) else TEXT["no"]
                   for k in ("cells_equal","genes_equal")]
            checks.append([TEXT["tests"][kind],*flags,percent(mean(records,"changed_fraction")),
                           value(mean(records,"original_rms"),4),value(mean(records,"permuted_rms"),4)])
        self.table("permutation","permutation",checks)
        f["replay_n"]=len(rows(OUT/"restore/replay.csv"))
        data=rows(POS/"leaf_features.csv")
        features=by(data,"study","held","control")
        stats=[]
        for cell in TARGETS[-2:]:
            select=[r for r in data if r["control"]==cell]
            count={int(r["n"]) for r in select}
            require(len(select)==24 and len(count)==1,"Leaf count")
            f["mes_n" if cell==TARGETS[-2] else "guard_n"]=amount(next(iter(count)))
            z=[int(r["zero_count"]) for r in select]
            stats.append([TEXT["tests"][cell],amount(next(iter(count))),interval(min(z),max(z)),
                    value(mean(select,"hvg_detected_median"),1),
                    *[pct(mean(select,"fraction_"+k)) for k in ("p05","p25","median","p75","p95")]])
        self.table("leaf_features","leaf",stats)
        raw=by([r for r in rows(EXT/"controls.csv") if r["model"]=="mlp11" and r["score"]=="fraction"],
               "study","held","control")
        folds=[]
        for s in STUDIES:
            for h in LABELS:
                sub=[features[s,h,k] for k in TARGETS[-2:]]
                ext=[raw[s,h,k] for k in TARGETS[-2:]]
                folds.append([s,h,*[v["zero_count"] for v in sub],*[pct(v["fraction_median"]) for v in sub],
                              pair(ext[0],"coverage"),*[pair(v) for v in ext]])
        self.table("leaf_folds","leaf_fold",folds)
        strata=by(rows(EXT/"leaf_libraries_summary.csv"),"model","score","control","library")
        dist=rows(POS/"leaf_features_by_library.csv")
        libs=sorted({r["library"] for r in dist if r["library"]!="all"})
        libraries=[]
        reporter=rows(OLD/"leaf/eligibility/by_library.csv")
        for cell in TARGETS[-2:]:
            for lib in ("all",*libs):
                subset=[r for r in dist if r["control"]==cell and r["library"]==lib]
                if lib=="all":
                    rec=lambda m,k:self.positive[m,k,cell]
                    group=MISSING
                else:
                    rec=lambda m,k:strata[m,k,cell,lib]
                    desc=one(reporter,srx=lib,label=cell)["reporter"]
                    group=next(v for v in ("ATML1p","TMMp") if v in desc)
                a=rec("mlp11","detected")
                libraries.append([TEXT["tests"][cell],lib if lib!="all" else TEXT["axes"]["all"],
                                  group,amount(subset[0]["n"]),value(mean(subset,"detected_median"),1),
                                  pair(a,"coverage"),pair(a),pair(rec("mlp11","fraction")),
                                  pair(rec("mlp11","mlp_l2")),pair(rec("mlp16","mlp_l2")),
                                  pair(rec("lightgbm","msp_b"))])
        self.table("lib_table","libraries",libraries)
        guard=TARGETS[-1]
        f["guard_detect"]=percent(self.positive["mlp11","detected",guard]["deployed_unknown_reject"])
        v=[float(strata["mlp11","detected",guard,lib]["deployed_unknown_reject"]) for lib in libs]
        f["atml"]=percent(v[0])
        f["tmm"]=interval(percent(min(v[1:])),percent(max(v[1:])))
        f["gbm_guard"]=pair(self.positive["lightgbm","msp_b",guard])+"%"
        f["gbm_known"]=pair(self.root["lightgbm","msp_b"],"coverage")+"%"
        f["base_guard"]=pair(self.positive["mlp11","msp_b",guard])+"%"
        f["base_known"]=pair(self.root["mlp11","msp_b"],"coverage")+"%"
        for m,key,name in (("mlp11","fraction","known_fraction"),("mlp11","mlp_l2","known_l211"),
                           ("mlp16","mlp_l2","known_l216")):
            f[name]=pair(self.root[m,key],"coverage")+"%"
        paired=rows(PAIRED/"summary.csv")
        effects=[]
        for m in ("mlp","logreg","lightgbm"):
            a,b=[one(paired,model=m,family=k,metric="macro_f1") for k in ("expression","expression_hvg")]
            effects.append([model(m),value(a["full"],4),value(a["D"],4),signed(a["delta_pp"],3),
                    value(a["random_mean"],4),value(b["random_mean"],4),
                    signed(b["D_minus_random_pp"],3),b["studies_both"]+"/4"])
        self.table("d_panel","d_panel",effects)
        seeds=[r for r in rows(PAIRED/"seed_within_study.csv") if r["metric"]=="macro_f1"]
        self.table("seed_table","seeds",[[r["study"],value(r["full_mean"],4),value(r["D_mean"],4),
                   signed(r["delta_pp_mean"],3),signed(r["delta_pp_lo"],3),signed(r["delta_pp_hi"],3)] for r in seeds])
        f["d_seed"]=signed(mean(seeds,"delta_pp_mean"),3)

    def integrals(self):
        f=self.fields
        residual=by(rows(ZERO/"residuals.csv"),"model","study","method")
        convergence=by(rows(ZERO/"convergence.csv"),"model","study","comparison","metric")
        readout=lambda k:residual["mlp11","pooled",k]
        f["endo_n"]=amount(readout(METHODS[3])["n"])
        f["midpoint_p95"]=percent(readout(METHODS[0])["protocol_p95"])
        f["gl_p95"]=sci(readout(METHODS[3])["protocol_p95"])
        f["gl16_p95"]=sci(residual["mlp16","pooled",METHODS[3]]["protocol_p95"])
        f["native_p95"]=sci(readout(METHODS[-1])["protocol_p95"])
        self.table("residuals","residuals",[[model(m),TEXT["ig_names"][k],
              *[triplet(a,v) for v in ("unfloored","protocol","absolute")],amount(a["above_5pct"]),
              TEXT["passed"] if a["pass_p95"]=="True" else TEXT["failed"]]
              for m in MLPS for k in METHODS for a in [residual[m,"pooled",k]]])
        self.table("residual_folds","residual_fold",[
           [model(m),s,amount(r["n"]),sci(r["unfloored_p95"]),sci(r["protocol_p95"]),sci(r["absolute_p95"]),
            sci(residual[m,s,METHODS[-1]]["protocol_p95"]),
            *[sci(convergence[m,s,comp,"l1"]["p95"]) for comp in ("128_to_256","256_to_512")]]
           for m in MLPS for s in STUDIES for r in [residual[m,s,METHODS[3]]]])
        f["convergence_note"]=COPY["convergence"].format(
             fine=sci(convergence["mlp11","pooled","256_to_512","l1"]["p95"]),
             mid32=percent(readout(METHODS[0])["protocol_p95"]),mid64=percent(readout(METHODS[1])["protocol_p95"]))
        refs=rows(REF/"references.csv")
        self.table("references","refs",[[s,amount(residual["mlp11",s,METHODS[3]]["n"]),
           len([x for x in refs if x["outer"]==s]),one(refs,outer=s,slot=0)["index_sha256"]] for s in STUDIES])
        paths=by(rows(REF/"path_residuals.csv"),"model","study","level")
        geo=by(rows(REF/"path_geometry.csv"),"model","study","measure")
        early=by(rows(REF/"early_changes.csv"),"model","study","measure")
        self.table("paths","paths",[[model(m),scope(s),amount(r["n"]),sci(r["unfloored_p95"]),
                   sci(r["protocol_p95"]),sci(r["protocol_maximum"]),sci(r["absolute_p95"]),
                   amount(r["above_5pct"]),value(geo[m,s,"minimum_norm"]["minimum"])]
                   for m in MLPS for s in (*STUDIES,"pooled") for r in [paths[m,s,"path"]]])
        self.table("early","change",[[model(m),*[percent(early[m,"pooled",name]["median"]) for name in
               ("zero_share","real_share")],*[sci(early[m,"pooled",name]["median"])
               for name in ("zero_early_abs","early_abs")],value(geo[m,"pooled","relative_norm"]["minimum"])]
               for m in MLPS])
        f["path_n"]=amount(paths["mlp11","pooled","path"]["n"])
        f["curve_n"]=amount(early["mlp11","pooled","real_share"]["n"])
        qa=[]
        for m in MLPS:
            grad=[q for i in range(4) for q in read(REF/f"receipts/{m}-out{i}.json")["details"]["independent"]]
            max95=max(float(r["protocol_p95"]) for r in rows(REF/"by_reference.csv") if r["model"]==m)
            qa.append([model(m),amount(paths[m,"pooled","path"]["n"]),
                       sci(max(r["direct_max_abs"] for r in grad)),sci(max(r["fine_max_abs"] for r in grad)),
                       sci(paths[m,"pooled","per_cell_mean"]["protocol_p95"]),sci(max95)])
        self.table("path_checks","paths_check",qa)

    def stability(self):
        f=self.fields
        stats=by(rows(RANK/"stability.csv"),"model","ranking","scope")
        mean_study=by(rows(RANK/"fold_means.csv"),"model","ranking")
        for kind,key in (("absolute","ab"),("positive","po")):
            a=stats["mlp11",kind,"equal_union"]
            f[key+"_rho"]=value(a["spearman"],3)
            f[key+"_jaccard"]=value(a["jaccard"],3)
            f[key+"_rho_mean"]=value(mean_study["mlp11",kind]["spearman"],3)
            f[key+"_jac_mean"]=value(mean_study["mlp11",kind]["jaccard"],3)
        f["positive_only_rho"]=value(stats["mlp11","positive","equal_union"]["rho_positive_intersection"],3)
        f["pos_clipped_rho"]=value(stats["mlp11","positive","equal_union"]["rho_positive_clipped"],3)
        f["combined_n"]=amount(stats["mlp11","absolute","equal_union"]["universe"])
        f["common_n"]=amount(stats["mlp11","absolute","common_hvg"]["universe"])
        f["fold_min"]=value(min(float(stats["mlp11","absolute",s]["spearman"]) for s in STUDIES))
        f["fold_max"]=value(max(float(stats["mlp11","positive",s]["spearman"]) for s in STUDIES))
        f["zero_early"]=percent(one(rows(REF/"early_changes.csv"),model="mlp11",study="pooled",
                                          measure="zero_share")["median"])
        f["real_early"]=percent(one(rows(REF/"early_changes.csv"),model="mlp11",study="pooled",
                                          measure="real_share")["median"])
        display=[]
        markers=[]
        extras=[]
        for m in MLPS:
            for k in ("absolute","positive","positive_part","mean_path_magnitude"):
                name=TEXT["ranking"][k]
                for s in (*STUDIES,"equal_union","common_hvg"):
                    z=stats[m,k,s]
                    change=z["left_hits"]+" \u2192 "+z["right_hits"]
                    if k in ("absolute","positive"):
                        display.append([model(m),name,scope(s),amount(z["universe"]),value(z["spearman"],4),
                          value(z["rho_positive_intersection"],4),z["overlap"],value(z["jaccard"],4),change])
                        if s=="equal_union":
                            f[("abs" if k=="absolute" else "pos")+m[-2:]+"_n"]=int(z["overlap"])
                            markers.append([model(m),name,z["panel_in_axis"]+"/"+z["panel_total"],
                                     *[z[col].replace("|",", ") or TEXT["none"] for col in ("left_agi","right_agi")]])
                    elif s=="equal_union":
                        extras.append([model(m),name,value(z["spearman"],4),z["overlap"],value(z["jaccard"],4),change])
        order=lambda k:"\u3001".join(stats["mlp11",k,s]["overlap"] for s in STUDIES)
        lower=min(f["abs11_n"],f["pos11_n"])
        reading="rank_low" if lower<25 else "rank_some" if lower<50 else "rank_same"
        f["stability_note"]=COPY["rank"].format(absolute=order("absolute"),positive=order("positive"),
                       achange=50-f["abs11_n"],pchange=50-f["pos11_n"],assessment=COPY[reading])
        self.table("stability","rank",display)
        self.table("marker_table","markers",markers)
        self.table("alt_table","ranking_alt",extras)

    def verification(self):
        from audit_progress import check,historical
        self.fields.update(old_protected=amount(len(read(INVENTORY)["files"])),
                  legacy_files=amount(len(read(OLD/"report/verification.json")["sha256"])))
        d=read(OUT/"independent/audit.json")["checks"]
        tests=read(OUT/"qa/units.json")
        self.fields["verification_note"]=COPY["verification"].format(
          root=amount(d["operating_points"]["root"]),control=amount(d["operating_points"]["control"]),
          paths=amount(d["reference_integrals"]["paths"]),lists=d["gene_ranks"]["top_lists"],
          error=sci(d["reference_integrals"]["max_reconstructed_sum_diff"]),tests=tests["passed"])
        stats=[historical(False) if k=="historical" else check(k,False) for k in STEPS]
        self.table("resources","trace",[[TEXT["steps"][r["step"]],str(r["done"])+"/"+str(r["jobs"]),
               value(r["elapsed_workers_s"]/60,2),value(r["peak_mib"],1),value(r["min_free_gib"],2)] for r in stats])

    def build(self):
        for step in (self.overview,self.roots,self.controls,self.integrals,self.stability,self.verification):
            step()
        text=(SOURCE/"report.zh.md.in").read_text("utf8")
        tokens=set(re.findall(r"\{\{([a-z0-9_]+)\}\}",text))
        require(tokens==set(self.fields)|set(self.tables)|{"cards"},
               ("Template inventory",tokens.symmetric_difference(set(self.fields)|set(self.tables)|{"cards"})))
        self.template=text
        return self
