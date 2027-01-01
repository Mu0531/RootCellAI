"""Rebuild matching statistics from authenticated source labels and cached counts.
The fold calculations here are feasibility diagnostics, not final splits.
"""
import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd

import cohort_audit as g
from src.data.inspect_inputs import hashes, require
from check_counts import CACHE
from check_identity import PRIVATE, SEVEN, MAP

out=g.OUT


def rebuild():
    inv=pd.read_csv(out/"sources.csv").set_index("file")
    require(inv.index.is_unique, "duplicate file record")
    label_frames=[]
    for path,source in inv.iterrows():
        f=g.readable_input({"path":path,"url":source.url})
        require(f.stat().st_size==source.bytes and hashes(f)[0]==source.sha256, "bad source digest")
        if path.startswith("cellblaster/"):
            df=pd.read_csv(f,sep="\t",dtype=str)
            df["study"]=source.study
            df["experiment"]=df.Cell.str.extract(r"^(SRX\d+)")
            df["local"]=df.Cell.str.split("@@_").str[1]
            label_frames.append(df)
    labels=pd.concat(label_frames,ignore_index=True)
    require(not labels.isna().any().any() and not labels.duplicated(["study","Cell"]).any(),
            "label format or uniqueness")
    groups=["study","experiment","local"]
    multi=labels.groupby(groups)["Celltype"].agg(["size","nunique","first"]).reset_index()
    stats=json.loads((out/"matrix_checks.json").read_text(encoding="utf-8"))
    inputs=pd.read_csv(MAP)
    frames=[]
    for m in inputs.itertuples():
        name=m.source_matrix_library
        f=CACHE/(name+".npz")
        require(hashes(f)[0]==stats[name]["cache_sha256"],"cache changed")
        with np.load(f,allow_pickle=False) as a:
            bc=a["cells"].tolist()
            p,i,v=a["p"],a["i"],a["v"]
            require(len(bc)==stats[name]["cells"] and len(v)==stats[name]["nnz"]==len(i),
                    "sparse size mismatch")
            require(p[-1]==len(v) and p[0]==0 and len(p)==len(bc)+1 and
                    np.all(p[1:]>p[:-1]) and (v>0).all() and
                    int(np.add.reduce(v,dtype=np.int64))==stats[name]["total_umi"],"count mismatch")
            require(len(a["genes"])-np.count_nonzero(np.bincount(i))==stats[name]["empty_genes"],"empty gene mismatch")
        block=pd.DataFrame(dict(study=m.study,experiment=m.experiment,library=name,scope=m.scope,
                               original_barcode=bc))
        block["local"]=block.original_barcode
        if m.study=="SRP173393":
            expected=name[-1]
            require(block.original_barcode.str.endswith("-"+expected).all(),"Denyer suffix mismatch")
            block["local"]=block.original_barcode.str[:16]+"-1"
        frames.append(block)
    cells=pd.concat(frames,ignore_index=True)
    joined=cells.merge(multi,on=groups,how="left",validate="one_to_one")
    joined["status"]=np.select([joined["size"].isna(),joined["size"]==1,joined["nunique"]>1],
                               ["unmatched","single","conflict"],default="multiple_same")
    original=pd.read_csv(PRIVATE/"links.csv",keep_default_na=False)
    require(joined[["library","original_barcode","status"]].equals(
            original[["library","original_barcode","status"]]),"independent match status differs")
    usable=joined.status.isin(["single","multiple_same"])
    require((joined.loc[usable,"first"]==original.loc[usable,"raw_annotations"].str.split("|",regex=False).str[0]).all(),
            "label disagreement")
    return labels,joined


def validate_support(labels,joined):
    sub=joined.loc[joined.scope!="exclude_perturbation"].copy()
    direct=pd.read_csv(out/"support_diagnostic.csv").set_index(["study","diagnostic"])
    diagnostics=[]
    for policy, allowed in [("single",["single"]),("single_plus_concordant",["single","multiple_same"])]:
        selected=sub.loc[sub.status.isin(allowed)]
        counts=pd.crosstab(selected.study,selected["first"])
        for study,line in counts.iterrows():
            reference=direct.loc[(study,policy)]
            require(line.sum()==reference["matched"] and
                    all(line.get(k,0)==reference[k] for k in SEVEN), "different support")
        for outer,inner,train in itertools.permutations(counts.index):
            support=counts.loc[train]
            low=[name for name in SEVEN if support.get(name,0)<10]
            diagnostics.append(dict(policy=policy,outer=outer,inner=inner,train=train,
                endodermis_outer=counts.loc[outer,"Endodermis"],
                outer_endo_below_draft_minimum=counts.loc[outer,"Endodermis"]<50,
                training_classes_below_10="|".join(low),minimum_train=min(support.get(k,0) for k in SEVEN)))
    pd.DataFrame(diagnostics).to_csv(out/"fold_feasibility.csv",index=False)
    # Reverse the join to quantify which source annotations were lost.
    # Summaries here count source records, including split BDR tags, not unique cells.
    audit=labels.merge(sub[["study","experiment","local","status"]],
                       how="left",on=["study","experiment","local"],validate="many_to_one")
    audit=audit[audit.experiment.isin(sub.experiment)]
    reverse=pd.crosstab([audit.study,audit.Celltype],audit.status.fillna("no_matrix_cell"))
    reverse["source_records"]=reverse.sum(axis=1)
    reverse["single_ratio"]=reverse["single"]/reverse.source_records
    reverse.to_csv(out/"label_retention.csv")
    counts=sub.groupby(["study","status","first"],dropna=False).size().reset_index(name="matrix_cells")
    counts.loc[counts.status=="conflict","first"]=""
    counts=counts.rename(columns={"first":"annotation"}).groupby(
        ["study","status","annotation"],dropna=False).matrix_cells.sum().reset_index()
    counts.to_csv(out/"matched_label_counts.csv",index=False)
    insufficient=any(x["outer_endo_below_draft_minimum"] or x["training_classes_below_10"]
                     for x in diagnostics if x["policy"]=="single")
    result=dict(file_count=len(pd.read_csv(out/"sources.csv")),raw_annotation_rows=len(labels),
        seven_literal_names=int(labels.Celltype.isin(SEVEN).sum()),
        raw_reference_endo=int((labels.Celltype=="Endodermis").sum()),
        matrix_cells=len(joined),wt_screened_before_qc=len(sub),
        excluded_matrix_cells=len(joined)-len(sub),matches=dict(Counter(sub.status)),
        conflicting_pairs_involving_endo=int(pd.read_csv(PRIVATE/"links.csv")
           .query("status=='conflict'").raw_annotations.str.contains("Endodermis").sum()),
        independent_match_check="consistent",protocol="preliminary",
        gate="BLOCKED" if insufficient else "REVIEW_REQUIRED")
    g.save_json(out/"verification.json",result)
    print(result)


if __name__=="__main__":
    validate_support(*rebuild())
