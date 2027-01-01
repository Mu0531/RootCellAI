"""Audit raw counts, label lineage and design feasibility for v1.2."""
import hashlib
import itertools
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from .scplantdb import ROOT, CFG, BASE, LOCAL, KEY, load, decide, check, digest
from .partitions import SEED, STUDIES, CLASSES, build, study_support

CACHE = ROOT/"data/interim/v12"
OUT = ROOT/"results/cohort_audit/v12"
SPLITS = ROOT/"artifacts/splits"
COHORT_DIR = ROOT/"results/cohort_audit"
PANEL = CFG/"suberin_genes.csv"
MAP = CFG/"cell_ontology_map.csv"


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+".part")
    if isinstance(value,pd.DataFrame):
        value.to_csv(temp,index=False,lineterminator="\n")
    else:
        if not isinstance(value,str):
            value = json.dumps(value,indent=2,allow_nan=False)+"\n"
        temp.write_text(value,encoding="utf8",newline="\n")
    os.replace(temp,path)


def read(path):
    return pd.read_csv(path,keep_default_na=False)


def manifest():
    inputs = []
    def add(path, expected=None, size=None):
        actual = digest(path)
        check((not expected or actual==expected) and (not size or path.stat().st_size==size),
              f"Changed input: {path}")
        inputs.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=actual))
    add(CFG/"datasets.yaml")
    current = json.loads((CFG/"datasets.yaml").read_text(encoding="utf8"))["analysis"]
    check(current["study_order"]==STUDIES and current["excluded_no_wt"]==["SRP330542"] and
          current["count_layer"]=="raw/X" and current["label"]=="obs/Celltype" and
          current["id"]=="obs/_index" and current["genes"]=="raw/var/_index","Analysis manifest")
    add(MAP,"a5ef2af0dd76d8ffdb7d0b3c35cd115979f32a120df1f3c8c5d00f308844e60b")
    add(PANEL,"6c4a8b99bb5a5bacf42ac114def144cb77fb521a8a0519872862436c384777ac")
    add(CFG/"agi_exports.csv","526a1de4916b664416aa8296c5ce27f4c0b12220dec54fb27334cc434644f607")
    add(LOCAL/"feature_ids.csv","e907f5504672b50db4c781fcdec3d86fec921c730cec0c5f71fa7ac896a6b4da")
    add(COHORT_DIR/"run_map.csv","0682db9aeb6bfdc335049b78cf9ce75ecf4be69133b3acc19da28ad2ebfd51df")
    add(COHORT_DIR/"focus/sources.csv","862503aa01c561bae77f7a39cdcf799f84640481951d58f8fa0706e6a25ea066")
    old = json.loads((COHORT_DIR/"scplantdb/audit.json").read_text(encoding="utf8"))
    for name in ("scplantdb_sources.csv","scplantdb_libraries.csv","scplantdb_reference.csv"):
        add(CFG/name,old["inputs"][name])
    for r in read(CFG/"agi_exports.csv").itertuples():
        add(CACHE/r.file,r.sha256,r.bytes)
    for r in read(CFG/"scplantdb_reference.csv").itertuples():
        add(LOCAL/r.file,r.sha256,r.bytes)
    receipts = read(COHORT_DIR/"focus/sources.csv").set_index("local_name")
    for r in read(CFG/"scplantdb_sources.csv").itertuples():
        name = r.study+".h5ad.gz"
        rec = receipts.loc[name]
        check(rec.url==r.url and rec.h5ad_uncompressed_sha256==r.h5ad_sha256,r.study)
        add(BASE/name,rec.sha256,rec.bytes)
        add(BASE/(r.study+".h5ad"),r.h5ad_sha256)
        add(LOCAL/(r.study+".csv"),r.obs_sha256)
        add(LOCAL/(r.study+".genes.txt"),r.genes_sha256)
    write(OUT/"inputs.csv",pd.DataFrame(inputs))


def labels_and_features():
    mapping = read(MAP)
    check(set(mapping.canonical_label)==set(CLASSES+[""]) and
          (mapping.decision == np.where(mapping.canonical_label=="","outside_closed_set","include")).all(),
          "Unexpected mapping")
    x, studies, genes = load(MAP)
    check(studies==STUDIES and len(x)==88520,"Unexpected cohort")
    x = decide(x)
    kept = x[x.outcome.str.startswith("kept_")]
    check(len(kept)==60324 and not kept.duplicated(KEY).any() and
          (x.outcome=="label_conflict").sum()==316 and
          (x.outcome=="redundant_copy").sum()==13116 and
          x.loc[x.outcome=="kept_pair","ident"].str.endswith("-2").all(),"Representative audit")
    features = read(LOCAL/"feature_ids.csv")
    check(features.h5ad_id.tolist()==genes and features.gtf_id.is_unique,"Gene reference mismatch")
    features.insert(0,"h5ad_col0",np.arange(len(genes)))
    valid = features.h5ad_id.str.fullmatch(r"AT[1-5MC]G[0-9]{5}")
    check(valid.eq(features.id_class=="AGI").all() and
          features.id_class.value_counts().to_dict()=={"AGI":32241,"AthLNC":21430,"ChrM_suffix":7},
          "Unexpected gene axis")
    agi = features[valid].copy()
    agi.insert(0,"agi_col0",np.arange(len(agi)))
    write(CFG/"agi_features.csv",agi[["agi_col0","h5ad_col0","h5ad_id"]])
    gaps = features[~valid][["h5ad_col0","h5ad_id","id_class"]]
    write(CFG/"excluded_features.csv",gaps.rename(columns={"id_class":"reason"}))
    panel = read(PANEL)
    cols = pd.Index(agi.h5ad_id).get_indexer(panel.agi)
    check(len(set(cols))==6 and min(cols)>=0, "Suberin panel lookup")
    return x, panel.symbol.tolist(), cols


def provenance(x):
    libs = x[["study","sample","SRX","physical_library","role","reporter","ACE","Condition"]].drop_duplicates()
    runs = read(COHORT_DIR/"run_map.csv")
    check(libs.SRX.is_unique and runs.run.is_unique, "Ambiguous sample or run")
    for k in ["experiment","biosample","alias"]:
        check(runs.groupby(k).study.nunique().max()==1, f"Cross-study {k}")
    table = libs.merge(runs,how="left",left_on=["study","SRX","sample"],
                       right_on=["study","experiment","alias"],validate="1:m")
    active = table[table.role!="exclude"]
    check(table.run.notna().all() and len(active)==19 and active.SRX.nunique()==9 and
          active.biosample.nunique()==9 and active.physical_library.nunique()==9,"Run coverage")
    write(OUT/"runs.csv",table.drop(columns=["experiment","alias"]))


def incl(x):
    return x.outcome.str.startswith("kept_")


def quality(n, umi):
    return (n>=200) & (umi>0)


def counts(x, markers, cols):
    rows = []
    for s in STUDIES:
        meta = read(CACHE/(s+".csv"))
        frame = x[x.study==s]
        check(set(meta.Cell)==set(frame.Cell),f"{s} unmatched IDs")
        z = meta.merge(frame,on="Cell",validate="1:1",suffixes=("_export",""))
        check(z.Cell.equals(meta.Cell) and z.source_label_export.eq(z.Celltype).all() and
              z.raw_umi.eq(z.nCount_RNA).all() and z.raw_genes.eq(z.nFeature_RNA).all(),
              f"{s} label or raw count mismatch")
        z["stable_id"] = z[KEY].agg("|".join,axis=1)
        z["stop"] = z.agi_n.cumsum()
        z["start"] = z.stop-z.agi_n
        check(z.stop.iloc[-1]*8==(CACHE/(s+".bin")).stat().st_size, f"{s} sparse array length")
        rows.append(z)
    allrows = pd.concat(rows,ignore_index=True)
    kept = allrows[incl(allrows)].copy().reset_index(drop=True)
    check(kept.stable_id.is_unique,"Repeated representative")
    screen(kept,markers,cols)
    good = quality(kept.agi_n,kept.agi_umi)
    kept["population"] = np.select([~good, kept.canonical_label.eq("")],
                                    ["qc_failed","outside_closed_set"],default="closed")
    kept["panel_hits"] = kept[markers].gt(0).sum(axis=1)
    audit = allrows[["study","Cell","stable_id","Celltype","canonical_label","outcome"]].merge(
        kept[["study","Cell","agi_n","agi_umi","population","panel_hits"]],how="left",
        on=["study","Cell"],validate="1:1")
    audit["population"] = audit.population.fillna(audit.outcome)
    for k in ["agi_n","agi_umi","panel_hits"]:
        audit[k] = audit[k].astype("Int64")
    write(CACHE/"dispositions.csv",audit)
    write(OUT/"exclusions.csv",audit.groupby(["study","population","Celltype"]).size().rename("n").reset_index())
    return kept


def screen(df, markers, cols):
    """Confirm the R totals, then screen the AGI counts using a 64-block heuristic."""
    data = {s:np.memmap(CACHE/(s+".bin"),dtype="<i4",mode="r").reshape(-1,2) for s in STUDIES}
    def vec(i):
        s,lo,hi = offsets[i]
        return data[s][lo:hi]
    offsets = list(df[["study","start","stop"]].itertuples(index=False,name=None))
    raw = df[markers].to_numpy()
    signatures = np.zeros((len(df),64),dtype=np.uint64)
    random = np.random.default_rng(SEED).integers(1,2**63,size=32241,dtype=np.uint64)
    exact, barcodes = defaultdict(list),defaultdict(list)
    hist = {}
    for s in STUDIES:
        hist[s] = np.zeros(32241,dtype=np.int64)
    dense = np.zeros(32241,dtype="<i4")
    for i,row in enumerate(df.itertuples()):
        a = vec(i)
        j,v = a[:,0],a[:,1]
        check(len(j)==row.agi_n and ((j>=0)&(j<32241)&(v>0)).all(),f"Bad sparse row {i}")
        dense[j] = v
        check(int(dense.sum())==row.agi_umi and np.count_nonzero(dense)==row.agi_n and
              np.array_equal(dense[cols],raw[i]), f"Recount mismatch {i}")
        hist[row.study][j] += 1
        exact[hashlib.sha256(dense).digest()].append(i)
        barcodes[row.full_barcode.split("-")[0]].append(i)
        dense[j] = 0
        np.add.at(signatures[i],j%64,random[j]*v.astype(np.uint64))
    def pairs(groups):
        return {p for members in groups.values() for p in itertools.combinations(members,2)}
    same, shared = pairs(exact),pairs(barcodes)
    proposed = set()
    for col in signatures.T:
        idx = np.argsort(col)
        vals = col[idx]
        for i in np.flatnonzero((vals[1:]==vals[:-1]) & (vals[1:]!=0)):
            j = i+1
            while j<len(vals) and vals[j]==vals[i]:
                proposed.add(tuple(sorted((int(idx[i]),int(idx[j])))))
                j+=1
    candidates = shared | proposed | same
    flagged, max_score = [], 0.
    for a,b in sorted(candidates):
        left,right = vec(a),vec(b)
        dense[left[:,0]] = left[:,1]
        common = int(np.minimum(dense[right[:,0]],right[:,1]).sum())
        dense[left[:,0]] = 0
        total = int(left[:,1].sum()+right[:,1].sum())-common
        score = common/total if total else 1.
        max_score = max(max_score,score)
        if score>=.95:
            flagged.append((df.stable_id[a],df.stable_id[b],score))
    write(CACHE/"duplicate_alerts.csv",pd.DataFrame(flagged,columns=["id1","id2","weighted_jaccard"]))
    write(OUT/"duplicate_screen.json",dict(cells=len(df),features=32241,exact_pairs=len(same),
          barcode_core_candidates=len(shared),block_candidates=len(proposed),unique_candidates=len(candidates),
          maximum_weighted_jaccard=max_score,pairs_ge_095=len(flagged),screening_only=True,
          zero_columns_pre_qc={s:int((h==0).sum()) for s,h in hist.items()}))
    check(not flagged and not same,"Review duplicate alerts before splitting")

def summarize(x, kept, markers):
    closed = kept[kept.population=="closed"].set_index("stable_id")
    outside = kept[kept.population=="outside_closed_set"]
    flow = []
    counts = study_support(closed)
    write(OUT/"classes.csv",counts.rename_axis(None,axis=1).reset_index())
    write(OUT/"class_fractions.csv",counts.div(counts.sum(axis=1),axis=0).reset_index())
    for s in STUDIES:
        df = x[x.study==s]
        sub = kept[kept.study==s]
        unique = len(df.drop_duplicates(KEY))
        wt = len(df[df.role!="exclude"].drop_duplicates(KEY))
        usable = sub.population.ne("qc_failed").sum()
        flow.append(dict(study=s,h5ad_rows=len(df),source_unique_keys=unique,wt_background_keys=wt,
                    conflict_keys=int(df.outcome.eq("label_conflict").sum()//2),
                    excluded_library_rows=int(df.outcome.eq("excluded_library").sum()),
                    redundant_rows=int(df.outcome.eq("redundant_copy").sum()),
                    matched_retained=len(sub),qc_failed=len(sub)-usable,qc_pass=usable,
                    closed=counts.loc[s].sum(),outside_closed=usable-counts.loc[s].sum(),
                    min_agi_genes=sub.agi_n.min(),min_agi_umi=sub.agi_umi.min(),accepted="NA"))
    write(OUT/"flow.csv",pd.DataFrame(flow))
    endo = closed[closed.canonical_label=="Endodermis"]
    hits = endo.groupby("study")[markers].agg(lambda v:(v>0).sum())
    bins = pd.crosstab(endo.study,endo.panel_hits).reindex(columns=range(7),fill_value=0)
    write(OUT/"panel.csv",hits.join(bins.add_prefix("detected_")).reset_index())
    results = []
    primary_supported = False
    for k in (2,1):
        g = endo.panel_hits.ge(k).groupby(endo.study)
        positives, negatives = g.sum(),g.size()-g.sum()
        ok = (positives>=50)&(negatives>=50)
        if k == 2:
            primary_supported = ok.sum()>=3
        for s in STUDIES:
            results.append(dict(min_detected=k,study=s,positive=positives[s],negative=negatives[s],
                                supported=ok[s],supported_studies=ok.sum(),comparison_eligible=primary_supported and ok.sum()>=3))
    write(OUT/"subgroup.csv",pd.DataFrame(results))
    print(pd.DataFrame(flow).to_string(index=False))
    print(pd.DataFrame(results).to_string(index=False))
    return closed,outside


def available():
    if os.name=="nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("size",ctypes.c_uint32),("load",ctypes.c_uint32),
                        ("total",ctypes.c_uint64),("avail",ctypes.c_uint64),("other",ctypes.c_uint64*5)]
        mem = Memory()
        mem.size = ctypes.sizeof(mem)
        check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)), "Cannot read system memory")
        return mem.avail
    from pathlib import Path
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise RuntimeError("Cannot read system memory")


def require_memory():
    free = available()
    check(free >= 2*1024**3,f"Dispatch paused. Only {free} bytes available.")


def run():
    require_memory()
    manifest()
    require_memory()
    x, markers, cols = labels_and_features()
    provenance(x)
    require_memory()
    cells = counts(x,markers,cols)
    closed, outside = summarize(x,cells,markers)
    require_memory()
    outer, inner, folds, composition, dist = build(closed)
    write(OUT/"folds.csv",folds)
    write(OUT/"composition.csv",composition)
    write(OUT/"training_sizes.csv",dist)
    write(SPLITS/"outer.csv",outer)
    write(SPLITS/"inner.csv",inner)
    write(SPLITS/"outside.csv",outside[["stable_id","study"]].sort_values("stable_id"))
    hashes = "".join(f"{digest(SPLITS/name)}  {name}\n" for name in ("outer.csv","inner.csv","outside.csv"))
    write(SPLITS/"SHA256SUMS",hashes)
    write(OUT/"split_SHA256SUMS",hashes)
    targets = [OUT/name for name in ("inputs.csv","runs.csv","duplicate_screen.json","flow.csv",
               "exclusions.csv","classes.csv","class_fractions.csv","panel.csv","subgroup.csv",
               "folds.csv","composition.csv","training_sizes.csv","split_SHA256SUMS")]
    targets += [CACHE/"dispositions.csv",CACHE/"duplicate_alerts.csv",MAP,PANEL,CFG/"agi_features.csv",
                CFG/"excluded_features.csv",SPLITS/"SHA256SUMS"]
    info = dict(protocol="v1.2",stage="Cohort input validation",seed=SEED,studies=STUDIES,
                class_order=CLASSES,closed=len(closed),outside=len(outside),folds=len(folds),
                training_minimum=int(folds[["train_"+c for c in CLASSES]].min().min()),
                sha256={f.relative_to(ROOT).as_posix():digest(f) for f in targets})
    write(OUT/"preflight.json",info)
    print("Data checks completed. No training or gate approval.",info["training_minimum"])
