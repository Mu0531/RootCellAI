"""Audit the scPlantDB cohort. Use authenticated H5AD exports without cross-source joins."""
import gzip
import hashlib
import itertools
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs"
BASE = ROOT / "data/interim/focus"
LOCAL = ROOT / "data/interim/scplantdb"
OUT = ROOT / "results/cohort_audit/scplantdb"
CORE = ["Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Root hair", "Stele"]
KEY = ["study", "SRX", "physical_library", "full_barcode"]
BDR = "SRP235541"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


HISTORICAL_MAP = ROOT / "artifacts/registration/initial-ontology.csv"

def load(mapping=HISTORICAL_MAP):
    files = pd.read_csv(CFG / "scplantdb_sources.csv")
    libraries = pd.read_csv(CFG / "scplantdb_libraries.csv", keep_default_na=False)
    annotation = pd.read_csv(mapping, keep_default_na=False)
    check(files.study.is_unique and set(files.study) == set(libraries.study), "Study manifest mismatch")
    active = files.loc[files.scope == "candidate", "study"].tolist()
    check(set(active) == set(annotation.study) and "SRP330542" not in active, "Unexpected cohort")
    check(libraries.role.isin(["WT","reporter","exclude"]).all(), "Unexpected library scope")
    check(libraries.loc[~libraries.study.isin(active),"role"].eq("exclude").all(), "Excluded study leak")
    for source in pd.read_csv(CFG / "scplantdb_reference.csv").itertuples():
        if source.file in ["annotation.tail","markers.csv.gz"]:
            check(digest(LOCAL / source.file) == source.sha256, "Reference mismatch")
    paths = pd.read_csv(LOCAL / "markers.csv.gz", usecols=["dataset","clusterName","celltype_id"])
    refs = set(paths.drop_duplicates()[["dataset","clusterName","celltype_id"]].itertuples(index=False,name=None))
    check(all((a.study,a.source_label,a.reference) in refs for a in annotation.itertuples()), "Label provenance")
    check(annotation.library.eq("*").all() and annotation.label_source.eq("scPlantDB obs/Celltype").all(),
          "Unexpected mapping scope")
    if mapping == HISTORICAL_MAP:
        check(set(annotation.canonical_label) == set(CORE+[""]) and
          (annotation.decision == np.where(annotation.canonical_label=="","proposed_exclude","proposed_include")).all(),
          "Only proposed decisions accepted for this audit")
    frames, genes = [], None
    for f in files.itertuples():
        meta, gene_file = LOCAL/(f.study+".csv"), LOCAL/(f.study+".genes.txt")
        check(digest(BASE/(f.study+".h5ad")) == f.h5ad_sha256 and digest(meta) == f.obs_sha256
              and digest(gene_file) == f.genes_sha256, "Input or derived cache changed: "+f.study)
        ids = gene_file.read_text(encoding="utf8").splitlines()
        check(len(ids) == len(set(ids)) and (genes is None or ids == genes), "Feature axis mismatch")
        genes = ids
        t = pd.read_csv(meta, keep_default_na=False).rename(columns={"Orig.ident":"ident","Dataset":"study"})
        t["row0"] = np.arange(len(t))
        check(t.study.eq(f.study).all() and t.Cell.is_unique and t.Tissue.eq("Root tip").all()
              and t.Condition.eq("Normal").all() and t.Organ.eq("Root").all(), "Metadata mismatch")
        t["full_barcode"] = t.Cell.str.split("@@_").str[1]
        check(t.ident.str.cat(t.full_barcode, sep="@@_").eq(t.Cell).all(), "Cell prefix")
        check(t.full_barcode.str.fullmatch("[ACGT]{16}-[0-9]+").all(), "Malformed barcode")
        frames.append(t)
    all_rows = pd.concat(frames, ignore_index=True)
    check(set(all_rows.ident)==set(libraries.ident), "Library coverage")
    data = all_rows.merge(libraries, on=["study","ident"], how="left", validate="m:1")
    check(data.Genotype.eq(data.genotype).all() and data.ident.str.split("-").str[0].eq(data.SRX).all(),
          "Sample discrepancy")
    bdr = data[data.study==BDR]
    check(bdr.ident.str.rsplit("-",n=1).str[0].eq(bdr.SRX+"-"+bdr.physical_library).all(),
          "BDR physical library mismatch")
    if mapping == HISTORICAL_MAP:
        data.groupby(["study","sample","ident","Genotype","Tissue","ACE","Condition","role","reporter"],
                     dropna=False).agg(rows=("Cell","size"),labels=("Celltype","nunique"),
                     endodermis=("Celltype",lambda v:v.eq("Root endodermis").sum()),
                     LRC=("Celltype",lambda v:v.eq("Lateral root cap").sum())).to_csv(OUT/"libraries.csv")
        pd.crosstab(data.Celltype, data.ident).to_csv(OUT/"library_labels.csv")
    x = data[data.study.isin(active)].merge(annotation, how="left", left_on=["study","Celltype"],
                                            right_on=["study","source_label"], validate="m:1")
    check(x.source_label.notna().all() and len(x[["study","source_label"]].drop_duplicates())==len(annotation),
          "Unmapped or stale label")
    return x, active, genes


def feature_audit(genes):
    gene_pattern = re.compile(r"AT[1-5MC]G[0-9]{5}")
    records = {}
    with zipfile.ZipFile(LOCAL/"annotation.tail") as ref:
        meta = json.loads(ref.read("arabidopsisLncRNA/reference.json"))
        with ref.open("arabidopsisLncRNA/genes/genes.gtf.gz") as member, gzip.GzipFile(fileobj=member) as gtf:
            for line in gtf:
                fields = line.decode().rstrip().split("\t")
                if len(fields)<9 or fields[2]!="gene":
                    continue
                info = dict(re.findall(r'(\w+) "([^"]+)"',fields[8]))
                raw = info["gene_id"]
                key = re.sub(r"^(ATMG[0-9]{5})_([0-9]+)$",r"\1-\2",raw)
                check(key not in records, "Ambiguous reference ID")
                kind = "AGI" if gene_pattern.fullmatch(key) else "AthLNC" if re.fullmatch(r"AthLNC\d+",key) else "ChrM_suffix"
                check(kind!="ChrM_suffix" or raw!=key, "Unexpected ID")
                records[key] = (raw,fields[0],kind,info["gene_biotype"],info.get("gene_name",""))
    check(set(records)==set(genes), "Reference and H5AD differ")
    table = pd.DataFrame([records[k] for k in genes], index=genes,
                         columns=["gtf_id","chromosome","id_class","biotype","symbol"])
    table.index.name = "h5ad_id"
    table.to_csv(LOCAL/"feature_ids.csv")
    pd.crosstab(table.id_class,table.biotype,margins=True).to_csv(OUT/"biotypes.csv")
    hits = table[table.apply(lambda c:c.str.contains(
        r"GFP|YFP|CFP|BFP|RFP|mCherry|tdTomato|DsRed|transpos|retrotrans|^AT[1-5]TE|^TE$",case=False)).any(axis=1)]
    hits.to_csv(OUT/"feature_name_hits.csv")
    return dict(reference=meta, features=len(table),agi=int(table.id_class.eq("AGI").sum()),
                suffix_ids=table[table.id_class=="ChrM_suffix"].index.tolist(), name_hits=hits.index.tolist())


def decide(x):
    """Conflicts take precedence over UMI, even when the two labels share a parent."""
    x = x.copy()
    keys = x.groupby(KEY,sort=False)
    size = keys.Cell.transform("size")
    conflict = keys.Celltype.transform("nunique")>1
    check(size.max()<=2 and x.loc[size>1,"study"].eq(BDR).all(), "Unexpected duplicate key")
    check(not x.duplicated(KEY+["ident"]).any(), "Repeated record in one copy")
    order = x.sort_values(["nCount_RNA","ident"], ascending=[False,True])
    loser = order.duplicated(KEY).reindex(x.index)
    x["outcome"] = np.select([x.role.eq("exclude"),conflict,loser,size.eq(2)],
                              ["excluded_library","label_conflict","redundant_copy","kept_pair"],default="kept_single")
    return x


def duplicates(x):
    b = x[x.study==BDR].sort_values("row0")
    check(np.array_equal(b.row0, np.arange(len(b))), "BDR row order")
    ptr = np.r_[0,b.nFeature_RNA.to_numpy(np.int64).cumsum()]
    binary = BASE/"BDR_counts.bin"
    check(digest(binary)=="58bb936a4b690d785179c7b890787bf1111886c515d84353aa5ff6e9f9cd5720",
          "BDR raw/X cache changed")
    arr = np.memmap(binary,dtype="<i4",mode="r").reshape(-1,2)
    check(ptr[-1]==len(arr) and np.array_equal(np.add.reduceat(arr[:,1],ptr[:-1]),b.nCount_RNA),
          "BDR totals or row order")
    def vector(k):
        row = arr[ptr[k]:ptr[k+1]]
        return row[np.argsort(row[:,0])]
    pair = b[b.ident.str.endswith("-1")].merge(b[b.ident.str.endswith("-2")],on=KEY,suffixes=("1","2"),validate="1:1")
    check(2*len(pair)==b.duplicated(KEY,keep=False).sum(), "Unpaired BDR duplicates")
    pair["identical"] = [np.array_equal(vector(i),vector(j)) for i,j in zip(pair.row01,pair.row02)]
    pair["conflict"] = pair.Celltype1!=pair.Celltype2
    pair["tie"] = pair.nCount_RNA1==pair.nCount_RNA2
    pair["take1"] = pair.outcome1=="kept_pair"
    pair["take2"] = pair.outcome2=="kept_pair"
    check(((pair.take1 ^ pair.take2)==~pair.conflict).all() and
          (pair.take1==(~pair.conflict & (pair.nCount_RNA1>=pair.nCount_RNA2))).all(), "BDR decision error")
    stats = pair.groupby("physical_library").agg(pairs=("identical","size"),identical=("identical","sum"),
        conflicts=("conflict","sum"),umi_ties=("tie","sum"),kept_1=("take1","sum"),kept_2=("take2","sum"))
    stats["singletons"] = b[b.outcome=="kept_single"].groupby("physical_library").size().reindex(stats.index,fill_value=0)
    stats["retained"] = stats.kept_1+stats.kept_2+stats.singletons
    stats.loc["total"] = stats.sum()
    stats.to_csv(OUT/"dedup.csv")
    pair[KEY+["Cell1","Cell2","Celltype1","Celltype2","nCount_RNA1","nCount_RNA2","identical",
              "conflict","tie","take1","take2"]].to_csv(LOCAL/"pairs.csv",index=False)
    return stats.loc["total"].to_dict()


def enumerate_lodo(counts):
    """Only group sizes are examined. No predictive outcomes or cell split files."""
    rows = []
    for outer, inner in itertools.permutations(counts.index, 2):
        train = counts.drop([outer,inner])
        row = dict(outer=outer, inner=inner, train="|".join(train.index))
        for part, values in (("train",train.sum()), ("outer_train",counts.drop(outer).sum()),
                             ("validation",counts.loc[inner]), ("outer_held",counts.loc[outer])):
            row.update({part+"_"+k:int(values[k]) for k in CORE})
            row[part+"_minimum"] = int(values.min())
            row[part+"_zero"] = "|".join(k for k in CORE if values[k]==0)
            row[part+"_1to9"] = "|".join(k for k in CORE if 0<values[k]<10)
        row["outer_endo_below_50"] = counts.loc[outer,"Endodermis"]<50
        rows.append(row)
    return pd.DataFrame(rows)


def support(x, studies):
    raw_labels = sorted(x.Celltype.unique())
    def raw(df):
        return pd.crosstab(df.Celltype,df.study).reindex(index=raw_labels,columns=studies,fill_value=0)
    def core(df):
        return pd.crosstab(df.study,df.canonical_label).reindex(index=studies,columns=CORE,fill_value=0)
    raw(x).to_csv(OUT/"raw_all.csv")
    kept = x[x.outcome.str.startswith("kept_")]
    check(not kept.duplicated(KEY).any(), "Double counting")
    x[KEY+["Cell","row0","ident","Celltype","role","outcome","nCount_RNA","canonical_label"]].to_csv(
        LOCAL/"decisions.csv",index=False)
    flow = pd.crosstab(x.study,x.outcome).reindex(studies)
    flow.insert(0,"source",x.groupby("study").size())
    reports, details, fold_tables = [], [], []
    for policy, rows in (("with_reporters",kept),("without_reporters",kept[kept.role=="WT"])):
        raw(rows).to_csv(OUT/("raw_"+policy+".csv"))
        total = rows.groupby("study").size().reindex(studies,fill_value=0)
        flow[policy] = total
        for mapping, subset in (("proposed",rows), ("nonhair_only",rows[rows.Celltype!="Root epidermis"])):
            counts = core(subset)
            # An excluded study is not an all-zero held-out study.
            counts = counts.loc[total>0]
            folds = enumerate_lodo(counts)
            folds.insert(0,"mapping",mapping)
            folds.insert(0,"policy",policy)
            fold_tables.append(folds)
            reports.append(dict(policy=policy, mapping=mapping, K=len(counts), cells=int(total.sum()),
                core_cells=int(counts.values.sum()), supported_studies_min=int((counts>0).sum().min()),
                minimum_endo=int(counts.Endodermis.min()), combinations=len(folds),
                train_minimum=int(folds.train_minimum.min()), missing_train=int((folds.train_minimum==0).sum()),
                under10_train=int((folds.train_minimum<10).sum()), missing_validation=int((folds.validation_minimum==0).sum()),
                missing_outer=int((counts.min(axis=1)==0).sum())))
            if mapping=="proposed":
                flow[policy+"_core"] = counts.sum(axis=1).reindex(studies,fill_value=0)
                check((flow[policy+"_core"]<=total).all(), "Cohort imbalance")
                counts.to_csv(OUT/("core_"+policy+".csv"))
            for study in counts.index:
                details.append(dict(policy=policy, mapping=mapping, study=study,
                    cells=int(total[study]), core_cells=int(counts.loc[study].sum()), **counts.loc[study].to_dict()))
    flow.to_csv(OUT/"attrition.csv")
    pd.DataFrame(details).to_csv(OUT/"core_scenarios.csv",index=False)
    pd.concat(fold_tables,ignore_index=True).to_csv(OUT/"nested_lodo.csv",index=False)
    summary = pd.DataFrame(reports)
    summary.to_csv(OUT/"fold_summary.csv",index=False)
    print(summary.to_string(index=False))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    x, studies, genes = load()
    x = decide(x)
    stats = duplicates(x)
    features = feature_audit(genes)
    support(x, studies)
    info = dict(gate="BLOCKED",protocol="preliminary",frozen=False,source="scPlantDB raw/X + obs/Celltype",
                studies=studies,feature_audit=features,BDR=stats,
                inputs={name:digest(HISTORICAL_MAP if name=="cell_ontology_map.csv" else CFG/name) for name in ["scplantdb_sources.csv","scplantdb_libraries.csv","scplantdb_reference.csv",
                                                               "cell_ontology_map.csv"]})
    (OUT/"audit.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print("Historical sample mapping only. Use audit for the current protocol.")


if __name__ == "__main__":
    run()
