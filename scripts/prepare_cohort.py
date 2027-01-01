"""Rebuild sparse exports and compare them with the archived cohort fingerprints."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from fetch_counts import ROOT, digest, log

CFG = ROOT / "configs"
OUT = ROOT / "data/processed"
KEY = ["study", "SRX", "physical_library", "full_barcode"]
EXPECTED = "31e251df6575cd5b2725c5a6ab62aa2fbed00883de1abefe123983c493d74c6a"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def table(name):
    return pd.read_csv(CFG / (name + ".csv"), keep_default_na=False)


def extract(study, source, genes, panel, expected):
    src = ROOT / "data/raw" / (study + ".h5ad")
    check(digest(src) == source.h5ad_sha256, "Wrong matrix: " + study)
    dst = OUT / (study + ".bin")
    scratch = dst.with_suffix(".bin.part")
    with h5py.File(src) as f:
        x = f["raw/X"]
        obs = f["obs"]
        gene_names = f["raw/var/_index"].asstr()[:]
        select = genes.h5ad_col0.to_numpy()
        check(len(select) == 32241 and np.array_equal(gene_names[select], genes.h5ad_id),
              "AGI feature order")
        agi = np.full(len(gene_names), -1, dtype="i4")
        agi[select] = np.arange(len(select))
        ref = pd.Index(gene_names).get_indexer(panel.agi)
        check((ref >= 0).all(), "Missing panel")
        starts = x["indptr"][:].astype(np.int64)
        meta = pd.DataFrame({k: obs[k].asstr()[:] for k in
                             ["_index", "Orig.ident", "Celltype", "Genotype", "Dataset",
                              "Condition", "Tissue", "Organ"]})
        meta = meta.rename(columns={"_index": "Cell", "Orig.ident": "ident", "Dataset": "study"})
        meta["nCount_RNA"] = obs["nCount_RNA"][:]
        check(meta.Cell.is_unique and meta.study.eq(study).all() and meta.Condition.eq("Normal").all()
              and meta.Organ.eq("Root").all() and meta.Tissue.eq("Root tip").all(), "Metadata")
        check(x.attrs["encoding-type"] == "csr_matrix" and starts[0] == 0
              and tuple(x.attrs["shape"]) == (len(meta), len(gene_names))
              and np.array_equal(np.diff(starts), obs["nFeature_RNA"][:])
              and (np.diff(starts) > 0).all(), "CSR structure")
        sums = np.empty((len(meta), 8), dtype=np.int64)
        with scratch.open("wb") as output:
            for i in range(0, len(meta), 512):
                stop = min(i + 512, len(meta))
                sl = slice(starts[i], starts[stop])
                j = x["indices"][sl]
                v = x["data"][sl]
                offsets = starts[i:stop] - starts[i]
                check(j.min() >= 0 and j.max() < len(agi) and v.min() > 0 and v.max() < 2**31
                      and (v == np.floor(v)).all(), "Invalid count")
                v = v.astype("<i4")
                def total(a):
                    return np.add.reduceat(a, offsets, dtype=np.int64)
                check(np.array_equal(total(v), meta.nCount_RNA.to_numpy()[i:stop]), "UMI total")
                cols = agi[j]
                keep = cols >= 0
                sums[i:stop, 0] = total(keep)
                sums[i:stop, 1] = total(keep * v)
                for m, pos in enumerate(ref):
                    sums[i:stop, m+2] = total((j == pos) * v)
                np.column_stack((cols[keep], v[keep])).astype("<i4", copy=False).tofile(output)
    check(scratch.stat().st_size == int(expected.bytes) and digest(scratch) == expected.sha256,
          "Sparse export hash mismatch: " + study)
    scratch.replace(dst)
    meta["agi_n"], meta["agi_umi"] = sums[:, 0], sums[:, 1]
    meta["panel_hits"] = (sums[:, 2:] > 0).sum(axis=1)
    meta["start"] = meta.agi_n.cumsum() - meta.agi_n
    log("verified sparse export", study, len(meta), dst.stat().st_size)
    return meta


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    genes, panel = table("agi_features"), table("suberin_genes")
    files = table("scplantdb_sources").query("scope == 'candidate'")
    exports = table("agi_exports").set_index("file")
    frames = [extract(row.study, row, genes, panel, exports.loc[row.study + ".bin"])
              for row in files.itertuples()]
    rows = pd.concat(frames, ignore_index=True)
    rows["full_barcode"] = rows.Cell.str.split("@@_").str[1]
    check(rows.Cell.eq(rows.ident + "@@_" + rows.full_barcode).all()
          and rows.full_barcode.str.fullmatch("[ACGT]{16}-[0-9]+").all(), "Malformed cell ID")
    rows = rows.merge(table("scplantdb_libraries"), on=["study", "ident"], how="left", validate="m:1")
    check(rows.role.isin(["WT", "reporter", "exclude"]).all()
          and rows.Genotype.eq(rows.genotype).all(), "Library mismatch")
    rows = rows.merge(table("cell_ontology_map"), left_on=["study","Celltype"],
                      right_on=["study","source_label"], how="left", validate="m:1")
    check(rows.canonical_label.notna().all(), "Unmapped labels")
    groups = rows.groupby(KEY, sort=False)
    size = groups.Cell.transform("size")
    check(size.max() <= 2 and rows.loc[size > 1, "study"].eq("SRP235541").all(), "Duplicate ID")
    conflict = groups.Celltype.transform("nunique") > 1
    loser = rows.sort_values(["nCount_RNA", "ident"], ascending=[False, True]).duplicated(KEY).reindex(rows.index)
    rows["outcome"] = np.select([rows.role.eq("exclude"), conflict, loser, size.eq(2)],
                                ["excluded_library", "label_conflict", "redundant_copy", "kept_pair"],
                                default="kept_single")
    rows["stable_id"] = rows[KEY].agg("|".join, axis=1)
    valid = rows.outcome.str.startswith("kept_")
    rows["population"] = np.select([~valid, (rows.agi_n < 200) | (rows.agi_umi <= 0),
                                    rows.canonical_label.eq("")],
                                   [rows.outcome, "qc_failed", "outside_closed_set"], default="closed")
    audit = rows[["study","Cell","stable_id","Celltype","canonical_label","outcome",
                  "agi_n","agi_umi","population","panel_hits"]].copy()
    for k in ["agi_n","agi_umi","panel_hits"]:
        audit[k] = rows[k].where(valid).astype("Int64")
    tmp = OUT / "dispositions.csv.part"
    audit.to_csv(tmp, index=False, lineterminator="\n")
    log("disposition digest", digest(tmp))
    check(digest(tmp) == EXPECTED, "Cell dispositions differ from baseline")
    tmp.replace(OUT / "dispositions.csv")
    closed = rows.loc[rows.population.eq("closed")].sort_values("stable_id")
    outside = rows.loc[rows.population.eq("outside_closed_set")]
    check(len(closed) == 52384 and len(outside) == 7940 and rows.loc[valid, "stable_id"].is_unique,
          "Cohort mismatch")
    ref = table("reference_classes").set_index("study")
    counts = pd.crosstab(closed.study, closed.canonical_label).reindex_like(ref)
    check(np.array_equal(ref.values, counts.values), "Tissue counts")
    outside_bytes = outside[["stable_id","study"]].sort_values("stable_id").to_csv(
        index=False, lineterminator="\n").encode()
    check(hashlib.sha256(outside_bytes).hexdigest() ==
          "941f9dbf6ee9a80ff32953fd7e315c6deb6b0eca22c4e9b203794aac70058947", "Outside IDs")
    cells = OUT / "closed.csv"
    tmp = cells.with_suffix(".csv.part")
    closed[["stable_id","study","canonical_label","start","agi_n","agi_umi"]].to_csv(
        tmp, index=False, lineterminator="\n")
    tmp.replace(cells)
    proof = dict(closed=len(closed), outside=len(outside), classes=list(ref.columns),
                 dispositions=EXPECTED, rows=digest(cells), studies=list(ref.index),
                 counts=counts.to_dict(orient="index"),
                 sparse={s:exports.loc[s+".bin","sha256"] for s in ref.index})
    stamp = OUT / "verified.json"
    tmp = stamp.with_suffix(".json.part")
    tmp.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    tmp.replace(stamp)
    log("verified cohort", len(closed), len(outside))


if __name__ == "__main__":
    prepare()
