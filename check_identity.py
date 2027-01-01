"""Audit real study, run, library and barcode joins without assigning final ontology labels."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import csv
import io
import json
import re

import numpy as np
import cohort_audit as g
from check_counts import CACHE
from src.data.counts import TAIR, BARCODE
from src.data.inspect_inputs import hashes, require, read_runs

OUT = g.OUT
PRIVATE = g.ROOT / "data/interim/identity"
MAP = g.ROOT / "configs/library_map.csv"
SEVEN = ("Columella", "Cortex", "Endodermis", "Epidermis", "LRC", "Root hair", "Stele")


def read_table(path, sep=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def table(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    g.atomic_text(path, buf.getvalue())


def normalise(bc, rule):
    require(BARCODE.fullmatch(bc), "invalid source barcode")
    if rule == "original":
        return bc
    mapping = {"gem1_to_local1": "1", "gem2_to_local1": "2"}
    prefix, suffix = bc.split("-")
    require(rule in mapping and mapping[rule] == suffix, "unexpected GEM suffix")
    return prefix + "-1"


def match_status(hits):
    if not hits:
        return "unmatched"
    if len(hits)==1:
        return "single"
    return "multiple_same" if len({x[1] for x in hits}) == 1 else "conflict"


def verified_files(studies):
    intake = json.loads((OUT/"audit.json").read_text(encoding="utf-8"))
    require(not intake["overlap_or_source_flags"] and not intake["fetch_errors"], "unresolved intake error")
    require(intake["samples_sha256"] == hashes(g.SAMPLES)[0] and
            intake["manifest_sha256"] == hashes(g.MANIFEST)[0], "stale file ledger")
    ledger = {r["path"]:r for r in intake["files"]}
    files, inventory = {}, []
    for st in studies:
        sid = st["study"]
        for item in st["files"]:
            path = g.readable_input(item)
            entry = ledger[item["path"]]
            sha, md5 = hashes(path)
            require(entry["status"]=="SCREENED" and sha==entry["sha256"], "changed or unscreened file")
            require(md5==item.get("published_md5",md5), "label MD5 mismatch")
            files[sid, item["group"]] = path
            inventory.append(dict(study=sid,file=item["path"],bytes=path.stat().st_size,sha256=sha,
                                  retrieved_utc=entry["retrieved_utc"],url=item["url"]))
        extra = g.RAW/"ena"/(sid+".full.tsv")
        receipt = json.loads(extra.with_name(extra.name+".receipt.json").read_text(encoding="utf-8"))
        require(hashes(extra)[0]==receipt["sha256"], "extended run report checksum")
        full, brief = read_runs(extra,st), read_runs(files[sid,"runs"],st)
        require(brief == full, "run IDs or experimental provenance differ across reports")
        inventory.append(dict(study=sid,file="ena/"+extra.name,bytes=extra.stat().st_size,
                              sha256=receipt["sha256"],retrieved_utc=receipt["retrieved_utc"],url=receipt["url"]))
        files[sid,"extended"] = extra
    return files, inventory


def study_metadata(studies, files):
    references = {x["geo_sample"]:x for x in read_table(g.SAMPLES)}
    seen, run_rows, exp_meta, biosamples, seen_runs = set(), [], {}, {}, set()
    for st in studies:
        sid = st["study"]
        for row in read_table(files[sid,"extended"], "\t"):
            require(row["study_accession"]==st["bioproject"] and row["secondary_study_accession"]==sid,
                    "study pair mismatch")
            exp, bio, run, alias = (row[k] for k in ["experiment_accession","sample_accession",
                                                     "run_accession","experiment_alias"])
            require(run not in seen_runs, "reused run")
            seen_runs.add(run)
            require(biosamples.setdefault(bio,sid)==sid,"shared BioSample needs review")
            require(exp_meta.setdefault(exp,(sid,alias,bio))==(sid,alias,bio), "inconsistent experiment")
            if st["geo"]:
                src = references[alias]
                require(src["study"]==sid and (not src["experiment"] or src["experiment"]==exp)
                        and (not src["biosample"] or src["biosample"]==bio),"GEO metadata conflict")
                seen.add(alias)
            run_rows.append(dict(study=sid,alias=alias,experiment=exp,biosample=bio,run=run,
                      platform=row["instrument_model"],title=row["sample_title"]))
    require(seen==set(references), "not every listed GSM accounted for")
    table(OUT/"run_map.csv", sorted(run_rows,key=lambda x:(x["study"],x["alias"],x["run"])))
    return exp_meta


def index_labels(studies, files, meta):
    labels, label_counts, overlaps = defaultdict(lambda:defaultdict(list)), Counter(), []
    total, ids = 0,set()
    for st in studies:
        sid = st["study"]
        for row in read_table(files[sid,"labels"],"\t"):
            key, label = row["Cell"],row["Celltype"]
            require(label.strip() and (sid,key) not in ids, "empty label or duplicated full key")
            ids.add((sid,key))
            lib,bc=key.split("@@_")
            exp=lib.split("-")[0]
            require(meta[exp][0]==sid and BARCODE.fullmatch(bc), "foreign experiment or malformed barcode")
            if sid=="SRP235541":
                require(re.fullmatch(r"SRX\d+-BDR[345]-[12]",lib), "unexpected BDR prefix")
            else:
                require(exp==lib, "unexpected sublibrary")
            labels[exp][bc].append((key,label))
            label_counts[sid,lib,label] += 1
            total += 1
    table(OUT/"label_counts.csv",[dict(study=k[0],source=k[1],raw_label=k[2],records=n)
                                  for k,n in sorted(label_counts.items())])
    for exp,items in sorted(labels.items()):
        c=Counter(match_status(hits) for hits in items.values())
        overlaps.append(dict(study=meta[exp][0],experiment=exp,raw_rows=sum(map(len,items.values())),
                        distinct_exp_barcodes=len(items),single=c["single"],
                        multiple_same=c["multiple_same"],conflict=c["conflict"]))
    table(OUT/"label_multiplicity.csv",overlaps)
    print("Source rows:",total,"Endodermis:",sum(n for k,n in label_counts.items() if k[2]=="Endodermis"))
    return labels


def identity():
    studies = json.loads(g.MANIFEST.read_text(encoding="utf-8"))["studies"]
    files, inventory = verified_files(studies)
    table(OUT/"sources.csv",inventory)
    meta = study_metadata(studies,files)
    labels = index_labels(studies,files,meta)
    stats = json.loads((OUT/"matrix_checks.json").read_text(encoding="utf-8"))
    maps = read_table(MAP)
    require(len(maps)==len(stats) and len(set(m["experiment"] for m in maps))==len(maps)
            and {m["source_matrix_library"] for m in maps}==set(stats), "incomplete library map")
    joins, cross, rows = [], [], []
    features, nonstandard = {}, []
    counts = defaultdict(Counter)
    label_use = set()
    for m in maps:
        lib,sid,exp = m["source_matrix_library"],m["study"],m["experiment"]
        path = CACHE/(lib+".npz")
        require(meta[exp][:2]==(sid,m["geo_sample"]) and stats[lib]["study"]==sid, "library mapping conflict")
        require(stats[lib].get("geo_sample", m["geo_sample"])==m["geo_sample"], "H5 source mismatch")
        require(hashes(path)[0]==stats[lib]["cache_sha256"], "cache mismatch")
        require(any(f["study"]==sid and f["file"].startswith("geo/") and
                    f["sha256"]==stats[lib]["source_sha256"] for f in inventory), "stale GEO input")
        with np.load(path,allow_pickle=False) as a:
            raw=a["cells"].tolist()
            genes=a["genes"].tolist()
        if sid not in features:
            features[sid]=genes
            nonstandard.extend(dict(study=sid,source_id=x) for x in genes if not TAIR.fullmatch(x))
        require(features[sid]==genes,"inconsistent feature list inside study")
        local=[normalise(bc,m["barcode_rule"]) for bc in raw]
        require(len(raw)==len(set(local)), "barcode collision within mapped library")
        candidates={e:len(set(local).intersection(hits)) for e,hits in labels.items() if meta[e][0]==sid}
        require(candidates[exp] > max(n for e,n in candidates.items() if e!=exp), "nonunique study-internal match")
        for other,n in sorted(candidates.items()):
            cross.append(dict(study=sid,library=lib,experiment=other,overlap=n,registered=other==exp))
        totals=Counter()
        for bc,key in zip(raw,local):
            hits=labels[exp].get(key,[])
            status=match_status(hits)
            totals[status]+=1
            for label_key,_ in hits:
                require(label_key not in label_use, "one label reused across cells")
                label_use.add(label_key)
                if lib.startswith("BDR"):
                    require(label_key.startswith(exp+"-"+lib+"-"), "BDR name conflict")
            value = hits[0][1] if status in ("single","multiple_same") else ""
            if value and not m["scope"].startswith("exclude"):
                counts[sid,status][value]+=1
            rows.append(dict(study=sid,library=lib,experiment=exp,original_barcode=bc,
                             label_barcode=key,status=status,scope=m["scope"],
                             source_tags="|".join(k for k,_ in hits),
                             raw_annotations="|".join(v for _,v in hits)))
        local_set=set(local)
        joins.append(dict(study=sid,library=lib,scope=m["scope"],cells=len(raw),
                     **{k:totals[k] for k in ("unmatched","single","multiple_same","conflict")},
                     unused_label_keys=sum(len(v) for bc,v in labels[exp].items() if bc not in local_set)))
    table(PRIVATE/"links.csv",rows)
    table(OUT/"library_matches.csv",joins)
    table(OUT/"cross_library_overlap.csv",cross)
    table(OUT/"nonstandard_features.csv",nonstandard)
    common=sorted(set.intersection(*(set(gs) for gs in features.values())))
    exact=[x for x in common if TAIR.fullmatch(x)]
    g.atomic_text(OUT/"shared_tair.txt","\n".join(exact)+"\n")
    support=[]
    for sid in sorted(features):
        for policy in ("single","single_plus_concordant"):
            c=counts[sid,"single"].copy()
            if policy=="single_plus_concordant":
                c.update(counts[sid,"multiple_same"])
            support.append(dict(study=sid,diagnostic=policy,matched=sum(c.values()),
                                seven_names=sum(c[k] for k in SEVEN),**{k:c[k] for k in SEVEN}))
    table(OUT/"support_diagnostic.csv",support)
    print("Common feature IDs",len(common),"exact TAIR",len(exact))
    for x in support:
        print(x)


if __name__=="__main__":
    identity()
